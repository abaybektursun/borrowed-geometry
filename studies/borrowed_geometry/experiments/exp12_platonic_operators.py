"""Experiment 12 Master Runner: The Physics & Exact Identity of Platonic Operators.

Three resume-safe, watchdog-protected phases:
  - **Phase 12A (`12a`) — Accidental Symmetry Enhancement & Thermodynamic beta-Sweep:**
    Trains ``ar_assoc_d512`` (60M tokens, V=256) saving 8 checkpoints across 0 -> 60M
    tokens, computes ``compute_head_isotropy_metrics`` + induction probe scores at every
    checkpoint (``phase12a/isotropy_trajectory.json``), trains frozen linear transfer
    adapters on ``{c1a, c2, l4b}``, runs zero-retraining inverse-temperature ``beta``
    sweeps on the top-2 induction heads across ``{1a, c1a, c2, l4b}``
    (``phase12a/beta_sweep.json``), and runs literal degree-2 Taylor kernel replacement
    (``phase12a/taylor_replacement.json``).
  - **Phase 12B (`12b`) — Analytical Path-Signature Stitching (LLM <-> Pure Math):**
    Loads ``Qwen/Qwen3-30B-A3B`` (``L16..23``, ``zero_mlp=True``) and
    ``Qwen/Qwen2.5-7B`` (``L10..17``, ``zero_mlp=True``), trains/reuses intact linear
    transfer adapters on ``{c1a, c2, l4b, p2}``, and stitches the zero-parameter
    level-3 Chen Path Signature into each slice's second half at 4x OOD (``L=16 -> L=64``)
    with all 3 controls (``phase12b/path_sig_stitch_qwen3_30b.json``,
    ``phase12b/path_sig_stitch_qwen25_7b.json``).
  - **Phase 12C (`12c`) — Feynman Synthesis (< 5 MB Analytical Platonic Operator):**
    Constructs the zero-pretraining, zero-MLP ``FeynmanPlatonicOperator`` + matched
    ``RowShuffle`` null, evaluates frozen transfer on ``{c1a, c2, l4b, p2}`` and
    closed-loop ``CL-Arm2Link`` (including ``B=1`` latency Hz & ``state_dict_mb``),
    and runs bidirectional zero-shot Ridge stitching against ``Qwen2.5-7B Attn-Only``,
    ``Qwen3-30B-A3B Attn-Only``, and ``ProtGPT2`` on ``{c1a, c2, p2}``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp8_rosetta_triangle import (
    _WatchdogExceeded,
    _check_watchdog,
    _cleanup_cuda,
    _is_valid_json,
    _load_bin_only_slice,
    _maybe_evict,
    _strip_tensors_for_json,
)
from studies.borrowed_geometry.experiments.exp9_compiler_robotics import (
    DTYPE_MAP,
    _atomic_save_pt,
    _load_compiler_lm,
    _load_saved_transfer_model,
    _make_task,
    _make_transfer_train_cfg,
    _task_loss_kind,
)
from studies.borrowed_geometry.experiments.exp11b_compiler_closure import (
    _load_or_calibrate_protgpt2_stats_at_layer,
)
from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    InputStatsMatcher,
    ScalarRMSMatcher,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, TinyCompilerLM
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    FrozenControllerWrapper,
    evaluate_closed_loop_controller,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.exp10_compiler import _cast_state_dict, default_exp10_config
from studies.borrowed_geometry.lib.exp11_compiler import (
    default_lr_for_config,
    make_full_compiler_slice,
    probe_per_head_circuit_scores,
    probe_stage2_stage3_circuits,
    train_compiler_v3,
)
from studies.borrowed_geometry.lib.exp12_platonic_ops import (
    FeynmanPlatonicOperator,
    build_feynman_platonic_operator,
    build_row_shuffle_feynman_operator,
    compute_head_isotropy_metrics,
    evaluate_beta_sweep,
    evaluate_taylor_replacement,
    stitch_path_signature_to_slice,
)
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.tasks import derive_seed
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, train_transfer
from studies.borrowed_geometry.run_exp1 import _atomic_write_json

ALL_PHASES: tuple[str, ...] = ("12a", "12b", "12c")

PHASE12A_TASKS: tuple[str, ...] = ("c1a", "c2", "l4b")
PHASE12A_BETAS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 30.0)

PHASE12B_TASKS: tuple[str, ...] = ("c1a", "c2", "l4b", "p2")
PHASE12C_TRANSFER_TASKS: tuple[str, ...] = ("c1a", "c2", "l4b", "p2")
PHASE12C_STITCH_TASKS: tuple[str, ...] = ("c1a", "c2", "p2")

TARGET_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_30b": {
        "tag": "qwen3_30b",
        "display_name": "Qwen3-30B-A3B (L16..23, Attn-Only)",
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "slice_bounds": (16, 23),
        "split": 4,
        "calib_rms": 1.0,
        "pre_readout_rmsnorm": True,
        "use_bin_only": False,
        "use_input_stats": False,
        "zero_mlp": True,
    },
    "qwen25_7b": {
        "tag": "qwen25_7b",
        "display_name": "Qwen2.5-7B (L10..17, Attn-Only)",
        "repo_id": "Qwen/Qwen2.5-7B",
        "slice_bounds": (10, 17),
        "split": 4,
        "calib_rms": 1.212,
        "pre_readout_rmsnorm": False,
        "use_bin_only": False,
        "use_input_stats": False,
        "zero_mlp": True,
    },
    "protgpt2": {
        "tag": "protgpt2",
        "display_name": "ProtGPT2 (L12..19)",
        "repo_id": "nferruz/ProtGPT2",
        "slice_bounds": (12, 19),
        "split": 4,
        "calib_rms": 1.0,
        "pre_readout_rmsnorm": True,
        "use_bin_only": True,
        "use_input_stats": True,
        "zero_mlp": False,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_phases(raw_list: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for item in raw_list:
        for part in item.split(","):
            p = part.strip().lower()
            if p:
                tokens.append(p)
    if not tokens:
        return list(ALL_PHASES)
    unknown = [p for p in tokens if p not in ALL_PHASES]
    if unknown:
        raise ValueError(f"Unknown phases {unknown}; allowed: {list(ALL_PHASES)}")
    seen: set[str] = set()
    out: list[str] = []
    for p in tokens:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _compiler_cfg(dry: bool) -> CompilerConfig:
    if dry:
        return CompilerConfig(
            n_layers=2,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=64,
            max_seq_len=32,
        )
    return default_exp10_config()


def _probe_kwargs(dry: bool) -> dict[str, Any]:
    return {"repeat_lens": (5, 7, 11), "batch_size": 4} if dry else {"repeat_lens": (17, 31, 47), "batch_size": 16}


def _load_target_backbone(
    target_tag: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> nn.Module:
    if dry:
        seed_map = {"qwen3_30b": 12701, "qwen25_7b": 12702, "protgpt2": 12703}
        cfg = _compiler_cfg(dry=True)
        lm = TinyCompilerLM(cfg, init_seed=seed_map.get(target_tag, 12799))
        return make_full_compiler_slice(
            lm, row_shuffle=False, shuffle_seed=42, compute_dtype=compute_dtype, causal_override=True
        ).to(device).eval()

    spec = TARGET_SPECS[target_tag]
    lo, hi = tuple(spec["slice_bounds"])
    if spec["use_bin_only"]:
        return _load_bin_only_slice(
            spec["repo_id"],
            start=lo,
            end=hi,
            compute_dtype=compute_dtype,
            mode="pretrained",
            device=device,
            shuffle_seed=42,
        )
    return FrozenHFSlice.from_pretrained_selective(
        spec["repo_id"],
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode="pretrained",
        shuffle_seed=42,
        grad_checkpointing=False,
        device=device,
        zero_mlp=bool(spec["zero_mlp"]),
    )


def _build_target_transfer_model(
    target_tag: str,
    backbone: nn.Module,
    input_dim: int,
    output_dim: int,
    *,
    loss_kind: str = "mse",
    stats_calib: tuple[torch.Tensor, torch.Tensor] | None = None,
    init_seed: int = 42,
) -> LinearTransferModel:
    spec = TARGET_SPECS[target_tag]
    if spec["use_input_stats"]:
        if stats_calib is None:
            raise ValueError(f"{target_tag} requires stats_calib")
        matcher: nn.Module = InputStatsMatcher(stats_calib[0], stats_calib[1], learnable_affine=True)
    else:
        matcher = ScalarRMSMatcher(init_rms=float(spec["calib_rms"]))
    return LinearTransferModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        stats_matcher=matcher,
        init_seed=init_seed,
        loss_kind=loss_kind,
        pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
    )


def _ensure_target_adapters(
    target_tag: str,
    tasks: Sequence[str],
    *,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
    backbone: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    spec = TARGET_SPECS[target_tag]
    stats_calib: tuple[torch.Tensor, torch.Tensor] | None = None
    if spec["use_input_stats"]:
        lo = int(spec["slice_bounds"][0])
        stats_calib = _load_or_calibrate_protgpt2_stats_at_layer(
            cache_dir, lo, device, compute_dtype, dry=dry
        )

    steps = 8 if dry else (2500 if target_tag == "protgpt2" else 1500)
    missing = [
        tk for tk in tasks if not (resume and (ckpt_dir / f"target_{target_tag}_{tk}.pt").is_file())
    ]
    if not missing:
        return stats_calib

    _check_watchdog(t_start, max_minutes, f"train_target:{target_tag}")
    print(f"[Exp12 target:{target_tag}] training adapters for {missing}", flush=True)
    owns_bb = backbone is None
    bb = backbone if backbone is not None else _load_target_backbone(
        target_tag, device=device, compute_dtype=compute_dtype, dry=dry
    )
    try:
        for tk in missing:
            _check_watchdog(t_start, max_minutes, f"train_target:{target_tag}:{tk}")
            ck_path = ckpt_dir / f"target_{target_tag}_{tk}.pt"
            task_tr = _make_task(tk, dry=dry, for_train=True)
            task_ev = _make_task(tk, dry=dry, for_train=False)
            model = _build_target_transfer_model(
                target_tag,
                bb,
                task_tr.input_dim,
                task_tr.output_dim,
                loss_kind=_task_loss_kind(tk),
                stats_calib=stats_calib,
                init_seed=42,
            ).to(device)
            cfg = _make_transfer_train_cfg(
                tk,
                steps=steps,
                dry=dry,
                save_ckpt_path=ck_path,
                batch_size=64,
                lr=1e-3,
                seed=derive_seed(f"exp12_target::{target_tag}::{tk}"),
            )
            train_transfer(model, task_tr, cfg, device=device, verbose=not dry, eval_task=task_ev)
            del model
            _cleanup_cuda()
    finally:
        if owns_bb:
            del bb
            _cleanup_cuda()

    return stats_calib


@torch.no_grad()
def _benchmark_b1_latency(
    model: LinearTransferModel,
    input_dim: int,
    seq_len: int,
    device: torch.device,
    *,
    n_warmup: int = 5,
    n_iters: int = 30,
) -> dict[str, float]:
    """Measure ``B=1`` closed-loop inference latency (ms/step & Hz)."""
    model.eval()
    x = torch.randn((1, seq_len, input_dim), device=device, dtype=torch.float32)

    def _step() -> Tensor:
        h = model.input_enc(x).float()
        if model.proj_in is not None:
            h = h @ model.proj_in.float()
        if model.stats_matcher is not None:
            h = model.stats_matcher(h)
        h = model.backbone(h).float()
        if model.proj_out is not None:
            h = h @ model.proj_out.float()
        if model.pre_readout_rmsnorm:
            h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return model.decoder(h).float()

    for _ in range(n_warmup):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    ms_per_step = (elapsed / max(n_iters, 1)) * 1000.0
    hz = float(n_iters / max(elapsed, 1e-9))
    return {"ms_per_step": float(ms_per_step), "hz": hz, "seq_len": int(seq_len)}


# ---------------------------------------------------------------------------
# Phase 12A: Symmetry Enhancement Trajectory, beta-Sweep & Taylor Replacement
# ---------------------------------------------------------------------------

def run_phase_12a(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    p12a_dir = out_dir / "phase12a"
    p12a_dir.mkdir(parents=True, exist_ok=True)
    traj_path = p12a_dir / "isotropy_trajectory.json"
    beta_path = p12a_dir / "beta_sweep.json"
    taylor_path = p12a_dir / "taylor_replacement.json"

    cfg = _compiler_cfg(dry=dry)
    bs = 4 if dry else 128
    T = cfg.max_seq_len
    total_tokens = (6 * bs * T) if dry else 60_000_000
    n_steps = max(1, math.ceil(total_tokens / (bs * T)))
    n_ckpts = 3 if dry else 8
    lr = default_lr_for_config(cfg) if not dry else 1e-3
    seed = 12104
    p_kwargs = _probe_kwargs(dry)

    final_ckpt_path = ckpt_dir / "exp12a_ar_assoc_d512.pt"
    state_ckpt_path = ckpt_dir / "exp12a_ar_assoc_d512_state.pt"
    tmp_v3_ckpt = p12a_dir / "ckpt_ar_assoc_d512.pt"

    # 1. Train ar_assoc_d512 saving 8 checkpoints across 0 -> 60M tokens + isotropy trajectory
    if resume and final_ckpt_path.is_file() and _is_valid_json(traj_path):
        print("[Exp12 12a:trajectory] skipping (resume)", flush=True)
        traj_payload = json.loads(traj_path.read_text(encoding="utf-8"))
    else:
        # Compute milestone steps evenly across 1..n_steps
        milestones = sorted({max(1, int(round(n_steps * (i + 1) / n_ckpts))) for i in range(n_ckpts)})
        if milestones[-1] != n_steps:
            milestones[-1] = n_steps

        traj_entries: list[dict[str, Any]] = []
        active_resume: Path | None = None
        completed_steps = 0

        if resume and _is_valid_json(traj_path) and state_ckpt_path.is_file():
            prev_traj = json.loads(traj_path.read_text(encoding="utf-8"))
            traj_entries = list(prev_traj.get("checkpoints", []))
            ck_meta = torch.load(state_ckpt_path, map_location="cpu", weights_only=False)
            completed_steps = int(ck_meta.get("step", 0))
            del ck_meta
            active_resume = state_ckpt_path
            print(f"[Exp12 12a] resuming trajectory from step {completed_steps}/{n_steps}", flush=True)
        else:
            # Step 0 initialization baseline
            init_model = TinyCompilerLM(cfg, init_seed=seed).to(device)
            iso0 = compute_head_isotropy_metrics(init_model)
            probe0 = probe_stage2_stage3_circuits(
                init_model, device=device, seed=derive_seed("exp12a_probe::0"), mode="causal", **p_kwargs
            )
            scores0 = probe_per_head_circuit_scores(
                init_model, device=device, seed=derive_seed("exp12a_scores::0"), mode="causal", **p_kwargs
            )
            traj_entries.append(
                {
                    "step": 0,
                    "tokens_seen": 0,
                    "isotropy_summary": iso0["summary"],
                    "head_isotropy": iso0["heads"],
                    "max_prev": float(probe0["max_prev"]),
                    "min_P_max_ind": float(probe0["min_P_max_ind"]),
                    "assoc_query_acc": float(probe0["assoc_query_acc"]),
                    "induction_scores": scores0["induction"],
                }
            )
            del init_model
            _cleanup_cuda()

        last_model: TinyCompilerLM | None = None
        for m_step in milestones:
            if m_step <= completed_steps:
                continue
            _check_watchdog(t_start, max_minutes, f"12a:train_step_{m_step}")
            print(f"[Exp12 12a] training ar_assoc_d512 -> step {m_step}/{n_steps}", flush=True)
            model, metrics = train_compiler_v3(
                cfg,
                stream_name="assoc_recall",
                objective="causal",
                total_tokens=total_tokens,
                batch_size=bs,
                lr=lr,
                device=device,
                dtype=compute_dtype,
                seed=seed,
                compile_model=False,
                verbose=not dry,
                eval_batches=1 if dry else 4,
                ckpt_dir=p12a_dir,
                ckpt_every=max(1, m_step - completed_steps),
                run_name="ar_assoc_d512",
                resume_path=active_resume,
                ckpt_dtype=None,
                stop_at_step=m_step,
                probe_kwargs=p_kwargs,
                agg_probe_kwargs={"batch_size": 4 if dry else 16, "seq_len": T},
            )
            if tmp_v3_ckpt.is_file():
                os.replace(tmp_v3_ckpt, state_ckpt_path)
                active_resume = state_ckpt_path

            iso = compute_head_isotropy_metrics(model)
            probe = probe_stage2_stage3_circuits(
                model, device=device, seed=derive_seed(f"exp12a_probe::{m_step}"), mode="causal", **p_kwargs
            )
            scores = probe_per_head_circuit_scores(
                model, device=device, seed=derive_seed(f"exp12a_scores::{m_step}"), mode="causal", **p_kwargs
            )
            traj_entries.append(
                {
                    "step": int(m_step),
                    "tokens_seen": int(m_step * bs * T),
                    "eval_loss": float(metrics["eval_loss"]),
                    "eval_acc": float(metrics["eval_acc"]),
                    "isotropy_summary": iso["summary"],
                    "head_isotropy": iso["heads"],
                    "max_prev": float(probe["max_prev"]),
                    "min_P_max_ind": float(probe["min_P_max_ind"]),
                    "assoc_query_acc": float(probe["assoc_query_acc"]),
                    "induction_scores": scores["induction"],
                }
            )
            completed_steps = int(m_step)
            traj_payload = {
                "model_name": "ar_assoc_d512",
                "config": asdict(cfg),
                "total_tokens": int(total_tokens),
                "n_steps": int(n_steps),
                "checkpoints": traj_entries,
            }
            _atomic_write_json(traj_path, _strip_tensors_for_json(traj_payload))

            if m_step == n_steps:
                last_model = model
            else:
                del model
                _cleanup_cuda()

        if last_model is None:
            last_model, _ = train_compiler_v3(
                cfg,
                stream_name="assoc_recall",
                objective="causal",
                total_tokens=total_tokens,
                batch_size=bs,
                lr=lr,
                device=device,
                dtype=compute_dtype,
                seed=seed,
                compile_model=False,
                verbose=False,
                eval_batches=1 if dry else 4,
                ckpt_dir=p12a_dir,
                ckpt_every=n_steps,
                run_name="ar_assoc_d512",
                resume_path=active_resume,
                ckpt_dtype=None,
                stop_at_step=n_steps,
                probe_kwargs=p_kwargs,
                agg_probe_kwargs={"batch_size": 4 if dry else 16, "seq_len": T},
            )

        _atomic_save_pt(
            final_ckpt_path,
            {
                "name": "ar_assoc_d512",
                "cfg": asdict(cfg),
                "state_dict": _cast_state_dict(last_model.state_dict(), torch.bfloat16),
            },
        )
        if state_ckpt_path.is_file():
            state_ckpt_path.unlink()
        del last_model
        _cleanup_cuda()

        traj_payload = json.loads(traj_path.read_text(encoding="utf-8"))

    # 2. Identify top-2 induction heads & train frozen transfer adapters on C1a, C2, L4-B
    source_lm = _load_compiler_lm(final_ckpt_path, device=device)
    sl = make_full_compiler_slice(
        source_lm, row_shuffle=False, shuffle_seed=42, compute_dtype=compute_dtype, causal_override=True
    ).to(device).eval()

    try:
        scores_final = probe_per_head_circuit_scores(
            source_lm, device=device, seed=derive_seed("exp12a_top_heads"), mode="causal", **p_kwargs
        )
        ind_grid = scores_final["induction"]
        ranked = sorted(
            [(li, hi, float(ind_grid[li][hi])) for li in range(len(ind_grid)) for hi in range(len(ind_grid[li]))],
            key=lambda x: (-x[2], x[0], x[1]),
        )
        top2_heads = [(ranked[0][0], ranked[0][1]), (ranked[1][0], ranked[1][1])]
        print(f"[Exp12 12a] top-2 induction heads: {top2_heads} (scores={ranked[0][2]:.3f}, {ranked[1][2]:.3f})", flush=True)

        # Ensure transfer adapters exist
        tr_steps = 8 if dry else 1500
        for tk in PHASE12A_TASKS:
            adapter_ckpt = ckpt_dir / f"exp12a_adapter_{tk}.pt"
            if resume and adapter_ckpt.is_file():
                continue
            _check_watchdog(t_start, max_minutes, f"12a:transfer:{tk}")
            task_tr = _make_task(tk, dry=dry, for_train=True)
            task_ev = _make_task(tk, dry=dry, for_train=False)
            m = LinearTransferModel(
                backbone=sl,
                input_dim=task_tr.input_dim,
                output_dim=task_tr.output_dim,
                stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                init_seed=42,
                loss_kind=_task_loss_kind(tk),
                pre_readout_rmsnorm=True,
            ).to(device)
            tr_cfg = _make_transfer_train_cfg(
                tk,
                steps=tr_steps,
                dry=dry,
                save_ckpt_path=adapter_ckpt,
                batch_size=64,
                lr=1e-3,
                seed=derive_seed(f"exp12a_tr::{tk}"),
            )
            train_transfer(m, task_tr, tr_cfg, device=device, verbose=False, eval_task=task_ev)
            del m
            _cleanup_cuda()

        # 3. Thermodynamic beta-sweep across 1A, C1a, C2, L4-B
        eval_len = 8 if dry else 64
        n_eval_b = 2 if dry else 8
        eval_bs = 4 if dry else 32
        betas = (0.1, 1.0, 10.0) if dry else PHASE12A_BETAS

        if resume and _is_valid_json(beta_path):
            print("[Exp12 12a:beta_sweep] skipping (resume)", flush=True)
            beta_payload = json.loads(beta_path.read_text(encoding="utf-8"))
        else:
            _check_watchdog(t_start, max_minutes, "12a:beta_sweep")
            beta_results: dict[str, Any] = {}
            beta_results["1a"] = evaluate_beta_sweep(
                source_lm,
                heads=top2_heads,
                task="1a",
                betas=betas,
                eval_length=min(cfg.max_seq_len, 32 if dry else 96),
                n_eval_batches=2 if dry else 4,
                eval_batch_size=4 if dry else 16,
                device=device,
            )
            for tk in PHASE12A_TASKS:
                task_ev = _make_task(tk, dry=dry, for_train=False)
                adapter_ckpt = ckpt_dir / f"exp12a_adapter_{tk}.pt"
                m = _load_saved_transfer_model(
                    sl,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    adapter_ckpt,
                    calib_rms=1.0,
                    pre_readout_rmsnorm=True,
                    loss_kind=_task_loss_kind(tk),
                )
                assert m is not None
                m = m.to(device).eval()
                try:
                    beta_results[tk] = evaluate_beta_sweep(
                        m,
                        heads=top2_heads,
                        task=task_ev,
                        betas=betas,
                        eval_length=eval_len,
                        n_eval_batches=n_eval_b,
                        eval_batch_size=eval_bs,
                        device=device,
                    )
                finally:
                    del m
                    _cleanup_cuda()

            beta_payload = {
                "top2_heads": [[li, hi] for li, hi in top2_heads],
                "betas": list(betas),
                "tasks": beta_results,
            }
            _atomic_write_json(beta_path, _strip_tensors_for_json(beta_payload))

        # 4. Taylor polynomial replacement on C1a, C2, L4-B
        if resume and _is_valid_json(taylor_path):
            print("[Exp12 12a:taylor] skipping (resume)", flush=True)
            taylor_payload = json.loads(taylor_path.read_text(encoding="utf-8"))
        else:
            _check_watchdog(t_start, max_minutes, "12a:taylor")
            taylor_results: dict[str, Any] = {}
            for tk in PHASE12A_TASKS:
                task_ev = _make_task(tk, dry=dry, for_train=False)
                adapter_ckpt = ckpt_dir / f"exp12a_adapter_{tk}.pt"
                m = _load_saved_transfer_model(
                    sl,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    adapter_ckpt,
                    calib_rms=1.0,
                    pre_readout_rmsnorm=True,
                    loss_kind=_task_loss_kind(tk),
                )
                assert m is not None
                m = m.to(device).eval()
                try:
                    taylor_results[tk] = evaluate_taylor_replacement(
                        m,
                        heads=top2_heads,
                        task=task_ev,
                        degree=2,
                        beta=1.0,
                        eval_length=eval_len,
                        n_eval_batches=n_eval_b,
                        eval_batch_size=eval_bs,
                        device=device,
                    )
                finally:
                    del m
                    _cleanup_cuda()

            taylor_payload = {
                "top2_heads": [[li, hi] for li, hi in top2_heads],
                "degree": 2,
                "beta": 1.0,
                "tasks": taylor_results,
            }
            _atomic_write_json(taylor_path, _strip_tensors_for_json(taylor_payload))
    finally:
        del sl, source_lm
        _cleanup_cuda()

    return {
        "isotropy_trajectory": traj_payload,
        "beta_sweep": beta_payload,
        "taylor_replacement": taylor_payload,
    }


# ---------------------------------------------------------------------------
# Phase 12B: Analytical Path-Signature Stitching (LLM <-> Pure Math)
# ---------------------------------------------------------------------------

def run_phase_12b(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    p12b_dir = out_dir / "phase12b"
    p12b_dir.mkdir(parents=True, exist_ok=True)

    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    bs = 4 if dry else 32

    results: dict[str, Any] = {}
    for target_tag in ("qwen3_30b", "qwen25_7b"):
        spec = TARGET_SPECS[target_tag]
        out_path = p12b_dir / f"path_sig_stitch_{target_tag}.json"
        if resume and _is_valid_json(out_path):
            print(f"[Exp12 12b:{target_tag}] skipping (resume)", flush=True)
            results[target_tag] = json.loads(out_path.read_text(encoding="utf-8"))
            continue

        _check_watchdog(t_start, max_minutes, f"12b:{target_tag}")
        bb = _load_target_backbone(target_tag, device=device, compute_dtype=compute_dtype, dry=dry)
        try:
            stats_calib = _ensure_target_adapters(
                target_tag,
                PHASE12B_TASKS,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=dry,
                resume=resume,
                t_start=t_start,
                max_minutes=max_minutes,
                backbone=bb,
            )
            split_layer = 1 if dry else int(spec["split"])
            task_results: dict[str, Any] = {}

            for tk in PHASE12B_TASKS:
                _check_watchdog(t_start, max_minutes, f"12b:{target_tag}:{tk}")
                task_ev = _make_task(tk, dry=dry, for_train=False)
                ck_path = ckpt_dir / f"target_{target_tag}_{tk}.pt"
                m = _load_saved_transfer_model(
                    bb,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    ck_path,
                    calib_rms=float(spec["calib_rms"]),
                    pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                    stats_calib=stats_calib,
                    loss_kind=_task_loss_kind(tk),
                )
                assert m is not None
                m = m.to(device).eval()
                try:
                    print(
                        f"[Exp12 12b:{target_tag}:{tk}] Chen Path-Sig -> split={split_layer} "
                        f"L_cal={cal_len} -> L_test={test_len}",
                        flush=True,
                    )
                    task_results[tk] = stitch_path_signature_to_slice(
                        m,
                        task=task_ev,
                        split_layer=split_layer,
                        cal_length=cal_len,
                        test_length=test_len,
                        n_cal=n_cal,
                        n_test=n_test,
                        batch_size=bs,
                        device=device,
                        trivial_metric=1.0,
                        level=3,
                        include_delay=True,
                    )
                finally:
                    del m
                    _cleanup_cuda()

            payload = {
                "target": target_tag,
                "display_name": spec["display_name"],
                "repo_id": spec["repo_id"],
                "slice_bounds": list(spec["slice_bounds"]),
                "zero_mlp": bool(spec["zero_mlp"]),
                "split_layer": split_layer,
                "cal_length": cal_len,
                "test_length": test_len,
                "tasks": task_results,
            }
            _atomic_write_json(out_path, _strip_tensors_for_json(payload))
            results[target_tag] = payload
        finally:
            del bb
            _cleanup_cuda()
            if not dry and not no_evict:
                _maybe_evict(spec["repo_id"], target_tag, dry=dry, no_evict=no_evict)

    return results


# ---------------------------------------------------------------------------
# Phase 12C: Feynman Synthesis (< 5 MB Analytical Operator + Bidirectional Stitch)
# ---------------------------------------------------------------------------

def run_phase_12c(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    p12c_dir = out_dir / "phase12c"
    p12c_dir.mkdir(parents=True, exist_ok=True)
    transfer_path = p12c_dir / "feynman_transfer.json"
    robotics_path = p12c_dir / "feynman_robotics.json"
    stitch_path = p12c_dir / "feynman_stitch.json"

    if dry:
        feynman_op = build_feynman_platonic_operator(
            d_model=32, n_layers=2, n_heads=4, head_dim=8, zero_mlp=True, seed=42, compute_dtype=compute_dtype
        ).to(device)
    else:
        feynman_op = build_feynman_platonic_operator(
            d_model=256, n_layers=4, n_heads=8, head_dim=32, zero_mlp=True, seed=42, compute_dtype=compute_dtype
        ).to(device)
    row_shuf_op = build_row_shuffle_feynman_operator(feynman_op, seed=43).to(device)

    op_meta = {
        "d_model": feynman_op.hidden_dim,
        "n_layers": feynman_op.n_layers,
        "n_heads": feynman_op.n_heads,
        "head_dim": feynman_op.head_dim,
        "total_params": feynman_op.total_param_count(),
        "mlp_params": feynman_op.mlp_param_count(),
        "state_dict_mb": feynman_op.state_dict_mb(),
        "isotropy_summary": compute_head_isotropy_metrics(feynman_op)["summary"],
    }
    print(
        f"[Exp12 12c] Feynman Operator: {op_meta['total_params']:,} params, "
        f"{op_meta['mlp_params']} MLP params, {op_meta['state_dict_mb']:.3f} MB",
        flush=True,
    )

    # 1. Frozen transfer on {c1a, c2, l4b, p2} for Feynman vs RowShuffle
    if resume and _is_valid_json(transfer_path):
        print("[Exp12 12c:transfer] skipping (resume)", flush=True)
        transfer_payload = json.loads(transfer_path.read_text(encoding="utf-8"))
    else:
        steps = 8 if dry else 1500
        variants: dict[str, FeynmanPlatonicOperator] = {
            "feynman": feynman_op,
            "feynman_row_shuffle": row_shuf_op,
        }
        tr_results: dict[str, dict[str, Any]] = {}
        for vname, bb in variants.items():
            tr_results[vname] = {}
            for tk in PHASE12C_TRANSFER_TASKS:
                _check_watchdog(t_start, max_minutes, f"12c:transfer:{vname}:{tk}")
                ck_path = ckpt_dir / f"exp12c_{vname}_{tk}.pt"
                task_tr = _make_task(tk, dry=dry, for_train=True)
                task_ev = _make_task(tk, dry=dry, for_train=False)
                m = LinearTransferModel(
                    backbone=bb,
                    input_dim=task_tr.input_dim,
                    output_dim=task_tr.output_dim,
                    stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                    init_seed=42,
                    loss_kind=_task_loss_kind(tk),
                    pre_readout_rmsnorm=True,
                ).to(device)
                tr_cfg = _make_transfer_train_cfg(
                    tk,
                    steps=steps,
                    dry=dry,
                    save_ckpt_path=ck_path,
                    batch_size=64,
                    lr=1e-3,
                    seed=derive_seed(f"exp12c_tr::{vname}::{tk}"),
                )
                tr_out = train_transfer(m, task_tr, tr_cfg, device=device, verbose=False, eval_task=task_ev)
                tr_results[vname][tk] = {
                    "final_eval": tr_out["final_eval"],
                    "ckpt_path": str(ck_path),
                }
                del m
                _cleanup_cuda()

        transfer_payload = {"operator": op_meta, "results": tr_results}
        _atomic_write_json(transfer_path, _strip_tensors_for_json(transfer_payload))

    # 2. Closed-loop CL-Arm2Link + B=1 latency Hz
    if resume and _is_valid_json(robotics_path):
        print("[Exp12 12c:robotics] skipping (resume)", flush=True)
        robotics_payload = json.loads(robotics_path.read_text(encoding="utf-8"))
    else:
        env = CLArm2LinkEnv(T=40, t_shock_min=15, t_shock_max=25) if dry else CLArm2LinkEnv()
        n_eval_eps = 4 if dry else 64
        n_rounds = 1 if dry else 4
        init_steps = 8 if dry else 1500
        dagger_steps = 4 if dry else 500
        batch_size = 4 if dry else 32
        n_rollout_eps = 4 if dry else 64
        eval_seed = 9901

        rob_models: dict[str, Any] = {}
        for vname, bb in (("feynman", feynman_op), ("feynman_row_shuffle", row_shuf_op)):
            _check_watchdog(t_start, max_minutes, f"12c:robotics:{vname}")
            m = LinearTransferModel(
                backbone=bb,
                input_dim=env.input_dim,
                output_dim=env.output_dim,
                stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                init_seed=42,
                loss_kind="mse",
                pre_readout_rmsnorm=True,
            ).to(device)
            try:
                train_log = train_closed_loop_dagger(
                    m,
                    env,
                    device=device,
                    n_rounds=n_rounds,
                    init_steps=init_steps,
                    dagger_steps=dagger_steps,
                    batch_size=batch_size,
                    n_rollout_eps=n_rollout_eps,
                    lr=1e-3,
                    seed=derive_seed(f"exp12c_rob::{vname}"),
                    verbose=not dry,
                )
                latency = _benchmark_b1_latency(
                    m, env.input_dim, seq_len=32, device=device, n_warmup=2 if dry else 5, n_iters=5 if dry else 30
                )
                wrapper = FrozenControllerWrapper(m, env, device=device, context_len=32)
                eval_metrics = evaluate_closed_loop_controller(
                    wrapper, env, n_episodes=n_eval_eps, seed=eval_seed
                )
                rob_models[vname] = {
                    "state_dict_mb": bb.state_dict_mb(),
                    "b1_latency": latency,
                    "metrics": eval_metrics,
                    "train_log": train_log,
                }
            finally:
                del m
                _cleanup_cuda()

        robotics_payload = {"operator": op_meta, "models": rob_models}
        _atomic_write_json(robotics_path, _strip_tensors_for_json(robotics_payload))

    # 3. Bidirectional Zero-Shot Ridge Stitching: Feynman <-> {Qwen2.5-7B, Qwen3-30B-A3B, ProtGPT2}
    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    bs = 4 if dry else 32
    split_feynman = 1 if dry else (feynman_op.n_layers // 2)

    if resume and _is_valid_json(stitch_path):
        print("[Exp12 12c:stitch] skipping (resume)", flush=True)
        stitch_payload = json.loads(stitch_path.read_text(encoding="utf-8"))
    else:
        stitch_by_target: dict[str, Any] = {}
        for target_tag in ("qwen25_7b", "qwen3_30b", "protgpt2"):
            spec = TARGET_SPECS[target_tag]
            _check_watchdog(t_start, max_minutes, f"12c:stitch:{target_tag}")
            bb_t = _load_target_backbone(target_tag, device=device, compute_dtype=compute_dtype, dry=dry)
            try:
                stats_calib = _ensure_target_adapters(
                    target_tag,
                    PHASE12C_STITCH_TASKS,
                    ckpt_dir=ckpt_dir,
                    cache_dir=cache_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=dry,
                    resume=resume,
                    t_start=t_start,
                    max_minutes=max_minutes,
                    backbone=bb_t,
                )
                split_target = 1 if dry else int(spec["split"])
                t_tasks: dict[str, Any] = {}

                for tk in PHASE12C_STITCH_TASKS:
                    _check_watchdog(t_start, max_minutes, f"12c:stitch:{target_tag}:{tk}")
                    task_ev = _make_task(tk, dry=dry, for_train=False)

                    f_ck = ckpt_dir / f"exp12c_feynman_{tk}.pt"
                    m_feyn = _load_saved_transfer_model(
                        feynman_op,
                        task_ev.input_dim,
                        task_ev.output_dim,
                        f_ck,
                        calib_rms=1.0,
                        pre_readout_rmsnorm=True,
                        loss_kind=_task_loss_kind(tk),
                    )
                    assert m_feyn is not None
                    m_feyn = m_feyn.to(device).eval()

                    t_ck = ckpt_dir / f"target_{target_tag}_{tk}.pt"
                    m_tgt = _load_saved_transfer_model(
                        bb_t,
                        task_ev.input_dim,
                        task_ev.output_dim,
                        t_ck,
                        calib_rms=float(spec["calib_rms"]),
                        pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                        stats_calib=stats_calib,
                        loss_kind=_task_loss_kind(tk),
                    )
                    assert m_tgt is not None
                    m_tgt = m_tgt.to(device).eval()

                    try:
                        print(
                            f"[Exp12 12c:stitch] Feynman(s={split_feynman}) <-> "
                            f"{target_tag}(s={split_target}) [{tk}]",
                            flush=True,
                        )
                        t_tasks[tk] = evaluate_zero_shot_stitch(
                            model_a=m_feyn,
                            model_b=m_tgt,
                            split_a=split_feynman,
                            split_b=split_target,
                            task=task_ev,
                            cal_length=cal_len,
                            test_length=test_len,
                            device=device,
                            n_cal=n_cal,
                            n_test=n_test,
                            batch_size=bs,
                            trivial_metric=1.0,
                        )
                    finally:
                        del m_feyn, m_tgt
                        _cleanup_cuda()

                stitch_by_target[target_tag] = {
                    "display_name": spec["display_name"],
                    "split_feynman": split_feynman,
                    "split_target": split_target,
                    "tasks": t_tasks,
                }
            finally:
                del bb_t
                _cleanup_cuda()
                if not dry and not no_evict:
                    _maybe_evict(spec["repo_id"], target_tag, dry=dry, no_evict=no_evict)

        stitch_payload = {
            "operator": op_meta,
            "cal_length": cal_len,
            "test_length": test_len,
            "targets": stitch_by_target,
        }
        _atomic_write_json(stitch_path, _strip_tensors_for_json(stitch_payload))

    del feynman_op, row_shuf_op
    _cleanup_cuda()

    return {
        "operator": op_meta,
        "transfer": transfer_payload,
        "robotics": robotics_payload,
        "stitch": stitch_payload,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 12: The Physics & Exact Identity of Platonic Operators"
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/borrowed_geometry/results/exp12",
        help="Output directory for JSONs and checkpoints.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device ('cuda' or 'cpu').",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=("bfloat16", "float32"),
        help="Compute dtype ('bfloat16' or 'float32').",
    )
    p.add_argument(
        "--phases",
        nargs="+",
        default=list(ALL_PHASES),
        help="Phases to run: subset of 12a 12b 12c (space- or comma-separated).",
    )
    p.add_argument("--resume", action="store_true", help="Skip completed artifacts/checkpoints.")
    p.add_argument("--dry", action="store_true", help="Fast tiny CPU smoke mode.")
    p.add_argument(
        "--max-minutes",
        type=float,
        default=360.0,
        help="Graceful wall-clock watchdog limit in minutes (<=0 disables).",
    )
    p.add_argument(
        "--no-evict",
        action="store_true",
        help="Disable HF cache eviction between large models.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    phases = _parse_phases(args.phases)

    device = torch.device(args.device)
    compute_dtype = DTYPE_MAP[args.dtype]

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "phases_requested": phases,
        "dry": bool(args.dry),
        "device": str(device),
        "dtype": str(compute_dtype),
        "completed_phases": [],
        "status": "running",
        "results": {},
    }

    try:
        if "12a" in phases:
            summary["results"]["12a"] = run_phase_12a(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("12a")

        if "12b" in phases:
            summary["results"]["12b"] = run_phase_12b(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                no_evict=args.no_evict,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("12b")

        if "12c" in phases:
            summary["results"]["12c"] = run_phase_12c(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                no_evict=args.no_evict,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("12c")

        summary["status"] = "completed"
    except _WatchdogExceeded as exc:
        summary["status"] = "watchdog_exceeded"
        summary["error"] = str(exc)
        print(f"[Exp12 Watchdog] {exc}", flush=True)
    finally:
        summary["elapsed_sec"] = round(time.time() - t_start, 2)
        _atomic_write_json(out_dir / "summary.json", _strip_tensors_for_json(summary))
        _cleanup_cuda()

    return 0 if summary["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
