"""Phase V — Exp 17A Unified CLI Orchestrator: Exact Physics Closure & The
Mathematical Theorem of Platonic Operators.

Spot-preemption-safe, atomic-checkpointed orchestrator covering all 6 sub-phases:
  1. ``17a1_phase_diagram``  (alias ``17a1``): 2D ``(Phi_Platonic, beta_eff)`` phase diagram (95 ckpts)
  2. ``17a2_beta_unlock``    (alias ``17a2``): Proteins 1000M beta-unlock, English heating, C2 knockout, reverse stitch
  3. ``17a3_two_species``    (alias ``17a3``): Shuffled-P2 vs Ordered-P2 two-species separation + Nilpotent Volterra floor
  4. ``17a4_pythia_autopsy`` (alias ``17a4_pythia``): Pythia 70M->12B 3-way causal autopsy (min_frac=0.0, SHA-256 lock)
  5. ``17a4_rrr``            (alias ``17a4_rrr``): Exact fp64 RRR (SVD(Y_hat)) vs SVD(S) + downstream attention KL
  6. ``17a5_pentagram``      (alias ``17a5``): Airtight topological-cut Pentagram (+ optional MusicGen-medium 6th node)

Every phase AND every expensive sub-item persists atomically via
``atomic_write_json``, skips cleanly under ``--resume``, and optionally syncs
immediately to S3 via ``--s3-sync-prefix``.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    ScalarRMSMatcher,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
)
from studies.borrowed_geometry.lib.exp16a_genesis import (
    DEFAULT_S3_CKPT_PREFIX,
    GENESIS_88M_CONFIG,
    ensure_checkpoint_local,
    load_genesis_lm,
    make_genesis_attn_slice,
)
from studies.borrowed_geometry.lib.exp16b_pythia_scaling import (
    PYTHIA_SCALES,
    PYTHIA_SCALE_ORDER,
    _build_dry_gptneox,
    _transformers_dtype_kwarg,
    make_row_shuffle_slice,
    pythia_step_to_tokens,
)
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    atomic_write_json,
    validate_exp17_payload,
)
from studies.borrowed_geometry.lib.exp17a_physics import (
    ANCHOR_5_SPEC,
    BetaScalingContext,
    FrozenMusicgenAttnSlice,
    GENESIS_27_SPEC,
    PENTAGRAM_NODES,
    PROTEINS_TOP8_IND_HEADS,
    PYTHIA_58_SPEC,
    ROW_SHUFFLE_5_SPEC,
    ShuffledHaarLorenz63Task,
    attach_rung1_calibration,
    classify_phase_regime,
    classify_pythia_autopsy,
    compute_auroc_and_mann_whitney,
    compute_phi_platonic_and_beta_eff,
    compute_phi_platonic_from_factors,
    discover_pythia_circuit_slice,
    eval_p2_analytical_baselines,
    evaluate_airtight_stitch,
    evaluate_rrr_vs_svd_curve,
    extract_wilson_factors_streaming,
    is_valid_json,
    load_historical_exp16_metrics,
    measure_empirical_logit_rms,
    probe_heads_with_entropy,
    probe_musicgen_audio_heads,
    pull_dir_from_s3,
    run_c2_entropy_matched_knockout,
    select_airtight_split,
    strip_non_json,
    sync_dir_to_s3,
    verify_nilpotent_causal_floor,
    verify_rung1_frozen_attention_lock,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    evaluate_lengths,
    train_transfer,
)

CANONICAL_PHASES: tuple[str, ...] = (
    "17a1_phase_diagram",
    "17a2_beta_unlock",
    "17a3_two_species",
    "17a4_pythia_autopsy",
    "17a4_rrr",
    "17a5_pentagram",
)

PHASE_ALIASES: dict[str, str] = {
    "17a1": "17a1_phase_diagram",
    "17a1_phase_diagram": "17a1_phase_diagram",
    "17a2": "17a2_beta_unlock",
    "17a2_beta_unlock": "17a2_beta_unlock",
    "17a3": "17a3_two_species",
    "17a3_two_species": "17a3_two_species",
    "17a4_pythia": "17a4_pythia_autopsy",
    "17a4_pythia_autopsy": "17a4_pythia_autopsy",
    "17a4_rrr": "17a4_rrr",
    "17a5": "17a5_pentagram",
    "17a5_pentagram": "17a5_pentagram",
}

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


class _WatchdogExceeded(RuntimeError):
    pass


def _check_watchdog(t_start: float, max_minutes: float, label: str) -> None:
    if max_minutes <= 0:
        return
    elapsed_min = (time.time() - t_start) / 60.0
    if elapsed_min >= max_minutes:
        raise _WatchdogExceeded(
            f"Watchdog limit {max_minutes:.1f} min reached before {label} "
            f"(elapsed={elapsed_min:.2f} min)"
        )


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _resolve_dtype(dtype_arg: str, device: torch.device, dry: bool) -> torch.dtype:
    if dtype_arg == "auto":
        if dry or device.type == "cpu":
            return torch.float32
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.bfloat16
    key = dtype_arg.strip().lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype {dtype_arg!r}; expected one of {list(DTYPE_MAP)}")
    return DTYPE_MAP[key]


def _parse_phases(raw: Sequence[str] | None) -> list[str]:
    if not raw:
        return list(CANONICAL_PHASES)
    tokens: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip().lower()
            if p:
                tokens.append(p)
    if not tokens or "all" in tokens:
        return list(CANONICAL_PHASES)
    out: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        if t not in PHASE_ALIASES:
            raise ValueError(f"Unknown phase {t!r}; allowed: all, {sorted(PHASE_ALIASES)}")
        c = PHASE_ALIASES[t]
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_item(path: Path, payload: dict[str, Any], out_dir: Path, s3_sync_prefix: str | None) -> None:
    atomic_write_json(path, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)


# ---------------------------------------------------------------------------
# Dry & Real Model Loaders (Zero Network under --dry!)
# ---------------------------------------------------------------------------

def _build_dry_tinylm(tag: str, n_layers: int = 4, d_model: int = 32, n_heads: int = 4) -> TinyCompilerLM:
    cfg = CompilerConfig(
        n_layers=n_layers,
        hidden_size=d_model,
        n_heads=n_heads,
        head_dim=d_model // n_heads,
        ffn_size=d_model * 2,
        vocab_size=64,
        max_seq_len=128,
        rope_theta=10000.0,
    )
    seed = derive_seed(f"exp17a_dry_tinylm::{tag}") % (2**31 - 1)
    return TinyCompilerLM(cfg, init_seed=int(seed)).eval()


def _build_dry_qwen3_slice(compute_dtype: torch.dtype = torch.float32, mode: str = "pretrained") -> FrozenHFSlice:
    from transformers import Qwen3MoeConfig, Qwen3MoeModel

    torch.manual_seed(17101)
    cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
    )
    m = Qwen3MoeModel(cfg).eval()
    return FrozenHFSlice.from_hf_model(m, 0, 3, compute_dtype=compute_dtype, mode=mode, zero_mlp=True)


def _load_s3_compiler_lm(
    ckpt_dir: Path,
    s3_urls: Sequence[str],
    *,
    device: torch.device,
    dry: bool,
    dry_tag: str,
) -> TinyCompilerLM:
    """Load a real trained ``TinyCompilerLM`` checkpoint from local cache or S3.

    In live mode (``dry=False``), tries each candidate S3 URL in order and FAILS LOUDLY
    if none exist — never silently substituting a random-init model.
    """
    if dry:
        return _build_dry_tinylm(dry_tag, n_layers=4, d_model=32, n_heads=4).to(device).eval()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    found_path: Path | None = None
    errors: list[str] = []
    for url in s3_urls:
        fname = url.rstrip("/").split("/")[-1]
        local_path = ckpt_dir / fname
        if local_path.is_file() and local_path.stat().st_size > 0:
            found_path = local_path
            break
        tmp_path = ckpt_dir / f".{fname}.tmp"
        try:
            proc = subprocess.run(
                ["aws", "s3", "cp", str(url), str(tmp_path), "--region", "us-east-1", "--only-show-errors"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                tmp_path.replace(local_path)
                found_path = local_path
                break
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            errors.append(f"{url}: rc={proc.returncode} {proc.stderr.strip()}")
        except FileNotFoundError as exc:
            errors.append(f"{url}: {exc}")

    if found_path is None:
        raise FileNotFoundError(
            f"Could not load real trained TinyCompilerLM checkpoint for {dry_tag!r} "
            f"from {ckpt_dir} or S3 candidates {list(s3_urls)}; errors={errors}"
        )

    payload = torch.load(found_path, map_location="cpu", weights_only=False)
    cfg_dict = payload.get("cfg") or payload.get("config")
    sd = payload.get("state_dict") or payload.get("model_state_dict")
    if cfg_dict is None or sd is None:
        raise RuntimeError(
            f"Invalid TinyCompilerLM checkpoint at {found_path}: missing cfg/state_dict keys ({list(payload.keys())})"
        )
    cfg = CompilerConfig(**cfg_dict)
    lm = TinyCompilerLM(cfg, init_seed=int(payload.get("seed", 42)))
    lm.load_state_dict(sd)
    return lm.to(device).eval()


def _build_dry_qwen2_slice(compute_dtype: torch.dtype = torch.float32) -> FrozenHFSlice:
    from transformers import Qwen2Config, Qwen2Model

    torch.manual_seed(17102)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    m = Qwen2Model(cfg).eval()
    return FrozenHFSlice.from_hf_model(m, 0, 3, compute_dtype=compute_dtype, zero_mlp=True)


def _build_dry_olmoe_slice(compute_dtype: torch.dtype = torch.float32) -> FrozenHFSlice:
    from transformers import OlmoeConfig, OlmoeModel

    torch.manual_seed(17103)
    cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
    )
    m = OlmoeModel(cfg).eval()
    return FrozenHFSlice.from_hf_model(m, 0, 3, compute_dtype=compute_dtype, zero_mlp=True)


def _build_dry_musicgen_slice(compute_dtype: torch.dtype = torch.float32) -> tuple[FrozenMusicgenAttnSlice, dict[str, Any]]:
    from transformers import MusicgenDecoderConfig
    from transformers.models.musicgen.modeling_musicgen import MusicgenDecoder

    torch.manual_seed(17104)
    cfg = MusicgenDecoderConfig(
        vocab_size=64,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_codebooks=4,
        pad_token_id=0,
        bos_token_id=0,
    )
    dec = MusicgenDecoder(cfg).eval()
    probe = probe_musicgen_audio_heads(dec, device="cpu", batch_size=2, repeat_len=8, seed=17550)
    sl = FrozenMusicgenAttnSlice.from_musicgen_decoder(dec, 0, 3, compute_dtype=compute_dtype)
    return sl, probe


def _load_genesis_slice_or_lm(
    universe: str,
    tokens_m: int,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    compute_dtype: torch.dtype,
    device: torch.device,
    dry: bool,
    mode: str = "pretrained",
    return_lm: bool = False,
) -> Any:
    if dry:
        lm = _build_dry_tinylm(f"{universe}_{tokens_m}M", n_layers=4, d_model=32, n_heads=4)
    else:
        ckpt_path = ensure_checkpoint_local(ckpt_dir, universe, tokens_m, s3_ckpt_prefix=s3_ckpt_prefix)
        lm, _ = load_genesis_lm(ckpt_path, device="cpu")
    if return_lm:
        return lm.to(device=device)
    sl = make_genesis_attn_slice(lm, start=0, end=len(lm.layers), mode=mode, compute_dtype=compute_dtype)
    del lm
    return sl.to(device=device).eval()


def _load_hf_selective_slice(
    repo_id: str,
    start: int,
    end: int,
    *,
    compute_dtype: torch.dtype,
    device: torch.device,
    mode: str = "pretrained",
    zero_mlp: bool = True,
) -> FrozenHFSlice:
    sl = FrozenHFSlice.from_pretrained_selective(
        repo_id,
        start=start,
        end=end,
        compute_dtype=compute_dtype,
        mode=mode,
        zero_mlp=zero_mlp,
        device=device,
    )
    return sl.eval()


def _fit_and_eval_adapter(
    backbone: nn.Module,
    task: Any,
    *,
    eval_task: Any | None = None,
    device: torch.device,
    train_steps: int,
    batch_size: int,
    lr: float = 1e-2,
    train_length: int = 16,
    eval_lengths: tuple[int, ...] = (16, 32, 64),
    eval_batches: int = 16,
    pre_readout_rmsnorm: bool = True,
    use_rms_matcher: bool = True,
    beta: float | None = None,
    beta_heads: Sequence[tuple[int, int]] | None = None,
    seed: int = 17000,
    eval_tag: str | None = None,
    dry: bool = False,
) -> tuple[LinearTransferModel, dict[str, Any]]:
    """Train matched ``LinearTransferModel`` (optionally under ``BetaScalingContext``) & eval."""
    eval_t = task if eval_task is None else eval_task
    eff_eval_tag = f"exp17a_eval_{seed}" if eval_tag is None else str(eval_tag)
    stats_matcher = ScalarRMSMatcher(1.0) if use_rms_matcher else None
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=int(task.input_dim),
        output_dim=int(task.output_dim),
        loss_kind=str(getattr(task, "loss_kind", "mse")),
        stats_matcher=stats_matcher,
        init_seed=int(seed),
        pre_readout_rmsnorm=bool(pre_readout_rmsnorm),
    ).to(device)

    eff_steps = min(train_steps, 6) if dry else int(train_steps)
    eff_bs = min(batch_size, 8) if dry else int(batch_size)
    eff_train_len = min(train_length, 8) if dry else int(train_length)
    eff_eval_lens = (8, 12, 16) if dry else tuple(eval_lengths)
    eff_eval_samples = (eff_bs * 2) if dry else (eff_bs * max(1, eval_batches))

    cfg = TrainConfig(
        seed=int(seed),
        total_steps=eff_steps,
        batch_size=eff_bs,
        lr=float(lr),
        warmup_steps=max(1, min(50, eff_steps // 10)),
        grad_clip=1.0,
        train_min_len=eff_train_len,
        train_max_len=eff_train_len,
        eval_lengths=eff_eval_lens,
        eval_every=max(eff_steps + 1, 10000),
        eval_samples_per_length=eff_eval_samples,
        eval_batch_size=eff_bs,
        log_every=max(1, min(eff_steps, 50)),
        loss_kind=str(getattr(task, "loss_kind", "mse")),
    )

    beta_stats: dict[str, Any] = {}
    if beta is not None:
        with BetaScalingContext(model, beta=float(beta), target_heads=beta_heads, record_stats=False):
            train_res = train_transfer(model, task, cfg, device=device, verbose=False)
        with BetaScalingContext(model, beta=float(beta), target_heads=beta_heads, record_stats=True) as bctx:
            eval_map = evaluate_lengths(
                model,
                eval_t,
                lengths=eff_eval_lens,
                batch_size=eff_bs,
                samples_per_length=eff_eval_samples,
                device=device,
                eval_tag=eff_eval_tag,
            )
            beta_stats = bctx.get_stats_summary()
    else:
        train_res = train_transfer(model, task, cfg, device=device, verbose=False)
        eval_map = evaluate_lengths(
            model,
            eval_t,
            lengths=eff_eval_lens,
            batch_size=eff_bs,
            samples_per_length=eff_eval_samples,
            device=device,
            eval_tag=eff_eval_tag,
        )

    tlog = train_res.get("train_log")
    if isinstance(tlog, list) and tlog and isinstance(tlog[-1], dict) and "loss" in tlog[-1]:
        train_final_loss = float(tlog[-1]["loss"])
    else:
        train_final_loss = float(train_res.get("final_loss", 0.0))

    # Normalize length keys to canonical (16, 32, 64) even when dry runs shorter lengths
    lens_sorted = sorted(int(k) for k in eval_map.keys())
    e16 = float(eval_map[str(lens_sorted[0])])
    e32 = float(eval_map[str(lens_sorted[min(1, len(lens_sorted) - 1)])])
    e64 = float(eval_map[str(lens_sorted[-1])])
    return model, {
        "eval_l16": e16,
        "eval_l32": e32,
        "eval_l64": e64,
        "raw_eval": {str(k): float(v) for k, v in eval_map.items()},
        "train_final_loss": train_final_loss,
        "beta_stats": beta_stats,
    }


_CRYSTAL_ANCHOR_IDS: frozenset[str] = frozenset(
    {
        "anchor_feynman_v2",
        "anchor_qwen3_30b",
        "anchor_qwen25_7b",
        "anchor_olmoe_1b_7b",
        "anchor_ar_assoc_d512",
    }
)
_AUROC_METRIC_KEYS: tuple[str, ...] = (
    "phi_platonic",
    "phi_kcomp",
    "phi_wang_unsigned",
    "tau_k_max",
    "phi_bento_single_head",
    "max_abs_ov_id",
)


def _compute_17a1_auroc_tables(
    rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute backwards-compatible labeled-subset AUROC (explicitly logging drops)
    AND zero-drop all-checkpoint AUROC (``auroc_baselines_all95``).
    """
    n_total = len(rows)
    auroc_baselines: dict[str, Any] = {}
    auroc_baselines_all95: dict[str, Any] = {}
    for mk in _AUROC_METRIC_KEYS:
        sc_std: list[float] = []
        lb_std: list[int] = []
        sc_all: list[float] = []
        lb_all: list[int] = []
        for r in rows:
            is_crystal = (
                (not r["is_null"])
                and (
                    (r.get("c1a_l64") is not None and float(r["c1a_l64"]) < 0.35)
                    or (r.get("c2_l64") is not None and float(r["c2_l64"]) < 0.35)
                    or r["ckpt_id"] in _CRYSTAL_ANCHOR_IDS
                )
            )
            val = float(r.get(mk, 0.0))
            if is_crystal:
                sc_std.append(val)
                lb_std.append(1)
                sc_all.append(val)
                lb_all.append(1)
            elif r["is_null"]:
                sc_std.append(val)
                lb_std.append(0)
                sc_all.append(val)
                lb_all.append(0)
            else:
                sc_all.append(val)
                lb_all.append(0)

        std_res = compute_auroc_and_mann_whitney(sc_std, lb_std)
        std_res["n_total"] = int(n_total)
        std_res["n_dropped"] = int(n_total - (std_res["n_pos"] + std_res["n_neg"]))
        auroc_baselines[mk] = std_res

        all_res = compute_auroc_and_mann_whitney(sc_all, lb_all)
        all_res["n_total"] = int(n_total)
        all_res["n_dropped"] = int(n_total - (all_res["n_pos"] + all_res["n_neg"]))
        if all_res["n_dropped"] != 0:
            raise RuntimeError(
                f"auroc_baselines_all95 dropped {all_res['n_dropped']} checkpoints for {mk}"
            )
        auroc_baselines_all95[mk] = all_res

    return auroc_baselines, auroc_baselines_all95


# ---------------------------------------------------------------------------
# Phase 1: 17A.1 — Exact 2D (Phi_Platonic, beta_eff) Phase Diagram
# ---------------------------------------------------------------------------

def run_phase_17a1(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    stage0: bool,
    dry: bool,
    resume: bool,
    include_musicgen: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "17a1_phase_diagram"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17A] Skipping completed phase {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    hist_metrics = load_historical_exp16_metrics(allow_s3_fallback=(not dry))

    # Build manifest for dry / stage0 / full
    manifest: list[dict[str, Any]] = []
    if dry:
        manifest = [
            dict(ANCHOR_5_SPEC[4]),     # anchor_feynman_v2
            dict(ROW_SHUFFLE_5_SPEC[4]),  # rowshuffle_feynman_v2
            dict(GENESIS_27_SPEC[26]),  # genesis_english_1000M
            dict(GENESIS_27_SPEC[17]),  # genesis_proteins_1000M
            dict(GENESIS_27_SPEC[8]),   # genesis_integers_1000M
            dict(GENESIS_27_SPEC[18]),  # genesis_english_0M
            dict(PYTHIA_58_SPEC[9]),    # pythia_70m_step143000
        ]
    elif stage0:
        spec_by_id = {
            s["ckpt_id"]: dict(s)
            for s in (*GENESIS_27_SPEC, *PYTHIA_58_SPEC, *ANCHOR_5_SPEC, *ROW_SHUFFLE_5_SPEC)
        }
        for cid in (
            "anchor_feynman_v2",
            "rowshuffle_feynman_v2",
            "genesis_english_1000M",
            "genesis_proteins_1000M",
            "genesis_integers_1000M",
            "genesis_english_0M",
            "pythia_410m_step0",
            "pythia_410m_step143000",
        ):
            manifest.append(spec_by_id[cid])
    else:
        manifest = [dict(s) for s in (*GENESIS_27_SPEC, *PYTHIA_58_SPEC, *ANCHOR_5_SPEC, *ROW_SHUFFLE_5_SPEC)]

    if include_musicgen:
        manifest.append(
            {
                "ckpt_id": "anchor_musicgen_medium",
                "family": "musicgen",
                "universe": "audio_encodec",
                "scale": "1.5b",
                "repo_id": "facebook/musicgen-medium",
                "tokens_m": 20_000.0,
                "is_null": False,
            }
        )

    empirical_anchor_ids = {
        "anchor_feynman_v2",
        "genesis_english_1000M",
        "genesis_proteins_1000M",
        "genesis_integers_1000M",
        "anchor_qwen3_30b",
        "anchor_qwen25_7b",
        "anchor_olmoe_1b_7b",
        "pythia_410m_step143000",
        "pythia_2.8b_step143000",
        "pythia_6.9b_step143000",
    }

    rows: list[dict[str, Any]] = []
    for spec in manifest:
        cid = str(spec["ckpt_id"])
        item_path = items_dir / f"{cid}.json"
        if resume and is_valid_json(item_path):
            rows.append(_load_json(item_path))
            continue

        _check_watchdog(t_start, max_minutes, f"17a1:{cid}")
        print(f"[Exp17A 17a1] Processing {cid} ...", flush=True)

        fam = spec["family"]
        model_obj: nn.Module | None = None
        evict_repo: str | None = None
        try:
            if fam == "feynman_v2":
                model_obj = build_feynman_v2_operator(
                    d_model=64 if dry else 256,
                    n_layers=4,
                    n_heads=8,
                    head_dim=8 if dry else 32,
                    compute_dtype=torch.float32,
                )
            elif fam == "genesis":
                model_obj = _load_genesis_slice_or_lm(
                    spec["universe"],
                    int(spec["tokens_m"]),
                    ckpt_dir=ckpt_dir,
                    s3_ckpt_prefix=s3_ckpt_prefix,
                    compute_dtype=torch.float32,
                    device=torch.device("cpu"),
                    dry=dry,
                )
            elif fam == "pythia":
                if dry:
                    model_obj = _build_dry_gptneox(spec["scale"], spec["step_str"])
                else:
                    from transformers import AutoModel

                    dtype_kw = _transformers_dtype_kwarg(compute_dtype)
                    model_obj = AutoModel.from_pretrained(
                        spec["repo_id"],
                        revision=spec["step_str"],
                        use_safetensors=bool(spec["use_safetensors"]),
                        low_cpu_mem_usage=True,
                        **dtype_kw,
                    ).eval()
                    if spec["scale"] in ("1b", "2.8b", "6.9b", "12b") and not no_evict:
                        evict_repo = spec["repo_id"]
            elif fam == "qwen3_moe":
                model_obj = _build_dry_qwen3_slice() if dry else _load_hf_selective_slice(
                    spec["repo_id"], *spec["slice_bounds"], compute_dtype=compute_dtype, device=torch.device("cpu")
                )
                if not dry and not no_evict:
                    evict_repo = spec["repo_id"]
            elif fam == "qwen2":
                model_obj = _build_dry_qwen2_slice() if dry else _load_hf_selective_slice(
                    spec["repo_id"], *spec["slice_bounds"], compute_dtype=compute_dtype, device=torch.device("cpu")
                )
                if not dry and not no_evict:
                    evict_repo = spec["repo_id"]
            elif fam == "olmoe":
                model_obj = _build_dry_olmoe_slice() if dry else _load_hf_selective_slice(
                    spec["repo_id"], *spec["slice_bounds"], compute_dtype=compute_dtype, device=torch.device("cpu")
                )
                if not dry and not no_evict:
                    evict_repo = spec["repo_id"]
            elif fam == "tinylm_compiler":
                model_obj = _load_s3_compiler_lm(
                    ckpt_dir,
                    (
                        "s3://pg-lineage-769063704696/exp12-platonic-ops/out/ckpts/exp12a_ar_assoc_d512.pt",
                        "s3://pg-lineage-769063704696/exp11b-compiler-v2/out/ckpts/compiler_ar_assoc_d512.pt",
                    ),
                    device=torch.device("cpu"),
                    dry=dry,
                    dry_tag="ar_assoc_d512",
                )
            elif fam == "musicgen":
                if dry:
                    model_obj, _ = _build_dry_musicgen_slice(compute_dtype=torch.float32)
                else:
                    model_obj, _ = FrozenMusicgenAttnSlice.from_pretrained(
                        spec["repo_id"], compute_dtype=compute_dtype, auto_select_slice=True, probe_device=device
                    )
                    if not no_evict:
                        evict_repo = spec["repo_id"]
            elif fam == "row_shuffle":
                src_id = spec["source_ckpt_id"]
                if src_id == "anchor_feynman_v2":
                    base_op = build_feynman_v2_operator(
                        d_model=64 if dry else 256,
                        n_layers=4,
                        n_heads=8,
                        head_dim=8 if dry else 32,
                        compute_dtype=torch.float32,
                    )
                    model_obj = build_row_shuffle_feynman_v2(base_op, seed=43)
                elif src_id.startswith("genesis_"):
                    _, u_s, m_s = src_id.split("_")
                    model_obj = _load_genesis_slice_or_lm(
                        u_s,
                        int(m_s.replace("M", "")),
                        ckpt_dir=ckpt_dir,
                        s3_ckpt_prefix=s3_ckpt_prefix,
                        compute_dtype=torch.float32,
                        device=torch.device("cpu"),
                        dry=dry,
                        mode="row_shuffle",
                    )
                elif src_id == "anchor_qwen3_30b":
                    model_obj = _build_dry_qwen3_slice(mode="row_shuffle") if dry else _load_hf_selective_slice(
                        "Qwen/Qwen3-30B-A3B", 16, 23, compute_dtype=compute_dtype, device=torch.device("cpu"), mode="row_shuffle"
                    )
                    if not dry and not no_evict:
                        evict_repo = "Qwen/Qwen3-30B-A3B"
                elif src_id.startswith("pythia_"):
                    _, sc_s, st_s = src_id.split("_")
                    if dry:
                        base_m = _build_dry_gptneox(sc_s, st_s)
                        model_obj = FrozenHFSlice.from_hf_model(base_m, 0, len(base_m.layers) - 1, compute_dtype=torch.float32, mode="row_shuffle", zero_mlp=True)
                    else:
                        from transformers import AutoModel

                        dtype_kw = _transformers_dtype_kwarg(compute_dtype)
                        base_m = AutoModel.from_pretrained(
                            PYTHIA_SCALES[sc_s]["repo_id"],
                            revision=st_s,
                            use_safetensors=bool(PYTHIA_SCALES[sc_s]["use_safetensors"]),
                            low_cpu_mem_usage=True,
                            **dtype_kw,
                        ).eval()
                        model_obj = FrozenHFSlice.from_hf_model(
                            base_m, 0, len(base_m.layers) - 1, compute_dtype=compute_dtype, mode="row_shuffle", zero_mlp=True
                        )
                        del base_m
                        if sc_s in ("1b", "2.8b", "6.9b", "12b") and not no_evict:
                            evict_repo = PYTHIA_SCALES[sc_s]["repo_id"]
                else:
                    raise ValueError(f"Unsupported row_shuffle source: {src_id}")
            else:
                raise ValueError(f"Unknown 17a1 family: {fam}")

            assert model_obj is not None
            # Measure empirical logit RMS FIRST (while model_obj layers are intact)
            emp_rms: float | None = None
            if cid in empirical_anchor_ids:
                emp_stats = measure_empirical_logit_rms(
                    model_obj,
                    batch_size=4 if dry else 8,
                    seq_len=16 if dry else 64,
                    device="cpu",
                    seed=17009,
                )
                emp_rms = float(emp_stats["mean_logit_rms"])

            # Stream compact Wilson factors (releasing source layers progressively), then FREE model_obj
            # immediately BEFORE running the vectorized BLAS Wilson loop!
            factors, rec_gpu = extract_wilson_factors_streaming(
                model_obj,
                seq_len=16 if dry else 64,
                seed=17001,
                release_layers=True,
            )
            del model_obj
            model_obj = None
            _cleanup_mem()

            phi_res = compute_phi_platonic_from_factors(
                factors,
                work_device=(device if (rec_gpu and device.type == "cuda") else torch.device("cpu")),
                use_gpu_blas=rec_gpu,
                release_factors=True,
            )
            del factors

            hm = hist_metrics.get(cid, {})
            c1a_v = hm.get("c1a_l64")
            c2_v = hm.get("c2_l64")
            p2_v = hm.get("p2_l64")
            if cid == "anchor_feynman_v2":
                c1a_v, c2_v, p2_v = 0.08, 0.05, 0.25
            regime = classify_phase_regime(
                phi_res["phi_platonic"],
                phi_res["beta_eff"],
                c1a_l64=c1a_v,
                c2_l64=c2_v,
                is_null=bool(spec.get("is_null", False)),
            )

            row: dict[str, Any] = {
                "ckpt_id": cid,
                "family": fam,
                "universe": str(spec["universe"]),
                "scale": str(spec["scale"]),
                "tokens_m": float(spec.get("tokens_m", 0.0)),
                "step": spec.get("step"),
                "is_null": bool(spec.get("is_null", False)),
                "phi_platonic": float(phi_res["phi_platonic"]),
                "phi_kcomp": float(phi_res["phi_kcomp"]),
                "phi_raw": float(phi_res["phi_raw"]),
                "phi_top4": float(phi_res["phi_top4"]),
                "phi_adjacent": float(phi_res["phi_adjacent"]),
                "phi_cos_weighted": float(phi_res["phi_cos_weighted"]),
                "phi_wang_unsigned": float(phi_res.get("phi_wang_unsigned", 0.0)),
                "tau_k_max": float(phi_res.get("tau_k_max", 0.0)),
                "phi_bento_single_head": float(phi_res.get("phi_bento_single_head", 0.0)),
                "phi_bento_signed_max": float(phi_res.get("phi_bento_signed_max", 0.0)),
                "max_abs_ov_id": float(phi_res.get("max_abs_ov_id", 0.0)),
                "beta_eff": float(phi_res["beta_eff"]),
                "beta_top1": float(phi_res["beta_top1"]),
                "beta_comp": float(phi_res["beta_comp"]),
                "beta_med": float(phi_res["beta_med"]),
                "empirical_logit_rms": emp_rms,
                "p_prev_max": float(phi_res["p_prev_max"]),
                "best_pair": phi_res["best_pair"],
                "c1a_l64": c1a_v,
                "c2_l64": c2_v,
                "p2_l64": p2_v,
                "regime": regime,
            }
            _save_item(item_path, row, out_dir, s3_sync_prefix)
            rows.append(row)
        finally:
            if model_obj is not None:
                del model_obj
            _cleanup_mem()
            if evict_repo is not None:
                evict_hf_model_cache(evict_repo)

    # Aggregate statistics & head-to-head competitor AUROC table (Wang 2608.22007, Bento 2611.12206, |OV_id|)
    by_id = {r["ckpt_id"]: r for r in rows}
    auroc_baselines, auroc_baselines_all95 = _compute_17a1_auroc_tables(rows)
    auroc_stats = auroc_baselines["phi_platonic"]

    # Empirical vs weight-only beta Spearman correlation
    emp_pairs = [(r["beta_eff"], r["empirical_logit_rms"]) for r in rows if r.get("empirical_logit_rms") is not None]
    spearman_rho: float | None = None
    if len(emp_pairs) >= 3:
        try:
            from scipy.stats import spearmanr
            rho_val = spearmanr([p[0] for p in emp_pairs], [p[1] for p in emp_pairs]).statistic
            spearman_rho = None if not math.isfinite(float(rho_val)) else float(rho_val)
        except Exception:
            spearman_rho = None

    fv2_phi = by_id.get("anchor_feynman_v2", {}).get("phi_platonic")
    int_phi = by_id.get("genesis_integers_1000M", {}).get("phi_platonic")
    prot_beta = by_id.get("genesis_proteins_1000M", {}).get("beta_eff")
    eng_beta = by_id.get("genesis_english_1000M", {}).get("beta_eff")
    beta_ratio = (
        float(prot_beta / max(eng_beta, 1e-12))
        if (prot_beta is not None and eng_beta is not None and eng_beta > 0)
        else None
    )
    rs_max = max((r["phi_platonic"] for r in rows if r["family"] == "row_shuffle"), default=0.0)

    payload: dict[str, Any] = {
        "phase": phase_name,
        "dry": bool(dry),
        "stage0": bool(stage0),
        "n_checkpoints": len(rows),
        "auroc": auroc_stats,
        "auroc_baselines": auroc_baselines,
        "auroc_baselines_all95": auroc_baselines_all95,
        "auroc_baselines_with_integers_neg": auroc_baselines,
        "empirical_beta_spearman_rho": spearman_rho,
        "feynman_v2_phi": fv2_phi,
        "integers_1000m_phi": int_phi,
        "rowshuffle_max_phi": float(rs_max),
        "proteins_to_english_beta_ratio": beta_ratio,
        "verdict": {
            "feynman_unity_ok": (fv2_phi is not None and abs(float(fv2_phi) - 1.0) < 1e-4),
            "rowshuffle_null_ok": (rs_max < 0.08),
            "auroc_pass": (auroc_stats["auroc"] >= 0.95),
            "beta_separation_pass": (beta_ratio is not None and beta_ratio >= 1.5),
        },
        "rows": rows,
    }
    _save_item(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 2: 17A.2 — Beta-Thermometer Unlock + C2 Knockout + Reverse Stitch
# ---------------------------------------------------------------------------

def run_phase_17a2(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    n_perm: int,
    stage0: bool,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "17a2_beta_unlock"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17A] Skipping completed phase {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir = out_dir / phase_name / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)

    prot_slice = _load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry,
    )
    eng_slice = _load_genesis_slice_or_lm(
        "english", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry,
    )
    prot_rs_slice = _load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry, mode="row_shuffle",
    )

    top8_heads = (
        [(1, 0), (2, 1)] if dry else list(PROTEINS_TOP8_IND_HEADS)
    )

    # Part A: Proteins 1000M cooling grid
    if dry:
        betas_prot = (0.25, 1.0)
        scopes_prot = ("top8_ind_L6_8", "all_L0_11")
        rms_opts = (True,)
        betas_eng = (1.0, 2.0)
    elif stage0:
        betas_prot = (0.1, 0.25, 1.0)
        scopes_prot = ("top8_ind_L6_8",)
        rms_opts = (True,)
        betas_eng = (1.0, 4.0)
    else:
        betas_prot = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
        scopes_prot = ("top8_ind_L6_8", "all_L0_11")
        rms_opts = (False, True)
        betas_eng = (0.25, 0.5, 1.0, 2.0, 4.0)

    eff_steps = 600 if stage0 else train_steps
    cells: list[dict[str, Any]] = []
    best_cell: dict[str, Any] | None = None
    best_prot_model: LinearTransferModel | None = None

    for scope in scopes_prot:
        heads_arg = top8_heads if scope == "top8_ind_L6_8" else None
        for pre_rms in rms_opts:
            for beta in betas_prot:
                cell_id = f"proteins_c1a_b{beta}_s{scope}_rms{int(pre_rms)}"
                cpath = items_dir / f"{cell_id}.json"
                if resume and is_valid_json(cpath):
                    rec = _load_json(cpath)
                else:
                    _check_watchdog(t_start, max_minutes, f"17a2:{cell_id}")
                    mod, ev = _fit_and_eval_adapter(
                        prot_slice,
                        c1a_task,
                        device=device,
                        train_steps=eff_steps,
                        batch_size=batch_size,
                        lr=1e-2,
                        pre_readout_rmsnorm=pre_rms,
                        beta=beta,
                        beta_heads=heads_arg,
                        seed=derive_seed(f"exp17a2::{cell_id}") % (2**31 - 1),
                        dry=dry,
                    )
                    rec = {
                        "cell_id": cell_id,
                        "model_id": "proteins_1000M",
                        "task": "c1a",
                        "beta": float(beta),
                        "scope": scope,
                        "pre_readout_rmsnorm": bool(pre_rms),
                        "is_row_shuffle": False,
                        "eval_l16": ev["eval_l16"],
                        "eval_l32": ev["eval_l32"],
                        "eval_l64": ev["eval_l64"],
                        "mean_logit_rms": float(ev["beta_stats"].get("mean_logit_rms", 0.0)),
                        "mean_attn_entropy": float(ev["beta_stats"].get("mean_attn_entropy", 0.0)),
                    }
                    _save_item(cpath, rec, out_dir, s3_sync_prefix)
                    if best_cell is None or rec["eval_l64"] < best_cell["eval_l64"]:
                        best_prot_model = mod
                cells.append(rec)
                if best_cell is None or rec["eval_l64"] < best_cell["eval_l64"]:
                    best_cell = rec

    assert best_cell is not None
    beta_star = float(best_cell["beta"])
    scope_star = str(best_cell["scope"])
    pre_rms_star = bool(best_cell["pre_readout_rmsnorm"])
    heads_star = top8_heads if scope_star == "top8_ind_L6_8" else None

    # Save best cooled Proteins adapter checkpoint if newly trained (including stats_matcher!)
    best_adapter_path = adapters_dir / "proteins_best_beta_c1a.pt"
    if best_prot_model is not None:
        torch.save(
            {
                "beta_star": beta_star,
                "scope_star": scope_star,
                "pre_readout_rmsnorm_star": pre_rms_star,
                "input_enc": best_prot_model.input_enc.state_dict(),
                "decoder": best_prot_model.decoder.state_dict(),
                "stats_matcher": (
                    best_prot_model.stats_matcher.state_dict()
                    if best_prot_model.stats_matcher is not None
                    else None
                ),
            },
            best_adapter_path,
        )

    # RowShuffle(Proteins 1000M) null at best (beta*, scope*, pre_rms*)
    rs_cell_id = f"rowshuffle_proteins_c1a_b{beta_star}_s{scope_star}_rms{int(pre_rms_star)}"
    rs_path = items_dir / f"{rs_cell_id}.json"
    if resume and is_valid_json(rs_path):
        rs_rec = _load_json(rs_path)
    else:
        _, ev_rs = _fit_and_eval_adapter(
            prot_rs_slice, c1a_task, device=device, train_steps=eff_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=pre_rms_star, beta=beta_star, beta_heads=heads_star, seed=17211, dry=dry,
        )
        rs_rec = {
            "cell_id": rs_cell_id,
            "model_id": "rowshuffle_proteins_1000M",
            "task": "c1a",
            "beta": beta_star,
            "scope": scope_star,
            "pre_readout_rmsnorm": pre_rms_star,
            "is_row_shuffle": True,
            "eval_l16": ev_rs["eval_l16"],
            "eval_l32": ev_rs["eval_l32"],
            "eval_l64": ev_rs["eval_l64"],
            "mean_logit_rms": float(ev_rs["beta_stats"].get("mean_logit_rms", 0.0)),
            "mean_attn_entropy": float(ev_rs["beta_stats"].get("mean_attn_entropy", 0.0)),
        }
        _save_item(rs_path, rs_rec, out_dir, s3_sync_prefix)
    cells.append(rs_rec)

    # Proteins 1000M C2 evaluated at best (beta*, scope*, pre_rms*)
    prot_c2_id = f"proteins_c2_b{beta_star}_s{scope_star}_rms{int(pre_rms_star)}"
    prot_c2_path = items_dir / f"{prot_c2_id}.json"
    if resume and is_valid_json(prot_c2_path):
        prot_c2_rec = _load_json(prot_c2_path)
    else:
        _check_watchdog(t_start, max_minutes, f"17a2:{prot_c2_id}")
        _, ev_pc2 = _fit_and_eval_adapter(
            prot_slice, c2_task, device=device, train_steps=eff_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=pre_rms_star, beta=beta_star, beta_heads=heads_star, seed=17212, dry=dry,
        )
        prot_c2_rec = {
            "cell_id": prot_c2_id,
            "model_id": "proteins_1000M",
            "task": "c2",
            "beta": beta_star,
            "scope": scope_star,
            "pre_readout_rmsnorm": pre_rms_star,
            "is_row_shuffle": False,
            "eval_l16": ev_pc2["eval_l16"],
            "eval_l32": ev_pc2["eval_l32"],
            "eval_l64": ev_pc2["eval_l64"],
            "mean_logit_rms": float(ev_pc2["beta_stats"].get("mean_logit_rms", 0.0)),
            "mean_attn_entropy": float(ev_pc2["beta_stats"].get("mean_attn_entropy", 0.0)),
        }
        _save_item(prot_c2_path, prot_c2_rec, out_dir, s3_sync_prefix)

    # English reverse heating sweep (C1a & C2)
    eng_cells: list[dict[str, Any]] = []
    for beta in betas_eng:
        for tk_name, tk_obj in (("c1a", c1a_task), ("c2", c2_task)):
            cid = f"english_{tk_name}_b{beta}"
            epath = items_dir / f"{cid}.json"
            if resume and is_valid_json(epath):
                erec = _load_json(epath)
            else:
                _, ev_e = _fit_and_eval_adapter(
                    eng_slice, tk_obj, device=device, train_steps=eff_steps, batch_size=batch_size,
                    lr=1e-2, beta=beta, beta_heads=None, seed=derive_seed(f"exp17a2::{cid}") % (2**31 - 1), dry=dry,
                )
                erec = {
                    "cell_id": cid,
                    "model_id": "english_1000M",
                    "task": tk_name,
                    "beta": float(beta),
                    "scope": "all_L0_11",
                    "pre_readout_rmsnorm": True,
                    "is_row_shuffle": False,
                    "eval_l16": ev_e["eval_l16"],
                    "eval_l32": ev_e["eval_l32"],
                    "eval_l64": ev_e["eval_l64"],
                    "mean_logit_rms": float(ev_e["beta_stats"].get("mean_logit_rms", 0.0)),
                    "mean_attn_entropy": float(ev_e["beta_stats"].get("mean_attn_entropy", 0.0)),
                }
                _save_item(epath, erec, out_dir, s3_sync_prefix)
            eng_cells.append(erec)

    # Part B: Missing C2 Top-k Induction-Head Knockout (Proteins & English)
    knockouts: dict[str, Any] = {}
    for m_name, sl_obj in (("proteins_1000M", prot_slice), ("english_1000M", eng_slice)):
        kpath = items_dir / f"c2_knockout_{m_name}.json"
        if resume and is_valid_json(kpath):
            knockouts[m_name] = _load_json(kpath)
        else:
            _check_watchdog(t_start, max_minutes, f"17a2:knockout:{m_name}")
            c2_mod, _ = _fit_and_eval_adapter(
                sl_obj, c2_task, device=device, train_steps=eff_steps, batch_size=batch_size,
                lr=1e-2, seed=derive_seed(f"exp17a2_c2_ko::{m_name}") % (2**31 - 1), dry=dry,
            )
            hprobe = probe_heads_with_entropy(
                sl_obj, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24,
            )
            ko_res = run_c2_entropy_matched_knockout(
                c2_mod,
                hprobe,
                c2_task,
                k_values=(1, 2) if dry else (1, 2, 4, 8),
                n_random_draws=3 if dry else 10,
                eval_length=16 if dry else 64,
                eval_batches=2 if dry else 16,
                batch_size=min(batch_size, 8) if dry else batch_size,
                device=device,
            )
            _save_item(kpath, ko_res, out_dir, s3_sync_prefix)
            knockouts[m_name] = ko_res
            del c2_mod

    # Part C: Reverse Qwen3-30B <-> Proteins(beta*) Stitch on C1a vs uncooled beta=1.0
    rev_path = items_dir / "reverse_qwen3_proteins_stitch.json"
    if resume and is_valid_json(rev_path):
        rev_stitch = _load_json(rev_path)
    else:
        _check_watchdog(t_start, max_minutes, "17a2:reverse_stitch")
        q3_slice = (
            _build_dry_qwen3_slice(compute_dtype=torch.float32).to(device)
            if dry
            else _load_hf_selective_slice("Qwen/Qwen3-30B-A3B", 16, 23, compute_dtype=compute_dtype, device=device)
        )
        q3_probe = probe_heads_with_entropy(q3_slice, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        pr_probe = probe_heads_with_entropy(prot_slice, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        sp_q3 = int(select_airtight_split("qwen3_30b", q3_probe, q3_slice.layer_indices)["split_local"])
        sp_pr = int(select_airtight_split("proteins_1000M", pr_probe, prot_slice.layer_indices)["split_local"])

        q3_mod, _ = _fit_and_eval_adapter(
            q3_slice, c1a_task, device=device, train_steps=eff_steps, batch_size=batch_size, lr=1e-2, seed=17231, dry=dry
        )
        pr_uncooled, _ = _fit_and_eval_adapter(
            prot_slice, c1a_task, device=device, train_steps=eff_steps, batch_size=batch_size, lr=1e-2,
            pre_readout_rmsnorm=pre_rms_star, seed=17232, dry=dry,
        )
        if best_prot_model is not None:
            pr_cooled = best_prot_model
        elif best_adapter_path.is_file():
            ckpt_blob = torch.load(str(best_adapter_path), map_location=device, weights_only=False)
            stats_m = ScalarRMSMatcher(1.0) if ckpt_blob.get("stats_matcher") is not None else None
            pr_cooled = LinearTransferModel(
                backbone=prot_slice,
                input_dim=int(c1a_task.input_dim),
                output_dim=int(c1a_task.output_dim),
                loss_kind=str(getattr(c1a_task, "loss_kind", "mse")),
                stats_matcher=stats_m,
                pre_readout_rmsnorm=pre_rms_star,
            ).to(device)
            pr_cooled.input_enc.load_state_dict(ckpt_blob["input_enc"])
            pr_cooled.decoder.load_state_dict(ckpt_blob["decoder"])
            if stats_m is not None and ckpt_blob.get("stats_matcher") is not None:
                stats_m.load_state_dict(ckpt_blob["stats_matcher"])
            pr_cooled.eval()
        else:
            pr_cooled, _ = _fit_and_eval_adapter(
                prot_slice, c1a_task, device=device, train_steps=eff_steps, batch_size=batch_size, lr=1e-2,
                pre_readout_rmsnorm=pre_rms_star, beta=beta_star, beta_heads=heads_star, seed=17233, dry=dry,
            )

        st_uncooled = evaluate_airtight_stitch(
            q3_mod, pr_uncooled, c1a_task, sp_q3, sp_pr,
            cal_length=8 if dry else 16,
            test_length=16 if dry else 64,
            n_cal=16 if dry else 256,
            n_test=16 if dry else 256,
            n_perm=10 if dry else n_perm,
            device=device,
            batch_size=8 if dry else batch_size,
        )
        with BetaScalingContext(pr_cooled, beta=beta_star, target_heads=heads_star):
            st_cooled = evaluate_airtight_stitch(
                q3_mod, pr_cooled, c1a_task, sp_q3, sp_pr,
                cal_length=8 if dry else 16,
                test_length=16 if dry else 64,
                n_cal=16 if dry else 256,
                n_test=16 if dry else 256,
                n_perm=10 if dry else n_perm,
                device=device,
                batch_size=8 if dry else batch_size,
            )
        rev_stitch = {
            "beta_star": beta_star,
            "scope_star": scope_star,
            "pre_readout_rmsnorm_star": pre_rms_star,
            "split_qwen3": sp_q3,
            "split_proteins": sp_pr,
            "uncooled_beta1": st_uncooled,
            "cooled_beta_star": st_cooled,
        }
        _save_item(rev_path, rev_stitch, out_dir, s3_sync_prefix)
        del q3_slice, q3_mod, pr_uncooled, pr_cooled

    del prot_slice, eng_slice, prot_rs_slice
    _cleanup_mem()

    base_b1 = next(
        (
            c["eval_l64"]
            for c in cells
            if (not c["is_row_shuffle"])
            and c.get("scope") == scope_star
            and bool(c.get("pre_readout_rmsnorm", True)) == pre_rms_star
            and abs(float(c["beta"]) - 1.0) < 1e-6
        ),
        next(
            (c["eval_l64"] for c in cells if not c["is_row_shuffle"] and abs(float(c["beta"]) - 1.0) < 1e-6),
            1.0,
        ),
    )
    payload = {
        "phase": phase_name,
        "dry": bool(dry),
        "stage0": bool(stage0),
        "best_beta_star": beta_star,
        "best_scope_star": scope_star,
        "best_pre_readout_rmsnorm_star": pre_rms_star,
        "best_proteins_c1a_l64": float(best_cell["eval_l64"]),
        "baseline_proteins_beta1_c1a_l64": float(base_b1),
        "rowshuffle_cooled_c1a_l64": float(rs_rec["eval_l64"]),
        "proteins_c2_at_beta_star": prot_c2_rec,
        "proteins_cells": cells,
        "english_heating_cells": eng_cells,
        "c2_knockouts": knockouts,
        "reverse_stitch": rev_stitch,
        "verdict": {
            "unlock_pass": (float(best_cell["eval_l64"]) < 0.40 and float(rs_rec["eval_l64"]) > 0.90),
            "reverse_stitch_pass": bool(rev_stitch["cooled_beta_star"]["a_to_b"]["procrustes"]["airtight_pass"]),
        },
    }
    _save_item(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 3: 17A.3 — Two-Species Classification & Nilpotent Causal Floor
# ---------------------------------------------------------------------------

def run_phase_17a3(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    stage0: bool,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "17a3_two_species"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17A] Skipping completed phase {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    # 1. Analytical P2 baselines
    base_path = items_dir / "analytical_baselines.json"
    if resume and is_valid_json(base_path):
        baselines = _load_json(base_path)
    else:
        baselines = eval_p2_analytical_baselines(
            seed=17301,
            n_eval=16 if dry else 256,
            eval_lengths=(16, 32) if dry else (16, 32, 64),
        )
        _save_item(base_path, baselines, out_dir, s3_sync_prefix)

    # 2. Exact fp64 Nilpotent Causal Floor proof
    nilp_path = items_dir / "nilpotent_floor.json"
    if resume and is_valid_json(nilp_path):
        nilp_res = _load_json(nilp_path)
    else:
        nilp_res = verify_nilpotent_causal_floor(
            d=8,
            sigma=0.1,
            L=32 if dry else 64,
            n_trials=64 if dry else 2000,
            K_values=(1, 2, 4, 8) if dry else (1, 2, 3, 4, 6, 8, 12, 16),
            seed=17300,
        )
        _save_item(nilp_path, nilp_res, out_dir, s3_sync_prefix)

    # Read cooled Proteins beta* parameters from 17A.2 if available
    beta_star_17a3 = 0.25
    scope_star_17a3 = "top8_ind_L6_8"
    pre_rms_star_17a3 = True
    p2_path_17a3 = out_dir / "17a2_beta_unlock.json"
    if is_valid_json(p2_path_17a3):
        p2_j = _load_json(p2_path_17a3)
        beta_star_17a3 = float(p2_j.get("best_beta_star", 0.25))
        scope_star_17a3 = str(p2_j.get("best_scope_star", "top8_ind_L6_8"))
        pre_rms_star_17a3 = bool(p2_j.get("best_pre_readout_rmsnorm_star", True))
    prot_heads_17a3 = (
        ([(1, 0), (2, 1)] if dry else list(PROTEINS_TOP8_IND_HEADS))
        if scope_star_17a3 == "top8_ind_L6_8"
        else None
    )

    # 3. Model manifest for Ordered-P2 vs Shuffled-P2
    if dry:
        model_specs = [
            {"model_id": "genesis_english_10M", "kind": "genesis", "universe": "english", "tokens_m": 10, "is_null": False},
            {"model_id": "genesis_english_1000M", "kind": "genesis", "universe": "english", "tokens_m": 1000, "is_null": False},
            {"model_id": "feynman_v2", "kind": "feynman_v2", "universe": "analytical_0sgd", "tokens_m": 0, "is_null": False},
            {"model_id": "rowshuffle_feynman_v2", "kind": "rowshuffle_feynman_v2", "universe": "analytical_0sgd", "tokens_m": 0, "is_null": True},
        ]
    elif stage0:
        model_specs = [
            {"model_id": "genesis_english_10M", "kind": "genesis", "universe": "english", "tokens_m": 10, "is_null": False},
            {"model_id": "genesis_english_1000M", "kind": "genesis", "universe": "english", "tokens_m": 1000, "is_null": False},
            {"model_id": "feynman_v2", "kind": "feynman_v2", "universe": "analytical_0sgd", "tokens_m": 0, "is_null": False},
        ]
    else:
        model_specs = []
        for u in ("english", "proteins", "integers"):
            for m in (0, 10, 30, 100, 1000):
                model_specs.append(
                    {"model_id": f"genesis_{u}_{m}M", "kind": "genesis", "universe": u, "tokens_m": m, "is_null": (m == 0)}
                )
        model_specs.extend(
            [
                {"model_id": "genesis_proteins_1000M_cooled", "kind": "genesis_cooled", "universe": "proteins", "tokens_m": 1000, "is_null": False},
                {"model_id": "ar_noisy_majority", "kind": "compiler_noisy_majority", "universe": "noisy_majority", "tokens_m": 60, "is_null": False},
                {"model_id": "olmoe_1b_7b", "kind": "olmoe", "universe": "dolma", "tokens_m": 5_000_000, "is_null": False},
                {"model_id": "qwen3_30b", "kind": "qwen3_moe", "universe": "qwen3_pretrain", "tokens_m": 36_000_000, "is_null": False},
                {"model_id": "feynman_v2", "kind": "feynman_v2", "universe": "analytical_0sgd", "tokens_m": 0, "is_null": False},
                {"model_id": "rowshuffle_english_1000M", "kind": "rowshuffle_genesis", "universe": "english", "tokens_m": 1000, "is_null": True},
                {"model_id": "rowshuffle_qwen3_30b", "kind": "rowshuffle_qwen3", "universe": "qwen3_pretrain", "tokens_m": 36_000_000, "is_null": True},
                {"model_id": "rowshuffle_feynman_v2", "kind": "rowshuffle_feynman_v2", "universe": "analytical_0sgd", "tokens_m": 0, "is_null": True},
            ]
        )

    # Train on pooled trajectories; ALWAYS evaluate on fresh held-out pool_size=0 tasks!
    ord_task = HaarLorenz63Task(pool_size=64 if dry else 2048, pool_length=16 if dry else 64)
    shuf_task = ShuffledHaarLorenz63Task(pool_size=64 if dry else 2048, pool_length=16 if dry else 64)
    ord_eval_task = HaarLorenz63Task(pool_size=0)
    shuf_eval_task = ShuffledHaarLorenz63Task(pool_size=0)

    rows: list[dict[str, Any]] = []
    for sp in model_specs:
        mid = sp["model_id"]
        ipath = items_dir / f"{mid}.json"
        if resume and is_valid_json(ipath):
            rows.append(_load_json(ipath))
            continue

        _check_watchdog(t_start, max_minutes, f"17a3:{mid}")
        kind = sp["kind"]
        bb: nn.Module
        use_beta: float | None = None
        use_beta_heads: Sequence[tuple[int, int]] | None = None
        use_pre_rms = True
        if kind == "genesis":
            bb = _load_genesis_slice_or_lm(
                sp["universe"], int(sp["tokens_m"]), ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry,
            )
        elif kind == "genesis_cooled":
            bb = _load_genesis_slice_or_lm(
                sp["universe"], int(sp["tokens_m"]), ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry,
            )
            use_beta = beta_star_17a3
            use_beta_heads = prot_heads_17a3
            use_pre_rms = pre_rms_star_17a3
        elif kind == "compiler_noisy_majority":
            lm_nm = _load_s3_compiler_lm(
                ckpt_dir,
                ("s3://pg-lineage-769063704696/exp11b-compiler-v2/out/ckpts/compiler_ar_noisy_majority.pt",),
                device=torch.device("cpu"),
                dry=dry,
                dry_tag="ar_noisy_majority",
            )
            bb = make_genesis_attn_slice(
                lm_nm, start=0, end=len(lm_nm.layers), mode="pretrained", compute_dtype=compute_dtype
            ).to(device).eval()
            del lm_nm
        elif kind == "rowshuffle_genesis":
            bb = _load_genesis_slice_or_lm(
                sp["universe"], int(sp["tokens_m"]), ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry, mode="row_shuffle",
            )
        elif kind == "feynman_v2":
            bb = build_feynman_v2_operator(
                d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
            ).to(device)
        elif kind == "rowshuffle_feynman_v2":
            op0 = build_feynman_v2_operator(
                d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
            )
            bb = build_row_shuffle_feynman_v2(op0, seed=43).to(device)
        elif kind == "qwen3_moe":
            bb = _build_dry_qwen3_slice().to(device) if dry else _load_hf_selective_slice(
                "Qwen/Qwen3-30B-A3B", 16, 23, compute_dtype=compute_dtype, device=device
            )
        elif kind == "rowshuffle_qwen3":
            bb = _build_dry_qwen3_slice(mode="row_shuffle").to(device) if dry else _load_hf_selective_slice(
                "Qwen/Qwen3-30B-A3B", 16, 23, compute_dtype=compute_dtype, device=device, mode="row_shuffle"
            )
        elif kind == "olmoe":
            bb = _build_dry_olmoe_slice().to(device) if dry else _load_hf_selective_slice(
                "allenai/OLMoE-1B-7B-0924", 4, 11, compute_dtype=compute_dtype, device=device
            )
        else:
            raise ValueError(f"Unknown 17a3 model kind: {kind}")

        try:
            # Ordered-P2 train (pooled) + held-out eval (pool_size=0) + Protocol B zero-shot transfer to Shuffled-P2
            ord_mod, ev_ord = _fit_and_eval_adapter(
                bb, ord_task, eval_task=ord_eval_task, device=device, train_steps=train_steps,
                batch_size=batch_size, lr=1e-2, pre_readout_rmsnorm=use_pre_rms,
                beta=use_beta, beta_heads=use_beta_heads,
                seed=derive_seed(f"exp17a3_ord::{mid}") % (2**31 - 1), dry=dry,
            )
            with contextlib.ExitStack() as zs_stack:
                if use_beta is not None:
                    zs_stack.enter_context(BetaScalingContext(ord_mod, beta=use_beta, target_heads=use_beta_heads))
                zs_eval = evaluate_lengths(
                    ord_mod, shuf_eval_task, lengths=(16,) if dry else (64,),
                    batch_size=min(batch_size, 8) if dry else batch_size,
                    samples_per_length=16 if dry else (batch_size * 16),
                    device=device, eval_tag=f"exp17a3_zs::{mid}",
                )
            zs_l64 = float(zs_eval[str(16 if dry else 64)])
            del ord_mod

            # Protocol A: fresh adapter trained (pooled) & evaluated (held-out pool_size=0) directly on Shuffled-P2
            shuf_mod, ev_shuf = _fit_and_eval_adapter(
                bb, shuf_task, eval_task=shuf_eval_task, device=device, train_steps=train_steps,
                batch_size=batch_size, lr=1e-2, pre_readout_rmsnorm=use_pre_rms,
                beta=use_beta, beta_heads=use_beta_heads,
                seed=derive_seed(f"exp17a3_shuf::{mid}") % (2**31 - 1), dry=dry,
            )
            del shuf_mod

            delta_shuf = float(ev_shuf["eval_l64"] - ev_ord["eval_l64"])
            length_gain = float(ev_shuf["eval_l16"] - ev_shuf["eval_l64"])
            if sp["is_null"]:
                species = "null"
            elif ev_shuf["eval_l64"] < 0.40 and length_gain >= 0.10:
                species = "species2_global"
            elif ev_ord["eval_l64"] < 0.50 and ev_shuf["eval_l64"] > 0.75:
                species = "species1_local"
            else:
                species = "null"

            row = {
                "model_id": mid,
                "universe": str(sp["universe"]),
                "tokens_m": float(sp["tokens_m"]),
                "is_null": bool(sp["is_null"]),
                "ordered_p2_l16": ev_ord["eval_l16"],
                "ordered_p2_l32": ev_ord["eval_l32"],
                "ordered_p2_l64": ev_ord["eval_l64"],
                "shuffled_p2_l16": ev_shuf["eval_l16"],
                "shuffled_p2_l32": ev_shuf["eval_l32"],
                "shuffled_p2_l64": ev_shuf["eval_l64"],
                "zero_shot_ordered_to_shuffled_l64": zs_l64,
                "delta_shuf_l64": delta_shuf,
                "length_gain_shuf": length_gain,
                "species": species,
            }
            _save_item(ipath, row, out_dir, s3_sync_prefix)
            rows.append(row)
        finally:
            del bb
            _cleanup_mem()

    payload = {
        "phase": phase_name,
        "dry": bool(dry),
        "stage0": bool(stage0),
        "analytical_baselines": baselines,
        "nilpotent_causal_floor": nilp_res,
        "rows": rows,
        "verdict": {
            "nilpotent_floor_exact": (
                nilp_res["nilpotent_K_pow_L_fro"] == 0.0
                and nilp_res["bayes_mmse"] < 0.02
                and 0.09 <= nilp_res["volterra_exp_flow"]["mse"] <= 0.15
            ),
            "frenet_collapse_ok": (
                baselines["Local-Frenet-Lag1-Nonlinear"]["shuffled"][str(32 if dry else 64)] > 0.85
            ),
        },
    }
    _save_item(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 4A: 17A.4A — Pythia 70M->12B 3-Way Causal Autopsy
# ---------------------------------------------------------------------------

def run_phase_17a4_pythia(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    stage0: bool,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "17a4_pythia_autopsy"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17A] Skipping completed phase {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)

    if dry:
        scales = ("70m",)
        steps = ("step143000",)
        tasks_map = (("c1a", c1a_task),)
    elif stage0:
        scales = ("410m",)
        steps = ("step143000",)
        tasks_map = (("c1a", c1a_task), ("c2", c2_task))
    else:
        scales = PYTHIA_SCALE_ORDER
        steps = ("step0", "step1000", "step4000", "step8000", "step16000", "step64000", "step143000")
        tasks_map = (("c1a", c1a_task), ("c2", c2_task))

    probes: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for sc in scales:
        spec = PYTHIA_SCALES[sc]
        probe_path = items_dir / f"probe_{sc}.json"
        if resume and is_valid_json(probe_path):
            probe_rec = _load_json(probe_path)
        else:
            _check_watchdog(t_start, max_minutes, f"17a4_pythia:probe:{sc}")
            if dry:
                full_m = _build_dry_gptneox(sc, "step143000")
                tok = None
            else:
                from transformers import AutoModel, AutoTokenizer

                dtype_kw = _transformers_dtype_kwarg(compute_dtype)
                full_m = AutoModel.from_pretrained(
                    spec["repo_id"],
                    revision="step143000",
                    use_safetensors=bool(spec["use_safetensors"]),
                    low_cpu_mem_usage=True,
                    **dtype_kw,
                ).to(device).eval()
                tok = AutoTokenizer.from_pretrained(spec["repo_id"])

            mid_lo, mid_hi = spec["mid50"]
            slice_w = min(mid_hi - mid_lo + 1, len(full_m.layers))
            disc = discover_pythia_circuit_slice(full_m, tok, slice_len=slice_w, device=device, dry=dry)
            probe_rec = {
                "scale": sc,
                "circuit_slice": disc["circuit_slice"],
                "mid50_slice": [int(mid_lo), int(mid_hi)],
                "circuit_window": disc["circuit_window"],
            }
            _save_item(probe_path, probe_rec, out_dir, s3_sync_prefix)
            del full_m, tok
            _cleanup_mem()
            if not dry and not no_evict and sc in ("1b", "2.8b", "6.9b", "12b"):
                evict_hf_model_cache(spec["repo_id"])
        probes[sc] = probe_rec

        c_lo, c_hi = int(probe_rec["circuit_slice"][0]), int(probe_rec["circuit_slice"][1])
        m_lo, m_hi = int(probe_rec["mid50_slice"][0]), int(probe_rec["mid50_slice"][1])

        for st in steps:
            pending_tasks: list[tuple[str, Any, Path]] = []
            for tk_name, tk_obj in tasks_map:
                item_id = f"{sc}_{st}_{tk_name}"
                ipath = items_dir / f"{item_id}.json"
                if resume and is_valid_json(ipath):
                    rows.append(_load_json(ipath))
                else:
                    pending_tasks.append((tk_name, tk_obj, ipath))
            if not pending_tasks:
                continue

            # Load each (scale, step) checkpoint ONCE for all pending tasks (c1a + c2), then evict HF cache!
            _check_watchdog(t_start, max_minutes, f"17a4_pythia:{sc}_{st}")
            if dry:
                hf_m = _build_dry_gptneox(sc, st)
            else:
                from transformers import AutoModel

                dtype_kw = _transformers_dtype_kwarg(compute_dtype)
                hf_m = AutoModel.from_pretrained(
                    spec["repo_id"],
                    revision=st,
                    use_safetensors=bool(spec["use_safetensors"]),
                    low_cpu_mem_usage=True,
                    **dtype_kw,
                ).eval()

            n_avail = len(hf_m.layers)
            lo_eff = min(c_lo, max(0, n_avail - 2))
            hi_eff = min(c_hi, n_avail - 1)
            if hi_eff <= lo_eff:
                lo_eff, hi_eff = 0, n_avail - 1

            sl_intact = FrozenHFSlice.from_hf_model(
                hf_m, lo_eff, hi_eff, compute_dtype=compute_dtype, zero_mlp=False
            ).to(device).eval()
            sl_ao = FrozenHFSlice.from_hf_model(
                hf_m, lo_eff, hi_eff, compute_dtype=compute_dtype, zero_mlp=True
            ).to(device).eval()

            sl_mid50: FrozenHFSlice | None = None
            if st == "step143000" and sc in ("410m", "6.9b") and m_hi < n_avail and (m_lo, m_hi) != (lo_eff, hi_eff):
                sl_mid50 = FrozenHFSlice.from_hf_model(
                    hf_m, m_lo, m_hi, compute_dtype=compute_dtype, zero_mlp=True
                ).to(device).eval()
            del hf_m
            _cleanup_mem()

            try:
                # Head induction scores Intact vs Attn-Only (computed ONCE per step)
                p_int = probe_heads_with_entropy(sl_intact, device=device, batch_size=4 if dry else 12, repeat_len=8 if dry else 24)
                p_ao = probe_heads_with_entropy(sl_ao, device=device, batch_size=4 if dry else 12, repeat_len=8 if dry else 24)
                ind_intact = float(max(h["induction"] for h in p_int["heads"]))
                ind_ao = float(max(h["induction"] for h in p_ao["heads"]))

                for tk_name, tk_obj, ipath in pending_tasks:
                    _check_watchdog(t_start, max_minutes, f"17a4_pythia:{sc}_{st}_{tk_name}")
                    # Arm 1: Intact
                    _, ev_int = _fit_and_eval_adapter(
                        sl_intact, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2, seed=17401, dry=dry
                    )
                    # Arm 2: Attn-Only (circuit_slice)
                    _, ev_ao = _fit_and_eval_adapter(
                        sl_ao, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2, seed=17402, dry=dry
                    )
                    ao_mid50_l64: float | None = None
                    if sl_mid50 is not None:
                        _, ev_m50 = _fit_and_eval_adapter(
                            sl_mid50, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2, seed=17403, dry=dry
                        )
                        ao_mid50_l64 = ev_m50["eval_l64"]

                    # Arm 3: Attn-Only + Rung-1 (SHA-256 frozen-attention lock + fp32 master norm!)
                    sl_r1 = copy.deepcopy(sl_ao)
                    r1_info = attach_rung1_calibration(sl_r1)
                    _, ev_r1 = _fit_and_eval_adapter(
                        sl_r1, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2, seed=17404, dry=dry
                    )
                    sha_ok = verify_rung1_frozen_attention_lock(sl_r1, r1_info["sha256_before"])
                    del sl_r1

                    # Mandatory RowShuffle + Rung-1 kill-switch null at step143000
                    rs_r1_l64: float | None = None
                    if st == "step143000":
                        sl_rs, _ = make_row_shuffle_slice(sl_ao, shuffle_seed=43)
                        rs_r1_info = attach_rung1_calibration(sl_rs)
                        _, ev_rs_r1 = _fit_and_eval_adapter(
                            sl_rs, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2, seed=17405, dry=dry
                        )
                        verify_rung1_frozen_attention_lock(sl_rs, rs_r1_info["sha256_before"])
                        rs_r1_l64 = ev_rs_r1["eval_l64"]
                        del sl_rs

                    # Arm 4: Attn-Only + Beta-Cooling (select best beta on L=32, report L=64)
                    beta_grid = (0.25, 0.5) if dry else (0.1, 0.25, 0.5)
                    best_b_l32 = float("inf")
                    best_b_l64 = float(ev_ao["eval_l64"])
                    best_beta = 1.0
                    for b_cand in beta_grid:
                        _, ev_b = _fit_and_eval_adapter(
                            sl_ao, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2,
                            beta=b_cand, seed=17406, dry=dry,
                        )
                        if ev_b["eval_l32"] < best_b_l32:
                            best_b_l32 = ev_b["eval_l32"]
                            best_b_l64 = ev_b["eval_l64"]
                            best_beta = float(b_cand)

                    diag = classify_pythia_autopsy(
                        intact_l64=ev_int["eval_l64"],
                        attn_only_circuit_l64=ev_ao["eval_l64"],
                        attn_only_mid50_l64=ao_mid50_l64,
                        attn_only_rung1_l64=ev_r1["eval_l64"],
                        row_shuffle_rung1_l64=rs_r1_l64,
                        attn_only_beta_best_l64=best_b_l64,
                    )

                    row = {
                        "scale": sc,
                        "step": st,
                        "tokens_b": float(pythia_step_to_tokens(st) / 1e9),
                        "circuit_slice": [lo_eff, hi_eff],
                        "mid50_slice": [m_lo, m_hi],
                        "task": tk_name,
                        "intact_l64": ev_int["eval_l64"],
                        "attn_only_circuit_l64": ev_ao["eval_l64"],
                        "attn_only_mid50_l64": ao_mid50_l64,
                        "attn_only_rung1_l64": ev_r1["eval_l64"],
                        "row_shuffle_rung1_l64": rs_r1_l64,
                        "attn_only_beta_best_l64": best_b_l64,
                        "best_beta": best_beta,
                        "ind_intact": ind_intact,
                        "ind_attn_only": ind_ao,
                        "frozen_attn_sha256_ok": bool(sha_ok),
                        "diagnosis": diag,
                    }
                    _save_item(ipath, row, out_dir, s3_sync_prefix)
                    rows.append(row)
            finally:
                del sl_intact, sl_ao
                if sl_mid50 is not None:
                    del sl_mid50
                _cleanup_mem()
                if not dry and not no_evict and sc in ("1b", "2.8b", "6.9b", "12b"):
                    evict_hf_model_cache(spec["repo_id"])

    all_sha_ok = all(bool(r.get("frozen_attn_sha256_ok", False)) for r in rows)
    rs_vals = [float(r["row_shuffle_rung1_l64"]) for r in rows if r.get("row_shuffle_rung1_l64") is not None]
    payload = {
        "phase": phase_name,
        "dry": bool(dry),
        "stage0": bool(stage0),
        "probes": probes,
        "rows": rows,
        "verdict": {
            "all_sha256_locks_ok": all_sha_ok,
            "rowshuffle_rung1_min": float(min(rs_vals)) if rs_vals else None,
            "rung1_kill_switch_ok": (all(v > 0.85 for v in rs_vals) if rs_vals else True),
        },
    }
    _save_item(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 4B: 17A.4B — Exact fp64 RRR vs SVD(S) RKHS Completeness & Attn KL
# ---------------------------------------------------------------------------

def run_phase_17a4_rrr(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    stage0: bool,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "17a4_rrr"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17A] Skipping completed phase {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    if dry:
        pairs = [("qwen3_30b", "qwen25_7b")]
        dims = (2, 4)
        ranks = (1, 2, 4, 8, 16, 32)
    elif stage0:
        pairs = [("qwen3_30b", "qwen25_7b")]
        dims = (2, 8)
        ranks = (1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128)
    else:
        pairs = [("qwen3_30b", "qwen25_7b"), ("falcon_mamba_7b", "qwen25_7b")]
        dims = (2, 4, 8, 16)
        ranks = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256)

    def _load_pair_slice(tag: str) -> tuple[nn.Module, int]:
        if dry:
            if tag == "qwen3_30b":
                return _build_dry_qwen3_slice().to(device), 2
            return _build_dry_qwen2_slice().to(device), 2
        if tag == "qwen3_30b":
            return _load_hf_selective_slice("Qwen/Qwen3-30B-A3B", 16, 23, compute_dtype=compute_dtype, device=device), 4
        if tag == "qwen25_7b":
            return _load_hf_selective_slice("Qwen/Qwen2.5-7B", 10, 17, compute_dtype=compute_dtype, device=device), 4
        if tag == "falcon_mamba_7b":
            return _load_hf_selective_slice("tiiuae/falcon-mamba-7b", 20, 39, compute_dtype=compute_dtype, device=device, zero_mlp=False), 10
        raise ValueError(f"Unknown RRR model tag: {tag}")

    def _top4_receiver_heads(sl: nn.Module, split_local: int) -> list[tuple[int, int]] | None:
        if any(getattr(lyr, "mixer", None) is not None for lyr in getattr(sl, "layers", [])):
            return None
        pr = probe_heads_with_entropy(sl, device=device, batch_size=4 if dry else 12, repeat_len=8 if dry else 24)
        layer_ids = list(getattr(sl, "layer_indices", range(len(sl.layers))))
        g2loc = {int(g): i for i, g in enumerate(layer_ids)}
        rx_heads: list[tuple[float, int, int]] = []
        for h in pr.get("heads", []):
            loc_l = g2loc.get(int(h["layer"]))
            if loc_l is not None and loc_l >= split_local:
                rx_heads.append((float(h["induction"]), int(loc_l - split_local), int(h["head"])))
        rx_heads.sort(key=lambda x: (-x[0], x[1], x[2]))
        return [(li, hi) for _, li, hi in rx_heads[:4]] or None

    curves: list[dict[str, Any]] = []
    for a_tag, b_tag in pairs:
        pair_id = f"{a_tag}_vs_{b_tag}"
        sl_a, sp_a = _load_pair_slice(a_tag)
        sl_b, sp_b = _load_pair_slice(b_tag)
        top4_a = _top4_receiver_heads(sl_a, sp_a)
        top4_b = _top4_receiver_heads(sl_b, sp_b)
        try:
            for d_task in dims:
                task = InContextLinearRegressionTask(d=int(d_task), noise_std=0.1)
                mod_a: LinearTransferModel | None = None
                mod_b: LinearTransferModel | None = None
                for dir_name, src_tag, dst_tag, s_sp, d_sp in (
                    ("a_to_b", a_tag, b_tag, sp_a, sp_b),
                    ("b_to_a", b_tag, a_tag, sp_b, sp_a),
                ):
                    cid = f"{pair_id}_{dir_name}_d{d_task}"
                    ipath = items_dir / f"{cid}.json"
                    if resume and is_valid_json(ipath):
                        curves.append(_load_json(ipath))
                        continue
                    _check_watchdog(t_start, max_minutes, f"17a4_rrr:{cid}")
                    if mod_a is None:
                        mod_a, _ = _fit_and_eval_adapter(
                            sl_a, task, device=device, train_steps=train_steps, batch_size=batch_size,
                            lr=1e-2, train_length=12 if dry else 24, seed=17450 + d_task, dry=dry,
                        )
                    if mod_b is None:
                        mod_b, _ = _fit_and_eval_adapter(
                            sl_b, task, device=device, train_steps=train_steps, batch_size=batch_size,
                            lr=1e-2, train_length=12 if dry else 24, seed=17480 + d_task, dry=dry,
                        )
                    src_m, dst_m = (mod_a, mod_b) if dir_name == "a_to_b" else (mod_b, mod_a)
                    dst_top4 = top4_b if dir_name == "a_to_b" else top4_a
                    res = evaluate_rrr_vs_svd_curve(
                        src_m, dst_m, task, s_sp, d_sp,
                        ranks=ranks,
                        cal_length=10 if dry else 24,
                        test_length=16 if dry else 64,
                        n_cal=16 if dry else 64,
                        n_test=16 if dry else 64,
                        batch_size=8 if dry else min(batch_size, 16),
                        device=device,
                        top4_heads=dst_top4,
                    )
                    res["pair_id"] = pair_id
                    res["direction"] = dir_name
                    _save_item(ipath, res, out_dir, s3_sync_prefix)
                    curves.append(res)
                del mod_a, mod_b
                _cleanup_mem()
        finally:
            del sl_a, sl_b
            _cleanup_mem()
            if not dry and not no_evict and a_tag == "falcon_mamba_7b":
                evict_hf_model_cache("tiiuae/falcon-mamba-7b")

    rrr_wins = sum(
        1 for c in curves
        if c.get("r90_rrr") is not None and (c.get("r90_svd") is None or int(c["r90_rrr"]) <= int(c["r90_svd"]))
    )
    payload = {
        "phase": phase_name,
        "dry": bool(dry),
        "stage0": bool(stage0),
        "curves": curves,
        "verdict": {
            "n_curves": len(curves),
            "rrr_beats_or_ties_svd_count": int(rrr_wins),
        },
    }
    _save_item(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 5: 17A.5 — Airtight Topological-Cut Pentagram (+ Optional MusicGen)
# ---------------------------------------------------------------------------

def run_phase_17a5(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    n_perm: int,
    stage0: bool,
    dry: bool,
    resume: bool,
    include_musicgen: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "17a5_pentagram"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17A] Skipping completed phase {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    # Read exact cooled (beta*, scope*, pre_readout_rmsnorm*) from 17A.2 if available
    beta_star = 0.25
    scope_star = "top8_ind_L6_8"
    pre_rms_star = True
    p2_path = out_dir / "17a2_beta_unlock.json"
    if is_valid_json(p2_path):
        p2_data = _load_json(p2_path)
        beta_star = float(p2_data.get("best_beta_star", 0.25))
        scope_star = str(p2_data.get("best_scope_star", "top8_ind_L6_8"))
        pre_rms_star = bool(p2_data.get("best_pre_readout_rmsnorm_star", True))
    prot_heads_star = (
        ([(1, 0), (2, 1)] if dry else list(PROTEINS_TOP8_IND_HEADS))
        if scope_star == "top8_ind_L6_8"
        else None
    )

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)

    if dry:
        node_names = ["feynman_v2", "english_1000M"]
        if include_musicgen:
            node_names.append("musicgen_medium")
        tasks_list = [("c2", c2_task)]
        null_pairs = [("rowshuffle_feynman_v2", "english_1000M")]
    elif stage0:
        node_names = ["feynman_v2", "english_1000M"]
        if include_musicgen:
            node_names.append("musicgen_medium")
        tasks_list = [("c2", c2_task)]
        null_pairs = [("english_0M", "feynman_v2")]
    else:
        node_names = list(PENTAGRAM_NODES)
        if include_musicgen:
            node_names.append("musicgen_medium")
        tasks_list = [("c1a", c1a_task), ("c2", c2_task)]
        null_pairs = [
            ("english_0M", "qwen3_30b"),
            ("pythia_410m_step0", "qwen3_30b"),
            ("rowshuffle_feynman_v2", "qwen3_30b"),
        ]

    # Load slices & compute/persist airtight topological splits (hard-set split=1 for Feynman v2!)
    slices: dict[str, nn.Module] = {}
    splits_path = items_dir / "splits.json"
    splits: dict[str, dict[str, Any]] = _load_json(splits_path) if (resume and is_valid_json(splits_path)) else {}
    pythia_410m_bounds_cache: list[tuple[int, int] | None] = [None]

    def _get_pythia_410m_bounds(existing_hm: nn.Module | None = None) -> tuple[int, int]:
        """Discover (or reload) exact Pythia-410M step143000 circuit slice bounds.
        Reused verbatim by ``pythia_410m_step0`` so step0 NEVER runs circuit discovery on random weights!
        """
        if pythia_410m_bounds_cache[0] is not None:
            return pythia_410m_bounds_cache[0]
        bounds_path = items_dir / "pythia_410m_bounds.json"
        if resume and is_valid_json(bounds_path):
            bdata = _load_json(bounds_path)
            bounds = (int(bdata["lo"]), int(bdata["hi"]))
            pythia_410m_bounds_cache[0] = bounds
            return bounds
        p17a4_probe = out_dir / "17a4_pythia_autopsy" / "items" / "probe_410m.json"
        if is_valid_json(p17a4_probe):
            pdata = _load_json(p17a4_probe)
            cs = pdata.get("circuit_slice")
            if isinstance(cs, list) and len(cs) == 2:
                bounds = (int(cs[0]), int(cs[1]))
                _save_item(bounds_path, {"lo": bounds[0], "hi": bounds[1], "source": "17a4_probe"}, out_dir, s3_sync_prefix)
                pythia_410m_bounds_cache[0] = bounds
                return bounds

        from transformers import AutoModel, AutoTokenizer

        owns_hm = existing_hm is None
        if existing_hm is None:
            dtype_kw = _transformers_dtype_kwarg(compute_dtype)
            hm_ref = AutoModel.from_pretrained(
                PYTHIA_SCALES["410m"]["repo_id"],
                revision="step143000",
                use_safetensors=True,
                low_cpu_mem_usage=True,
                **dtype_kw,
            ).to(device).eval()
        else:
            hm_ref = existing_hm.to(device).eval()
        tok_ref = AutoTokenizer.from_pretrained(PYTHIA_SCALES["410m"]["repo_id"])
        disc = discover_pythia_circuit_slice(hm_ref, tok_ref, slice_len=8, device=device, dry=False)
        bounds = (int(disc["circuit_slice"][0]), int(disc["circuit_slice"][1]))
        _save_item(bounds_path, {"lo": bounds[0], "hi": bounds[1], "source": "step143000_probe"}, out_dir, s3_sync_prefix)
        del tok_ref
        if owns_hm:
            del hm_ref
            _cleanup_mem()
        pythia_410m_bounds_cache[0] = bounds
        return bounds

    def _get_node(name: str) -> tuple[nn.Module, dict[str, Any]]:
        if name in slices:
            return slices[name], splits[name]
        if name == "feynman_v2":
            sl = build_feynman_v2_operator(
                d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
            ).to(device)
            sp = select_airtight_split("feynman_v2")
        elif name == "rowshuffle_feynman_v2":
            op0 = build_feynman_v2_operator(
                d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
            )
            sl = build_row_shuffle_feynman_v2(op0, seed=43).to(device)
            sp = select_airtight_split("feynman_v2")
        elif name == "qwen3_30b":
            sl = _build_dry_qwen3_slice().to(device) if dry else _load_hf_selective_slice(
                "Qwen/Qwen3-30B-A3B", 16, 23, compute_dtype=compute_dtype, device=device
            )
            pr = probe_heads_with_entropy(sl, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
            sp = select_airtight_split("qwen3_30b", pr, sl.layer_indices)
        elif name in ("english_1000M", "proteins_1000M", "english_0M"):
            u_s, m_s = name.split("_")
            sl = _load_genesis_slice_or_lm(
                u_s, int(m_s.replace("M", "")), ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry,
            )
            pr = probe_heads_with_entropy(sl, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
            sp = select_airtight_split(name, pr, sl.layer_indices)
        elif name in ("pythia_410m", "pythia_410m_step0"):
            st_s = "step0" if name.endswith("step0") else "step143000"
            if dry:
                hm = _build_dry_gptneox("410m", st_s)
                sl = FrozenHFSlice.from_hf_model(hm, 0, len(hm.layers) - 1, compute_dtype=torch.float32, zero_mlp=True).to(device)
            else:
                from transformers import AutoModel

                dtype_kw = _transformers_dtype_kwarg(compute_dtype)
                if name == "pythia_410m_step0":
                    # ALWAYS reuse step143000's exact circuit slice bounds (never discover on random step0!)
                    lo, hi = _get_pythia_410m_bounds(existing_hm=None)
                    hm = AutoModel.from_pretrained(
                        PYTHIA_SCALES["410m"]["repo_id"], revision="step0", use_safetensors=True, low_cpu_mem_usage=True, **dtype_kw
                    ).eval()
                else:
                    hm = AutoModel.from_pretrained(
                        PYTHIA_SCALES["410m"]["repo_id"], revision="step143000", use_safetensors=True, low_cpu_mem_usage=True, **dtype_kw
                    ).to(device).eval()
                    lo, hi = _get_pythia_410m_bounds(existing_hm=hm)
                sl = FrozenHFSlice.from_hf_model(hm, lo, hi, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
                del hm
                _cleanup_mem()
            pr = probe_heads_with_entropy(sl, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
            sp = select_airtight_split(name, pr, sl.layer_indices)
        elif name == "musicgen_medium":
            if dry:
                sl, pr = _build_dry_musicgen_slice(compute_dtype=torch.float32)
                sl = sl.to(device)
            else:
                sl, pinfo = FrozenMusicgenAttnSlice.from_pretrained(
                    "facebook/musicgen-medium", compute_dtype=compute_dtype, auto_select_slice=True, probe_device=device
                )
                sl = sl.to(device)
                pr = pinfo["probe"] if pinfo else probe_heads_with_entropy(sl, device=device)
            sp = select_airtight_split("musicgen_medium", pr, sl.layer_indices)
        else:
            raise ValueError(f"Unknown 17a5 node: {name}")
        slices[name] = sl
        splits[name] = sp
        _save_item(splits_path, splits, out_dir, s3_sync_prefix)
        return sl, sp

    # Fit per-(node, task) adapters once and reuse across all pairs
    trained: dict[tuple[str, str], LinearTransferModel] = {}

    def _get_trained(name: str, tk_name: str, tk_obj: Any) -> tuple[LinearTransferModel, int]:
        sl, sp = _get_node(name)
        key = (name, tk_name)
        if key not in trained:
            is_cooled_prot = (name == "proteins_1000M" and tk_name == "c1a")
            mod, _ = _fit_and_eval_adapter(
                sl, tk_obj, device=device, train_steps=train_steps, batch_size=batch_size, lr=1e-2,
                pre_readout_rmsnorm=(pre_rms_star if is_cooled_prot else True),
                beta=(beta_star if is_cooled_prot else None),
                beta_heads=(prot_heads_star if is_cooled_prot else None),
                seed=derive_seed(f"exp17a5::{name}::{tk_name}") % (2**31 - 1), dry=dry,
            )
            trained[key] = mod
        return trained[key], int(sp["split_local"])

    def _run_stitch_with_beta(
        na: str,
        nb: str,
        ma: LinearTransferModel,
        mb: LinearTransferModel,
        tk_name: str,
        tk_obj: Any,
        spa: int,
        spb: int,
        *,
        step0_mse_ab: float | None = None,
        step0_mse_ba: float | None = None,
    ) -> dict[str, Any]:
        """Run ``evaluate_airtight_stitch`` with exact ``BetaScalingContext`` whenever
        cooled ``proteins_1000M`` (``c1a``) is source OR target (covering BOTH intact & stitched!).
        """
        with contextlib.ExitStack() as stack:
            if na == "proteins_1000M" and tk_name == "c1a":
                stack.enter_context(BetaScalingContext(ma, beta=beta_star, target_heads=prot_heads_star))
            if nb == "proteins_1000M" and tk_name == "c1a":
                stack.enter_context(BetaScalingContext(mb, beta=beta_star, target_heads=prot_heads_star))
            return evaluate_airtight_stitch(
                ma, mb, tk_obj, spa, spb,
                cal_length=8 if dry else 16,
                test_length=16 if dry else 64,
                n_cal=16 if dry else 256,
                n_test=16 if dry else 256,
                n_perm=eff_n_perm,
                device=device,
                batch_size=8 if dry else batch_size,
                step0_mse_ab=step0_mse_ab,
                step0_mse_ba=step0_mse_ba,
            )

    pairs_results: list[dict[str, Any]] = []
    null_results: list[dict[str, Any]] = []

    # Unordered core pairs (evaluate_airtight_stitch computes BOTH a_to_b and b_to_a!)
    core_pairs: list[tuple[str, str]] = []
    for i in range(len(node_names)):
        for j in range(i + 1, len(node_names)):
            core_pairs.append((node_names[i], node_names[j]))

    eff_n_perm = 10 if dry else int(n_perm)

    for tk_name, tk_obj in tasks_list:
        # Run null pairs FIRST so empirical step0 stitched MSEs populate gain_over_step0 on core pairs!
        step0_mses_task: list[float] = []
        any_null_mses_task: list[float] = []
        for na, nb in null_pairs:
            pid = f"null_{na}_vs_{nb}_{tk_name}"
            ipath = items_dir / f"{pid}.json"
            if resume and is_valid_json(ipath):
                res = _load_json(ipath)
            else:
                _check_watchdog(t_start, max_minutes, f"17a5:{pid}")
                ma, spa = _get_trained(na, tk_name, tk_obj)
                mb, spb = _get_trained(nb, tk_name, tk_obj)
                res = _run_stitch_with_beta(na, nb, ma, mb, tk_name, tk_obj, spa, spb)
                res["pair_id"] = pid
                res["node_a"] = na
                res["node_b"] = nb
                res["task_name"] = tk_name
                res["is_null"] = True
                _save_item(ipath, res, out_dir, s3_sync_prefix)
            null_results.append(res)
            for dk in ("a_to_b", "b_to_a"):
                v_st = float(res[dk]["procrustes"]["stitched_mse"])
                any_null_mses_task.append(v_st)
                if "0M" in na or "step0" in na or "0M" in nb or "step0" in nb:
                    step0_mses_task.append(v_st)

        step0_ref: float | None = (
            float(np.median(step0_mses_task))
            if step0_mses_task
            else (float(np.median(any_null_mses_task)) if any_null_mses_task else None)
        )

        for na, nb in core_pairs:
            pid = f"{na}_vs_{nb}_{tk_name}"
            ipath = items_dir / f"{pid}.json"
            if resume and is_valid_json(ipath):
                pairs_results.append(_load_json(ipath))
                continue
            _check_watchdog(t_start, max_minutes, f"17a5:{pid}")
            ma, spa = _get_trained(na, tk_name, tk_obj)
            mb, spb = _get_trained(nb, tk_name, tk_obj)
            res = _run_stitch_with_beta(
                na, nb, ma, mb, tk_name, tk_obj, spa, spb,
                step0_mse_ab=step0_ref, step0_mse_ba=step0_ref,
            )
            res["pair_id"] = pid
            res["node_a"] = na
            res["node_b"] = nb
            res["task_name"] = tk_name
            _save_item(ipath, res, out_dir, s3_sync_prefix)
            pairs_results.append(res)

    trained.clear()
    slices.clear()
    _cleanup_mem()

    # Count airtight_pass on directed pairs & verify 0% null false positives
    directed_total = 0
    directed_pass_proc = 0
    for pr in pairs_results:
        for dk in ("a_to_b", "b_to_a"):
            directed_total += 1
            if bool(pr[dk]["procrustes"]["airtight_pass"]):
                directed_pass_proc += 1

    null_false_pos = 0
    for nr in null_results:
        for dk in ("a_to_b", "b_to_a"):
            for mk in ("ridge", "procrustes"):
                if bool(nr[dk][mk]["airtight_pass"]):
                    null_false_pos += 1

    payload = {
        "phase": phase_name,
        "dry": bool(dry),
        "stage0": bool(stage0),
        "include_musicgen": bool(include_musicgen),
        "n_perm": eff_n_perm,
        "splits": splits,
        "pairs": pairs_results,
        "nulls": null_results,
        "verdict": {
            "directed_pairs_total": directed_total,
            "directed_procrustes_airtight_pass": directed_pass_proc,
            "null_false_positives": null_false_pos,
            "all_nulls_rejected": (null_false_pos == 0),
        },
    }
    _save_item(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase V — Exp 17A: Exact Physics Closure & Mathematical Theorem of Platonic Operators"
    )
    p.add_argument(
        "--phase",
        "--phases",
        dest="phases",
        nargs="+",
        default=None,
        help="Phases to run (all or subset of 17a1, 17a2, 17a3, 17a4_pythia, 17a4_rrr, 17a5)",
    )
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp17a")
    p.add_argument("--ckpt-dir", type=str, default=None, help="Local cache dir for Exp 16A Genesis checkpoints")
    p.add_argument("--s3-ckpt-prefix", type=str, default=DEFAULT_S3_CKPT_PREFIX)
    p.add_argument("--s3-sync-prefix", type=str, default=None, help="Optional s3://bucket/prefix for atomic aws s3 sync")
    p.add_argument("--stage0", action="store_true", help="Fast ~15 GPU-min validation gate across all phases")
    p.add_argument("--dry", action="store_true", help="Zero-network fast synthetic CPU end-to-end smoke run")
    p.add_argument("--resume", action="store_true", help="Skip already-valid phase & sub-item atomic checkpoints")
    p.add_argument("--include-musicgen", action="store_true", help="Include 6th pure-audio MusicGen-medium node")
    p.add_argument("--no-evict", action="store_true", help="Keep HF Hub cache after large models")
    p.add_argument("--max-minutes", type=float, default=360.0, help="Wall-clock watchdog limit in minutes")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--train-steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-perm", type=int, default=50, help="True derangement permutation draws (default: 50)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    t_start = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Place ckpt_cache OUTSIDE out_dir so aws s3 sync NEVER re-uploads downloaded .pt checkpoints!
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out_dir.parent / "ckpt_cache")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pull prior artifacts from S3 on spot-preemption restart when --resume & --s3-sync-prefix are set
    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    phases = _parse_phases(args.phases)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))

    print(
        f"[Exp17A] phases={phases} device={device} dtype={compute_dtype} "
        f"stage0={args.stage0} dry={args.dry} resume={args.resume} musicgen={args.include_musicgen}",
        flush=True,
    )

    phase_outputs: dict[str, Any] = {}
    verdicts: dict[str, Any] = {"watchdog_triggered": False}

    try:
        if "17a1_phase_diagram" in phases:
            res = run_phase_17a1(
                out_dir=out_dir, ckpt_dir=ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix, device=device, compute_dtype=compute_dtype,
                stage0=bool(args.stage0), dry=bool(args.dry), resume=bool(args.resume),
                include_musicgen=bool(args.include_musicgen), no_evict=bool(args.no_evict),
                t_start=t_start, max_minutes=float(args.max_minutes),
            )
            phase_outputs["17a1_phase_diagram"] = res
            verdicts["17a1_phase_diagram"] = res.get("verdict", {})

        if "17a2_beta_unlock" in phases:
            res = run_phase_17a2(
                out_dir=out_dir, ckpt_dir=ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix, device=device, compute_dtype=compute_dtype,
                train_steps=int(args.train_steps), batch_size=int(args.batch_size),
                n_perm=int(args.n_perm), stage0=bool(args.stage0), dry=bool(args.dry),
                resume=bool(args.resume), t_start=t_start, max_minutes=float(args.max_minutes),
            )
            phase_outputs["17a2_beta_unlock"] = res
            verdicts["17a2_beta_unlock"] = res.get("verdict", {})

        if "17a3_two_species" in phases:
            res = run_phase_17a3(
                out_dir=out_dir, ckpt_dir=ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix, device=device, compute_dtype=compute_dtype,
                train_steps=int(args.train_steps), batch_size=int(args.batch_size),
                stage0=bool(args.stage0), dry=bool(args.dry), resume=bool(args.resume),
                t_start=t_start, max_minutes=float(args.max_minutes),
            )
            phase_outputs["17a3_two_species"] = res
            verdicts["17a3_two_species"] = res.get("verdict", {})

        if "17a4_pythia_autopsy" in phases:
            res = run_phase_17a4_pythia(
                out_dir=out_dir, s3_sync_prefix=args.s3_sync_prefix, device=device,
                compute_dtype=compute_dtype, train_steps=int(args.train_steps),
                batch_size=int(args.batch_size), stage0=bool(args.stage0), dry=bool(args.dry),
                resume=bool(args.resume), no_evict=bool(args.no_evict),
                t_start=t_start, max_minutes=float(args.max_minutes),
            )
            phase_outputs["17a4_pythia_autopsy"] = res
            verdicts["17a4_pythia_autopsy"] = res.get("verdict", {})

        if "17a4_rrr" in phases:
            res = run_phase_17a4_rrr(
                out_dir=out_dir, s3_sync_prefix=args.s3_sync_prefix, device=device,
                compute_dtype=compute_dtype, train_steps=int(args.train_steps),
                batch_size=int(args.batch_size), stage0=bool(args.stage0), dry=bool(args.dry),
                resume=bool(args.resume), no_evict=bool(args.no_evict),
                t_start=t_start, max_minutes=float(args.max_minutes),
            )
            phase_outputs["17a4_rrr"] = res
            verdicts["17a4_rrr"] = res.get("verdict", {})

        if "17a5_pentagram" in phases:
            res = run_phase_17a5(
                out_dir=out_dir, ckpt_dir=ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix, device=device, compute_dtype=compute_dtype,
                train_steps=int(args.train_steps), batch_size=int(args.batch_size),
                n_perm=int(args.n_perm), stage0=bool(args.stage0), dry=bool(args.dry),
                resume=bool(args.resume), include_musicgen=bool(args.include_musicgen),
                t_start=t_start, max_minutes=float(args.max_minutes),
            )
            phase_outputs["17a5_pentagram"] = res
            verdicts["17a5_pentagram"] = res.get("verdict", {})

    except _WatchdogExceeded as exc:
        print(f"[Exp17A] {exc}", flush=True)
        verdicts["watchdog_triggered"] = True
        verdicts["watchdog_message"] = str(exc)

    summary_path = out_dir / "summary.json"
    merged_phases: dict[str, Any] = {}
    merged_verdicts: dict[str, Any] = {}
    if args.resume and is_valid_json(summary_path):
        prev_sum = _load_json(summary_path)
        if isinstance(prev_sum.get("phases"), dict):
            merged_phases.update(prev_sum["phases"])
        if isinstance(prev_sum.get("verdicts"), dict):
            merged_verdicts.update(prev_sum["verdicts"])
    merged_phases.update(phase_outputs)
    merged_verdicts.update(verdicts)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17a",
        "dry": bool(args.dry),
        "stage0": bool(args.stage0),
        "include_musicgen": bool(args.include_musicgen),
        "device": str(device),
        "dtype": str(compute_dtype),
        "elapsed_sec": float(time.time() - t_start),
        "verdicts": merged_verdicts,
        "phases": merged_phases,
    }
    validate_exp17_payload(summary, "exp17a")
    _save_item(summary_path, summary, out_dir, args.s3_sync_prefix)
    print(f"[Exp17A] completed in {summary['elapsed_sec']:.1f}s -> {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
