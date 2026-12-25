"""Experiment 15A Master Runner: Feynman v2 Closed-Form Synthesis, Plato's Key
Orthogonal Procrustes Isometry, & Lie-Trotter Sparse Contact Switch.

Three resume-safe, watchdog-protected phases:
  - **Phase `feynman_v2`:**
    Verifies `lag1_sharpness > 0.95` at `L=64`, trains frozen linear transfer on
    `{c1a, c2, l4b, p2}` and closed-loop `CL-Arm2Link` (+ `B=1` Hz latency &
    `state_dict_mb`) for `Feynman v2` (`< 2.1 MB` in bf16, `0` SGD, `0` MLPs)
    vs `RowShuffle(Feynman v2)`.
  - **Phase `procrustes`:**
    Bidirectional Ridge vs. Plato's Key Orthogonal Procrustes + Gröger et al.
    `n_perm=10` episode-permutation null-calibration stitching for:
      1. `Feynman v2 (2 MB, zero-SGD) <-> Qwen2.5-7B Attn-Only (L10..17)` on `{c1a, c2, p2}`
      2. `Feynman v2 (2 MB, zero-SGD) <-> Qwen3-30B-A3B Attn-Only (L16..23)` on `{c1a, c2, p2}`
      3. `Qwen3-30B-A3B Attn-Only (L16..23) <-> Qwen2.5-7B Attn-Only (L10..17)` on `{c1a, p2}`
  - **Phase `lie_trotter`:**
    Trains `LieTrotterContactSwitchModel` (`d_ff=256`, `lambda_gate=0.02`, `0`
    attention gradients) on frozen `288 MB` `Qwen3-30B-A3B Attn-Only (L16..23)`
    for `{p2, t1_billiards, t2_friction}` (pooled `pool_size=4096`), comparing
    against `Attn-Only (no MLP)` and `RowShuffle + LieTrotter`, and logging
    `contact_selectivity_ratio`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
    _maybe_evict,
    _strip_tensors_for_json,
)
from studies.borrowed_geometry.experiments.exp9_compiler_robotics import (
    DTYPE_MAP,
    _load_saved_transfer_model,
    _make_task as _make_base_task,
    _make_transfer_train_cfg,
    _task_loss_kind,
)
from studies.borrowed_geometry.experiments.exp12_platonic_operators import (
    _benchmark_b1_latency,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, TinyCompilerLM
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    FrozenControllerWrapper,
    evaluate_closed_loop_controller,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.exp11_compiler import make_full_compiler_slice
from studies.borrowed_geometry.lib.exp13_depth_tropical import (
    ElasticBilliardsTask,
    StickSlipFrictionTask,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    LieTrotterContactSwitchModel,
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
    evaluate_procrustes_vs_ridge_stitch,
    measure_contact_gate_selectivity,
    verify_feynman_v2_lag1_sharpness,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import derive_seed
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer
from studies.borrowed_geometry.run_exp1 import _atomic_write_json

ALL_PHASES: tuple[str, ...] = ("feynman_v2", "procrustes", "lie_trotter")

FEYNMAN_V2_TRANSFER_TASKS: tuple[str, ...] = ("c1a", "c2", "l4b", "p2")
PROCRUSTES_FEYNMAN_TASKS: tuple[str, ...] = ("c1a", "c2", "p2")
PROCRUSTES_FRONTIER_TASKS: tuple[str, ...] = ("c1a", "p2")
LIE_TROTTER_TASKS: tuple[str, ...] = ("p2", "t1_billiards", "t2_friction")

TARGET_SPECS: dict[str, dict[str, Any]] = {
    "qwen25_7b": {
        "tag": "qwen25_7b",
        "display_name": "Qwen2.5-7B (L10..17, Attn-Only)",
        "repo_id": "Qwen/Qwen2.5-7B",
        "slice_bounds": (10, 17),
        "split": 4,
        "calib_rms": 1.212,
        "pre_readout_rmsnorm": False,
        "zero_mlp": True,
    },
    "qwen3_30b": {
        "tag": "qwen3_30b",
        "display_name": "Qwen3-30B-A3B (L16..23, Attn-Only)",
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "slice_bounds": (16, 23),
        "split": 4,
        "calib_rms": 1.0,
        "pre_readout_rmsnorm": True,
        "zero_mlp": True,
    },
}

_PHYSICS_POOL_CACHE: dict[str, Any] = {}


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


def _make_task_15a(task_key: str, *, dry: bool, for_train: bool) -> Any:
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["p2"] = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _PHYSICS_POOL_CACHE["p2"]
        return HaarLorenz63Task(pool_size=0)
    if task_key == "t1_billiards":
        if dry:
            return ElasticBilliardsTask(aux_points=32, pool_size=0)
        if for_train:
            if "t1_billiards" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["t1_billiards"] = ElasticBilliardsTask(
                    pool_size=4096, pool_length=32
                )
            return _PHYSICS_POOL_CACHE["t1_billiards"]
        return ElasticBilliardsTask(pool_size=0)
    if task_key == "t2_friction":
        if dry:
            return StickSlipFrictionTask(aux_points=32, pool_size=0)
        if for_train:
            if "t2_friction" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["t2_friction"] = StickSlipFrictionTask(
                    pool_size=4096, pool_length=32
                )
            return _PHYSICS_POOL_CACHE["t2_friction"]
        return StickSlipFrictionTask(pool_size=0)
    return _make_base_task(task_key, dry=dry, for_train=for_train)


def _task_loss_kind_15a(task_key: str) -> str:
    if task_key in ("p2", "t1_billiards", "t2_friction"):
        return "mse"
    return _task_loss_kind(task_key)


def _make_feynman_v2(compute_dtype: torch.dtype, dry: bool) -> FeynmanV2Operator:
    if dry:
        return build_feynman_v2_operator(
            d_model=128, n_layers=4, n_heads=8, head_dim=16, compute_dtype=compute_dtype, seed=42
        )
    return build_feynman_v2_operator(
        d_model=256, n_layers=4, n_heads=8, head_dim=32, compute_dtype=compute_dtype, seed=42
    )


def _load_target_backbone(
    target_tag: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    mode: str = "pretrained",
    shuffle_seed: int = 42,
) -> nn.Module:
    if dry:
        seed_map = {"qwen25_7b": 15701, "qwen3_30b": 15702}
        cfg = CompilerConfig(
            n_layers=2,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=64,
            max_seq_len=32,
        )
        lm = TinyCompilerLM(cfg, init_seed=seed_map.get(target_tag, 15799))
        return make_full_compiler_slice(
            lm,
            row_shuffle=(mode == "row_shuffle"),
            shuffle_seed=shuffle_seed,
            compute_dtype=compute_dtype,
            causal_override=True,
        ).to(device).eval()

    spec = TARGET_SPECS[target_tag]
    lo, hi = tuple(spec["slice_bounds"])
    return FrozenHFSlice.from_pretrained_selective(
        spec["repo_id"],
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=False,
        device=device,
        zero_mlp=bool(spec["zero_mlp"]),
    )


def _ensure_feynman_adapters(
    feynman_op: FeynmanV2Operator,
    tasks: Sequence[str],
    *,
    ckpt_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> None:
    steps = 8 if dry else 1500
    for tk in tasks:
        ck_path = ckpt_dir / f"exp15a_feynman_v2_{tk}.pt"
        if resume and ck_path.is_file():
            continue
        _check_watchdog(t_start, max_minutes, f"feynman_v2_adapter:{tk}")
        task_tr = _make_task_15a(tk, dry=dry, for_train=True)
        task_ev = _make_task_15a(tk, dry=dry, for_train=False)
        m = LinearTransferModel(
            backbone=feynman_op,
            input_dim=task_tr.input_dim,
            output_dim=task_tr.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=1.0),
            init_seed=42,
            loss_kind=_task_loss_kind_15a(tk),
            pre_readout_rmsnorm=True,
        ).to(device)
        tr_cfg = _make_transfer_train_cfg(
            tk,
            steps=steps,
            dry=dry,
            save_ckpt_path=ck_path,
            batch_size=64,
            lr=1e-3,
            seed=derive_seed(f"exp15a_feynman_v2::{tk}"),
        )
        train_transfer(m, task_tr, tr_cfg, device=device, verbose=False, eval_task=task_ev)
        del m
        _cleanup_cuda()


def _ensure_target_adapters(
    target_tag: str,
    bb: nn.Module,
    tasks: Sequence[str],
    *,
    ckpt_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> None:
    spec = TARGET_SPECS[target_tag]
    steps = 8 if dry else 1500
    for tk in tasks:
        ck_path = ckpt_dir / f"exp15a_target_{target_tag}_{tk}.pt"
        if resume and ck_path.is_file():
            continue
        _check_watchdog(t_start, max_minutes, f"target_adapter:{target_tag}:{tk}")
        task_tr = _make_task_15a(tk, dry=dry, for_train=True)
        task_ev = _make_task_15a(tk, dry=dry, for_train=False)
        m = LinearTransferModel(
            backbone=bb,
            input_dim=task_tr.input_dim,
            output_dim=task_tr.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=float(spec["calib_rms"])),
            init_seed=42,
            loss_kind=_task_loss_kind_15a(tk),
            pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
        ).to(device)
        tr_cfg = _make_transfer_train_cfg(
            tk,
            steps=steps,
            dry=dry,
            save_ckpt_path=ck_path,
            batch_size=64,
            lr=1e-3,
            seed=derive_seed(f"exp15a_target::{target_tag}::{tk}"),
        )
        train_transfer(m, task_tr, tr_cfg, device=device, verbose=not dry, eval_task=task_ev)
        del m
        _cleanup_cuda()


# ---------------------------------------------------------------------------
# Phase 1: Feynman v2 Synthesis, Lag-1 Verification, Transfer & Robotics
# ---------------------------------------------------------------------------

def run_phase_feynman_v2(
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
    phase_dir = out_dir / "phase_feynman_v2"
    phase_dir.mkdir(parents=True, exist_ok=True)
    transfer_path = phase_dir / "feynman_v2_transfer.json"
    robotics_path = phase_dir / "feynman_v2_robotics.json"

    feynman_op = _make_feynman_v2(compute_dtype, dry=dry).to(device)
    row_shuf_op = build_row_shuffle_feynman_v2(feynman_op, seed=43).to(device)

    lag1_check = verify_feynman_v2_lag1_sharpness(feynman_op, seq_len=64)
    if lag1_check["mean_p_prev"] <= 0.95:
        raise RuntimeError(
            f"Feynman v2 lag-1 sharpness check failed: mean_p_prev={lag1_check['mean_p_prev']:.4f} <= 0.95"
        )

    op_meta = {
        "d_model": feynman_op.hidden_dim,
        "n_layers": feynman_op.n_layers,
        "n_heads": feynman_op.n_heads,
        "head_dim": feynman_op.head_dim,
        "layer_rope_thetas": list(feynman_op.layer_rope_thetas),
        "total_params": feynman_op.total_param_count(),
        "mlp_params": feynman_op.mlp_param_count(),
        "state_dict_mb": feynman_op.state_dict_mb(),
        "lag1_sharpness": lag1_check,
    }
    print(
        f"[Exp15A feynman_v2] {op_meta['total_params']:,} params, {op_meta['mlp_params']} MLP, "
        f"{op_meta['state_dict_mb']:.3f} MB, lag1 P_prev={lag1_check['mean_p_prev']:.4f}",
        flush=True,
    )

    # 1. Frozen linear transfer on {c1a, c2, l4b, p2}
    if resume and _is_valid_json(transfer_path):
        print("[Exp15A feynman_v2:transfer] skipping (resume)", flush=True)
        transfer_payload = json.loads(transfer_path.read_text(encoding="utf-8"))
    else:
        steps = 8 if dry else 1500
        tr_results: dict[str, dict[str, Any]] = {}
        for vname, bb in (("feynman_v2", feynman_op), ("feynman_v2_row_shuffle", row_shuf_op)):
            tr_results[vname] = {}
            for tk in FEYNMAN_V2_TRANSFER_TASKS:
                _check_watchdog(t_start, max_minutes, f"feynman_v2:transfer:{vname}:{tk}")
                ck_path = ckpt_dir / f"exp15a_{vname}_{tk}.pt"
                task_tr = _make_task_15a(tk, dry=dry, for_train=True)
                task_ev = _make_task_15a(tk, dry=dry, for_train=False)
                m = LinearTransferModel(
                    backbone=bb,
                    input_dim=task_tr.input_dim,
                    output_dim=task_tr.output_dim,
                    stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                    init_seed=42,
                    loss_kind=_task_loss_kind_15a(tk),
                    pre_readout_rmsnorm=True,
                ).to(device)
                tr_cfg = _make_transfer_train_cfg(
                    tk,
                    steps=steps,
                    dry=dry,
                    save_ckpt_path=ck_path,
                    batch_size=64,
                    lr=1e-3,
                    seed=derive_seed(f"exp15a_{vname}::{tk}"),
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

    # 2. Closed-loop CL-Arm2Link + B=1 latency Hz & state_dict_mb
    if resume and _is_valid_json(robotics_path):
        print("[Exp15A feynman_v2:robotics] skipping (resume)", flush=True)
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
        for vname, bb in (("feynman_v2", feynman_op), ("feynman_v2_row_shuffle", row_shuf_op)):
            _check_watchdog(t_start, max_minutes, f"feynman_v2:robotics:{vname}")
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
                    seed=derive_seed(f"exp15a_rob::{vname}"),
                    verbose=not dry,
                )
                latency = _benchmark_b1_latency(
                    m,
                    env.input_dim,
                    seq_len=32,
                    device=device,
                    n_warmup=2 if dry else 5,
                    n_iters=5 if dry else 30,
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

    del feynman_op, row_shuf_op
    _cleanup_cuda()
    return {
        "operator": op_meta,
        "transfer": transfer_payload,
        "robotics": robotics_payload,
    }


# ---------------------------------------------------------------------------
# Phase 2: Plato's Key Orthogonal Procrustes vs Ridge + Permutation Null
# ---------------------------------------------------------------------------

def run_phase_procrustes(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
    evict_qwen3: bool = True,
) -> dict[str, Any]:
    phase_dir = out_dir / "phase_procrustes"
    phase_dir.mkdir(parents=True, exist_ok=True)
    out_path = phase_dir / "procrustes_stitch.json"

    if resume and _is_valid_json(out_path):
        print("[Exp15A procrustes] skipping (resume)", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    n_perm = 3 if dry else 10
    bs = 4 if dry else 32

    feynman_op = _make_feynman_v2(compute_dtype, dry=dry).to(device)
    split_feynman = feynman_op.n_layers // 2
    _ensure_feynman_adapters(
        feynman_op,
        PROCRUSTES_FEYNMAN_TASKS,
        ckpt_dir=ckpt_dir,
        device=device,
        dry=dry,
        resume=resume,
        t_start=t_start,
        max_minutes=max_minutes,
    )

    bb_q25 = _load_target_backbone("qwen25_7b", device=device, compute_dtype=compute_dtype, dry=dry)
    bb_q30 = _load_target_backbone("qwen3_30b", device=device, compute_dtype=compute_dtype, dry=dry)

    pairs_res: dict[str, Any] = {}
    try:
        _ensure_target_adapters(
            "qwen25_7b",
            bb_q25,
            PROCRUSTES_FEYNMAN_TASKS,
            ckpt_dir=ckpt_dir,
            device=device,
            dry=dry,
            resume=resume,
            t_start=t_start,
            max_minutes=max_minutes,
        )
        _ensure_target_adapters(
            "qwen3_30b",
            bb_q30,
            PROCRUSTES_FEYNMAN_TASKS,
            ckpt_dir=ckpt_dir,
            device=device,
            dry=dry,
            resume=resume,
            t_start=t_start,
            max_minutes=max_minutes,
        )

        def _load_model(tag: str, tk: str, task_ev: Any) -> tuple[nn.Module, int]:
            if tag == "feynman_v2":
                ck = ckpt_dir / f"exp15a_feynman_v2_{tk}.pt"
                m = _load_saved_transfer_model(
                    feynman_op,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    ck,
                    calib_rms=1.0,
                    pre_readout_rmsnorm=True,
                    loss_kind=_task_loss_kind_15a(tk),
                )
                assert m is not None
                return m.to(device).eval(), split_feynman
            spec = TARGET_SPECS[tag]
            bb = bb_q25 if tag == "qwen25_7b" else bb_q30
            ck = ckpt_dir / f"exp15a_target_{tag}_{tk}.pt"
            m = _load_saved_transfer_model(
                bb,
                task_ev.input_dim,
                task_ev.output_dim,
                ck,
                calib_rms=float(spec["calib_rms"]),
                pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                loss_kind=_task_loss_kind_15a(tk),
            )
            assert m is not None
            sp = 1 if dry else int(spec["split"])
            return m.to(device).eval(), sp

        pair_specs = [
            ("feynman_v2_vs_qwen25_7b", "feynman_v2", "qwen25_7b", PROCRUSTES_FEYNMAN_TASKS),
            ("feynman_v2_vs_qwen3_30b", "feynman_v2", "qwen3_30b", PROCRUSTES_FEYNMAN_TASKS),
            ("qwen3_30b_vs_qwen25_7b", "qwen3_30b", "qwen25_7b", PROCRUSTES_FRONTIER_TASKS),
        ]

        for pair_key, tag_a, tag_b, tasks in pair_specs:
            pair_tasks: dict[str, Any] = {}
            for tk in tasks:
                _check_watchdog(t_start, max_minutes, f"procrustes:{pair_key}:{tk}")
                task_ev = _make_task_15a(tk, dry=dry, for_train=False)
                m_a, sp_a = _load_model(tag_a, tk, task_ev)
                m_b, sp_b = _load_model(tag_b, tk, task_ev)
                try:
                    print(
                        f"[Exp15A procrustes] {tag_a}(s={sp_a}) <-> {tag_b}(s={sp_b}) [{tk}]",
                        flush=True,
                    )
                    pair_tasks[tk] = evaluate_procrustes_vs_ridge_stitch(
                        model_a=m_a,
                        model_b=m_b,
                        task=task_ev,
                        split_a=sp_a,
                        split_b=sp_b,
                        cal_length=cal_len,
                        test_length=test_len,
                        n_cal=n_cal,
                        n_test=n_test,
                        n_perm=n_perm,
                        device=device,
                        batch_size=bs,
                        trivial_metric=1.0,
                        perm_seed=derive_seed(f"exp15a_perm::{pair_key}::{tk}"),
                    )
                finally:
                    del m_a, m_b
                    _cleanup_cuda()
            pairs_res[pair_key] = {
                "model_a": tag_a,
                "model_b": tag_b,
                "tasks": pair_tasks,
            }
    finally:
        del feynman_op, bb_q25, bb_q30
        _cleanup_cuda()
        if not dry and not no_evict:
            _maybe_evict(TARGET_SPECS["qwen25_7b"]["repo_id"], "qwen25_7b", dry=dry, no_evict=no_evict)
            if evict_qwen3:
                _maybe_evict(TARGET_SPECS["qwen3_30b"]["repo_id"], "qwen3_30b", dry=dry, no_evict=no_evict)

    payload = {
        "cal_length": cal_len,
        "test_length": test_len,
        "n_cal": n_cal,
        "n_test": n_test,
        "n_perm": n_perm,
        "pairs": pairs_res,
    }
    _atomic_write_json(out_path, _strip_tensors_for_json(payload))
    return payload


# ---------------------------------------------------------------------------
# Phase 3: Lie-Trotter Sparse-Gated Contact Switch on Frozen Qwen3-30B-A3B
# ---------------------------------------------------------------------------

def run_phase_lie_trotter(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_dir = out_dir / "phase_lie_trotter"
    phase_dir.mkdir(parents=True, exist_ok=True)
    all_path = phase_dir / "lie_trotter_all.json"

    d_ff = 16 if dry else 256
    lambda_gate = 0.02
    steps = 4 if dry else 1500
    eval_len = 16 if dry else 64
    n_sel_eps = 8 if dry else 128

    need_any = any(
        not (resume and _is_valid_json(phase_dir / f"lie_trotter_{tk}.json"))
        for tk in LIE_TROTTER_TASKS
    )

    results_by_task: dict[str, Any] = {}
    if need_any:
        attn_slice = _load_target_backbone(
            "qwen3_30b", device=device, compute_dtype=compute_dtype, dry=dry, mode="pretrained"
        )
        rs_slice = _load_target_backbone(
            "qwen3_30b",
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            mode="row_shuffle",
            shuffle_seed=7,
        )
        try:
            for tk in LIE_TROTTER_TASKS:
                tk_path = phase_dir / f"lie_trotter_{tk}.json"
                if resume and _is_valid_json(tk_path):
                    results_by_task[tk] = json.loads(tk_path.read_text(encoding="utf-8"))
                    continue
                _check_watchdog(t_start, max_minutes, f"lie_trotter:{tk}")

                task_tr = _make_task_15a(tk, dry=dry, for_train=True)
                task_ev = _make_task_15a(tk, dry=dry, for_train=False)
                loss_kind = _task_loss_kind_15a(tk)

                tr_cfg = TrainConfig(
                    seed=derive_seed(f"exp15a_lt::{tk}"),
                    total_steps=steps,
                    batch_size=4 if dry else 32,
                    lr=3e-3,
                    warmup_steps=1 if dry else 100,
                    train_min_len=4 if dry else 8,
                    train_max_len=8 if dry else 32,
                    eval_lengths=(4, 8, 16) if dry else (16, 32, 64),
                    eval_every=max(2, steps // 2) if dry else 250,
                    eval_samples_per_length=4 if dry else 64,
                    eval_batch_size=4 if dry else 32,
                    log_every=max(2, steps // 2) if dry else 250,
                    loss_kind=loss_kind,
                )

                arms: dict[str, nn.Module] = {
                    "attn_only_no_mlp": LinearTransferModel(
                        attn_slice,
                        task_tr.input_dim,
                        task_tr.output_dim,
                        loss_kind=loss_kind,
                        stats_matcher=ScalarRMSMatcher(1.0),
                        pre_readout_rmsnorm=True,
                        init_seed=15101,
                    ),
                    "attn_only_plus_lie_trotter": LieTrotterContactSwitchModel(
                        attn_slice,
                        task_tr.input_dim,
                        task_tr.output_dim,
                        loss_kind=loss_kind,
                        d_ff=d_ff,
                        lambda_gate=lambda_gate,
                        gate_init_bias=-3.0,
                        init_seed=15101,
                    ),
                    "row_shuffle_plus_lie_trotter": LieTrotterContactSwitchModel(
                        rs_slice,
                        task_tr.input_dim,
                        task_tr.output_dim,
                        loss_kind=loss_kind,
                        d_ff=d_ff,
                        lambda_gate=lambda_gate,
                        gate_init_bias=-3.0,
                        init_seed=15101,
                    ),
                }

                tk_arms: dict[str, Any] = {}
                for arm_name, model_arm in arms.items():
                    model_arm = model_arm.to(device)
                    print(f"[Exp15A lie_trotter] {tk} :: {arm_name}", flush=True)
                    summary = train_transfer(
                        model_arm, task_tr, tr_cfg, device=device, verbose=not dry, eval_task=task_ev
                    )
                    arm_entry: dict[str, Any] = {
                        "eval": summary["final_eval"],
                        "trainable_params": model_arm.trainable_param_count(),
                        "frozen_params": model_arm.frozen_param_count(),
                    }
                    if isinstance(model_arm, LieTrotterContactSwitchModel):
                        sel = measure_contact_gate_selectivity(
                            model_arm,
                            task_ev,
                            length=eval_len,
                            n_episodes=n_sel_eps,
                            device=device,
                            batch_size=4 if dry else 32,
                            seed=derive_seed(f"exp15a_sel::{tk}::{arm_name}"),
                        )
                        arm_entry["gate_selectivity"] = sel
                    tk_arms[arm_name] = arm_entry
                    del model_arm
                    _cleanup_cuda()

                tk_payload = {
                    "task": tk,
                    "d_ff": d_ff,
                    "lambda_gate": lambda_gate,
                    "arms": tk_arms,
                }
                _atomic_write_json(tk_path, _strip_tensors_for_json(tk_payload))
                results_by_task[tk] = tk_payload
        finally:
            del attn_slice, rs_slice
            _cleanup_cuda()
            if not dry and not no_evict:
                _maybe_evict(
                    TARGET_SPECS["qwen3_30b"]["repo_id"], "qwen3_30b_lt", dry=dry, no_evict=no_evict
                )
    else:
        for tk in LIE_TROTTER_TASKS:
            tk_path = phase_dir / f"lie_trotter_{tk}.json"
            if _is_valid_json(tk_path):
                results_by_task[tk] = json.loads(tk_path.read_text(encoding="utf-8"))

    payload = {
        "d_ff": d_ff,
        "lambda_gate": lambda_gate,
        "tasks": results_by_task,
    }
    _atomic_write_json(all_path, _strip_tensors_for_json(payload))
    return payload


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 15A: Feynman v2, Plato's Key Procrustes, & Lie-Trotter Contact Switch"
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/borrowed_geometry/results/exp15a",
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
        help="Phases to run: subset of feynman_v2 procrustes lie_trotter.",
    )
    p.add_argument("--resume", action="store_true", help="Skip completed artifacts/checkpoints.")
    p.add_argument("--dry", action="store_true", help="Fast tiny CPU smoke mode.")
    p.add_argument("--max-minutes", type=float, default=0.0, help="Soft watchdog budget (0 = unlimited).")
    p.add_argument("--no-evict", action="store_true", help="Do not evict HF caches after use.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    compute_dtype = DTYPE_MAP[args.dtype]
    if device.type == "cpu" and compute_dtype == torch.bfloat16 and args.dry:
        # bf16 works on modern CPUs too; keep user dtype intact so < 2.1 MB check matches
        pass

    phases = _parse_phases(args.phases)
    summary: dict[str, Any] = {
        "experiment": "exp15a_feynman_procrustes",
        "phases_requested": phases,
        "device": str(device),
        "dtype": args.dtype,
        "dry": bool(args.dry),
        "status": "running",
        "phases": {},
    }

    try:
        if "feynman_v2" in phases:
            summary["phases"]["feynman_v2"] = run_phase_feynman_v2(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                t_start=t_start,
                max_minutes=float(args.max_minutes),
            )
        if "procrustes" in phases:
            summary["phases"]["procrustes"] = run_phase_procrustes(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                no_evict=bool(args.no_evict),
                t_start=t_start,
                max_minutes=float(args.max_minutes),
                evict_qwen3=("lie_trotter" not in phases),
            )
        if "lie_trotter" in phases:
            summary["phases"]["lie_trotter"] = run_phase_lie_trotter(
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                no_evict=bool(args.no_evict),
                t_start=t_start,
                max_minutes=float(args.max_minutes),
            )
        summary["status"] = "completed"
    except _WatchdogExceeded as exc:
        summary["status"] = "watchdog_stopped"
        summary["watchdog_reason"] = str(exc)
        print(f"[Exp15A] Watchdog stopped cleanly: {exc}", flush=True)

    summary["elapsed_sec"] = float(time.time() - t_start)
    _atomic_write_json(out_dir / "summary.json", _strip_tensors_for_json(summary))
    print(f"[Exp15A] Finished ({summary['status']}) in {summary['elapsed_sec']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
