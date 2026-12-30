#!/usr/bin/env python3
"""Exp 18B — Clean Leak-Free Replications & Confound Kill-Tests.

Eliminates every metal confound identified in the Borrowed Geometry hardening audit:
  - Deterministic ``init_seed`` on every ``LinearTransferModel`` candidate.
  - Strict ``val_tag != test_tag`` separation via ``lib/clean_adapter.py:fit_adapter_clean``
    (reporting BOTH ``primary_fixed_test`` and ``val_selected_test`` + full candidate log).
  - Strictly LOCKED ``pre_readout_rmsnorm`` across all candidates inside every arm.
  - Symmetric 3-candidate budget (``lr in {3e-3, 1e-2, 1e-3}``, matched ``1000`` steps)
    across EVERY arm INCLUDING ALL causal nulls (RowShuffle, no_selectivity, null_no_both).
  - Atomic per-item JSON writes (``<out_dir>/<suite>/<item_id>.json``) + live
    ``<out_dir>/progress.json`` + idempotent ``--resume`` for low-bid Vast.ai SPOT GPUs.

Four modular suites (selectable via ``--suites``):
  1. ``exp17r_clean_n3``:
       Zero-shot forgetting-factor gauge ``+ln(lambda)(i - j)`` across ``n=3`` seeds on
       Llama-3.1-8B, Qwen2.5-7B, ProGen2-medium (beta=2), Feynman v2, BLOOM-3B (alibi_scale),
       plus symmetric RowShuffle nulls (Llama, Qwen, Feynman v2) and clean RF on Llama-3.1-8B
       (``lam_1.00, lam_0.90, alibi_0.50, alibi_1.00``).
  2. ``llama_arm2link_reconcile``:
       Exact 3-arm causal decomposition of Llama-3.1-8B ``arm2link`` + ``quad2d`` on
       ``eval_seed=18430`` across ``n=3`` DAgger seeds (``bus_coupled_frz32_rmsT``,
       ``direct_linear_rmsT``, ``direct_linear_rmsF``), matched classical baselines
       (``Oracle, FF-RLS, NomPD``), and post-c933d66c8 ALiBi ``BLOOM-560M / BLOOM-1.1B``
       ``P_prev`` + ``Phi_Platonic`` verification.
  3. ``bamba_zamba2_matched``:
       Bamba-9B-v2 matched-``pre_rmsnorm`` kill-test (all 4 modes including symmetric
       ``null_no_both_0mlp`` at BOTH locked ``False`` and ``True``, ``n=2`` seeds) +
       Zamba2-2.7B matched ``pre_rmsnorm=False`` duality (4 modes, ``n=3`` seeds) +
       Zamba2-2.7B ``n=3`` DAgger robotics on ``arm2link`` & ``quad2d`` (``eval_seed=18430``).
  4. ``exp17o_matched_n3``:
       Matched-step (``1000`` steps), symmetric-null ``n=3`` duality check across
       ``mamba2_2.7b`` (``pre_rmsnorm=False`` & ``True``), ``mamba2_2.7b_no_sel``
       (``False`` & ``True``), ``llama31_8b`` (``False``), ``qwen25_7b`` (``False``),
       and ``qwen25_7b_rs`` (``False``).
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.metadata
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17j_zeroshot_robotics_teleport import (
    D_BUS,
    DEFAULT_CONTEXT_LEN,
    BusCoupledControllerModel,
    train_bus_adapter_on_test_tone,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
    _eval_cl_env,
)
from studies.borrowed_geometry.experiments.exp17m_ssm_non_transformer_universality import (
    SSM_MODEL_SPECS,
    build_recurrent_slice_from_model,
    load_recurrent_full_model,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    _predict_transfer_model,
    analyze_jacobian_physics,
    compute_shock_metrics,
    eval_analytical_c1a,
    eval_analytical_lds,
    extract_neural_c1a_preds_and_jacobian,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    sample_shock_c2_lds,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.experiments.exp17p_hybrid_pareto_dissection import (
    HYBRID_FAMILY_SPECS,
    FrozenHybridSlice,
    load_hybrid_full_model,
)
from studies.borrowed_geometry.experiments.exp17r_forgetting_gauge import (
    ForgettingGaugeBackbone,
)
from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.clean_adapter import (
    CandidateSpec,
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OracleController,
    evaluate_closed_loop_controller,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    compute_phi_platonic_and_beta_eff,
    is_valid_json,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


ALL_SUITES: tuple[str, ...] = (
    "exp17r_clean_n3",
    "llama_arm2link_reconcile",
    "bamba_zamba2_matched",
    "exp17o_matched_n3",
)

EXP17R_UNIVERSES: tuple[str, ...] = (
    "llama31_8b",
    "qwen25_7b",
    "progen2_medium",
    "feynman_v2",
    "bloom_3b",
    "llama31_8b_rs",
    "qwen25_7b_rs",
    "progen2_medium_rs",
    "feynman_v2_rs",
)

EXP17R_NULL_UNIVERSES: frozenset[str] = frozenset({
    "llama31_8b_rs",
    "qwen25_7b_rs",
    "progen2_medium_rs",
    "feynman_v2_rs",
})

EXP17R_LLAMA_RF_POINTS: tuple[tuple[str, str, float], ...] = (
    ("lam_0.90", "uniform_lambda", 0.90),
    ("alibi_0.50", "alibi_multiscale", 0.50),
    ("alibi_1.00", "alibi_multiscale", 1.00),
)

LLAMA_RECONCILE_ARMS: tuple[str, ...] = (
    "bus_coupled_frz32_rmsT",
    "direct_linear_rmsT",
    "direct_linear_rmsF",
)

ROBOTICS_ENVS: tuple[str, ...] = ("arm2link", "quad2d")
ROBOTICS_EVAL_SEED: int = 18430

HYBRID_MATCHED_MODES: tuple[str, ...] = (
    "hybrid_0mlp",
    "mamba_only_0mlp",
    "hybrid_no_sel_0mlp",
    "null_no_both_0mlp",
)

ZAMBA2_ROBOTICS_MODES: tuple[str, ...] = (
    "hybrid_0mlp",
    "mamba_only_0mlp",
)

EXP17O_MATCHED_SPECS: tuple[tuple[str, bool, bool], ...] = (
    # (model_tag, pre_readout_rmsnorm, is_null)
    ("mamba2_2.7b", False, False),
    ("mamba2_2.7b", True, False),
    ("mamba2_2.7b_no_sel", False, True),
    ("mamba2_2.7b_no_sel", True, True),
    ("llama31_8b", False, False),
    ("qwen25_7b", False, False),
    ("qwen25_7b_rs", False, True),
)

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}

ROBOTICS_METRIC_KEYS: tuple[str, ...] = (
    "pre_shock_rmse",
    "post_shock_rmse",
    "post_shock_rmse_alive",
    "median_post_rmse",
    "peak_overshoot",
    "settling_steps",
    "crash_rate",
    "n_crashed",
    "torque_mse_post",
)

DUALITY_METRIC_KEYS: tuple[str, ...] = (
    "k1",
    "k100",
    "k100_over_k1",
    "flush",
    "shC1a",
    "shC2",
    "shC2_hl",
    "lambda_eff",
    "cos_rls",
    "cos_ff90",
    "cos_ff80",
    "p_ff90_ctrl",
    "p_ffgd3_ctrl",
    "p_ff90_given_ffgd3",
)


# ---------------------------------------------------------------------------
# 1. Version Guard (Lesson 95b), Runtime Resolution, & Atomic Progress
# ---------------------------------------------------------------------------


def _parse_version_tuple(ver_str: str) -> tuple[int, ...]:
    nums = [int(tok) for tok in re.findall(r"\d+", str(ver_str))]
    if not nums:
        raise ValueError(f"Could not parse numeric version from {ver_str!r}")
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


def check_transformers_version(
    min_version: str | None = None,
    *,
    context: str = "exp18b",
) -> str:
    """Inspect installed ``transformers`` version strictly via ``importlib.metadata``
    BEFORE importing ``transformers`` (Lesson 95b).
    """
    try:
        installed = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"[{context}] Required package 'transformers' is not installed. "
            f"Install 'transformers>={min_version or '5.27.0'}' in preflight."
        ) from exc

    if min_version is not None:
        if _parse_version_tuple(installed) < _parse_version_tuple(min_version):
            raise RuntimeError(
                f"[{context}] Requires transformers >= {min_version} "
                f"(for Zamba2-2.7B num_mem_blocks=2 tie_weights_keys & Bamba-9B-v2 fixes; Lesson 95b), "
                f"but found transformers=={installed}. "
                f"Fix in Vast.ai preflight BEFORE importing transformers: "
                f"pip install --upgrade 'transformers>={min_version}'"
            )
    return installed


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_runtime(
    device_arg: str,
    dtype_arg: str,
    *,
    dry: bool,
    dryrun_cuda_bf16: bool,
) -> dict[str, Any]:
    """Resolve ``(device, compute_dtype, effective_dry, cuda_fallback_cpu)`` cleanly."""
    cuda_fallback_cpu = False
    if dryrun_cuda_bf16:
        effective_dry = True
        compute_dtype = torch.bfloat16
        if device_arg in ("auto", "cuda"):
            if torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
                cuda_fallback_cpu = True
                print(
                    "[Exp18B] --dryrun-cuda-bf16 requested without CUDA available; "
                    "falling back cleanly to CPU + bfloat16 synthetic verification.",
                    flush=True,
                )
        else:
            device = torch.device(device_arg)
            cuda_fallback_cpu = device.type != "cuda"
        return {
            "device": device,
            "compute_dtype": compute_dtype,
            "effective_dry": effective_dry,
            "dryrun_cuda_bf16": True,
            "cuda_fallback_cpu": cuda_fallback_cpu,
        }

    effective_dry = bool(dry)
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    key = dtype_arg.strip().lower()
    if effective_dry and device.type == "cpu":
        compute_dtype = torch.float32
    elif key == "auto":
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            compute_dtype = torch.float32
    else:
        if key not in DTYPE_MAP:
            raise ValueError(f"Unknown --dtype {dtype_arg!r}; expected one of {sorted(DTYPE_MAP)} or 'auto'")
        compute_dtype = DTYPE_MAP[key]

    return {
        "device": device,
        "compute_dtype": compute_dtype,
        "effective_dry": effective_dry,
        "dryrun_cuda_bf16": False,
        "cuda_fallback_cpu": False,
    }


def _parse_csv_tokens(raw: str) -> list[str]:
    return [tok.strip() for tok in str(raw).split(",") if tok.strip()]


def _parse_seeds(raw: str) -> list[int]:
    toks = _parse_csv_tokens(raw)
    if not toks:
        raise ValueError("--seeds must specify at least one integer seed")
    seeds = [int(t) for t in toks]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds contains duplicates: {seeds}")
    return seeds


def _is_valid_item_json(path: Path, expected_item_id: str | None = None) -> bool:
    if not is_valid_json(path):
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        if expected_item_id is not None and data.get("item_id") != expected_item_id:
            return False
        return True
    except Exception:
        return False


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _summarize_scalar_list(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(vals)
    if n == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0, "values": []}
    mean_v = float(sum(vals) / n)
    std_v = float(statistics.stdev(vals)) if n >= 2 else 0.0
    return {
        "mean": mean_v,
        "std": std_v,
        "min": float(min(vals)),
        "max": float(max(vals)),
        "n": n,
        "values": vals,
    }


class _ProgressTracker:
    """Atomically tracks per-suite item completion in ``<out_dir>/progress.json``."""

    def __init__(
        self,
        out_dir: Path,
        *,
        suites: Sequence[str],
        seeds: Sequence[int],
        runtime_meta: dict[str, Any],
        t0: float,
    ) -> None:
        self.out_dir = out_dir
        self.path = out_dir / "progress.json"
        self.t0 = float(t0)
        self.suites = list(suites)
        self.seeds = [int(s) for s in seeds]
        self.runtime_meta = dict(runtime_meta)
        self.expected: dict[str, list[str]] = {s: [] for s in self.suites}
        self.completed: dict[str, list[str]] = {s: [] for s in self.suites}
        self.status: dict[str, str] = {s: "pending" for s in self.suites}

    def register_expected(self, suite: str, item_ids: Sequence[str]) -> None:
        self.expected[suite] = list(item_ids)
        self.status[suite] = "running"
        self.flush()

    def mark_done(self, suite: str, item_id: str) -> None:
        done = self.completed.setdefault(suite, [])
        if item_id not in done:
            done.append(item_id)
        self.flush()

    def mark_suite_complete(self, suite: str) -> None:
        self.status[suite] = "completed"
        self.flush()

    def flush(self) -> None:
        counts = {
            s: {
                "done": len(self.completed.get(s, [])),
                "total": len(self.expected.get(s, [])),
                "status": self.status.get(s, "pending"),
            }
            for s in self.suites
        }
        payload = {
            "schema_version": SCHEMA_VERSION,
            "experiment": "exp18b_clean_replications",
            "suites_requested": self.suites,
            "seeds": self.seeds,
            "runtime": self.runtime_meta,
            "counts": counts,
            "completed_items": self.completed,
            "updated_at_unix": float(time.time()),
            "elapsed_sec": float(time.time() - self.t0),
        }
        atomic_write_json(self.path, strip_non_json(payload))


# ---------------------------------------------------------------------------
# 2. Shared Leak-Free Adapter Fitting & Coordinate-Free Duality Probes
# ---------------------------------------------------------------------------


def _compute_ff_nw_jacobian(xs: Tensor, *, lam: float = 0.90, tau: float = 1.0) -> Tensor:
    """Exact exponentially-weighted Nadaraya-Watson label-sensitivity Jacobian ``[B, T, T]``.
    ``J[b, t, s] = softmax_s( (x_t^T x_s)/(sqrt(d)*tau) + ln(lam)*(t - s) )`` for ``s < t``.
    """
    B, T, d = xs.shape
    xf = xs.double()
    dots = torch.bmm(xf, xf.transpose(1, 2)) / (math.sqrt(float(d)) * float(tau))  # [B, T, T]
    idx = torch.arange(T, dtype=torch.float64)
    dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0.0)
    mask = idx.unsqueeze(0) >= idx.unsqueeze(1)  # s >= t invalid
    logits = dots + math.log(float(lam)) * dist.unsqueeze(0)
    logits = logits.masked_fill(mask.unsqueeze(0), -1e30)
    J = torch.softmax(logits, dim=-1)
    J = J.masked_fill(mask.unsqueeze(0), 0.0)
    J[:, 0, :] = 0.0
    return J.float()


def _compute_ff_gd_kstep_jacobian(
    xs: Tensor, *, lam: float = 0.90, steps: int = 3, lr: float = 0.10
) -> Tensor:
    """Exact k-step exponentially-weighted GD label-sensitivity Jacobian ``[B, T, T]`` on
    ``L_t(w) = 0.5 * sum_{s < t} lam^(t-1-s) (x_s^T w - y_s)^2`` starting from ``w_0 = 0``.
    Linear in ``y_s``: ``w_k = M_k (X^T W y)`` where ``M_k = sum_{j=0}^{k-1} lr (I - lr H)^j``,
    so ``J[b, t, s] = x_t^T M_k x_s * lam^(t-1-s)``.
    """
    B, T, d = xs.shape
    xf = xs.double()
    J = torch.zeros((B, T, T), dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(B, d, d)
    for t in range(1, T):
        X = xf[:, :t, :]  # [B, t, d]
        exps = torch.arange(t - 1, -1, -1, dtype=torch.float64)
        w = (float(lam) ** exps).view(1, t, 1)  # [1, t, 1]
        Xw = X * w
        H = torch.bmm(Xw.transpose(1, 2), X) / float(max(t, 1))  # [B, d, d]
        # Scale lr safely by trace/d so steps never diverge
        A = eye - float(lr) * H
        M = torch.zeros_like(eye)
        P = eye.clone()
        for _ in range(int(steps)):
            M = M + float(lr) * P
            P = torch.bmm(P, A)
        # J[:, t, :t] = x_t^T M (X^T W / t)
        q = torch.bmm(xf[:, t : t + 1, :], M)  # [B, 1, d]
        J[:, t, :t] = torch.bmm(q, Xw.transpose(1, 2)).squeeze(1) / float(max(t, 1))
    return J.float()


def compute_per_cell_partial_corrs(
    jac_m: Tensor,
    algo_jacs: Mapping[str, Tensor],
    *,
    min_t: int = 8,
    max_lag: int = 8,
    n_boot: int = 200,
    seed: int = 18401,
) -> dict[str, Any]:
    """Strict per-``(t, s)``-cell lag-controlled partial correlations (100% mathematically
    invariant to EVERY deterministic envelope ``f(t, s)`` and EVERY additive content-blind
    recency bias ``c(t, s)``!).

    At every individual ``(t, s)`` cell with ``t >= min_t`` and ``1 <= t - s <= max_lag``,
    normalizes ``J[:, t, s]`` across episodes ``b = 0..B-1`` to zero mean & unit L2 norm,
    then computes OLS partial correlations across episodes with 200-resample episode bootstrap
    95% CIs:
      - ``p_ff90_given_rls_gd1_ffnw``       : P(FF-RLS 0.90 | Static RLS, GD_1step, FF-NW 0.90)
      - ``p_ffgd3_given_rls_gd1_ff90``      : P(FF-GD3 0.90 | Static RLS, GD_1step, FF-RLS 0.90)
      - ``p_ff90_given_rls_gd1_ffnw_ffgd3`` : P(FF-RLS 0.90 | Static RLS, GD_1step, FF-NW 0.90, FF-GD3 0.90)
    """
    B, T, _ = jac_m.shape
    cells = [
        (t, s)
        for t in range(int(min_t), T)
        for s in range(max(0, t - int(max_lag)), t)
    ]
    if B < 3 or not cells:
        zero_rec = {"point": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
        return {
            "n_episodes": int(B),
            "n_cells": int(len(cells)),
            "p_ff90_given_rls_gd1_ffnw": zero_rec,
            "p_ffgd3_given_rls_gd1_ff90": zero_rec,
            "p_ff90_given_rls_gd1_ffnw_ffgd3": zero_rec,
        }

    t_idx = torch.tensor([c[0] for c in cells], dtype=torch.long)
    s_idx = torch.tensor([c[1] for c in cells], dtype=torch.long)
    keys = ("rls_exact", "gd_1step", "ff_rls_090", "ff_nw_090", "ff_gd3_090")
    raw_m = jac_m[:, t_idx, s_idx].double()  # [B, C]
    raw_a = {k: algo_jacs[k][:B, t_idx, s_idx].double() for k in keys}

    def _pcorr_on_subset(ep_idx: Tensor) -> tuple[float, float, float]:
        def _norm_cell(X: Tensor) -> Tensor:
            Xc = X - X.mean(dim=0, keepdim=True)
            nrm = Xc.pow(2).sum(dim=0, keepdim=True).sqrt().clamp_min(1e-12)
            return (Xc / nrm).reshape(-1)

        ym = _norm_cell(raw_m[ep_idx])
        vecs = {k: _norm_cell(raw_a[k][ep_idx]) for k in keys}

        def _partial(y: Tensor, x_tgt: Tensor, ctrls: Sequence[Tensor]) -> float:
            C = torch.stack(list(ctrls), dim=1)  # [N, K]
            # Project out controls via fp64 lstsq
            coef_y = torch.linalg.lstsq(C, y.unsqueeze(1)).solution
            coef_x = torch.linalg.lstsq(C, x_tgt.unsqueeze(1)).solution
            ry = y - (C @ coef_y).squeeze(1)
            rx = x_tgt - (C @ coef_x).squeeze(1)
            den = float((ry.norm() * rx.norm()).item())
            if den < 1e-12:
                return 0.0
            val = float((ry @ rx).item() / den)
            return val if math.isfinite(val) else 0.0

        p1 = _partial(ym, vecs["ff_rls_090"], [vecs["rls_exact"], vecs["gd_1step"], vecs["ff_nw_090"]])
        p2 = _partial(ym, vecs["ff_gd3_090"], [vecs["rls_exact"], vecs["gd_1step"], vecs["ff_rls_090"]])
        p3 = _partial(ym, vecs["ff_rls_090"], [vecs["rls_exact"], vecs["gd_1step"], vecs["ff_nw_090"], vecs["ff_gd3_090"]])
        return p1, p2, p3

    full_idx = torch.arange(B, dtype=torch.long)
    pt1, pt2, pt3 = _pcorr_on_subset(full_idx)
    b1, b2, b3 = [], [], []
    if B >= 4 and int(n_boot) > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        eff_boot = min(int(n_boot), 40) if B <= 6 else int(n_boot)
        for _ in range(eff_boot):
            bi = torch.randint(0, B, (B,), generator=gen)
            v1, v2, v3 = _pcorr_on_subset(bi)
            b1.append(v1)
            b2.append(v2)
            b3.append(v3)

    def _pack(pt: float, bs: list[float]) -> dict[str, float]:
        if len(bs) < 5:
            return {"point": float(pt), "ci95_lo": float(pt), "ci95_hi": float(pt)}
        sbs = sorted(bs)
        lo = sbs[max(0, int(0.025 * len(sbs)))]
        hi = sbs[min(len(sbs) - 1, int(0.975 * len(sbs)))]
        return {"point": float(pt), "ci95_lo": float(lo), "ci95_hi": float(hi)}

    return {
        "n_episodes": int(B),
        "n_cells": int(len(cells)),
        "p_ff90_given_rls_gd1_ffnw": _pack(pt1, b1),
        "p_ffgd3_given_rls_gd1_ff90": _pack(pt2, b2),
        "p_ff90_given_rls_gd1_ffnw_ffgd3": _pack(pt3, b3),
    }


def _build_shared_duality_probes(
    *,
    dry: bool,
    n_eval: int,
    n_jac: int,
) -> dict[str, Any]:
    """Build exact Exp 17O/17R coordinate-free probe suites & analytical baselines.

    Uses ``kappas = (1.0, 100.0)`` in ``--dry`` and ``(1.0, 5.0, 20.0, 100.0)`` on GPU
    so both ``k1`` and ``k100`` keys exist uniformly across dry and full runs.
    """
    d_c1a = 4 if dry else 8
    d_c2 = 2 if dry else 4
    d_hi = 8 if dry else 16
    kappas = (1.0, 100.0) if dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if dry else 48
    n_stress_len = 16 if dry else 64
    shock_t = 8 if dry else 32
    eff_n_eval = 8 if dry else int(n_eval)
    eff_n_jac = 4 if dry else int(n_jac)
    min_t_jac = 4 if dry else 8

    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(
        16 if dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201
    )
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)
    b_jac, xs_jac, ys_jac, _ = sample_anisotropic_c1a(
        eff_n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211
    )
    kappa_batches = {
        f"k{int(kap)}": sample_anisotropic_c1a(
            eff_n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13
        )
        for ki, kap in enumerate(kappas)
    }
    b_shock_c1a, xs_sh, ys_sh, _ = sample_shock_c1a(
        eff_n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251
    )
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(
        eff_n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261
    )

    algo_jacs: dict[str, Tensor] = {}
    algo_preds_jac: dict[str, Tensor] = {}
    algo_summary: dict[str, Any] = {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        p_j, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_preds_jac[algo] = p_j
        algo_jacs[algo] = j_all[:eff_n_jac]

    # Exact extra reference Jacobians for lag-controlled per-cell partial correlation:
    # (1) ff_nw_090: exponentially-weighted Nadaraya-Watson (lambda=0.90)
    # (2) ff_gd3_090: 3-step exponentially-weighted GD on sum w_s (x_s^T w - y_s)^2 (lambda=0.90)
    algo_jacs["ff_nw_090"] = _compute_ff_nw_jacobian(xs_jac[:eff_n_jac], lam=0.90, tau=1.0)
    algo_jacs["ff_gd3_090"] = _compute_ff_gd_kstep_jacobian(xs_jac[:eff_n_jac], lam=0.90, steps=3, lr=0.10)

    rls_jac_ref = algo_jacs["rls_exact"]
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        j_st = analyze_jacobian_physics(algo_jacs[algo], rls_jac_ref, min_t=min_t_jac)
        k_m = {
            kk: float(
                ((eval_analytical_c1a(algo, xk, yk, **hp)[0][:, min_t_jac:] - yk.squeeze(-1)[:, min_t_jac:]) ** 2)
                .mean()
                .item()
            )
            for kk, (_, xk, yk, _) in kappa_batches.items()
        }
        p_s, j_s = eval_analytical_c1a(algo, xs_sh, ys_sh, **hp)
        algo_summary[algo] = {
            "hparams": algo_hparams[algo],
            "jacobian": j_st,
            "kappa_mse": k_m,
            "shock_c1a": compute_shock_metrics(p_s, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=j_s[:eff_n_jac]),
        }

    lds_algo_summary = {
        la: compute_shock_metrics(eval_analytical_lds(la, xs_c2_sh, xtgt_c2_sh, alpha=0.05), xtgt_c2_sh, shock_step=shock_t)
        for la in ("rls_lds", "ff_rls_lds_090", "ff_rls_lds_080", "persistence")
    }

    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False

    return {
        "d_c1a": d_c1a,
        "d_c2": d_c2,
        "d_hi": d_hi,
        "kappas": kappas,
        "min_t_jac": min_t_jac,
        "shock_t": shock_t,
        "n_eval": eff_n_eval,
        "n_jac": eff_n_jac,
        "valid_tril": valid_tril,
        "b_jac": b_jac,
        "y_true_j": ys_jac.squeeze(-1)[:, min_t_jac:],
        "kappa_batches": kappa_batches,
        "b_shock_c1a": b_shock_c1a,
        "ys_sh": ys_sh,
        "b_shock_c2": b_shock_c2,
        "xtgt_c2_sh": xtgt_c2_sh,
        "algo_jacs": algo_jacs,
        "algo_preds_jac": algo_preds_jac,
        "rls_jac_ref": rls_jac_ref,
        "algo_summary": algo_summary,
        "lds_algo_summary": lds_algo_summary,
        "c1a_task": InContextLinearRegressionTask(d=d_c1a, noise_std=0.1),
        "c1a_hi_task": InContextLinearRegressionTask(d=d_hi, noise_std=0.1),
        "c2_task": InContextLDSTask(d=d_c2),
    }


def _fit_clean_task(
    backbone: nn.Module,
    task: Any,
    *,
    suite_name: str,
    task_tag: str,
    seed: int,
    train_steps: int,
    batch_size: int,
    pre_readout_rmsnorm: bool,
    device: torch.device,
    dry: bool,
) -> tuple[LinearTransferModel, dict[str, Any]]:
    """Run strictly leak-free 3-candidate ``fit_adapter_clean`` with locked ``pre_readout_rmsnorm``.

    Every arm AND every null control calls this exact helper with identical candidate
    count (3), identical ``lr in {3e-3, 1e-2, 1e-3}``, identical ``train_steps``,
    deterministic ``init_seed``, and strictly disjoint ``val_tag != test_tag``.
    """
    cands: list[CandidateSpec] = default_clean_schedule(
        base_steps=int(train_steps),
        base_seed=int(seed),
        primary_lr=3e-3,
        alt_lrs=(1e-2, 1e-3),
    )
    val_tag = f"exp18b_{suite_name}_{task_tag}_val_v1"
    test_tag = f"exp18b_{suite_name}_{task_tag}_test_v1"
    return fit_adapter_clean(
        backbone=backbone,
        task=task,
        device=device,
        candidates=cands,
        batch_size=int(batch_size),
        train_min_len=16,
        train_max_len=16,
        eval_lengths=(16, 32, 64),
        val_samples_per_length=256,
        test_samples_per_length=512,
        val_tag=val_tag,
        test_tag=test_tag,
        pre_readout_rmsnorm=bool(pre_readout_rmsnorm),
        use_rms_matcher=True,
        rms_init=1.0,
        weight_decay=0.01,
        dry=bool(dry),
    )


@torch.no_grad()
def _eval_duality_probes(
    *,
    c1a_mod: nn.Module,
    c2_mod: nn.Module,
    probes: dict[str, Any],
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    """Evaluate disjoint coordinate-free probes: k1, k100, flush, shC1a, shC2, cos(J, RLS/FF90/FF80)."""
    d_c1a = probes["d_c1a"]
    min_t_jac = probes["min_t_jac"]
    shock_t = probes["shock_t"]
    n_eval = probes["n_eval"]
    n_jac = probes["n_jac"]
    valid_tril = probes["valid_tril"]
    y_true_j = probes["y_true_j"]
    eb = min(32, max(8, int(batch_size)))

    c1a_mod.eval()
    c2_mod.eval()

    # 1. Coordinate-free Jacobian & analytical cosine alignments
    p_j, jac_m = extract_neural_c1a_preds_and_jacobian(
        c1a_mod,
        probes["b_jac"],
        d=d_c1a,
        device=device,
        eps=0.02,
        eval_batch_size=eb,
        jac_episodes=n_jac,
    )
    jac_stats = analyze_jacobian_physics(jac_m, probes["rls_jac_ref"], min_t=min_t_jac)
    err_m = (p_j[:, min_t_jac:] - y_true_j).reshape(-1)
    jm_flat = jac_m[:, valid_tril].reshape(-1)

    jac_cos_vs_algos: dict[str, float] = {}
    err_corr_vs_algos: dict[str, float] = {}
    for algo in ANALYTICAL_ALGOS:
        err_a = (probes["algo_preds_jac"][algo][:, min_t_jac:] - y_true_j).reshape(-1)
        if err_m.std() > 1e-8 and err_a.std() > 1e-8:
            ec = float(torch.corrcoef(torch.stack([err_m, err_a]))[0, 1].item())
        else:
            ec = 0.0
        err_corr_vs_algos[algo] = ec if math.isfinite(ec) else 0.0
        ja_flat = probes["algo_jacs"][algo][:, valid_tril].reshape(-1)
        cos = float((jm_flat @ ja_flat) / (jm_flat.norm() * ja_flat.norm()).clamp_min(1e-12))
        jac_cos_vs_algos[algo] = cos if math.isfinite(cos) else 0.0

    # Strict per-(t, s)-cell lag-controlled partial correlations (invariant to ANY deterministic
    # envelope f(t, s) or additive recency bias c(t, s)!).
    per_cell_stats = compute_per_cell_partial_corrs(
        jac_m, probes["algo_jacs"], min_t=min_t_jac, max_lag=8, n_boot=200, seed=18401
    )

    # 2. Condition-number stress (k1 .. k100)
    k_mse: dict[str, float] = {}
    for kkey, (bk, _, yk, _) in probes["kappa_batches"].items():
        pk, _ = extract_neural_c1a_preds_and_jacobian(
            c1a_mod,
            bk,
            d=d_c1a,
            device=device,
            eps=0.02,
            eval_batch_size=eb,
            jac_episodes=0,
        )
        yt_k = yk.squeeze(-1)[:, min_t_jac:]
        k_mse[kkey] = float(((pk[:, min_t_jac:] - yt_k) ** 2).mean().item())

    # 3. C1a mid-context shock + Jacobian flush ratio
    p_sh_c1a, jac_sh_c1a = extract_neural_c1a_preds_and_jacobian(
        c1a_mod,
        probes["b_shock_c1a"],
        d=d_c1a,
        device=device,
        eps=0.02,
        eval_batch_size=eb,
        jac_episodes=min(12, n_jac),
    )
    shock_c1a_stats = compute_shock_metrics(
        p_sh_c1a, probes["ys_sh"].squeeze(-1), shock_step=shock_t, jac_shock=jac_sh_c1a
    )

    # 4. C2 LDS mid-context dynamics shock
    p_c2_chunks: list[Tensor] = []
    for i in range(0, n_eval, eb):
        out = _predict_transfer_model(c2_mod, probes["b_shock_c2"].inputs[i : i + eb].to(device))
        p_c2_chunks.append(out[:, 1:, :].float().cpu())
    p_sh_c2 = torch.cat(p_c2_chunks, dim=0)
    shock_c2_stats = compute_shock_metrics(p_sh_c2, probes["xtgt_c2_sh"], shock_step=shock_t)

    k1 = float(k_mse["k1"])
    k100 = float(k_mse["k100"])
    flat_metrics = {
        "k1": k1,
        "k100": k100,
        "k100_over_k1": float(k100 / max(k1, 1e-8)),
        "flush": float(shock_c1a_stats["shock_flush_ratio_stale_over_fresh"]),
        "shC1a": float(shock_c1a_stats["late_post_mse"]),
        "shC2": float(shock_c2_stats["late_post_mse"]),
        "shC2_hl": float(shock_c2_stats["recovery_half_life_steps"]),
        "lambda_eff": float(jac_stats["lambda_eff"]),
        "cos_rls": float(jac_cos_vs_algos["rls_exact"]),
        "cos_ff90": float(jac_cos_vs_algos["ff_rls_090"]),
        "cos_ff80": float(jac_cos_vs_algos["ff_rls_080"]),
        "p_ff90_ctrl": float(per_cell_stats["p_ff90_given_rls_gd1_ffnw"]["point"]),
        "p_ffgd3_ctrl": float(per_cell_stats["p_ffgd3_given_rls_gd1_ff90"]["point"]),
        "p_ff90_given_ffgd3": float(per_cell_stats["p_ff90_given_rls_gd1_ffnw_ffgd3"]["point"]),
    }

    return {
        "metrics": flat_metrics,
        "jacobian": jac_stats,
        "per_cell_partial_corrs": per_cell_stats,
        "jac_cos_vs_algos": jac_cos_vs_algos,
        "err_corr_vs_algos": err_corr_vs_algos,
        "kappa_mse": k_mse,
        "shock_c1a": shock_c1a_stats,
        "shock_c2": shock_c2_stats,
    }


def _aggregate_duality_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate clean fit metrics + duality probe metrics across seeds."""
    out: dict[str, Any] = {
        "n_seeds": len(records),
        "c1a_primary_fixed_test": _summarize_scalar_list(
            [r["c1a_fit"]["primary_fixed_test_max_len"] for r in records]
        ),
        "c1a_val_selected_test": _summarize_scalar_list(
            [r["c1a_fit"]["val_selected_test_max_len"] for r in records]
        ),
        "c2_primary_fixed_test": _summarize_scalar_list(
            [r["c2_fit"]["primary_fixed_test_max_len"] for r in records]
        ),
        "c2_val_selected_test": _summarize_scalar_list(
            [r["c2_fit"]["val_selected_test_max_len"] for r in records]
        ),
    }
    if records and "d16_fit" in records[0] and records[0]["d16_fit"] is not None:
        out["d16_primary_fixed_test"] = _summarize_scalar_list(
            [r["d16_fit"]["primary_fixed_test_max_len"] for r in records]
        )
        out["d16_val_selected_test"] = _summarize_scalar_list(
            [r["d16_fit"]["val_selected_test_max_len"] for r in records]
        )
    out["duality"] = {
        mk: _summarize_scalar_list([r["duality"]["metrics"].get(mk, float("nan")) for r in records])
        for mk in DUALITY_METRIC_KEYS
    }
    return out


# ---------------------------------------------------------------------------
# 3. Suite 1: exp17r_clean_n3 (Forgetting Gauge Clean n=3 + Symmetric Nulls + RF)
# ---------------------------------------------------------------------------


def _load_exp17r_universe(
    univ_key: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[ForgettingGaugeBackbone, dict[str, Any]]:
    """Load any of the 8 Suite-1 universes (5 pretrained + 3 RowShuffle nulls) into
    ``ForgettingGaugeBackbone`` honoring ``compute_dtype`` in both dry/bf16 and full GPU runs.
    """
    is_rs = univ_key.endswith("_rs")
    base_key = univ_key[:-3] if is_rs else univ_key
    mode = "row_shuffle" if is_rs else "pretrained"

    if base_key == "feynman_v2":
        d = 32 if dry else 512
        op = build_feynman_v2_operator(
            d_model=d,
            n_layers=4,
            n_heads=8,
            head_dim=d // 8,
            compute_dtype=compute_dtype,
            seed=42,
        ).to(device).eval()
        if is_rs:
            op = build_row_shuffle_feynman_v2(op, seed=43).to(device).eval()
        bb = ForgettingGaugeBackbone("feynman_v2", compute_dtype=compute_dtype, feynman_op=op).to(device)
        return bb, {
            "repo": f"analytical/{univ_key}",
            "slice": [0, 3],
            "mode": mode,
            "is_null": is_rs,
            "pre_readout_rmsnorm": False,
        }

    if base_key == "progen2_medium":
        if dry:
            ps = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=2,
                embed_dim=32,
                n_head=4,
                rotary_dim=4,
                seed=17105,
                mode=mode,
                beta=2.0,
                device=device,
            )
            ps = ps.to(device=device, dtype=compute_dtype)
            ps.compute_dtype = compute_dtype
        else:
            ps = FrozenProGenAttnSlice.from_pretrained_safetensors(
                str(PROGEN2_SPECS["progen2_medium"]["repo"]),
                start=0,
                end=7,
                compute_dtype=compute_dtype,
                mode=mode,
                beta=2.0,
                device=device,
            )
        bb = ForgettingGaugeBackbone("progen2_medium", compute_dtype=ps.compute_dtype, progen_slice=ps).to(device)
        return bb, {
            "repo": str(PROGEN2_SPECS["progen2_medium"]["repo"]),
            "slice": [0, 1] if dry else [0, 7],
            "beta": 2.0,
            "mode": mode,
            "is_null": is_rs,
            "pre_readout_rmsnorm": False,
        }

    if base_key in ("llama31_8b", "qwen25_7b"):
        if dry:
            if base_key == "qwen25_7b":
                from transformers import Qwen2Config, Qwen2ForCausalLM

                cfg = Qwen2Config(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=256,
                )
                cfg._attn_implementation = "eager"
                torch.manual_seed(17501)
                m = Qwen2ForCausalLM(cfg).eval()
            else:
                from transformers import LlamaConfig, LlamaForCausalLM

                cfg = LlamaConfig(
                    vocab_size=64,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=256,
                )
                cfg._attn_implementation = "eager"
                torch.manual_seed(17502)
                m = LlamaForCausalLM(cfg).eval()
            sl = FrozenHFSlice.from_hf_model(
                m,
                start=0,
                end=1,
                compute_dtype=compute_dtype,
                mode=mode,
                zero_mlp=True,
                shuffle_seed=17550,
            ).to(device)
            del m
            bb = ForgettingGaugeBackbone(base_key, compute_dtype=compute_dtype, hf_slice=sl).to(device)
            return bb, {
                "repo": f"dry/{univ_key}",
                "slice": [0, 1],
                "mode": mode,
                "is_null": is_rs,
                "pre_readout_rmsnorm": False,
            }

        repo = "NousResearch/Meta-Llama-3.1-8B" if base_key == "llama31_8b" else "Qwen/Qwen2.5-7B"
        lo, hi = (11, 18) if base_key == "llama31_8b" else (10, 17)
        sl = FrozenHFSlice.from_pretrained_selective(
            repo,
            start=lo,
            end=hi,
            compute_dtype=compute_dtype,
            mode=mode,
            zero_mlp=True,
            shuffle_seed=17550,
            grad_checkpointing=False,
            device=device,
        )
        bb = ForgettingGaugeBackbone(base_key, compute_dtype=compute_dtype, hf_slice=sl).to(device)
        return bb, {
            "repo": repo,
            "slice": [lo, hi],
            "mode": mode,
            "is_null": is_rs,
            "pre_readout_rmsnorm": False,
        }

    if base_key == "bloom_3b":
        from transformers import BloomConfig, BloomModel

        if dry:
            cfg = BloomConfig(hidden_size=32, n_layer=2, n_head=4, vocab_size=64)
            torch.manual_seed(17503)
            m = BloomModel(cfg).eval()
            lo, hi = 0, 1
        else:
            print("[Exp18B Suite 1] Loading bigscience/bloom-3b (0%-MLP L10..17)...", flush=True)
            m = BloomModel.from_pretrained("bigscience/bloom-3b", dtype=compute_dtype, low_cpu_mem_usage=True).eval()
            cfg = m.config
            lo, hi = 10, 17
        lyrs = nn.ModuleList([copy.deepcopy(m.h[i]) for i in range(lo, hi + 1)])
        for b in lyrs:
            b.mlp = nn.Identity()
        n_head = int(cfg.n_head)
        h_dim = int(cfg.hidden_size)
        del m
        _cleanup_mem()
        bb = ForgettingGaugeBackbone(
            "bloom_3b",
            compute_dtype=compute_dtype,
            bloom_layers=lyrs.to(device=device, dtype=compute_dtype),
            bloom_num_heads=n_head,
            bloom_hidden_dim=h_dim,
        ).to(device)
        return bb, {
            "repo": "bigscience/bloom-3b",
            "slice": [lo, hi],
            "mode": "pretrained",
            "is_null": False,
            "pre_readout_rmsnorm": False,
        }

    raise ValueError(f"Unknown Suite 1 universe {univ_key!r}")


def _suite1_zr_schedule(univ_key: str) -> list[tuple[str, str, float]]:
    if univ_key == "bloom_3b":
        return [
            ("alibi_scale_1.00", "alibi_scale", 1.00),
            ("alibi_clip_k2", "alibi_clip", 2.00),
            ("alibi_clip_k1", "alibi_clip", 1.00),
            ("alibi_scale_0.50", "alibi_scale", 0.50),
            ("alibi_scale_0.00", "alibi_scale", 0.00),
        ]
    if univ_key in EXP17R_NULL_UNIVERSES:
        return [
            ("lam_1.00", "uniform_lambda", 1.00),
            ("lam_0.94", "uniform_lambda", 0.94),
            ("lam_0.90", "uniform_lambda", 0.90),
            ("lam_0.85", "uniform_lambda", 0.85),
        ]
    return [
        ("lam_1.00", "uniform_lambda", 1.00),
        ("lam_0.95", "uniform_lambda", 0.95),
        ("lam_0.90", "uniform_lambda", 0.90),
        ("lam_0.85", "uniform_lambda", 0.85),
        ("lam_0.80", "uniform_lambda", 0.80),
    ]


def run_suite_exp17r_clean_n3(
    *,
    out_dir: Path,
    seeds: Sequence[int],
    probes: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    resume: bool,
    dry: bool,
    evict_cache: bool,
    s3_sync_prefix: str | None,
    tracker: _ProgressTracker,
) -> dict[str, Any]:
    suite = "exp17r_clean_n3"
    suite_dir = out_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)
    t0_s = time.time()

    expected_ids: list[str] = []
    for u in EXP17R_UNIVERSES:
        for sd in seeds:
            expected_ids.append(f"{u}__s{sd}")
    for d_tag, _, _ in EXP17R_LLAMA_RF_POINTS:
        for sd in seeds:
            expected_ids.append(f"llama31_8b__rf__{d_tag}__s{sd}")
    for u in EXP17R_NULL_UNIVERSES:
        for sd in seeds:
            expected_ids.append(f"{u}__rf__lam_0.90__s{sd}")
    tracker.register_expected(suite, expected_ids)

    zr_items: dict[str, list[dict[str, Any]]] = {u: [] for u in EXP17R_UNIVERSES}
    llama_rf_items: dict[str, list[dict[str, Any]]] = {
        "lam_1.00": [],
        **{d_tag: [] for d_tag, _, _ in EXP17R_LLAMA_RF_POINTS},
    }
    null_rf_items: dict[str, list[dict[str, Any]]] = {u: [] for u in EXP17R_NULL_UNIVERSES}

    for univ in EXP17R_UNIVERSES:
        zr_sched = _suite1_zr_schedule(univ)
        needed_zr_seeds: list[int] = []
        for sd in seeds:
            iid = f"{univ}__s{sd}"
            ipath = suite_dir / f"{iid}.json"
            if resume and _is_valid_item_json(ipath, iid):
                rec = _load_json(ipath)
                zr_items[univ].append(rec)
                if univ == "llama31_8b":
                    llama_rf_items["lam_1.00"].append(
                        {
                            "item_id": f"llama31_8b__rf__lam_1.00__s{sd}",
                            "seed": int(sd),
                            "dial_tag": "lam_1.00",
                            "c1a_fit": rec["c1a_fit"],
                            "c2_fit": rec["c2_fit"],
                            "duality": rec["zero_retrain"]["lam_1.00"],
                        }
                    )
                tracker.mark_done(suite, iid)
            else:
                needed_zr_seeds.append(int(sd))

        needed_rf_jobs: list[tuple[str, str, float, int]] = []
        if univ == "llama31_8b":
            for d_tag, d_mode, d_param in EXP17R_LLAMA_RF_POINTS:
                for sd in seeds:
                    iid = f"llama31_8b__rf__{d_tag}__s{sd}"
                    ipath = suite_dir / f"{iid}.json"
                    if resume and _is_valid_item_json(ipath, iid):
                        llama_rf_items[d_tag].append(_load_json(ipath))
                        tracker.mark_done(suite, iid)
                    else:
                        needed_rf_jobs.append((d_tag, d_mode, d_param, int(sd)))

        # Also run 1 Refit point (lam_0.90) on every RowShuffle null to test whether
        # random weights + Refit can exploit recency shortcuts on C2 or C1a!
        needed_null_rf_seeds: list[int] = []
        if univ in EXP17R_NULL_UNIVERSES:
            for sd in seeds:
                iid_rf = f"{univ}__rf__lam_0.90__s{sd}"
                ipath_rf = suite_dir / f"{iid_rf}.json"
                if resume and _is_valid_item_json(ipath_rf, iid_rf):
                    null_rf_items[univ].append(_load_json(ipath_rf))
                    tracker.mark_done(suite, iid_rf)
                else:
                    needed_null_rf_seeds.append(int(sd))

        if not needed_zr_seeds and not needed_rf_jobs and not needed_null_rf_seeds:
            print(f"[Exp18B Suite 1] Resumed all completed items for {univ}.", flush=True)
            continue

        print(f"\n[Exp18B Suite 1] === Loading universe: {univ} ===", flush=True)
        bb, meta = _load_exp17r_universe(univ, device=device, compute_dtype=compute_dtype, dry=dry)
        base_tag, base_mode, base_param = zr_sched[0]

        for sd in needed_zr_seeds:
            t_item = time.time()
            iid = f"{univ}__s{sd}"
            bb.set_gauge(base_mode, base_param)
            c1a_mod, c1a_fit = _fit_clean_task(
                bb,
                probes["c1a_task"],
                suite_name=suite,
                task_tag="c1a",
                seed=sd,
                train_steps=train_steps,
                batch_size=batch_size,
                pre_readout_rmsnorm=False,
                device=device,
                dry=dry,
            )
            c2_mod, c2_fit = _fit_clean_task(
                bb,
                probes["c2_task"],
                suite_name=suite,
                task_tag="c2",
                seed=sd + 5000,
                train_steps=train_steps,
                batch_size=batch_size,
                pre_readout_rmsnorm=False,
                device=device,
                dry=dry,
            )

            zr_res: dict[str, Any] = {}
            for d_tag, d_mode, d_param in zr_sched:
                bb.set_gauge(d_mode, d_param)
                ev = _eval_duality_probes(
                    c1a_mod=c1a_mod,
                    c2_mod=c2_mod,
                    probes=probes,
                    device=device,
                    batch_size=batch_size,
                )
                ev["gauge_mode"] = d_mode
                ev["gauge_param"] = float(d_param)
                zr_res[d_tag] = ev
                fm = ev["metrics"]
                print(
                    f"  [S1 ZR {univ:15s} s={sd:3d} | {d_tag:16s}] "
                    f"k1={fm['k1']:.3f} k100={fm['k100']:.3f} flush={fm['flush']:.3f} "
                    f"shC1a={fm['shC1a']:.3f} shC2={fm['shC2']:.3f} "
                    f"cos(RLS/FF90/FF80)={fm['cos_rls']:.3f}/{fm['cos_ff90']:.3f}/{fm['cos_ff80']:.3f}",
                    flush=True,
                )

            rec = {
                "schema_version": SCHEMA_VERSION,
                "suite": suite,
                "item_id": iid,
                "kind": "zero_retrain",
                "universe": univ,
                "is_null": bool(univ in EXP17R_NULL_UNIVERSES),
                "seed": int(sd),
                "pre_readout_rmsnorm": False,
                "meta": meta,
                "baseline_anchor": base_tag,
                "c1a_fit": c1a_fit,
                "c2_fit": c2_fit,
                "zero_retrain": zr_res,
                "elapsed_sec": float(time.time() - t_item),
            }
            atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
            zr_items[univ].append(rec)
            if univ == "llama31_8b":
                llama_rf_items["lam_1.00"].append(
                    {
                        "item_id": f"llama31_8b__rf__lam_1.00__s{sd}",
                        "seed": int(sd),
                        "dial_tag": "lam_1.00",
                        "c1a_fit": c1a_fit,
                        "c2_fit": c2_fit,
                        "duality": zr_res["lam_1.00"],
                    }
                )
            tracker.mark_done(suite, iid)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            del c1a_mod, c2_mod
            _cleanup_mem()

        # Clean RF on Llama-3.1-8B (lam_0.90, alibi_0.50, alibi_1.00) with locked pre_rmsnorm=False
        for d_tag, d_mode, d_param, sd in needed_rf_jobs:
            t_item = time.time()
            iid = f"llama31_8b__rf__{d_tag}__s{sd}"
            bb.set_gauge(d_mode, d_param)
            c1a_rf, c1a_fit = _fit_clean_task(
                bb,
                probes["c1a_task"],
                suite_name=suite,
                task_tag="c1a",
                seed=sd,
                train_steps=train_steps,
                batch_size=batch_size,
                pre_readout_rmsnorm=False,
                device=device,
                dry=dry,
            )
            c2_rf, c2_fit = _fit_clean_task(
                bb,
                probes["c2_task"],
                suite_name=suite,
                task_tag="c2",
                seed=sd + 5000,
                train_steps=train_steps,
                batch_size=batch_size,
                pre_readout_rmsnorm=False,
                device=device,
                dry=dry,
            )
            ev_rf = _eval_duality_probes(
                c1a_mod=c1a_rf,
                c2_mod=c2_rf,
                probes=probes,
                device=device,
                batch_size=batch_size,
            )
            ev_rf["gauge_mode"] = d_mode
            ev_rf["gauge_param"] = float(d_param)
            fm = ev_rf["metrics"]
            print(
                f"  [S1 RF llama31_8b      s={sd:3d} | {d_tag:16s}] "
                f"k1={fm['k1']:.3f} k100={fm['k100']:.3f} flush={fm['flush']:.3f} "
                f"shC1a={fm['shC1a']:.3f} shC2={fm['shC2']:.3f} "
                f"cos(RLS/FF90/FF80)={fm['cos_rls']:.3f}/{fm['cos_ff90']:.3f}/{fm['cos_ff80']:.3f}",
                flush=True,
            )
            rf_rec = {
                "schema_version": SCHEMA_VERSION,
                "suite": suite,
                "item_id": iid,
                "kind": "refit",
                "universe": "llama31_8b",
                "dial_tag": d_tag,
                "gauge_mode": d_mode,
                "gauge_param": float(d_param),
                "is_null": False,
                "seed": int(sd),
                "pre_readout_rmsnorm": False,
                "meta": meta,
                "c1a_fit": c1a_fit,
                "c2_fit": c2_fit,
                "duality": ev_rf,
                "elapsed_sec": float(time.time() - t_item),
            }
            atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rf_rec))
            llama_rf_items[d_tag].append(rf_rec)
            tracker.mark_done(suite, iid)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            del c1a_rf, c2_rf
            _cleanup_mem()

        # Refit lam_0.90 on RowShuffle nulls (adversarial recency-shortcut check!)
        for sd in needed_null_rf_seeds:
            t_item = time.time()
            iid_rf = f"{univ}__rf__lam_0.90__s{sd}"
            bb.set_gauge("uniform_lambda", 0.90)
            c1a_rf, c1a_fit = _fit_clean_task(
                bb, probes["c1a_task"], suite_name=suite, task_tag="c1a", seed=sd,
                train_steps=train_steps, batch_size=batch_size, pre_readout_rmsnorm=False, device=device, dry=dry,
            )
            c2_rf, c2_fit = _fit_clean_task(
                bb, probes["c2_task"], suite_name=suite, task_tag="c2", seed=sd + 5000,
                train_steps=train_steps, batch_size=batch_size, pre_readout_rmsnorm=False, device=device, dry=dry,
            )
            ev_rf = _eval_duality_probes(c1a_mod=c1a_rf, c2_mod=c2_rf, probes=probes, device=device, batch_size=batch_size)
            ev_rf["gauge_mode"] = "uniform_lambda"
            ev_rf["gauge_param"] = 0.90
            fm = ev_rf["metrics"]
            print(
                f"  [S1 RF-NULL {univ:15s} s={sd:3d} | lam_0.90] "
                f"k1={fm['k1']:.3f} shC1a={fm['shC1a']:.3f} shC2={fm['shC2']:.3f} p_ff90={fm['p_ff90_ctrl']:.3f}",
                flush=True,
            )
            rf_rec = {
                "schema_version": SCHEMA_VERSION, "suite": suite, "item_id": iid_rf, "kind": "refit_null",
                "universe": univ, "dial_tag": "lam_0.90", "gauge_mode": "uniform_lambda", "gauge_param": 0.90,
                "is_null": True, "seed": int(sd), "pre_readout_rmsnorm": False, "meta": meta,
                "c1a_fit": c1a_fit, "c2_fit": c2_fit, "duality": ev_rf, "elapsed_sec": float(time.time() - t_item),
            }
            atomic_write_json(suite_dir / f"{iid_rf}.json", strip_non_json(rf_rec))
            null_rf_items[univ].append(rf_rec)
            tracker.mark_done(suite, iid_rf)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            del c1a_rf, c2_rf
            _cleanup_mem()

        del bb
        _cleanup_mem()
        if (
            evict_cache
            and not dry
            and "/" in str(meta["repo"])
            and not str(meta["repo"]).startswith(("analytical/", "dry/"))
            and univ in ("progen2_medium_rs", "bloom_3b")
        ):
            evict_hf_model_cache(str(meta["repo"]))

    # Aggregate mean +/- std across seeds for every universe x dial point and Llama RF
    zr_agg: dict[str, Any] = {}
    for univ in EXP17R_UNIVERSES:
        recs = sorted(zr_items[univ], key=lambda r: int(r["seed"]))
        sched = _suite1_zr_schedule(univ)
        per_dial: dict[str, Any] = {}
        for d_tag, _, _ in sched:
            per_dial[d_tag] = {
                mk: _summarize_scalar_list(
                    [r["zero_retrain"][d_tag]["metrics"].get(mk, float("nan")) for r in recs]
                )
                for mk in DUALITY_METRIC_KEYS
            }
        zr_agg[univ] = {
            "n_seeds": len(recs),
            "is_null": bool(univ in EXP17R_NULL_UNIVERSES),
            "pre_readout_rmsnorm": False,
            "c1a_primary_fixed_test": _summarize_scalar_list(
                [r["c1a_fit"]["primary_fixed_test_max_len"] for r in recs]
            ),
            "c1a_val_selected_test": _summarize_scalar_list(
                [r["c1a_fit"]["val_selected_test_max_len"] for r in recs]
            ),
            "c2_primary_fixed_test": _summarize_scalar_list(
                [r["c2_fit"]["primary_fixed_test_max_len"] for r in recs]
            ),
            "c2_val_selected_test": _summarize_scalar_list(
                [r["c2_fit"]["val_selected_test_max_len"] for r in recs]
            ),
            "by_dial": per_dial,
        }

    rf_agg: dict[str, Any] = {}
    for d_tag, recs in llama_rf_items.items():
        recs_s = sorted(recs, key=lambda r: int(r["seed"]))
        rf_agg[d_tag] = _aggregate_duality_records(recs_s)

    null_rf_agg: dict[str, Any] = {}
    for univ, recs in null_rf_items.items():
        recs_s = sorted(recs, key=lambda r: int(r["seed"]))
        null_rf_agg[univ] = _aggregate_duality_records(recs_s)

    suite_summary = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "seeds": [int(s) for s in seeds],
        "zero_retrain_aggregates": zr_agg,
        "llama31_8b_refit_aggregates": rf_agg,
        "null_refit_lam090_aggregates": null_rf_agg,
        "elapsed_sec": float(time.time() - t0_s),
    }
    atomic_write_json(suite_dir / "suite_summary.json", strip_non_json(suite_summary))
    tracker.mark_suite_complete(suite)
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return suite_summary


# ---------------------------------------------------------------------------
# 4. Suite 2: llama_arm2link_reconcile (+ Classical Baselines + BLOOM Phi Check)
# ---------------------------------------------------------------------------


def _load_llama_reconcile_backbone(
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[nn.Module, int, dict[str, Any]]:
    if dry:
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        torch.manual_seed(18201)
        m = LlamaForCausalLM(cfg).eval()
        sl = FrozenHFSlice.from_hf_model(
            m,
            start=0,
            end=1,
            compute_dtype=compute_dtype,
            mode="pretrained",
            zero_mlp=True,
        ).to(device)
        del m
        return sl, 64, {"repo": "dry/llama31_8b", "slice": [0, 1], "hidden_size": 64}

    repo = "NousResearch/Meta-Llama-3.1-8B"
    sl = FrozenHFSlice.from_pretrained_selective(
        repo,
        start=11,
        end=18,
        compute_dtype=compute_dtype,
        mode="pretrained",
        zero_mlp=True,
        grad_checkpointing=False,
        device=device,
    )
    return sl.eval(), int(sl.hidden_dim), {"repo": repo, "slice": [11, 18], "hidden_size": int(sl.hidden_dim)}


def _run_bloom_phi_consistency_checks(
    *,
    suite_dir: Path,
    compute_dtype: torch.dtype,
    resume: bool,
    dry: bool,
    evict_cache: bool,
    tracker: _ProgressTracker,
) -> dict[str, Any]:
    """Quick BLOOM-560M & BLOOM-1.1B P_prev + Phi_Platonic check using post-c933d66c8 ALiBi probe."""
    specs = (
        ("bloom_560m", "bigscience/bloom-560m"),
        ("bloom_1b1", "bigscience/bloom-1b1"),
    )
    out: dict[str, Any] = {}
    for tag, repo in specs:
        iid = f"bloom_phi__{tag}"
        ipath = suite_dir / f"{iid}.json"
        if resume and _is_valid_item_json(ipath, iid):
            out[tag] = _load_json(ipath)
            tracker.mark_done("llama_arm2link_reconcile", iid)
            continue

        t0 = time.time()
        print(f"[Exp18B Suite 2] Computing post-c933d66c8 ALiBi P_prev + Phi_Platonic for {tag} ({repo})...", flush=True)
        if dry:
            from transformers import BloomConfig, BloomModel

            torch.manual_seed(18250 + (1 if tag == "bloom_1b1" else 0))
            bm = BloomModel(BloomConfig(vocab_size=64, hidden_size=32, n_layer=4, n_head=4)).eval()
        else:
            from transformers import AutoModel

            bm = AutoModel.from_pretrained(repo, dtype=compute_dtype, low_cpu_mem_usage=True).eval()

        phi_res = compute_phi_platonic_and_beta_eff(bm, l_ref=64, release_layers=True)
        del bm
        _cleanup_mem()
        if evict_cache and not dry:
            evict_hf_model_cache(repo)

        rec = {
            "schema_version": SCHEMA_VERSION,
            "suite": "llama_arm2link_reconcile",
            "item_id": iid,
            "kind": "bloom_phi_alibi_check",
            "tag": tag,
            "repo": repo,
            "phi_platonic": float(phi_res["phi_platonic"]),
            "phi_kcomp": float(phi_res["phi_kcomp"]),
            "phi_raw": float(phi_res["phi_raw"]),
            "phi_top4": float(phi_res["phi_top4"]),
            "beta_eff": float(phi_res["beta_eff"]),
            "p_prev_max": float(phi_res["p_prev_max"]),
            "best_pair": phi_res["best_pair"],
            "p_prev_per_layer": phi_res["p_prev_per_layer"],
            "elapsed_sec": float(time.time() - t0),
        }
        atomic_write_json(ipath, strip_non_json(rec))
        out[tag] = rec
        tracker.mark_done("llama_arm2link_reconcile", iid)
        print(
            f"  [BLOOM {tag}] P_prev_max={rec['p_prev_max']:.4f} "
            f"Phi_Platonic={rec['phi_platonic']:.4f} Phi_kcomp={rec['phi_kcomp']:.4f} "
            f"beta_eff={rec['beta_eff']:.4f}",
            flush=True,
        )
    return out


def run_suite_llama_arm2link_reconcile(
    *,
    out_dir: Path,
    seeds: Sequence[int],
    device: torch.device,
    compute_dtype: torch.dtype,
    resume: bool,
    dry: bool,
    evict_cache: bool,
    s3_sync_prefix: str | None,
    tracker: _ProgressTracker,
) -> dict[str, Any]:
    suite = "llama_arm2link_reconcile"
    suite_dir = out_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)
    t0_s = time.time()

    expected_ids = ["classical_baselines_s18430"]
    for arm in LLAMA_RECONCILE_ARMS:
        for ename in ROBOTICS_ENVS:
            for sd in seeds:
                expected_ids.append(f"{arm}__{ename}__s{sd}")
    expected_ids.extend(["bloom_phi__bloom_560m", "bloom_phi__bloom_1b1"])
    tracker.register_expected(suite, expected_ids)

    n_eval_eps = 4 if dry else 64
    n_rounds = 1 if dry else 4
    init_steps = 4 if dry else 1200
    dagger_steps = 2 if dry else 400
    dag_bs = 4 if dry else 32
    n_rollout = 4 if dry else 48
    bus_steps = 8 if dry else 1200
    bus_bs = 8 if dry else 64

    envs: dict[str, CLArm2LinkEnv | CLQuad2DEnv] = {
        "arm2link": CLArm2LinkEnv(),
        "quad2d": CLQuad2DEnv(),
    }

    # 1. Matched seed=18430 classical baselines (Oracle, FF-RLS, NomPD)
    cls_iid = "classical_baselines_s18430"
    cls_path = suite_dir / f"{cls_iid}.json"
    if resume and _is_valid_item_json(cls_path, cls_iid):
        classical = _load_json(cls_path)
    else:
        cls_envs: dict[str, Any] = {}
        for ename, env in envs.items():
            cls_envs[ename] = {
                "oracle": evaluate_closed_loop_controller(
                    OracleController(), env, n_episodes=n_eval_eps, seed=ROBOTICS_EVAL_SEED
                ),
                "ff_rls": evaluate_closed_loop_controller(
                    ForgettingFactorRLSController(), env, n_episodes=n_eval_eps, seed=ROBOTICS_EVAL_SEED
                ),
                "nominal_pd": evaluate_closed_loop_controller(
                    NominalPDController(), env, n_episodes=n_eval_eps, seed=ROBOTICS_EVAL_SEED
                ),
            }
            print(
                f"  [S2 Classical {ename:8s}] Oracle={cls_envs[ename]['oracle']['post_shock_rmse']:.4f} "
                f"FF-RLS={cls_envs[ename]['ff_rls']['post_shock_rmse']:.4f}(alive={cls_envs[ename]['ff_rls']['post_shock_rmse_alive']:.4f},cr={cls_envs[ename]['ff_rls']['n_crashed']}) "
                f"NomPD={cls_envs[ename]['nominal_pd']['post_shock_rmse']:.4f}",
                flush=True,
            )
        classical = {
            "schema_version": SCHEMA_VERSION,
            "suite": suite,
            "item_id": cls_iid,
            "eval_seed": ROBOTICS_EVAL_SEED,
            "n_eval_eps": n_eval_eps,
            "envs": cls_envs,
        }
        atomic_write_json(cls_path, strip_non_json(classical))
        sync_dir_to_s3(out_dir, s3_sync_prefix)
    tracker.mark_done(suite, cls_iid)

    # 2. Check which Llama 3-arm items remain
    arm_items: dict[tuple[str, str], list[dict[str, Any]]] = {
        (arm, ename): [] for arm in LLAMA_RECONCILE_ARMS for ename in ROBOTICS_ENVS
    }
    pending_jobs: list[tuple[str, str, int]] = []
    for arm in LLAMA_RECONCILE_ARMS:
        for ename in ROBOTICS_ENVS:
            for sd in seeds:
                iid = f"{arm}__{ename}__s{sd}"
                ipath = suite_dir / f"{iid}.json"
                if resume and _is_valid_item_json(ipath, iid):
                    arm_items[(arm, ename)].append(_load_json(ipath))
                    tracker.mark_done(suite, iid)
                else:
                    pending_jobs.append((arm, ename, int(sd)))

    if pending_jobs:
        print(f"\n[Exp18B Suite 2] Loading Llama-3.1-8B (L11..18, 0%-MLP) for {len(pending_jobs)} DAgger jobs...", flush=True)
        bb, d_model, bb_meta = _load_llama_reconcile_backbone(device=device, compute_dtype=compute_dtype, dry=dry)

        # Cache seed-matched frozen W_bus (for bus_coupled_frz32_rmsT across arm2link & quad2d)
        w_bus_cache: dict[int, tuple[nn.Linear, dict[str, Any]]] = {}

        def _get_or_train_w_bus(sd: int) -> tuple[nn.Linear, dict[str, Any]]:
            if sd in w_bus_cache:
                return w_bus_cache[sd]
            wb_pt = suite_dir / f"w_bus_s{sd}.pt"
            wb_js = suite_dir / f"w_bus_s{sd}.json"
            if resume and wb_pt.is_file() and is_valid_json(wb_js):
                wb = nn.Linear(D_BUS, d_model, bias=True).to(device)
                wb.load_state_dict(torch.load(wb_pt, map_location=device, weights_only=True))
                wb.eval()
                for p in wb.parameters():
                    p.requires_grad_(False)
                wb_meta = _load_json(wb_js)
            else:
                wb, wb_meta = train_bus_adapter_on_test_tone(
                    bb,
                    d_model=d_model,
                    steps=bus_steps,
                    batch_size=bus_bs,
                    seq_len=DEFAULT_CONTEXT_LEN,
                    lr=3e-3,
                    device=device,
                    seed=int(sd) + 1000,
                    label=f"llama31_8b_s{sd}",
                )
                torch.save(wb.state_dict(), wb_pt)
                atomic_write_json(wb_js, strip_non_json(wb_meta))
            w_bus_cache[sd] = (wb, wb_meta)
            return wb, wb_meta

        for arm, ename, sd in pending_jobs:
            t_item = time.time()
            iid = f"{arm}__{ename}__s{sd}"
            env = envs[ename]
            w_bus_meta: dict[str, Any] | None = None

            if arm == "bus_coupled_frz32_rmsT":
                wb, w_bus_meta = _get_or_train_w_bus(sd)
                model: nn.Module = BusCoupledControllerModel(
                    bb,
                    wb,
                    input_dim=env.input_dim,
                    output_dim=env.output_dim,
                    bus_rms_weight=0.02,
                    seed=sd,
                ).to(device)
                pre_rms = True
            elif arm == "direct_linear_rmsT":
                model = LinearTransferModel(
                    backbone=bb,
                    input_dim=env.input_dim,
                    output_dim=env.output_dim,
                    loss_kind="mse",
                    init_seed=sd,
                    pre_readout_rmsnorm=True,
                ).to(device)
                pre_rms = True
            elif arm == "direct_linear_rmsF":
                model = LinearTransferModel(
                    backbone=bb,
                    input_dim=env.input_dim,
                    output_dim=env.output_dim,
                    loss_kind="mse",
                    init_seed=sd,
                    pre_readout_rmsnorm=False,
                ).to(device)
                pre_rms = False
            else:
                raise ValueError(f"Unknown Llama reconcile arm {arm!r}")

            n_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
            dlog = train_closed_loop_dagger(
                model,
                env,
                device=device,
                n_rounds=n_rounds,
                init_steps=init_steps,
                dagger_steps=dagger_steps,
                batch_size=dag_bs,
                n_rollout_eps=n_rollout,
                lr=2e-3,
                seed=sd,
                context_len=DEFAULT_CONTEXT_LEN,
                verbose=False,
            )
            model.eval()
            ev = evaluate_closed_loop_controller(
                FrozenControllerWrapper(model, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env,
                n_episodes=n_eval_eps,
                seed=ROBOTICS_EVAL_SEED,
            )
            rec = {
                "schema_version": SCHEMA_VERSION,
                "suite": suite,
                "item_id": iid,
                "arm": arm,
                "env": ename,
                "seed": int(sd),
                "eval_seed": ROBOTICS_EVAL_SEED,
                "n_eval_eps": n_eval_eps,
                "pre_readout_rmsnorm": pre_rms,
                "n_trainable_params": n_trainable,
                "dagger_config": {
                    "n_rounds": n_rounds,
                    "init_steps": init_steps,
                    "dagger_steps": dagger_steps,
                    "total_steps": init_steps + n_rounds * dagger_steps,
                    "batch_size": dag_bs,
                    "n_rollout_eps": n_rollout,
                    "lr": 2e-3,
                    "context_len": DEFAULT_CONTEXT_LEN,
                },
                "backbone_meta": bb_meta,
                "w_bus_meta": w_bus_meta,
                "dagger_initial_loss": float(dlog["initial_loss"]),
                "dagger_final_loss": float(dlog["final_loss"]),
                "eval": ev,
                "elapsed_sec": float(time.time() - t_item),
            }
            atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
            arm_items[(arm, ename)].append(rec)
            tracker.mark_done(suite, iid)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            print(
                f"  [S2 {arm:22s} | {ename:8s} s={sd:3d}] "
                f"post={ev['post_shock_rmse']:.4f} alive={ev['post_shock_rmse_alive']:.4f} "
                f"med={ev['median_post_rmse']:.4f} cr={ev['n_crashed']}/{n_eval_eps} "
                f"tq={ev['torque_mse_post']:.4f} params={n_trainable}",
                flush=True,
            )
            del model
            _cleanup_mem()

        del bb
        w_bus_cache.clear()
        _cleanup_mem()

    # 3. BLOOM-560M / BLOOM-1.1B ALiBi P_prev + Phi_Platonic check
    bloom_phi = _run_bloom_phi_consistency_checks(
        suite_dir=suite_dir,
        compute_dtype=compute_dtype,
        resume=resume,
        dry=dry,
        evict_cache=evict_cache,
        tracker=tracker,
    )

    # Aggregate across seeds
    arm_agg: dict[str, dict[str, Any]] = {}
    for arm in LLAMA_RECONCILE_ARMS:
        arm_agg[arm] = {}
        for ename in ROBOTICS_ENVS:
            recs = sorted(arm_items[(arm, ename)], key=lambda r: int(r["seed"]))
            agg_entry: dict[str, Any] = {
                "n_seeds": len(recs),
                "n_trainable_params": recs[0]["n_trainable_params"] if recs else None,
                "pre_readout_rmsnorm": recs[0]["pre_readout_rmsnorm"] if recs else None,
                "metrics": {
                    mk: _summarize_scalar_list([r["eval"][mk] for r in recs])
                    for mk in ROBOTICS_METRIC_KEYS
                },
            }
            if arm == "bus_coupled_frz32_rmsT" and recs:
                agg_entry["w_bus_eval_c1a_mse"] = _summarize_scalar_list(
                    [r["w_bus_meta"]["eval_c1a_mse"] for r in recs if r.get("w_bus_meta")]
                )
                agg_entry["w_bus_eval_c2a_mse"] = _summarize_scalar_list(
                    [r["w_bus_meta"]["eval_c2a_mse"] for r in recs if r.get("w_bus_meta")]
                )
            arm_agg[arm][ename] = agg_entry

    # Causal decomposition ratios on arm2link
    ratios_arm2link: dict[str, float | None] = {}
    bus_m = arm_agg["bus_coupled_frz32_rmsT"]["arm2link"]["metrics"]
    dir_f_m = arm_agg["direct_linear_rmsF"]["arm2link"]["metrics"]
    dir_t_m = arm_agg["direct_linear_rmsT"]["arm2link"]["metrics"]
    for mk in ("post_shock_rmse", "post_shock_rmse_alive", "median_post_rmse", "torque_mse_post"):
        b_v = bus_m[mk]["mean"]
        df_v = dir_f_m[mk]["mean"]
        dt_v = dir_t_m[mk]["mean"]
        ratios_arm2link[f"bus_over_direct_rmsF__{mk}"] = (
            float(b_v / max(df_v, 1e-12)) if (b_v is not None and df_v is not None) else None
        )
        ratios_arm2link[f"bus_over_direct_rmsT__{mk}"] = (
            float(b_v / max(dt_v, 1e-12)) if (b_v is not None and dt_v is not None) else None
        )
        ratios_arm2link[f"direct_rmsT_over_direct_rmsF__{mk}"] = (
            float(dt_v / max(df_v, 1e-12)) if (dt_v is not None and df_v is not None) else None
        )

    suite_summary = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "seeds": [int(s) for s in seeds],
        "eval_seed": ROBOTICS_EVAL_SEED,
        "classical_baselines": classical["envs"],
        "arm_aggregates": arm_agg,
        "causal_ratios_arm2link": ratios_arm2link,
        "bloom_phi_alibi_check": bloom_phi,
        "elapsed_sec": float(time.time() - t0_s),
    }
    atomic_write_json(suite_dir / "suite_summary.json", strip_non_json(suite_summary))
    tracker.mark_suite_complete(suite)
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return suite_summary


# ---------------------------------------------------------------------------
# 5. Suite 3: bamba_zamba2_matched (Matched pre_rmsnorm Kill-Test + Zamba2 Robotics)
# ---------------------------------------------------------------------------


def _fit_and_eval_duality_item(
    bb: nn.Module,
    *,
    suite: str,
    item_id: str,
    model_tag: str,
    mode: str,
    is_null: bool,
    pre_readout_rmsnorm: bool,
    seed: int,
    meta: dict[str, Any],
    probes: dict[str, Any],
    device: torch.device,
    train_steps: int,
    batch_size: int,
    dry: bool,
) -> dict[str, Any]:
    """Fit C1a (d=8), C2 (d=4), and C1a (d=16) via ``fit_adapter_clean`` (strictly locked
    ``pre_readout_rmsnorm``, symmetric 3-candidate schedule) and run all duality probes.
    """
    t0 = time.time()
    c1a_mod, c1a_fit = _fit_clean_task(
        bb,
        probes["c1a_task"],
        suite_name=suite,
        task_tag="c1a",
        seed=seed,
        train_steps=train_steps,
        batch_size=batch_size,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
        device=device,
        dry=dry,
    )
    c2_mod, c2_fit = _fit_clean_task(
        bb,
        probes["c2_task"],
        suite_name=suite,
        task_tag="c2",
        seed=seed + 5000,
        train_steps=train_steps,
        batch_size=batch_size,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
        device=device,
        dry=dry,
    )
    duality = _eval_duality_probes(
        c1a_mod=c1a_mod,
        c2_mod=c2_mod,
        probes=probes,
        device=device,
        batch_size=batch_size,
    )
    del c1a_mod, c2_mod
    _cleanup_mem()

    d16_mod, d16_fit = _fit_clean_task(
        bb,
        probes["c1a_hi_task"],
        suite_name=suite,
        task_tag=f"d{probes['d_hi']}",
        seed=seed + 7000,
        train_steps=train_steps,
        batch_size=batch_size,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
        device=device,
        dry=dry,
    )
    del d16_mod
    _cleanup_mem()

    fm = duality["metrics"]
    print(
        f"  [{item_id:48s}] C1a={c1a_fit['val_selected_test_max_len']:.3f} "
        f"(fix={c1a_fit['primary_fixed_test_max_len']:.3f}) "
        f"C2={c2_fit['val_selected_test_max_len']:.3f} d{probes['d_hi']}={d16_fit['val_selected_test_max_len']:.3f} "
        f"k1={fm['k1']:.3f} k100={fm['k100']:.3f} flush={fm['flush']:.3f} "
        f"shC1a={fm['shC1a']:.3f} shC2={fm['shC2']:.3f} "
        f"cos={fm['cos_rls']:.3f}/{fm['cos_ff90']:.3f}/{fm['cos_ff80']:.3f}",
        flush=True,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "item_id": item_id,
        "kind": "duality",
        "model_tag": model_tag,
        "mode": mode,
        "is_null": bool(is_null),
        "pre_readout_rmsnorm": bool(pre_readout_rmsnorm),
        "seed": int(seed),
        "meta": meta,
        "c1a_fit": c1a_fit,
        "c2_fit": c2_fit,
        "d16_fit": d16_fit,
        "duality": duality,
        "elapsed_sec": float(time.time() - t0),
    }


def run_suite_bamba_zamba2_matched(
    *,
    out_dir: Path,
    seeds: Sequence[int],
    probes: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    resume: bool,
    dry: bool,
    evict_cache: bool,
    s3_sync_prefix: str | None,
    tracker: _ProgressTracker,
) -> dict[str, Any]:
    suite = "bamba_zamba2_matched"
    # Lesson 95b: check transformers >= 5.27.0 cleanly via importlib.metadata BEFORE loading!
    tf_ver = check_transformers_version("5.27.0", context=f"Suite 3 ({suite})")
    suite_dir = out_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)
    t0_s = time.time()

    bamba_seeds = [int(s) for s in seeds[:2]]  # n=2 seeds (42, 101)
    zamba_seeds = [int(s) for s in seeds]      # n=3 seeds (42, 101, 202)

    expected_ids: list[str] = []
    for pre_rms in (False, True):
        rtag = "rmsT" if pre_rms else "rmsF"
        for mode in HYBRID_MATCHED_MODES:
            for sd in bamba_seeds:
                expected_ids.append(f"bamba_9b__{mode}__{rtag}__s{sd}")
    for mode in HYBRID_MATCHED_MODES:
        for sd in zamba_seeds:
            expected_ids.append(f"zamba2_2.7b__{mode}__rmsF__s{sd}")
    for mode in ZAMBA2_ROBOTICS_MODES:
        for ename in ROBOTICS_ENVS:
            for sd in zamba_seeds:
                expected_ids.append(f"zamba2_2.7b__rob__{mode}__rmsF__{ename}__s{sd}")
    tracker.register_expected(suite, expected_ids)

    # ---- Part A: Bamba-9B-v2 matched pre_rmsnorm (False & True) ----
    bamba_records: dict[tuple[str, bool], list[dict[str, Any]]] = {
        (mode, pre_rms): [] for mode in HYBRID_MATCHED_MODES for pre_rms in (False, True)
    }
    bamba_pending: list[tuple[str, bool, int]] = []
    for pre_rms in (False, True):
        rtag = "rmsT" if pre_rms else "rmsF"
        for mode in HYBRID_MATCHED_MODES:
            for sd in bamba_seeds:
                iid = f"bamba_9b__{mode}__{rtag}__s{sd}"
                ipath = suite_dir / f"{iid}.json"
                if resume and _is_valid_item_json(ipath, iid):
                    bamba_records[(mode, pre_rms)].append(_load_json(ipath))
                    tracker.mark_done(suite, iid)
                else:
                    bamba_pending.append((mode, pre_rms, sd))

    if bamba_pending:
        spec_b = HYBRID_FAMILY_SPECS["bamba_9b"]
        print(f"\n[Exp18B Suite 3] Loading Bamba-9B-v2 ({spec_b['repo']}, transformers=={tf_ver})...", flush=True)
        full_b = load_hybrid_full_model("bamba_9b", compute_dtype=compute_dtype, dry=dry)
        lo_b, hi_b = (0, len(full_b.model.layers) - 1) if dry else spec_b["slice"]
        bb_b = FrozenHybridSlice(
            full_b,
            family=spec_b["family"],
            start=lo_b,
            end=hi_b,
            mode="hybrid_0mlp",
            compute_dtype=compute_dtype,
            device=device,
        )
        del full_b
        _cleanup_mem()

        b_meta = {
            "repo": spec_b["repo"],
            "family": spec_b["family"],
            "topology": spec_b["topology"],
            "slice": [lo_b, hi_b],
            "hidden_size": bb_b.hidden_dim,
            "transformers_version": tf_ver,
        }
        for mode, pre_rms, sd in bamba_pending:
            rtag = "rmsT" if pre_rms else "rmsF"
            iid = f"bamba_9b__{mode}__{rtag}__s{sd}"
            bb_b.set_mode(mode)
            rec = _fit_and_eval_duality_item(
                bb_b,
                suite=suite,
                item_id=iid,
                model_tag="bamba_9b",
                mode=mode,
                is_null=(mode == "null_no_both_0mlp"),
                pre_readout_rmsnorm=pre_rms,
                seed=sd,
                meta=b_meta,
                probes=probes,
                device=device,
                train_steps=train_steps,
                batch_size=batch_size,
                dry=dry,
            )
            atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
            bamba_records[(mode, pre_rms)].append(rec)
            tracker.mark_done(suite, iid)
            sync_dir_to_s3(out_dir, s3_sync_prefix)

        del bb_b
        _cleanup_mem()
        if evict_cache and not dry:
            evict_hf_model_cache(spec_b["repo"])

    # ---- Part B: Zamba2-2.7B matched pre_rmsnorm=False (Duality + Robotics) ----
    zamba_records: dict[str, list[dict[str, Any]]] = {mode: [] for mode in HYBRID_MATCHED_MODES}
    zamba_pending: list[tuple[str, int]] = []
    for mode in HYBRID_MATCHED_MODES:
        for sd in zamba_seeds:
            iid = f"zamba2_2.7b__{mode}__rmsF__s{sd}"
            ipath = suite_dir / f"{iid}.json"
            if resume and _is_valid_item_json(ipath, iid):
                zamba_records[mode].append(_load_json(ipath))
                tracker.mark_done(suite, iid)
            else:
                zamba_pending.append((mode, sd))

    zamba_rob_records: dict[tuple[str, str], list[dict[str, Any]]] = {
        (mode, ename): [] for mode in ZAMBA2_ROBOTICS_MODES for ename in ROBOTICS_ENVS
    }
    zamba_rob_pending: list[tuple[str, str, int]] = []
    for mode in ZAMBA2_ROBOTICS_MODES:
        for ename in ROBOTICS_ENVS:
            for sd in zamba_seeds:
                iid = f"zamba2_2.7b__rob__{mode}__rmsF__{ename}__s{sd}"
                ipath = suite_dir / f"{iid}.json"
                if resume and _is_valid_item_json(ipath, iid):
                    zamba_rob_records[(mode, ename)].append(_load_json(ipath))
                    tracker.mark_done(suite, iid)
                else:
                    zamba_rob_pending.append((mode, ename, sd))

    if zamba_pending or zamba_rob_pending:
        spec_z = HYBRID_FAMILY_SPECS["zamba2_2.7b"]
        print(f"\n[Exp18B Suite 3] Loading Zamba2-2.7B ({spec_z['repo']}, transformers=={tf_ver})...", flush=True)
        full_z = load_hybrid_full_model("zamba2_2.7b", compute_dtype=compute_dtype, dry=dry)
        lo_z, hi_z = (0, len(full_z.model.layers) - 1) if dry else spec_z["slice"]
        bb_z = FrozenHybridSlice(
            full_z,
            family=spec_z["family"],
            start=lo_z,
            end=hi_z,
            mode="hybrid_0mlp",
            compute_dtype=compute_dtype,
            device=device,
        )
        del full_z
        _cleanup_mem()

        z_meta = {
            "repo": spec_z["repo"],
            "family": spec_z["family"],
            "topology": spec_z["topology"],
            "slice": [lo_z, hi_z],
            "hidden_size": bb_z.hidden_dim,
            "transformers_version": tf_ver,
        }

        for mode, sd in zamba_pending:
            iid = f"zamba2_2.7b__{mode}__rmsF__s{sd}"
            bb_z.set_mode(mode)
            rec = _fit_and_eval_duality_item(
                bb_z,
                suite=suite,
                item_id=iid,
                model_tag="zamba2_2.7b",
                mode=mode,
                is_null=(mode == "null_no_both_0mlp"),
                pre_readout_rmsnorm=False,
                seed=sd,
                meta=z_meta,
                probes=probes,
                device=device,
                train_steps=train_steps,
                batch_size=batch_size,
                dry=dry,
            )
            atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
            zamba_records[mode].append(rec)
            tracker.mark_done(suite, iid)
            sync_dir_to_s3(out_dir, s3_sync_prefix)

        if zamba_rob_pending:
            envs_z: dict[str, CLArm2LinkEnv | CLQuad2DEnv] = {
                "arm2link": CLArm2LinkEnv(),
                "quad2d": CLQuad2DEnv(),
            }
            n_rounds = 1 if dry else 4
            init_steps = 4 if dry else 1200
            dagger_steps = 2 if dry else 400
            dag_bs = 4 if dry else 32
            n_rollout = 4 if dry else 48
            n_eval_eps = 4 if dry else 64

            for mode, ename, sd in zamba_rob_pending:
                t_r = time.time()
                iid = f"zamba2_2.7b__rob__{mode}__rmsF__{ename}__s{sd}"
                bb_z.set_mode(mode)
                env = envs_z[ename]
                m_rob = LinearTransferModel(
                    backbone=bb_z,
                    input_dim=env.input_dim,
                    output_dim=env.output_dim,
                    loss_kind="mse",
                    init_seed=sd,
                    pre_readout_rmsnorm=False,
                ).to(device)
                dlog = train_closed_loop_dagger(
                    m_rob,
                    env,
                    device=device,
                    n_rounds=n_rounds,
                    init_steps=init_steps,
                    dagger_steps=dagger_steps,
                    batch_size=dag_bs,
                    n_rollout_eps=n_rollout,
                    lr=2e-3,
                    seed=sd,
                    context_len=DEFAULT_CONTEXT_LEN,
                    verbose=False,
                )
                m_rob.eval()
                ev = _eval_cl_env(env, m_rob, device=device, n_eval_eps=n_eval_eps, seed=ROBOTICS_EVAL_SEED)
                rec = {
                    "schema_version": SCHEMA_VERSION,
                    "suite": suite,
                    "item_id": iid,
                    "kind": "robotics",
                    "model_tag": "zamba2_2.7b",
                    "mode": mode,
                    "env": ename,
                    "seed": int(sd),
                    "eval_seed": ROBOTICS_EVAL_SEED,
                    "n_eval_eps": n_eval_eps,
                    "pre_readout_rmsnorm": False,
                    "meta": z_meta,
                    "dagger_initial_loss": float(dlog["initial_loss"]),
                    "dagger_final_loss": float(dlog["final_loss"]),
                    "eval": ev,
                    "elapsed_sec": float(time.time() - t_r),
                }
                atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
                zamba_rob_records[(mode, ename)].append(rec)
                tracker.mark_done(suite, iid)
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                print(
                    f"  [S3 Rob zamba2 {mode:16s} | {ename:8s} s={sd:3d}] "
                    f"post={ev['post_shock_rmse']:.4f} alive={ev['post_shock_rmse_alive']:.4f} "
                    f"med={ev['median_post_rmse']:.4f} cr={ev['n_crashed']}/{n_eval_eps} "
                    f"tq={ev['torque_mse_post']:.4f}",
                    flush=True,
                )
                del m_rob
                _cleanup_mem()

        del bb_z
        _cleanup_mem()
        if evict_cache and not dry:
            evict_hf_model_cache(spec_z["repo"])

    # Aggregates
    bamba_agg: dict[str, dict[str, Any]] = {"rmsF": {}, "rmsT": {}}
    for pre_rms in (False, True):
        rtag = "rmsT" if pre_rms else "rmsF"
        for mode in HYBRID_MATCHED_MODES:
            recs = sorted(bamba_records[(mode, pre_rms)], key=lambda r: int(r["seed"]))
            bamba_agg[rtag][mode] = _aggregate_duality_records(recs)

    zamba_duality_agg: dict[str, Any] = {}
    for mode in HYBRID_MATCHED_MODES:
        recs = sorted(zamba_records[mode], key=lambda r: int(r["seed"]))
        zamba_duality_agg[mode] = _aggregate_duality_records(recs)

    zamba_rob_agg: dict[str, dict[str, Any]] = {}
    for mode in ZAMBA2_ROBOTICS_MODES:
        zamba_rob_agg[mode] = {}
        for ename in ROBOTICS_ENVS:
            recs = sorted(zamba_rob_records[(mode, ename)], key=lambda r: int(r["seed"]))
            zamba_rob_agg[mode][ename] = {
                "n_seeds": len(recs),
                "pre_readout_rmsnorm": False,
                "metrics": {
                    mk: _summarize_scalar_list([r["eval"][mk] for r in recs])
                    for mk in ROBOTICS_METRIC_KEYS
                },
            }

    suite_summary = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "transformers_version": tf_ver,
        "bamba_seeds": bamba_seeds,
        "zamba_seeds": zamba_seeds,
        "bamba_9b_aggregates": bamba_agg,
        "zamba2_2.7b_duality_aggregates": zamba_duality_agg,
        "zamba2_2.7b_robotics_aggregates": zamba_rob_agg,
        "elapsed_sec": float(time.time() - t0_s),
    }
    atomic_write_json(suite_dir / "suite_summary.json", strip_non_json(suite_summary))
    tracker.mark_suite_complete(suite)
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return suite_summary


# ---------------------------------------------------------------------------
# 6. Suite 4: exp17o_matched_n3 (Matched 1000-Step Symmetric-Null Duality)
# ---------------------------------------------------------------------------


def _load_exp17o_transformer_slice(
    model_tag: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    is_rs = model_tag.endswith("_rs")
    mode = "row_shuffle" if is_rs else "pretrained"
    if dry:
        if model_tag.startswith("qwen25_7b"):
            from transformers import Qwen2Config, Qwen2ForCausalLM

            cfg = Qwen2Config(
                vocab_size=64,
                hidden_size=48,
                intermediate_size=96,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
            )
            torch.manual_seed(18401)
            m = Qwen2ForCausalLM(cfg).eval()
        elif model_tag == "llama31_8b":
            from transformers import LlamaConfig, LlamaForCausalLM

            cfg = LlamaConfig(
                vocab_size=64,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
            )
            torch.manual_seed(18402)
            m = LlamaForCausalLM(cfg).eval()
        else:
            raise ValueError(f"Unsupported transformer model_tag {model_tag!r}")
        sl = FrozenHFSlice.from_hf_model(
            m,
            start=0,
            end=1,
            compute_dtype=compute_dtype,
            mode=mode,
            zero_mlp=True,
            shuffle_seed=18450,
        ).to(device)
        del m
        return sl.eval(), {"repo": f"dry/{model_tag}", "slice": [0, 1], "mode": mode, "is_null": is_rs}

    if model_tag.startswith("qwen25_7b"):
        repo = "Qwen/Qwen2.5-7B"
        lo, hi = 10, 17
    elif model_tag == "llama31_8b":
        repo = "NousResearch/Meta-Llama-3.1-8B"
        lo, hi = 11, 18
    else:
        raise ValueError(f"Unsupported transformer model_tag {model_tag!r}")

    sl = FrozenHFSlice.from_pretrained_selective(
        repo,
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode=mode,
        zero_mlp=True,
        shuffle_seed=18450,
        grad_checkpointing=False,
        device=device,
    )
    return sl.eval(), {"repo": repo, "slice": [lo, hi], "mode": mode, "is_null": is_rs}


def run_suite_exp17o_matched_n3(
    *,
    out_dir: Path,
    seeds: Sequence[int],
    probes: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    resume: bool,
    dry: bool,
    evict_cache: bool,
    s3_sync_prefix: str | None,
    tracker: _ProgressTracker,
) -> dict[str, Any]:
    suite = "exp17o_matched_n3"
    suite_dir = out_dir / suite
    suite_dir.mkdir(parents=True, exist_ok=True)
    t0_s = time.time()

    expected_ids: list[str] = []
    for mtag, pre_rms, _ in EXP17O_MATCHED_SPECS:
        rtag = "rmsT" if pre_rms else "rmsF"
        for sd in seeds:
            expected_ids.append(f"{mtag}__{rtag}__s{sd}")
    tracker.register_expected(suite, expected_ids)

    records_by_key: dict[tuple[str, bool], list[dict[str, Any]]] = {
        (mtag, pre_rms): [] for mtag, pre_rms, _ in EXP17O_MATCHED_SPECS
    }

    def _pending_for(mtag: str, pre_rms: bool) -> list[int]:
        rtag = "rmsT" if pre_rms else "rmsF"
        pend: list[int] = []
        for sd in seeds:
            iid = f"{mtag}__{rtag}__s{sd}"
            ipath = suite_dir / f"{iid}.json"
            if resume and _is_valid_item_json(ipath, iid):
                records_by_key[(mtag, pre_rms)].append(_load_json(ipath))
                tracker.mark_done(suite, iid)
            else:
                pend.append(int(sd))
        return pend

    # ---- Group A: Mamba-2-2.7B (intact + no_selectivity null, BOTH pre_rmsnorm=False & True) ----
    mamba_jobs: dict[tuple[str, bool], list[int]] = {
        ("mamba2_2.7b", False): _pending_for("mamba2_2.7b", False),
        ("mamba2_2.7b", True): _pending_for("mamba2_2.7b", True),
        ("mamba2_2.7b_no_sel", False): _pending_for("mamba2_2.7b_no_sel", False),
        ("mamba2_2.7b_no_sel", True): _pending_for("mamba2_2.7b_no_sel", True),
    }
    if any(mamba_jobs.values()):
        m2_repo = str(SSM_MODEL_SPECS["mamba2_2.7b"]["repo"])
        print(f"\n[Exp18B Suite 4] Loading Mamba-2-2.7B ({m2_repo}, HF format of state-spaces/mamba2-2.7b)...", flush=True)
        full_m2, family_m2, d_m2 = load_recurrent_full_model("mamba2_2.7b", compute_dtype=compute_dtype, dry=dry)
        lo_m2, hi_m2 = (0, 1) if dry else (28, 35)

        for mtag, rec_mode, is_null in (
            ("mamba2_2.7b", "intact", False),
            ("mamba2_2.7b_no_sel", "no_selectivity", True),
        ):
            need_f = mamba_jobs[(mtag, False)]
            need_t = mamba_jobs[(mtag, True)]
            if not need_f and not need_t:
                continue
            sl_m2 = build_recurrent_slice_from_model(
                full_m2,
                family=family_m2,
                hidden_size=d_m2,
                start=lo_m2,
                end=hi_m2,
                mode=rec_mode,
                compute_dtype=compute_dtype,
                device=device,
                seed=17110,
            )
            m2_meta = {
                "repo": m2_repo,
                "canonical_weights_origin": "state-spaces/mamba2-2.7b",
                "family": family_m2,
                "mode": rec_mode,
                "slice": [lo_m2, hi_m2],
                "hidden_size": d_m2,
                "train_steps": int(train_steps),
            }
            for pre_rms, pend_seeds in ((False, need_f), (True, need_t)):
                rtag = "rmsT" if pre_rms else "rmsF"
                for sd in pend_seeds:
                    iid = f"{mtag}__{rtag}__s{sd}"
                    rec = _fit_and_eval_duality_item(
                        sl_m2,
                        suite=suite,
                        item_id=iid,
                        model_tag=mtag,
                        mode=rec_mode,
                        is_null=is_null,
                        pre_readout_rmsnorm=pre_rms,
                        seed=sd,
                        meta=m2_meta,
                        probes=probes,
                        device=device,
                        train_steps=train_steps,
                        batch_size=batch_size,
                        dry=dry,
                    )
                    atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
                    records_by_key[(mtag, pre_rms)].append(rec)
                    tracker.mark_done(suite, iid)
                    sync_dir_to_s3(out_dir, s3_sync_prefix)
            del sl_m2
            _cleanup_mem()

        del full_m2
        _cleanup_mem()
        if evict_cache and not dry:
            evict_hf_model_cache(m2_repo)

    # ---- Group B: Softmax Transformers + Symmetric RowShuffle Null (locked pre_rmsnorm=False) ----
    for mtag, is_null in (
        ("llama31_8b", False),
        ("qwen25_7b", False),
        ("qwen25_7b_rs", True),
    ):
        pend_seeds = _pending_for(mtag, False)
        if not pend_seeds:
            continue
        print(f"\n[Exp18B Suite 4] Loading {mtag} (0%-MLP, locked pre_rmsnorm=False)...", flush=True)
        bb, t_meta = _load_exp17o_transformer_slice(
            mtag, device=device, compute_dtype=compute_dtype, dry=dry
        )
        t_meta["train_steps"] = int(train_steps)
        for sd in pend_seeds:
            iid = f"{mtag}__rmsF__s{sd}"
            rec = _fit_and_eval_duality_item(
                bb,
                suite=suite,
                item_id=iid,
                model_tag=mtag,
                mode=str(t_meta["mode"]),
                is_null=is_null,
                pre_readout_rmsnorm=False,
                seed=sd,
                meta=t_meta,
                probes=probes,
                device=device,
                train_steps=train_steps,
                batch_size=batch_size,
                dry=dry,
            )
            atomic_write_json(suite_dir / f"{iid}.json", strip_non_json(rec))
            records_by_key[(mtag, False)].append(rec)
            tracker.mark_done(suite, iid)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
        del bb
        _cleanup_mem()
        if evict_cache and not dry and mtag in ("llama31_8b", "qwen25_7b_rs") and "/" in str(t_meta["repo"]):
            evict_hf_model_cache(str(t_meta["repo"]))

    aggregates: dict[str, Any] = {}
    for mtag, pre_rms, is_null in EXP17O_MATCHED_SPECS:
        rtag = "rmsT" if pre_rms else "rmsF"
        key = f"{mtag}__{rtag}"
        recs = sorted(records_by_key[(mtag, pre_rms)], key=lambda r: int(r["seed"]))
        agg = _aggregate_duality_records(recs)
        agg["model_tag"] = mtag
        agg["pre_readout_rmsnorm"] = bool(pre_rms)
        agg["is_null"] = bool(is_null)
        aggregates[key] = agg

    suite_summary = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "seeds": [int(s) for s in seeds],
        "train_steps": int(train_steps),
        "aggregates": aggregates,
        "elapsed_sec": float(time.time() - t0_s),
    }
    atomic_write_json(suite_dir / "suite_summary.json", strip_non_json(suite_summary))
    tracker.mark_suite_complete(suite)
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return suite_summary


# ---------------------------------------------------------------------------
# 7. CLI & Orchestrator Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 18B — Clean Leak-Free Replications & Confound Kill-Tests."
    )
    p.add_argument(
        "--suites",
        "--suite",
        dest="suites",
        type=str,
        default=",".join(ALL_SUITES),
        help=f"Comma-separated subset of {list(ALL_SUITES)}.",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--seeds", type=str, default="42,101,202")
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--n-jac", type=int, default=24)
    p.add_argument("--evict-cache", action="store_true")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--dryrun-cuda-bf16", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0_all = time.time()

    # Lesson 95b: inspect transformers version via importlib.metadata BEFORE any transformers import
    tf_version = check_transformers_version(None, context="exp18b_startup")

    requested_suites = _parse_csv_tokens(args.suites)
    if not requested_suites:
        raise ValueError("--suites must specify at least one suite")
    unknown = [s for s in requested_suites if s not in ALL_SUITES]
    if unknown:
        raise ValueError(f"Unknown suite(s) {unknown}; valid choices are {list(ALL_SUITES)}")
    # Preserve user order while removing duplicates
    suites: list[str] = list(dict.fromkeys(requested_suites))
    seeds = _parse_seeds(args.seeds)

    if "bamba_zamba2_matched" in suites:
        check_transformers_version("5.27.0", context="Suite 3 (bamba_zamba2_matched)")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    rt = _resolve_runtime(
        args.device,
        args.dtype,
        dry=bool(args.dry),
        dryrun_cuda_bf16=bool(args.dryrun_cuda_bf16),
    )
    device: torch.device = rt["device"]
    compute_dtype: torch.dtype = rt["compute_dtype"]
    effective_dry: bool = bool(rt["effective_dry"])

    runtime_meta = {
        "device": str(device),
        "compute_dtype": str(compute_dtype),
        "dry": bool(args.dry),
        "dryrun_cuda_bf16": bool(args.dryrun_cuda_bf16),
        "effective_dry": effective_dry,
        "cuda_fallback_cpu": bool(rt["cuda_fallback_cpu"]),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "transformers_version": tf_version,
        "train_steps": int(args.train_steps),
        "batch_size": int(args.batch_size),
    }
    print(f"[Exp18B] Starting suites={suites} seeds={seeds} runtime={runtime_meta}", flush=True)

    tracker = _ProgressTracker(
        out_dir,
        suites=suites,
        seeds=seeds,
        runtime_meta=runtime_meta,
        t0=t0_all,
    )
    tracker.flush()

    probes: dict[str, Any] | None = None
    if any(s in suites for s in ("exp17r_clean_n3", "bamba_zamba2_matched", "exp17o_matched_n3")):
        print("[Exp18B] Building shared coordinate-free duality probes...", flush=True)
        probes = _build_shared_duality_probes(
            dry=effective_dry,
            n_eval=int(args.n_eval),
            n_jac=int(args.n_jac),
        )

    suite_summaries: dict[str, Any] = {}
    for suite in suites:
        print(f"\n==================== [Exp18B] SUITE: {suite} ====================", flush=True)
        if suite == "exp17r_clean_n3":
            assert probes is not None
            suite_summaries[suite] = run_suite_exp17r_clean_n3(
                out_dir=out_dir,
                seeds=seeds,
                probes=probes,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=int(args.train_steps),
                batch_size=int(args.batch_size),
                resume=bool(args.resume),
                dry=effective_dry,
                evict_cache=bool(args.evict_cache),
                s3_sync_prefix=args.s3_sync_prefix,
                tracker=tracker,
            )
        elif suite == "llama_arm2link_reconcile":
            suite_summaries[suite] = run_suite_llama_arm2link_reconcile(
                out_dir=out_dir,
                seeds=seeds,
                device=device,
                compute_dtype=compute_dtype,
                resume=bool(args.resume),
                dry=effective_dry,
                evict_cache=bool(args.evict_cache),
                s3_sync_prefix=args.s3_sync_prefix,
                tracker=tracker,
            )
        elif suite == "bamba_zamba2_matched":
            assert probes is not None
            suite_summaries[suite] = run_suite_bamba_zamba2_matched(
                out_dir=out_dir,
                seeds=seeds,
                probes=probes,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=int(args.train_steps),
                batch_size=int(args.batch_size),
                resume=bool(args.resume),
                dry=effective_dry,
                evict_cache=bool(args.evict_cache),
                s3_sync_prefix=args.s3_sync_prefix,
                tracker=tracker,
            )
        elif suite == "exp17o_matched_n3":
            assert probes is not None
            suite_summaries[suite] = run_suite_exp17o_matched_n3(
                out_dir=out_dir,
                seeds=seeds,
                probes=probes,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=int(args.train_steps),
                batch_size=int(args.batch_size),
                resume=bool(args.resume),
                dry=effective_dry,
                evict_cache=bool(args.evict_cache),
                s3_sync_prefix=args.s3_sync_prefix,
                tracker=tracker,
            )
        else:
            raise ValueError(f"Unhandled suite {suite!r}")

    summary_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp18b_clean_replications",
        "suites_completed": suites,
        "seeds": seeds,
        "runtime": runtime_meta,
        "suites": suite_summaries,
        "elapsed_sec": float(time.time() - t0_all),
    }
    if probes is not None:
        summary_payload["analytical_c1a"] = probes["algo_summary"]
        summary_payload["analytical_c2_lds"] = probes["lds_algo_summary"]

    atomic_write_json(out_dir / "summary.json", strip_non_json(summary_payload))
    tracker.flush()
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp18B] ALL DONE in {time.time() - t0_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
