"""Frozen schema contracts, bounded stitch statistics, and Gate-2 invariants for Phase V (Exp 17).

Shared across:
  - Exp 17A (`lib/exp17a_physics.py`, `experiments/exp17a_physics_closure.py`)
  - Exp 17B (`lib/exp17b_von_neumann.py`, `experiments/exp17b_von_neumann.py`)
  - Exp 17C (`lib/exp17c_gauge_teleport.py`, `experiments/exp17c_gauge_teleport.py`)
  - Unified reporter (`report_exp17.py`)
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np

SCHEMA_VERSION = "exp17.v1"

__all__ = [
    "SCHEMA_VERSION",
    "BoundedStitchMetrics",
    "PhaseDiagramRow",
    "BetaUnlockCell",
    "TwoSpeciesRow",
    "PythiaAutopsyRow",
    "RRRCurveResult",
    "CarvingCurveRow",
    "CartridgeEvalResult",
    "GaugeShowdownPairResult",
    "CartridgeTeleportResult",
    "Exp17Summary",
    "atomic_write_json",
    "sample_true_derangement_perms",
    "compute_bounded_stitch_metrics",
    "validate_exp17_payload",
]


# ---------------------------------------------------------------------------
# Shared Bounded Stitching & Permutation Null Contract (Fixes Exp 15/16 Bugs)
# ---------------------------------------------------------------------------

class BoundedStitchMetrics(TypedDict, total=False):
    stitched_mse: float
    byp1_mse: float
    byp2_mse: float
    intact_src_mse: float
    intact_dst_mse: float
    mse_zero: float
    r2_task: float
    r2_intact_src: float
    r2_intact_dst: float
    skill_vs_dst: float | None
    double_necessity_margin: float
    gain_over_byp1: float
    gain_over_byp2: float
    gain_over_step0: float | None
    n_perm: int
    perm_mean: float
    perm_std: float
    perm_iqr: float
    perm_min: float
    perm_p: float
    perm_z: float | None
    perm_t: float | None
    parent_viable: bool
    status: str  # "ok" | "non_viable_parent" | "degenerate_null"
    airtight_pass: bool


# ---------------------------------------------------------------------------
# Exp 17A Contracts
# ---------------------------------------------------------------------------

class PhaseDiagramRow(TypedDict, total=False):
    ckpt_id: str
    family: str
    universe: str
    scale: str
    tokens_m: float
    step: int | None
    is_null: bool
    phi_platonic: float
    phi_kcomp: float
    phi_top4: float
    beta_eff: float
    empirical_logit_rms: float | None
    p_prev_max: float
    max_ind: float | None
    best_pair: dict[str, Any]
    c1a_l64: float | None
    c2_l64: float | None
    p2_l64: float | None
    regime: str  # "functional_fock" | "tropical_1nn" | "species1_local" | "null"


class BetaUnlockCell(TypedDict, total=False):
    model_id: str
    task: str
    beta: float
    scope: str
    pre_readout_rmsnorm: bool
    is_row_shuffle: bool
    eval_l16: float
    eval_l32: float
    eval_l64: float
    mean_logit_rms: float
    mean_attn_entropy: float


class TwoSpeciesRow(TypedDict, total=False):
    model_id: str
    universe: str
    tokens_m: float | None
    is_null: bool
    ordered_p2_l16: float
    ordered_p2_l32: float
    ordered_p2_l64: float
    shuffled_p2_l16: float
    shuffled_p2_l32: float
    shuffled_p2_l64: float
    zero_shot_ordered_to_shuffled_l64: float | None
    delta_shuf_l64: float
    length_gain_shuf: float
    species: str  # "species1_local" | "species2_global" | "null"


class PythiaAutopsyRow(TypedDict, total=False):
    scale: str
    step: str
    tokens_b: float
    circuit_slice: list[int]
    mid50_slice: list[int]
    task: str
    intact_l64: float
    attn_only_circuit_l64: float
    attn_only_mid50_l64: float | None
    attn_only_rung1_l64: float
    row_shuffle_rung1_l64: float | None
    attn_only_beta_best_l64: float
    best_beta: float
    ind_intact: float
    ind_attn_only: float
    frozen_attn_sha256_ok: bool
    diagnosis: str  # "H1_slice_miss" | "H2_gauge_drift" | "H3_beta_freeze" | "H4_true_entanglement" | "clean"


class RRRCurveResult(TypedDict, total=False):
    pair_id: str
    direction: str
    task_dim: int
    ranks: list[int]
    rrr_mse_l64: list[float]
    svd_mse_l64: list[float]
    rrr_attn_kl_all: list[float]
    svd_attn_kl_all: list[float]
    rrr_attn_kl_top4: list[float]
    svd_attn_kl_top4: list[float]
    r90_rrr: int | None
    r90_svd: int | None
    r95_rrr: int | None
    r95_svd: int | None
    full_mse_l64: float


# ---------------------------------------------------------------------------
# Exp 17B Contracts
# ---------------------------------------------------------------------------

class CarvingCurveRow(TypedDict, total=False):
    model_id: str
    k_stripped: int
    strip_range: list[int] | None
    deleted_params_b: float
    loaded_gb_bf16: float
    cal_mode: str  # "intact" | "raw" | "bias_only" | "linear_bridge_r16" | "row_shuffle_cal"
    trainable_params: int
    trainable_pct: float
    frozen_core_sha256_ok: bool
    rom_wikitext_ppl: float
    rom_trivia_top1: float
    rom_stem_mcq_acc: float
    cpu_assoc_copy: float
    cpu_sub_cipher: float
    cpu_two_hop: float
    cpu_contradiction: float
    cpu_mquake_2hop: float
    cpu_babilong_2hop: float
    cpu_hotpot_2hop: float | None
    cpu_mean: float
    samples: dict[str, Any]
    gate_pass: bool


class CartridgeEvalResult(TypedDict, total=False):
    model_id: str
    k_stripped: int
    n_facts: int
    d_ff: int
    cartridge_layers: list[int]
    placement_tag: str
    cartridge_mb_bf16: float
    direct_a_seen: float
    direct_a_unseen: float
    direct_b_seen: float
    direct_b_unseen: float
    cross_talk_a_delta: float
    cross_talk_b_delta: float
    gate_selectivity_a_vs_b: float
    gate_selectivity_a_vs_wt2: float
    unplug_max_abs_logit_diff: float
    cpu_forgetting_after_unplug: float
    frozen_core_sha256_ok: bool
    hybrid_rom_to_cpu_1step: float
    hybrid_rom_to_cpu_latent: float
    hybrid_cpu_to_rom_1step: float
    hybrid_cpu_to_rom_latent: float
    cross_cart_2hop_1step: dict[str, float]  # none / a_only / b_only / ab / ab_shuf
    cross_cart_2hop_latent: dict[str, float]
    logit_lens_e2_mean_rank: float | None
    baselines: dict[str, Any]


# ---------------------------------------------------------------------------
# Exp 17C Contracts
# ---------------------------------------------------------------------------

class GaugeShowdownPairResult(TypedDict, total=False):
    pair_id: str
    src_model: str
    tgt_model: str
    d_src: int
    d_tgt: int
    geometric_overlap: dict[str, Any]
    functional_physics: dict[str, Any]
    functional_english: dict[str, Any]
    void_check_passed: bool
    outcome: Literal["VOID", "A_UNIFIED_GAUGE", "B_ORTHOGONAL_DUAL_MANIFOLD", "C_ROM_MASKING_ASYMMETRY"]


class CartridgeTeleportResult(TypedDict, total=False):
    pair_id: str
    direction: str
    protocol: str  # "full_package" | "cartridge_only"
    task: str
    d_src: int
    d_tgt: int
    target_attn_only_l64: float
    teleported_l64: float
    cross_lora_l64: float
    random_orth_l64: float
    native_ceiling_l64: float | None
    teleported_gate_selectivity: float
    rel_gain_vs_attn_only: float
    rel_gain_vs_cross_lora: float
    rel_gain_vs_rand: float
    few_shot_curve: dict[str, dict[str, float]]
    stage0c_pass: bool


class Exp17Summary(TypedDict, total=False):
    schema_version: str
    experiment: str
    dry: bool
    stage0: bool
    device: str
    dtype: str
    elapsed_sec: float
    verdicts: dict[str, Any]
    phases: dict[str, Any]


# ---------------------------------------------------------------------------
# Shared Utilities
# ---------------------------------------------------------------------------

def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write JSON with UTF-8 encoding and trailing newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def sample_true_derangement_perms(n_items: int, n_perm: int, seed: int) -> np.ndarray:
    """Sample ``n_perm`` uniform guaranteed fixed-point-free derangements of ``0..n_items-1``.

    Uses exact uniform rejection sampling (Fisher-Yates until zero fixed points;
    acceptance rate -> 1/e ~ 36.8%) for ``n_items >= 4``, and Sattolo for ``n_items <= 3``
    (where every derangement is a single cycle). Returns ``int64`` array ``(n_perm, n_items)``.
    """
    if n_items < 2:
        raise ValueError(f"Derangement requires n_items >= 2, got {n_items}")
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")
    rng = np.random.default_rng(int(seed))
    ident = np.arange(n_items, dtype=np.int64)
    out = np.empty((n_perm, n_items), dtype=np.int64)
    for p in range(n_perm):
        if n_items <= 3:
            arr = ident.copy()
            for i in range(n_items - 1, 0, -1):
                j = int(rng.integers(0, i))
                arr[i], arr[j] = arr[j], arr[i]
        else:
            while True:
                arr = rng.permutation(n_items).astype(np.int64)
                if not np.any(arr == ident):
                    break
        if np.any(arr == ident):
            raise RuntimeError("Internal bug: generated permutation has a fixed point")
        out[p] = arr
    return out


def compute_bounded_stitch_metrics(
    *,
    stitched_mse: float,
    byp1_mse: float,
    byp2_mse: float,
    intact_src_mse: float,
    intact_dst_mse: float,
    mse_zero: float,
    perm_metrics: list[float] | np.ndarray,
    step0_mse: float | None = None,
    bypass_margin: float = 0.05,
    min_r2_task: float = 0.25,
    min_parent_r2: float = 0.15,
    alpha_perm: float = 0.05,
) -> BoundedStitchMetrics:
    """Compute pole-free, scale-calibrated stitching metrics and 4-part Gate-2 PASS verdict.

    Fixes all three Exp 15/16 statistical bugs:
      1. Uses empirical ``mse_zero`` (never hardcoded ``1.0``).
      2. Reports bounded ``r2_task = 1 - mse / mse_zero`` and guarded ``skill_vs_dst``
         instead of exploding ``(1 - st) / (1 - max(intact_a, intact_b))``.
      3. Enforces a 4-part alignment PASS gate: bypass dominance, absolute task skill,
         exact non-parametric permutation ``p < alpha_perm`` (with ``st < perm_min``),
         and non-degenerate null variance.
    """
    mz = float(mse_zero)
    if not math.isfinite(mz) or mz <= 1e-12:
        raise ValueError(f"Empirical mse_zero must be finite and > 0, got {mse_zero}")

    st = float(stitched_mse)
    b1 = float(byp1_mse)
    b2 = float(byp2_mse)
    ia = float(intact_src_mse)
    ib = float(intact_dst_mse)

    all_inputs_valid = all(math.isfinite(x) and x >= 0.0 for x in (st, b1, b2, ia, ib))

    r2_task = 1.0 - st / mz
    r2_src = 1.0 - ia / mz
    r2_dst = 1.0 - ib / mz

    denom_dst = mz - ib
    skill_vs_dst: float | None = (mz - st) / denom_dst if (all_inputs_valid and denom_dst >= 0.05 * mz) else None
    parent_viable = bool(all_inputs_valid and (r2_src >= min_parent_r2) and (r2_dst >= min_parent_r2))

    pm = np.asarray(perm_metrics, dtype=np.float64)
    n_perm = int(pm.size)
    if n_perm < 1:
        raise ValueError("perm_metrics must contain at least 1 draw")

    pm_all_finite = bool(np.all(np.isfinite(pm)))
    perm_mean = float(np.mean(pm)) if pm_all_finite else float("nan")
    perm_std = float(np.std(pm, ddof=1)) if (pm_all_finite and n_perm > 1) else 0.0
    if pm_all_finite:
        q75, q25 = np.percentile(pm, [75.0, 25.0])
        perm_iqr = float(q75 - q25)
        perm_min = float(np.min(pm))
        perm_p = float((1 + int(np.sum(pm <= st))) / (n_perm + 1)) if math.isfinite(st) else 1.0
    else:
        perm_iqr = float("nan")
        perm_min = float("nan")
        perm_p = 1.0

    if not all_inputs_valid or not pm_all_finite:
        perm_z: float | None = None
        perm_t: float | None = None
        status = "invalid_numeric"
    elif not math.isfinite(perm_std) or perm_std < 1e-6:
        perm_z = None
        perm_t = None
        status = "degenerate_null"
    else:
        perm_z = float((perm_mean - st) / perm_std)
        perm_t = float((perm_mean - st) / (perm_std * math.sqrt(1.0 + 1.0 / n_perm)))
        status = "ok" if parent_viable else "non_viable_parent"

    double_necessity_margin = float(min(b1, b2) - st) if all_inputs_valid else float("nan")
    gain_over_byp1 = float(b1 - st) if all_inputs_valid else float("nan")
    gain_over_byp2 = float(b2 - st) if all_inputs_valid else float("nan")
    gain_over_step0 = (
        float(float(step0_mse) - st)
        if (step0_mse is not None and math.isfinite(float(step0_mse)) and math.isfinite(st))
        else None
    )

    airtight_pass = bool(
        all_inputs_valid
        and pm_all_finite
        and status == "ok"
        and math.isfinite(double_necessity_margin)
        and double_necessity_margin >= float(bypass_margin)
        and math.isfinite(r2_task)
        and r2_task >= float(min_r2_task)
        and perm_p < float(alpha_perm)
        and st < perm_min
    )

    return BoundedStitchMetrics(
        stitched_mse=st,
        byp1_mse=b1,
        byp2_mse=b2,
        intact_src_mse=ia,
        intact_dst_mse=ib,
        mse_zero=mz,
        r2_task=float(r2_task),
        r2_intact_src=float(r2_src),
        r2_intact_dst=float(r2_dst),
        skill_vs_dst=None if skill_vs_dst is None else float(skill_vs_dst),
        double_necessity_margin=double_necessity_margin,
        gain_over_byp1=gain_over_byp1,
        gain_over_byp2=gain_over_byp2,
        gain_over_step0=gain_over_step0,
        n_perm=n_perm,
        perm_mean=perm_mean,
        perm_std=perm_std,
        perm_iqr=perm_iqr,
        perm_min=perm_min,
        perm_p=perm_p,
        perm_z=perm_z,
        perm_t=perm_t,
        parent_viable=parent_viable,
        status=status,
        airtight_pass=airtight_pass,
    )


def validate_exp17_payload(payload: dict[str, Any], expected_experiment: str) -> None:
    """Validate top-level Exp 17 summary schema keys before persisting or reporting."""
    required = ("schema_version", "experiment", "dry", "phases", "verdicts")
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"Exp 17 payload missing required keys: {missing}")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Schema mismatch: got {payload['schema_version']!r}, expected {SCHEMA_VERSION!r}"
        )
    if payload["experiment"] != expected_experiment:
        raise ValueError(
            f"Experiment mismatch: got {payload['experiment']!r}, expected {expected_experiment!r}"
        )
