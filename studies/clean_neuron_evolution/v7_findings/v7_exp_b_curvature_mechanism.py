"""V7 Kill-Test B — Mechanism of <1.0x Matched-Write Curvature + Cross-Family Dense & MoE.

Implements ALL Gate-0 locked specifications (Codex P0 #6-#9, Claude P0 B1-B6 & P1 #8-#13):
  1. Pure `fp32` forward/hook math (`allow_tf32=False`, matmul precision `highest`) +
     `fp64` KL, norm, ratio, and scale-solver reductions. Zero dependency on `scipy`.
  2. Hard Fail-Loudly Guard (`ZeroNativeWriteError(ValueError)`): whenever native
     `E_write <= 1e-12` OR native `KL_nat <= 1e-12`, NEVER silently returns `0.0` or
     clamps the denominator. Invalid / `no_bracket` cells are NEVER aggregated into ratios.
  3. Exact per-layer Ratio-of-Means (`RoM`) algebraic identity
     `R_global = (R_global / R_PerTok) * R_PerTok` (never pooled `MoL`; never cites
     invalid `OLMo-3` `cond_mean PerTok = 1.003x`).
  4. Stage B0 (`b0_synth`, `<30s` on CPU): 8-regime synthetic positive/negative control
     suite (`R1, R2, R3a, R3b, R4, R5, R6, R7`) with explicit generating equations,
     exact `fp64` KL, quadratic plateau gate, cross-token isolation, complete 6-ordering
     verdict classifier, and zero-denominator guard verification.
  5. Stage B1 (`b1_olmo3`, `b1_pythia`, `b1_olmoe`): Full mechanism diagnostic battery on
     converged `OLMo-3-7B`, `Pythia-6.9B`, and `OLMoE-1B-7B` (`IE_haar` + active-support
     `LW_active_kron` + `LW_fwht` parity + `PerTok`):
       - Quadratic limit plateau gate (`alpha in {0.05, 0.10, 0.25, 0.50, 1.00}`,
         `<= 5%` plateau across `0.05 -> 0.10`, `+-5%` central-sign symmetry at `0.05`,
         plus exact `fwAD` JVP / centered-FD consistency).
       - Cross-token coherence battery (random per-token sign flips `M=5` at `0.10, 1.00`
         AND `32` within-sequence single-token perturbations vs joint subset at `0.10`).
       - All 7 cleanly identified controls injected strictly at the post-norm residual-stream
         site and matched per-token to `||delta y_tilde_nat_t||_2`:
           1. `ctrl_iso_pertok`
           2. `ctrl_iso_shared`
           3. `ctrl_Wdown_pushforward` (`pushforward_anisotropic=True`)
           4. `ctrl_rad_resid` (+ `ctrl_ln_mean` on Pre-LN LayerNorm Pythia)
           5. `ctrl_rad_mlp_post` (strictly post-RMSNorm on OLMo)
           6. `ctrl_tan` (rank-aware SVD orthogonal projector, `< 1e-4` exclusion logged)
           7. `sign_flip` (`finite_dose_odd_diagnostic=True`) + `polarization` (bulk vs tail)
              + `direct_logit_lens` (`surrogate_no_suffix_jacobian=True`).
       - Complete 6-ordering verdict classifier (`all 6 permutations` + `MIXED` /
         `CROSS_TOKEN_DOMINATED` / `NON_QUADRATIC_FINITE_DOSE` / `UNRESOLVED`).
  6. Stage B2 (`b2_qwen25`, `b2_qwen15moe`): Held-out pure-`fp32` cross-family tests on
     `Qwen/Qwen2.5-7B` (`layers=[3,10,17,24]`) and `Qwen/Qwen1.5-MoE-A2.7B`
     (`layers=[3,9,15,21]`, exact `norm_topk_prob` fidelity, single sigmoid-gated
     `shared_expert`, active-coordinate sparsity `q_active=0.922` fixing the `93.33% > 92.2%`
     zero-ablation trap, validated `InterleavedKronRademacher` `O(60*1408)`, `>=32,768`-token
     calibration coverage gate requiring `min_tokens_per_expert >= 200`, `1L` isolation + `4L`
     simultaneous with `other_branch_mode="unchanged_weights_live_recompute"`, and
     downstream top-4 router-flip Jaccard).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.v6_physics.v6_common import (
    assert_parity_gate,
    atomic_write_json,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    generate_haar_orthogonal_fp64_to_fp32,
    get_git_provenance,
    kl_div_from_logits_fp64,
    load_verified_cache,
    post_rmsnorm_write_sq_from_6scalars,
    solve_scale_nonmonotone,
)


# ---------------------------------------------------------------------------
# 0. Constants, Exceptions & Fail-Loudly Precision Guards
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
SCHEMA_VERSION: str = "v7_exp_b_r1"

ZERO_NATIVE_FLOOR: float = 1e-12
DEFAULT_Q: float = 0.922
DEFAULT_Q_GLOBAL_SECONDARY: float = 0.980
DEFAULT_K_ROTATIONS: int = 3
DEFAULT_SIGNFLIP_SEEDS: int = 5
DEFAULT_SINGLE_TOK_COUNT: int = 32
DEFAULT_PLATEAU_ALPHAS: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 1.00)
DEFAULT_CONTROL_ALPHAS: Tuple[float, ...] = (0.10, 1.00)
DEFAULT_N_CAL: int = 64
DEFAULT_N_EVAL: int = 64
DEFAULT_SEQ_LEN: int = 192
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_MOE_CAL_SEQS: int = 65  # 65 * (512 - 1) = 33,215 >= 32,768 scored cal tokens
DEFAULT_MOE_CAL_SEQ_LEN: int = 512
DEFAULT_MIN_TOKENS_PER_EXPERT: int = 200
DEFAULT_LOGIT_CHUNK_SIZE: int = 128
DEFAULT_SEED: int = 42

STAGE_MAX_BATCH_SIZE: Dict[str, int] = {
    "b1_olmo3": 16,
    "b1_pythia": 16,
    "b1_olmoe": 16,
    "b2_qwen25": 16,
    "b2_qwen15moe": 8,
}

POSTNORM_ALPHA_MAX: float = 16.0
POSTNORM_N_BISECT: int = 60
TAN_PROJ_MIN_REL_NORM: float = 1e-4

ALL_STAGES: Tuple[str, ...] = (
    "b0_synth",
    "b1_olmo3",
    "b1_pythia",
    "b1_olmoe",
    "b2_qwen25",
    "b2_qwen15moe",
)

STAGE_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "b1_olmo3": {
        "model_key": "olmo3-7b",
        "model_id": "allenai/Olmo-3-1025-7B",
        "revision": "stage1-step1413814",
        "layers": [4, 12, 20, 28],
        "is_moe": False,
        "arch_tag": "post_rmsnorm_swiglu",
    },
    "b1_pythia": {
        "model_key": "pythia-6.9b",
        "model_id": "EleutherAI/pythia-6.9b",
        "revision": "step143000",
        "layers": [4, 12, 20, 28],
        "is_moe": False,
        "arch_tag": "pre_ln_parallel_gelu",
    },
    "b1_olmoe": {
        "model_key": "olmoe-1b-7b",
        "model_id": "allenai/OLMoE-1B-7B-0924",
        "revision": "step1220000-tokens5117B",
        "layers": [2, 6, 10, 14],
        "is_moe": True,
        "arch_tag": "pre_rmsnorm_moe_top8_64",
    },
    "b2_qwen25": {
        "model_key": "qwen2.5-7b",
        "model_id": "Qwen/Qwen2.5-7B",
        "revision": "main",
        "layers": [3, 10, 17, 24],
        "is_moe": False,
        "arch_tag": "pre_rmsnorm_swiglu",
    },
    "b2_qwen15moe": {
        "model_key": "qwen1.5-moe-a2.7b",
        "model_id": "Qwen/Qwen1.5-MoE-A2.7B",
        "revision": "main",
        "layers": [3, 9, 15, 21],
        "is_moe": True,
        "arch_tag": "pre_rmsnorm_moe_top4_60_shared",
    },
}


class ZeroNativeWriteError(ValueError):
    """Raised loudly whenever native write energy or native KL is <= 1e-12.

    Prevents V6's silent denominator clamping (`max(kl_nat, 1e-12)`) and silent
    `E_write == 0 -> wr_valid_m = True -> ratio = 0.0` bug on sparse MoE models.
    """


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V7-ExpB] {msg}", flush=True)


def derive_seed(*parts: Any) -> int:
    """Deterministic 63-bit integer seed derived from an arbitrary tag tuple."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & ((1 << 63) - 1)


def _clear_torch_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_native_write_nonzero(
    e_write: float,
    kl_nat: Optional[float] = None,
    *,
    label: str = "native",
    min_val: float = ZERO_NATIVE_FLOOR,
    diagnostic_mode: bool = False,
) -> Dict[str, Any]:
    """Fail-loudly guard against zero/noise-floor native write energy or native KL."""
    ew = float(e_write)
    bad_ew = (not math.isfinite(ew)) or (ew <= float(min_val))
    bad_kl = False
    kl_val = None if kl_nat is None else float(kl_nat)
    if kl_val is not None:
        bad_kl = (not math.isfinite(kl_val)) or (kl_val <= float(min_val))

    if bad_ew or bad_kl:
        reason = (
            f"Zero/degenerate native write detected at [{label}]: "
            f"E_write={ew:.3e}, KL_nat={kl_val} (floor={min_val:.1e}). "
            "Refusing to clamp denominator or return silent 0.0 ratio."
        )
        if not diagnostic_mode:
            raise ZeroNativeWriteError(reason)
        return {
            "valid": False,
            "status": "invalid_zero_native_write",
            "reason": reason,
            "E_write": ew,
            "KL_nat": kl_val,
        }
    return {
        "valid": True,
        "status": "valid",
        "E_write": ew,
        "KL_nat": kl_val,
    }


def safe_ratio_strict(
    num: float,
    den: float,
    *,
    label: str = "ratio",
    min_den: float = ZERO_NATIVE_FLOOR,
    diagnostic_mode: bool = False,
) -> Dict[str, Any]:
    """Compute exact fp64 ratio `num / den` with hard ZeroNativeWriteError guard."""
    n = float(num)
    d = float(den)
    if (not math.isfinite(d)) or (d <= float(min_den)) or (not math.isfinite(n)):
        reason = (
            f"Invalid ratio denominator at [{label}]: num={n}, den={d} <= {min_den:.1e}"
        )
        if not diagnostic_mode:
            raise ZeroNativeWriteError(reason)
        return {
            "ratio": None,
            "valid": False,
            "status": "invalid_zero_native_write",
            "reason": reason,
            "num": n,
            "den": d,
        }
    return {
        "ratio": float(n / d),
        "valid": True,
        "status": "valid",
        "num": n,
        "den": d,
    }


def compute_per_layer_rom_factorization(
    kl_nat_mean: float,
    kl_rot_global_mean: float,
    kl_rot_pertok_mean: float,
    *,
    valid_global: bool = True,
    valid_pertok: bool = True,
    layer_label: str = "layer",
    diagnostic_mode: bool = False,
) -> Dict[str, Any]:
    """Compute exact per-layer RoM identity `R_global = (R_global / R_PerTok) * R_PerTok`.

    Strictly operates per-layer on Ratio-of-Means (`RoM`), never pooled `MoL`, and
    refuses to aggregate or emit ratios when either arm has invalid / `no_bracket` cells.
    """
    base_meta = {
        "layer": str(layer_label),
        "aggregation_unit": "per_layer_RoM_only_never_pooled_MoL",
        "algebraic_identity_note": (
            "R_global = (R_global / R_PerTok) * R_PerTok holds strictly per layer on RoM; "
            "it is an arithmetic identity requiring cross-token and directional controls for mechanism."
        ),
    }
    if (not valid_global) or (not valid_pertok):
        return {
            **base_meta,
            "valid": False,
            "status": "invalid_no_bracket_excluded",
            "valid_global": bool(valid_global),
            "valid_pertok": bool(valid_pertok),
            "R_global": None,
            "R_PerTok": None,
            "cov_factor": None,
            "identity_abs_err": None,
        }

    r_glob = safe_ratio_strict(
        kl_rot_global_mean, kl_nat_mean, label=f"{layer_label}:R_global", diagnostic_mode=diagnostic_mode
    )
    r_pt = safe_ratio_strict(
        kl_rot_pertok_mean, kl_nat_mean, label=f"{layer_label}:R_PerTok", diagnostic_mode=diagnostic_mode
    )
    if (not r_glob["valid"]) or (not r_pt["valid"]):
        return {
            **base_meta,
            "valid": False,
            "status": "invalid_zero_native_write",
            "valid_global": bool(valid_global),
            "valid_pertok": bool(valid_pertok),
            "R_global": None,
            "R_PerTok": None,
            "cov_factor": None,
            "identity_abs_err": None,
        }

    r_g_val = float(r_glob["ratio"])
    r_p_val = float(r_pt["ratio"])
    cov_res = safe_ratio_strict(
        r_g_val, r_p_val, label=f"{layer_label}:cov_factor", diagnostic_mode=diagnostic_mode
    )
    if not cov_res["valid"]:
        return {
            **base_meta,
            "valid": False,
            "status": "invalid_zero_pertok_kl",
            "R_global": r_g_val,
            "R_PerTok": r_p_val,
            "cov_factor": None,
            "identity_abs_err": None,
        }

    cov_val = float(cov_res["ratio"])
    reconstructed = cov_val * r_p_val
    id_err = abs(r_g_val - reconstructed)
    assert id_err <= 1e-12 * max(1.0, abs(r_g_val)), (
        f"Per-layer RoM factorization identity failed at {layer_label}: err={id_err:.3e}"
    )
    return {
        **base_meta,
        "valid": True,
        "status": "valid",
        "valid_global": True,
        "valid_pertok": True,
        "kl_nat_mean": float(kl_nat_mean),
        "kl_rot_global_mean": float(kl_rot_global_mean),
        "kl_rot_pertok_mean": float(kl_rot_pertok_mean),
        "R_global": r_g_val,
        "R_PerTok": r_p_val,
        "cov_factor": cov_val,
        "identity_abs_err": float(id_err),
    }


def _norm_eps(norm_module: nn.Module) -> float:
    for attr in ("eps", "variance_epsilon"):
        val = getattr(norm_module, attr, None)
        if val is not None:
            return float(val)
    if "olmolayernorm" in type(norm_module).__name__.lower():
        return 1e-5
    raise AttributeError(f"Norm module {type(norm_module).__name__} has no eps/variance_epsilon")


def _is_layernorm_with_mean_removal(norm_module: Optional[nn.Module]) -> bool:
    if norm_module is None:
        return False
    cls = type(norm_module).__name__.lower()
    if "rms" in cls:
        return False
    if isinstance(norm_module, nn.LayerNorm) or "layernorm" in cls or "layer_norm" in cls:
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Exact Masking, Calibration Means & Post-RMSNorm Solvers (Pure FP32/FP64)
# ---------------------------------------------------------------------------

def _select_exact_k_from_threshold(
    flat_key: torch.Tensor,
    tau: torch.Tensor,
    k_select: int,
    tie_seed: int,
) -> Tuple[torch.Tensor, int]:
    strict_lt = flat_key < tau
    n_lt = int(strict_lt.sum().item())
    eq_idx = torch.nonzero(flat_key == tau, as_tuple=False).reshape(-1)
    n_eq = int(eq_idx.numel())
    rem = int(k_select) - n_lt
    mask_flat = strict_lt.clone()
    if rem > 0:
        if rem >= n_eq:
            mask_flat[eq_idx] = True
        else:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(tie_seed))
            perm = torch.randperm(n_eq, generator=gen)[:rem]
            if eq_idx.device.type != "cpu":
                perm = perm.to(device=eq_idx.device)
            mask_flat[eq_idx[perm]] = True
    assert int(mask_flat.sum().item()) == int(k_select), (
        f"Exact-k mask mismatch: got {int(mask_flat.sum().item())} vs k={k_select}"
    )
    return mask_flat, n_eq


def build_exact_rank_mask(
    abs_tensor: torch.Tensor,
    q: float,
    tie_seed: int,
) -> Tuple[torch.Tensor, float, float, int]:
    """Select exact bottom `round(q * numel)` coordinates deterministically."""
    if not (0.0 <= float(q) <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    flat = abs_tensor.reshape(-1)
    n_total = int(flat.numel())
    if n_total == 0:
        raise ValueError("abs_tensor must be non-empty")
    if not bool(torch.isfinite(flat).all().item()):
        raise ValueError("abs_tensor contains non-finite values")
    k_mask = int(round(float(q) * n_total))
    if k_mask <= 0:
        return torch.zeros_like(abs_tensor, dtype=torch.bool), 0.0, 0.0, 0
    if k_mask >= n_total:
        return torch.ones_like(abs_tensor, dtype=torch.bool), float(flat.max().item()), 1.0, 0
    tau_t = torch.kthvalue(flat, k_mask).values
    mask_flat, n_eq = _select_exact_k_from_threshold(flat, tau_t, k_mask, tie_seed=tie_seed)
    return mask_flat.view_as(abs_tensor), float(tau_t.item()), float(k_mask) / float(n_total), int(n_eq)


def compute_cond_bulk_mean_fp32(
    act: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Exact fp64 conditional bulk mean E[a_j | mask_j=True] -> fp32."""
    d_mlp = int(act.shape[-1])
    a_2d = act.reshape(-1, d_mlp)
    m_2d = mask.reshape(-1, d_mlp)
    counts = m_2d.sum(dim=0, dtype=torch.int64)
    sums = torch.zeros(d_mlp, dtype=torch.float64, device=act.device)
    for c0 in range(0, d_mlp, 2048):
        c1 = min(c0 + 2048, d_mlp)
        sums[c0:c1] = (a_2d[:, c0:c1].to(torch.float64) * m_2d[:, c0:c1].to(torch.float64)).sum(dim=0)
    n_empty = int((counts == 0).sum().item())
    mu64 = torch.where(counts > 0, sums / counts.clamp_min(1).to(torch.float64), torch.zeros_like(sums))
    return mu64.to(torch.float32), n_empty


def build_mode_delta_coord(
    coord: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    mu_vec: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mode == "zero":
        return torch.where(mask, -coord, torch.zeros_like(coord))
    if mode == "cond_mean":
        if mu_vec is None:
            raise ValueError("mu_vec is required for mode='cond_mean'")
        mu_b = mu_vec.to(device=coord.device, dtype=torch.float32).view(1, 1, -1)
        return torch.where(mask, mu_b - coord, torch.zeros_like(coord))
    raise ValueError(f"Unsupported ablation mode: {mode!r}")


def extract_post_rmsnorm_params(
    post_norm: Optional[nn.Module],
    d_model: int,
    device: torch.device,
) -> Tuple[bool, Optional[torch.Tensor], float]:
    if post_norm is None:
        return True, None, 0.0
    eps = _norm_eps(post_norm)
    w = getattr(post_norm, "weight", None)
    if w is None:
        gamma = torch.ones(d_model, dtype=torch.float64, device=device)
    else:
        gamma = w.detach().to(device=device, dtype=torch.float64)
    return False, gamma, float(eps)


def apply_post_rmsnorm_fp32(
    y: torch.Tensor,
    post_norm: Optional[nn.Module],
) -> torch.Tensor:
    """Apply Post-RMSNorm strictly in fp32 (identity when post_norm is None)."""
    y32 = y.to(torch.float32)
    if post_norm is None:
        return y32
    eps = _norm_eps(post_norm)
    inv_rms = torch.rsqrt(y32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    out = y32 * inv_rms
    w = getattr(post_norm, "weight", None)
    if w is not None:
        out = out * w.detach().to(device=y32.device, dtype=torch.float32)
    return out


def compute_6scalars_from_y_dy(
    y_base: torch.Tensor,
    dy: torch.Tensor,
    gamma_fp64: Optional[torch.Tensor],
    is_identity_norm: bool,
) -> Dict[str, np.ndarray]:
    y64 = y_base.to(torch.float64)
    d64 = dy.to(torch.float64)
    yy = torch.sum(y64 * y64, dim=-1).cpu().numpy()
    yd = torch.sum(y64 * d64, dim=-1).cpu().numpy()
    dd = torch.sum(d64 * d64, dim=-1).cpu().numpy()
    if is_identity_norm or gamma_fp64 is None:
        return {"yy": yy, "yd": yd, "dd": dd, "uu": yy, "uv": yd, "vv": dd}
    g = gamma_fp64.view(*([1] * (y64.ndim - 1)), -1)
    gy = y64 * g
    gd = d64 * g
    uu = torch.sum(gy * gy, dim=-1).cpu().numpy()
    uv = torch.sum(gy * gd, dim=-1).cpu().numpy()
    vv = torch.sum(gd * gd, dim=-1).cpu().numpy()
    return {"yy": yy, "yd": yd, "dd": dd, "uu": uu, "uv": uv, "vv": vv}


def solve_global_postnorm_scale(
    scalars: Dict[str, np.ndarray],
    target_e_post: float,
    d_model: int,
    eps: float,
    is_identity_norm: bool,
    alpha_max: float = POSTNORM_ALPHA_MAX,
    n_bisect: int = POSTNORM_N_BISECT,
) -> Dict[str, Any]:
    if is_identity_norm:
        e_write = float(np.sum(scalars["dd"]))
        if target_e_post <= ZERO_NATIVE_FLOOR:
            raise ZeroNativeWriteError(
                f"Target write energy {target_e_post:.3e} <= {ZERO_NATIVE_FLOOR:.1e} in global solver."
            )
        if e_write <= ZERO_NATIVE_FLOOR:
            return {
                "scale": 0.0,
                "achieved": 0.0,
                "target": float(target_e_post),
                "rel_err": 1.0,
                "status": "no_bracket_in_search",
                "valid_match": False,
                "validity_status": "no_bracket_in_search_does_not_count",
                "postnorm_is_identity": True,
            }
        alpha = math.sqrt(float(target_e_post) / e_write)
        ach = (alpha * alpha) * e_write
        rel_err = abs(ach - target_e_post) / max(target_e_post, 1e-30)
        ok = rel_err <= 1e-6
        return {
            "scale": float(alpha),
            "achieved": float(ach),
            "target": float(target_e_post),
            "rel_err": float(rel_err),
            "status": "matched" if ok else "no_bracket_in_search",
            "valid_match": bool(ok),
            "validity_status": "valid" if ok else "no_bracket_in_search_does_not_count",
            "postnorm_is_identity": True,
        }

    def _eval_fn(s: float) -> float:
        return float(
            np.sum(
                post_rmsnorm_write_sq_from_6scalars(
                    **scalars, scale=s, d_model=d_model, eps=eps, is_identity_norm=False
                )
            )
        )

    sol = solve_scale_nonmonotone(
        eval_fn=_eval_fn,
        target=float(target_e_post),
        alpha_max=float(alpha_max),
        n_bisect=int(n_bisect),
        rel_tol=1e-6,
    )
    valid = sol["status"] in ("matched", "exact_zero")
    sol["valid_match"] = bool(valid)
    sol["validity_status"] = "valid" if valid else f"{sol['status']}_does_not_count"
    sol["postnorm_is_identity"] = False
    return sol


def solve_pertok_postnorm_scales(
    scalars: Dict[str, np.ndarray],
    target_e_post_tok: np.ndarray,
    d_model: int,
    eps: float,
    is_identity_norm: bool,
    alpha_max: float = POSTNORM_ALPHA_MAX,
    n_bisect: int = POSTNORM_N_BISECT,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Vectorized exact fp64 per-token Post-RMSNorm / Pre-LN write scale solver."""
    tgt = np.asarray(target_e_post_tok, dtype=np.float64)
    orig_shape = tgt.shape
    tgt_flat = tgt.reshape(-1)
    n_tok = int(tgt_flat.size)

    if is_identity_norm:
        dd_flat = np.asarray(scalars["dd"], dtype=np.float64).reshape(-1)
        zero_tgt = tgt_flat <= 1e-30
        zero_dd = (dd_flat <= 1e-30) & (~zero_tgt)
        scales = np.where(
            zero_tgt,
            0.0,
            np.where(dd_flat > 1e-30, np.sqrt(tgt_flat / np.maximum(dd_flat, 1e-30)), 0.0),
        )
        ach = (scales * scales) * dd_flat
        tot_tgt = float(np.sum(tgt_flat))
        tot_ach = float(np.sum(ach))
        rel_err = abs(tot_ach - tot_tgt) / max(tot_tgt, 1e-30)
        n_no_bracket = int(np.sum(zero_dd))
        valid = (n_no_bracket == 0) and (rel_err <= 1e-5)
        return scales.reshape(orig_shape), {
            "n_tokens": n_tok,
            "n_no_bracket": n_no_bracket,
            "frac_no_bracket": float(n_no_bracket / max(n_tok, 1)),
            "target_total": tot_tgt,
            "achieved_total": tot_ach,
            "total_rel_err": float(rel_err),
            "valid_match": bool(valid),
            "validity_status": "valid" if valid else "no_bracket_in_search_does_not_count",
            "postnorm_is_identity": True,
        }

    # Vectorized dense pre-scan + 60-step bisection in fp64 for Post-RMSNorm
    yy = np.asarray(scalars["yy"], dtype=np.float64).reshape(-1)
    yd = np.asarray(scalars["yd"], dtype=np.float64).reshape(-1)
    dd = np.asarray(scalars["dd"], dtype=np.float64).reshape(-1)
    uu = np.asarray(scalars["uu"], dtype=np.float64).reshape(-1)
    uv = np.asarray(scalars["uv"], dtype=np.float64).reshape(-1)
    vv = np.asarray(scalars["vv"], dtype=np.float64).reshape(-1)

    g_tiny = np.geomspace(1e-5, 0.025, 16)
    g_small = np.linspace(0.0, 2.0, 65)
    g_big = np.geomspace(2.0, float(alpha_max), 36)[1:]
    grid = np.unique(np.concatenate([g_tiny, g_small, g_big]))  # [G]

    def _eval_vec(s_arr: np.ndarray) -> np.ndarray:
        inv_r0 = 1.0 / np.sqrt(yy / float(d_model) + float(eps))
        yy_s = np.maximum(0.0, yy + 2.0 * s_arr * yd + (s_arr * s_arr) * dd)
        inv_rs = 1.0 / np.sqrt(yy_s / float(d_model) + float(eps))
        a = inv_rs - inv_r0
        b = s_arr * inv_rs
        return np.maximum(0.0, (a * a) * uu + 2.0 * (a * b) * uv + (b * b) * vv)

    lo = np.zeros(n_tok, dtype=np.float64)
    hi = np.zeros(n_tok, dtype=np.float64)
    found = tgt_flat <= 1e-30
    prev_v = _eval_vec(np.zeros(n_tok, dtype=np.float64))
    prev_a = 0.0
    best_a = np.zeros(n_tok, dtype=np.float64)
    best_diff = np.abs(prev_v - tgt_flat)

    for g_a in grid[1:]:
        cur_v = _eval_vec(np.full(n_tok, float(g_a), dtype=np.float64))
        cur_diff = np.abs(cur_v - tgt_flat)
        better = cur_diff < best_diff
        best_diff = np.where(better, cur_diff, best_diff)
        best_a = np.where(better, float(g_a), best_a)
        cross = (~found) & (
            ((prev_v <= tgt_flat) & (tgt_flat <= cur_v))
            | ((prev_v >= tgt_flat) & (tgt_flat >= cur_v))
        )
        if np.any(cross):
            lo = np.where(cross, prev_a, lo)
            hi = np.where(cross, float(g_a), hi)
            found = found | cross
        prev_v = cur_v
        prev_a = float(g_a)

    # Bisection on found tokens
    f_lo = _eval_vec(lo)
    f_hi = _eval_vec(hi)
    inc = f_hi >= f_lo
    active = found & (tgt_flat > 1e-30)
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo + hi)
        f_mid = _eval_vec(mid)
        go_right = np.where(inc, f_mid < tgt_flat, f_mid > tgt_flat)
        lo = np.where(active & go_right, mid, lo)
        hi = np.where(active & (~go_right), mid, hi)

    scales = np.where(tgt_flat <= 1e-30, 0.0, np.where(found, 0.5 * (lo + hi), best_a))
    ach = _eval_vec(scales)
    n_no_bracket = int(np.sum(~found))
    tot_tgt = float(np.sum(tgt_flat))
    tot_ach = float(np.sum(ach))
    rel_err = abs(tot_ach - tot_tgt) / max(tot_tgt, 1e-30)
    valid = (n_no_bracket == 0) and (rel_err <= 1e-4)
    return scales.reshape(orig_shape), {
        "n_tokens": n_tok,
        "n_no_bracket": n_no_bracket,
        "frac_no_bracket": float(n_no_bracket / max(n_tok, 1)),
        "target_total": tot_tgt,
        "achieved_total": tot_ach,
        "total_rel_err": float(rel_err),
        "valid_match": bool(valid),
        "validity_status": "valid" if valid else "no_bracket_in_search_does_not_count",
        "postnorm_is_identity": False,
    }


# ---------------------------------------------------------------------------
# 2. Interleaved Kronecker-Rademacher Orthogonal Transform & Validation
# ---------------------------------------------------------------------------

class InterleavedKronRademacher:
    """Strictly non-separable orthogonal transform in `O(E * d_exp)`:

        U = (Q_E^(2) kron Q_d^(2)) D_2 P (Q_E^(1) kron Q_d^(1)) D_1

    where `Q_E^(r) in O(E)` and `Q_d^(r) in O(d_exp)` are exact Haar orthogonal
    matrices (Mezzadri FP64 QR -> FP32), `D_1, D_2 = diag(+-1)` are i.i.d.
    Rademacher sign matrices of shape `(E, d_exp)`, and `P` is a uniform random
    permutation of all `E * d_exp` coordinates (eliminating O(1/E) row-energy
    clustering across sparse active experts even at small E!).

    Never forms the `(E*d) x (E*d)` dense matrix; executes via exact batched
    matrix multiplications on `(N, E, d_exp)` tensors.
    """

    ensemble_name: str = "interleaved_2stage_kronecker_perm_haar_rademacher_not_dense_haar"

    def __init__(
        self,
        num_experts: int,
        d_exp: int,
        seed: int,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.num_experts = int(num_experts)
        self.d_exp = int(d_exp)
        self.d_total = self.num_experts * self.d_exp
        self.seed = int(seed)
        self.device = torch.device(device)

        s_qe1 = derive_seed("kron_qe1", self.num_experts, self.d_exp, self.seed)
        s_qd1 = derive_seed("kron_qd1", self.num_experts, self.d_exp, self.seed)
        s_qe2 = derive_seed("kron_qe2", self.num_experts, self.d_exp, self.seed)
        s_qd2 = derive_seed("kron_qd2", self.num_experts, self.d_exp, self.seed)
        s_rad = derive_seed("kron_rad", self.num_experts, self.d_exp, self.seed)

        self.Q_E1, self.meta_E1 = generate_haar_orthogonal_fp64_to_fp32(
            self.num_experts, seed=s_qe1, device=self.device
        )
        self.Q_d1, self.meta_d1 = generate_haar_orthogonal_fp64_to_fp32(
            self.d_exp, seed=s_qd1, device=self.device
        )
        self.Q_E2, self.meta_E2 = generate_haar_orthogonal_fp64_to_fp32(
            self.num_experts, seed=s_qe2, device=self.device
        )
        self.Q_d2, self.meta_d2 = generate_haar_orthogonal_fp64_to_fp32(
            self.d_exp, seed=s_qd2, device=self.device
        )

        rng = np.random.default_rng(s_rad)
        d1_np = rng.choice([-1.0, 1.0], size=(self.num_experts, self.d_exp)).astype(np.float32)
        d2_np = rng.choice([-1.0, 1.0], size=(self.num_experts, self.d_exp)).astype(np.float32)
        perm_np = rng.permutation(self.d_total).astype(np.int64)
        inv_perm_np = np.empty_like(perm_np)
        inv_perm_np[perm_np] = np.arange(self.d_total, dtype=np.int64)
        self.D1 = torch.as_tensor(d1_np, dtype=torch.float32, device=self.device)
        self.D2 = torch.as_tensor(d2_np, dtype=torch.float32, device=self.device)
        self.perm = torch.as_tensor(perm_np, dtype=torch.long, device=self.device)
        self.inv_perm = torch.as_tensor(inv_perm_np, dtype=torch.long, device=self.device)

    def _apply_kron(self, x: torch.Tensor, q_e: torch.Tensor, q_d: torch.Tensor) -> torch.Tensor:
        # x: [..., E, d_exp] -> (Q_E @ x @ Q_d^T)
        tmp = torch.matmul(x, q_d.t())
        return torch.einsum("ab,...bd->...ad", q_e, tmp)

    def _apply_kron_inv(self, y: torch.Tensor, q_e: torch.Tensor, q_d: torch.Tensor) -> torch.Tensor:
        # y: [..., E, d_exp] -> (Q_E^T @ y @ Q_d)
        tmp = torch.matmul(y, q_d)
        return torch.einsum("ba,...bd->...ad", q_e, tmp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply `U` to `x` of shape `[..., E, d_exp]` or `[..., E*d_exp]`."""
        orig_shape = x.shape
        is_flat = (x.ndim >= 1 and x.shape[-1] == self.d_total) and not (
            x.ndim >= 2 and x.shape[-2] == self.num_experts and x.shape[-1] == self.d_exp
        )
        x3 = x.reshape(-1, self.num_experts, self.d_exp).to(device=self.device, dtype=torch.float32)
        n = x3.shape[0]
        h = x3 * self.D1.unsqueeze(0)
        h = self._apply_kron(h, self.Q_E1, self.Q_d1)
        h = h.reshape(n, self.d_total)[:, self.perm].reshape(n, self.num_experts, self.d_exp)
        h = h * self.D2.unsqueeze(0)
        y = self._apply_kron(h, self.Q_E2, self.Q_d2)
        if is_flat:
            return y.reshape(*orig_shape[:-1], self.d_total)
        return y.reshape(orig_shape)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Apply exact transpose/inverse `U^T` to `y` of shape `[..., E, d_exp]` or `[..., E*d_exp]`."""
        orig_shape = y.shape
        is_flat = (y.ndim >= 1 and y.shape[-1] == self.d_total) and not (
            y.ndim >= 2 and y.shape[-2] == self.num_experts and y.shape[-1] == self.d_exp
        )
        y3 = y.reshape(-1, self.num_experts, self.d_exp).to(device=self.device, dtype=torch.float32)
        n = y3.shape[0]
        h = self._apply_kron_inv(y3, self.Q_E2, self.Q_d2)
        h = h * self.D2.unsqueeze(0)
        h = h.reshape(n, self.d_total)[:, self.inv_perm].reshape(n, self.num_experts, self.d_exp)
        h = self._apply_kron_inv(h, self.Q_E1, self.Q_d1)
        x = h * self.D1.unsqueeze(0)
        if is_flat:
            return x.reshape(*orig_shape[:-1], self.d_total)
        return x.reshape(orig_shape)

    def forward_chunked(self, x_cpu: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        """Stream `[N, E, d_exp]` (or `[N, E*d_exp]`) through `self.device` without VRAM spikes."""
        n = int(x_cpu.shape[0])
        out = torch.empty_like(x_cpu, dtype=torch.float32, device="cpu")
        for c0 in range(0, n, int(chunk_size)):
            c1 = min(c0 + int(chunk_size), n)
            out[c0:c1] = self.forward(x_cpu[c0:c1].to(self.device)).cpu()
        return out

    def inverse_chunked(self, y_cpu: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        n = int(y_cpu.shape[0])
        out = torch.empty_like(y_cpu, dtype=torch.float32, device="cpu")
        for c0 in range(0, n, int(chunk_size)):
            c1 = min(c0 + int(chunk_size), n)
            out[c0:c1] = self.inverse(y_cpu[c0:c1].to(self.device)).cpu()
        return out


def _excess_kurtosis_np(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    m = float(np.mean(arr))
    c = arr - m
    v = float(np.mean(c * c))
    if v <= 1e-30:
        return 0.0
    m4 = float(np.mean((c * c) ** 2))
    return float(m4 / (v * v) - 3.0)


def validate_interleaved_kron_rademacher(
    num_experts: int = 60,
    d_exp: int = 1408,
    seed: int = 42,
    n_probes: int = 8,
    compare_dense_haar_small: bool = True,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Comprehensive standalone validation of `InterleavedKronRademacher`.

    Checks:
      1. Exact orthogonality: factor `fp64` orthogonality `< 1e-12` + `fp64` operator
         roundtrip `< 1e-12` alongside `fp32` roundtrip/norm preservation `< 5e-6`.
      2. Non-separability: on rank-1 basis impulse `e_{e0} outer e_{j0}`, pure Kronecker
         `(Q_E kron Q_d)` has exact rank 1 (`s2/s1 == 0`), whereas interleaved `U` breaks
         separability with high effective rank (`s2/s1 > 0.5`, participation ratio >> 1).
      3. Coordinate excess kurtosis & `q=0.922` bulk energy fraction on sparse MoE-like
         input vs theoretical Gaussian/Haar-sphere values (`excess_kurtosis ~ 0`,
         `bulk_energy_frac ~ 0.6238` for `N(0,1)` at `q=0.922`).
      4. Small-scale `(8, 32)` direct comparison against exact dense Haar `O(256)`.
    """
    dev = torch.device(device)
    op = InterleavedKronRademacher(num_experts=num_experts, d_exp=d_exp, seed=seed, device=dev)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_seed("val_kron_probes", num_experts, d_exp, seed))
    v = torch.randn((n_probes, num_experts, d_exp), generator=gen, dtype=torch.float32).to(dev)
    uv = op.forward(v)
    utuv = op.inverse(uv)

    rel_roundtrip = float(
        (torch.linalg.norm((utuv - v).to(torch.float64)) / torch.linalg.norm(v.to(torch.float64)).clamp_min(1e-30)).item()
    )
    rel_norm = float(
        abs(torch.linalg.norm(uv.to(torch.float64)).item() - torch.linalg.norm(v.to(torch.float64)).item())
        / max(torch.linalg.norm(v.to(torch.float64)).item(), 1e-30)
    )
    max_factor_ortho_fp64 = float(
        max(
            op.meta_E1["ortho_err_fp64"],
            op.meta_d1["ortho_err_fp64"],
            op.meta_E2["ortho_err_fp64"],
            op.meta_d2["ortho_err_fp64"],
        )
    )
    # Exact fp64 operator roundtrip check on fresh fp64 QR factors with identical seeds
    def _haar_fp64(dim: int, s_val: int) -> torch.Tensor:
        g64 = torch.Generator(device=dev)
        g64.manual_seed(int(s_val))
        mat = torch.randn((dim, dim), generator=g64, dtype=torch.float64, device=dev)
        q64, r64 = torch.linalg.qr(mat, mode="complete")
        dr = torch.diagonal(r64)
        return q64 * torch.where(dr >= 0.0, torch.ones_like(dr), -torch.ones_like(dr)).unsqueeze(0)

    q_e1_64 = _haar_fp64(num_experts, derive_seed("kron_qe1", num_experts, d_exp, seed))
    q_d1_64 = _haar_fp64(d_exp, derive_seed("kron_qd1", num_experts, d_exp, seed))
    q_e2_64 = _haar_fp64(num_experts, derive_seed("kron_qe2", num_experts, d_exp, seed))
    q_d2_64 = _haar_fp64(d_exp, derive_seed("kron_qd2", num_experts, d_exp, seed))
    v64 = v[: min(2, n_probes)].to(torch.float64)
    n64 = v64.shape[0]
    d1_64 = op.D1.to(torch.float64).unsqueeze(0)
    d2_64 = op.D2.to(torch.float64).unsqueeze(0)
    h64 = torch.einsum("ab,...bd->...ad", q_e1_64, torch.matmul(v64 * d1_64, q_d1_64.t()))
    h64 = h64.reshape(n64, op.d_total)[:, op.perm].reshape(n64, num_experts, d_exp)
    y64 = torch.einsum("ab,...bd->...ad", q_e2_64, torch.matmul(h64 * d2_64, q_d2_64.t()))
    r64 = torch.einsum("ba,...bd->...ad", q_e2_64, torch.matmul(y64, q_d2_64)) * d2_64
    r64 = r64.reshape(n64, op.d_total)[:, op.inv_perm].reshape(n64, num_experts, d_exp)
    x64 = torch.einsum("ba,...bd->...ad", q_e1_64, torch.matmul(r64, q_d1_64)) * d1_64
    rel_roundtrip_fp64 = float(
        (torch.linalg.norm(x64 - v64) / torch.linalg.norm(v64).clamp_min(1e-30)).item()
    )
    del q_e1_64, q_d1_64, q_e2_64, q_d2_64, v64, h64, y64, r64, x64

    ortho_pass = (
        (max_factor_ortho_fp64 < 1e-12)
        and (rel_roundtrip_fp64 < 1e-12)
        and (rel_roundtrip < 5e-6)
        and (rel_norm < 5e-6)
    )

    # Non-separability check on rank-1 impulse
    impulse = torch.zeros((1, num_experts, d_exp), dtype=torch.float32, device=dev)
    impulse[0, 0, 0] = 1.0
    sep_out = op._apply_kron(impulse, op.Q_E1, op.Q_d1)[0].to(torch.float64)
    int_out = op.forward(impulse)[0].to(torch.float64)
    s_sep = torch.linalg.svdvals(sep_out).cpu().numpy()
    s_int = torch.linalg.svdvals(int_out).cpu().numpy()
    sep_s2_over_s1 = float(s_sep[1] / max(s_sep[0], 1e-30)) if len(s_sep) > 1 else 0.0
    int_s2_over_s1 = float(s_int[1] / max(s_int[0], 1e-30)) if len(s_int) > 1 else 0.0
    int_pr = float((np.sum(s_int ** 2) ** 2) / max(np.sum(s_int ** 4), 1e-30))
    nonsep_pass = (sep_s2_over_s1 < 1e-5) and (int_s2_over_s1 > 0.5) and (int_pr > min(num_experts, d_exp) * 0.25)

    # Sparse MoE-like input (top-4 active experts out of E, heavy-tailed) kurtosis & tail quantile check
    top_k_syn = min(4, num_experts)
    x_sparse = torch.zeros((4, num_experts, d_exp), dtype=torch.float32)
    for b in range(4):
        act_e = torch.randperm(num_experts, generator=gen)[:top_k_syn]
        x_sparse[b, act_e, :] = torch.randn((top_k_syn, d_exp), generator=gen, dtype=torch.float32)
    y_sparse = op.forward(x_sparse.to(dev)).cpu().numpy()
    kurt_sparse = _excess_kurtosis_np(y_sparse)
    abs_y = np.abs(y_sparse).reshape(-1)
    q922_thresh = float(np.quantile(abs_y, 0.922))
    bulk_mask = abs_y <= q922_thresh
    bulk_energy_frac = float(np.sum((abs_y[bulk_mask].astype(np.float64)) ** 2) / max(np.sum(abs_y.astype(np.float64) ** 2), 1e-30))
    # Exact analytical bulk energy fraction for N(0,1) at q=0.922:
    # z_0 = Phi^{-1}(1 - 0.078/2) = 1.7624, E[Z^2 I(|Z|<=z_0)] = 0.922 - 2*z_0*phi(z_0) ~= 0.6238
    z_q = 1.7624103
    theo_bulk_frac = 0.922 - 2.0 * z_q * (math.exp(-0.5 * z_q * z_q) / math.sqrt(2.0 * math.pi))
    kurt_pass = abs(kurt_sparse) < 0.25 and abs(bulk_energy_frac - theo_bulk_frac) < 0.05

    report: Dict[str, Any] = {
        "ensemble_name": op.ensemble_name,
        "num_experts": int(num_experts),
        "d_exp": int(d_exp),
        "d_total": int(num_experts * d_exp),
        "seed": int(seed),
        "rel_roundtrip_err": rel_roundtrip,
        "rel_roundtrip_err_fp64": rel_roundtrip_fp64,
        "max_factor_ortho_err_fp64": max_factor_ortho_fp64,
        "rel_norm_err": rel_norm,
        "ortho_pass": bool(ortho_pass),
        "separable_single_kron_s2_over_s1": sep_s2_over_s1,
        "interleaved_s2_over_s1": int_s2_over_s1,
        "interleaved_effective_rank_pr": int_pr,
        "non_separability_pass": bool(nonsep_pass),
        "sparse_input_excess_kurtosis": kurt_sparse,
        "sparse_input_q922_bulk_energy_frac": bulk_energy_frac,
        "gaussian_theory_q922_bulk_energy_frac": theo_bulk_frac,
        "tail_distribution_pass": bool(kurt_pass),
    }

    if compare_dense_haar_small:
        es, ds = 8, 32
        op_s = InterleavedKronRademacher(es, ds, seed=seed + 101, device=dev)
        q_haar, _ = generate_haar_orthogonal_fp64_to_fp32(es * ds, seed=seed + 202, device=dev)
        gen_s = torch.Generator(device="cpu")
        gen_s.manual_seed(seed + 303)
        x_s = torch.zeros((64, es, ds), dtype=torch.float32)
        for b in range(64):
            ae = torch.randperm(es, generator=gen_s)[:2]
            x_s[b, ae, :] = torch.randn((2, ds), generator=gen_s, dtype=torch.float32)
        y_kron = op_s.forward(x_s.to(dev)).reshape(64, -1).cpu().numpy()
        y_haar = torch.matmul(x_s.reshape(64, -1).to(dev), q_haar.t()).cpu().numpy()
        k_kron = _excess_kurtosis_np(y_kron)
        k_haar = _excess_kurtosis_np(y_haar)
        q_kron = float(np.quantile(np.abs(y_kron), 0.922))
        q_haar_val = float(np.quantile(np.abs(y_haar), 0.922))
        b_kron = float(np.sum((y_kron[np.abs(y_kron) <= q_kron].astype(np.float64)) ** 2) / max(np.sum(y_kron.astype(np.float64) ** 2), 1e-30))
        b_haar = float(np.sum((y_haar[np.abs(y_haar) <= q_haar_val].astype(np.float64)) ** 2) / max(np.sum(y_haar.astype(np.float64) ** 2), 1e-30))
        small_pass = (abs(k_kron - k_haar) < 0.25) and (abs(b_kron - b_haar) < 0.04)
        report["small_dense_haar_comparison"] = {
            "shape": [es, ds],
            "kron_excess_kurtosis": k_kron,
            "dense_haar_excess_kurtosis": k_haar,
            "kron_q922_bulk_energy_frac": b_kron,
            "dense_haar_q922_bulk_energy_frac": b_haar,
            "pass": bool(small_pass),
        }
        report["all_passed"] = bool(ortho_pass and nonsep_pass and kurt_pass and small_pass)
    else:
        report["all_passed"] = bool(ortho_pass and nonsep_pass and kurt_pass)
    return report


# ---------------------------------------------------------------------------
# 3. Exact 3-Stage Randomized FWHT (for OLMoE power-of-2 parity)
# ---------------------------------------------------------------------------

def fwht_fp32(x: torch.Tensor) -> torch.Tensor:
    d = int(x.shape[-1])
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension, got {d}")
    y = x.to(torch.float32)
    orig_shape = y.shape
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return y.reshape(orig_shape) * (1.0 / math.sqrt(float(d)))


class RandomizedFWHT3Stage:
    """Exact orthogonal 3-stage randomized FWHT for power-of-2 dimensions (OLMoE parity)."""

    ensemble_name: str = "3stage_randomized_fwht_not_haar"

    def __init__(self, dim: int, seed: int, device: Union[str, torch.device] = "cpu") -> None:
        self.dim = int(dim)
        self.seed = int(seed)
        self.device = torch.device(device)
        if self.dim <= 0 or (self.dim & (self.dim - 1)) != 0:
            raise ValueError(f"RandomizedFWHT3Stage requires power-of-2 dim, got {self.dim}")
        rng = np.random.default_rng(self.seed)
        self.d1 = torch.as_tensor(rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32), device=self.device)
        self.d2 = torch.as_tensor(rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32), device=self.device)
        self.d3 = torch.as_tensor(rng.choice([-1.0, 1.0], size=self.dim).astype(np.float32), device=self.device)
        p1 = rng.permutation(self.dim).astype(np.int64)
        p2 = rng.permutation(self.dim).astype(np.int64)
        inv_p1 = np.empty_like(p1)
        inv_p1[p1] = np.arange(self.dim, dtype=np.int64)
        inv_p2 = np.empty_like(p2)
        inv_p2[p2] = np.arange(self.dim, dtype=np.int64)
        self.p1 = torch.as_tensor(p1, dtype=torch.long, device=self.device)
        self.p2 = torch.as_tensor(p2, dtype=torch.long, device=self.device)
        self.inv_p1 = torch.as_tensor(inv_p1, dtype=torch.long, device=self.device)
        self.inv_p2 = torch.as_tensor(inv_p2, dtype=torch.long, device=self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = fwht_fp32(x.to(device=self.device, dtype=torch.float32) * self.d1)
        y = fwht_fp32(y[..., self.p1] * self.d2)
        y = fwht_fp32(y[..., self.p2] * self.d3)
        return y

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        x = fwht_fp32(y.to(device=self.device, dtype=torch.float32)) * self.d3
        x = x[..., self.inv_p2]
        x = fwht_fp32(x) * self.d2
        x = x[..., self.inv_p1]
        x = fwht_fp32(x) * self.d1
        return x

    def forward_chunked(self, x_cpu: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        n = int(x_cpu.shape[0])
        out = torch.empty_like(x_cpu, dtype=torch.float32, device="cpu")
        for c0 in range(0, n, int(chunk_size)):
            c1 = min(c0 + int(chunk_size), n)
            out[c0:c1] = self.forward(x_cpu[c0:c1].to(self.device)).cpu()
        return out

    def inverse_chunked(self, y_cpu: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        n = int(y_cpu.shape[0])
        out = torch.empty_like(y_cpu, dtype=torch.float32, device="cpu")
        for c0 in range(0, n, int(chunk_size)):
            c1 = min(c0 + int(chunk_size), n)
            out[c0:c1] = self.inverse(y_cpu[c0:c1].to(self.device)).cpu()
        return out


# ---------------------------------------------------------------------------
# 4. Self-Contained Unified Dense & MoE Adapters (Read-Only wrt mlp_adapter.py)
# ---------------------------------------------------------------------------

class UnifiedDenseMLPAdapter:
    """Self-contained fp32 adapter for OLMo-3/2 (Post-RMSNorm SwiGLU), Pythia (Pre-LN GELU),
    and Qwen2.5/Llama (Pre-RMSNorm SwiGLU)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        cfg = getattr(model, "config", None)
        self.model_type = str(getattr(cfg, "model_type", "")).lower() if cfg is not None else ""

        if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
            self.tower = model.gpt_neox
            self.layers = list(model.gpt_neox.layers)
            self.final_norm = getattr(model.gpt_neox, "final_layer_norm", None)
            self.lm_head = getattr(model, "embed_out", None) or getattr(model, "lm_head", None)
            self.arch = "gelu_bias"
            self.model_family = "gpt_neox"
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            self.tower = model.model
            self.layers = list(model.model.layers)
            self.final_norm = getattr(model.model, "norm", None)
            self.lm_head = getattr(model, "lm_head", None)
            mlp0 = self.layers[0].mlp
            if hasattr(mlp0, "down_proj"):
                self.arch = "swiglu"
            elif hasattr(mlp0, "dense_4h_to_h"):
                self.arch = "gelu_bias"
            else:
                raise ValueError(f"Unsupported dense MLP structure: {type(mlp0).__name__}")
            self.model_family = self.model_type or ("olmo3" if hasattr(self.layers[0], "post_feedforward_layernorm") else "qwen2")
        else:
            raise ValueError("Unable to locate transformer layers on dense model")

        self.n_layers = len(self.layers)
        if self.n_layers == 0:
            raise ValueError("Model has zero decoder layers")
        w_down = self.down_proj_module(0).weight
        self.d_model = int(w_down.shape[0])
        self.d_mlp = int(w_down.shape[1])
        self.has_post_mlp_norm = self.post_mlp_norm(0) is not None
        self.has_ln_mean_nullspace = _is_layernorm_with_mean_removal(self.pre_mlp_norm(0))

    def pre_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        lyr = self.layers[layer]
        if self.post_mlp_norm(layer) is not None:
            return getattr(lyr, "pre_feedforward_layernorm", None)
        return getattr(lyr, "post_attention_layernorm", None)

    def post_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        return getattr(self.layers[layer], "post_feedforward_layernorm", None)

    def down_proj_module(self, layer: int) -> nn.Module:
        mlp = self.layers[layer].mlp
        return mlp.down_proj if self.arch == "swiglu" else mlp.dense_4h_to_h

    def get_w_down_fp32(self, layer: int, device: torch.device) -> torch.Tensor:
        return self.down_proj_module(layer).weight.detach().to(device=device, dtype=torch.float32)


class UnifiedMoEAdapter:
    """Self-contained fp32 adapter for OLMoE (`olmoe`) and Qwen1.5-MoE (`qwen2_moe`).

    Supports BOTH fused 3D expert tensors (`transformers 5.x`) AND `nn.ModuleList` experts
    (`transformers 4.x`), dynamically respects `config.norm_topk_prob` (False on
    `Qwen1.5-MoE-A2.7B`!), and applies `F.sigmoid(shared_expert_gate(x))` EXACTLY ONCE.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        cfg = getattr(model, "config", None)
        self.model_type = str(getattr(cfg, "model_type", "")).lower() if cfg is not None else ""
        tower = getattr(model, "model", model)
        if not hasattr(tower, "layers"):
            raise ValueError("MoE model missing .model.layers")
        self.tower = tower
        self.layers = list(tower.layers)
        self.n_layers = len(self.layers)
        if self.n_layers == 0:
            raise ValueError("MoE model has zero decoder layers")
        self.final_norm = getattr(tower, "norm", None)
        self.lm_head = getattr(model, "lm_head", None)

        mlp0 = self.layers[0].mlp
        if not hasattr(mlp0, "experts") or not hasattr(mlp0, "gate"):
            raise ValueError("Layer 0 .mlp missing .experts or .gate")
        self.is_fused = hasattr(mlp0.experts, "gate_up_proj")
        if self.is_fused:
            self.num_experts = int(mlp0.experts.gate_up_proj.shape[0])
            self.d_model = int(mlp0.experts.down_proj.shape[1])
            self.d_exp = int(mlp0.experts.down_proj.shape[2])
        else:
            self.num_experts = len(mlp0.experts)
            self.d_model = int(mlp0.experts[0].down_proj.weight.shape[0])
            self.d_exp = int(mlp0.experts[0].down_proj.weight.shape[1])
        self.d_total = self.num_experts * self.d_exp

        gate0 = mlp0.gate
        self.top_k = int(
            getattr(gate0, "top_k", getattr(mlp0, "top_k", getattr(cfg, "num_experts_per_tok", 8)))
        )
        # Dynamically respect config.norm_topk_prob (False on Qwen1.5-MoE-A2.7B!)
        self.norm_topk_prob = bool(
            getattr(
                gate0,
                "norm_topk_prob",
                getattr(mlp0, "norm_topk_prob", getattr(cfg, "norm_topk_prob", False)),
            )
        )
        self.has_shared_expert = hasattr(mlp0, "shared_expert") and (mlp0.shared_expert is not None)
        self.d_shared = (
            int(mlp0.shared_expert.down_proj.weight.shape[1]) if self.has_shared_expert else 0
        )
        self.has_post_mlp_norm = self.post_mlp_norm(0) is not None
        self.has_ln_mean_nullspace = _is_layernorm_with_mean_removal(self.pre_mlp_norm(0))

    def pre_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        return getattr(self.layers[layer], "post_attention_layernorm", None)

    def post_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        return getattr(self.layers[layer], "post_feedforward_layernorm", None)

    def get_router_weight_fp32(self, layer: int, device: torch.device) -> torch.Tensor:
        return self.layers[layer].mlp.gate.weight.detach().to(device=device, dtype=torch.float32)

    def get_expert_weights_fp32(
        self, layer: int, expert_idx: int, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        mlp = self.layers[layer].mlp
        if self.is_fused:
            gu = mlp.experts.gate_up_proj[expert_idx].detach().to(device=device, dtype=torch.float32)
            w_g, w_u = gu.chunk(2, dim=0)
            w_down = mlp.experts.down_proj[expert_idx].detach().to(device=device, dtype=torch.float32)
        else:
            exp = mlp.experts[expert_idx]
            w_g = exp.gate_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_u = exp.up_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_down = exp.down_proj.weight.detach().to(device=device, dtype=torch.float32)
        return {"W_g": w_g.contiguous(), "W_u": w_u.contiguous(), "W_down": w_down.contiguous()}

    def get_all_expert_weights_fp32(
        self, layer: int, device: torch.device
    ) -> List[Dict[str, torch.Tensor]]:
        return [self.get_expert_weights_fp32(layer, e, device) for e in range(self.num_experts)]

    def get_shared_weights_fp32(
        self, layer: int, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        if not self.has_shared_expert:
            raise ValueError("Model has no shared_expert")
        mlp = self.layers[layer].mlp
        se = mlp.shared_expert
        sg = mlp.shared_expert_gate
        return {
            "W_g": se.gate_proj.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            "W_u": se.up_proj.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            "W_down": se.down_proj.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            "W_sgate": sg.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
        }

    def route_fp32(
        self, layer: int, h_post_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact HF router: linear -> softmax(fp32) -> topk -> optional norm_topk_prob."""
        h_flat = h_post_norm.reshape(-1, self.d_model).to(torch.float32)
        w_gate = self.get_router_weight_fp32(layer, h_flat.device)
        router_logits = F.linear(h_flat, w_gate)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return top_k_weights, top_k_index

    def compute_decomposed_block_fp32(
        self,
        layer: int,
        h_post_norm: torch.Tensor,
        w_cache: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decomposed routed + sigmoid-gated shared expert forward strictly in fp32."""
        orig_shape = h_post_norm.shape
        h_flat = h_post_norm.reshape(-1, self.d_model).to(torch.float32)
        dev = h_flat.device
        if w_cache is None:
            w_cache = self.get_all_expert_weights_fp32(layer, dev)
        top_k_weights, top_k_index = self.route_fp32(layer, h_flat)

        y_routed = torch.zeros_like(h_flat, dtype=torch.float32)
        for e in range(self.num_experts):
            hit = top_k_index == e
            if not bool(hit.any().item()):
                continue
            tok_idx, k_pos = torch.where(hit)
            we = w_cache[e]
            he = h_flat[tok_idx]
            u_e = F.silu(F.linear(he, we["W_g"])) * F.linear(he, we["W_u"])
            # Multiply router weight strictly once
            a_e = u_e * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            y_e = F.linear(a_e, we["W_down"])
            y_routed.index_add_(0, tok_idx, y_e)

        y_shared = torch.zeros_like(h_flat, dtype=torch.float32)
        shared_act = None
        shared_gate = None
        if self.has_shared_expert:
            sw = self.get_shared_weights_fp32(layer, dev)
            shared_act = F.silu(F.linear(h_flat, sw["W_g"])) * F.linear(h_flat, sw["W_u"])
            shared_gate = torch.sigmoid(F.linear(h_flat, sw["W_sgate"]))  # [N_tok, 1]
            # Sigmoid gate applied EXACTLY ONCE
            y_shared = shared_gate * F.linear(shared_act, sw["W_down"])

        y_total = (y_routed + y_shared).reshape(orig_shape)
        out: Dict[str, torch.Tensor] = {
            "y_total": y_total,
            "y_routed": y_routed.reshape(orig_shape),
            "y_shared": y_shared.reshape(orig_shape),
            "top_k_weights": top_k_weights.reshape(*orig_shape[:-1], self.top_k),
            "top_k_index": top_k_index.reshape(*orig_shape[:-1], self.top_k),
        }
        if shared_act is not None and shared_gate is not None:
            out["shared_act"] = shared_act.reshape(*orig_shape[:-1], self.d_shared)
            out["shared_gate"] = shared_gate.reshape(*orig_shape[:-1], 1)
        return out

    @torch.inference_mode()
    def verify_block_parity(
        self,
        layer: int,
        h_post_norm: torch.Tensor,
        tol: Optional[float] = None,
        *,
        rel_tol: float = 1e-5,
        max_abs_tol: float = 1e-4,
    ) -> Dict[str, Any]:
        """Assert tight parity vs native `layer.mlp(h_post_norm)` without fp32 sink-token ULP crashes.

        Gates on `rel_l2_err < rel_tol` (1e-5) AND `max_abs_err < max_abs_tol` (1e-4).
        """
        eff_rel_tol = float(tol) if tol is not None else float(rel_tol)
        eff_max_abs_tol = float(max_abs_tol)
        h32 = h_post_norm.to(torch.float32)
        native_out = self.layers[layer].mlp(h32)
        if isinstance(native_out, tuple):
            native_out = native_out[0]
        native_out = native_out.to(torch.float32)
        dec = self.compute_decomposed_block_fp32(layer, h32)
        diff = (dec["y_total"].to(torch.float64) - native_out.to(torch.float64)).abs()
        max_abs = float(diff.max().item())
        rms = float(torch.sqrt(torch.mean(diff * diff)).item())
        nat_norm = float(torch.linalg.norm(native_out.to(torch.float64)).item())
        rel_l2 = float(torch.linalg.norm(diff).item() / max(nat_norm, 1e-30))
        passed = (
            math.isfinite(max_abs)
            and math.isfinite(rel_l2)
            and (rel_l2 < eff_rel_tol)
            and (max_abs < eff_max_abs_tol)
        )
        if not passed:
            raise AssertionError(
                f"MoE block parity FAILED at layer {layer}: "
                f"rel_l2={rel_l2:.3e} (tol={eff_rel_tol:.1e}), "
                f"max_abs={max_abs:.3e} (tol={eff_max_abs_tol:.1e})"
            )
        return {
            "layer": int(layer),
            "rel_l2_err": rel_l2,
            "rel_tol": eff_rel_tol,
            "max_abs_err": max_abs,
            "max_abs_tol": eff_max_abs_tol,
            "rms_err": rms,
            "norm_topk_prob": bool(self.norm_topk_prob),
            "has_shared_expert": bool(self.has_shared_expert),
            "passed": True,
        }


# ---------------------------------------------------------------------------
# 5. Core Mechanism Diagnostic Battery (Shared by Stage B0, B1, and B2!)
# ---------------------------------------------------------------------------

def _rank_aware_tangent_project(
    v: torch.Tensor,
    basis_vecs: Sequence[torch.Tensor],
    min_rel_norm: float = TAN_PROJ_MIN_REL_NORM,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Rank-aware orthogonal projection of `v` (`[N, S, D]`) onto `span(basis_vecs)^perp`.

    Uses exact per-token fp64 SVD of the span matrix `[k, D]` so collinear basis vectors
    never cause numerical blow-up. Flags & zeroes any token with projected norm `< min_rel_norm * ||v||`
    before renormalization, returning `(v_tan_unit, excluded_mask, meta)`.
    """
    v64 = v.to(torch.float64)
    lead_shape = v64.shape[:-1]
    d = int(v64.shape[-1])
    v_flat = v64.reshape(-1, d)
    m = int(v_flat.shape[0])
    v_norm = torch.linalg.norm(v_flat, dim=-1)  # [M]

    k = len(basis_vecs)
    if k == 0:
        excl = v_norm <= 1e-12
        v_unit = torch.where(excl.unsqueeze(-1), torch.zeros_like(v_flat), v_flat / v_norm.clamp_min(1e-30).unsqueeze(-1))
        return v_unit.reshape(*lead_shape, d).to(torch.float32), excl.reshape(lead_shape), {
            "n_tokens": m,
            "excluded_tan_count": int(excl.sum().item()),
            "excluded_tan_frac": float(excl.sum().item() / max(m, 1)),
            "span_dim": 0,
            "span_energy_frac": 0.0,
        }

    # Stack normalized basis vectors [M, k, D]
    b_list = []
    for bv in basis_vecs:
        bf = bv.to(torch.float64).reshape(-1, d)
        bn = torch.linalg.norm(bf, dim=-1, keepdim=True).clamp_min(1e-30)
        b_list.append(bf / bn)
    B_mat = torch.stack(b_list, dim=1)  # [M, k, D]

    # Batched SVD on [M, k, D]: B = U S Vh (full_matrices=False -> Vh is [M, k, D])
    _, S_val, Vh = torch.linalg.svd(B_mat, full_matrices=False)
    # Rank mask: retain singular directions > 1e-6 * s_max
    s_max = S_val[:, :1].clamp_min(1e-30)
    rank_mask = S_val > (1e-6 * s_max)  # [M, k]

    # Project v onto orthonormal span rows Vh: coeffs = (Vh @ v) * rank_mask
    coeffs = torch.einsum("mkd,md->mk", Vh, v_flat) * rank_mask.to(torch.float64)
    v_par = torch.einsum("mk,mkd->md", coeffs, Vh)
    v_perp = v_flat - v_par

    perp_norm = torch.linalg.norm(v_perp, dim=-1)
    par_sq = torch.sum(v_par * v_par, dim=-1)
    tot_sq = torch.sum(v_flat * v_flat, dim=-1)
    span_energy_frac = float(par_sq.sum().item() / max(tot_sq.sum().item(), 1e-30))

    thresh = float(min_rel_norm) * v_norm
    excluded = (v_norm <= 1e-12) | (perp_norm < thresh) | (perp_norm <= 1e-12)
    v_tan_unit = torch.where(
        excluded.unsqueeze(-1),
        torch.zeros_like(v_perp),
        v_perp / perp_norm.clamp_min(1e-30).unsqueeze(-1),
    )
    n_excl = int(excluded.sum().item())
    return (
        v_tan_unit.reshape(*lead_shape, d).to(torch.float32),
        excluded.reshape(lead_shape),
        {
            "n_tokens": m,
            "excluded_tan_count": n_excl,
            "excluded_tan_frac": float(n_excl / max(m, 1)),
            "span_dim": int(k),
            "mean_effective_rank": float(rank_mask.to(torch.float64).sum(dim=-1).mean().item()),
            "span_energy_frac": span_energy_frac,
            "tan_energy_frac": float(max(0.0, 1.0 - span_energy_frac)),
        },
    )


def compute_postnorm_radial_fractions(
    delta_post: torch.Tensor,
    x_resid: torch.Tensor,
    y_mlp_post: torch.Tensor,
    include_ln_mean: bool = False,
) -> Dict[str, float]:
    """Exact fp64 energy fractions of post-norm perturbation along radial axes & joint span."""
    d64 = delta_post.to(torch.float64)
    tot_sq = float(torch.sum(d64 * d64).item())
    if tot_sq <= 1e-30:
        return {
            "rad_resid_frac": 0.0,
            "rad_mlp_post_frac": 0.0,
            "rad_ln_mean_frac": 0.0,
            "rad_joint_span_frac": 0.0,
            "tan_frac": 0.0,
        }

    def _axis_frac(axis: torch.Tensor) -> float:
        a64 = axis.to(torch.float64)
        an = torch.linalg.norm(a64, dim=-1, keepdim=True)
        valid = an.squeeze(-1) > 1e-12
        dot = torch.sum(d64 * a64, dim=-1) / an.squeeze(-1).clamp_min(1e-30)
        sq = torch.where(valid, dot * dot, torch.zeros_like(dot))
        return float(torch.sum(sq).item() / tot_sq)

    f_resid = _axis_frac(x_resid)
    f_mlp = _axis_frac(y_mlp_post)
    d_model = int(delta_post.shape[-1])
    ones = torch.ones_like(delta_post) / math.sqrt(float(d_model))
    f_ln = _axis_frac(ones) if include_ln_mean else 0.0

    basis = [x_resid, y_mlp_post]
    if include_ln_mean:
        basis.append(ones)
    _, _, tan_meta = _rank_aware_tangent_project(delta_post, basis)
    return {
        "rad_resid_frac": f_resid,
        "rad_mlp_post_frac": f_mlp,
        "rad_ln_mean_frac": f_ln,
        "rad_joint_span_frac": float(tan_meta["span_energy_frac"]),
        "tan_frac": float(tan_meta["tan_energy_frac"]),
    }


def run_quadratic_plateau_gate(
    eval_post_fn: Callable[[torch.Tensor], float],
    delta_post: torch.Tensor,
    *,
    alphas: Sequence[float] = DEFAULT_PLATEAU_ALPHAS,
    plateau_tol: float = 0.05,
    sign_sym_tol: float = 0.05,
    jvp_fisher_fn: Optional[Callable[[torch.Tensor], Tuple[float, str]]] = None,
    label: str = "delta",
    diagnostic_mode: bool = False,
) -> Dict[str, Any]:
    """Evaluate `KL(alpha * delta_post)` across `alphas` and audit quadratic scaling.

    Checks (locked 5% primary tolerance per V7 plan + dual 10% sensitivity reporting):
      1. `| (KL(0.10)/0.01) / (KL(0.05)/0.0025) - 1 | <= plateau_tol` (default 5%,
         with automatic `alpha=0.025` diagnostic check when exceeded, plus 10% flag)
      2. Central-sign symmetry at `alpha=0.05`: `| KL(+0.05)/KL(-0.05) - 1 | <= sign_sym_tol`
         (default 5%, plus 10% flag)
      3. Optional exact `fwAD` JVP / centered-FD Fisher quadratic consistency.
    """
    e_post = float(torch.sum(delta_post.to(torch.float64) ** 2).item())
    guard = check_native_write_nonzero(e_post, label=f"{label}:e_post", diagnostic_mode=diagnostic_mode)
    if not guard["valid"]:
        return {
            "label": label,
            "valid": False,
            "status": "invalid_zero_native_write",
            "plateau_passed": False,
            "plateau_passed_5pct": False,
            "plateau_passed_10pct": False,
            "sign_sym_005_passed": False,
            "sign_sym_005_passed_5pct": False,
            "sign_sym_005_passed_10pct": False,
        }

    alpha_list = sorted(set(float(a) for a in alphas))
    per_alpha: Dict[str, Dict[str, float]] = {}
    for a in alpha_list:
        kl_a = float(eval_post_fn(delta_post * float(a)))
        kappa_a = float(kl_a / (a * a))
        per_alpha[f"{a:.2f}"] = {
            "alpha": a,
            "kl": kl_a,
            "kl_over_alpha2": kappa_a,
            "kl_over_alpha2_per_energy": float(kappa_a / max(e_post, 1e-30)),
        }

    # Central sign symmetry at alpha = 0.05
    kl_pos_005 = per_alpha["0.05"]["kl"] if "0.05" in per_alpha else float(eval_post_fn(delta_post * 0.05))
    kl_neg_005 = float(eval_post_fn(delta_post * (-0.05)))
    sym_res = safe_ratio_strict(
        kl_pos_005, kl_neg_005, label=f"{label}:sign_sym_005", diagnostic_mode=True
    )
    sign_sym_005 = sym_res["ratio"]
    sign_sym_err = None if sign_sym_005 is None else abs(sign_sym_005 - 1.0)
    sign_sym_pass = (sign_sym_err is not None) and (sign_sym_err <= float(sign_sym_tol))
    sign_sym_pass_5pct = (sign_sym_err is not None) and (sign_sym_err <= 0.05)
    sign_sym_pass_10pct = (sign_sym_err is not None) and (sign_sym_err <= 0.10)

    # Plateau check 0.05 -> 0.10
    k005 = per_alpha["0.05"]["kl_over_alpha2"]
    k010 = per_alpha["0.10"]["kl_over_alpha2"]
    plat_res = safe_ratio_strict(k010, k005, label=f"{label}:plateau_010_005", diagnostic_mode=True)
    plat_ratio = plat_res["ratio"]
    plateau_rel_err = None if plat_ratio is None else abs(plat_ratio - 1.0)
    plateau_pass = (plateau_rel_err is not None) and (plateau_rel_err <= float(plateau_tol))
    plateau_pass_5pct = (plateau_rel_err is not None) and (plateau_rel_err <= 0.05)
    plateau_pass_10pct = (plateau_rel_err is not None) and (plateau_rel_err <= 0.10)

    # Diagnostic alpha=0.025 fallback when 0.05 -> 0.10 drifts beyond tolerance
    fallback_0025: Optional[Dict[str, Any]] = None
    if not plateau_pass:
        a_fb = 0.025
        kl_fb = float(eval_post_fn(delta_post * a_fb))
        k_fb = float(kl_fb / (a_fb * a_fb))
        r_fb = safe_ratio_strict(k005, k_fb, label=f"{label}:plateau_005_0025", diagnostic_mode=True)["ratio"]
        fallback_0025 = {
            "alpha": a_fb,
            "kl": kl_fb,
            "kl_over_alpha2": k_fb,
            "plateau_ratio_005_over_0025": r_fb,
            "plateau_rel_err_005_0025": None if r_fb is None else abs(r_fb - 1.0),
        }

    # Finite-dose non-quadraticity at alpha = 1.00
    k100 = per_alpha["1.00"]["kl_over_alpha2"] if "1.00" in per_alpha else None
    fd_ratio = None
    if k100 is not None and k005 > ZERO_NATIVE_FLOOR:
        fd_ratio = float(k100 / k005)

    # Optional JVP Fisher consistency
    jvp_report: Optional[Dict[str, Any]] = None
    if jvp_fisher_fn is not None:
        q_jvp, jvp_method = jvp_fisher_fn(delta_post)
        jvp_rel = abs(float(q_jvp) - k005) / max(abs(k005), 1e-30) if k005 > ZERO_NATIVE_FLOOR else None
        jvp_report = {
            "method": str(jvp_method),
            "quadratic_form_jvp": float(q_jvp),
            "kl_005_over_alpha2": float(k005),
            "rel_err_vs_005": None if jvp_rel is None else float(jvp_rel),
            "passed": bool(jvp_rel is not None and jvp_rel <= 0.05),
        }

    return {
        "label": label,
        "valid": True,
        "status": "valid",
        "E_post": e_post,
        "per_alpha": per_alpha,
        "plateau_ratio_010_over_005": plat_ratio,
        "plateau_rel_err": plateau_rel_err,
        "plateau_tol": float(plateau_tol),
        "plateau_passed": bool(plateau_pass),
        "plateau_passed_5pct": bool(plateau_pass_5pct),
        "plateau_passed_10pct": bool(plateau_pass_10pct),
        "fallback_0025": fallback_0025,
        "kl_pos_005": float(kl_pos_005),
        "kl_neg_005": float(kl_neg_005),
        "sign_sym_005": sign_sym_005,
        "sign_sym_tol": float(sign_sym_tol),
        "sign_sym_005_passed": bool(sign_sym_pass),
        "sign_sym_005_passed_5pct": bool(sign_sym_pass_5pct),
        "sign_sym_005_passed_10pct": bool(sign_sym_pass_10pct),
        "finite_dose_ratio_100_over_005": fd_ratio,
        "jvp_consistency": jvp_report,
    }


def summarize_rotated_plateau_gates(
    plateau_rot_global: Sequence[Dict[str, Any]],
    plateau_rot_pertok: Sequence[Dict[str, Any]],
    *,
    label: str = "rot_all",
) -> Dict[str, Any]:
    """Aggregate quadratic plateau gates across BOTH Global AND PerTok for ALL rotated draws.

    Certification passes ONLY if both arms are non-empty, every draw is `valid=True`,
    and every draw passes both plateau and sign-symmetry checks.
    """
    g_list = list(plateau_rot_global)
    pt_list = list(plateau_rot_pertok)
    all_gates = g_list + pt_list
    has_both = (len(g_list) > 0) and (len(pt_list) > 0)
    all_valid = bool(has_both and all(bool(g.get("valid", False)) for g in all_gates))

    def _p5(g: Dict[str, Any]) -> bool:
        return bool(g.get("valid", False)) and bool(g.get("plateau_passed_5pct", g.get("plateau_passed", False)))

    def _p10(g: Dict[str, Any]) -> bool:
        return bool(g.get("valid", False)) and bool(g.get("plateau_passed_10pct", g.get("plateau_passed", False)))

    def _s5(g: Dict[str, Any]) -> bool:
        return bool(g.get("valid", False)) and bool(
            g.get("sign_sym_005_passed_5pct", g.get("sign_sym_005_passed", False))
        )

    def _s10(g: Dict[str, Any]) -> bool:
        return bool(g.get("valid", False)) and bool(
            g.get("sign_sym_005_passed_10pct", g.get("sign_sym_005_passed", False))
        )

    p5_all = bool(all_valid and all(_p5(g) for g in all_gates))
    p10_all = bool(all_valid and all(_p10(g) for g in all_gates))
    s5_all = bool(all_valid and all(_s5(g) for g in all_gates))
    s10_all = bool(all_valid and all(_s10(g) for g in all_gates))

    g_ok_5 = bool(len(g_list) > 0 and all(_p5(g) and _s5(g) for g in g_list))
    pt_ok_5 = bool(len(pt_list) > 0 and all(_p5(g) and _s5(g) for g in pt_list))
    g_ok_10 = bool(len(g_list) > 0 and all(_p10(g) and _s10(g) for g in g_list))
    pt_ok_10 = bool(len(pt_list) > 0 and all(_p10(g) and _s10(g) for g in pt_list))

    errs = [float(g["plateau_rel_err"]) for g in all_gates if g.get("plateau_rel_err") is not None]
    fd_vals = [
        float(g["finite_dose_ratio_100_over_005"])
        for g in all_gates
        if g.get("finite_dose_ratio_100_over_005") is not None
    ]
    worst_fd = max(fd_vals, key=lambda v: abs(v - 1.0)) if fd_vals else None

    return {
        "label": label,
        "valid": all_valid,
        "status": "valid" if all_valid else "invalid_or_incomplete_rotated_gates",
        "n_global": len(g_list),
        "n_pertok": len(pt_list),
        "plateau_passed": p5_all,
        "plateau_passed_5pct": p5_all,
        "plateau_passed_10pct": p10_all,
        "sign_sym_005_passed": s5_all,
        "sign_sym_005_passed_5pct": s5_all,
        "sign_sym_005_passed_10pct": s10_all,
        "all_global_passed_5pct": g_ok_5,
        "all_pertok_passed_5pct": pt_ok_5,
        "all_global_passed_10pct": g_ok_10,
        "all_pertok_passed_10pct": pt_ok_10,
        "max_plateau_rel_err": max(errs) if errs else None,
        "finite_dose_ratio_100_over_005": worst_fd,
        "rot0_global": g_list[0] if g_list else None,
        "rot0_pertok": pt_list[0] if pt_list else None,
        "per_rotation_global": g_list,
        "per_rotation_pertok": pt_list,
    }


def run_cross_token_coherence_battery(
    eval_post_fn: Callable[[torch.Tensor], float],
    delta_post: torch.Tensor,
    *,
    seed: int = 42,
    n_signflip_seeds: int = DEFAULT_SIGNFLIP_SEEDS,
    n_single_tokens: int = DEFAULT_SINGLE_TOK_COUNT,
    alphas_signflip: Sequence[float] = (0.10, 1.00),
    alpha_single: float = 0.10,
    eval_seq0_fn: Optional[Callable[[torch.Tensor], float]] = None,
    label: str = "delta",
    diagnostic_mode: bool = False,
) -> Dict[str, Any]:
    """Isolate cross-token Hessian coupling `sum_{t != s} d_t^T F_{ts} d_s` via:
      1. Random per-token sign flips `eps_{b,t} ~ Unif{+-1}` (`M` seeds) at `alpha in {0.10, 1.00}`.
      2. Exact single-token perturbations on `n_single_tokens` within-sequence positions vs
         joint perturbation on the exact same subset at `alpha=0.10`.
    """
    bsz, seq_len, _ = delta_post.shape
    signflip_out: Dict[str, Any] = {}
    for alpha in alphas_signflip:
        a = float(alpha)
        kl_joint = float(eval_post_fn(delta_post * a))
        check_native_write_nonzero(
            float(torch.sum(delta_post.to(torch.float64) ** 2).item()),
            kl_joint,
            label=f"{label}:signflip_joint_a{a:.2f}",
            diagnostic_mode=diagnostic_mode,
        )
        sf_kls: List[float] = []
        for m_i in range(int(n_signflip_seeds)):
            rng = np.random.default_rng(derive_seed("v7_tok_signflip", label, f"{a:.2f}", m_i, seed))
            signs = rng.choice([-1.0, 1.0], size=(bsz, seq_len, 1)).astype(np.float32)
            signs_t = torch.as_tensor(signs, dtype=torch.float32, device=delta_post.device)
            sf_kls.append(float(eval_post_fn(delta_post * (a * signs_t))))
        arr = np.asarray(sf_kls, dtype=np.float64)
        mean_sf = float(np.mean(arr))
        sd_sf = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        se_sf = float(sd_sf / math.sqrt(float(arr.size))) if arr.size > 0 else 0.0
        r_sf = safe_ratio_strict(
            mean_sf, kl_joint, label=f"{label}:sf_over_joint_a{a:.2f}", diagnostic_mode=True
        )
        cross_frac = None if not r_sf["valid"] else float(1.0 - float(r_sf["ratio"]))
        signflip_out[f"{a:.2f}"] = {
            "alpha": a,
            "kl_joint": kl_joint,
            "kl_signflip_mean": mean_sf,
            "kl_signflip_sd": sd_sf,
            "kl_signflip_se": se_sf,
            "kl_signflip_per_seed": [float(x) for x in sf_kls],
            "within_token_frac": r_sf["ratio"],
            "cross_token_frac": cross_frac,
        }

    # Test 2: Single-token perturbations on within-sequence positions (excites intra-sequence F_{ts}!)
    n_target = min(int(n_single_tokens), bsz * seq_len)
    rng_s = np.random.default_rng(derive_seed("v7_single_tok_pos", label, seed))
    positions: List[Tuple[int, int]] = []
    if seq_len >= n_target:
        chosen_t = np.sort(rng_s.choice(seq_len, size=n_target, replace=False))
        positions = [(0, int(t)) for t in chosen_t.tolist()]
    else:
        for b_i in range(bsz):
            for t_i in range(seq_len):
                positions.append((b_i, t_i))
                if len(positions) >= n_target:
                    break
            if len(positions) >= n_target:
                break

    a_s = float(alpha_single)
    all_seq0 = all(b_i == 0 for b_i, _ in positions)
    use_fast_seq0 = (eval_seq0_fn is not None) and all_seq0

    single_sum = 0.0
    per_pos_kls: List[float] = []
    if use_fast_seq0:
        assert eval_seq0_fn is not None
        dp_s0 = delta_post[:1]
        joint_s0 = torch.zeros_like(dp_s0)
        for _, t_i in positions:
            joint_s0[0, t_i, :] = dp_s0[0, t_i, :]
            one_s0 = torch.zeros_like(dp_s0)
            one_s0[0, t_i, :] = dp_s0[0, t_i, :]
            kl_t = float(eval_seq0_fn(one_s0 * a_s))
            per_pos_kls.append(kl_t)
            single_sum += kl_t
        kl_subset_joint = float(eval_seq0_fn(joint_s0 * a_s))
    else:
        joint_subset = torch.zeros_like(delta_post)
        for b_i, t_i in positions:
            joint_subset[b_i, t_i, :] = delta_post[b_i, t_i, :]
            one_tok = torch.zeros_like(delta_post)
            one_tok[b_i, t_i, :] = delta_post[b_i, t_i, :]
            kl_t = float(eval_post_fn(one_tok * a_s))
            per_pos_kls.append(kl_t)
            single_sum += kl_t
        kl_subset_joint = float(eval_post_fn(joint_subset * a_s))

    r_sub = safe_ratio_strict(
        single_sum, kl_subset_joint, label=f"{label}:single_vs_joint", diagnostic_mode=True
    )
    single_cross_frac = None if not r_sub["valid"] else float(1.0 - float(r_sub["ratio"]))

    return {
        "label": label,
        "sign_flip": signflip_out,
        "single_token_subset": {
            "alpha": a_s,
            "scope": "seq0_fast_bs1" if use_fast_seq0 else "full_eval",
            "n_positions": len(positions),
            "positions": [[int(b), int(t)] for b, t in positions],
            "kl_single_sum": float(single_sum),
            "kl_subset_joint": float(kl_subset_joint),
            "within_token_frac": r_sub["ratio"],
            "cross_token_frac": single_cross_frac,
            "cross_term_kl": float(kl_subset_joint - single_sum),
        },
    }


def eval_seven_controls(
    eval_post_fn: Callable[[torch.Tensor], float],
    delta_post_nat: torch.Tensor,
    delta_post_rot_pertok: torch.Tensor,
    x_resid: torch.Tensor,
    y_mlp_post: torch.Tensor,
    *,
    w_down_eff: Optional[torch.Tensor] = None,
    w_down_pushforward_fn: Optional[Callable[[int], torch.Tensor]] = None,
    delta_post_tail: Optional[torch.Tensor] = None,
    direct_logit_lens_fn: Optional[Callable[[torch.Tensor], float]] = None,
    has_ln_mean_nullspace: bool = False,
    alphas: Sequence[float] = DEFAULT_CONTROL_ALPHAS,
    k_seeds: int = DEFAULT_K_ROTATIONS,
    seed: int = 42,
    label: str = "controls",
) -> Dict[str, Any]:
    """Evaluate all 7 cleanly identified post-norm controls matched per-token to `||delta_post_nat_t||_2`."""
    dev = delta_post_nat.device
    bsz, seq_len, d_model = delta_post_nat.shape
    nat_norm_tok = torch.linalg.norm(delta_post_nat.to(torch.float64), dim=-1, keepdim=True)  # [B, S, 1]
    nat_norm_f32 = nat_norm_tok.to(torch.float32)
    e_nat_post = float(torch.sum(nat_norm_tok ** 2).item())
    check_native_write_nonzero(e_nat_post, label=f"{label}:e_nat_post")

    def _scale_unit_to_nat(u: torch.Tensor) -> torch.Tensor:
        u64 = u.to(torch.float64)
        un = torch.linalg.norm(u64, dim=-1, keepdim=True)
        unit = torch.where(un > 1e-12, u64 / un.clamp_min(1e-30), torch.zeros_like(u64))
        return (unit * nat_norm_tok).to(device=dev, dtype=torch.float32)

    # Pre-build deterministic control directions
    iso_pertok_list: List[torch.Tensor] = []
    iso_shared_list: List[torch.Tensor] = []
    wdown_push_list: List[torch.Tensor] = []
    for k_i in range(int(k_seeds)):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(derive_seed("v7_ctrl_iso_pt", label, k_i, seed))
        u_pt = torch.randn((bsz, seq_len, d_model), generator=gen, dtype=torch.float32).to(dev)
        iso_pertok_list.append(_scale_unit_to_nat(u_pt))

        gen_sh = torch.Generator(device="cpu")
        gen_sh.manual_seed(derive_seed("v7_ctrl_iso_sh", label, k_i, seed))
        u_sh = torch.randn((1, 1, d_model), generator=gen_sh, dtype=torch.float32).to(dev).expand(bsz, seq_len, d_model)
        iso_shared_list.append(_scale_unit_to_nat(u_sh))

        if w_down_pushforward_fn is not None:
            pw = w_down_pushforward_fn(k_i).to(device=dev, dtype=torch.float32)
            wdown_push_list.append(_scale_unit_to_nat(pw))
        elif w_down_eff is not None:
            d_mlp = int(w_down_eff.shape[1])
            gen_w = torch.Generator(device="cpu")
            gen_w.manual_seed(derive_seed("v7_ctrl_wdown", label, k_i, seed))
            g_w = torch.randn((bsz, seq_len, d_mlp), generator=gen_w, dtype=torch.float32).to(dev)
            pw = F.linear(g_w, w_down_eff.to(device=dev, dtype=torch.float32))
            wdown_push_list.append(_scale_unit_to_nat(pw))

    # Radial directions (strictly post-norm injection site!)
    ctrl_rad_resid = _scale_unit_to_nat(x_resid)
    ctrl_rad_mlp_post = _scale_unit_to_nat(y_mlp_post)
    ones_dir = torch.ones((1, 1, d_model), dtype=torch.float32, device=dev).expand(bsz, seq_len, d_model)
    ctrl_ln_mean = _scale_unit_to_nat(ones_dir) if has_ln_mean_nullspace else None

    # Rank-aware tangent projections (2D span: [x_resid, y_mlp_post], plus 3D with LN mean on Pythia)
    basis_2d = [x_resid, y_mlp_post]
    tan_nat_u, excl_nat_2d, meta_tan_nat_2d = _rank_aware_tangent_project(delta_post_nat, basis_2d)
    tan_rot_u, excl_rot_2d, meta_tan_rot_2d = _rank_aware_tangent_project(delta_post_rot_pertok, basis_2d)
    tan_iso_u, excl_iso_2d, meta_tan_iso_2d = _rank_aware_tangent_project(iso_pertok_list[0], basis_2d)

    # Match tangent controls strictly on the common non-excluded token support (rescaling excluded tokens to 0!)
    excl_common_2d = excl_nat_2d | excl_rot_2d | excl_iso_2d
    keep_2d = (~excl_common_2d).to(torch.float32).unsqueeze(-1)
    ctrl_tan_nat_2d = tan_nat_u * nat_norm_f32 * keep_2d
    ctrl_tan_rot_2d = tan_rot_u * nat_norm_f32 * keep_2d
    ctrl_tan_iso_2d = tan_iso_u * nat_norm_f32 * keep_2d

    tan_3d_bundle: Optional[Dict[str, Any]] = None
    if has_ln_mean_nullspace:
        basis_3d = [x_resid, y_mlp_post, ones_dir]
        t_n3, ex_n3, m_n3 = _rank_aware_tangent_project(delta_post_nat, basis_3d)
        t_r3, ex_r3, m_r3 = _rank_aware_tangent_project(delta_post_rot_pertok, basis_3d)
        t_i3, ex_i3, m_i3 = _rank_aware_tangent_project(iso_pertok_list[0], basis_3d)
        ex_c3 = ex_n3 | ex_r3 | ex_i3
        keep_3d = (~ex_c3).to(torch.float32).unsqueeze(-1)
        tan_3d_bundle = {
            "nat": t_n3 * nat_norm_f32 * keep_3d,
            "rot": t_r3 * nat_norm_f32 * keep_3d,
            "iso": t_i3 * nat_norm_f32 * keep_3d,
            "meta_nat": m_n3,
            "meta_rot": m_r3,
            "excluded_common_frac": float(ex_c3.to(torch.float64).mean().item()),
        }

    # Radial alignment energy fractions for nat & rot
    rad_fracs_nat = compute_postnorm_radial_fractions(
        delta_post_nat, x_resid, y_mlp_post, include_ln_mean=has_ln_mean_nullspace
    )
    rad_fracs_rot = compute_postnorm_radial_fractions(
        delta_post_rot_pertok, x_resid, y_mlp_post, include_ln_mean=has_ln_mean_nullspace
    )

    per_alpha_out: Dict[str, Any] = {}
    for alpha in alphas:
        a = float(alpha)
        a_key = f"{a:.2f}"
        kl_nat = float(eval_post_fn(delta_post_nat * a))
        kl_rot = float(eval_post_fn(delta_post_rot_pertok * a))

        iso_pt_kls = [float(eval_post_fn(d * a)) for d in iso_pertok_list]
        iso_sh_kls = [float(eval_post_fn(d * a)) for d in iso_shared_list]
        wdown_kls = [float(eval_post_fn(d * a)) for d in wdown_push_list] if wdown_push_list else []

        kl_rad_resid = float(eval_post_fn(ctrl_rad_resid * a))
        kl_rad_mlp_post = float(eval_post_fn(ctrl_rad_mlp_post * a))
        kl_ln_mean = float(eval_post_fn(ctrl_ln_mean * a)) if ctrl_ln_mean is not None else None

        kl_tan_nat = float(eval_post_fn(ctrl_tan_nat_2d * a))
        kl_tan_rot = float(eval_post_fn(ctrl_tan_rot_2d * a))
        kl_tan_iso = float(eval_post_fn(ctrl_tan_iso_2d * a))

        tan_3d_eval: Optional[Dict[str, Any]] = None
        if tan_3d_bundle is not None:
            kl_t3_n = float(eval_post_fn(tan_3d_bundle["nat"] * a))
            kl_t3_r = float(eval_post_fn(tan_3d_bundle["rot"] * a))
            kl_t3_i = float(eval_post_fn(tan_3d_bundle["iso"] * a))
            tan_3d_eval = {
                "kl_tan_nat": kl_t3_n,
                "kl_tan_rot": kl_t3_r,
                "kl_tan_iso": kl_t3_i,
                "R_tan_rot_over_nat": safe_ratio_strict(kl_t3_r, kl_t3_n, diagnostic_mode=True)["ratio"],
                "tan_nat_over_tan_iso": safe_ratio_strict(kl_t3_n, kl_t3_i, diagnostic_mode=True)["ratio"],
                "tan_rot_over_tan_iso": safe_ratio_strict(kl_t3_r, kl_t3_i, diagnostic_mode=True)["ratio"],
                "excluded_common_frac": tan_3d_bundle["excluded_common_frac"],
            }

        # Control 7a: Sign flip (strictly finite-dose odd diagnostic!)
        kl_nat_neg = float(eval_post_fn(delta_post_nat * (-a)))
        kl_rot_neg = float(eval_post_fn(delta_post_rot_pertok * (-a)))
        sf_nat = safe_ratio_strict(kl_nat, kl_nat_neg, diagnostic_mode=True)["ratio"]
        sf_rot = safe_ratio_strict(kl_rot, kl_rot_neg, diagnostic_mode=True)["ratio"]

        # Control 7b: Polarization cross-term between bulk (u) and tail (v)
        pol_out: Optional[Dict[str, Any]] = None
        if delta_post_tail is not None:
            kl_u = kl_nat
            kl_v = float(eval_post_fn(delta_post_tail * a))
            kl_uv = float(eval_post_fn((delta_post_nat + delta_post_tail) * a))
            pol_val = 0.5 * (kl_uv - kl_u - kl_v)
            denom_pol = math.sqrt(max(kl_u * kl_v, 0.0))
            rho_pol = float(pol_val / denom_pol) if denom_pol > ZERO_NATIVE_FLOOR else None
            pol_out = {
                "kl_bulk_u": kl_u,
                "kl_tail_v": kl_v,
                "kl_sum_u_plus_v": kl_uv,
                "polarization_cross_term": float(pol_val),
                "polarization_cosine_proxy": rho_pol,
            }

        # Control 7c: Direct logit lens (explicitly tagged surrogate_no_suffix_jacobian=True!)
        dll_out: Optional[Dict[str, Any]] = None
        if direct_logit_lens_fn is not None:
            dll_nat = float(direct_logit_lens_fn(delta_post_nat * a))
            dll_rot = float(direct_logit_lens_fn(delta_post_rot_pertok * a))
            dll_iso = float(direct_logit_lens_fn(iso_pertok_list[0] * a))
            dll_out = {
                "surrogate_no_suffix_jacobian": True,
                "kl_nat_direct": dll_nat,
                "kl_rot_direct": dll_rot,
                "kl_iso_direct": dll_iso,
                "rot_over_nat_direct": safe_ratio_strict(dll_rot, dll_nat, diagnostic_mode=True)["ratio"],
            }

        iso_pt_mean = float(np.mean(iso_pt_kls))
        iso_sh_mean = float(np.mean(iso_sh_kls))
        wdown_mean = float(np.mean(wdown_kls)) if wdown_kls else None

        per_alpha_out[a_key] = {
            "alpha": a,
            "injection_site": "post_norm_residual_stream",
            "kl_nat": kl_nat,
            "kl_rot_pertok": kl_rot,
            "R_PerTok": safe_ratio_strict(kl_rot, kl_nat, diagnostic_mode=True)["ratio"],
            "ctrl_iso_pertok": {
                "kl_mean": iso_pt_mean,
                "kl_per_seed": iso_pt_kls,
                "nat_over_iso": safe_ratio_strict(kl_nat, iso_pt_mean, diagnostic_mode=True)["ratio"],
                "rot_over_iso": safe_ratio_strict(kl_rot, iso_pt_mean, diagnostic_mode=True)["ratio"],
            },
            "ctrl_iso_shared": {
                "kl_mean": iso_sh_mean,
                "kl_per_seed": iso_sh_kls,
                "nat_over_iso_shared": safe_ratio_strict(kl_nat, iso_sh_mean, diagnostic_mode=True)["ratio"],
                "rot_over_iso_shared": safe_ratio_strict(kl_rot, iso_sh_mean, diagnostic_mode=True)["ratio"],
                "shared_over_pertok": safe_ratio_strict(iso_sh_mean, iso_pt_mean, diagnostic_mode=True)["ratio"],
            },
            "ctrl_Wdown_pushforward": {
                "pushforward_anisotropic": True,
                "available": bool(wdown_mean is not None),
                "kl_mean": wdown_mean,
                "kl_per_seed": wdown_kls,
                "nat_over_wdown": (
                    safe_ratio_strict(kl_nat, wdown_mean, diagnostic_mode=True)["ratio"]
                    if wdown_mean is not None
                    else None
                ),
            },
            "ctrl_rad_resid": {
                "kl": kl_rad_resid,
                "rad_over_iso": safe_ratio_strict(kl_rad_resid, iso_pt_mean, diagnostic_mode=True)["ratio"],
                "ctrl_ln_mean_kl": kl_ln_mean,
                "ctrl_ln_mean_over_iso": (
                    safe_ratio_strict(kl_ln_mean, iso_pt_mean, diagnostic_mode=True)["ratio"]
                    if kl_ln_mean is not None
                    else None
                ),
            },
            "ctrl_rad_mlp_post": {
                "injection_site": "post_norm_residual_stream_strictly_after_rmsnorm",
                "kl": kl_rad_mlp_post,
                "rad_over_iso": safe_ratio_strict(kl_rad_mlp_post, iso_pt_mean, diagnostic_mode=True)["ratio"],
            },
            "ctrl_tan": {
                "span": "span(x_resid, y_mlp_post)^perp",
                "kl_tan_nat": kl_tan_nat,
                "kl_tan_rot": kl_tan_rot,
                "kl_tan_iso": kl_tan_iso,
                "R_tan_rot_over_nat": safe_ratio_strict(kl_tan_rot, kl_tan_nat, diagnostic_mode=True)["ratio"],
                "tan_nat_over_tan_iso": safe_ratio_strict(kl_tan_nat, kl_tan_iso, diagnostic_mode=True)["ratio"],
                "tan_rot_over_tan_iso": safe_ratio_strict(kl_tan_rot, kl_tan_iso, diagnostic_mode=True)["ratio"],
                "excluded_tan_nat_frac": meta_tan_nat_2d["excluded_tan_frac"],
                "excluded_tan_rot_frac": meta_tan_rot_2d["excluded_tan_frac"],
                "excluded_tan_common_frac": float(excl_common_2d.to(torch.float64).mean().item()),
                "tan_3d_ln": tan_3d_eval,
            },
            "sign_flip": {
                "finite_dose_odd_diagnostic": True,
                "kl_nat_pos": kl_nat,
                "kl_nat_neg": kl_nat_neg,
                "nat_pos_over_neg": sf_nat,
                "kl_rot_pos": kl_rot,
                "kl_rot_neg": kl_rot_neg,
                "rot_pos_over_neg": sf_rot,
            },
            "polarization": pol_out,
            "direct_logit_lens": dll_out,
        }

    return {
        "label": label,
        "E_nat_post": e_nat_post,
        "has_ln_mean_nullspace": bool(has_ln_mean_nullspace),
        "radial_fractions_nat": rad_fracs_nat,
        "radial_fractions_rot": rad_fracs_rot,
        "tan_2d_meta_nat": meta_tan_nat_2d,
        "tan_2d_meta_rot": meta_tan_rot_2d,
        "per_alpha": per_alpha_out,
    }


# ---------------------------------------------------------------------------
# 6. Exhaustive 6-Ordering Curvature Mechanism Verdict Classifier
# ---------------------------------------------------------------------------

ALL_SIX_ORDERINGS: Dict[Tuple[str, str, str], str] = {
    ("ROT", "ISO", "NAT"): "ROT < ISO < NAT (rot damped below iso OR nat elevated above iso)",
    ("ROT", "NAT", "ISO"): "ROT < NAT < ISO (both damped below iso, rot more strongly damped)",
    ("ISO", "ROT", "NAT"): "ISO < ROT < NAT (both elevated above iso, nat more strongly elevated)",
    ("ISO", "NAT", "ROT"): "ISO < NAT < ROT (both elevated above iso, rot more strongly elevated)",
    ("NAT", "ROT", "ISO"): "NAT < ROT < ISO (both damped below iso, nat more strongly damped)",
    ("NAT", "ISO", "ROT"): "NAT < ISO < ROT (nat damped below iso while rot elevated above iso)",
}


def classify_triplet_ordering(
    k_nat: float, k_rot: float, k_iso: float, tie_tol: float = 0.05
) -> Dict[str, Any]:
    """Classify `(k_nat, k_rot, k_iso)` exhaustively across all 6 permutations (+ tie annotation)."""
    items = [("NAT", float(k_nat)), ("ROT", float(k_rot)), ("ISO", float(k_iso))]
    items_sorted = sorted(items, key=lambda kv: kv[1])
    perm = (items_sorted[0][0], items_sorted[1][0], items_sorted[2][0])
    assert perm in ALL_SIX_ORDERINGS
    # Check pairwise near-ties
    ties: List[str] = []
    for i in range(3):
        for j in range(i + 1, 3):
            n_i, v_i = items_sorted[i]
            n_j, v_j = items_sorted[j]
            if abs(v_j - v_i) / max(abs(v_j), abs(v_i), 1e-30) <= float(tie_tol):
                ties.append(f"{n_i}~={n_j}")
    return {
        "strict_ordering": " < ".join(perm),
        "permutation_key": list(perm),
        "description": ALL_SIX_ORDERINGS[perm],
        "near_ties": ties,
        "all_tied": len(ties) == 3,
        "values": {"NAT": float(k_nat), "ROT": float(k_rot), "ISO": float(k_iso)},
    }


def classify_curvature_mechanism(
    *,
    plateau_nat: Dict[str, Any],
    cross_token_nat: Dict[str, Any],
    cross_token_rot: Dict[str, Any],
    controls: Dict[str, Any],
    rom_factorization_010: Dict[str, Any],
    rom_factorization_100: Optional[Dict[str, Any]] = None,
    plateau_rot: Optional[Dict[str, Any]] = None,
    null_tol: float = 0.06,
) -> Dict[str, Any]:
    """Complete, non-short-circuiting verdict classifier covering all 6 orderings + continuous mechanism shares.

    - Distinguishes `INVALID_NO_BRACKET_EXCLUDED` from `INVALID_ZERO_NATIVE_WRITE`.
    - Wires 3D LayerNorm-aware controls (`tan_3d_ln` + `ctrl_ln_mean`) on Pre-LN LayerNorm models.
    - Audits quadratic regime on BOTH native and rotated directions (`QUADRATIC_VERIFIED` vs
      `FINITE_DOSE_DRIFT`) WITHOUT short-circuiting the full mechanism decomposition!
    """
    if not plateau_nat.get("valid", False):
        return {
            "primary_verdict": "INVALID_ZERO_NATIVE_WRITE",
            "valid": False,
            "status": str(plateau_nat.get("status", "invalid_zero_native_write")),
        }
    if not rom_factorization_010.get("valid", False):
        rom_status = str(rom_factorization_010.get("status", "invalid_zero_native_write"))
        if rom_status == "invalid_no_bracket_excluded":
            return {
                "primary_verdict": "INVALID_NO_BRACKET_EXCLUDED",
                "valid": False,
                "status": rom_status,
            }
        return {
            "primary_verdict": "INVALID_ZERO_NATIVE_WRITE",
            "valid": False,
            "status": rom_status,
        }

    c010 = controls["per_alpha"]["0.10"]
    c100 = controls["per_alpha"].get("1.00")

    k_nat = float(c010["kl_nat"])
    k_rot = float(c010["kl_rot_pertok"])
    k_iso_pt = float(c010["ctrl_iso_pertok"]["kl_mean"])
    k_iso_sh = float(c010["ctrl_iso_shared"]["kl_mean"])

    ord_pt = classify_triplet_ordering(k_nat, k_rot, k_iso_pt)
    ord_sh = classify_triplet_ordering(k_nat, k_rot, k_iso_sh)

    r_global_010 = float(rom_factorization_010["R_global"])
    r_pertok_010 = float(rom_factorization_010["R_PerTok"])
    r_pertok_010_ctrl = float(c010["R_PerTok"]) if c010.get("R_PerTok") is not None else r_pertok_010
    r_pertok_100 = (
        float(rom_factorization_100["R_PerTok"])
        if (rom_factorization_100 is not None and rom_factorization_100.get("valid"))
        else (float(c100["R_PerTok"]) if (c100 is not None and c100.get("R_PerTok") is not None) else None)
    )

    # 1. Quadratic / Finite-dose audit across BOTH native AND all rotated arms/draws (NEVER short-circuits!)
    # Missing or `valid=False` rotated gates NEVER default to passing!
    def _gate_ok(gate: Optional[Dict[str, Any]], *, tol_key: str) -> bool:
        if gate is None or not bool(gate.get("valid", False)):
            return False
        if tol_key == "5pct":
            p_ok = bool(gate.get("plateau_passed_5pct", gate.get("plateau_passed", False)))
            s_ok = bool(gate.get("sign_sym_005_passed_5pct", gate.get("sign_sym_005_passed", False)))
        else:
            p_ok = bool(gate.get("plateau_passed_10pct", gate.get("plateau_passed", False)))
            s_ok = bool(gate.get("sign_sym_005_passed_10pct", gate.get("sign_sym_005_passed", False)))
        return bool(p_ok and s_ok)

    def _rot_ok(rot_spec: Any, *, tol_key: str) -> bool:
        if rot_spec is None:
            return False
        if isinstance(rot_spec, (list, tuple)):
            return bool(len(rot_spec) > 0 and all(_gate_ok(g, tol_key=tol_key) for g in rot_spec))
        if isinstance(rot_spec, dict):
            return _gate_ok(rot_spec, tol_key=tol_key)
        return False

    nat_plateau_ok = _gate_ok(plateau_nat, tol_key="5pct")
    rot_plateau_ok = _rot_ok(plateau_rot, tol_key="5pct")
    both_plateau_ok = bool(nat_plateau_ok and rot_plateau_ok)
    quadratic_regime_status = "QUADRATIC_VERIFIED" if both_plateau_ok else "FINITE_DOSE_DRIFT"

    nat_plateau_ok_10pct = _gate_ok(plateau_nat, tol_key="10pct")
    rot_plateau_ok_10pct = _rot_ok(plateau_rot, tol_key="10pct")
    both_plateau_ok_10pct = bool(nat_plateau_ok_10pct and rot_plateau_ok_10pct)
    quadratic_regime_status_10pct = "QUADRATIC_VERIFIED" if both_plateau_ok_10pct else "FINITE_DOSE_DRIFT"

    fd_ratio_nat = plateau_nat.get("finite_dose_ratio_100_over_005")
    if isinstance(plateau_rot, dict):
        fd_ratio_rot = plateau_rot.get("finite_dose_ratio_100_over_005")
    elif isinstance(plateau_rot, (list, tuple)):
        fd_cands = [
            float(g["finite_dose_ratio_100_over_005"])
            for g in plateau_rot
            if isinstance(g, dict) and g.get("finite_dose_ratio_100_over_005") is not None
        ]
        fd_ratio_rot = max(fd_cands, key=lambda v: abs(v - 1.0)) if fd_cands else None
    else:
        fd_ratio_rot = None
    sf_100_nat = c100["sign_flip"]["nat_pos_over_neg"] if c100 is not None else None
    sf_100_rot = c100["sign_flip"].get("rot_pos_over_neg") if c100 is not None else None
    finite_dose_nonquad = bool(
        (fd_ratio_nat is not None and abs(fd_ratio_nat - 1.0) > 0.20)
        or (fd_ratio_rot is not None and abs(fd_ratio_rot - 1.0) > 0.20)
        or (sf_100_nat is not None and abs(sf_100_nat - 1.0) > 0.15)
        or (sf_100_rot is not None and abs(sf_100_rot - 1.0) > 0.15)
    )

    # 2. Cross-token coherence check at alpha=0.10
    ct_nat = cross_token_nat["sign_flip"]["0.10"].get("cross_token_frac")
    ct_rot = cross_token_rot["sign_flip"]["0.10"].get("cross_token_frac")
    kl_sf_nat = cross_token_nat["sign_flip"]["0.10"]["kl_signflip_mean"]
    kl_sf_rot = cross_token_rot["sign_flip"]["0.10"]["kl_signflip_mean"]
    r_sf_010 = safe_ratio_strict(kl_sf_rot, kl_sf_nat, diagnostic_mode=True)["ratio"]
    cross_token_large = bool(
        (ct_nat is not None and abs(ct_nat) > 0.25)
        or (ct_rot is not None and abs(ct_rot) > 0.25)
    )
    cross_token_explains_gap = bool(
        cross_token_large
        and (r_sf_010 is not None)
        and (
            abs(r_sf_010 - 1.0) <= 0.08
            or abs(r_sf_010 - r_pertok_010) >= 0.15
        )
    )

    # 3. Radial (+ LN-mean nullspace on Pre-LN LayerNorm models) vs Anisotropic-Subspace decomposition
    has_ln = bool(controls.get("has_ln_mean_nullspace", False))
    tan_3d = c010["ctrl_tan"].get("tan_3d_ln") if has_ln else None

    rad_kls = [
        float(c010["ctrl_rad_resid"]["kl"]),
        float(c010["ctrl_rad_mlp_post"]["kl"]),
    ]
    ln_mean_kl = c010["ctrl_rad_resid"].get("ctrl_ln_mean_kl")
    if has_ln and ln_mean_kl is not None:
        rad_kls.append(float(ln_mean_kl))
    kl_rad_min = min(rad_kls)
    kl_rad_max = max(rad_kls)

    if has_ln and tan_3d is not None:
        kl_tan_iso = float(tan_3d["kl_tan_iso"])
        kl_tan_nat = float(tan_3d["kl_tan_nat"])
        r_tan = tan_3d["R_tan_rot_over_nat"]
        tan_nat_over_iso = tan_3d.get(
            "tan_nat_over_tan_iso",
            safe_ratio_strict(kl_tan_nat, kl_tan_iso, diagnostic_mode=True)["ratio"],
        )
        tan_control_used = "tan_3d_ln"
    else:
        kl_tan_iso = float(c010["ctrl_tan"]["kl_tan_iso"])
        kl_tan_nat = float(c010["ctrl_tan"]["kl_tan_nat"])
        r_tan = c010["ctrl_tan"]["R_tan_rot_over_nat"]
        tan_nat_over_iso = c010["ctrl_tan"]["tan_nat_over_tan_iso"]
        tan_control_used = "tan_2d"

    nat_rad_frac = float(controls["radial_fractions_nat"]["rad_joint_span_frac"])
    rot_rad_frac = float(controls["radial_fractions_rot"]["rad_joint_span_frac"])
    rad_frac_diff = abs(rot_rad_frac - nat_rad_frac)

    rad_contrast_strong = (
        (kl_tan_iso > ZERO_NATIVE_FLOOR)
        and ((kl_rad_min / kl_tan_iso < 0.65) or (kl_rad_max / kl_tan_iso > 1.35))
    )
    # Pair r_tan with r_pertok_010_ctrl (same rotation seed, avoiding 1-seed vs K-seed mismatch!)
    radial_shift = abs(float(r_tan) - r_pertok_010_ctrl) if r_tan is not None else 0.0
    has_radial = bool(
        rad_contrast_strong
        and (
            (radial_shift > 0.05)
            or (rad_frac_diff > 0.05 and abs(r_pertok_010_ctrl - 1.0) > null_tol)
        )
    )

    has_subspace = bool(
        (r_tan is not None and abs(float(r_tan) - 1.0) > 0.08)
        or (tan_nat_over_iso is not None and abs(float(tan_nat_over_iso) - 1.0) > 0.12)
    )

    # 4. Continuous mechanism share decomposition (ALWAYS computed, never short-circuited!)
    gap_global = abs(r_global_010 - 1.0)
    gap_pertok = abs(r_pertok_010 - 1.0)
    gap_pertok_ctrl = abs(r_pertok_010_ctrl - 1.0)
    gap_tan = abs(float(r_tan) - 1.0) if r_tan is not None else gap_pertok_ctrl
    gap_sf = abs(float(r_sf_010) - 1.0) if r_sf_010 is not None else gap_pertok

    m_toknorm = max(0.0, gap_global - gap_pertok)
    m_crosstok = max(0.0, gap_pertok - gap_sf) if cross_token_large else 0.0
    m_radial = max(0.0, gap_pertok_ctrl - gap_tan) if rad_contrast_strong else 0.0
    m_subspace = gap_tan if has_subspace else 0.0
    m_total = m_toknorm + m_crosstok + m_radial + m_subspace
    if m_total > 1e-12:
        mechanism_shares = {
            "token_norm_share": float(m_toknorm / m_total),
            "cross_token_share": float(m_crosstok / m_total),
            "radial_or_ln_share": float(m_radial / m_total),
            "subspace_share": float(m_subspace / m_total),
        }
    else:
        mechanism_shares = {
            "token_norm_share": 0.0,
            "cross_token_share": 0.0,
            "radial_or_ln_share": 0.0,
            "subspace_share": 0.0,
        }

    radial_label = "RADIAL_OR_LN_NULLSPACE_DAMPING" if has_ln else "RADIAL_DAMPING_ALIGNMENT"

    # 5. Complete non-short-circuiting verdict assignment
    if (
        finite_dose_nonquad
        and abs(r_pertok_010 - 1.0) <= null_tol
        and (r_pertok_100 is not None and abs(r_pertok_100 - 1.0) > 0.08)
    ):
        verdict = "NON_QUADRATIC_FINITE_DOSE"
    elif cross_token_explains_gap and abs(r_pertok_010 - 1.0) > null_tol:
        verdict = "CROSS_TOKEN_DOMINATED"
    elif cross_token_large and abs(r_pertok_010 - 1.0) <= null_tol and abs(r_global_010 - 1.0) <= null_tol:
        verdict = "CROSS_TOKEN_DOMINATED"
    elif (
        abs(r_global_010 - 1.0) <= null_tol
        and abs(r_pertok_010 - 1.0) <= null_tol
        and abs(k_nat / max(k_iso_pt, 1e-30) - 1.0) <= 0.08
        and abs(k_rot / max(k_iso_pt, 1e-30) - 1.0) <= 0.08
    ):
        verdict = "ISOTROPIC_QUADRATIC_NULL"
    elif (
        abs(r_global_010 - 1.0) > 0.08
        and abs(r_pertok_010 - 1.0) <= null_tol
        and abs(k_nat / max(k_iso_pt, 1e-30) - 1.0) <= 0.08
    ):
        verdict = "TOKEN_NORM_CURVATURE_COVARIANCE"
    elif abs(r_pertok_010 - 1.0) > null_tol or has_radial or has_subspace:
        if has_radial and has_subspace:
            verdict = "MIXED_RADIAL_AND_SUBSPACE"
        elif has_radial:
            verdict = radial_label
        elif has_subspace:
            verdict = "ANISOTROPIC_SUBSPACE_CURVATURE"
        else:
            verdict = "UNRESOLVED"
    else:
        verdict = "UNRESOLVED"

    return {
        "valid": True,
        "primary_verdict": verdict,
        "quadratic_regime_status": quadratic_regime_status,
        "quadratic_curvature_certified": both_plateau_ok,
        "quadratic_regime_status_10pct": quadratic_regime_status_10pct,
        "quadratic_curvature_certified_10pct": both_plateau_ok_10pct,
        "mechanism_shares": mechanism_shares,
        "ordering_vs_iso_pertok": ord_pt,
        "ordering_vs_iso_shared": ord_sh,
        "all_6_orderings_reference": {
            " < ".join(k): v for k, v in ALL_SIX_ORDERINGS.items()
        },
        "diagnostics": {
            "R_global_010": r_global_010,
            "R_PerTok_010": r_pertok_010,
            "R_PerTok_010_ctrl_seed": r_pertok_010_ctrl,
            "R_PerTok_100": r_pertok_100,
            "R_PerTok_signflip_010": r_sf_010,
            "tan_control_used": tan_control_used,
            "R_tan_010": r_tan,
            "tan_nat_over_iso_010": tan_nat_over_iso,
            "nat_rad_span_frac": nat_rad_frac,
            "rot_rad_span_frac": rot_rad_frac,
            "radial_shift_010": float(radial_shift),
            "rad_min_over_tan_iso": float(kl_rad_min / max(kl_tan_iso, 1e-30)),
            "cross_token_frac_nat_010": ct_nat,
            "cross_token_frac_rot_010": ct_rot,
            "plateau_passed": both_plateau_ok,
            "plateau_passed_5pct": both_plateau_ok,
            "plateau_passed_10pct": both_plateau_ok_10pct,
            "nat_plateau_passed": nat_plateau_ok,
            "rot_plateau_passed": rot_plateau_ok,
            "nat_plateau_passed_10pct": nat_plateau_ok_10pct,
            "rot_plateau_passed_10pct": rot_plateau_ok_10pct,
            "finite_dose_nonquadratic_flag": finite_dose_nonquad,
            "cross_token_dominated_flag": cross_token_explains_gap or cross_token_large,
            "has_radial_mechanism": has_radial,
            "has_subspace_mechanism": has_subspace,
        },
    }


# ---------------------------------------------------------------------------
# 7. Stage B0 — 8-Regime Synthetic Calibration Suite (Explicit Equations, <30s CPU)
# ---------------------------------------------------------------------------

def _orthonormal_zero_sum_readout(vocab: int, d_model: int, seed: int) -> torch.Tensor:
    """Return `Q_V in R^{V x d_model}` with `Q_V^T Q_V = I` and `1_V^T Q_V = 0` (`V >= d + 1`).

    For uniform base logits `z_0 = 0`, linear readout `dz = sqrt(V) * Q_V @ F^{1/2} @ delta`
    yields EXACT second-order KL Fisher matrix `nabla^2 KL(p_0 || p_delta)|_0 = F`!
    """
    if vocab < d_model + 1:
        raise ValueError(f"Need vocab >= d_model + 1 for exact zero-sum readout, got V={vocab}, d={d_model}")
    rng = np.random.default_rng(int(seed))
    g = rng.standard_normal((vocab, d_model), dtype=np.float64)
    g = g - g.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(g, mode="reduced")
    # Re-project to eliminate floating residual mean
    q = q - q.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(q, mode="reduced")
    assert float(np.max(np.abs(q.sum(axis=0)))) < 1e-12
    assert float(np.max(np.abs(q.T @ q - np.eye(d_model)))) < 1e-12
    return torch.as_tensor(q, dtype=torch.float32)


def _eval_synthetic_regime_common(
    *,
    regime_name: str,
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    a_eval: torch.Tensor,
    w_down: torch.Tensor,
    x_resid: torch.Tensor,
    q: float = 0.85,
    k_rot: int = 3,
    seed: int = 42,
    post_norm: Optional[nn.Module] = None,
    use_jvp: bool = True,
) -> Dict[str, Any]:
    """Run the EXACT Stage B1 analysis pipeline on a synthetic differentiable sequence model."""
    bsz, seq_len, d_mlp = a_eval.shape
    d_model = int(w_down.shape[0])
    dev = a_eval.device

    y_base = F.linear(a_eval, w_down)
    y_post_base = apply_post_rmsnorm_fp32(y_base, post_norm)
    is_id_norm, gamma64, eps_n = extract_post_rmsnorm_params(post_norm, d_model, dev)

    with torch.no_grad():
        base_logits = logits_fn(torch.zeros_like(y_post_base))

    def _eval_post_kl(delta_post: torch.Tensor) -> float:
        with torch.no_grad():
            z_pert = logits_fn(delta_post)
            kl_tok = kl_div_from_logits_fp64(base_logits, z_pert)
            return float(kl_tok.mean().item())

    # Exact forward-mode AD (fwAD) JVP Fisher quadratic form: 0.5 * mean_{b,t} Var_{p0}(J * delta)
    def _jvp_fisher(delta_post: torch.Tensor) -> Tuple[float, str]:
        zero = torch.zeros_like(delta_post)
        try:
            with torch.autograd.forward_ad.dual_level():
                dual_in = torch.autograd.forward_ad.make_dual(zero, delta_post)
                dual_out = logits_fn(dual_in)
                dz = torch.autograd.forward_ad.unpack_dual(dual_out).tangent
            assert dz is not None
            p0 = F.softmax(base_logits.to(torch.float64), dim=-1)
            dz64 = dz.to(torch.float64)
            mean_dz = torch.sum(p0 * dz64, dim=-1, keepdim=True)
            var_dz = torch.sum(p0 * ((dz64 - mean_dz) ** 2), dim=-1)
            return float(0.5 * var_dz.mean().item()), "fwAD"
        except Exception:
            eps_fd = 1e-4
            with torch.no_grad():
                dz = (logits_fn(delta_post * eps_fd) - logits_fn(delta_post * (-eps_fd))) / (2.0 * eps_fd)
            p0 = F.softmax(base_logits.to(torch.float64), dim=-1)
            dz64 = dz.to(torch.float64)
            mean_dz = torch.sum(p0 * dz64, dim=-1, keepdim=True)
            var_dz = torch.sum(p0 * ((dz64 - mean_dz) ** 2), dim=-1)
            return float(0.5 * var_dz.mean().item()), "centered_fd_jvp"

    # Native bulk & tail perturbations
    m_nat, _, _, _ = build_exact_rank_mask(a_eval.abs(), q=q, tie_seed=derive_seed("b0_nat", regime_name, seed))
    da_nat = torch.where(m_nat, -a_eval, torch.zeros_like(a_eval))
    da_tail = torch.where(~m_nat, -a_eval, torch.zeros_like(a_eval))
    dy_nat = F.linear(da_nat, w_down)
    dy_tail = F.linear(da_tail, w_down)
    delta_post_nat = apply_post_rmsnorm_fp32(y_base + dy_nat, post_norm) - y_post_base
    delta_post_tail = apply_post_rmsnorm_fp32(y_base + dy_tail, post_norm) - y_post_base

    e_post_nat_tok = torch.sum(delta_post_nat.to(torch.float64) ** 2, dim=-1).cpu().numpy()
    e_post_nat = float(np.sum(e_post_nat_tok))
    kl_nat_100 = _eval_post_kl(delta_post_nat)
    check_native_write_nonzero(e_post_nat, kl_nat_100, label=f"{regime_name}:nat")

    # Rotated Global & PerTok matched (K seeds)
    rot_glob_deltas: List[torch.Tensor] = []
    rot_pt_deltas: List[torch.Tensor] = []
    rot_glob_valid = True
    rot_pt_valid = True
    for k_i in range(int(k_rot)):
        r_mat, _ = generate_haar_orthogonal_fp64_to_fp32(
            d_mlp, seed=derive_seed("b0_haar", regime_name, k_i, seed), device=dev
        )
        z_eval = torch.matmul(a_eval, r_mat.t())
        m_rot, _, _, _ = build_exact_rank_mask(z_eval.abs(), q=q, tie_seed=derive_seed("b0_rot", regime_name, k_i, seed))
        dz_rot = torch.where(m_rot, -z_eval, torch.zeros_like(z_eval))
        da_rot = torch.matmul(dz_rot, r_mat)
        dy_rot = F.linear(da_rot, w_down)
        sc_rot = compute_6scalars_from_y_dy(y_base, dy_rot, gamma64, is_id_norm)

        sol_g = solve_global_postnorm_scale(sc_rot, e_post_nat, d_model, eps_n, is_id_norm)
        rot_glob_valid = rot_glob_valid and bool(sol_g["valid_match"])
        dp_g = apply_post_rmsnorm_fp32(y_base + dy_rot * float(sol_g["scale"]), post_norm) - y_post_base
        rot_glob_deltas.append(dp_g)

        pt_sc, pt_meta = solve_pertok_postnorm_scales(sc_rot, e_post_nat_tok, d_model, eps_n, is_id_norm)
        rot_pt_valid = rot_pt_valid and bool(pt_meta["valid_match"])
        pt_t = torch.as_tensor(pt_sc, dtype=torch.float32, device=dev).unsqueeze(-1)
        dp_pt = apply_post_rmsnorm_fp32(y_base + dy_rot * pt_t, post_norm) - y_post_base
        rot_pt_deltas.append(dp_pt)

    # Quadratic plateau across native + ALL K rotations (Global AND PerTok) — reusing 0.10 & 1.00 for RoM!
    plateau_nat = run_quadratic_plateau_gate(
        _eval_post_kl,
        delta_post_nat,
        jvp_fisher_fn=_jvp_fisher if use_jvp else None,
        label=f"{regime_name}_nat",
    )
    rot_g_gates: List[Dict[str, Any]] = []
    rot_pt_gates: List[Dict[str, Any]] = []
    for k_i in range(int(k_rot)):
        rot_g_gates.append(
            run_quadratic_plateau_gate(
                _eval_post_kl,
                rot_glob_deltas[k_i],
                jvp_fisher_fn=_jvp_fisher if (use_jvp and k_i == 0) else None,
                label=f"{regime_name}_rot{k_i}_global",
            )
        )
        rot_pt_gates.append(
            run_quadratic_plateau_gate(
                _eval_post_kl,
                rot_pt_deltas[k_i],
                jvp_fisher_fn=_jvp_fisher if (use_jvp and k_i == 0) else None,
                label=f"{regime_name}_rot{k_i}_pertok",
            )
        )
    plateau_rot = summarize_rotated_plateau_gates(
        rot_g_gates, rot_pt_gates, label=f"{regime_name}_rot_all"
    )

    # Evaluate RoM per-layer factorization at alpha=0.10 and alpha=1.00 from exact plateau gate evaluations
    kl_nat_010 = float(plateau_nat["per_alpha"]["0.10"]["kl"])
    kl_rg_010 = float(np.mean([g["per_alpha"]["0.10"]["kl"] for g in rot_g_gates]))
    kl_rp_010 = float(np.mean([g["per_alpha"]["0.10"]["kl"] for g in rot_pt_gates]))
    rom_010 = compute_per_layer_rom_factorization(
        kl_nat_010, kl_rg_010, kl_rp_010,
        valid_global=rot_glob_valid, valid_pertok=rot_pt_valid, layer_label=f"{regime_name}_a0.10"
    )
    kl_rg_100 = float(np.mean([g["per_alpha"]["1.00"]["kl"] for g in rot_g_gates]))
    kl_rp_100 = float(np.mean([g["per_alpha"]["1.00"]["kl"] for g in rot_pt_gates]))
    rom_100 = compute_per_layer_rom_factorization(
        kl_nat_100, kl_rg_100, kl_rp_100,
        valid_global=rot_glob_valid, valid_pertok=rot_pt_valid, layer_label=f"{regime_name}_a1.00"
    )
    ct_nat = run_cross_token_coherence_battery(
        _eval_post_kl, delta_post_nat, seed=seed, n_signflip_seeds=7, n_single_tokens=16, label=f"{regime_name}_nat"
    )
    ct_rot = run_cross_token_coherence_battery(
        _eval_post_kl, rot_pt_deltas[0], seed=seed, n_signflip_seeds=7, n_single_tokens=16, label=f"{regime_name}_rot"
    )
    controls = eval_seven_controls(
        _eval_post_kl,
        delta_post_nat=delta_post_nat,
        delta_post_rot_pertok=rot_pt_deltas[0],
        x_resid=x_resid,
        y_mlp_post=y_post_base,
        w_down_eff=w_down,
        delta_post_tail=delta_post_tail,
        has_ln_mean_nullspace=False,
        alphas=(0.10, 1.00),
        k_seeds=k_rot,
        seed=seed,
        label=regime_name,
    )
    verdict = classify_curvature_mechanism(
        plateau_nat=plateau_nat,
        plateau_rot=plateau_rot,
        cross_token_nat=ct_nat,
        cross_token_rot=ct_rot,
        controls=controls,
        rom_factorization_010=rom_010,
        rom_factorization_100=rom_100,
    )
    return {
        "regime": regime_name,
        "rom_010": rom_010,
        "rom_100": rom_100,
        "plateau_nat": plateau_nat,
        "plateau_rot": plateau_rot,
        "cross_token_nat": ct_nat,
        "cross_token_rot": ct_rot,
        "controls": controls,
        "verdict": verdict,
    }


def run_stage_b0_synthetic_calibration(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Run all 8 synthetic regimes (R1, R2, R3a, R3b, R4, R5, R6, R7) on CPU in <30s.

    Every regime uses explicit generating equations through a differentiable sequence
    model with exact fp64 KL and strict numeric assertions.
    """
    t0 = time.time()
    enforce_pure_fp32_no_tf32()
    dev = torch.device("cpu")
    bsz, seq_len, d_model, d_mlp, vocab = 6, 16, 16, 48, 32
    q_v = _orthonormal_zero_sum_readout(vocab, d_model, seed=derive_seed("b0_qv", seed)).to(dev)
    sqrt_v = math.sqrt(float(vocab))

    results: Dict[str, Any] = {}
    all_passed = True

    def _gen_base_x(tag: str) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(derive_seed("b0_x", tag, seed))
        return torch.randn((bsz, seq_len, d_model), generator=g, dtype=torch.float32)

    # --- R1: Isotropic Quadratic Null (F = c I) ---
    g1 = torch.Generator(device="cpu")
    g1.manual_seed(derive_seed("b0_R1", seed))
    a1 = torch.randn((bsz, seq_len, d_mlp), generator=g1, dtype=torch.float32)
    a1[:, :, :4] *= 5.0  # heavy-tailed native neurons
    w1 = torch.randn((d_model, d_mlp), generator=g1, dtype=torch.float32) / math.sqrt(float(d_mlp))
    c1 = 0.25
    m1 = sqrt_v * math.sqrt(c1) * q_v  # [V, d] -> exact F = c1 * I
    res_r1 = _eval_synthetic_regime_common(
        regime_name="R1_isotropic_quadratic_null",
        logits_fn=lambda dp: F.linear(dp, m1),
        a_eval=a1,
        w_down=w1,
        x_resid=_gen_base_x("R1"),
        seed=seed,
    )
    r1_nat_iso = float(res_r1["controls"]["per_alpha"]["0.10"]["ctrl_iso_pertok"]["nat_over_iso"])
    r1_ok = (
        abs(res_r1["rom_010"]["R_PerTok"] - 1.0) <= 0.05
        and abs(res_r1["rom_010"]["R_global"] - 1.0) <= 0.05
        and abs(r1_nat_iso - 1.0) <= 0.05
        and res_r1["plateau_nat"]["plateau_rel_err"] <= 0.02
        and res_r1["verdict"]["primary_verdict"] == "ISOTROPIC_QUADRATIC_NULL"
    )
    res_r1["generating_equation"] = "F_t = 0.25 * I_d; dz_t = sqrt(V * 0.25) * Q_V @ delta_t"
    res_r1["pass"] = bool(r1_ok)
    results["R1"] = res_r1
    all_passed = all_passed and r1_ok

    # --- R2: Token-Norm x Curvature Covariance (F_t = c_t I_d) ---
    g2 = torch.Generator(device="cpu")
    g2.manual_seed(derive_seed("b0_R2", seed))
    # Half of tokens have huge tail-only spikes (so rot bulk absorbs huge energy on those tokens
    # while native bulk stays small!), half have large native bulk energy!
    a2 = torch.randn((bsz, seq_len, d_mlp), generator=g2, dtype=torch.float32) * 0.3
    burst_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    burst_mask[:, : seq_len // 2] = True
    # On burst tokens: huge tail (neuron 0..2), tiny bulk; on non-burst tokens: moderate bulk
    a2[burst_mask, :3] *= 18.0
    a2[burst_mask, 3:] *= 0.2
    a2[~burst_mask, :3] *= 1.5
    a2[~burst_mask, 3:] *= 2.5
    w2 = torch.randn((d_model, d_mlp), generator=g2, dtype=torch.float32) / math.sqrt(float(d_mlp))
    # Heteroscedastic isotropic curvature: high c_t on non-burst tokens (high native bulk), low c_t on burst tokens
    c_tok = torch.where(burst_mask, torch.full((bsz, seq_len), 0.10), torch.full((bsz, seq_len), 2.50))
    sqrt_c_tok = torch.sqrt(c_tok).unsqueeze(-1)  # [B, T, 1]
    res_r2 = _eval_synthetic_regime_common(
        regime_name="R2_token_norm_curvature_covariance",
        logits_fn=lambda dp: F.linear(dp * sqrt_c_tok, sqrt_v * q_v),
        a_eval=a2,
        w_down=w2,
        x_resid=_gen_base_x("R2"),
        seed=seed,
    )
    r2_ok = (
        abs(res_r2["rom_010"]["R_global"] - 1.0) > 0.15
        and abs(res_r2["rom_010"]["R_PerTok"] - 1.0) <= 0.05
        and res_r2["verdict"]["primary_verdict"] == "TOKEN_NORM_CURVATURE_COVARIANCE"
    )
    res_r2["generating_equation"] = "F_t = c_t * I_d (c_t=0.10 on tail-spike tokens, c_t=2.50 on bulk-heavy tokens)"
    res_r2["pass"] = bool(r2_ok)
    results["R2"] = res_r2
    all_passed = all_passed and r2_ok

    # --- R3a: Radial Damping / Alignment (F_t = lam_rad y_hat y_hat^T + lam_tan (I - y_hat y_hat^T)) ---
    g3a = torch.Generator(device="cpu")
    g3a.manual_seed(derive_seed("b0_R3a", seed))
    # Neuron 0 writes strictly along e_0 (radial axis); neurons 1..d_mlp-1 write strictly orthogonal to e_0
    a3a = torch.randn((bsz, seq_len, d_mlp), generator=g3a, dtype=torch.float32) * 0.4
    a3a[:, :, 0] = 20.0 + torch.randn((bsz, seq_len), generator=g3a, dtype=torch.float32) * 2.0
    w3a = torch.zeros((d_model, d_mlp), dtype=torch.float32)
    w3a[0, 0] = 1.0
    w3a[1:, 1:] = torch.randn((d_model - 1, d_mlp - 1), generator=g3a, dtype=torch.float32) / math.sqrt(float(d_mlp - 1))
    y3a_base = F.linear(a3a, w3a)
    y3a_hat = y3a_base / torch.linalg.norm(y3a_base, dim=-1, keepdim=True).clamp_min(1e-12)
    lam_rad_3a, lam_tan_3a = 0.02, 1.0
    s_rad_3a, s_tan_3a = math.sqrt(lam_rad_3a), math.sqrt(lam_tan_3a)

    def _logits_r3a(dp: torch.Tensor) -> torch.Tensor:
        proj = torch.sum(dp * y3a_hat, dim=-1, keepdim=True) * y3a_hat
        orth = dp - proj
        scaled = s_rad_3a * proj + s_tan_3a * orth
        return F.linear(scaled, sqrt_v * q_v)

    res_r3a = _eval_synthetic_regime_common(
        regime_name="R3a_radial_damping_alignment",
        logits_fn=_logits_r3a,
        a_eval=a3a,
        w_down=w3a,
        x_resid=_gen_base_x("R3a"),
        seed=seed,
    )
    c3a = res_r3a["controls"]["per_alpha"]["0.10"]
    r3a_ok = (
        res_r3a["rom_010"]["R_PerTok"] < 0.75
        and c3a["kl_rot_pertok"] < c3a["ctrl_iso_pertok"]["kl_mean"] < c3a["kl_nat"] * 1.02
        and abs(c3a["ctrl_tan"]["R_tan_rot_over_nat"] - 1.0) <= 0.05
        and res_r3a["verdict"]["primary_verdict"] == "RADIAL_DAMPING_ALIGNMENT"
    )
    res_r3a["generating_equation"] = "F_t = 0.02 * y_hat y_hat^T + 1.00 * (I - y_hat y_hat^T); bulk orth to y_hat"
    res_r3a["pass"] = bool(r3a_ok)
    results["R3a"] = res_r3a
    all_passed = all_passed and r3a_ok

    # --- R3b: Anisotropic Bulk-Subspace Curvature (non-radial) ---
    g3b = torch.Generator(device="cpu")
    g3b.manual_seed(derive_seed("b0_R3b", seed))
    # Tail neurons 0..7 write isotropically across ALL d_model=16 dims (so y_hat is isotropic
    # and NOT selectively damped: kappa_rad ~= kappa_iso!), while native bulk neurons 8..d_mlp-1
    # write strictly into high-curvature subspace dims 4..7 (lam=3.6 vs 0.5 elsewhere).
    a3b = torch.randn((bsz, seq_len, d_mlp), generator=g3b, dtype=torch.float32) * 0.4
    # Exactly 6 tail neurons (< 15% of d_mlp=48) strictly separated in magnitude from bulk so
    # 100% of native bulk lies in neurons 6..47 (high-curvature dims 4..7)!
    t_raw_3b = torch.randn((bsz, seq_len, 6), generator=g3b, dtype=torch.float32)
    a3b[:, :, :6] = torch.where(t_raw_3b >= 0, 1.0, -1.0) * (4.0 + t_raw_3b.abs())
    w3b = torch.zeros((d_model, d_mlp), dtype=torch.float32)
    w3b[:, :6] = torch.randn((d_model, 6), generator=g3b, dtype=torch.float32) * (2.0 / math.sqrt(6.0))
    w3b[4:8, 6:] = torch.randn((4, d_mlp - 6), generator=g3b, dtype=torch.float32) / math.sqrt(float(d_mlp - 6))
    lam_3b = torch.full((d_model,), 0.3, dtype=torch.float32)
    lam_3b[4:8] = 5.0
    sqrt_lam_3b = torch.sqrt(lam_3b)
    res_r3b = _eval_synthetic_regime_common(
        regime_name="R3b_anisotropic_bulk_subspace",
        logits_fn=lambda dp: F.linear(dp * sqrt_lam_3b, sqrt_v * q_v),
        a_eval=a3b,
        w_down=w3b,
        x_resid=_gen_base_x("R3b"),
        seed=seed,
    )
    c3b = res_r3b["controls"]["per_alpha"]["0.10"]
    r3b_ok = (
        res_r3b["rom_010"]["R_PerTok"] < 0.75
        and c3b["ctrl_tan"]["R_tan_rot_over_nat"] < 0.75
        and c3b["ctrl_iso_pertok"]["nat_over_iso"] > 1.3
        and (not res_r3b["verdict"]["diagnostics"]["has_radial_mechanism"])
        and res_r3b["verdict"]["diagnostics"]["has_subspace_mechanism"]
        and res_r3b["verdict"]["primary_verdict"] == "ANISOTROPIC_SUBSPACE_CURVATURE"
    )
    res_r3b["generating_equation"] = "F = 5.0 * P_bulk(dims 4..7) + 0.3 * (I - P_bulk); tail isotropic, native bulk in P_bulk"
    res_r3b["pass"] = bool(r3b_ok)
    results["R3b"] = res_r3b
    all_passed = all_passed and r3b_ok

    # --- R4: Finite-Dose / Odd Cubic Non-Quadraticity ---
    g4 = torch.Generator(device="cpu")
    g4.manual_seed(derive_seed("b0_R4", seed))
    a4 = torch.randn((bsz, seq_len, d_mlp), generator=g4, dtype=torch.float32) * 0.5
    a4[:, :, :4] *= 6.0
    w4 = torch.randn((d_model, d_mlp), generator=g4, dtype=torch.float32) / math.sqrt(float(d_mlp))
    # Give native bulk a controlled positive bias along e_0 so cubic term (dp . e_0)^3 is negligible
    # at alpha in {0.05, 0.10} (<= 3% plateau error, sym005 within +-5%) but huge & odd at alpha = 1.00!
    a4[:, :, 4:] = a4[:, :, 4:].abs() * 0.6 + 0.25
    w4[0, 4:] = 0.25
    e0_vec = torch.zeros((d_model,), dtype=torch.float32)
    e0_vec[0] = 1.0
    c4_lin = 0.10
    beta_nl = 0.036

    def _logits_r4(dp: torch.Tensor) -> torch.Tensor:
        proj0 = torch.sum(dp * e0_vec, dim=-1, keepdim=True)
        # dz = sqrt(V * c4_lin) * Q_V @ (dp + beta_nl * (dp.e0)^2 * e0)
        # -> KL(a*dp) = 0.5*c4*a^2*||dp||^2 + c4*beta_nl*a^3*(dp.e0)^3 + O(a^4)
        dp_nl = dp + beta_nl * (proj0 * proj0) * e0_vec
        return F.linear(dp_nl * math.sqrt(c4_lin), sqrt_v * q_v)

    res_r4 = _eval_synthetic_regime_common(
        regime_name="R4_finite_dose_odd_cubic",
        logits_fn=_logits_r4,
        a_eval=a4,
        w_down=w4,
        x_resid=_gen_base_x("R4"),
        seed=seed,
    )
    sf100_r4 = res_r4["controls"]["per_alpha"]["1.00"]["sign_flip"]["nat_pos_over_neg"]
    r4_ok = (
        res_r4["plateau_nat"]["plateau_passed"]
        and res_r4["plateau_nat"]["sign_sym_005_passed"]
        and abs(res_r4["rom_010"]["R_PerTok"] - 1.0) <= 0.05
        and (sf100_r4 is not None and abs(sf100_r4 - 1.0) > 0.15)
        and abs(res_r4["rom_100"]["R_PerTok"] - 1.0) > 0.08
        and res_r4["verdict"]["primary_verdict"] == "NON_QUADRATIC_FINITE_DOSE"
    )
    res_r4["generating_equation"] = "dz = sqrt(V*0.10)*Q_V @ (dp + 0.036*(dp.e0)^2 * e0): isotropic quadratic at a->0, odd cubic at a=1"
    res_r4["pass"] = bool(r4_ok)
    results["R4"] = res_r4
    all_passed = all_passed and r4_ok

    # --- R5: Mixed R3a (Radial Damping) + R3b (Anisotropic Bulk Subspace) ---
    g5 = torch.Generator(device="cpu")
    g5.manual_seed(derive_seed("b0_R5", seed))
    a5 = torch.randn((bsz, seq_len, d_mlp), generator=g5, dtype=torch.float32) * 0.4
    a5[:, :, 0] = 20.0 + torch.randn((bsz, seq_len), generator=g5, dtype=torch.float32) * 2.0
    a5[:, :, 1:5] *= 7.0
    w5 = torch.zeros((d_model, d_mlp), dtype=torch.float32)
    w5[0, 0] = 1.0  # radial tail neuron 0 along e_0 (damped to 0.02!)
    # Secondary tail neurons 1..4 write into dims 5..15 (medium curvature 0.8, orthogonal to y_hat & bulk)
    w5[5:, 1:5] = torch.randn((d_model - 5, 4), generator=g5, dtype=torch.float32) / math.sqrt(4.0)
    # Native bulk neurons 5..d_mlp-1 write into dims 1..4 (high curvature 3.2!)
    w5[1:5, 5:] = torch.randn((4, d_mlp - 5), generator=g5, dtype=torch.float32) / math.sqrt(float(d_mlp - 5))
    y5_base = F.linear(a5, w5)
    y5_hat = y5_base / torch.linalg.norm(y5_base, dim=-1, keepdim=True).clamp_min(1e-12)
    lam_tan_5 = torch.full((d_model,), 0.8, dtype=torch.float32)
    lam_tan_5[1:5] = 3.2
    sqrt_lam_tan_5 = torch.sqrt(lam_tan_5)

    def _logits_r5(dp: torch.Tensor) -> torch.Tensor:
        proj = torch.sum(dp * y5_hat, dim=-1, keepdim=True) * y5_hat
        orth = dp - proj
        scaled = math.sqrt(0.02) * proj + orth * sqrt_lam_tan_5
        return F.linear(scaled, sqrt_v * q_v)

    res_r5 = _eval_synthetic_regime_common(
        regime_name="R5_mixed_radial_and_subspace",
        logits_fn=_logits_r5,
        a_eval=a5,
        w_down=w5,
        x_resid=_gen_base_x("R5"),
        seed=seed,
    )
    c5 = res_r5["controls"]["per_alpha"]["0.10"]
    r5_ok = (
        res_r5["verdict"]["diagnostics"]["has_radial_mechanism"]
        and res_r5["verdict"]["diagnostics"]["has_subspace_mechanism"]
        and c5["ctrl_tan"]["R_tan_rot_over_nat"] < 0.75
        and res_r5["rom_010"]["R_PerTok"] < c5["ctrl_tan"]["R_tan_rot_over_nat"] - 0.08
        and res_r5["verdict"]["primary_verdict"] == "MIXED_RADIAL_AND_SUBSPACE"
    )
    res_r5["generating_equation"] = "F_t = 0.02 * y_hat y_hat^T + P_tan (3.2 P_bulk + 0.8 P_other) P_tan"
    res_r5["pass"] = bool(r5_ok)
    results["R5"] = res_r5
    all_passed = all_passed and r5_ok

    # --- R6: Cross-Token Hessian Coupling (F_{ts} != 0 for t != s) ---
    g6 = torch.Generator(device="cpu")
    g6.manual_seed(derive_seed("b0_R6", seed))
    # Native bulk has strong shared direction across tokens in each sequence (positive cross-token coherence),
    # while rotated mixes across tokens less coherently!
    a6 = torch.randn((bsz, seq_len, d_mlp), generator=g6, dtype=torch.float32) * 0.2
    # Tail neurons 0..3 have random signs across tokens; bulk neurons 4..d_mlp-1 have shared positive bias
    a6[:, :, :4] = torch.randn((bsz, seq_len, 4), generator=g6, dtype=torch.float32) * 8.0
    a6[:, :, 4:] = 0.5 + torch.randn((bsz, seq_len, d_mlp - 4), generator=g6, dtype=torch.float32) * 0.15
    w6 = torch.randn((d_model, d_mlp), generator=g6, dtype=torch.float32) / math.sqrt(float(d_mlp))
    w6[0, 4:] = 0.35  # coherent native bulk write direction across tokens

    # Exact causal cross-token mixing matrix C[t, s] for s <= t:
    # mix(dp)_t = dp_t + 0.45 * sum_{s < t} exp(-0.25*(t-s)) * dp_s
    idx = torch.arange(seq_len, dtype=torch.float32)
    diff_ts = idx.unsqueeze(1) - idx.unsqueeze(0)  # [T, T]
    causal_w = torch.where(diff_ts > 0, torch.exp(-0.25 * diff_ts), torch.zeros_like(diff_ts))
    mix_mat = torch.eye(seq_len, dtype=torch.float32) + 0.45 * causal_w  # [T, T]
    c6_scale = 0.02

    def _logits_r6(dp: torch.Tensor) -> torch.Tensor:
        # dp: [B, T, d] -> mixed[b, t, d] = sum_s mix_mat[t, s] * dp[b, s, d]
        mixed = torch.einsum("ts,bsd->btd", mix_mat, dp)
        return F.linear(mixed * math.sqrt(c6_scale), sqrt_v * q_v)

    res_r6 = _eval_synthetic_regime_common(
        regime_name="R6_cross_token_hessian_coupling",
        logits_fn=_logits_r6,
        a_eval=a6,
        w_down=w6,
        x_resid=_gen_base_x("R6"),
        seed=seed,
    )
    # Verify exact analytical cross-token term vs BOTH random sign flips AND single-token perturbations (< 5% rel err!)
    m_nat6, _, _, _ = build_exact_rank_mask(a6.abs(), q=0.85, tie_seed=derive_seed("b0_nat", "R6_cross_token_hessian_coupling", seed))
    dp_nat6 = F.linear(torch.where(m_nat6, -a6, torch.zeros_like(a6)), w6)
    a_r6 = 0.10
    mixed_64 = torch.einsum("ts,bsd->btd", mix_mat.to(torch.float64), dp_nat6.to(torch.float64))
    exact_joint_q = float(0.5 * c6_scale * (a_r6 ** 2) * torch.sum(mixed_64 ** 2, dim=-1).mean().item())
    col_sq = torch.sum(mix_mat.to(torch.float64) ** 2, dim=0)  # [T] = sum_t mix_mat[t, s]^2
    exact_diag_q = float(
        0.5 * c6_scale * (a_r6 ** 2) * (torch.sum(dp_nat6.to(torch.float64) ** 2, dim=-1) * col_sq.unsqueeze(0)).mean().item()
    )
    exact_cross_frac = float(1.0 - exact_diag_q / exact_joint_q)
    with torch.no_grad():
        base_l6 = _logits_r6(torch.zeros_like(dp_nat6))
    def _ev6(d_in: torch.Tensor) -> float:
        with torch.no_grad():
            return float(kl_div_from_logits_fp64(base_l6, _logits_r6(d_in)).mean().item())
    ct_r6_hi = run_cross_token_coherence_battery(
        _ev6, dp_nat6, seed=seed, n_signflip_seeds=64, n_single_tokens=seq_len, label="R6_exact_verify"
    )
    sf_cross_est = float(ct_r6_hi["sign_flip"]["0.10"]["cross_token_frac"])
    dp_s0 = dp_nat6[:1].to(torch.float64)
    mix_s0 = torch.einsum("ts,bsd->btd", mix_mat.to(torch.float64), dp_s0)
    ex_j_s0 = float(0.5 * c6_scale * (a_r6 ** 2) * torch.sum(mix_s0 ** 2, dim=-1).mean().item())
    ex_d_s0 = float(0.5 * c6_scale * (a_r6 ** 2) * (torch.sum(dp_s0 ** 2, dim=-1) * col_sq.unsqueeze(0)).mean().item())
    exact_cross_frac_s0 = float(1.0 - ex_d_s0 / ex_j_s0)
    st_cross_est = float(ct_r6_hi["single_token_subset"]["cross_token_frac"])

    sf_rel_err = abs(sf_cross_est - exact_cross_frac) / max(abs(exact_cross_frac), 1e-12)
    st_rel_err = abs(st_cross_est - exact_cross_frac_s0) / max(abs(exact_cross_frac_s0), 1e-12)
    r6_ok = (
        exact_cross_frac > 0.30
        and sf_rel_err < 0.05
        and st_rel_err < 0.05
        and res_r6["verdict"]["primary_verdict"] == "CROSS_TOKEN_DOMINATED"
    )
    res_r6["exact_cross_token_verification"] = {
        "exact_cross_frac_all": exact_cross_frac,
        "signflip_cross_frac_64seeds": sf_cross_est,
        "signflip_rel_err": float(sf_rel_err),
        "exact_cross_frac_seq0": exact_cross_frac_s0,
        "single_token_cross_frac_seq0": st_cross_est,
        "single_token_rel_err": float(st_rel_err),
    }
    res_r6["generating_equation"] = "dz_t = sqrt(V*0.02)*Q_V @ (dp_t + 0.45 * sum_{s<t} exp(-0.25(t-s)) dp_s)"
    res_r6["pass"] = bool(r6_ok)
    results["R6"] = res_r6
    all_passed = all_passed and r6_ok

    # --- R7: Zero-Denominator Guard Test (Synthetic MoE top-4/60 = 93.33% structural zeros) ---
    g7 = torch.Generator(device="cpu")
    g7.manual_seed(derive_seed("b0_R7", seed))
    e_r7, k_r7, d_exp_r7, d_mod_r7 = 60, 4, 16, 16
    n_tok_r7 = 32
    a_full_r7 = torch.zeros((n_tok_r7, e_r7, d_exp_r7), dtype=torch.float32)
    a_act_r7 = torch.randn((n_tok_r7, k_r7, d_exp_r7), generator=g7, dtype=torch.float32)
    tk_idx_r7 = torch.stack([torch.randperm(e_r7, generator=g7)[:k_r7] for _ in range(n_tok_r7)], dim=0)
    for t_i in range(n_tok_r7):
        a_full_r7[t_i, tk_idx_r7[t_i], :] = a_act_r7[t_i]
    w_down_r7 = torch.randn((e_r7, d_mod_r7, d_exp_r7), generator=g7, dtype=torch.float32) / math.sqrt(float(d_exp_r7))

    # Global q=0.922 on (32, 60, 16): 93.33% are exact zeros -> bottom 92.2% selects ONLY zeros!
    m_glob_r7, _, _, _ = build_exact_rank_mask(a_full_r7.abs(), q=0.922, tie_seed=derive_seed("b0_r7_g", seed))
    da_glob_r7 = torch.where(m_glob_r7, -a_full_r7, torch.zeros_like(a_full_r7))
    dy_glob_r7 = torch.einsum("ned,emd->nm", da_glob_r7, w_down_r7)
    e_write_glob_r7 = float(torch.sum(dy_glob_r7.to(torch.float64) ** 2).item())

    guard_triggered = False
    try:
        check_native_write_nonzero(e_write_glob_r7, label="R7_global_q0922")
    except ZeroNativeWriteError:
        guard_triggered = True

    # Active-support q_active=0.922 on active coords (32, 4, 16)
    m_act_r7, _, _, _ = build_exact_rank_mask(a_act_r7.abs(), q=0.922, tie_seed=derive_seed("b0_r7_a", seed))
    da_act_r7 = torch.where(m_act_r7, -a_act_r7, torch.zeros_like(a_act_r7))
    dy_act_r7 = torch.zeros((n_tok_r7, d_mod_r7), dtype=torch.float32)
    for t_i in range(n_tok_r7):
        for kp in range(k_r7):
            e_id = int(tk_idx_r7[t_i, kp].item())
            dy_act_r7[t_i] += F.linear(da_act_r7[t_i, kp], w_down_r7[e_id])
    e_write_act_r7 = float(torch.sum(dy_act_r7.to(torch.float64) ** 2).item())
    z0_r7 = torch.zeros((n_tok_r7, vocab), dtype=torch.float32)
    z_act_r7 = F.linear(dy_act_r7 * math.sqrt(0.25), sqrt_v * q_v)
    kl_act_r7 = float(kl_div_from_logits_fp64(z0_r7, z_act_r7).mean().item())
    act_guard = check_native_write_nonzero(e_write_act_r7, kl_act_r7, label="R7_active_q0922")

    r7_ok = (
        e_write_glob_r7 == 0.0
        and guard_triggered
        and act_guard["valid"]
        and e_write_act_r7 > 1e-4
        and kl_act_r7 > 1e-6
    )
    results["R7"] = {
        "regime": "R7_zero_denominator_guard_moe_top4_60",
        "generating_equation": "Synthetic MoE top-4/60 (93.33% structural zeros): global q=0.922 vs active q_active=0.922",
        "structural_zero_frac": float(1.0 - k_r7 / e_r7),
        "global_q0922_E_write": e_write_glob_r7,
        "global_q0922_raised_ZeroNativeWriteError": bool(guard_triggered),
        "active_q0922_E_write": e_write_act_r7,
        "active_q0922_KL_nat": kl_act_r7,
        "active_q0922_valid": bool(act_guard["valid"]),
        "pass": bool(r7_ok),
    }
    all_passed = all_passed and r7_ok

    elapsed = time.time() - t0
    return {
        "stage": "b0_synth",
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "elapsed_sec": float(elapsed),
        "all_passed": bool(all_passed),
        "regimes": results,
    }


# ---------------------------------------------------------------------------
# 8. WikiText-103 Disjoint Corpus Loader & Suffix Execution Context
# ---------------------------------------------------------------------------

_TOP_HEADING_RE = re.compile(r"^=\s[^=].*\s=$")


def _tensor_sha256(tensor: torch.Tensor) -> str:
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.int64))
    h = hashlib.sha256()
    h.update(f"shape={arr.shape}|dtype=int64|".encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def load_disjoint_wikitext_splits(
    tokenizer: Any,
    n_cal: int = DEFAULT_N_CAL,
    n_eval: int = DEFAULT_N_EVAL,
    seq_len_cal: int = DEFAULT_SEQ_LEN,
    seq_len_eval: int = DEFAULT_SEQ_LEN,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Load disjoint article-split WikiText-103 test sequences (`pad_count==0`, `overlap==0`)."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    lines = [row["text"] for row in ds if isinstance(row.get("text"), str)]
    articles: List[Dict[str, Any]] = []
    cur_title: Optional[str] = None
    cur_lines: List[str] = []
    for raw_line in lines:
        st = raw_line.strip()
        if st and bool(_TOP_HEADING_RE.match(st)):
            if cur_title is not None and cur_lines:
                joined = "\n".join(cur_lines).strip()
                if joined:
                    articles.append({"article_id": len(articles), "title": cur_title, "text": joined})
            cur_title = st
            cur_lines = [st]
        elif cur_title is not None and st:
            cur_lines.append(st)
    if cur_title is not None and cur_lines:
        joined = "\n".join(cur_lines).strip()
        if joined:
            articles.append({"article_id": len(articles), "title": cur_title, "text": joined})

    rng = np.random.default_rng(int(seed))
    shuffled = [articles[int(i)] for i in rng.permutation(len(articles))]
    mid = len(shuffled) // 2
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_int = int(pad_id) if pad_id is not None else None
    eos_int = int(eos_id) if eos_id is not None else None
    use_eos = eos_int is not None and (pad_int is None or eos_int != pad_int)

    def _pack(arts: Sequence[Dict[str, Any]], n_blks: int, slen: int) -> Tuple[torch.Tensor, List[int], int]:
        per_art: List[Tuple[int, List[List[int]]]] = []
        for a in arts:
            raw_ids = tokenizer.encode(str(a["text"]), add_special_tokens=False)
            ids = [int(t) for t in raw_ids if pad_int is None or int(t) != pad_int]
            if not ids:
                continue
            if use_eos and eos_int is not None:
                ids.append(eos_int)
            nf = len(ids) // slen
            if nf > 0:
                per_art.append((int(a["article_id"]), [ids[i * slen : (i + 1) * slen] for i in range(nf)]))
        sel_b: List[List[int]] = []
        sel_a: List[int] = []
        r_idx = 0
        while len(sel_b) < n_blks:
            prog = False
            for aid, blks in per_art:
                if r_idx < len(blks):
                    sel_b.append(blks[r_idx])
                    sel_a.append(aid)
                    prog = True
                    if len(sel_b) >= n_blks:
                        break
            if not prog:
                break
            r_idx += 1
        if len(sel_b) < n_blks:
            raise RuntimeError(f"Insufficient WikiText blocks: got {len(sel_b)} < requested {n_blks}")
        toks = torch.tensor(sel_b, dtype=torch.long)
        pc = int((toks == pad_int).sum().item()) if pad_int is not None else 0
        assert pc == 0, f"Unexpected pad tokens found: {pc}"
        return toks, sel_a, pc

    cal_ids, cal_aids, cal_pad = _pack(shuffled[:mid], n_cal, seq_len_cal)
    eval_ids, eval_aids, eval_pad = _pack(shuffled[mid:], n_eval, seq_len_eval)
    assert len(set(cal_aids) & set(eval_aids)) == 0, "Cal/Eval article overlap detected!"
    return {
        "cal_ids": cal_ids,
        "eval_ids": eval_ids,
        "cal_article_ids": cal_aids,
        "eval_article_ids": eval_aids,
        "meta": {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-103-raw-v1",
            "split": "test",
            "seed": int(seed),
            "n_cal_blocks": int(cal_ids.shape[0]),
            "seq_len_cal": int(seq_len_cal),
            "n_cal_tokens": int(cal_ids.numel()),
            "n_eval_blocks": int(eval_ids.shape[0]),
            "seq_len_eval": int(seq_len_eval),
            "n_eval_tokens": int(eval_ids.numel()),
            "article_overlap": 0,
            "cal_pad_count": int(cal_pad),
            "eval_pad_count": int(eval_pad),
            "cal_ids_sha256": _tensor_sha256(cal_ids),
            "eval_ids_sha256": _tensor_sha256(eval_ids),
        },
    }


def chunked_logit_diff_stats_fp64(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE,
) -> Tuple[float, float]:
    """Compute `(rms_logit_diff, max_abs_logit_diff)` strictly in fp64 via token chunks."""
    if logits_a.shape != logits_b.shape:
        raise ValueError(f"Logit shape mismatch: {logits_a.shape} vs {logits_b.shape}")
    vocab = int(logits_a.shape[-1])
    a_flat = logits_a.reshape(-1, vocab)
    b_flat = logits_b.reshape(-1, vocab)
    n = int(a_flat.shape[0])
    sq_sum = 0.0
    max_abs = 0.0
    n_elem = 0
    step = max(1, int(chunk_size))
    for c0 in range(0, n, step):
        c1 = min(c0 + step, n)
        diff = a_flat[c0:c1].detach().to(torch.float64) - b_flat[c0:c1].detach().to(torch.float64)
        sq_sum += float(torch.sum(diff * diff).item())
        c_max = float(torch.max(torch.abs(diff)).item())
        if c_max > max_abs:
            max_abs = c_max
        n_elem += int(diff.numel())
        del diff
    rms = math.sqrt(sq_sum / max(n_elem, 1))
    return float(rms), float(max_abs)


def _forward_tower_skip_lm_head(
    tower: Optional[nn.Module], model: nn.Module, b_ids: torch.Tensor
) -> None:
    """Run base transformer tower without `lm_head` when supported (prevents huge unused logit allocs)."""
    if tower is not None and (type(tower).forward is not nn.Module.forward):
        t_params = inspect.signature(tower.forward).parameters
        if "input_ids" in t_params:
            t_kw: Dict[str, Any] = {"use_cache": False} if "use_cache" in t_params else {}
            tower(input_ids=b_ids, **t_kw)
            return
    m_params = inspect.signature(model.forward).parameters
    m_kw: Dict[str, Any] = {"use_cache": False} if "use_cache" in m_params else {}
    model(input_ids=b_ids, **m_kw)


def _detach_nested(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device)
    if isinstance(obj, tuple):
        return tuple(_detach_nested(x, device) for x in obj)
    if isinstance(obj, list):
        return [_detach_nested(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_nested(v, device) for k, v in obj.items()}
    return obj


class PostNormSuffixContext:
    """Exact pure-fp32 suffix execution context that injects perturbations directly at the
    **post-norm residual-stream site** (`h_after_L -> h_after_L + delta_post`), gated by
    `assert_parity_gate` against a full hooked forward pass!
    """

    def __init__(
        self,
        model: nn.Module,
        layers_all: Sequence[nn.Module],
        final_norm: Optional[nn.Module],
        lm_head: nn.Module,
        target_layers: Sequence[int],
        eval_ids: torch.Tensor,
        batch_size: int,
        device: torch.device,
        down_proj_fn: Optional[Callable[[int], nn.Module]] = None,
        post_norm_fn: Optional[Callable[[int], Optional[nn.Module]]] = None,
        force_full_pass: bool = False,
    ) -> None:
        self.model = model
        self.layers_all = list(layers_all)
        self.n_layers = len(self.layers_all)
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.target_layers = sorted(set(int(l) for l in target_layers))
        self.eval_ids = eval_ids.cpu()
        self.n_eval, self.seq_len = int(eval_ids.shape[0]), int(eval_ids.shape[1])
        self.scored_len = self.seq_len - 1
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.down_proj_fn = down_proj_fn
        self.post_norm_fn = post_norm_fn
        self.force_full_pass = bool(force_full_pass)

        fwd_params = inspect.signature(model.forward).parameters
        self.fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in fwd_params else {}

        self.baseline_logits_cpu: List[torch.Tensor] = []
        self.layer_call_sig: List[Dict[int, Tuple[Tuple[Any, ...], Dict[str, Any]]]] = []
        self.a_eval_cpu: Dict[int, torch.Tensor] = {}
        self.x_resid_cpu: Dict[int, torch.Tensor] = {}
        self.h_in_mlp_cpu: Dict[int, torch.Tensor] = {}
        self.y_pre_norm_cpu: Dict[int, torch.Tensor] = {}
        self.y_post_norm_cpu: Dict[int, torch.Tensor] = {}
        self.h_after_L_cpu: Dict[int, torch.Tensor] = {}
        self.use_suffix: Dict[int, bool] = {}
        self.parity_reports: Dict[int, Dict[str, Any]] = {}

        self._capture_baseline()

    @torch.inference_mode()
    def _capture_baseline(self) -> None:
        min_t = min(self.target_layers)
        a_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        x_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        hin_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        ypre_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        ypost_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}
        hafter_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in self.target_layers}

        for start in range(0, self.n_eval, self.batch_size):
            end = min(start + self.batch_size, self.n_eval)
            b_ids = self.eval_ids[start:end].to(self.device)
            cap_a: Dict[int, torch.Tensor] = {}
            cap_x: Dict[int, torch.Tensor] = {}
            cap_hin: Dict[int, torch.Tensor] = {}
            cap_ypre: Dict[int, torch.Tensor] = {}
            cap_ypost: Dict[int, torch.Tensor] = {}
            cap_hafter: Dict[int, torch.Tensor] = {}
            cap_sig: Dict[int, Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
            handles = []

            for lyr in self.target_layers:
                if self.down_proj_fn is not None:
                    def _mk_a(lk: int):
                        def _h(_m, args):
                            cap_a[lk] = args[0].detach().to(dtype=torch.float32, device="cpu")
                        return _h
                    handles.append(self.down_proj_fn(lyr).register_forward_pre_hook(_mk_a(lyr)))

                # Residual stream entering layer / MLP
                pre_norm = getattr(self.layers_all[lyr], "post_attention_layernorm", None)
                post_norm = self.post_norm_fn(lyr) if self.post_norm_fn is not None else None
                if post_norm is None and pre_norm is not None:
                    def _mk_x(lk: int):
                        def _h(_m, args):
                            cap_x[lk] = args[0].detach().to(dtype=torch.float32, device="cpu")
                        return _h
                    handles.append(pre_norm.register_forward_pre_hook(_mk_x(lyr)))
                else:
                    def _mk_x_mlp(lk: int):
                        def _h(_m, args):
                            cap_x[lk] = args[0].detach().to(dtype=torch.float32, device="cpu")
                        return _h
                    handles.append(self.layers_all[lyr].mlp.register_forward_pre_hook(_mk_x_mlp(lyr)))

                def _mk_mlp(lk: int):
                    def _h(_m, inp, out):
                        cap_hin[lk] = inp[0].detach().to(dtype=torch.float32, device="cpu")
                        y = out[0] if isinstance(out, tuple) else out
                        cap_ypre[lk] = y.detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(self.layers_all[lyr].mlp.register_forward_hook(_mk_mlp(lyr)))

                if post_norm is not None:
                    def _mk_pn(lk: int):
                        def _h(_m, _inp, out):
                            y = out[0] if isinstance(out, tuple) else out
                            cap_ypost[lk] = y.detach().to(dtype=torch.float32, device="cpu")
                        return _h
                    handles.append(post_norm.register_forward_hook(_mk_pn(lyr)))

                def _mk_lo(lk: int):
                    def _h(_m, _inp, out):
                        ho = out[0] if isinstance(out, tuple) else out
                        cap_hafter[lk] = ho.detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(self.layers_all[lyr].register_forward_hook(_mk_lo(lyr)))

            for j in range(min_t + 1, self.n_layers):
                def _mk_sig(jk: int):
                    def _h(_m, args, kwargs):
                        cap_sig[jk] = (
                            _detach_nested(args[1:], torch.device("cpu")),
                            _detach_nested(kwargs, torch.device("cpu")),
                        )
                    return _h
                handles.append(self.layers_all[j].register_forward_pre_hook(_mk_sig(j), with_kwargs=True))

            try:
                out = self.model(input_ids=b_ids, **self.fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()

            logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
            self.baseline_logits_cpu.append(logits[:, :-1, :].contiguous().cpu())
            self.layer_call_sig.append(cap_sig)

            for lyr in self.target_layers:
                if lyr in cap_a:
                    a_chunks[lyr].append(cap_a[lyr])
                x_chunks[lyr].append(cap_x[lyr])
                hin_chunks[lyr].append(cap_hin[lyr])
                ypre_chunks[lyr].append(cap_ypre[lyr])
                ypost_chunks[lyr].append(cap_ypost.get(lyr, cap_ypre[lyr]))
                hafter_chunks[lyr].append(cap_hafter[lyr])
            del out, logits

        for lyr in self.target_layers:
            if a_chunks[lyr]:
                self.a_eval_cpu[lyr] = torch.cat(a_chunks[lyr], dim=0).contiguous()
            self.x_resid_cpu[lyr] = torch.cat(x_chunks[lyr], dim=0).contiguous()
            self.h_in_mlp_cpu[lyr] = torch.cat(hin_chunks[lyr], dim=0).contiguous()
            self.y_pre_norm_cpu[lyr] = torch.cat(ypre_chunks[lyr], dim=0).contiguous()
            self.y_post_norm_cpu[lyr] = torch.cat(ypost_chunks[lyr], dim=0).contiguous()
            self.h_after_L_cpu[lyr] = torch.cat(hafter_chunks[lyr], dim=0).contiguous()

    def _run_suffix_post_batch(
        self, layer: int, batch_idx: int, start: int, end: int, delta_post_batch: torch.Tensor
    ) -> torch.Tensor:
        h = self.h_after_L_cpu[layer][start:end].to(device=self.device, dtype=torch.float32).clone()
        h[:, :-1, :] = h[:, :-1, :] + delta_post_batch.to(device=self.device, dtype=torch.float32)
        sig_map = self.layer_call_sig[batch_idx]
        for j in range(layer + 1, self.n_layers):
            ea_cpu, kw_cpu = sig_map[j]
            ea = _detach_nested(ea_cpu, self.device)
            kw = _detach_nested(kw_cpu, self.device)
            out_j = self.layers_all[j](h, *ea, **kw)
            h = out_j[0] if isinstance(out_j, tuple) else out_j
        h_s = h[:, :-1, :]
        if self.final_norm is not None:
            h_s = self.final_norm(h_s)
        return self.lm_head(h_s).to(torch.float32)

    def _run_full_post_batch(
        self, layer: int, start: int, end: int, delta_post_batch: torch.Tensor
    ) -> torch.Tensor:
        b_ids = self.eval_ids[start:end].to(self.device)
        dp = delta_post_batch.to(device=self.device, dtype=torch.float32)

        def _hook(_mod, _inp, out):
            is_t = isinstance(out, tuple)
            h = out[0] if is_t else out
            hm = h.clone()
            hm[:, :-1, :] = h[:, :-1, :].to(torch.float32) + dp
            hm = hm.to(dtype=h.dtype)
            return (hm,) + out[1:] if is_t else hm

        handle = self.layers_all[layer].register_forward_hook(_hook)
        try:
            out = self.model(input_ids=b_ids, **self.fwd_kwargs)
        finally:
            handle.remove()
        logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)
        return logits[:, :-1, :].contiguous()

    @torch.inference_mode()
    def verify_suffix_parity(
        self, layer: int, delta_post_all: torch.Tensor, chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE
    ) -> Dict[str, Any]:
        """Chunked fp64 suffix parity gate (never holds 3 full logit tensors or full fp64 diff)."""
        end0 = min(self.batch_size, self.n_eval)
        dp0 = delta_post_all[:end0]
        l_full = self._run_full_post_batch(layer, 0, end0, dp0)
        base_l0 = self.baseline_logits_cpu[0].to(self.device)
        kl_f = kl_div_from_logits_fp64(base_l0, l_full, chunk_size=chunk_size)
        del base_l0

        l_suf = self._run_suffix_post_batch(layer, 0, 0, end0, dp0)
        rms_logit, max_logit = chunked_logit_diff_stats_fp64(l_full, l_suf, chunk_size=chunk_size)
        del l_full

        base_l0 = self.baseline_logits_cpu[0].to(self.device)
        kl_s = kl_div_from_logits_fp64(base_l0, l_suf, chunk_size=chunk_size)
        del base_l0, l_suf

        kl_tol, rms_tol, max_tol = 1e-6, 1e-5, 5e-5
        max_abs_kl = float(torch.max(torch.abs(kl_f - kl_s)).item()) if kl_f.numel() > 0 else 0.0
        passed = (
            math.isfinite(max_abs_kl)
            and (max_abs_kl < kl_tol)
            and math.isfinite(rms_logit)
            and (rms_logit < rms_tol)
            and math.isfinite(max_logit)
            and (max_logit < max_tol)
        )
        rep = {
            "label": f"v7_b_suffix_parity_L{layer}",
            "passed": bool(passed),
            "max_abs_kl_diff": max_abs_kl,
            "kl_tol": kl_tol,
            "rms_logit_diff": rms_logit,
            "rms_logit_tol": rms_tol,
            "max_abs_logit_diff": max_logit,
            "max_logit_tol": max_tol,
            "chunk_size": int(chunk_size),
        }
        self.use_suffix[layer] = bool(rep["passed"]) and (not self.force_full_pass)
        rep["using_suffix"] = bool(self.use_suffix[layer])
        self.parity_reports[layer] = rep
        return rep

    @torch.inference_mode()
    def eval_delta_post_kl(
        self, layer: int, delta_post_all: torch.Tensor, chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE
    ) -> float:
        """Return exact fp64 mean KL over all `[N_eval, S]` scored tokens."""
        kl_sum = 0.0
        n_tok = 0
        use_suf = self.use_suffix.get(layer, False) and (not self.force_full_pass)
        for b_i, start in enumerate(range(0, self.n_eval, self.batch_size)):
            end = min(start + self.batch_size, self.n_eval)
            dp_b = delta_post_all[start:end]
            if use_suf:
                shift_l = self._run_suffix_post_batch(layer, b_i, start, end, dp_b)
            else:
                shift_l = self._run_full_post_batch(layer, start, end, dp_b)
            base_l = self.baseline_logits_cpu[b_i].to(self.device)
            kl_b = kl_div_from_logits_fp64(base_l, shift_l, chunk_size=chunk_size)
            kl_sum += float(kl_b.sum().item())
            n_tok += int(kl_b.numel())
            del shift_l, base_l, kl_b
        return float(kl_sum / max(n_tok, 1))

    @torch.inference_mode()
    def eval_delta_post_kl_seq0(
        self, layer: int, delta_post_seq0: torch.Tensor, chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE
    ) -> float:
        """Fast bs=1 KL evaluation strictly on sequence 0 (avoids 63x wasted seqs & 1/N dilution)."""
        shift_l = self._run_full_post_batch(layer, 0, 1, delta_post_seq0)
        base_l0 = self.baseline_logits_cpu[0][:1].to(self.device)
        kl_b = kl_div_from_logits_fp64(base_l0, shift_l, chunk_size=chunk_size)
        val = float(kl_b.mean().item())
        del shift_l, base_l0, kl_b
        return val

    @torch.inference_mode()
    def eval_direct_logit_lens_kl(
        self, delta_post_all: torch.Tensor, chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE
    ) -> float:
        """Chunked direct readout surrogate `KL(softmax(z_0) || softmax(z_0 + W_lm @ delta_post))`."""
        w_lm = self.lm_head.weight.detach().to(device=self.device, dtype=torch.float32)
        kl_sum = 0.0
        n_tok = 0
        step = max(1, int(chunk_size))
        for b_i, start in enumerate(range(0, self.n_eval, self.batch_size)):
            end = min(start + self.batch_size, self.n_eval)
            base_cpu = self.baseline_logits_cpu[b_i]
            vocab = int(base_cpu.shape[-1])
            base_flat_cpu = base_cpu.reshape(-1, vocab)
            dp_flat = delta_post_all[start:end].reshape(-1, int(delta_post_all.shape[-1]))
            n_b = int(base_flat_cpu.shape[0])
            for c0 in range(0, n_b, step):
                c1 = min(c0 + step, n_b)
                base_c = base_flat_cpu[c0:c1].to(device=self.device, dtype=torch.float32)
                dp_c = dp_flat[c0:c1].to(device=self.device, dtype=torch.float32)
                dz_c = F.linear(dp_c, w_lm)
                kl_c = kl_div_from_logits_fp64(base_c, base_c + dz_c, chunk_size=step)
                kl_sum += float(kl_c.sum().item())
                n_tok += int(kl_c.numel())
                del base_c, dp_c, dz_c, kl_c
        return float(kl_sum / max(n_tok, 1))

    @torch.inference_mode()
    def eval_jvp_fisher(
        self, layer: int, delta_post_all: torch.Tensor, chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE
    ) -> Tuple[float, str]:
        """Chunked fp64 centered-FD JVP Fisher quadratic form across ALL eval batches."""
        eps_fd = 1e-3
        use_suf = self.use_suffix.get(layer, False) and (not self.force_full_pass)
        var_sum = 0.0
        n_tok = 0
        step = max(1, int(chunk_size))
        for b_i, start in enumerate(range(0, self.n_eval, self.batch_size)):
            end = min(start + self.batch_size, self.n_eval)
            dp_b = delta_post_all[start:end].to(device=self.device, dtype=torch.float32)
            if use_suf:
                lp = self._run_suffix_post_batch(layer, b_i, start, end, dp_b * eps_fd)
                lm = self._run_suffix_post_batch(layer, b_i, start, end, dp_b * (-eps_fd))
            else:
                lp = self._run_full_post_batch(layer, start, end, dp_b * eps_fd)
                lm = self._run_full_post_batch(layer, start, end, dp_b * (-eps_fd))
            vocab = int(lp.shape[-1])
            lp_f = lp.reshape(-1, vocab)
            lm_f = lm.reshape(-1, vocab)
            base_f_cpu = self.baseline_logits_cpu[b_i].reshape(-1, vocab)
            n_b = int(lp_f.shape[0])
            for c0 in range(0, n_b, step):
                c1 = min(c0 + step, n_b)
                dz = (lp_f[c0:c1].to(torch.float64) - lm_f[c0:c1].to(torch.float64)) / (2.0 * eps_fd)
                base_c = base_f_cpu[c0:c1].to(device=self.device, dtype=torch.float64)
                p0 = F.softmax(base_c, dim=-1)
                m_dz = torch.sum(p0 * dz, dim=-1, keepdim=True)
                v_dz = torch.sum(p0 * ((dz - m_dz) ** 2), dim=-1)
                var_sum += float(v_dz.sum().item())
                n_tok += int(v_dz.numel())
                del dz, base_c, p0, m_dz, v_dz
            del lp, lm, lp_f, lm_f, dp_b
        return float(0.5 * var_sum / max(n_tok, 1)), "centered_fd_jvp_all"

    def eval_jvp_fisher_batch0(
        self, layer: int, delta_post_all: torch.Tensor, chunk_size: int = DEFAULT_LOGIT_CHUNK_SIZE
    ) -> Tuple[float, str]:
        """Backward-compatible alias delegating to full-eval chunked `eval_jvp_fisher`."""
        return self.eval_jvp_fisher(layer, delta_post_all, chunk_size=chunk_size)


# ---------------------------------------------------------------------------
# 9. Stage B1/B2 Dense Runner (`OLMo-3-7B`, `Pythia-6.9B`, `Qwen2.5-7B`)
# ---------------------------------------------------------------------------

def _capture_dense_cal_activations(
    adapter: UnifiedDenseMLPAdapter,
    cal_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    chunks: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    with torch.inference_mode():
        for start in range(0, int(cal_ids.shape[0]), int(batch_size)):
            b_ids = cal_ids[start : start + int(batch_size)].to(device)
            cap: Dict[int, torch.Tensor] = {}
            handles = []
            for lyr in layers:
                def _mk(lk: int):
                    def _h(_m, args):
                        cap[lk] = args[0].detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(adapter.down_proj_module(int(lyr)).register_forward_pre_hook(_mk(int(lyr))))
            try:
                _forward_tower_skip_lm_head(adapter.tower, adapter.model, b_ids)
            finally:
                for h in handles:
                    h.remove()
            for lyr in layers:
                chunks[int(lyr)].append(cap[int(lyr)])
    return {int(l): torch.cat(chunks[int(l)], dim=0).contiguous() for l in layers}


def run_dense_curvature_mechanism_eval(
    model: nn.Module,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    *,
    model_key: str,
    layers: Sequence[int],
    device: torch.device,
    q: float = DEFAULT_Q,
    k_rot: int = DEFAULT_K_ROTATIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    modes: Sequence[str] = ("zero", "cond_mean"),
    force_full_pass: bool = False,
    n_signflip_seeds: int = DEFAULT_SIGNFLIP_SEEDS,
    n_single_tokens: int = DEFAULT_SINGLE_TOK_COUNT,
) -> Dict[str, Any]:
    """Run complete B1/B2 dense curvature mechanism battery on any supported dense model."""
    enforce_pure_fp32_no_tf32()
    adapter = UnifiedDenseMLPAdapter(model)
    layers_list = sorted(int(l) for l in layers)

    _log(f"[{model_key}] Capturing cal activations across layers={layers_list} ...")
    a_cal_by_layer = _capture_dense_cal_activations(adapter, cal_ids, layers_list, batch_size, device)

    _log(f"[{model_key}] Building PostNormSuffixContext on N_eval={eval_ids.shape[0]}, T={eval_ids.shape[1]} ...")
    ctx = PostNormSuffixContext(
        model=model,
        layers_all=adapter.layers,
        final_norm=adapter.final_norm,
        lm_head=adapter.lm_head,
        target_layers=layers_list,
        eval_ids=eval_ids,
        batch_size=batch_size,
        device=device,
        down_proj_fn=adapter.down_proj_module,
        post_norm_fn=adapter.post_mlp_norm,
        force_full_pass=force_full_pass,
    )

    per_layer_out: Dict[str, Any] = {}
    for lyr in layers_list:
        _log(f"[{model_key}] Running Layer {lyr} ...")
        post_norm = adapter.post_mlp_norm(lyr)
        is_id_norm, gamma64, eps_n = extract_post_rmsnorm_params(post_norm, adapter.d_model, device)
        w_down = adapter.get_w_down_fp32(lyr, device)
        w_down_eff = (
            w_down * gamma64.to(torch.float32).unsqueeze(1)
            if (not is_id_norm and gamma64 is not None)
            else w_down
        )

        a_cal_s = a_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        a_eval_s = ctx.a_eval_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        y_pre_s = ctx.y_pre_norm_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        y_post_s = ctx.y_post_norm_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        # Actual residual stream at post-norm injection site (includes attn_out + mlp_out on parallel Pythia!)
        x_resid_s = ctx.h_after_L_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)

        # Native cal & eval masks
        m_cal_nat, _, _, _ = build_exact_rank_mask(
            a_cal_s.abs(), q=q, tie_seed=derive_seed("v7_cal_nat", model_key, lyr, seed)
        )
        mu_cal_nat, n_emp_nat = compute_cond_bulk_mean_fp32(a_cal_s, m_cal_nat)
        m_eval_nat, _, frac_nat, _ = build_exact_rank_mask(
            a_eval_s.abs(), q=q, tie_seed=derive_seed("v7_eval_nat", model_key, lyr, seed)
        )

        # Pre-generate K Haar rotations and compute rotated deltas per mode
        modes_out: Dict[str, Any] = {}
        parity_done = False

        for mode in modes:
            da_nat = build_mode_delta_coord(a_eval_s, m_eval_nat, mode, mu_cal_nat if mode == "cond_mean" else None)
            da_tail = torch.where(~m_eval_nat, -a_eval_s, torch.zeros_like(a_eval_s))
            dy_nat = F.linear(da_nat, w_down)
            dy_tail = F.linear(da_tail, w_down)
            dp_nat = apply_post_rmsnorm_fp32(y_pre_s + dy_nat, post_norm) - y_post_s
            dp_tail = apply_post_rmsnorm_fp32(y_pre_s + dy_tail, post_norm) - y_post_s

            if not parity_done:
                ctx.verify_suffix_parity(lyr, dp_nat)
                parity_done = True

            e_post_nat_tok = torch.sum(dp_nat.to(torch.float64) ** 2, dim=-1).cpu().numpy()
            e_post_nat = float(np.sum(e_post_nat_tok))
            kl_nat_100 = ctx.eval_delta_post_kl(lyr, dp_nat)
            check_native_write_nonzero(e_post_nat, kl_nat_100, label=f"{model_key}:L{lyr}:{mode}:nat")

            rot_records: List[Dict[str, Any]] = []
            dp_rot_g_list: List[torch.Tensor] = []
            dp_rot_pt_list: List[torch.Tensor] = []
            all_g_valid = True
            all_pt_valid = True

            for rot_k in range(int(k_rot)):
                r_seed = derive_seed("v7_haar", model_key, lyr, rot_k, seed)
                r_mat, ortho_meta = generate_haar_orthogonal_fp64_to_fp32(adapter.d_mlp, seed=r_seed, device=device)

                mu_cal_rot = None
                if mode == "cond_mean":
                    z_cal = torch.matmul(a_cal_s, r_mat.t())
                    mc_r, _, _, _ = build_exact_rank_mask(
                        z_cal.abs(), q=q, tie_seed=derive_seed("v7_cal_rot", model_key, lyr, rot_k, seed)
                    )
                    mu_cal_rot, _ = compute_cond_bulk_mean_fp32(z_cal, mc_r)
                    del z_cal, mc_r

                z_eval = torch.matmul(a_eval_s, r_mat.t())
                me_r, _, frac_r, _ = build_exact_rank_mask(
                    z_eval.abs(), q=q, tie_seed=derive_seed("v7_eval_rot", model_key, lyr, rot_k, seed)
                )
                assert abs(frac_r - frac_nat) == 0.0
                dz_r = build_mode_delta_coord(z_eval, me_r, mode, mu_cal_rot)
                da_r = torch.matmul(dz_r, r_mat)
                dy_r = F.linear(da_r, w_down)
                sc_r = compute_6scalars_from_y_dy(y_pre_s, dy_r, gamma64, is_id_norm)

                sol_g = solve_global_postnorm_scale(sc_r, e_post_nat, adapter.d_model, eps_n, is_id_norm)
                pt_sc, pt_meta = solve_pertok_postnorm_scales(
                    sc_r, e_post_nat_tok, adapter.d_model, eps_n, is_id_norm
                )
                all_g_valid = all_g_valid and bool(sol_g["valid_match"])
                all_pt_valid = all_pt_valid and bool(pt_meta["valid_match"])

                dp_g = apply_post_rmsnorm_fp32(y_pre_s + dy_r * float(sol_g["scale"]), post_norm) - y_post_s
                pt_t = torch.as_tensor(pt_sc, dtype=torch.float32, device=device).unsqueeze(-1)
                dp_pt = apply_post_rmsnorm_fp32(y_pre_s + dy_r * pt_t, post_norm) - y_post_s

                dp_rot_g_list.append(dp_g.cpu())
                dp_rot_pt_list.append(dp_pt.cpu())
                rot_records.append({
                    "rot_k": int(rot_k),
                    "rot_seed": int(r_seed),
                    "ortho_meta": ortho_meta,
                    "global_solver": sol_g,
                    "pertok_meta": pt_meta,
                })
                del r_mat, z_eval, me_r, dz_r, da_r, dy_r, pt_t, dp_g, dp_pt
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            def _ev_fn(dp_in: torch.Tensor) -> float:
                return ctx.eval_delta_post_kl(lyr, dp_in)

            def _ev_seq0_fn(dp_s0: torch.Tensor) -> float:
                return ctx.eval_delta_post_kl_seq0(lyr, dp_s0)

            # Quadratic plateau on nat + ALL K rotations (Global AND PerTok) — reuse per_alpha for RoM!
            plateau_nat = run_quadratic_plateau_gate(
                _ev_fn,
                dp_nat,
                jvp_fisher_fn=lambda d: ctx.eval_jvp_fisher(lyr, d),
                label=f"{model_key}_L{lyr}_{mode}_nat",
            )

            rot_alpha_glob: Dict[str, List[float]] = {f"{a:.2f}": [] for a in DEFAULT_PLATEAU_ALPHAS}
            rot_alpha_pt: Dict[str, List[float]] = {f"{a:.2f}": [] for a in DEFAULT_PLATEAU_ALPHAS}
            plateau_rot_g_list: List[Dict[str, Any]] = []
            plateau_rot_pt_list: List[Dict[str, Any]] = []
            for k_i in range(int(k_rot)):
                dg_dev = dp_rot_g_list[k_i].to(device)
                dp_dev = dp_rot_pt_list[k_i].to(device)
                pg_k = run_quadratic_plateau_gate(
                    _ev_fn,
                    dg_dev,
                    label=f"{model_key}_L{lyr}_{mode}_rot{k_i}_global",
                )
                pp_k = run_quadratic_plateau_gate(
                    _ev_fn,
                    dp_dev,
                    label=f"{model_key}_L{lyr}_{mode}_rot{k_i}_pertok",
                )
                plateau_rot_g_list.append(pg_k)
                plateau_rot_pt_list.append(pp_k)
                for a_val in DEFAULT_PLATEAU_ALPHAS:
                    ak = f"{a_val:.2f}"
                    rot_alpha_glob[ak].append(float(pg_k["per_alpha"][ak]["kl"]))
                    rot_alpha_pt[ak].append(float(pp_k["per_alpha"][ak]["kl"]))
                del dg_dev, dp_dev

            plateau_rot = summarize_rotated_plateau_gates(
                plateau_rot_g_list,
                plateau_rot_pt_list,
                label=f"{model_key}_L{lyr}_{mode}_rot_all",
            )

            rom_010 = compute_per_layer_rom_factorization(
                plateau_nat["per_alpha"]["0.10"]["kl"],
                float(np.mean(rot_alpha_glob["0.10"])),
                float(np.mean(rot_alpha_pt["0.10"])),
                valid_global=all_g_valid,
                valid_pertok=all_pt_valid,
                layer_label=f"{model_key}_L{lyr}_{mode}_a0.10",
            )
            rom_100 = compute_per_layer_rom_factorization(
                plateau_nat["per_alpha"]["1.00"]["kl"],
                float(np.mean(rot_alpha_glob["1.00"])),
                float(np.mean(rot_alpha_pt["1.00"])),
                valid_global=all_g_valid,
                valid_pertok=all_pt_valid,
                layer_label=f"{model_key}_L{lyr}_{mode}_a1.00",
            )

            dp_rot0_pt = dp_rot_pt_list[0].to(device)
            ct_nat = run_cross_token_coherence_battery(
                _ev_fn, dp_nat, seed=seed, n_signflip_seeds=n_signflip_seeds,
                n_single_tokens=n_single_tokens, eval_seq0_fn=_ev_seq0_fn,
                label=f"{model_key}_L{lyr}_{mode}_nat",
            )
            ct_rot = run_cross_token_coherence_battery(
                _ev_fn, dp_rot0_pt, seed=seed, n_signflip_seeds=n_signflip_seeds,
                n_single_tokens=n_single_tokens, eval_seq0_fn=_ev_seq0_fn,
                label=f"{model_key}_L{lyr}_{mode}_rot0",
            )
            controls = eval_seven_controls(
                _ev_fn,
                delta_post_nat=dp_nat,
                delta_post_rot_pertok=dp_rot0_pt,
                x_resid=x_resid_s,
                y_mlp_post=y_post_s,
                w_down_eff=w_down_eff,
                delta_post_tail=dp_tail,
                direct_logit_lens_fn=ctx.eval_direct_logit_lens_kl,
                has_ln_mean_nullspace=adapter.has_ln_mean_nullspace,
                alphas=DEFAULT_CONTROL_ALPHAS,
                k_seeds=k_rot,
                seed=seed,
                label=f"{model_key}_L{lyr}_{mode}",
            )
            verdict = classify_curvature_mechanism(
                plateau_nat=plateau_nat,
                plateau_rot=plateau_rot,
                cross_token_nat=ct_nat,
                cross_token_rot=ct_rot,
                controls=controls,
                rom_factorization_010=rom_010,
                rom_factorization_100=rom_100,
            )

            modes_out[mode] = {
                "n_empty_bulk_neurons_cal": int(n_emp_nat),
                "E_post_nat": e_post_nat,
                "rotations": rot_records,
                "rot_kl_by_alpha_global": {k: {"mean": float(np.mean(v)), "per_rot": v} for k, v in rot_alpha_glob.items()},
                "rot_kl_by_alpha_pertok": {k: {"mean": float(np.mean(v)), "per_rot": v} for k, v in rot_alpha_pt.items()},
                "rom_factorization_010": rom_010,
                "rom_factorization_100": rom_100,
                "plateau_nat": plateau_nat,
                "plateau_rot": plateau_rot,
                "cross_token_nat": ct_nat,
                "cross_token_rot": ct_rot,
                "controls": controls,
                "verdict": verdict,
            }
            del dp_nat, dp_tail, dp_rot0_pt, dp_rot_g_list, dp_rot_pt_list

        per_layer_out[str(lyr)] = {
            "layer": int(lyr),
            "postnorm_is_identity": bool(is_id_norm),
            "has_ln_mean_nullspace": bool(adapter.has_ln_mean_nullspace),
            "suffix_parity": ctx.parity_reports.get(lyr),
            "modes": modes_out,
        }
        del a_cal_s, a_eval_s, y_pre_s, y_post_s, x_resid_s, w_down, w_down_eff
        _clear_torch_memory()

    return {
        "model_key": model_key,
        "schema_version": SCHEMA_VERSION,
        "model_family": adapter.model_family,
        "arch": adapter.arch,
        "d_model": int(adapter.d_model),
        "d_mlp": int(adapter.d_mlp),
        "has_post_mlp_norm": bool(adapter.has_post_mlp_norm),
        "has_ln_mean_nullspace": bool(adapter.has_ln_mean_nullspace),
        "layers": layers_list,
        "q": float(q),
        "k_rotations": int(k_rot),
        "per_layer": per_layer_out,
    }


# ---------------------------------------------------------------------------
# 10. Stage B1/B2 MoE Runner (`OLMoE-1B-7B` & `Qwen1.5-MoE-A2.7B`)
# ---------------------------------------------------------------------------

def _capture_moe_cal_h_in(
    adapter: UnifiedMoEAdapter,
    cal_ids: torch.Tensor,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    # Cap calibration batch size for long 512-token MoE calibration sequences & skip lm_head!
    cal_bs = min(int(batch_size), 8) if int(cal_ids.shape[1]) >= 256 else int(batch_size)
    chunks: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    with torch.inference_mode():
        for start in range(0, int(cal_ids.shape[0]), max(1, cal_bs)):
            b_ids = cal_ids[start : start + max(1, cal_bs)].to(device)
            cap: Dict[int, torch.Tensor] = {}
            handles = []
            for lyr in layers:
                def _mk(lk: int):
                    def _h(_m, inp):
                        cap[lk] = inp[0].detach().to(dtype=torch.float32, device="cpu")
                    return _h
                handles.append(adapter.layers[int(lyr)].mlp.register_forward_pre_hook(_mk(int(lyr))))
            try:
                _forward_tower_skip_lm_head(adapter.tower, adapter.model, b_ids)
            finally:
                for h in handles:
                    h.remove()
            for lyr in layers:
                chunks[int(lyr)].append(cap[int(lyr)])
    return {int(l): torch.cat(chunks[int(l)], dim=0).contiguous() for l in layers}


def compute_moe_active_activations(
    adapter: UnifiedMoEAdapter,
    layer: int,
    h_scored: torch.Tensor,
    w_cache: List[Dict[str, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(a_active [N_tok, top_k, d_exp], top_k_weights [N_tok, top_k], top_k_index [N_tok, top_k])`.

    `a_active` is router-weighted: `w_{t,k} * (silu(W_g h_t) * (W_u h_t))`.
    """
    h_flat = h_scored.reshape(-1, adapter.d_model).to(torch.float32)
    n_tok = int(h_flat.shape[0])
    dev = h_flat.device
    tk_w, tk_idx = adapter.route_fp32(layer, h_flat)
    a_act = torch.zeros((n_tok, adapter.top_k, adapter.d_exp), dtype=torch.float32, device=dev)
    for e in range(adapter.num_experts):
        hit = tk_idx == e
        if not bool(hit.any().item()):
            continue
        tok_i, k_p = torch.where(hit)
        we = w_cache[e]
        he = h_flat[tok_i]
        u_e = F.silu(F.linear(he, we["W_g"])) * F.linear(he, we["W_u"])
        a_act[tok_i, k_p, :] = u_e * tk_w[tok_i, k_p].unsqueeze(-1)
    return a_act, tk_w, tk_idx


def calibrate_moe_ie_means_with_coverage_gate(
    a_cal_act: torch.Tensor,
    mask_cal_act: torch.Tensor,
    tk_idx_cal: torch.Tensor,
    num_experts: int,
    min_tokens_per_expert: int = DEFAULT_MIN_TOKENS_PER_EXPERT,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Compute per-expert conditional bulk means with strict `min_tokens_per_expert` gate.

    Any expert receiving fewer than `min_tokens_per_expert` calibration tokens is flagged in
    `excluded_mask` (never silently falling back to zero mean!).
    """
    d_exp = int(a_cal_act.shape[-1])
    dev = a_cal_act.device
    mu_exp = torch.zeros((num_experts, d_exp), dtype=torch.float32, device=dev)
    excluded = torch.zeros((num_experts,), dtype=torch.bool, device=dev)
    counts_per_exp: List[int] = []
    excluded_ids: List[int] = []

    for e in range(num_experts):
        hit = tk_idx_cal == e
        n_routed = int(hit.sum().item())
        counts_per_exp.append(n_routed)
        if n_routed < int(min_tokens_per_expert):
            excluded[e] = True
            excluded_ids.append(int(e))
            continue
        vals = a_cal_act[hit].to(torch.float64)  # [N_e, d_exp]
        m_e = mask_cal_act[hit].to(torch.float64)
        cnt = m_e.sum(dim=0)
        s_e = (vals * m_e).sum(dim=0)
        mu_e = torch.where(cnt > 0, s_e / cnt.clamp_min(1.0), torch.zeros_like(s_e))
        mu_exp[e] = mu_e.to(torch.float32)

    return mu_exp, excluded, {
        "min_tokens_per_expert": int(min_tokens_per_expert),
        "n_cal_tokens": int(tk_idx_cal.shape[0]),
        "min_observed_tokens": int(min(counts_per_exp)) if counts_per_exp else 0,
        "max_observed_tokens": int(max(counts_per_exp)) if counts_per_exp else 0,
        "excluded_experts": excluded_ids,
        "n_excluded_experts": len(excluded_ids),
        "per_expert_token_counts": counts_per_exp,
    }


def _moe_summed_write_from_active_delta(
    da_active: torch.Tensor,
    tk_idx: torch.Tensor,
    w_cache: List[Dict[str, torch.Tensor]],
    n_eval: int,
    scored_len: int,
) -> torch.Tensor:
    n_tok = int(da_active.shape[0])
    d_model = int(w_cache[0]["W_down"].shape[0])
    dev = da_active.device
    dy_flat = torch.zeros((n_tok, d_model), dtype=torch.float32, device=dev)
    for e in range(len(w_cache)):
        hit = tk_idx == e
        if not bool(hit.any().item()):
            continue
        tok_i, k_p = torch.where(hit)
        ye = F.linear(da_active[tok_i, k_p, :], w_cache[e]["W_down"])
        dy_flat.index_add_(0, tok_i, ye)
    return dy_flat.reshape(n_eval, scored_len, d_model)


def _moe_summed_write_from_full_delta_chunked(
    da_full_cpu: torch.Tensor,
    w_cache: List[Dict[str, torch.Tensor]],
    n_eval: int,
    scored_len: int,
    device: torch.device,
    chunk_size: int = 512,
    eligible_expert_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute summed routed expert write `sum_e W_down^{(e)} da[:, e, :]` chunked on GPU."""
    n_tok, num_e, _ = da_full_cpu.shape
    d_model = int(w_cache[0]["W_down"].shape[0])
    elig_list = (
        [bool(eligible_expert_mask[e].item()) for e in range(num_e)]
        if eligible_expert_mask is not None
        else [True] * num_e
    )
    dy_flat = torch.zeros((n_tok, d_model), dtype=torch.float32, device="cpu")
    for c0 in range(0, n_tok, int(chunk_size)):
        c1 = min(c0 + int(chunk_size), n_tok)
        da_c = da_full_cpu[c0:c1].to(device=device, dtype=torch.float32)
        yc = torch.zeros((c1 - c0, d_model), dtype=torch.float32, device=device)
        for e in range(num_e):
            if not elig_list[e]:
                continue
            yc = yc + F.linear(da_c[:, e, :], w_cache[e]["W_down"])
        dy_flat[c0:c1] = yc.cpu()
        del da_c, yc
    return dy_flat.reshape(n_eval, scored_len, d_model).to(device)


def _next_coprime_multiplier(modulus: int, start: int = 1_000_003) -> int:
    """Return a deterministic small odd integer >= `start` coprime to `modulus`."""
    cand = int(start) | 1
    while math.gcd(cand, int(modulus)) != 1:
        cand += 2
    return cand


def stream_rotated_lw_cond_means_fp32(
    adapter: UnifiedMoEAdapter,
    layer: int,
    h_cal_s: torch.Tensor,
    w_cache: List[Dict[str, torch.Tensor]],
    rot_op: Any,
    *,
    use_fwht: bool,
    q_rot_eff: float,
    tie_seed: int,
    excl_exp: Optional[torch.Tensor] = None,
    cal_chunk_tokens: int = 256,
) -> Tuple[torch.Tensor, int]:
    """Chunk-invariant exact streaming rotated-LW conditional bulk means with O(E * d_exp) GPU memory.

    Uses exact 2-pass IEEE-754 31-bit radix selection (with exact 3-pass fallback only when a single
    upper-16-bit bucket contains > 8M elements) so the global threshold `tau` and exact-`k` tie-broken
    selection are 100% invariant to `cal_chunk_tokens` and match unchunked `build_exact_rank_mask`.
    Enforces `excl_exp` identically before rotation so excluded experts never leak into rotated
    conditional bulk means. Returns `(mu_lw_r [1, E, d_exp] on CPU, n_cal_tokens_processed)`.
    """
    if not (0.0 <= float(q_rot_eff) <= 1.0):
        raise ValueError(f"q_rot_eff must be in [0, 1], got {q_rot_eff}")
    h_flat = h_cal_s.reshape(-1, adapter.d_model)
    n_cal_tok = int(h_flat.shape[0])
    n_cols = int(adapter.num_experts) * int(adapter.d_exp)
    n_total = n_cal_tok * n_cols
    if n_total == 0:
        raise ValueError("h_cal_s must be non-empty")

    dev = h_flat.device
    step = max(1, int(cal_chunk_tokens))
    excl_dev = excl_exp.to(device=dev) if excl_exp is not None else None
    has_excl = bool(excl_dev is not None and excl_dev.any().item())
    k_mask = int(round(float(q_rot_eff) * n_total))

    if k_mask <= 0:
        return torch.zeros((1, adapter.num_experts, adapter.d_exp), dtype=torch.float32), n_cal_tok

    def _chunk_z_2d(c0: int, c1: int) -> torch.Tensor:
        cn = c1 - c0
        a_c, _, tk_c = compute_moe_active_activations(adapter, layer, h_flat[c0:c1], w_cache)
        ac_full = torch.zeros((cn, adapter.num_experts, adapter.d_exp), dtype=torch.float32, device=dev)
        rc_i = torch.arange(cn, device=dev).unsqueeze(1).expand_as(tk_c)
        ac_full[rc_i, tk_c, :] = a_c
        if has_excl and excl_dev is not None:
            ac_full[:, excl_dev, :] = 0.0
        del a_c, tk_c, rc_i
        if use_fwht:
            zc = rot_op.forward(ac_full.reshape(cn, adapter.d_total)).reshape(cn, n_cols)
        else:
            zc = rot_op.forward(ac_full).reshape(cn, n_cols)
        del ac_full
        if not bool(torch.isfinite(zc).all().item()):
            raise ValueError("Rotated calibration activations contain non-finite values")
        return zc

    if k_mask >= n_total:
        sums64 = torch.zeros((n_cols,), dtype=torch.float64, device=dev)
        for c0 in range(0, n_cal_tok, step):
            c1 = min(c0 + step, n_cal_tok)
            zc = _chunk_z_2d(c0, c1)
            sums64 += zc.to(torch.float64).sum(dim=0)
            del zc
        mu64 = sums64.to("cpu") / float(n_cal_tok)
        return mu64.reshape(1, adapter.num_experts, adapter.d_exp).to(dtype=torch.float32), n_cal_tok

    # Pass 1: Exact global upper-16-bit histogram of non-negative finite float32 bit keys (u32 >> 15)
    hist_hi = torch.zeros((65536,), dtype=torch.int64, device="cpu")
    for c0 in range(0, n_cal_tok, step):
        c1 = min(c0 + step, n_cal_tok)
        zc = _chunk_z_2d(c0, c1)
        u32 = zc.abs().contiguous().view(torch.int32) & 0x7FFFFFFF
        hist_hi += torch.bincount((u32 >> 15).reshape(-1), minlength=65536).to("cpu")
        del zc, u32

    csum_hi = torch.cumsum(hist_hi, dim=0)
    b_hi = int(torch.searchsorted(csum_hi, k_mask, right=False).item())
    n_lt_hi = int(csum_hi[b_hi - 1].item()) if b_hi > 0 else 0
    n_in_hi = int(hist_hi[b_hi].item())
    k_rem_hi = int(k_mask - n_lt_hi)
    assert 1 <= k_rem_hi <= n_in_hi, f"Radix bucket invariant broken: k_rem_hi={k_rem_hi}, n_in_hi={n_in_hi}"

    sums64 = torch.zeros((n_cols,), dtype=torch.float64, device=dev)
    counts64 = torch.zeros((n_cols,), dtype=torch.int64, device=dev)

    # Fast exact 2-pass path: buffer the single boundary bucket (<= 8M elems, ~80 MB CPU RAM)
    # in exact global row-major order and resolve via `_select_exact_k_from_threshold` (100% bit-exact!).
    if n_in_hi <= 8_000_000:
        b_lo_parts: List[torch.Tensor] = []
        b_col_parts: List[torch.Tensor] = []
        b_val_parts: List[torch.Tensor] = []
        for c0 in range(0, n_cal_tok, step):
            c1 = min(c0 + step, n_cal_tok)
            zc = _chunk_z_2d(c0, c1)
            u32 = zc.abs().contiguous().view(torch.int32) & 0x7FFFFFFF
            hi = u32 >> 15
            m_lt = hi < b_hi
            sums64 += (zc.to(torch.float64) * m_lt.to(torch.float64)).sum(dim=0)
            counts64 += m_lt.sum(dim=0, dtype=torch.int64)
            m_eq_hi = hi == b_hi
            if bool(m_eq_hi.any().item()):
                eq_pos = torch.nonzero(m_eq_hi, as_tuple=False)
                b_lo_parts.append((u32[m_eq_hi] & 0x7FFF).to(dtype=torch.int32, device="cpu"))
                b_col_parts.append(eq_pos[:, 1].to(dtype=torch.int64, device="cpu"))
                b_val_parts.append(zc[m_eq_hi].to(dtype=torch.float64, device="cpu"))
                del eq_pos
            del zc, u32, hi, m_lt, m_eq_hi

        b_lo = torch.cat(b_lo_parts, dim=0)
        b_col = torch.cat(b_col_parts, dim=0)
        b_val = torch.cat(b_val_parts, dim=0)
        assert int(b_lo.numel()) == n_in_hi
        tau_lo = torch.kthvalue(b_lo, k_rem_hi).values
        sel_b, _ = _select_exact_k_from_threshold(b_lo, tau_lo, k_rem_hi, tie_seed=int(tie_seed))

        sums64_cpu = sums64.to("cpu")
        counts64_cpu = counts64.to("cpu")
        sel_cols = b_col[sel_b]
        sel_vals = b_val[sel_b]
        sums64_cpu.index_add_(0, sel_cols, sel_vals)
        counts64_cpu.index_add_(0, sel_cols, torch.ones_like(sel_cols, dtype=torch.int64))
        del b_lo, b_col, b_val, sel_b, sel_cols, sel_vals
    else:
        # Exact 3-pass large-bucket fallback (e.g., giant exact-zero mass): O(1) extra memory!
        hist_lo = torch.zeros((32768,), dtype=torch.int64, device="cpu")
        for c0 in range(0, n_cal_tok, step):
            c1 = min(c0 + step, n_cal_tok)
            zc = _chunk_z_2d(c0, c1)
            u32 = zc.abs().contiguous().view(torch.int32) & 0x7FFFFFFF
            hi = u32 >> 15
            m_lt = hi < b_hi
            sums64 += (zc.to(torch.float64) * m_lt.to(torch.float64)).sum(dim=0)
            counts64 += m_lt.sum(dim=0, dtype=torch.int64)
            m_eq_hi = hi == b_hi
            if bool(m_eq_hi.any().item()):
                hist_lo += torch.bincount((u32[m_eq_hi] & 0x7FFF), minlength=32768).to("cpu")
            del zc, u32, hi, m_lt, m_eq_hi

        csum_lo = torch.cumsum(hist_lo, dim=0)
        b_lo_i = int(torch.searchsorted(csum_lo, k_rem_hi, right=False).item())
        n_lt_lo = int(csum_lo[b_lo_i - 1].item()) if b_lo_i > 0 else 0
        n_eq = int(hist_lo[b_lo_i].item())
        rem = int(k_rem_hi - n_lt_lo)
        tau_u32 = int((b_hi << 15) | b_lo_i)

        sel_eq_mask: Optional[torch.Tensor] = None
        lcg_a = 1
        lcg_shift = 0
        if 0 < rem < n_eq:
            if n_eq <= 50_000_000:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(tie_seed))
                sel_eq_mask = torch.zeros((n_eq,), dtype=torch.bool, device="cpu")
                sel_eq_mask[torch.randperm(n_eq, generator=gen)[:rem]] = True
            else:
                lcg_a = _next_coprime_multiplier(n_eq)
                lcg_shift = int(tie_seed) % n_eq

        eq_offset = 0
        for c0 in range(0, n_cal_tok, step):
            c1 = min(c0 + step, n_cal_tok)
            zc = _chunk_z_2d(c0, c1)
            u32 = zc.abs().contiguous().view(torch.int32) & 0x7FFFFFFF
            m_lt_lo = ((u32 >> 15) == b_hi) & ((u32 & 0x7FFF) < b_lo_i)
            if bool(m_lt_lo.any().item()):
                sums64 += (zc.to(torch.float64) * m_lt_lo.to(torch.float64)).sum(dim=0)
                counts64 += m_lt_lo.sum(dim=0, dtype=torch.int64)
            m_eq = u32 == tau_u32
            n_eq_c = int(m_eq.sum().item())
            if n_eq_c > 0:
                if rem >= n_eq:
                    sums64 += (zc.to(torch.float64) * m_eq.to(torch.float64)).sum(dim=0)
                    counts64 += m_eq.sum(dim=0, dtype=torch.int64)
                elif rem > 0:
                    eq_pos = torch.nonzero(m_eq, as_tuple=False)
                    if sel_eq_mask is not None:
                        keep = sel_eq_mask[eq_offset : eq_offset + n_eq_c].to(device=dev)
                    else:
                        ranks = torch.arange(eq_offset, eq_offset + n_eq_c, dtype=torch.int64, device="cpu")
                        keep = (((ranks * lcg_a + lcg_shift) % n_eq) < rem).to(device=dev)
                    if bool(keep.any().item()):
                        sel_cols_c = eq_pos[keep, 1]
                        sel_vals_c = zc[m_eq][keep].to(torch.float64)
                        sums64.index_add_(0, sel_cols_c, sel_vals_c)
                        counts64.index_add_(0, sel_cols_c, torch.ones_like(sel_cols_c, dtype=torch.int64))
                    del eq_pos, keep
                eq_offset += n_eq_c
            del zc, u32, m_lt_lo, m_eq

        sums64_cpu = sums64.to("cpu")
        counts64_cpu = counts64.to("cpu")

    assert int(counts64_cpu.sum().item()) == int(k_mask), (
        f"Streaming exact-k count mismatch: got {int(counts64_cpu.sum().item())} vs k_mask={k_mask}"
    )
    mu64 = torch.where(
        counts64_cpu > 0,
        sums64_cpu / counts64_cpu.clamp_min(1).to(torch.float64),
        torch.zeros_like(sums64_cpu),
    )
    return mu64.reshape(1, adapter.num_experts, adapter.d_exp).to(dtype=torch.float32), n_cal_tok


def compute_router_flip_jaccard(
    base_top_k_idx: torch.Tensor,
    pert_top_k_idx: torch.Tensor,
) -> Dict[str, float]:
    """Compute mean per-token top-k Jaccard similarity and flip rate between two router tensors."""
    b_np = base_top_k_idx.detach().cpu().numpy().reshape(-1, base_top_k_idx.shape[-1])
    p_np = pert_top_k_idx.detach().cpu().numpy().reshape(-1, pert_top_k_idx.shape[-1])
    n = int(b_np.shape[0])
    jacc_sum = 0.0
    exact_match = 0
    for i in range(n):
        sb = set(int(x) for x in b_np[i])
        sp = set(int(x) for x in p_np[i])
        inter = len(sb & sp)
        union = len(sb | sp)
        jacc_sum += float(inter / max(union, 1))
        if sb == sp:
            exact_match += 1
    mean_j = float(jacc_sum / max(n, 1))
    return {
        "mean_topk_jaccard": mean_j,
        "mean_router_flip_rate": float(1.0 - mean_j),
        "exact_set_match_frac": float(exact_match / max(n, 1)),
        "n_tokens": n,
    }


@torch.inference_mode()
def measure_downstream_router_jaccards(
    adapter: UnifiedMoEAdapter,
    eval_ids: torch.Tensor,
    base_routers_by_layer: Dict[int, torch.Tensor],
    delta_post_by_layer: Dict[int, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Run perturbed forward pass and compute downstream top-k router-flip Jaccard across all later MoE layers."""
    min_hook = min(delta_post_by_layer.keys())
    watch_layers = [l for l in range(min_hook + 1, adapter.n_layers) if l in base_routers_by_layer]
    if not watch_layers:
        return {}
    fwd_params = inspect.signature(adapter.model.forward).parameters
    fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in fwd_params else {}
    pert_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in watch_layers}

    for start in range(0, int(eval_ids.shape[0]), int(batch_size)):
        end = min(start + int(batch_size), int(eval_ids.shape[0]))
        b_ids = eval_ids[start:end].to(device)
        handles = []
        for lyr, dp in delta_post_by_layer.items():
            dp_b = dp[start:end].to(device=device, dtype=torch.float32)

            def _mk_inj(d_loc: torch.Tensor):
                def _h(_m, _inp, out):
                    is_t = isinstance(out, tuple)
                    h = out[0] if is_t else out
                    hm = h.clone()
                    hm[:, :-1, :] = h[:, :-1, :].to(torch.float32) + d_loc
                    hm = hm.to(dtype=h.dtype)
                    return (hm,) + out[1:] if is_t else hm
                return _h
            handles.append(adapter.layers[lyr].register_forward_hook(_mk_inj(dp_b)))

        cap_r: Dict[int, torch.Tensor] = {}
        for wl in watch_layers:
            def _mk_cap(wk: int):
                def _h(_m, inp):
                    h_s = inp[0][:, :-1, :].detach().to(torch.float32)
                    _, idx = adapter.route_fp32(wk, h_s)
                    cap_r[wk] = idx.reshape(h_s.shape[0], h_s.shape[1], adapter.top_k).cpu()
                return _h
            handles.append(adapter.layers[wl].mlp.register_forward_pre_hook(_mk_cap(wl)))

        try:
            _forward_tower_skip_lm_head(adapter.tower, adapter.model, b_ids)
        finally:
            for h in handles:
                h.remove()

        for wl in watch_layers:
            pert_chunks[wl].append(cap_r[wl])

    out: Dict[str, Dict[str, float]] = {}
    for wl in watch_layers:
        pert_idx = torch.cat(pert_chunks[wl], dim=0)
        out[str(wl)] = compute_router_flip_jaccard(base_routers_by_layer[wl], pert_idx)
    return out


def run_moe_curvature_mechanism_eval(
    model: nn.Module,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    *,
    model_key: str,
    layers: Sequence[int],
    device: torch.device,
    q_active: float = DEFAULT_Q,
    q_global_secondary: float = DEFAULT_Q_GLOBAL_SECONDARY,
    k_rot: int = DEFAULT_K_ROTATIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_tokens_per_expert: int = DEFAULT_MIN_TOKENS_PER_EXPERT,
    seed: int = DEFAULT_SEED,
    modes: Sequence[str] = ("zero", "cond_mean"),
    force_full_pass: bool = False,
    run_fwht_parity: bool = False,
    n_signflip_seeds: int = DEFAULT_SIGNFLIP_SEEDS,
    n_single_tokens: int = DEFAULT_SINGLE_TOK_COUNT,
) -> Dict[str, Any]:
    """Run full MoE evaluation on `OLMoE-1B-7B` or `Qwen1.5-MoE-A2.7B`.

    Includes:
      - Gate-0 decomposed vs native `SparseMoeBlock` parity (`max_abs < 1e-5`)
      - Standalone `InterleavedKronRademacher` validation at exact `(E, d_exp)`
      - Calibration coverage gate (`min_tokens_per_expert >= 200`, excluding under-populated experts)
      - Explicit `q_global=0.922` ZeroNativeWriteError diagnostic verification on `top-4/60`
      - 1L isolation: Routed-Only (`IE_haar` + `LW_active_kron` + secondary `q_global=0.980`
        + optional `LW_fwht` parity on OLMoE) AND Shared-Only (`Haar` when `has_shared_expert`),
        with Global & PerTok WriteEM, quadratic plateau, cross-token checks, 7 controls,
        and downstream router-flip Jaccard.
      - 4L simultaneous (`other_branch_mode="unchanged_weights_live_recompute"`) for
        Routed-Only and Shared-Only + downstream router-flip Jaccard.
    """
    enforce_pure_fp32_no_tf32()
    adapter = UnifiedMoEAdapter(model)
    layers_list = sorted(int(l) for l in layers)
    n_eval = int(eval_ids.shape[0])
    scored_len = int(eval_ids.shape[1] - 1)

    _log(f"[{model_key}] Validating InterleavedKronRademacher at ({adapter.num_experts}, {adapter.d_exp}) ...")
    kron_val = validate_interleaved_kron_rademacher(
        num_experts=adapter.num_experts,
        d_exp=adapter.d_exp,
        seed=seed,
        compare_dense_haar_small=True,
        device=device,
    )
    assert kron_val["all_passed"], f"InterleavedKronRademacher validation FAILED: {kron_val}"

    _log(f"[{model_key}] Capturing cal h_in ({cal_ids.numel()} tokens) across layers={layers_list} ...")
    h_cal_by_layer = _capture_moe_cal_h_in(adapter, cal_ids, layers_list, batch_size, device)

    _log(f"[{model_key}] Building PostNormSuffixContext on N_eval={n_eval}, T={eval_ids.shape[1]} ...")
    ctx = PostNormSuffixContext(
        model=model,
        layers_all=adapter.layers,
        final_norm=adapter.final_norm,
        lm_head=adapter.lm_head,
        target_layers=layers_list,
        eval_ids=eval_ids,
        batch_size=batch_size,
        device=device,
        down_proj_fn=None,
        post_norm_fn=adapter.post_mlp_norm,
        force_full_pass=force_full_pass,
    )

    # Gate-0 MoE block parity across all probe layers (batch 0)
    block_parity_reports: Dict[str, Any] = {}
    for lyr in layers_list:
        h_test = ctx.h_in_mlp_cpu[lyr][: min(2, n_eval)].to(device)
        block_parity_reports[str(lyr)] = adapter.verify_block_parity(lyr, h_test, rel_tol=1e-5, max_abs_tol=1e-4)

    # Capture baseline top-k router indices across ALL layers for downstream Jaccard tracking
    base_routers_by_layer: Dict[int, torch.Tensor] = {}
    fwd_params = inspect.signature(model.forward).parameters
    fwd_kwargs: Dict[str, Any] = {"use_cache": False} if "use_cache" in fwd_params else {}
    with torch.inference_mode():
        r_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in range(adapter.n_layers)}
        for start in range(0, n_eval, batch_size):
            end = min(start + batch_size, n_eval)
            b_ids = eval_ids[start:end].to(device)
            cap_r: Dict[int, torch.Tensor] = {}
            handles = []
            for al in range(adapter.n_layers):
                def _mk_r(ak: int):
                    def _h(_m, inp):
                        h_s = inp[0][:, :-1, :].detach().to(torch.float32)
                        _, idx = adapter.route_fp32(ak, h_s)
                        cap_r[ak] = idx.reshape(h_s.shape[0], h_s.shape[1], adapter.top_k).cpu()
                    return _h
                handles.append(adapter.layers[al].mlp.register_forward_pre_hook(_mk_r(al)))
            try:
                _forward_tower_skip_lm_head(adapter.tower, model, b_ids)
            finally:
                for h in handles:
                    h.remove()
            for al in range(adapter.n_layers):
                r_chunks[al].append(cap_r[al])
        for al in range(adapter.n_layers):
            base_routers_by_layer[al] = torch.cat(r_chunks[al], dim=0)

    def _build_moe_rot_op(
        branch_name: str,
        lyr: int,
        rot_k: int,
        *,
        use_fwht: bool = False,
        q_mode: Literal["active", "global_secondary"] = "active",
    ) -> Any:
        if branch_name == "routed_IE_haar":
            return [
                generate_haar_orthogonal_fp64_to_fp32(
                    adapter.d_exp,
                    seed=derive_seed("v7_moe_ie_haar", model_key, lyr, rot_k, e, seed),
                    device=device,
                )[0]
                for e in range(adapter.num_experts)
            ]
        if branch_name == "shared_only_haar":
            return generate_haar_orthogonal_fp64_to_fp32(
                adapter.d_shared,
                seed=derive_seed("v7_sh_haar", model_key, lyr, rot_k, seed),
                device=device,
            )[0]
        r_seed = derive_seed("v7_lw_op", model_key, lyr, rot_k, use_fwht, q_mode, seed)
        if use_fwht:
            return RandomizedFWHT3Stage(adapter.d_total, seed=r_seed, device=device)
        return InterleavedKronRademacher(adapter.num_experts, adapter.d_exp, seed=r_seed, device=device)

    # Helper: compute Routed IE_haar, LW_active_kron, LW_fwht, or Shared Haar deltas at a layer
    def _compute_routed_ie_bundle(
        lyr: int, mode: str, h_eval_s: torch.Tensor, h_cal_s: torch.Tensor,
        w_cache: List[Dict[str, torch.Tensor]],
        *,
        compute_native: bool = True,
        compute_rotations: bool = True,
        rot_k_indices: Optional[Sequence[int]] = None,
        prebuilt_ops: Optional[Dict[int, Any]] = None,
    ) -> Dict[str, Any]:
        a_eval, tk_w_eval, tk_eval = compute_moe_active_activations(adapter, lyr, h_eval_s, w_cache)
        m_eval_nat, _, frac_nat, _ = build_exact_rank_mask(
            a_eval.abs(), q=q_active, tie_seed=derive_seed("v7_moe_ie_nat", model_key, lyr, seed)
        )
        mu_exp: Optional[torch.Tensor] = None
        excl_exp: Optional[torch.Tensor] = None
        cal_cov: Optional[Dict[str, Any]] = None
        a_cal_cached: Optional[torch.Tensor] = None
        tk_cal_cached: Optional[torch.Tensor] = None
        if mode == "cond_mean":
            a_cal_cached, _, tk_cal_cached = compute_moe_active_activations(adapter, lyr, h_cal_s, w_cache)
            if compute_native:
                mc, _, _, _ = build_exact_rank_mask(
                    a_cal_cached.abs(), q=q_active, tie_seed=derive_seed("v7_moe_ie_cal", model_key, lyr, seed)
                )
                mu_exp, excl_exp, cal_cov = calibrate_moe_ie_means_with_coverage_gate(
                    a_cal_cached, mc, tk_cal_cached, adapter.num_experts, min_tokens_per_expert=min_tokens_per_expert
                )
                del mc

        dy_nat: Optional[torch.Tensor] = None
        dy_tail: Optional[torch.Tensor] = None
        if compute_native:
            if mode == "zero":
                da_nat = torch.where(m_eval_nat, -a_eval, torch.zeros_like(a_eval))
            else:
                assert mu_exp is not None and excl_exp is not None
                mu_tok = mu_exp[tk_eval]
                valid_tok = (~excl_exp[tk_eval]).unsqueeze(-1)
                da_nat = torch.where(m_eval_nat & valid_tok, mu_tok - a_eval, torch.zeros_like(a_eval))
                if cal_cov is not None:
                    cal_cov["effective_perturbed_frac"] = float((m_eval_nat & valid_tok).to(torch.float64).mean().item())
            da_tail = torch.where(~m_eval_nat, -a_eval, torch.zeros_like(a_eval))
            dy_nat = _moe_summed_write_from_active_delta(da_nat, tk_eval, w_cache, n_eval, scored_len)
            dy_tail = _moe_summed_write_from_active_delta(da_tail, tk_eval, w_cache, n_eval, scored_len)
            del da_nat, da_tail

        # Rotated IE_haar (per-expert O(d_exp) Haar)
        dy_rot_raw_list: List[torch.Tensor] = []
        k_list = (
            list(rot_k_indices)
            if rot_k_indices is not None
            else (list(range(int(k_rot))) if compute_rotations else [])
        )
        for rot_k in k_list:
            owned_op = (prebuilt_ops is None) or (rot_k not in prebuilt_ops)
            r_mats = (
                _build_moe_rot_op("routed_IE_haar", lyr, rot_k)
                if owned_op
                else prebuilt_ops[rot_k]
            )
            z_eval = torch.empty_like(a_eval)
            for e in range(adapter.num_experts):
                hit = tk_eval == e
                if bool(hit.any().item()):
                    z_eval[hit] = torch.matmul(a_eval[hit], r_mats[e].t())

            mu_exp_r: Optional[torch.Tensor] = None
            excl_r: Optional[torch.Tensor] = None
            if mode == "cond_mean":
                assert a_cal_cached is not None and tk_cal_cached is not None
                z_cal = torch.empty_like(a_cal_cached)
                for e in range(adapter.num_experts):
                    hit = tk_cal_cached == e
                    if bool(hit.any().item()):
                        z_cal[hit] = torch.matmul(a_cal_cached[hit], r_mats[e].t())
                mc_r, _, _, _ = build_exact_rank_mask(
                    z_cal.abs(), q=q_active, tie_seed=derive_seed("v7_moe_ie_cal_r", model_key, lyr, rot_k, seed)
                )
                mu_exp_r, excl_r, _ = calibrate_moe_ie_means_with_coverage_gate(
                    z_cal, mc_r, tk_cal_cached, adapter.num_experts, min_tokens_per_expert=min_tokens_per_expert
                )
                del z_cal, mc_r

            me_r, _, frac_r, _ = build_exact_rank_mask(
                z_eval.abs(), q=q_active, tie_seed=derive_seed("v7_moe_ie_eval_r", model_key, lyr, rot_k, seed)
            )
            assert abs(frac_r - frac_nat) == 0.0
            if mode == "zero":
                dz_r = torch.where(me_r, -z_eval, torch.zeros_like(z_eval))
            else:
                assert mu_exp_r is not None and excl_r is not None
                mu_tok_r = mu_exp_r[tk_eval]
                valid_tok_r = (~excl_r[tk_eval]).unsqueeze(-1)
                dz_r = torch.where(me_r & valid_tok_r, mu_tok_r - z_eval, torch.zeros_like(z_eval))

            da_r = torch.empty_like(dz_r)
            for e in range(adapter.num_experts):
                hit = tk_eval == e
                if bool(hit.any().item()):
                    da_r[hit] = torch.matmul(dz_r[hit], r_mats[e])
            dy_r = _moe_summed_write_from_active_delta(da_r, tk_eval, w_cache, n_eval, scored_len)
            dy_rot_raw_list.append(dy_r.cpu())
            if owned_op:
                del r_mats
            del z_eval, me_r, dz_r, da_r, dy_r

        del a_eval, m_eval_nat, a_cal_cached, tk_cal_cached
        return {
            "dy_nat": dy_nat,
            "dy_tail": dy_tail,
            "dy_rot_raw_cpu_list": dy_rot_raw_list,
            "actual_frac": float(frac_nat),
            "cal_coverage": cal_cov,
            "tk_w_eval": tk_w_eval,
            "tk_idx_eval": tk_eval,
        }

    def _compute_routed_lw_bundle(
        lyr: int, mode: str, h_eval_s: torch.Tensor, h_cal_s: torch.Tensor,
        w_cache: List[Dict[str, torch.Tensor]],
        *,
        use_fwht: bool = False,
        q_mode: Literal["active", "global_secondary"] = "active",
        compute_native: bool = True,
        compute_rotations: bool = True,
        rot_k_indices: Optional[Sequence[int]] = None,
        prebuilt_ops: Optional[Dict[int, Any]] = None,
    ) -> Dict[str, Any]:
        """Active-support `LW_active_kron` (or `LW_fwht` / secondary `q_global=0.980`).

        Honors full `h_cal_s` calibration budget via O(E*d) streaming AND enforces the exact
        same `eligible_expert_mask` (`count >= min_tokens_per_expert`) on BOTH native AND rotated
        inverse/write paths so excluded experts have identically zero write in both arms.
        """
        a_eval_act, tk_w_eval, tk_eval = compute_moe_active_activations(adapter, lyr, h_eval_s, w_cache)
        n_tok = int(a_eval_act.shape[0])

        if q_mode == "active":
            m_nat_act, _, frac_act, _ = build_exact_rank_mask(
                a_eval_act.abs(), q=q_active, tie_seed=derive_seed("v7_lw_act_nat", model_key, lyr, seed)
            )
            k_active_ablate = int(m_nat_act.sum().item())
            k_surviving = int(a_eval_act.numel()) - k_active_ablate
            q_rot_eff = float(1.0 - float(k_surviving) / float(n_tok * adapter.num_experts * adapter.d_exp))
            q_act_for_cal = q_active
        else:
            q_rot_eff = float(q_global_secondary)
            struct_zero_frac_loc = 1.0 - float(adapter.top_k) / float(adapter.num_experts)
            if q_rot_eff <= struct_zero_frac_loc + 1e-9:
                raise ZeroNativeWriteError(
                    f"Global q={q_rot_eff} <= structural zero frac {struct_zero_frac_loc:.4f}"
                )
            q_act_equiv = (q_rot_eff - struct_zero_frac_loc) / (float(adapter.top_k) / float(adapter.num_experts))
            m_nat_act, _, frac_act, _ = build_exact_rank_mask(
                a_eval_act.abs(), q=q_act_equiv, tie_seed=derive_seed("v7_lw_glob_nat", model_key, lyr, seed)
            )
            q_act_for_cal = q_act_equiv

        mu_exp: Optional[torch.Tensor] = None
        excl_exp: Optional[torch.Tensor] = None
        cal_cov: Optional[Dict[str, Any]] = None
        if mode == "cond_mean":
            a_cal_act, _, tk_cal = compute_moe_active_activations(adapter, lyr, h_cal_s, w_cache)
            mc_act, _, _, _ = build_exact_rank_mask(
                a_cal_act.abs(), q=q_act_for_cal,
                tie_seed=derive_seed("v7_lw_cal", model_key, lyr, q_mode, seed),
            )
            mu_exp, excl_exp, cal_cov = calibrate_moe_ie_means_with_coverage_gate(
                a_cal_act, mc_act, tk_cal, adapter.num_experts, min_tokens_per_expert=min_tokens_per_expert
            )
            del a_cal_act, mc_act, tk_cal

        dy_nat: Optional[torch.Tensor] = None
        dy_tail: Optional[torch.Tensor] = None
        if compute_native:
            if mode == "zero":
                da_nat_act = torch.where(m_nat_act, -a_eval_act, torch.zeros_like(a_eval_act))
                da_tail_act = torch.where(~m_nat_act, -a_eval_act, torch.zeros_like(a_eval_act))
            else:
                assert mu_exp is not None and excl_exp is not None
                mu_tok = mu_exp[tk_eval]
                valid_tok = (~excl_exp[tk_eval]).unsqueeze(-1)
                da_nat_act = torch.where(m_nat_act & valid_tok, mu_tok - a_eval_act, torch.zeros_like(a_eval_act))
                da_tail_act = torch.where((~m_nat_act) & valid_tok, -a_eval_act, torch.zeros_like(a_eval_act))
                if cal_cov is not None:
                    cal_cov["effective_perturbed_frac"] = float((m_nat_act & valid_tok).to(torch.float64).mean().item())
            dy_nat = _moe_summed_write_from_active_delta(da_nat_act, tk_eval, w_cache, n_eval, scored_len)
            dy_tail = _moe_summed_write_from_active_delta(da_tail_act, tk_eval, w_cache, n_eval, scored_len)
            del da_nat_act, da_tail_act

        k_list = (
            list(rot_k_indices)
            if rot_k_indices is not None
            else (list(range(int(k_rot))) if compute_rotations else [])
        )
        dy_rot_raw_list: List[torch.Tensor] = []
        n_cal_tokens_rot_lw: Optional[int] = None
        da_rot_excluded_norm_max: float = 0.0

        if k_list:
            # Scatter active coords into CPU full `[N_tok, E, d_exp]` tensor (zero GPU OOM!)
            a_full_cpu = torch.zeros((n_tok, adapter.num_experts, adapter.d_exp), dtype=torch.float32, device="cpu")
            tk_cpu = tk_eval.cpu()
            a_act_cpu = a_eval_act.cpu()
            row_idx = torch.arange(n_tok).unsqueeze(1).expand_as(tk_cpu)
            a_full_cpu[row_idx, tk_cpu, :] = a_act_cpu
            del a_act_cpu, tk_cpu, row_idx
            excl_exp_cpu = excl_exp.cpu() if excl_exp is not None else None
            has_excl = bool(excl_exp_cpu is not None and excl_exp_cpu.any().item())
            if mode == "cond_mean" and has_excl and excl_exp_cpu is not None:
                a_full_cpu[:, excl_exp_cpu, :] = 0.0
            elig_mask = (~excl_exp) if (mode == "cond_mean" and excl_exp is not None) else None

            for rot_k in k_list:
                owned_op = (prebuilt_ops is None) or (rot_k not in prebuilt_ops)
                rot_op = (
                    _build_moe_rot_op("routed_LW", lyr, rot_k, use_fwht=use_fwht, q_mode=q_mode)
                    if owned_op
                    else prebuilt_ops[rot_k]
                )

                # Compute rotated LW conditional mean FIRST (before allocating z_full_cpu, saving ~5 GB RAM!)
                mu_lw_r: Optional[torch.Tensor] = None
                if mode == "cond_mean":
                    mu_lw_r, n_cal_tokens_rot_lw = stream_rotated_lw_cond_means_fp32(
                        adapter=adapter,
                        layer=lyr,
                        h_cal_s=h_cal_s,
                        w_cache=w_cache,
                        rot_op=rot_op,
                        use_fwht=use_fwht,
                        q_rot_eff=q_rot_eff,
                        tie_seed=derive_seed("v7_lw_cal_r", model_key, lyr, rot_k, q_mode, seed),
                        excl_exp=excl_exp,
                        cal_chunk_tokens=256 if adapter.d_total > 65536 else 512,
                    )

                if use_fwht:
                    z_full_cpu = rot_op.forward_chunked(
                        a_full_cpu.reshape(n_tok, adapter.d_total), chunk_size=512
                    ).reshape(n_tok, adapter.num_experts, adapter.d_exp)
                else:
                    z_full_cpu = rot_op.forward_chunked(a_full_cpu, chunk_size=512)

                me_lw, _, _, _ = build_exact_rank_mask(
                    z_full_cpu.abs(), q=q_rot_eff,
                    tie_seed=derive_seed("v7_lw_eval_r", model_key, lyr, rot_k, q_mode, seed),
                )
                if mode == "zero":
                    dz_full_cpu = torch.where(me_lw, -z_full_cpu, torch.zeros_like(z_full_cpu))
                else:
                    assert mu_lw_r is not None
                    dz_full_cpu = torch.where(me_lw, mu_lw_r - z_full_cpu, torch.zeros_like(z_full_cpu))
                del z_full_cpu, me_lw, mu_lw_r

                if use_fwht:
                    da_full_cpu = rot_op.inverse_chunked(
                        dz_full_cpu.reshape(n_tok, adapter.d_total), chunk_size=512
                    ).reshape(n_tok, adapter.num_experts, adapter.d_exp)
                else:
                    da_full_cpu = rot_op.inverse_chunked(dz_full_cpu, chunk_size=512)
                del dz_full_cpu
                if owned_op:
                    del rot_op

                # Enforce identical eligible-expert support on rotated inverse & write path!
                if mode == "cond_mean" and has_excl and excl_exp_cpu is not None:
                    da_full_cpu[:, excl_exp_cpu, :] = 0.0
                    excl_norm = float(torch.linalg.norm(da_full_cpu[:, excl_exp_cpu, :].to(torch.float64)).item())
                    da_rot_excluded_norm_max = max(da_rot_excluded_norm_max, excl_norm)

                dy_r = _moe_summed_write_from_full_delta_chunked(
                    da_full_cpu,
                    w_cache,
                    n_eval,
                    scored_len,
                    device=device,
                    chunk_size=512,
                    eligible_expert_mask=elig_mask,
                )
                dy_rot_raw_list.append(dy_r.cpu())
                del da_full_cpu, dy_r
                _clear_torch_memory()
            del a_full_cpu

        del a_eval_act, m_nat_act
        if cal_cov is not None and n_cal_tokens_rot_lw is not None:
            cal_cov["n_cal_tokens_rot_lw"] = int(n_cal_tokens_rot_lw)
            cal_cov["da_rot_excluded_norm_max"] = float(da_rot_excluded_norm_max)
        return {
            "dy_nat": dy_nat,
            "dy_tail": dy_tail,
            "dy_rot_raw_cpu_list": dy_rot_raw_list,
            "q_active_used": float(frac_act),
            "q_rot_effective_global": float(q_rot_eff),
            "cal_coverage": cal_cov,
            "tk_w_eval": tk_w_eval,
            "tk_idx_eval": tk_eval,
        }

    def _compute_shared_haar_bundle(
        lyr: int, mode: str, h_eval_s: torch.Tensor, h_cal_s: torch.Tensor,
        *,
        compute_native: bool = True,
        compute_rotations: bool = True,
        rot_k_indices: Optional[Sequence[int]] = None,
        prebuilt_ops: Optional[Dict[int, Any]] = None,
    ) -> Dict[str, Any]:
        """Shared-Only `O(d_shared)` Haar rotation with sigmoid gate applied EXACTLY ONCE after `W_down`."""
        sw = adapter.get_shared_weights_fp32(lyr, device)
        he_flat = h_eval_s.reshape(-1, adapter.d_model).to(torch.float32)
        a_sh_eval = (F.silu(F.linear(he_flat, sw["W_g"])) * F.linear(he_flat, sw["W_u"])).reshape(
            n_eval, scored_len, adapter.d_shared
        )
        sg_eval = torch.sigmoid(F.linear(he_flat, sw["W_sgate"])).reshape(n_eval, scored_len, 1)

        a_sh_cal_cached: Optional[torch.Tensor] = None
        mu_sh: Optional[torch.Tensor] = None
        if mode == "cond_mean":
            hc_flat = h_cal_s.reshape(-1, adapter.d_model).to(torch.float32)
            a_sh_cal_cached = F.silu(F.linear(hc_flat, sw["W_g"])) * F.linear(hc_flat, sw["W_u"])
            if compute_native:
                mc_sh, _, _, _ = build_exact_rank_mask(
                    a_sh_cal_cached.abs(), q=q_active, tie_seed=derive_seed("v7_sh_cal", model_key, lyr, seed)
                )
                mu_sh, _ = compute_cond_bulk_mean_fp32(a_sh_cal_cached.unsqueeze(0), mc_sh.unsqueeze(0))
                del mc_sh

        m_sh, _, frac_sh, _ = build_exact_rank_mask(
            a_sh_eval.abs(), q=q_active, tie_seed=derive_seed("v7_sh_eval", model_key, lyr, seed)
        )
        dy_nat: Optional[torch.Tensor] = None
        dy_tail: Optional[torch.Tensor] = None
        if compute_native:
            da_nat = build_mode_delta_coord(a_sh_eval, m_sh, mode, mu_sh)
            da_tail = torch.where(~m_sh, -a_sh_eval, torch.zeros_like(a_sh_eval))
            # Apply sigmoid gate EXACTLY ONCE after W_down
            dy_nat = sg_eval * F.linear(da_nat, sw["W_down"])
            dy_tail = sg_eval * F.linear(da_tail, sw["W_down"])
            del da_nat, da_tail

        k_list = (
            list(rot_k_indices)
            if rot_k_indices is not None
            else (list(range(int(k_rot))) if compute_rotations else [])
        )
        dy_rot_raw_list: List[torch.Tensor] = []
        for rot_k in k_list:
            owned_op = (prebuilt_ops is None) or (rot_k not in prebuilt_ops)
            r_mat = (
                _build_moe_rot_op("shared_only_haar", lyr, rot_k)
                if owned_op
                else prebuilt_ops[rot_k]
            )
            mu_sh_r: Optional[torch.Tensor] = None
            if mode == "cond_mean":
                assert a_sh_cal_cached is not None
                z_sh_cal = torch.matmul(a_sh_cal_cached, r_mat.t())
                mc_r, _, _, _ = build_exact_rank_mask(
                    z_sh_cal.abs(), q=q_active, tie_seed=derive_seed("v7_sh_cal_r", model_key, lyr, rot_k, seed)
                )
                mu_sh_r, _ = compute_cond_bulk_mean_fp32(z_sh_cal.unsqueeze(0), mc_r.unsqueeze(0))
                del z_sh_cal, mc_r

            z_eval = torch.matmul(a_sh_eval, r_mat.t())
            me_r, _, frac_r, _ = build_exact_rank_mask(
                z_eval.abs(), q=q_active, tie_seed=derive_seed("v7_sh_eval_r", model_key, lyr, rot_k, seed)
            )
            assert abs(frac_r - frac_sh) == 0.0
            dz_r = build_mode_delta_coord(z_eval, me_r, mode, mu_sh_r)
            da_r = torch.matmul(dz_r, r_mat)
            dy_r = sg_eval * F.linear(da_r, sw["W_down"])
            dy_rot_raw_list.append(dy_r.cpu())
            if owned_op:
                del r_mat
            del z_eval, me_r, dz_r, da_r, dy_r

        del a_sh_eval, sg_eval, m_sh, a_sh_cal_cached
        return {
            "dy_nat": dy_nat,
            "dy_tail": dy_tail,
            "dy_rot_raw_cpu_list": dy_rot_raw_list,
            "actual_frac": float(frac_sh),
            "w_down_shared": sw["W_down"],
        }

    # --- Helper: Evaluate Global + PerTok WriteEM + Full B1 Diagnostics for any branch delta bundle ---
    def _score_moe_branch_1l(
        *,
        lyr: int,
        branch_name: str,
        mode: str,
        dy_nat: torch.Tensor,
        dy_rot_raw_cpu_list: List[torch.Tensor],
        dy_tail: Optional[torch.Tensor],
        w_down_eff: Optional[torch.Tensor],
        w_down_pushforward_fn: Optional[Callable[[int], torch.Tensor]] = None,
        run_full_b1: bool,
    ) -> Tuple[Dict[str, Any], torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        post_norm = adapter.post_mlp_norm(lyr)
        is_id_norm, gamma64, eps_n = extract_post_rmsnorm_params(post_norm, adapter.d_model, device)
        y_pre_s = ctx.y_pre_norm_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        y_post_s = ctx.y_post_norm_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        # Actual residual stream at post-norm injection site
        x_resid_s = ctx.h_after_L_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)

        dp_nat = apply_post_rmsnorm_fp32(y_pre_s + dy_nat, post_norm) - y_post_s
        dp_tail = (
            apply_post_rmsnorm_fp32(y_pre_s + dy_tail, post_norm) - y_post_s
            if dy_tail is not None
            else None
        )
        if lyr not in ctx.parity_reports:
            ctx.verify_suffix_parity(lyr, dp_nat)

        e_post_nat_tok = torch.sum(dp_nat.to(torch.float64) ** 2, dim=-1).cpu().numpy()
        e_post_nat = float(np.sum(e_post_nat_tok))
        kl_nat_100 = ctx.eval_delta_post_kl(lyr, dp_nat)
        check_native_write_nonzero(e_post_nat, kl_nat_100, label=f"{model_key}:L{lyr}:{branch_name}:{mode}:nat")

        dp_rot_g_list: List[torch.Tensor] = []
        dp_rot_pt_list: List[torch.Tensor] = []
        rot_meta: List[Dict[str, Any]] = []
        all_g_valid = True
        all_pt_valid = True

        for rot_k, dy_r_cpu in enumerate(dy_rot_raw_cpu_list):
            dy_r = dy_r_cpu.to(device)
            sc_r = compute_6scalars_from_y_dy(y_pre_s, dy_r, gamma64, is_id_norm)
            sol_g = solve_global_postnorm_scale(sc_r, e_post_nat, adapter.d_model, eps_n, is_id_norm)
            pt_sc, pt_meta = solve_pertok_postnorm_scales(sc_r, e_post_nat_tok, adapter.d_model, eps_n, is_id_norm)
            all_g_valid = all_g_valid and bool(sol_g["valid_match"])
            all_pt_valid = all_pt_valid and bool(pt_meta["valid_match"])

            dp_g = apply_post_rmsnorm_fp32(y_pre_s + dy_r * float(sol_g["scale"]), post_norm) - y_post_s
            pt_t = torch.as_tensor(pt_sc, dtype=torch.float32, device=device).unsqueeze(-1)
            dp_pt = apply_post_rmsnorm_fp32(y_pre_s + dy_r * pt_t, post_norm) - y_post_s
            dp_rot_g_list.append(dp_g.cpu())
            dp_rot_pt_list.append(dp_pt.cpu())
            rot_meta.append({"rot_k": int(rot_k), "global_solver": sol_g, "pertok_meta": pt_meta})
            del dy_r, pt_t, dp_g, dp_pt

        def _ev_fn(dp_in: torch.Tensor) -> float:
            return ctx.eval_delta_post_kl(lyr, dp_in)

        def _ev_seq0_fn(dp_s0: torch.Tensor) -> float:
            return ctx.eval_delta_post_kl_seq0(lyr, dp_s0)

        # Always run alpha=0.05..1.00 quadratic plateau on native + ALL K rotations (Global AND PerTok)!
        # Reuse exact 0.10 & 1.00 evaluations directly for RoM (zero duplicate forward passes!).
        plateau_nat = run_quadratic_plateau_gate(
            _ev_fn,
            dp_nat,
            jvp_fisher_fn=(lambda d: ctx.eval_jvp_fisher(lyr, d)) if run_full_b1 else None,
            label=f"{model_key}_L{lyr}_{branch_name}_{mode}_nat",
        )
        plateau_rot_g_list: List[Dict[str, Any]] = []
        plateau_rot_pt_list: List[Dict[str, Any]] = []
        for k_i in range(len(dp_rot_pt_list)):
            dg_dev = dp_rot_g_list[k_i].to(device)
            dp_dev = dp_rot_pt_list[k_i].to(device)
            plateau_rot_g_list.append(
                run_quadratic_plateau_gate(
                    _ev_fn,
                    dg_dev,
                    label=f"{model_key}_L{lyr}_{branch_name}_{mode}_rot{k_i}_global",
                )
            )
            plateau_rot_pt_list.append(
                run_quadratic_plateau_gate(
                    _ev_fn,
                    dp_dev,
                    label=f"{model_key}_L{lyr}_{branch_name}_{mode}_rot{k_i}_pertok",
                )
            )
            del dg_dev, dp_dev
        plateau_rot = summarize_rotated_plateau_gates(
            plateau_rot_g_list,
            plateau_rot_pt_list,
            label=f"{model_key}_L{lyr}_{branch_name}_{mode}_rot_all",
        )

        kl_nat_010 = float(plateau_nat["per_alpha"]["0.10"]["kl"])
        kl_rg_010 = [float(g["per_alpha"]["0.10"]["kl"]) for g in plateau_rot_g_list]
        kl_rp_010 = [float(g["per_alpha"]["0.10"]["kl"]) for g in plateau_rot_pt_list]
        kl_rg_100 = [float(g["per_alpha"]["1.00"]["kl"]) for g in plateau_rot_g_list]
        kl_rp_100 = [float(g["per_alpha"]["1.00"]["kl"]) for g in plateau_rot_pt_list]

        rom_010 = compute_per_layer_rom_factorization(
            kl_nat_010, float(np.mean(kl_rg_010)), float(np.mean(kl_rp_010)),
            valid_global=all_g_valid, valid_pertok=all_pt_valid,
            layer_label=f"{model_key}_L{lyr}_{branch_name}_{mode}_a0.10",
        )
        rom_100 = compute_per_layer_rom_factorization(
            kl_nat_100, float(np.mean(kl_rg_100)), float(np.mean(kl_rp_100)),
            valid_global=all_g_valid, valid_pertok=all_pt_valid,
            layer_label=f"{model_key}_L{lyr}_{branch_name}_{mode}_a1.00",
        )

        dp_r0_pt = dp_rot_pt_list[0].to(device)

        rec: Dict[str, Any] = {
            "branch": branch_name,
            "mode": mode,
            "E_post_nat": e_post_nat,
            "kl_nat_010": kl_nat_010,
            "kl_nat_100": kl_nat_100,
            "kl_rot_global_010": kl_rg_010,
            "kl_rot_pertok_010": kl_rp_010,
            "kl_rot_global_100": kl_rg_100,
            "kl_rot_pertok_100": kl_rp_100,
            "rotations": rot_meta,
            "rom_factorization_010": rom_010,
            "rom_factorization_100": rom_100,
            "plateau_nat": plateau_nat,
            "plateau_rot": plateau_rot,
        }

        if run_full_b1:
            ct_nat = run_cross_token_coherence_battery(
                _ev_fn, dp_nat, seed=seed, n_signflip_seeds=n_signflip_seeds,
                n_single_tokens=n_single_tokens, eval_seq0_fn=_ev_seq0_fn,
                label=f"{model_key}_L{lyr}_{branch_name}_{mode}_nat",
            )
            ct_rot = run_cross_token_coherence_battery(
                _ev_fn, dp_r0_pt, seed=seed, n_signflip_seeds=n_signflip_seeds,
                n_single_tokens=n_single_tokens, eval_seq0_fn=_ev_seq0_fn,
                label=f"{model_key}_L{lyr}_{branch_name}_{mode}_rot0",
            )
            controls = eval_seven_controls(
                _ev_fn,
                delta_post_nat=dp_nat,
                delta_post_rot_pertok=dp_r0_pt,
                x_resid=x_resid_s,
                y_mlp_post=y_post_s,
                w_down_eff=w_down_eff,
                w_down_pushforward_fn=w_down_pushforward_fn,
                delta_post_tail=dp_tail,
                direct_logit_lens_fn=ctx.eval_direct_logit_lens_kl,
                has_ln_mean_nullspace=adapter.has_ln_mean_nullspace,
                alphas=DEFAULT_CONTROL_ALPHAS,
                k_seeds=k_rot,
                seed=seed,
                label=f"{model_key}_L{lyr}_{branch_name}_{mode}",
            )
            verdict = classify_curvature_mechanism(
                plateau_nat=plateau_nat,
                plateau_rot=plateau_rot,
                cross_token_nat=ct_nat,
                cross_token_rot=ct_rot,
                controls=controls,
                rom_factorization_010=rom_010,
                rom_factorization_100=rom_100,
            )
            rec.update({
                "cross_token_nat": ct_nat,
                "cross_token_rot": ct_rot,
                "controls": controls,
                "verdict": verdict,
            })
        del dp_r0_pt

        return rec, dp_nat.cpu(), dp_rot_g_list, dp_rot_pt_list

    # --- Explicit Global q=0.922 Guard Check on Layer 0 of probe list ---
    struct_zero_frac = float(1.0 - float(adapter.top_k) / float(adapter.num_experts))
    global_q0922_guard_check: Dict[str, Any] = {
        "structural_zero_frac": struct_zero_frac,
        "q_global_tested": float(q_active),
        "expected_zero_ablation_trap": bool(struct_zero_frac >= float(q_active)),
    }
    if struct_zero_frac >= float(q_active):
        l0 = layers_list[0]
        w_c0 = adapter.get_all_expert_weights_fp32(l0, device)
        h_e0 = ctx.h_in_mlp_cpu[l0][: min(4, n_eval), :-1, :].to(device=device, dtype=torch.float32)
        a_e0, _, tk_e0 = compute_moe_active_activations(adapter, l0, h_e0, w_c0)
        n_t0 = int(a_e0.shape[0])
        af0 = torch.zeros((n_t0, adapter.num_experts, adapter.d_exp), dtype=torch.float32)
        ri0 = torch.arange(n_t0).unsqueeze(1).expand_as(tk_e0.cpu())
        af0[ri0, tk_e0.cpu(), :] = a_e0.cpu()
        mg0, _, _, _ = build_exact_rank_mask(af0.abs(), q=q_active, tie_seed=derive_seed("v7_q0922_trap", seed))
        dag0 = torch.where(mg0, -af0, torch.zeros_like(af0))
        e_act_g0 = float(torch.sum(dag0.to(torch.float64) ** 2).item())
        diag_res = check_native_write_nonzero(e_act_g0, label=f"{model_key}_L{l0}_global_q0922", diagnostic_mode=True)
        global_q0922_guard_check.update({
            "layer_tested": int(l0),
            "global_q0922_E_act": e_act_g0,
            "guard_result": diag_res,
            "trap_verified": bool((e_act_g0 == 0.0) and (diag_res["status"] == "invalid_zero_native_write")),
        })
        del w_c0, h_e0, a_e0, tk_e0, af0, mg0, dag0

    # --- 1L Evaluation across probe layers ---
    per_layer_1l: Dict[str, Any] = {}
    for lyr in layers_list:
        _log(f"[{model_key}] Running 1L MoE Layer {lyr} ...")
        w_cache = adapter.get_all_expert_weights_fp32(lyr, device)
        h_cal_s = h_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        h_eval_s = ctx.h_in_mlp_cpu[lyr][:, :-1, :].to(device=device, dtype=torch.float32)

        def _make_routed_wdown_push_fn(
            tk_w_loc: torch.Tensor, tk_idx_loc: torch.Tensor, br_tag: str
        ) -> Callable[[int], torch.Tensor]:
            n_tok_loc = int(tk_idx_loc.shape[0])

            def _push(k_i: int) -> torch.Tensor:
                gen_w = torch.Generator(device="cpu")
                gen_w.manual_seed(derive_seed("v7_moe_wdown_push", model_key, lyr, br_tag, k_i, seed))
                g_act = torch.randn(
                    (n_tok_loc, adapter.top_k, adapter.d_exp),
                    generator=gen_w,
                    dtype=torch.float32,
                ).to(device)
                g_weighted = g_act * tk_w_loc.unsqueeze(-1)
                return _moe_summed_write_from_active_delta(g_weighted, tk_idx_loc, w_cache, n_eval, scored_len)

            return _push

        layer_branches: Dict[str, Any] = {}
        for mode in modes:
            mode_dict: Dict[str, Any] = {}

            # 1. Routed-Only IE_haar (q_active = 0.922)
            ie_b = _compute_routed_ie_bundle(lyr, mode, h_eval_s, h_cal_s, w_cache)
            ie_push_fn = _make_routed_wdown_push_fn(ie_b["tk_w_eval"], ie_b["tk_idx_eval"], "routed_IE_haar")
            ie_rec, dp_ie_nat, dp_ie_rg, dp_ie_rpt = _score_moe_branch_1l(
                lyr=lyr, branch_name="routed_IE_haar", mode=mode,
                dy_nat=ie_b["dy_nat"], dy_rot_raw_cpu_list=ie_b["dy_rot_raw_cpu_list"],
                dy_tail=ie_b["dy_tail"], w_down_eff=None,
                w_down_pushforward_fn=ie_push_fn, run_full_b1=True,
            )
            ie_rec["cal_coverage"] = ie_b["cal_coverage"]
            if mode == "zero":
                ie_rec["downstream_router_jaccard_nat"] = measure_downstream_router_jaccards(
                    adapter, eval_ids, base_routers_by_layer, {lyr: dp_ie_nat}, batch_size, device
                )
                ie_rec["downstream_router_jaccard_rot0_global"] = measure_downstream_router_jaccards(
                    adapter, eval_ids, base_routers_by_layer, {lyr: dp_ie_rg[0]}, batch_size, device
                )
                ie_rec["downstream_router_jaccard_rot0_pertok"] = measure_downstream_router_jaccards(
                    adapter, eval_ids, base_routers_by_layer, {lyr: dp_ie_rpt[0]}, batch_size, device
                )
            mode_dict["routed_IE_haar"] = ie_rec
            del ie_b, dp_ie_nat, dp_ie_rg, dp_ie_rpt

            # 2. Routed-Only LW_active_kron (q_active = 0.922) — full diagnostic battery!
            lw_b = _compute_routed_lw_bundle(lyr, mode, h_eval_s, h_cal_s, w_cache, use_fwht=False, q_mode="active")
            lw_push_fn = _make_routed_wdown_push_fn(lw_b["tk_w_eval"], lw_b["tk_idx_eval"], "routed_LW_active_kron")
            lw_rec, dp_lw_nat, dp_lw_rg, dp_lw_rpt = _score_moe_branch_1l(
                lyr=lyr, branch_name="routed_LW_active_kron", mode=mode,
                dy_nat=lw_b["dy_nat"], dy_rot_raw_cpu_list=lw_b["dy_rot_raw_cpu_list"],
                dy_tail=lw_b["dy_tail"], w_down_eff=None,
                w_down_pushforward_fn=lw_push_fn, run_full_b1=True,
            )
            lw_rec["q_active_used"] = lw_b["q_active_used"]
            lw_rec["q_rot_effective_global"] = lw_b["q_rot_effective_global"]
            lw_rec["cal_coverage"] = lw_b["cal_coverage"]
            if mode == "zero":
                lw_rec["downstream_router_jaccard_nat"] = measure_downstream_router_jaccards(
                    adapter, eval_ids, base_routers_by_layer, {lyr: dp_lw_nat}, batch_size, device
                )
                lw_rec["downstream_router_jaccard_rot0_global"] = measure_downstream_router_jaccards(
                    adapter, eval_ids, base_routers_by_layer, {lyr: dp_lw_rg[0]}, batch_size, device
                )
                lw_rec["downstream_router_jaccard_rot0_pertok"] = measure_downstream_router_jaccards(
                    adapter, eval_ids, base_routers_by_layer, {lyr: dp_lw_rpt[0]}, batch_size, device
                )
            mode_dict["routed_LW_active_kron"] = lw_rec
            del lw_b, dp_lw_nat, dp_lw_rg, dp_lw_rpt

            # 3. Secondary global q=0.980 check (on models where 0.980 > structural_zero_frac, e.g. Qwen1.5-MoE!)
            if q_global_secondary > struct_zero_frac + 1e-4 and mode == "zero":
                lw_g98 = _compute_routed_lw_bundle(
                    lyr, mode, h_eval_s, h_cal_s, w_cache, use_fwht=False, q_mode="global_secondary"
                )
                lw_g98_rec, _, _, _ = _score_moe_branch_1l(
                    lyr=lyr, branch_name="routed_LW_kron_q_global_0980", mode=mode,
                    dy_nat=lw_g98["dy_nat"], dy_rot_raw_cpu_list=lw_g98["dy_rot_raw_cpu_list"],
                    dy_tail=lw_g98["dy_tail"], w_down_eff=None, run_full_b1=False,
                )
                lw_g98_rec["q_active_equiv"] = lw_g98["q_active_used"]
                lw_g98_rec["q_global"] = lw_g98["q_rot_effective_global"]
                mode_dict["routed_LW_kron_q_global_0980"] = lw_g98_rec
                del lw_g98

            # 4. Optional LW_fwht parity on power-of-2 OLMoE — full diagnostic battery!
            if run_fwht_parity and ((adapter.d_total & (adapter.d_total - 1)) == 0):
                lw_fw = _compute_routed_lw_bundle(
                    lyr, mode, h_eval_s, h_cal_s, w_cache, use_fwht=True, q_mode="active"
                )
                lw_fw_push_fn = _make_routed_wdown_push_fn(
                    lw_fw["tk_w_eval"], lw_fw["tk_idx_eval"], "routed_LW_active_fwht_parity"
                )
                lw_fw_rec, dp_fw_nat, dp_fw_rg, dp_fw_rpt = _score_moe_branch_1l(
                    lyr=lyr, branch_name="routed_LW_active_fwht_parity", mode=mode,
                    dy_nat=lw_fw["dy_nat"], dy_rot_raw_cpu_list=lw_fw["dy_rot_raw_cpu_list"],
                    dy_tail=lw_fw["dy_tail"], w_down_eff=None,
                    w_down_pushforward_fn=lw_fw_push_fn, run_full_b1=True,
                )
                if mode == "zero":
                    lw_fw_rec["downstream_router_jaccard_nat"] = measure_downstream_router_jaccards(
                        adapter, eval_ids, base_routers_by_layer, {lyr: dp_fw_nat}, batch_size, device
                    )
                    lw_fw_rec["downstream_router_jaccard_rot0_global"] = measure_downstream_router_jaccards(
                        adapter, eval_ids, base_routers_by_layer, {lyr: dp_fw_rg[0]}, batch_size, device
                    )
                    lw_fw_rec["downstream_router_jaccard_rot0_pertok"] = measure_downstream_router_jaccards(
                        adapter, eval_ids, base_routers_by_layer, {lyr: dp_fw_rpt[0]}, batch_size, device
                    )
                mode_dict["routed_LW_active_fwht_parity"] = lw_fw_rec
                del lw_fw, dp_fw_nat, dp_fw_rg, dp_fw_rpt

            # 5. Shared-Only Haar (Qwen1.5-MoE)
            if adapter.has_shared_expert:
                sh_b = _compute_shared_haar_bundle(lyr, mode, h_eval_s, h_cal_s)
                sh_rec, dp_sh_nat, dp_sh_rg, dp_sh_rpt = _score_moe_branch_1l(
                    lyr=lyr, branch_name="shared_only_haar", mode=mode,
                    dy_nat=sh_b["dy_nat"], dy_rot_raw_cpu_list=sh_b["dy_rot_raw_cpu_list"],
                    dy_tail=sh_b["dy_tail"], w_down_eff=sh_b["w_down_shared"], run_full_b1=True,
                )
                if mode == "zero":
                    sh_rec["downstream_router_jaccard_nat"] = measure_downstream_router_jaccards(
                        adapter, eval_ids, base_routers_by_layer, {lyr: dp_sh_nat}, batch_size, device
                    )
                    sh_rec["downstream_router_jaccard_rot0_global"] = measure_downstream_router_jaccards(
                        adapter, eval_ids, base_routers_by_layer, {lyr: dp_sh_rg[0]}, batch_size, device
                    )
                    sh_rec["downstream_router_jaccard_rot0_pertok"] = measure_downstream_router_jaccards(
                        adapter, eval_ids, base_routers_by_layer, {lyr: dp_sh_rpt[0]}, batch_size, device
                    )
                mode_dict["shared_only_haar"] = sh_rec
                del sh_b, dp_sh_nat, dp_sh_rg, dp_sh_rpt

            layer_branches[mode] = mode_dict

        per_layer_1l[str(lyr)] = {
            "layer": int(lyr),
            "block_parity": block_parity_reports[str(lyr)],
            "suffix_parity": ctx.parity_reports.get(lyr),
            "modes": layer_branches,
        }
        del w_cache, h_cal_s, h_eval_s
        _clear_torch_memory()

    # --- 4L Simultaneous MoE Evaluation (other_branch_mode="unchanged_weights_live_recompute") ---
    def _eval_4l_kl(delta_by_layer: Dict[int, torch.Tensor]) -> float:
        kl_sum = 0.0
        n_tok = 0
        with torch.inference_mode():
            for b_i, start in enumerate(range(0, n_eval, batch_size)):
                end = min(start + batch_size, n_eval)
                b_ids = eval_ids[start:end].to(device)
                handles = []
                for lk, dp in delta_by_layer.items():
                    dp_b = dp[start:end].to(device=device, dtype=torch.float32)

                    def _mk(dl: torch.Tensor):
                        def _h(_m, _inp, out):
                            is_t = isinstance(out, tuple)
                            h = out[0] if is_t else out
                            hm = h.clone()
                            hm[:, :-1, :] = h[:, :-1, :].to(torch.float32) + dl
                            hm = hm.to(dtype=h.dtype)
                            return (hm,) + out[1:] if is_t else hm
                        return _h
                    handles.append(adapter.layers[lk].register_forward_hook(_mk(dp_b)))
                try:
                    out = model(input_ids=b_ids, **fwd_kwargs)
                finally:
                    for h in handles:
                        h.remove()
                logits = (out.logits if hasattr(out, "logits") else out).to(torch.float32)[:, :-1, :]
                base_l = ctx.baseline_logits_cpu[b_i].to(device)
                kl_b = kl_div_from_logits_fp64(base_l, logits, chunk_size=DEFAULT_LOGIT_CHUNK_SIZE)
                kl_sum += float(kl_b.sum().item())
                n_tok += int(kl_b.numel())
                del out, logits, base_l, kl_b
        return float(kl_sum / max(n_tok, 1))

    def _capture_live_h_in(target_lyr: int, prev_dp: Dict[int, torch.Tensor]) -> torch.Tensor:
        if not prev_dp:
            return ctx.h_in_mlp_cpu[target_lyr][:, :-1, :].to(device=device, dtype=torch.float32)
        chunks = []
        with torch.inference_mode():
            for start in range(0, n_eval, batch_size):
                end = min(start + batch_size, n_eval)
                b_ids = eval_ids[start:end].to(device)
                cap: Dict[str, torch.Tensor] = {}
                handles = []
                for pl, pdp in prev_dp.items():
                    pdp_b = pdp[start:end].to(device=device, dtype=torch.float32)

                    def _mk(dl: torch.Tensor):
                        def _h(_m, _inp, out):
                            is_t = isinstance(out, tuple)
                            h = out[0] if is_t else out
                            hm = h.clone()
                            hm[:, :-1, :] = h[:, :-1, :].to(torch.float32) + dl
                            hm = hm.to(dtype=h.dtype)
                            return (hm,) + out[1:] if is_t else hm
                        return _h
                    handles.append(adapter.layers[pl].register_forward_hook(_mk(pdp_b)))

                def _cap(_m, inp):
                    cap["h"] = inp[0][:, :-1, :].detach().to(dtype=torch.float32, device="cpu")
                handles.append(adapter.layers[target_lyr].mlp.register_forward_pre_hook(_cap))
                try:
                    _forward_tower_skip_lm_head(adapter.tower, model, b_ids)
                finally:
                    for h in handles:
                        h.remove()
                chunks.append(cap["h"])
        return torch.cat(chunks, dim=0).to(device=device, dtype=torch.float32)

    simultaneous_4l: Dict[str, Any] = {
        "layers": layers_list,
        "other_branch_mode": "unchanged_weights_live_recompute",
        "comparison_framing": "routed_vs_shared_within_layer",
        "branches": {},
    }
    branch_names_4l = ["routed_IE_haar", "routed_LW_active_kron"] + (
        ["shared_only_haar"] if adapter.has_shared_expert else []
    )
    for br_name in branch_names_4l:
        br_modes: Dict[str, Any] = {}
        for mode in ("zero",):
            nat_dp_4l: Dict[int, torch.Tensor] = {}
            rot_g_dp_4l: List[Dict[int, torch.Tensor]] = [{} for _ in range(int(k_rot))]
            rot_pt_dp_4l: List[Dict[int, torch.Tensor]] = [{} for _ in range(int(k_rot))]
            e_targets: Dict[int, Tuple[float, np.ndarray]] = {}

            # Sequential live-input native 4L capture (ZERO redundant rotation builds!)
            for lyr in layers_list:
                w_c = adapter.get_all_expert_weights_fp32(lyr, device)
                h_cal_s = h_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                h_live = _capture_live_h_in(lyr, nat_dp_4l)
                if br_name == "routed_IE_haar":
                    b_n = _compute_routed_ie_bundle(lyr, mode, h_live, h_cal_s, w_c, compute_rotations=False)
                elif br_name == "routed_LW_active_kron":
                    b_n = _compute_routed_lw_bundle(
                        lyr, mode, h_live, h_cal_s, w_c, use_fwht=False, q_mode="active", compute_rotations=False
                    )
                else:
                    b_n = _compute_shared_haar_bundle(lyr, mode, h_live, h_cal_s, compute_rotations=False)
                post_norm = adapter.post_mlp_norm(lyr)
                y_pre = ctx.y_pre_norm_cpu[lyr][:, :-1, :].to(device)
                y_post = ctx.y_post_norm_cpu[lyr][:, :-1, :].to(device)
                dp_n = apply_post_rmsnorm_fp32(y_pre + b_n["dy_nat"], post_norm) - y_post
                e_tok = torch.sum(dp_n.to(torch.float64) ** 2, dim=-1).cpu().numpy()
                e_tot = float(np.sum(e_tok))
                check_native_write_nonzero(e_tot, label=f"{model_key}:4L:{br_name}:L{lyr}:nat")
                e_targets[lyr] = (e_tot, e_tok)
                nat_dp_4l[lyr] = dp_n.cpu()
                del w_c, h_cal_s, h_live, b_n, dp_n

            kl_nat_4l = _eval_4l_kl(nat_dp_4l)
            check_native_write_nonzero(sum(v[0] for v in e_targets.values()), kl_nat_4l, label=f"{model_key}:4L:{br_name}:nat_kl")

            # Rotated 4L sequential live capture (K seeds; INDEPENDENT trajectories for Global & PerTok;
            # operator built ONCE per (lyr, rot_k); ALL solver validity flags propagated!)
            kl_rg_4l_list: List[float] = []
            kl_rp_4l_list: List[float] = []
            all_g_4l_valid = True
            all_pt_4l_valid = True
            n_no_bracket_4l_total = 0
            rot_4l_solver_meta: List[Dict[str, Any]] = []

            for rot_k in range(int(k_rot)):
                per_lyr_meta: Dict[str, Any] = {}
                for lyr_idx, lyr in enumerate(layers_list):
                    w_c = adapter.get_all_expert_weights_fp32(lyr, device)
                    h_cal_s = h_cal_by_layer[lyr][:, :-1, :].to(device=device, dtype=torch.float32)
                    rot_op = _build_moe_rot_op(br_name, lyr, rot_k, use_fwht=False, q_mode="active")
                    pre_map = {rot_k: rot_op}

                    def _compute_single_rot_dy(h_live_in: torch.Tensor) -> torch.Tensor:
                        if br_name == "routed_IE_haar":
                            b_r = _compute_routed_ie_bundle(
                                lyr, mode, h_live_in, h_cal_s, w_c,
                                compute_native=False, rot_k_indices=[rot_k], prebuilt_ops=pre_map,
                            )
                        elif br_name == "routed_LW_active_kron":
                            b_r = _compute_routed_lw_bundle(
                                lyr, mode, h_live_in, h_cal_s, w_c,
                                use_fwht=False, q_mode="active",
                                compute_native=False, rot_k_indices=[rot_k], prebuilt_ops=pre_map,
                            )
                        else:
                            b_r = _compute_shared_haar_bundle(
                                lyr, mode, h_live_in, h_cal_s,
                                compute_native=False, rot_k_indices=[rot_k], prebuilt_ops=pre_map,
                            )
                        return b_r["dy_rot_raw_cpu_list"][0].to(device)

                    post_norm = adapter.post_mlp_norm(lyr)
                    is_id_n, gamma64, eps_n = extract_post_rmsnorm_params(post_norm, adapter.d_model, device)
                    y_pre = ctx.y_pre_norm_cpu[lyr][:, :-1, :].to(device)
                    y_post = ctx.y_post_norm_cpu[lyr][:, :-1, :].to(device)

                    # Global arm sequential live trajectory
                    h_live_g = _capture_live_h_in(lyr, rot_g_dp_4l[rot_k])
                    dy_rk_g = _compute_single_rot_dy(h_live_g)
                    sc_g = compute_6scalars_from_y_dy(y_pre, dy_rk_g, gamma64, is_id_n)
                    sol_g = solve_global_postnorm_scale(sc_g, e_targets[lyr][0], adapter.d_model, eps_n, is_id_n)
                    all_g_4l_valid = all_g_4l_valid and bool(sol_g["valid_match"])
                    dp_g = apply_post_rmsnorm_fp32(y_pre + dy_rk_g * float(sol_g["scale"]), post_norm) - y_post
                    rot_g_dp_4l[rot_k][lyr] = dp_g.cpu()

                    # PerTok arm INDEPENDENT sequential live trajectory!
                    if lyr_idx == 0:
                        # No preceding perturbations in either arm at layer 0 -> identical input
                        dy_rk_pt = dy_rk_g
                        sc_pt = sc_g
                    else:
                        h_live_pt = _capture_live_h_in(lyr, rot_pt_dp_4l[rot_k])
                        dy_rk_pt = _compute_single_rot_dy(h_live_pt)
                        sc_pt = compute_6scalars_from_y_dy(y_pre, dy_rk_pt, gamma64, is_id_n)
                        del h_live_pt

                    pt_sc, pt_meta = solve_pertok_postnorm_scales(
                        sc_pt, e_targets[lyr][1], adapter.d_model, eps_n, is_id_n
                    )
                    all_pt_4l_valid = all_pt_4l_valid and bool(pt_meta["valid_match"])
                    n_no_bracket_4l_total += int(pt_meta.get("n_no_bracket", 0))
                    pt_t = torch.as_tensor(pt_sc, dtype=torch.float32, device=device).unsqueeze(-1)
                    dp_pt = apply_post_rmsnorm_fp32(y_pre + dy_rk_pt * pt_t, post_norm) - y_post
                    rot_pt_dp_4l[rot_k][lyr] = dp_pt.cpu()

                    per_lyr_meta[str(lyr)] = {
                        "global_solver": sol_g,
                        "pertok_meta": pt_meta,
                    }
                    del w_c, h_cal_s, h_live_g, rot_op, pre_map, dy_rk_g, dy_rk_pt, pt_t, dp_g, dp_pt
                rot_4l_solver_meta.append({"rot_k": int(rot_k), "per_layer": per_lyr_meta})
                kl_rg_4l_list.append(_eval_4l_kl(rot_g_dp_4l[rot_k]))
                kl_rp_4l_list.append(_eval_4l_kl(rot_pt_dp_4l[rot_k]))

            jacc_nat_4l = measure_downstream_router_jaccards(
                adapter, eval_ids, base_routers_by_layer, nat_dp_4l, batch_size, device
            )
            jacc_rot_g_4l = measure_downstream_router_jaccards(
                adapter, eval_ids, base_routers_by_layer, rot_g_dp_4l[0], batch_size, device
            )
            jacc_rot_pt_4l = measure_downstream_router_jaccards(
                adapter, eval_ids, base_routers_by_layer, rot_pt_dp_4l[0], batch_size, device
            )
            rom_4l = compute_per_layer_rom_factorization(
                kl_nat_4l,
                float(np.mean(kl_rg_4l_list)),
                float(np.mean(kl_rp_4l_list)),
                valid_global=all_g_4l_valid,
                valid_pertok=all_pt_4l_valid,
                layer_label=f"{model_key}_4L_{br_name}_{mode}",
            )
            br_modes[mode] = {
                "kl_nat_4l": kl_nat_4l,
                "kl_rot_global_4l": kl_rg_4l_list,
                "kl_rot_pertok_4l": kl_rp_4l_list,
                "valid_global": bool(all_g_4l_valid),
                "valid_pertok": bool(all_pt_4l_valid),
                "n_no_bracket_total": int(n_no_bracket_4l_total),
                "rot_4l_solver_meta": rot_4l_solver_meta,
                "rom_factorization_4l": rom_4l,
                "downstream_router_jaccard_nat": jacc_nat_4l,
                "downstream_router_jaccard_rot0_global": jacc_rot_g_4l,
                "downstream_router_jaccard_rot0_pertok": jacc_rot_pt_4l,
            }
        simultaneous_4l["branches"][br_name] = br_modes

    return {
        "model_key": model_key,
        "schema_version": SCHEMA_VERSION,
        "model_type": adapter.model_type,
        "num_experts": int(adapter.num_experts),
        "top_k": int(adapter.top_k),
        "d_model": int(adapter.d_model),
        "d_exp": int(adapter.d_exp),
        "d_total": int(adapter.d_total),
        "norm_topk_prob": bool(adapter.norm_topk_prob),
        "has_shared_expert": bool(adapter.has_shared_expert),
        "d_shared": int(adapter.d_shared),
        "structural_zero_frac": struct_zero_frac,
        "comparison_framing": "routed_vs_shared_within_layer",
        "other_branch_mode": "unchanged_weights_live_recompute",
        "q_active": float(q_active),
        "q_global_secondary": float(q_global_secondary),
        "k_rotations": int(k_rot),
        "min_tokens_per_expert": int(min_tokens_per_expert),
        "kron_validation": kron_val,
        "global_q0922_guard_check": global_q0922_guard_check,
        "block_parity_reports": block_parity_reports,
        "per_layer_1l": per_layer_1l,
        "simultaneous_4l": simultaneous_4l,
    }


# ---------------------------------------------------------------------------
# 11. HF Model Loader & CLI Orchestrator with Atomic Shard Saving & Resume
# ---------------------------------------------------------------------------

def _resolve_hf_commit_sha(model_id: str, revision: str) -> Optional[str]:
    """Resolve mutable HF revisions (e.g. 'main') to full 40-char commit SHA when reachable."""
    try:
        from huggingface_hub import model_info

        info = model_info(model_id, revision=revision)
        sha = getattr(info, "sha", None)
        return str(sha) if sha else None
    except Exception:
        return None


def _load_hf_model_and_tokenizer_fp32(
    model_id: str,
    revision: str,
    device: torch.device,
) -> Tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"Loading HF tokenizer & model {model_id}@{revision} in pure fp32 on {device} ...")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    load_kwargs: Dict[str, Any] = {
        "revision": revision,
        "torch_dtype": torch.float32,
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
    }
    if device.type == "cuda":
        # Load shards directly onto target CUDA device to avoid 57.2 GB host RAM spike + peak copy!
        load_kwargs["device_map"] = {"": str(device)}
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    if device.type != "cuda":
        model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
        if p.dtype != torch.float32:
            raise TypeError(f"Non-fp32 parameter detected after load: {p.dtype}")
    return model, tok


def run_stages(
    stages: Sequence[str],
    out_dir: Union[str, Path],
    *,
    smoke: bool = False,
    seed: int = DEFAULT_SEED,
    k_rot: int = DEFAULT_K_ROTATIONS,
    n_cal: int = DEFAULT_N_CAL,
    n_eval: int = DEFAULT_N_EVAL,
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    moe_cal_seqs: int = DEFAULT_MOE_CAL_SEQS,
    moe_cal_seq_len: int = DEFAULT_MOE_CAL_SEQ_LEN,
    min_tokens_per_expert: int = DEFAULT_MIN_TOKENS_PER_EXPERT,
    device_str: Optional[str] = None,
    force_full_pass: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute requested stages with atomic shard saving, smoke isolation & verified cache resume."""
    base_out_path = Path(out_dir)
    # Isolate --smoke outputs into out_dir / "smoke" so smoke runs NEVER clobber full GPU shards!
    out_path = (base_out_path / "smoke") if smoke else base_out_path
    out_path.mkdir(parents=True, exist_ok=True)
    backend_info = enforce_pure_fp32_no_tf32()
    git_info = get_git_provenance()
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        import datasets as _ds_mod
        datasets_version: Optional[str] = str(getattr(_ds_mod, "__version__", "unknown"))
    except Exception:
        datasets_version = None
    backend_identity = dict(backend_info)
    backend_identity["device"] = str(device)
    corpus_identity = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "test",
        "datasets_version": datasets_version,
    }

    if smoke:
        k_rot = min(k_rot, 2)
        n_cal = min(n_cal, 4)
        n_eval = min(n_eval, 4)
        seq_len = min(seq_len, 32)
        batch_size = min(batch_size, 4)
        moe_cal_seqs = min(moe_cal_seqs, 4)
        moe_cal_seq_len = min(moe_cal_seq_len, 64)
        min_tokens_per_expert = min(min_tokens_per_expert, 2)

    summary_manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "backend": backend_info,
        "git": git_info,
        "smoke": bool(smoke),
        "out_dir": str(out_path),
        "seed": int(seed),
        "stages_run": list(stages),
        "shard_paths": {},
        "resumed_stages": [],
    }

    for st in stages:
        if st not in ALL_STAGES:
            raise ValueError(f"Unknown stage {st!r}; expected one of {ALL_STAGES}")
        shard_file = out_path / f"v7_exp_b_{st}.json"
        _log(f"=== Starting stage: {st} ===")

        if st == "b0_synth":
            fp_b0 = compute_dependency_fingerprint(
                config={
                    "schema_version": SCHEMA_VERSION,
                    "stage": st,
                    "seed": int(seed),
                    "smoke": bool(smoke),
                    "backend": backend_identity,
                },
                dependency_files=[SCRIPT_PATH],
            )
            cached = load_verified_cache(
                shard_file,
                fp_b0["run_fingerprint"],
                expected_full=fp_b0["run_fingerprint_full"],
                force=force,
            )
            if cached is not None:
                if cached.get("backend") != backend_info:
                    raise ValueError(
                        f"Cached shard backend mismatch for {st} at {shard_file}: "
                        f"expected {backend_info!r}, found {cached.get('backend')!r}. Pass --force to recompute."
                    )
                _log(f"Loaded verified cached shard for {st}: {shard_file}")
                summary_manifest["shard_paths"][st] = str(shard_file)
                summary_manifest["b0_all_passed"] = bool(cached.get("all_passed", False))
                summary_manifest["resumed_stages"].append(st)
                continue

            res_b0 = run_stage_b0_synthetic_calibration(seed=seed)
            res_b0["backend"] = backend_info
            res_b0["git"] = git_info
            res_b0["fingerprint"] = fp_b0
            res_b0["run_fingerprint"] = fp_b0["run_fingerprint"]
            res_b0["run_fingerprint_full"] = fp_b0["run_fingerprint_full"]
            atomic_write_json(shard_file, res_b0)
            summary_manifest["shard_paths"][st] = str(shard_file)
            summary_manifest["b0_all_passed"] = bool(res_b0["all_passed"])
            _log(f"Stage b0_synth finished in {res_b0['elapsed_sec']:.2f}s | all_passed={res_b0['all_passed']}")
            continue

        spec = STAGE_MODEL_SPECS[st]
        layers_use = spec["layers"][:1] if smoke else spec["layers"]
        eff_batch_size = min(int(batch_size), int(STAGE_MAX_BATCH_SIZE.get(st, batch_size)))
        resolved_sha = _resolve_hf_commit_sha(spec["model_id"], spec["revision"])
        stage_fp_config = {
            "schema_version": SCHEMA_VERSION,
            "stage": st,
            "spec": spec,
            "resolved_commit_sha": resolved_sha,
            "backend": backend_identity,
            "corpus": corpus_identity,
            "layers_use": layers_use,
            "seed": int(seed),
            "smoke": bool(smoke),
            "k_rot": int(k_rot),
            "n_cal": int(n_cal),
            "n_eval": int(n_eval),
            "seq_len": int(seq_len),
            "batch_size": int(eff_batch_size),
            "moe_cal_seqs": int(moe_cal_seqs),
            "moe_cal_seq_len": int(moe_cal_seq_len),
            "min_tokens_per_expert": int(min_tokens_per_expert),
            "q_active": float(DEFAULT_Q),
            "q_global_secondary": float(DEFAULT_Q_GLOBAL_SECONDARY),
            "force_full_pass": bool(force_full_pass),
        }
        stage_fp = compute_dependency_fingerprint(
            config=stage_fp_config,
            dependency_files=[SCRIPT_PATH],
        )
        cached = load_verified_cache(
            shard_file,
            stage_fp["run_fingerprint"],
            expected_full=stage_fp["run_fingerprint_full"],
            force=force,
        )
        if cached is not None:
            if cached.get("backend") != backend_info:
                raise ValueError(
                    f"Cached shard backend mismatch for {st} at {shard_file}. Pass --force to recompute."
                )
            c_meta = cached.get("corpus_meta")
            c_fp = cached.get("corpus_fingerprint")
            exp_n_cal = int(moe_cal_seqs) if spec["is_moe"] else int(n_cal)
            exp_seq_cal = int(moe_cal_seq_len) if spec["is_moe"] else int(seq_len)
            if (
                not isinstance(c_meta, dict)
                or not isinstance(c_fp, dict)
                or c_meta.get("dataset") != corpus_identity["dataset"]
                or c_meta.get("config") != corpus_identity["config"]
                or c_meta.get("split") != corpus_identity["split"]
                or int(c_meta.get("seed", -1)) != int(seed)
                or int(c_meta.get("n_cal_blocks", -1)) != exp_n_cal
                or int(c_meta.get("seq_len_cal", -1)) != exp_seq_cal
                or int(c_meta.get("n_eval_blocks", -1)) != int(n_eval)
                or int(c_meta.get("seq_len_eval", -1)) != int(seq_len)
                or not c_meta.get("cal_ids_sha256")
                or not c_meta.get("eval_ids_sha256")
            ):
                raise ValueError(
                    f"Cached shard corpus metadata mismatch for {st} at {shard_file}. Pass --force to recompute."
                )
            expected_c_fp = compute_dependency_fingerprint(
                config=stage_fp_config,
                dependency_files=[SCRIPT_PATH],
                extra_hashes={
                    "cal_sha": str(c_meta["cal_ids_sha256"]),
                    "eval_sha": str(c_meta["eval_ids_sha256"]),
                },
            )
            if c_fp.get("run_fingerprint_full") != expected_c_fp["run_fingerprint_full"]:
                raise ValueError(
                    f"Cached shard corpus_fingerprint mismatch for {st} at {shard_file}. Pass --force to recompute."
                )
            _log(f"Loaded verified cached shard for {st} (skipping model load): {shard_file}")
            summary_manifest["shard_paths"][st] = str(shard_file)
            summary_manifest["resumed_stages"].append(st)
            continue

        rev_to_load = resolved_sha if resolved_sha else spec["revision"]
        model, tok = _load_hf_model_and_tokenizer_fp32(spec["model_id"], rev_to_load, device)
        try:
            if spec["is_moe"]:
                splits = load_disjoint_wikitext_splits(
                    tok,
                    n_cal=moe_cal_seqs,
                    n_eval=n_eval,
                    seq_len_cal=moe_cal_seq_len,
                    seq_len_eval=seq_len,
                    seed=seed,
                )
                res = run_moe_curvature_mechanism_eval(
                    model,
                    splits["cal_ids"],
                    splits["eval_ids"],
                    model_key=spec["model_key"],
                    layers=layers_use,
                    device=device,
                    q_active=DEFAULT_Q,
                    q_global_secondary=DEFAULT_Q_GLOBAL_SECONDARY,
                    k_rot=k_rot,
                    batch_size=eff_batch_size,
                    min_tokens_per_expert=min_tokens_per_expert,
                    seed=seed,
                    force_full_pass=force_full_pass,
                    run_fwht_parity=(st == "b1_olmoe"),
                    n_signflip_seeds=2 if smoke else DEFAULT_SIGNFLIP_SEEDS,
                    n_single_tokens=8 if smoke else DEFAULT_SINGLE_TOK_COUNT,
                )
            else:
                splits = load_disjoint_wikitext_splits(
                    tok,
                    n_cal=n_cal,
                    n_eval=n_eval,
                    seq_len_cal=seq_len,
                    seq_len_eval=seq_len,
                    seed=seed,
                )
                res = run_dense_curvature_mechanism_eval(
                    model,
                    splits["cal_ids"],
                    splits["eval_ids"],
                    model_key=spec["model_key"],
                    layers=layers_use,
                    device=device,
                    q=DEFAULT_Q,
                    k_rot=k_rot,
                    batch_size=eff_batch_size,
                    seed=seed,
                    force_full_pass=force_full_pass,
                    n_signflip_seeds=2 if smoke else DEFAULT_SIGNFLIP_SEEDS,
                    n_single_tokens=8 if smoke else DEFAULT_SINGLE_TOK_COUNT,
                )
            res["stage"] = st
            res["model_id"] = spec["model_id"]
            res["revision"] = spec["revision"]
            res["resolved_commit_sha"] = resolved_sha
            res["arch_tag"] = spec["arch_tag"]
            res["effective_batch_size"] = int(eff_batch_size)
            res["corpus_meta"] = splits["meta"]
            res["backend"] = backend_info
            res["git"] = git_info
            res["fingerprint"] = stage_fp
            res["corpus_fingerprint"] = compute_dependency_fingerprint(
                config=stage_fp_config,
                dependency_files=[SCRIPT_PATH],
                extra_hashes={
                    "cal_sha": splits["meta"]["cal_ids_sha256"],
                    "eval_sha": splits["meta"]["eval_ids_sha256"],
                },
            )
            res["run_fingerprint"] = stage_fp["run_fingerprint"]
            res["run_fingerprint_full"] = stage_fp["run_fingerprint_full"]
            atomic_write_json(shard_file, res)
            summary_manifest["shard_paths"][st] = str(shard_file)
            _log(f"Saved atomic shard: {shard_file}")
        finally:
            del model, tok
            _clear_torch_memory()

    manifest_path = out_path / "v7_exp_b_manifest.json"
    atomic_write_json(manifest_path, summary_manifest)
    return summary_manifest


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V7 Kill-Test B: Curvature Mechanism + Cross-Family Dense & MoE")
    p.add_argument(
        "--stages",
        type=str,
        default="b0_synth",
        help=f"Comma-separated stages from {','.join(ALL_STAGES)}",
    )
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for atomic stage shards")
    p.add_argument("--smoke", action="store_true", help="Fast small-batch smoke mode (writes to out-dir/smoke)")
    p.add_argument("--force", action="store_true", help="Overwrite existing verified cached stage shards")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--k-rot", type=int, default=DEFAULT_K_ROTATIONS)
    p.add_argument("--n-cal", type=int, default=DEFAULT_N_CAL)
    p.add_argument("--n-eval", type=int, default=DEFAULT_N_EVAL)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--moe-cal-seqs", type=int, default=DEFAULT_MOE_CAL_SEQS)
    p.add_argument("--moe-cal-seq-len", type=int, default=DEFAULT_MOE_CAL_SEQ_LEN)
    p.add_argument("--min-tokens-per-expert", type=int, default=DEFAULT_MIN_TOKENS_PER_EXPERT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--force-full-pass", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    manifest = run_stages(
        stages=stages,
        out_dir=args.out_dir,
        smoke=bool(args.smoke),
        seed=int(args.seed),
        k_rot=int(args.k_rot),
        n_cal=int(args.n_cal),
        n_eval=int(args.n_eval),
        seq_len=int(args.seq_len),
        batch_size=int(args.batch_size),
        moe_cal_seqs=int(args.moe_cal_seqs),
        moe_cal_seq_len=int(args.moe_cal_seq_len),
        min_tokens_per_expert=int(args.min_tokens_per_expert),
        device_str=args.device,
        force_full_pass=bool(args.force_full_pass),
        force=bool(args.force),
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
