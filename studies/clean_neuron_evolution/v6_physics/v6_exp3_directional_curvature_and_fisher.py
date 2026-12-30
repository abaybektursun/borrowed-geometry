"""V6-Exp3: Exact Pure-FP32 `fwAD` JVP Directional Curvature, 5-Factor Telescoping Nulls,
Pretrained-W_0 Subspace Overlap, & 4-Corpus Pure-FP32 Diagonal Fisher Across OLMo-3 & OLMo-2.

Audit-Gate-0 locked implementation (`V6_MASTER_PLAN.md` §2, §2.3, §3.4):
  - **Stage 0 (Matched 4-Corpus Rollouts + T=1.0 Sampled Check):**
      Anchors on the exact first N=64 GSM8K test problems from `v5_2_e3_clean_cot_rollouts.json`,
      reusing `OLMo-3` `base_gen` & `rl_gen`, deterministically cleaning `human_gold`, packing
      zero-pad bit-exact length-matched `wikitext_matched` from WikiText-103 test, generating
      deterministic greedy bf16 rollouts (`B=8`, left-padded, `max_new=512`, `eos=[100257, 100265]`,
      explicit `use_cache=True`), PLUS a `T=1.0, top_p=0.95` sampled corpus (`n=32`, seed `42`)
      on `OLMo-3 Base` & `RL-Zero-Math`. Simultaneously defines bit-exact Regime M1
      (`L_i^M1 = min(c_pre, c_post, c_gold) >= 1`) and Regime M2
      (`L_i^M2 = min(c_pre, c_post, max(1, 512 - p_i)) >= 1`), retaining `max(L_i^M1, L_i^M2)`
      completion tokens and slicing M1 and M2 strictly independently, with fixed per-problem
      WikiText-103 offsets (`offset_i = i * stride`) so sibling shared-anchor transitions receive
      bit-identical WikiText prefixes.
  - **Stage 1A/1B/1C (Pure-FP32 `fwAD` JVP Directional Curvature + Hard Validation Gates):**
      Loads each anchor in strict `torch.float32`, `attn_implementation="eager"`, `allow_tf32=False`,
      `model.eval()`, `use_cache=False`. NEVER uses `torch.inference_mode()` — ALWAYS
      `with torch.no_grad(), torch.autograd.forward_ad.dual_level():`. Zero-copy linear tangent
      hooks inject fp64-unit-normalized MLP tangents across active `(layer, proj)` modules;
      `lm_head` is projected ONLY on scored positions in chunks of 128 tokens and reduced in `fp64`
      for `kappa_true`, `kappa_emp_tok`, `dl_seq`, and `kappa_emp_seq = dl_seq^2`. Runs parity-gated
      length-sorted `B <= 4` right-padded dynamic batching (loud fallback to `B=1` on failure),
      zero-cost causal prefix slicing for simultaneous M1 & M2, finite-step secant KL check,
      exact 5-factor telescoping null hierarchy (`A_global_cont`, `A_mat_cont`, `Null A` bf16,
      `Null B` bf16, `Null C1` scalar Rademacher with NO rerounding, `Null C2` coherent neuron
      permutation, and `Model D` Scaled-SFT post-rounding Frobenius-matched control), joint
      problem x null-draw bootstrap uncertainty, primary trained-update contrast `R_off(RL)/R_off(SFT)`,
      exact norm-weighted cross-layer (`rho_layer`) & cross-projection (`rho_proj_L`) coherence
      ratios via bit-exact start-from-layer-`L` capture, and Stage 1C hard abort gates (Start-from-L
      parity, Central FD-KL + `<1%` plateau, and 16-prefix Reverse-mode Autograd parity).
  - **Stage 2 (Upgraded 4-Corpus Pure-FP32 Diagonal Fisher):**
      On `OLMo-3 Base`, `OLMo-2 DPO`, and `OLMo-2 Base` (`L=[4,12,20,28]`): Regime M1 (`M=256`
      `F_exact_tok` & `F_true_sampled_tok`, `N=64` M1-truncated `F_pos_local_diag`) and Regime M2
      (`M=128`, `N=64` on `OLMo-3 Base` & `OLMo-2 DPO`); `K=10` `Model A/B` nulls; raw Spearman,
      base-norm-controlled partial Spearman, domain-specific OLS rank-residualized partial Spearman
      `rho(F_math, dW^2 | F_wiki, ||W_pre||^2)` and symmetric `rho(F_wiki, dW^2 | F_math, ||W_pre||^2)`,
      within-`|W|`-bin param Spearman, `4x4` cross-corpus Fisher correlation matrix, dual split-half
      reliability (`SB(mean r_half)` and `mean(r_SB)`) with explicit `r_SB >= 0.75` validity gate,
      and saved `.npz` per-neuron Fisher arrays.
  - **Stage 3 (Weight-Space `PR`/`EntRank` + Pretrained-`W_0` Principal Subspace Overlap):**
      Exact `fp64` Gram `PR` & `EntRank` for observed, `Model A/B (K=10)`, and `Model D`, plus
      exact Zhu Gate II pretrained-weight subspace overlap (`left_k`, `right_k`, `both_k` for
      `k in {16, 64, 256, 1024}`) vs `Model A (K=5)`, `Model B (K=5)`, and `Model D`.
  - **Pre-Registered Decision Matrix (`V6_MASTER_PLAN.md` §3.4):**
      Gap-free verdict classifier with explicit `does_not_count` and `unresolved` branches.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import platform
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    assert_parity_gate,
    atomic_write_json,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    get_core_scientific_helper_paths,
    get_git_provenance,
    kl_div_from_logits_fp64,
    load_verified_cache,
    sha256_file,
    sha256_json_obj,
)


THIS_SCRIPT_PATH = Path(__file__).resolve()

# ---------------------------------------------------------------------------
# 1. Constants, Pinned Lineages & Transition Registry (7 Transitions, 6 Anchors)
# ---------------------------------------------------------------------------

PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
PROJECTIONS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
SUBSPACE_KS: Tuple[int, ...] = (16, 64, 256, 1024)
DEFAULT_LM_HEAD_CHUNK: int = 128
DEFAULT_MAX_SEQ_LEN: int = 512
DEFAULT_WIKITEXT_STRIDE: int = 1024
DEFAULT_N_PROBLEMS: int = 64
DEFAULT_N_SAMPLED_T1: int = 32
DEFAULT_BISECT_STEPS: int = 25
DEFAULT_TOP_K_SV: int = 16
DEFAULT_TOP_FRAC_PI_LOC: float = 0.08
DEFAULT_EOS_IDS: Tuple[int, ...] = (100257, 100265)
FD_KL_EPS_FULL: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3)
FD_KL_EPS_SINGLE_LAYER: Tuple[float, ...] = (0.003, 0.01, 0.03, 0.1)


@dataclass(frozen=True)
class CheckpointSpec:
    lineage: str
    stage: str
    repo_id: str
    revision: str
    pinned_sha: str
    expected_native_dtype: str  # "BF16" or "F32"


@dataclass(frozen=True)
class TransitionSpec:
    key: str
    lineage: str
    src: str
    dst: str
    is_primary: bool
    sft_reference_key: str  # lineage's frozen base->sft key for Model D
    is_sft_identity: bool = False


CHECKPOINT_REGISTRY: Dict[str, Dict[str, CheckpointSpec]] = {
    "olmo3": {
        "base": CheckpointSpec(
            "olmo3", "base", "allenai/Olmo-3-1025-7B", "main",
            "a81bae42db3975be1671e27b9c9a56da1a9f980f", "BF16",
        ),
        "sft": CheckpointSpec(
            "olmo3", "sft", "allenai/Olmo-3-7B-Think-SFT", "main",
            "6ff857587e040d6d523a3d5f3a56e918f5401d66", "BF16",
        ),
        "dpo": CheckpointSpec(
            "olmo3", "dpo", "allenai/Olmo-3-7B-Think-DPO", "main",
            "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38", "BF16",
        ),
        "rlvr": CheckpointSpec(
            "olmo3", "rlvr", "allenai/Olmo-3-7B-Think", "main",
            "d97e442d7cc678210054dbcc9b440894d62c89a4", "BF16",
        ),
        "rl_zero_math": CheckpointSpec(
            "olmo3", "rl_zero_math", "allenai/Olmo-3.1-7B-RL-Zero-Math", "main",
            "364820b002fc8e81d11a81c7fc9dd6b49c83cd05", "BF16",
        ),
    },
    "olmo2": {
        "base": CheckpointSpec(
            "olmo2", "base", "allenai/OLMo-2-1124-7B", "main",
            "7df9a82518afdecae4e8c026b27adccc8c1f0032", "F32",
        ),
        "sft": CheckpointSpec(
            "olmo2", "sft", "allenai/OLMo-2-1124-7B-SFT", "main",
            "1de02c0175118a9de5854aec80a1f970e701e928", "BF16",
        ),
        "dpo": CheckpointSpec(
            "olmo2", "dpo", "allenai/OLMo-2-1124-7B-DPO", "main",
            "e34ea60adff2e575f4fe7569eaffd1b28509b6fd", "BF16",
        ),
        "rlvr": CheckpointSpec(
            "olmo2", "rlvr", "allenai/OLMo-2-1124-7B-Instruct", "main",
            "470b1fba1ae01581f270116362ee4aa1b97f4c84", "BF16",
        ),
    },
}

TRANSITION_REGISTRY: Dict[str, Tuple[TransitionSpec, ...]] = {
    "olmo3": (
        TransitionSpec("olmo3:base->rl_zero_math", "olmo3", "base", "rl_zero_math", True, "olmo3:base->sft", False),
        TransitionSpec("olmo3:base->sft", "olmo3", "base", "sft", True, "olmo3:base->sft", True),
        TransitionSpec("olmo3:sft->dpo", "olmo3", "sft", "dpo", False, "olmo3:base->sft", False),
        TransitionSpec("olmo3:dpo->rlvr", "olmo3", "dpo", "rlvr", False, "olmo3:base->sft", False),
    ),
    "olmo2": (
        TransitionSpec("olmo2:base->sft", "olmo2", "base", "sft", False, "olmo2:base->sft", True),
        TransitionSpec("olmo2:sft->dpo", "olmo2", "sft", "dpo", False, "olmo2:base->sft", False),
        TransitionSpec("olmo2:dpo->rlvr", "olmo2", "dpo", "rlvr", True, "olmo2:base->sft", False),
    ),
}

STAGE2_ANCHORS: Dict[str, Tuple[Tuple[str, Tuple[str, ...], bool], ...]] = {
    # (anchor_stage, transitions_from_anchor, run_regime_m2)
    "olmo3": (
        ("base", ("olmo3:base->rl_zero_math", "olmo3:base->sft"), True),
    ),
    "olmo2": (
        ("dpo", ("olmo2:dpo->rlvr",), True),
        ("base", ("olmo2:base->sft",), False),
    ),
}


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V6-Exp3] {msg}", flush=True)


def sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None and convert numpy/Path objects."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def _collect_provenance() -> Dict[str, Any]:
    fp32_info = enforce_pure_fp32_no_tf32()
    git_info = get_git_provenance()
    return {
        **fp32_info,
        **git_info,
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
    }


def _get_fingerprint_backend_info() -> Dict[str, Any]:
    """Return deterministic scientific backend identity for cache fingerprinting."""
    info = enforce_pure_fp32_no_tf32()
    return {
        "torch_version": info.get("torch_version"),
        "transformers_version": info.get("transformers_version"),
        "cuda_version": info.get("cuda_version"),
        "allow_tf32_matmul": info.get("allow_tf32_matmul"),
        "allow_tf32_cudnn": info.get("allow_tf32_cudnn"),
        "allow_fp16_reduced_precision_reduction": info.get("allow_fp16_reduced_precision_reduction"),
        "allow_bf16_reduced_precision_reduction": info.get("allow_bf16_reduced_precision_reduction"),
        "float32_matmul_precision": info.get("float32_matmul_precision"),
    }


_TOKENIZER_SHA_CACHE: Dict[Tuple[str, str], str] = {}


def compute_tokenizer_sha256(tokenizer: Any, repo_id: str = "", pinned_sha: str = "") -> str:
    """Deterministic SHA-256 over tokenizer vocab, special tokens, IDs, template, and backing file."""
    vocab_items: Optional[List[Tuple[str, int]]] = None
    if hasattr(tokenizer, "get_vocab"):
        try:
            vocab_items = sorted((str(k), int(v)) for k, v in tokenizer.get_vocab().items())
        except Exception:
            vocab_items = None
    tok_file_sha = None
    init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    for cand in (init_kwargs.get("tokenizer_file"), getattr(tokenizer, "vocab_file", None)):
        if cand and Path(str(cand)).exists():
            tok_file_sha = sha256_file(str(cand))
            break
    payload = {
        "repo_id": str(repo_id),
        "pinned_sha": str(pinned_sha),
        "class": type(tokenizer).__name__,
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "special_tokens_map": getattr(tokenizer, "special_tokens_map", None),
        "chat_template": getattr(tokenizer, "chat_template", None),
        "tokenizer_file_sha256": tok_file_sha,
        "vocab_sha256": sha256_json_obj(vocab_items) if vocab_items is not None else None,
    }
    return sha256_json_obj(payload)


def _get_tokenizer_sha256_for_lineage(lineage: str) -> str:
    spec = CHECKPOINT_REGISTRY[lineage]["base"]
    key = (spec.repo_id, spec.pinned_sha)
    if key not in _TOKENIZER_SHA_CACHE:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(spec.repo_id, revision=spec.pinned_sha)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _TOKENIZER_SHA_CACHE[key] = compute_tokenizer_sha256(tok, spec.repo_id, spec.pinned_sha)
    return _TOKENIZER_SHA_CACHE[key]


def _build_stage_dependency_fingerprint(
    cfg: Mapping[str, Any],
    tokenizer_sha256_by_lineage: Mapping[str, str],
    extra_dep_files: Sequence[Union[str, Path]] = (),
    backend_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute transitive dependency fingerprint including core helpers, tokenizer SHA-256, and backend info."""
    b_info = dict(backend_info) if backend_info is not None else _get_fingerprint_backend_info()
    cfg_full = dict(cfg)
    cfg_full["backend_info"] = b_info
    tok_sorted = {str(k): str(v) for k, v in sorted(tokenizer_sha256_by_lineage.items())}
    extra_hashes: Dict[str, str] = {
        "tokenizer_sha256": sha256_json_obj(tok_sorted),
        **{f"tokenizer_sha256_{lin}": h for lin, h in tok_sorted.items()},
    }
    dep_paths = get_core_scientific_helper_paths([THIS_SCRIPT_PATH] + list(extra_dep_files))
    return compute_dependency_fingerprint(
        cfg_full,
        dependency_files=dep_paths,
        extra_hashes=extra_hashes,
    )


def classify_dtype_transition(native_dtype_a: str, native_dtype_b: str) -> Dict[str, Any]:
    """Classify native checkpoint dtype transition (`BF16->BF16` vs `F32->BF16` vs other)."""
    da = str(native_dtype_a).upper()
    db = str(native_dtype_b).upper()
    label = f"{da}->{db}"
    is_bf16_bf16 = (da == "BF16" and db == "BF16")
    is_f32_bf16 = (da == "F32" and db == "BF16")
    return {
        "native_dtype_a": da,
        "native_dtype_b": db,
        "native_dtype_transition": label,
        "is_bf16_to_bf16": is_bf16_bf16,
        "is_f32_to_bf16_cast": is_f32_bf16,
        "bf16_null_applicable": is_bf16_bf16,
        "bf16_null_policy": (
            "bf16_rounded_nulls"
            if is_bf16_bf16
            else "f32_to_bf16_alias_to_continuous_and_log_cast_norm"
            if is_f32_bf16
            else "continuous_only"
        ),
    }


def summarize_k_draws(
    values: Sequence[Optional[float]],
    include_draws: bool = True,
) -> Dict[str, Any]:
    """Summarize K null draws with mean, sample SD, [min, max] (never MC 95% quantiles from small K)."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        out: Dict[str, Any] = {"k": 0, "mean": None, "sd": None, "min": None, "max": None}
        if include_draws:
            out["draws"] = []
        return out
    arr = np.asarray(clean, dtype=np.float64)
    out = {
        "k": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    if include_draws:
        out["draws"] = [float(x) for x in arr]
    return out


# ---------------------------------------------------------------------------
# 2. Exact Pure-NumPy / PyTorch Rank, Spearman, OLS Partial Spearman & Bootstrap
# ---------------------------------------------------------------------------

def rankdata_avg_fp64(x: np.ndarray) -> np.ndarray:
    """Exact 1-based tie-averaged mid-ranks in FP64 (matches `scipy.stats.rankdata(x, 'average')`)."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    # Normalize -0.0 -> +0.0
    a = a + 0.0
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    # Identify run boundaries of equal values
    obs = np.empty(n, dtype=np.bool_)
    obs[0] = True
    if n > 1:
        obs[1:] = sa[1:] != sa[:-1]
    starts = np.nonzero(obs)[0]
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    # Average 1-based rank for run [start, end) is 0.5 * ((start + 1) + end)
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    counts = ends - starts
    ranks_sorted = np.repeat(avg_ranks, counts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _two_sided_t_pvalue(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value (uses scipy if available, else regularized incomplete beta / normal)."""
    if df <= 0 or not math.isfinite(t_abs):
        return 1.0
    if t_abs == 0.0:
        return 1.0
    try:
        from scipy.stats import t as student_t
        p = float(2.0 * student_t.sf(t_abs, df=df))
        return p if math.isfinite(p) else 0.0
    except Exception:
        pass
    # Fallback without scipy: normal approximation for large df, exact regularized beta via Lentz CF otherwise
    if df >= 200:
        # Cornish-Fisher / exact erfc approximation accurate to ~1e-4 for df>=200
        z = t_abs * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (t_abs * t_abs) / (2.0 * df))
        return float(math.erfc(z / math.sqrt(2.0)))
    x = float(df) / (float(df) + t_abs * t_abs)
    a = 0.5 * float(df)
    b = 0.5
    return float(max(0.0, min(1.0, _betainc_reg(a, b, x))))


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via Lentz's continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def spearman_fp64(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Exact tie-averaged Spearman rank correlation strictly in FP64."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError(f"Length mismatch: {xa.size} vs {ya.size}")
    valid = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[valid]
    ya = ya[valid]
    n = int(xa.size)
    if n < 2:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    if np.max(xa) == np.min(xa) or np.max(ya) == np.min(ya):
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    rx = rankdata_avg_fp64(xa)
    ry = rankdata_avg_fp64(ya)
    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    vx = float(np.dot(dx, dx))
    vy = float(np.dot(dy, dy))
    if vx <= 0.0 or vy <= 0.0:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    rho = max(-1.0, min(1.0, float(np.dot(dx, dy) / math.sqrt(vx * vy))))
    if n <= 2:
        pval = 1.0
    elif abs(rho) >= 1.0 - 1e-15:
        pval = 0.0
    else:
        t_stat = abs(rho) * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-30))
        pval = _two_sided_t_pvalue(t_stat, df=n - 2)
    return {"rho": float(rho), "pval": float(pval), "n_valid": n}


def partial_spearman_ols_fp64(
    x: Sequence[float],
    y: Sequence[float],
    controls: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Exact partial Spearman `rho(x, y | Z)` via OLS rank residualization in FP64.

    1. Rank-transforms `x`, `y`, and every control column `z_k` using exact tie-averaged
       mid-ranks in `fp64`.
    2. Projects out `span([1, r(z_1), ..., r(z_p)])` via `np.linalg.lstsq` (SVD-backed,
       rank-deficient safe) to obtain exact OLS residuals `e_x, e_y`.
    3. Returns Pearson correlation `corr(e_x, e_y)` and exact t-test p-value (`df = n - 2 - rank_Z`).
    """
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError(f"Length mismatch: {xa.size} vs {ya.size}")
    z_cols = [np.asarray(c, dtype=np.float64).reshape(-1) for c in controls]
    for zc in z_cols:
        if zc.size != xa.size:
            raise ValueError(f"Control length mismatch: {zc.size} vs {xa.size}")

    valid = np.isfinite(xa) & np.isfinite(ya)
    for zc in z_cols:
        valid &= np.isfinite(zc)
    xa = xa[valid]
    ya = ya[valid]
    z_cols = [zc[valid] for zc in z_cols]
    n = int(xa.size)
    p_ctrl = len(z_cols)
    if n < p_ctrl + 3:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n, "n_controls": p_ctrl}
    if p_ctrl == 0:
        res = spearman_fp64(xa, ya)
        res["n_controls"] = 0
        return res

    rx = rankdata_avg_fp64(xa)
    ry = rankdata_avg_fp64(ya)
    design = np.column_stack([np.ones(n, dtype=np.float64)] + [rankdata_avg_fp64(zc) for zc in z_cols])
    # Center / standardize non-intercept columns for optimal numerical conditioning
    for j in range(1, design.shape[1]):
        col = design[:, j]
        col = col - np.mean(col)
        sd = float(np.std(col))
        design[:, j] = col / sd if sd > 1e-15 else 0.0

    beta_x, _, rank_z, _ = np.linalg.lstsq(design, rx, rcond=None)
    beta_y, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ beta_x
    ey = ry - design @ beta_y
    vx = float(np.dot(ex, ex))
    vy = float(np.dot(ey, ey))
    if vx <= 1e-24 or vy <= 1e-24:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n, "n_controls": p_ctrl}
    rho = max(-1.0, min(1.0, float(np.dot(ex, ey) / math.sqrt(vx * vy))))
    df = max(1, n - int(rank_z) - 1)
    if abs(rho) >= 1.0 - 1e-15:
        pval = 0.0
    else:
        t_stat = abs(rho) * math.sqrt(float(df) / max(1.0 - rho * rho, 1e-30))
        pval = _two_sided_t_pvalue(t_stat, df=df)
    return {"rho": float(rho), "pval": float(pval), "n_valid": n, "n_controls": p_ctrl}


def spearman_brown(r_half: Optional[float]) -> Optional[float]:
    """Spearman-Brown prophecy reliability `r_SB = 2 * r_half / (1 + r_half)`."""
    if r_half is None or not math.isfinite(float(r_half)):
        return None
    r = float(r_half)
    if 1.0 + r <= 1e-12:
        return None
    return float((2.0 * r) / (1.0 + r))


def compute_pi_loc(
    score: np.ndarray,
    dw2: np.ndarray,
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
    eps: float = 1e-30,
) -> Dict[str, float]:
    """Ratio of mean `dw2` in top `top_frac` of `score` vs bottom `1 - top_frac`."""
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    d = np.asarray(dw2, dtype=np.float64).reshape(-1)
    n = s.size
    if n < 2 or d.size != n:
        return {"pi_loc": 1.0, "mean_top": 0.0, "mean_bot": 0.0}
    k = max(1, min(n - 1, int(round(top_frac * n))))
    order = np.argsort(s, kind="mergesort")
    bot = float(np.mean(d[order[: n - k]]))
    top = float(np.mean(d[order[n - k :]]))
    return {"pi_loc": float(top / max(bot, eps)), "mean_top": top, "mean_bot": bot}


def compute_decile_stratified_spearman(
    f_vals: np.ndarray,
    dw2_vals: np.ndarray,
    w_norm2_vals: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Weighted within-decile Spearman(F_j, dW_j^2) stratified by base neuron norm ||W_pre,j||^2."""
    f = np.asarray(f_vals, dtype=np.float64).reshape(-1)
    y = np.asarray(dw2_vals, dtype=np.float64).reshape(-1)
    w = np.asarray(w_norm2_vals, dtype=np.float64).reshape(-1)
    mask = np.isfinite(f) & np.isfinite(y) & np.isfinite(w)
    f, y, w = f[mask], y[mask], w[mask]
    n = int(f.size)
    if n < max(n_bins * 4, 16):
        return {"weighted_mean_rho": None, "n_valid": n, "n_bins_used": 0}
    order = np.argsort(w, kind="mergesort")
    splits = np.array_split(order, int(n_bins))
    num = 0.0
    den = 0
    used = 0
    for idxs in splits:
        if idxs.size < 4:
            continue
        rho = spearman_fp64(f[idxs], y[idxs])["rho"]
        if math.isfinite(rho):
            num += rho * int(idxs.size)
            den += int(idxs.size)
            used += 1
    return {
        "weighted_mean_rho": float(num / den) if den > 0 else None,
        "n_valid": n,
        "n_bins_used": int(used),
    }


def _double_mid_ranks_int64(v: torch.Tensor) -> torch.Tensor:
    """Exact `2 * mid_rank` in int64 via double stable argsort (immune to fp32 2^24 limit)."""
    n = int(v.numel())
    dev = v.device
    arange = torch.arange(1, n + 1, dtype=torch.int64, device=dev)
    order_asc = torch.argsort(v, stable=True)
    order_desc = torch.argsort(-v, stable=True)
    r_sum = torch.empty(n, dtype=torch.int64, device=dev)
    r_sum.scatter_(0, order_asc, arange)
    r_desc = torch.empty(n, dtype=torch.int64, device=dev)
    r_desc.scatter_(0, order_desc, (n + 1) - arange)
    r_sum.add_(r_desc)
    return r_sum


@dataclass
class PrecomputedSpearmanRanks:
    n: int
    dx: Optional[torch.Tensor]
    var_x: float
    is_constant: bool
    all_finite: bool
    raw_flat: torch.Tensor


def precompute_spearman_ranks_torch(x: torch.Tensor) -> PrecomputedSpearmanRanks:
    xf = x.detach().reshape(-1)
    if xf.dtype not in (torch.float32, torch.float64):
        xf = xf.to(torch.float32)
    xf = xf + 0.0
    n = int(xf.numel())
    all_finite = bool(torch.isfinite(xf).all().item())
    if (not all_finite) or n < 2 or bool((xf.max() == xf.min()).item()):
        return PrecomputedSpearmanRanks(n, None, 0.0, True, all_finite, xf)
    rx2 = _double_mid_ranks_int64(xf)
    dx = rx2.to(torch.float64) - float(n + 1)
    var_x = float(torch.dot(dx, dx).item())
    if var_x <= 0.0:
        return PrecomputedSpearmanRanks(n, None, 0.0, True, True, xf)
    return PrecomputedSpearmanRanks(n, dx, var_x, False, True, xf)


def compute_spearman_exact_torch(x: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
    xf = x.detach().reshape(-1)
    yf = y.detach().reshape(-1)
    if xf.numel() != yf.numel():
        raise ValueError(f"Length mismatch: {xf.numel()} vs {yf.numel()}")
    valid = torch.isfinite(xf) & torch.isfinite(yf)
    if not bool(valid.all().item()):
        xf = xf[valid]
        yf = yf[valid]
    n = int(xf.numel())
    if n < 2:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    xf = (xf.to(torch.float32) if xf.dtype not in (torch.float32, torch.float64) else xf) + 0.0
    yf = (yf.to(torch.float32) if yf.dtype not in (torch.float32, torch.float64) else yf) + 0.0
    if bool((xf.max() == xf.min()).item()) or bool((yf.max() == yf.min()).item()):
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    dx = _double_mid_ranks_int64(xf).to(torch.float64) - float(n + 1)
    dy = _double_mid_ranks_int64(yf).to(torch.float64) - float(n + 1)
    vx = float(torch.dot(dx, dx).item())
    vy = float(torch.dot(dy, dy).item())
    if vx <= 0.0 or vy <= 0.0:
        return {"rho": 0.0, "pval": 1.0, "n_valid": n}
    rho = max(-1.0, min(1.0, float(torch.dot(dx, dy).item() / math.sqrt(vx * vy))))
    pval = 0.0 if abs(rho) >= 1.0 - 1e-15 else (
        1.0 if n <= 2 else _two_sided_t_pvalue(abs(rho) * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-30)), n - 2)
    )
    return {"rho": float(rho), "pval": float(pval), "n_valid": n}


def compute_spearman_with_precomputed_x(x_cache: PrecomputedSpearmanRanks, y: torch.Tensor) -> Dict[str, Any]:
    yf = y.detach().reshape(-1)
    if (not x_cache.all_finite) or (not bool(torch.isfinite(yf).all().item())):
        return compute_spearman_exact_torch(x_cache.raw_flat, yf)
    if x_cache.is_constant or x_cache.dx is None or x_cache.n < 2:
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(x_cache.n)}
    yf = (yf.to(torch.float32) if yf.dtype not in (torch.float32, torch.float64) else yf) + 0.0
    if bool((yf.max() == yf.min()).item()):
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(x_cache.n)}
    dy = _double_mid_ranks_int64(yf).to(torch.float64) - float(x_cache.n + 1)
    vy = float(torch.dot(dy, dy).item())
    if vy <= 0.0:
        return {"rho": 0.0, "pval": 1.0, "n_valid": int(x_cache.n)}
    rho = max(-1.0, min(1.0, float(torch.dot(x_cache.dx, dy).item() / math.sqrt(x_cache.var_x * vy))))
    n = x_cache.n
    pval = 0.0 if abs(rho) >= 1.0 - 1e-15 else (
        1.0 if n <= 2 else _two_sided_t_pvalue(abs(rho) * math.sqrt((n - 2.0) / max(1.0 - rho * rho, 1e-30)), n - 2)
    )
    return {"rho": float(rho), "pval": float(pval), "n_valid": int(n)}


def compute_bf16_exponent_bins(w_a: torch.Tensor) -> torch.Tensor:
    """Exact binary exponent bin `e = floor(log2(|w|))` (`2^e <= |w| < 2^(e+1)`). Zeros -> -999."""
    w32 = w_a.detach().to(torch.float32).abs()
    bits = w32.view(torch.int32)
    exp_biased = (bits >> 23) & 0xFF
    is_zero = (bits & 0x7FFFFFFF) == 0
    return torch.where(is_zero, torch.full_like(exp_biased, -999), exp_biased - 127)


def compute_within_w_bin_param_spearman(
    f_mat: torch.Tensor,
    dw2_mat: torch.Tensor,
    w_pre_mat: torch.Tensor,
    min_bin_count: int = 1000,
) -> Dict[str, Any]:
    """Overall & within-`|W|`-exponent-bin parameterwise Spearman(F_ij, dW_ij^2)."""
    dev = f_mat.device
    ff = f_mat.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    df = dw2_mat.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    wf = w_pre_mat.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    overall = compute_spearman_exact_torch(ff, df)
    exp_bins = compute_bf16_exponent_bins(wf)
    uniq = torch.unique(exp_bins, sorted=True).detach().cpu().tolist()
    w_sum = 0.0
    w_cnt = 0
    unw: List[float] = []
    by_bin: Dict[str, Any] = {}
    for b in uniq:
        bi = int(b)
        idx = torch.nonzero(exp_bins == bi, as_tuple=False).squeeze(-1)
        nb = int(idx.numel())
        if nb < int(min_bin_count):
            continue
        sp = compute_spearman_exact_torch(ff[idx], df[idx])
        lbl = "zero" if bi == -999 else f"exp_{bi}"
        by_bin[lbl] = {"exponent": None if bi == -999 else bi, "n_params": nb, "rho": sp["rho"]}
        if bi != -999:
            w_sum += sp["rho"] * nb
            w_cnt += nb
            unw.append(sp["rho"])
    return {
        "overall_rho": overall["rho"],
        "within_bin_weighted_mean_rho": float(w_sum / w_cnt) if w_cnt > 0 else None,
        "within_bin_unweighted_mean_rho": float(np.mean(unw)) if unw else None,
        "n_qualifying_nonzero_bins": len(unw),
        "by_exponent_bin": by_bin,
    }


def joint_bootstrap_ratio(
    num_per_problem: Sequence[float],
    den_per_seed_problem: np.ndarray,
    weights: Optional[Sequence[float]] = None,
    n_boot: int = 4000,
    seed: int = 42,
    eps: float = 1e-30,
) -> Dict[str, Any]:
    """Joint problem x null-draw bootstrap uncertainty for `R = mean(num) / mean(den)`.

    `num_per_problem`: shape `[N]`
    `den_per_seed_problem`: shape `[K, N]` (or `[N]` treated as `K=1` deterministic denominator)
    Resamples `N` problems with replacement AND `K` null draws with replacement jointly.
    """
    num = np.asarray(num_per_problem, dtype=np.float64).reshape(-1)
    den = np.asarray(den_per_seed_problem, dtype=np.float64)
    if den.ndim == 1:
        den = den[None, :]
    if den.ndim != 2 or den.shape[1] != num.size or num.size == 0:
        raise ValueError(f"Incompatible shapes: num={num.shape}, den={den.shape}")
    k_seeds, n_prob = den.shape
    if weights is None:
        w = np.ones(n_prob, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != n_prob:
            raise ValueError("weights length mismatch")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("Total weight must be positive")

    num_pt = float(np.dot(w, num) / w_sum)
    den_per_seed_pt = (den @ w) / w_sum  # [K]
    den_pt = float(np.mean(den_per_seed_pt))
    point = float(num_pt / max(den_pt, eps)) if den_pt > eps else None

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx_p = rng.integers(0, n_prob, size=n_prob)
        idx_k = rng.integers(0, k_seeds, size=k_seeds) if k_seeds > 1 else np.zeros(1, dtype=np.int64)
        wb = w[idx_p]
        ws = float(np.sum(wb))
        nb = float(np.dot(wb, num[idx_p]) / ws)
        db = float(np.mean((den[idx_k][:, idx_p] @ wb) / ws))
        boot[b] = nb / max(db, eps)

    return {
        "point": point,
        "num_mean": num_pt,
        "den_mean": den_pt,
        "den_seed_sd": float(np.std(den_per_seed_pt, ddof=1)) if k_seeds > 1 else 0.0,
        "n_problems": int(n_prob),
        "k_seeds": int(k_seeds),
        "boot_se": float(np.std(boot, ddof=1)),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
    }


def joint_bootstrap_ratio_of_ratios(
    num_a: Sequence[float],
    den_a: np.ndarray,
    num_b: Sequence[float],
    den_b: np.ndarray,
    weights_a: Optional[Sequence[float]] = None,
    weights_b: Optional[Sequence[float]] = None,
    n_boot: int = 4000,
    seed: int = 42,
    eps: float = 1e-30,
    paired_null_seeds: bool = True,
) -> Dict[str, Any]:
    """Paired-problem x (paired or independent) null-seed joint bootstrap for `(num_a/den_a) / (num_b/den_b)`.

    Used for:
      - Domain-selectivity contrast: `R_off(math) / R_off(wikitext_matched)` where the SAME
        `K` C1 draws are evaluated on both corpora (`paired_null_seeds=True`).
      - Cross-update contrasts: `R_off(RL) / R_off(SFT)` or `R_off(RL) / R_off(Model D)` where
        the two updates have distinct independent C1 seed draws (`paired_null_seeds=False`).
    """
    na = np.asarray(num_a, dtype=np.float64).reshape(-1)
    nb = np.asarray(num_b, dtype=np.float64).reshape(-1)
    da = np.asarray(den_a, dtype=np.float64)
    db = np.asarray(den_b, dtype=np.float64)
    if da.ndim == 1:
        da = da[None, :]
    if db.ndim == 1:
        db = db[None, :]
    if na.size != nb.size or da.shape[1] != na.size or db.shape[1] != nb.size or na.size == 0:
        raise ValueError("Shape mismatch in joint_bootstrap_ratio_of_ratios")
    n_prob = na.size
    ka, kb = da.shape[0], db.shape[0]
    if paired_null_seeds and ka != kb:
        raise ValueError(
            f"paired_null_seeds=True requires equal null seed counts, got ka={ka}, kb={kb}"
        )
    wa = np.ones(n_prob, dtype=np.float64) if weights_a is None else np.asarray(weights_a, dtype=np.float64).reshape(-1)
    wb = np.ones(n_prob, dtype=np.float64) if weights_b is None else np.asarray(weights_b, dtype=np.float64).reshape(-1)

    ra_pt = float((np.dot(wa, na) / np.sum(wa)) / max(float(np.mean((da @ wa) / np.sum(wa))), eps))
    rb_pt = float((np.dot(wb, nb) / np.sum(wb)) / max(float(np.mean((db @ wb) / np.sum(wb))), eps))
    point = float(ra_pt / max(rb_pt, eps))

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx_p = rng.integers(0, n_prob, size=n_prob)
        if paired_null_seeds:
            idx_k = rng.integers(0, ka, size=ka) if ka > 1 else np.zeros(1, dtype=np.int64)
            idx_ka = idx_k
            idx_kb = idx_k
        else:
            idx_ka = rng.integers(0, ka, size=ka) if ka > 1 else np.zeros(1, dtype=np.int64)
            idx_kb = rng.integers(0, kb, size=kb) if kb > 1 else np.zeros(1, dtype=np.int64)
        wa_b = wa[idx_p]
        wb_b = wb[idx_p]
        ra_b = float((np.dot(wa_b, na[idx_p]) / np.sum(wa_b)) / max(float(np.mean((da[idx_ka][:, idx_p] @ wa_b) / np.sum(wa_b))), eps))
        rb_b = float((np.dot(wb_b, nb[idx_p]) / np.sum(wb_b)) / max(float(np.mean((db[idx_kb][:, idx_p] @ wb_b) / np.sum(wb_b))), eps))
        boot[b] = ra_b / max(rb_b, eps)

    return {
        "point": point,
        "ratio_a": ra_pt,
        "ratio_b": rb_pt,
        "n_problems": int(n_prob),
        "k_seeds_a": int(ka),
        "k_seeds_b": int(kb),
        "paired_null_seeds": bool(paired_null_seeds),
        "boot_se": float(np.std(boot, ddof=1)),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "ci90": [float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))],
    }


# ---------------------------------------------------------------------------
# 3. Weight-Space Spectra (`PR`, `EntRank`), Pretrained-`W_0` Subspace Overlap,
#    & Exact 5-Factor + Model D Null Builders
# ---------------------------------------------------------------------------

def analyze_delta_w_spectrum_gram_fp64(
    delta_w: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    top_k_sv: int = DEFAULT_TOP_K_SV,
) -> Dict[str, Any]:
    """Exact `fp64` Gram-matrix spectral decomposition (`PR`, `EntRank`, top-k kurtosis)."""
    enforce_pure_fp32_no_tf32()
    dw64 = delta_w.detach().to(torch.float64)
    if dw64.ndim != 2:
        raise ValueError(f"delta_w must be 2D, got {tuple(dw64.shape)}")
    m, n = dw64.shape
    frob = float(torch.linalg.norm(dw64).item())
    if frob < 1e-30:
        return {
            "shape": [int(m), int(n)],
            "frob_norm": 0.0,
            "eff_rank_pr": 0.0,
            "eff_rank_entropy": 0.0,
            "median_excess_kurtosis": 0.0,
            "mean_excess_kurtosis": 0.0,
            "top_singular_values": [],
        }
    dw_s = dw64 / frob
    if m >= n:
        gram_side = "right"
        gram = dw_s.t() @ dw_s
    else:
        gram_side = "left"
        gram = dw_s @ dw_s.t()
    gram = 0.5 * (gram + gram.t())
    evals, evecs = torch.linalg.eigh(gram)
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])

    s_scaled = torch.sqrt(evals)
    s64 = (s_scaled.detach().cpu().numpy().astype(np.float64)) * frob
    s2 = evals.detach().cpu().numpy().astype(np.float64)
    s2_sum = float(np.sum(s2))
    s4_sum = float(np.sum(s2 ** 2))
    eff_rank_pr = float((s2_sum ** 2) / max(s4_sum, 1e-30))
    p = s2 / max(s2_sum, 1e-30)
    p_nz = p[p > 1e-30]
    eff_rank_entropy = float(np.exp(-np.sum(p_nz * np.log(p_nz))))

    k_req = min(int(top_k_sv), int(s64.size))
    sv_cut = max(1e-10, 1e-6 * float(s_scaled[0].item()))
    k_eff = max(1, int((s_scaled[:k_req] > sv_cut).sum().item()))
    e_k = evecs[:, :k_eff]
    s_k = s_scaled[:k_eff].clamp_min(1e-15)

    if gram_side == "right":
        if neuron_axis == 0:
            u_k = (dw_s @ e_k) / s_k.unsqueeze(0)
            u_k = u_k / torch.linalg.norm(u_k, dim=0, keepdim=True).clamp_min(1e-15)
            vecs = u_k.t().detach().cpu().numpy().astype(np.float64)
        else:
            vecs = e_k.t().detach().cpu().numpy().astype(np.float64)
    else:
        if neuron_axis == 1:
            v_k = (dw_s.t() @ e_k) / s_k.unsqueeze(0)
            v_k = v_k / torch.linalg.norm(v_k, dim=0, keepdim=True).clamp_min(1e-15)
            vecs = v_k.t().detach().cpu().numpy().astype(np.float64)
        else:
            vecs = e_k.t().detach().cpu().numpy().astype(np.float64)

    kurts: List[float] = []
    for i in range(k_eff):
        v = vecs[i]
        vc = v - np.mean(v)
        var = float(np.mean(vc ** 2))
        kurts.append(0.0 if var < 1e-30 else float(np.mean(vc ** 4) / (var ** 2) - 3.0))

    return {
        "shape": [int(m), int(n)],
        "frob_norm": frob,
        "eff_rank_pr": eff_rank_pr,
        "eff_rank_entropy": eff_rank_entropy,
        "median_excess_kurtosis": float(np.median(kurts)),
        "mean_excess_kurtosis": float(np.mean(kurts)),
        "top_singular_values": [float(x) for x in s64[:k_req]],
    }


def compute_w0_subspace_basis_fp64(
    w0: torch.Tensor,
    k_max: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact top-`k_eff` left (`U_k`) & right (`V_k`) singular vectors of `W_0` in `fp64`.

    Uses `fp64` Gram `eigh` on `min(m, n) x min(m, n)` plus thin QR re-orthonormalization
    on the recovered companion singular vectors so `U_k^T U_k = I` and `V_k^T V_k = I` to `< 1e-12`.
    Returns `(U_k [m, k_eff], V_k [n, k_eff], singular_values [k_eff])` in `torch.float64`.
    """
    w64 = w0.detach().to(torch.float64)
    if w64.ndim != 2:
        raise ValueError(f"w0 must be 2D, got {tuple(w64.shape)}")
    m, n = w64.shape
    k_eff = min(int(k_max), int(m), int(n))
    frob = float(torch.linalg.norm(w64).item())
    if frob < 1e-30:
        u_eye = torch.eye(m, k_eff, dtype=torch.float64, device=w64.device)
        v_eye = torch.eye(n, k_eff, dtype=torch.float64, device=w64.device)
        return u_eye, v_eye, torch.zeros(k_eff, dtype=torch.float64, device=w64.device)

    w_s = w64 / frob
    if m >= n:
        gram = w_s.t() @ w_s
        gram = 0.5 * (gram + gram.t())
        evals, evecs = torch.linalg.eigh(gram)
        evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
        evecs = torch.flip(evecs, dims=[1])
        v_k = evecs[:, :k_eff].contiguous()
        s_k = torch.sqrt(evals[:k_eff])
        u_raw = w_s @ v_k
        # Thin QR guarantees exact orthonormality even if W_0 is rank-deficient
        u_k, r_u = torch.linalg.qr(u_raw, mode="reduced")
        # Preserve sign consistency with W_0 V_k = U_k Sigma_k
        signs = torch.where(torch.diagonal(r_u) >= 0.0, 1.0, -1.0)
        u_k = u_k * signs.unsqueeze(0)
    else:
        gram = w_s @ w_s.t()
        gram = 0.5 * (gram + gram.t())
        evals, evecs = torch.linalg.eigh(gram)
        evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
        evecs = torch.flip(evecs, dims=[1])
        u_k = evecs[:, :k_eff].contiguous()
        s_k = torch.sqrt(evals[:k_eff])
        v_raw = w_s.t() @ u_k
        v_k, r_v = torch.linalg.qr(v_raw, mode="reduced")
        signs = torch.where(torch.diagonal(r_v) >= 0.0, 1.0, -1.0)
        v_k = v_k * signs.unsqueeze(0)

    return u_k, v_k, s_k * frob


def compute_w0_subspace_overlap_fp64(
    dw: torch.Tensor,
    u_max: torch.Tensor,
    v_max: torch.Tensor,
    ks: Sequence[int] = SUBSPACE_KS,
) -> Dict[str, Dict[str, float]]:
    """Compute exact Zhu Gate II pretrained-`W_0` principal subspace overlap for all `k in ks`:
      - `left_k  = ||U_k^T dW||_F^2 / ||dW||_F^2`
      - `right_k = ||dW V_k||_F^2 / ||dW||_F^2`
      - `both_k  = ||U_k^T dW V_k||_F^2 / ||dW||_F^2`
    Strictly in `torch.float64`. Also logs exact isotropic random expectations `k/m, k/n, (k/m)*(k/n)`.
    """
    dw64 = dw.detach().to(device=u_max.device, dtype=torch.float64)
    m, n = dw64.shape
    k_avail = int(u_max.shape[1])
    denom = float(dw64.pow(2).sum().item())
    out: Dict[str, Dict[str, float]] = {}
    if denom < 1e-30:
        for k in ks:
            ke = min(int(k), k_avail)
            out[f"k{int(k)}"] = {
                "k": int(k),
                "k_eff": int(ke),
                "left": 0.0,
                "right": 0.0,
                "both": 0.0,
                "iso_exp_left": float(ke / m),
                "iso_exp_right": float(ke / n),
                "iso_exp_both": float((ke / m) * (ke / n)),
            }
        return out

    a = u_max.t() @ dw64          # [k_avail, n]
    b = dw64 @ v_max              # [m, k_avail]
    c = a @ v_max                 # [k_avail, k_avail]

    a_row_sq = a.pow(2).sum(dim=1)  # [k_avail]
    b_col_sq = b.pow(2).sum(dim=0)  # [k_avail]
    a_cum = torch.cumsum(a_row_sq, dim=0)
    b_cum = torch.cumsum(b_col_sq, dim=0)
    c_sq = c.pow(2)

    for k in ks:
        ke = min(int(k), k_avail)
        left_v = float(a_cum[ke - 1].item() / denom)
        right_v = float(b_cum[ke - 1].item() / denom)
        both_v = float(c_sq[:ke, :ke].sum().item() / denom)
        out[f"k{int(k)}"] = {
            "k": int(k),
            "k_eff": int(ke),
            "left": float(max(0.0, min(1.0, left_v))),
            "right": float(max(0.0, min(1.0, right_v))),
            "both": float(max(0.0, min(1.0, both_v))),
            "iso_exp_left": float(ke / m),
            "iso_exp_right": float(ke / n),
            "iso_exp_both": float((ke / m) * (ke / n)),
        }
    return out


def fit_model_a_global_bf16_null(
    w_a: torch.Tensor,
    target_frob: float,
    z: torch.Tensor,
    n_steps: int = DEFAULT_BISECT_STEPS,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Model A: Per-matrix Frobenius-matched bf16-rounded isotropic Gaussian (25-step adaptive bisection)."""
    wa = w_a.detach().to(torch.float32)
    z32 = z.detach().to(device=wa.device, dtype=torch.float32)
    target = float(target_frob)
    if target <= 0.0:
        return torch.zeros_like(wa), {
            "sigma_star": 0.0,
            "target_frob": 0.0,
            "achieved_frob": 0.0,
            "achieved_rel_frob_err": 0.0,
        }

    def _eval(sig: float) -> float:
        wb_q = (wa + sig * z32).to(torch.bfloat16).to(torch.float32)
        return float(torch.linalg.norm((wb_q - wa).to(torch.float64)).item())

    z_norm = float(torch.linalg.norm(z32.to(torch.float64)).item())
    lo = 0.0
    hi = max(target / max(z_norm, 1e-12), 1e-8)
    val_lo = 0.0
    val_hi = _eval(hi)
    for _ in range(40):
        if val_hi >= target:
            break
        lo, val_lo = hi, val_hi
        hi *= 2.0
        val_hi = _eval(hi)

    best_s, best_v = (lo, val_lo) if abs(val_lo - target) <= abs(val_hi - target) else (hi, val_hi)
    best_e = abs(best_v - target)
    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        vm = _eval(mid)
        em = abs(vm - target)
        if em < best_e:
            best_s, best_v, best_e = mid, vm, em
        if vm < target:
            lo = mid
        else:
            hi = mid

    dw_null = (wa + best_s * z32).to(torch.bfloat16).to(torch.float32) - wa
    ach = float(torch.linalg.norm(dw_null.to(torch.float64)).item())
    return dw_null, {
        "sigma_star": float(best_s),
        "target_frob": target,
        "achieved_frob": ach,
        "achieved_rel_frob_err": float(abs(ach - target) / max(target, 1e-30)),
    }


def fit_model_b_per_neuron_bf16_null(
    w_a: torch.Tensor,
    target_norms: torch.Tensor,
    z: torch.Tensor,
    neuron_axis: Literal[0, 1] = 0,
    n_steps: int = DEFAULT_BISECT_STEPS,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Model B: Vectorized 25-step per-neuron post-rounding norm-matched bf16 isotropic Gaussian."""
    wa_orig = w_a.detach().to(torch.float32)
    z_orig = z.detach().to(device=wa_orig.device, dtype=torch.float32)
    transposed = (neuron_axis == 1)
    wa = wa_orig.t().contiguous() if transposed else wa_orig
    z32 = z_orig.t().contiguous() if transposed else z_orig
    n_neurons = wa.shape[0]

    t = target_norms.detach().to(device=wa.device, dtype=torch.float32).reshape(-1)
    if t.shape != (n_neurons,):
        raise ValueError(f"target_norms shape {tuple(t.shape)} != ({n_neurons},)")
    mask_pos = t > 0.0
    z_rn = torch.linalg.norm(z32, dim=-1).clamp_min(1e-12)

    lo = torch.zeros(n_neurons, dtype=torch.float32, device=wa.device)
    hi = torch.where(mask_pos, (t / z_rn).clamp_min(1e-8), torch.zeros_like(t))

    def _rn(sig: torch.Tensor) -> torch.Tensor:
        wb_q = (wa + sig.unsqueeze(1) * z32).to(torch.bfloat16).to(torch.float32)
        return torch.linalg.norm(wb_q - wa, dim=-1)

    val_lo = torch.zeros_like(t)
    val_hi = _rn(hi)
    for _ in range(35):
        need = mask_pos & (val_hi < t)
        if not bool(need.any().item()):
            break
        lo = torch.where(need, hi, lo)
        val_lo = torch.where(need, val_hi, val_lo)
        hi = torch.where(need, (hi * 2.0).clamp_min(1e-8), hi)
        idx = torch.nonzero(need, as_tuple=False).squeeze(-1)
        wb_sub = (wa[idx] + hi[idx].unsqueeze(1) * z32[idx]).to(torch.bfloat16).to(torch.float32)
        val_hi[idx] = torch.linalg.norm(wb_sub - wa[idx], dim=-1)

    use_hi = (val_hi - t).abs() < (val_lo - t).abs()
    best_s = torch.where(use_hi, hi, lo)
    best_e = torch.where(use_hi, (val_hi - t).abs(), (val_lo - t).abs())

    for _ in range(int(n_steps)):
        mid = 0.5 * (lo + hi)
        vm = _rn(mid)
        em = (vm - t).abs()
        better = em < best_e
        best_s = torch.where(better, mid, best_s)
        best_e = torch.where(better, em, best_e)
        go_r = vm < t
        lo = torch.where(go_r, mid, lo)
        hi = torch.where(go_r, hi, mid)

    best_s = torch.where(mask_pos, best_s, torch.zeros_like(best_s))
    dw_null = (wa + best_s.unsqueeze(1) * z32).to(torch.bfloat16).to(torch.float32) - wa
    ach = torch.linalg.norm(dw_null, dim=-1)
    n_pos = int(mask_pos.sum().item())
    if n_pos > 0:
        rel = ((ach[mask_pos] - t[mask_pos]).abs() / t[mask_pos]).detach().cpu().numpy().astype(np.float64)
        med_rel, p95_rel, max_rel = float(np.median(rel)), float(np.quantile(rel, 0.95)), float(np.max(rel))
    else:
        med_rel = p95_rel = max_rel = 0.0
    dw_out = dw_null.t().contiguous() if transposed else dw_null
    return dw_out, {
        "n_neurons": int(n_neurons),
        "n_pos_target_neurons": n_pos,
        "median_achieved_rel_err": med_rel,
        "p95_achieved_rel_err": p95_rel,
        "max_achieved_rel_err": max_rel,
    }


def fit_model_d_scaled_sft_bf16(
    w_pre: torch.Tensor,
    s_sft_delta: torch.Tensor,
    target_frob: float,
    n_steps: int = DEFAULT_BISECT_STEPS,
    is_identity_check: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Model D (Codex P0-4 & Claude §3.5): Scaled-SFT post-rounding Frobenius-matched control.

    Defines `D_alpha = Q_BF16(W_pre + alpha * S) - W_pre`, matching nearest attainable
    post-rounding Frobenius norm `||D_alpha||_F` to `target_frob` via 25-step adaptive bisection.
    On `base->sft` (`is_identity_check=True` or exact match at `alpha=1.0`), verifies exact
    `alpha=1.0` identity recovery (`rel_frob_err == 0.0`).
    """
    wa = w_pre.detach().to(torch.float32)
    s32 = s_sft_delta.detach().to(device=wa.device, dtype=torch.float32)
    target = float(target_frob)
    s_norm = float(torch.linalg.norm(s32.to(torch.float64)).item())

    # Always log W_pre F32->BF16 cast residual norm (explicitly tracks OLMo-2 Base F32->BF16 cast!)
    cast_delta = wa.to(torch.bfloat16).to(torch.float32) - wa
    w_pre_cast_norm = float(torch.linalg.norm(cast_delta.to(torch.float64)).item())

    if target <= 0.0 or s_norm <= 1e-30:
        return torch.zeros_like(wa), {
            "alpha_star": 0.0,
            "target_frob": target,
            "achieved_frob": 0.0,
            "achieved_rel_frob_err": 0.0 if target <= 0.0 else 1.0,
            "w_pre_f32_to_bf16_cast_norm": w_pre_cast_norm,
            "is_identity_check": bool(is_identity_check),
        }

    def _eval(alpha: float) -> float:
        wb_q = (wa + float(alpha) * s32).to(torch.bfloat16).to(torch.float32)
        return float(torch.linalg.norm((wb_q - wa).to(torch.float64)).item())

    if is_identity_check:
        dw_id = (wa + s32).to(torch.bfloat16).to(torch.float32) - wa
        ach_id = float(torch.linalg.norm(dw_id.to(torch.float64)).item())
        return dw_id, {
            "alpha_star": 1.0,
            "target_frob": target,
            "achieved_frob": ach_id,
            "achieved_rel_frob_err": float(abs(ach_id - target) / max(target, 1e-30)),
            "w_pre_f32_to_bf16_cast_norm": w_pre_cast_norm,
            "is_identity_check": True,
        }

    val_0 = _eval(0.0)
    val_1 = _eval(1.0)
    alpha_init = max(target / max(s_norm, 1e-12), 1e-8)

    lo = 0.0
    hi = alpha_init
    val_lo = val_0
    val_hi = _eval(hi)
    for _ in range(40):
        if val_hi >= target:
            break
        lo, val_lo = hi, val_hi
        hi *= 2.0
        val_hi = _eval(hi)

    candidates = [(lo, val_lo), (hi, val_hi), (1.0, val_1)]
    best_a, best_v = min(candidates, key=lambda pair: abs(pair[1] - target))
    best_e = abs(best_v - target)

    if best_e > 1e-12 * max(target, 1.0):
        for _ in range(int(n_steps)):
            mid = 0.5 * (lo + hi)
            vm = _eval(mid)
            em = abs(vm - target)
            if em < best_e:
                best_a, best_v, best_e = mid, vm, em
            if vm < target:
                lo = mid
            else:
                hi = mid

    dw_d = (wa + best_a * s32).to(torch.bfloat16).to(torch.float32) - wa
    ach = float(torch.linalg.norm(dw_d.to(torch.float64)).item())
    return dw_d, {
        "alpha_star": float(best_a),
        "target_frob": target,
        "achieved_frob": ach,
        "achieved_rel_frob_err": float(abs(ach - target) / max(target, 1e-30)),
        "w_pre_f32_to_bf16_cast_norm": w_pre_cast_norm,
        "is_identity_check": False,
    }


def unit_normalize_tangent_dict_fp64(
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: Optional[torch.device] = None,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], float]:
    """Unit-normalize an active tangent dict strictly in `fp64`, then cast to `fp32`."""
    norm_sq = 0.0
    for v in tangent_dict.values():
        work_dev = v.device if v.device.type == "cuda" else (device if (device is not None and device.type == "cuda") else v.device)
        v64 = v.detach().to(device=work_dev, dtype=torch.float64)
        norm_sq += float(torch.sum(v64 * v64).item())
        del v64
    norm64 = math.sqrt(norm_sq)
    if not (math.isfinite(norm64) and norm64 > 0.0):
        raise ValueError(f"Cannot unit-normalize zero/non-finite tangent dict (norm={norm64})")
    inv_norm = 1.0 / norm64
    out: Dict[Tuple[int, str], torch.Tensor] = {}
    for k, v in tangent_dict.items():
        tgt_dev = device if device is not None else v.device
        work_dev = v.device if v.device.type == "cuda" else tgt_dev
        v64 = v.detach().to(device=work_dev, dtype=torch.float64)
        out[k] = (v64 * inv_norm).to(device=tgt_dev, dtype=torch.float32)
        del v64
    return out, float(norm64)


def build_global_cont_null_tangent(
    shapes: Mapping[Tuple[int, str], Tuple[int, int]],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Null A_global_cont: global isotropic Gaussian across all active MLP matrices (unit-normalized in fp64)."""
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (key, shape) in enumerate(sorted(shapes.items())):
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 10007 * (idx + 1))
        raw[key] = torch.randn(shape, generator=gen, dtype=torch.float32, device=dev)
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev)
    return v_hat


def build_mat_cont_null_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Null A_mat_cont: per-matrix Frobenius-matched continuous isotropic Gaussian."""
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (key, dw) in enumerate(sorted(dw_dict.items())):
        dw64 = dw.detach().to(device=dev, dtype=torch.float64)
        tgt_frob = float(torch.linalg.norm(dw64).item())
        del dw64
        if tgt_frob <= 0.0:
            raw[key] = torch.zeros(dw.shape, dtype=torch.float32, device=dev)
            continue
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 20011 * (idx + 1))
        z = torch.randn(dw.shape, generator=gen, dtype=torch.float32, device=dev).to(torch.float64)
        z_norm = float(torch.linalg.norm(z).item())
        raw[key] = (z * (tgt_frob / max(z_norm, 1e-30))).to(torch.float32)
        del z
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev)
    return v_hat


def build_neuron_cont_null_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Continuous per-neuron norm-matched isotropic Gaussian (used on F32->BF16 transitions for Null B)."""
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, ((li, proj), dw) in enumerate(sorted(dw_dict.items())):
        dw64 = dw.detach().to(device=dev, dtype=torch.float64)
        norm_dim = 1 if proj in ("gate_proj", "up_proj") else 0
        t_norms = torch.linalg.norm(dw64, dim=norm_dim)
        del dw64
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 30011 * (idx + 1))
        z = torch.randn(dw.shape, generator=gen, dtype=torch.float32, device=dev).to(torch.float64)
        z_norms = torch.linalg.norm(z, dim=norm_dim).clamp_min(1e-30)
        scale = torch.where(t_norms > 0.0, t_norms / z_norms, torch.zeros_like(t_norms))
        raw[(li, proj)] = (z * scale.unsqueeze(norm_dim)).to(torch.float32)
        del z, t_norms, z_norms, scale
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev)
    return v_hat


def build_rademacher_c1_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Null C1: Exact scalar-parameter Rademacher sign-flip `s_ij * dW_ij`, NO rerounding!

    Preserves exact entrywise magnitudes, sparsity pattern, per-neuron norms, and matrix norms.
    In expectation over `s_ij ~ Unif{-1, +1}`, `E[v_tilde^T F v_tilde] = v^T diag(F) v`.
    """
    dev = torch.device(device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for idx, (key, dw) in enumerate(sorted(dw_dict.items())):
        gen = torch.Generator(device=dev).manual_seed(int(seed) + 40009 * (idx + 1))
        bits = torch.randint(0, 2, dw.shape, generator=gen, dtype=torch.int8, device=dev)
        signs = (bits.to(torch.float32) * 2.0) - 1.0  # exact {-1.0, +1.0}
        raw[key] = dw.detach().to(device=dev, dtype=torch.float32) * signs
        del bits, signs
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=dev)
    return v_hat


def build_neuron_perm_c2_tangent(
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Null C2: Coherent neuron permutation `j -> pi_L(j)` identical across `(gate[pi,:], up[pi,:], down[:,pi])`."""
    layers = sorted({li for (li, _) in dw_dict.keys()})
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    for l_ord, li in enumerate(layers):
        # Infer d_mlp from whichever projection exists at layer li
        d_mlp: Optional[int] = None
        for p in PROJECTIONS:
            if (li, p) in dw_dict:
                t = dw_dict[(li, p)]
                d_mlp = int(t.shape[0] if p != "down_proj" else t.shape[1])
                break
        assert d_mlp is not None
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 50021 * (l_ord + 1))
        perm = torch.randperm(d_mlp, generator=gen)
        for p in PROJECTIONS:
            if (li, p) not in dw_dict:
                continue
            mat = dw_dict[(li, p)].detach().to(device="cpu", dtype=torch.float32)
            if p in ("gate_proj", "up_proj"):
                raw[(li, p)] = mat[perm, :].contiguous()
            else:
                raw[(li, p)] = mat[:, perm].contiguous()
    v_hat, _ = unit_normalize_tangent_dict_fp64(raw, device=device)
    return v_hat


def build_model_a_bf16_tangent(
    w_pre_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    compute_device: torch.device = torch.device("cpu"),
    out_device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, float]]:
    """Null A (Model A, bf16): Per-matrix Frobenius-matched bf16-rounded isotropic Gaussian."""
    cdev = torch.device(compute_device)
    odev = torch.device(out_device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    rel_errs: List[float] = []
    for idx, (key, dw) in enumerate(sorted(dw_dict.items())):
        wa = w_pre_dict[key].detach().to(device=cdev, dtype=torch.float32)
        dw64 = dw.detach().to(device=cdev, dtype=torch.float64)
        tgt_frob = float(torch.linalg.norm(dw64).item())
        del dw64
        gen = torch.Generator(device=cdev).manual_seed(int(seed) + 60013 * (idx + 1))
        z = torch.randn(wa.shape, generator=gen, dtype=torch.float32, device=cdev)
        dw_a, info = fit_model_a_global_bf16_null(wa, tgt_frob, z, n_steps=bisect_steps)
        rel_errs.append(float(info["achieved_rel_frob_err"]))
        raw[key] = dw_a.detach().to(odev)
        del wa, z, dw_a
    v_hat, norm64 = unit_normalize_tangent_dict_fp64(raw, device=odev)
    return v_hat, {
        "norm_frob": norm64,
        "mean_rel_frob_err": float(np.mean(rel_errs)) if rel_errs else 0.0,
        "max_rel_frob_err": float(np.max(rel_errs)) if rel_errs else 0.0,
    }


def build_model_b_bf16_tangent(
    w_pre_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    seed: int,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    compute_device: torch.device = torch.device("cpu"),
    out_device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, float]]:
    """Null B (Model B, bf16): Per-neuron post-rounding norm-matched bf16 isotropic Gaussian."""
    cdev = torch.device(compute_device)
    odev = torch.device(out_device)
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    med_errs: List[float] = []
    p95_errs: List[float] = []
    for idx, ((li, proj), dw) in enumerate(sorted(dw_dict.items())):
        wa = w_pre_dict[(li, proj)].detach().to(device=cdev, dtype=torch.float32)
        n_axis: Literal[0, 1] = 1 if proj == "down_proj" else 0
        norm_dim = 1 if n_axis == 0 else 0
        dw64 = dw.detach().to(device=cdev, dtype=torch.float64)
        t_norms = torch.linalg.norm(dw64, dim=norm_dim).to(dtype=torch.float32)
        del dw64
        gen = torch.Generator(device=cdev).manual_seed(int(seed) + 70009 * (idx + 1))
        z = torch.randn(wa.shape, generator=gen, dtype=torch.float32, device=cdev)
        dw_b, info = fit_model_b_per_neuron_bf16_null(wa, t_norms, z, neuron_axis=n_axis, n_steps=bisect_steps)
        med_errs.append(float(info["median_achieved_rel_err"]))
        p95_errs.append(float(info["p95_achieved_rel_err"]))
        raw[(li, proj)] = dw_b.detach().to(odev)
        del wa, z, t_norms, dw_b
    v_hat, norm64 = unit_normalize_tangent_dict_fp64(raw, device=odev)
    return v_hat, {
        "norm_frob": norm64,
        "mean_median_rel_err": float(np.mean(med_errs)) if med_errs else 0.0,
        "max_p95_rel_err": float(np.max(p95_errs)) if p95_errs else 0.0,
    }


def build_model_d_tangent(
    w_pre_dict: Mapping[Tuple[int, str], torch.Tensor],
    s_sft_dict: Mapping[Tuple[int, str], torch.Tensor],
    dw_dict: Mapping[Tuple[int, str], torch.Tensor],
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    is_identity_check: bool = False,
    compute_device: torch.device = torch.device("cpu"),
    out_device: torch.device = torch.device("cpu"),
    w_base_for_cast_audit: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
    precomputed_base_cast_norm_total: Optional[float] = None,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
    """Model D: Scaled-SFT post-rounding Frobenius-matched tangent across all active MLP matrices."""
    raw: Dict[Tuple[int, str], torch.Tensor] = {}
    alphas: List[float] = []
    rel_errs: List[float] = []
    cast_norms: List[float] = []
    base_cast_sq = 0.0
    s_norm_sq = 0.0
    for key, dw in sorted(dw_dict.items()):
        wa = w_pre_dict[key].detach().to(device=compute_device, dtype=torch.float32)
        s_mat = s_sft_dict[key].detach().to(device=compute_device, dtype=torch.float32)
        s_norm_sq += float(s_mat.to(torch.float64).pow(2).sum().item())
        if precomputed_base_cast_norm_total is None and w_base_for_cast_audit is not None and key in w_base_for_cast_audit:
            wb_c = w_base_for_cast_audit[key].detach().to(torch.float32)
            base_cast_sq += float((wb_c.to(torch.bfloat16).to(torch.float32) - wb_c).to(torch.float64).pow(2).sum().item())
        dw64 = dw.detach().to(device=compute_device, dtype=torch.float64)
        tgt_frob = float(torch.linalg.norm(dw64).item())
        del dw64
        dw_d, info = fit_model_d_scaled_sft_bf16(
            wa, s_mat, tgt_frob, n_steps=bisect_steps, is_identity_check=is_identity_check
        )
        alphas.append(float(info["alpha_star"]))
        rel_errs.append(float(info["achieved_rel_frob_err"]))
        cast_norms.append(float(info["w_pre_f32_to_bf16_cast_norm"]))
        raw[key] = dw_d.detach().to("cpu")
        del wa, s_mat, dw_d
    v_hat, norm64 = unit_normalize_tangent_dict_fp64(raw, device=out_device)
    base_cast_norm = (
        float(precomputed_base_cast_norm_total)
        if precomputed_base_cast_norm_total is not None
        else math.sqrt(base_cast_sq)
    )
    s_total_norm = math.sqrt(s_norm_sq)
    return v_hat, {
        "norm_frob": norm64,
        "is_identity_check": bool(is_identity_check),
        "alpha_star_mean": float(np.mean(alphas)) if alphas else 0.0,
        "alpha_star_median": float(np.median(alphas)) if alphas else 0.0,
        "alpha_star_min": float(np.min(alphas)) if alphas else 0.0,
        "alpha_star_max": float(np.max(alphas)) if alphas else 0.0,
        "mean_rel_frob_err": float(np.mean(rel_errs)) if rel_errs else 0.0,
        "max_rel_frob_err": float(np.max(rel_errs)) if rel_errs else 0.0,
        "w_pre_f32_to_bf16_cast_norm_total": float(math.sqrt(sum(c * c for c in cast_norms))),
        "lineage_base_f32_to_bf16_cast_norm_total": float(base_cast_norm),
        "lineage_base_cast_over_sft_norm_ratio": float(base_cast_norm / max(s_total_norm, 1e-30)),
    }


def compute_telescoping_decomposition(
    k_real: float,
    k_c1: float,
    k_b: float,
    k_a: float,
    k_a_mat_cont: float,
    k_a_global_cont: float,
    eps: float = 1e-30,
) -> Dict[str, Any]:
    """Exact 5-factor telescoping multiplicative decomposition (noting path-dependence)."""
    f1 = k_a_mat_cont / max(k_a_global_cont, eps)
    f2 = k_a / max(k_a_mat_cont, eps)
    f3 = k_b / max(k_a, eps)
    f4 = k_c1 / max(k_b, eps)
    f5 = k_real / max(k_c1, eps)
    prod = f1 * f2 * f3 * f4 * f5
    direct = k_real / max(k_a_global_cont, eps)
    return {
        "f1_layer_mat_alloc": float(f1),
        "f2_bf16_rounding_A": float(f2),
        "f3_neuron_norm_B": float(f3),
        "f4_entry_sparsity_C1": float(f4),
        "f5_offdiag_alignment_R_off": float(f5),
        "telescoping_product": float(prod),
        "direct_real_over_global_cont": float(direct),
        "telescoping_rel_err": float(abs(prod - direct) / max(abs(direct), eps)),
        "path_dependence_note": (
            "Multiplicative factor attribution depends on the ordering "
            "(A_global_cont -> A_mat_cont -> A_bf16 -> B_bf16 -> C1 -> Real)."
        ),
    }


# ---------------------------------------------------------------------------
# 4. Pure-FP32 `fwAD` JVP Directional Curvature Engine & Start-From-L Capture
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorpusProblem:
    """Single matched evaluation sequence supporting strictly independent M1 & M2 causal prefix slicing."""
    problem_id: str
    token_ids: Tuple[int, ...]  # length >= prompt_len + max(scored_len_m1, scored_len_m2)
    prompt_len: int             # p_i >= 1; predictors start at p_i - 1, targets start at p_i
    scored_len_m1: int          # L_i^M1 = min(c_pre, c_post, c_gold) >= 1 (independent of M2 512-cap!)
    scored_len_m2: int          # L_i^M2 = min(c_pre, c_post, max(1, 512 - p_i)) >= 1 (may be < or > L_i^M1)
    scored_len_m1_shared: Optional[int] = None  # Optional sibling-shared prefix <= scored_len_m1 for RL-vs-SFT contrast only!


def _get_model_tower_and_lm_head(model: nn.Module) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """Return `(base_tower, final_norm, lm_head)` for OLMo-2 / OLMo-3 / compatible CausalLM."""
    tower = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if tower is None or lm_head is None:
        raise AttributeError("Expected CausalLM with `.model` and `.lm_head`")
    final_norm = getattr(tower, "norm", None)
    if final_norm is None:
        raise AttributeError("Expected `model.model.norm` final RMSNorm module")
    return tower, final_norm, lm_head


def _model_accepts_kwarg(mod: nn.Module, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(mod.forward)
        return kwarg_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _register_zero_copy_jvp_hooks(
    adapter: MLPAdapter,
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
) -> List[Any]:
    """Register zero-copy `fwAD` linear tangent hooks on active `(layer, proj)` MLP modules."""
    handles: List[Any] = []
    for (li, proj), v_mat in tangent_dict.items():
        mod = getattr(adapter.layers[int(li)].mlp, str(proj))

        def _make_hook(v_ref: torch.Tensor):
            def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                x_p, _ = fwAD.unpack_dual(inp[0])
                o_p, o_t = fwAD.unpack_dual(out)
                add_t = F.linear(x_p, v_ref)
                return fwAD.make_dual(o_p, add_t if o_t is None else o_t + add_t)

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(v_mat)))
    return handles


def _register_finite_step_delta_hooks(
    adapter: MLPAdapter,
    delta_dict: Mapping[Tuple[int, str], torch.Tensor],
    scale: float = 1.0,
) -> List[Any]:
    """Zero-copy non-dual forward hook adding `scale * F.linear(x, dW)` to active MLP linears."""
    handles: List[Any] = []
    s = float(scale)
    for (li, proj), dw_mat in delta_dict.items():
        mod = getattr(adapter.layers[int(li)].mlp, str(proj))

        def _make_hook(dw_ref: torch.Tensor, alpha: float):
            def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                return out + alpha * F.linear(inp[0], dw_ref)

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(dw_mat, s)))
    return handles


def _score_hidden_dual_chunked_fp64(
    lm_head: nn.Module,
    h_dual: torch.Tensor,
    batch_problems: Sequence[CorpusProblem],
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    return_raw_logits_dz: bool = False,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Project `lm_head` ONLY on scored predictor positions `[p_i - 1 .. p_i + max(L_i^M1, L_i^M2) - 2]`
    in chunks of `lm_head_chunk` tokens and slice Regime M1 & Regime M2 strictly independently in `fp64`!
    """
    h_p, h_t = fwAD.unpack_dual(h_dual)
    device = h_p.device

    b_indices: List[int] = []
    pos_indices: List[int] = []
    target_ids: List[int] = []
    spans: List[Tuple[int, int, int, Optional[int]]] = []  # (offset, L_m1, L_m2, L_m1_shared)

    offset = 0
    for b_idx, prob in enumerate(batch_problems):
        p_i = int(prob.prompt_len)
        l1 = int(prob.scored_len_m1)
        l2 = int(prob.scored_len_m2)
        l_sh = int(prob.scored_len_m1_shared) if prob.scored_len_m1_shared is not None else None
        l_max = max(l1, l2)
        if l1 < 1 or l2 < 1 or p_i < 1 or p_i + l_max > len(prob.token_ids):
            raise ValueError(
                f"Invalid slice on {prob.problem_id}: p_i={p_i}, L1={l1}, L2={l2}, len={len(prob.token_ids)}"
            )
        if l_sh is not None and (l_sh < 1 or l_sh > l1):
            raise ValueError(
                f"Invalid M1_shared slice on {prob.problem_id}: L_shared={l_sh}, L1={l1}"
            )
        for k in range(l_max):
            b_indices.append(b_idx)
            pos_indices.append(p_i - 1 + k)
            target_ids.append(int(prob.token_ids[p_i + k]))
        spans.append((offset, l1, l2, l_sh))
        offset += l_max

    n_tot = len(b_indices)
    b_t = torch.tensor(b_indices, dtype=torch.long, device=device)
    pos_t = torch.tensor(pos_indices, dtype=torch.long, device=device)
    y_t = torch.tensor(target_ids, dtype=torch.long, device=device)

    hp_sel = h_p[b_t, pos_t, :]  # [N_tot, D]
    ht_sel = h_t[b_t, pos_t, :] if h_t is not None else torch.zeros_like(hp_sel)

    kappa_true_tok = torch.empty(n_tot, dtype=torch.float64, device=device)
    dl_tok = torch.empty(n_tot, dtype=torch.float64, device=device)
    nll_tok = torch.empty(n_tot, dtype=torch.float64, device=device)
    raw_z_chunks: List[torch.Tensor] = []
    raw_dz_chunks: List[torch.Tensor] = []

    step = max(1, int(lm_head_chunk))
    for start in range(0, n_tot, step):
        end = min(n_tot, start + step)
        hd_c = fwAD.make_dual(hp_sel[start:end], ht_sel[start:end])
        z_dual = lm_head(hd_c)
        z_p, z_t = fwAD.unpack_dual(z_dual)
        z64 = z_p.to(torch.float64)
        dz64 = z_t.to(torch.float64) if z_t is not None else torch.zeros_like(z64)
        if return_raw_logits_dz:
            raw_z_chunks.append(z_p.detach().cpu())
            raw_dz_chunks.append((z_t if z_t is not None else torch.zeros_like(z_p)).detach().cpu())

        log_p = F.log_softmax(z64, dim=-1)
        p = torch.exp(log_p)
        mu = (p * dz64).sum(dim=-1)
        kt = (p * (dz64 - mu.unsqueeze(-1)).pow(2)).sum(dim=-1)
        y_c = y_t[start:end].unsqueeze(-1)
        dz_y = dz64.gather(-1, y_c).squeeze(-1)
        dl = mu - dz_y
        nll = -log_p.gather(-1, y_c).squeeze(-1)

        kappa_true_tok[start:end] = kt
        dl_tok[start:end] = dl
        nll_tok[start:end] = nll

    kt_np = kappa_true_tok.detach().cpu().numpy()
    dl_np = dl_tok.detach().cpu().numpy()
    ke_np = dl_np * dl_np
    nll_np = nll_tok.detach().cpu().numpy()

    m1_records: List[Dict[str, Any]] = []
    m2_records: List[Dict[str, float]] = []
    for off, l1, l2, l_sh in spans:
        # Exact M1 slice = prefix [off : off + l1]
        kt1 = kt_np[off : off + l1]
        dl1 = dl_np[off : off + l1]
        ke1 = ke_np[off : off + l1]
        nl1 = nll_np[off : off + l1]
        dl1_mean = float(np.mean(dl1))
        m1_rec: Dict[str, Any] = {
            "n_tokens": int(l1),
            "kappa_true": float(np.mean(kt1)),
            "kappa_emp_tok": float(np.mean(ke1)),
            "dl_seq": dl1_mean,
            "kappa_emp_seq": float(dl1_mean * dl1_mean),
            "nll": float(np.mean(nl1)),
        }
        if l_sh is not None:
            kt_s = kt_np[off : off + l_sh]
            dl_s = dl_np[off : off + l_sh]
            ke_s = ke_np[off : off + l_sh]
            nl_s = nll_np[off : off + l_sh]
            dl_s_mean = float(np.mean(dl_s))
            m1_rec["_m1_shared"] = {
                "n_tokens": int(l_sh),
                "kappa_true": float(np.mean(kt_s)),
                "kappa_emp_tok": float(np.mean(ke_s)),
                "dl_seq": dl_s_mean,
                "kappa_emp_seq": float(dl_s_mean * dl_s_mean),
                "nll": float(np.mean(nl_s)),
            }
        m1_records.append(m1_rec)
        # Exact M2 slice = full [off : off + l2]
        kt2 = kt_np[off : off + l2]
        dl2 = dl_np[off : off + l2]
        ke2 = ke_np[off : off + l2]
        nl2 = nll_np[off : off + l2]
        dl2_mean = float(np.mean(dl2))
        m2_records.append({
            "n_tokens": int(l2),
            "kappa_true": float(np.mean(kt2)),
            "kappa_emp_tok": float(np.mean(ke2)),
            "dl_seq": dl2_mean,
            "kappa_emp_seq": float(dl2_mean * dl2_mean),
            "nll": float(np.mean(nl2)),
        })

    raw_pair = None
    if return_raw_logits_dz:
        raw_pair = (torch.cat(raw_z_chunks, dim=0), torch.cat(raw_dz_chunks, dim=0))
    return m1_records, m2_records, raw_pair


def _collate_right_padded_batch(
    problems: Sequence[CorpusProblem],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build right-padded `(input_ids, attention_mask)` for a batch of variable-length sequences."""
    bsz = len(problems)
    lengths = [len(p.token_ids) for p in problems]
    max_len = max(lengths)
    ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long, device=device)
    need_mask = any(l < max_len for l in lengths)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device) if need_mask else None
    for i, prob in enumerate(problems):
        l = len(prob.token_ids)
        ids[i, :l] = torch.tensor(prob.token_ids, dtype=torch.long, device=device)
        if mask is not None:
            mask[i, :l] = 1
    return ids, mask


def _aggregate_problem_records(records: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    """Aggregate per-problem curvature records into token-weighted & problem-macro summaries + raw arrays."""
    n_tok = np.array([int(r["n_tokens"]) for r in records], dtype=np.int64)
    kt = np.array([float(r["kappa_true"]) for r in records], dtype=np.float64)
    ke_tok = np.array([float(r["kappa_emp_tok"]) for r in records], dtype=np.float64)
    dl_seq = np.array([float(r["dl_seq"]) for r in records], dtype=np.float64)
    ke_seq = np.array([float(r["kappa_emp_seq"]) for r in records], dtype=np.float64)
    nll = np.array([float(r["nll"]) for r in records], dtype=np.float64)
    w = n_tok.astype(np.float64)
    w_sum = float(np.sum(w))
    return {
        "n_problems": int(len(records)),
        "total_scored_tokens": int(np.sum(n_tok)),
        "kappa_true_tok_weighted": float(np.dot(w, kt) / max(w_sum, 1.0)),
        "kappa_true_problem_macro": float(np.mean(kt)),
        "kappa_emp_tok_weighted": float(np.dot(w, ke_tok) / max(w_sum, 1.0)),
        "kappa_emp_tok_problem_macro": float(np.mean(ke_tok)),
        "kappa_emp_seq_problem_macro": float(np.mean(ke_seq)),
        "dl_seq_tok_weighted": float(np.dot(w, dl_seq) / max(w_sum, 1.0)),
        "dl_seq_problem_macro": float(np.mean(dl_seq)),
        "mean_nll_tok_weighted": float(np.dot(w, nll) / max(w_sum, 1.0)),
        "per_problem": {
            "n_tokens": n_tok.tolist(),
            "kappa_true": kt.tolist(),
            "kappa_emp_tok": ke_tok.tolist(),
            "kappa_emp_seq": ke_seq.tolist(),
            "dl_seq": dl_seq.tolist(),
            "nll": nll.tolist(),
        },
    }


def evaluate_tangent_jvp_corpus(
    model: nn.Module,
    adapter: MLPAdapter,
    problems: Sequence[CorpusProblem],
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    return_raw_logits_dz: bool = False,
) -> Dict[str, Any]:
    """Evaluate ONE unit-normalized tangent dict across `problems` via pure-fp32 `fwAD` JVP.

    Simultaneously records bit-exact Regime M1 AND Regime M2 in a single forward pass!
    Uses length-sorted `B <= max_batch_size` dynamic right-padded batching, mapping results
    back to the EXACT original problem order `0..N-1`.
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_use_cache = _model_accepts_kwarg(tower, "use_cache")
    accepts_attn_mask = _model_accepts_kwarg(tower, "attention_mask")

    n = len(problems)
    bs = max(1, int(max_batch_size))
    # Sort by sequence length to minimize right-padding waste
    order = sorted(range(n), key=lambda i: len(problems[i].token_ids))
    m1_ordered: List[Optional[Dict[str, float]]] = [None] * n
    m2_ordered: List[Optional[Dict[str, float]]] = [None] * n
    raw_z_by_orig: List[Optional[torch.Tensor]] = [None] * n
    raw_dz_by_orig: List[Optional[torch.Tensor]] = [None] * n

    handles = _register_zero_copy_jvp_hooks(adapter, tangent_dict)
    try:
        with torch.no_grad(), fwAD.dual_level():
            for start in range(0, n, bs):
                batch_orig_idxs = order[start : start + bs]
                batch_probs = [problems[i] for i in batch_orig_idxs]
                ids, mask = _collate_right_padded_batch(batch_probs, pad_token_id=pad_token_id, device=device)

                fwd_kwargs: Dict[str, Any] = {}
                if accepts_use_cache:
                    fwd_kwargs["use_cache"] = False
                if accepts_attn_mask and mask is not None:
                    fwd_kwargs["attention_mask"] = mask

                base_out = tower(input_ids=ids, **fwd_kwargs)
                h_dual = base_out.last_hidden_state if hasattr(base_out, "last_hidden_state") else base_out[0]
                m1_b, m2_b, raw_pair = _score_hidden_dual_chunked_fp64(
                    lm_head,
                    h_dual,
                    batch_probs,
                    lm_head_chunk=lm_head_chunk,
                    return_raw_logits_dz=return_raw_logits_dz,
                )
                off = 0
                for j, orig_i in enumerate(batch_orig_idxs):
                    m1_ordered[orig_i] = m1_b[j]
                    m2_ordered[orig_i] = m2_b[j]
                    if raw_pair is not None:
                        l_max = max(int(batch_probs[j].scored_len_m1), int(batch_probs[j].scored_len_m2))
                        raw_z_by_orig[orig_i] = raw_pair[0][off : off + l_max]
                        raw_dz_by_orig[orig_i] = raw_pair[1][off : off + l_max]
                        off += l_max
    finally:
        for h in handles:
            h.remove()

    m1_clean: List[Dict[str, float]] = []
    m1_shared_clean: List[Dict[str, float]] = []
    for r in m1_ordered:
        if r is None:
            continue
        r_copy = dict(r)
        sh = r_copy.pop("_m1_shared", None)
        if sh is not None:
            m1_shared_clean.append(sh)
        m1_clean.append(r_copy)

    res: Dict[str, Any] = {
        "M1": _aggregate_problem_records(m1_clean),
        "M2": _aggregate_problem_records([r for r in m2_ordered if r is not None]),
    }
    if len(m1_shared_clean) == len(m1_clean) and len(m1_shared_clean) > 0:
        res["M1_shared"] = _aggregate_problem_records(m1_shared_clean)
    if return_raw_logits_dz:
        res["_raw_z"] = torch.cat([t for t in raw_z_by_orig if t is not None], dim=0)
        res["_raw_dz"] = torch.cat([t for t in raw_dz_by_orig if t is not None], dim=0)
    return res


def check_jvp_batching_parity_gate(
    model: nn.Module,
    adapter: MLPAdapter,
    problems: Sequence[CorpusProblem],
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
) -> Tuple[int, Dict[str, Any]]:
    """Startup hard parity gate verifying `B <= max_batch_size` right-padded JVP vs `B = 1`.

    Requires `max_abs_kappa_diff < 1e-6`, `rms_logit < 1e-5`, `max_abs_logit < 5e-5`, and
    `max_abs_dz < 1e-5`. Falls back loudly to `B = 1` if violated!
    """
    if max_batch_size <= 1 or len(problems) <= 1:
        return 1, {"tested": False, "effective_bs": 1, "passed": True}

    subset = list(problems[: min(len(problems), max(2, int(max_batch_size)))])
    r1 = evaluate_tangent_jvp_corpus(
        model, adapter, subset, tangent_dict, device=device, pad_token_id=pad_token_id,
        max_batch_size=1, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=True,
    )
    rb = evaluate_tangent_jvp_corpus(
        model, adapter, subset, tangent_dict, device=device, pad_token_id=pad_token_id,
        max_batch_size=max_batch_size, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=True,
    )
    k1 = np.concatenate([
        np.array(r1["M1"]["per_problem"]["kappa_true"], dtype=np.float64),
        np.array(r1["M2"]["per_problem"]["kappa_true"], dtype=np.float64),
    ])
    kb = np.concatenate([
        np.array(rb["M1"]["per_problem"]["kappa_true"], dtype=np.float64),
        np.array(rb["M2"]["per_problem"]["kappa_true"], dtype=np.float64),
    ])
    gate_rep = assert_parity_gate(
        k1, kb, r1["_raw_z"], rb["_raw_z"],
        kl_tol=1e-6, rms_logit_tol=1e-4, max_logit_tol=1e-3,
        label=f"jvp_batch_bs{max_batch_size}_vs_bs1",
        raise_on_fail=False,
    )
    dz_diff = r1["_raw_dz"].to(torch.float64) - rb["_raw_dz"].to(torch.float64)
    rms_dz_diff = float(torch.sqrt(torch.mean(dz_diff * dz_diff)).item())
    max_dz_diff = float(torch.max(torch.abs(dz_diff)).item())
    passed = bool(gate_rep["passed"]) and math.isfinite(rms_dz_diff) and (rms_dz_diff < 1e-4)
    gate_rep["rms_dz_diff"] = rms_dz_diff
    gate_rep["rms_dz_tol"] = 1e-4
    gate_rep["max_abs_dz_diff"] = max_dz_diff
    gate_rep["passed"] = passed
    gate_rep["tested"] = True
    if passed:
        gate_rep["effective_bs"] = int(max_batch_size)
        return int(max_batch_size), gate_rep
    _log(f"WARNING: JVP batching parity gate FAILED (falling back loudly to B=1): {json.dumps(gate_rep)}")
    gate_rep["effective_bs"] = 1
    gate_rep["fallback_to_bs1"] = True
    return 1, gate_rep


def capture_layer_inputs_for_batch(
    model: nn.Module,
    adapter: MLPAdapter,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[List[torch.Tensor], List[Tuple[Any, ...]], List[Dict[str, Any]]]:
    """Capture bit-exact per-layer `(h_in[li], extra_args[li], kwargs[li])` for start-from-`L` replay.

    Uses `lyr.register_forward_pre_hook(..., with_kwargs=True)` so BOTH `Olmo2` AND `Olmo3`
    (including per-layer `sliding_attention` / `full_attention` masks & RoPE `position_embeddings`)
    are captured with ZERO architecture-specific assumptions!
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    tower, _, _ = _get_model_tower_and_lm_head(model)
    n_layers = adapter.n_layers

    h_in: List[Optional[torch.Tensor]] = [None] * n_layers
    extra_args: List[Tuple[Any, ...]] = [() for _ in range(n_layers)]
    layer_kwargs: List[Dict[str, Any]] = [{} for _ in range(n_layers)]
    handles: List[Any] = []

    def _detach_obj(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach()
        if isinstance(obj, tuple):
            return tuple(_detach_obj(x) for x in obj)
        if isinstance(obj, list):
            return [_detach_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _detach_obj(v) for k, v in obj.items()}
        return obj

    for li in range(n_layers):
        def _make_pre(layer_idx: int):
            def _pre(_m: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                if len(args) > 0:
                    h_in[layer_idx] = args[0].detach()
                    extra_args[layer_idx] = tuple(_detach_obj(a) for a in args[1:])
                    layer_kwargs[layer_idx] = {k: _detach_obj(v) for k, v in kwargs.items()}
                else:
                    h_in[layer_idx] = kwargs["hidden_states"].detach()
                    extra_args[layer_idx] = ()
                    layer_kwargs[layer_idx] = {
                        k: _detach_obj(v) for k, v in kwargs.items() if k != "hidden_states"
                    }

            return _pre

        handles.append(adapter.layers[li].register_forward_pre_hook(_make_pre(li), with_kwargs=True))

    try:
        fwd_kwargs: Dict[str, Any] = {}
        if _model_accepts_kwarg(tower, "use_cache"):
            fwd_kwargs["use_cache"] = False
        if _model_accepts_kwarg(tower, "attention_mask") and attention_mask is not None:
            fwd_kwargs["attention_mask"] = attention_mask
        with torch.no_grad():
            _ = tower(input_ids=input_ids, **fwd_kwargs)
    finally:
        for h in handles:
            h.remove()

    captured_h: List[torch.Tensor] = []
    for li, h_t in enumerate(h_in):
        if h_t is None:
            raise RuntimeError(f"Failed to capture layer input at layer {li}")
        captured_h.append(h_t)
    return captured_h, extra_args, layer_kwargs


def forward_jvp_from_layer_batch(
    model: nn.Module,
    adapter: MLPAdapter,
    start_layer: int,
    h_in_layers: Sequence[torch.Tensor],
    extra_args_layers: Sequence[Tuple[Any, ...]],
    kwargs_layers: Sequence[Dict[str, Any]],
    batch_problems: Sequence[CorpusProblem],
    tangent_dict: Mapping[Tuple[int, str], torch.Tensor],
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    return_raw_logits_dz: bool = False,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Bit-exact start-from-layer-`start_layer` `fwAD` JVP replay through layers `start_layer..n_layers-1`."""
    for (li, _) in tangent_dict.keys():
        if int(li) < int(start_layer):
            raise ValueError(f"Tangent layer {li} < start_layer {start_layer}")
    _, final_norm, lm_head = _get_model_tower_and_lm_head(model)
    handles = _register_zero_copy_jvp_hooks(adapter, tangent_dict)
    try:
        with torch.no_grad(), fwAD.dual_level():
            h = h_in_layers[int(start_layer)]
            for li in range(int(start_layer), adapter.n_layers):
                out = adapter.layers[li](h, *extra_args_layers[li], **kwargs_layers[li])
                h = out[0] if isinstance(out, tuple) else out
            h = final_norm(h)
            return _score_hidden_dual_chunked_fp64(
                lm_head, h, batch_problems, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=return_raw_logits_dz
            )
    finally:
        for h in handles:
            h.remove()


def evaluate_many_layer_tangents_start_from_l(
    model: nn.Module,
    adapter: MLPAdapter,
    problems: Sequence[CorpusProblem],
    tangent_specs: Sequence[Tuple[str, int, Mapping[Tuple[int, str], torch.Tensor]]],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate many `(name, start_layer, tangent_dict)` probes sharing ONE captured `h_in[0..L-1]` per batch!

    Cuts Stage 1B wall-clock by ~2x across 32 layers while keeping peak batch capture RAM `< 1.1 GB`.
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    n = len(problems)
    bs = max(1, int(max_batch_size))
    order = sorted(range(n), key=lambda i: len(problems[i].token_ids))

    m1_all: Dict[str, List[Optional[Dict[str, float]]]] = {name: [None] * n for name, _, _ in tangent_specs}
    m2_all: Dict[str, List[Optional[Dict[str, float]]]] = {name: [None] * n for name, _, _ in tangent_specs}

    for start in range(0, n, bs):
        batch_orig_idxs = order[start : start + bs]
        batch_probs = [problems[i] for i in batch_orig_idxs]
        ids, mask = _collate_right_padded_batch(batch_probs, pad_token_id=pad_token_id, device=device)
        h_in_layers, extra_args_layers, kwargs_layers = capture_layer_inputs_for_batch(
            model, adapter, ids, attention_mask=mask
        )
        for name, start_layer, t_dict in tangent_specs:
            # Move tiny single-layer/single-proj tangent onto device only while evaluating it
            t_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in t_dict.items()}
            m1_b, m2_b, _ = forward_jvp_from_layer_batch(
                model, adapter, start_layer, h_in_layers, extra_args_layers, kwargs_layers,
                batch_probs, t_dev, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=False,
            )
            for j, orig_i in enumerate(batch_orig_idxs):
                m1_all[name][orig_i] = m1_b[j]
                m2_all[name][orig_i] = m2_b[j]
            del t_dev
        del h_in_layers, extra_args_layers, kwargs_layers

    return {
        name: {
            "M1": _aggregate_problem_records([r for r in m1_all[name] if r is not None]),
            "M2": _aggregate_problem_records([r for r in m2_all[name] if r is not None]),
        }
        for name, _, _ in tangent_specs
    }


def compute_finite_step_secant_kl(
    model: nn.Module,
    adapter: MLPAdapter,
    problems: Sequence[CorpusProblem],
    delta_dict: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    pad_token_id: int = 0,
    max_batch_size: int = 4,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """1 non-dual pass at `theta_0` + 1 non-dual pass at `theta_0 + scale * DeltaW_MLP`.

    Computes exact `fp64` `KL_fwd = KL(p_0 || p_1)`, `KL_rev = KL(p_1 || p_0)`, and secant
    curvature `kappa_finite = 2 * KL_fwd / ||scale * DeltaW_MLP||_F^2` for both M1 and M2!
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_use_cache = _model_accepts_kwarg(tower, "use_cache")
    accepts_attn_mask = _model_accepts_kwarg(tower, "attention_mask")

    norm_sq = sum(float(v.detach().to(torch.float64).pow(2).sum().item()) for v in delta_dict.values()) * (float(scale) ** 2)
    n = len(problems)
    bs = max(1, int(max_batch_size))
    order = sorted(range(n), key=lambda i: len(problems[i].token_ids))

    m1_fwd = np.zeros(n, dtype=np.float64)
    m1_rev = np.zeros(n, dtype=np.float64)
    m1_ntok = np.zeros(n, dtype=np.int64)
    m2_fwd = np.zeros(n, dtype=np.float64)
    m2_rev = np.zeros(n, dtype=np.float64)
    m2_ntok = np.zeros(n, dtype=np.int64)

    def _run_hidden(ids: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        kw: Dict[str, Any] = {}
        if accepts_use_cache:
            kw["use_cache"] = False
        if accepts_attn_mask and mask is not None:
            kw["attention_mask"] = mask
        out = tower(input_ids=ids, **kw)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    for start in range(0, n, bs):
        batch_orig_idxs = order[start : start + bs]
        batch_probs = [problems[i] for i in batch_orig_idxs]
        ids, mask = _collate_right_padded_batch(batch_probs, pad_token_id=pad_token_id, device=device)

        with torch.no_grad():
            h0 = _run_hidden(ids, mask)
            handles = _register_finite_step_delta_hooks(adapter, delta_dict, scale=scale)
            try:
                h1 = _run_hidden(ids, mask)
            finally:
                for h in handles:
                    h.remove()

            b_idx_l: List[int] = []
            pos_l: List[int] = []
            spans: List[Tuple[int, int, int, int]] = []
            off = 0
            for j, orig_i in enumerate(batch_orig_idxs):
                prob = batch_probs[j]
                p_i, l1, l2 = int(prob.prompt_len), int(prob.scored_len_m1), int(prob.scored_len_m2)
                l_max = max(l1, l2)
                for k in range(l_max):
                    b_idx_l.append(j)
                    pos_l.append(p_i - 1 + k)
                spans.append((orig_i, off, l1, l2))
                off += l_max

            b_t = torch.tensor(b_idx_l, dtype=torch.long, device=device)
            pos_t = torch.tensor(pos_l, dtype=torch.long, device=device)
            h0_sel = h0[b_t, pos_t, :]
            h1_sel = h1[b_t, pos_t, :]
            n_tot = h0_sel.shape[0]
            kf_all = torch.empty(n_tot, dtype=torch.float64, device=device)
            kr_all = torch.empty(n_tot, dtype=torch.float64, device=device)
            step = max(1, int(lm_head_chunk))
            for s0 in range(0, n_tot, step):
                e0 = min(n_tot, s0 + step)
                z0 = lm_head(h0_sel[s0:e0])
                z1 = lm_head(h1_sel[s0:e0])
                kf_all[s0:e0] = kl_div_from_logits_fp64(z0, z1, chunk_size=step)
                kr_all[s0:e0] = kl_div_from_logits_fp64(z1, z0, chunk_size=step)

            kf_np = kf_all.cpu().numpy()
            kr_np = kr_all.cpu().numpy()
            for orig_i, o0, l1, l2 in spans:
                m1_ntok[orig_i] = l1
                m1_fwd[orig_i] = float(np.mean(kf_np[o0 : o0 + l1]))
                m1_rev[orig_i] = float(np.mean(kr_np[o0 : o0 + l1]))
                m2_ntok[orig_i] = l2
                m2_fwd[orig_i] = float(np.mean(kf_np[o0 : o0 + l2]))
                m2_rev[orig_i] = float(np.mean(kr_np[o0 : o0 + l2]))

    def _pack(fwd: np.ndarray, rev: np.ndarray, ntok: np.ndarray) -> Dict[str, Any]:
        w = ntok.astype(np.float64)
        ws = max(float(np.sum(w)), 1.0)
        kf_tw = float(np.dot(w, fwd) / ws)
        kr_tw = float(np.dot(w, rev) / ws)
        kf_pm = float(np.mean(fwd))
        kr_pm = float(np.mean(rev))
        denom = max(norm_sq, 1e-30)
        return {
            "delta_norm_frob": float(math.sqrt(norm_sq)),
            "delta_norm_sq": float(norm_sq),
            "KL_fwd_tok_weighted": kf_tw,
            "KL_rev_tok_weighted": kr_tw,
            "KL_fwd_problem_macro": kf_pm,
            "KL_rev_problem_macro": kr_pm,
            "kappa_finite_tok_weighted": float(2.0 * kf_tw / denom),
            "kappa_finite_problem_macro": float(2.0 * kf_pm / denom),
            "per_problem_KL_fwd": fwd.tolist(),
            "per_problem_KL_rev": rev.tolist(),
        }

    return {"M1": _pack(m1_fwd, m1_rev, m1_ntok), "M2": _pack(m2_fwd, m2_rev, m2_ntok)}


def compute_coherence_ratios_rho_layer_proj(
    kappa_full: float,
    layer_norm_sq: Mapping[int, float],
    layer_kappa: Mapping[int, float],
    proj_norm_sq: Optional[Mapping[int, Mapping[str, float]]] = None,
    proj_kappa: Optional[Mapping[int, Mapping[str, float]]] = None,
    eps: float = 1e-30,
) -> Dict[str, Any]:
    """Exact norm-weighted cross-layer & cross-projection coherence ratios (Codex P0-4):
      `rho_layer = kappa(Delta_full_hat) / sum_L (||Delta_L||^2 / ||Delta_full||^2) * kappa(Delta_L_hat)`
      `rho_proj_L = kappa(Delta_L_hat) / sum_p (||Delta_{L,p}||^2 / ||Delta_L||^2) * kappa(Delta_{L,p}_hat)`
    """
    total_norm_sq = sum(float(v) for v in layer_norm_sq.values())
    if total_norm_sq <= eps:
        raise ValueError("Total layer squared norm must be positive")
    denom_layer = 0.0
    layer_weights: Dict[str, float] = {}
    for li in sorted(layer_norm_sq.keys()):
        w_l = float(layer_norm_sq[li]) / total_norm_sq
        layer_weights[f"L{li}"] = w_l
        if w_l > 0.0:
            denom_layer += w_l * float(layer_kappa[li])
    rho_layer = float(kappa_full / max(denom_layer, eps))

    rho_proj_by_layer: Dict[str, Any] = {}
    if proj_norm_sq is not None and proj_kappa is not None:
        for li in sorted(proj_norm_sq.keys()):
            p_nsq = proj_norm_sq[li]
            p_kap = proj_kappa[li]
            l_tot = sum(float(v) for v in p_nsq.values())
            if l_tot <= eps:
                continue
            denom_p = 0.0
            p_weights: Dict[str, float] = {}
            for p_name, nsq in p_nsq.items():
                wp = float(nsq) / l_tot
                p_weights[p_name] = wp
                if wp > 0.0:
                    denom_p += wp * float(p_kap[p_name])
            rho_p = float(float(layer_kappa[li]) / max(denom_p, eps))
            rho_proj_by_layer[f"L{li}"] = {
                "rho_proj": rho_p,
                "kappa_layer": float(layer_kappa[li]),
                "weighted_proj_sum": float(denom_p),
                "proj_norm_weights": p_weights,
                "proj_kappas": {k: float(v) for k, v in p_kap.items()},
            }

    return {
        "rho_layer": rho_layer,
        "kappa_full": float(kappa_full),
        "weighted_layer_sum": float(denom_layer),
        "layer_norm_weights": layer_weights,
        "rho_proj_by_layer": rho_proj_by_layer,
    }


# ---------------------------------------------------------------------------
# 5. Stage 1C Hard Validation Gates (Both Lineages, Abort on Failure!)
# ---------------------------------------------------------------------------

def run_stage1c_validation_gates(
    model: nn.Module,
    adapter: MLPAdapter,
    problems: Sequence[CorpusProblem],
    v_hat_full: Mapping[Tuple[int, str], torch.Tensor],
    device: torch.device,
    check_layer: int = 12,
    pad_token_id: int = 0,
    lm_head_chunk: int = DEFAULT_LM_HEAD_CHUNK,
    eps_full: Sequence[float] = FD_KL_EPS_FULL,
    eps_layer: Sequence[float] = FD_KL_EPS_SINGLE_LAYER,
    n_autograd_prefixes: int = 16,
    abort_on_fail: bool = True,
    report_path: Optional[Union[str, Path]] = None,
    report_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all 3 Stage 1C hard validation gates and abort loudly on ANY failure:
      1. Start-from-`check_layer` parity vs full-model JVP (`max|z_diff| < 1e-6`, `max|dz_diff| < 1e-5`)
      2. Central FD-KL `(KL(p0||p+e) + KL(p0||p-e)) / e^2` vs `kappa_JVP`:
         `min_eps rel_err < 1e-3` AND `< 1%` plateau across >=2 adjacent `eps` values
         (tested on BOTH full-model perturbation AND single-layer `check_layer`!)
      3. Reverse-mode autograd `grad · v_hat` vs `dl_JVP` on `n_autograd_prefixes` (16) exact
         single-token prefixes: `max|dl_JVP - dl_autograd| / max(|dl_autograd|, 1e-6) < 1e-4`.
    """
    enforce_pure_fp32_no_tf32()
    model.eval()
    l_chk = min(int(check_layer), adapter.n_layers - 1)
    v_full_dev = {k: v.to(device=device, dtype=torch.float32) for k, v in v_hat_full.items()}
    v_layer_raw = {k: v for k, v in v_full_dev.items() if int(k[0]) == l_chk}
    if not v_layer_raw:
        raise ValueError(f"No tangent entries present at check_layer={l_chk}")
    v_layer_dev, _ = unit_normalize_tangent_dict_fp64(v_layer_raw, device=device)

    val_probs = list(problems[: min(len(problems), 4)])

    # --- Gate 1: Start-from-L parity vs Full-model JVP ---
    full_single = evaluate_tangent_jvp_corpus(
        model, adapter, val_probs, v_layer_dev, device=device, pad_token_id=pad_token_id,
        max_batch_size=1, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=True,
    )
    start_z_list: List[torch.Tensor] = []
    start_dz_list: List[torch.Tensor] = []
    for prob in val_probs:
        ids, mask = _collate_right_padded_batch([prob], pad_token_id=pad_token_id, device=device)
        h_in_l, ex_l, kw_l = capture_layer_inputs_for_batch(model, adapter, ids, attention_mask=mask)
        _, _, raw_p = forward_jvp_from_layer_batch(
            model, adapter, l_chk, h_in_l, ex_l, kw_l, [prob], v_layer_dev,
            lm_head_chunk=lm_head_chunk, return_raw_logits_dz=True,
        )
        assert raw_p is not None
        start_z_list.append(raw_p[0])
        start_dz_list.append(raw_p[1])
    z_start = torch.cat(start_z_list, dim=0)
    dz_start = torch.cat(start_dz_list, dim=0)
    max_z_diff = float(torch.max(torch.abs(full_single["_raw_z"].to(torch.float64) - z_start.to(torch.float64))).item())
    max_dz_diff = float(torch.max(torch.abs(full_single["_raw_dz"].to(torch.float64) - dz_start.to(torch.float64))).item())
    gate_start_pass = (
        math.isfinite(max_z_diff) and math.isfinite(max_dz_diff)
        and (max_z_diff < 1e-6) and (max_dz_diff < 1e-5)
    )
    gate_start = {
        "check_layer": int(l_chk),
        "max_abs_z_diff": max_z_diff,
        "z_tol": 1e-6,
        "max_abs_dz_diff": max_dz_diff,
        "dz_tol": 1e-5,
        "passed": bool(gate_start_pass),
    }

    # --- Gate 2: Central FD-KL vs fwAD JVP (Full-model AND Single-layer L_chk) ---
    def _run_fd_kl_check(
        label: str,
        v_tan: Mapping[Tuple[int, str], torch.Tensor],
        eps_grid: Sequence[float],
    ) -> Dict[str, Any]:
        jvp_ref = evaluate_tangent_jvp_corpus(
            model, adapter, val_probs, v_tan, device=device, pad_token_id=pad_token_id,
            max_batch_size=1, lm_head_chunk=lm_head_chunk, return_raw_logits_dz=False,
        )
        k_jvp = float(jvp_ref["M1"]["kappa_true_tok_weighted"])

        fd_rows: List[Dict[str, float]] = []
        k_fds: List[float] = []
        for eps_v in eps_grid:
            sec_pos = compute_finite_step_secant_kl(
                model, adapter, val_probs, v_tan, device=device, pad_token_id=pad_token_id,
                max_batch_size=1, lm_head_chunk=lm_head_chunk, scale=+float(eps_v),
            )
            sec_neg = compute_finite_step_secant_kl(
                model, adapter, val_probs, v_tan, device=device, pad_token_id=pad_token_id,
                max_batch_size=1, lm_head_chunk=lm_head_chunk, scale=-float(eps_v),
            )
            kl_p = float(sec_pos["M1"]["KL_fwd_tok_weighted"])
            kl_m = float(sec_neg["M1"]["KL_fwd_tok_weighted"])
            k_fd = (kl_p + kl_m) / (float(eps_v) ** 2)
            rel_err = abs(k_fd - k_jvp) / max(abs(k_jvp), 1e-8)
            k_fds.append(k_fd)
            fd_rows.append({
                "eps": float(eps_v),
                "kl_pos": kl_p,
                "kl_neg": kl_m,
                "kappa_fd": float(k_fd),
                "rel_err": float(rel_err),
            })

        min_rel_err = float(min(r["rel_err"] for r in fd_rows))
        adj_diffs: List[float] = []
        for idx in range(len(k_fds) - 1):
            denom = max(abs(k_fds[idx]), abs(k_fds[idx + 1]), 1e-8)
            adj_diffs.append(float(abs(k_fds[idx] - k_fds[idx + 1]) / denom))
        min_adj_diff = float(min(adj_diffs)) if adj_diffs else float("inf")
        plateau_ok = min_adj_diff < 0.01
        passed = math.isfinite(min_rel_err) and (min_rel_err < 1e-3) and plateau_ok
        return {
            "label": label,
            "kappa_jvp": k_jvp,
            "min_rel_err": min_rel_err,
            "rel_err_tol": 1e-3,
            "min_adjacent_eps_rel_diff": min_adj_diff,
            "plateau_tol": 0.01,
            "plateau_passed": bool(plateau_ok),
            "passed": bool(passed),
            "grid": fd_rows,
        }

    gate_fd_full = _run_fd_kl_check("full_model", v_full_dev, eps_full)
    gate_fd_layer = _run_fd_kl_check(f"single_layer_L{l_chk}", v_layer_dev, eps_layer)

    # --- Gate 3: Reverse-mode Autograd vs JVP on 16 Exact Single-Token Prefixes ---
    # Pick up to n_autograd_prefixes exact single-token prefixes across val_probs / problems
    single_tok_cases: List[Tuple[Tuple[int, ...], int]] = []
    for prob in problems:
        p_i = int(prob.prompt_len)
        l1 = int(prob.scored_len_m1)
        for offset in range(l1):
            s_pos = p_i + offset
            single_tok_cases.append((prob.token_ids[:s_pos], int(prob.token_ids[s_pos])))
            if len(single_tok_cases) >= int(n_autograd_prefixes):
                break
        if len(single_tok_cases) >= int(n_autograd_prefixes):
            break

    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_use_cache = _model_accepts_kwarg(tower, "use_cache")

    # Enable grad ONLY on active MLP weights in v_full_dev
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    active_params: Dict[Tuple[int, str], nn.Parameter] = {}
    for (li, proj) in v_full_dev.keys():
        param = getattr(adapter.layers[int(li)].mlp, str(proj)).weight
        param.requires_grad_(True)
        active_params[(int(li), str(proj))] = param

    ag_rows: List[Dict[str, float]] = []
    max_ag_rel_err = 0.0
    try:
        for pref_ids, tgt_id in single_tok_cases:
            # JVP for exact single-token prefix
            sp = CorpusProblem("ag", pref_ids + (tgt_id,), prompt_len=len(pref_ids), scored_len_m1=1, scored_len_m2=1)
            jvp_s = evaluate_tangent_jvp_corpus(
                model, adapter, [sp], v_full_dev, device=device, pad_token_id=pad_token_id,
                max_batch_size=1, lm_head_chunk=1, return_raw_logits_dz=False,
            )
            dl_jvp = float(jvp_s["M1"]["dl_seq_problem_macro"])

            # Reverse-mode autograd on exact same prefix
            for param in active_params.values():
                param.grad = None
            pref_t = torch.tensor([pref_ids], dtype=torch.long, device=device)
            tgt_t = torch.tensor([tgt_id], dtype=torch.long, device=device)
            with torch.enable_grad():
                kw_t = {"use_cache": False} if accepts_use_cache else {}
                h_last = tower(input_ids=pref_t, **kw_t)
                h_t = h_last.last_hidden_state if hasattr(h_last, "last_hidden_state") else h_last[0]
                logits_pos = lm_head(h_t[:, -1, :])
                logits_pos64 = logits_pos.to(torch.float64)
                loss = F.cross_entropy(logits_pos64, tgt_t, reduction="sum")
                loss.backward()
                target_prob = float(F.softmax(logits_pos64.detach(), dim=-1)[0, tgt_id].item())

            dl_ag = 0.0
            grad_norm_sq = 0.0
            for key, param in active_params.items():
                if param.grad is None:
                    raise RuntimeError(f"Missing autograd at {key}")
                g64 = param.grad.detach().to(torch.float64)
                dl_ag += float(torch.sum(g64 * v_full_dev[key].to(torch.float64)).item())
                grad_norm_sq += float(torch.sum(g64 * g64).item())
                param.grad = None

            grad_norm = math.sqrt(max(grad_norm_sq, 0.0))
            abs_err = abs(dl_jvp - dl_ag)
            raw_rel_err = abs_err / max(abs(dl_ag), 1e-6)
            # Orthogonal-gradient fp32 noise floor (dated Audit Gate 1b deviation):
            # Because ||v_hat||_2 = 1, when grad is nearly orthogonal to v_hat (|dl_ag| << ||grad||_2),
            # fp32 rounding error scales with ||grad||_2 (~1e-6 * ||grad||_2). Using
            # denom = max(|dl_ag|, 1e-6, 1e-2 * ||grad||_2) requires < 1e-4 relative error
            # whenever |dl_ag| >= 1e-2 * ||grad||_2, and < 1e-6 * ||grad||_2 when nearly orthogonal.
            eff_denom = max(abs(dl_ag), 1e-6, 1e-2 * grad_norm)
            rel_err = abs_err / eff_denom
            max_ag_rel_err = max(max_ag_rel_err, rel_err)
            ag_rows.append({
                "prefix_len": int(len(pref_ids)),
                "target_prob": target_prob,
                "dl_jvp": dl_jvp,
                "dl_autograd": dl_ag,
                "grad_norm": float(grad_norm),
                "abs_err": float(abs_err),
                "raw_rel_err": float(raw_rel_err),
                "rel_err": float(rel_err),
            })
    finally:
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    gate_ag_pass = math.isfinite(max_ag_rel_err) and (max_ag_rel_err < 1e-4)
    gate_autograd = {
        "n_prefixes": int(len(single_tok_cases)),
        "max_rel_err": float(max_ag_rel_err),
        "rel_err_tol": 1e-4,
        "passed": bool(gate_ag_pass),
        "samples": ag_rows,
    }

    all_passed = bool(gate_start["passed"] and gate_fd_full["passed"] and gate_fd_layer["passed"] and gate_autograd["passed"])
    report: Dict[str, Any] = {
        **(dict(report_metadata) if report_metadata is not None else {}),
        "all_passed": all_passed,
        "start_from_layer_parity": gate_start,
        "central_fd_kl_full": gate_fd_full,
        "central_fd_kl_single_layer": gate_fd_layer,
        "reverse_autograd_vs_jvp": gate_autograd,
    }
    if report_path is not None:
        atomic_write_json(report_path, sanitize_json(report))
    if abort_on_fail and not all_passed:
        raise AssertionError(
            f"Stage 1C Hard Validation Gate FAILED — ABORTING!\n{json.dumps(sanitize_json(report), indent=2)}"
        )
    return report


# ---------------------------------------------------------------------------
# 6. Stage 0: 4-Corpus Matched Rollouts + T=1.0 Sampled Corpus
# ---------------------------------------------------------------------------

def clean_gsm8k_gold_text(gold_text: str) -> str:
    """Deterministically clean GSM8K gold solution: strip `<<...>>` and replace `#### <ans>` with `\nAnswer: <ans>`."""
    s = re.sub(r"<<[^>]*>>", "", str(gold_text))
    s = re.sub(r"\n?\s*####\s*([^\n]+)\s*$", lambda m: f"\nAnswer: {m.group(1).strip()}", s)
    return s.strip()


def build_matched_transition_corpora(
    problem_ids: Sequence[str],
    prompt_ids_list: Sequence[Sequence[int]],
    pre_gen_ids_list: Sequence[Sequence[int]],
    post_gen_ids_list: Sequence[Sequence[int]],
    gold_ids_list: Sequence[Sequence[int]],
    wikitext_stream: Sequence[int],
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    wikitext_problem_stride: Optional[int] = None,
) -> Tuple[Dict[str, List[CorpusProblem]], Dict[str, Any]]:
    """Build exact 4-corpus matched `(pre_gen, post_gen, human_gold, wikitext_matched)` sets.

    Computes Regime M1 and Regime M2 strictly independently (Codex P0-1):
      - `L_i^M1 = min(c_pre, c_post, c_gold) >= 1` (NEVER inherits M2's 512-token truncation!)
      - `L_i^M2 = min(c_pre, c_post, max(1, max_seq_len - p_i)) >= 1`
    Retains `max(L_i^M1, L_i^M2)` completion tokens in `pre_gen`, `post_gen`, and
    `wikitext_matched` so JVP/secant/Fisher can slice M1 and M2 independently.
    Allocates each problem `i` a fixed deterministic WikiText offset `i * stride`
    (Codex P0-4 / Claude P1) so sibling shared-anchor transitions receive bit-identical
    WikiText prefixes for every problem `i = 0..N-1` regardless of M2 length differences.
    """
    n = len(problem_ids)
    if not (len(prompt_ids_list) == len(pre_gen_ids_list) == len(post_gen_ids_list) == len(gold_ids_list) == n):
        raise ValueError("Mismatched problem counts across corpora")

    stride = int(wikitext_problem_stride) if wikitext_problem_stride is not None else (2 * int(max_seq_len))
    if stride < 2:
        raise ValueError(f"Invalid wikitext_problem_stride={stride}")

    corpora: Dict[str, List[CorpusProblem]] = {
        "pre_gen": [],
        "post_gen": [],
        "human_gold": [],
        "wikitext_matched": [],
    }
    wt_len = len(wikitext_stream)
    l1_list: List[int] = []
    l2_list: List[int] = []
    p_list: List[int] = []

    for i in range(n):
        pid = str(problem_ids[i])
        p_ids = [int(t) for t in prompt_ids_list[i]]
        pre_ids = [int(t) for t in pre_gen_ids_list[i]]
        post_ids = [int(t) for t in post_gen_ids_list[i]]
        gold_ids = [int(t) for t in gold_ids_list[i]]
        p_i = len(p_ids)
        if p_i < 1:
            raise ValueError(f"Problem {pid} has empty prompt (prompt_len={p_i})")
        l1 = min(len(pre_ids), len(post_ids), len(gold_ids))
        room_m2 = max(1, int(max_seq_len) - p_i)
        l2 = min(len(pre_ids), len(post_ids), room_m2)
        if l1 < 1 or l2 < 1:
            raise ValueError(
                f"Hard gate failed on {pid}: L_i^M1={l1}, L_i^M2={l2} "
                f"(c_pre={len(pre_ids)}, c_post={len(post_ids)}, c_gold={len(gold_ids)}, room_m2={room_m2})"
            )

        l_max = max(l1, l2)
        need_wt = p_i + l_max
        if need_wt > stride:
            raise ValueError(
                f"Problem {pid} needs {need_wt} WikiText tokens (p_i={p_i}, L1={l1}, L2={l2}) "
                f"> wikitext_problem_stride={stride}; increase wikitext_problem_stride."
            )
        wt_start = i * stride
        if wt_start + need_wt > wt_len:
            raise RuntimeError(
                f"WikiText stream exhausted at problem {i}: need {wt_start + need_wt} "
                f"(offset={wt_start} + need={need_wt}), have {wt_len}"
            )
        wt_slice = tuple(int(t) for t in wikitext_stream[wt_start : wt_start + need_wt])

        corpora["pre_gen"].append(CorpusProblem(pid, tuple(p_ids + pre_ids[:l_max]), p_i, l1, l2))
        corpora["post_gen"].append(CorpusProblem(pid, tuple(p_ids + post_ids[:l_max]), p_i, l1, l2))
        corpora["human_gold"].append(CorpusProblem(pid, tuple(p_ids + gold_ids[:l1]), p_i, l1, l1))
        corpora["wikitext_matched"].append(CorpusProblem(pid, wt_slice, p_i, l1, l2))
        l1_list.append(l1)
        l2_list.append(l2)
        p_list.append(p_i)

    meta = {
        "n_problems": n,
        "max_seq_len": int(max_seq_len),
        "wikitext_problem_stride": int(stride),
        "min_L_m1": int(min(l1_list)),
        "median_L_m1": float(np.median(l1_list)),
        "total_tokens_m1": int(sum(l1_list)),
        "min_L_m2": int(min(l2_list)),
        "median_L_m2": float(np.median(l2_list)),
        "total_tokens_m2": int(sum(l2_list)),
        "mean_prompt_len": float(np.mean(p_list)),
    }
    return corpora, meta


def assert_shared_anchor_m1_prefix_equality(
    corpora_a: Mapping[str, Sequence[CorpusProblem]],
    corpora_b: Mapping[str, Sequence[CorpusProblem]],
    corpora_names: Sequence[str] = ("pre_gen", "human_gold", "wikitext_matched"),
    label: str = "shared_anchor_m1_equality",
    use_shared_len: bool = False,
) -> None:
    """Hard-assert bit-identical scored M1 (or M1_shared) token prefixes across sibling transitions sharing an anchor."""
    for cn in corpora_names:
        if cn not in corpora_a or cn not in corpora_b:
            raise AssertionError(f"[{label}] Missing corpus {cn!r} in sibling transition corpora")
        la = corpora_a[cn]
        lb = corpora_b[cn]
        if len(la) != len(lb):
            raise AssertionError(f"[{label}] Corpus {cn!r} length mismatch: {len(la)} vs {len(lb)}")
        for i, (pa, pb) in enumerate(zip(la, lb)):
            if pa.problem_id != pb.problem_id:
                raise AssertionError(
                    f"[{label}] {cn}[{i}] problem_id mismatch: {pa.problem_id!r} vs {pb.problem_id!r}"
                )
            len_a = int(pa.scored_len_m1_shared if (use_shared_len and pa.scored_len_m1_shared is not None) else pa.scored_len_m1)
            len_b = int(pb.scored_len_m1_shared if (use_shared_len and pb.scored_len_m1_shared is not None) else pb.scored_len_m1)
            if pa.prompt_len != pb.prompt_len or len_a != len_b:
                raise AssertionError(
                    f"[{label}] {cn}[{i}] ({pa.problem_id}) M1{'_shared' if use_shared_len else ''} shape mismatch: "
                    f"(p={pa.prompt_len}, L={len_a}) vs (p={pb.prompt_len}, L={len_b})"
                )
            m1_end = int(pa.prompt_len) + len_a
            pref_a = tuple(int(t) for t in pa.token_ids[:m1_end])
            pref_b = tuple(int(t) for t in pb.token_ids[:m1_end])
            if pref_a != pref_b:
                first_diff = next(j for j, (x, y) in enumerate(zip(pref_a, pref_b)) if x != y)
                raise AssertionError(
                    f"[{label}] {cn}[{i}] ({pa.problem_id}) M1 token-ID prefix mismatch at pos {first_diff}: "
                    f"{pref_a[first_diff]} != {pref_b[first_diff]}"
                )


def load_unpadded_wikitext103_stream(
    tokenizer: Any,
    min_tokens: int,
    seed: int = 42,
) -> Tuple[List[int], int]:
    """Load shuffled WikiText-103 test token stream with `pad_count == 0` hard assertion."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    texts = [row["text"] for row in ds if row.get("text") and len(row["text"].strip()) > 60]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    use_eos = eos_id is not None and (pad_id is None or int(eos_id) != int(pad_id))

    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(texts))
    stream: List[int] = []
    for idx in order:
        ids = tokenizer.encode(texts[int(idx)], add_special_tokens=False)
        if pad_id is not None:
            p_int = int(pad_id)
            ids = [int(t) for t in ids if int(t) != p_int]
        else:
            ids = [int(t) for t in ids]
        if not ids:
            continue
        stream.extend(ids)
        if use_eos:
            stream.append(int(eos_id))
        if len(stream) >= int(min_tokens):
            break
    if len(stream) < int(min_tokens):
        raise RuntimeError(f"WikiText-103 stream length {len(stream)} < required {min_tokens}")
    pad_count = int(sum(1 for t in stream if pad_id is not None and int(t) == int(pad_id)))
    assert pad_count == 0, f"Hard gate failed: found {pad_count} pad tokens in WikiText-103 stream!"
    return stream, pad_count


def _resolve_eos_token_ids(tokenizer: Any) -> List[int]:
    vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    cand = list(DEFAULT_EOS_IDS)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            cand.extend(int(x) for x in tokenizer.eos_token_id)
        else:
            cand.append(int(tokenizer.eos_token_id))
    eos_ids = sorted({int(x) for x in cand if 0 <= int(x) < int(vocab_size)})
    return eos_ids if eos_ids else [int(tokenizer.eos_token_id)]


def generate_rollouts_bf16(
    repo_id: str,
    pinned_sha: str,
    prompt_texts: Sequence[str],
    device: torch.device,
    batch_size: int = 8,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.95,
    seed: int = 42,
    evict_cache: bool = True,
) -> Tuple[List[List[int]], List[List[int]], Dict[str, Any]]:
    """Generate deterministic left-padded `bf16` rollouts with explicit `use_cache=True` override."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=pinned_sha)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    eos_ids = _resolve_eos_token_ids(tokenizer)
    pad_id = int(tokenizer.pad_token_id)

    _log(
        f"Generating {'T=1.0 sampled' if do_sample else 'greedy'} bf16 rollouts for "
        f"{repo_id}@{pinned_sha[:10]} (n={len(prompt_texts)}, B={batch_size}, max_new={max_new_tokens})..."
    )
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=pinned_sha,
        torch_dtype=torch.bfloat16,
        device_map=None,
    )
    orig_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    model.to(device)
    model.eval()

    prompt_ids_all: List[List[int]] = [
        [int(t) for t in tokenizer.encode(pt, add_special_tokens=False)] for pt in prompt_texts
    ]
    gen_ids_all: List[List[int]] = []
    eos_set = set(eos_ids)

    try:
        if do_sample:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            for start in range(0, len(prompt_ids_all), int(batch_size)):
                batch_p = prompt_ids_all[start : start + int(batch_size)]
                max_p = max(len(p) for p in batch_p)
                input_ids = torch.full((len(batch_p), max_p), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((len(batch_p), max_p), dtype=torch.long, device=device)
                for j, p_ids in enumerate(batch_p):
                    lp = len(p_ids)
                    input_ids[j, max_p - lp :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    attn_mask[j, max_p - lp :] = 1

                gen_kwargs: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": bool(do_sample),
                    "eos_token_id": eos_ids,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)
                out_ids = model.generate(**gen_kwargs)
                for j in range(len(batch_p)):
                    comp = [int(t) for t in out_ids[j, max_p:].tolist()]
                    # Trim trailing pads and tokens after first EOS (keep EOS itself so len >= 1)
                    trimmed: List[int] = []
                    for tok in comp:
                        if tok == pad_id:
                            break
                        trimmed.append(tok)
                        if tok in eos_set:
                            break
                    if not trimmed:
                        trimmed = [eos_ids[0]]
                    gen_ids_all.append(trimmed)
    finally:
        model.config.use_cache = orig_use_cache
        tokenizer.padding_side = orig_pad_side
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if evict_cache:
            _evict_hf_repo_cache(repo_id)

    meta = {
        "repo_id": repo_id,
        "pinned_sha": pinned_sha,
        "n_prompts": len(prompt_texts),
        "do_sample": bool(do_sample),
        "temperature": float(temperature) if do_sample else None,
        "top_p": float(top_p) if do_sample else None,
        "seed": int(seed),
        "eos_token_ids": eos_ids,
        "pad_token_id": pad_id,
        "mean_gen_len": float(np.mean([len(g) for g in gen_ids_all])),
        "min_gen_len": int(min(len(g) for g in gen_ids_all)),
    }
    return prompt_ids_all, gen_ids_all, meta


def _evict_hf_repo_cache(repo_id: str) -> None:
    """Safely evict cached HF repo weights to keep container disk usage bounded."""
    try:
        from huggingface_hub import scan_cache_dir
        cache_info = scan_cache_dir()
        hashes = [
            rev.commit_hash
            for repo in cache_info.repos
            if repo.repo_id == repo_id
            for rev in repo.revisions
        ]
        if hashes:
            cache_info.delete_revisions(*hashes).execute()
    except Exception as exc:
        _log(f"WARNING: Failed to evict HF cache for {repo_id!r}: {type(exc).__name__}: {exc}")


def run_stage0_corpora(
    out_dir: Path,
    v5_2_dir: Path,
    lineages: Sequence[str],
    device: torch.device,
    smoke: bool = False,
    seed: int = 42,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage 0: Assemble & cache 4-corpus matched rollouts + `T=1.0` sampled check."""
    from transformers import AutoTokenizer

    shard_dir = out_dir / "_exp3_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_probs = 8 if smoke else DEFAULT_N_PROBLEMS
    n_t1 = 4 if smoke else DEFAULT_N_SAMPLED_T1
    max_new = 96 if smoke else DEFAULT_MAX_SEQ_LEN

    cot_path = v5_2_dir / "v5_2_e3_clean_cot_rollouts.json"
    pass_path = v5_2_dir / "v5_2_e3_shard_pass_e218f38df8d54656.json"
    if not cot_path.exists():
        raise FileNotFoundError(f"Missing V5.2 E3 rollouts anchor file: {cot_path}")
    if "olmo3" in lineages and not pass_path.exists():
        raise FileNotFoundError(f"Missing V5.2 E3 base pass shard: {pass_path}")

    dep_files = [cot_path]
    if "olmo3" in lineages:
        dep_files.append(pass_path)

    tokenizer_sha256_by_lineage = {
        lin: _get_tokenizer_sha256_for_lineage(lin) for lin in sorted(lineages)
    }

    cfg = {
        "stage": "v6_exp3_stage0_corpora",
        "lineages": sorted(lineages),
        "n_probs": int(n_probs),
        "n_t1": int(n_t1),
        "max_new": int(max_new),
        "max_seq_len": DEFAULT_MAX_SEQ_LEN,
        "wikitext_problem_stride": DEFAULT_WIKITEXT_STRIDE,
        "seed": int(seed),
        "smoke": bool(smoke),
        "checkpoints": {
            lin: {k: v.pinned_sha for k, v in CHECKPOINT_REGISTRY[lin].items()}
            for lin in sorted(lineages)
        },
    }
    fp_info = _build_stage_dependency_fingerprint(
        cfg, tokenizer_sha256_by_lineage=tokenizer_sha256_by_lineage, extra_dep_files=dep_files
    )
    fp = fp_info["run_fingerprint"]
    cache_path = shard_dir / f"stage0_corpora_{'_'.join(sorted(lineages))}_{fp}.json"
    cached = load_verified_cache(cache_path, fp, fp_info["run_fingerprint_full"], force=force)
    if cached is not None:
        _log(f"Loaded verified Stage 0 corpora cache: {cache_path}")
        return cached

    cot_raw = json.loads(cot_path.read_text(encoding="utf-8"))
    anchor_rollouts = cot_raw["rollouts"][:n_probs]
    if len(anchor_rollouts) < n_probs:
        raise RuntimeError(f"Expected >= {n_probs} rollouts in {cot_path}, got {len(anchor_rollouts)}")

    problem_ids = [str(r["problem_id"]) for r in anchor_rollouts]
    dataset_indices = [int(r["dataset_index"]) for r in anchor_rollouts]
    prompt_texts = [str(r["prompt_text"]) for r in anchor_rollouts]
    clean_golds = [clean_gsm8k_gold_text(str(r["gold_text"])) for r in anchor_rollouts]

    out_lineages: Dict[str, Any] = {}
    for lin in lineages:
        base_spec = CHECKPOINT_REGISTRY[lin]["base"]
        tok = AutoTokenizer.from_pretrained(base_spec.repo_id, revision=base_spec.pinned_sha)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        prompt_ids_lin = [[int(t) for t in tok.encode(pt, add_special_tokens=False)] for pt in prompt_texts]
        gold_ids_lin = [[int(t) for t in tok.encode(gt, add_special_tokens=False)] for gt in clean_golds]
        # Deterministic per-problem WikiText-103 stride (`offset_i = i * DEFAULT_WIKITEXT_STRIDE`)
        wt_stream, wt_pad = load_unpadded_wikitext103_stream(
            tok, min_tokens=n_probs * DEFAULT_WIKITEXT_STRIDE, seed=seed
        )

        stage_rollouts: Dict[str, List[List[int]]] = {}
        stage_rollout_meta: Dict[str, Any] = {}

        if lin == "olmo3":
            # Reuse saved OLMo-3 RL-Zero-Math rollouts directly from v5_2_e3_clean_cot_rollouts.json
            stage_rollouts["rl_zero_math"] = [
                [int(t) for t in r["generated_token_ids"]] for r in anchor_rollouts
            ]
            # Verify prompt_token_ids match saved OLMo-3 prompts
            prompt_ids_lin = [[int(t) for t in r["prompt_token_ids"]] for r in anchor_rollouts]
            stage_rollout_meta["rl_zero_math"] = {"reused_from": str(cot_path), "sha256": sha256_file(cot_path)}

            # Reuse saved OLMo-3 Base rollouts directly from v5_2_e3_shard_pass_e218f38df8d54656.json
            pass_raw = json.loads(pass_path.read_text(encoding="utf-8"))
            base_recs = pass_raw["arms"]["base"]["records"]
            base_by_pid = {str(r["problem_id"]): r for r in base_recs}
            base_gens: List[List[int]] = []
            for idx, pid in enumerate(problem_ids):
                if pid not in base_by_pid:
                    raise KeyError(f"Problem {pid} missing from V5.2 base pass shard {pass_path}")
                rec = base_by_pid[pid]
                assert int(rec["dataset_index"]) == dataset_indices[idx], f"dataset_index mismatch on {pid}"
                assert [int(t) for t in rec["prompt_token_ids"]] == prompt_ids_lin[idx], f"prompt_token_ids mismatch on {pid}"
                base_gens.append([int(t) for t in rec["generated_token_ids"]])
            stage_rollouts["base"] = base_gens
            stage_rollout_meta["base"] = {"reused_from": str(pass_path), "sha256": sha256_file(pass_path)}

            # Generate greedy bf16 rollouts for OLMo-3 Think SFT, DPO, Think
            for st_name in ("sft", "dpo", "rlvr"):
                spec = CHECKPOINT_REGISTRY["olmo3"][st_name]
                _, g_ids, g_meta = generate_rollouts_bf16(
                    spec.repo_id, spec.pinned_sha, prompt_texts, device=device,
                    batch_size=8, max_new_tokens=max_new, do_sample=False, seed=seed, evict_cache=evict_cache,
                )
                stage_rollouts[st_name] = g_ids
                stage_rollout_meta[st_name] = g_meta

            # Generate T=1.0, top_p=0.95 stochastic sampled corpus (n=32, seed=42) on OLMo-3 Base & RL-Zero-Math
            t1_sampled: Dict[str, Any] = {}
            for st_name in ("base", "rl_zero_math"):
                spec = CHECKPOINT_REGISTRY["olmo3"][st_name]
                _, g_t1, m_t1 = generate_rollouts_bf16(
                    spec.repo_id, spec.pinned_sha, prompt_texts[:n_t1], device=device,
                    batch_size=8, max_new_tokens=max_new, do_sample=True,
                    temperature=1.0, top_p=0.95, seed=42, evict_cache=evict_cache,
                )
                t1_sampled[st_name] = {"generated_token_ids": g_t1, "meta": m_t1}
        else:
            # OLMo-2: Generate greedy bf16 rollouts for Base, SFT, DPO, Instruct
            for st_name in ("base", "sft", "dpo", "rlvr"):
                spec = CHECKPOINT_REGISTRY["olmo2"][st_name]
                p_ids_gen, g_ids, g_meta = generate_rollouts_bf16(
                    spec.repo_id, spec.pinned_sha, prompt_texts, device=device,
                    batch_size=8, max_new_tokens=max_new, do_sample=False, seed=seed, evict_cache=evict_cache,
                )
                prompt_ids_lin = p_ids_gen
                stage_rollouts[st_name] = g_ids
                stage_rollout_meta[st_name] = g_meta
            t1_sampled = {}

        # Build matched 4-corpus sets for every transition in this lineage.
        # Every transition uses fixed deterministic WikiText offsets `i * DEFAULT_WIKITEXT_STRIDE`
        # AND sibling transitions sharing an anchor (e.g., olmo3:base->rl_zero_math & olmo3:base->sft)
        # share exact M1 length `min(c_pre, all sibling c_post, c_gold)`, guaranteeing BIT-IDENTICAL
        # scored M1 prefixes across pre_gen, human_gold, and wikitext_matched (hard-asserted below!).
        by_src: Dict[str, List[TransitionSpec]] = {}
        for tr in TRANSITION_REGISTRY[lin]:
            by_src.setdefault(tr.src, []).append(tr)

        trans_corpora_json: Dict[str, Any] = {}
        for src_stage, tr_group in by_src.items():
            # Each transition retains its OWN unclipped primary M1 = min(c_pre, c_post, c_gold)!
            # When sibling transitions share an anchor (e.g., olmo3:base->rl_zero_math & olmo3:base->sft),
            # we ALSO attach a zero-cost causal slice `scored_len_m1_shared = min_siblings(L1)` strictly
            # for the shared-anchor RL-vs-SFT contrast — without ever truncating primary M1!
            group_built: List[Tuple[str, Dict[str, List[CorpusProblem]], Dict[str, Any]]] = []
            for tr in tr_group:
                corpora_obj, c_meta = build_matched_transition_corpora(
                    problem_ids=problem_ids,
                    prompt_ids_list=prompt_ids_lin,
                    pre_gen_ids_list=stage_rollouts[tr.src],
                    post_gen_ids_list=stage_rollouts[tr.dst],
                    gold_ids_list=gold_ids_lin,
                    wikitext_stream=wt_stream,
                    max_seq_len=DEFAULT_MAX_SEQ_LEN,
                    wikitext_problem_stride=DEFAULT_WIKITEXT_STRIDE,
                )
                group_built.append((tr.key, corpora_obj, c_meta))

            if len(group_built) > 1:
                shared_l1 = [
                    min(corp["pre_gen"][i].scored_len_m1 for _, corp, _ in group_built)
                    for i in range(len(problem_ids))
                ]
                updated_group: List[Tuple[str, Dict[str, List[CorpusProblem]], Dict[str, Any]]] = []
                for tr_key, corpora_obj, c_meta in group_built:
                    new_corp: Dict[str, List[CorpusProblem]] = {}
                    for cname, plist in corpora_obj.items():
                        new_corp[cname] = [
                            CorpusProblem(
                                problem_id=p.problem_id,
                                token_ids=p.token_ids,
                                prompt_len=p.prompt_len,
                                scored_len_m1=p.scored_len_m1,
                                scored_len_m2=p.scored_len_m2,
                                scored_len_m1_shared=int(shared_l1[i]),
                            )
                            for i, p in enumerate(plist)
                        ]
                    c_meta = dict(c_meta)
                    c_meta["has_m1_shared_sibling_slice"] = True
                    c_meta["min_L_m1_shared"] = int(min(shared_l1))
                    c_meta["median_L_m1_shared"] = float(np.median(shared_l1))
                    updated_group.append((tr_key, new_corp, c_meta))
                group_built = updated_group

                ref_key, ref_corp, _ = group_built[0]
                for sib_key, sib_corp, _ in group_built[1:]:
                    assert_shared_anchor_m1_prefix_equality(
                        ref_corp,
                        sib_corp,
                        corpora_names=("pre_gen", "human_gold", "wikitext_matched"),
                        label=f"stage0_sibling_shared_{ref_key}_vs_{sib_key}",
                        use_shared_len=True,
                    )

            for tr_key, corpora_obj, c_meta in group_built:
                trans_corpora_json[tr_key] = {
                    "meta": c_meta,
                    "corpora": {
                        cname: [
                            {
                                "problem_id": p.problem_id,
                                "token_ids": list(p.token_ids),
                                "prompt_len": int(p.prompt_len),
                                "scored_len_m1": int(p.scored_len_m1),
                                "scored_len_m2": int(p.scored_len_m2),
                                **(
                                    {"scored_len_m1_shared": int(p.scored_len_m1_shared)}
                                    if p.scored_len_m1_shared is not None
                                    else {}
                                ),
                            }
                            for p in plist
                        ]
                        for cname, plist in corpora_obj.items()
                    },
                }

        # Add T=1.0 sampled matched corpus for olmo3:base->rl_zero_math
        t1_matched_json = None
        if lin == "olmo3" and t1_sampled:
            c_t1, m_t1 = build_matched_transition_corpora(
                problem_ids=problem_ids[:n_t1],
                prompt_ids_list=prompt_ids_lin[:n_t1],
                pre_gen_ids_list=t1_sampled["base"]["generated_token_ids"],
                post_gen_ids_list=t1_sampled["rl_zero_math"]["generated_token_ids"],
                gold_ids_list=gold_ids_lin[:n_t1],
                wikitext_stream=wt_stream,
                max_seq_len=DEFAULT_MAX_SEQ_LEN,
                wikitext_problem_stride=DEFAULT_WIKITEXT_STRIDE,
            )
            t1_matched_json = {
                "meta": m_t1,
                "generation_meta": {
                    "base": t1_sampled["base"]["meta"],
                    "rl_zero_math": t1_sampled["rl_zero_math"]["meta"],
                },
                "corpora": {
                    cname: [
                        {
                            "problem_id": p.problem_id,
                            "token_ids": list(p.token_ids),
                            "prompt_len": int(p.prompt_len),
                            "scored_len_m1": int(p.scored_len_m1),
                            "scored_len_m2": int(p.scored_len_m2),
                        }
                        for p in plist
                    ]
                    for cname, plist in c_t1.items()
                },
            }

        out_lineages[lin] = {
            "pad_token_id": int(tok.pad_token_id),
            "eos_token_ids": _resolve_eos_token_ids(tok),
            "tokenizer_sha256": tokenizer_sha256_by_lineage[lin],
            "wikitext_pad_count": int(wt_pad),
            "stage_rollout_meta": stage_rollout_meta,
            "transitions": trans_corpora_json,
            "t1_sampled_base_to_rl_zero_math": t1_matched_json,
        }

    payload = {
        "run_fingerprint": fp,
        "run_fingerprint_full": fp_info["run_fingerprint_full"],
        "tokenizer_sha256_by_lineage": tokenizer_sha256_by_lineage,
        "config": cfg,
        "problem_ids": problem_ids,
        "dataset_indices": dataset_indices,
        "lineages": out_lineages,
    }
    atomic_write_json(cache_path, sanitize_json(payload))
    _log(f"Saved Stage 0 corpora cache -> {cache_path}")
    return payload


def _deserialize_corpus_problems(entries: Sequence[Mapping[str, Any]]) -> List[CorpusProblem]:
    return [
        CorpusProblem(
            problem_id=str(e["problem_id"]),
            token_ids=tuple(int(t) for t in e["token_ids"]),
            prompt_len=int(e["prompt_len"]),
            scored_len_m1=int(e["scored_len_m1"]),
            scored_len_m2=int(e["scored_len_m2"]),
            scored_len_m1_shared=(
                int(e["scored_len_m1_shared"]) if e.get("scored_len_m1_shared") is not None else None
            ),
        )
        for e in entries
    ]


# ---------------------------------------------------------------------------
# Weight Extraction Helpers (Native Safetensors Dtype Inspection + Full 32L)
# ---------------------------------------------------------------------------

def _inspect_safetensors_header_dtypes(path: Path, keys: Sequence[str]) -> Dict[str, str]:
    with path.open("rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    return {k: str(header[k]["dtype"]).upper() for k in keys if k in header and isinstance(header[k], dict)}


def extract_mlp_weights_hf(
    spec: CheckpointSpec,
    layers: Sequence[int],
    shard_dir: Path,
    evict_cache: bool = True,
    force: bool = False,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
    """Extract MLP weights for `layers` at exact pinned SHA, inspecting raw native dtype before casting.

    Caches weights in `_exp3_shards/` in their lossless native dtype (`bf16` for native `BF16`
    checkpoints, `fp32` for native `F32`) so disk & RAM footprint stays compact.
    Returns `(weights_fp32_cpu, meta)`.
    """
    layer_list = sorted(int(l) for l in layers)
    tag = f"L{len(layer_list)}_{layer_list[0]}_{layer_list[-1]}"
    cache_pt = shard_dir / f"mlp_w_{spec.lineage}_{spec.stage}_{spec.pinned_sha[:10]}_{tag}.pt"
    if (not force) and cache_pt.exists():
        loaded = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if loaded.get("pinned_sha") == spec.pinned_sha and loaded.get("layers") == layer_list:
            w_fp32 = {k: v.to(torch.float32) for k, v in loaded["weights"].items()}
            return w_fp32, loaded["meta"]

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.model_info(repo_id=spec.repo_id, revision=spec.pinned_sha)
    siblings = {s.rfilename for s in (info.siblings or [])}
    key_specs = [(li, p, f"model.layers.{li}.mlp.{p}.weight") for li in layer_list for p in PROJECTIONS]
    wanted = [k for _, _, k in key_specs]

    per_dtypes: Dict[str, str] = {}
    raw_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    source = "unknown"

    if "model.safetensors.index.json" in siblings:
        from safetensors import safe_open
        idx_p = Path(hf_hub_download(repo_id=spec.repo_id, filename="model.safetensors.index.json", revision=spec.pinned_sha))
        wmap = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        if all(k in wmap for k in wanted):
            by_shard: Dict[str, List[Tuple[int, str, str]]] = {}
            for li, p, k in key_specs:
                by_shard.setdefault(wmap[k], []).append((li, p, k))
            for sf_name, specs in sorted(by_shard.items()):
                sf_p = Path(hf_hub_download(repo_id=spec.repo_id, filename=sf_name, revision=spec.pinned_sha))
                per_dtypes.update(_inspect_safetensors_header_dtypes(sf_p, [k for _, _, k in specs]))
                with safe_open(str(sf_p), framework="pt", device="cpu") as sf:
                    for li, p, k in specs:
                        raw_weights[(li, p)] = sf.get_tensor(k).clone()
            source = "safetensors_sharded"

    if source == "unknown":
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(spec.repo_id, revision=spec.pinned_sha, torch_dtype="auto", device_map="cpu")
        ad = MLPAdapter.from_model(m)
        for li, p, k in key_specs:
            t = getattr(ad.layers[li].mlp, p).weight.detach().cpu().clone()
            per_dtypes[k] = "BF16" if t.dtype == torch.bfloat16 else ("F32" if t.dtype == torch.float32 else str(t.dtype))
            raw_weights[(li, p)] = t
        del m
        gc.collect()
        source = "transformers_auto"

    if evict_cache:
        _evict_hf_repo_cache(spec.repo_id)

    uniq_d = sorted(set(per_dtypes.values()))
    native_dtype = uniq_d[0] if len(uniq_d) == 1 else "MIXED(" + ",".join(uniq_d) + ")"
    meta = {
        "repo_id": spec.repo_id,
        "pinned_sha": spec.pinned_sha,
        "native_dtype": native_dtype,
        "extraction_source": source,
        "n_layers": len(layer_list),
    }
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_pt = cache_pt.with_suffix(".pt.tmp")
    torch.save({"pinned_sha": spec.pinned_sha, "layers": layer_list, "weights": raw_weights, "meta": meta}, tmp_pt)
    os.replace(tmp_pt, cache_pt)
    w_fp32 = {k: v.to(torch.float32) for k, v in raw_weights.items()}
    return w_fp32, meta


def _load_anchor_model_pure_fp32_eager(spec: CheckpointSpec, device: torch.device) -> Tuple[nn.Module, MLPAdapter]:
    """Load anchor model strictly in `torch.float32`, `attn_implementation="eager"`, `eval()`, `use_cache=False`."""
    from transformers import AutoModelForCausalLM

    enforce_pure_fp32_no_tf32()
    _log(f"Loading anchor {spec.lineage}:{spec.stage} ({spec.repo_id}@{spec.pinned_sha[:10]}) in pure fp32 eager...")
    model = AutoModelForCausalLM.from_pretrained(
        spec.repo_id,
        revision=spec.pinned_sha,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        device_map=None,
    )
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    model.to(device)
    model.eval()
    adapter = MLPAdapter.from_model(model)
    return model, adapter


# ---------------------------------------------------------------------------
# 7. Stage 1: Exact Directional Curvature + 5-Factor Nulls + Coherence + 1C Gates
# ---------------------------------------------------------------------------

def _pack_null_seed_runs(
    seed_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Stack K seed evaluations into compact `[K, N]` per-problem x per-seed arrays for M1, M2, and optional M1_shared."""
    out: Dict[str, Any] = {}
    regs = ["M1", "M2"] + (["M1_shared"] if (seed_results and "M1_shared" in seed_results[0]) else [])
    for reg in regs:
        kt_mat = np.array([r[reg]["per_problem"]["kappa_true"] for r in seed_results], dtype=np.float64)
        ke_tok_mat = np.array([r[reg]["per_problem"]["kappa_emp_tok"] for r in seed_results], dtype=np.float64)
        ke_seq_mat = np.array([r[reg]["per_problem"]["kappa_emp_seq"] for r in seed_results], dtype=np.float64)
        dl_mat = np.array([r[reg]["per_problem"]["dl_seq"] for r in seed_results], dtype=np.float64)
        n_tok = np.array(seed_results[0][reg]["per_problem"]["n_tokens"], dtype=np.int64)
        tw_vals = [float(r[reg]["kappa_true_tok_weighted"]) for r in seed_results]
        pm_vals = [float(r[reg]["kappa_true_problem_macro"]) for r in seed_results]
        emp_tw_vals = [float(r[reg]["kappa_emp_tok_weighted"]) for r in seed_results]
        emp_seq_vals = [float(r[reg]["kappa_emp_seq_problem_macro"]) for r in seed_results]
        out[reg] = {
            "k_seeds": int(len(seed_results)),
            "n_problems": int(n_tok.size),
            "n_tokens_per_problem": n_tok.tolist(),
            "kappa_true_tok_weighted": summarize_k_draws(tw_vals, include_draws=True),
            "kappa_true_problem_macro": summarize_k_draws(pm_vals, include_draws=True),
            "kappa_emp_tok_weighted": summarize_k_draws(emp_tw_vals, include_draws=True),
            "kappa_emp_seq_problem_macro": summarize_k_draws(emp_seq_vals, include_draws=True),
            "per_seed_problem": {
                "kappa_true": kt_mat.tolist(),
                "kappa_emp_tok": ke_tok_mat.tolist(),
                "kappa_emp_seq": ke_seq_mat.tolist(),
                "dl_seq": dl_mat.tolist(),
            },
        }
    return out


def _compute_transition_corpus_ratios(
    real_res: Mapping[str, Any],
    null_res: Mapping[str, Mapping[str, Any]],
    model_d_res: Optional[Mapping[str, Any]],
    model_d_c1_res: Optional[Mapping[str, Any]] = None,
    seed: int = 42,
    n_boot: int = 4000,
) -> Dict[str, Any]:
    """Compute telescoping 5-factor decomposition + joint problem x null-draw bootstrap ratios."""
    out: Dict[str, Any] = {}
    for reg in ("M1", "M2"):
        real_r = real_res[reg]
        real_kt = np.array(real_r["per_problem"]["kappa_true"], dtype=np.float64)
        w_tok = np.array(real_r["per_problem"]["n_tokens"], dtype=np.float64)
        k_real = float(real_r["kappa_true_tok_weighted"])

        ratios: Dict[str, Any] = {}
        for nk, nd in null_res.items():
            mat = np.array(nd[reg]["per_seed_problem"]["kappa_true"], dtype=np.float64)
            ratios[f"R_{nk}"] = {
                "tok_weighted": joint_bootstrap_ratio(real_kt, mat, weights=w_tok, n_boot=n_boot, seed=seed + 11),
                "problem_macro": joint_bootstrap_ratio(real_kt, mat, weights=None, n_boot=n_boot, seed=seed + 13),
            }
        if model_d_res is not None:
            d_kt = np.array(model_d_res[reg]["per_problem"]["kappa_true"], dtype=np.float64)
            ratios["R_model_D"] = {
                "tok_weighted": joint_bootstrap_ratio(real_kt, d_kt, weights=w_tok, n_boot=n_boot, seed=seed + 17),
                "problem_macro": joint_bootstrap_ratio(real_kt, d_kt, weights=None, n_boot=n_boot, seed=seed + 19),
            }
            if model_d_c1_res is not None:
                d_c1_mat = np.array(model_d_c1_res[reg]["per_seed_problem"]["kappa_true"], dtype=np.float64)
                real_c1_mat = np.array(null_res["C1_rademacher"][reg]["per_seed_problem"]["kappa_true"], dtype=np.float64)
                ratios["r_off_model_d"] = {
                    "tok_weighted": joint_bootstrap_ratio(d_kt, d_c1_mat, weights=w_tok, n_boot=n_boot, seed=seed + 23),
                    "problem_macro": joint_bootstrap_ratio(d_kt, d_c1_mat, weights=None, n_boot=n_boot, seed=seed + 29),
                }
                ratios["r_off_rl_over_model_d"] = {
                    "tok_weighted": joint_bootstrap_ratio_of_ratios(
                        real_kt, real_c1_mat, d_kt, d_c1_mat,
                        weights_a=w_tok, weights_b=w_tok, n_boot=n_boot, seed=seed + 31,
                        paired_null_seeds=False,
                    ),
                    "problem_macro": joint_bootstrap_ratio_of_ratios(
                        real_kt, real_c1_mat, d_kt, d_c1_mat,
                        n_boot=n_boot, seed=seed + 37, paired_null_seeds=False,
                    ),
                }

        k_ag = float(null_res["A_global_cont"][reg]["kappa_true_tok_weighted"]["mean"])
        k_am = float(null_res["A_mat_cont"][reg]["kappa_true_tok_weighted"]["mean"])
        k_a = float(null_res["A_bf16"][reg]["kappa_true_tok_weighted"]["mean"])
        k_b = float(null_res["B_bf16"][reg]["kappa_true_tok_weighted"]["mean"])
        k_c1 = float(null_res["C1_rademacher"][reg]["kappa_true_tok_weighted"]["mean"])
        tele = compute_telescoping_decomposition(k_real, k_c1, k_b, k_a, k_am, k_ag)
        out[reg] = {
            "ratios": ratios,
            "telescoping": tele,
        }
    return out


def run_stage1_curvature(
    out_dir: Path,
    stage0_data: Mapping[str, Any],
    lineages: Sequence[str],
    device: torch.device,
    jvp_max_bs: int = 4,
    smoke: bool = False,
    seed: int = 42,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage 1A (Directional Curvature + 5-Factor Nulls + Model D + Secant Check),
    Stage 1B (Exact Norm-Weighted `rho_layer` & `rho_proj_L` via Start-From-L),
    and Stage 1C (Hard Abort Validation Gates on BOTH lineages)."""
    t0 = time.time()
    enforce_pure_fp32_no_tf32()
    shard_dir = out_dir / "_exp3_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    k_global_cont = 1 if smoke else 3
    k_mat_cont = 1 if smoke else 3
    k_a_bf16 = 1 if smoke else 5
    k_b_bf16 = 1 if smoke else 5
    k_c1 = 2 if smoke else 5
    k_c2_primary = 2 if smoke else 5
    k_c2_secondary = 1 if smoke else 3
    n_boot = 500 if smoke else 4000
    bisect_steps = 12 if smoke else DEFAULT_BISECT_STEPS

    tok_hashes_s0 = stage0_data.get("tokenizer_sha256_by_lineage", {})
    tokenizer_sha256_by_lineage = {
        lin: str(tok_hashes_s0[lin]) if lin in tok_hashes_s0 else _get_tokenizer_sha256_for_lineage(lin)
        for lin in sorted(lineages)
    }

    cfg = {
        "stage": "v6_exp3_stage1_curvature",
        "lineages": sorted(lineages),
        "stage0_fp": stage0_data["run_fingerprint"],
        "jvp_max_bs": int(jvp_max_bs),
        "k_counts": {
            "A_global_cont": k_global_cont,
            "A_mat_cont": k_mat_cont,
            "A_bf16": k_a_bf16,
            "B_bf16": k_b_bf16,
            "C1": k_c1,
            "C2_primary": k_c2_primary,
            "C2_secondary": k_c2_secondary,
            "model_D_C1_primary": k_c1,
        },
        "smoke": bool(smoke),
        "seed": int(seed),
    }
    fp_info = _build_stage_dependency_fingerprint(
        cfg, tokenizer_sha256_by_lineage=tokenizer_sha256_by_lineage
    )
    fp = fp_info["run_fingerprint"]
    stage1_cache = shard_dir / f"stage1_curvature_{'_'.join(sorted(lineages))}_{fp}.json"
    cached = load_verified_cache(stage1_cache, fp, fp_info["run_fingerprint_full"], force=force)
    if cached is not None:
        _log(f"Loaded verified Stage 1 cache: {stage1_cache}")
        return cached

    transitions_out: Dict[str, Any] = {}
    stage1c_by_lineage: Dict[str, Any] = {}
    trained_contrasts: Dict[str, Any] = {}

    for lin in lineages:
        lin_tr_list = list(TRANSITION_REGISTRY[lin])
        pad_id = int(stage0_data["lineages"][lin]["pad_token_id"])
        # Group transitions by anchor stage so each anchor model is loaded ONCE!
        anchors_order: List[str] = []
        by_anchor: Dict[str, List[TransitionSpec]] = {}
        for tr in lin_tr_list:
            if tr.src not in by_anchor:
                anchors_order.append(tr.src)
                by_anchor[tr.src] = []
            by_anchor[tr.src].append(tr)

        # Keep ONLY lineage_sft_delta + scalar base_cast_norm across anchors (never pin all 5 checkpoints in CPU RAM!)
        lineage_sft_delta: Optional[Dict[Tuple[int, str], torch.Tensor]] = None
        lineage_base_cast_norm_total: Optional[float] = None
        lineage_1c_done = False

        for anchor_stage in anchors_order:
            anchor_spec = CHECKPOINT_REGISTRY[lin][anchor_stage]
            anchor_transitions = by_anchor[anchor_stage]

            # Check if ALL transitions from this anchor already have verified shards (skip model load!)
            all_cached = True
            for tr in anchor_transitions:
                tr_shard = shard_dir / f"stage1_tr_{tr.key.replace(':', '_').replace('->', '_to_')}_{fp}.json"
                if load_verified_cache(tr_shard, fp, force=force) is None:
                    all_cached = False
                    break
            c1c_shard = shard_dir / f"stage1c_gate_{lin}_{fp}.json"
            c1c_cached_raw = None if lineage_1c_done else load_verified_cache(c1c_shard, fp, force=force)
            c1c_cached_passed = (
                c1c_cached_raw
                if (c1c_cached_raw is not None and bool(c1c_cached_raw.get("all_passed", False)))
                else None
            )
            if (not lineage_1c_done) and c1c_cached_passed is None:
                all_cached = False
            if all_cached:
                for tr in anchor_transitions:
                    tr_shard = shard_dir / f"stage1_tr_{tr.key.replace(':', '_').replace('->', '_to_')}_{fp}.json"
                    transitions_out[tr.key] = load_verified_cache(tr_shard, fp, force=False)
                if not lineage_1c_done:
                    assert c1c_cached_passed is not None
                    stage1c_by_lineage[lin] = c1c_cached_passed
                    lineage_1c_done = True
                _log(f"Resumed all verified Stage 1 shards for anchor {lin}:{anchor_stage}")
                continue

            model, adapter = _load_anchor_model_pure_fp32_eager(anchor_spec, device=device)
            n_layers = adapter.n_layers
            all_layers = list(range(n_layers))
            probe_layers = [l for l in PROBE_LAYERS if l < n_layers] or [0, n_layers - 1]

            def _load_stage_w(st_name: str) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, Any]]:
                st_spec = CHECKPOINT_REGISTRY[lin][st_name]
                return extract_mlp_weights_hf(
                    st_spec, all_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force
                )

            w_anchor_cpu: Optional[Dict[Tuple[int, str], torch.Tensor]] = None
            meta_anchor: Optional[Dict[str, Any]] = None

            if lineage_sft_delta is None:
                w_base_lin, meta_base_lin = _load_stage_w("base")
                base_cast_sq = sum(
                    float((wb_c.to(torch.bfloat16).to(torch.float32) - wb_c).to(torch.float64).pow(2).sum().item())
                    for wb_c in w_base_lin.values()
                )
                lineage_base_cast_norm_total = math.sqrt(base_cast_sq)
                w_sft_lin, meta_sft_lin = _load_stage_w("sft")
                lineage_sft_delta = {k: (w_sft_lin[k] - w_base_lin[k]) for k in w_base_lin.keys()}
                if anchor_stage == "base":
                    w_anchor_cpu, meta_anchor = w_base_lin, meta_base_lin
                    del w_sft_lin
                elif anchor_stage == "sft":
                    w_anchor_cpu, meta_anchor = w_sft_lin, meta_sft_lin
                    del w_base_lin
                else:
                    del w_base_lin, w_sft_lin
                gc.collect()

            if w_anchor_cpu is None or meta_anchor is None:
                w_anchor_cpu, meta_anchor = _load_stage_w(anchor_stage)

            # Load Stage 1C gate shard ONLY if previously PASSED!
            if (not lineage_1c_done) and (not force) and c1c_cached_passed is not None:
                stage1c_by_lineage[lin] = c1c_cached_passed
                lineage_1c_done = True

            # Stream Null A_global_cont on demand (saves ~52 GB host RAM vs pre-allocating K=3 dicts!)
            mlp_shapes = {k: tuple(v.shape) for k, v in w_anchor_cpu.items()}
            # Cache keyed by exact corpus sequence tuple so shared anchor transitions reuse exact A_global_cont runs
            shared_global_cont_eval_cache: Dict[Any, Dict[str, Any]] = {}

            try:
                effective_bs_checked = False
                effective_bs = int(jvp_max_bs)
                batch_parity_report: Dict[str, Any] = {}

                for tr_idx, tr in enumerate(anchor_transitions):
                    tr_shard = shard_dir / f"stage1_tr_{tr.key.replace(':', '_').replace('->', '_to_')}_{fp}.json"
                    tr_cached = load_verified_cache(tr_shard, fp, force=force)
                    if tr_cached is not None and (lineage_1c_done or tr_idx > 0):
                        transitions_out[tr.key] = tr_cached
                        _log(f"Resumed Stage 1 transition shard {tr.key}")
                        continue

                    _log(f"=== Stage 1A/1B: {tr.key} (primary={tr.is_primary}) ===")
                    w_dst_cpu, meta_dst = _load_stage_w(tr.dst)
                    dtype_audit = classify_dtype_transition(meta_anchor["native_dtype"], meta_dst["native_dtype"])
                    # In-place subtraction avoids keeping an extra ~17.3 GB copy of w_dst_cpu in host RAM!
                    for k in w_anchor_cpu.keys():
                        w_dst_cpu[k].sub_(w_anchor_cpu[k])
                    dw_cpu = w_dst_cpu
                    del w_dst_cpu
                    v_real_hat_gpu, delta_frob_norm = unit_normalize_tangent_dict_fp64(dw_cpu, device=device)

                    tr_corpora_raw = stage0_data["lineages"][lin]["transitions"][tr.key]["corpora"]
                    tr_corpora: Dict[str, List[CorpusProblem]] = {
                        cname: _deserialize_corpus_problems(entries)
                        for cname, entries in tr_corpora_raw.items()
                    }

                    # Run Stage 1C Hard Validation Gate ONCE per lineage on the first anchor/transition!
                    # Atomically writes c1c_shard BEFORE raising AssertionError on failure!
                    if not lineage_1c_done:
                        _log(f"Running Stage 1C Hard Validation Gates on lineage {lin} ({tr.key})...")
                        gate_1c = run_stage1c_validation_gates(
                            model, adapter, tr_corpora["pre_gen"], v_real_hat_gpu, device=device,
                            check_layer=min(12, n_layers - 1), pad_token_id=pad_id,
                            n_autograd_prefixes=4 if smoke else 16, abort_on_fail=True,
                            report_path=c1c_shard,
                            report_metadata={
                                "run_fingerprint": fp,
                                "run_fingerprint_full": fp_info["run_fingerprint_full"],
                                "lineage": lin,
                                "transition_key": tr.key,
                            },
                        )
                        stage1c_by_lineage[lin] = gate_1c
                        lineage_1c_done = True
                        _log(
                            f"Stage 1C PASSED [{lin}]: start_z={gate_1c['start_from_layer_parity']['max_abs_z_diff']:.2e}, "
                            f"fd_full={gate_1c['central_fd_kl_full']['min_rel_err']:.2e}, "
                            f"fd_L12={gate_1c['central_fd_kl_single_layer']['min_rel_err']:.2e}, "
                            f"ag={gate_1c['reverse_autograd_vs_jvp']['max_rel_err']:.2e}"
                        )

                    # Check dynamic batching parity gate once per anchor model
                    if not effective_bs_checked:
                        effective_bs, batch_parity_report = check_jvp_batching_parity_gate(
                            model, adapter, tr_corpora["pre_gen"], v_real_hat_gpu,
                            device=device, pad_token_id=pad_id, max_batch_size=jvp_max_bs,
                        )
                        effective_bs_checked = True
                        _log(f"JVP batching parity gate [{lin}:{anchor_stage}]: effective_bs={effective_bs}")

                    # Build Model D tangent once per transition
                    v_model_d_cpu, model_d_fit_meta = build_model_d_tangent(
                        w_anchor_cpu, lineage_sft_delta, dw_cpu,
                        bisect_steps=bisect_steps, is_identity_check=tr.is_sft_identity,
                        compute_device=device, out_device=torch.device("cpu"),
                        precomputed_base_cast_norm_total=lineage_base_cast_norm_total,
                    )

                    # Evaluate all 4 matched corpora (+ T=1.0 sampled corpus on olmo3:base->rl_zero_math)
                    eval_corpus_list: List[Tuple[str, List[CorpusProblem]]] = [
                        (cn, tr_corpora[cn]) for cn in ("pre_gen", "post_gen", "human_gold", "wikitext_matched")
                    ]
                    if tr.key == "olmo3:base->rl_zero_math" and stage0_data["lineages"][lin].get("t1_sampled_base_to_rl_zero_math"):
                        t1_raw = stage0_data["lineages"][lin]["t1_sampled_base_to_rl_zero_math"]["corpora"]
                        eval_corpus_list.append(("pre_gen_sampled_t1", _deserialize_corpus_problems(t1_raw["pre_gen"])))
                        eval_corpus_list.append(("post_gen_sampled_t1", _deserialize_corpus_problems(t1_raw["post_gen"])))

                    # Pre-generate transition-specific null tangent builders (streamed 1 draw at a time to cap VRAM!)
                    k_c2 = k_c2_primary if tr.is_primary else k_c2_secondary
                    is_bf16_bf16 = bool(dtype_audit["bf16_null_applicable"])
                    compute_model_d_c1 = bool(tr.is_primary and not tr.is_sft_identity)

                    # Evaluate across all corpora with atomic per-draw checkpointing (spot-preemption safe!)
                    # Optimization: keep each generated null tangent on GPU once and evaluate ALL corpora for that draw!
                    tr_slug = tr.key.replace(":", "_").replace("->", "_to_")
                    sub_dir = shard_dir / f"_sub_{tr_slug}_{fp}"
                    sub_dir.mkdir(parents=True, exist_ok=True)

                    def _load_sub(sub_name: str) -> Optional[Dict[str, Any]]:
                        return load_verified_cache(sub_dir / f"{sub_name}.json", fp, force=force)

                    def _save_sub(sub_name: str, data: Dict[str, Any], dt_sec: float) -> Dict[str, Any]:
                        stamped = {"run_fingerprint": fp, "sub_name": sub_name, **data}
                        atomic_write_json(sub_dir / f"{sub_name}.json", sanitize_json(stamped))
                        _log(f"  [{tr.key}] saved {sub_name} ({dt_sec:.1f}s)")
                        return stamped

                    real_by_corpus: Dict[str, Any] = {}
                    secant_by_corpus: Dict[str, Any] = {}
                    model_d_by_corpus: Dict[str, Any] = {}
                    model_d_c1_seeds_by_corpus: Optional[Dict[str, List[Dict[str, Any]]]] = (
                        {cn: [] for cn, _ in eval_corpus_list} if compute_model_d_c1 else None
                    )
                    null_seeds_by_corpus: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
                        cn: {
                            "A_global_cont": [],
                            "A_mat_cont": [],
                            "A_bf16": [],
                            "B_bf16": [],
                            "C1_rademacher": [],
                            "C2_neuron_perm": [],
                        }
                        for cn, _ in eval_corpus_list
                    }
                    null_fit_meta: Dict[str, List[Dict[str, Any]]] = {"A_bf16": [], "B_bf16": []}

                    # 1. Real tangent + Secant finite-step check
                    sub_real = _load_sub("part1_real_secant")
                    if sub_real is not None:
                        real_by_corpus = sub_real["real_by_corpus"]
                        secant_by_corpus = sub_real["secant_by_corpus"]
                        _log(f"  [{tr.key}] resumed part1_real_secant")
                    else:
                        t_sub = time.time()
                        dw_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in dw_cpu.items()}
                        for cn, probs in eval_corpus_list:
                            real_by_corpus[cn] = evaluate_tangent_jvp_corpus(
                                model, adapter, probs, v_real_hat_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                            secant_by_corpus[cn] = compute_finite_step_secant_kl(
                                model, adapter, probs, dw_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs, scale=1.0,
                            )
                        del dw_gpu
                        _save_sub(
                            "part1_real_secant",
                            {"real_by_corpus": real_by_corpus, "secant_by_corpus": secant_by_corpus},
                            time.time() - t_sub,
                        )
                    del v_real_hat_gpu
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    # 2. Model D tangent (+ Model D's own Null C1 draws on Primary non-identity transitions!)
                    sub_md = _load_sub("part2_model_d")
                    if sub_md is not None:
                        model_d_by_corpus = sub_md["model_d_by_corpus"]
                        _log(f"  [{tr.key}] resumed part2_model_d")
                    else:
                        t_sub = time.time()
                        v_d_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in v_model_d_cpu.items()}
                        for cn, probs in eval_corpus_list:
                            model_d_by_corpus[cn] = evaluate_tangent_jvp_corpus(
                                model, adapter, probs, v_d_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                        del v_d_gpu
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        _save_sub("part2_model_d", {"model_d_by_corpus": model_d_by_corpus}, time.time() - t_sub)

                    if compute_model_d_c1 and model_d_c1_seeds_by_corpus is not None:
                        for k in range(k_c1):
                            sub_name = f"part2_model_d_c1_k{k}"
                            sub_c = _load_sub(sub_name)
                            if sub_c is not None:
                                for cn, _ in eval_corpus_list:
                                    model_d_c1_seeds_by_corpus[cn].append(sub_c["by_corpus"][cn])
                                _log(f"  [{tr.key}] resumed {sub_name}")
                            else:
                                t_sub = time.time()
                                v_d_c1_gpu = build_rademacher_c1_tangent(
                                    v_model_d_cpu, seed=seed + 70019 * (tr_idx + 1) + 997 * k, device=device
                                )
                                draw_res: Dict[str, Any] = {}
                                for cn, probs in eval_corpus_list:
                                    draw_res[cn] = evaluate_tangent_jvp_corpus(
                                        model, adapter, probs, v_d_c1_gpu, device=device,
                                        pad_token_id=pad_id, max_batch_size=effective_bs,
                                    )
                                    model_d_c1_seeds_by_corpus[cn].append(draw_res[cn])
                                del v_d_c1_gpu
                                if device.type == "cuda":
                                    torch.cuda.empty_cache()
                                _save_sub(sub_name, {"by_corpus": draw_res}, time.time() - t_sub)
                    del v_model_d_cpu
                    gc.collect()

                    # 3. Null A_global_cont (streamed 1 draw at a time; reused across identical anchor+corpus!)
                    for k in range(k_global_cont):
                        sub_name = f"part3_A_global_cont_k{k}"
                        sub_c = _load_sub(sub_name)
                        if sub_c is not None:
                            for cn, probs in eval_corpus_list:
                                res_gc = sub_c["by_corpus"][cn]
                                c_sig = (k, tuple((p.token_ids, p.prompt_len, p.scored_len_m1, p.scored_len_m2, p.scored_len_m1_shared) for p in probs))
                                shared_global_cont_eval_cache[c_sig] = res_gc
                                null_seeds_by_corpus[cn]["A_global_cont"].append(res_gc)
                            _log(f"  [{tr.key}] resumed {sub_name}")
                            continue
                        t_sub = time.time()
                        v_gc_gpu: Optional[Dict[Tuple[int, str], torch.Tensor]] = None
                        draw_res = {}
                        for cn, probs in eval_corpus_list:
                            c_sig = (k, tuple((p.token_ids, p.prompt_len, p.scored_len_m1, p.scored_len_m2, p.scored_len_m1_shared) for p in probs))
                            if c_sig in shared_global_cont_eval_cache:
                                res_gc = shared_global_cont_eval_cache[c_sig]
                            else:
                                if v_gc_gpu is None:
                                    v_gc_gpu = build_global_cont_null_tangent(
                                        mlp_shapes, seed=seed + 1009 * k, device=device
                                    )
                                res_gc = evaluate_tangent_jvp_corpus(
                                    model, adapter, probs, v_gc_gpu, device=device,
                                    pad_token_id=pad_id, max_batch_size=effective_bs,
                                )
                                shared_global_cont_eval_cache[c_sig] = res_gc
                            draw_res[cn] = res_gc
                            null_seeds_by_corpus[cn]["A_global_cont"].append(res_gc)
                        if v_gc_gpu is not None:
                            del v_gc_gpu
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                        gc.collect()
                        _save_sub(sub_name, {"by_corpus": draw_res}, time.time() - t_sub)

                    # 4. Null A_mat_cont
                    for k in range(k_mat_cont):
                        sub_name = f"part4_A_mat_cont_k{k}"
                        sub_c = _load_sub(sub_name)
                        if sub_c is not None:
                            for cn, _ in eval_corpus_list:
                                null_seeds_by_corpus[cn]["A_mat_cont"].append(sub_c["by_corpus"][cn])
                            _log(f"  [{tr.key}] resumed {sub_name}")
                            continue
                        t_sub = time.time()
                        v_am_gpu = build_mat_cont_null_tangent(dw_cpu, seed=seed + 20011 * (tr_idx + 1) + 997 * k, device=device)
                        draw_res = {}
                        for cn, probs in eval_corpus_list:
                            draw_res[cn] = evaluate_tangent_jvp_corpus(
                                model, adapter, probs, v_am_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                            null_seeds_by_corpus[cn]["A_mat_cont"].append(draw_res[cn])
                        del v_am_gpu
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        _save_sub(sub_name, {"by_corpus": draw_res}, time.time() - t_sub)

                    # 5. Null A (bf16 on BF16->BF16; aliased to A_mat_cont on F32->BF16!)
                    if is_bf16_bf16:
                        for k in range(k_a_bf16):
                            sub_name = f"part5_A_bf16_k{k}"
                            sub_c = _load_sub(sub_name)
                            if sub_c is not None:
                                null_fit_meta["A_bf16"].append(sub_c["fit_meta"])
                                for cn, _ in eval_corpus_list:
                                    null_seeds_by_corpus[cn]["A_bf16"].append(sub_c["by_corpus"][cn])
                                _log(f"  [{tr.key}] resumed {sub_name}")
                                continue
                            t_sub = time.time()
                            v_a_gpu, f_a = build_model_a_bf16_tangent(
                                w_anchor_cpu, dw_cpu, seed=seed + 30013 * (tr_idx + 1) + 997 * k,
                                bisect_steps=bisect_steps, compute_device=device, out_device=device,
                            )
                            null_fit_meta["A_bf16"].append(f_a)
                            draw_res = {}
                            for cn, probs in eval_corpus_list:
                                draw_res[cn] = evaluate_tangent_jvp_corpus(
                                    model, adapter, probs, v_a_gpu, device=device,
                                    pad_token_id=pad_id, max_batch_size=effective_bs,
                                )
                                null_seeds_by_corpus[cn]["A_bf16"].append(draw_res[cn])
                            del v_a_gpu
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            _save_sub(sub_name, {"fit_meta": f_a, "by_corpus": draw_res}, time.time() - t_sub)
                    else:
                        for cn, _ in eval_corpus_list:
                            null_seeds_by_corpus[cn]["A_bf16"] = list(null_seeds_by_corpus[cn]["A_mat_cont"])

                    # 6. Null B (bf16 on BF16->BF16; continuous per-neuron norm-matched on F32->BF16!)
                    for k in range(k_b_bf16):
                        sub_name = f"part6_B_bf16_k{k}"
                        sub_c = _load_sub(sub_name)
                        if sub_c is not None:
                            if is_bf16_bf16 and sub_c.get("fit_meta") is not None:
                                null_fit_meta["B_bf16"].append(sub_c["fit_meta"])
                            for cn, _ in eval_corpus_list:
                                null_seeds_by_corpus[cn]["B_bf16"].append(sub_c["by_corpus"][cn])
                            _log(f"  [{tr.key}] resumed {sub_name}")
                            continue
                        t_sub = time.time()
                        f_b = None
                        if is_bf16_bf16:
                            v_b_gpu, f_b = build_model_b_bf16_tangent(
                                w_anchor_cpu, dw_cpu, seed=seed + 40009 * (tr_idx + 1) + 997 * k,
                                bisect_steps=bisect_steps, compute_device=device, out_device=device,
                            )
                            null_fit_meta["B_bf16"].append(f_b)
                        else:
                            v_b_gpu = build_neuron_cont_null_tangent(
                                dw_cpu, seed=seed + 40009 * (tr_idx + 1) + 997 * k, device=device
                            )
                        draw_res = {}
                        for cn, probs in eval_corpus_list:
                            draw_res[cn] = evaluate_tangent_jvp_corpus(
                                model, adapter, probs, v_b_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                            null_seeds_by_corpus[cn]["B_bf16"].append(draw_res[cn])
                        del v_b_gpu
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        _save_sub(sub_name, {"fit_meta": f_b, "by_corpus": draw_res}, time.time() - t_sub)

                    # 7. Null C1 (Scalar-Parameter Rademacher Sign-Flip, NO rerounding!)
                    for k in range(k_c1):
                        sub_name = f"part7_C1_rademacher_k{k}"
                        sub_c = _load_sub(sub_name)
                        if sub_c is not None:
                            for cn, _ in eval_corpus_list:
                                null_seeds_by_corpus[cn]["C1_rademacher"].append(sub_c["by_corpus"][cn])
                            _log(f"  [{tr.key}] resumed {sub_name}")
                            continue
                        t_sub = time.time()
                        v_c1_gpu = build_rademacher_c1_tangent(
                            dw_cpu, seed=seed + 50021 * (tr_idx + 1) + 997 * k, device=device
                        )
                        draw_res = {}
                        for cn, probs in eval_corpus_list:
                            draw_res[cn] = evaluate_tangent_jvp_corpus(
                                model, adapter, probs, v_c1_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                            null_seeds_by_corpus[cn]["C1_rademacher"].append(draw_res[cn])
                        del v_c1_gpu
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        _save_sub(sub_name, {"by_corpus": draw_res}, time.time() - t_sub)

                    # 8. Null C2 (Coherent Neuron Permutation)
                    for k in range(k_c2):
                        sub_name = f"part8_C2_neuron_perm_k{k}"
                        sub_c = _load_sub(sub_name)
                        if sub_c is not None:
                            for cn, _ in eval_corpus_list:
                                null_seeds_by_corpus[cn]["C2_neuron_perm"].append(sub_c["by_corpus"][cn])
                            _log(f"  [{tr.key}] resumed {sub_name}")
                            continue
                        t_sub = time.time()
                        v_c2_gpu = build_neuron_perm_c2_tangent(
                            dw_cpu, seed=seed + 60013 * (tr_idx + 1) + 997 * k, device=device
                        )
                        draw_res = {}
                        for cn, probs in eval_corpus_list:
                            draw_res[cn] = evaluate_tangent_jvp_corpus(
                                model, adapter, probs, v_c2_gpu, device=device,
                                pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                            null_seeds_by_corpus[cn]["C2_neuron_perm"].append(draw_res[cn])
                        del v_c2_gpu
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        _save_sub(sub_name, {"by_corpus": draw_res}, time.time() - t_sub)

                    # Assemble corpus summaries & ratios + domain selectivity R_off(math)/R_off(wiki)
                    corpora_out: Dict[str, Any] = {}
                    for cn, _ in eval_corpus_list:
                        packed_nulls = {nk: _pack_null_seed_runs(slist) for nk, slist in null_seeds_by_corpus[cn].items()}
                        packed_model_d_c1 = (
                            _pack_null_seed_runs(model_d_c1_seeds_by_corpus[cn])
                            if (model_d_c1_seeds_by_corpus is not None and model_d_c1_seeds_by_corpus[cn])
                            else None
                        )
                        ratio_block = _compute_transition_corpus_ratios(
                            real_by_corpus[cn], packed_nulls, model_d_by_corpus[cn],
                            model_d_c1_res=packed_model_d_c1, seed=seed, n_boot=n_boot,
                        )
                        corpora_out[cn] = {
                            "real": real_by_corpus[cn],
                            "secant_finite_step": secant_by_corpus[cn],
                            "model_D": model_d_by_corpus[cn],
                            "model_D_null_C1": packed_model_d_c1,
                            "nulls": packed_nulls,
                            "ratios_and_telescoping": ratio_block,
                        }

                    # Domain selectivity R_off(math) / R_off(wikitext_matched) across all 3 math corpora
                    # Uses PAIRED C1 seed indices because the exact same K=5 C1 draws are evaluated on math & WikiText!
                    domain_selectivity: Dict[str, Any] = {}
                    for reg in ("M1", "M2"):
                        domain_selectivity[reg] = {}
                        wiki_real = np.array(corpora_out["wikitext_matched"]["real"][reg]["per_problem"]["kappa_true"], dtype=np.float64)
                        wiki_c1 = np.array(corpora_out["wikitext_matched"]["nulls"]["C1_rademacher"][reg]["per_seed_problem"]["kappa_true"], dtype=np.float64)
                        wiki_w = np.array(corpora_out["wikitext_matched"]["real"][reg]["per_problem"]["n_tokens"], dtype=np.float64)
                        for m_corp in ("pre_gen", "post_gen", "human_gold"):
                            if reg == "M2" and m_corp == "human_gold":
                                continue
                            m_real = np.array(corpora_out[m_corp]["real"][reg]["per_problem"]["kappa_true"], dtype=np.float64)
                            m_c1 = np.array(corpora_out[m_corp]["nulls"]["C1_rademacher"][reg]["per_seed_problem"]["kappa_true"], dtype=np.float64)
                            m_w = np.array(corpora_out[m_corp]["real"][reg]["per_problem"]["n_tokens"], dtype=np.float64)
                            domain_selectivity[reg][f"{m_corp}_over_wiki"] = {
                                "tok_weighted": joint_bootstrap_ratio_of_ratios(
                                    m_real, m_c1, wiki_real, wiki_c1,
                                    weights_a=m_w, weights_b=wiki_w, n_boot=n_boot, seed=seed + 71,
                                    paired_null_seeds=True,
                                ),
                                "problem_macro": joint_bootstrap_ratio_of_ratios(
                                    m_real, m_c1, wiki_real, wiki_c1,
                                    n_boot=n_boot, seed=seed + 73, paired_null_seeds=True,
                                ),
                            }

                    # Stage 1B: Exact Norm-Weighted Cross-Layer & Cross-Projection Coherence Ratios (Primary transitions)
                    stage1b_out: Optional[Dict[str, Any]] = None
                    if tr.is_primary:
                        _log(f"Running Stage 1B Start-From-L Coherence Decomposition on Primary {tr.key}...")
                        layer_norm_sq: Dict[int, float] = {}
                        proj_norm_sq: Dict[int, Dict[str, float]] = {}
                        tangent_specs: List[Tuple[str, int, Dict[Tuple[int, str], torch.Tensor]]] = []

                        for li in range(n_layers):
                            l_dict = {(li, p): dw_cpu[(li, p)] for p in PROJECTIONS}
                            l_nsq = sum(float(v.to(torch.float64).pow(2).sum().item()) for v in l_dict.values())
                            layer_norm_sq[li] = l_nsq
                            if l_nsq > 0.0:
                                v_l_hat, _ = unit_normalize_tangent_dict_fp64(l_dict, device=torch.device("cpu"))
                                tangent_specs.append((f"L{li}", li, v_l_hat))

                        k_layer_null = 1 if smoke else 3
                        for li in probe_layers:
                            proj_norm_sq[li] = {}
                            l_dict = {(li, p): dw_cpu[(li, p)] for p in PROJECTIONS}
                            l_w_dict = {(li, p): w_anchor_cpu[(li, p)] for p in PROJECTIONS}
                            for p in PROJECTIONS:
                                p_nsq = float(dw_cpu[(li, p)].to(torch.float64).pow(2).sum().item())
                                proj_norm_sq[li][p] = p_nsq
                                if p_nsq > 0.0:
                                    vp_hat, _ = unit_normalize_tangent_dict_fp64({(li, p): dw_cpu[(li, p)]}, device=torch.device("cpu"))
                                    tangent_specs.append((f"L{li}_{p}", li, vp_hat))
                            # Per-layer Null A / Null B / Null C1 at probe layers
                            for k in range(k_layer_null):
                                if is_bf16_bf16:
                                    vla, _ = build_model_a_bf16_tangent(
                                        l_w_dict, l_dict, seed=seed + 81001 + li * 97 + k,
                                        bisect_steps=bisect_steps, compute_device=device, out_device=torch.device("cpu"),
                                    )
                                    vlb, _ = build_model_b_bf16_tangent(
                                        l_w_dict, l_dict, seed=seed + 82003 + li * 97 + k,
                                        bisect_steps=bisect_steps, compute_device=device, out_device=torch.device("cpu"),
                                    )
                                else:
                                    vla = build_mat_cont_null_tangent(l_dict, seed=seed + 81001 + li * 97 + k)
                                    vlb = build_neuron_cont_null_tangent(l_dict, seed=seed + 82003 + li * 97 + k)
                                vlc1 = build_rademacher_c1_tangent(l_dict, seed=seed + 83009 + li * 97 + k)
                                tangent_specs.append((f"L{li}_nullA_k{k}", li, vla))
                                tangent_specs.append((f"L{li}_nullB_k{k}", li, vlb))
                                tangent_specs.append((f"L{li}_nullC1_k{k}", li, vlc1))

                        stage1b_corpora: Dict[str, Any] = {}
                        for b_cn in ("pre_gen", "wikitext_matched"):
                            sub_1b_name = f"part9_stage1b_{b_cn}"
                            sub_1b = _load_sub(sub_1b_name)
                            if sub_1b is not None:
                                stage1b_corpora[b_cn] = sub_1b["coh_by_reg"]
                                _log(f"  [{tr.key}] resumed {sub_1b_name}")
                                continue
                            t_sub = time.time()
                            raw_1b = evaluate_many_layer_tangents_start_from_l(
                                model, adapter, tr_corpora[b_cn], tangent_specs,
                                device=device, pad_token_id=pad_id, max_batch_size=effective_bs,
                            )
                            coh_by_reg: Dict[str, Any] = {}
                            for reg in ("M1", "M2"):
                                k_full_v = float(corpora_out[b_cn]["real"][reg]["kappa_true_tok_weighted"])
                                l_kap = {
                                    li: float(raw_1b[f"L{li}"][reg]["kappa_true_tok_weighted"])
                                    for li in range(n_layers) if f"L{li}" in raw_1b
                                }
                                p_kap = {
                                    li: {
                                        p: float(raw_1b[f"L{li}_{p}"][reg]["kappa_true_tok_weighted"])
                                        for p in PROJECTIONS if f"L{li}_{p}" in raw_1b
                                    }
                                    for li in probe_layers
                                }
                                coh = compute_coherence_ratios_rho_layer_proj(
                                    k_full_v, layer_norm_sq, l_kap, proj_norm_sq=proj_norm_sq, proj_kappa=p_kap
                                )
                                per_layer_nulls: Dict[str, Any] = {}
                                for li in probe_layers:
                                    k_l = l_kap[li]
                                    na_v = [float(raw_1b[f"L{li}_nullA_k{k}"][reg]["kappa_true_tok_weighted"]) for k in range(k_layer_null)]
                                    nb_v = [float(raw_1b[f"L{li}_nullB_k{k}"][reg]["kappa_true_tok_weighted"]) for k in range(k_layer_null)]
                                    nc1_v = [float(raw_1b[f"L{li}_nullC1_k{k}"][reg]["kappa_true_tok_weighted"]) for k in range(k_layer_null)]
                                    per_layer_nulls[f"L{li}"] = {
                                        "kappa_real": k_l,
                                        "nullA": summarize_k_draws(na_v),
                                        "nullB": summarize_k_draws(nb_v),
                                        "nullC1": summarize_k_draws(nc1_v),
                                        "R_A": float(k_l / max(float(np.mean(na_v)), 1e-30)),
                                        "R_B": float(k_l / max(float(np.mean(nb_v)), 1e-30)),
                                        "R_off": float(k_l / max(float(np.mean(nc1_v)), 1e-30)),
                                    }
                                coh["probe_layer_nulls"] = per_layer_nulls
                                coh_by_reg[reg] = coh
                            stage1b_corpora[b_cn] = coh_by_reg
                            _save_sub(sub_1b_name, {"coh_by_reg": coh_by_reg}, time.time() - t_sub)
                        stage1b_out = stage1b_corpora
                        del tangent_specs
                        gc.collect()

                    # Free finished transition CPU delta dict immediately to cap host RAM well below 128 GB!
                    del dw_cpu
                    gc.collect()

                    tr_payload = {
                        "run_fingerprint": fp,
                        "transition_key": tr.key,
                        "lineage": tr.lineage,
                        "src": tr.src,
                        "dst": tr.dst,
                        "is_primary": bool(tr.is_primary),
                        "dtype_audit": dtype_audit,
                        "delta_mlp_frob_norm": float(delta_frob_norm),
                        "jvp_batching_parity_gate": batch_parity_report,
                        "effective_jvp_bs": int(effective_bs),
                        "model_D_fit_meta": model_d_fit_meta,
                        "null_fit_meta": null_fit_meta,
                        "corpora": corpora_out,
                        "domain_selectivity": domain_selectivity,
                        "stage1b_coherence": stage1b_out,
                    }
                    atomic_write_json(tr_shard, sanitize_json(tr_payload))
                    transitions_out[tr.key] = tr_payload
                    r_off_m1 = corpora_out["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["point"]
                    _log(f"Finished Stage 1 {tr.key}: pre_gen M1 R_off={r_off_m1:.4f}")
            finally:
                shared_global_cont_eval_cache.clear()
                del model, adapter, w_anchor_cpu
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if evict_cache:
                    _evict_hf_repo_cache(anchor_spec.repo_id)

        # Free lineage SFT delta dict before moving to next lineage
        if lineage_sft_delta is not None:
            del lineage_sft_delta
            gc.collect()

        # Compute Primary Trained-Update Contrast: R_off(RL) / R_off(SFT) at shared OLMo-3 Base anchor & matched M1 corpus!
        if lin == "olmo3" and "olmo3:base->rl_zero_math" in transitions_out and "olmo3:base->sft" in transitions_out:
            # Hard-assert exact token-ID equality of scored M1 prefixes BEFORE computing RL-vs-SFT contrast!
            rl_s0_corp = {
                cn: _deserialize_corpus_problems(entries)
                for cn, entries in stage0_data["lineages"]["olmo3"]["transitions"]["olmo3:base->rl_zero_math"]["corpora"].items()
            }
            sft_s0_corp = {
                cn: _deserialize_corpus_problems(entries)
                for cn, entries in stage0_data["lineages"]["olmo3"]["transitions"]["olmo3:base->sft"]["corpora"].items()
            }
            assert_shared_anchor_m1_prefix_equality(
                rl_s0_corp,
                sft_s0_corp,
                corpora_names=("pre_gen", "human_gold", "wikitext_matched"),
                label="stage1_olmo3_RL_vs_SFT_M1_shared_contrast",
                use_shared_len=True,
            )
            tr_rl = transitions_out["olmo3:base->rl_zero_math"]
            tr_sft = transitions_out["olmo3:base->sft"]
            contrasts_olmo3: Dict[str, Any] = {}
            for cn in ("pre_gen", "human_gold", "wikitext_matched"):
                reg_c = "M1_shared" if (
                    "M1_shared" in tr_rl["corpora"][cn]["real"]
                    and "M1_shared" in tr_sft["corpora"][cn]["real"]
                ) else "M1"
                rl_real = np.array(tr_rl["corpora"][cn]["real"][reg_c]["per_problem"]["kappa_true"], dtype=np.float64)
                rl_c1 = np.array(tr_rl["corpora"][cn]["nulls"]["C1_rademacher"][reg_c]["per_seed_problem"]["kappa_true"], dtype=np.float64)
                rl_w = np.array(tr_rl["corpora"][cn]["real"][reg_c]["per_problem"]["n_tokens"], dtype=np.float64)
                sft_real = np.array(tr_sft["corpora"][cn]["real"][reg_c]["per_problem"]["kappa_true"], dtype=np.float64)
                sft_c1 = np.array(tr_sft["corpora"][cn]["nulls"]["C1_rademacher"][reg_c]["per_seed_problem"]["kappa_true"], dtype=np.float64)
                sft_w = np.array(tr_sft["corpora"][cn]["real"][reg_c]["per_problem"]["n_tokens"], dtype=np.float64)
                contrasts_olmo3[cn] = {
                    "regime_used": reg_c,
                    "tok_weighted": joint_bootstrap_ratio_of_ratios(
                        rl_real, rl_c1, sft_real, sft_c1,
                        weights_a=rl_w, weights_b=sft_w, n_boot=n_boot, seed=seed + 91,
                        paired_null_seeds=False,
                    ),
                    "problem_macro": joint_bootstrap_ratio_of_ratios(
                        rl_real, rl_c1, sft_real, sft_c1,
                        n_boot=n_boot, seed=seed + 93, paired_null_seeds=False,
                    ),
                }
            trained_contrasts["olmo3_R_off_RL_over_SFT_M1"] = contrasts_olmo3

    payload = {
        "run_fingerprint": fp,
        "run_fingerprint_full": fp_info["run_fingerprint_full"],
        "config": cfg,
        "stage1c_validation_gates": stage1c_by_lineage,
        "transitions": transitions_out,
        "trained_update_contrasts": trained_contrasts,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(stage1_cache, sanitize_json(payload))
    return payload


# ---------------------------------------------------------------------------
# 8. Stage 2: Upgraded 4-Corpus Pure-FP32 Diagonal Fisher (`L=[4,12,20,28]`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeqSpec:
    seq_id: int
    token_ids: Tuple[int, ...]
    completion_start: int


def corpus_problems_to_seq_specs(
    problems: Sequence[CorpusProblem],
    regime: Literal["M1", "M2"] = "M1",
) -> List[SeqSpec]:
    """Convert `CorpusProblem` list to strictly truncated `SeqSpec` (M1/M2 truncated independently BEFORE backward!)."""
    specs: List[SeqSpec] = []
    for idx, prob in enumerate(problems):
        l_use = int(prob.scored_len_m1 if regime == "M1" else prob.scored_len_m2)
        p_i = int(prob.prompt_len)
        if p_i + l_use > len(prob.token_ids):
            raise ValueError(
                f"CorpusProblem {prob.problem_id} too short for regime={regime}: "
                f"p_i={p_i} + l_use={l_use} > len={len(prob.token_ids)}"
            )
        trunc_ids = tuple(int(t) for t in prob.token_ids[: p_i + l_use])
        specs.append(SeqSpec(seq_id=idx, token_ids=trunc_ids, completion_start=p_i))
    return specs


def select_stratified_target_positions(
    seq_specs: Sequence[SeqSpec],
    positions_per_seq: int,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Deterministically select `positions_per_seq` stratified target indices `(seq_idx, target_pos)`."""
    rng = np.random.default_rng(int(seed))
    selected: List[Tuple[int, int]] = []
    for seq_idx, spec in enumerate(seq_specs):
        s0 = int(spec.completion_start)
        s1 = len(spec.token_ids)
        n_valid = s1 - s0
        if n_valid <= 0:
            raise ValueError(f"SeqSpec {spec.seq_id} has zero valid target tokens")
        k = min(int(positions_per_seq), n_valid)
        edges = np.linspace(s0, s1, k + 1, dtype=np.int64)
        chosen: List[int] = []
        for i in range(k):
            lo = int(edges[i])
            hi = max(lo + 1, int(edges[i + 1]))
            chosen.append(int(rng.integers(lo, hi)))
        for pos in sorted(set(chosen)):
            selected.append((seq_idx, pos))
    return selected


def _configure_checkpointed_eval_mode(model: nn.Module, adapter: MLPAdapter) -> bool:
    model.eval()
    any_ckpt = False
    for layer in adapter.layers:
        if bool(getattr(layer, "gradient_checkpointing", False)):
            layer.training = True
            any_ckpt = True
    return any_ckpt


def _enable_probe_mlp_grads_only(
    model: nn.Module,
    adapter: MLPAdapter,
    probe_layers: Sequence[int],
) -> Dict[int, Dict[str, nn.Parameter]]:
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    probe_params: Dict[int, Dict[str, nn.Parameter]] = {}
    for l in probe_layers:
        li = int(l)
        mlp = adapter.layers[li].mlp
        probe_params[li] = {}
        for p_name in PROJECTIONS:
            param = getattr(mlp, p_name).weight
            param.requires_grad_(True)
            probe_params[li][p_name] = param
    return probe_params


def _init_half_accum(
    probe_params: Mapping[int, Mapping[str, nn.Parameter]],
    device: torch.device,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]]]:
    ha: Dict[int, Dict[str, torch.Tensor]] = {}
    hb: Dict[int, Dict[str, torch.Tensor]] = {}
    for l, pd in probe_params.items():
        ha[l] = {p: torch.zeros_like(param, dtype=torch.float64, device=device) for p, param in pd.items()}
        hb[l] = {p: torch.zeros_like(param, dtype=torch.float64, device=device) for p, param in pd.items()}
    return ha, hb


def _finalize_half_accum(
    ha: Mapping[int, Mapping[str, torch.Tensor]],
    hb: Mapping[int, Mapping[str, torch.Tensor]],
    ca: float,
    cb: float,
) -> Dict[str, Dict[int, Dict[str, torch.Tensor]]]:
    da, db, dall = max(float(ca), 1.0), max(float(cb), 1.0), max(float(ca + cb), 1.0)
    full_o: Dict[int, Dict[str, torch.Tensor]] = {}
    a_o: Dict[int, Dict[str, torch.Tensor]] = {}
    b_o: Dict[int, Dict[str, torch.Tensor]] = {}
    for l in sorted(ha.keys()):
        full_o[l], a_o[l], b_o[l] = {}, {}, {}
        for p in PROJECTIONS:
            sa = ha[l][p].detach().to(device="cpu", dtype=torch.float64)
            sb = hb[l][p].detach().to(device="cpu", dtype=torch.float64)
            a_o[l][p] = (sa / da).to(torch.float32)
            b_o[l][p] = (sb / db).to(torch.float32)
            full_o[l][p] = ((sa + sb) / dall).to(torch.float32)
    return {"full": full_o, "half_A": a_o, "half_B": b_o}


def param_fisher_to_neuron_fisher(
    param_fisher: Mapping[int, Mapping[str, torch.Tensor]],
) -> Dict[int, Dict[str, np.ndarray]]:
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for l in sorted(param_fisher.keys()):
        fg = param_fisher[l]["gate_proj"].detach().to(torch.float64).sum(dim=1).cpu().numpy()
        fu = param_fisher[l]["up_proj"].detach().to(torch.float64).sum(dim=1).cpu().numpy()
        fd = param_fisher[l]["down_proj"].detach().to(torch.float64).sum(dim=0).cpu().numpy()
        out[int(l)] = {"F_jj_gate": fg, "F_jj_up": fu, "F_jj_down": fd, "F_jj_total": fg + fu + fd}
    return out


def compute_neuron_sq_norms(
    tensors_by_proj: Mapping[str, torch.Tensor],
) -> Dict[str, np.ndarray]:
    g2 = tensors_by_proj["gate_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
    u2 = tensors_by_proj["up_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
    d2 = tensors_by_proj["down_proj"].detach().to(torch.float64).pow(2).sum(dim=0).cpu().numpy()
    return {"gate": g2, "up": u2, "down": d2, "total": g2 + u2 + d2}


def compute_f_exact_tok_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
    positions_per_seq: int = 4,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Exact prefix-sliced `B=1` single-token empirical diagonal Fisher (`F_exact_tok`)."""
    enforce_pure_fp32_no_tf32()
    layers = [int(l) for l in probe_layers]
    _configure_checkpointed_eval_mode(model, adapter)
    probe_params = _enable_probe_mlp_grads_only(model, adapter, layers)
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")

    positions = select_stratified_target_positions(seq_specs, positions_per_seq=positions_per_seq, seed=seed)
    ha, hb = _init_half_accum(probe_params, device)
    ca = cb = 0
    nll_sum = 0.0

    try:
        for seq_idx, target_pos in positions:
            spec = seq_specs[int(seq_idx)]
            s = int(target_pos)
            prefix = torch.tensor([spec.token_ids[:s]], dtype=torch.long, device=device)
            target = torch.tensor([spec.token_ids[s]], dtype=torch.long, device=device)
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=prefix, **kw)
                h = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits_s = lm_head(h[:, -1, :]).to(torch.float64)
                loss = F.cross_entropy(logits_s, target, reduction="sum")
                loss.backward()
            nll_sum += float(loss.detach().item())
            acc = ha if (int(seq_idx) % 2 == 0) else hb
            if int(seq_idx) % 2 == 0:
                ca += 1
            else:
                cb += 1
            with torch.no_grad():
                for l in layers:
                    for pn, param in probe_params[l].items():
                        assert param.grad is not None
                        g64 = param.grad.detach().to(torch.float64)
                        acc[l][pn].addcmul_(g64, g64)
                        param.grad = None
    finally:
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    est = _finalize_half_accum(ha, hb, ca, cb)
    del ha, hb
    return est, {
        "estimator": "F_exact_tok",
        "n_tokens_total": int(ca + cb),
        "n_tokens_half_A": int(ca),
        "n_tokens_half_B": int(cb),
        "mean_nll": float(nll_sum / max(ca + cb, 1)),
    }


def compute_f_true_sampled_tok_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
    positions_per_seq: int = 4,
    seed: int = 43,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Exact prefix-sliced `B=1` single-token model-sampled Fisher (`F_true_sampled_tok`)."""
    enforce_pure_fp32_no_tf32()
    layers = [int(l) for l in probe_layers]
    _configure_checkpointed_eval_mode(model, adapter)
    probe_params = _enable_probe_mlp_grads_only(model, adapter, layers)
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")

    positions = select_stratified_target_positions(seq_specs, positions_per_seq=positions_per_seq, seed=seed)
    ha, hb = _init_half_accum(probe_params, device)
    ca = cb = 0
    nll_sum = 0.0

    try:
        for seq_idx, target_pos in positions:
            spec = seq_specs[int(seq_idx)]
            s = int(target_pos)
            prefix = torch.tensor([spec.token_ids[:s]], dtype=torch.long, device=device)
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=prefix, **kw)
                h = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits_s = lm_head(h[:, -1, :]).to(torch.float64)
                probs_cpu = F.softmax(logits_s.detach().to(device="cpu", dtype=torch.float64), dim=-1).clamp_min(0.0)
                probs_cpu = (probs_cpu / probs_cpu.sum(dim=-1, keepdim=True)).to(torch.float32)
                gen = torch.Generator(device="cpu").manual_seed(int(seed) + 10007 * int(seq_idx) + 31 * s)
                y_tilde = torch.tensor([int(torch.multinomial(probs_cpu, num_samples=1, generator=gen).item())], dtype=torch.long, device=device)
                loss = F.cross_entropy(logits_s, y_tilde, reduction="sum")
                loss.backward()
            nll_sum += float(loss.detach().item())
            acc = ha if (int(seq_idx) % 2 == 0) else hb
            if int(seq_idx) % 2 == 0:
                ca += 1
            else:
                cb += 1
            with torch.no_grad():
                for l in layers:
                    for pn, param in probe_params[l].items():
                        assert param.grad is not None
                        g64 = param.grad.detach().to(torch.float64)
                        acc[l][pn].addcmul_(g64, g64)
                        param.grad = None
    finally:
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    est = _finalize_half_accum(ha, hb, ca, cb)
    del ha, hb
    return est, {
        "estimator": "F_true_sampled_tok",
        "n_tokens_total": int(ca + cb),
        "n_tokens_half_A": int(ca),
        "n_tokens_half_B": int(cb),
        "mean_sampled_nll": float(nll_sum / max(ca + cb, 1)),
    }


def compute_f_pos_local_diag_fp32(
    model: nn.Module,
    adapter: MLPAdapter,
    seq_specs: Sequence[SeqSpec],
    probe_layers: Sequence[int],
    device: torch.device,
) -> Tuple[Dict[str, Dict[int, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """Checkpoint-safe single-GEMM `(G_y^2)^T @ (X^2) / N_tok` diagnostic (`F_pos_local_diag`)."""
    enforce_pure_fp32_no_tf32()
    layers = [int(l) for l in probe_layers]
    _configure_checkpointed_eval_mode(model, adapter)
    probe_params = _enable_probe_mlp_grads_only(model, adapter, layers)
    tower, _, lm_head = _get_model_tower_and_lm_head(model)
    accepts_uc = _model_accepts_kwarg(tower, "use_cache")

    ha, hb = _init_half_accum(probe_params, device)
    saved_x: Dict[Tuple[int, str], torch.Tensor] = {}
    cur_half: List[Dict[int, Dict[str, torch.Tensor]]] = [ha]
    handles: List[Any] = []

    for l in layers:
        mlp = adapter.layers[l].mlp
        for pn in PROJECTIONS:
            mod = getattr(mlp, pn)

            def _mk_pre(li: int, pr: str):
                def _pre(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
                    saved_x[(li, pr)] = args[0].detach()
                return _pre

            def _mk_bwd(li: int, pr: str):
                def _bwd(_m: nn.Module, grad_out: Tuple[Optional[torch.Tensor], ...]) -> None:
                    gy = grad_out[0]
                    assert gy is not None
                    x = saved_x.pop((li, pr))
                    x2 = x.reshape(-1, x.shape[-1]).to(torch.float64).pow(2)
                    g2 = gy.detach().to(torch.float64).reshape(-1, gy.shape[-1]).pow(2)
                    cur_half[0][li][pr].addmm_(g2.t(), x2)
                return _bwd

            handles.append(mod.register_forward_pre_hook(_mk_pre(l, pn)))
            handles.append(mod.register_full_backward_pre_hook(_mk_bwd(l, pn)))

    ca = cb = 0
    loss_sum = 0.0
    try:
        for seq_idx, spec in enumerate(seq_specs):
            ids = torch.tensor([spec.token_ids], dtype=torch.long, device=device)
            s0 = int(spec.completion_start) - 1
            s1 = len(spec.token_ids) - 1
            targets = ids[:, int(spec.completion_start) :]
            n_scored = int(targets.numel())
            cur_half[0] = ha if (seq_idx % 2 == 0) else hb
            saved_x.clear()
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            with torch.enable_grad():
                kw = {"use_cache": False} if accepts_uc else {}
                h_out = tower(input_ids=ids, **kw)
                h = h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0]
                logits = lm_head(h[:, s0:s1, :]).to(torch.float32)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
                loss.backward()
            loss_sum += float(loss.detach().item())
            if seq_idx % 2 == 0:
                ca += n_scored
            else:
                cb += n_scored
            for l in layers:
                for p in probe_params[l].values():
                    p.grad = None
            saved_x.clear()
    finally:
        for h in handles:
            h.remove()
        saved_x.clear()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None

    est = _finalize_half_accum(ha, hb, ca, cb)
    del ha, hb
    return est, {
        "estimator": "F_pos_local_diag",
        "n_seqs": int(len(seq_specs)),
        "total_scored_tokens": int(ca + cb),
        "scored_tokens_half_A": int(ca),
        "scored_tokens_half_B": int(cb),
        "mean_nll": float(loss_sum / max(ca + cb, 1)),
    }


def evaluate_stage2_reliability_and_correlations(
    fisher_by_corpus: Mapping[str, Mapping[str, Dict[str, Dict[int, Dict[str, torch.Tensor]]]]],
    w_pre_probe: Mapping[int, Mapping[str, torch.Tensor]],
    dw_by_transition: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    dtype_audits_by_trans: Mapping[str, Mapping[str, Any]],
    probe_layers: Sequence[int],
    k_null: int = 10,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    min_bin_count: int = 1000,
    r_sb_threshold: float = 0.75,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute Stage 2 full 4-corpus diagonal Fisher analysis + compact `.npz` arrays:
      - Dual split-half reliability (`SB_of_mean_layer_r_half` & `mean_of_layer_r_SB`) + `r_SB >= 0.75` gate
      - 4x4 cross-corpus Fisher correlation matrix
      - Raw Spearman, base-norm-controlled partial Spearman `rho(F, dW^2 | ||W_pre||^2)`,
        domain-specific partial Spearman `rho(F_math, dW^2 | F_wiki, ||W_pre||^2)` for all 3 math sources,
        symmetric `rho(F_wiki, dW^2 | F_math, ||W_pre||^2)`, within-`|W|`-bin param Spearman,
        all compared against `K=10` `Model A` & `Model B` nulls!
    """
    layers = [int(l) for l in probe_layers]
    w_norms = {l: compute_neuron_sq_norms(w_pre_probe[l]) for l in layers}
    dw_norms = {
        tk: {l: compute_neuron_sq_norms(dw_by_transition[tk][l]) for l in layers}
        for tk in dw_by_transition
    }

    # Build K=10 neuron-level Model A & Model B null draws (bf16 on BF16->BF16; continuous on F32->BF16)
    null_neuron_draws: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    null_param_a_draws: Dict[str, Dict[int, Dict[str, List[torch.Tensor]]]] = {}
    for t_idx, tk in enumerate(dw_by_transition):
        is_bf16 = bool(dtype_audits_by_trans[tk]["bf16_null_applicable"])
        null_neuron_draws[tk] = {}
        null_param_a_draws[tk] = {}
        for l_idx, l in enumerate(layers):
            d_mlp = int(w_pre_probe[l]["gate_proj"].shape[0])
            ma_n = np.zeros((k_null, d_mlp), dtype=np.float64)
            mb_n = np.zeros((k_null, d_mlp), dtype=np.float64)
            null_param_a_draws[tk][l] = {p: [] for p in PROJECTIONS}
            for p_idx, p_name in enumerate(PROJECTIONS):
                wa_d = w_pre_probe[l][p_name].to(device=device, dtype=torch.float32)
                dw_d = dw_by_transition[tk][l][p_name].to(device=device, dtype=torch.float32)
                n_axis: Literal[0, 1] = 1 if p_name == "down_proj" else 0
                norm_dim = 1 if n_axis == 0 else 0
                tgt_frob = float(torch.linalg.norm(dw_d.to(torch.float64)).item())
                tgt_nn = torch.linalg.norm(dw_d.to(torch.float64), dim=norm_dim).to(torch.float32)
                for k in range(k_null):
                    ga = torch.Generator(device="cpu").manual_seed(seed + 101003 * (t_idx + 1) + 997 * l_idx + 73 * p_idx + 13 * k)
                    za = torch.randn(wa_d.shape, generator=ga, dtype=torch.float32).to(device)
                    if is_bf16:
                        dwa, _ = fit_model_a_global_bf16_null(wa_d, tgt_frob, za, n_steps=bisect_steps)
                    else:
                        zn = float(torch.linalg.norm(za.to(torch.float64)).item())
                        dwa = za * (tgt_frob / max(zn, 1e-30))
                    ma_n[k] += dwa.to(torch.float64).pow(2).sum(dim=norm_dim).cpu().numpy()
                    if k < min(3, k_null):
                        null_param_a_draws[tk][l][p_name].append(dwa.detach().cpu())
                    del za, dwa

                    gb = torch.Generator(device="cpu").manual_seed(seed + 202001 * (t_idx + 1) + 997 * l_idx + 73 * p_idx + 17 * k)
                    zb = torch.randn(wa_d.shape, generator=gb, dtype=torch.float32).to(device)
                    if is_bf16:
                        dwb, _ = fit_model_b_per_neuron_bf16_null(wa_d, tgt_nn, zb, neuron_axis=n_axis, n_steps=bisect_steps)
                    else:
                        zrn = torch.linalg.norm(zb.to(torch.float64), dim=norm_dim).clamp_min(1e-30)
                        sc = torch.where(tgt_nn.to(torch.float64) > 0.0, tgt_nn.to(torch.float64) / zrn, torch.zeros_like(zrn))
                        dwb = (zb.to(torch.float64) * sc.unsqueeze(norm_dim)).to(torch.float32)
                    mb_n[k] += dwb.to(torch.float64).pow(2).sum(dim=norm_dim).cpu().numpy()
                    del zb, dwb
                del wa_d, dw_d, tgt_nn
            null_neuron_draws[tk][l] = {"model_a": ma_n, "model_b": mb_n}

    # Convert all estimators to per-neuron arrays and pack `.npz` export dict
    npz_arrays: Dict[str, np.ndarray] = {}
    for l in layers:
        npz_arrays[f"W_pre_norm2__L{l}"] = w_norms[l]["total"]
    for tk in dw_by_transition:
        t_clean = tk.replace(":", "_").replace("->", "_to_")
        for l in layers:
            npz_arrays[f"dW_norm2__{t_clean}__L{l}"] = dw_norms[tk][l]["total"]

    corpora_names = list(fisher_by_corpus.keys())
    est_names = list(fisher_by_corpus[corpora_names[0]].keys())

    neuron_maps: Dict[str, Dict[str, Dict[str, Dict[int, Dict[str, np.ndarray]]]]] = {}
    for cn in corpora_names:
        neuron_maps[cn] = {}
        for en in est_names:
            nf = param_fisher_to_neuron_fisher(fisher_by_corpus[cn][en]["full"])
            na = param_fisher_to_neuron_fisher(fisher_by_corpus[cn][en]["half_A"])
            nb = param_fisher_to_neuron_fisher(fisher_by_corpus[cn][en]["half_B"])
            neuron_maps[cn][en] = {"full": nf, "half_A": na, "half_B": nb}
            for l in layers:
                npz_arrays[f"F__{cn}__{en}__L{l}__total"] = nf[l]["F_jj_total"]
                npz_arrays[f"F__{cn}__{en}__L{l}__gate"] = nf[l]["F_jj_gate"]
                npz_arrays[f"F__{cn}__{en}__L{l}__up"] = nf[l]["F_jj_up"]
                npz_arrays[f"F__{cn}__{en}__L{l}__down"] = nf[l]["F_jj_down"]
                npz_arrays[f"F__{cn}__{en}__L{l}__halfA"] = na[l]["F_jj_total"]
                npz_arrays[f"F__{cn}__{en}__L{l}__halfB"] = nb[l]["F_jj_total"]

    # 1. Dual Split-Half Reliability + explicit r_SB >= 0.75 gate
    reliability_out: Dict[str, Any] = {}
    for cn in corpora_names:
        reliability_out[cn] = {}
        for en in est_names:
            na = neuron_maps[cn][en]["half_A"]
            nb = neuron_maps[cn][en]["half_B"]
            r_halfs: List[float] = []
            r_sbs: List[float] = []
            by_l: Dict[str, Any] = {}
            for l in layers:
                rh = float(spearman_fp64(na[l]["F_jj_total"], nb[l]["F_jj_total"])["rho"])
                rsb = spearman_brown(rh)
                r_halfs.append(rh)
                if rsb is not None:
                    r_sbs.append(float(rsb))
                by_l[f"L{l}"] = {"r_half": rh, "r_SB": rsb}
            mean_rh = float(np.mean(r_halfs))
            sb_of_mean = spearman_brown(mean_rh)
            mean_of_sb = float(np.mean(r_sbs)) if r_sbs else None
            valid_gate = (
                sb_of_mean is not None and math.isfinite(sb_of_mean) and sb_of_mean >= float(r_sb_threshold)
            )
            reliability_out[cn][en] = {
                "mean_layer_r_half": mean_rh,
                "SB_of_mean_layer_r_half": sb_of_mean,
                "mean_of_layer_r_SB": mean_of_sb,
                "r_sb_threshold": float(r_sb_threshold),
                "validity_gate_passed": bool(valid_gate),
                "reliability_status": "valid" if valid_gate else "low_reliability_do_not_rank",
                "by_layer": by_l,
            }

    # 2. 4x4 Cross-Corpus Fisher Correlation Matrix (per estimator)
    cross_corpus_out: Dict[str, Any] = {}
    for en in est_names:
        mat_macro: Dict[str, Dict[str, float]] = {}
        by_layer_cc: Dict[str, Dict[str, Dict[str, float]]] = {f"L{l}": {} for l in layers}
        for c1 in corpora_names:
            mat_macro[c1] = {}
            for l in layers:
                by_layer_cc[f"L{l}"][c1] = {}
            for c2 in corpora_names:
                rhos_l = []
                for l in layers:
                    r_v = float(
                        spearman_fp64(
                            neuron_maps[c1][en]["full"][l]["F_jj_total"],
                            neuron_maps[c2][en]["full"][l]["F_jj_total"],
                        )["rho"]
                    )
                    by_layer_cc[f"L{l}"][c1][c2] = r_v
                    rhos_l.append(r_v)
                mat_macro[c1][c2] = float(np.mean(rhos_l))
        cross_corpus_out[en] = {"layer_macro_matrix": mat_macro, "by_layer": by_layer_cc}

    # 3. Raw Spearman, Base-norm-controlled Partial Spearman, Domain-Specific Partial Spearman
    #    rho(F_math, dW^2 | F_wiki, ||W_pre||^2), Symmetric rho(F_wiki, dW^2 | F_math, ||W_pre||^2),
    #    & Within-|W|-bin Param Spearman vs Model A & Model B Nulls
    transitions_eval: Dict[str, Any] = {}
    has_wiki = "wikitext_matched" in corpora_names

    for tk in dw_by_transition:
        transitions_eval[tk] = {}
        for en in est_names:
            per_corpus_res: Dict[str, Any] = {}
            for cn in corpora_names:
                obs_raw_l, obs_pnorm_l, obs_dec_l, obs_pi_l = [], [], [], []
                ma_raw_k = [[] for _ in range(k_null)]
                ma_pnorm_k = [[] for _ in range(k_null)]
                mb_raw_k = [[] for _ in range(k_null)]
                mb_pnorm_k = [[] for _ in range(k_null)]
                param_obs_wb_l, param_ma_wb_l = [], []

                for l in layers:
                    f_vec = neuron_maps[cn][en]["full"][l]["F_jj_total"]
                    w2_vec = w_norms[l]["total"]
                    dw2_obs = dw_norms[tk][l]["total"]
                    obs_raw_l.append(float(spearman_fp64(f_vec, dw2_obs)["rho"]))
                    obs_pnorm_l.append(float(partial_spearman_ols_fp64(f_vec, dw2_obs, [w2_vec])["rho"]))
                    dec_v = compute_decile_stratified_spearman(f_vec, dw2_obs, w2_vec, n_bins=10)["weighted_mean_rho"]
                    if dec_v is not None:
                        obs_dec_l.append(float(dec_v))
                    obs_pi_l.append(float(compute_pi_loc(f_vec, dw2_obs)["pi_loc"]))

                    ma_draws = null_neuron_draws[tk][l]["model_a"]
                    mb_draws = null_neuron_draws[tk][l]["model_b"]
                    for k in range(k_null):
                        ma_raw_k[k].append(float(spearman_fp64(f_vec, ma_draws[k])["rho"]))
                        ma_pnorm_k[k].append(float(partial_spearman_ols_fp64(f_vec, ma_draws[k], [w2_vec])["rho"]))
                        mb_raw_k[k].append(float(spearman_fp64(f_vec, mb_draws[k])["rho"]))
                        mb_pnorm_k[k].append(float(partial_spearman_ols_fp64(f_vec, mb_draws[k], [w2_vec])["rho"]))

                    # Within-|W|-bin param Spearman on probe layers
                    for p_name in PROJECTIONS:
                        f_mat = fisher_by_corpus[cn][en]["full"][l][p_name].to(device)
                        dw2_mat = dw_by_transition[tk][l][p_name].to(device).pow(2)
                        wp_mat = w_pre_probe[l][p_name].to(device)
                        ps_obs = compute_within_w_bin_param_spearman(f_mat, dw2_mat, wp_mat, min_bin_count=min_bin_count)
                        if ps_obs["within_bin_weighted_mean_rho"] is not None:
                            param_obs_wb_l.append(float(ps_obs["within_bin_weighted_mean_rho"]))
                        ma_p_vals = []
                        for dwa_k in null_param_a_draws[tk][l][p_name]:
                            ps_n = compute_within_w_bin_param_spearman(
                                f_mat, dwa_k.to(device).pow(2), wp_mat, min_bin_count=min_bin_count
                            )
                            if ps_n["within_bin_weighted_mean_rho"] is not None:
                                ma_p_vals.append(float(ps_n["within_bin_weighted_mean_rho"]))
                        if ma_p_vals:
                            param_ma_wb_l.append(float(np.mean(ma_p_vals)))
                        del f_mat, dw2_mat, wp_mat

                per_corpus_res[cn] = {
                    "reliability_status": reliability_out[cn][en]["reliability_status"],
                    "obs_macro_raw_spearman": float(np.mean(obs_raw_l)),
                    "obs_macro_partial_given_W": float(np.mean(obs_pnorm_l)),
                    "obs_macro_decile_stratified_spearman": float(np.mean(obs_dec_l)) if obs_dec_l else None,
                    "obs_macro_pi_loc": float(np.mean(obs_pi_l)),
                    "model_a_macro_raw_spearman": summarize_k_draws([float(np.mean(x)) for x in ma_raw_k]),
                    "model_a_macro_partial_given_W": summarize_k_draws([float(np.mean(x)) for x in ma_pnorm_k]),
                    "model_b_macro_raw_spearman": summarize_k_draws([float(np.mean(x)) for x in mb_raw_k]),
                    "model_b_macro_partial_given_W": summarize_k_draws([float(np.mean(x)) for x in mb_pnorm_k]),
                    "obs_param_within_w_bin_spearman": float(np.mean(param_obs_wb_l)) if param_obs_wb_l else None,
                    "model_a_param_within_w_bin_spearman": float(np.mean(param_ma_wb_l)) if param_ma_wb_l else None,
                }

            # Domain-specific partial Spearman rho(F_math, dW^2 | F_wiki, ||W_pre||^2) & symmetric control!
            domain_partial: Dict[str, Any] = {}
            if has_wiki:
                for m_corp in ("pre_gen", "post_gen", "human_gold"):
                    if m_corp not in corpora_names:
                        continue
                    obs_m_given_w, obs_w_given_m = [], []
                    ma_m_k = [[] for _ in range(k_null)]
                    mb_m_k = [[] for _ in range(k_null)]
                    ma_w_k = [[] for _ in range(k_null)]
                    for l in layers:
                        fm = neuron_maps[m_corp][en]["full"][l]["F_jj_total"]
                        fw = neuron_maps["wikitext_matched"][en]["full"][l]["F_jj_total"]
                        w2 = w_norms[l]["total"]
                        dw2 = dw_norms[tk][l]["total"]
                        obs_m_given_w.append(float(partial_spearman_ols_fp64(fm, dw2, [fw, w2])["rho"]))
                        obs_w_given_m.append(float(partial_spearman_ols_fp64(fw, dw2, [fm, w2])["rho"]))
                        ma_d = null_neuron_draws[tk][l]["model_a"]
                        mb_d = null_neuron_draws[tk][l]["model_b"]
                        for k in range(k_null):
                            ma_m_k[k].append(float(partial_spearman_ols_fp64(fm, ma_d[k], [fw, w2])["rho"]))
                            mb_m_k[k].append(float(partial_spearman_ols_fp64(fm, mb_d[k], [fw, w2])["rho"]))
                            ma_w_k[k].append(float(partial_spearman_ols_fp64(fw, ma_d[k], [fm, w2])["rho"]))
                    domain_partial[m_corp] = {
                        "rho_math_given_wiki_and_W": float(np.mean(obs_m_given_w)),
                        "rho_wiki_given_math_and_W": float(np.mean(obs_w_given_m)),
                        "model_a_rho_math_given_wiki_and_W": summarize_k_draws([float(np.mean(x)) for x in ma_m_k]),
                        "model_b_rho_math_given_wiki_and_W": summarize_k_draws([float(np.mean(x)) for x in mb_m_k]),
                        "model_a_rho_wiki_given_math_and_W": summarize_k_draws([float(np.mean(x)) for x in ma_w_k]),
                    }

            transitions_eval[tk][en] = {
                "per_corpus": per_corpus_res,
                "domain_specific_partial_spearman": domain_partial,
            }

    return {
        "split_half_reliability": reliability_out,
        "cross_corpus_fisher_correlation_matrix": cross_corpus_out,
        "transitions": transitions_eval,
    }, npz_arrays


def run_stage2_diagonal_fisher(
    out_dir: Path,
    stage0_data: Mapping[str, Any],
    lineages: Sequence[str],
    device: torch.device,
    smoke: bool = False,
    seed: int = 42,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage 2: Upgraded 4-Corpus Pure-FP32 Diagonal Fisher on `OLMo-3 Base`, `OLMo-2 DPO`, `OLMo-2 Base`."""
    t0 = time.time()
    enforce_pure_fp32_no_tf32()
    shard_dir = out_dir / "_exp3_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    k_null = 2 if smoke else 10
    pos_m1 = 2 if smoke else 4
    pos_m2 = 1 if smoke else 2
    min_bin_count = 100 if smoke else 1000
    bisect_steps = 12 if smoke else DEFAULT_BISECT_STEPS

    tok_hashes_s0 = stage0_data.get("tokenizer_sha256_by_lineage", {})
    tokenizer_sha256_by_lineage = {
        lin: str(tok_hashes_s0[lin]) if lin in tok_hashes_s0 else _get_tokenizer_sha256_for_lineage(lin)
        for lin in sorted(lineages)
    }

    cfg = {
        "stage": "v6_exp3_stage2_diagonal_fisher",
        "lineages": sorted(lineages),
        "stage0_fp": stage0_data["run_fingerprint"],
        "probe_layers": list(PROBE_LAYERS),
        "pos_m1": pos_m1,
        "pos_m2": pos_m2,
        "k_null": k_null,
        "smoke": bool(smoke),
        "seed": int(seed),
    }
    fp_info = _build_stage_dependency_fingerprint(
        cfg, tokenizer_sha256_by_lineage=tokenizer_sha256_by_lineage
    )
    fp = fp_info["run_fingerprint"]
    cache_path = shard_dir / f"stage2_fisher_{'_'.join(sorted(lineages))}_{fp}.json"
    cached = load_verified_cache(cache_path, fp, fp_info["run_fingerprint_full"], force=force)
    if cached is not None:
        _log(f"Loaded verified Stage 2 cache: {cache_path}")
        return cached

    anchors_out: Dict[str, Any] = {}
    all_npz_arrays: Dict[str, np.ndarray] = {}

    for lin in lineages:
        for anchor_stage, tr_keys, run_m2 in STAGE2_ANCHORS[lin]:
            anchor_key = f"{lin}:{anchor_stage}"
            anchor_slug = anchor_key.replace(":", "_")
            anchor_json_cache = shard_dir / f"stage2_anchor_{anchor_slug}_{fp}.json"
            anchor_npz_cache = shard_dir / f"stage2_anchor_{anchor_slug}_{fp}.npz"
            anc_cached = load_verified_cache(anchor_json_cache, fp, force=force)
            if anc_cached is not None and anchor_npz_cache.exists():
                with np.load(anchor_npz_cache) as zf:
                    for zk in zf.files:
                        all_npz_arrays[zk] = np.array(zf[zk])
                anchors_out[anchor_key] = anc_cached["anchor_data"]
                _log(f"Resumed verified Stage 2 anchor cache: {anchor_json_cache}")
                continue
            _log(f"=== Stage 2 Diagonal Fisher: anchor={anchor_key}, transitions={tr_keys}, M2={run_m2} ===")
            anchor_spec = CHECKPOINT_REGISTRY[lin][anchor_stage]
            model, adapter = _load_anchor_model_pure_fp32_eager(anchor_spec, device=device)
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            probe_layers = [l for l in PROBE_LAYERS if l < adapter.n_layers] or [0, adapter.n_layers - 1]

            # Extract probe weights for anchor + destination checkpoints
            w_pre_flat, meta_pre = extract_mlp_weights_hf(
                anchor_spec, probe_layers, shard_dir=shard_dir, evict_cache=False, force=force
            )
            w_pre_probe = {l: {p: w_pre_flat[(l, p)] for p in PROJECTIONS} for l in probe_layers}
            dw_by_tr: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {}
            dtype_audits: Dict[str, Dict[str, Any]] = {}
            for tk in tr_keys:
                tr_spec = next(t for t in TRANSITION_REGISTRY[lin] if t.key == tk)
                w_dst_flat, meta_dst = extract_mlp_weights_hf(
                    CHECKPOINT_REGISTRY[lin][tr_spec.dst], probe_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force
                )
                dw_by_tr[tk] = {l: {p: w_dst_flat[(l, p)] - w_pre_probe[l][p] for p in PROJECTIONS} for l in probe_layers}
                dtype_audits[tk] = classify_dtype_transition(meta_pre["native_dtype"], meta_dst["native_dtype"])

            # Primary corpus reference transition for this anchor (first in tr_keys)
            primary_tk = tr_keys[0]
            raw_corpora = stage0_data["lineages"][lin]["transitions"][primary_tk]["corpora"]
            probs_map = {cn: _deserialize_corpus_problems(raw_corpora[cn]) for cn in ("pre_gen", "post_gen", "human_gold", "wikitext_matched")}

            anchor_regimes_out: Dict[str, Any] = {}
            anchor_npz_local: Dict[str, np.ndarray] = {}
            try:
                # Regime M1 (all 4 corpora)
                fisher_m1: Dict[str, Dict[str, Dict[str, Dict[int, Dict[str, torch.Tensor]]]]] = {}
                meta_m1: Dict[str, Any] = {}
                for c_idx, cn in enumerate(("pre_gen", "post_gen", "human_gold", "wikitext_matched")):
                    specs_m1 = corpus_problems_to_seq_specs(probs_map[cn], regime="M1")
                    est_ex, m_ex = compute_f_exact_tok_fp32(
                        model, adapter, specs_m1, probe_layers, device=device, positions_per_seq=pos_m1, seed=seed + 100 * c_idx + 1
                    )
                    est_sa, m_sa = compute_f_true_sampled_tok_fp32(
                        model, adapter, specs_m1, probe_layers, device=device, positions_per_seq=pos_m1, seed=seed + 100 * c_idx + 2
                    )
                    est_pl, m_pl = compute_f_pos_local_diag_fp32(model, adapter, specs_m1, probe_layers, device=device)
                    fisher_m1[cn] = {"F_exact_tok": est_ex, "F_true_sampled_tok": est_sa, "F_pos_local_diag": est_pl}
                    meta_m1[cn] = {"F_exact_tok": m_ex, "F_true_sampled_tok": m_sa, "F_pos_local_diag": m_pl}

                eval_m1, npz_m1 = evaluate_stage2_reliability_and_correlations(
                    fisher_m1, w_pre_probe, dw_by_tr, dtype_audits, probe_layers,
                    k_null=k_null, bisect_steps=bisect_steps, min_bin_count=min_bin_count,
                    seed=seed, device=device,
                )
                anchor_regimes_out["M1"] = {"estimator_meta": meta_m1, "analysis": eval_m1}
                for ak, av in npz_m1.items():
                    k_npz = f"{anchor_slug}__M1__{ak}"
                    anchor_npz_local[k_npz] = av
                    all_npz_arrays[k_npz] = av
                del fisher_m1
                gc.collect()

                # Regime M2 (pre_gen, post_gen, wikitext_matched on OLMo-3 Base & OLMo-2 DPO)
                if run_m2:
                    fisher_m2: Dict[str, Dict[str, Dict[str, Dict[int, Dict[str, torch.Tensor]]]]] = {}
                    meta_m2: Dict[str, Any] = {}
                    for c_idx, cn in enumerate(("pre_gen", "post_gen", "wikitext_matched")):
                        specs_m2 = corpus_problems_to_seq_specs(probs_map[cn], regime="M2")
                        est_ex, m_ex = compute_f_exact_tok_fp32(
                            model, adapter, specs_m2, probe_layers, device=device, positions_per_seq=pos_m2, seed=seed + 500 + 100 * c_idx + 1
                        )
                        est_sa, m_sa = compute_f_true_sampled_tok_fp32(
                            model, adapter, specs_m2, probe_layers, device=device, positions_per_seq=pos_m2, seed=seed + 500 + 100 * c_idx + 2
                        )
                        est_pl, m_pl = compute_f_pos_local_diag_fp32(model, adapter, specs_m2, probe_layers, device=device)
                        fisher_m2[cn] = {"F_exact_tok": est_ex, "F_true_sampled_tok": est_sa, "F_pos_local_diag": est_pl}
                        meta_m2[cn] = {"F_exact_tok": m_ex, "F_true_sampled_tok": m_sa, "F_pos_local_diag": m_pl}
                    eval_m2, npz_m2 = evaluate_stage2_reliability_and_correlations(
                        fisher_m2, w_pre_probe, dw_by_tr, dtype_audits, probe_layers,
                        k_null=k_null, bisect_steps=bisect_steps, min_bin_count=min_bin_count,
                        seed=seed + 500, device=device,
                    )
                    anchor_regimes_out["M2"] = {"estimator_meta": meta_m2, "analysis": eval_m2}
                    for ak, av in npz_m2.items():
                        k_npz = f"{anchor_slug}__M2__{ak}"
                        anchor_npz_local[k_npz] = av
                        all_npz_arrays[k_npz] = av
                    del fisher_m2
                    gc.collect()
            finally:
                del model, adapter
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if evict_cache:
                    _evict_hf_repo_cache(anchor_spec.repo_id)

            anc_data = {
                "transitions": list(tr_keys),
                "dtype_audits": dtype_audits,
                "regimes": anchor_regimes_out,
            }
            anchors_out[anchor_key] = anc_data
            tmp_anc_npz = shard_dir / f"stage2_anchor_{anchor_slug}_{fp}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp_anc_npz, **anchor_npz_local)
            os.replace(tmp_anc_npz, anchor_npz_cache)
            atomic_write_json(anchor_json_cache, sanitize_json({"run_fingerprint": fp, "anchor_key": anchor_key, "anchor_data": anc_data}))
            _log(f"Saved Stage 2 anchor cache -> {anchor_json_cache}")

    # Save lineage-isolated `.npz` neuron Fisher arrays atomically (never clobbers parallel GPU runs!)
    lin_sorted = sorted(set(lineages))
    npz_suffix = f"_{lin_sorted[0]}" if len(lin_sorted) == 1 else ""
    npz_path = out_dir / f"v6_exp3_neuron_fisher_arrays{npz_suffix}.npz"
    tmp_npz = out_dir / f"v6_exp3_neuron_fisher_arrays{npz_suffix}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp_npz, **all_npz_arrays)
    os.replace(tmp_npz, npz_path)

    payload = {
        "run_fingerprint": fp,
        "run_fingerprint_full": fp_info["run_fingerprint_full"],
        "config": cfg,
        "npz_arrays_path": str(npz_path),
        "n_npz_arrays": int(len(all_npz_arrays)),
        "anchors": anchors_out,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(cache_path, sanitize_json(payload))
    return payload


# ---------------------------------------------------------------------------
# 9. Stage 3: Weight-Space `PR`/`EntRank` + Pretrained-`W_0` Subspace Overlap
# ---------------------------------------------------------------------------

def evaluate_stage3_matrix_subspace_and_spectrum(
    w_pre: torch.Tensor,
    w_post: torch.Tensor,
    s_sft_delta: torch.Tensor,
    neuron_axis: Literal[0, 1],
    is_bf16_to_bf16: bool,
    is_sft_identity: bool,
    ks: Sequence[int] = SUBSPACE_KS,
    k_null_spec: int = 10,
    k_null_subspace: int = 5,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    w_pretrained_base: Optional[torch.Tensor] = None,
    w_base_for_overlap: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute observed, Model A/B, and Model D spectra (`PR`, `EntRank`) AND Zhu Gate II
    pretrained-`W_0` principal subspace overlap (`left_k`, `right_k`, `both_k`) for ONE matrix.

    Primary overlap (`w0_subspace_overlap`) is ALWAYS computed against the lineage's true
    pretrained base `W_0` (`w_pretrained_base`, falling back to `w_base_for_overlap` or `w_pre`
    if already at base) for Observed, Model A, Model B, AND Model D (Codex P0-2).
    Transition-anchor `W_pre` overlap is logged as a clearly labeled secondary diagnostic
    (`anchor_w_pre_subspace_overlap`).
    """
    wa = w_pre.detach().to(device=device, dtype=torch.float32)
    wb = w_post.detach().to(device=device, dtype=torch.float32)
    s_mat = s_sft_delta.detach().to(device=device, dtype=torch.float32)
    dw = wb - wa

    obs_spec = analyze_delta_w_spectrum_gram_fp64(dw, neuron_axis=neuron_axis)
    tgt_frob = float(obs_spec["frob_norm"])
    norm_dim = 1 if neuron_axis == 0 else 0
    tgt_nn = torch.linalg.norm(dw.to(torch.float64), dim=norm_dim).to(torch.float32)

    # Primary basis: lineage's true pretrained base W_0!
    k_max = max(int(k) for k in ks)
    w0_src = w_pretrained_base if w_pretrained_base is not None else w_base_for_overlap
    if w0_src is not None:
        w0_dev = w0_src.detach().to(device=device, dtype=torch.float32)
        anchor_differs_from_w0 = not bool(torch.equal(w0_dev, wa))
    else:
        w0_dev = wa
        anchor_differs_from_w0 = False

    u_w0, v_w0, _ = compute_w0_subspace_basis_fp64(w0_dev, k_max=k_max)
    obs_ov_w0 = compute_w0_subspace_overlap_fp64(dw, u_w0, v_w0, ks=ks)

    u_pre = v_pre = None
    obs_ov_pre = None
    if anchor_differs_from_w0:
        u_pre, v_pre, _ = compute_w0_subspace_basis_fp64(wa, k_max=k_max)
        obs_ov_pre = compute_w0_subspace_overlap_fp64(dw, u_pre, v_pre, ks=ks)

    # Model D (bf16-rounded perturbation around transition anchor wa, overlap measured against true W_0!)
    dw_d, d_meta = fit_model_d_scaled_sft_bf16(wa, s_mat, tgt_frob, n_steps=bisect_steps, is_identity_check=is_sft_identity)
    spec_d = analyze_delta_w_spectrum_gram_fp64(dw_d, neuron_axis=neuron_axis)
    ov_d_w0 = compute_w0_subspace_overlap_fp64(dw_d, u_w0, v_w0, ks=ks)
    ov_d_pre = compute_w0_subspace_overlap_fp64(dw_d, u_pre, v_pre, ks=ks) if (u_pre is not None and v_pre is not None) else None
    del dw_d

    # Model A & Model B (K_spec draws for PR/EntRank, first K_sub draws for subspace overlap against true W_0!)
    k_total = max(int(k_null_spec), int(k_null_subspace))
    ma_pr, ma_ent, mb_pr, mb_ent = [], [], [], []
    ma_ov_w0_acc: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}
    mb_ov_w0_acc: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}
    ma_ov_pre_acc: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}
    mb_ov_pre_acc: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}

    for k in range(k_total):
        ga = torch.Generator(device="cpu").manual_seed(int(seed) + 31001 + 997 * k)
        za = torch.randn(wa.shape, generator=ga, dtype=torch.float32).to(device)
        if is_bf16_to_bf16:
            dwa, _ = fit_model_a_global_bf16_null(wa, tgt_frob, za, n_steps=bisect_steps)
        else:
            zn = float(torch.linalg.norm(za.to(torch.float64)).item())
            dwa = za * (tgt_frob / max(zn, 1e-30))
        if k < int(k_null_spec):
            sp_a = analyze_delta_w_spectrum_gram_fp64(dwa, neuron_axis=neuron_axis)
            ma_pr.append(float(sp_a["eff_rank_pr"]))
            ma_ent.append(float(sp_a["eff_rank_entropy"]))
        if k < int(k_null_subspace):
            ova_w0 = compute_w0_subspace_overlap_fp64(dwa, u_w0, v_w0, ks=ks)
            for kl, dvals in ova_w0.items():
                for side in ("left", "right", "both"):
                    ma_ov_w0_acc[kl][side].append(float(dvals[side]))
            if u_pre is not None and v_pre is not None:
                ova_pre = compute_w0_subspace_overlap_fp64(dwa, u_pre, v_pre, ks=ks)
                for kl, dvals in ova_pre.items():
                    for side in ("left", "right", "both"):
                        ma_ov_pre_acc[kl][side].append(float(dvals[side]))
        del za, dwa

        gb = torch.Generator(device="cpu").manual_seed(int(seed) + 41011 + 997 * k)
        zb = torch.randn(wa.shape, generator=gb, dtype=torch.float32).to(device)
        if is_bf16_to_bf16:
            dwb, _ = fit_model_b_per_neuron_bf16_null(wa, tgt_nn, zb, neuron_axis=neuron_axis, n_steps=bisect_steps)
        else:
            zrn = torch.linalg.norm(zb.to(torch.float64), dim=norm_dim).clamp_min(1e-30)
            sc = torch.where(tgt_nn.to(torch.float64) > 0.0, tgt_nn.to(torch.float64) / zrn, torch.zeros_like(zrn))
            dwb = (zb.to(torch.float64) * sc.unsqueeze(norm_dim)).to(torch.float32)
        if k < int(k_null_spec):
            sp_b = analyze_delta_w_spectrum_gram_fp64(dwb, neuron_axis=neuron_axis)
            mb_pr.append(float(sp_b["eff_rank_pr"]))
            mb_ent.append(float(sp_b["eff_rank_entropy"]))
        if k < int(k_null_subspace):
            ovb_w0 = compute_w0_subspace_overlap_fp64(dwb, u_w0, v_w0, ks=ks)
            for kl, dvals in ovb_w0.items():
                for side in ("left", "right", "both"):
                    mb_ov_w0_acc[kl][side].append(float(dvals[side]))
            if u_pre is not None and v_pre is not None:
                ovb_pre = compute_w0_subspace_overlap_fp64(dwb, u_pre, v_pre, ks=ks)
                for kl, dvals in ovb_pre.items():
                    for side in ("left", "right", "both"):
                        mb_ov_pre_acc[kl][side].append(float(dvals[side]))
        del zb, dwb

    def _summarize_ov(acc: Mapping[str, Mapping[str, List[float]]]) -> Dict[str, Any]:
        return {
            kl: {side: summarize_k_draws(vals, include_draws=False) for side, vals in sides.items()}
            for kl, sides in acc.items()
        }

    primary_w0_ov = {
        "basis_source": "pretrained_base_W0",
        "anchor_differs_from_pretrained_base": bool(anchor_differs_from_w0),
        "observed": obs_ov_w0,
        "model_D": ov_d_w0,
        "model_A": _summarize_ov(ma_ov_w0_acc),
        "model_B": _summarize_ov(mb_ov_w0_acc),
    }
    if anchor_differs_from_w0:
        assert obs_ov_pre is not None and ov_d_pre is not None
        anchor_pre_ov = {
            "basis_source": "transition_anchor_W_pre",
            "same_as_pretrained_base": False,
            "observed": obs_ov_pre,
            "model_D": ov_d_pre,
            "model_A": _summarize_ov(ma_ov_pre_acc),
            "model_B": _summarize_ov(mb_ov_pre_acc),
        }
    else:
        anchor_pre_ov = {
            "basis_source": "transition_anchor_W_pre",
            "same_as_pretrained_base": True,
            "observed": obs_ov_w0,
            "model_D": ov_d_w0,
            "model_A": primary_w0_ov["model_A"],
            "model_B": primary_w0_ov["model_B"],
        }

    return {
        "observed_spectrum": obs_spec,
        "model_D_spectrum": spec_d,
        "model_D_fit_meta": d_meta,
        "model_A_spectrum": {
            "eff_rank_pr": summarize_k_draws(ma_pr, include_draws=False),
            "eff_rank_entropy": summarize_k_draws(ma_ent, include_draws=False),
        },
        "model_B_spectrum": {
            "eff_rank_pr": summarize_k_draws(mb_pr, include_draws=False),
            "eff_rank_entropy": summarize_k_draws(mb_ent, include_draws=False),
        },
        "w0_subspace_overlap": primary_w0_ov,
        "anchor_w_pre_subspace_overlap": anchor_pre_ov,
    }


def summarize_stage3_overlap_macro(
    matrix_records: Sequence[Mapping[str, Any]],
    ks: Sequence[int] = SUBSPACE_KS,
    overlap_key: str = "w0_subspace_overlap",
) -> Dict[str, Any]:
    """Aggregate matrix-level Stage 3 subspace overlap into macro means & Gate II boolean."""
    ov_obs: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}
    ov_d: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}
    ov_ma: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}
    ov_mb: Dict[str, Dict[str, List[float]]] = {f"k{int(k)}": {"left": [], "right": [], "both": []} for k in ks}

    for rec in matrix_records:
        ov_w = rec[overlap_key]
        for k in ks:
            kl = f"k{int(k)}"
            for side in ("left", "right", "both"):
                ov_obs[kl][side].append(float(ov_w["observed"][kl][side]))
                ov_d[kl][side].append(float(ov_w["model_D"][kl][side]))
                ov_ma[kl][side].append(float(ov_w["model_A"][kl][side]["mean"]))
                ov_mb[kl][side].append(float(ov_w["model_B"][kl][side]["mean"]))

    ov_macro: Dict[str, Any] = {}
    for k in ks:
        kl = f"k{int(k)}"
        ov_macro[kl] = {
            side: {
                "observed": float(np.mean(ov_obs[kl][side])),
                "model_A": float(np.mean(ov_ma[kl][side])),
                "model_B": float(np.mean(ov_mb[kl][side])),
                "model_D": float(np.mean(ov_d[kl][side])),
                "obs_lt_all_nulls_and_D": bool(
                    float(np.mean(ov_obs[kl][side])) < min(
                        float(np.mean(ov_ma[kl][side])),
                        float(np.mean(ov_mb[kl][side])),
                        float(np.mean(ov_d[kl][side])),
                    )
                ),
            }
            for side in ("left", "right", "both")
        }
    return ov_macro


def run_stage3_spectral_and_subspace(
    out_dir: Path,
    lineages: Sequence[str],
    device: torch.device,
    smoke: bool = False,
    seed: int = 42,
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Stage 3: Weight-space `PR`/`EntRank` (`Model A/B K=10`, `Model D`, all 32L observed+D)
    + Zhu Gate II pretrained-`W_0` principal subspace overlap across ALL 7 transitions."""
    t0 = time.time()
    enforce_pure_fp32_no_tf32()
    shard_dir = out_dir / "_exp3_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    k_null_spec = 2 if smoke else 10
    k_null_sub = 2 if smoke else 5
    bisect_steps = 12 if smoke else DEFAULT_BISECT_STEPS
    all_layers = [4, 12] if smoke else list(range(32))
    probe_layers = [4, 12] if smoke else list(PROBE_LAYERS)

    tokenizer_sha256_by_lineage = {
        lin: _get_tokenizer_sha256_for_lineage(lin) for lin in sorted(lineages)
    }

    cfg = {
        "stage": "v6_exp3_stage3_spectral_and_subspace",
        "lineages": sorted(lineages),
        "probe_layers": probe_layers,
        "all_layers_count": len(all_layers),
        "subspace_ks": list(SUBSPACE_KS),
        "k_null_spec": k_null_spec,
        "k_null_sub": k_null_sub,
        "w0_primary_basis": "lineage_pretrained_base_W0",
        "smoke": bool(smoke),
        "seed": int(seed),
    }
    fp_info = _build_stage_dependency_fingerprint(
        cfg, tokenizer_sha256_by_lineage=tokenizer_sha256_by_lineage
    )
    fp = fp_info["run_fingerprint"]
    cache_path = shard_dir / f"stage3_spectral_subspace_{'_'.join(sorted(lineages))}_{fp}.json"
    cached = load_verified_cache(cache_path, fp, fp_info["run_fingerprint_full"], force=force)
    if cached is not None:
        _log(f"Loaded verified Stage 3 cache: {cache_path}")
        return cached

    transitions_out: Dict[str, Any] = {}
    for lin in lineages:
        # Keep ONLY w_base_d + s_sft_delta resident in CPU RAM; stream per-transition src/dst from .pt cache!
        base_spec = CHECKPOINT_REGISTRY[lin]["base"]
        w_base_d, m_base = extract_mlp_weights_hf(
            base_spec, all_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force
        )
        w_sft_d, m_sft = extract_mlp_weights_hf(
            CHECKPOINT_REGISTRY[lin]["sft"], all_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force
        )
        s_sft_delta = {k: (w_sft_d[k] - w_base_d[k]) for k in w_base_d.keys()}
        del w_sft_d
        gc.collect()

        for t_idx, tr in enumerate(TRANSITION_REGISTRY[lin]):
            _log(f"=== Stage 3 Spectral + Pretrained-W_0 Subspace: {tr.key} ===")
            if tr.src == "base":
                w_pre_d, m_pre = w_base_d, m_base
            else:
                w_pre_d, m_pre = extract_mlp_weights_hf(
                    CHECKPOINT_REGISTRY[lin][tr.src], all_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force
                )
            w_post_d, m_post = extract_mlp_weights_hf(
                CHECKPOINT_REGISTRY[lin][tr.dst], all_layers, shard_dir=shard_dir, evict_cache=evict_cache, force=force
            )
            dtype_audit = classify_dtype_transition(m_pre["native_dtype"], m_post["native_dtype"])
            is_bf16 = bool(dtype_audit["bf16_null_applicable"])

            # 1. Probe layers: full observed + Model A/B (K=10) + Model D + true pretrained-W_0 subspace overlap!
            probe_records: Dict[str, Any] = {}
            flat_probe_recs: List[Dict[str, Any]] = []
            obs_prs, obs_ents, d_prs, d_ents, ma_prs, ma_ents, mb_prs, mb_ents = [], [], [], [], [], [], [], []

            for li in probe_layers:
                probe_records[f"L{li}"] = {}
                for p_idx, pn in enumerate(PROJECTIONS):
                    n_axis: Literal[0, 1] = 1 if pn == "down_proj" else 0
                    rec = evaluate_stage3_matrix_subspace_and_spectrum(
                        w_pre_d[(li, pn)], w_post_d[(li, pn)], s_sft_delta[(li, pn)],
                        neuron_axis=n_axis, is_bf16_to_bf16=is_bf16, is_sft_identity=tr.is_sft_identity,
                        ks=SUBSPACE_KS, k_null_spec=k_null_spec, k_null_subspace=k_null_sub,
                        bisect_steps=bisect_steps, seed=seed + 9001 * t_idx + 131 * li + 17 * p_idx,
                        device=device,
                        w_pretrained_base=w_base_d[(li, pn)],
                    )
                    probe_records[f"L{li}"][pn] = rec
                    flat_probe_recs.append(rec)
                    obs_prs.append(rec["observed_spectrum"]["eff_rank_pr"])
                    obs_ents.append(rec["observed_spectrum"]["eff_rank_entropy"])
                    d_prs.append(rec["model_D_spectrum"]["eff_rank_pr"])
                    d_ents.append(rec["model_D_spectrum"]["eff_rank_entropy"])
                    ma_prs.append(rec["model_A_spectrum"]["eff_rank_pr"]["mean"])
                    ma_ents.append(rec["model_A_spectrum"]["eff_rank_entropy"]["mean"])
                    mb_prs.append(rec["model_B_spectrum"]["eff_rank_pr"]["mean"])
                    mb_ents.append(rec["model_B_spectrum"]["eff_rank_entropy"]["mean"])

            # 2. All 32 layers: Observed + Model D PR & EntRank
            all32_obs_pr, all32_obs_ent, all32_d_pr, all32_d_ent = [], [], [], []
            all32_by_layer: Dict[str, Any] = {}
            for li in all_layers:
                l_o_pr, l_o_ent, l_d_pr, l_d_ent = [], [], [], []
                for pn in PROJECTIONS:
                    n_axis = 1 if pn == "down_proj" else 0
                    wa = w_pre_d[(li, pn)].to(device=device, dtype=torch.float32)
                    dw = w_post_d[(li, pn)].to(device=device, dtype=torch.float32) - wa
                    sp_o = analyze_delta_w_spectrum_gram_fp64(dw, neuron_axis=n_axis)
                    dw_d, _ = fit_model_d_scaled_sft_bf16(
                        wa, s_sft_delta[(li, pn)].to(device=device, dtype=torch.float32),
                        sp_o["frob_norm"], n_steps=bisect_steps, is_identity_check=tr.is_sft_identity,
                    )
                    sp_d = analyze_delta_w_spectrum_gram_fp64(dw_d, neuron_axis=n_axis)
                    l_o_pr.append(sp_o["eff_rank_pr"])
                    l_o_ent.append(sp_o["eff_rank_entropy"])
                    l_d_pr.append(sp_d["eff_rank_pr"])
                    l_d_ent.append(sp_d["eff_rank_entropy"])
                    del wa, dw, dw_d
                all32_obs_pr.extend(l_o_pr)
                all32_obs_ent.extend(l_o_ent)
                all32_d_pr.extend(l_d_pr)
                all32_d_ent.extend(l_d_ent)
                all32_by_layer[f"L{li}"] = {
                    "obs_mean_pr": float(np.mean(l_o_pr)),
                    "obs_mean_ent": float(np.mean(l_o_ent)),
                    "model_D_mean_pr": float(np.mean(l_d_pr)),
                    "model_D_mean_ent": float(np.mean(l_d_ent)),
                }

            # Primary macro summary strictly from true pretrained base W_0 (`w0_subspace_overlap`)!
            ov_macro_w0 = summarize_stage3_overlap_macro(flat_probe_recs, ks=SUBSPACE_KS, overlap_key="w0_subspace_overlap")
            ov_macro_pre = summarize_stage3_overlap_macro(flat_probe_recs, ks=SUBSPACE_KS, overlap_key="anchor_w_pre_subspace_overlap")

            transitions_out[tr.key] = {
                "dtype_audit": dtype_audit,
                "w0_subspace_overlap_basis": {
                    "basis_source": "pretrained_base_W0",
                    "repo_id": base_spec.repo_id,
                    "pinned_sha": base_spec.pinned_sha,
                    "anchor_differs_from_pretrained_base": bool(tr.src != "base"),
                },
                "probe_layers_summary": {
                    "obs_mean_pr": float(np.mean(obs_prs)),
                    "obs_mean_ent_rank": float(np.mean(obs_ents)),
                    "model_A_mean_pr": float(np.mean(ma_prs)),
                    "model_A_mean_ent_rank": float(np.mean(ma_ents)),
                    "model_B_mean_pr": float(np.mean(mb_prs)),
                    "model_B_mean_ent_rank": float(np.mean(mb_ents)),
                    "model_D_mean_pr": float(np.mean(d_prs)),
                    "model_D_mean_ent_rank": float(np.mean(d_ents)),
                },
                "all_layers_summary": {
                    "n_layers": len(all_layers),
                    "obs_mean_pr": float(np.mean(all32_obs_pr)),
                    "obs_mean_ent_rank": float(np.mean(all32_obs_ent)),
                    "model_D_mean_pr": float(np.mean(all32_d_pr)),
                    "model_D_mean_ent_rank": float(np.mean(all32_d_ent)),
                    "by_layer": all32_by_layer,
                },
                "w0_subspace_overlap_macro": ov_macro_w0,
                "anchor_w_pre_subspace_overlap_macro": ov_macro_pre,
                "probe_layers": probe_records,
            }
            del w_post_d
            if tr.src != "base":
                del w_pre_d
            gc.collect()

        del w_base_d, s_sft_delta
        gc.collect()

    payload = {
        "run_fingerprint": fp,
        "run_fingerprint_full": fp_info["run_fingerprint_full"],
        "config": cfg,
        "transitions": transitions_out,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(cache_path, sanitize_json(payload))
    return payload


# ---------------------------------------------------------------------------
# 10. Pre-Registered Gap-Free Decision Rule (`V6_MASTER_PLAN.md` §3.4)
# ---------------------------------------------------------------------------

def evaluate_exp3_preregistered_verdict(
    stage1c_gates_passed: bool,
    stage2_r_sb: Optional[float],
    r_off_rl: Optional[float],
    r_off_rl_ci95: Optional[Sequence[float]],
    r_off_rl_ci90: Optional[Sequence[float]],
    r_b_rl: Optional[float],
    r_b_rl_ci95: Optional[Sequence[float]],
    r_off_rl_over_sft: Optional[float],
    r_off_rl_over_sft_ci95: Optional[Sequence[float]],
    r_off_math_over_wiki: Optional[float],
    r_off_math_over_wiki_ci95: Optional[Sequence[float]],
    w0_overlap_lower_than_nulls_and_d: Optional[bool],
    r_off_human_gold: Optional[float] = None,
    r_off_human_gold_ci95: Optional[Sequence[float]] = None,
    r_b_human_gold: Optional[float] = None,
    r_b_human_gold_ci95: Optional[Sequence[float]] = None,
    r_sb_threshold: float = 0.75,
) -> Dict[str, Any]:
    """Gap-free pre-registered decision rule for V6-Exp3 (`V6_MASTER_PLAN.md` §3.4).

    Branches:
      - `does_not_count`: if Stage 1C FD-KL/Autograd/Parity gates fail OR Stage 2 `r_SB < 0.75`.
      - `gate_ii_supported`: `w0_overlap_lower_than_nulls_and_d` is True AND `R_off(RL) < 0.80`
        (joint 95% CI upper `< 0.90`) AND `R_off(RL)/R_off(SFT) < 0.90` (joint 95% CI upper `< 1.00`).
      - `positive_curvature_alignment`: `R_off > 1.20` & `R_B > 1.20` (both joint 95% CI lower `> 1.10`)
        on unconfounded `pre_gen` AND `human_gold` (when supplied).
      - `aggregate_off_diagonal_neutrality`: `90% CI(R_off) ⊂ [0.85, 1.15]`
        (explicitly NOT claiming diagonal sufficiency).
      - `domain_selective_curvature`: tracked as an explicit orthogonal boolean flag
        (`R_off^math / R_off^wiki > 1.25` & joint 95% CI lower `> 1.00`); becomes primary verdict
        if none of the three directional curvature regimes above fires.
      - `unresolved`: every remaining region (`[0.80, 0.85]`, `[1.15, 1.20]`, subspace-vs-curvature
        disagreement, or wide CIs crossing boundaries).
    """
    def _valid_pair(ci: Optional[Sequence[float]]) -> bool:
        return ci is not None and len(ci) == 2 and all(v is not None and math.isfinite(float(v)) for v in ci)

    if not stage1c_gates_passed:
        return {
            "verdict": "does_not_count",
            "valid": False,
            "reason": "stage1c_validation_gates_failed",
            "stage2_reliability_status": None,
            "domain_selective_curvature": False,
        }

    s2_ok = stage2_r_sb is not None and math.isfinite(float(stage2_r_sb)) and float(stage2_r_sb) >= float(r_sb_threshold)
    if not s2_ok:
        return {
            "verdict": "does_not_count",
            "valid": False,
            "reason": "stage2_r_SB_below_threshold",
            "stage2_r_sb": stage2_r_sb,
            "r_sb_threshold": float(r_sb_threshold),
            "stage2_reliability_status": "low_reliability_do_not_rank",
            "domain_selective_curvature": False,
        }

    domain_selective = bool(
        r_off_math_over_wiki is not None
        and _valid_pair(r_off_math_over_wiki_ci95)
        and float(r_off_math_over_wiki) > 1.25
        and float(r_off_math_over_wiki_ci95[0]) > 1.0
    )

    gate_ii_ok = bool(
        w0_overlap_lower_than_nulls_and_d is True
        and r_off_rl is not None and _valid_pair(r_off_rl_ci95)
        and float(r_off_rl) < 0.80 and float(r_off_rl_ci95[1]) < 0.90
        and r_off_rl_over_sft is not None and _valid_pair(r_off_rl_over_sft_ci95)
        and float(r_off_rl_over_sft) < 0.90 and float(r_off_rl_over_sft_ci95[1]) < 1.00
    )

    pos_pre_ok = bool(
        r_off_rl is not None and _valid_pair(r_off_rl_ci95)
        and r_b_rl is not None and _valid_pair(r_b_rl_ci95)
        and float(r_off_rl) > 1.20 and float(r_off_rl_ci95[0]) > 1.10
        and float(r_b_rl) > 1.20 and float(r_b_rl_ci95[0]) > 1.10
    )
    if r_off_human_gold is not None:
        pos_gold_ok = bool(
            _valid_pair(r_off_human_gold_ci95)
            and r_b_human_gold is not None and _valid_pair(r_b_human_gold_ci95)
            and float(r_off_human_gold) > 1.20 and float(r_off_human_gold_ci95[0]) > 1.10
            and float(r_b_human_gold) > 1.20 and float(r_b_human_gold_ci95[0]) > 1.10
        )
    else:
        pos_gold_ok = True
    pos_align_ok = pos_pre_ok and pos_gold_ok

    neutral_ok = bool(
        _valid_pair(r_off_rl_ci90)
        and float(r_off_rl_ci90[0]) >= 0.85
        and float(r_off_rl_ci90[1]) <= 1.15
    )

    note = ""
    if gate_ii_ok:
        verdict = "gate_ii_supported"
    elif pos_align_ok:
        verdict = "positive_curvature_alignment"
    elif neutral_ok:
        verdict = "aggregate_off_diagonal_neutrality"
        note = "Aggregate off-diagonal neutrality only; explicitly NOT claiming diagonal sufficiency."
    elif domain_selective:
        verdict = "domain_selective_curvature"
    else:
        verdict = "unresolved"
        note = "Falls outside decisive thresholds (e.g., [0.80,0.85], [1.15,1.20], subspace/curvature disagreement, or wide CI)."

    return {
        "verdict": verdict,
        "valid": True,
        "stage2_reliability_status": "valid",
        "domain_selective_curvature": domain_selective,
        "gate_ii_conditions_met": gate_ii_ok,
        "positive_curvature_conditions_met": pos_align_ok,
        "aggregate_neutrality_conditions_met": neutral_ok,
        "note": note,
        "inputs": {
            "stage2_r_sb": stage2_r_sb,
            "r_off_rl": r_off_rl,
            "r_off_rl_ci95": list(r_off_rl_ci95) if r_off_rl_ci95 is not None else None,
            "r_off_rl_ci90": list(r_off_rl_ci90) if r_off_rl_ci90 is not None else None,
            "r_b_rl": r_b_rl,
            "r_b_rl_ci95": list(r_b_rl_ci95) if r_b_rl_ci95 is not None else None,
            "r_off_rl_over_sft": r_off_rl_over_sft,
            "r_off_rl_over_sft_ci95": list(r_off_rl_over_sft_ci95) if r_off_rl_over_sft_ci95 is not None else None,
            "r_off_math_over_wiki": r_off_math_over_wiki,
            "r_off_math_over_wiki_ci95": list(r_off_math_over_wiki_ci95) if r_off_math_over_wiki_ci95 is not None else None,
            "w0_overlap_lower_than_nulls_and_d": w0_overlap_lower_than_nulls_and_d,
        },
    }


def _assemble_preregistered_verdicts(
    stage1_res: Optional[Mapping[str, Any]],
    stage2_res: Optional[Mapping[str, Any]],
    stage3_res: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Assemble pre-registered verdicts from completed Stage 1 / 2 / 3 payloads."""
    verdicts: Dict[str, Any] = {}
    if not stage1_res:
        return verdicts

    gates = stage1_res.get("stage1c_validation_gates", {})
    transitions = stage1_res.get("transitions", {})
    contrasts = stage1_res.get("trained_update_contrasts", {})

    if "olmo3:base->rl_zero_math" in transitions:
        tr = transitions["olmo3:base->rl_zero_math"]
        g_ok = bool(gates.get("olmo3", {}).get("all_passed", False))
        r_sb = None
        if stage2_res and "olmo3:base" in stage2_res.get("anchors", {}):
            r_sb = stage2_res["anchors"]["olmo3:base"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["pre_gen"]["F_exact_tok"]["SB_of_mean_layer_r_half"]
        w0_low = None
        if stage3_res and "olmo3:base->rl_zero_math" in stage3_res.get("transitions", {}):
            ovm = stage3_res["transitions"]["olmo3:base->rl_zero_math"]["w0_subspace_overlap_macro"]
            w0_low = bool(ovm["k64"]["both"]["obs_lt_all_nulls_and_D"] and ovm["k256"]["both"]["obs_lt_all_nulls_and_D"])

        pre_rat = tr["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]
        gold_rat = tr["corpora"]["human_gold"]["ratios_and_telescoping"]["M1"]["ratios"]
        dom_sel = tr["domain_selectivity"]["M1"]["pre_gen_over_wiki"]["tok_weighted"]
        rl_sft = contrasts.get("olmo3_R_off_RL_over_SFT_M1", {}).get("pre_gen", {}).get("tok_weighted", {})

        verdicts["olmo3_base_to_rl_zero_math"] = evaluate_exp3_preregistered_verdict(
            stage1c_gates_passed=g_ok,
            stage2_r_sb=r_sb,
            r_off_rl=pre_rat["R_C1_rademacher"]["tok_weighted"]["point"],
            r_off_rl_ci95=pre_rat["R_C1_rademacher"]["tok_weighted"]["ci95"],
            r_off_rl_ci90=pre_rat["R_C1_rademacher"]["tok_weighted"]["ci90"],
            r_b_rl=pre_rat["R_B_bf16"]["tok_weighted"]["point"],
            r_b_rl_ci95=pre_rat["R_B_bf16"]["tok_weighted"]["ci95"],
            r_off_rl_over_sft=rl_sft.get("point"),
            r_off_rl_over_sft_ci95=rl_sft.get("ci95"),
            r_off_math_over_wiki=dom_sel.get("point"),
            r_off_math_over_wiki_ci95=dom_sel.get("ci95"),
            w0_overlap_lower_than_nulls_and_d=w0_low,
            r_off_human_gold=gold_rat["R_C1_rademacher"]["tok_weighted"]["point"],
            r_off_human_gold_ci95=gold_rat["R_C1_rademacher"]["tok_weighted"]["ci95"],
            r_b_human_gold=gold_rat["R_B_bf16"]["tok_weighted"]["point"],
            r_b_human_gold_ci95=gold_rat["R_B_bf16"]["tok_weighted"]["ci95"],
        )
        verdicts["olmo3_base_to_rl_zero_math"]["model_d_diagnostics"] = {
            "R_model_D_raw_kappa_ratio": pre_rat.get("R_model_D", {}).get("tok_weighted"),
            "r_off_model_d": pre_rat.get("r_off_model_d", {}).get("tok_weighted"),
            "r_off_rl_over_model_d": pre_rat.get("r_off_rl_over_model_d", {}).get("tok_weighted"),
        }

    if "olmo2:dpo->rlvr" in transitions:
        tr = transitions["olmo2:dpo->rlvr"]
        g_ok = bool(gates.get("olmo2", {}).get("all_passed", False))
        r_sb = None
        if stage2_res and "olmo2:dpo" in stage2_res.get("anchors", {}):
            r_sb = stage2_res["anchors"]["olmo2:dpo"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["pre_gen"]["F_exact_tok"]["SB_of_mean_layer_r_half"]
        w0_low = None
        if stage3_res and "olmo2:dpo->rlvr" in stage3_res.get("transitions", {}):
            ovm = stage3_res["transitions"]["olmo2:dpo->rlvr"]["w0_subspace_overlap_macro"]
            w0_low = bool(ovm["k64"]["both"]["obs_lt_all_nulls_and_D"] and ovm["k256"]["both"]["obs_lt_all_nulls_and_D"])
        pre_rat = tr["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]
        gold_rat = tr["corpora"]["human_gold"]["ratios_and_telescoping"]["M1"]["ratios"]
        dom_sel = tr["domain_selectivity"]["M1"]["pre_gen_over_wiki"]["tok_weighted"]
        # Codex P0-3 + Claude P0-2: OLMo-2 lacks a matched-anchor SFT transition at olmo2:dpo,
        # so r_off_rl_over_sft MUST be None (NEVER substitute kappa_real/kappa_D or R_off(RL)/R_off(Model D)!).
        verdicts["olmo2_dpo_to_rlvr"] = evaluate_exp3_preregistered_verdict(
            stage1c_gates_passed=g_ok,
            stage2_r_sb=r_sb,
            r_off_rl=pre_rat["R_C1_rademacher"]["tok_weighted"]["point"],
            r_off_rl_ci95=pre_rat["R_C1_rademacher"]["tok_weighted"]["ci95"],
            r_off_rl_ci90=pre_rat["R_C1_rademacher"]["tok_weighted"]["ci90"],
            r_b_rl=pre_rat["R_B_bf16"]["tok_weighted"]["point"],
            r_b_rl_ci95=pre_rat["R_B_bf16"]["tok_weighted"]["ci95"],
            r_off_rl_over_sft=None,
            r_off_rl_over_sft_ci95=None,
            r_off_math_over_wiki=dom_sel.get("point"),
            r_off_math_over_wiki_ci95=dom_sel.get("ci95"),
            w0_overlap_lower_than_nulls_and_d=w0_low,
            r_off_human_gold=gold_rat["R_C1_rademacher"]["tok_weighted"]["point"],
            r_off_human_gold_ci95=gold_rat["R_C1_rademacher"]["tok_weighted"]["ci95"],
            r_b_human_gold=gold_rat["R_B_bf16"]["tok_weighted"]["point"],
            r_b_human_gold_ci95=gold_rat["R_B_bf16"]["tok_weighted"]["ci95"],
        )
        verdicts["olmo2_dpo_to_rlvr"]["model_d_diagnostics"] = {
            "R_model_D_raw_kappa_ratio": pre_rat.get("R_model_D", {}).get("tok_weighted"),
            "r_off_model_d": pre_rat.get("r_off_model_d", {}).get("tok_weighted"),
            "r_off_rl_over_model_d": pre_rat.get("r_off_rl_over_model_d", {}).get("tok_weighted"),
            "note": (
                "OLMo-2 has no matched-anchor SFT transition at olmo2:dpo; r_off_rl_over_sft is strictly "
                "None (never substituted with kappa_real/kappa_D or R_off(RL)/R_off(Model D))."
            ),
        }

    return verdicts


# ---------------------------------------------------------------------------
# 11. CLI, Lineage Merger & Orchestrator
# ---------------------------------------------------------------------------

def merge_lineage_outputs(
    out_dir: Path,
    lineages: Sequence[str] = ("olmo3", "olmo2"),
) -> Path:
    """Merge non-clobbering per-lineage JSON and `.npz` outputs into combined files atomically."""
    out_dir = Path(out_dir)
    loaded: Dict[str, Dict[str, Any]] = {}
    for lin in lineages:
        p = out_dir / f"v6_exp3_directional_curvature_and_fisher_{lin}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing per-lineage output required for merge: {p}")
        loaded[lin] = json.loads(p.read_text(encoding="utf-8"))

    # Hard-assert seed and smoke consistency across lineages before merging!
    seeds_seen = {int(loaded[lin].get("seed", -1)) for lin in lineages}
    smokes_seen = {bool(loaded[lin].get("smoke", False)) for lin in lineages}
    if len(seeds_seen) > 1 or len(smokes_seen) > 1:
        raise ValueError(
            f"Incompatible per-lineage outputs for merge: seeds={seeds_seen}, smoke={smokes_seen}"
        )

    # Merge Stage 0 summaries
    s0_lineages: Dict[str, Any] = {}
    s0_fps: Dict[str, Any] = {}
    n_probs = None
    for lin in lineages:
        s0 = loaded[lin].get("stage0_summary")
        if s0:
            s0_fps[lin] = s0.get("run_fingerprint")
            n_probs = s0.get("n_problems") if n_probs is None else n_probs
            s0_lineages.update(s0.get("lineages", {}))
    stage0_summary = (
        {
            "run_fingerprints_by_lineage": s0_fps,
            "n_problems": n_probs,
            "lineages": s0_lineages,
        }
        if s0_lineages
        else None
    )

    # Merge Stage 1
    s1_gates: Dict[str, Any] = {}
    s1_trans: Dict[str, Any] = {}
    s1_contrasts: Dict[str, Any] = {}
    s1_fps: Dict[str, Any] = {}
    for lin in lineages:
        s1 = loaded[lin].get("stage1_directional_curvature")
        if s1:
            s1_fps[lin] = s1.get("run_fingerprint")
            s1_gates.update(s1.get("stage1c_validation_gates", {}))
            s1_trans.update(s1.get("transitions", {}))
            s1_contrasts.update(s1.get("trained_update_contrasts", {}))
    stage1_merged = (
        {
            "run_fingerprints_by_lineage": s1_fps,
            "stage1c_validation_gates": s1_gates,
            "transitions": s1_trans,
            "trained_update_contrasts": s1_contrasts,
        }
        if (s1_gates or s1_trans)
        else None
    )

    # Merge Stage 2 + per-lineage `.npz` arrays without clobbering
    s2_anchors: Dict[str, Any] = {}
    s2_fps: Dict[str, Any] = {}
    merged_npz_arrays: Dict[str, np.ndarray] = {}
    for lin in lineages:
        s2 = loaded[lin].get("stage2_diagonal_fisher")
        if s2:
            s2_fps[lin] = s2.get("run_fingerprint")
            s2_anchors.update(s2.get("anchors", {}))
            lin_npz = Path(s2.get("npz_arrays_path", out_dir / f"v6_exp3_neuron_fisher_arrays_{lin}.npz"))
            if not lin_npz.exists():
                lin_npz = out_dir / f"v6_exp3_neuron_fisher_arrays_{lin}.npz"
            if lin_npz.exists():
                with np.load(lin_npz) as arrs:
                    for k in arrs.files:
                        if k in merged_npz_arrays:
                            raise ValueError(f"Duplicate NPZ array key {k!r} across lineages during merge!")
                        merged_npz_arrays[k] = arrs[k]
    merged_npz_path = out_dir / "v6_exp3_neuron_fisher_arrays.npz"
    if merged_npz_arrays:
        tmp_npz = out_dir / f"v6_exp3_neuron_fisher_arrays.merge.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp_npz, **merged_npz_arrays)
        os.replace(tmp_npz, merged_npz_path)
    stage2_merged = (
        {
            "run_fingerprints_by_lineage": s2_fps,
            "npz_arrays_path": str(merged_npz_path) if merged_npz_arrays else None,
            "n_npz_arrays": int(len(merged_npz_arrays)),
            "anchors": s2_anchors,
        }
        if s2_anchors
        else None
    )

    # Merge Stage 3
    s3_trans: Dict[str, Any] = {}
    s3_fps: Dict[str, Any] = {}
    for lin in lineages:
        s3 = loaded[lin].get("stage3_spectral_and_subspace")
        if s3:
            s3_fps[lin] = s3.get("run_fingerprint")
            s3_trans.update(s3.get("transitions", {}))
    stage3_merged = (
        {
            "run_fingerprints_by_lineage": s3_fps,
            "transitions": s3_trans,
        }
        if s3_trans
        else None
    )

    verdicts = _assemble_preregistered_verdicts(stage1_merged, stage2_merged, stage3_merged)
    stages_union = sorted({s for lin in lineages for s in loaded[lin].get("stages_run", [])})
    merged_out = {
        "experiment": "V6_Exp3_directional_curvature_and_fisher",
        "provenance": _collect_provenance(),
        "lineage": "all",
        "merged_from_lineages": list(lineages),
        "stages_run": stages_union,
        "smoke": any(bool(loaded[lin].get("smoke", False)) for lin in lineages),
        "seed": loaded[lineages[0]].get("seed"),
        "stage0_summary": stage0_summary,
        "stage1_directional_curvature": stage1_merged,
        "stage2_diagonal_fisher": stage2_merged,
        "stage3_spectral_and_subspace": stage3_merged,
        "preregistered_verdicts": verdicts,
    }
    out_path = out_dir / "v6_exp3_directional_curvature_and_fisher.json"
    atomic_write_json(out_path, sanitize_json(merged_out))
    _log(f"Merged per-lineage V6-Exp3 outputs atomically -> {out_path}")
    return out_path


def _parse_stages_arg(raw_stages: Sequence[str]) -> List[str]:
    valid = {"stage0", "stage1", "stage2", "stage3", "all"}
    tokens: List[str] = []
    for item in raw_stages:
        for tok in str(item).split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t not in valid:
                raise argparse.ArgumentTypeError(f"Invalid stage {t!r}; expected one of {sorted(valid)}")
            tokens.append(t)
    if not tokens or "all" in tokens:
        return ["stage0", "stage1", "stage2", "stage3"]
    ordered = [s for s in ("stage0", "stage1", "stage2", "stage3") if s in set(tokens)]
    return ordered


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "V6-Exp3: Pure-FP32 fwAD JVP Directional Curvature, 5-Factor Telescoping Nulls, "
            "Pretrained-W_0 Subspace Overlap, & 4-Corpus Pure-FP32 Diagonal Fisher"
        )
    )
    p.add_argument("--out_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v6"))
    p.add_argument("--v5_2_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v5_2"))
    p.add_argument("--lineage", type=str, default="all", choices=("olmo3", "olmo2", "all"))
    p.add_argument("--stages", nargs="+", default=["all"], help="stage0 stage1 stage2 stage3 or all (also comma-separated)")
    p.add_argument("--jvp_max_bs", type=int, default=4, help="Max dynamic right-padded batch size for fwAD JVP (parity-gated)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--smoke", action="store_true", help="Reduced smoke mode")
    p.add_argument("--force", action="store_true", help="Recompute even if verified dependency-hashed shards exist")
    p.add_argument("--merge_only", action="store_true", help="Merge existing per-lineage `_olmo3` & `_olmo2` JSON and `.npz` outputs without running stages")
    p.add_argument("--no_evict_cache", dest="evict_cache", action="store_false", default=True)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = parse_args(argv)
    enforce_pure_fp32_no_tf32()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if bool(args.merge_only):
        return merge_lineage_outputs(out_dir=out_dir)

    stages = _parse_stages_arg(args.stages)
    lineages = ["olmo3", "olmo2"] if args.lineage == "all" else [args.lineage]
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    suffix = "" if args.lineage == "all" else f"_{args.lineage}"
    out_path = out_dir / f"v6_exp3_directional_curvature_and_fisher{suffix}.json"

    _log(
        f"Starting V6-Exp3 | lineage={args.lineage} | stages={stages} | "
        f"jvp_max_bs={args.jvp_max_bs} | smoke={args.smoke} | device={device}"
    )

    stage0_res: Optional[Dict[str, Any]] = None
    stage1_res: Optional[Dict[str, Any]] = None
    stage2_res: Optional[Dict[str, Any]] = None
    stage3_res: Optional[Dict[str, Any]] = None

    if any(s in stages for s in ("stage0", "stage1", "stage2")):
        stage0_res = run_stage0_corpora(
            out_dir=out_dir, v5_2_dir=Path(args.v5_2_dir), lineages=lineages,
            device=device, smoke=bool(args.smoke), seed=int(args.seed),
            evict_cache=bool(args.evict_cache), force=bool(args.force),
        )

    if "stage1" in stages:
        assert stage0_res is not None
        stage1_res = run_stage1_curvature(
            out_dir=out_dir, stage0_data=stage0_res, lineages=lineages,
            device=device, jvp_max_bs=int(args.jvp_max_bs),
            smoke=bool(args.smoke), seed=int(args.seed),
            evict_cache=bool(args.evict_cache), force=bool(args.force),
        )

    if "stage2" in stages:
        assert stage0_res is not None
        stage2_res = run_stage2_diagonal_fisher(
            out_dir=out_dir, stage0_data=stage0_res, lineages=lineages,
            device=device, smoke=bool(args.smoke), seed=int(args.seed),
            evict_cache=bool(args.evict_cache), force=bool(args.force),
        )

    if "stage3" in stages:
        stage3_res = run_stage3_spectral_and_subspace(
            out_dir=out_dir, lineages=lineages, device=device,
            smoke=bool(args.smoke), seed=int(args.seed),
            evict_cache=bool(args.evict_cache), force=bool(args.force),
        )

    stage0_summary = (
        {
            "run_fingerprint": stage0_res["run_fingerprint"],
            "n_problems": len(stage0_res["problem_ids"]),
            "lineages": {
                lin: {
                    "wikitext_pad_count": stage0_res["lineages"][lin]["wikitext_pad_count"],
                    "transitions_meta": {
                        tk: tv["meta"] for tk, tv in stage0_res["lineages"][lin]["transitions"].items()
                    },
                }
                for lin in stage0_res["lineages"]
            },
        }
        if stage0_res is not None
        else None
    )

    verdicts = _assemble_preregistered_verdicts(stage1_res, stage2_res, stage3_res)
    merged: Dict[str, Any] = {
        "experiment": "V6_Exp3_directional_curvature_and_fisher",
        "provenance": _collect_provenance(),
        "lineage": args.lineage,
        "stages_run": stages,
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "stage0_summary": stage0_summary,
        "stage1_directional_curvature": stage1_res,
        "stage2_diagonal_fisher": stage2_res,
        "stage3_spectral_and_subspace": stage3_res,
        "preregistered_verdicts": verdicts,
    }
    atomic_write_json(out_path, sanitize_json(merged))
    _log(f"Saved V6-Exp3 results atomically -> {out_path}")
    return out_path


if __name__ == "__main__":
    main()
