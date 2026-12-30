"""V6-Exp1: Dose-Matched Causal Transplants, Rotated-Basis Privilege & SwiGLU Controls (OLMo-3-7B).

Audit-Gate-0 locked implementation (`V6_MASTER_PLAN.md` §2.1 & §3):
  1. Pure FP32 (`allow_tf32=False`, matmul precision `highest`) + exact FP64 KL via
     `kl_div_from_logits_fp64`, logging exact `|KL_fp64 - KL_fp32|` on `base` at startup.
  2. Full dependency-hashed per-arm atomic caching in `shards_v6_exp1/{arm}_{fp}.json`,
     hashing config + entry script + `v6_common.py` + all frozen V5.2 inputs + backend flags.
  3. Dynamic length-sorted right-padded batching (`max_batch_tokens=8192, max_bs=8`) with
     mandatory startup parity gate (`bs=1` vs batched on `base`, `sym_excl__zone1`, and
     `sym_excl__random_92.2_s42`, tol `kl<1e-6`, `rms_logit<1e-5`, `max_logit<5e-5`),
     falling back loudly to `bs=1` if violated.
  4. Common frozen clean-Base eligibility map `eligible_native[L][t] = (k_orig <= d_mlp // 2)`
     applied identically across ALL Policy-1 masked arms (native & rotated), hard-asserting
     `total_mask_ones_on_ineligible_cot == 0` for every Policy-1 masked arm and
     `total_overlap_with_orig_z1_cot == 0` for every Zone-2 arm; paired Policy-2 `unfiltered`
     comparison (`unfiltered__zone1` & `unfiltered__rotated_zone1_global_z1match`).
  5. Exact Haar rotated-basis operator (`fp64 -> fp32` `W_d_B_tilde`, `dW_d_tilde`, freed
     between seeds) with mandatory startup algebraic identity gates (`M=I`, `M=0`,
     `M + (I-M) == I`), SwiGLU component write decomposition (`W_B P Δa` & `ΔW_d P a_R`)
     logged for every zone arm, 2-scale component matching (`rotated_zone1_2scale_z1match`),
     and native/rotated random-7.8% DiD control.
  6. Bounded 2-stage dev-only closed-loop calibration (Stage 1 exact 6-scalar nonmonotone solve
     or direct nonlinear `weight_interp` evaluation via `solve_scale_nonmonotone`; Stage 2 up to
     `max_coupled_iters=3` coupled dev refinement steps stopping at `< 0.5%` dev ratio error),
     recalibrated separately under `completion_only` for Block 5.
  7. Complete 6-block arm matrix + logit-shift additivity diagnostic on first 32 test problems +
     pre-registered decision matrix with explicit `unresolved` and
     `write_match_miss_does_not_count` branches.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Pure-Python Exact Student-t & Wilcoxon Fallbacks (when scipy is absent)
# ---------------------------------------------------------------------------

def _betacf_fp64(a: float, b: float, x: float, max_iter: int = 300, eps: float = 3e-15) -> float:
    """Lentz's continued fraction for regularized incomplete beta I_x(a, b)."""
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


def _reg_inc_beta_fp64(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in FP64 (exact to ~1e-13)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return float(min(1.0, max(0.0, bt * _betacf_fp64(a, b, x) / a)))
    return float(min(1.0, max(0.0, 1.0 - bt * _betacf_fp64(b, a, 1.0 - x) / b)))


def _pure_student_t_sf(x: float, df: float) -> float:
    """Exact Student-t survival function P(T > x) in FP64 using regularized incomplete beta."""
    xf = float(x)
    v = float(df)
    if not (math.isfinite(xf) and math.isfinite(v)) or v <= 0.0:
        return float("nan")
    if xf == 0.0:
        return 0.5
    z = v / (v + xf * xf)
    half_two_tail = 0.5 * _reg_inc_beta_fp64(0.5 * v, 0.5, z)
    return float(half_two_tail) if xf > 0.0 else float(1.0 - half_two_tail)


def _pure_student_t_ppf(q: float, df: float) -> float:
    """Exact Student-t inverse CDF in FP64 via monotone bisection on I_z(df/2, 1/2)."""
    qf = float(q)
    v = float(df)
    if not (math.isfinite(qf) and math.isfinite(v)) or v <= 0.0 or qf <= 0.0 or qf >= 1.0:
        return float("nan")
    if qf == 0.5:
        return 0.0
    if qf < 0.5:
        return -_pure_student_t_ppf(1.0 - qf, v)
    target_ib = 2.0 * (1.0 - qf)
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta_fp64(0.5 * v, 0.5, mid) < target_ib:
            lo = mid
        else:
            hi = mid
        if (hi - lo) <= 1e-15 * max(mid, 1e-15):
            break
    z = 0.5 * (lo + hi)
    if z <= 0.0:
        return float("inf")
    return float(math.sqrt(max(0.0, v * (1.0 - z) / z)))


def _pure_wilcoxon_pvalue(diff: np.ndarray) -> float:
    """Exact (n<=25, no ties) / tie-corrected normal two-sided Wilcoxon signed-rank p-value."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    d = d[d != 0.0]
    n = int(d.size)
    if n == 0:
        return 1.0
    abs_d = np.abs(d)
    order = np.argsort(abs_d, kind="mergesort")
    sorted_abs = abs_d[order]
    ranks = np.empty(n, dtype=np.float64)
    has_ties = False
    tie_correction = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        cnt = j - i
        if cnt > 1:
            has_ties = True
            tie_correction += float(cnt * cnt * cnt - cnt)
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    r_plus = float(np.sum(ranks[d > 0.0]))
    r_minus = float(np.sum(ranks[d < 0.0]))
    t_stat = min(r_plus, r_minus)

    if (not has_ties) and n <= 25:
        max_sum = n * (n + 1) // 2
        t_int = int(round(t_stat))
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        cur_max = 0
        for r in range(1, n + 1):
            cur_max += r
            for s in range(cur_max, r - 1, -1):
                dp[s] += dp[s - r]
        tail_cnt = sum(dp[: min(t_int, max_sum) + 1])
        p = min(1.0, 2.0 * float(tail_cnt) / float(1 << n))
        return float(p)

    mn = n * (n + 1.0) * 0.25
    var = (n * (n + 1.0) * (2.0 * n + 1.0) / 24.0) - (tie_correction / 48.0)
    if var <= 1e-30:
        return 1.0
    z = (t_stat - mn) / math.sqrt(var)
    p = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return float(min(1.0, max(0.0, p)))


class _PureStudentTNamespace:
    @staticmethod
    def ppf(q: float, df: float) -> float:
        return _pure_student_t_ppf(q, df)

    @staticmethod
    def sf(x: float, df: float) -> float:
        return _pure_student_t_sf(x, df)


try:
    from scipy.stats import t as student_t
    from scipy.stats import wilcoxon as _scipy_wilcoxon
    _HAS_SCIPY = True
except ModuleNotFoundError:
    student_t = _PureStudentTNamespace()  # type: ignore[assignment]
    _scipy_wilcoxon = None
    _HAS_SCIPY = False

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter, _is_rms_norm, _norm_eps

try:
    from studies.clean_neuron_evolution.v5_physics.v5_2_e3_causal_transplants_clean import (
        build_exact_rollout_sequence,
        build_scored_cot_mask,
        deterministic_static_indices,
        deterministic_uniform_fp32,
        extract_post_rmsnorm_6scalars,
        pack_bool_mask_lastdim,
        unpack_bool_mask_lastdim,
    )
except ModuleNotFoundError as _v5_imp_err:
    if "scipy" not in str(_v5_imp_err):
        raise
    # Bit-for-bit identical pure-torch/numpy fallback when optional scipy is absent in .venv
    _SM64_C1 = -4658895280553007687
    _SM64_C2 = -7723592293110705685
    _SM64_G1 = -7046029254386353131
    _SM64_G2 = -3335678366873096957
    _MASK_RSH30 = (1 << 34) - 1
    _MASK_RSH27 = (1 << 37) - 1
    _MASK_RSH31 = (1 << 33) - 1
    _MASK_24 = (1 << 24) - 1

    def deterministic_uniform_fp32(
        problem_id: str,
        layer_idx: int,
        seed: int,
        seq_len: int,
        d_mlp: int,
        device: torch.device,
        token_offset: int = 0,
    ) -> torch.Tensor:
        digest = hashlib.sha256(f"{problem_id}|{int(layer_idx)}|{int(seed)}".encode("utf-8")).digest()
        k0 = int.from_bytes(digest[0:8], "little", signed=True)
        t_idx = torch.arange(token_offset, token_offset + int(seq_len), dtype=torch.int64, device=device).unsqueeze(1)
        j_idx = torch.arange(int(d_mlp), dtype=torch.int64, device=device).unsqueeze(0)
        z = (k0 + t_idx * _SM64_G1) + j_idx * _SM64_G2
        z = (z ^ ((z >> 30) & _MASK_RSH30)) * _SM64_C1
        z = (z ^ ((z >> 27) & _MASK_RSH27)) * _SM64_C2
        z = z ^ ((z >> 31) & _MASK_RSH31)
        return ((z >> 40) & _MASK_24).to(torch.float32) * (1.0 / 16777216.0)

    def deterministic_static_indices(d_mlp: int, k_select: int, layer_idx: int, seed: int) -> List[int]:
        digest = hashlib.sha256(f"static_rand|{int(layer_idx)}|{int(seed)}".encode("utf-8")).digest()
        rng_seed = int.from_bytes(digest[0:8], "little", signed=False)
        rng = np.random.default_rng(rng_seed)
        idx = np.sort(rng.choice(int(d_mlp), size=int(k_select), replace=False))
        return [int(i) for i in idx.tolist()]

    def pack_bool_mask_lastdim(mask_bool: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if mask_bool.dtype != torch.bool:
            mask_bool = mask_bool.to(torch.bool)
        d = int(mask_bool.shape[-1])
        pad = (-d) % 8
        if pad:
            mask_bool = F.pad(mask_bool, (0, pad), value=False)
        g = mask_bool.reshape(*mask_bool.shape[:-1], -1, 8).to(torch.uint8)
        packed = (
            g[..., 0] | (g[..., 1] << 1) | (g[..., 2] << 2) | (g[..., 3] << 3)
            | (g[..., 4] << 4) | (g[..., 5] << 5) | (g[..., 6] << 6) | (g[..., 7] << 7)
        )
        return packed.contiguous(), d

    def unpack_bool_mask_lastdim(packed: torch.Tensor, d: int) -> torch.Tensor:
        shifts = torch.arange(8, dtype=torch.uint8, device=packed.device)
        bits = ((packed.unsqueeze(-1) >> shifts) & 1).to(torch.bool)
        return bits.reshape(*packed.shape[:-1], -1)[..., : int(d)]

    def build_scored_cot_mask(seq_len: int, p_len: int, g_len: int, device: torch.device) -> torch.Tensor:
        if p_len < 1 or g_len < 1 or (p_len + g_len) != seq_len:
            raise ValueError(f"Invalid rollout lengths: seq_len={seq_len}, p_len={p_len}, g_len={g_len}")
        cm = torch.zeros(seq_len, dtype=torch.bool, device=device)
        cm[p_len - 1 : p_len + g_len - 1] = True
        return cm

    def extract_post_rmsnorm_6scalars(
        y: torch.Tensor,
        dy: torch.Tensor,
        gamma: Optional[torch.Tensor],
    ) -> Dict[str, np.ndarray]:
        y64 = y.detach().to(torch.float64)
        d64 = dy.detach().to(torch.float64)
        yy = y64.pow(2).sum(dim=-1)
        yd = (y64 * d64).sum(dim=-1)
        dd = d64.pow(2).sum(dim=-1)
        if gamma is not None:
            g64 = gamma.detach().to(device=y64.device, dtype=torch.float64)
            u = y64 * g64
            v = d64 * g64
            uu = u.pow(2).sum(dim=-1)
            uv = (u * v).sum(dim=-1)
            vv = v.pow(2).sum(dim=-1)
        else:
            uu, uv, vv = yy, yd, dd
        return {
            "yy": yy.cpu().numpy(),
            "yd": yd.cpu().numpy(),
            "dd": dd.cpu().numpy(),
            "uu": uu.cpu().numpy(),
            "uv": uv.cpu().numpy(),
            "vv": vv.cpu().numpy(),
        }

    def build_exact_rollout_sequence(rollout: Dict[str, Any]) -> Tuple[List[int], int, int]:
        p_ids = [int(t) for t in rollout["prompt_token_ids"]]
        g_ids = [int(t) for t in rollout["generated_token_ids"]]
        if len(p_ids) < 1:
            raise ValueError(f"Rollout {rollout.get('problem_id')} has empty prompt_token_ids")
        if len(g_ids) < 1:
            raise ValueError(f"Rollout {rollout.get('problem_id')} has empty generated_token_ids")
        return p_ids + g_ids, len(p_ids), len(g_ids)

from studies.clean_neuron_evolution.v6_physics.v6_common import (
    assert_parity_gate,
    atomic_write_json,
    classify_write_match_gate,
    compute_dependency_fingerprint,
    enforce_pure_fp32_no_tf32,
    generate_haar_orthogonal_fp64_to_fp32,
    get_core_scientific_helper_paths,
    get_git_provenance,
    kl_div_from_logits_fp64,
    load_verified_cache,
    paired_bootstrap_diff,
    post_rmsnorm_write_sq_from_6scalars,
    sha256_json_obj,
    solve_scale_nonmonotone,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCRIPT_VERSION = "v6_exp1_rev2"

_STUDY_ROOT = Path(__file__).resolve().parents[1]
_V5_2_E3_HELPER_PATH = _STUDY_ROOT / "v5_physics" / "v5_2_e3_causal_transplants_clean.py"
_LIB_SCHEMA_PATH = _STUDY_ROOT / "lib" / "schema.py"
_LIB_STATS_PATH = _STUDY_ROOT / "lib" / "stats.py"

BASE_REPO = "allenai/Olmo-3-1025-7B"
BASE_SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
RL_REPO = "allenai/Olmo-3.1-7B-RL-Zero-Math"
RL_SHA = "364820b002fc8e81d11a81c7fc9dd6b49c83cd05"

OFFICIAL_PAD_TOKEN_ID = 100277
Q_ZONE2 = 0.922

ROT_SEEDS_K5: Tuple[int, ...] = (101, 102, 103, 104, 105)
ROT_SEEDS_K3: Tuple[int, ...] = (101, 102, 103)
RAND_SEEDS_K3: Tuple[int, ...] = (42, 43, 44)

DEFAULT_V5_2_DIR = Path("studies/clean_neuron_evolution/results/v5_2")
DEFAULT_OUT_DIR = Path("studies/clean_neuron_evolution/results/v6/exp1")

ALL_BLOCKS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [V6-Exp1] {msg}", flush=True)


def cleanup_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_blocks_arg(raw_blocks: Sequence[str]) -> Set[int]:
    """Parse `--blocks` accepting `'all'`, comma-separated (`'0,1,4'`), or space-separated tokens."""
    tokens: List[str] = []
    for item in raw_blocks:
        for part in str(item).split(","):
            p = part.strip().lower()
            if p:
                tokens.append(p)
    if not tokens or "all" in tokens:
        return set(ALL_BLOCKS)
    out: Set[int] = set()
    for tok in tokens:
        b = int(tok)
        if b not in ALL_BLOCKS:
            raise ValueError(f"Invalid block index {b}; expected subset of {ALL_BLOCKS} or 'all'")
        out.add(b)
    return out


# ---------------------------------------------------------------------------
# 1. Dynamic Length-Sorted Right-Padded Batching & Pure-FP32 Backbone Forward
# ---------------------------------------------------------------------------

def build_length_sorted_batches(
    rollouts: Sequence[Dict[str, Any]],
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
) -> List[List[int]]:
    """Pack sequence indices sorted by length (descending) into right-padded batches.

    Guarantees:
      - Every batch satisfies `len(batch) <= max_bs`.
      - Whenever `len(batch) > 1`, `len(batch) * max_len_in_batch <= max_batch_tokens`.
      - Any single sequence longer than `max_batch_tokens` runs safely as a singleton batch.
    """
    n = len(rollouts)
    if n == 0:
        return []
    eff_max_bs = max(1, int(max_bs))
    eff_max_tok = max(1, int(max_batch_tokens))

    lengths = [
        len(r["prompt_token_ids"]) + len(r["generated_token_ids"])
        for r in rollouts
    ]
    if eff_max_bs == 1:
        return [[i] for i in range(n)]

    order = sorted(range(n), key=lambda i: (-lengths[i], i))
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max_len = 0
    for idx in order:
        L = lengths[idx]
        if not cur:
            cur = [idx]
            cur_max_len = L
            continue
        new_max = max(cur_max_len, L)
        if len(cur) + 1 <= eff_max_bs and (len(cur) + 1) * new_max <= eff_max_tok:
            cur.append(idx)
            cur_max_len = new_max
        else:
            batches.append(cur)
            cur = [idx]
            cur_max_len = L
    if cur:
        batches.append(cur)
    return batches


@dataclass
class CollatedBatch:
    seq_indices: List[int]
    problem_ids: List[str]
    seq_lens: List[int]
    p_lens: List[int]
    g_lens: List[int]
    input_ids: torch.Tensor       # [B, T_max] long
    attention_mask: torch.Tensor  # [B, T_max] long (1 valid, 0 right-pad)
    position_ids: torch.Tensor    # [B, T_max] long (0..T_max-1)
    valid_mask: torch.Tensor      # [B, T_max] bool
    cot_mask: torch.Tensor        # [B, T_max] bool (scored positions [p-1 .. p+g-2])


def collate_right_padded_batch(
    rollouts: Sequence[Dict[str, Any]],
    batch_indices: Sequence[int],
    pad_token_id: int,
    device: torch.device,
) -> CollatedBatch:
    """Build right-padded tensors and exact `valid_mask` / `cot_mask` for a batch of rollouts."""
    seqs: List[List[int]] = []
    p_lens: List[int] = []
    g_lens: List[int] = []
    pids: List[str] = []
    for idx in batch_indices:
        r = rollouts[idx]
        full_ids, p_len, g_len = build_exact_rollout_sequence(r)
        seqs.append(full_ids)
        p_lens.append(p_len)
        g_lens.append(g_len)
        pids.append(str(r["problem_id"]))

    bsz = len(seqs)
    seq_lens = [len(s) for s in seqs]
    t_max = max(seq_lens)

    input_ids = torch.full((bsz, t_max), int(pad_token_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, t_max), dtype=torch.long, device=device)
    valid_mask = torch.zeros((bsz, t_max), dtype=torch.bool, device=device)
    cot_mask = torch.zeros((bsz, t_max), dtype=torch.bool, device=device)

    for b, (s, L, p_len, g_len) in enumerate(zip(seqs, seq_lens, p_lens, g_lens)):
        input_ids[b, :L] = torch.tensor(s, dtype=torch.long, device=device)
        attention_mask[b, :L] = 1
        valid_mask[b, :L] = True
        cot_mask[b, p_len - 1 : p_len + g_len - 1] = True

    position_ids = torch.arange(t_max, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, t_max)
    return CollatedBatch(
        seq_indices=list(batch_indices),
        problem_ids=pids,
        seq_lens=seq_lens,
        p_lens=p_lens,
        g_lens=g_lens,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        valid_mask=valid_mask,
        cot_mask=cot_mask,
    )


@torch.inference_mode()
def extract_final_hidden_states_fp32(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run model backbone ONLY in FP32 with optional right-padded `attention_mask` & `position_ids`."""
    backbone = getattr(model, "model", None)
    if isinstance(backbone, nn.Module) and hasattr(model, "lm_head"):
        sig = inspect.signature(backbone.forward)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: Dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None and (has_varkw or "attention_mask" in params):
            kwargs["attention_mask"] = attention_mask
        if position_ids is not None and (has_varkw or "position_ids" in params):
            kwargs["position_ids"] = position_ids
        if has_varkw or "use_cache" in params:
            kwargs["use_cache"] = False
        out = backbone(**kwargs)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return h.to(torch.float32)
    raise TypeError(f"Model {type(model).__name__} must expose `.model` (nn.Module) and `.lm_head`")


@torch.inference_mode()
def chunked_lm_head_kl_fp64(
    h_rl_pred: torch.Tensor,
    h_arm_pred: torch.Tensor,
    rl_lm_head: nn.Module,
    arm_lm_head: nn.Module,
    chunk_size: int = 128,
    also_compute_fp32: bool = False,
) -> Tuple[float, float, int, Optional[float]]:
    """Compute exact `KL(P_rl || P_arm)` in FP64 via `kl_div_from_logits_fp64` in chunks.

    When `also_compute_fp32=True`, also accumulates legacy FP32 KL sum for the startup
    `|KL_fp64 - KL_fp32|` audit on `base`.
    """
    if h_rl_pred.shape != h_arm_pred.shape or h_rl_pred.ndim != 2:
        raise ValueError(f"Shape mismatch: {tuple(h_rl_pred.shape)} vs {tuple(h_arm_pred.shape)}")
    n_tok = int(h_rl_pred.shape[0])
    if n_tok == 0:
        return 0.0, 0.0, 0, (0.0 if also_compute_fp32 else None)

    rl_p = next(rl_lm_head.parameters())
    arm_p = next(arm_lm_head.parameters())
    kl_sum_64 = 0.0
    kl_sum_32 = 0.0
    max_logit_diff = 0.0

    step = max(1, int(chunk_size))
    for s0 in range(0, n_tok, step):
        s1 = min(n_tok, s0 + step)
        hr = h_rl_pred[s0:s1].to(device=rl_p.device, dtype=rl_p.dtype)
        ha = h_arm_pred[s0:s1].to(device=arm_p.device, dtype=arm_p.dtype)
        lr = rl_lm_head(hr).to(torch.float32)
        la = arm_lm_head(ha).to(device=lr.device, dtype=torch.float32)
        diff = float((lr - la).abs().max().item())
        if diff > max_logit_diff:
            max_logit_diff = diff
        kl64 = kl_div_from_logits_fp64(lr, la, chunk_size=step)
        kl_sum_64 += float(kl64.sum().item())
        if also_compute_fp32:
            lp32 = F.log_softmax(lr, dim=-1)
            lq32 = F.log_softmax(la, dim=-1)
            kl32 = (lp32.exp() * (lp32 - lq32)).sum(dim=-1).clamp_min(0.0)
            kl_sum_32 += float(kl32.sum().item())
        del hr, ha, lr, la, kl64

    return kl_sum_64, max_logit_diff, n_tok, (kl_sum_32 if also_compute_fp32 else None)


# ---------------------------------------------------------------------------
# 2. Frozen Clean-Base Support & Common Eligibility Cache (Codex P0-1)
# ---------------------------------------------------------------------------

class FrozenMaskSupportCache:
    """Bitpacked clean-Base mask support cache (in-memory or temp-disk spill).

    Stores per-sequence, per-layer bitpacked `[T, ceil(d_mlp/8)]` boolean masks
    (spilled to temp disk when large) while ALWAYS keeping compact `eligible_native`
    (`~7 MB` total for 128×32×1700) in RAM so non-native arms never touch disk!
    """

    def __init__(
        self,
        n_layers: int,
        d_mlp: int,
        spill_to_disk: bool = False,
        prefix: str = "v6_exp1_masks_",
    ) -> None:
        self.n_layers = int(n_layers)
        self.d_mlp = int(d_mlp)
        self._spill = bool(spill_to_disk)
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = (
            tempfile.TemporaryDirectory(prefix=prefix) if self._spill else None
        )
        self._mem: Dict[int, Dict[str, Any]] = {}
        self._paths: Dict[int, Path] = {}
        self._elig_mem: Dict[int, Dict[int, torch.Tensor]] = {}

    def put(self, seq_idx: int, payload: Dict[str, Any]) -> None:
        i = int(seq_idx)
        if "eligible_native" in payload:
            self._elig_mem[i] = payload["eligible_native"]
        if self._spill:
            assert self._tmp_dir is not None
            p = Path(self._tmp_dir.name) / f"seq_{i:05d}.pt"
            torch.save(payload, p)
            self._paths[i] = p
        else:
            self._mem[i] = payload

    def get(self, seq_idx: int) -> Dict[str, Any]:
        i = int(seq_idx)
        if self._spill:
            return torch.load(self._paths[i], map_location="cpu", weights_only=True)
        return self._mem[i]

    def get_eligible(self, seq_idx: int) -> Optional[Dict[int, torch.Tensor]]:
        return self._elig_mem.get(int(seq_idx))

    def __len__(self) -> int:
        return len(self._paths) if self._spill else len(self._mem)

    def close(self) -> None:
        self._mem.clear()
        self._paths.clear()
        self._elig_mem.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> "FrozenMaskSupportCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


@torch.inference_mode()
def capture_rl_hidden_states_fp32(
    rl_model: nn.Module,
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
) -> List[torch.Tensor]:
    """Capture exact FP32 RL hidden states at scored completion positions `[p-1 : p+g-1]`."""
    batches = build_length_sorted_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    h_out: List[Optional[torch.Tensor]] = [None] * len(rollouts)
    for b_idx in batches:
        cb = collate_right_padded_batch(rollouts, b_idx, pad_token_id=pad_token_id, device=device)
        h_all = extract_final_hidden_states_fp32(
            rl_model, cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids
        )
        for b, seq_i in enumerate(cb.seq_indices):
            p_len, g_len = cb.p_lens[b], cb.g_lens[b]
            h_pred = h_all[b, p_len - 1 : p_len + g_len - 1, :].detach().to("cpu", dtype=torch.float32).clone()
            assert h_pred.shape[0] == g_len
            h_out[seq_i] = h_pred
        del h_all
    assert all(x is not None for x in h_out)
    return [x for x in h_out if x is not None]


@torch.inference_mode()
def capture_clean_base_native_support_fp32(
    base_model: nn.Module,
    base_adapter: MLPAdapter,
    tau_map: Mapping[int, torch.Tensor],
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_ram_bytes: int = 2 * (1024 ** 3),
    capture_hidden: bool = True,
) -> Tuple[Optional[List[torch.Tensor]], FrozenMaskSupportCache, Dict[str, Any]]:
    """Run ONE unperturbed clean-Base batched pass capturing:
      1. `m_z1_orig_nat[seq][layer] = (|a_B| > tau_l)` (bitpacked, NEVER modified)
      2. Common clean-Base native eligibility map `eligible_native[seq][layer] = (k_orig <= d_mlp // 2)`
      3. Exact `frac_ineligible_cot` diagnostics and optional `base_h_pred_cpu`.
    """
    n_layers = base_adapter.n_layers
    d_mlp = base_adapter.d_mlp
    half_d = d_mlp // 2
    total_tokens = sum(len(r["prompt_token_ids"]) + len(r["generated_token_ids"]) for r in rollouts)
    est_bytes = total_tokens * n_layers * ((d_mlp + 7) // 8 + 1)
    spill = est_bytes > int(max_ram_bytes)

    cache = FrozenMaskSupportCache(
        n_layers=n_layers, d_mlp=d_mlp, spill_to_disk=spill, prefix="v6_exp1_nat_support_"
    )
    tau_dev = {l: tau_map[l].to(device=device, dtype=torch.float32) for l in range(n_layers)}

    h_out: Optional[List[Optional[torch.Tensor]]] = ([None] * len(rollouts)) if capture_hidden else None
    total_cot_layer_tokens = 0
    total_inelig_cot_layer_tokens = 0
    per_layer_inelig_cot = {l: 0 for l in range(n_layers)}
    per_layer_total_cot = {l: 0 for l in range(n_layers)}

    cur_batch: List[Optional[CollatedBatch]] = [None]
    batch_buf: Dict[int, Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = {}
    handles: List[Any] = []

    for l in range(n_layers):
        def _make_pre(lyr: int):
            def _pre(_mod, args):
                nonlocal total_cot_layer_tokens, total_inelig_cot_layer_tokens
                cb = cur_batch[0]
                assert cb is not None
                a_b = args[0].detach().to(torch.float32)  # [B, T_max, d_mlp]
                t_vec = tau_dev[lyr].unsqueeze(0)
                for b, seq_i in enumerate(cb.seq_indices):
                    L = cb.seq_lens[b]
                    a_seq = a_b[b, :L, :]
                    m_orig = a_seq.abs() > t_vec  # [L, d_mlp] bool
                    k_orig = m_orig.sum(dim=-1)   # [L]
                    elig = k_orig <= half_d       # [L] bool
                    cm_seq = cb.cot_mask[b, :L]
                    n_c = int(cm_seq.sum().item())
                    n_in = int(((~elig) & cm_seq).sum().item())
                    total_cot_layer_tokens += n_c
                    total_inelig_cot_layer_tokens += n_in
                    per_layer_total_cot[lyr] += n_c
                    per_layer_inelig_cot[lyr] += n_in

                    packed, _ = pack_bool_mask_lastdim(m_orig)
                    batch_buf[seq_i][lyr] = (packed.cpu(), elig.cpu())
            return _pre

        handles.append(base_adapter.layers[l].mlp.down_proj.register_forward_pre_hook(_make_pre(l)))

    batches = build_length_sorted_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    try:
        for b_idx in batches:
            cb = collate_right_padded_batch(rollouts, b_idx, pad_token_id=pad_token_id, device=device)
            cur_batch[0] = cb
            batch_buf.clear()
            for seq_i in cb.seq_indices:
                batch_buf[seq_i] = {}

            h_all = extract_final_hidden_states_fp32(
                base_model, cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids
            )
            for b, seq_i in enumerate(cb.seq_indices):
                p_len, g_len = cb.p_lens[b], cb.g_lens[b]
                if h_out is not None:
                    h_out[seq_i] = h_all[b, p_len - 1 : p_len + g_len - 1, :].detach().to("cpu", dtype=torch.float32).clone()
                m_dict = {l: batch_buf[seq_i][l][0] for l in range(n_layers)}
                e_dict = {l: batch_buf[seq_i][l][1] for l in range(n_layers)}
                cache.put(
                    seq_i,
                    {
                        "problem_id": cb.problem_ids[b],
                        "seq_len": int(cb.seq_lens[b]),
                        "d_mlp": int(d_mlp),
                        "m_z1_packed": m_dict,
                        "eligible_native": e_dict,
                    },
                )
            del h_all
            batch_buf.clear()
    except Exception:
        cache.close()
        raise
    finally:
        for h in handles:
            h.remove()
        tau_dev.clear()

    elig_stats = {
        "total_cot_layer_tokens": int(total_cot_layer_tokens),
        "total_ineligible_cot_layer_tokens": int(total_inelig_cot_layer_tokens),
        "frac_ineligible_cot": float(total_inelig_cot_layer_tokens / max(total_cot_layer_tokens, 1)),
        "per_layer_ineligible_cot": {str(l): int(per_layer_inelig_cot[l]) for l in range(n_layers)},
        "spilled_to_disk": bool(spill),
    }
    final_h = None if h_out is None else [x for x in h_out if x is not None]
    return final_h, cache, elig_stats


# ---------------------------------------------------------------------------
# 3. Exact Haar Rotated-Basis Pack, Dev Quantiles & Algebraic Identity Gates
# ---------------------------------------------------------------------------

def rotated_layer_seed(rot_seed: int, layer_idx: int) -> int:
    """Deterministic unique seed per `(rot_seed, layer_idx)` for Haar orthogonal draw."""
    return int(rot_seed) * 10007 + int(layer_idx) * 131 + 17


@dataclass
class RotatedSeedPack:
    seed: int
    d_ff: int
    n_layers: int
    Q: Dict[int, torch.Tensor]            # layer -> [d_ff, d_ff] fp32 on device
    W_d_B_tilde: Dict[int, torch.Tensor]  # layer -> [d_model, d_ff] fp32 on device (computed fp64->fp32)
    dW_d_tilde: Dict[int, torch.Tensor]   # layer -> [d_model, d_ff] fp32 on device (computed fp64->fp32)
    ortho_err_fp64_max: float
    ortho_err_fp32_max: float

    def free(self) -> None:
        self.Q.clear()
        self.W_d_B_tilde.clear()
        self.dW_d_tilde.clear()
        cleanup_gpu_memory()


@torch.inference_mode()
def build_rotated_seed_pack_fp32(
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    seed: int,
    device: torch.device,
) -> RotatedSeedPack:
    """Generate Haar `Q_l` (`fp64 -> fp32`) and precompute `W_d_B_tilde` & `dW_d_tilde` in `fp64 -> fp32`."""
    n_layers = base_adapter.n_layers
    d_ff = base_adapter.d_mlp
    Q_map: Dict[int, torch.Tensor] = {}
    WdB_tilde: Dict[int, torch.Tensor] = {}
    dWd_tilde: Dict[int, torch.Tensor] = {}
    max_err64 = 0.0
    max_err32 = 0.0

    for l in range(n_layers):
        l_seed = rotated_layer_seed(seed, l)
        q32, diag = generate_haar_orthogonal_fp64_to_fp32(d_ff, seed=l_seed, device=device)
        max_err64 = max(max_err64, float(diag["ortho_err_fp64"]))
        max_err32 = max(max_err32, float(diag["ortho_err_fp32"]))

        wd_b = base_adapter.layers[l].mlp.down_proj.weight.detach().to(device=device, dtype=torch.float64)
        wd_r = rl_adapter.layers[l].mlp.down_proj.weight.detach().to(device=device, dtype=torch.float64)
        q64_t = q32.to(torch.float64).T
        wb_t = (wd_b @ q64_t).to(torch.float32)
        dw_t = ((wd_r - wd_b) @ q64_t).to(torch.float32)
        del wd_b, wd_r, q64_t

        Q_map[l] = q32
        WdB_tilde[l] = wb_t
        dWd_tilde[l] = dw_t

    return RotatedSeedPack(
        seed=int(seed),
        d_ff=int(d_ff),
        n_layers=int(n_layers),
        Q=Q_map,
        W_d_B_tilde=WdB_tilde,
        dW_d_tilde=dWd_tilde,
        ortho_err_fp64_max=max_err64,
        ortho_err_fp32_max=max_err32,
    )


@torch.inference_mode()
def calibrate_rotated_dev_tau_fp32(
    base_model: nn.Module,
    base_adapter: MLPAdapter,
    rot_pack: RotatedSeedPack,
    dev_rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    q_zone2: float = Q_ZONE2,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_buffer_bytes: int = 4 * (1024 ** 3),
) -> Dict[int, torch.Tensor]:
    """Calibrate per-rotated-coordinate `tau_tilde[l]` strictly from unperturbed clean Base
    `|a_B @ Q_l.T|` on `dev_rollouts` scored CoT tokens (`q = 0.922`)."""
    n_layers = base_adapter.n_layers
    d_ff = base_adapter.d_mlp
    total_dev_cot = sum(len(r["generated_token_ids"]) for r in dev_rollouts)
    bytes_per_layer = max(1, total_dev_cot * d_ff * 4)
    layer_chunk = max(1, min(n_layers, int(max_buffer_bytes // bytes_per_layer)))
    batches = build_length_sorted_batches(dev_rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)

    tau_tilde: Dict[int, torch.Tensor] = {}
    for l_start in range(0, n_layers, layer_chunk):
        l_end = min(n_layers, l_start + layer_chunk)
        chunk_layers = list(range(l_start, l_end))
        bufs: Dict[int, List[torch.Tensor]] = {l: [] for l in chunk_layers}
        cur_cb: List[Optional[CollatedBatch]] = [None]
        handles: List[Any] = []

        for l in chunk_layers:
            def _make_pre(lyr: int):
                q_l = rot_pack.Q[lyr]
                def _pre(_mod, args):
                    cb = cur_cb[0]
                    assert cb is not None
                    a_b = args[0].detach().to(torch.float32)  # [B, T_max, d_ff]
                    a_cot = a_b[cb.cot_mask]                  # [N_cot_batch, d_ff]
                    if a_cot.shape[0] > 0:
                        a_rot = F.linear(a_cot, q_l)          # a_cot @ Q_l.T
                        bufs[lyr].append(a_rot.abs().detach().to("cpu", dtype=torch.float32))
                return _pre
            handles.append(base_adapter.layers[l].mlp.down_proj.register_forward_pre_hook(_make_pre(l)))

        try:
            for b_idx in batches:
                cb = collate_right_padded_batch(dev_rollouts, b_idx, pad_token_id=pad_token_id, device=device)
                cur_cb[0] = cb
                _ = extract_final_hidden_states_fp32(
                    base_model, cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids
                )
        finally:
            for h in handles:
                h.remove()

        for l in chunk_layers:
            abs_all = torch.cat(bufs[l], dim=0).to(device=device, dtype=torch.float32)
            n_tok = int(abs_all.shape[0])
            k_q = max(1, min(n_tok, int(math.floor(float(q_zone2) * n_tok))))
            tau_l = torch.kthvalue(abs_all, k=k_q, dim=0).values.detach().cpu()
            tau_tilde[l] = tau_l
            bufs[l].clear()
            del abs_all

    return tau_tilde


@torch.inference_mode()
def capture_clean_base_rotated_support_fp32(
    base_model: nn.Module,
    base_adapter: MLPAdapter,
    rot_pack: RotatedSeedPack,
    tau_tilde: Mapping[int, torch.Tensor],
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    max_ram_bytes: int = 2 * (1024 ** 3),
) -> FrozenMaskSupportCache:
    """Capture frozen clean-Base rotated Zone-1 masks `|a_B @ Q_l.T| > tau_tilde[l]` (bitpacked)."""
    n_layers = base_adapter.n_layers
    d_ff = base_adapter.d_mlp
    total_tokens = sum(len(r["prompt_token_ids"]) + len(r["generated_token_ids"]) for r in rollouts)
    est_bytes = total_tokens * n_layers * ((d_ff + 7) // 8)
    spill = est_bytes > int(max_ram_bytes)

    cache = FrozenMaskSupportCache(
        n_layers=n_layers, d_mlp=d_ff, spill_to_disk=spill, prefix=f"v6_exp1_rot_s{rot_pack.seed}_"
    )
    tau_dev = {l: tau_tilde[l].to(device=device, dtype=torch.float32) for l in range(n_layers)}
    cur_cb: List[Optional[CollatedBatch]] = [None]
    batch_buf: Dict[int, Dict[int, torch.Tensor]] = {}
    handles: List[Any] = []

    for l in range(n_layers):
        def _make_pre(lyr: int):
            q_l = rot_pack.Q[lyr]
            t_vec = tau_dev[lyr].unsqueeze(0)
            def _pre(_mod, args):
                cb = cur_cb[0]
                assert cb is not None
                a_b = args[0].detach().to(torch.float32)
                for b, seq_i in enumerate(cb.seq_indices):
                    L = cb.seq_lens[b]
                    a_rot = F.linear(a_b[b, :L, :], q_l)
                    m_rot = a_rot.abs() > t_vec
                    packed, _ = pack_bool_mask_lastdim(m_rot)
                    batch_buf[seq_i][lyr] = packed.cpu()
            return _pre
        handles.append(base_adapter.layers[l].mlp.down_proj.register_forward_pre_hook(_make_pre(l)))

    batches = build_length_sorted_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    try:
        for b_idx in batches:
            cb = collate_right_padded_batch(rollouts, b_idx, pad_token_id=pad_token_id, device=device)
            cur_cb[0] = cb
            batch_buf.clear()
            for seq_i in cb.seq_indices:
                batch_buf[seq_i] = {}
            _ = extract_final_hidden_states_fp32(
                base_model, cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids
            )
            for b, seq_i in enumerate(cb.seq_indices):
                cache.put(
                    seq_i,
                    {
                        "problem_id": cb.problem_ids[b],
                        "seq_len": int(cb.seq_lens[b]),
                        "d_mlp": int(d_ff),
                        "m_z1_rot_packed": {l: batch_buf[seq_i][l] for l in range(n_layers)},
                    },
                )
            batch_buf.clear()
    except Exception:
        cache.close()
        raise
    finally:
        for h in handles:
            h.remove()
        tau_dev.clear()

    return cache


def compute_rotated_dy_components(
    a_b: torch.Tensor,
    a_r: torch.Tensor,
    mask_tilde: torch.Tensor,
    Q_l: torch.Tensor,
    W_d_B_tilde: torch.Tensor,
    dW_d_tilde: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact rotated-basis SwiGLU component deltas `(dy_act, dy_down)`.

    Equations:
      `a_B_tilde = a_B @ Q_l.T`, `a_R_tilde = a_R @ Q_l.T`
      `dy_act  = (M_tilde * (a_R_tilde - a_B_tilde)) @ W_d_B_tilde.T`
      `dy_down = (M_tilde * a_R_tilde) @ dW_d_tilde.T`
    """
    a_b_tilde = F.linear(a_b, Q_l)
    a_r_tilde = F.linear(a_r, Q_l)
    m_f = mask_tilde.to(dtype=torch.float32)
    dy_act = F.linear(m_f * (a_r_tilde - a_b_tilde), W_d_B_tilde)
    dy_down = F.linear(m_f * a_r_tilde, dW_d_tilde)
    return dy_act, dy_down


@torch.inference_mode()
def verify_rotated_algebraic_identity_gates_fp32(
    base_model: nn.Module,
    rl_model: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    rot_pack: RotatedSeedPack,
    tau_tilde: Mapping[int, torch.Tensor],
    rollouts: Sequence[Dict[str, Any]],
    rl_h_pred_cpu: Sequence[torch.Tensor],
    device: torch.device,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    kl_chunk_size: int = 128,
    rel_tol: float = 5e-4,
    kl_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Mandatory startup algebraic identity gates for the rotated-basis operator:
      1. `M_tilde = I`: `||dy_rot(I) - dy_full||_inf / ||dy_full||_inf < 5e-4` (with Frobenius
         relative error logged alongside; accounts for `sqrt(d_ff) * eps_fp32` on `d_ff=11008`
         when `||dW|| << ||W||`) AND `|KL_rot(I) - KL_full| < 1e-6`.
      2. `M_tilde = 0`: `||dy_rot(0)||_inf == 0.0`.
      3. Partition additivity: `||dy_rot(M) + dy_rot(I - M) - dy_full||_inf / ||dy_full||_inf < 5e-4`.
    """
    sub_n = min(2, len(rollouts))
    sub_rollouts = list(rollouts[:sub_n])
    sub_rl_h = list(rl_h_pred_cpu[:sub_n])
    n_layers = base_adapter.n_layers

    # 1. Layerwise algebraic checks on unperturbed Base inputs across ALL layers
    max_rel_id = 0.0
    max_rel_frob_id = 0.0
    max_abs_zero = 0.0
    max_rel_part = 0.0

    handles: List[Any] = []
    tau_dev = {l: tau_tilde[l].to(device=device, dtype=torch.float32) for l in range(n_layers)}

    for l in range(n_layers):
        def _make_check(lyr: int):
            mb = base_adapter.layers[lyr].mlp
            mr = rl_adapter.layers[lyr].mlp
            q_l = rot_pack.Q[lyr]
            wb_t = rot_pack.W_d_B_tilde[lyr]
            dw_t = rot_pack.dW_d_tilde[lyr]
            tl = tau_dev[lyr]

            def _hook(_mod, args, y_nat):
                nonlocal max_rel_id, max_rel_frob_id, max_abs_zero, max_rel_part
                x = args[0].detach().to(torch.float32)
                wg_b = mb.gate_proj.weight.detach().to(torch.float32)
                wu_b = mb.up_proj.weight.detach().to(torch.float32)
                wd_b = mb.down_proj.weight.detach().to(torch.float32)
                wg_r = mr.gate_proj.weight.detach().to(device=x.device, dtype=torch.float32)
                wu_r = mr.up_proj.weight.detach().to(device=x.device, dtype=torch.float32)
                wd_r = mr.down_proj.weight.detach().to(device=x.device, dtype=torch.float32)

                a_b = F.silu(F.linear(x, wg_b)) * F.linear(x, wu_b)
                a_r = F.silu(F.linear(x, wg_r)) * F.linear(x, wu_r)
                dy_full = F.linear(a_r - a_b, wd_b) + F.linear(a_r, wd_r - wd_b)
                denom = max(float(dy_full.abs().max().item()), 1e-12)
                denom_frob = max(float(dy_full.to(torch.float64).norm().item()), 1e-12)

                ones = torch.ones_like(a_b)
                zeros = torch.zeros_like(a_b)
                a_b_tilde = F.linear(a_b, q_l)
                m_rot = (a_b_tilde.abs() > tl.unsqueeze(0).unsqueeze(0)).to(torch.float32)
                m_comp = 1.0 - m_rot

                dy_act_1, dy_down_1 = compute_rotated_dy_components(a_b, a_r, ones, q_l, wb_t, dw_t)
                dy_rot_1 = dy_act_1 + dy_down_1
                rel_1 = float((dy_rot_1 - dy_full).abs().max().item()) / denom
                rel_frob_1 = float((dy_rot_1 - dy_full).to(torch.float64).norm().item()) / denom_frob
                max_rel_id = max(max_rel_id, rel_1)
                max_rel_frob_id = max(max_rel_frob_id, rel_frob_1)

                dy_act_0, dy_down_0 = compute_rotated_dy_components(a_b, a_r, zeros, q_l, wb_t, dw_t)
                abs_0 = float((dy_act_0 + dy_down_0).abs().max().item())
                max_abs_zero = max(max_abs_zero, abs_0)

                da_m, dd_m = compute_rotated_dy_components(a_b, a_r, m_rot, q_l, wb_t, dw_t)
                da_c, dd_c = compute_rotated_dy_components(a_b, a_r, m_comp, q_l, wb_t, dw_t)
                rel_p = float(((da_m + dd_m) + (da_c + dd_c) - dy_full).abs().max().item()) / denom
                max_rel_part = max(max_rel_part, rel_p)

            return _hook

        handles.append(base_adapter.layers[l].mlp.register_forward_hook(_make_check(l)))

    try:
        for r in sub_rollouts:
            full_ids, _, _ = build_exact_rollout_sequence(r)
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            _ = extract_final_hidden_states_fp32(base_model, inp)
    finally:
        for h in handles:
            h.remove()
        tau_dev.clear()

    # 2. End-to-end KL gate: |KL_rot(I) - KL_full| < 1e-6
    ctx_full = V6MLPInterventionContext(
        base_adapter=base_adapter,
        rl_adapter=rl_adapter,
        arm_kind="full_mlp_outscale",
        log_perturbations=False,
    )
    with ctx_full:
        res_full = evaluate_arm_kl_fp64(
            base_model=base_model,
            rl_lm_head=rl_model.lm_head,
            rl_h_pred_cpu=sub_rl_h,
            rollouts=sub_rollouts,
            device=device,
            hook_ctx=ctx_full,
            pad_token_id=pad_token_id,
            max_batch_tokens=8192,
            max_bs=1,
            kl_chunk_size=kl_chunk_size,
        )

    ctx_rot_id = V6MLPInterventionContext(
        base_adapter=base_adapter,
        rl_adapter=rl_adapter,
        arm_kind="rotated_identity",
        rot_pack=rot_pack,
        log_perturbations=False,
    )
    with ctx_rot_id:
        res_rot_id = evaluate_arm_kl_fp64(
            base_model=base_model,
            rl_lm_head=rl_model.lm_head,
            rl_h_pred_cpu=sub_rl_h,
            rollouts=sub_rollouts,
            device=device,
            hook_ctx=ctx_rot_id,
            pad_token_id=pad_token_id,
            max_batch_tokens=8192,
            max_bs=1,
            kl_chunk_size=kl_chunk_size,
        )

    kl_diff = abs(float(res_rot_id["macro_kl"]) - float(res_full["macro_kl"]))
    max_seq_kl_diff = float(
        np.max(np.abs(np.asarray(res_rot_id["kl_per_seq"]) - np.asarray(res_full["kl_per_seq"])))
    )

    report = {
        "seed": int(rot_pack.seed),
        "n_check_seqs": int(sub_n),
        "ortho_err_fp64_max": float(rot_pack.ortho_err_fp64_max),
        "ortho_err_fp32_max": float(rot_pack.ortho_err_fp32_max),
        "identity_M1_max_rel_inf": float(max_rel_id),
        "identity_M1_max_rel_frob": float(max_rel_frob_id),
        "identity_M1_kl_macro_diff": float(kl_diff),
        "identity_M1_kl_max_seq_diff": float(max_seq_kl_diff),
        "zero_M0_max_abs_inf": float(max_abs_zero),
        "partition_additivity_max_rel_inf": float(max_rel_part),
        "passed": bool(
            (max_rel_id < rel_tol)
            and (max_seq_kl_diff < kl_tol)
            and (kl_diff < kl_tol)
            and (max_abs_zero == 0.0)
            and (max_rel_part < rel_tol)
        ),
    }
    assert max_rel_id < rel_tol, f"Rotated M=I layer gate FAILED: {max_rel_id:.3e} >= {rel_tol}"
    assert max_seq_kl_diff < kl_tol and kl_diff < kl_tol, (
        f"Rotated M=I KL gate FAILED: macro_diff={kl_diff:.3e}, max_seq={max_seq_kl_diff:.3e} >= {kl_tol}"
    )
    assert max_abs_zero == 0.0, f"Rotated M=0 gate FAILED: {max_abs_zero:.3e} != 0.0"
    assert max_rel_part < rel_tol, f"Rotated partition additivity gate FAILED: {max_rel_part:.3e} >= {rel_tol}"
    return report


# ---------------------------------------------------------------------------
# 4. Unified Pure-FP32 Batched MLP Intervention Context
# ---------------------------------------------------------------------------

def _select_variable_topk_2d(scores: torch.Tensor, k_eff: torch.Tensor) -> torch.Tensor:
    """Exact per-row top-k_eff[t] binary float32 mask over `[T, D]` scores."""
    mask = torch.zeros_like(scores, dtype=torch.float32)
    if scores.shape[0] == 0:
        return mask
    k_max = int(k_eff.max().item())
    if k_max <= 0:
        return mask
    _, top_idx = torch.topk(scores, k=k_max, dim=-1, largest=True, sorted=True)
    ranks = torch.arange(k_max, device=scores.device, dtype=torch.long).unsqueeze(0)
    keep = (ranks < k_eff.to(torch.long).unsqueeze(-1)).to(torch.float32)
    mask.scatter_(-1, top_idx, keep)
    return mask


class V6MLPInterventionContext:
    """Unified pure-FP32 batched MLP hook engine for ALL 6 V6-Exp1 blocks.

    Guarantees:
      - Exact batching parity (`bs=1` == dynamic right-padded `bs<=8`): per-sequence RNG,
        per-sequence frozen masks, exact `valid_mask` / `cot_mask` masking via `torch.where`.
      - Common clean-Base eligibility `eligible_native` enforced identically on ALL Policy-1
        masked arms (`policy == "symmetric_exclusion"`), hard-asserting
        `total_mask_ones_on_ineligible_cot == 0` and (for Zone-2 arms)
        `total_overlap_with_orig_z1_cot == 0`.
      - Exact sparse-slice static hook (`arm_kind == "static_sparse"`) with reference
        `static_full` mode for unit-test parity verification.
      - Exact nonlinear SwiGLU weight interpolation (`arm_kind == "full_mlp_wtinterp"`).
      - Exact rotated-basis operator (`rotated_zone1`, `rotated_rand7.8`, `rotated_identity`)
        with independent `(s_act_l, s_down_l)` for 2-scale component matching.
      - Exact `completion_only=True` leaving prompt logits `[0..p-2]` bit-identical (`0.0` diff).
      - Logs BOTH SwiGLU component writes (`W_B P Δa` and `ΔW_d P a_R`, plus cosine & sum norm)
        and post-RMSNorm residual writes strictly in `fp64`.
      - Optional `collect_6scalars=True` mode (unperturbed pass) for Stage-1 dev calibration.
    """

    def __init__(
        self,
        base_adapter: MLPAdapter,
        rl_adapter: MLPAdapter,
        arm_kind: str,
        policy: Optional[str] = None,
        s_act_map: Optional[Mapping[int, float]] = None,
        s_down_map: Optional[Mapping[int, float]] = None,
        alpha_scalar: float = 1.0,
        seed: int = 42,
        static_indices_map: Optional[Mapping[int, Sequence[int]]] = None,
        rot_pack: Optional[RotatedSeedPack] = None,
        completion_only: bool = False,
        log_perturbations: bool = True,
        collect_6scalars: bool = False,
        apply_perturbation: bool = True,
    ) -> None:
        self.base_adapter = base_adapter
        self.rl_adapter = rl_adapter
        self.arm_kind = str(arm_kind)
        self.policy = policy
        self.n_layers = base_adapter.n_layers
        self.d_mlp = base_adapter.d_mlp
        self.d_model = base_adapter.d_model
        self.seed = int(seed)
        self.rot_pack = rot_pack
        self.completion_only = bool(completion_only)
        self.log_perturbations = bool(log_perturbations)
        self.collect_6scalars = bool(collect_6scalars)
        self.apply_perturbation = bool(apply_perturbation)

        self.s_act: Dict[int, float] = {
            l: float(s_act_map[l]) if (s_act_map is not None and l in s_act_map) else float(alpha_scalar)
            for l in range(self.n_layers)
        }
        self.s_down: Dict[int, float] = {
            l: float(s_down_map[l]) if (s_down_map is not None and l in s_down_map) else float(alpha_scalar)
            for l in range(self.n_layers)
        }
        self.alpha_scalar = float(alpha_scalar)

        self.static_indices: Dict[int, List[int]] = {}
        if static_indices_map is not None:
            for l, idxs in static_indices_map.items():
                self.static_indices[int(l)] = [int(i) for i in idxs]

        self._handles: List[Any] = []
        self._sub_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._sparse_slices: Dict[int, Dict[str, torch.Tensor]] = {}
        self._static_mask_1d: Dict[int, torch.Tensor] = {}

        # Current batch context
        self._cb: Optional[CollatedBatch] = None
        self._batch_nat_support: Optional[List[Dict[str, Any]]] = None
        self._batch_elig_native: Optional[List[Optional[Dict[int, torch.Tensor]]]] = None
        self._batch_rot_support: Optional[List[Dict[str, Any]]] = None

        # FP64 accumulators over scored CoT tokens
        self._cot_tokens: Dict[int, int] = {}
        self._pre_sq_sum: Dict[int, float] = {}
        self._post_sq_sum: Dict[int, float] = {}
        self._act_sq_sum: Dict[int, float] = {}
        self._down_sq_sum: Dict[int, float] = {}
        self._act_down_dot_sum: Dict[int, float] = {}
        self._act_down_cos_tok_sum: Dict[int, float] = {}
        self._act_down_cos_tok_cnt: Dict[int, int] = {}
        self._inelig_cot: Dict[int, int] = {}
        self._ones_on_inelig_cot: Dict[int, int] = {}
        self._inelig_pre_sq_sum: Dict[int, float] = {}
        self._inelig_post_sq_sum: Dict[int, float] = {}
        self._ov_orig_z1_cot: Dict[int, int] = {}
        self._mask_ones_cot: Dict[int, int] = {}
        self._mask_total_cot: Dict[int, int] = {}

        # 6-scalar buffers for Stage-1 dev calibration
        self._scalar_chunks: Dict[int, List[Dict[str, np.ndarray]]] = {}
        self._norm_meta: Dict[int, Dict[str, Any]] = {}
        self.reset_logs()

    def reset_logs(self) -> None:
        for l in range(self.n_layers):
            self._cot_tokens[l] = 0
            self._pre_sq_sum[l] = 0.0
            self._post_sq_sum[l] = 0.0
            self._act_sq_sum[l] = 0.0
            self._down_sq_sum[l] = 0.0
            self._act_down_dot_sum[l] = 0.0
            self._act_down_cos_tok_sum[l] = 0.0
            self._act_down_cos_tok_cnt[l] = 0
            self._inelig_cot[l] = 0
            self._ones_on_inelig_cot[l] = 0
            self._inelig_pre_sq_sum[l] = 0.0
            self._inelig_post_sq_sum[l] = 0.0
            self._ov_orig_z1_cot[l] = 0
            self._mask_ones_cot[l] = 0
            self._mask_total_cot[l] = 0
            self._scalar_chunks[l] = []

    def set_batch_context(
        self,
        cb: CollatedBatch,
        nat_support_cache: Optional[FrozenMaskSupportCache] = None,
        rot_support_cache: Optional[FrozenMaskSupportCache] = None,
    ) -> None:
        self._cb = cb
        need_nat_masks = self.arm_kind in ("zone1", "zone2_all", "random_92.2", "native_rand7.8")
        if nat_support_cache is not None:
            self._batch_elig_native = [nat_support_cache.get_eligible(i) for i in cb.seq_indices]
            self._batch_nat_support = (
                [nat_support_cache.get(i) for i in cb.seq_indices]
                if need_nat_masks
                else None
            )
        else:
            self._batch_elig_native = None
            self._batch_nat_support = None
        self._batch_rot_support = (
            [rot_support_cache.get(i) for i in cb.seq_indices]
            if (rot_support_cache is not None and self.arm_kind in ("rotated_zone1", "rotated_rand7.8"))
            else None
        )

    def get_merged_6scalars(self) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, Any]]]:
        merged: Dict[int, Dict[str, np.ndarray]] = {}
        for l in range(self.n_layers):
            chunks = self._scalar_chunks[l]
            merged[l] = {
                fld: np.concatenate([c[fld] for c in chunks]) if chunks else np.zeros(0, dtype=np.float64)
                for fld in ("yy", "yd", "dd", "uu", "uv", "vv")
            }
        return merged, dict(self._norm_meta)

    def get_perturbation_summary(self) -> Dict[str, Any]:
        per_layer: Dict[str, Dict[str, Any]] = {}
        post_rms_list: List[float] = []
        pre_rms_list: List[float] = []
        act_rms_list: List[float] = []
        down_rms_list: List[float] = []
        cos_global_list: List[float] = []
        dens_list: List[float] = []

        tot_inelig = 0
        tot_ones_inelig = 0
        tot_inelig_pre_sq = 0.0
        tot_inelig_post_sq = 0.0
        tot_ov_z1 = 0
        tot_mask_ones = 0
        tot_mask_total = 0
        tot_cot_layer = 0

        for l in range(self.n_layers):
            n_c = max(1, self._cot_tokens[l])
            pre_rms = math.sqrt(max(0.0, self._pre_sq_sum[l]) / n_c)
            post_rms = math.sqrt(max(0.0, self._post_sq_sum[l]) / n_c)
            act_rms = math.sqrt(max(0.0, self._act_sq_sum[l]) / n_c)
            down_rms = math.sqrt(max(0.0, self._down_sq_sum[l]) / n_c)
            denom_cos = math.sqrt(max(0.0, self._act_sq_sum[l]) * max(0.0, self._down_sq_sum[l]))
            cos_glob = float(self._act_down_dot_sum[l] / denom_cos) if denom_cos > 1e-30 else 0.0
            cos_mean = (
                float(self._act_down_cos_tok_sum[l] / self._act_down_cos_tok_cnt[l])
                if self._act_down_cos_tok_cnt[l] > 0
                else 0.0
            )
            dens = float(self._mask_ones_cot[l]) / max(1, self._mask_total_cot[l])

            inelig_pre_e = float(self._inelig_pre_sq_sum[l])
            inelig_post_e = float(self._inelig_post_sq_sum[l])
            per_layer[str(l)] = {
                "n_cot_tokens": int(self._cot_tokens[l]),
                "post_rmsnorm_write_rms": float(post_rms),
                "pre_norm_dy_rms": float(pre_rms),
                "dy_act_rms": float(act_rms),
                "dy_down_rms": float(down_rms),
                "dy_sum_rms": float(pre_rms),
                "dy_down_over_dy_act_rms": float(down_rms / max(act_rms, 1e-30)) if act_rms > 0.0 else 0.0,
                "dy_act_down_cosine_global": float(cos_glob),
                "dy_act_down_cosine_mean": float(cos_mean),
                "realized_mask_density_cot": float(dens),
                "ineligible_cot_tokens": int(self._inelig_cot[l]),
                "mask_ones_on_ineligible_cot": int(self._ones_on_inelig_cot[l]),
                "ineligible_pre_write_energy_cot": inelig_pre_e,
                "ineligible_post_write_energy_cot": inelig_post_e,
                "ineligible_write_energy_cot": float(inelig_pre_e + inelig_post_e),
                "overlap_with_orig_z1_cot": int(self._ov_orig_z1_cot[l]),
            }
            post_rms_list.append(post_rms)
            pre_rms_list.append(pre_rms)
            act_rms_list.append(act_rms)
            down_rms_list.append(down_rms)
            cos_global_list.append(cos_glob)
            dens_list.append(dens)

            tot_inelig += self._inelig_cot[l]
            tot_ones_inelig += self._ones_on_inelig_cot[l]
            tot_inelig_pre_sq += inelig_pre_e
            tot_inelig_post_sq += inelig_post_e
            tot_ov_z1 += self._ov_orig_z1_cot[l]
            tot_mask_ones += self._mask_ones_cot[l]
            tot_mask_total += self._mask_total_cot[l]
            tot_cot_layer += self._cot_tokens[l]

        tot_inelig_write_energy = float(tot_inelig_pre_sq + tot_inelig_post_sq)

        # Enforce hard invariants!
        if self.policy == "symmetric_exclusion":
            assert tot_ones_inelig == 0, (
                f"Policy-1 symmetric_exclusion VIOLATED in {self.arm_kind}: "
                f"total_mask_ones_on_ineligible_cot={tot_ones_inelig}"
            )
            assert tot_inelig_write_energy == 0.0, (
                f"Policy-1 symmetric_exclusion VIOLATED in {self.arm_kind}: "
                f"total_ineligible_write_energy={tot_inelig_write_energy:.6e} "
                f"(pre={tot_inelig_pre_sq:.6e}, post={tot_inelig_post_sq:.6e})"
            )
        if self.arm_kind == "zone2_all":
            assert tot_ov_z1 == 0, (
                f"Zone-2 zero-overlap VIOLATED in {self.arm_kind}: "
                f"total_overlap_with_orig_z1_cot={tot_ov_z1}"
            )

        return {
            "macro_post_rmsnorm_write_rms": float(np.mean(post_rms_list)),
            "macro_pre_norm_dy_rms": float(np.mean(pre_rms_list)),
            "macro_dy_act_rms": float(np.mean(act_rms_list)),
            "macro_dy_down_rms": float(np.mean(down_rms_list)),
            "macro_dy_sum_rms": float(np.mean(pre_rms_list)),
            "macro_dy_down_over_dy_act_rms": float(np.mean(down_rms_list) / max(float(np.mean(act_rms_list)), 1e-30))
            if float(np.mean(act_rms_list)) > 0.0
            else 0.0,
            "macro_dy_act_down_cosine_global": float(np.mean(cos_global_list)),
            "per_layer_post_rmsnorm_write_rms": {str(l): float(post_rms_list[l]) for l in range(self.n_layers)},
            "per_layer_dy_act_rms": {str(l): float(act_rms_list[l]) for l in range(self.n_layers)},
            "per_layer_dy_down_rms": {str(l): float(down_rms_list[l]) for l in range(self.n_layers)},
            "mean_mask_density_cot": float(tot_mask_ones / max(tot_mask_total, 1)),
            "total_cot_layer_tokens": int(tot_cot_layer),
            "total_ineligible_cot_layer_tokens": int(tot_inelig),
            "frac_ineligible_cot": float(tot_inelig / max(tot_cot_layer, 1)),
            "total_mask_ones_on_ineligible_cot": int(tot_ones_inelig),
            "total_ineligible_pre_write_energy": float(tot_inelig_pre_sq),
            "total_ineligible_post_write_energy": float(tot_inelig_post_sq),
            "total_ineligible_write_energy": tot_inelig_write_energy,
            "total_overlap_with_orig_z1_cot": int(tot_ov_z1),
            "total_mask_ones_cot": int(tot_mask_ones),
            "per_layer": per_layer,
        }

    def __enter__(self) -> "V6MLPInterventionContext":
        self.reset_logs()
        self._sub_cache = {l: {} for l in range(self.n_layers)}
        self._sparse_slices.clear()
        self._static_mask_1d.clear()

        for l in range(self.n_layers):
            layer_mod = self.base_adapter.layers[l]
            mlp_b = layer_mod.mlp
            mlp_r = self.rl_adapter.layers[l].mlp
            post_norm = getattr(layer_mod, "post_feedforward_layernorm", None)
            if post_norm is not None and _is_rms_norm(post_norm):
                self._norm_meta[l] = {
                    "is_identity": False,
                    "eps": float(_norm_eps(post_norm)),
                    "gamma": getattr(post_norm, "weight", None),
                    "mod": post_norm,
                }
            else:
                self._norm_meta[l] = {"is_identity": True, "eps": 0.0, "gamma": None, "mod": post_norm}

            # Pre-extract sparse static slices if static_sparse / static_full
            if self.arm_kind == "static_sparse":
                idxs = self.static_indices[l]
                dev = mlp_b.down_proj.weight.device
                idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                wg_r = mlp_r.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                wu_r = mlp_r.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                wd_b = mlp_b.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                wd_r = mlp_r.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                self._sparse_slices[l] = {
                    "idx": idx_t,
                    "wg_r_s": wg_r[idx_t, :].contiguous(),
                    "wu_r_s": wu_r[idx_t, :].contiguous(),
                    "wd_b_s": wd_b[:, idx_t].contiguous(),
                    "dwd_s": (wd_r[:, idx_t] - wd_b[:, idx_t]).contiguous(),
                }
            elif self.arm_kind == "static_full":
                idxs = self.static_indices[l]
                dev = mlp_b.down_proj.weight.device
                m1d = torch.zeros(self.d_mlp, dtype=torch.float32, device=dev)
                m1d[idxs] = 1.0
                self._static_mask_1d[l] = m1d

            if self.arm_kind == "base":
                continue

            # Capture native g_b, u_b, a_b from base MLP forward (avoids redundant GEMMs)
            def _make_g(lyr: int):
                def _h(_m, _i, out):
                    self._sub_cache[lyr]["g_b"] = out.detach()
                return _h

            def _make_u(lyr: int):
                def _h(_m, _i, out):
                    self._sub_cache[lyr]["u_b"] = out.detach()
                return _h

            def _make_a(lyr: int):
                def _h(_m, args):
                    self._sub_cache[lyr]["a_b"] = args[0].detach()
                return _h

            self._handles.append(mlp_b.gate_proj.register_forward_hook(_make_g(l)))
            self._handles.append(mlp_b.up_proj.register_forward_hook(_make_u(l)))
            self._handles.append(mlp_b.down_proj.register_forward_pre_hook(_make_a(l)))

            def _make_mlp_hook(lyr: int, mb: nn.Module, mr: nn.Module):
                def _hook(_mod, inp, y_native: torch.Tensor) -> torch.Tensor:
                    cb = self._cb
                    assert cb is not None, "set_batch_context must be called before forward"
                    x = inp[0].detach().to(torch.float32)  # [B, T_max, d_model]
                    y_nat = y_native.detach().to(torch.float32)
                    dev = x.device
                    bsz, t_max, _ = x.shape

                    sc = self._sub_cache[lyr]
                    g_b = sc.pop("g_b").to(torch.float32)
                    u_b = sc.pop("u_b").to(torch.float32)
                    a_b = sc.pop("a_b").to(torch.float32)

                    sa = self.s_act[lyr]
                    sd = self.s_down[lyr]

                    # Build native m_z1_orig and eligible_native lazily (avoids disk I/O for non-native arms!)
                    m_orig_nat: Optional[torch.Tensor] = None
                    elig_nat: Optional[torch.Tensor] = None
                    if self._batch_elig_native is not None and all(e is not None for e in self._batch_elig_native):
                        elig_nat = torch.zeros((bsz, t_max), dtype=torch.bool, device=dev)
                        for b in range(bsz):
                            L = cb.seq_lens[b]
                            eb_dict = self._batch_elig_native[b]
                            assert eb_dict is not None
                            elig_nat[b, :L] = eb_dict[lyr].to(device=dev, dtype=torch.bool)
                    if self._batch_nat_support is not None:
                        m_orig_nat = torch.zeros((bsz, t_max, self.d_mlp), dtype=torch.bool, device=dev)
                        for b in range(bsz):
                            L = cb.seq_lens[b]
                            sup = self._batch_nat_support[b]
                            m_orig_nat[b, :L, :] = unpack_bool_mask_lastdim(
                                sup["m_z1_packed"][lyr].to(device=dev), self.d_mlp
                            )
                            if elig_nat is None and "eligible_native" in sup:
                                if b == 0:
                                    elig_nat = torch.zeros((bsz, t_max), dtype=torch.bool, device=dev)
                                elig_nat[b, :L] = sup["eligible_native"][lyr].to(device=dev, dtype=torch.bool)

                    # Compute exact component deltas (dy_act_raw, dy_down_raw) and binary mask stats
                    mask_for_diag: Optional[torch.Tensor] = None  # [B, T_max, d_mlp] bool
                    mask_is_rotated = False

                    if self.arm_kind == "static_sparse":
                        sl = self._sparse_slices[lyr]
                        idx_t = sl["idx"]
                        a_b_s = a_b.index_select(-1, idx_t)
                        g_r_s = F.linear(x, sl["wg_r_s"])
                        u_r_s = F.linear(x, sl["wu_r_s"])
                        a_r_s = F.silu(g_r_s) * u_r_s
                        dy_act_raw = F.linear(a_r_s - a_b_s, sl["wd_b_s"])
                        dy_down_raw = F.linear(a_r_s, sl["dwd_s"])
                        n_c_tok = int(cb.cot_mask.sum().item())
                        self._mask_ones_cot[lyr] += n_c_tok * int(idx_t.numel())
                        self._mask_total_cot[lyr] += n_c_tok * self.d_mlp

                    elif self.arm_kind == "static_full":
                        wd_b = mb.down_proj.weight.detach().to(torch.float32)
                        wd_r = mr.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wg_r = mr.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wu_r = mr.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        a_r = F.silu(F.linear(x, wg_r)) * F.linear(x, wu_r)
                        m_f = self._static_mask_1d[lyr].view(1, 1, self.d_mlp)
                        dy_act_raw = F.linear(m_f * (a_r - a_b), wd_b)
                        dy_down_raw = F.linear(m_f * a_r, wd_r - wd_b)
                        mask_for_diag = (m_f > 0.5).expand(bsz, t_max, self.d_mlp)

                    elif self.arm_kind == "full_mlp_wtinterp":
                        al = self.alpha_scalar
                        if al == 0.0:
                            dy_act_raw = torch.zeros_like(y_nat)
                            dy_down_raw = torch.zeros_like(y_nat)
                        else:
                            wg_r = mr.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                            wu_r = mr.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                            wd_b = mb.down_proj.weight.detach().to(torch.float32)
                            wd_r = mr.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                            g_r = F.linear(x, wg_r)
                            u_r = F.linear(x, wu_r)
                            g_m = (1.0 - al) * g_b + al * g_r
                            u_m = (1.0 - al) * u_b + al * u_r
                            a_m = F.silu(g_m) * u_m
                            # Exact decomposition: F.linear(a_m, W_d_B + al*(W_d_R - W_d_B)) - y_nat
                            dy_act_raw = F.linear(a_m - a_b, wd_b)
                            dy_down_raw = al * F.linear(a_m, wd_r - wd_b)
                        # Scale already embedded in nonlinear weight interpolation!
                        sa = 1.0
                        sd = 1.0

                    elif self.arm_kind in ("down_only", "gate_only", "up_only"):
                        wd_b = mb.down_proj.weight.detach().to(torch.float32)
                        if self.arm_kind == "down_only":
                            wd_r = mr.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                            dy_act_raw = torch.zeros_like(y_nat)
                            dy_down_raw = F.linear(a_b, wd_r - wd_b)
                        elif self.arm_kind == "gate_only":
                            wg_r = mr.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                            a_g = F.silu(F.linear(x, wg_r)) * u_b
                            dy_act_raw = F.linear(a_g - a_b, wd_b)
                            dy_down_raw = torch.zeros_like(y_nat)
                        else:  # up_only
                            wu_r = mr.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                            a_u = F.silu(g_b) * F.linear(x, wu_r)
                            dy_act_raw = F.linear(a_u - a_b, wd_b)
                            dy_down_raw = torch.zeros_like(y_nat)

                    elif self.arm_kind == "full_mlp_outscale":
                        wg_r = mr.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wu_r = mr.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wd_b = mb.down_proj.weight.detach().to(torch.float32)
                        wd_r = mr.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        a_r = F.silu(F.linear(x, wg_r)) * F.linear(x, wu_r)
                        dy_act_raw = F.linear(a_r - a_b, wd_b)
                        dy_down_raw = F.linear(a_r, wd_r - wd_b)

                    elif self.arm_kind in ("zone1", "zone2_all", "random_92.2", "native_rand7.8"):
                        assert m_orig_nat is not None and elig_nat is not None
                        use_excl = (self.policy == "symmetric_exclusion")
                        eff_elig = elig_nat if use_excl else cb.valid_mask
                        elig_3d = eff_elig.unsqueeze(-1)

                        if self.arm_kind == "zone1":
                            m_bool = m_orig_nat & elig_3d
                        elif self.arm_kind == "zone2_all":
                            m_bool = (~m_orig_nat) & elig_3d
                        elif self.arm_kind == "random_92.2":
                            m_bool = torch.zeros((bsz, t_max, self.d_mlp), dtype=torch.bool, device=dev)
                            for b in range(bsz):
                                L = cb.seq_lens[b]
                                k_orig_b = m_orig_nat[b, :L, :].sum(dim=-1)
                                e_b = eff_elig[b, :L]
                                k_keep = torch.where(e_b, self.d_mlp - k_orig_b, torch.zeros_like(k_orig_b))
                                u = deterministic_uniform_fp32(
                                    cb.problem_ids[b], lyr, self.seed, L, self.d_mlp, dev
                                )
                                m_b = _select_variable_topk_2d(u, k_keep) > 0.5
                                m_bool[b, :L, :] = m_b & e_b.unsqueeze(-1)
                        else:  # native_rand7.8
                            m_bool = torch.zeros((bsz, t_max, self.d_mlp), dtype=torch.bool, device=dev)
                            for b in range(bsz):
                                L = cb.seq_lens[b]
                                k_orig_b = m_orig_nat[b, :L, :].sum(dim=-1)
                                e_b = eff_elig[b, :L]
                                k_keep = torch.where(e_b, k_orig_b, torch.zeros_like(k_orig_b))
                                u = deterministic_uniform_fp32(
                                    f"nat_rand7.8|{cb.problem_ids[b]}", lyr, self.seed, L, self.d_mlp, dev
                                )
                                m_b = _select_variable_topk_2d(u, k_keep) > 0.5
                                m_bool[b, :L, :] = m_b & e_b.unsqueeze(-1)

                        mask_for_diag = m_bool
                        wg_r = mr.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wu_r = mr.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wd_b = mb.down_proj.weight.detach().to(torch.float32)
                        wd_r = mr.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        a_r = F.silu(F.linear(x, wg_r)) * F.linear(x, wu_r)
                        m_f = m_bool.to(torch.float32)
                        dy_act_raw = F.linear(m_f * (a_r - a_b), wd_b)
                        dy_down_raw = F.linear(m_f * a_r, wd_r - wd_b)

                    elif self.arm_kind in ("rotated_zone1", "rotated_rand7.8", "rotated_identity"):
                        assert self.rot_pack is not None
                        q_l = self.rot_pack.Q[lyr]
                        wb_t = self.rot_pack.W_d_B_tilde[lyr]
                        dw_t = self.rot_pack.dW_d_tilde[lyr]
                        wg_r = mr.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        wu_r = mr.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
                        a_r = F.silu(F.linear(x, wg_r)) * F.linear(x, wu_r)

                        if self.arm_kind == "rotated_identity":
                            m_bool = cb.valid_mask.unsqueeze(-1).expand(bsz, t_max, self.d_mlp)
                        else:
                            assert self._batch_rot_support is not None
                            use_excl = (self.policy == "symmetric_exclusion")
                            if use_excl:
                                assert elig_nat is not None
                                eff_elig = elig_nat
                            else:
                                eff_elig = cb.valid_mask
                            m_rot_orig = torch.zeros((bsz, t_max, self.d_mlp), dtype=torch.bool, device=dev)
                            for b in range(bsz):
                                L = cb.seq_lens[b]
                                rsup = self._batch_rot_support[b]
                                m_rot_orig[b, :L, :] = unpack_bool_mask_lastdim(
                                    rsup["m_z1_rot_packed"][lyr].to(device=dev), self.d_mlp
                                )

                            if self.arm_kind == "rotated_zone1":
                                m_bool = m_rot_orig & eff_elig.unsqueeze(-1)
                            else:  # rotated_rand7.8
                                m_bool = torch.zeros((bsz, t_max, self.d_mlp), dtype=torch.bool, device=dev)
                                for b in range(bsz):
                                    L = cb.seq_lens[b]
                                    e_b = eff_elig[b, :L]
                                    k_rot_b = (m_rot_orig[b, :L, :] & e_b.unsqueeze(-1)).sum(dim=-1)
                                    u = deterministic_uniform_fp32(
                                        f"rot_rand7.8|{cb.problem_ids[b]}", lyr, self.seed, L, self.d_mlp, dev
                                    )
                                    m_b = _select_variable_topk_2d(u, k_rot_b) > 0.5
                                    m_bool[b, :L, :] = m_b & e_b.unsqueeze(-1)

                        mask_for_diag = m_bool
                        mask_is_rotated = True
                        dy_act_raw, dy_down_raw = compute_rotated_dy_components(
                            a_b, a_r, m_bool.to(torch.float32), q_l, wb_t, dw_t
                        )
                    else:
                        raise ValueError(f"Unknown arm_kind={self.arm_kind!r}")

                    # Codex P0-1: Under Policy-1 (symmetric_exclusion), gate BOTH components by
                    # common clean-Base eligible_native[L] BEFORE scaling, measurement & application
                    # (including full_mlp_outscale and nonlinear full_mlp_wtinterp!).
                    if self.policy == "symmetric_exclusion":
                        assert elig_nat is not None, (
                            f"Policy-1 symmetric_exclusion requires nat_support_cache (eligible_native) "
                            f"for arm_kind={self.arm_kind!r}"
                        )
                        elig_3d = elig_nat.unsqueeze(-1)
                        zeros_y = torch.zeros_like(y_nat)
                        dy_act_raw = torch.where(elig_3d, dy_act_raw, zeros_y)
                        dy_down_raw = torch.where(elig_3d, dy_down_raw, zeros_y)

                    # Apply component scales
                    dy_act_s = (sa * dy_act_raw) if sa != 1.0 else dy_act_raw
                    dy_down_s = (sd * dy_down_raw) if sd != 1.0 else dy_down_raw
                    d_y = dy_act_s + dy_down_s

                    # Strictly enforce active token positions (valid_mask, or cot_mask for completion_only!)
                    active_pos = cb.cot_mask if self.completion_only else cb.valid_mask
                    eff_active_pos = (
                        (active_pos & elig_nat)
                        if (self.policy == "symmetric_exclusion" and elig_nat is not None)
                        else active_pos
                    )

                    # Log stats & 6-scalars strictly on scored `cot_mask` tokens
                    cm = cb.cot_mask
                    n_cot = int(cm.sum().item())
                    if n_cot > 0 and (self.log_perturbations or self.collect_6scalars):
                        y_c = y_nat[cm]
                        dy_c = d_y[cm]
                        nmeta = self._norm_meta[lyr]
                        if self.collect_6scalars:
                            self._scalar_chunks[lyr].append(
                                extract_post_rmsnorm_6scalars(y_c, dy_c, nmeta["gamma"])
                            )
                        if self.log_perturbations:
                            da_c = dy_act_s[cm].to(torch.float64)
                            dd_c = dy_down_s[cm].to(torch.float64)
                            dy_c64 = dy_c.to(torch.float64)

                            self._cot_tokens[lyr] += n_cot
                            self._pre_sq_sum[lyr] += float(dy_c64.pow(2).sum().item())
                            act_n2 = da_c.pow(2).sum(dim=-1)
                            down_n2 = dd_c.pow(2).sum(dim=-1)
                            dot_ad = (da_c * dd_c).sum(dim=-1)
                            self._act_sq_sum[lyr] += float(act_n2.sum().item())
                            self._down_sq_sum[lyr] += float(down_n2.sum().item())
                            self._act_down_dot_sum[lyr] += float(dot_ad.sum().item())
                            valid_cos = (act_n2 > 1e-24) & (down_n2 > 1e-24)
                            if bool(valid_cos.any().item()):
                                cos_t = dot_ad[valid_cos] / torch.sqrt(act_n2[valid_cos] * down_n2[valid_cos])
                                self._act_down_cos_tok_sum[lyr] += float(cos_t.sum().item())
                                self._act_down_cos_tok_cnt[lyr] += int(valid_cos.sum().item())

                            pn = nmeta["mod"]
                            if pn is not None:
                                w_diff = pn(y_c + dy_c).to(torch.float32) - pn(y_c).to(torch.float32)
                            else:
                                w_diff = dy_c
                            self._post_sq_sum[lyr] += float(w_diff.to(torch.float64).pow(2).sum().item())

                            inelig_c: Optional[torch.Tensor] = None
                            n_inelig_c = 0
                            if elig_nat is not None:
                                inelig_c = (~elig_nat)[cm]
                                n_inelig_c = int(inelig_c.sum().item())
                                self._inelig_cot[lyr] += n_inelig_c
                                if n_inelig_c > 0:
                                    self._inelig_pre_sq_sum[lyr] += float(dy_c64[inelig_c].pow(2).sum().item())
                                    self._inelig_post_sq_sum[lyr] += float(
                                        w_diff[inelig_c].to(torch.float64).pow(2).sum().item()
                                    )
                            if mask_for_diag is not None:
                                m_c = mask_for_diag[cm]
                                self._mask_ones_cot[lyr] += int(m_c.sum().item())
                                self._mask_total_cot[lyr] += int(m_c.numel())
                                if inelig_c is not None:
                                    self._ones_on_inelig_cot[lyr] += int((m_c & inelig_c.unsqueeze(-1)).sum().item())
                                if (not mask_is_rotated) and m_orig_nat is not None:
                                    self._ov_orig_z1_cot[lyr] += int((m_c & m_orig_nat[cm]).sum().item())
                            elif self.arm_kind in ("full_mlp_outscale", "full_mlp_wtinterp"):
                                self._mask_total_cot[lyr] += n_cot * self.d_mlp
                                if self.policy == "symmetric_exclusion" and elig_nat is not None:
                                    n_elig_c = int(elig_nat[cm].sum().item())
                                    self._mask_ones_cot[lyr] += n_elig_c * self.d_mlp
                                else:
                                    self._mask_ones_cot[lyr] += n_cot * self.d_mlp
                                    if inelig_c is not None:
                                        self._ones_on_inelig_cot[lyr] += n_inelig_c * self.d_mlp

                    if not self.apply_perturbation:
                        return y_native

                    # Exact bit-identity on inactive/ineligible positions (`[0..p-2]` under completion_only,
                    # ineligible tokens under Policy-1 symmetric_exclusion, and right-pad positions!)
                    y_out = torch.where(eff_active_pos.unsqueeze(-1), y_nat + d_y, y_nat)
                    return y_out.to(y_native.dtype)

                return _hook

            self._handles.append(mlp_b.register_forward_hook(_make_mlp_hook(l, mlp_b, mlp_r)))

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._sub_cache.clear()
        self._sparse_slices.clear()
        self._static_mask_1d.clear()
        self._cb = None
        self._batch_nat_support = None
        self._batch_elig_native = None
        self._batch_rot_support = None


# ---------------------------------------------------------------------------
# 5. Core Forward Evaluators (Write-Only Dev & Full FP64 KL Test)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_arm_write_only_fp32(
    base_model: nn.Module,
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    hook_ctx: V6MLPInterventionContext,
    nat_support_cache: Optional[FrozenMaskSupportCache] = None,
    rot_support_cache: Optional[FrozenMaskSupportCache] = None,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
) -> Dict[str, Any]:
    """Run batched forward pass on `dev_rollouts` (skipping `lm_head`) to measure exact write stats."""
    batches = build_length_sorted_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    for b_idx in batches:
        cb = collate_right_padded_batch(rollouts, b_idx, pad_token_id=pad_token_id, device=device)
        hook_ctx.set_batch_context(cb, nat_support_cache=nat_support_cache, rot_support_cache=rot_support_cache)
        _ = extract_final_hidden_states_fp32(
            base_model, cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids
        )
    return hook_ctx.get_perturbation_summary()


@torch.inference_mode()
def evaluate_arm_kl_fp64(
    base_model: nn.Module,
    rl_lm_head: nn.Module,
    rl_h_pred_cpu: Sequence[torch.Tensor],
    rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    hook_ctx: Optional[V6MLPInterventionContext] = None,
    nat_support_cache: Optional[FrozenMaskSupportCache] = None,
    rot_support_cache: Optional[FrozenMaskSupportCache] = None,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    kl_chunk_size: int = 128,
    also_compute_fp32_kl: bool = False,
    capture_h_indices: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Evaluate exact pure-FP32 forward + FP64 KL across `rollouts` using dynamic right-padded batching."""
    n = len(rollouts)
    if len(rl_h_pred_cpu) != n:
        raise ValueError(f"rl_h_pred_cpu ({len(rl_h_pred_cpu)}) != rollouts ({n})")

    kl_per_seq: List[float] = [0.0] * n
    kl_sum_per_seq: List[float] = [0.0] * n
    kl_fp32_per_seq: Optional[List[float]] = ([0.0] * n) if also_compute_fp32_kl else None
    kl_fp32_sum_per_seq: Optional[List[float]] = ([0.0] * n) if also_compute_fp32_kl else None
    n_tok_per_seq: List[int] = [0] * n
    problem_ids: List[str] = [str(r["problem_id"]) for r in rollouts]
    captured_h: Dict[int, torch.Tensor] = {}
    max_logit_diff = 0.0

    t0 = time.time()
    batches = build_length_sorted_batches(rollouts, max_batch_tokens=max_batch_tokens, max_bs=max_bs)
    for b_idx in batches:
        cb = collate_right_padded_batch(rollouts, b_idx, pad_token_id=pad_token_id, device=device)
        if hook_ctx is not None:
            hook_ctx.set_batch_context(cb, nat_support_cache=nat_support_cache, rot_support_cache=rot_support_cache)
        h_all = extract_final_hidden_states_fp32(
            base_model, cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids
        )
        for b, seq_i in enumerate(cb.seq_indices):
            p_len, g_len = cb.p_lens[b], cb.g_lens[b]
            h_arm_pred = h_all[b, p_len - 1 : p_len + g_len - 1, :]
            if capture_h_indices is not None and seq_i in capture_h_indices:
                captured_h[seq_i] = h_arm_pred.detach().to("cpu", dtype=torch.float32).clone()
            kl64_sum, md, n_tok, kl32_sum = chunked_lm_head_kl_fp64(
                h_rl_pred=rl_h_pred_cpu[seq_i],
                h_arm_pred=h_arm_pred,
                rl_lm_head=rl_lm_head,
                arm_lm_head=base_model.lm_head,
                chunk_size=kl_chunk_size,
                also_compute_fp32=also_compute_fp32_kl,
            )
            assert n_tok == g_len
            kl_sum_per_seq[seq_i] = float(kl64_sum)
            kl_per_seq[seq_i] = float(kl64_sum / max(n_tok, 1))
            n_tok_per_seq[seq_i] = int(n_tok)
            if kl_fp32_per_seq is not None and kl_fp32_sum_per_seq is not None and kl32_sum is not None:
                kl_fp32_sum_per_seq[seq_i] = float(kl32_sum)
                kl_fp32_per_seq[seq_i] = float(kl32_sum / max(n_tok, 1))
            if md > max_logit_diff:
                max_logit_diff = float(md)
        del h_all

    total_tokens = int(sum(n_tok_per_seq))
    macro_kl = float(np.mean(kl_per_seq))
    micro_kl = float(sum(kl_sum_per_seq) / max(total_tokens, 1))

    out: Dict[str, Any] = {
        "n_sequences": int(n),
        "total_cot_tokens": int(total_tokens),
        "macro_kl": macro_kl,
        "micro_kl": micro_kl,
        "max_abs_logit_diff_to_rl": float(max_logit_diff),
        "problem_ids": problem_ids,
        "kl_per_seq": kl_per_seq,
        "kl_sum_per_seq": kl_sum_per_seq,
        "n_cot_tokens_per_seq": n_tok_per_seq,
        "elapsed_sec": float(time.time() - t0),
    }
    if kl_fp32_per_seq is not None and kl_fp32_sum_per_seq is not None:
        macro_32 = float(np.mean(kl_fp32_per_seq))
        micro_32 = float(sum(kl_fp32_sum_per_seq) / max(total_tokens, 1))
        out["fp64_vs_fp32_kl_audit"] = {
            "macro_kl_fp64": macro_kl,
            "macro_kl_fp32": macro_32,
            "abs_macro_diff": float(abs(macro_kl - macro_32)),
            "micro_kl_fp64": micro_kl,
            "micro_kl_fp32": micro_32,
            "abs_micro_diff": float(abs(micro_kl - micro_32)),
            "max_per_seq_abs_diff": float(
                np.max(np.abs(np.asarray(kl_per_seq, dtype=np.float64) - np.asarray(kl_fp32_per_seq, dtype=np.float64)))
            ),
        }
    if hook_ctx is not None:
        out["perturbation_stats"] = hook_ctx.get_perturbation_summary()
    if capture_h_indices is not None:
        out["_captured_h_cpu"] = captured_h
    return out


# ---------------------------------------------------------------------------
# 6. Startup Batching Parity Gate (`bs=1` vs Dynamic Right-Padded Batching)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_startup_batch_parity_gate(
    base_model: nn.Module,
    rl_model: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    rollouts: Sequence[Dict[str, Any]],
    rl_h_pred_cpu: Sequence[torch.Tensor],
    nat_support_cache: FrozenMaskSupportCache,
    device: torch.device,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    kl_chunk_size: int = 128,
    kl_tol: float = 1e-6,
    rms_logit_tol: float = 1e-4,
    max_logit_tol: float = 1e-3,
) -> Tuple[int, Dict[str, Any]]:
    """Test `base`, `sym_excl__zone1`, and `sym_excl__random_92.2_s42` on up to 4 test sequences
    at `bs=1` vs dynamic right-padded batching; loud fallback to `bs=1` if any gate fails."""
    n = len(rollouts)
    if max_bs <= 1 or n <= 1:
        return 1, {"skipped": True, "reason": "max_bs<=1_or_n<=1", "effective_max_bs": 1, "all_passed": True}

    # Select 4 sequences spanning diverse lengths to genuinely exercise right-padding!
    lengths = [len(r["prompt_token_ids"]) + len(r["generated_token_ids"]) for r in rollouts]
    sorted_idx = sorted(range(n), key=lambda i: (lengths[i], i))
    if n >= 4:
        pick = [sorted_idx[0], sorted_idx[n // 3], sorted_idx[(2 * n) // 3], sorted_idx[-1]]
        pick = sorted(set(pick))
        while len(pick) < 4:
            for cand in sorted_idx:
                if cand not in pick:
                    pick.append(cand)
                    break
        pick = pick[:4]
    else:
        pick = list(range(n))

    sub_rollouts = [rollouts[i] for i in pick]
    sub_rl_h = [rl_h_pred_cpu[i] for i in pick]
    # Build tiny sub-cache remapped to indices 0..len(pick)-1
    sub_nat_cache = FrozenMaskSupportCache(base_adapter.n_layers, base_adapter.d_mlp, spill_to_disk=False)
    for new_i, old_i in enumerate(pick):
        sub_nat_cache.put(new_i, nat_support_cache.get(old_i))

    arm_specs = [
        ("base", "base", None, 42),
        ("sym_excl__zone1", "zone1", "symmetric_exclusion", 42),
        ("sym_excl__random_92.2_s42", "random_92.2", "symmetric_exclusion", 42),
    ]
    arm_reports: Dict[str, Any] = {}
    all_passed = True

    def _concat_logits(h_dict: Dict[int, torch.Tensor]) -> torch.Tensor:
        hs = torch.cat([h_dict[i] for i in range(len(sub_rollouts))], dim=0)
        p = next(base_model.lm_head.parameters())
        # Cap at 512 tokens for memory safety while still covering all 4 sequences
        if hs.shape[0] > 512:
            step = max(1, hs.shape[0] // 512)
            hs = hs[::step]
        return base_model.lm_head(hs.to(device=p.device, dtype=p.dtype)).detach().to("cpu", dtype=torch.float32)

    cap_set = set(range(len(sub_rollouts)))
    try:
        for label, kind, pol, sd in arm_specs:
            # bs=1 reference
            ctx1 = V6MLPInterventionContext(
                base_adapter, rl_adapter, arm_kind=kind, policy=pol, seed=sd, log_perturbations=False
            )
            with ctx1:
                r1 = evaluate_arm_kl_fp64(
                    base_model, rl_model.lm_head, sub_rl_h, sub_rollouts, device,
                    hook_ctx=ctx1, nat_support_cache=sub_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=1,
                    kl_chunk_size=kl_chunk_size, capture_h_indices=cap_set,
                )
            logits_1 = _concat_logits(r1["_captured_h_cpu"])

            # Dynamic batched
            ctxb = V6MLPInterventionContext(
                base_adapter, rl_adapter, arm_kind=kind, policy=pol, seed=sd, log_perturbations=False
            )
            with ctxb:
                rb = evaluate_arm_kl_fp64(
                    base_model, rl_model.lm_head, sub_rl_h, sub_rollouts, device,
                    hook_ctx=ctxb, nat_support_cache=sub_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=max_bs,
                    kl_chunk_size=kl_chunk_size, capture_h_indices=cap_set,
                )
            logits_b = _concat_logits(rb["_captured_h_cpu"])

            rep = assert_parity_gate(
                r1["kl_per_seq"],
                rb["kl_per_seq"],
                logits_a=logits_1,
                logits_b=logits_b,
                kl_tol=kl_tol,
                rms_logit_tol=rms_logit_tol,
                max_logit_tol=max_logit_tol,
                label=f"startup_batch_parity::{label}",
                raise_on_fail=False,
            )
            arm_reports[label] = rep
            if not rep["passed"]:
                all_passed = False
    finally:
        sub_nat_cache.close()

    effective_max_bs = int(max_bs) if all_passed else 1
    if not all_passed:
        _log(
            f"WARNING: Startup batch parity gate FAILED — falling back LOUDLY to bs=1! "
            f"Details: {json.dumps(arm_reports)}"
        )
    else:
        _log(
            f"Startup batch parity gate PASSED across all 3 arms (max_bs={max_bs}, "
            f"max_batch_tokens={max_batch_tokens}) on {len(pick)} sequences."
        )
    return effective_max_bs, {
        "tested_seq_indices": pick,
        "requested_max_bs": int(max_bs),
        "max_batch_tokens": int(max_batch_tokens),
        "effective_max_bs": int(effective_max_bs),
        "fallback_to_bs1": bool(not all_passed),
        "all_passed": bool(all_passed),
        "arms": arm_reports,
    }


# ---------------------------------------------------------------------------
# 7. Bounded 2-Stage Dev-Only Closed-Loop Calibration (Codex P0-2)
# ---------------------------------------------------------------------------

def _ratio_minmax(achieved_per_layer: Mapping[str, float], target_per_layer: Mapping[str, float]) -> List[float]:
    ratios = [
        float(achieved_per_layer[k]) / max(float(target_per_layer[k]), 1e-30)
        for k in sorted(target_per_layer.keys(), key=lambda x: int(x))
    ]
    return [float(min(ratios)), float(max(ratios))]


@torch.inference_mode()
def calibrate_fixed_dy_arm_dev_fp32(
    *,
    label: str,
    base_model: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    dev_rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    arm_kind: str,
    policy: Optional[str],
    target_macro: float,
    target_per_layer: Mapping[str, float],
    match_mode: str,  # "global" | "per_layer" | "2scale_global"
    target_act_per_layer: Optional[Mapping[str, float]] = None,
    target_down_per_layer: Optional[Mapping[str, float]] = None,
    seed: int = 42,
    static_indices_map: Optional[Mapping[int, Sequence[int]]] = None,
    rot_pack: Optional[RotatedSeedPack] = None,
    nat_support_cache: Optional[FrozenMaskSupportCache] = None,
    rot_support_cache: Optional[FrozenMaskSupportCache] = None,
    completion_only: bool = False,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    alpha_max: float = 16.0,
    max_coupled_iters: int = 3,
    dev_macro_tol: float = 0.005,
    dev_layer_tol: float = 0.01,
) -> Dict[str, Any]:
    """Bounded 2-stage dev-only closed-loop calibration for any fixed-`dy` arm.

    Stage 1: Exact 6-scalar unperturbed dev solve via `solve_scale_nonmonotone` (with
             optional exact pre-norm 2-scale component matching for `2scale_global`).
    Stage 2: Up to `max_coupled_iters` coupled multi-layer dev refinement steps stopping
             early once `|dev_ratio - 1.0| < 0.005` (and per-layer within `0.01` for per-layer).
    """
    n_layers = base_adapter.n_layers
    d_model = base_adapter.d_model

    # Codex P0-2: For `2scale_global`, calibrate `(s_act_l, s_down_l)` DIRECTLY via coupled dev
    # refinement so actual applied component pre-norm writes `rms(s_act_l * W_B P Δa)` and
    # `rms(s_down_l * ΔW_d P a_R)` match native Zone-1's two component writes WITHOUT any outer
    # post-RMSNorm multiplier (never breaking or dividing away component scaling!).
    if match_mode == "2scale_global":
        assert target_act_per_layer is not None and target_down_per_layer is not None
        target_act_macro = float(np.mean([float(target_act_per_layer[str(l)]) for l in range(n_layers)]))
        target_down_macro = float(np.mean([float(target_down_per_layer[str(l)]) for l in range(n_layers)]))

        ctx_raw = V6MLPInterventionContext(
            base_adapter=base_adapter,
            rl_adapter=rl_adapter,
            arm_kind=arm_kind,
            policy=policy,
            seed=seed,
            static_indices_map=static_indices_map,
            rot_pack=rot_pack,
            completion_only=completion_only,
            log_perturbations=True,
            collect_6scalars=False,
            apply_perturbation=False,
        )
        with ctx_raw:
            raw_stats = evaluate_arm_write_only_fp32(
                base_model, dev_rollouts, device, ctx_raw,
                nat_support_cache=nat_support_cache, rot_support_cache=rot_support_cache,
                pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=max_bs,
            )

        s_act_cur: Dict[int, float] = {}
        s_down_cur: Dict[int, float] = {}
        stage1_statuses_2s: Dict[str, str] = {}
        for l in range(n_layers):
            t_act = float(target_act_per_layer[str(l)])
            t_down = float(target_down_per_layer[str(l)])
            r_act = float(raw_stats["per_layer_dy_act_rms"][str(l)])
            r_down = float(raw_stats["per_layer_dy_down_rms"][str(l)])
            raw_sa = (t_act / r_act) if (r_act > 1e-30 and t_act > 0.0) else (0.0 if t_act == 0.0 else 1.0)
            raw_sd = (t_down / r_down) if (r_down > 1e-30 and t_down > 0.0) else (0.0 if t_down == 0.0 else 1.0)
            s_act_cur[l] = float(min(alpha_max, max(1e-5, raw_sa))) if t_act > 0.0 else 0.0
            s_down_cur[l] = float(min(alpha_max, max(1e-5, raw_sd))) if t_down > 0.0 else 0.0
            stage1_statuses_2s[f"L{l}_act"] = "clamped_at_alpha_max" if raw_sa > alpha_max else "direct_init"
            stage1_statuses_2s[f"L{l}_down"] = "clamped_at_alpha_max" if raw_sd > alpha_max else "direct_init"

        history_2s: List[Dict[str, Any]] = []
        best_err_2s = float("inf")
        best_s_act = dict(s_act_cur)
        best_s_down = dict(s_down_cur)
        best_dev_total_ratio = 0.0
        best_dev_act_ratio = 0.0
        best_dev_down_ratio = 0.0
        best_layer_mm_2s = [0.0, 0.0]
        best_act_mm_2s = [0.0, 0.0]
        best_down_mm_2s = [0.0, 0.0]
        best_stats_2s: Optional[Dict[str, Any]] = None
        prev_sa: Dict[int, float] = {}
        prev_ra: Dict[int, float] = {}
        prev_sd: Dict[int, float] = {}
        prev_rd: Dict[int, float] = {}

        n_iters_2s = 0
        for it in range(max(1, int(max_coupled_iters))):
            n_iters_2s = it + 1
            ctx_it = V6MLPInterventionContext(
                base_adapter=base_adapter,
                rl_adapter=rl_adapter,
                arm_kind=arm_kind,
                policy=policy,
                s_act_map=s_act_cur,
                s_down_map=s_down_cur,
                seed=seed,
                static_indices_map=static_indices_map,
                rot_pack=rot_pack,
                completion_only=completion_only,
                log_perturbations=True,
                collect_6scalars=False,
                apply_perturbation=True,
            )
            with ctx_it:
                st = evaluate_arm_write_only_fp32(
                    base_model, dev_rollouts, device, ctx_it,
                    nat_support_cache=nat_support_cache, rot_support_cache=rot_support_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=max_bs,
                )

            w_macro = float(st["macro_post_rmsnorm_write_rms"])
            dev_total_ratio = float(w_macro / max(float(target_macro), 1e-30))
            dev_act_ratio = float(st["macro_dy_act_rms"] / max(target_act_macro, 1e-30)) if target_act_macro > 0.0 else 1.0
            dev_down_ratio = float(st["macro_dy_down_rms"] / max(target_down_macro, 1e-30)) if target_down_macro > 0.0 else 1.0
            l_mm = _ratio_minmax(st["per_layer_post_rmsnorm_write_rms"], target_per_layer)
            act_mm = _ratio_minmax(st["per_layer_dy_act_rms"], target_act_per_layer)
            down_mm = _ratio_minmax(st["per_layer_dy_down_rms"], target_down_per_layer)

            comp_max_err = max(abs(dev_act_ratio - 1.0), abs(dev_down_ratio - 1.0))
            for l in range(n_layers):
                t_a = float(target_act_per_layer[str(l)])
                t_d = float(target_down_per_layer[str(l)])
                if t_a > 0.0:
                    comp_max_err = max(comp_max_err, abs(float(st["per_layer_dy_act_rms"][str(l)]) / t_a - 1.0))
                if t_d > 0.0:
                    comp_max_err = max(comp_max_err, abs(float(st["per_layer_dy_down_rms"][str(l)]) / t_d - 1.0))

            history_2s.append({
                "iter": int(it),
                "dev_macro_write": w_macro,
                "dev_ratio": dev_total_ratio,
                "dev_act_comp_ratio": dev_act_ratio,
                "dev_down_comp_ratio": dev_down_ratio,
                "dev_per_layer_ratio_minmax": l_mm,
                "dev_act_per_layer_ratio_minmax": act_mm,
                "dev_down_per_layer_ratio_minmax": down_mm,
                "comp_max_err": float(comp_max_err),
            })

            if comp_max_err < best_err_2s:
                best_err_2s = comp_max_err
                best_s_act = dict(s_act_cur)
                best_s_down = dict(s_down_cur)
                best_dev_total_ratio = dev_total_ratio
                best_dev_act_ratio = dev_act_ratio
                best_dev_down_ratio = dev_down_ratio
                best_layer_mm_2s = l_mm
                best_act_mm_2s = act_mm
                best_down_mm_2s = down_mm
                best_stats_2s = st

            if comp_max_err < dev_macro_tol or it + 1 >= max_coupled_iters:
                break

            # Coupled fixed-point / secant refinement directly on (s_act_l, s_down_l)
            next_sa: Dict[int, float] = {}
            next_sd: Dict[int, float] = {}
            for l in range(n_layers):
                t_a = float(target_act_per_layer[str(l)])
                t_d = float(target_down_per_layer[str(l)])
                r_a = float(st["per_layer_dy_act_rms"][str(l)])
                r_d = float(st["per_layer_dy_down_rms"][str(l)])

                if t_a <= 0.0:
                    next_sa[l] = 0.0
                else:
                    sa_now = float(s_act_cur[l])
                    cand_a: Optional[float] = None
                    if l in prev_sa and abs(r_a - prev_ra[l]) > 1e-12:
                        c_a = sa_now + (t_a - r_a) * (sa_now - prev_sa[l]) / (r_a - prev_ra[l])
                        if math.isfinite(c_a) and 1e-5 <= c_a <= alpha_max:
                            cand_a = float(c_a)
                    if cand_a is None:
                        cand_a = float(min(alpha_max, max(1e-5, sa_now * (t_a / max(r_a, 1e-30)))))
                    prev_sa[l] = sa_now
                    prev_ra[l] = r_a
                    next_sa[l] = cand_a

                if t_d <= 0.0:
                    next_sd[l] = 0.0
                else:
                    sd_now = float(s_down_cur[l])
                    cand_d: Optional[float] = None
                    if l in prev_sd and abs(r_d - prev_rd[l]) > 1e-12:
                        c_d = sd_now + (t_d - r_d) * (sd_now - prev_sd[l]) / (r_d - prev_rd[l])
                        if math.isfinite(c_d) and 1e-5 <= c_d <= alpha_max:
                            cand_d = float(c_d)
                    if cand_d is None:
                        cand_d = float(min(alpha_max, max(1e-5, sd_now * (t_d / max(r_d, 1e-30)))))
                    prev_sd[l] = sd_now
                    prev_rd[l] = r_d
                    next_sd[l] = cand_d

            s_act_cur = next_sa
            s_down_cur = next_sd

        return {
            "label": label,
            "match_mode": match_mode,
            "s_act_map": best_s_act,
            "s_down_map": best_s_down,
            "outer_scale_map": {l: 1.0 for l in range(n_layers)},
            "s_act_base_map": dict(best_s_act),
            "s_down_base_map": dict(best_s_down),
            "outer_global_scale": 1.0,
            "stage1_statuses": stage1_statuses_2s,
            "any_no_bracket_in_search": any(v == "clamped_at_alpha_max" for v in stage1_statuses_2s.values()),
            "n_coupled_iters_used": int(n_iters_2s),
            "target_dev_macro_write": float(target_macro),
            "target_dev_act_macro": float(target_act_macro),
            "target_dev_down_macro": float(target_down_macro),
            "dev_ratio": float(best_dev_total_ratio),
            "dev_act_comp_ratio": float(best_dev_act_ratio),
            "dev_down_comp_ratio": float(best_dev_down_ratio),
            "dev_per_layer_ratio_minmax": best_layer_mm_2s,
            "dev_act_per_layer_ratio_minmax": best_act_mm_2s,
            "dev_down_per_layer_ratio_minmax": best_down_mm_2s,
            "dev_component_stats": {
                "macro_dy_act_rms": float(best_stats_2s["macro_dy_act_rms"]) if best_stats_2s else 0.0,
                "macro_dy_down_rms": float(best_stats_2s["macro_dy_down_rms"]) if best_stats_2s else 0.0,
                "per_layer_dy_act_rms": best_stats_2s["per_layer_dy_act_rms"] if best_stats_2s else {},
                "per_layer_dy_down_rms": best_stats_2s["per_layer_dy_down_rms"] if best_stats_2s else {},
            },
            "coupled_history": history_2s,
        }

    s_act_base: Dict[int, float] = {l: 1.0 for l in range(n_layers)}
    s_down_base: Dict[int, float] = {l: 1.0 for l in range(n_layers)}

    # Stage 1: Unperturbed 6-scalar collection
    ctx_s1 = V6MLPInterventionContext(
        base_adapter=base_adapter,
        rl_adapter=rl_adapter,
        arm_kind=arm_kind,
        policy=policy,
        s_act_map=s_act_base,
        s_down_map=s_down_base,
        seed=seed,
        static_indices_map=static_indices_map,
        rot_pack=rot_pack,
        completion_only=completion_only,
        log_perturbations=False,
        collect_6scalars=True,
        apply_perturbation=False,
    )
    with ctx_s1:
        _ = evaluate_arm_write_only_fp32(
            base_model, dev_rollouts, device, ctx_s1,
            nat_support_cache=nat_support_cache, rot_support_cache=rot_support_cache,
            pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=max_bs,
        )
        scalars_by_l, norm_meta = ctx_s1.get_merged_6scalars()

    def _layer_rms_from_6s(lyr: int, s_val: float) -> float:
        sc = scalars_by_l[lyr]
        nm = norm_meta[lyr]
        sq = post_rmsnorm_write_sq_from_6scalars(
            yy=sc["yy"], yd=sc["yd"], dd=sc["dd"],
            uu=sc["uu"], uv=sc["uv"], vv=sc["vv"],
            scale=s_val, d_model=d_model, eps=float(nm["eps"]),
            is_identity_norm=bool(nm["is_identity"]),
        )
        return float(math.sqrt(max(0.0, float(np.mean(sq))))) if sq.size > 0 else 0.0

    stage1_statuses: Dict[str, str] = {}
    if match_mode == "global":
        def _macro_rms(s_val: float) -> float:
            return float(np.mean([_layer_rms_from_6s(l, s_val) for l in range(n_layers)]))

        sol = solve_scale_nonmonotone(_macro_rms, target=float(target_macro), alpha_max=alpha_max)
        c_cur = float(sol["scale"])
        stage1_statuses["global"] = str(sol["status"])
        if sol["status"] == "no_bracket_in_search":
            _log(f"WARNING [{label}]: Stage-1 global solve returned no_bracket_in_search (grid_max={sol['grid_max_val']:.5f}, target={target_macro:.5f})")
        cur_scales = {l: c_cur for l in range(n_layers)}
    elif match_mode == "per_layer":
        cur_scales = {}
        for l in range(n_layers):
            t_l = float(target_per_layer[str(l)])
            sol_l = solve_scale_nonmonotone(
                lambda s_v, lyr=l: _layer_rms_from_6s(lyr, s_v),
                target=t_l,
                alpha_max=alpha_max,
            )
            cur_scales[l] = float(sol_l["scale"])
            stage1_statuses[str(l)] = str(sol_l["status"])
            if sol_l["status"] == "no_bracket_in_search":
                _log(f"WARNING [{label} L{l}]: Stage-1 per-layer solve returned no_bracket_in_search (grid_max={sol_l['grid_max_val']:.5f}, target={t_l:.5f})")
    else:
        raise ValueError(f"Unknown match_mode={match_mode!r}")

    # Stage 2: Bounded coupled multi-layer dev refinement (up to max_coupled_iters)
    history: List[Dict[str, Any]] = []
    best_err = float("inf")
    best_scales = dict(cur_scales)
    best_dev_ratio = 0.0
    best_layer_minmax = [0.0, 0.0]
    best_stats: Optional[Dict[str, Any]] = None

    prev_c: Optional[float] = None
    prev_w: Optional[float] = None
    prev_l_scale: Dict[int, float] = {}
    prev_l_w: Dict[int, float] = {}

    n_iters_run = 0
    for it in range(max(1, int(max_coupled_iters))):
        n_iters_run = it + 1
        s_act_iter = {l: float(cur_scales[l]) for l in range(n_layers)}
        s_down_iter = {l: float(cur_scales[l]) for l in range(n_layers)}
        ctx_it = V6MLPInterventionContext(
            base_adapter=base_adapter,
            rl_adapter=rl_adapter,
            arm_kind=arm_kind,
            policy=policy,
            s_act_map=s_act_iter,
            s_down_map=s_down_iter,
            seed=seed,
            static_indices_map=static_indices_map,
            rot_pack=rot_pack,
            completion_only=completion_only,
            log_perturbations=True,
            collect_6scalars=False,
            apply_perturbation=True,
        )
        with ctx_it:
            st = evaluate_arm_write_only_fp32(
                base_model, dev_rollouts, device, ctx_it,
                nat_support_cache=nat_support_cache, rot_support_cache=rot_support_cache,
                pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=max_bs,
            )

        w_macro = float(st["macro_post_rmsnorm_write_rms"])
        dev_ratio = float(w_macro / max(float(target_macro), 1e-30))
        l_mm = _ratio_minmax(st["per_layer_post_rmsnorm_write_rms"], target_per_layer)
        macro_err = abs(dev_ratio - 1.0)
        layer_max_err = max(abs(l_mm[0] - 1.0), abs(l_mm[1] - 1.0))

        if match_mode == "global":
            score_err = macro_err
        else:
            score_err = macro_err + 0.5 * layer_max_err

        history.append({
            "iter": int(it),
            "dev_macro_write": w_macro,
            "dev_ratio": dev_ratio,
            "dev_per_layer_ratio_minmax": l_mm,
            "scale_mean": float(np.mean(list(cur_scales.values()))),
        })

        if score_err < best_err:
            best_err = score_err
            best_scales = dict(cur_scales)
            best_dev_ratio = dev_ratio
            best_layer_minmax = l_mm
            best_stats = st

        if match_mode == "global":
            converged = macro_err < dev_macro_tol
        else:
            converged = (macro_err < dev_macro_tol) and (layer_max_err < dev_layer_tol)
        if converged or it + 1 >= max_coupled_iters:
            break

        # Compute next iterate (secant where stable, else damped multiplicative)
        if match_mode == "global":
            c_now = float(cur_scales[0])
            c_next_g: Optional[float] = None
            if prev_c is not None and prev_w is not None and abs(w_macro - prev_w) > 1e-12:
                cand = c_now + (float(target_macro) - w_macro) * (c_now - prev_c) / (w_macro - prev_w)
                if math.isfinite(cand) and 1e-5 <= cand <= alpha_max:
                    c_next_g = float(cand)
            if c_next_g is None:
                c_next_g = float(min(alpha_max, max(1e-5, c_now * (float(target_macro) / max(w_macro, 1e-30)))))
            prev_c, prev_w = c_now, w_macro
            cur_scales = {l: c_next_g for l in range(n_layers)}
        else:
            next_scales: Dict[int, float] = {}
            for l in range(n_layers):
                s_now = float(cur_scales[l])
                w_l = float(st["per_layer_post_rmsnorm_write_rms"][str(l)])
                t_l = float(target_per_layer[str(l)])
                s_next: Optional[float] = None
                if l in prev_l_scale and abs(w_l - prev_l_w[l]) > 1e-12:
                    cand = s_now + (t_l - w_l) * (s_now - prev_l_scale[l]) / (w_l - prev_l_w[l])
                    if math.isfinite(cand) and 1e-5 <= cand <= alpha_max:
                        s_next = float(cand)
                if s_next is None:
                    s_next = float(min(alpha_max, max(1e-5, s_now * (t_l / max(w_l, 1e-30)))))
                prev_l_scale[l] = s_now
                prev_l_w[l] = w_l
                next_scales[l] = s_next
            cur_scales = next_scales

    final_s_act = {l: float(best_scales[l]) for l in range(n_layers)}
    final_s_down = {l: float(best_scales[l]) for l in range(n_layers)}
    any_no_bracket = any(v == "no_bracket_in_search" for v in stage1_statuses.values())

    return {
        "label": label,
        "match_mode": match_mode,
        "s_act_map": final_s_act,
        "s_down_map": final_s_down,
        "outer_scale_map": best_scales,
        "s_act_base_map": s_act_base,
        "s_down_base_map": s_down_base,
        "outer_global_scale": float(best_scales[0]) if match_mode == "global" else None,
        "stage1_statuses": stage1_statuses,
        "any_no_bracket_in_search": bool(any_no_bracket),
        "n_coupled_iters_used": int(n_iters_run),
        "target_dev_macro_write": float(target_macro),
        "dev_ratio": float(best_dev_ratio),
        "dev_per_layer_ratio_minmax": best_layer_minmax,
        "dev_component_stats": {
            "macro_dy_act_rms": float(best_stats["macro_dy_act_rms"]) if best_stats else 0.0,
            "macro_dy_down_rms": float(best_stats["macro_dy_down_rms"]) if best_stats else 0.0,
            "per_layer_dy_act_rms": best_stats["per_layer_dy_act_rms"] if best_stats else {},
            "per_layer_dy_down_rms": best_stats["per_layer_dy_down_rms"] if best_stats else {},
        },
        "coupled_history": history,
    }


@torch.inference_mode()
def calibrate_wtinterp_global_dev_fp32(
    *,
    label: str,
    base_model: nn.Module,
    base_adapter: MLPAdapter,
    rl_adapter: MLPAdapter,
    dev_rollouts: Sequence[Dict[str, Any]],
    device: torch.device,
    target_macro: float,
    target_per_layer: Mapping[str, float],
    policy: Optional[str] = None,
    nat_support_cache: Optional[FrozenMaskSupportCache] = None,
    completion_only: bool = False,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    alpha_max: float = 16.0,
    n_bisect: int = 10,
    dense_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Direct nonlinear coupled dev evaluation for `full_mlp_wtinterp` via `solve_scale_nonmonotone`.

    NEVER uses the fixed-`(y, dy)` 6-scalar proxy because SwiGLU weight interpolation
    `W(alpha) = W_B + alpha*(W_R - W_B)` is nonlinear in `alpha`!
    Under Policy-1 (`policy == "symmetric_exclusion"`), gates by `nat_support_cache`
    (`eligible_native`) on every nonlinear dev evaluation.
    """
    cache_eval: Dict[float, Tuple[float, Dict[str, Any]]] = {}

    def _eval_coupled(alpha_val: float) -> float:
        a = float(alpha_val)
        if a == 0.0:
            return 0.0
        if a in cache_eval:
            return cache_eval[a][0]
        ctx = V6MLPInterventionContext(
            base_adapter=base_adapter,
            rl_adapter=rl_adapter,
            arm_kind="full_mlp_wtinterp",
            policy=policy,
            alpha_scalar=a,
            completion_only=completion_only,
            log_perturbations=True,
            collect_6scalars=False,
            apply_perturbation=True,
        )
        with ctx:
            st = evaluate_arm_write_only_fp32(
                base_model, dev_rollouts, device, ctx,
                nat_support_cache=nat_support_cache,
                pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=max_bs,
            )
        w_m = float(st["macro_post_rmsnorm_write_rms"])
        cache_eval[a] = (w_m, st)
        return w_m

    if dense_grid is None:
        base_pts = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0]
        grid = [p for p in base_pts if p <= float(alpha_max)]
        if float(alpha_max) not in grid:
            grid.append(float(alpha_max))
    else:
        grid = [float(p) for p in dense_grid]

    sol = solve_scale_nonmonotone(
        _eval_coupled,
        target=float(target_macro),
        alpha_max=float(alpha_max),
        n_bisect=int(n_bisect),
        rel_tol=5e-3,
        dense_grid=grid,
    )
    a_star = float(sol["scale"])
    w_star = _eval_coupled(a_star)
    st_star = cache_eval.get(a_star, (0.0, None))[1]
    dev_ratio = float(w_star / max(float(target_macro), 1e-30))
    l_mm = (
        _ratio_minmax(st_star["per_layer_post_rmsnorm_write_rms"], target_per_layer)
        if st_star is not None
        else [0.0, 0.0]
    )
    if sol["status"] == "no_bracket_in_search":
        _log(f"WARNING [{label}]: nonlinear wtinterp solve returned no_bracket_in_search (grid_max={sol['grid_max_val']:.5f}, target={target_macro:.5f})")

    return {
        "label": label,
        "match_mode": "nonlinear_wtinterp_global",
        "alpha_wt_star": a_star,
        "solve_report": sol,
        "any_no_bracket_in_search": bool(sol["status"] == "no_bracket_in_search"),
        "n_dev_evals": int(len(cache_eval)),
        "target_dev_macro_write": float(target_macro),
        "dev_ratio": dev_ratio,
        "dev_per_layer_ratio_minmax": l_mm,
    }


# ---------------------------------------------------------------------------
# 8. Logit-Shift Additivity Diagnostic (Claude P0-1)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def compute_logit_additivity_diagnostic(
    h_base_dict: Mapping[int, torch.Tensor],
    h_z1_dict: Mapping[int, torch.Tensor],
    h_z2_dict: Mapping[int, torch.Tensor],
    h_full_dict: Mapping[int, torch.Tensor],
    lm_head: nn.Module,
    chunk_size: int = 128,
) -> Dict[str, Any]:
    """Compute exact FP64 logit-shift additivity on the captured test problems (first 32):
      `<dz_Z1, dz_Z2>`, `||dz_Z1||^2`, `||dz_Z2||^2`, `||dz_full||^2`,
      `||dz_full - (dz_Z1 + dz_Z2)||^2 / ||dz_full||^2` (both raw AND mean-centered logits!).
    """
    indices = sorted(set(h_base_dict.keys()) & set(h_z1_dict.keys()) & set(h_z2_dict.keys()) & set(h_full_dict.keys()))
    if not indices:
        return {"n_problems": 0, "error": "no_overlapping_captured_problems"}

    p = next(lm_head.parameters())
    step = max(1, int(chunk_size))

    def _init_acc() -> Dict[str, float]:
        return {
            "dot_z1_z2": 0.0,
            "norm2_z1": 0.0,
            "norm2_z2": 0.0,
            "norm2_full": 0.0,
            "norm2_resid": 0.0,
            "n_tokens": 0.0,
        }

    raw_tot = _init_acc()
    ctr_tot = _init_acc()
    per_problem_raw: List[Dict[str, float]] = []
    per_problem_ctr: List[Dict[str, float]] = []

    for idx in indices:
        hb = h_base_dict[idx]
        h1 = h_z1_dict[idx]
        h2 = h_z2_dict[idx]
        hf = h_full_dict[idx]
        n_tok = int(hb.shape[0])
        pr = _init_acc()
        pc = _init_acc()

        for s0 in range(0, n_tok, step):
            s1 = min(n_tok, s0 + step)
            zb = lm_head(hb[s0:s1].to(device=p.device, dtype=p.dtype)).to(torch.float64)
            z1 = lm_head(h1[s0:s1].to(device=p.device, dtype=p.dtype)).to(torch.float64)
            z2 = lm_head(h2[s0:s1].to(device=p.device, dtype=p.dtype)).to(torch.float64)
            zf = lm_head(hf[s0:s1].to(device=p.device, dtype=p.dtype)).to(torch.float64)

            dz1 = z1 - zb
            dz2 = z2 - zb
            dzf = zf - zb
            res = dzf - (dz1 + dz2)

            pr["dot_z1_z2"] += float((dz1 * dz2).sum().item())
            pr["norm2_z1"] += float(dz1.pow(2).sum().item())
            pr["norm2_z2"] += float(dz2.pow(2).sum().item())
            pr["norm2_full"] += float(dzf.pow(2).sum().item())
            pr["norm2_resid"] += float(res.pow(2).sum().item())
            pr["n_tokens"] += float(s1 - s0)

            dz1_c = dz1 - dz1.mean(dim=-1, keepdim=True)
            dz2_c = dz2 - dz2.mean(dim=-1, keepdim=True)
            dzf_c = dzf - dzf.mean(dim=-1, keepdim=True)
            res_c = dzf_c - (dz1_c + dz2_c)

            pc["dot_z1_z2"] += float((dz1_c * dz2_c).sum().item())
            pc["norm2_z1"] += float(dz1_c.pow(2).sum().item())
            pc["norm2_z2"] += float(dz2_c.pow(2).sum().item())
            pc["norm2_full"] += float(dzf_c.pow(2).sum().item())
            pc["norm2_resid"] += float(res_c.pow(2).sum().item())
            pc["n_tokens"] += float(s1 - s0)

            del zb, z1, z2, zf, dz1, dz2, dzf, res, dz1_c, dz2_c, dzf_c, res_c

        for k in raw_tot:
            raw_tot[k] += pr[k]
            ctr_tot[k] += pc[k]
        per_problem_raw.append({
            "seq_idx": int(idx),
            "cosine_dz1_dz2": float(pr["dot_z1_z2"] / max(math.sqrt(pr["norm2_z1"] * pr["norm2_z2"]), 1e-30)),
            "additivity_residual_rel": float(pr["norm2_resid"] / max(pr["norm2_full"], 1e-30)),
        })
        per_problem_ctr.append({
            "seq_idx": int(idx),
            "cosine_dz1_dz2": float(pc["dot_z1_z2"] / max(math.sqrt(pc["norm2_z1"] * pc["norm2_z2"]), 1e-30)),
            "additivity_residual_rel": float(pc["norm2_resid"] / max(pc["norm2_full"], 1e-30)),
        })

    def _finalize(acc: Dict[str, float]) -> Dict[str, float]:
        nt = max(acc["n_tokens"], 1.0)
        cos_g = acc["dot_z1_z2"] / max(math.sqrt(acc["norm2_z1"] * acc["norm2_z2"]), 1e-30)
        return {
            "n_tokens": int(acc["n_tokens"]),
            "dot_dz_Z1_dz_Z2_total": float(acc["dot_z1_z2"]),
            "dot_dz_Z1_dz_Z2_per_tok": float(acc["dot_z1_z2"] / nt),
            "norm2_dz_Z1_total": float(acc["norm2_z1"]),
            "norm2_dz_Z1_per_tok": float(acc["norm2_z1"] / nt),
            "norm2_dz_Z2_total": float(acc["norm2_z2"]),
            "norm2_dz_Z2_per_tok": float(acc["norm2_z2"] / nt),
            "norm2_dz_full_total": float(acc["norm2_full"]),
            "norm2_dz_full_per_tok": float(acc["norm2_full"] / nt),
            "cosine_dz_Z1_dz_Z2": float(cos_g),
            "additivity_residual_rel": float(acc["norm2_resid"] / max(acc["norm2_full"], 1e-30)),
        }

    return {
        "n_problems": int(len(indices)),
        "seq_indices": [int(i) for i in indices],
        "raw_logits": _finalize(raw_tot),
        "centered_logits": _finalize(ctr_tot),
        "per_problem_raw": per_problem_raw,
        "per_problem_centered": per_problem_ctr,
    }


# ---------------------------------------------------------------------------
# 9. Statistics & Pre-Registered Decision Matrix (§3)
# ---------------------------------------------------------------------------

def _safe_wilcoxon(diff: np.ndarray) -> float:
    if diff.size == 0 or np.all(np.abs(diff) <= 1e-15):
        return 1.0
    if _scipy_wilcoxon is not None:
        try:
            res = _scipy_wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p = float(res.pvalue)
            return p if math.isfinite(p) else 1.0
        except Exception:
            return 1.0
    try:
        p = _pure_wilcoxon_pvalue(diff)
        return p if math.isfinite(p) else 1.0
    except Exception:
        return 1.0


def compute_arm_bootstrap_stats(
    arm_kl_per_seq: Sequence[float],
    arm_kl_sum_per_seq: Sequence[float],
    n_tok_per_seq: Sequence[int],
    base_kl_per_seq: Sequence[float],
    base_kl_sum_per_seq: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Macro/micro KL & closure with paired bootstrap 95% CIs and Wilcoxon p vs base."""
    a_kl = np.asarray(arm_kl_per_seq, dtype=np.float64)
    a_sum = np.asarray(arm_kl_sum_per_seq, dtype=np.float64)
    toks = np.asarray(n_tok_per_seq, dtype=np.float64)
    b_kl = np.asarray(base_kl_per_seq, dtype=np.float64)
    b_sum = np.asarray(base_kl_sum_per_seq, dtype=np.float64)
    n = a_kl.size

    macro_kl = float(np.mean(a_kl))
    micro_kl = float(np.sum(a_sum) / max(1.0, float(np.sum(toks))))
    base_macro = max(float(np.mean(b_kl)), 1e-30)
    base_micro = max(float(np.sum(b_sum) / max(1.0, float(np.sum(toks)))), 1e-30)
    macro_cl = float(1.0 - macro_kl / base_macro)
    micro_cl = float(1.0 - micro_kl / base_micro)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    am = a_kl[idx].mean(axis=1)
    bm = np.maximum(b_kl[idx].mean(axis=1), 1e-30)
    asum = a_sum[idx].sum(axis=1)
    bsum = np.maximum(b_sum[idx].sum(axis=1), 1e-30)
    tsum = np.maximum(toks[idx].sum(axis=1), 1.0)
    b_macro_cl = 1.0 - am / bm
    b_micro_cl = 1.0 - asum / bsum

    return {
        "macro_kl": macro_kl,
        "macro_kl_95ci": [float(np.quantile(am, 0.025)), float(np.quantile(am, 0.975))],
        "micro_kl": micro_kl,
        "micro_kl_95ci": [float(np.quantile(asum / tsum, 0.025)), float(np.quantile(asum / tsum, 0.975))],
        "macro_kl_closure": macro_cl,
        "macro_kl_closure_pp": float(100.0 * macro_cl),
        "macro_kl_closure_95ci": [float(np.quantile(b_macro_cl, 0.025)), float(np.quantile(b_macro_cl, 0.975))],
        "micro_kl_closure": micro_cl,
        "micro_kl_closure_95ci": [float(np.quantile(b_micro_cl, 0.025)), float(np.quantile(b_micro_cl, 0.975))],
        "wilcoxon_p_vs_base": float(_safe_wilcoxon(b_kl - a_kl)),
    }


def aggregate_multiseed_arms(
    seed_arms: Sequence[Tuple[int, Dict[str, Any]]],
    base_kl_per_seq: Sequence[float],
    base_kl_sum_per_seq: Sequence[float],
    n_tok_per_seq: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate K multi-seed arms preserving full `K x N` per-seed KL matrix."""
    if not seed_arms:
        raise ValueError("seed_arms must be non-empty")
    seeds = [int(s) for s, _ in seed_arms]
    runs = [r for _, r in seed_arms]
    kl_mat = np.asarray([r["kl_per_seq"] for r in runs], dtype=np.float64)  # [K, N]
    sum_mat = np.asarray([r["kl_sum_per_seq"] for r in runs], dtype=np.float64)
    base_macro = max(float(np.mean(base_kl_per_seq)), 1e-30)

    macro_kls = kl_mat.mean(axis=1)
    macro_cls_pp = 100.0 * (1.0 - macro_kls / base_macro)
    mean_kl_per_seq = kl_mat.mean(axis=0)
    mean_sum_per_seq = sum_mat.mean(axis=0)

    boot = compute_arm_bootstrap_stats(
        mean_kl_per_seq, mean_sum_per_seq, n_tok_per_seq, base_kl_per_seq, base_kl_sum_per_seq,
        n_boot=n_boot, seed=seed,
    )
    post_rms = [float(r["perturbation_stats"]["macro_post_rmsnorm_write_rms"]) for r in runs]
    act_rms = [float(r["perturbation_stats"]["macro_dy_act_rms"]) for r in runs]
    down_rms = [float(r["perturbation_stats"]["macro_dy_down_rms"]) for r in runs]
    test_ratios = [
        float(r["write_match"]["test_ratio"])
        for r in runs
        if isinstance(r.get("write_match"), dict) and r["write_match"].get("test_ratio") is not None
    ]
    seed_gate_valids = [
        bool(r["write_match"]["gate"]["valid"])
        for r in runs
        if isinstance(r.get("write_match"), dict) and isinstance(r["write_match"].get("gate"), dict)
    ]

    return {
        "n_seeds": int(len(seeds)),
        "seeds": seeds,
        "macro_kl_mean": float(np.mean(macro_kls)),
        "macro_kl_sd": float(np.std(macro_kls, ddof=1)) if len(seeds) > 1 else 0.0,
        "macro_kl_minmax": [float(np.min(macro_kls)), float(np.max(macro_kls))],
        "macro_closure_pp_per_seed": [float(x) for x in macro_cls_pp.tolist()],
        "macro_closure_pp_mean": float(np.mean(macro_cls_pp)),
        "macro_closure_pp_sd": float(np.std(macro_cls_pp, ddof=1)) if len(seeds) > 1 else 0.0,
        "macro_closure_pp_minmax": [float(np.min(macro_cls_pp)), float(np.max(macro_cls_pp))],
        "per_seed_kl_per_seq": kl_mat.tolist(),
        "kl_per_seq_mean": mean_kl_per_seq.tolist(),
        "bootstrap_stats": boot,
        "macro_post_rmsnorm_write_rms_per_seed": [float(x) for x in post_rms],
        "macro_post_rmsnorm_write_rms_mean": float(np.mean(post_rms)),
        "macro_post_rmsnorm_write_rms_sd": float(np.std(post_rms, ddof=1)) if len(seeds) > 1 else 0.0,
        "macro_dy_act_rms_mean": float(np.mean(act_rms)),
        "macro_dy_down_rms_mean": float(np.mean(down_rms)),
        "test_ratio_per_seed": test_ratios if test_ratios else None,
        "test_ratio_mean": float(np.mean(test_ratios)) if test_ratios else None,
        "test_ratio_minmax": [float(min(test_ratios)), float(max(test_ratios))] if test_ratios else None,
        "all_seed_write_gates_valid": bool(len(seed_gate_valids) == len(runs) and all(seed_gate_valids))
        if seed_gate_valids
        else None,
    }


def classify_2scale_write_match_gate(
    achieved_act_write: float,
    target_act_write: float,
    achieved_down_write: float,
    target_down_write: float,
    achieved_total_postnorm_write: float,
    target_total_postnorm_write: float,
    lo: float = 0.97,
    hi: float = 1.03,
) -> Dict[str, Any]:
    """Codex P0-2 independent 2-scale validation without dividing out any outer scalar.

    Validates actual applied `act_comp_ratio`, `down_comp_ratio`, AND `total_postnorm_ratio`
    independently against `[lo, hi]`:
      - All three valid -> `valid = True`, `status = "valid"`
      - Both component ratios valid, total post-RMSNorm misses (due to component cosine diff) ->
        `component_match_valid = True`, `total_write_match_valid = False`, `valid = False`,
        `status = "component_matched_total_write_incompatible_does_not_count"`
      - Either component ratio misses -> `component_match_valid = False`, `valid = False`,
        `status = "component_write_match_miss_does_not_count"` (never hides a component miss!).
    """
    act_gate = classify_write_match_gate(achieved_act_write, target_act_write, lo=lo, hi=hi)
    down_gate = classify_write_match_gate(achieved_down_write, target_down_write, lo=lo, hi=hi)
    total_gate = classify_write_match_gate(
        achieved_total_postnorm_write, target_total_postnorm_write, lo=lo, hi=hi
    )
    comp_valid = bool(act_gate["valid"] and down_gate["valid"])
    tot_valid = bool(total_gate["valid"])
    if comp_valid and tot_valid:
        status = "valid"
    elif comp_valid and (not tot_valid):
        status = "component_matched_total_write_incompatible_does_not_count"
    else:
        status = "component_write_match_miss_does_not_count"
    return {
        "ratio": total_gate["ratio"],
        "act_comp_ratio": act_gate["ratio"],
        "down_comp_ratio": down_gate["ratio"],
        "total_postnorm_ratio": total_gate["ratio"],
        "act_gate": act_gate,
        "down_gate": down_gate,
        "total_postnorm_gate": total_gate,
        "component_match_valid": comp_valid,
        "total_write_match_valid": tot_valid,
        "valid": bool(comp_valid and tot_valid),
        "status": status,
        "bounds": [float(lo), float(hi)],
    }


def evaluate_dose_match_verdict(
    arm_a_kl: Sequence[float],
    arm_b_kl: Sequence[float],
    base_kl: Sequence[float],
    achieved_write_a: float,
    target_write_b: float,
    equiv_margin_pp: float = 2.0,
    write_bounds: Tuple[float, float] = (0.97, 1.03),
    n_boot: int = 10000,
    seed: int = 42,
    label: str = "A_minus_B",
    achieved_write_per_seed: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Pre-registered Decision Rule §3.1 for `D = Closure(A) - Closure(B)` in percentage points.

    Explicit branches:
      1. If `achieved_write_a / target_write_b not in [0.97, 1.03]` OR (for multi-seed arms)
         ANY individual seed's `achieved_write_s / target_write_b not in [0.97, 1.03]` ->
         `verdict = "write_match_miss_does_not_count"`.
      2. Else paired bootstrap of `D` (in pp):
         - `95% CI(D) > 0` -> `"a_superior"`
         - `95% CI(D) < 0` -> `"b_superior"`
         - `90% CI(D) ⊂ [-equiv_margin_pp, +equiv_margin_pp]` -> `"equivalent"`
         - Otherwise -> `"unresolved"`.
    """
    w_gate = classify_write_match_gate(
        achieved_write=float(achieved_write_a),
        target_write=float(target_write_b),
        lo=float(write_bounds[0]),
        hi=float(write_bounds[1]),
    )
    per_seed_gates: Optional[List[Dict[str, Any]]] = None
    all_seed_writes_valid = True
    if achieved_write_per_seed is not None:
        per_seed_gates = [
            classify_write_match_gate(
                achieved_write=float(w_s),
                target_write=float(target_write_b),
                lo=float(write_bounds[0]),
                hi=float(write_bounds[1]),
            )
            for w_s in achieved_write_per_seed
        ]
        all_seed_writes_valid = bool(len(per_seed_gates) > 0 and all(g["valid"] for g in per_seed_gates))
    valid_write_match = bool(w_gate["valid"] and all_seed_writes_valid)

    a = np.asarray(arm_a_kl, dtype=np.float64)
    b = np.asarray(arm_b_kl, dtype=np.float64)
    base = np.asarray(base_kl, dtype=np.float64)
    if a.shape != b.shape or a.shape != base.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape}, {b.shape}, {base.shape}")
    base_mean = max(float(np.mean(base)), 1e-30)

    # Per-problem closure in pp relative to base_mean (for v6_common.paired_bootstrap_diff)
    a_cl_pp = 100.0 * (1.0 - a / base_mean)
    b_cl_pp = 100.0 * (1.0 - b / base_mean)
    pb_common = paired_bootstrap_diff(
        a_cl_pp, b_cl_pp, n_boot=n_boot, seed=seed, equiv_margin=float(equiv_margin_pp)
    )

    # Joint ratio bootstrap accounting for base_kl sampling variance too
    n = a.size
    rng = np.random.default_rng(int(seed) + 13)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    bm = np.maximum(base[idx].mean(axis=1), 1e-30)
    boot_d_pp = 100.0 * (b[idx].mean(axis=1) - a[idx].mean(axis=1)) / bm
    point_d_pp = float(100.0 * (np.mean(b) - np.mean(a)) / base_mean)
    ci95 = [float(np.quantile(boot_d_pp, 0.025)), float(np.quantile(boot_d_pp, 0.975))]
    ci90 = [float(np.quantile(boot_d_pp, 0.05)), float(np.quantile(boot_d_pp, 0.95))]
    w_p = float(_safe_wilcoxon(a - b))

    if not valid_write_match:
        verdict = str(w_gate["status"]) if not w_gate["valid"] else "write_match_miss_does_not_count"
    elif ci95[0] > 0.0:
        verdict = "a_superior"
    elif ci95[1] < 0.0:
        verdict = "b_superior"
    elif ci90[0] >= -abs(equiv_margin_pp) and ci90[1] <= abs(equiv_margin_pp):
        verdict = "equivalent"
    else:
        verdict = "unresolved"

    return {
        "label": label,
        "valid_write_match": valid_write_match,
        "write_match_gate": w_gate,
        "write_match_per_seed_gates": per_seed_gates,
        "point_diff_closure_pp": point_d_pp,
        "ratio_boot_ci95_pp": ci95,
        "ratio_boot_ci90_pp": ci90,
        "ratio_boot_se_pp": float(np.std(boot_d_pp, ddof=1)),
        "fixed_base_paired_bootstrap": pb_common,
        "wilcoxon_p": w_p,
        "equiv_margin_pp": float(equiv_margin_pp),
        "verdict": verdict,
    }


def evaluate_rotated_basis_verdict(
    nat_kl_per_seq: Sequence[float],
    rot_kl_per_seed_per_seq: Sequence[Sequence[float]],
    base_kl_per_seq: Sequence[float],
    rot_write_ratio_per_seed: Sequence[float],
    equiv_margin_pp: float = 2.0,
    write_bounds: Tuple[float, float] = (0.97, 1.03),
    n_boot: int = 10000,
    seed: int = 42,
    nat_rand78_kl_per_seed: Optional[Sequence[Sequence[float]]] = None,
    rot_rand78_kl_per_seed: Optional[Sequence[Sequence[float]]] = None,
    nat_rand78_write_ratio_per_seed: Optional[Sequence[float]] = None,
    rot_rand78_write_ratio_per_seed: Optional[Sequence[float]] = None,
    rot_act_comp_ratio_per_seed: Optional[Sequence[float]] = None,
    rot_down_comp_ratio_per_seed: Optional[Sequence[float]] = None,
    two_scale_subverdict: Optional[Dict[str, Any]] = None,
    label: str = "native_vs_rotated",
) -> Dict[str, Any]:
    """Pre-registered Decision Rule §3.2 for Rotated-Basis Privilege with full write-gate propagation:
      - Per-seed write-match validity gate across EVERY required arm/seed (never mean-only!):
        primary rotated arm, optional 2-scale component ratios (`act_comp_ratio`, `down_comp_ratio`,
        `total_postnorm_ratio`), `native_rand7.8_z1match`, `rotated_rand7.8_z1match`, and
        `two_scale_subverdict`.
      - Joint prompt x rotation Satterthwaite CI (95% & 90%).
      - Exact 1-draw `t_{K-1}` exchangeability test (`|t_raw|` vs `3.0414` at `K=5`).
      - Optional exact Difference-in-Differences `(Z1 - rand7.8)_nat - (Z1 - rand7.8)_rot`.
    """
    nat = np.asarray(nat_kl_per_seq, dtype=np.float64)
    rot = np.asarray(rot_kl_per_seed_per_seq, dtype=np.float64)  # [K, N]
    base = np.asarray(base_kl_per_seq, dtype=np.float64)
    if rot.ndim != 2 or rot.shape[1] != nat.shape[0] or nat.shape != base.shape:
        raise ValueError(f"Shape mismatch: nat={nat.shape}, rot={rot.shape}, base={base.shape}")

    K, N = int(rot.shape[0]), int(rot.shape[1])
    base_mean = max(float(np.mean(base)), 1e-30)
    lo_b, hi_b = float(write_bounds[0]), float(write_bounds[1])

    # 1. Primary rotated arm per-seed write-match gate (rejects [0.5, 1.5]!)
    w_ratios = [float(x) for x in rot_write_ratio_per_seed]
    if len(w_ratios) != K:
        raise ValueError(f"rot_write_ratio_per_seed length ({len(w_ratios)}) != K ({K})")
    seed_gates = [classify_write_match_gate(r, 1.0, lo=lo_b, hi=hi_b) for r in w_ratios]
    mean_w_gate = classify_write_match_gate(float(np.mean(w_ratios)), 1.0, lo=lo_b, hi=hi_b)
    primary_writes_valid = bool(mean_w_gate["valid"] and all(g["valid"] for g in seed_gates))

    write_gate_failures: List[str] = []
    if not primary_writes_valid:
        write_gate_failures.append("rot_seed_write_miss")

    # 2. Optional 2-scale independent component + total post-RMSNorm gates per seed
    two_scale_component_report: Optional[Dict[str, Any]] = None
    two_scale_gates_valid = True
    two_scale_incompatible_only = False
    if (rot_act_comp_ratio_per_seed is not None) or (rot_down_comp_ratio_per_seed is not None):
        if rot_act_comp_ratio_per_seed is None or rot_down_comp_ratio_per_seed is None:
            raise ValueError("Must supply both rot_act_comp_ratio_per_seed and rot_down_comp_ratio_per_seed")
        act_ratios = [float(x) for x in rot_act_comp_ratio_per_seed]
        down_ratios = [float(x) for x in rot_down_comp_ratio_per_seed]
        if len(act_ratios) != K or len(down_ratios) != K:
            raise ValueError(f"2-scale component ratio lengths ({len(act_ratios)}, {len(down_ratios)}) != K ({K})")
        ts_seed_gates = [
            classify_2scale_write_match_gate(
                achieved_act_write=act_ratios[k],
                target_act_write=1.0,
                achieved_down_write=down_ratios[k],
                target_down_write=1.0,
                achieved_total_postnorm_write=w_ratios[k],
                target_total_postnorm_write=1.0,
                lo=lo_b,
                hi=hi_b,
            )
            for k in range(K)
        ]
        comp_match_valid = bool(all(g["component_match_valid"] for g in ts_seed_gates))
        tot_match_valid = bool(primary_writes_valid and all(g["total_write_match_valid"] for g in ts_seed_gates))
        two_scale_gates_valid = bool(comp_match_valid and tot_match_valid)
        if comp_match_valid and tot_match_valid:
            ts_status = "valid"
        elif comp_match_valid and (not tot_match_valid):
            ts_status = "component_matched_total_write_incompatible_does_not_count"
            two_scale_incompatible_only = True
            write_gate_failures.append("two_scale_total_write_incompatible")
        else:
            ts_status = "component_write_match_miss_does_not_count"
            write_gate_failures.append("two_scale_component_miss")
        two_scale_component_report = {
            "act_comp_ratio_per_seed": act_ratios,
            "down_comp_ratio_per_seed": down_ratios,
            "total_postnorm_ratio_per_seed": w_ratios,
            "per_seed_gates": ts_seed_gates,
            "component_match_valid": comp_match_valid,
            "total_write_match_valid": tot_match_valid,
            "valid": two_scale_gates_valid,
            "status": ts_status,
        }

    # Closure per seed (pp) and difference D_k = C_nat - C_rot_k
    c_nat_pp = float(100.0 * (1.0 - np.mean(nat) / base_mean))
    c_rot_k_pp = 100.0 * (1.0 - rot.mean(axis=1) / base_mean)  # [K]
    d_k_pp = c_nat_pp - c_rot_k_pp                              # [K]
    d_bar = float(np.mean(d_k_pp))

    # Prompt-level variance via paired ratio bootstrap on mean(rot, axis=0) vs nat
    rot_mean_seq = rot.mean(axis=0)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, N, size=(int(n_boot), N))
    bm = np.maximum(base[idx].mean(axis=1), 1e-30)
    boot_prompt = 100.0 * (rot_mean_seq[idx].mean(axis=1) - nat[idx].mean(axis=1)) / bm
    var_prompt = float(np.var(boot_prompt, ddof=1)) if N > 1 else 0.0
    se_prompt = math.sqrt(max(var_prompt, 0.0))

    # Rotation-level variance across K Haar draws
    if K > 1:
        s_rot = float(np.std(c_rot_k_pp, ddof=1))
        var_rot_mean = (s_rot * s_rot) / float(K)
        se_rot_mean = s_rot / math.sqrt(float(K))

        # Exact 1-draw t_{K-1} test: C_nat vs K i.i.d. Haar draws
        df_rot = K - 1
        t_crit_student = float(student_t.ppf(0.975, df=df_rot))
        t_crit_raw = float(t_crit_student * math.sqrt(1.0 + 1.0 / float(K)))  # 3.0414 at K=5!
        if s_rot > 1e-15:
            t_raw = float(d_bar / s_rot)
            t_student = float(d_bar / (s_rot * math.sqrt(1.0 + 1.0 / float(K))))
            p_1draw = float(2.0 * student_t.sf(abs(t_student), df=df_rot))
        else:
            t_raw = float("inf") if abs(d_bar) > 1e-12 else 0.0
            t_student = float("inf") if abs(d_bar) > 1e-12 else 0.0
            p_1draw = 0.0 if abs(d_bar) > 1e-12 else 1.0
        half_1draw = t_crit_raw * s_rot
        one_draw_ci95 = [float(d_bar - half_1draw), float(d_bar + half_1draw)]
        passes_1draw_05 = bool(abs(t_raw) > t_crit_raw)
    else:
        s_rot = 0.0
        var_rot_mean = 0.0
        se_rot_mean = 0.0
        df_rot = 0
        t_crit_student = float("nan")
        t_crit_raw = float("nan")
        t_raw = float("nan")
        t_student = float("nan")
        p_1draw = float("nan")
        one_draw_ci95 = [float("nan"), float("nan")]
        passes_1draw_05 = False

    # Joint prompt x rotation Satterthwaite CI for mean difference
    var_joint = var_prompt + var_rot_mean
    se_joint = math.sqrt(max(var_joint, 0.0))
    if K > 1 and N > 1 and var_joint > 1e-30:
        denom_df = ((var_prompt ** 2) / max(N - 1, 1)) + ((var_rot_mean ** 2) / max(K - 1, 1))
        df_satt = float((var_joint ** 2) / max(denom_df, 1e-30))
        df_satt = max(1.0, min(df_satt, float((K - 1) + (N - 1))))
    elif N > 1:
        df_satt = float(N - 1)
    else:
        df_satt = 1.0

    t95_joint = float(student_t.ppf(0.975, df=df_satt))
    t90_joint = float(student_t.ppf(0.95, df=df_satt))
    ci95_joint = [float(d_bar - t95_joint * se_joint), float(d_bar + t95_joint * se_joint)]
    ci90_joint = [float(d_bar - t90_joint * se_joint), float(d_bar + t90_joint * se_joint)]
    w_p = float(_safe_wilcoxon(rot_mean_seq - nat))

    # 3. Optional Difference-in-Differences: (Z1 - rand7.8)_nat - (Z1 - rand7.8)_rot
    #    STRICTLY write-gated on EVERY individual native_rand7.8 and rotated_rand7.8 seed!
    did_report: Optional[Dict[str, Any]] = None
    did_writes_valid = True
    if nat_rand78_kl_per_seed is not None and rot_rand78_kl_per_seed is not None:
        nr = np.asarray(nat_rand78_kl_per_seed, dtype=np.float64)  # [Kn, N]
        rr = np.asarray(rot_rand78_kl_per_seed, dtype=np.float64)  # [Kr, N]
        Kn = int(nr.shape[0])
        Kr = int(rr.shape[0])

        if nat_rand78_write_ratio_per_seed is None or rot_rand78_write_ratio_per_seed is None:
            did_nat_valid = False
            did_rot_valid = False
            did_writes_valid = False
            did_nat_ratios: Optional[List[float]] = None
            did_rot_ratios: Optional[List[float]] = None
            did_nat_gates = None
            did_rot_gates = None
            write_gate_failures.append("missing_did_rand78_write_ratios")
        else:
            did_nat_ratios = [float(x) for x in nat_rand78_write_ratio_per_seed]
            did_rot_ratios = [float(x) for x in rot_rand78_write_ratio_per_seed]
            if len(did_nat_ratios) != Kn or len(did_rot_ratios) != Kr:
                raise ValueError(
                    f"DiD write ratio lengths ({len(did_nat_ratios)}, {len(did_rot_ratios)}) "
                    f"!= seed counts ({Kn}, {Kr})"
                )
            did_nat_gates = [classify_write_match_gate(r, 1.0, lo=lo_b, hi=hi_b) for r in did_nat_ratios]
            did_rot_gates = [classify_write_match_gate(r, 1.0, lo=lo_b, hi=hi_b) for r in did_rot_ratios]
            did_nat_mean_g = classify_write_match_gate(float(np.mean(did_nat_ratios)), 1.0, lo=lo_b, hi=hi_b)
            did_rot_mean_g = classify_write_match_gate(float(np.mean(did_rot_ratios)), 1.0, lo=lo_b, hi=hi_b)
            did_nat_valid = bool(did_nat_mean_g["valid"] and all(g["valid"] for g in did_nat_gates))
            did_rot_valid = bool(did_rot_mean_g["valid"] and all(g["valid"] for g in did_rot_gates))
            did_writes_valid = bool(did_nat_valid and did_rot_valid)
            if not did_nat_valid:
                write_gate_failures.append("native_rand78_seed_write_miss")
            if not did_rot_valid:
                write_gate_failures.append("rotated_rand78_seed_write_miss")

        # Closure(Z1) - Closure(rand7.8) = 100 * (KL_rand7.8 - KL_Z1) / base_mean
        nat_adv_k = 100.0 * (nr.mean(axis=1) - np.mean(nat)) / base_mean
        k_pair = min(K, Kr)
        rot_adv_k = 100.0 * (rr[:k_pair].mean(axis=1) - rot[:k_pair].mean(axis=1)) / base_mean
        did_point = float(np.mean(nat_adv_k) - np.mean(rot_adv_k))

        # Prompt bootstrap of DiD using mean across seeds
        nr_m = nr.mean(axis=0)
        rr_m = rr[:k_pair].mean(axis=0)
        rot_p_m = rot[:k_pair].mean(axis=0)
        boot_did = 100.0 * (
            (nr_m[idx].mean(axis=1) - nat[idx].mean(axis=1))
            - (rr_m[idx].mean(axis=1) - rot_p_m[idx].mean(axis=1))
        ) / bm
        v_p_did = float(np.var(boot_did, ddof=1)) if N > 1 else 0.0
        v_r_nat = float(np.var(nat_adv_k, ddof=1) / max(len(nat_adv_k), 1)) if len(nat_adv_k) > 1 else 0.0
        v_r_rot = float(np.var(rot_adv_k, ddof=1) / max(k_pair, 1)) if k_pair > 1 else 0.0
        se_did = math.sqrt(max(v_p_did + v_r_nat + v_r_rot, 0.0))
        df_did = max(1.0, float(k_pair - 1)) if (v_r_rot > 0.0 and k_pair > 1) else float(max(N - 1, 1))
        t95_did = float(student_t.ppf(0.975, df=df_did))
        did_ci95 = [float(did_point - t95_did * se_did), float(did_point + t95_did * se_did)]
        did_report = {
            "nat_z1_minus_rand78_pp": float(np.mean(nat_adv_k)),
            "rot_z1_minus_rand78_pp": float(np.mean(rot_adv_k)),
            "did_point_pp": did_point,
            "did_se_joint_pp": float(se_did),
            "did_ci95_joint_pp": did_ci95,
            "did_valid_write_match": bool(did_writes_valid),
            "nat_rand78_write_valid": bool(did_nat_valid),
            "rot_rand78_write_valid": bool(did_rot_valid),
            "nat_rand78_write_ratios": did_nat_ratios,
            "rot_rand78_write_ratios": did_rot_ratios,
            "nat_rand78_seed_gates": did_nat_gates,
            "rot_rand78_seed_gates": did_rot_gates,
            "did_excludes_zero_pos": bool(did_writes_valid and did_ci95[0] > 0.0),
            "did_excludes_zero_neg": bool(did_writes_valid and did_ci95[1] < 0.0),
        }

    # 4. Propagate two_scale_subverdict write-match / component gates directly into headline!
    two_scale_sub_valid = True
    two_scale_sub_incompatible_only = False
    if two_scale_subverdict is not None:
        two_scale_sub_valid = bool(two_scale_subverdict.get("valid_write_match", False))
        if not two_scale_sub_valid:
            sub_v = str(two_scale_subverdict.get("verdict", ""))
            if sub_v == "component_matched_total_write_incompatible_does_not_count":
                two_scale_sub_incompatible_only = True
                write_gate_failures.append("two_scale_subverdict_total_write_incompatible")
            else:
                write_gate_failures.append("two_scale_subverdict_write_miss")

    all_writes_valid = bool(
        primary_writes_valid and two_scale_gates_valid and did_writes_valid and two_scale_sub_valid
    )

    # Pre-registered Verdict (§3.2)
    if not all_writes_valid:
        if (
            two_scale_incompatible_only
            and did_writes_valid
            and two_scale_sub_valid
            and (two_scale_component_report is not None and two_scale_component_report["component_match_valid"])
        ):
            verdict = "component_matched_total_write_incompatible_does_not_count"
        elif (
            two_scale_sub_incompatible_only
            and primary_writes_valid
            and two_scale_gates_valid
            and did_writes_valid
        ):
            verdict = "component_matched_total_write_incompatible_does_not_count"
        else:
            verdict = "write_match_miss_does_not_count"
    else:
        two_scale_ok_pos = True
        two_scale_ok_neg = True
        two_scale_equiv = True
        if two_scale_subverdict is not None:
            two_scale_ok_pos = (
                two_scale_subverdict.get("valid_write_match", False)
                and two_scale_subverdict["joint_ci95_pp"][0] > 0.0
                and two_scale_subverdict["one_draw_t_test"]["passes_05"]
            )
            two_scale_ok_neg = (
                two_scale_subverdict.get("valid_write_match", False)
                and two_scale_subverdict["joint_ci95_pp"][1] < 0.0
                and two_scale_subverdict["one_draw_t_test"]["passes_05"]
            )
            ts_ci90 = two_scale_subverdict["joint_ci90_pp"]
            two_scale_equiv = (
                two_scale_subverdict.get("valid_write_match", False)
                and ts_ci90[0] >= -abs(equiv_margin_pp)
                and ts_ci90[1] <= abs(equiv_margin_pp)
            )

        did_ok_pos = True if did_report is None else bool(did_report["did_excludes_zero_pos"])
        did_ok_neg = True if did_report is None else bool(did_report["did_excludes_zero_neg"])

        if K < 2:
            verdict = "single_rotation_does_not_count"
        elif (ci95_joint[0] > 0.0) and passes_1draw_05 and two_scale_ok_pos and did_ok_pos:
            verdict = "native_basis_privileged"
        elif (ci95_joint[1] < 0.0) and passes_1draw_05 and two_scale_ok_neg and did_ok_neg:
            verdict = "rotated_basis_superior"
        elif (ci90_joint[0] >= -abs(equiv_margin_pp) and ci90_joint[1] <= abs(equiv_margin_pp)) and two_scale_equiv:
            verdict = "basis_invariant"
        else:
            verdict = "unresolved"

    return {
        "label": label,
        "K_rotations": K,
        "N_prompts": N,
        "valid_write_match": bool(all_writes_valid),
        "primary_writes_valid": bool(primary_writes_valid),
        "did_writes_valid": bool(did_writes_valid),
        "two_scale_subverdict_writes_valid": bool(two_scale_sub_valid),
        "component_match_valid": (
            two_scale_component_report["component_match_valid"]
            if two_scale_component_report is not None
            else (
                two_scale_subverdict.get("component_match_valid")
                if two_scale_subverdict is not None
                else None
            )
        ),
        "total_write_match_valid": (
            two_scale_component_report["total_write_match_valid"]
            if two_scale_component_report is not None
            else bool(primary_writes_valid)
        ),
        "write_gate_failures": write_gate_failures,
        "write_match_mean_gate": mean_w_gate,
        "write_match_per_seed_gates": seed_gates,
        "write_match_per_seed_ratios": w_ratios,
        "two_scale_component_report": two_scale_component_report,
        "native_closure_pp": c_nat_pp,
        "rotated_closure_pp_per_seed": [float(x) for x in c_rot_k_pp.tolist()],
        "rotated_closure_pp_mean": float(np.mean(c_rot_k_pp)),
        "rotated_closure_pp_sd": float(s_rot),
        "point_diff_nat_minus_rot_pp": d_bar,
        "se_prompt_pp": float(se_prompt),
        "se_rot_mean_pp": float(se_rot_mean),
        "se_joint_pp": float(se_joint),
        "df_satterthwaite": float(df_satt),
        "joint_ci95_pp": ci95_joint,
        "joint_ci90_pp": ci90_joint,
        "one_draw_t_test": {
            "df": int(df_rot),
            "t_stat_raw": float(t_raw),
            "t_crit_raw_05": float(t_crit_raw),
            "t_stat_studentized": float(t_student),
            "t_crit_studentized_05": float(t_crit_student),
            "p_val_two_sided": float(p_1draw),
            "one_draw_ci95_pp": one_draw_ci95,
            "passes_05": bool(passes_1draw_05),
        },
        "wilcoxon_p_nat_vs_rotmean": w_p,
        "did_report": did_report,
        "equiv_margin_pp": float(equiv_margin_pp),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 10. Frozen V5.2 Artifact Loader & HF Pure-FP32 Loader
# ---------------------------------------------------------------------------

def load_frozen_v5_2_inputs(v5_2_dir: Path) -> Dict[str, Any]:
    """Load frozen V5.2 E3 dev/test rollouts, `tau_map`, and `static_top7.8_f1_indices`."""
    cot_path = v5_2_dir / "v5_2_e3_clean_cot_rollouts.json"
    if not cot_path.exists():
        raise FileNotFoundError(f"Frozen V5.2 CoT rollouts missing: {cot_path}")
    cot_data = json.loads(cot_path.read_text(encoding="utf-8"))
    cfg_hash = str(cot_data.get("config_hash", "e218f38df8d54656"))

    dev_path = v5_2_dir / f"v5_2_e3_shard_dev_{cfg_hash}.json"
    calib_json_path = v5_2_dir / f"v5_2_e3_shard_calib_{cfg_hash}.json"
    calib_pt_path = v5_2_dir / f"v5_2_e3_shard_calib_tensors_{cfg_hash}.pt"
    for p in (dev_path, calib_json_path, calib_pt_path):
        if not p.exists():
            raise FileNotFoundError(f"Frozen V5.2 artifact missing: {p}")

    dev_data = json.loads(dev_path.read_text(encoding="utf-8"))
    calib_json = json.loads(calib_json_path.read_text(encoding="utf-8"))
    calib_pt = torch.load(calib_pt_path, map_location="cpu", weights_only=True)

    assert dev_data.get("config_hash") == cfg_hash
    assert calib_json.get("config_hash") == cfg_hash
    assert calib_pt.get("config_hash") == cfg_hash

    dev_rollouts = list(dev_data["rl_zero_math"]["records"])
    test_rollouts = list(cot_data["rollouts"])
    dev_ids = {str(r["problem_id"]) for r in dev_rollouts}
    test_ids = {str(r["problem_id"]) for r in test_rollouts}
    assert dev_ids.isdisjoint(test_ids), "Frozen V5.2 dev & test problem IDs must be strictly disjoint!"

    tau_map = {int(k): v.to(torch.float32).clone() for k, v in calib_pt["tau_map"].items()}
    static_f1_indices = {
        int(k): [int(i) for i in v]
        for k, v in calib_json["static_top7.8_f1_indices"].items()
    }
    k_static = int(calib_json["k_static"])

    return {
        "v5_2_config_hash": cfg_hash,
        "dependency_paths": [dev_path, cot_path, calib_pt_path, calib_json_path],
        "dev_rollouts": dev_rollouts,
        "test_rollouts": test_rollouts,
        "tau_map": tau_map,
        "static_top7.8_f1_indices": static_f1_indices,
        "k_static": k_static,
    }


def load_hf_model_fp32(
    repo_id: str,
    revision: str,
    device: torch.device,
    use_eager_attn: bool = True,
) -> nn.Module:
    from transformers import AutoModelForCausalLM

    _log(f"Loading {repo_id} @ {revision[:12]} in pure torch.float32 on {device}...")
    kwargs: Dict[str, Any] = {
        "revision": revision,
        "torch_dtype": torch.float32,
        "device_map": None,
    }
    if use_eager_attn:
        kwargs["attn_implementation"] = "eager"
    try:
        model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 11. Main 6-Block Orchestrator (Real GPU & Injectable CPU Test Entry Point)
# ---------------------------------------------------------------------------

def run_v6_exp1(
    *,
    out_dir: Path,
    v5_2_dir: Path = DEFAULT_V5_2_DIR,
    blocks: Optional[Set[int]] = None,
    max_batch_tokens: int = 8192,
    max_bs: int = 8,
    kl_chunk_size: int = 128,
    max_coupled_iters: int = 3,
    n_boot: int = 10000,
    n_logit_diag: int = 32,
    smoke: bool = False,
    force: bool = False,
    device_str: str = "cuda",
    # Optional injectable objects for CPU synthetic tests (leave None for real OLMo-3 runs!)
    injected_models: Optional[Tuple[nn.Module, nn.Module]] = None,
    injected_inputs: Optional[Dict[str, Any]] = None,
    pad_token_id: int = OFFICIAL_PAD_TOKEN_ID,
) -> Dict[str, Any]:
    """Execute V6-Exp1 across the selected blocks with full Audit-Gate-0 invariants."""
    t0_all = time.time()
    backend_info = enforce_pure_fp32_no_tf32()
    git_prov = get_git_provenance()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards_v6_exp1"
    shards_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    active_blocks = set(ALL_BLOCKS) if blocks is None else set(blocks)

    rot_seeds_k5 = ROT_SEEDS_K5[:2] if smoke else ROT_SEEDS_K5
    rot_seeds_k3 = ROT_SEEDS_K3[:2] if smoke else ROT_SEEDS_K3
    rand_seeds_k3 = RAND_SEEDS_K3[:2] if smoke else RAND_SEEDS_K3
    if smoke:
        n_boot = min(n_boot, 200)
        n_logit_diag = min(n_logit_diag, 4)

    # 1. Load frozen V5.2 inputs (or injected test inputs) & transitive scientific helper paths (Codex P0-5)
    core_helper_paths = get_core_scientific_helper_paths([
        Path(__file__).resolve(),
        _V5_2_E3_HELPER_PATH,
        _LIB_SCHEMA_PATH,
        _LIB_STATS_PATH,
    ])
    if injected_inputs is not None:
        v5_inputs = dict(injected_inputs)
        dep_files: List[Path] = list(core_helper_paths) + [
            Path(p) for p in v5_inputs.get("dependency_paths", [])
        ]
    else:
        v5_inputs = load_frozen_v5_2_inputs(Path(v5_2_dir))
        dep_files = list(core_helper_paths) + list(v5_inputs["dependency_paths"])

    dev_rollouts = list(v5_inputs["dev_rollouts"])
    test_rollouts = list(v5_inputs["test_rollouts"])
    if smoke:
        dev_rollouts = dev_rollouts[:4]
        test_rollouts = test_rollouts[:4]

    tau_map: Dict[int, torch.Tensor] = {int(k): v.to(torch.float32) for k, v in v5_inputs["tau_map"].items()}
    static_f1_indices: Dict[int, List[int]] = {
        int(k): [int(i) for i in v] for k, v in v5_inputs["static_top7.8_f1_indices"].items()
    }
    k_static = int(v5_inputs["k_static"])

    # 2. Compute full dependency-hashed fingerprint (config + all transitive scientific helpers +
    #    frozen inputs + backend flags including torch_version & transformers_version)
    config_dict = {
        "script_version": SCRIPT_VERSION,
        "base_repo": BASE_REPO if injected_models is None else "injected_synthetic_base",
        "base_sha": BASE_SHA if injected_models is None else "synthetic",
        "rl_repo": RL_REPO if injected_models is None else "injected_synthetic_rl",
        "rl_sha": RL_SHA if injected_models is None else "synthetic",
        "v5_2_config_hash": str(v5_inputs.get("v5_2_config_hash", "synthetic")),
        "q_zone2": float(Q_ZONE2),
        "n_dev": int(len(dev_rollouts)),
        "n_kl": int(len(test_rollouts)),
        "max_batch_tokens": int(max_batch_tokens),
        "max_bs": int(max_bs),
        "max_coupled_iters": int(max_coupled_iters),
        "rot_seeds_k5": list(rot_seeds_k5),
        "rot_seeds_k3": list(rot_seeds_k3),
        "rand_seeds_k3": list(rand_seeds_k3),
        "pad_token_id": int(pad_token_id),
        "smoke": bool(smoke),
    }
    fp_info = compute_dependency_fingerprint(
        config=config_dict,
        dependency_files=dep_files,
        extra_hashes={
            "backend_flags": sha256_json_obj(backend_info),
            "torch_version": str(backend_info.get("torch_version")),
            "transformers_version": str(backend_info.get("transformers_version")),
            "dev_problem_ids": sha256_json_obj([r["problem_id"] for r in dev_rollouts]),
            "test_problem_ids": sha256_json_obj([r["problem_id"] for r in test_rollouts]),
        },
        include_v6_common=True,
    )
    fp = fp_info["run_fingerprint"]
    fp_full = fp_info["run_fingerprint_full"]
    _log(
        f"Run fingerprint={fp} | blocks={sorted(active_blocks)} | n_dev={len(dev_rollouts)} "
        f"| n_kl={len(test_rollouts)} | smoke={smoke} | device={device}"
    )

    # Atomic per-arm shard cache helpers
    def _arm_shard_path(arm_name: str) -> Path:
        return shards_dir / f"{arm_name}_{fp}.json"

    def _load_arm_cache(arm_name: str) -> Optional[Dict[str, Any]]:
        return load_verified_cache(_arm_shard_path(arm_name), expected_fingerprint=fp, expected_full=fp_full, force=force)

    def _save_arm_cache(arm_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        stamped = {
            "arm_name": arm_name,
            "run_fingerprint": fp,
            "run_fingerprint_full": fp_full,
            **payload,
        }
        atomic_write_json(_arm_shard_path(arm_name), stamped)
        return stamped

    # 3. Load BOTH models in pure FP32
    if injected_models is not None:
        base_model, rl_model = injected_models
        base_model.to(device=device, dtype=torch.float32).eval()
        rl_model.to(device=device, dtype=torch.float32).eval()
    else:
        base_model = load_hf_model_fp32(BASE_REPO, BASE_SHA, device=device, use_eager_attn=True)
        rl_model = load_hf_model_fp32(RL_REPO, RL_SHA, device=device, use_eager_attn=True)

    base_ad = MLPAdapter.from_model(base_model)
    rl_ad = MLPAdapter.from_model(rl_model)
    n_layers = base_ad.n_layers
    d_mlp = base_ad.d_mlp

    # 4. Capture RL hidden states & clean-Base common eligibility/native support (dev & test)
    _log("Capturing RL hidden states (test) and frozen clean-Base native support + common eligibility (dev & test)...")
    rl_h_test_cpu = capture_rl_hidden_states_fp32(
        rl_model, test_rollouts, device, pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=1
    )
    # First run with bs=1 for clean capture before parity gate OR run clean capture on test then gate!
    base_h_test_cpu, test_nat_cache, test_elig_stats = capture_clean_base_native_support_fp32(
        base_model, base_ad, tau_map, test_rollouts, device,
        pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=1, capture_hidden=True,
    )
    _, dev_nat_cache, dev_elig_stats = capture_clean_base_native_support_fp32(
        base_model, base_ad, tau_map, dev_rollouts, device,
        pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=1, capture_hidden=False,
    )
    _log(
        f"Common clean-Base eligibility: test frac_ineligible_cot={test_elig_stats['frac_ineligible_cot']:.6f} "
        f"({test_elig_stats['total_ineligible_cot_layer_tokens']}/{test_elig_stats['total_cot_layer_tokens']}), "
        f"dev frac_ineligible_cot={dev_elig_stats['frac_ineligible_cot']:.6f}"
    )

    checks: Dict[str, Any] = {
        "common_eligibility": {"test": test_elig_stats, "dev": dev_elig_stats},
    }
    arms: Dict[str, Dict[str, Any]] = {}
    calibrations: Dict[str, Dict[str, Any]] = {}
    logit_diag_h: Dict[str, Dict[int, torch.Tensor]] = {}
    logit_cap_indices: Set[int] = set(range(min(int(n_logit_diag), len(test_rollouts))))

    try:
        # 5. Startup Batch Parity Gate (bs=1 vs dynamic right-padded batching)
        eff_max_bs, parity_rep = run_startup_batch_parity_gate(
            base_model=base_model,
            rl_model=rl_model,
            base_adapter=base_ad,
            rl_adapter=rl_ad,
            rollouts=test_rollouts,
            rl_h_pred_cpu=rl_h_test_cpu,
            nat_support_cache=test_nat_cache,
            device=device,
            pad_token_id=pad_token_id,
            max_batch_tokens=max_batch_tokens,
            max_bs=max_bs,
            kl_chunk_size=kl_chunk_size,
        )
        checks["startup_batch_parity_gate"] = parity_rep

        # Helper to run OR resume a single test arm with exact write-match reporting
        def _eval_or_load_arm(
            arm_name: str,
            *,
            block_id: int,
            arm_kind: str,
            policy: Optional[str] = None,
            s_act_map: Optional[Mapping[int, float]] = None,
            s_down_map: Optional[Mapping[int, float]] = None,
            alpha_scalar: float = 1.0,
            seed: int = 42,
            static_indices_map: Optional[Mapping[int, Sequence[int]]] = None,
            rot_pack: Optional[RotatedSeedPack] = None,
            rot_support_cache: Optional[FrozenMaskSupportCache] = None,
            completion_only: bool = False,
            also_fp32_kl: bool = False,
            calib_info: Optional[Dict[str, Any]] = None,
            target_arm_for_test_ratio: Optional[str] = None,
            target_scale_mult: float = 1.0,
            validate_2scale_components: bool = False,
            extrapolation: bool = False,
            capture_for_logit_diag: bool = False,
        ) -> Dict[str, Any]:
            cached = _load_arm_cache(arm_name)
            if cached is not None and not capture_for_logit_diag:
                if arm_name.startswith("sym_excl__") or "__sym_excl__" in arm_name:
                    assert cached.get("policy") == "symmetric_exclusion"
                    assert float(cached["perturbation_stats"].get("total_ineligible_write_energy", 0.0)) == 0.0
                    assert int(cached["perturbation_stats"].get("total_mask_ones_on_ineligible_cot", 0)) == 0
                arms[arm_name] = cached
                _log(f"  [CACHE HIT] {arm_name}: macro_KL={cached['macro_kl']:.6f}")
                return cached

            if arm_name.startswith("sym_excl__") or "__sym_excl__" in arm_name:
                assert policy == "symmetric_exclusion", (
                    f"Arm {arm_name!r} carries sym_excl__ prefix but got policy={policy!r}"
                )

            ctx = V6MLPInterventionContext(
                base_adapter=base_ad,
                rl_adapter=rl_ad,
                arm_kind=arm_kind,
                policy=policy,
                s_act_map=s_act_map,
                s_down_map=s_down_map,
                alpha_scalar=alpha_scalar,
                seed=seed,
                static_indices_map=static_indices_map,
                rot_pack=rot_pack,
                completion_only=completion_only,
                log_perturbations=(arm_kind != "base"),
                collect_6scalars=False,
                apply_perturbation=True,
            )
            with ctx:
                res = evaluate_arm_kl_fp64(
                    base_model=base_model,
                    rl_lm_head=rl_model.lm_head,
                    rl_h_pred_cpu=rl_h_test_cpu,
                    rollouts=test_rollouts,
                    device=device,
                    hook_ctx=ctx if arm_kind != "base" else None,
                    nat_support_cache=test_nat_cache,
                    rot_support_cache=rot_support_cache,
                    pad_token_id=pad_token_id,
                    max_batch_tokens=max_batch_tokens,
                    max_bs=eff_max_bs,
                    kl_chunk_size=kl_chunk_size,
                    also_compute_fp32_kl=also_fp32_kl,
                    capture_h_indices=logit_cap_indices if capture_for_logit_diag else None,
                )
            if capture_for_logit_diag:
                logit_diag_h[arm_name] = res.pop("_captured_h_cpu")

            if arm_kind == "base":
                res["perturbation_stats"] = {
                    "macro_post_rmsnorm_write_rms": 0.0,
                    "macro_pre_norm_dy_rms": 0.0,
                    "macro_dy_act_rms": 0.0,
                    "macro_dy_down_rms": 0.0,
                    "macro_dy_sum_rms": 0.0,
                    "macro_dy_down_over_dy_act_rms": 0.0,
                    "macro_dy_act_down_cosine_global": 0.0,
                    "per_layer_post_rmsnorm_write_rms": {str(l): 0.0 for l in range(n_layers)},
                    "per_layer_dy_act_rms": {str(l): 0.0 for l in range(n_layers)},
                    "per_layer_dy_down_rms": {str(l): 0.0 for l in range(n_layers)},
                    "mean_mask_density_cot": 0.0,
                    "total_cot_layer_tokens": int(test_elig_stats["total_cot_layer_tokens"]),
                    "total_ineligible_cot_layer_tokens": int(test_elig_stats["total_ineligible_cot_layer_tokens"]),
                    "frac_ineligible_cot": float(test_elig_stats["frac_ineligible_cot"]),
                    "total_mask_ones_on_ineligible_cot": 0,
                    "total_ineligible_pre_write_energy": 0.0,
                    "total_ineligible_post_write_energy": 0.0,
                    "total_ineligible_write_energy": 0.0,
                    "total_overlap_with_orig_z1_cot": 0,
                    "total_mask_ones_cot": 0,
                }

            if policy == "symmetric_exclusion":
                assert float(res["perturbation_stats"]["total_ineligible_write_energy"]) == 0.0, (
                    f"sym_excl__ arm {arm_name!r} wrote non-zero energy onto ineligible tokens!"
                )
                assert int(res["perturbation_stats"]["total_mask_ones_on_ineligible_cot"]) == 0

            res["block_id"] = int(block_id)
            res["arm_kind"] = arm_kind
            res["policy"] = policy
            res["completion_only"] = bool(completion_only)
            res["extrapolation"] = bool(extrapolation)
            if calib_info is not None:
                res["calibration"] = calib_info

            # Attach held-out test write-match gate if a target arm is specified
            if target_arm_for_test_ratio is not None and target_arm_for_test_ratio in arms:
                t_ps = arms[target_arm_for_test_ratio]["perturbation_stats"]
                a_ps = res["perturbation_stats"]
                t_macro = float(t_ps["macro_post_rmsnorm_write_rms"]) * float(target_scale_mult)
                a_macro = float(a_ps["macro_post_rmsnorm_write_rms"])
                t_per_l = {k: float(v) * float(target_scale_mult) for k, v in t_ps["per_layer_post_rmsnorm_write_rms"].items()}
                if validate_2scale_components:
                    t_act_m = float(t_ps["macro_dy_act_rms"]) * float(target_scale_mult)
                    t_down_m = float(t_ps["macro_dy_down_rms"]) * float(target_scale_mult)
                    a_act_m = float(a_ps["macro_dy_act_rms"])
                    a_down_m = float(a_ps["macro_dy_down_rms"])
                    t_act_l = {k: float(v) * float(target_scale_mult) for k, v in t_ps["per_layer_dy_act_rms"].items()}
                    t_down_l = {k: float(v) * float(target_scale_mult) for k, v in t_ps["per_layer_dy_down_rms"].items()}
                    g2s = classify_2scale_write_match_gate(
                        achieved_act_write=a_act_m,
                        target_act_write=t_act_m,
                        achieved_down_write=a_down_m,
                        target_down_write=t_down_m,
                        achieved_total_postnorm_write=a_macro,
                        target_total_postnorm_write=t_macro,
                        lo=0.97,
                        hi=1.03,
                    )
                    res["write_match"] = {
                        "target_arm": target_arm_for_test_ratio,
                        "target_scale_mult": float(target_scale_mult),
                        "dev_ratio": float(calib_info["dev_ratio"]) if calib_info is not None else None,
                        "dev_act_comp_ratio": float(calib_info["dev_act_comp_ratio"])
                        if (calib_info is not None and calib_info.get("dev_act_comp_ratio") is not None)
                        else None,
                        "dev_down_comp_ratio": float(calib_info["dev_down_comp_ratio"])
                        if (calib_info is not None and calib_info.get("dev_down_comp_ratio") is not None)
                        else None,
                        "dev_per_layer_ratio_minmax": calib_info.get("dev_per_layer_ratio_minmax") if calib_info is not None else None,
                        "test_ratio": g2s["total_postnorm_ratio"],
                        "total_postnorm_ratio": g2s["total_postnorm_ratio"],
                        "act_comp_ratio": g2s["act_comp_ratio"],
                        "down_comp_ratio": g2s["down_comp_ratio"],
                        "component_match_valid": g2s["component_match_valid"],
                        "total_write_match_valid": g2s["total_write_match_valid"],
                        "test_per_layer_ratio_minmax": _ratio_minmax(a_ps["per_layer_post_rmsnorm_write_rms"], t_per_l),
                        "test_act_per_layer_ratio_minmax": _ratio_minmax(a_ps["per_layer_dy_act_rms"], t_act_l),
                        "test_down_per_layer_ratio_minmax": _ratio_minmax(a_ps["per_layer_dy_down_rms"], t_down_l),
                        "gate": g2s,
                    }
                else:
                    w_gate = classify_write_match_gate(a_macro, t_macro, lo=0.97, hi=1.03)
                    res["write_match"] = {
                        "target_arm": target_arm_for_test_ratio,
                        "target_scale_mult": float(target_scale_mult),
                        "dev_ratio": float(calib_info["dev_ratio"]) if calib_info is not None else None,
                        "dev_per_layer_ratio_minmax": calib_info.get("dev_per_layer_ratio_minmax") if calib_info is not None else None,
                        "test_ratio": w_gate["ratio"],
                        "test_per_layer_ratio_minmax": _ratio_minmax(a_ps["per_layer_post_rmsnorm_write_rms"], t_per_l),
                        "gate": w_gate,
                    }

            saved = _save_arm_cache(arm_name, res)
            arms[arm_name] = saved
            b_mkl = float(arms["base"]["macro_kl"]) if "base" in arms else max(float(saved["macro_kl"]), 1e-30)
            cl_pp = 100.0 * (1.0 - float(saved["macro_kl"]) / max(b_mkl, 1e-30))
            w_rms = float(saved["perturbation_stats"]["macro_post_rmsnorm_write_rms"])
            tr = saved.get("write_match", {}).get("test_ratio")
            tr_s = f", test_ratio={tr:.4f}" if tr is not None else ""
            _log(f"  [{arm_name}] macro_KL={saved['macro_kl']:.6f} (closure={cl_pp:+.2f} pp), post_RMS={w_rms:.5f}{tr_s}")
            return saved

        # Helper to measure coupled dev reference write for any anchor arm
        def _measure_dev_anchor(
            anchor_label: str,
            arm_kind: str,
            policy: Optional[str],
            seed: int = 42,
            static_indices_map: Optional[Mapping[int, Sequence[int]]] = None,
            completion_only: bool = False,
        ) -> Dict[str, Any]:
            ctx_a = V6MLPInterventionContext(
                base_adapter=base_ad,
                rl_adapter=rl_ad,
                arm_kind=arm_kind,
                policy=policy,
                seed=seed,
                static_indices_map=static_indices_map,
                completion_only=completion_only,
                log_perturbations=True,
                collect_6scalars=False,
                apply_perturbation=True,
            )
            with ctx_a:
                st = evaluate_arm_write_only_fp32(
                    base_model, dev_rollouts, device, ctx_a,
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                )
            _log(
                f"  [DEV ANCHOR {anchor_label}] post_RMS={st['macro_post_rmsnorm_write_rms']:.5f} "
                f"(dy_act={st['macro_dy_act_rms']:.5f}, dy_down={st['macro_dy_down_rms']:.5f})"
            )
            return st

        # Helper to skip redundant dev calibration when an arm's verified shard already exists!
        def _maybe_resume_arm(arm_name: str, capture_for_logit_diag: bool = False) -> Optional[Dict[str, Any]]:
            if capture_for_logit_diag:
                return None
            cached = _load_arm_cache(arm_name)
            if cached is not None:
                if arm_name.startswith("sym_excl__") or "__sym_excl__" in arm_name:
                    assert cached.get("policy") == "symmetric_exclusion"
                    assert float(cached["perturbation_stats"].get("total_ineligible_write_energy", 0.0)) == 0.0
                    assert int(cached["perturbation_stats"].get("total_mask_ones_on_ineligible_cot", 0)) == 0
                arms[arm_name] = cached
                if isinstance(cached.get("calibration"), dict):
                    calibrations[arm_name] = cached["calibration"]
                _log(f"  [CACHE HIT] {arm_name}: macro_KL={cached['macro_kl']:.6f}")
                return cached
            return None

        # Check if logit additivity diagnostic is already cached with verified fingerprint
        logit_diag_cache_path = shards_dir / f"_logit_additivity_{fp}.json"
        cached_logit_diag = load_verified_cache(
            logit_diag_cache_path, expected_fingerprint=fp, expected_full=fp_full, force=force
        )
        need_logit_diag = (0 in active_blocks) and (1 in active_blocks) and (cached_logit_diag is None)

        # ------------------------------------------------------------------
        # BLOCK 0: Core Anchors (Always ensure `base` and `sym_excl__zone1` exist!)
        # ------------------------------------------------------------------
        _log("=== Block 0: Core Anchors ===")
        base_res = _eval_or_load_arm(
            "base", block_id=0, arm_kind="base", also_fp32_kl=True,
            capture_for_logit_diag=need_logit_diag,
        )
        if "fp64_vs_fp32_kl_audit" in base_res:
            aud = base_res["fp64_vs_fp32_kl_audit"]
            checks["fp64_vs_fp32_kl_audit"] = aud
            _log(
                f"  [FP64 vs FP32 KL AUDIT on base] |macro_fp64 - macro_fp32|={aud['abs_macro_diff']:.3e}, "
                f"|micro_fp64 - micro_fp32|={aud['abs_micro_diff']:.3e}, max_seq={aud['max_per_seq_abs_diff']:.3e}"
            )

        dev_anchor_sym_z1 = _measure_dev_anchor("sym_excl__zone1", "zone1", "symmetric_exclusion")
        _eval_or_load_arm(
            "sym_excl__zone1", block_id=0, arm_kind="zone1", policy="symmetric_exclusion",
            capture_for_logit_diag=need_logit_diag,
        )

        if 0 in active_blocks:
            _eval_or_load_arm(
                "sym_excl__zone2_all", block_id=0, arm_kind="zone2_all", policy="symmetric_exclusion",
                capture_for_logit_diag=need_logit_diag,
            )
            if _maybe_resume_arm("sym_excl__zone2_postnorm_matched") is None:
                cal_z2_pn = calibrate_fixed_dy_arm_dev_fp32(
                    label="sym_excl__zone2_postnorm_matched",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="zone2_all", policy="symmetric_exclusion",
                    target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["sym_excl__zone2_postnorm_matched"] = cal_z2_pn
                _eval_or_load_arm(
                    "sym_excl__zone2_postnorm_matched", block_id=0, arm_kind="zone2_all",
                    policy="symmetric_exclusion",
                    s_act_map=cal_z2_pn["s_act_map"], s_down_map=cal_z2_pn["s_down_map"],
                    calib_info=cal_z2_pn, target_arm_for_test_ratio="sym_excl__zone1",
                )

            if _maybe_resume_arm("sym_excl__zone2_uniform_z1match") is None:
                cal_z2_unif = calibrate_fixed_dy_arm_dev_fp32(
                    label="sym_excl__zone2_uniform_z1match",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="zone2_all", policy="symmetric_exclusion",
                    target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="global",
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["sym_excl__zone2_uniform_z1match"] = cal_z2_unif
                _eval_or_load_arm(
                    "sym_excl__zone2_uniform_z1match", block_id=0, arm_kind="zone2_all",
                    policy="symmetric_exclusion",
                    s_act_map=cal_z2_unif["s_act_map"], s_down_map=cal_z2_unif["s_down_map"],
                    calib_info=cal_z2_unif, target_arm_for_test_ratio="sym_excl__zone1",
                )

        # ------------------------------------------------------------------
        # BLOCK 1: Full-MLP Outscale, Nonlinear Weight-Interp & Random-92.2
        #   (Policy-1 symmetric_exclusion gated by common clean-Base eligible_native[L]!)
        # ------------------------------------------------------------------
        if 1 in active_blocks:
            _log("=== Block 1: Full-MLP Outscale, Nonlinear Weight-Interp & Random-92.2 ===")
            for a_tag, a_val in (
                ("sym_excl__full_mlp_outscale_0.125", 0.125),
                ("sym_excl__full_mlp_outscale_0.25", 0.25),
                ("sym_excl__full_mlp_outscale_0.75", 0.75),
                ("sym_excl__full_mlp_outscale_1.00", 1.00),
            ):
                _eval_or_load_arm(
                    a_tag, block_id=1, arm_kind="full_mlp_outscale", policy="symmetric_exclusion",
                    alpha_scalar=a_val,
                    capture_for_logit_diag=(need_logit_diag and a_tag == "sym_excl__full_mlp_outscale_1.00"),
                )
            # Keep explicit unfiltered full-MLP reference arm clearly distinguished
            _eval_or_load_arm(
                "unfiltered__full_mlp_outscale_1.00", block_id=1, arm_kind="full_mlp_outscale",
                policy="unfiltered_partition", alpha_scalar=1.00,
            )

            if _maybe_resume_arm("sym_excl__full_mlp_outscale_global_z1match") is None:
                cal_full_glob = calibrate_fixed_dy_arm_dev_fp32(
                    label="sym_excl__full_mlp_outscale_global_z1match",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="full_mlp_outscale", policy="symmetric_exclusion",
                    target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="global",
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["sym_excl__full_mlp_outscale_global_z1match"] = cal_full_glob
                _eval_or_load_arm(
                    "sym_excl__full_mlp_outscale_global_z1match", block_id=1, arm_kind="full_mlp_outscale",
                    policy="symmetric_exclusion",
                    s_act_map=cal_full_glob["s_act_map"], s_down_map=cal_full_glob["s_down_map"],
                    calib_info=cal_full_glob, target_arm_for_test_ratio="sym_excl__zone1",
                )

            if _maybe_resume_arm("sym_excl__full_mlp_outscale_perlayer_z1match") is None:
                cal_full_pl = calibrate_fixed_dy_arm_dev_fp32(
                    label="sym_excl__full_mlp_outscale_perlayer_z1match",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="full_mlp_outscale", policy="symmetric_exclusion",
                    target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["sym_excl__full_mlp_outscale_perlayer_z1match"] = cal_full_pl
                _eval_or_load_arm(
                    "sym_excl__full_mlp_outscale_perlayer_z1match", block_id=1, arm_kind="full_mlp_outscale",
                    policy="symmetric_exclusion",
                    s_act_map=cal_full_pl["s_act_map"], s_down_map=cal_full_pl["s_down_map"],
                    calib_info=cal_full_pl, target_arm_for_test_ratio="sym_excl__zone1",
                )

            # Nonlinear SwiGLU weight_interp under Policy-1 symmetric_exclusion (direct dev evaluation!)
            _eval_or_load_arm(
                "sym_excl__full_mlp_wtinterp_0.25", block_id=1, arm_kind="full_mlp_wtinterp",
                policy="symmetric_exclusion", alpha_scalar=0.25,
            )
            if _maybe_resume_arm("sym_excl__full_mlp_wtinterp_global_z1match") is None:
                cal_wt_glob = calibrate_wtinterp_global_dev_fp32(
                    label="sym_excl__full_mlp_wtinterp_global_z1match",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                    policy="symmetric_exclusion",
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                )
                calibrations["sym_excl__full_mlp_wtinterp_global_z1match"] = cal_wt_glob
                _eval_or_load_arm(
                    "sym_excl__full_mlp_wtinterp_global_z1match", block_id=1, arm_kind="full_mlp_wtinterp",
                    policy="symmetric_exclusion",
                    alpha_scalar=float(cal_wt_glob["alpha_wt_star"]),
                    calib_info=cal_wt_glob, target_arm_for_test_ratio="sym_excl__zone1",
                )
            _eval_or_load_arm(
                "sym_excl__full_mlp_wtinterp_0.75", block_id=1, arm_kind="full_mlp_wtinterp",
                policy="symmetric_exclusion", alpha_scalar=0.75,
            )

            # sym_excl__random_92.2_global_z1match (K=3 seeds {42,43,44})
            for sd in rand_seeds_k3:
                aname = f"sym_excl__random_92.2_global_z1match_s{sd}"
                if _maybe_resume_arm(aname) is None:
                    cal_r92 = calibrate_fixed_dy_arm_dev_fp32(
                        label=aname,
                        base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                        dev_rollouts=dev_rollouts, device=device,
                        arm_kind="random_92.2", policy="symmetric_exclusion", seed=sd,
                        target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                        target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                        match_mode="global",
                        nat_support_cache=dev_nat_cache,
                        pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                        max_coupled_iters=max_coupled_iters,
                    )
                    calibrations[aname] = cal_r92
                    _eval_or_load_arm(
                        aname, block_id=1, arm_kind="random_92.2", policy="symmetric_exclusion", seed=sd,
                        s_act_map=cal_r92["s_act_map"], s_down_map=cal_r92["s_down_map"],
                        calib_info=cal_r92, target_arm_for_test_ratio="sym_excl__zone1",
                    )

        # Logit-shift additivity diagnostic on first 32 test problems (cached atomically,
        # exact Policy-1 common support: sym_excl__zone1 + sym_excl__zone2_all == sym_excl__full_mlp_outscale_1.00!)
        logit_additivity_diag: Optional[Dict[str, Any]] = cached_logit_diag
        if need_logit_diag and all(
            k in logit_diag_h for k in ("base", "sym_excl__zone1", "sym_excl__zone2_all", "sym_excl__full_mlp_outscale_1.00")
        ):
            _log(f"Computing FP64 logit-shift additivity diagnostic on {len(logit_cap_indices)} test problems...")
            logit_additivity_diag = compute_logit_additivity_diagnostic(
                h_base_dict=logit_diag_h["base"],
                h_z1_dict=logit_diag_h["sym_excl__zone1"],
                h_z2_dict=logit_diag_h["sym_excl__zone2_all"],
                h_full_dict=logit_diag_h["sym_excl__full_mlp_outscale_1.00"],
                lm_head=base_model.lm_head,
                chunk_size=kl_chunk_size,
            )
            atomic_write_json(
                logit_diag_cache_path,
                {"run_fingerprint": fp, "run_fingerprint_full": fp_full, **logit_additivity_diag},
            )
            logit_diag_h.clear()

        # ------------------------------------------------------------------
        # BLOCK 2: Equal-Write Static F1 vs Random (Exact Sparse-Slice Hook)
        # ------------------------------------------------------------------
        if 2 in active_blocks:
            _log("=== Block 2: Equal-Write Static F1 vs Random (Sparse-Slice Hook) ===")
            rand_static_indices: Dict[int, Dict[int, List[int]]] = {
                sd: {l: deterministic_static_indices(d_mlp, k_static, l, sd) for l in range(n_layers)}
                for sd in rand_seeds_k3
            }

            dev_anchor_sr = _measure_dev_anchor(
                "static_rand7.8_raw_s42", "static_sparse", None,
                static_indices_map=rand_static_indices[rand_seeds_k3[0]],
            )
            dev_anchor_sf1 = _measure_dev_anchor(
                "static_top7.8_f1_raw", "static_sparse", None,
                static_indices_map=static_f1_indices,
            )

            sr_raw_name = f"static_rand7.8_raw_s{rand_seeds_k3[0]}"
            _eval_or_load_arm(
                sr_raw_name, block_id=2, arm_kind="static_sparse", policy=None,
                seed=rand_seeds_k3[0], static_indices_map=rand_static_indices[rand_seeds_k3[0]],
            )
            _eval_or_load_arm(
                "static_top7.8_f1_raw", block_id=2, arm_kind="static_sparse", policy=None,
                static_indices_map=static_f1_indices,
            )

            # Primary equal-write #1: static_top7.8_f1_to_sr (w ~ 0.0164)
            if _maybe_resume_arm("static_top7.8_f1_to_sr") is None:
                cal_sf1_to_sr = calibrate_fixed_dy_arm_dev_fp32(
                    label="static_top7.8_f1_to_sr",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="static_sparse", policy=None,
                    static_indices_map=static_f1_indices,
                    target_macro=dev_anchor_sr["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sr["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["static_top7.8_f1_to_sr"] = cal_sf1_to_sr
                _eval_or_load_arm(
                    "static_top7.8_f1_to_sr", block_id=2, arm_kind="static_sparse", policy=None,
                    static_indices_map=static_f1_indices,
                    s_act_map=cal_sf1_to_sr["s_act_map"], s_down_map=cal_sf1_to_sr["s_down_map"],
                    calib_info=cal_sf1_to_sr, target_arm_for_test_ratio=sr_raw_name, extrapolation=False,
                )

            # Primary equal-write #2: static_rand7.8_to_sf1 (K=3, w ~ 0.0222)
            for sd in rand_seeds_k3:
                aname = f"static_rand7.8_to_sf1_s{sd}"
                if _maybe_resume_arm(aname) is None:
                    cal_sr_sf1 = calibrate_fixed_dy_arm_dev_fp32(
                        label=aname,
                        base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                        dev_rollouts=dev_rollouts, device=device,
                        arm_kind="static_sparse", policy=None, seed=sd,
                        static_indices_map=rand_static_indices[sd],
                        target_macro=dev_anchor_sf1["macro_post_rmsnorm_write_rms"],
                        target_per_layer=dev_anchor_sf1["per_layer_post_rmsnorm_write_rms"],
                        match_mode="per_layer",
                        pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                        max_coupled_iters=max_coupled_iters,
                    )
                    calibrations[aname] = cal_sr_sf1
                    _eval_or_load_arm(
                        aname, block_id=2, arm_kind="static_sparse", policy=None, seed=sd,
                        static_indices_map=rand_static_indices[sd],
                        s_act_map=cal_sr_sf1["s_act_map"], s_down_map=cal_sr_sf1["s_down_map"],
                        calib_info=cal_sr_sf1, target_arm_for_test_ratio="static_top7.8_f1_raw", extrapolation=False,
                    )

            # Extrapolated to Zone-1 write (explicitly tagged extrapolation=True!)
            if _maybe_resume_arm("static_top7.8_f1_to_z1") is None:
                cal_sf1_to_z1 = calibrate_fixed_dy_arm_dev_fp32(
                    label="static_top7.8_f1_to_z1",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="static_sparse", policy=None,
                    static_indices_map=static_f1_indices,
                    target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["static_top7.8_f1_to_z1"] = cal_sf1_to_z1
                _eval_or_load_arm(
                    "static_top7.8_f1_to_z1", block_id=2, arm_kind="static_sparse", policy=None,
                    static_indices_map=static_f1_indices,
                    s_act_map=cal_sf1_to_z1["s_act_map"], s_down_map=cal_sf1_to_z1["s_down_map"],
                    calib_info=cal_sf1_to_z1, target_arm_for_test_ratio="sym_excl__zone1", extrapolation=True,
                )

            for sd in rand_seeds_k3:
                aname = f"static_rand7.8_to_z1_s{sd}"
                if _maybe_resume_arm(aname) is None:
                    cal_sr_z1 = calibrate_fixed_dy_arm_dev_fp32(
                        label=aname,
                        base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                        dev_rollouts=dev_rollouts, device=device,
                        arm_kind="static_sparse", policy=None, seed=sd,
                        static_indices_map=rand_static_indices[sd],
                        target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                        target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                        match_mode="per_layer",
                        pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                        max_coupled_iters=max_coupled_iters,
                    )
                    calibrations[aname] = cal_sr_z1
                    _eval_or_load_arm(
                        aname, block_id=2, arm_kind="static_sparse", policy=None, seed=sd,
                        static_indices_map=rand_static_indices[sd],
                        s_act_map=cal_sr_z1["s_act_map"], s_down_map=cal_sr_z1["s_down_map"],
                        calib_info=cal_sr_z1, target_arm_for_test_ratio="sym_excl__zone1", extrapolation=True,
                    )

        # ------------------------------------------------------------------
        # BLOCK 3: Direct Bidirectional SwiGLU `gate` / `down` / `up`
        # ------------------------------------------------------------------
        if 3 in active_blocks:
            _log("=== Block 3: Direct Bidirectional SwiGLU gate/down/up ===")
            dev_anchor_down = _measure_dev_anchor("down_only_raw", "down_only", None)
            dev_anchor_gate = _measure_dev_anchor("gate_only_raw", "gate_only", None)

            _eval_or_load_arm("down_only_raw", block_id=3, arm_kind="down_only", policy=None)
            _eval_or_load_arm("gate_only_raw", block_id=3, arm_kind="gate_only", policy=None)

            if _maybe_resume_arm("down_scaled_to_gate") is None:
                cal_d2g = calibrate_fixed_dy_arm_dev_fp32(
                    label="down_scaled_to_gate",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="down_only", policy=None,
                    target_macro=dev_anchor_gate["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_gate["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["down_scaled_to_gate"] = cal_d2g
                _eval_or_load_arm(
                    "down_scaled_to_gate", block_id=3, arm_kind="down_only", policy=None,
                    s_act_map=cal_d2g["s_act_map"], s_down_map=cal_d2g["s_down_map"],
                    calib_info=cal_d2g, target_arm_for_test_ratio="gate_only_raw",
                )

            if _maybe_resume_arm("gate_scaled_to_down") is None:
                cal_g2d = calibrate_fixed_dy_arm_dev_fp32(
                    label="gate_scaled_to_down",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="gate_only", policy=None,
                    target_macro=dev_anchor_down["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_down["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["gate_scaled_to_down"] = cal_g2d
                _eval_or_load_arm(
                    "gate_scaled_to_down", block_id=3, arm_kind="gate_only", policy=None,
                    s_act_map=cal_g2d["s_act_map"], s_down_map=cal_g2d["s_down_map"],
                    calib_info=cal_g2d, target_arm_for_test_ratio="down_only_raw",
                )

            if _maybe_resume_arm("gate_scaled_to_down_0.97") is None:
                down_097_per_l = {k: 0.97 * float(v) for k, v in dev_anchor_down["per_layer_post_rmsnorm_write_rms"].items()}
                cal_g2d_097 = calibrate_fixed_dy_arm_dev_fp32(
                    label="gate_scaled_to_down_0.97",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="gate_only", policy=None,
                    target_macro=0.97 * float(dev_anchor_down["macro_post_rmsnorm_write_rms"]),
                    target_per_layer=down_097_per_l,
                    match_mode="per_layer",
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["gate_scaled_to_down_0.97"] = cal_g2d_097
                _eval_or_load_arm(
                    "gate_scaled_to_down_0.97", block_id=3, arm_kind="gate_only", policy=None,
                    s_act_map=cal_g2d_097["s_act_map"], s_down_map=cal_g2d_097["s_down_map"],
                    calib_info=cal_g2d_097, target_arm_for_test_ratio="down_only_raw", target_scale_mult=0.97,
                )

            if _maybe_resume_arm("up_scaled_to_down") is None:
                cal_u2d = calibrate_fixed_dy_arm_dev_fp32(
                    label="up_scaled_to_down",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="up_only", policy=None,
                    target_macro=dev_anchor_down["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_down["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer",
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["up_scaled_to_down"] = cal_u2d
                _eval_or_load_arm(
                    "up_scaled_to_down", block_id=3, arm_kind="up_only", policy=None,
                    s_act_map=cal_u2d["s_act_map"], s_down_map=cal_u2d["s_down_map"],
                    calib_info=cal_u2d, target_arm_for_test_ratio="down_only_raw",
                )

        # ------------------------------------------------------------------
        # BLOCK 5 Dev Anchor (prepared before Block 4 so seed=101 Q_l is reused!)
        # ------------------------------------------------------------------
        dev_anchor_comp_z1: Optional[Dict[str, Any]] = None
        if 5 in active_blocks:
            _log("=== Block 5 (Non-Rotated Arms): Completion-Only Hook Control ===")
            dev_anchor_comp_z1 = _measure_dev_anchor(
                "comp_only__sym_excl__zone1", "zone1", "symmetric_exclusion", completion_only=True
            )
            _eval_or_load_arm(
                "comp_only__full_mlp_hooked", block_id=5, arm_kind="full_mlp_outscale",
                policy="unfiltered_partition", alpha_scalar=1.0, completion_only=True,
            )
            _eval_or_load_arm(
                "comp_only__sym_excl__zone1", block_id=5, arm_kind="zone1", policy="symmetric_exclusion",
                completion_only=True,
            )
            _eval_or_load_arm(
                "comp_only__sym_excl__zone2_all", block_id=5, arm_kind="zone2_all", policy="symmetric_exclusion",
                completion_only=True,
            )
            if _maybe_resume_arm("comp_only__sym_excl__full_mlp_outscale_global_z1match") is None:
                cal_c_full = calibrate_fixed_dy_arm_dev_fp32(
                    label="comp_only__sym_excl__full_mlp_outscale_global_z1match",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="full_mlp_outscale", policy="symmetric_exclusion",
                    target_macro=dev_anchor_comp_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_comp_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="global", completion_only=True,
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["comp_only__sym_excl__full_mlp_outscale_global_z1match"] = cal_c_full
                _eval_or_load_arm(
                    "comp_only__sym_excl__full_mlp_outscale_global_z1match", block_id=5,
                    arm_kind="full_mlp_outscale", policy="symmetric_exclusion",
                    s_act_map=cal_c_full["s_act_map"], s_down_map=cal_c_full["s_down_map"],
                    completion_only=True, calib_info=cal_c_full,
                    target_arm_for_test_ratio="comp_only__sym_excl__zone1",
                )

            if _maybe_resume_arm("comp_only__sym_excl__zone2_postnorm_matched") is None:
                cal_c_z2 = calibrate_fixed_dy_arm_dev_fp32(
                    label="comp_only__sym_excl__zone2_postnorm_matched",
                    base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                    dev_rollouts=dev_rollouts, device=device,
                    arm_kind="zone2_all", policy="symmetric_exclusion",
                    target_macro=dev_anchor_comp_z1["macro_post_rmsnorm_write_rms"],
                    target_per_layer=dev_anchor_comp_z1["per_layer_post_rmsnorm_write_rms"],
                    match_mode="per_layer", completion_only=True,
                    nat_support_cache=dev_nat_cache,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                    max_coupled_iters=max_coupled_iters,
                )
                calibrations["comp_only__sym_excl__zone2_postnorm_matched"] = cal_c_z2
                _eval_or_load_arm(
                    "comp_only__sym_excl__zone2_postnorm_matched", block_id=5, arm_kind="zone2_all",
                    policy="symmetric_exclusion", s_act_map=cal_c_z2["s_act_map"], s_down_map=cal_c_z2["s_down_map"],
                    completion_only=True, calib_info=cal_c_z2,
                    target_arm_for_test_ratio="comp_only__sym_excl__zone1",
                )

        # ------------------------------------------------------------------
        # BLOCK 4 (+ Block 5 rotated seed=101 reuse): Rotated-Basis K=5, 2-Scale, DiD, Policy-2
        # ------------------------------------------------------------------
        need_rot_seeds: List[int] = []
        if 4 in active_blocks:
            need_rot_seeds = list(rot_seeds_k5)
        elif 5 in active_blocks:
            need_rot_seeds = [rot_seeds_k5[0]]

        if 4 in active_blocks:
            _log("=== Block 4: Native DiD Control & Policy-2 Unfiltered Anchor ===")
            dev_anchor_unf_z1 = _measure_dev_anchor("unfiltered__zone1", "zone1", "unfiltered_partition")
            _eval_or_load_arm("unfiltered__zone1", block_id=4, arm_kind="zone1", policy="unfiltered_partition")

            for sd in rot_seeds_k3:
                aname = f"sym_excl__native_rand7.8_z1match_s{sd}"
                if _maybe_resume_arm(aname) is None:
                    cal_nr = calibrate_fixed_dy_arm_dev_fp32(
                        label=aname,
                        base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                        dev_rollouts=dev_rollouts, device=device,
                        arm_kind="native_rand7.8", policy="symmetric_exclusion", seed=sd,
                        target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                        target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                        match_mode="global",
                        nat_support_cache=dev_nat_cache,
                        pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                        max_coupled_iters=max_coupled_iters,
                    )
                    calibrations[aname] = cal_nr
                    _eval_or_load_arm(
                        aname, block_id=4, arm_kind="native_rand7.8", policy="symmetric_exclusion", seed=sd,
                        s_act_map=cal_nr["s_act_map"], s_down_map=cal_nr["s_down_map"],
                        calib_info=cal_nr, target_arm_for_test_ratio="sym_excl__zone1",
                    )
        else:
            dev_anchor_unf_z1 = None

        rot_alg_cache_path = shards_dir / f"_rot_alg_gates_{fp}.json"
        cached_rot_alg = load_verified_cache(
            rot_alg_cache_path, expected_fingerprint=fp, expected_full=fp_full, force=force
        )
        rot_alg_gates_done = cached_rot_alg is not None
        if cached_rot_alg is not None:
            checks["rotated_algebraic_identity_gates"] = cached_rot_alg

        for s_idx, rot_sd in enumerate(need_rot_seeds):
            # Determine exact arms required for this seed so fully cached seeds skip QR/capture!
            seed_expected_arms: List[str] = []
            if 4 in active_blocks:
                seed_expected_arms.extend([
                    f"sym_excl__rotated_zone1_raw_s{rot_sd}",
                    f"sym_excl__rotated_zone1_global_z1match_s{rot_sd}",
                    f"sym_excl__rotated_zone1_2scale_z1match_s{rot_sd}",
                ])
                if rot_sd == rot_seeds_k5[0]:
                    seed_expected_arms.append(f"sym_excl__rotated_zone1_perlayer_z1match_s{rot_sd}")
                if rot_sd in rot_seeds_k3:
                    seed_expected_arms.extend([
                        f"sym_excl__rotated_rand7.8_z1match_s{rot_sd}",
                        f"unfiltered__rotated_zone1_global_z1match_s{rot_sd}",
                    ])
            if 5 in active_blocks and rot_sd == rot_seeds_k5[0]:
                seed_expected_arms.append(f"comp_only__rotated_zone1_global_z1match_s{rot_sd}")

            if rot_alg_gates_done and all(_maybe_resume_arm(an) is not None for an in seed_expected_arms):
                _log(f"=== Rotated Seed {rot_sd}: ALL {len(seed_expected_arms)} arms cached — skipping Haar QR ===")
                continue

            _log(f"=== Rotated Seed {rot_sd} ({s_idx + 1}/{len(need_rot_seeds)}): Generating Haar Q_l & fp64->fp32 W_tilde ===")
            rot_pack = build_rotated_seed_pack_fp32(base_ad, rl_ad, seed=rot_sd, device=device)
            rot_dev_cache: Optional[FrozenMaskSupportCache] = None
            rot_test_cache: Optional[FrozenMaskSupportCache] = None
            try:
                tau_tilde = calibrate_rotated_dev_tau_fp32(
                    base_model, base_ad, rot_pack, dev_rollouts, device,
                    q_zone2=Q_ZONE2, pad_token_id=pad_token_id,
                    max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                )

                # Mandatory startup algebraic identity gates before first rotated arm!
                if not rot_alg_gates_done:
                    _log("Running mandatory startup rotated algebraic identity gates (M=I, M=0, M+(I-M)=I)...")
                    alg_rep = verify_rotated_algebraic_identity_gates_fp32(
                        base_model=base_model, rl_model=rl_model,
                        base_adapter=base_ad, rl_adapter=rl_ad,
                        rot_pack=rot_pack, tau_tilde=tau_tilde,
                        rollouts=test_rollouts, rl_h_pred_cpu=rl_h_test_cpu,
                        device=device, pad_token_id=pad_token_id, kl_chunk_size=kl_chunk_size,
                    )
                    checks["rotated_algebraic_identity_gates"] = alg_rep
                    atomic_write_json(
                        rot_alg_cache_path,
                        {"run_fingerprint": fp, "run_fingerprint_full": fp_full, **alg_rep},
                    )
                    rot_alg_gates_done = True
                    _log(
                        f"  [ROTATED ALGEBRAIC GATES PASSED] M=I rel={alg_rep['identity_M1_max_rel_inf']:.3e}, "
                        f"M=I KL_diff={alg_rep['identity_M1_kl_max_seq_diff']:.3e}, "
                        f"M=0 abs={alg_rep['zero_M0_max_abs_inf']:.3e}, "
                        f"part_add rel={alg_rep['partition_additivity_max_rel_inf']:.3e}"
                    )

                rot_dev_cache = capture_clean_base_rotated_support_fp32(
                    base_model, base_ad, rot_pack, tau_tilde, dev_rollouts, device,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                )
                rot_test_cache = capture_clean_base_rotated_support_fp32(
                    base_model, base_ad, rot_pack, tau_tilde, test_rollouts, device,
                    pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                )

                if 4 in active_blocks:
                    # 4a. rotated_zone1_raw (K=5)
                    _eval_or_load_arm(
                        f"sym_excl__rotated_zone1_raw_s{rot_sd}", block_id=4,
                        arm_kind="rotated_zone1", policy="symmetric_exclusion",
                        seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                    )

                    # 4b. rotated_zone1_global_z1match (K=5)
                    an_g = f"sym_excl__rotated_zone1_global_z1match_s{rot_sd}"
                    if _maybe_resume_arm(an_g) is None:
                        cal_rg = calibrate_fixed_dy_arm_dev_fp32(
                            label=an_g,
                            base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                            dev_rollouts=dev_rollouts, device=device,
                            arm_kind="rotated_zone1", policy="symmetric_exclusion", seed=rot_sd,
                            rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                            target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                            target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                            match_mode="global",
                            pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                            max_coupled_iters=max_coupled_iters,
                        )
                        calibrations[an_g] = cal_rg
                        _eval_or_load_arm(
                            an_g, block_id=4, arm_kind="rotated_zone1", policy="symmetric_exclusion",
                            seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                            s_act_map=cal_rg["s_act_map"], s_down_map=cal_rg["s_down_map"],
                            calib_info=cal_rg, target_arm_for_test_ratio="sym_excl__zone1",
                        )

                    # 4c. rotated_zone1_2scale_z1match (K=5, separate W_B P Δa & ΔW_d P a_R matching!)
                    an_2s = f"sym_excl__rotated_zone1_2scale_z1match_s{rot_sd}"
                    if _maybe_resume_arm(an_2s) is None:
                        cal_r2s = calibrate_fixed_dy_arm_dev_fp32(
                            label=an_2s,
                            base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                            dev_rollouts=dev_rollouts, device=device,
                            arm_kind="rotated_zone1", policy="symmetric_exclusion", seed=rot_sd,
                            rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                            target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                            target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                            target_act_per_layer=dev_anchor_sym_z1["per_layer_dy_act_rms"],
                            target_down_per_layer=dev_anchor_sym_z1["per_layer_dy_down_rms"],
                            match_mode="2scale_global",
                            pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                            max_coupled_iters=max_coupled_iters,
                        )
                        calibrations[an_2s] = cal_r2s
                        _eval_or_load_arm(
                            an_2s, block_id=4, arm_kind="rotated_zone1", policy="symmetric_exclusion",
                            seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                            s_act_map=cal_r2s["s_act_map"], s_down_map=cal_r2s["s_down_map"],
                            calib_info=cal_r2s, target_arm_for_test_ratio="sym_excl__zone1",
                            validate_2scale_components=True,
                        )

                    # 4d. rotated_zone1_perlayer_z1match (seed=101 only)
                    if rot_sd == rot_seeds_k5[0]:
                        an_pl = f"sym_excl__rotated_zone1_perlayer_z1match_s{rot_sd}"
                        if _maybe_resume_arm(an_pl) is None:
                            cal_rpl = calibrate_fixed_dy_arm_dev_fp32(
                                label=an_pl,
                                base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                                dev_rollouts=dev_rollouts, device=device,
                                arm_kind="rotated_zone1", policy="symmetric_exclusion", seed=rot_sd,
                                rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                                target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                                target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                                match_mode="per_layer",
                                pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                                max_coupled_iters=max_coupled_iters,
                            )
                            calibrations[an_pl] = cal_rpl
                            _eval_or_load_arm(
                                an_pl, block_id=4, arm_kind="rotated_zone1", policy="symmetric_exclusion",
                                seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                                s_act_map=cal_rpl["s_act_map"], s_down_map=cal_rpl["s_down_map"],
                                calib_info=cal_rpl, target_arm_for_test_ratio="sym_excl__zone1",
                            )

                    # 4e & 4f. K=3 rotated_rand7.8_z1match & unfiltered__rotated_zone1_global_z1match
                    if rot_sd in rot_seeds_k3:
                        an_rr = f"sym_excl__rotated_rand7.8_z1match_s{rot_sd}"
                        if _maybe_resume_arm(an_rr) is None:
                            cal_rr = calibrate_fixed_dy_arm_dev_fp32(
                                label=an_rr,
                                base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                                dev_rollouts=dev_rollouts, device=device,
                                arm_kind="rotated_rand7.8", policy="symmetric_exclusion", seed=rot_sd,
                                rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                                target_macro=dev_anchor_sym_z1["macro_post_rmsnorm_write_rms"],
                                target_per_layer=dev_anchor_sym_z1["per_layer_post_rmsnorm_write_rms"],
                                match_mode="global",
                                pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                                max_coupled_iters=max_coupled_iters,
                            )
                            calibrations[an_rr] = cal_rr
                            _eval_or_load_arm(
                                an_rr, block_id=4, arm_kind="rotated_rand7.8", policy="symmetric_exclusion",
                                seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                                s_act_map=cal_rr["s_act_map"], s_down_map=cal_rr["s_down_map"],
                                calib_info=cal_rr, target_arm_for_test_ratio="sym_excl__zone1",
                            )

                        assert dev_anchor_unf_z1 is not None
                        an_u = f"unfiltered__rotated_zone1_global_z1match_s{rot_sd}"
                        if _maybe_resume_arm(an_u) is None:
                            cal_ru = calibrate_fixed_dy_arm_dev_fp32(
                                label=an_u,
                                base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                                dev_rollouts=dev_rollouts, device=device,
                                arm_kind="rotated_zone1", policy="unfiltered_partition", seed=rot_sd,
                                rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                                target_macro=dev_anchor_unf_z1["macro_post_rmsnorm_write_rms"],
                                target_per_layer=dev_anchor_unf_z1["per_layer_post_rmsnorm_write_rms"],
                                match_mode="global",
                                pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                                max_coupled_iters=max_coupled_iters,
                            )
                            calibrations[an_u] = cal_ru
                            _eval_or_load_arm(
                                an_u, block_id=4, arm_kind="rotated_zone1", policy="unfiltered_partition",
                                seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                                s_act_map=cal_ru["s_act_map"], s_down_map=cal_ru["s_down_map"],
                                calib_info=cal_ru, target_arm_for_test_ratio="unfiltered__zone1",
                            )

                # Block 5 rotated arm (seed=101, reusing Q_l before freeing!)
                if 5 in active_blocks and rot_sd == rot_seeds_k5[0]:
                    assert dev_anchor_comp_z1 is not None
                    an_cr = f"comp_only__rotated_zone1_global_z1match_s{rot_sd}"
                    if _maybe_resume_arm(an_cr) is None:
                        cal_cr = calibrate_fixed_dy_arm_dev_fp32(
                            label=an_cr,
                            base_model=base_model, base_adapter=base_ad, rl_adapter=rl_ad,
                            dev_rollouts=dev_rollouts, device=device,
                            arm_kind="rotated_zone1", policy="symmetric_exclusion", seed=rot_sd,
                            rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                            target_macro=dev_anchor_comp_z1["macro_post_rmsnorm_write_rms"],
                            target_per_layer=dev_anchor_comp_z1["per_layer_post_rmsnorm_write_rms"],
                            match_mode="global", completion_only=True,
                            pad_token_id=pad_token_id, max_batch_tokens=max_batch_tokens, max_bs=eff_max_bs,
                            max_coupled_iters=max_coupled_iters,
                        )
                        calibrations[an_cr] = cal_cr
                        _eval_or_load_arm(
                            an_cr, block_id=5, arm_kind="rotated_zone1", policy="symmetric_exclusion",
                            seed=rot_sd, rot_pack=rot_pack, rot_support_cache=rot_test_cache,
                            s_act_map=cal_cr["s_act_map"], s_down_map=cal_cr["s_down_map"],
                            completion_only=True, calib_info=cal_cr,
                            target_arm_for_test_ratio="comp_only__sym_excl__zone1",
                        )
            finally:
                if rot_dev_cache is not None:
                    rot_dev_cache.close()
                if rot_test_cache is not None:
                    rot_test_cache.close()
                rot_pack.free()
                del rot_pack
                cleanup_gpu_memory()

    finally:
        test_nat_cache.close()
        dev_nat_cache.close()

    # ------------------------------------------------------------------
    # 12. Statistics, Multi-Seed Aggregations & Pre-Registered Verdicts
    # ------------------------------------------------------------------
    _log("=== Computing Bootstrap Statistics, Multi-Seed Aggregations & Pre-Registered Verdicts ===")
    base_kl = arms["base"]["kl_per_seq"]
    base_sum = arms["base"]["kl_sum_per_seq"]
    ntok_vec = arms["base"]["n_cot_tokens_per_seq"]

    bootstrap_summary: Dict[str, Any] = {
        k: compute_arm_bootstrap_stats(
            v["kl_per_seq"], v["kl_sum_per_seq"], ntok_vec, base_kl, base_sum,
            n_boot=n_boot, seed=42,
        )
        for k, v in arms.items()
    }

    multiseed: Dict[str, Any] = {}
    ms_groups: List[Tuple[str, str, Sequence[int]]] = [
        ("sym_excl__random_92.2_global_z1match", "sym_excl__random_92.2_global_z1match_s{s}", rand_seeds_k3),
        ("static_rand7.8_to_sf1", "static_rand7.8_to_sf1_s{s}", rand_seeds_k3),
        ("static_rand7.8_to_z1", "static_rand7.8_to_z1_s{s}", rand_seeds_k3),
        ("sym_excl__native_rand7.8_z1match", "sym_excl__native_rand7.8_z1match_s{s}", rot_seeds_k3),
        ("sym_excl__rotated_zone1_raw", "sym_excl__rotated_zone1_raw_s{s}", rot_seeds_k5),
        ("sym_excl__rotated_zone1_global_z1match", "sym_excl__rotated_zone1_global_z1match_s{s}", rot_seeds_k5),
        ("sym_excl__rotated_zone1_2scale_z1match", "sym_excl__rotated_zone1_2scale_z1match_s{s}", rot_seeds_k5),
        ("sym_excl__rotated_rand7.8_z1match", "sym_excl__rotated_rand7.8_z1match_s{s}", rot_seeds_k3),
        ("unfiltered__rotated_zone1_global_z1match", "unfiltered__rotated_zone1_global_z1match_s{s}", rot_seeds_k3),
    ]
    for g_name, tmpl, s_list in ms_groups:
        present = [(s, arms[tmpl.format(s=s)]) for s in s_list if tmpl.format(s=s) in arms]
        if present:
            multiseed[g_name] = aggregate_multiseed_arms(
                present, base_kl, base_sum, ntok_vec, n_boot=n_boot, seed=42
            )

    verdicts: Dict[str, Any] = {}

    def _w_rms(name: str) -> float:
        return float(arms[name]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])

    def _safe_ratio(val: Any) -> float:
        return float("nan") if val is None else float(val)

    # Verdict 1: Full_MLP_scaled - Zone1 (Policy-1 common eligibility: outscale global/perlayer, wtinterp global)
    for cmp_name, arm_a in (
        ("full_outscale_global_minus_zone1", "sym_excl__full_mlp_outscale_global_z1match"),
        ("full_outscale_perlayer_minus_zone1", "sym_excl__full_mlp_outscale_perlayer_z1match"),
        ("full_wtinterp_global_minus_zone1", "sym_excl__full_mlp_wtinterp_global_z1match"),
        ("zone2_postnorm_minus_zone1", "sym_excl__zone2_postnorm_matched"),
        ("zone2_uniform_minus_zone1", "sym_excl__zone2_uniform_z1match"),
    ):
        if arm_a in arms and "sym_excl__zone1" in arms:
            verdicts[cmp_name] = evaluate_dose_match_verdict(
                arm_a_kl=arms[arm_a]["kl_per_seq"],
                arm_b_kl=arms["sym_excl__zone1"]["kl_per_seq"],
                base_kl=base_kl,
                achieved_write_a=_w_rms(arm_a),
                target_write_b=_w_rms("sym_excl__zone1"),
                equiv_margin_pp=2.0,
                n_boot=n_boot,
                seed=42,
                label=cmp_name,
            )

    if "sym_excl__random_92.2_global_z1match" in multiseed and "sym_excl__zone1" in arms:
        ms_r92 = multiseed["sym_excl__random_92.2_global_z1match"]
        verdicts["random_92.2_global_minus_zone1"] = evaluate_dose_match_verdict(
            arm_a_kl=ms_r92["kl_per_seq_mean"],
            arm_b_kl=arms["sym_excl__zone1"]["kl_per_seq"],
            base_kl=base_kl,
            achieved_write_a=float(ms_r92["macro_post_rmsnorm_write_rms_mean"]),
            target_write_b=_w_rms("sym_excl__zone1"),
            achieved_write_per_seed=ms_r92["macro_post_rmsnorm_write_rms_per_seed"],
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            label="random_92.2_global_minus_zone1",
        )

    # Static equal-write verdicts
    sr_raw_key = f"static_rand7.8_raw_s{rand_seeds_k3[0]}"
    if "static_top7.8_f1_to_sr" in arms and sr_raw_key in arms:
        verdicts["static_f1_to_sr_minus_static_rand_raw"] = evaluate_dose_match_verdict(
            arm_a_kl=arms["static_top7.8_f1_to_sr"]["kl_per_seq"],
            arm_b_kl=arms[sr_raw_key]["kl_per_seq"],
            base_kl=base_kl,
            achieved_write_a=_w_rms("static_top7.8_f1_to_sr"),
            target_write_b=_w_rms(sr_raw_key),
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            label="static_f1_to_sr_minus_static_rand_raw",
        )
    if "static_rand7.8_to_sf1" in multiseed and "static_top7.8_f1_raw" in arms:
        ms_sr = multiseed["static_rand7.8_to_sf1"]
        verdicts["static_f1_raw_minus_static_rand_to_sf1"] = evaluate_dose_match_verdict(
            arm_a_kl=arms["static_top7.8_f1_raw"]["kl_per_seq"],
            arm_b_kl=ms_sr["kl_per_seq_mean"],
            base_kl=base_kl,
            achieved_write_a=float(ms_sr["macro_post_rmsnorm_write_rms_mean"]),
            target_write_b=_w_rms("static_top7.8_f1_raw"),
            achieved_write_per_seed=ms_sr["macro_post_rmsnorm_write_rms_per_seed"],
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            label="static_f1_raw_minus_static_rand_to_sf1",
        )

    # Bidirectional SwiGLU verdicts
    for cmp_name, a_k, b_k, mult in (
        ("down_scaled_to_gate_minus_gate_raw", "down_scaled_to_gate", "gate_only_raw", 1.0),
        ("gate_scaled_to_down_minus_down_raw", "gate_scaled_to_down", "down_only_raw", 1.0),
        ("gate_scaled_to_down_0.97_minus_down_raw", "gate_scaled_to_down_0.97", "down_only_raw", 0.97),
        ("up_scaled_to_down_minus_down_raw", "up_scaled_to_down", "down_only_raw", 1.0),
    ):
        if a_k in arms and b_k in arms:
            verdicts[cmp_name] = evaluate_dose_match_verdict(
                arm_a_kl=arms[a_k]["kl_per_seq"],
                arm_b_kl=arms[b_k]["kl_per_seq"],
                base_kl=base_kl,
                achieved_write_a=_w_rms(a_k),
                target_write_b=mult * _w_rms(b_k),
                equiv_margin_pp=2.0,
                n_boot=n_boot,
                seed=42,
                label=cmp_name,
            )

    # Verdict 2: Rotated-basis privilege (2-scale standalone with component gates,
    # global+2scale+DiD headline with full per-seed write-gate propagation, Policy-2 unfiltered)
    if "sym_excl__rotated_zone1_2scale_z1match" in multiseed and "sym_excl__zone1" in arms:
        ms_2s = multiseed["sym_excl__rotated_zone1_2scale_z1match"]
        r2s_ratios = [
            _safe_ratio(arms[f"sym_excl__rotated_zone1_2scale_z1match_s{s}"]["write_match"]["test_ratio"])
            for s in ms_2s["seeds"]
        ]
        r2s_act_ratios = [
            _safe_ratio(arms[f"sym_excl__rotated_zone1_2scale_z1match_s{s}"]["write_match"]["act_comp_ratio"])
            for s in ms_2s["seeds"]
        ]
        r2s_down_ratios = [
            _safe_ratio(arms[f"sym_excl__rotated_zone1_2scale_z1match_s{s}"]["write_match"]["down_comp_ratio"])
            for s in ms_2s["seeds"]
        ]
        v_2scale = evaluate_rotated_basis_verdict(
            nat_kl_per_seq=arms["sym_excl__zone1"]["kl_per_seq"],
            rot_kl_per_seed_per_seq=ms_2s["per_seed_kl_per_seq"],
            base_kl_per_seq=base_kl,
            rot_write_ratio_per_seed=r2s_ratios,
            rot_act_comp_ratio_per_seed=r2s_act_ratios,
            rot_down_comp_ratio_per_seed=r2s_down_ratios,
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            label="sym_excl__native_vs_rotated_2scale",
        )
        verdicts["rotated_basis_2scale"] = v_2scale
    else:
        v_2scale = None

    if "sym_excl__rotated_zone1_global_z1match" in multiseed and "sym_excl__zone1" in arms:
        ms_rg = multiseed["sym_excl__rotated_zone1_global_z1match"]
        rg_ratios = [
            _safe_ratio(arms[f"sym_excl__rotated_zone1_global_z1match_s{s}"]["write_match"]["test_ratio"])
            for s in ms_rg["seeds"]
        ]
        if "sym_excl__native_rand7.8_z1match" in multiseed:
            ms_nr = multiseed["sym_excl__native_rand7.8_z1match"]
            nr_mat = ms_nr["per_seed_kl_per_seq"]
            nr_ratios = [
                _safe_ratio(arms[f"sym_excl__native_rand7.8_z1match_s{s}"]["write_match"]["test_ratio"])
                for s in ms_nr["seeds"]
            ]
        else:
            nr_mat = None
            nr_ratios = None
        if "sym_excl__rotated_rand7.8_z1match" in multiseed:
            ms_rr = multiseed["sym_excl__rotated_rand7.8_z1match"]
            rr_mat = ms_rr["per_seed_kl_per_seq"]
            rr_ratios = [
                _safe_ratio(arms[f"sym_excl__rotated_rand7.8_z1match_s{s}"]["write_match"]["test_ratio"])
                for s in ms_rr["seeds"]
            ]
        else:
            rr_mat = None
            rr_ratios = None
        verdicts["rotated_basis_headline"] = evaluate_rotated_basis_verdict(
            nat_kl_per_seq=arms["sym_excl__zone1"]["kl_per_seq"],
            rot_kl_per_seed_per_seq=ms_rg["per_seed_kl_per_seq"],
            base_kl_per_seq=base_kl,
            rot_write_ratio_per_seed=rg_ratios,
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            nat_rand78_kl_per_seed=nr_mat,
            rot_rand78_kl_per_seed=rr_mat,
            nat_rand78_write_ratio_per_seed=nr_ratios,
            rot_rand78_write_ratio_per_seed=rr_ratios,
            two_scale_subverdict=v_2scale,
            label="sym_excl__native_vs_rotated_headline",
        )

    if "unfiltered__rotated_zone1_global_z1match" in multiseed and "unfiltered__zone1" in arms:
        ms_ru = multiseed["unfiltered__rotated_zone1_global_z1match"]
        ru_ratios = [
            _safe_ratio(arms[f"unfiltered__rotated_zone1_global_z1match_s{s}"]["write_match"]["test_ratio"])
            for s in ms_ru["seeds"]
        ]
        verdicts["rotated_basis_unfiltered_policy2"] = evaluate_rotated_basis_verdict(
            nat_kl_per_seq=arms["unfiltered__zone1"]["kl_per_seq"],
            rot_kl_per_seed_per_seq=ms_ru["per_seed_kl_per_seq"],
            base_kl_per_seq=base_kl,
            rot_write_ratio_per_seed=ru_ratios,
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            label="unfiltered__native_vs_rotated_policy2",
        )

    # Completion-only verdict
    if "comp_only__sym_excl__full_mlp_outscale_global_z1match" in arms and "comp_only__sym_excl__zone1" in arms:
        verdicts["comp_only__full_outscale_minus_zone1"] = evaluate_dose_match_verdict(
            arm_a_kl=arms["comp_only__sym_excl__full_mlp_outscale_global_z1match"]["kl_per_seq"],
            arm_b_kl=arms["comp_only__sym_excl__zone1"]["kl_per_seq"],
            base_kl=base_kl,
            achieved_write_a=_w_rms("comp_only__sym_excl__full_mlp_outscale_global_z1match"),
            target_write_b=_w_rms("comp_only__sym_excl__zone1"),
            equiv_margin_pp=2.0,
            n_boot=n_boot,
            seed=42,
            label="comp_only__full_outscale_minus_zone1",
        )

    suffix = "_smoke" if smoke else ""
    final_path = out_dir / f"v6_exp1_e3_dose_and_controls{suffix}.json"
    final_payload: Dict[str, Any] = {
        "experiment": "V6-Exp1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_fingerprint": fp,
        "run_fingerprint_full": fp_full,
        "fingerprint_details": fp_info,
        "config": config_dict,
        "active_blocks": sorted(active_blocks),
        "provenance": {
            "backend": backend_info,
            "git": git_prov,
            "script_path": str(Path(__file__).resolve()),
        },
        "elapsed_sec": float(time.time() - t0_all),
        "checks": checks,
        "calibrations": calibrations,
        "logit_additivity_diagnostic": logit_additivity_diag,
        "bootstrap_summary": bootstrap_summary,
        "multiseed": multiseed,
        "verdicts": verdicts,
        "arms": arms,
    }
    atomic_write_json(final_path, final_payload)
    _log(f"V6-Exp1 COMPLETE -> {final_path} ({final_payload['elapsed_sec']:.1f}s)")
    return final_payload


# ---------------------------------------------------------------------------
# 12. CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="V6-Exp1: Dose-Matched Causal Transplants, Rotated-Basis Privilege & SwiGLU Controls (OLMo-3-7B)"
    )
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--v5_2_dir", type=Path, default=DEFAULT_V5_2_DIR)
    parser.add_argument("--blocks", nargs="+", default=["all"], help="Subset of {0,1,2,3,4,5} or 'all'")
    parser.add_argument("--max_batch_tokens", type=int, default=8192)
    parser.add_argument("--max_bs", type=int, default=8)
    parser.add_argument("--kl_chunk_size", type=int, default=128)
    parser.add_argument("--max_coupled_iters", type=int, default=3)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Tiny 4-problem K=2 smoke mode")
    parser.add_argument("--force", action="store_true", help="Ignore existing verified shard cache")
    args = parser.parse_args(argv)

    blocks = parse_blocks_arg(args.blocks)
    run_v6_exp1(
        out_dir=args.out_dir,
        v5_2_dir=args.v5_2_dir,
        blocks=blocks,
        max_batch_tokens=args.max_batch_tokens,
        max_bs=args.max_bs,
        kl_chunk_size=args.kl_chunk_size,
        max_coupled_iters=args.max_coupled_iters,
        n_boot=args.n_boot,
        smoke=args.smoke,
        force=args.force,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
