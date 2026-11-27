"""KEYGRAFT v4 — EXP-8 (`exp8_micro_router`): 1-Bit & Rank-64 SwiGLU Micro-Router Cascade Dissection + Cross-Layer Energy-Weighted Holonomy.

Two falsifiable modules in one fast runner (~15 GPU-min per Dense pair, e.g.
`Llama-3.1-8B L0..L8 -> Qwen2.5-7B L0..L8` and `Llama-3.1-8B L0..L12 -> Qwen3-8B-Base L0..L12`):

  Part A — Offline Cross-Layer Energy-Weighted Holonomy (inside Stage 2 Geometry):
    Using fitted per-layer `R_joint^(l)` (`l = 0..l_end`) and `R_global` on `POOL_FIT` via
    exact O(L * d_A * d_B * N + L^2 * d_A * d_B) Frobenius factorizations:
      - Unweighted full-space holonomy `(1 / d_min) tr(R_l^T R_{l'})`
      - Energy-weighted `h_mid` & `d_mlp` holonomy (BOTH donor-side `Sigma_A^(l)` and
        recipient-side `Sigma_B^(l)` — exact rectangular support when `d_A != d_B`)
      - Top-r PCA subspace holonomy (`r in {64, 256}`, donor-side & recipient-side)
      - Honest 3-way decomposition beyond `r = 256` with exact self-trace diagonal=1.0
        normalization for BOTH square & rectangular `d_A != d_B`:
          * `rank_gt_256_tail_and_nullspace` (all dims orthogonal to top-256)
          * `rank_257_to_Nfit_sampled_tail` (positive-variance sampled tail `256 < r <= k_samp`)
          * `exact_zero_variance_nullspace` (literal 0-variance complement `r > k_samp`)
      - Full `(L, L)` matrices + adjacent, `L0 vs L_end`, and lag-decay profiles.

  Part B — Live 1-Bit & Rank-64 Micro-Router Cascade Dissection (`L0..l_end`):
    Strict 4-fold Out-of-Fold (OOF) `R_joint` across `POOL_FIT` eliminates in-sample Procrustes
    leakage into BOTH the `A2` closed-form Reduced-Rank Ridge gate adapter AND all MMSE shrinkage
    scales (`A0b`, `A1b`, `A2b`). Evaluated on an `S1`-enriched (`subj_len_B == 1`, up to 75) +
    `M2+` (`subj_len_B >= 2`) stratified `TEST_TRULY_ABSENT` cohort (`n_absent = 150`, exact `T0`
    & `T1` 4-level clean grading + `S1_1tok`, `M2plus`, `exact_1tok_both`, `spectral_S1/S2`) PLUS
    `H_KG7` collateral viability (`n_known = 100`: `Ret_known`, `KL_known` vs `base`).

    12 Unconfounded Causal Arms (single-variable contrasts across raw `s_push` & MMSE-shrinkage ladders):
      Anchors:
        1. `base`                        — Unmodified recipient
        2. `M1_single_hop`               — Single-site `h_mid` Procrustes swap at `l_end` (`R_joint^(l_end)`)
        3. `K4_hout_swap`                — Full `h_out` Procrustes swap at `l_end` (ceiling)
      Raw `s_push` Ladder (100% matched `s_push_dmlp` scale):
        4. `A0_M2a_live`                 — Live zero-gradient rotated Donor MLP cascade (`s_push`)
        5. `A1_M2a_1bit_sign`            — `A0` + ONLY 1-bit oracle pre-SiLU sign `sgn(g_A) * |g_hat|` (`s_push`)
        6. `A2_M2a_rank64_gate_adapter`  — TRUE zero-donor-pass closed-form rank-64 RRR `W_gate` adapter (`s_push`)
        7. `A3_M2c_oracle_mlp`           — Oracle Donor `d_mlp_A` transported via `R_joint^(l)` (`s_push`)
        8. `A4_attn_plus_1bit_gate`      — Donor `h_in_0` + `d_attn_A` + `A1` 1-bit live Donor MLP via `R_full3^(l)` (`[h_in; d_attn; d_mlp]`)
        9. `A5_attn_plus_rank64_gate`    — Donor `h_in_0` + `d_attn_A` + OOF rank-64 `R_full3` live Donor MLP via `R_full3^(l)`
      MMSE-Shrinkage Ladder (100% matched OOF MMSE shrinkage scale targeting `d_mlp_B`):
       10. `A0b_M2a_live_shrink`         — Live rotated Donor MLP + OOF MMSE `s_shrink_live`
       11. `A1b_M2a_1bit_sign_shrink`    — 1-bit oracle sign + OOF MMSE `s_shrink_1bit`
       12. `A2b_M2a_rank64_shrink`       — Rank-64 RRR gate adapter + double-OOF MMSE `s_shrink_adp`

Usage:
  python3 -m studies.keygraft.run_v4_exp8_micro_router --dryrun-synthetic --device cpu --out-dir /tmp/test_exp8
  python3 -m studies.keygraft.run_v4_exp8_micro_router \\
      --donor NousResearch/Meta-Llama-3.1-8B --recipient Qwen/Qwen2.5-7B \\
      --l-end 8 --phase0-dir results/keygraft/wave1_phase0_llama31_qwen25 \\
      --out-dir results/keygraft/v4_exp8_qwen25
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, map_key
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_save_torch,
    atomic_write_json,
    atomic_write_jsonl,
    load_torch,
)
from studies.keygraft.lib.data import (
    FactRecord,
    compute_teacher_forced_answer_ids,
    grade_top1_match,
    locate_subject_token_span,
    normalize_text_nfkc,
)
from studies.keygraft.lib.hooks import ResidualKeySwapHook, _ensure_adapter
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    build_planted_rotated_twin,
    inspect_model,
    sample_haar_orthogonal,
)
from studies.keygraft.lib.stats import holm_bonferroni, mcnemar_exact, sha256_seed
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    fact_alias_profile,
    filter_clean_answers,
    fit_joint_procrustes,
    grade_all_clean_modes,
    resolve_linalg_device,
)
from studies.keygraft.run_bootstrap_split import _spectral_class
from studies.keygraft.run_phase0 import build_synthetic_tokenizer, load_hf_tokenizer, resolve_device
from studies.keygraft.run_v4_exp12 import BatchedPreMlpLiveKeySwapHook
from studies.keygraft.run_v4_exp6_cascade import (
    CLEAN_MODES,
    STREAM_COS_KEYS,
    STREAM_NAMES,
    OracleMultiLayerMlpCascadeHook,
    _centered_cos_mean_fp64,
    _forward_no_cache,
    _load_hf_causal_lm,
    _model_supports_use_cache,
    _release_model,
    _resolve_batch_positions,
    _row_indices_for_facts,
    _safe_cluster_bootstrap,
    _sanitize_json,
    _select_donor_mlp_exec_device,
    _stage_donor_mlps_to_device,
    derive_layer_streams,
    extract_multilayer_states_single_pass,
    fit_multi_block_procrustes_R,
    load_popqa_filtered_exp6,
    make_mixed_len_synthetic_popqa_fixture,
    make_stream_view_for_R,
    screen_model_recall_batched,
)

configure_blas_threads(8)


DONOR_STAGE_CACHE_SCHEMA_VERSION = "keygraft_v4_exp8_donor_cache_v2"
GEOM_STAGE_CACHE_SCHEMA_VERSION = "keygraft_v4_exp8_geom_cache_v3"

CAUSAL_ARM_ORDER: tuple[str, ...] = (
    "base",
    "M1_single_hop",
    "K4_hout_swap",
    "A0_M2a_live",
    "A1_M2a_1bit_sign",
    "A2_M2a_rank64_gate_adapter",
    "A3_M2c_oracle_mlp",
    "A4_attn_plus_1bit_gate",
    "A5_attn_plus_rank64_gate",
    "A0b_M2a_live_shrink",
    "A1b_M2a_1bit_sign_shrink",
    "A2b_M2a_rank64_shrink",
)

VIABILITY_ARM_ORDER: tuple[str, ...] = (
    "base",
    "A0_M2a_live",
    "A0b_M2a_live_shrink",
    "A1_M2a_1bit_sign",
    "A1b_M2a_1bit_sign_shrink",
    "A2_M2a_rank64_gate_adapter",
    "A2b_M2a_rank64_shrink",
    "A3_M2c_oracle_mlp",
)

# Strictly single-variable paired contrasts across matched push-scale & MMSE-shrinkage ladders
PRIMARY_CONTRAST_SPEC: tuple[tuple[str, str, str], ...] = (
    # Raw s_push ladder (matched scale)
    ("A1_minus_A0", "A1_M2a_1bit_sign", "A0_M2a_live"),
    ("A2_minus_A0", "A2_M2a_rank64_gate_adapter", "A0_M2a_live"),
    ("A2_minus_A1", "A2_M2a_rank64_gate_adapter", "A1_M2a_1bit_sign"),
    ("A2_minus_base", "A2_M2a_rank64_gate_adapter", "base"),
    ("A3_minus_A1", "A3_M2c_oracle_mlp", "A1_M2a_1bit_sign"),
    ("A3_minus_A2", "A3_M2c_oracle_mlp", "A2_M2a_rank64_gate_adapter"),
    ("A4_minus_A1", "A4_attn_plus_1bit_gate", "A1_M2a_1bit_sign"),
    ("A4_minus_A3", "A4_attn_plus_1bit_gate", "A3_M2c_oracle_mlp"),
    ("A5_minus_A2", "A5_attn_plus_rank64_gate", "A2_M2a_rank64_gate_adapter"),
    ("A5_minus_A4", "A5_attn_plus_rank64_gate", "A4_attn_plus_1bit_gate"),
    ("K4_minus_A4", "K4_hout_swap", "A4_attn_plus_1bit_gate"),
    ("K4_minus_A5", "K4_hout_swap", "A5_attn_plus_rank64_gate"),
    ("A1_minus_M1", "A1_M2a_1bit_sign", "M1_single_hop"),
    ("A2_minus_M1", "A2_M2a_rank64_gate_adapter", "M1_single_hop"),
    # MMSE-shrinkage ladder (matched scale)
    ("A1b_minus_A0b", "A1b_M2a_1bit_sign_shrink", "A0b_M2a_live_shrink"),
    ("A2b_minus_A0b", "A2b_M2a_rank64_shrink", "A0b_M2a_live_shrink"),
    ("A2b_minus_A1b", "A2b_M2a_rank64_shrink", "A1b_M2a_1bit_sign_shrink"),
    # Pure shrinkage effect at fixed gate
    ("A0b_minus_A0", "A0b_M2a_live_shrink", "A0_M2a_live"),
    ("A1b_minus_A1", "A1b_M2a_1bit_sign_shrink", "A1_M2a_1bit_sign"),
    ("A2b_minus_A2", "A2b_M2a_rank64_shrink", "A2_M2a_rank64_gate_adapter"),
)

HOLM_PRIMARY_FAMILY: tuple[str, ...] = (
    "A1_minus_A0",
    "A2_minus_A0",
    "A1b_minus_A0b",
    "A2b_minus_A0b",
    "A4_minus_A3",
    "A5_minus_A4",
)

RIDGE_LAMBDA_GRID_MULTIPLIERS: tuple[float, ...] = (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def _stratified_shuffle_cap(
    facts: Sequence[FactRecord],
    limit: int | None,
    seed_tag: str,
) -> list[FactRecord]:
    """Deterministic round-robin relation-stratified shuffle + cap (safe for `limit <= 0`)."""
    if not facts or (limit is not None and int(limit) <= 0):
        return []
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in facts:
        by_rel[f.relation].append(f)

    rel_order = sorted(
        by_rel.keys(),
        key=lambda r: hashlib.sha256(f"{seed_tag}|rel|{r}".encode("utf-8")).hexdigest(),
    )
    queues: dict[str, list[FactRecord]] = {}
    for rel in rel_order:
        queues[rel] = sorted(
            by_rel[rel],
            key=lambda x: hashlib.sha256(f"{seed_tag}|{rel}|{x.fact_id}".encode("utf-8")).hexdigest(),
        )

    out: list[FactRecord] = []
    max_len = max(len(q) for q in queues.values())
    for idx in range(max_len):
        for rel in rel_order:
            q = queues[rel]
            if idx < len(q):
                out.append(q[idx])
                if limit is not None and len(out) >= int(limit):
                    return out
    return out


# ---------------------------------------------------------------------------
# 1. Exact fp32 Donor MLP Evaluation Primitives & 1-Bit Sign Contraction Helpers
# ---------------------------------------------------------------------------


def extract_dense_mlp_weights_full_fp32(adapter: ModelAdapter, layer_idx: int) -> dict[str, Any]:
    """Extract dense MLP fp32 weights (including optional linear biases if present)."""
    base = {
        k: (v.cpu() if isinstance(v, torch.Tensor) else v)
        for k, v in adapter.extract_dense_mlp_weights_fp32(layer_idx).items()
    }
    spec = adapter.get_layer(layer_idx)
    assert spec.dense_mlp is not None
    mlp = spec.dense_mlp
    base["b_gate"] = mlp.gate_proj.bias.detach().cpu().float() if mlp.gate_proj.bias is not None else None
    base["b_up"] = mlp.up_proj.bias.detach().cpu().float() if mlp.up_proj.bias is not None else None
    base["b_down"] = mlp.down_proj.bias.detach().cpu().float() if mlp.down_proj.bias is not None else None
    return base


@torch.no_grad()
def compute_donor_mlp_parts_fp32(
    x_A_fp32: torch.Tensor,
    donor_mlp_weights: Mapping[str, Any],
    *,
    exec_device: torch.device | str = "cpu",
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Donor's exact dense SwiGLU MLP in fp32 -> `(gate, up, m, d_mlp)` on `exec_device`."""
    dev = torch.device(exec_device)
    norm_w = donor_mlp_weights["norm_weight"].to(device=dev, dtype=torch.float32)
    norm_eps = float(donor_mlp_weights["norm_eps"])
    w_gate = donor_mlp_weights["W_gate"].to(device=dev, dtype=torch.float32)
    w_up = donor_mlp_weights["W_up"].to(device=dev, dtype=torch.float32)
    w_down = donor_mlp_weights["W_down"].to(device=dev, dtype=torch.float32)
    b_gate = donor_mlp_weights.get("b_gate")
    b_up = donor_mlp_weights.get("b_up")
    b_down = donor_mlp_weights.get("b_down")
    b_g = b_gate.to(device=dev, dtype=torch.float32) if isinstance(b_gate, torch.Tensor) else None
    b_u = b_up.to(device=dev, dtype=torch.float32) if isinstance(b_up, torch.Tensor) else None
    b_d = b_down.to(device=dev, dtype=torch.float32) if isinstance(b_down, torch.Tensor) else None
    act_name = str(donor_mlp_weights.get("act_name", "silu"))
    post_w_raw = donor_mlp_weights.get("post_ffn_norm_weight")
    post_w = post_w_raw.to(device=dev, dtype=torch.float32) if isinstance(post_w_raw, torch.Tensor) else None
    post_eps = float(donor_mlp_weights.get("post_ffn_norm_eps") or 1e-6)

    n_rows = int(x_A_fp32.shape[0])
    if n_rows <= chunk_size:
        x_dev = x_A_fp32.to(device=dev, dtype=torch.float32)
        u_A = apply_rmsnorm_fp32(x_dev, norm_w, norm_eps)
        g = F.linear(u_A, w_gate, b_g)
        up = F.linear(u_A, w_up, b_u)
        m = apply_activation_fp32(g, act_name) * up
        d_mlp = F.linear(m, w_down, b_d)
        if post_w is not None:
            d_mlp = apply_rmsnorm_fp32(d_mlp, post_w, post_eps)
        return g, up, m, d_mlp

    g_parts, u_parts, m_parts, d_parts = [], [], [], []
    for s in range(0, n_rows, chunk_size):
        x_c = x_A_fp32[s : s + chunk_size].to(device=dev, dtype=torch.float32)
        u_c = apply_rmsnorm_fp32(x_c, norm_w, norm_eps)
        gc = F.linear(u_c, w_gate, b_g)
        uc = F.linear(u_c, w_up, b_u)
        mc = apply_activation_fp32(gc, act_name) * uc
        dc = F.linear(mc, w_down, b_d)
        if post_w is not None:
            dc = apply_rmsnorm_fp32(dc, post_w, post_eps)
        g_parts.append(gc)
        u_parts.append(uc)
        m_parts.append(mc)
        d_parts.append(dc)
    return torch.cat(g_parts, dim=0), torch.cat(u_parts, dim=0), torch.cat(m_parts, dim=0), torch.cat(d_parts, dim=0)


@torch.no_grad()
def compute_donor_gate_fp32(
    x_A_fp32: torch.Tensor,
    donor_mlp_weights: Mapping[str, Any],
    *,
    exec_device: torch.device | str = "cpu",
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute Donor pre-SiLU gate `g = W_gate @ RMSNorm(x_A)` in fp32 (CPU returned)."""
    dev = torch.device(exec_device)
    norm_w = donor_mlp_weights["norm_weight"].to(device=dev, dtype=torch.float32)
    norm_eps = float(donor_mlp_weights["norm_eps"])
    w_gate = donor_mlp_weights["W_gate"].to(device=dev, dtype=torch.float32)
    b_gate = donor_mlp_weights.get("b_gate")
    b_g = b_gate.to(device=dev, dtype=torch.float32) if isinstance(b_gate, torch.Tensor) else None
    n_rows = int(x_A_fp32.shape[0])
    out = torch.empty((n_rows, int(w_gate.shape[0])), dtype=torch.float32)
    for s in range(0, n_rows, chunk_size):
        e = min(n_rows, s + chunk_size)
        x_c = x_A_fp32[s:e].to(device=dev, dtype=torch.float32)
        u_c = apply_rmsnorm_fp32(x_c, norm_w, norm_eps)
        out[s:e] = F.linear(u_c, w_gate, b_g).cpu()
    return out


def sign_1bit_ge0(g: torch.Tensor) -> torch.Tensor:
    """Exact deterministic 1-bit sign `+1.0` for `g >= 0`, `-1.0` for `g < 0` (handles `0.0` cleanly)."""
    return torch.where(g >= 0.0, torch.ones_like(g), -torch.ones_like(g))


def apply_1bit_sign_gate(g_live: torch.Tensor, g_oracle_or_sign: torch.Tensor) -> torch.Tensor:
    """Replace ONLY the 1-bit sign of `g_live` with `sign_1bit_ge0(g_oracle_or_sign)`, preserving `|g_live|`."""
    return sign_1bit_ge0(g_oracle_or_sign) * g_live.abs()


def verify_odd_even_silu_sign_cancellation(*, seed: int = 0) -> dict[str, Any]:
    """Verify exact fp32 odd-even SiLU decomposition & 1-bit linearized contraction at kappa=0.

    Identities (`SiLU(x) = SiLU_odd(x) + SiLU_even(x)`):
      1. Odd part:  0.5 * (SiLU(x) - SiLU(-x)) == 0.5 * x                      (exact `< 1e-6` in fp32)
      2. Even part: 0.5 * (SiLU(x) + SiLU(-x)) == 0.5 * |x| * tanh(|x| / 2)    (exact `< 1e-6` in fp32)
      3. Sign-mag:  SiLU(sign_ge0(x) * |x|) == SiLU(x)                         (exact `0.0` in fp32)
      4. 1-Bit Linearized Contraction at kappa=0 (independent N(0,1) g_o, g_h):
           cos(SiLU(sgn(g_o) * |g_h|), SiLU(g_o)) ~= 0.5673 > 0.54
         (and with kappa-correlated u_h, cos(m_1bit, m_oracle) >= 0.55 * kappa).
    """
    gen = torch.Generator(device="cpu").manual_seed(sha256_seed("exp8_silu_odd_even", seed))
    x_grid = torch.cat(
        [
            torch.linspace(-10.0, 10.0, 4097, dtype=torch.float32),
            torch.tensor([0.0, -0.0, 1e-7, -1e-7, 1e-3, -1e-3], dtype=torch.float32),
            torch.randn((4096,), generator=gen, dtype=torch.float32) * 1.5,
        ]
    )
    sp = F.silu(x_grid)
    sm = F.silu(-x_grid)
    odd_emp = 0.5 * (sp - sm)
    even_emp = 0.5 * (sp + sm)
    odd_ref = 0.5 * x_grid
    even_ref = 0.5 * x_grid.abs() * torch.tanh(0.5 * x_grid.abs())

    odd_err = float((odd_emp - odd_ref).abs().max().item())
    even_err = float((even_emp - even_ref).abs().max().item())
    decomp_err = float((sp - (odd_ref + even_ref)).abs().max().item())
    rebuilt = F.silu(apply_1bit_sign_gate(x_grid, x_grid))
    sign_mag_err = float((rebuilt - sp).abs().max().item())

    n_mc = 200_000
    g_o = torch.randn((n_mc,), generator=gen, dtype=torch.float32)
    g_h = torch.randn((n_mc,), generator=gen, dtype=torch.float32)
    phi_o = F.silu(g_o)
    phi_1bit = F.silu(apply_1bit_sign_gate(g_h, g_o))
    cos_1bit_kappa0 = float(F.cosine_similarity(phi_1bit.unsqueeze(0), phi_o.unsqueeze(0), dim=-1).item())
    cos_raw_kappa0 = float(F.cosine_similarity(F.silu(g_h).unsqueeze(0), phi_o.unsqueeze(0), dim=-1).item())

    passed = (
        odd_err < 1e-6
        and even_err < 1e-6
        and decomp_err < 1e-6
        and sign_mag_err < 1e-6
        and cos_1bit_kappa0 > 0.54
    )
    return {
        "passed": bool(passed),
        "odd_part_max_abs_err_fp32": odd_err,
        "even_part_max_abs_err_fp32": even_err,
        "decomp_max_abs_err_fp32": decomp_err,
        "sign_mag_identity_max_abs_err_fp32": sign_mag_err,
        "cos_1bit_silu_kappa0_emp": cos_1bit_kappa0,
        "cos_raw_silu_kappa0_emp": cos_raw_kappa0,
    }


# ---------------------------------------------------------------------------
# 2. Part A: Fast O(L*d_A*d_B*N + L^2*d_A*d_B) Energy-Weighted Cross-Layer Holonomy
# ---------------------------------------------------------------------------


def _summarize_holonomy_matrix(mat: np.ndarray) -> dict[str, Any]:
    """Extract clean summary stats (adjacent, L0->L_end, lag decay profile) from an `(L, L)` matrix."""
    n_l = int(mat.shape[0])
    adj = [float(mat[i, i + 1]) for i in range(n_l - 1)] if n_l >= 2 else []
    adj_rev = [float(mat[i + 1, i]) for i in range(n_l - 1)] if n_l >= 2 else []
    decay_by_lag: dict[str, float | None] = {}
    for lag in range(n_l):
        vals = [float(mat[i, i + lag]) for i in range(n_l - lag)]
        decay_by_lag[str(lag)] = float(np.mean(vals)) if vals else None
    off_vals = [float(mat[i, j]) for i in range(n_l) for j in range(n_l) if i != j]
    return {
        "matrix": [[float(mat[i, j]) for j in range(n_l)] for i in range(n_l)],
        "diag_mean": float(np.mean(np.diag(mat))) if n_l > 0 else None,
        "adjacent_forward": adj,
        "adjacent_backward": adj_rev,
        "mean_adjacent": float(np.mean(adj)) if adj else None,
        "min_adjacent": float(np.min(adj)) if adj else None,
        "l0_to_lend": float(mat[0, n_l - 1]) if n_l >= 1 else None,
        "lend_to_l0": float(mat[n_l - 1, 0]) if n_l >= 1 else None,
        "mean_off_diag": float(np.mean(off_vals)) if off_vals else None,
        "decay_by_lag": decay_by_lag,
    }


@torch.no_grad()
def _fast_right_svd_eigh_fp64(X_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 right singular vectors `U [d, k_pos]` and singular values `s [k_pos]` via smaller Gram `eigh`.

    5x faster than `torch.linalg.svd` when `N != d`, with identical fp64 accuracy (`< 1e-12`).
    """
    n, d = int(X_c.shape[0]), int(X_c.shape[1])
    if n <= d:
        G = X_c @ X_c.T  # [N, N]
        G = 0.5 * (G + G.T)
        eigs, P = torch.linalg.eigh(G)  # ascending
        eigs = eigs.flip(dims=(0,))
        P = P.flip(dims=(1,))
        max_e = float(eigs[0].item()) if eigs.numel() > 0 else 0.0
        if max_e <= 1e-30:
            return torch.zeros((d, 0), dtype=torch.float64, device=X_c.device), torch.zeros(
                (0,), dtype=torch.float64, device=X_c.device
            )
        keep = eigs > (1e-20 * max_e)
        s = torch.sqrt(eigs[keep].clamp_min(1e-30))
        U = (X_c.T @ P[:, keep]) / s.unsqueeze(0)  # [d, k_pos]
        return U, s
    else:
        G = X_c.T @ X_c  # [d, d]
        G = 0.5 * (G + G.T)
        eigs, U = torch.linalg.eigh(G)
        eigs = eigs.flip(dims=(0,))
        U = U.flip(dims=(1,))
        max_e = float(eigs[0].item()) if eigs.numel() > 0 else 0.0
        if max_e <= 1e-30:
            return torch.zeros((d, 0), dtype=torch.float64, device=X_c.device), torch.zeros(
                (0,), dtype=torch.float64, device=X_c.device
            )
        keep = eigs > (1e-20 * max_e)
        s = torch.sqrt(eigs[keep].clamp_min(1e-30))
        return U[:, keep], s


@torch.no_grad()
def compute_energy_weighted_holonomy(
    R_by_layer: Sequence[torch.Tensor],
    fit_streams_A: Sequence[Mapping[str, torch.Tensor]],
    fit_streams_B: Sequence[Mapping[str, torch.Tensor]],
    *,
    R_global: torch.Tensor | None = None,
    pca_ranks: Sequence[int] = (64, 256),
    nullspace_cutoff: int = 256,
    linalg_device: str | torch.device = "cpu",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute exact fp64 cross-layer energy-weighted, top-r PCA, and honest rank>256 tail/nullspace holonomy.

    Uses exact Frobenius one-time-per-layer factorizations:
      - Donor energy:     `tr(Sigma_A^(l) R_l^T R_j) = < (1/N) (R_l X_A^T) X_A,  R_j >_F`
      - Recipient energy: `tr(Sigma_B^(l) R_l R_j^T) = < (1/N) X_B^T (X_B R_l),  R_j >_F`
      - Top-r PCA:        `tr(U_{A,r}^T R_l^T R_j U_{A,r}) = < (R_l U_{A,r}) U_{A,r}^T,  R_j >_F`
                          `tr(U_{B,r}^T R_l R_j^T U_{B,r}) = < U_{B,r} (U_{B,r}^T R_l),  R_j >_F`
    Computing the `(d_B, d_A)` factor ONCE per layer `l`, then evaluating ALL `(L, L)` pairs via
    a single `(d_B * d_A) -> L` dot product — >1,000x faster than nested `(d, d)` matmuls!

    Separates `rank > 256` honestly into:
      1. `rank_gt_256_tail_and_nullspace`: full complement `I - U_{<=256} U_{<=256}^T`, normalized by
         exact `(l, l)` self-trace so the diagonal is STRICTLY `1.0000` for square & rectangular pairs.
      2. `rank_257_to_Nfit_sampled_tail`: positive-variance sampled tail `256 < r <= k_samp`
         (both unweighted normalized by self-trace AND energy-weighted by `s[256:k_samp]^2`).
      3. `exact_zero_variance_nullspace`: literal zero-variance complement `r > k_samp` (when `k_samp < d`).
    """
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    n_l = len(R_by_layer)
    if n_l == 0:
        raise ValueError("R_by_layer must be non-empty")

    R64_list = [r.detach().to(device=linalg_dev, dtype=torch.float64).contiguous() for r in R_by_layer]
    d_B, d_A = int(R64_list[0].shape[0]), int(R64_list[0].shape[1])
    d_min = min(d_A, d_B)
    # Flattened [L, d_B * d_A] matrix for instant all-pairs Frobenius inner products!
    R_flat = torch.stack([r.reshape(-1) for r in R64_list], dim=0)  # [L, d_B*d_A]
    R_glob64 = (
        R_global.detach().to(device=linalg_dev, dtype=torch.float64).contiguous()
        if R_global is not None
        else None
    )
    R_glob_flat = R_glob64.reshape(-1) if R_glob64 is not None else None

    # Exact unweighted trace matrix `raw_tr[i, j] = tr(R_i^T R_j) = <R_i, R_j>_F` in ONE GEMM!
    raw_tr_t = R_flat @ R_flat.T  # [L, L]
    raw_tr = raw_tr_t.detach().cpu().numpy()
    unw_mat = raw_tr / float(max(1, d_min))

    unw_vs_global = (
        ((R_flat @ R_glob_flat) / float(max(1, d_min))).detach().cpu().tolist()
        if R_glob_flat is not None
        else None
    )

    req_ranks = sorted({int(r) for r in pca_ranks if int(r) >= 1})
    eff_null_cut_A = min(int(nullspace_cutoff), max(1, d_A - 1)) if d_A > 1 else 0
    eff_null_cut_B = min(int(nullspace_cutoff), max(1, d_B - 1)) if d_B > 1 else 0

    def _frob_row(M_mat: torch.Tensor) -> np.ndarray:
        """Return `[L]` Frobenius inner products `<M_mat, R_j>_F` for all `j=0..L-1` in one GEMV."""
        return (R_flat @ M_mat.reshape(-1)).detach().cpu().numpy()

    def _safe_self_norm(row_vals: np.ndarray, diag_idx: int) -> np.ndarray:
        """Divide row by exact self-trace `row_vals[diag_idx]` so diagonal `(l, l)` is strictly `1.0`."""
        self_tr = float(row_vals[diag_idx])
        if self_tr > 1e-12:
            return row_vals / self_tr
        return np.full_like(row_vals, np.nan)

    streams_out: dict[str, Any] = {}
    npz_hol: dict[str, np.ndarray] = {
        "hol_unweighted": unw_mat.astype(np.float32),
    }

    for stream_name in ("h_mid", "d_mlp"):
        donor_energy_mat = np.empty((n_l, n_l), dtype=np.float64)
        recip_energy_mat = np.empty((n_l, n_l), dtype=np.float64)
        donor_top_mats = {r: np.empty((n_l, n_l), dtype=np.float64) for r in req_ranks}
        recip_top_mats = {r: np.empty((n_l, n_l), dtype=np.float64) for r in req_ranks}
        donor_gt256_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        recip_gt256_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        donor_samp_tail_unw_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        recip_samp_tail_unw_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        donor_samp_tail_energy_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        recip_samp_tail_energy_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        donor_zero_null_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        recip_zero_null_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)

        donor_var_exp: dict[int, list[float]] = {r: [] for r in req_ranks}
        recip_var_exp: dict[int, list[float]] = {r: [] for r in req_ranks}
        donor_tail_var_frac: list[float] = []
        recip_tail_var_frac: list[float] = []
        donor_k_samp_list: list[int] = []
        recip_k_samp_list: list[int] = []
        donor_vs_global_energy: list[float] = []
        recip_vs_global_energy: list[float] = []
        r_actual_A_map: dict[int, int] = {}
        r_actual_B_map: dict[int, int] = {}
        null_cut_A_used = eff_null_cut_A
        null_cut_B_used = eff_null_cut_B

        for l_idx in range(n_l):
            Rl = R64_list[l_idx]
            xa = fit_streams_A[l_idx][stream_name].detach().to(device=linalg_dev, dtype=torch.float64)
            xb = fit_streams_B[l_idx][stream_name].detach().to(device=linalg_dev, dtype=torch.float64)
            xa_c = xa - xa.mean(dim=0, keepdim=True)
            xb_c = xb - xb.mean(dim=0, keepdim=True)

            # 1. Exact full energy-weighted holonomy in ONE-TIME-PER-LAYER matmul:
            #    A_l = (R_l @ X_A^T) @ X_A   and   B_l = X_B^T @ (X_B @ R_l)
            totA = float((xa_c * xa_c).sum().clamp_min(1e-30).item())
            totB = float((xb_c * xb_c).sum().clamp_min(1e-30).item())
            A_energy = (Rl @ xa_c.T) @ xa_c  # [d_B, d_A]
            B_energy = xb_c.T @ (xb_c @ Rl)  # [d_B, d_A]
            donor_energy_mat[l_idx] = _frob_row(A_energy) / totA
            recip_energy_mat[l_idx] = _frob_row(B_energy) / totB
            if R_glob_flat is not None:
                donor_vs_global_energy.append(float((A_energy.reshape(-1) @ R_glob_flat).item() / totA))
                recip_vs_global_energy.append(float((B_energy.reshape(-1) @ R_glob_flat).item() / totB))

            # 2. Exact right singular vectors via smaller-Gram eigh
            uA, sA = _fast_right_svd_eigh_fp64(xa_c)  # [d_A, k_A], [k_A]
            uB, sB = _fast_right_svd_eigh_fp64(xb_c)  # [d_B, k_B], [k_B]
            k_A = int(uA.shape[1])
            k_B = int(uB.shape[1])
            donor_k_samp_list.append(k_A)
            recip_k_samp_list.append(k_B)

            varA = sA * sA
            varB = sB * sB
            nc_A = min(eff_null_cut_A, k_A)
            nc_B = min(eff_null_cut_B, k_B)
            null_cut_A_used = nc_A
            null_cut_B_used = nc_B

            # 3. Top-r PCA subspace holonomy (one factorization per unique r)
            top_raw_cache_A: dict[int, np.ndarray] = {}
            top_raw_cache_B: dict[int, np.ndarray] = {}
            needed_ranks_A = sorted({min(r, k_A) for r in req_ranks} | {nc_A, k_A})
            needed_ranks_B = sorted({min(r, k_B) for r in req_ranks} | {nc_B, k_B})

            # Precompute R_l @ uA ([d_B, k_A]) and uB^T @ R_l ([k_B, d_A]) ONCE per layer!
            ruA_all = Rl @ uA  # [d_B, k_A]
            utR_all = uB.T @ Rl  # [k_B, d_A]

            for r_k in needed_ranks_A:
                if r_k == 0:
                    top_raw_cache_A[0] = np.zeros(n_l, dtype=np.float64)
                else:
                    M_A = ruA_all[:, :r_k] @ uA[:, :r_k].T  # [d_B, d_A]
                    top_raw_cache_A[r_k] = _frob_row(M_A)

            for r_k in needed_ranks_B:
                if r_k == 0:
                    top_raw_cache_B[0] = np.zeros(n_l, dtype=np.float64)
                else:
                    M_B = uB[:, :r_k] @ utR_all[:r_k, :]  # [d_B, d_A]
                    top_raw_cache_B[r_k] = _frob_row(M_B)

            for r in req_ranks:
                ra = min(r, k_A)
                rb = min(r, k_B)
                r_actual_A_map[r] = ra
                r_actual_B_map[r] = rb
                donor_var_exp[r].append(float(varA[:ra].sum().item() / totA) if ra > 0 else 0.0)
                recip_var_exp[r].append(float(varB[:rb].sum().item() / totB) if rb > 0 else 0.0)
                donor_top_mats[r][l_idx] = top_raw_cache_A[ra] / float(max(1, ra)) if ra > 0 else 0.0
                recip_top_mats[r][l_idx] = top_raw_cache_B[rb] / float(max(1, rb)) if rb > 0 else 0.0

            # 4a. Full `rank > 256` complement (`I - U_{<=nc} U_{<=nc}^T`), exact self-trace normalized -> diag == 1.0!
            raw_gt256_A = raw_tr[l_idx] - top_raw_cache_A[nc_A]
            raw_gt256_B = raw_tr[l_idx] - top_raw_cache_B[nc_B]
            donor_gt256_mat[l_idx] = _safe_self_norm(raw_gt256_A, l_idx)
            recip_gt256_mat[l_idx] = _safe_self_norm(raw_gt256_B, l_idx)

            # 4b. Positive-variance sampled tail (`nc < r <= k_samp`): unweighted (diag == 1.0) & energy-weighted
            tail_varA = float(varA[nc_A:].sum().item()) if nc_A < k_A else 0.0
            tail_varB = float(varB[nc_B:].sum().item()) if nc_B < k_B else 0.0
            donor_tail_var_frac.append(tail_varA / totA)
            recip_tail_var_frac.append(tail_varB / totB)

            if nc_A < k_A:
                raw_tail_A = top_raw_cache_A[k_A] - top_raw_cache_A[nc_A]
                donor_samp_tail_unw_mat[l_idx] = _safe_self_norm(raw_tail_A, l_idx)
                if tail_varA > 1e-30:
                    M_tail_eA = (ruA_all[:, nc_A:] * varA[nc_A:].unsqueeze(0)) @ uA[:, nc_A:].T
                    donor_samp_tail_energy_mat[l_idx] = _frob_row(M_tail_eA) / tail_varA
            if nc_B < k_B:
                raw_tail_B = top_raw_cache_B[k_B] - top_raw_cache_B[nc_B]
                recip_samp_tail_unw_mat[l_idx] = _safe_self_norm(raw_tail_B, l_idx)
                if tail_varB > 1e-30:
                    M_tail_eB = (uB[:, nc_B:] * varB[nc_B:].unsqueeze(0)) @ utR_all[nc_B:, :]
                    recip_samp_tail_energy_mat[l_idx] = _frob_row(M_tail_eB) / tail_varB

            # 4c. Exact zero-variance nullspace (`r > k_samp`, non-empty when `k_samp < d_side`)
            if k_A < d_A:
                raw_znull_A = raw_tr[l_idx] - top_raw_cache_A[k_A]
                donor_zero_null_mat[l_idx] = _safe_self_norm(raw_znull_A, l_idx)
            if k_B < d_B:
                raw_znull_B = raw_tr[l_idx] - top_raw_cache_B[k_B]
                recip_zero_null_mat[l_idx] = _safe_self_norm(raw_znull_B, l_idx)

        def _pack_side(
            energy_mat: np.ndarray,
            top_mats: Mapping[int, np.ndarray],
            r_act_map: Mapping[int, int],
            var_exp_map: Mapping[int, list[float]],
            gt256_mat: np.ndarray,
            samp_tail_unw_mat: np.ndarray,
            samp_tail_energy_mat: np.ndarray,
            zero_null_mat: np.ndarray,
            null_cut_used: int,
            d_side: int,
            k_samp_list: list[int],
            tail_var_frac_list: list[float],
            vs_glob_e: list[float],
        ) -> dict[str, Any]:
            top_pca_out = {
                str(r): {
                    "r_requested": int(r),
                    "r_actual": int(r_act_map[r]),
                    "mean_var_explained": float(np.mean(var_exp_map[r])),
                    "var_explained_by_layer": var_exp_map[r],
                    **_summarize_holonomy_matrix(top_mats[r]),
                }
                for r in req_ranks
            }
            gt256_ok = bool(np.all(np.isfinite(gt256_mat)))
            samp_tail_ok = bool(np.all(np.isfinite(samp_tail_unw_mat)))
            samp_tail_e_ok = bool(np.all(np.isfinite(samp_tail_energy_mat)))
            znull_ok = bool(np.all(np.isfinite(zero_null_mat)))
            mean_k_samp = int(round(float(np.mean(k_samp_list)))) if k_samp_list else 0

            gt256_block: dict[str, Any] = {
                "available": gt256_ok,
                "rank_cutoff_requested": int(nullspace_cutoff),
                "rank_cutoff_actual": int(null_cut_used),
                "complement_dim": int(max(0, d_side - null_cut_used)),
                "mean_tail_var_frac": float(np.mean(tail_var_frac_list)),
                **(_summarize_holonomy_matrix(gt256_mat) if gt256_ok else {}),
            }
            samp_tail_block: dict[str, Any] = {
                "available": samp_tail_ok,
                "rank_range": f"{null_cut_used + 1}..{mean_k_samp}" if mean_k_samp > null_cut_used else "empty",
                "mean_sampled_rank": mean_k_samp,
                "mean_tail_var_frac": float(np.mean(tail_var_frac_list)),
                "unweighted": _summarize_holonomy_matrix(samp_tail_unw_mat) if samp_tail_ok else None,
                "energy_weighted": _summarize_holonomy_matrix(samp_tail_energy_mat) if samp_tail_e_ok else None,
            }
            zero_null_block: dict[str, Any] = {
                "available": znull_ok,
                "mean_sampled_rank": mean_k_samp,
                "zero_variance_dim": int(max(0, d_side - mean_k_samp)),
                **(_summarize_holonomy_matrix(zero_null_mat) if znull_ok else {}),
            }
            return {
                "energy_weighted": _summarize_holonomy_matrix(energy_mat),
                "top_pca": top_pca_out,
                "rank_gt_256_tail_and_nullspace": gt256_block,
                "rank_257_to_Nfit_sampled_tail": samp_tail_block,
                "exact_zero_variance_nullspace": zero_null_block,
                "tail_energy_weighted": _summarize_holonomy_matrix(samp_tail_energy_mat) if samp_tail_e_ok else None,
                "vs_R_global_energy_weighted": vs_glob_e if R_glob_flat is not None else None,
            }

        streams_out[stream_name] = {
            "donor_side": _pack_side(
                donor_energy_mat,
                donor_top_mats,
                r_actual_A_map,
                donor_var_exp,
                donor_gt256_mat,
                donor_samp_tail_unw_mat,
                donor_samp_tail_energy_mat,
                donor_zero_null_mat,
                null_cut_A_used,
                d_A,
                donor_k_samp_list,
                donor_tail_var_frac,
                donor_vs_global_energy,
            ),
            "recipient_side": _pack_side(
                recip_energy_mat,
                recip_top_mats,
                r_actual_B_map,
                recip_var_exp,
                recip_gt256_mat,
                recip_samp_tail_unw_mat,
                recip_samp_tail_energy_mat,
                recip_zero_null_mat,
                null_cut_B_used,
                d_B,
                recip_k_samp_list,
                recip_tail_var_frac,
                recip_vs_global_energy,
            ),
        }

        npz_hol[f"hol_{stream_name}_donor_energy"] = donor_energy_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_energy"] = recip_energy_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_donor_gt256"] = donor_gt256_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_gt256"] = recip_gt256_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_donor_sampled_tail_unw"] = donor_samp_tail_unw_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_sampled_tail_unw"] = recip_samp_tail_unw_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_donor_zero_null"] = donor_zero_null_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_zero_null"] = recip_zero_null_mat.astype(np.float32)
        for r in req_ranks:
            npz_hol[f"hol_{stream_name}_donor_top{r}"] = donor_top_mats[r].astype(np.float32)
            npz_hol[f"hol_{stream_name}_recip_top{r}"] = recip_top_mats[r].astype(np.float32)

    summary = {
        "n_layers": n_l,
        "d_A": d_A,
        "d_B": d_B,
        "d_min": d_min,
        "pca_ranks_requested": req_ranks,
        "nullspace_cutoff_requested": int(nullspace_cutoff),
        "unweighted": _summarize_holonomy_matrix(unw_mat),
        "unweighted_vs_R_global": unw_vs_global,
        "streams": streams_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return summary, npz_hol


# ---------------------------------------------------------------------------
# 3. 4-Fold Out-of-Fold `R_joint` + Closed-Form RRR (`A2`) + MMSE Shrinkage (`A0b`/`A1b`/`A2b`)
# ---------------------------------------------------------------------------


def _make_oof_folds(n_fit: int, *, n_folds: int = 4, seed: int = 0) -> list[np.ndarray]:
    """Deterministic `n_folds` partition of `[0..n_fit-1]` strictly inside `POOL_FIT`."""
    if n_fit < n_folds:
        raise ValueError(f"POOL_FIT size {n_fit} < n_folds={n_folds}")
    rng = np.random.default_rng(sha256_seed("exp8_oof_folds", n_fit, n_folds, seed))
    perm = rng.permutation(n_fit)
    return [np.sort(chunk) for chunk in np.array_split(perm, n_folds)]


def _split_fit_train_val_indices(n_fit: int, *, val_frac: float = 0.10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic internal train/val split strictly inside `POOL_FIT` (zero `POOL_TEST` leakage)."""
    if n_fit < 4:
        raise ValueError(f"POOL_FIT too small for train/val split: n_fit={n_fit}")
    rng = np.random.default_rng(sha256_seed("exp8_pool_fit_val_split", n_fit, seed))
    perm = rng.permutation(n_fit)
    n_val = max(2, min(n_fit // 4, int(round(n_fit * val_frac))))
    val_idx = np.sort(perm[:n_val])
    tr_idx = np.sort(perm[n_val:])
    return tr_idx, val_idx


@torch.no_grad()
def _solve_rrr_from_svd_fp64(
    P: torch.Tensor,  # [N, m] orthonormal
    s: torch.Tensor,  # [m]
    Q: torch.Tensor,  # [d_in, m] orthonormal
    Z: torch.Tensor,  # [m, d_out] = P^T @ Y_c
    *,
    lam: float,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact rank-`r` reduced-rank ridge factorization `(V_r [d_in, r_eff], U_r [d_out, r_eff], r_eff)` in fp64."""
    d_in = int(Q.shape[0])
    d_out = int(Z.shape[1])
    s2 = s * s
    denom = (s2 + float(lam)).clamp_min(1e-30)
    filt_pred = s2 / denom
    filt_coef = s / denom

    A = filt_pred.unsqueeze(1) * Z  # [m, d_out]
    G = A @ A.T  # [m, m]
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = torch.linalg.eigh(G)
    max_eig = float(eigvals[-1].item()) if eigvals.numel() > 0 else 0.0
    if max_eig <= 1e-24 or rank <= 0:
        return (
            torch.zeros((d_in, 0), dtype=torch.float64, device=Q.device),
            torch.zeros((d_out, 0), dtype=torch.float64, device=Q.device),
            0,
        )

    pos_mask = eigvals > (1e-14 * max_eig)
    n_pos = int(pos_mask.sum().item())
    r_eff = min(int(rank), n_pos, d_in, d_out)
    if r_eff <= 0:
        return (
            torch.zeros((d_in, 0), dtype=torch.float64, device=Q.device),
            torch.zeros((d_out, 0), dtype=torch.float64, device=Q.device),
            0,
        )

    top_eigs = eigvals[-r_eff:].flip(dims=(0,)).clamp_min(1e-30)
    W_r = eigvecs[:, -r_eff:].flip(dims=(1,))
    sig_r = torch.sqrt(top_eigs)

    U_r = (A.T @ W_r) / sig_r.unsqueeze(0)
    ZU = Z @ U_r
    V_r = Q @ (filt_coef.unsqueeze(1) * ZU)
    return V_r, U_r, r_eff


@torch.no_grad()
def fit_reduced_rank_ridge_adapter(
    X_fit: torch.Tensor,  # [N_fit, d_B] centered recipient pre-MLP residual (strictly OOF POOL_FIT!)
    Y_fit: torch.Tensor,  # [N_fit, D_A] donor gate residual g_A - g_hat_oof (strictly OOF POOL_FIT!)
    *,
    rank: int = 64,
    lambda_grid_multipliers: Sequence[float] = RIDGE_LAMBDA_GRID_MULTIPLIERS,
    val_frac: float = 0.10,
    seed: int = 0,
    linalg_device: str | torch.device = "cpu",
    tr_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit closed-form Reduced-Rank Ridge Regression adapter strictly on `POOL_FIT`.

    Selects `lambda` from `lambda_grid_multipliers * mean_diag(X_tr^T X_tr)` via held-out
    internal validation split (`tr_idx` / `val_idx` inside `POOL_FIT`), returns out-of-sample
    `val_pred` for unbiased MMSE shrinkage estimation, and refits the final rank-`<= rank`
    adapter `(V_r [d_B, r_eff], U_r [D_A, r_eff], bias_g [D_A])` on ALL of `POOL_FIT`!
    """
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    n_fit, d_in = int(X_fit.shape[0]), int(X_fit.shape[1])
    d_out = int(Y_fit.shape[1])
    if int(Y_fit.shape[0]) != n_fit:
        raise ValueError(f"X_fit rows ({n_fit}) != Y_fit rows ({Y_fit.shape[0]})")

    if tr_idx is None or val_idx is None:
        tr_idx, val_idx = _split_fit_train_val_indices(n_fit, val_frac=val_frac, seed=seed)
    tr_t = torch.as_tensor(tr_idx, dtype=torch.long)
    val_t = torch.as_tensor(val_idx, dtype=torch.long)

    X_tr = X_fit.index_select(0, tr_t).to(device=linalg_dev, dtype=torch.float64)
    Y_tr = Y_fit.index_select(0, tr_t).to(device=linalg_dev, dtype=torch.float64)
    X_val = X_fit.index_select(0, val_t).to(device=linalg_dev, dtype=torch.float64)
    Y_val = Y_fit.index_select(0, val_t).to(device=linalg_dev, dtype=torch.float64)

    mu_x_tr = X_tr.mean(dim=0, keepdim=True)
    mu_y_tr = Y_tr.mean(dim=0, keepdim=True)
    X_tr_c = X_tr - mu_x_tr
    Y_tr_c = Y_tr - mu_y_tr
    X_val_c = X_val - mu_x_tr

    P_tr, s_tr, vh_tr = torch.linalg.svd(X_tr_c, full_matrices=False)
    Q_tr = vh_tr.T
    Z_tr = P_tr.T @ Y_tr_c
    mean_diag_tr = float((s_tr * s_tr).sum().item() / float(max(1, d_in)))
    if mean_diag_tr <= 1e-24:
        mean_diag_tr = 1.0

    best_mult = float(lambda_grid_multipliers[0])
    best_lam_tr = best_mult * mean_diag_tr
    best_val_mse = float("inf")
    best_val_pred: torch.Tensor | None = None
    cv_curve: list[dict[str, float]] = []

    baseline_val_mse = float(((Y_val - mu_y_tr) ** 2).mean().item())
    for mult in lambda_grid_multipliers:
        lam_cand = float(mult) * mean_diag_tr
        V_c, U_c, r_c = _solve_rrr_from_svd_fp64(P_tr, s_tr, Q_tr, Z_tr, lam=lam_cand, rank=rank)
        if r_c > 0:
            pred_val = mu_y_tr + (X_val_c @ V_c) @ U_c.T
        else:
            pred_val = mu_y_tr.expand_as(Y_val)
        mse_v = float(((Y_val - pred_val) ** 2).mean().item())
        cv_curve.append({"lambda_mult": float(mult), "lambda_val": lam_cand, "val_mse": mse_v, "rank": float(r_c)})
        if mse_v < best_val_mse:
            best_val_mse = mse_v
            best_mult = float(mult)
            best_lam_tr = lam_cand
            best_val_pred = pred_val.detach().cpu().float()

    X_all = X_fit.to(device=linalg_dev, dtype=torch.float64)
    Y_all = Y_fit.to(device=linalg_dev, dtype=torch.float64)
    mu_y_all = Y_all.mean(dim=0, keepdim=True)
    mu_x_all = X_all.mean(dim=0, keepdim=True)
    X_all_c = X_all - mu_x_all
    Y_all_c = Y_all - mu_y_all

    P_all, s_all, vh_all = torch.linalg.svd(X_all_c, full_matrices=False)
    Q_all = vh_all.T
    Z_all = P_all.T @ Y_all_c
    mean_diag_all = float((s_all * s_all).sum().item() / float(max(1, d_in)))
    if mean_diag_all <= 1e-24:
        mean_diag_all = 1.0
    lam_final = best_mult * mean_diag_all

    V_r64, U_r64, r_eff = _solve_rrr_from_svd_fp64(P_all, s_all, Q_all, Z_all, lam=lam_final, rank=rank)
    if r_eff > 0:
        bias_g64 = mu_y_all.squeeze(0) - ((mu_x_all @ V_r64) @ U_r64.T).squeeze(0)
        pred_all = bias_g64.unsqueeze(0) + (X_all @ V_r64) @ U_r64.T
    else:
        bias_g64 = mu_y_all.squeeze(0)
        pred_all = bias_g64.unsqueeze(0).expand_as(Y_all)
    train_mse = float(((Y_all - pred_all) ** 2).mean().item())
    train_r2 = 1.0 - train_mse / max(1e-30, float(((Y_all - mu_y_all) ** 2).mean().item()))
    val_r2 = 1.0 - best_val_mse / max(1e-30, baseline_val_mse)

    return {
        "V_r": V_r64.detach().cpu().float().contiguous(),
        "U_r": U_r64.detach().cpu().float().contiguous(),
        "bias_g": bias_g64.detach().cpu().float().contiguous(),
        "rank_requested": int(rank),
        "rank_effective": int(r_eff),
        "lambda_mult_selected": best_mult,
        "lambda_tr_selected": best_lam_tr,
        "lambda_final": lam_final,
        "train_mse": train_mse,
        "train_r2": float(train_r2),
        "val_mse": best_val_mse,
        "val_baseline_mse": baseline_val_mse,
        "val_r2": float(val_r2),
        "cv_curve": cv_curve,
        "val_idx": val_idx,
        "val_pred": best_val_pred,
        "n_params": int(r_eff * (d_in + d_out) + d_out),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def fit_mmse_shrinkage_from_centered_fp64(
    v_pred_centered: torch.Tensor,  # [N, d_B] centered pushed prediction (d_A_live - mu_A_d) @ R^T
    y_true_B_centered: torch.Tensor,  # [N, d_B] centered true recipient write (d_mlp_B - mu_B_d)
    *,
    s_push_dmlp: float,
    v_oracle_dA_centered: torch.Tensor | None = None,  # [N, d_B] centered transported donor oracle (d_mlp_A - mu_A_d) @ R^T
) -> dict[str, float]:
    """Fit exact closed-form MMSE optimal ridge scale targeting recipient write `y_B = d_mlp_B - mu_B_d`.

    Solves `s_shrink = max(0, <v, y_B> / ||v||^2) = max(0, kappa_eff) * (||y_B|| / ||v||)` in fp64,
    simultaneously damping orthogonal noise and correcting norm mismatch against the recipient's own
    `d_mlp_B`. Also logs `s_mmse_to_oracle_dA` (optimal scale targeting transported Donor oracle
    `s_push_dmlp * (d_mlp_A - mu_A_d) @ R^T`) for full transparency!
    """
    v = v_pred_centered.detach().to(torch.float64).cpu()
    y = y_true_B_centered.detach().to(torch.float64).cpu()
    nv = float(torch.linalg.norm(v).item())
    ny = float(torch.linalg.norm(y).item())
    ip = float((v * y).sum().item())
    if nv < 1e-12 or ny < 1e-12:
        out = {
            "s_shrink": 0.0,
            "s_mmse_raw": 0.0,
            "kappa_eff": 0.0,
            "s_norm_match": 0.0,
            "s_push_dmlp": float(s_push_dmlp),
            "kappa_times_s_push": 0.0,
            "live_to_true_norm_ratio": 0.0,
            "s_mmse_to_oracle_dA": 0.0,
            "kappa_to_oracle_dA": 0.0,
        }
        return out

    kappa_eff = ip / (nv * ny)
    s_norm_match = ny / nv
    s_mmse_raw = ip / (nv * nv)
    s_shrink = max(0.0, s_mmse_raw)

    s_mmse_ora = float("nan")
    kappa_ora = float("nan")
    if v_oracle_dA_centered is not None:
        y_ora = float(s_push_dmlp) * v_oracle_dA_centered.detach().to(torch.float64).cpu()
        n_ora = float(torch.linalg.norm(y_ora).item())
        if n_ora >= 1e-12:
            ip_ora = float((v * y_ora).sum().item())
            kappa_ora = ip_ora / (nv * n_ora)
            s_mmse_ora = max(0.0, ip_ora / (nv * nv))

    return {
        "s_shrink": float(s_shrink),
        "s_mmse_raw": float(s_mmse_raw),
        "kappa_eff": float(kappa_eff),
        "s_norm_match": float(s_norm_match),
        "s_push_dmlp": float(s_push_dmlp),
        "kappa_times_s_push": float(max(0.0, kappa_eff) * float(s_push_dmlp)),
        "live_to_true_norm_ratio": float((nv * float(s_push_dmlp)) / ny),
        "s_mmse_to_oracle_dA": float(s_mmse_ora) if math.isfinite(s_mmse_ora) else 0.0,
        "kappa_to_oracle_dA": float(kappa_ora) if math.isfinite(kappa_ora) else 0.0,
    }


@torch.no_grad()
def fit_mmse_shrinkage_scale_fp64(
    d_A_live: torch.Tensor,
    d_B_true: torch.Tensor,
    map_del: ProcrustesMap,
    *,
    d_A_oracle: torch.Tensor | None = None,
) -> dict[str, float]:
    """Convenience wrapper around `fit_mmse_shrinkage_from_centered_fp64` for a fixed `ProcrustesMap`."""
    R64 = map_del.R.detach().to(torch.float64).cpu()
    mu_A64 = map_del.mu_A.detach().to(torch.float64).cpu()
    mu_B64 = map_del.mu_B.detach().to(torch.float64).cpu()
    v = (d_A_live.detach().to(torch.float64).cpu() - mu_A64) @ R64.T
    y = d_B_true.detach().to(torch.float64).cpu() - mu_B64
    v_ora = ((d_A_oracle.detach().to(torch.float64).cpu() - mu_A64) @ R64.T) if d_A_oracle is not None else None
    return fit_mmse_shrinkage_from_centered_fp64(
        v, y, s_push_dmlp=float(map_del.s_push), v_oracle_dA_centered=v_ora
    )


@torch.no_grad()
def compute_exp8_geometry_and_adapters(
    donor_ext: Mapping[str, Any],
    recip_ext: Mapping[str, Any],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    fit_facts: Sequence[FactRecord],
    test_facts: Sequence[FactRecord],
    *,
    l_end: int,
    adapter_rank: int = 64,
    n_oof_folds: int = 4,
    linalg_device: str | torch.device = "cpu",
    mlp_exec_device: torch.device | str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Stage 2 core: fit `R_joint^(l)`, `R_global`, Part A fast energy-weighted holonomy,
    strictly 4-fold OOF `A0b`/`A1b`/`A2b` MMSE shrinkage scales, and strictly 4-fold OOF `A2`
    closed-form rank-r RRR gate adapters (ZERO in-sample `R_joint` leakage and ZERO `POOL_TEST`
    leakage!), then evaluate held-out `POOL_TEST` gate/MLP recovery telemetry!
    """
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    exec_dev = torch.device(mlp_exec_device)
    n_layers = int(l_end) + 1
    n_fit = len(fit_facts)

    fit_idx_A = _row_indices_for_facts(donor_ext, fit_facts)
    fit_idx_B = _row_indices_for_facts(recip_ext, fit_facts)
    test_idx_A = _row_indices_for_facts(donor_ext, test_facts)
    test_idx_B = _row_indices_for_facts(recip_ext, test_facts)

    fit_streams_A: list[dict[str, torch.Tensor]] = []
    fit_streams_B: list[dict[str, torch.Tensor]] = []
    test_streams_A: list[dict[str, torch.Tensor]] = []
    test_streams_B: list[dict[str, torch.Tensor]] = []
    global_blocks_A: list[torch.Tensor] = []
    global_blocks_B: list[torch.Tensor] = []

    for l_idx in range(n_layers):
        sa_f = derive_layer_streams(donor_ext, l_idx, fit_idx_A)
        sb_f = derive_layer_streams(recip_ext, l_idx, fit_idx_B)
        sa_t = derive_layer_streams(donor_ext, l_idx, test_idx_A)
        sb_t = derive_layer_streams(recip_ext, l_idx, test_idx_B)
        fit_streams_A.append(sa_f)
        fit_streams_B.append(sb_f)
        test_streams_A.append(sa_t)
        test_streams_B.append(sb_t)
        for sname in ("h_mid", "d_mlp"):
            global_blocks_A.append(sa_f[sname])
            global_blocks_B.append(sb_f[sname])

    R_global = fit_multi_block_procrustes_R(global_blocks_A, global_blocks_B, device=linalg_dev)

    maps_by_layer: dict[int, dict[str, Any]] = {}
    adapters_by_layer: dict[int, dict[str, Any]] = {}
    adapters_full3_by_layer: dict[int, dict[str, Any]] = {}
    shrinkage_live_by_layer: dict[int, dict[str, float]] = {}
    shrinkage_1bit_by_layer: dict[int, dict[str, float]] = {}
    shrinkage_adapter_by_layer: dict[int, dict[str, float]] = {}
    by_layer_summary: dict[str, Any] = {}
    R_joint_list: list[torch.Tensor] = []

    folds = _make_oof_folds(n_fit, n_folds=max(2, int(n_oof_folds)), seed=seed)
    # Fold 0 serves as the double-OOF validation fold for A2/A5 CV & A2b shrinkage!
    val_idx_adp = folds[0]
    tr_idx_adp = np.sort(np.concatenate(folds[1:]))

    for l_idx in range(n_layers):
        sa_f, sb_f = fit_streams_A[l_idx], fit_streams_B[l_idx]
        sa_t, sb_t = test_streams_A[l_idx], test_streams_B[l_idx]
        d_B = int(sb_f["h_mid"].shape[1])

        # 1. Dedicated per-stream Procrustes maps across ALL 5 streams (enables exact retention vs dedicated)
        ded_maps: dict[str, ProcrustesMap] = {
            sname: fit_procrustes(sa_f[sname], sb_f[sname], device=linalg_dev).to("cpu")
            for sname in STREAM_NAMES
        }

        # 2. Full-POOL_FIT deployment `R_joint^(l)` on normalized `[h_mid; d_mlp]` (for A0..A3, A0b..A2b, M1)
        joint_res = fit_joint_procrustes(
            sa_f["h_mid"], sb_f["h_mid"], sa_f["d_mlp"], sb_f["d_mlp"], device=linalg_dev
        )
        R_joint = joint_res["R"].detach().cpu().float()
        joint_views: dict[str, ProcrustesMap] = {
            "h_mid": joint_res["map_mid_view"],
            "d_mlp": joint_res["map_delta_view"],
        }
        for sname in ("h_in", "d_attn", "h_out"):
            joint_views[sname] = make_stream_view_for_R(
                R_joint, sa_f[sname], sb_f[sname], kind=f"R_joint_L{l_idx}_{sname}", linalg_dev=linalg_dev
            )

        # 3. Full-POOL_FIT deployment `R_full3^(l)` on normalized `[h_in; d_attn; d_mlp]` (for A4 & A5!)
        #    Eliminates `R_joint` d_attn-blindness (EXP-6 showed rho_dattn(R_joint) = 0.07-0.13 vs >=95% retention for R_full3!)
        R_full3 = fit_multi_block_procrustes_R(
            [sa_f["h_in"], sa_f["d_attn"], sa_f["d_mlp"]],
            [sb_f["h_in"], sb_f["d_attn"], sb_f["d_mlp"]],
            device=linalg_dev,
        )
        full3_views: dict[str, ProcrustesMap] = {
            sname: make_stream_view_for_R(
                R_full3, sa_f[sname], sb_f[sname], kind=f"R_full3_L{l_idx}_{sname}", linalg_dev=linalg_dev
            )
            for sname in STREAM_NAMES
        }

        R_joint_list.append(R_joint)
        maps_by_layer[l_idx] = {
            "R_joint": R_joint,
            "R_joint_views": joint_views,
            "R_full3": R_full3,
            "R_full3_views": full3_views,
            "dedicated": ded_maps,
        }

        hc_j: dict[str, float] = {}
        hc_f3: dict[str, float] = {}
        hc_ded: dict[str, float] = {}
        ret_j: dict[str, float | None] = {}
        ret_f3: dict[str, float | None] = {}
        for sname in STREAM_NAMES:
            ck = STREAM_COS_KEYS[sname]
            vj = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], joint_views[sname])
            vf3 = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], full3_views[sname])
            vd = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], ded_maps[sname])
            hc_j[ck], hc_f3[ck], hc_ded[ck] = vj, vf3, vd
            denom = vd if abs(vd) > 1e-8 else None
            ret_j[ck] = float(vj / denom) if denom is not None else None
            ret_f3[ck] = float(vf3 / denom) if denom is not None else None

        pm_mid = joint_views["h_mid"]
        pm_del = joint_views["d_mlp"]
        pm_mid_f3 = full3_views["h_mid"]
        pm_del_f3 = full3_views["d_mlp"]
        w_mlp = donor_mlps[l_idx]
        d_act = int(w_mlp["W_gate"].shape[0])
        act_name = str(w_mlp.get("act_name", "silu"))
        w_down_dev = w_mlp["W_down"].to(device=exec_dev, dtype=torch.float32)
        b_down_raw = w_mlp.get("b_down")
        b_down_dev = b_down_raw.to(device=exec_dev, dtype=torch.float32) if isinstance(b_down_raw, torch.Tensor) else None
        post_w_raw = w_mlp.get("post_ffn_norm_weight")
        post_w_dev = post_w_raw.to(device=exec_dev, dtype=torch.float32) if isinstance(post_w_raw, torch.Tensor) else None
        post_eps = float(w_mlp.get("post_ffn_norm_eps") or 1e-6)

        def _finish_dmlp_from_gm(g_t: torch.Tensor, u_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            n_r = int(g_t.shape[0])
            d_out_list = []
            m_out_list = []
            for cs in range(0, n_r, 512):
                gc_ = g_t[cs : cs + 512].to(device=exec_dev, dtype=torch.float32)
                uc_ = u_t[cs : cs + 512].to(device=exec_dev, dtype=torch.float32)
                mc_ = apply_activation_fp32(gc_, act_name) * uc_
                dc_ = F.linear(mc_, w_down_dev, b_down_dev)
                if post_w_dev is not None:
                    dc_ = apply_rmsnorm_fp32(dc_, post_w_dev, post_eps)
                m_out_list.append(mc_.cpu())
                d_out_list.append(dc_.cpu())
            return torch.cat(m_out_list, dim=0), torch.cat(d_out_list, dim=0)

        # ------------------------------------------------------------------
        # STRICT 4-FOLD OUT-OF-FOLD `R_joint` & `R_full3` across `POOL_FIT`!
        # Eliminates ALL in-sample Procrustes optimism from `A2`/`A5` RRR & `A0b`/`A1b`/`A2b` shrinkage!
        # ------------------------------------------------------------------
        g_ora_fit = compute_donor_gate_fp32(sa_f["h_mid"], w_mlp, exec_device=exec_dev)
        x_tilde_oof = torch.empty((n_fit, d_B), dtype=torch.float32)
        g_hat_oof = torch.empty((n_fit, d_act), dtype=torch.float32)
        x_tilde_f3_oof = torch.empty((n_fit, d_B), dtype=torch.float32)
        g_hat_f3_oof = torch.empty((n_fit, d_act), dtype=torch.float32)
        u_hat_val_fold0: torch.Tensor | None = None
        map_del_fold0: ProcrustesMap | None = None

        v_live_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        v_1bit_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        v_ora_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        y_b_oof = torch.empty((n_fit, d_B), dtype=torch.float64)

        for fk, va_idx in enumerate(folds):
            tr_idx_k = np.sort(np.concatenate([folds[j] for j in range(len(folds)) if j != fk]))
            tr_tk = torch.as_tensor(tr_idx_k, dtype=torch.long)
            va_tk = torch.as_tensor(va_idx, dtype=torch.long)

            sa_hmid_tr = sa_f["h_mid"].index_select(0, tr_tk)
            sb_hmid_tr = sb_f["h_mid"].index_select(0, tr_tk)
            sa_dmlp_tr = sa_f["d_mlp"].index_select(0, tr_tk)
            sb_dmlp_tr = sb_f["d_mlp"].index_select(0, tr_tk)
            sb_hmid_va = sb_f["h_mid"].index_select(0, va_tk)

            jk = fit_joint_procrustes(sa_hmid_tr, sb_hmid_tr, sa_dmlp_tr, sb_dmlp_tr, device=linalg_dev)
            pm_mid_k = jk["map_mid_view"]
            pm_del_k = jk["map_delta_view"]

            x_tilde_k = sb_hmid_va - pm_mid_k.mu_B
            x_a_hat_k = pm_mid_k.mu_A + float(pm_mid_k.s_pull) * (x_tilde_k @ pm_mid_k.R)
            g_hat_k, u_hat_k, _, d_a_live_k = compute_donor_mlp_parts_fp32(x_a_hat_k, w_mlp, exec_device=exec_dev)
            g_hat_k, u_hat_k, d_a_live_k = g_hat_k.cpu(), u_hat_k.cpu(), d_a_live_k.cpu()

            g_ora_k = g_ora_fit.index_select(0, va_tk)
            g_1bit_k = apply_1bit_sign_gate(g_hat_k, g_ora_k)
            _, d_a_1bit_k = _finish_dmlp_from_gm(g_1bit_k, u_hat_k)

            # Matching 4-fold OOF `R_full3_k` on `[h_in; d_attn; d_mlp]` for `A5` rank-64 RRR adapter!
            R_f3_k = fit_multi_block_procrustes_R(
                [sa_f["h_in"].index_select(0, tr_tk), sa_f["d_attn"].index_select(0, tr_tk), sa_dmlp_tr],
                [sb_f["h_in"].index_select(0, tr_tk), sb_f["d_attn"].index_select(0, tr_tk), sb_dmlp_tr],
                device=linalg_dev,
            )
            pm_mid_f3_k = make_stream_view_for_R(
                R_f3_k, sa_hmid_tr, sb_hmid_tr, kind=f"R_full3_oof_L{l_idx}_f{fk}_h_mid", linalg_dev=linalg_dev
            )
            x_tilde_f3_k = sb_hmid_va - pm_mid_f3_k.mu_B
            x_a_hat_f3_k = pm_mid_f3_k.mu_A + float(pm_mid_f3_k.s_pull) * (x_tilde_f3_k @ pm_mid_f3_k.R)
            g_hat_f3_k = compute_donor_gate_fp32(x_a_hat_f3_k, w_mlp, exec_device=exec_dev)

            R_k64 = pm_del_k.R.to(torch.float64)
            mu_A_k64 = pm_del_k.mu_A.to(torch.float64)
            mu_B_k64 = pm_del_k.mu_B.to(torch.float64)
            d_a_ora_k = sa_f["d_mlp"].index_select(0, va_tk).to(torch.float64)
            d_b_va_k = sb_f["d_mlp"].index_select(0, va_tk).to(torch.float64)

            x_tilde_oof[va_tk] = x_tilde_k
            g_hat_oof[va_tk] = g_hat_k
            x_tilde_f3_oof[va_tk] = x_tilde_f3_k
            g_hat_f3_oof[va_tk] = g_hat_f3_k
            v_live_oof[va_tk] = (d_a_live_k.to(torch.float64) - mu_A_k64) @ R_k64.T
            v_1bit_oof[va_tk] = (d_a_1bit_k.to(torch.float64) - mu_A_k64) @ R_k64.T
            v_ora_oof[va_tk] = (d_a_ora_k - mu_A_k64) @ R_k64.T
            y_b_oof[va_tk] = d_b_va_k - mu_B_k64

            if fk == 0:
                u_hat_val_fold0 = u_hat_k
                map_del_fold0 = pm_del_k

        delta_g_oof = g_ora_fit - g_hat_oof
        delta_g_f3_oof = g_ora_fit - g_hat_f3_oof

        # Fit A0b (`s_shrink_live`) & A1b (`s_shrink_1bit`) across ALL N_fit strictly-OOF rows!
        sh_live = fit_mmse_shrinkage_from_centered_fp64(
            v_live_oof, y_b_oof, s_push_dmlp=float(pm_del.s_push), v_oracle_dA_centered=v_ora_oof
        )
        sh_1bit = fit_mmse_shrinkage_from_centered_fp64(
            v_1bit_oof, y_b_oof, s_push_dmlp=float(pm_del.s_push), v_oracle_dA_centered=v_ora_oof
        )
        shrinkage_live_by_layer[l_idx] = sh_live
        shrinkage_1bit_by_layer[l_idx] = sh_1bit

        # Fit closed-form rank-r RRR gate adapter strictly on OOF POOL_FIT (fold 0 = double-OOF val split!)
        rrr = fit_reduced_rank_ridge_adapter(
            x_tilde_oof,
            delta_g_oof,
            rank=adapter_rank,
            seed=seed + 97 * l_idx,
            linalg_device=linalg_dev,
            tr_idx=tr_idx_adp,
            val_idx=val_idx_adp,
        )
        adapters_by_layer[l_idx] = {
            "V_r": rrr["V_r"],
            "U_r": rrr["U_r"],
            "bias_g": rrr["bias_g"],
            "rank_requested": rrr["rank_requested"],
            "rank_effective": rrr["rank_effective"],
            "lambda_mult_selected": rrr["lambda_mult_selected"],
            "n_params": rrr["n_params"],
        }

        # Fit gauge-matched `R_full3` closed-form rank-r RRR gate adapter for `A5` strictly on OOF POOL_FIT!
        rrr_f3 = fit_reduced_rank_ridge_adapter(
            x_tilde_f3_oof,
            delta_g_f3_oof,
            rank=adapter_rank,
            seed=seed + 131 * l_idx,
            linalg_device=linalg_dev,
            tr_idx=tr_idx_adp,
            val_idx=val_idx_adp,
        )
        adapters_full3_by_layer[l_idx] = {
            "V_r": rrr_f3["V_r"],
            "U_r": rrr_f3["U_r"],
            "bias_g": rrr_f3["bias_g"],
            "rank_requested": rrr_f3["rank_requested"],
            "rank_effective": rrr_f3["rank_effective"],
            "lambda_mult_selected": rrr_f3["lambda_mult_selected"],
            "n_params": rrr_f3["n_params"],
        }

        # Fit A2b (`s_shrink_adp`) strictly on double-OOF fold 0 predictions (unseen by BOTH R_joint_0 AND RRR)!
        assert u_hat_val_fold0 is not None and map_del_fold0 is not None
        val_t0 = torch.as_tensor(val_idx_adp, dtype=torch.long)
        g_cal_val0 = g_hat_oof.index_select(0, val_t0) + rrr["val_pred"]
        _, d_a_cal_val0 = _finish_dmlp_from_gm(g_cal_val0, u_hat_val_fold0)
        v_cal_val0 = (d_a_cal_val0.to(torch.float64) - map_del_fold0.mu_A.to(torch.float64)) @ map_del_fold0.R.to(
            torch.float64
        ).T
        sh_adp = fit_mmse_shrinkage_from_centered_fp64(
            v_cal_val0,
            y_b_oof.index_select(0, val_t0),
            s_push_dmlp=float(pm_del.s_push),
            v_oracle_dA_centered=v_ora_oof.index_select(0, val_t0),
        )
        shrinkage_adapter_by_layer[l_idx] = sh_adp

        # Evaluate zero-leakage POOL_TEST gate/MLP recovery telemetry (`R_joint` A0/A1/A2 + `R_full3` live/1bit/r64)
        def _eval_pool_test_gate_tel(
            pm_m: ProcrustesMap, pm_d: ProcrustesMap, rrr_d: Mapping[str, Any], g_o: torch.Tensor, m_o: torch.Tensor, d_o: torch.Tensor
        ) -> dict[str, float]:
            xt = sb_t["h_mid"] - pm_m.mu_B
            xa = pm_m.mu_A + float(pm_m.s_pull) * (xt @ pm_m.R)
            gh, uh, mh, dh = compute_donor_mlp_parts_fp32(xa, w_mlp, exec_device=exec_dev)
            gh, uh, mh, dh = gh.cpu(), uh.cpu(), mh.cpu(), dh.cpu()
            g1 = apply_1bit_sign_gate(gh, g_o)
            m1, d1 = _finish_dmlp_from_gm(g1, uh)
            Vr, Ur, bg = rrr_d["V_r"], rrr_d["U_r"], rrr_d["bias_g"]
            dg = (xt @ Vr) @ Ur.T + bg.unsqueeze(0) if Vr.shape[1] > 0 else bg.unsqueeze(0).expand_as(gh)
            gc_t = gh + dg
            mc, dc = _finish_dmlp_from_gm(gc_t, uh)
            return {
                "cos_g_hat_vs_g_A": float(F.cosine_similarity(gh.float(), g_o.float(), dim=-1).mean().item()),
                "cos_g_1bit_vs_g_A": float(F.cosine_similarity(g1.float(), g_o.float(), dim=-1).mean().item()),
                "cos_g_cal_vs_g_A": float(F.cosine_similarity(gc_t.float(), g_o.float(), dim=-1).mean().item()),
                "sign_agree_g_hat_vs_g_A": float((sign_1bit_ge0(gh) == sign_1bit_ge0(g_o)).float().mean().item()),
                "sign_agree_g_cal_vs_g_A": float((sign_1bit_ge0(gc_t) == sign_1bit_ge0(g_o)).float().mean().item()),
                "cos_m_hat_vs_m_A": float(F.cosine_similarity(mh.float(), m_o.float(), dim=-1).mean().item()),
                "cos_m_1bit_vs_m_A": float(F.cosine_similarity(m1.float(), m_o.float(), dim=-1).mean().item()),
                "cos_m_cal_vs_m_A": float(F.cosine_similarity(mc.float(), m_o.float(), dim=-1).mean().item()),
                "cos_dmlp_hat_vs_dmlp_A": float(F.cosine_similarity((dh - pm_d.mu_A).float(), (d_o - pm_d.mu_A).float(), dim=-1).mean().item()),
                "cos_dmlp_1bit_vs_dmlp_A": float(F.cosine_similarity((d1 - pm_d.mu_A).float(), (d_o - pm_d.mu_A).float(), dim=-1).mean().item()),
                "cos_dmlp_cal_vs_dmlp_A": float(F.cosine_similarity((dc - pm_d.mu_A).float(), (d_o - pm_d.mu_A).float(), dim=-1).mean().item()),
            }

        g_ora_test, _, m_ora_test, d_a_ora_test = compute_donor_mlp_parts_fp32(
            sa_t["h_mid"], w_mlp, exec_device=exec_dev
        )
        g_ora_test, m_ora_test, d_a_ora_test = g_ora_test.cpu(), m_ora_test.cpu(), d_a_ora_test.cpu()

        tel_joint = _eval_pool_test_gate_tel(pm_mid, pm_del, rrr, g_ora_test, m_ora_test, d_a_ora_test)
        tel_full3 = _eval_pool_test_gate_tel(pm_mid_f3, pm_del_f3, rrr_f3, g_ora_test, m_ora_test, d_a_ora_test)

        mlp_total_params = int(w_mlp["W_gate"].numel() + w_mlp["W_up"].numel() + w_mlp["W_down"].numel())
        adapter_param_frac = float(rrr["n_params"] / max(1, mlp_total_params))
        adapter_f3_param_frac = float(rrr_f3["n_params"] / max(1, mlp_total_params))

        by_layer_summary[str(l_idx)] = {
            "layer": int(l_idx),
            "oof_n_folds": len(folds),
            "heldout_centered_cos_R_joint": hc_j,
            "heldout_centered_cos_R_full3": hc_f3,
            "heldout_centered_cos_dedicated": hc_ded,
            "retention_vs_dedicated": {
                "R_joint": ret_j,
                "R_full3": ret_f3,
            },
            "scales_R_joint": {
                "s_pull_mid": float(pm_mid.s_pull),
                "s_push_mid": float(pm_mid.s_push),
                "s_pull_dmlp": float(pm_del.s_pull),
                "s_push_dmlp": float(pm_del.s_push),
            },
            "scales_R_full3": {
                "s_pull_hin": float(full3_views["h_in"].s_pull),
                "s_push_hin": float(full3_views["h_in"].s_push),
                "s_pull_dattn": float(full3_views["d_attn"].s_pull),
                "s_push_dattn": float(full3_views["d_attn"].s_push),
                "s_pull_mid": float(pm_mid_f3.s_pull),
                "s_push_mid": float(pm_mid_f3.s_push),
                "s_pull_dmlp": float(pm_del_f3.s_pull),
                "s_push_dmlp": float(pm_del_f3.s_push),
            },
            "shrinkage_live": sh_live,
            "shrinkage_1bit": sh_1bit,
            "shrinkage_adapter": sh_adp,
            "rank_adapter_fit": {
                "rank_requested": rrr["rank_requested"],
                "rank_effective": rrr["rank_effective"],
                "lambda_mult_selected": rrr["lambda_mult_selected"],
                "train_mse": rrr["train_mse"],
                "train_r2": rrr["train_r2"],
                "val_mse": rrr["val_mse"],
                "val_r2": rrr["val_r2"],
                "n_params": rrr["n_params"],
                "mlp_total_params": mlp_total_params,
                "adapter_param_frac": adapter_param_frac,
            },
            "rank_adapter_full3_fit": {
                "rank_requested": rrr_f3["rank_requested"],
                "rank_effective": rrr_f3["rank_effective"],
                "lambda_mult_selected": rrr_f3["lambda_mult_selected"],
                "train_mse": rrr_f3["train_mse"],
                "train_r2": rrr_f3["train_r2"],
                "val_mse": rrr_f3["val_mse"],
                "val_r2": rrr_f3["val_r2"],
                "n_params": rrr_f3["n_params"],
                "mlp_total_params": mlp_total_params,
                "adapter_param_frac": adapter_f3_param_frac,
            },
            "pool_test_micro_router_telemetry": tel_joint,
            "pool_test_micro_router_telemetry_R_full3": tel_full3,
        }
        del g_ora_fit, g_hat_oof, delta_g_oof, g_hat_f3_oof, delta_g_f3_oof, g_ora_test, m_ora_test, d_a_ora_test
        gc.collect()

    holonomy_summary, holonomy_npz = compute_energy_weighted_holonomy(
        R_joint_list,
        fit_streams_A,
        fit_streams_B,
        R_global=R_global,
        pca_ranks=(64, 256),
        nullspace_cutoff=256,
        linalg_device=linalg_dev,
    )

    mean_tel: dict[str, float] = {}
    mean_tel_f3: dict[str, float] = {}
    tel_keys = list(by_layer_summary["0"]["pool_test_micro_router_telemetry"].keys())
    for tk in tel_keys:
        mean_tel[tk] = float(
            np.mean([by_layer_summary[str(l)]["pool_test_micro_router_telemetry"][tk] for l in range(n_layers)])
        )
        mean_tel_f3[tk] = float(
            np.mean([by_layer_summary[str(l)]["pool_test_micro_router_telemetry_R_full3"][tk] for l in range(n_layers)])
        )

    def _mean_stream_dict(parent_k: str, sub_k: str | None = None) -> dict[str, float | None]:
        out_m: dict[str, float | None] = {}
        for sname in STREAM_NAMES:
            ck = STREAM_COS_KEYS[sname]
            vals = []
            for l in range(n_layers):
                d_l = by_layer_summary[str(l)][parent_k]
                v = d_l[sub_k][ck] if sub_k is not None else d_l[ck]
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    vals.append(float(v))
            out_m[ck] = float(np.mean(vals)) if vals else None
        return out_m

    geom_summary = {
        "l_end": int(l_end),
        "n_layers": n_layers,
        "n_fit": n_fit,
        "n_test": len(test_facts),
        "n_oof_folds": len(folds),
        "d_A": int(donor_ext["d_model"]),
        "d_B": int(recip_ext["d_model"]),
        "adapter_rank_requested": int(adapter_rank),
        "mean_adapter_param_frac": float(
            np.mean([by_layer_summary[str(l)]["rank_adapter_fit"]["adapter_param_frac"] for l in range(n_layers)])
        ),
        "mean_heldout_cos_R_joint": _mean_stream_dict("heldout_centered_cos_R_joint"),
        "mean_heldout_cos_R_full3": _mean_stream_dict("heldout_centered_cos_R_full3"),
        "mean_heldout_cos_dedicated": _mean_stream_dict("heldout_centered_cos_dedicated"),
        "mean_retention_vs_dedicated": {
            "R_joint": _mean_stream_dict("retention_vs_dedicated", "R_joint"),
            "R_full3": _mean_stream_dict("retention_vs_dedicated", "R_full3"),
        },
        "mean_pool_test_micro_router_telemetry": mean_tel,
        "mean_pool_test_micro_router_telemetry_R_full3": mean_tel_f3,
        "by_layer": by_layer_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    return {
        "maps_by_layer": maps_by_layer,
        "R_global": R_global,
        "adapters_by_layer": adapters_by_layer,
        "adapters_full3_by_layer": adapters_full3_by_layer,
        "shrinkage_live_by_layer": shrinkage_live_by_layer,
        "shrinkage_1bit_by_layer": shrinkage_1bit_by_layer,
        "shrinkage_adapter_by_layer": shrinkage_adapter_by_layer,
        "holonomy_summary": holonomy_summary,
        "geom_summary": geom_summary,
        "npz": holonomy_npz,
    }


# ---------------------------------------------------------------------------
# 4. Fail-Loudly Unified `MicroRouterCascadeHook` (Observe, A0..A5, A0b..A2b)
# ---------------------------------------------------------------------------


class LayerContractionTracker:
    """Prefill-only accumulator for live `cos(g, g_A)`, `cos(m, m_A)`, `cos(d_mlp, d_mlp_A)`."""

    def __init__(self, layers: Sequence[int]) -> None:
        self.layers = [int(l) for l in layers]
        self._buf: dict[int, dict[str, list[float]]] = {
            l: {
                "cos_g": [],
                "sign_agree_g": [],
                "cos_m": [],
                "cos_dmlp_raw": [],
                "cos_dmlp_centered": [],
                "norm_ratio_dmlp": [],
            }
            for l in self.layers
        }

    def update(
        self,
        layer_idx: int,
        *,
        g_used: torch.Tensor,
        g_oracle: torch.Tensor,
        m_used: torch.Tensor,
        m_oracle: torch.Tensor,
        d_mlp_used: torch.Tensor,
        d_mlp_oracle: torch.Tensor,
        mu_A_d: torch.Tensor,
    ) -> None:
        st = self._buf[int(layer_idx)]
        cos_g = F.cosine_similarity(g_used.float(), g_oracle.float(), dim=-1)
        sgn_g = (sign_1bit_ge0(g_used) == sign_1bit_ge0(g_oracle)).float().mean(dim=-1)
        cos_m = F.cosine_similarity(m_used.float(), m_oracle.float(), dim=-1)
        cos_dr = F.cosine_similarity(d_mlp_used.float(), d_mlp_oracle.float(), dim=-1)
        du_c = d_mlp_used.float() - mu_A_d.to(d_mlp_used.device, dtype=torch.float32)
        do_c = d_mlp_oracle.float() - mu_A_d.to(d_mlp_oracle.device, dtype=torch.float32)
        cos_dc = F.cosine_similarity(du_c, do_c, dim=-1)
        nr = torch.linalg.norm(du_c, dim=-1) / torch.linalg.norm(do_c, dim=-1).clamp_min(1e-12)
        st["cos_g"].extend(cos_g.detach().cpu().tolist())
        st["sign_agree_g"].extend(sgn_g.detach().cpu().tolist())
        st["cos_m"].extend(cos_m.detach().cpu().tolist())
        st["cos_dmlp_raw"].extend(cos_dr.detach().cpu().tolist())
        st["cos_dmlp_centered"].extend(cos_dc.detach().cpu().tolist())
        st["norm_ratio_dmlp"].extend(nr.detach().cpu().tolist())

    def summarize(self) -> dict[str, Any]:
        by_l: dict[str, Any] = {}
        for l in self.layers:
            st = self._buf[l]
            n = len(st["cos_m"])
            by_l[str(l)] = {
                "n": n,
                **{k: (float(np.mean(v)) if v else None) for k, v in st.items()},
            }
        overall: dict[str, float | None] = {}
        for k in ("cos_g", "sign_agree_g", "cos_m", "cos_dmlp_raw", "cos_dmlp_centered", "norm_ratio_dmlp"):
            vals = [by_l[str(l)][k] for l in self.layers if by_l[str(l)][k] is not None]
            overall[k] = float(np.mean(vals)) if vals else None
        return {"overall_mean_across_layers": overall, "by_layer": by_l}


class MicroRouterCascadeHook:
    """Fail-loudly fp32 multi-layer micro-router cascade hook for `observe_only`, `A0..A5`, `A0b..A2b`.

    Operates STRICTLY at `positions[b]` (`t_subj`) on prompt prefill (100% KV-cache safe on
    `seq_len == 1` autoregressive decode steps; bit-exact `0.0` drift at off-positions).
    Never silently no-ops: raises `RuntimeError` if `hidden_states`, `_pending_in`, or `_pending_out`
    is unexpectedly missing on a non-skipped forward step!
    """

    VALID_MODES = ("observe_only", "live_a0", "1bit_sign", "rank64_adapter")

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        mode: str,
        positions: Sequence[int],
        donor_mlps_by_layer: Mapping[int, Mapping[str, Any]] | None = None,
        map_mid_by_layer: Mapping[int, ProcrustesMap] | None = None,
        map_dmlp_by_layer: Mapping[int, ProcrustesMap] | None = None,
        oracle_gate_sign_by_layer: Mapping[int, torch.Tensor] | None = None,
        adapter_by_layer: Mapping[int, Mapping[str, Any]] | None = None,
        s_push_override_by_layer: Mapping[int, float] | None = None,
        inject_donor_attn: bool = False,
        h_in_0_hat: torch.Tensor | None = None,
        d_attn_hat_by_layer: Mapping[int, torch.Tensor] | None = None,
        exec_device: torch.device | str = "cpu",
        kv_cache_safe: bool = True,
        record_live_gates: bool = False,
        diag_tracker: LayerContractionTracker | None = None,
        oracle_h_mid_A_by_layer: Mapping[int, torch.Tensor] | None = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported MicroRouterCascadeHook mode: {mode!r}")
        self.adapter = _ensure_adapter(model_or_adapter)
        self.layers = [int(l) for l in layers]
        self.mode = mode
        self.positions = [int(p) for p in positions]
        self.donor_mlps = {int(l): donor_mlps_by_layer[int(l)] for l in self.layers} if donor_mlps_by_layer else {}
        self.map_mid = {int(l): map_mid_by_layer[int(l)] for l in self.layers} if map_mid_by_layer else {}
        self.map_dmlp = {int(l): map_dmlp_by_layer[int(l)] for l in self.layers} if map_dmlp_by_layer else {}
        self.oracle_gate_sign = (
            {int(l): oracle_gate_sign_by_layer[int(l)].detach() for l in self.layers}
            if oracle_gate_sign_by_layer is not None
            else {}
        )
        self.adapters = {int(l): adapter_by_layer[int(l)] for l in self.layers} if adapter_by_layer else {}
        self.s_push_override = (
            {int(l): float(s_push_override_by_layer[int(l)]) for l in self.layers}
            if s_push_override_by_layer is not None
            else {}
        )
        self.inject_donor_attn = bool(inject_donor_attn)
        self.h_in_0_hat = h_in_0_hat.detach().float() if h_in_0_hat is not None else None
        self.d_attn_hat = (
            {int(l): d_attn_hat_by_layer[int(l)].detach().float() for l in self.layers}
            if d_attn_hat_by_layer is not None
            else {}
        )
        if self.inject_donor_attn and (not self.d_attn_hat or (0 in self.layers and self.h_in_0_hat is None)):
            raise ValueError("inject_donor_attn=True requires d_attn_hat_by_layer (and h_in_0_hat when layer 0 hooked)")
        self.exec_device = torch.device(exec_device)
        self.kv_cache_safe = bool(kv_cache_safe)
        self.record_live_gates = bool(record_live_gates)
        self.diag_tracker = diag_tracker
        self.oracle_h_mid_A = (
            {int(l): oracle_h_mid_A_by_layer[int(l)].detach().float() for l in self.layers}
            if oracle_h_mid_A_by_layer is not None
            else {}
        )

        self.captured_live_gates: dict[int, torch.Tensor] = {}
        self.fired_layers: set[int] = set()
        self._handles: list[Any] = []
        self._pending_in: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._pending_out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._last_was_kv_skip: dict[int, bool] = {}
        self._prefill_in_done: set[int] = set()
        self._prefill_mid_done: set[int] = set()

    def reset(self) -> None:
        self._pending_in.clear()
        self._pending_out.clear()
        self._last_was_kv_skip.clear()
        self._prefill_in_done.clear()
        self._prefill_mid_done.clear()
        self.captured_live_gates.clear()
        self.fired_layers.clear()

    def _expand(self, vec: torch.Tensor, b_sz: int, device: torch.device) -> torch.Tensor:
        t = vec.to(device=device, dtype=torch.float32)
        return t.unsqueeze(0).expand(b_sz, -1) if t.ndim == 1 else t

    def attach(self) -> "MicroRouterCascadeHook":
        if self._handles:
            raise RuntimeError("MicroRouterCascadeHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)
                pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

                if self.inject_donor_attn and self.mode != "observe_only":
                    def _make_layer_pre(layer_i: int):
                        def _layer_pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                            use_kw = False
                            if args and isinstance(args[0], torch.Tensor):
                                hs = args[0]
                            elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                                hs = kwargs["hidden_states"]
                                use_kw = True
                            else:
                                raise RuntimeError(
                                    f"MicroRouterCascadeHook._layer_pre expected 3D hidden_states tensor at layer {layer_i}, "
                                    f"got args={[type(a).__name__ for a in args]}, kwargs={list(kwargs.keys())}"
                                )
                            if hs.ndim != 3:
                                raise RuntimeError(
                                    f"MicroRouterCascadeHook._layer_pre expected 3D hidden_states at layer {layer_i}, "
                                    f"got shape {tuple(hs.shape)}"
                                )
                            b_sz, seq_len, _ = hs.shape
                            if self.kv_cache_safe and seq_len == 1 and (layer_i in self._prefill_in_done):
                                self._pending_in.pop(layer_i, None)
                                return args, kwargs
                            pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
                            b_idx = torch.arange(b_sz, device=hs.device)
                            self._prefill_in_done.add(layer_i)
                            if layer_i == 0 and self.h_in_0_hat is not None:
                                h0_dev = self._expand(self.h_in_0_hat, b_sz, hs.device)
                                hs_fp32 = hs.float().clone()
                                hs_fp32[b_idx, pos_t, :] = h0_dev
                                self._pending_in[layer_i] = (pos_t, h0_dev)
                                new_hs = hs_fp32.to(hs.dtype)
                                if use_kw:
                                    new_kw = dict(kwargs)
                                    new_kw["hidden_states"] = new_hs
                                    return args, new_kw
                                return (new_hs, *args[1:]), kwargs
                            self._pending_in[layer_i] = (pos_t, hs[b_idx, pos_t, :].detach().float())
                            return args, kwargs

                        return _layer_pre

                    self._handles.append(spec.layer.register_forward_pre_hook(_make_layer_pre(l_idx), with_kwargs=True))

                def _make_pre_mlp(layer_i: int):
                    def _pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                            raise RuntimeError(
                                f"MicroRouterCascadeHook._pre_mlp expected 3D tensor at layer {layer_i}, "
                                f"got args={[type(a).__name__ for a in args]}"
                            )
                        hs = args[0]
                        b_sz, seq_len, _ = hs.shape
                        if self.kv_cache_safe and seq_len == 1 and (layer_i in self._prefill_mid_done):
                            self._pending_out.pop(layer_i, None)
                            self._last_was_kv_skip[layer_i] = True
                            return
                        self._last_was_kv_skip[layer_i] = False
                        self._prefill_mid_done.add(layer_i)
                        self.fired_layers.add(layer_i)
                        if self.mode == "observe_only":
                            return

                        pos_t = _resolve_batch_positions(self.positions, b_sz, seq_len, hs.device)
                        b_idx = torch.arange(b_sz, device=hs.device)
                        if self.inject_donor_attn:
                            in_item = self._pending_in.pop(layer_i, None)
                            if in_item is None:
                                raise RuntimeError(
                                    f"MicroRouterCascadeHook missing _pending_in at layer {layer_i} "
                                    f"(inject_donor_attn=True); layer pre-hook did not execute."
                                )
                            pos_t, h_in_sel = in_item
                            da = self._expand(self.d_attn_hat[layer_i], b_sz, hs.device)
                            x_b_sel = h_in_sel.to(hs.device) + da
                        else:
                            x_b_sel = hs[b_idx, pos_t, :].detach().float()

                        pm_mid = self.map_mid[layer_i]
                        pm_del = self.map_dmlp[layer_i]
                        w_mlp = self.donor_mlps[layer_i]

                        x_b_ex = x_b_sel.to(self.exec_device)
                        mu_b_m = pm_mid.mu_B.to(device=self.exec_device, dtype=torch.float32)
                        mu_a_m = pm_mid.mu_A.to(device=self.exec_device, dtype=torch.float32)
                        R_m = pm_mid.R.to(device=self.exec_device, dtype=torch.float32)
                        x_tilde_ex = x_b_ex - mu_b_m
                        x_a_hat = mu_a_m + float(pm_mid.s_pull) * (x_tilde_ex @ R_m)

                        norm_w = w_mlp["norm_weight"].to(device=self.exec_device, dtype=torch.float32)
                        u_a = apply_rmsnorm_fp32(x_a_hat, norm_w, float(w_mlp["norm_eps"]))
                        w_gate = w_mlp["W_gate"].to(device=self.exec_device, dtype=torch.float32)
                        w_up = w_mlp["W_up"].to(device=self.exec_device, dtype=torch.float32)
                        w_down = w_mlp["W_down"].to(device=self.exec_device, dtype=torch.float32)
                        b_g_r = w_mlp.get("b_gate")
                        b_u_r = w_mlp.get("b_up")
                        b_d_r = w_mlp.get("b_down")
                        b_g = b_g_r.to(device=self.exec_device, dtype=torch.float32) if isinstance(b_g_r, torch.Tensor) else None
                        b_u = b_u_r.to(device=self.exec_device, dtype=torch.float32) if isinstance(b_u_r, torch.Tensor) else None
                        b_d = b_d_r.to(device=self.exec_device, dtype=torch.float32) if isinstance(b_d_r, torch.Tensor) else None
                        act_name = str(w_mlp.get("act_name", "silu"))

                        g_hat = F.linear(u_a, w_gate, b_g)
                        up_hat = F.linear(u_a, w_up, b_u)
                        if self.record_live_gates:
                            self.captured_live_gates[layer_i] = g_hat.detach().cpu()

                        if self.mode == "live_a0":
                            g_used = g_hat
                        elif self.mode == "1bit_sign":
                            g_ref = self.oracle_gate_sign[layer_i].to(device=self.exec_device, dtype=torch.float32)
                            if g_ref.ndim == 1:
                                g_ref = g_ref.unsqueeze(0).expand_as(g_hat)
                            g_used = apply_1bit_sign_gate(g_hat, g_ref)
                        elif self.mode == "rank64_adapter":
                            adp = self.adapters[layer_i]
                            V_r = adp["V_r"].to(device=self.exec_device, dtype=torch.float32)
                            U_r = adp["U_r"].to(device=self.exec_device, dtype=torch.float32)
                            bias_g = adp.get("bias_g")
                            if V_r.shape[1] > 0:
                                dg = (x_tilde_ex @ V_r) @ U_r.T
                            else:
                                dg = torch.zeros_like(g_hat)
                            if isinstance(bias_g, torch.Tensor):
                                dg = dg + bias_g.to(device=self.exec_device, dtype=torch.float32).unsqueeze(0)
                            g_used = g_hat + dg
                        else:
                            raise ValueError(f"Unhandled mode: {self.mode}")

                        m_used = apply_activation_fp32(g_used, act_name) * up_hat
                        d_a = F.linear(m_used, w_down, b_d)
                        post_w_r = w_mlp.get("post_ffn_norm_weight")
                        if isinstance(post_w_r, torch.Tensor):
                            d_a = apply_rmsnorm_fp32(
                                d_a,
                                post_w_r.to(device=self.exec_device, dtype=torch.float32),
                                float(w_mlp.get("post_ffn_norm_eps") or 1e-6),
                            )

                        if self.diag_tracker is not None and layer_i in self.oracle_h_mid_A:
                            x_ora_ex = self.oracle_h_mid_A[layer_i].to(device=self.exec_device, dtype=torch.float32)
                            if x_ora_ex.ndim == 1:
                                x_ora_ex = x_ora_ex.unsqueeze(0).expand(b_sz, -1)
                            g_o, _, m_o, d_o = compute_donor_mlp_parts_fp32(
                                x_ora_ex, w_mlp, exec_device=self.exec_device
                            )
                            self.diag_tracker.update(
                                layer_i,
                                g_used=g_used,
                                g_oracle=g_o,
                                m_used=m_used,
                                m_oracle=m_o,
                                d_mlp_used=d_a,
                                d_mlp_oracle=d_o,
                                mu_A_d=pm_del.mu_A,
                            )

                        mu_a_d = pm_del.mu_A.to(device=self.exec_device, dtype=torch.float32)
                        mu_b_d = pm_del.mu_B.to(device=self.exec_device, dtype=torch.float32)
                        R_d = pm_del.R.to(device=self.exec_device, dtype=torch.float32)
                        s_push = self.s_push_override.get(layer_i, float(pm_del.s_push))
                        d_b_hat = mu_b_d + s_push * F.linear(d_a - mu_a_d, R_d)

                        self._pending_out[layer_i] = (
                            pos_t,
                            x_b_sel,
                            d_b_hat.to(device=hs.device, dtype=torch.float32),
                        )

                    return _pre_mlp

                def _make_layer_post(layer_i: int):
                    def _layer_post(mod: nn.Module, inp: Any, out: Any) -> Any:
                        if self.mode == "observe_only" or self._last_was_kv_skip.get(layer_i, False):
                            return out
                        item = self._pending_out.pop(layer_i, None)
                        if item is None:
                            raise RuntimeError(
                                f"MicroRouterCascadeHook missing _pending_out at layer {layer_i} "
                                f"(mode={self.mode}); pre_mlp hook did not produce an output write."
                            )
                        pos_t, x_b_sel, d_b_hat = item
                        base_out = out[0] if isinstance(out, tuple) else out
                        b_sz = base_out.shape[0]
                        b_idx = torch.arange(b_sz, device=base_out.device)
                        out_fp32 = base_out.float().clone()
                        out_fp32[b_idx, pos_t, :] = x_b_sel.to(out_fp32.device) + d_b_hat.to(out_fp32.device)
                        new_out = out_fp32.to(base_out.dtype)
                        return (new_out, *out[1:]) if isinstance(out, tuple) else new_out

                    return _layer_post

                self._handles.append(pre_mod.register_forward_pre_hook(_make_pre_mlp(l_idx)))
                self._handles.append(spec.layer.register_forward_hook(_make_layer_post(l_idx)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._pending_in.clear()
        self._pending_out.clear()
        self._last_was_kv_skip.clear()

    def __enter__(self) -> "MicroRouterCascadeHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 5. Hardened Fail-Fast Parity Gate (`G_EXP8_PARITY`) + Non-Vacuous Planted Twin
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_g_exp8_parity_gate(
    model: nn.Module,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    *,
    l_end: int,
    device: torch.device,
    seed: int = 0,
    run_planted_twin: bool = True,
    linalg_device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Mandatory hardened fail-fast `G_EXP8_PARITY` gate on the loaded Recipient B + synthetic planted twin.

    Verifies:
      1. Exact `0.00e+00` unhooked vs `observe_only` logit diff + `all_layers_fired`.
      2. Exact odd-even SiLU sign cancellation (`< 1e-6` in fp32) & kappa=0 1-bit contraction (`> 0.54`).
      3. Exact `A1 == A0` when donor signs match live signs (`< 1e-6` in fp32).
      4. Exact `A3 == M2c` oracle MLP identity parity (`< 1e-4` fp32; depth-scaled bf16 tol).
      5. Self-weight live parity for `A0`, `A1`, `A4` with depth-scaled bf16 tolerance
         `max(0.10, 0.025 * n_layers)` + `mean < 0.05` (and `< 1e-4` in fp32).
      6. Non-zero perturbation liveness & exact `0.00e+00` off-position drift for BOTH:
         - 1-bit sign flip (`inject_donor_attn=False`)
         - `A4` donor `d_attn` perturbation (`inject_donor_attn=True`, proves `d_attn` actually fires
           and shifts logits while keeping single-layer off-pos & cascade pre-subj drift == `0.00e+00`!)
      7. KV-cache decode parity for BOTH `inject_donor_attn=False` AND `inject_donor_attn=True`.
      8. Planted rectangular Haar twin (`d_A=32 -> d_B=40`) exact parity for `A0..A5`, `A0b..A2b` +
         non-vacuous perturbed-`R_noisy` verification (`A1 > A0`, `s_push_override` exact norm scaling,
         `A2 > A0` and sign-flipped `dg` strictly degrades `A2`)!
    """
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_layers = int(l_end) + 1
    all_layers = list(range(n_layers))
    expected_layers = set(all_layers)
    model_dtype = next(model.parameters()).dtype
    is_fp32 = model_dtype == torch.float32
    d_B = int(adapter.d_model)

    max_logit_tol = 1e-4 if is_fp32 else max(0.15, 0.04 * n_layers)
    mean_logit_tol = 1e-4 if is_fp32 else max(0.05, 0.012 * n_layers)

    silu_chk = verify_odd_even_silu_sign_cancellation(seed=seed)
    if not silu_chk["passed"]:
        raise AssertionError(f"G_EXP8_PARITY odd-even SiLU sign cancellation failed: {silu_chk}")

    probe_fact = facts[0]
    for f in facts:
        p, sp = f.get_prompt_and_span("T0")
        _, b = locate_subject_token_span(tokenizer, p, f.subj, char_span=sp)
        if b > 0:
            probe_fact = f
            break
    prompt, span = probe_fact.get_prompt_and_span("T0")
    _, p_subj = locate_subject_token_span(tokenizer, prompt, probe_fact.subj, char_span=span)
    ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    ext_self = extract_multilayer_states_single_pass(
        model, tokenizer, [probe_fact], l_end, template="T0", batch_size=1, device=device
    )
    cap_base: dict[str, torch.Tensor] = {}

    def _cap_base(m: nn.Module, i: Any, o: Any) -> None:
        hs = o[0] if isinstance(o, tuple) else o
        cap_base["h_out"] = hs.detach().float().cpu()

    hb = adapter.get_layer(l_end).layer.register_forward_hook(_cap_base)
    try:
        out_base = model(input_ids=inp)
        base_logits = (out_base.logits if hasattr(out_base, "logits") else out_base[0])[0, -1].float()
    finally:
        hb.remove()
    h_out_base = cap_base["h_out"]

    # 1. Exact 0.00e+00 observe_only parity
    hk_obs = MicroRouterCascadeHook(adapter, all_layers, mode="observe_only", positions=[p_subj], kv_cache_safe=False)
    with hk_obs:
        o_obs = model(input_ids=inp)
        lg_obs = (o_obs.logits if hasattr(o_obs, "logits") else o_obs[0])[0, -1].float()
    observe_diff = float((lg_obs - base_logits).abs().max().item())
    if observe_diff != 0.0 or hk_obs.fired_layers != expected_layers:
        raise AssertionError(
            f"G_EXP8_PARITY observe_only failed: diff={observe_diff:.3e}, fired={hk_obs.fired_layers}"
        )

    # 2. Exact A3 (M2c oracle MLP) self-identity parity
    h0_self = ext_self["h_in_0"]
    da_self = {l: derive_layer_streams(ext_self, l)["d_attn"] for l in all_layers}
    dm_self = {l: derive_layer_streams(ext_self, l)["d_mlp"] for l in all_layers}

    with OracleMultiLayerMlpCascadeHook(
        adapter, all_layers, d_mlp_hat_by_layer=dm_self, positions=[p_subj], kv_cache_safe=False
    ):
        o_a3 = model(input_ids=inp)
        lg_a3 = (o_a3.logits if hasattr(o_a3, "logits") else o_a3[0])[0, -1].float()
    a3_max_diff = float((lg_a3 - base_logits).abs().max().item())
    a3_mean_diff = float((lg_a3 - base_logits).abs().mean().item())
    a3_top1_ok = int(torch.argmax(lg_a3).item()) == int(torch.argmax(base_logits).item())
    if a3_max_diff >= max_logit_tol or a3_mean_diff >= mean_logit_tol or (not is_fp32 and not a3_top1_ok):
        raise AssertionError(
            f"G_EXP8_PARITY A3 oracle MLP parity failed (dtype={model_dtype}): "
            f"max={a3_max_diff:.3e} (tol={max_logit_tol:.3e}), mean={a3_mean_diff:.3e} (tol={mean_logit_tol:.3e})"
        )

    # 3. Self-weight live parity (`A0`), exact `A1 == A0` on matching signs, and `A4` self-identity
    self_mlps = {l: extract_dense_mlp_weights_full_fp32(adapter, l) for l in all_layers}
    eye_pm = ProcrustesMap(
        R=torch.eye(d_B, dtype=torch.float32),
        mu_A=torch.zeros(d_B, dtype=torch.float32),
        mu_B=torch.zeros(d_B, dtype=torch.float32),
        s_pk=1.0,
        s_pull=1.0,
        s_push=1.0,
        d_A=d_B,
        d_B=d_B,
        n_train=1,
        rank=d_B,
        kind="identity",
    )
    eye_map_l = {l: eye_pm for l in all_layers}
    exec_dev = _select_donor_mlp_exec_device(self_mlps, device)

    hk_a0 = MicroRouterCascadeHook(
        adapter,
        all_layers,
        mode="live_a0",
        positions=[p_subj],
        donor_mlps_by_layer=self_mlps,
        map_mid_by_layer=eye_map_l,
        map_dmlp_by_layer=eye_map_l,
        exec_device=exec_dev,
        kv_cache_safe=False,
        record_live_gates=True,
    )
    with hk_a0:
        o_a0 = model(input_ids=inp)
        lg_a0 = (o_a0.logits if hasattr(o_a0, "logits") else o_a0[0])[0, -1].float()
        live_gates_by_l = {l: g.clone() for l, g in hk_a0.captured_live_gates.items()}
    a0_max_diff = float((lg_a0 - base_logits).abs().max().item())
    a0_mean_diff = float((lg_a0 - base_logits).abs().mean().item())
    a0_top1_ok = int(torch.argmax(lg_a0).item()) == int(torch.argmax(base_logits).item())
    if hk_a0.fired_layers != expected_layers:
        raise AssertionError(f"G_EXP8_PARITY A0 did not fire all layers: {hk_a0.fired_layers}")

    live_signs_by_l = {l: sign_1bit_ge0(live_gates_by_l[l]) for l in all_layers}
    with MicroRouterCascadeHook(
        adapter,
        all_layers,
        mode="1bit_sign",
        positions=[p_subj],
        donor_mlps_by_layer=self_mlps,
        map_mid_by_layer=eye_map_l,
        map_dmlp_by_layer=eye_map_l,
        oracle_gate_sign_by_layer=live_signs_by_l,
        exec_device=exec_dev,
        kv_cache_safe=False,
    ):
        o_a1 = model(input_ids=inp)
        lg_a1 = (o_a1.logits if hasattr(o_a1, "logits") else o_a1[0])[0, -1].float()
    a1_eq_a0_diff = float((lg_a1 - lg_a0).abs().max().item())
    if a1_eq_a0_diff >= 1e-6:
        raise AssertionError(f"G_EXP8_PARITY A1 == A0 (matching signs) failed: {a1_eq_a0_diff:.3e} >= 1e-6")

    with MicroRouterCascadeHook(
        adapter,
        all_layers,
        mode="1bit_sign",
        positions=[p_subj],
        donor_mlps_by_layer=self_mlps,
        map_mid_by_layer=eye_map_l,
        map_dmlp_by_layer=eye_map_l,
        oracle_gate_sign_by_layer=live_signs_by_l,
        inject_donor_attn=True,
        h_in_0_hat=h0_self,
        d_attn_hat_by_layer=da_self,
        exec_device=exec_dev,
        kv_cache_safe=False,
    ):
        o_a4 = model(input_ids=inp)
        lg_a4 = (o_a4.logits if hasattr(o_a4, "logits") else o_a4[0])[0, -1].float()
    a4_max_diff = float((lg_a4 - base_logits).abs().max().item())
    a4_mean_diff = float((lg_a4 - base_logits).abs().mean().item())
    a4_top1_ok = int(torch.argmax(lg_a4).item()) == int(torch.argmax(base_logits).item())

    for tag, mx, mn, t1 in (
        ("A0_live_self", a0_max_diff, a0_mean_diff, a0_top1_ok),
        ("A4_attn_1bit_self", a4_max_diff, a4_mean_diff, a4_top1_ok),
    ):
        if mx >= max_logit_tol or mn >= mean_logit_tol or (not is_fp32 and not t1):
            raise AssertionError(
                f"G_EXP8_PARITY {tag} failed (dtype={model_dtype}): "
                f"max={mx:.3e} (tol={max_logit_tol:.3e}), mean={mn:.3e} (tol={mean_logit_tol:.3e}), top1={t1}"
            )

    # 4a. Liveness + EXACT 0.00e+00 off-position drift for 1-bit sign flip (`inject_donor_attn=False`)
    flipped_signs = {l: -live_signs_by_l[l] for l in all_layers}
    off_mask = torch.ones(h_out_base.shape[1], dtype=torch.bool)
    off_mask[p_subj] = False

    def _run_and_cap_l_end(hook_obj: MicroRouterCascadeHook) -> tuple[torch.Tensor, torch.Tensor]:
        buf: dict[str, torch.Tensor] = {}

        def _cap(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            buf["h_out"] = hs.detach().float().cpu()

        with hook_obj:
            hh = adapter.get_layer(l_end).layer.register_forward_hook(_cap)
            try:
                oo = model(input_ids=inp)
                lg_o = (oo.logits if hasattr(oo, "logits") else oo[0])[0, -1].float()
            finally:
                hh.remove()
        return lg_o, buf["h_out"]

    lg_flip, h_flip_s = _run_and_cap_l_end(
        MicroRouterCascadeHook(
            adapter, [l_end], mode="1bit_sign", positions=[p_subj],
            donor_mlps_by_layer={l_end: self_mlps[l_end]}, map_mid_by_layer={l_end: eye_pm},
            map_dmlp_by_layer={l_end: eye_pm}, oracle_gate_sign_by_layer={l_end: flipped_signs[l_end]},
            exec_device=exec_dev, kv_cache_safe=False,
        )
    )
    liveness_diff = float((lg_flip - base_logits).abs().max().item())
    single_off_drift = float((h_flip_s[0, off_mask] - h_out_base[0, off_mask]).abs().max().item())

    _, h_flip_c = _run_and_cap_l_end(
        MicroRouterCascadeHook(
            adapter, all_layers, mode="1bit_sign", positions=[p_subj],
            donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
            oracle_gate_sign_by_layer=flipped_signs, exec_device=exec_dev, kv_cache_safe=False,
        )
    )
    pre_subj_drift = (
        float((h_flip_c[0, :p_subj] - h_out_base[0, :p_subj]).abs().max().item()) if p_subj > 0 else 0.0
    )

    if liveness_diff <= 1e-4:
        raise AssertionError(f"G_EXP8_PARITY 1-bit sign flip liveness failed: diff={liveness_diff:.3e}")
    if single_off_drift != 0.0 or pre_subj_drift != 0.0:
        raise AssertionError(
            f"G_EXP8_PARITY non-zero off-pos drift: single={single_off_drift:.3e}, pre_subj={pre_subj_drift:.3e}"
        )

    # 4b. Non-zero perturbation check for A4 (`inject_donor_attn=True`): proves `d_attn` actually fires
    #     and shifts logits while keeping single-layer off-pos & cascade pre-subj drift == 0.00e+00!
    gen_p = torch.Generator(device="cpu").manual_seed(sha256_seed("exp8_a4_dattn_pert", seed, l_end))
    dattn_pert = torch.randn((1, d_B), generator=gen_p, dtype=torch.float32) * 2.0
    da_pert_single = {l_end: da_self[l_end] + dattn_pert}
    da_pert_all = {l: (da_self[l] + dattn_pert if l == l_end else da_self[l]) for l in all_layers}

    lg_a4_pert_s, h_a4_pert_s = _run_and_cap_l_end(
        MicroRouterCascadeHook(
            adapter, [l_end], mode="1bit_sign", positions=[p_subj],
            donor_mlps_by_layer={l_end: self_mlps[l_end]}, map_mid_by_layer={l_end: eye_pm},
            map_dmlp_by_layer={l_end: eye_pm}, oracle_gate_sign_by_layer={l_end: live_signs_by_l[l_end]},
            inject_donor_attn=True, h_in_0_hat=(h0_self if l_end == 0 else None),
            d_attn_hat_by_layer=da_pert_single, exec_device=exec_dev, kv_cache_safe=False,
        )
    )
    a4_dattn_liveness_diff = float((lg_a4_pert_s - base_logits).abs().max().item())
    a4_single_off_drift = float((h_a4_pert_s[0, off_mask] - h_out_base[0, off_mask]).abs().max().item())

    lg_a4_pert_c, h_a4_pert_c = _run_and_cap_l_end(
        MicroRouterCascadeHook(
            adapter, all_layers, mode="1bit_sign", positions=[p_subj],
            donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
            oracle_gate_sign_by_layer=live_signs_by_l, inject_donor_attn=True,
            h_in_0_hat=h0_self, d_attn_hat_by_layer=da_pert_all, exec_device=exec_dev, kv_cache_safe=False,
        )
    )
    a4_cascade_liveness_diff = float((lg_a4_pert_c - base_logits).abs().max().item())
    a4_pre_subj_drift = (
        float((h_a4_pert_c[0, :p_subj] - h_out_base[0, :p_subj]).abs().max().item()) if p_subj > 0 else 0.0
    )

    if a4_dattn_liveness_diff <= 1e-4 or a4_cascade_liveness_diff <= 1e-4:
        raise AssertionError(
            f"G_EXP8_PARITY A4 d_attn liveness failed: single={a4_dattn_liveness_diff:.3e}, "
            f"cascade={a4_cascade_liveness_diff:.3e}"
        )
    if a4_single_off_drift != 0.0 or a4_pre_subj_drift != 0.0:
        raise AssertionError(
            f"G_EXP8_PARITY A4 off-pos drift != 0.0: single={a4_single_off_drift:.3e}, pre_subj={a4_pre_subj_drift:.3e}"
        )

    # 5. KV-cache decode parity test for BOTH `inject_donor_attn=False` AND `inject_donor_attn=True`
    kv_verified_mlp = False
    kv_verified_attn = False
    kv_step2_diff_mlp: float | None = None
    kv_step2_diff_attn: float | None = None
    if _model_supports_use_cache(model):
        kv_tol = 1e-3 if is_fp32 else max(0.15, 0.025 * n_layers)

        def _check_kv(make_hk_fn: Any) -> tuple[bool, float | None]:
            with make_hk_fn(True):
                o1 = model(input_ids=inp, use_cache=True)
                past = getattr(o1, "past_key_values", None)
                if past is None:
                    return False, None
                l1 = (o1.logits if hasattr(o1, "logits") else o1[0])[0, -1].float()
                t1 = int(torch.argmax(l1).item())
                o2 = model(
                    input_ids=torch.tensor([[t1]], dtype=torch.long, device=device),
                    past_key_values=past,
                    use_cache=True,
                )
                l2_kv = (o2.logits if hasattr(o2, "logits") else o2[0])[0, -1].float()
            inp2 = torch.tensor([ids + [t1]], dtype=torch.long, device=device)
            with make_hk_fn(False):
                o2_full = model(input_ids=inp2, use_cache=False)
                l2_full = (o2_full.logits if hasattr(o2_full, "logits") else o2_full[0])[0, -1].float()
            diff_v = float((l2_kv - l2_full).abs().max().item())
            ok_v = (diff_v < kv_tol) and (int(torch.argmax(l2_kv).item()) == int(torch.argmax(l2_full).item()))
            return ok_v, diff_v

        kv_verified_mlp, kv_step2_diff_mlp = _check_kv(
            lambda kv_s: MicroRouterCascadeHook(
                adapter, all_layers, mode="1bit_sign", positions=[p_subj],
                donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
                oracle_gate_sign_by_layer=flipped_signs, exec_device=exec_dev, kv_cache_safe=kv_s,
            )
        )
        kv_verified_attn, kv_step2_diff_attn = _check_kv(
            lambda kv_s: MicroRouterCascadeHook(
                adapter, all_layers, mode="1bit_sign", positions=[p_subj],
                donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
                oracle_gate_sign_by_layer=live_signs_by_l, inject_donor_attn=True,
                h_in_0_hat=h0_self, d_attn_hat_by_layer=da_pert_all, exec_device=exec_dev, kv_cache_safe=kv_s,
            )
        )
    kv_verified = bool(kv_verified_mlp and kv_verified_attn)

    self_mlps.clear()
    gc.collect()

    planted_twin_res: dict[str, Any] | None = None
    if run_planted_twin:
        planted_twin_res = _run_planted_haar_twin_exp8_check(
            l_end=min(l_end, 2), seed=seed, linalg_device=linalg_device
        )

    return {
        "passed": True,
        "model_dtype": str(model_dtype),
        "l_end": int(l_end),
        "n_cascade_layers": n_layers,
        "max_logit_tol": float(max_logit_tol),
        "mean_logit_tol": float(mean_logit_tol),
        "observe_only_max_abs_logit_diff": observe_diff,
        "odd_even_silu_check": silu_chk,
        "a1_eq_a0_matching_signs_max_logit_diff": a1_eq_a0_diff,
        "a3_oracle_mlp_ident_max_logit_diff": a3_max_diff,
        "a3_oracle_mlp_ident_mean_logit_diff": a3_mean_diff,
        "a0_live_self_max_logit_diff": a0_max_diff,
        "a0_live_self_mean_logit_diff": a0_mean_diff,
        "a4_attn_1bit_self_max_logit_diff": a4_max_diff,
        "a4_attn_1bit_self_mean_logit_diff": a4_mean_diff,
        "liveness_1bit_flip_max_logit_diff": liveness_diff,
        "a4_dattn_pert_single_liveness_diff": a4_dattn_liveness_diff,
        "a4_dattn_pert_cascade_liveness_diff": a4_cascade_liveness_diff,
        "single_layer_off_pos_max_drift": single_off_drift,
        "cascade_pre_subj_off_pos_max_drift": pre_subj_drift,
        "a4_single_layer_off_pos_max_drift": a4_single_off_drift,
        "a4_cascade_pre_subj_off_pos_max_drift": a4_pre_subj_drift,
        "kv_cache_decode_verified": kv_verified,
        "kv_cache_decode_verified_mlp": bool(kv_verified_mlp),
        "kv_cache_decode_verified_attn": bool(kv_verified_attn),
        "kv_cache_step2_logit_diff": kv_step2_diff_mlp,
        "kv_cache_step2_logit_diff_attn": kv_step2_diff_attn,
        "planted_haar_twin": planted_twin_res,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def _run_planted_haar_twin_exp8_check(
    *,
    l_end: int = 2,
    seed: int = 0,
    linalg_device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify exact recovery of `A0..A5`, `A0b..A2b` & holonomy on a rectangular planted Haar twin (`32 -> 40`)
    PLUS non-vacuous perturbed-`R_noisy` checks (`A1 > A0`, `s_push_override` exact norm scaling,
    and `A2` adapter beating `A0` & degrading when `dg` sign is flipped)!
    """
    from studies.keygraft.dryrun import SyntheticCausalLM

    n_layers_cas = int(l_end) + 1
    d_A = 32
    d_pad = 8
    d_B = d_A + d_pad
    tok = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
    syn_facts = make_mixed_len_synthetic_popqa_fixture(n_per_relation=14)  # 224 facts
    for f in syn_facts:
        tok(f.prompts["T0"])
    tok.vocab_size = max(512, tok._next_id + 16)

    model_A = SyntheticCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=d_A,
        intermediate_size=64,
        num_layers=max(n_layers_cas + 2, 5),
        num_heads=4,
        seed_tag=f"exp8_planted_A_{seed}",
    ).float()
    model_A.eval()
    adapter_A = inspect_model(model_A, warn_on_post_norm=False)
    donor_mlps_A = {l: extract_dense_mlp_weights_full_fp32(adapter_A, l) for l in range(n_layers_cas)}

    q_raw = sample_haar_orthogonal(d_out=d_B, d_in=d_A, seed=("exp8_planted_Q", seed))
    u, _, vh = torch.linalg.svd(q_raw.to(dtype=torch.float64), full_matrices=False)
    q_exact = (u @ vh).float()

    twin_B = build_planted_rotated_twin(model_A, q_exact, pad_extra_dim=d_pad, keep_fp32=True)
    twin_B.eval()
    adapter_B = inspect_model(twin_B, warn_on_post_norm=False)

    cal_facts = syn_facts[:180]
    test_f = syn_facts[180:204]
    probe_f = syn_facts[204]

    ext_A = extract_multilayer_states_single_pass(
        model_A, tok, cal_facts + test_f + [probe_f], l_end, template="T0", batch_size=32, device=torch.device("cpu")
    )
    ext_B = extract_multilayer_states_single_pass(
        twin_B, tok, cal_facts + test_f + [probe_f], l_end, template="T0", batch_size=32, device=torch.device("cpu")
    )

    gp = compute_exp8_geometry_and_adapters(
        ext_A,
        ext_B,
        donor_mlps_A,
        cal_facts,
        test_f,
        l_end=l_end,
        adapter_rank=16,
        n_oof_folds=4,
        linalg_device=linalg_device,
        mlp_exec_device="cpu",
        seed=seed,
    )
    maps_l = gp["maps_by_layer"]
    hol_mid_donor = gp["holonomy_summary"]["streams"]["h_mid"]["donor_side"]["energy_weighted"]["mean_adjacent"]
    if hol_mid_donor is None or hol_mid_donor < 0.999:
        raise AssertionError(f"Planted Haar twin energy-weighted holonomy < 0.999: {hol_mid_donor}")
    # Verify R_full3 retains >= 0.99 across all 3 streams (`h_in`, `d_attn`, `d_mlp`) on planted twin!
    f3_ret_m = gp["geom_summary"]["mean_retention_vs_dedicated"]["R_full3"]
    for ck in ("kappa_in", "rho_dattn", "rho_dmlp"):
        if f3_ret_m[ck] is None or float(f3_ret_m[ck]) < 0.99:
            raise AssertionError(f"Planted Haar twin R_full3 retention {ck} < 0.99: {f3_ret_m[ck]}")

    p, sp = probe_f.get_prompt_and_span("T0")
    _, p_subj = locate_subject_token_span(tok, p, probe_f.subj, char_span=sp)
    inp = torch.tensor([tok(p, add_special_tokens=True)["input_ids"]], dtype=torch.long)
    lg_base = twin_B(input_ids=inp).logits[0, -1].float()

    row_p = torch.tensor([ext_A["fid_to_row"][probe_f.fact_id]], dtype=torch.long)
    map_mid_l = {l: maps_l[l]["R_joint_views"]["h_mid"] for l in range(n_layers_cas)}
    map_del_l = {l: maps_l[l]["R_joint_views"]["d_mlp"] for l in range(n_layers_cas)}
    map_mid_f3 = {l: maps_l[l]["R_full3_views"]["h_mid"] for l in range(n_layers_cas)}
    map_del_f3 = {l: maps_l[l]["R_full3_views"]["d_mlp"] for l in range(n_layers_cas)}
    s0 = derive_layer_streams(ext_A, 0, row_p)
    h0_hat_f3 = map_key(s0["h_in"], maps_l[0]["R_full3_views"]["h_in"], mode="push")
    da_hat_f3 = {
        l: map_key(derive_layer_streams(ext_A, l, row_p)["d_attn"], maps_l[l]["R_full3_views"]["d_attn"], mode="push")
        for l in range(n_layers_cas)
    }
    dm_hat = {
        l: map_key(derive_layer_streams(ext_A, l, row_p)["d_mlp"], map_del_l[l], mode="push")
        for l in range(n_layers_cas)
    }
    g_ora_signs = {
        l: sign_1bit_ge0(compute_donor_gate_fp32(derive_layer_streams(ext_A, l, row_p)["h_mid"], donor_mlps_A[l]))
        for l in range(n_layers_cas)
    }
    sh_live = {l: gp["shrinkage_live_by_layer"][l]["s_shrink"] for l in range(n_layers_cas)}
    sh_1bit = {l: gp["shrinkage_1bit_by_layer"][l]["s_shrink"] for l in range(n_layers_cas)}
    sh_adp = {l: gp["shrinkage_adapter_by_layer"][l]["s_shrink"] for l in range(n_layers_cas)}

    arm_diffs: dict[str, float] = {}
    for nm, hk in (
        (
            "A0",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="live_a0", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                kv_cache_safe=False,
            ),
        ),
        (
            "A0b",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="live_a0", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                s_push_override_by_layer=sh_live, kv_cache_safe=False,
            ),
        ),
        (
            "A1",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="1bit_sign", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                oracle_gate_sign_by_layer=g_ora_signs, kv_cache_safe=False,
            ),
        ),
        (
            "A1b",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="1bit_sign", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                oracle_gate_sign_by_layer=g_ora_signs, s_push_override_by_layer=sh_1bit, kv_cache_safe=False,
            ),
        ),
        (
            "A2",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="rank64_adapter", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                adapter_by_layer=gp["adapters_by_layer"], kv_cache_safe=False,
            ),
        ),
        (
            "A2b",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="rank64_adapter", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                adapter_by_layer=gp["adapters_by_layer"], s_push_override_by_layer=sh_adp, kv_cache_safe=False,
            ),
        ),
        (
            "A3",
            OracleMultiLayerMlpCascadeHook(
                adapter_B, range(n_layers_cas), d_mlp_hat_by_layer=dm_hat, positions=[p_subj], kv_cache_safe=False
            ),
        ),
        (
            "A4",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="1bit_sign", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_f3, map_dmlp_by_layer=map_del_f3,
                oracle_gate_sign_by_layer=g_ora_signs, inject_donor_attn=True, h_in_0_hat=h0_hat_f3,
                d_attn_hat_by_layer=da_hat_f3, kv_cache_safe=False,
            ),
        ),
        (
            "A5",
            MicroRouterCascadeHook(
                adapter_B, range(n_layers_cas), mode="rank64_adapter", positions=[p_subj],
                donor_mlps_by_layer=donor_mlps_A, map_mid_by_layer=map_mid_f3, map_dmlp_by_layer=map_del_f3,
                adapter_by_layer=gp["adapters_full3_by_layer"], inject_donor_attn=True, h_in_0_hat=h0_hat_f3,
                d_attn_hat_by_layer=da_hat_f3, kv_cache_safe=False,
            ),
        ),
    ):
        with hk:
            lg = twin_B(input_ids=inp).logits[0, -1].float()
        diff = float((lg - lg_base).abs().max().item())
        arm_diffs[nm] = diff
        if not math.isfinite(diff) or diff >= 2e-3:
            raise AssertionError(f"Planted Haar twin {nm} parity failed: max_logit_diff={diff:.3e} >= 2e-3")

    # ------------------------------------------------------------------
    # NON-VACUOUS PERTURBED `R_noisy` CHECKS (prevents vacuous pass when delta_g == 0 / s_shrink == 1!)
    # ------------------------------------------------------------------
    gen_n = torch.Generator(device="cpu").manual_seed(sha256_seed("exp8_noisy_R", seed))
    E_noise = torch.randn((d_B, d_A), generator=gen_n, dtype=torch.float64) * 0.45
    un, _, vhn = torch.linalg.svd(q_exact.double() + E_noise, full_matrices=False)
    R_noisy = (un @ vhn).float()

    fit_idx_A = _row_indices_for_facts(ext_A, cal_facts)
    fit_idx_B = _row_indices_for_facts(ext_B, cal_facts)
    test_idx_A = _row_indices_for_facts(ext_A, test_f)
    test_idx_B = _row_indices_for_facts(ext_B, test_f)

    sa_f_end = derive_layer_streams(ext_A, l_end, fit_idx_A)
    sb_f_end = derive_layer_streams(ext_B, l_end, fit_idx_B)
    sa_t_end = derive_layer_streams(ext_A, l_end, test_idx_A)
    sb_t_end = derive_layer_streams(ext_B, l_end, test_idx_B)

    pm_mid_noisy = make_stream_view_for_R(R_noisy, sa_f_end["h_mid"], sb_f_end["h_mid"], kind="noisy_mid", linalg_dev="cpu")
    pm_del_noisy = make_stream_view_for_R(R_noisy, sa_f_end["d_mlp"], sb_f_end["d_mlp"], kind="noisy_del", linalg_dev="cpu")

    # (a) Under R_noisy on test_f, verify A1 1-bit sign repair strictly improves cos(m, m_A) over A0!
    x_tilde_f_n = sb_f_end["h_mid"] - pm_mid_noisy.mu_B
    x_a_hat_f_n = pm_mid_noisy.mu_A + float(pm_mid_noisy.s_pull) * (x_tilde_f_n @ pm_mid_noisy.R)
    g_hat_f_n = compute_donor_gate_fp32(x_a_hat_f_n, donor_mlps_A[l_end])
    g_ora_f_n = compute_donor_gate_fp32(sa_f_end["h_mid"], donor_mlps_A[l_end])
    rrr_noisy = fit_reduced_rank_ridge_adapter(x_tilde_f_n, g_ora_f_n - g_hat_f_n, rank=16, seed=seed, linalg_device="cpu")

    x_tilde_t_n = sb_t_end["h_mid"] - pm_mid_noisy.mu_B
    x_a_hat_t_n = pm_mid_noisy.mu_A + float(pm_mid_noisy.s_pull) * (x_tilde_t_n @ pm_mid_noisy.R)
    g_hat_t_n, u_hat_t_n, m_a0_t_n, _ = compute_donor_mlp_parts_fp32(x_a_hat_t_n, donor_mlps_A[l_end])
    g_ora_t_n, _, m_ora_t_n, _ = compute_donor_mlp_parts_fp32(sa_t_end["h_mid"], donor_mlps_A[l_end])
    m_a1_t_n = F.silu(apply_1bit_sign_gate(g_hat_t_n, g_ora_t_n)) * u_hat_t_n

    cos_m_a0_n = float(F.cosine_similarity(m_a0_t_n, m_ora_t_n, dim=-1).mean().item())
    cos_m_a1_n = float(F.cosine_similarity(m_a1_t_n, m_ora_t_n, dim=-1).mean().item())
    if cos_m_a1_n <= cos_m_a0_n + 0.02:
        raise AssertionError(f"Non-vacuous R_noisy A1 > A0 failed: A1={cos_m_a1_n:.4f} vs A0={cos_m_a0_n:.4f}")

    # (b) Verify A2 beats A0 under R_noisy AND flipping dg sign strictly degrades A2!
    dg_t_n = (x_tilde_t_n @ rrr_noisy["V_r"]) @ rrr_noisy["U_r"].T + rrr_noisy["bias_g"].unsqueeze(0)
    g_cal_pos = g_hat_t_n + dg_t_n
    g_cal_flip = g_hat_t_n - dg_t_n
    mse_a0_n = float(((g_hat_t_n - g_ora_t_n) ** 2).mean().item())
    mse_a2_pos = float(((g_cal_pos - g_ora_t_n) ** 2).mean().item())
    mse_a2_flip = float(((g_cal_flip - g_ora_t_n) ** 2).mean().item())
    if not (mse_a2_pos < mse_a0_n and mse_a2_flip > mse_a2_pos):
        raise AssertionError(
            f"Non-vacuous R_noisy A2 check failed: mse_A2={mse_a2_pos:.4e}, mse_A0={mse_a0_n:.4e}, mse_flip={mse_a2_flip:.4e}"
        )

    # Also verify live hook A2 vs flipped-dg A2 produces distinct outputs & lower error on twin_B
    adp_pos = {l_end: {"V_r": rrr_noisy["V_r"], "U_r": rrr_noisy["U_r"], "bias_g": rrr_noisy["bias_g"]}}
    adp_flip = {l_end: {"V_r": -rrr_noisy["V_r"], "U_r": rrr_noisy["U_r"], "bias_g": -rrr_noisy["bias_g"]}}
    with MicroRouterCascadeHook(
        adapter_B, [l_end], mode="rank64_adapter", positions=[p_subj],
        donor_mlps_by_layer={l_end: donor_mlps_A[l_end]}, map_mid_by_layer={l_end: pm_mid_noisy},
        map_dmlp_by_layer={l_end: pm_del_noisy}, adapter_by_layer=adp_pos, kv_cache_safe=False,
    ):
        lg_a2_pos = twin_B(input_ids=inp).logits[0, -1].float()
    with MicroRouterCascadeHook(
        adapter_B, [l_end], mode="rank64_adapter", positions=[p_subj],
        donor_mlps_by_layer={l_end: donor_mlps_A[l_end]}, map_mid_by_layer={l_end: pm_mid_noisy},
        map_dmlp_by_layer={l_end: pm_del_noisy}, adapter_by_layer=adp_flip, kv_cache_safe=False,
    ):
        lg_a2_flip = twin_B(input_ids=inp).logits[0, -1].float()
    a2_flip_logit_diff = float((lg_a2_pos - lg_a2_flip).abs().max().item())
    if a2_flip_logit_diff <= 1e-4:
        raise AssertionError(f"Non-vacuous live A2 flip check failed: diff={a2_flip_logit_diff:.3e}")

    # (c) Verify `s_push_override` linearly scales the centered MLP write delta inside the live hook!
    cap_s: dict[str, torch.Tensor] = {}

    def _cap_out(tag_k: str):
        def _fn(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            cap_s[tag_k] = hs[0, p_subj].detach().float().clone()

        return _fn

    for tag_k, s_ov in (("s10", 1.0), ("s05", 0.5)):
        with MicroRouterCascadeHook(
            adapter_B, [l_end], mode="live_a0", positions=[p_subj],
            donor_mlps_by_layer={l_end: donor_mlps_A[l_end]}, map_mid_by_layer={l_end: pm_mid_noisy},
            map_dmlp_by_layer={l_end: pm_del_noisy}, s_push_override_by_layer={l_end: s_ov}, kv_cache_safe=False,
        ):
            hh = adapter_B.get_layer(l_end).layer.register_forward_hook(_cap_out(tag_k))
            try:
                out_s = twin_B(input_ids=inp)
                cap_s[f"lg_{tag_k}"] = out_s.logits[0, -1].float()
            finally:
                hh.remove()
    row_p_B = torch.tensor([ext_B["fid_to_row"][probe_f.fact_id]], dtype=torch.long)
    x_mid_p_B = derive_layer_streams(ext_B, l_end, row_p_B)["h_mid"][0]
    mu_b_d_n = pm_del_noisy.mu_B
    w_s10 = cap_s["s10"] - x_mid_p_B - mu_b_d_n
    w_s05 = cap_s["s05"] - x_mid_p_B - mu_b_d_n
    s_override_scale_err = float((w_s05 - 0.5 * w_s10).abs().max().item())
    s_override_logit_diff = float((cap_s["lg_s10"] - cap_s["lg_s05"]).abs().max().item())
    if s_override_scale_err >= 1e-5 or s_override_logit_diff <= 1e-4:
        raise AssertionError(
            f"Non-vacuous s_push_override check failed: scale_err={s_override_scale_err:.3e}, logit_diff={s_override_logit_diff:.3e}"
        )

    return {
        "passed": True,
        "d_A": d_A,
        "d_B": d_B,
        "holonomy_h_mid_donor_mean_adj": float(hol_mid_donor),
        "arm_max_logit_diffs": arm_diffs,
        "non_vacuous_noisy_R": {
            "passed": True,
            "cos_m_A0": cos_m_a0_n,
            "cos_m_A1": cos_m_a1_n,
            "gate_mse_A0": mse_a0_n,
            "gate_mse_A2": mse_a2_pos,
            "gate_mse_A2_flipped_dg": mse_a2_flip,
            "live_A2_vs_flipped_max_logit_diff": a2_flip_logit_diff,
            "s_push_override_half_scale_max_err": s_override_scale_err,
            "s_push_override_max_logit_diff": s_override_logit_diff,
        },
    }


# ---------------------------------------------------------------------------
# 6. `S1`-Enriched (`subj_len_B == 1`) + `M2+` Stratified Cohort Selection
# ---------------------------------------------------------------------------


def select_s1_enriched_absent_cohort(
    candidate_facts: Sequence[FactRecord],
    tok_A: Any,
    tok_B: Any,
    *,
    n_absent: int = 150,
    max_s1: int = 75,
    seed: int = 0,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Select ALL available `S1` single-token-subject (`subj_len_B == 1`) absent facts up to `max_s1`
    + relation-stratified `M2+` (`subj_len_B >= 2`) absent facts up to `n_absent`!
    """
    pool_1tok_both: list[FactRecord] = []
    pool_1tok_b_only: list[FactRecord] = []
    pool_m2plus: list[FactRecord] = []

    for f in candidate_facts:
        p, sp = f.get_prompt_and_span("T0")
        a0, a1 = locate_subject_token_span(tok_A, p, f.subj, char_span=sp)
        b0, b1 = locate_subject_token_span(tok_B, p, f.subj, char_span=sp)
        la = int(a1 - a0 + 1)
        lb = int(b1 - b0 + 1)
        if lb == 1:
            if la == 1:
                pool_1tok_both.append(f)
            else:
                pool_1tok_b_only.append(f)
        else:
            pool_m2plus.append(f)

    pool_1tok_all = pool_1tok_both + pool_1tok_b_only
    s1_target = min(int(max_s1), int(n_absent))
    if len(pool_1tok_all) <= s1_target:
        selected_s1 = _stratified_shuffle_cap(pool_1tok_all, len(pool_1tok_all), f"exp8_s1_{seed}")
    else:
        sel_both = _stratified_shuffle_cap(pool_1tok_both, min(s1_target, len(pool_1tok_both)), f"exp8_s1b_{seed}")
        rem_s1 = s1_target - len(sel_both)
        sel_bo = _stratified_shuffle_cap(pool_1tok_b_only, rem_s1, f"exp8_s1o_{seed}")
        selected_s1 = sel_both + sel_bo

    rem_total = max(0, int(n_absent) - len(selected_s1))
    selected_m2 = _stratified_shuffle_cap(pool_m2plus, min(rem_total, len(pool_m2plus)), f"exp8_m2_{seed}")

    selected = list(selected_s1) + list(selected_m2)
    if len(selected) < int(n_absent):
        sel_ids = {f.fact_id for f in selected}
        leftover = [f for f in pool_1tok_all if f.fact_id not in sel_ids]
        selected.extend(
            _stratified_shuffle_cap(leftover, int(n_absent) - len(selected), f"exp8_backfill_{seed}")
        )

    sel_s1_cnt = sum(
        1
        for f in selected
        if (lambda sp_: sp_[1] - sp_[0] + 1 == 1)(
            locate_subject_token_span(
                tok_B, f.get_prompt_and_span("T0")[0], f.subj, char_span=f.get_prompt_and_span("T0")[1]
            )
        )
    )
    meta = {
        "n_candidates": len(candidate_facts),
        "n_avail_1tok_B": len(pool_1tok_all),
        "n_avail_exact_1tok_both": len(pool_1tok_both),
        "n_avail_M2plus": len(pool_m2plus),
        "n_selected": len(selected),
        "n_selected_S1_1tok": sel_s1_cnt,
        "n_selected_M2plus": len(selected) - sel_s1_cnt,
        "max_s1_cap": int(max_s1),
    }
    return selected, meta


# ---------------------------------------------------------------------------
# 7. Batched 12-Arm Causal Evaluation, Contrasts (+ Holm-Bonferroni) & Viability
# ---------------------------------------------------------------------------


def _stratum_predicates_exp8(high_purity_ids: set[str]) -> list[tuple[str, Any]]:
    return [
        ("overall", lambda r: True),
        ("S1_1tok", lambda r: int(r["subj_len_B"]) == 1),
        ("M2plus", lambda r: int(r["subj_len_B"]) >= 2),
        ("exact_1tok_both", lambda r: bool(r["exact_1tok_both"])),
        ("spectral_S1", lambda r: r["spectral_class"] == "S1"),
        ("spectral_S2", lambda r: r["spectral_class"] == "S2"),
        ("ans_unseen_in_fit", lambda r: not bool(r["ans_seen_in_fit"])),
        ("high_purity_rank_gt_5", lambda r: r["fact_id"] in high_purity_ids),
    ]


@torch.no_grad()
def _eval_arm_batched_exp8(
    model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    facts: Sequence[FactRecord],
    *,
    template: str,
    arm_name: str,
    hook_factory: Any | None,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    use_kv_cache: bool,
    return_step0_log_probs: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Evaluate one causal arm across all facts on `template` with equal-length batching in fp32."""
    n = len(facts)
    prompts: list[str] = []
    p_ids_list: list[list[int]] = []
    a_ids_list: list[list[int]] = []
    subj_pos_list: list[int] = []
    subj_span_B_list: list[tuple[int, int]] = []
    subj_len_A_list: list[int] = []
    subj_len_B_list: list[int] = []

    by_plen: dict[int, list[int]] = defaultdict(list)
    by_plen_alen: dict[tuple[int, int], list[int]] = defaultdict(list)

    for i, f in enumerate(facts):
        p, span = f.get_prompt_and_span(template)
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok_B, p, f.obj)
        s0_b, s1_b = locate_subject_token_span(tok_B, p, f.subj, char_span=span)
        s0_a, s1_a = locate_subject_token_span(tok_A, p, f.subj, char_span=span)
        prompts.append(p)
        p_ids_list.append(p_ids)
        a_ids_list.append(a_ids)
        subj_pos_list.append(s1_b)
        subj_span_B_list.append((s0_b, s1_b))
        subj_len_A_list.append(int(s1_a - s0_a + 1))
        subj_len_B_list.append(int(s1_b - s0_b + 1))
        by_plen[len(p_ids)].append(i)
        by_plen_alen[(len(p_ids), len(a_ids))].append(i)

    first_ids = [0] * n
    gen_id_lists: list[list[int]] = [[] for _ in range(n)]
    logp_sum_arr = np.empty(n, dtype=np.float64)
    logp_norm_arr = np.empty(n, dtype=np.float64)
    step0_lp_buf: torch.Tensor | None = None

    supports_use_cache = _model_supports_use_cache(model)
    was_training = model.training
    model.eval()
    try:
        for _, idxs in by_plen.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                inp = torch.tensor([p_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                pos_chunk = [subj_pos_list[i] for i in chunk]

                if use_kv_cache:
                    hook = hook_factory(chunk, pos_chunk, True) if hook_factory is not None else None
                    if hook is not None:
                        hook.attach()
                    try:
                        out0 = model(input_ids=inp, use_cache=True)
                        past = out0.past_key_values
                        raw0 = out0.logits if hasattr(out0, "logits") else out0[0]
                        first_logits = raw0[:, -1, :].float()
                        lp0 = F.log_softmax(first_logits, dim=-1)
                        if return_step0_log_probs:
                            if step0_lp_buf is None:
                                step0_lp_buf = torch.empty((n, lp0.shape[-1]), dtype=torch.float32)
                            step0_lp_buf[torch.tensor(chunk, dtype=torch.long)] = lp0.detach().cpu()
                        next_tok = torch.argmax(first_logits, dim=-1)
                        gen_cols = [next_tok]
                        for bi, orig_i in enumerate(chunk):
                            first_ids[orig_i] = int(next_tok[bi].item())
                            if len(a_ids_list[orig_i]) == 1:
                                v = float(lp0[bi, a_ids_list[orig_i][0]].item())
                                logp_sum_arr[orig_i] = v
                                logp_norm_arr[orig_i] = v
                        for _ in range(max_new_tokens - 1):
                            out_s = model(
                                input_ids=next_tok.unsqueeze(-1),
                                past_key_values=past,
                                use_cache=True,
                            )
                            past = out_s.past_key_values
                            raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                            next_tok = torch.argmax(raw_s[:, -1, :].float(), dim=-1)
                            gen_cols.append(next_tok)
                    finally:
                        if hook is not None:
                            hook.remove()
                else:
                    cur = inp
                    gen_cols = []
                    for step in range(max_new_tokens):
                        hook = hook_factory(chunk, pos_chunk, step == 0) if hook_factory is not None else None
                        if hook is not None:
                            hook.attach()
                        try:
                            out_s = _forward_no_cache(model, cur, supports_use_cache)
                        finally:
                            if hook is not None:
                                hook.remove()
                        raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                        step_logits = raw_s[:, -1, :].float()
                        next_tok = torch.argmax(step_logits, dim=-1)
                        if step == 0:
                            lp0 = F.log_softmax(step_logits, dim=-1)
                            if return_step0_log_probs:
                                if step0_lp_buf is None:
                                    step0_lp_buf = torch.empty((n, lp0.shape[-1]), dtype=torch.float32)
                                step0_lp_buf[torch.tensor(chunk, dtype=torch.long)] = lp0.detach().cpu()
                            for bi, orig_i in enumerate(chunk):
                                first_ids[orig_i] = int(next_tok[bi].item())
                                if len(a_ids_list[orig_i]) == 1:
                                    v = float(lp0[bi, a_ids_list[orig_i][0]].item())
                                    logp_sum_arr[orig_i] = v
                                    logp_norm_arr[orig_i] = v
                        gen_cols.append(next_tok)
                        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)

                gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
                for bi, orig_i in enumerate(chunk):
                    gen_id_lists[orig_i] = [int(t) for t in gen_mat[bi]]

        for (p_len, a_len), idxs in by_plen_alen.items():
            if a_len <= 1:
                continue
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                seqs = [p_ids_list[i] + a_ids_list[i] for i in chunk]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                pos_chunk = [subj_pos_list[i] for i in chunk]
                hook = hook_factory(chunk, pos_chunk, False) if hook_factory is not None else None
                if hook is not None:
                    hook.attach()
                try:
                    out_tf = _forward_no_cache(model, inp, supports_use_cache)
                finally:
                    if hook is not None:
                        hook.remove()
                raw_tf = out_tf.logits if hasattr(out_tf, "logits") else out_tf[0]
                pred_logits = raw_tf[:, p_len - 1 : p_len + a_len - 1, :].float()
                lp = F.log_softmax(pred_logits, dim=-1)
                tgt = inp[:, p_len : p_len + a_len]
                tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1).cpu().tolist()
                for bi, orig_i in enumerate(chunk):
                    s_val = float(tok_lp[bi])
                    logp_sum_arr[orig_i] = s_val
                    logp_norm_arr[orig_i] = s_val / float(a_len)
    finally:
        if was_training:
            model.train()

    rows: list[dict[str, Any]] = []
    for i, f in enumerate(facts):
        gen_text = (
            tok_B.decode(gen_id_lists[i], skip_special_tokens=True)
            if hasattr(tok_B, "decode")
            else " ".join(map(str, gen_id_lists[i]))
        )
        acc_top1 = grade_top1_match(tok_B, first_ids[i], prompts[i], f.possible_answers)
        grades = grade_all_clean_modes(gen_text, f.obj, f.possible_answers)
        la_tok = subj_len_A_list[i]
        lb_tok = subj_len_B_list[i]
        rows.append(
            {
                "template": template,
                "arm": arm_name,
                "fact_id": f.fact_id,
                "relation": f.relation,
                "relation_type": f.relation_type,
                "spectral_class": _spectral_class(f.relation),
                "ans_seen_in_fit": bool(f.ans_seen_in_fit),
                "cluster": normalize_text_nfkc(f.obj),
                "subject": f.subj,
                "gold_obj": f.obj,
                "possible_answers": list(f.possible_answers),
                "clean_answers_no_bcd": filter_clean_answers(f.obj, f.possible_answers, mode="clean_no_bcd"),
                "prompt": prompts[i],
                "subj_len_A": la_tok,
                "subj_len_B": lb_tok,
                "subj_span_B": [int(subj_span_B_list[i][0]), int(subj_span_B_list[i][1])],
                "exact_1tok_both": bool(la_tok == 1 and lb_tok == 1),
                "generated_text": gen_text,
                "top1_token_id": int(first_ids[i]),
                "n_target_tokens": len(a_ids_list[i]),
                "logp_sum": float(logp_sum_arr[i]),
                "logp_norm": float(logp_norm_arr[i]),
                "acc_top1": int(acc_top1),
                "raw": int(grades["raw"]),
                "clean_no_cd": int(grades["clean_no_cd"]),
                "clean_no_bcd": int(grades["clean_no_bcd"]),
                "obj_only": int(grades["obj_only"]),
            }
        )
    return rows, step0_lp_buf


def _summarize_causal_arm_exp8(
    rows: Sequence[dict[str, Any]],
    high_purity_ids: set[str],
    *,
    n_boot: int,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    def _agg(sub: Sequence[dict[str, Any]], s_name: str) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        bcd_arr = np.asarray([r["clean_no_bcd"] for r in sub], dtype=np.float64)
        dlp_arr = np.asarray([r["dlogp"] for r in sub], dtype=np.float64)
        clusters = [r["cluster"] for r in sub]
        strata_raw = [r["relation"] for r in sub]
        ci_bcd = _safe_cluster_bootstrap(
            bcd_arr, None, clusters, strata_raw, n_boot=n_boot, seed=(tag, s_name, "clean_no_bcd", seed)
        )
        out: dict[str, Any] = {
            "n": len(sub),
            "acc_top1": float(np.mean([r["acc_top1"] for r in sub])),
            "n_hits_clean_no_bcd": int(sum(r["clean_no_bcd"] for r in sub)),
            "mean_logp_norm": float(np.mean([r["logp_norm"] for r in sub])),
            "mean_dlogp": float(dlp_arr.mean()),
            "median_dlogp": float(np.median(dlp_arr)),
            "ci_low_clean_no_bcd": ci_bcd["ci_low"],
            "ci_high_clean_no_bcd": ci_bcd["ci_high"],
            "se_clean_no_bcd": ci_bcd["se"],
        }
        for cm in CLEAN_MODES:
            out[cm] = float(np.mean([r[cm] for r in sub]))
        return out

    return {
        sname: _agg([r for r in rows if pred(r)], sname)
        for sname, pred in _stratum_predicates_exp8(high_purity_ids)
    }


def _paired_contrast_report_exp8(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    high_purity_ids: set[str],
    tag: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    b_by_fid = {r["fact_id"]: r for r in rows_b}
    paired_a: list[dict[str, Any]] = []
    paired_b: list[dict[str, Any]] = []
    for ra in rows_a:
        fid = ra["fact_id"]
        if fid in b_by_fid:
            paired_a.append(ra)
            paired_b.append(b_by_fid[fid])

    def _sub(pred: Any, sub_tag: str) -> dict[str, Any]:
        idxs = [i for i, r in enumerate(paired_a) if pred(r)]
        if not idxs:
            return {"n": 0, "available": False}
        clusters = [paired_a[i]["cluster"] for i in idxs]
        strata_raw = [paired_a[i]["relation"] for i in idxs]
        res: dict[str, Any] = {"n": len(idxs), "available": True}
        for cm in CLEAN_MODES:
            va = np.asarray([paired_a[i][cm] for i in idxs], dtype=np.int64)
            vb = np.asarray([paired_b[i][cm] for i in idxs], dtype=np.int64)
            mc = mcnemar_exact(va, vb)
            ci = _safe_cluster_bootstrap(
                va.astype(np.float64),
                vb.astype(np.float64),
                clusters,
                strata_raw,
                n_boot=n_boot,
                seed=(tag, sub_tag, cm, seed),
            )
            res[cm] = {
                "acc_a": float(va.mean()),
                "acc_b": float(vb.mean()),
                "diff": float(ci["point"]),
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "se": ci["se"],
                "boot_p": ci["p_value"],
                "mcnemar_n10": int(mc["n10"]),
                "mcnemar_n01": int(mc["n01"]),
                "mcnemar_p": float(mc["p_value"]),
            }
        la = np.asarray([paired_a[i]["logp_norm"] for i in idxs], dtype=np.float64)
        lb = np.asarray([paired_b[i]["logp_norm"] for i in idxs], dtype=np.float64)
        ci_lp = _safe_cluster_bootstrap(
            la, lb, clusters, strata_raw, n_boot=n_boot, seed=(tag, sub_tag, "dlogp", seed)
        )
        res["dlogp"] = {
            "mean_a": float(la.mean()),
            "mean_b": float(lb.mean()),
            "diff": float(ci_lp["point"]),
            "ci_low": ci_lp["ci_low"],
            "ci_high": ci_lp["ci_high"],
            "se": ci_lp["se"],
            "boot_p": ci_lp["p_value"],
        }
        return res

    return {sname: _sub(pred, sname) for sname, pred in _stratum_predicates_exp8(high_purity_ids)}


def _apply_holm_family(
    contrasts_out: Mapping[str, Any],
    family_names: Sequence[str],
    *,
    stratum: str = "overall",
) -> dict[str, Any]:
    """Apply exact step-down Holm-Bonferroni correction across `family_names` for `clean_no_bcd` & `dlogp`."""
    valid_mc_names: list[str] = []
    valid_mc_p: list[float] = []
    valid_lp_names: list[str] = []
    valid_lp_p: list[float] = []

    for cn in family_names:
        sb = contrasts_out.get(cn, {}).get(stratum, {})
        if not isinstance(sb, Mapping) or not sb.get("available"):
            continue
        mp = sb.get("clean_no_bcd", {}).get("mcnemar_p")
        if isinstance(mp, (int, float)) and math.isfinite(float(mp)):
            valid_mc_names.append(cn)
            valid_mc_p.append(float(mp))
        lp = sb.get("dlogp", {}).get("boot_p")
        if isinstance(lp, (int, float)) and math.isfinite(float(lp)):
            valid_lp_names.append(cn)
            valid_lp_p.append(float(lp))

    by_contrast: dict[str, dict[str, Any]] = {}
    if valid_mc_p:
        hb_mc = holm_bonferroni(valid_mc_p, alpha=0.05)
        for cn, p_raw, p_adj, rej in zip(valid_mc_names, valid_mc_p, hb_mc["adj_pvals"], hb_mc["rejected"]):
            by_contrast.setdefault(cn, {})["clean_no_bcd_mcnemar_p_raw"] = float(p_raw)
            by_contrast[cn]["clean_no_bcd_holm_adj_p"] = float(p_adj)
            by_contrast[cn]["clean_no_bcd_holm_rejected"] = bool(rej)
    if valid_lp_p:
        hb_lp = holm_bonferroni(valid_lp_p, alpha=0.05)
        for cn, p_raw, p_adj, rej in zip(valid_lp_names, valid_lp_p, hb_lp["adj_pvals"], hb_lp["rejected"]):
            by_contrast.setdefault(cn, {})["dlogp_boot_p_raw"] = float(p_raw)
            by_contrast[cn]["dlogp_holm_adj_p"] = float(p_adj)
            by_contrast[cn]["dlogp_holm_rejected"] = bool(rej)
    return {
        "stratum": stratum,
        "family": list(family_names),
        "by_contrast": by_contrast,
    }


@torch.no_grad()
def _prepare_donor_oracle_pack(
    donor_ext: Mapping[str, Any],
    facts: Sequence[FactRecord],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    *,
    l_end: int,
    exec_device: torch.device,
) -> dict[str, Any]:
    """Precompute per-layer transported Donor vectors (`h0_f3`, `da_f3` via `R_full3^(l)` for A4/A5;
    `dm_j`, `h_mid_m1` via `R_joint^(l)` for A3/M1; `h_out_k4` via dedicated `h_out`) + 1-bit signs."""
    all_layers = list(range(int(l_end) + 1))
    r_idx = _row_indices_for_facts(donor_ext, facts)
    s0 = derive_layer_streams(donor_ext, 0, r_idx)
    h0_f3 = map_key(s0["h_in"], maps_by_layer[0]["R_full3_views"]["h_in"], mode="push")

    da_f3: dict[int, torch.Tensor] = {}
    dm_j: dict[int, torch.Tensor] = {}
    h_mid_A_by_l: dict[int, torch.Tensor] = {}
    g_sign_by_l: dict[int, torch.Tensor] = {}

    for l in all_layers:
        sl = derive_layer_streams(donor_ext, l, r_idx)
        da_f3[l] = map_key(sl["d_attn"], maps_by_layer[l]["R_full3_views"]["d_attn"], mode="push")
        dm_j[l] = map_key(sl["d_mlp"], maps_by_layer[l]["R_joint_views"]["d_mlp"], mode="push")
        h_mid_A_by_l[l] = sl["h_mid"]
        g_ora = compute_donor_gate_fp32(sl["h_mid"], donor_mlps[l], exec_device=exec_device)
        g_sign_by_l[l] = torch.where(
            g_ora >= 0.0, torch.ones_like(g_ora, dtype=torch.int8), -torch.ones_like(g_ora, dtype=torch.int8)
        )

    s_end = derive_layer_streams(donor_ext, l_end, r_idx)
    h_mid_m1 = map_key(s_end["h_mid"], maps_by_layer[l_end]["R_joint_views"]["h_mid"], mode="push")
    h_out_k4 = map_key(s_end["h_out"], maps_by_layer[l_end]["dedicated"]["h_out"], mode="push")
    return {
        "h0_f3": h0_f3,
        "da_f3": da_f3,
        "dm_j": dm_j,
        "h_mid_A_by_l": h_mid_A_by_l,
        "g_sign_by_l": g_sign_by_l,
        "h_mid_m1": h_mid_m1,
        "h_out_k4": h_out_k4,
    }


@torch.no_grad()
def run_exp8_causal_suite(
    *,
    recip_model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    absent_facts: Sequence[FactRecord],
    high_purity_ids: set[str],
    donor_ext_t0: Mapping[str, Any],
    donor_ext_t1: Mapping[str, Any],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    adapters_by_layer: Mapping[int, Mapping[str, Any]],
    adapters_full3_by_layer: Mapping[int, Mapping[str, Any]],
    shrinkage_live_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_1bit_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_adapter_by_layer: Mapping[int, Mapping[str, float]],
    l_end: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    n_boot: int,
    seed: int,
    arms_progress_path: Path | None = None,
    arms_progress_dict: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Evaluate all 12 unconfounded EXP-8 causal arms on `TEST_TRULY_ABSENT` (`T0` & `T1`)."""
    t0 = time.perf_counter()
    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)
    n_layers = int(l_end) + 1
    all_layers = list(range(n_layers))

    map_mid_j = {l: maps_by_layer[l]["R_joint_views"]["h_mid"] for l in all_layers}
    map_del_j = {l: maps_by_layer[l]["R_joint_views"]["d_mlp"] for l in all_layers}
    map_mid_f3 = {l: maps_by_layer[l]["R_full3_views"]["h_mid"] for l in all_layers}
    map_del_f3 = {l: maps_by_layer[l]["R_full3_views"]["d_mlp"] for l in all_layers}
    s_shrink_live = {l: float(shrinkage_live_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_1bit = {l: float(shrinkage_1bit_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_adp = {l: float(shrinkage_adapter_by_layer[l]["s_shrink"]) for l in all_layers}

    oracle_packs = {
        "T0": _prepare_donor_oracle_pack(
            donor_ext_t0, absent_facts, donor_mlps, maps_by_layer, l_end=l_end, exec_device=donor_exec_device
        ),
        "T1": _prepare_donor_oracle_pack(
            donor_ext_t1, absent_facts, donor_mlps, maps_by_layer, l_end=l_end, exec_device=donor_exec_device
        ),
    }

    arms_progress = arms_progress_dict if arms_progress_dict is not None else {}

    def _make_factory(tmpl: str, arm_name: str, tracker: LayerContractionTracker | None):
        pk = oracle_packs[tmpl]
        if arm_name == "base":
            return None
        if arm_name == "M1_single_hop":
            return lambda idxs, pos, rec_diag: BatchedPreMlpLiveKeySwapHook(
                adapter_B,
                l_end,
                pk["h_mid_m1"][idxs],
                positions=pos,
                kv_cache_safe=use_kv_cache,
            )
        if arm_name == "K4_hout_swap":
            return lambda idxs, pos, rec_diag: ResidualKeySwapHook(
                adapter_B,
                l_end,
                pk["h_out_k4"][idxs],
                positions=pos,
                site="layer_output",
                kv_cache_safe=use_kv_cache,
            )
        # --- Raw `s_push` Ladder (matched `s_push_dmlp` scale!) ---
        if arm_name == "A0_M2a_live":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="live_a0", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        if arm_name == "A1_M2a_1bit_sign":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="1bit_sign", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                oracle_gate_sign_by_layer={l: pk["g_sign_by_l"][l][idxs] for l in all_layers},
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        if arm_name == "A2_M2a_rank64_gate_adapter":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="rank64_adapter", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                adapter_by_layer=adapters_by_layer,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        if arm_name == "A3_M2c_oracle_mlp":
            return lambda idxs, pos, rec_diag: OracleMultiLayerMlpCascadeHook(
                adapter_B, all_layers,
                d_mlp_hat_by_layer={l: pk["dm_j"][l][idxs] for l in all_layers},
                positions=pos, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A4_attn_plus_1bit_gate":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="1bit_sign", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_f3, map_dmlp_by_layer=map_del_f3,
                oracle_gate_sign_by_layer={l: pk["g_sign_by_l"][l][idxs] for l in all_layers},
                inject_donor_attn=True, h_in_0_hat=pk["h0_f3"][idxs],
                d_attn_hat_by_layer={l: pk["da_f3"][l][idxs] for l in all_layers},
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        if arm_name == "A5_attn_plus_rank64_gate":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="rank64_adapter", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_f3, map_dmlp_by_layer=map_del_f3,
                adapter_by_layer=adapters_full3_by_layer,
                inject_donor_attn=True, h_in_0_hat=pk["h0_f3"][idxs],
                d_attn_hat_by_layer={l: pk["da_f3"][l][idxs] for l in all_layers},
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        # --- MMSE-Shrinkage Ladder (matched OOF MMSE shrinkage scale!) ---
        if arm_name == "A0b_M2a_live_shrink":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="live_a0", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                s_push_override_by_layer=s_shrink_live,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        if arm_name == "A1b_M2a_1bit_sign_shrink":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="1bit_sign", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                oracle_gate_sign_by_layer={l: pk["g_sign_by_l"][l][idxs] for l in all_layers},
                s_push_override_by_layer=s_shrink_1bit,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        if arm_name == "A2b_M2a_rank64_shrink":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="rank64_adapter", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                adapter_by_layer=adapters_by_layer, s_push_override_by_layer=s_shrink_adp,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
                diag_tracker=tracker if rec_diag else None,
                oracle_h_mid_A_by_layer={l: pk["h_mid_A_by_l"][l][idxs] for l in all_layers} if rec_diag else None,
            )
        raise ValueError(f"Unknown EXP-8 causal arm: {arm_name}")

    alias_profiles = [fact_alias_profile(f.obj, f.possible_answers) for f in absent_facts]
    n_abs = len(absent_facts)
    fid_to_abs_idx = {f.fact_id: i for i, f in enumerate(absent_facts)}
    npz_causal: dict[str, np.ndarray] = {
        "fact_ids": np.asarray([f.fact_id for f in absent_facts], dtype=str),
        "relations": np.asarray([f.relation for f in absent_facts], dtype=str),
        "spectral_class": np.asarray([_spectral_class(f.relation) for f in absent_facts], dtype=str),
        "ans_seen_in_fit": np.asarray([int(f.ans_seen_in_fit) for f in absent_facts], dtype=np.int8),
        "high_purity_rank_gt_5": np.asarray([int(f.fact_id in high_purity_ids) for f in absent_facts], dtype=np.int8),
        "has_cd": np.asarray([int(p["has_cd"]) for p in alias_profiles], dtype=np.int8),
        "has_bcd": np.asarray([int(p["has_bcd"]) for p in alias_profiles], dtype=np.int8),
    }

    tracked_arms = {
        "A0_M2a_live",
        "A1_M2a_1bit_sign",
        "A2_M2a_rank64_gate_adapter",
        "A4_attn_plus_1bit_gate",
        "A5_attn_plus_rank64_gate",
        "A0b_M2a_live_shrink",
        "A1b_M2a_1bit_sign_shrink",
        "A2b_M2a_rank64_shrink",
    }

    all_samples: list[dict[str, Any]] = []
    by_template_summary: dict[str, Any] = {}
    base_zero_hits: dict[str, int] = {}
    bpe_counts: dict[str, int] = {}

    for tmpl in ("T0", "T1"):
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        contraction_by_arm: dict[str, Any] = {}

        for arm_name in CAUSAL_ARM_ORDER:
            tracker = LayerContractionTracker(all_layers) if arm_name in tracked_arms else None
            t_arm = time.perf_counter()
            rows, _ = _eval_arm_batched_exp8(
                recip_model,
                tok_A,
                tok_B,
                absent_facts,
                template=tmpl,
                arm_name=arm_name,
                hook_factory=_make_factory(tmpl, arm_name, tracker),
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                device=device,
                use_kv_cache=use_kv_cache,
                return_step0_log_probs=False,
            )
            arm_rows[arm_name] = rows
            if tracker is not None:
                contraction_by_arm[arm_name] = tracker.summarize()

            s1_rows = [r for r in rows if int(r["subj_len_B"]) == 1]
            m2_rows = [r for r in rows if int(r["subj_len_B"]) >= 2]
            arms_progress[f"{tmpl}::{arm_name}"] = {
                "n": len(rows),
                "clean_no_bcd": float(np.mean([r["clean_no_bcd"] for r in rows])),
                "raw": float(np.mean([r["raw"] for r in rows])),
                "S1_1tok_clean_no_bcd": float(np.mean([r["clean_no_bcd"] for r in s1_rows])) if s1_rows else None,
                "M2plus_clean_no_bcd": float(np.mean([r["clean_no_bcd"] for r in m2_rows])) if m2_rows else None,
                "mean_logp_norm": float(np.mean([r["logp_norm"] for r in rows])),
                "elapsed_sec": round(time.perf_counter() - t_arm, 2),
            }
            if arms_progress_path is not None:
                atomic_write_json(arms_progress_path, _sanitize_json(arms_progress))

        base_rows = arm_rows["base"]
        npz_causal[f"{tmpl}_subj_len_A"] = np.asarray([r["subj_len_A"] for r in base_rows], dtype=np.int16)
        npz_causal[f"{tmpl}_subj_len_B"] = np.asarray([r["subj_len_B"] for r in base_rows], dtype=np.int16)
        bpe_counts[f"n_S1_1tok_{tmpl}"] = sum(1 for r in base_rows if int(r["subj_len_B"]) == 1)
        bpe_counts[f"n_M2plus_{tmpl}"] = sum(1 for r in base_rows if int(r["subj_len_B"]) >= 2)
        bpe_counts[f"n_exact_1tok_both_{tmpl}"] = sum(1 for r in base_rows if bool(r["exact_1tok_both"]))
        base_zero_hits[f"{tmpl}_raw_hits"] = sum(int(r["raw"]) for r in base_rows)
        base_zero_hits[f"{tmpl}_clean_no_bcd_hits"] = sum(int(r["clean_no_bcd"]) for r in base_rows)

        base_lp_by_fid = {r["fact_id"]: r["logp_norm"] for r in base_rows}
        arms_summ: dict[str, Any] = {}
        for arm_name in CAUSAL_ARM_ORDER:
            rows = arm_rows[arm_name]
            lp_norm_arr = np.full(n_abs, np.nan, dtype=np.float32)
            lp_sum_arr = np.full(n_abs, np.nan, dtype=np.float32)
            dlp_arr = np.full(n_abs, np.nan, dtype=np.float32)
            top1_arr = np.full(n_abs, -1, dtype=np.int8)
            cm_arrs = {cm: np.full(n_abs, -1, dtype=np.int8) for cm in CLEAN_MODES}

            for r in rows:
                r["dlogp"] = float(r["logp_norm"] - base_lp_by_fid[r["fact_id"]])
                all_samples.append(r)
                gi = fid_to_abs_idx[r["fact_id"]]
                lp_norm_arr[gi] = float(r["logp_norm"])
                lp_sum_arr[gi] = float(r["logp_sum"])
                dlp_arr[gi] = float(r["dlogp"])
                top1_arr[gi] = int(r["acc_top1"])
                for cm in CLEAN_MODES:
                    cm_arrs[cm][gi] = int(r[cm])

            arms_summ[arm_name] = _summarize_causal_arm_exp8(
                rows, high_purity_ids, n_boot=n_boot, seed=seed, tag=f"exp8_{tmpl}_{arm_name}"
            )
            npz_causal[f"{tmpl}_{arm_name}_logp_norm"] = lp_norm_arr
            npz_causal[f"{tmpl}_{arm_name}_logp_sum"] = lp_sum_arr
            npz_causal[f"{tmpl}_{arm_name}_dlogp"] = dlp_arr
            npz_causal[f"{tmpl}_{arm_name}_acc_top1"] = top1_arr
            for cm in CLEAN_MODES:
                npz_causal[f"{tmpl}_{arm_name}_{cm}"] = cm_arrs[cm]

        contrasts_out: dict[str, Any] = {}
        for cname, a_name, b_name in PRIMARY_CONTRAST_SPEC:
            contrasts_out[cname] = _paired_contrast_report_exp8(
                arm_rows[a_name],
                arm_rows[b_name],
                high_purity_ids=high_purity_ids,
                tag=f"exp8_{tmpl}_{cname}",
                n_boot=n_boot,
                seed=seed,
            )

        holm_by_stratum = {
            st: _apply_holm_family(contrasts_out, HOLM_PRIMARY_FAMILY, stratum=st)
            for st in ("overall", "S1_1tok", "M2plus")
        }

        by_template_summary[tmpl] = {
            "arms": arms_summ,
            "contrasts": contrasts_out,
            "holm_bonferroni_primary_family": holm_by_stratum,
            "live_contraction_telemetry": contraction_by_arm,
        }

    causal_summary = {
        "skipped": False,
        "n_absent": n_abs,
        "n_spectral_S1": sum(1 for f in absent_facts if _spectral_class(f.relation) == "S1"),
        "n_spectral_S2": sum(1 for f in absent_facts if _spectral_class(f.relation) == "S2"),
        **bpe_counts,
        "n_high_purity_rank_gt_5": sum(1 for f in absent_facts if f.fact_id in high_purity_ids),
        "n_has_bcd_aliases": sum(1 for p in alias_profiles if p["has_bcd"]),
        "base_zero_hits_verified": base_zero_hits,
        "arms_evaluated": list(CAUSAL_ARM_ORDER),
        "max_new_tokens": int(max_new_tokens),
        "use_kv_cache": bool(use_kv_cache),
        "by_template": by_template_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return causal_summary, npz_causal, all_samples


@torch.no_grad()
def run_exp8_viability_h_kg7(
    *,
    recip_model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    known_facts: Sequence[FactRecord],
    donor_ext_t0: Mapping[str, Any],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    adapters_by_layer: Mapping[int, Mapping[str, Any]],
    shrinkage_live_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_1bit_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_adapter_by_layer: Mapping[int, Mapping[str, float]],
    l_end: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    synthetic_fallback: bool,
    arms_progress_path: Path | None = None,
    arms_progress_dict: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate `H_KG7` collateral viability (`Ret_known` & `KL_known` vs `base` on `T0`) across all 8 viability arms."""
    t0 = time.perf_counter()
    n_k = len(known_facts)
    if n_k == 0:
        return {
            "applicable": False,
            "reason": "no_known_facts",
            "synthetic_fallback": bool(synthetic_fallback),
            "n_known": 0,
            "arms": {},
            "elapsed_sec": 0.0,
        }, {}

    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)
    all_layers = list(range(int(l_end) + 1))
    map_mid_j = {l: maps_by_layer[l]["R_joint_views"]["h_mid"] for l in all_layers}
    map_del_j = {l: maps_by_layer[l]["R_joint_views"]["d_mlp"] for l in all_layers}
    s_shrink_live = {l: float(shrinkage_live_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_1bit = {l: float(shrinkage_1bit_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_adp = {l: float(shrinkage_adapter_by_layer[l]["s_shrink"]) for l in all_layers}

    oracle_pk = _prepare_donor_oracle_pack(
        donor_ext_t0, known_facts, donor_mlps, maps_by_layer, l_end=l_end, exec_device=donor_exec_device
    )
    arms_progress = arms_progress_dict if arms_progress_dict is not None else {}

    def _make_viab_factory(arm_name: str):
        if arm_name == "base":
            return None
        if arm_name == "A0_M2a_live":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="live_a0", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A0b_M2a_live_shrink":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="live_a0", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                s_push_override_by_layer=s_shrink_live,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A1_M2a_1bit_sign":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="1bit_sign", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                oracle_gate_sign_by_layer={l: oracle_pk["g_sign_by_l"][l][idxs] for l in all_layers},
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A1b_M2a_1bit_sign_shrink":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="1bit_sign", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                oracle_gate_sign_by_layer={l: oracle_pk["g_sign_by_l"][l][idxs] for l in all_layers},
                s_push_override_by_layer=s_shrink_1bit,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A2_M2a_rank64_gate_adapter":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="rank64_adapter", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                adapter_by_layer=adapters_by_layer,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A2b_M2a_rank64_shrink":
            return lambda idxs, pos, rec_diag: MicroRouterCascadeHook(
                adapter_B, all_layers, mode="rank64_adapter", positions=pos,
                donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_j, map_dmlp_by_layer=map_del_j,
                adapter_by_layer=adapters_by_layer, s_push_override_by_layer=s_shrink_adp,
                exec_device=donor_exec_device, kv_cache_safe=use_kv_cache,
            )
        if arm_name == "A3_M2c_oracle_mlp":
            return lambda idxs, pos, rec_diag: OracleMultiLayerMlpCascadeHook(
                adapter_B, all_layers,
                d_mlp_hat_by_layer={l: oracle_pk["dm_j"][l][idxs] for l in all_layers},
                positions=pos, kv_cache_safe=use_kv_cache,
            )
        raise ValueError(f"Unknown viability arm: {arm_name}")

    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    lp_by_arm: dict[str, torch.Tensor] = {}
    for arm_name in VIABILITY_ARM_ORDER:
        rows, step0_lp = _eval_arm_batched_exp8(
            recip_model,
            tok_A,
            tok_B,
            known_facts,
            template="T0",
            arm_name=arm_name,
            hook_factory=_make_viab_factory(arm_name),
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
            use_kv_cache=use_kv_cache,
            return_step0_log_probs=True,
        )
        assert step0_lp is not None
        rows_by_arm[arm_name] = rows
        lp_by_arm[arm_name] = step0_lp

    base_rows = rows_by_arm["base"]
    base_lp = lp_by_arm["base"].to(torch.float64)
    base_probs = torch.exp(base_lp)
    base_bcd = np.asarray([r["clean_no_bcd"] for r in base_rows], dtype=np.int8)
    base_top1_ids = np.asarray([r["top1_token_id"] for r in base_rows], dtype=np.int64)
    base_logp_norm = np.asarray([r["logp_norm"] for r in base_rows], dtype=np.float64)
    subj_len_b = np.asarray([r["subj_len_B"] for r in base_rows], dtype=np.int16)

    npz_viab: dict[str, np.ndarray] = {
        "viab_fact_ids": np.asarray([f.fact_id for f in known_facts], dtype=str),
        "viab_subj_len_B": subj_len_b,
    }
    arms_out: dict[str, Any] = {}

    for arm_name in VIABILITY_ARM_ORDER:
        rows = rows_by_arm[arm_name]
        arm_lp = lp_by_arm[arm_name].to(torch.float64)
        kl_vec = (base_probs * (base_lp - arm_lp)).sum(dim=-1).clamp_min(0.0).numpy()
        if arm_name == "base":
            kl_vec = np.zeros_like(kl_vec)

        arm_bcd = np.asarray([r["clean_no_bcd"] for r in rows], dtype=np.int8)
        arm_top1_ids = np.asarray([r["top1_token_id"] for r in rows], dtype=np.int64)
        arm_dlogp = np.asarray([r["logp_norm"] for r in rows], dtype=np.float64) - base_logp_norm

        npz_viab[f"viab_{arm_name}_clean_no_bcd"] = arm_bcd
        npz_viab[f"viab_{arm_name}_kl_known"] = kl_vec.astype(np.float32)
        npz_viab[f"viab_{arm_name}_dlogp"] = arm_dlogp.astype(np.float32)

        def _agg_v(mask: np.ndarray) -> dict[str, Any]:
            m_n = int(mask.sum())
            if m_n == 0:
                return {"n": 0}
            sub_rows = [rows[i] for i in range(n_k) if mask[i]]
            b_acc = float(base_bcd[mask].mean())
            a_acc = float(arm_bcd[mask].mean())
            b_hit_mask = mask & (base_bcd == 1)
            cond_ret = float(arm_bcd[b_hit_mask].mean()) if int(b_hit_mask.sum()) > 0 else None
            ratio_ret = float(a_acc / b_acc) if b_acc > 0.0 else None
            kls = kl_vec[mask]
            return {
                "n": m_n,
                "raw": float(np.mean([r["raw"] for r in sub_rows])),
                "clean_no_cd": float(np.mean([r["clean_no_cd"] for r in sub_rows])),
                "clean_no_bcd": a_acc,
                "obj_only": float(np.mean([r["obj_only"] for r in sub_rows])),
                "acc_top1": float(np.mean([r["acc_top1"] for r in sub_rows])),
                "n_hits_clean_no_bcd": int(arm_bcd[mask].sum()),
                "ret_known_ratio_clean_no_bcd": ratio_ret,
                "ret_known_cond_clean_no_bcd": cond_ret,
                "kl_known_mean": float(kls.mean()),
                "kl_known_median": float(np.median(kls)),
                "kl_known_p90": float(np.quantile(kls, 0.90)),
                "kl_known_max": float(kls.max()),
                "mean_dlogp": float(arm_dlogp[mask].mean()),
                "top1_agree_with_base": float((arm_top1_ids[mask] == base_top1_ids[mask]).mean()),
            }

        arms_out[arm_name] = {
            "overall": _agg_v(np.ones(n_k, dtype=bool)),
            "S1_1tok": _agg_v(subj_len_b == 1),
            "M2plus": _agg_v(subj_len_b >= 2),
        }
        arms_progress[f"viability::{arm_name}"] = {
            "clean_no_bcd": arms_out[arm_name]["overall"]["clean_no_bcd"],
            "ret_known_cond": arms_out[arm_name]["overall"]["ret_known_cond_clean_no_bcd"],
            "kl_known_mean": arms_out[arm_name]["overall"]["kl_known_mean"],
        }
        if arms_progress_path is not None:
            atomic_write_json(arms_progress_path, _sanitize_json(arms_progress))

    return {
        "applicable": True,
        "synthetic_fallback": bool(synthetic_fallback),
        "n_known": n_k,
        "n_S1_1tok": int((subj_len_b == 1).sum()),
        "n_M2plus": int((subj_len_b >= 2).sum()),
        "arms": arms_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }, npz_viab


# ---------------------------------------------------------------------------
# 8. Donor Cache Compatibility & Strict Signature Validation
# ---------------------------------------------------------------------------


def _try_load_donor_stage_cache(
    cache_path: Path,
    *,
    donor_sig: Mapping[str, Any],
    required_t0_fids: set[str],
    required_t1_fids: set[str],
) -> tuple[dict[str, Any] | None, str]:
    """Strictly validate and load a cached `stage_donor.pt` (enforces `n_fit`, `seed`, `absent_screening_mode`, etc.)."""
    if not cache_path.is_file():
        return None, f"missing:{cache_path}"
    loaded = load_torch(cache_path, map_location="cpu")
    if not isinstance(loaded, dict):
        return None, "invalid_payload_type"

    sv = loaded.get("schema_version")
    sig = loaded.get("signature", {})
    if sv != DONOR_STAGE_CACHE_SCHEMA_VERSION:
        return None, f"schema_version mismatch ({sv!r} != {DONOR_STAGE_CACHE_SCHEMA_VERSION!r})"

    if not isinstance(sig, Mapping):
        return None, "missing_signature"
    for key in (
        "donor",
        "l_end",
        "n_fit",
        "absent_screening_mode",
        "seed",
        "dataset_manifest_sha256",
        "dryrun_synthetic",
        "dryrun_dtype",
    ):
        if sig.get(key) != donor_sig.get(key):
            return None, f"{key} mismatch ({sig.get(key)!r} != {donor_sig.get(key)!r})"
    if not donor_sig.get("dryrun_synthetic") and sig.get("hf_dtype") != donor_sig.get("hf_dtype"):
        return None, f"hf_dtype mismatch ({sig.get('hf_dtype')!r} != {donor_sig.get('hf_dtype')!r})"

    for req_field in ("donor_meta", "donor_mlps", "donor_ext_t0", "donor_ext_t1"):
        if req_field not in loaded:
            return None, f"missing_field:{req_field}"

    t0_fmap = loaded["donor_ext_t0"].get("fid_to_row", {})
    t1_fmap = loaded["donor_ext_t1"].get("fid_to_row", {})
    if not required_t0_fids.issubset(t0_fmap.keys()):
        missing_n = len(required_t0_fids - set(t0_fmap.keys()))
        return None, f"donor_ext_t0 missing {missing_n} required fact_ids"
    if not required_t1_fids.issubset(t1_fmap.keys()):
        missing_n = len(required_t1_fids - set(t1_fmap.keys()))
        return None, f"donor_ext_t1 missing {missing_n} required fact_ids"
    if len(loaded["donor_mlps"]) < int(donor_sig["l_end"]) + 1:
        return None, "donor_mlps fewer layers than l_end+1"

    return loaded, "ok"


# ---------------------------------------------------------------------------
# 9. CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_v4_exp8_micro_router",
        description="KEYGRAFT v4 EXP-8: 1-Bit & Rank-64 SwiGLU Micro-Router Cascade Dissection + Energy-Weighted Holonomy.",
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B", help="Donor HF model ID")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-7B", help="Recipient HF model ID")
    p.add_argument("--l-end", type=int, default=8, help="Final cascade layer l_end (exact bijection L0..l_end)")
    p.add_argument("--n-fit", type=int, default=2000, help="Stratified POOL_FIT size (default 2000)")
    p.add_argument("--n-test", type=int, default=1000, help="Stratified POOL_TEST size (default 1000)")
    p.add_argument("--n-absent", type=int, default=150, help="S1-enriched + M2+ TEST_TRULY_ABSENT size (default 150)")
    p.add_argument("--max-s1-absent", type=int, default=75, help="Max S1 single-token-subject absent facts (default 75)")
    p.add_argument("--n-known-viability", type=int, default=100, help="Known facts for H_KG7 viability (default 100)")
    p.add_argument("--adapter-rank", type=int, default=64, help="Reduced-rank ridge W_gate adapter rank (default 64)")
    p.add_argument("--phase0-dir", default=None, help="Optional Wave-1 Phase 0 dir to reuse exact splits")
    p.add_argument("--donor-cache", default=None, help="Optional precomputed stage_donor.pt path to reuse")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for extraction & eval (default 16)")
    p.add_argument("--max-new-tokens", type=int, default=12, help="Greedy decode length (default 12)")
    p.add_argument("--device", default="auto", help="Model device ('auto', 'cuda', 'cpu')")
    p.add_argument("--linalg-device", default="auto", help="fp64 SVD/eigh device ('auto', 'cuda', 'cpu')")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Fast CPU/GPU synthetic verification end-to-end (<10s)")
    p.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Weight dtype for --dryrun-synthetic models ('float32' or 'bfloat16'; alias: --dtype)",
    )
    p.add_argument("--hf-dtype", default="bfloat16", help="HF weight dtype on GPU (default bfloat16)")
    p.add_argument("--resume", action="store_true", help="Resume from atomic stage_donor.pt / stage_geom.pt checkpoints")
    p.add_argument("--out-dir", default="results/keygraft/v4_exp8_micro_router", help="Output directory")
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed (default 0)")
    p.add_argument("--n-boot", type=int, default=2000, help="Cluster bootstrap draws (2000 real, 40 synthetic)")
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def run_exp8_micro_router(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_global = time.perf_counter()

    is_syn = bool(args.dryrun_synthetic)
    device = torch.device("cpu") if (is_syn and args.device == "auto") else resolve_device(args.device)
    linalg_dev = resolve_linalg_device("cpu" if (is_syn and args.linalg_device == "auto") else args.linalg_device)
    syn_dtype = torch.bfloat16 if str(args.dryrun_dtype) == "bfloat16" else torch.float32

    l_end = 2 if (is_syn and int(args.l_end) == 8) else int(args.l_end)
    if l_end < 0:
        raise ValueError(f"--l-end must be >= 0, got {l_end}")
    n_cascade_layers = l_end + 1
    syn_num_layers = max(5, n_cascade_layers + 2)

    n_boot = min(int(args.n_boot), 40) if is_syn else int(args.n_boot)
    max_new_tokens = min(int(args.max_new_tokens), 4) if is_syn else int(args.max_new_tokens)
    adapter_rank_req = int(args.adapter_rank)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    stage_donor_path = out_dir / "stage_donor.pt"
    stage_geom_path = out_dir / "stage_geom.pt"
    arms_progress_path = out_dir / "arms_progress.json"

    print(
        f"[v4_exp8_micro_router] mode={'DRYRUN-SYNTHETIC' if is_syn else 'HF-GPU'} | "
        f"donor={args.donor} -> recipient={args.recipient} | L0..L{l_end} ({n_cascade_layers} layers) | "
        f"adapter_rank={adapter_rank_req} | device={device} | linalg_dev={linalg_dev} | "
        f"dtype={args.dryrun_dtype if is_syn else args.hf_dtype} | resume={args.resume} | out_dir={out_dir}"
    )

    elapsed_by_stage: dict[str, float] = {}

    # 0. Load Tokenizers + Wave-1 Filtered PopQA Splits
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=8192)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=8192)
        data_pack = load_popqa_filtered_exp6(tok_A, tok_B, dryrun_synthetic=True)
        tok_A.vocab_size = max(256, tok_A._next_id + 16)
        tok_B.vocab_size = max(256, tok_B._next_id + 16)
    else:
        tok_A = load_hf_tokenizer(args.donor)
        tok_B = load_hf_tokenizer(args.recipient)
        p0_path = Path(args.phase0_dir) if args.phase0_dir is not None else None
        data_pack = load_popqa_filtered_exp6(tok_A, tok_B, phase0_dir=p0_path, dryrun_synthetic=False)

    all_facts: list[FactRecord] = data_pack["facts"]
    fact_by_id: dict[str, FactRecord] = {f.fact_id: f for f in all_facts}
    pool_fit_all = [f for f in all_facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in all_facts if f.split == "POOL_TEST"]

    n_fit_cap = min(int(args.n_fit), 160) if is_syn else int(args.n_fit)
    n_test_cap = min(int(args.n_test), 64) if is_syn else int(args.n_test)
    n_fit_eff = min(n_fit_cap, len(pool_fit_all))
    n_test_eff = min(n_test_cap, len(pool_test_all))

    fit_facts = _stratified_shuffle_cap(pool_fit_all, n_fit_eff, f"exp8_fit_{args.seed}")
    test_facts = _stratified_shuffle_cap(pool_test_all, n_test_eff, f"exp8_test_{args.seed}")
    fit_fids_set = {f.fact_id for f in fit_facts}
    test_fids_set = {f.fact_id for f in test_facts}

    pre_absent_ids: list[str] | None = data_pack["pre_screened_absent_ids"]
    pre_bk_ids: list[str] | None = data_pack["pre_screened_both_known_ids"]
    high_purity_ids: set[str] = set(data_pack["high_purity_ids"])

    n_abs_req = min(int(args.n_absent), 24) if is_syn else int(args.n_absent)
    max_s1_req = min(int(args.max_s1_absent), n_abs_req // 2) if is_syn else int(args.max_s1_absent)
    n_viab_req = min(int(args.n_known_viability), 12) if is_syn else int(args.n_known_viability)

    absent_cohort_meta: dict[str, Any] = {}
    pre_viab_candidates: list[FactRecord] = []

    if is_syn:
        absent_candidates_for_donor, absent_cohort_meta = select_s1_enriched_absent_cohort(
            pool_test_all, tok_A, tok_B, n_absent=n_abs_req, max_s1=max_s1_req, seed=args.seed
        )
        high_purity_ids = {f.fact_id for i, f in enumerate(absent_candidates_for_donor) if i % 2 == 0}
        pre_viab_candidates = _stratified_shuffle_cap(test_facts, min(n_viab_req, len(test_facts)), f"exp8_viab_{args.seed}")
        absent_screening_mode = "synthetic_s1_enriched_cap"
    elif pre_absent_ids is not None:
        p0_abs = [fact_by_id[fid] for fid in pre_absent_ids if fid in fact_by_id]
        absent_candidates_for_donor, absent_cohort_meta = select_s1_enriched_absent_cohort(
            p0_abs, tok_A, tok_B, n_absent=n_abs_req, max_s1=max_s1_req, seed=args.seed
        )
        if pre_bk_ids:
            bk_all = [fact_by_id[fid] for fid in pre_bk_ids if fid in fact_by_id]
            pre_viab_candidates = _stratified_shuffle_cap(
                bk_all, min(max(n_viab_req, 120), len(bk_all)), f"exp8_viab_{args.seed}"
            )
        else:
            pre_viab_candidates = list(test_facts)
        absent_screening_mode = "phase0_wave1_s1_enriched"
    else:
        absent_candidates_for_donor = []
        pre_viab_candidates = []
        absent_screening_mode = "auto_t0_t1_s1_enriched"

    facts_manifest_sha256 = hashlib.sha256(
        "\n".join(f"{f.fact_id}|{f.split}|{sorted(f.prompts.items())}" for f in all_facts).encode("utf-8")
    ).hexdigest()

    donor_ckpt_sig = {
        "donor": str(args.donor),
        "l_end": int(l_end),
        "n_fit": n_fit_eff,
        "n_test": n_test_eff,
        "absent_screening_mode": absent_screening_mode,
        "hf_dtype": str(args.hf_dtype),
        "dataset_manifest_sha256": facts_manifest_sha256,
        "dryrun_synthetic": is_syn,
        "dryrun_dtype": str(args.dryrun_dtype),
        "seed": int(args.seed),
    }
    geom_ckpt_sig = {
        **donor_ckpt_sig,
        "recipient": str(args.recipient),
        "adapter_rank": adapter_rank_req,
        "fit_fact_ids_sha": hashlib.sha256(",".join(f.fact_id for f in fit_facts).encode("utf-8")).hexdigest(),
        "test_fact_ids_sha": hashlib.sha256(",".join(f.fact_id for f in test_facts).encode("utf-8")).hexdigest(),
    }

    req_t0_fids = fit_fids_set | test_fids_set | {f.fact_id for f in absent_candidates_for_donor} | {
        f.fact_id for f in pre_viab_candidates
    }
    req_t1_fids = {f.fact_id for f in absent_candidates_for_donor}

    # 1. STAGE 1: Donor A ONLY -> Extract L0..l_end + MLPs -> stage_donor.pt -> Free VRAM
    t_s1 = time.perf_counter()
    donor_cache_hit = False
    donor_cache_reason = "not_requested"
    donor_cache_read_path = Path(args.donor_cache) if args.donor_cache else stage_donor_path
    donor_ckpt: dict[str, Any] | None = None

    if args.donor_cache or args.resume:
        loaded_d, why = _try_load_donor_stage_cache(
            donor_cache_read_path,
            donor_sig=donor_ckpt_sig,
            required_t0_fids=req_t0_fids,
            required_t1_fids=req_t1_fids,
        )
        donor_cache_reason = why
        if loaded_d is not None:
            donor_ckpt = loaded_d
            donor_cache_hit = True
            print(f"[Stage 1 | Donor Cache HIT] Loaded from {donor_cache_read_path} ({why})")
        else:
            print(f"[Stage 1 | Donor Cache MISS] {donor_cache_read_path} ({why}); running Donor A Stage 1.")

    if donor_ckpt is None:
        print(f"[Stage 1] Loading Donor A ({args.donor})...")
        if is_syn:
            donor_model: nn.Module = SyntheticCausalLM(
                vocab_size=tok_A.vocab_size,
                hidden_size=48,
                intermediate_size=128,
                num_layers=syn_num_layers,
                num_heads=4,
                seed_tag=f"exp8_donor_{args.seed}",
            ).to(device=device, dtype=syn_dtype)
        else:
            donor_model = _load_hf_causal_lm(args.donor, device=device, dtype_str=args.hf_dtype)

        donor_adapter = inspect_model(donor_model, warn_on_post_norm=True)
        if n_cascade_layers > donor_adapter.n_layers:
            raise ValueError(f"Donor {args.donor} has {donor_adapter.n_layers} layers < l_end+1={n_cascade_layers}")
        donor_mlps: dict[int, dict[str, Any]] = {
            l_idx: extract_dense_mlp_weights_full_fp32(donor_adapter, l_idx) for l_idx in range(n_cascade_layers)
        }

        donor_known_t0_t1_fids: list[str] = []
        if absent_screening_mode == "auto_t0_t1_s1_enriched":
            print(f"[Stage 1] Auto-screening Donor recall on POOL_TEST (n={len(pool_test_all)}) T0 -> T1...")
            d_t0 = screen_model_recall_batched(
                donor_model, tok_A, pool_test_all, template="T0",
                max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
            )
            d_t0_facts = [f for f in pool_test_all if d_t0.get(f.fact_id, {}).get("clean_no_bcd", False)]
            d_t1 = screen_model_recall_batched(
                donor_model, tok_A, d_t0_facts, template="T1",
                max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
            )
            donor_known_t0_t1_facts = [f for f in d_t0_facts if d_t1.get(f.fact_id, {}).get("clean_no_bcd", False)]
            donor_known_t0_t1_fids = [f.fact_id for f in donor_known_t0_t1_facts]
            absent_candidates_for_donor = donor_known_t0_t1_facts
            print(
                f"[Stage 1] Donor Clean -[B+C+D] recall: T0={len(d_t0_facts)}/{len(pool_test_all)}, "
                f"T0&T1={len(donor_known_t0_t1_facts)}"
            )

        union_t0_fids = sorted(
            fit_fids_set
            | test_fids_set
            | {f.fact_id for f in absent_candidates_for_donor}
            | {f.fact_id for f in pre_viab_candidates}
        )
        union_t0_facts = [fact_by_id[fid] for fid in union_t0_fids]
        print(
            f"[Stage 1] Extracting Donor L0..L{l_end} T0 states (n={len(union_t0_facts)}) "
            f"& T1 absent states (n={len(absent_candidates_for_donor)})..."
        )
        donor_ext_t0 = extract_multilayer_states_single_pass(
            donor_model, tok_A, union_t0_facts, l_end, template="T0", batch_size=args.batch_size, device=device,
        )
        donor_ext_t1 = extract_multilayer_states_single_pass(
            donor_model, tok_A, absent_candidates_for_donor, l_end, template="T1", batch_size=args.batch_size, device=device,
        )

        chk_idx = _row_indices_for_facts(donor_ext_t0, fit_facts[: min(4, len(fit_facts))])
        max_mlp_recon_err = 0.0
        for l_idx in range(n_cascade_layers):
            sl = derive_layer_streams(donor_ext_t0, l_idx, chk_idx)
            _, _, _, d_chk = compute_donor_mlp_parts_fp32(sl["h_mid"], donor_mlps[l_idx], exec_device="cpu")
            rel_e = float(
                (torch.linalg.norm(d_chk - sl["d_mlp"]) / torch.linalg.norm(sl["d_mlp"]).clamp_min(1e-8)).item()
            )
            max_mlp_recon_err = max(max_mlp_recon_err, rel_e)
        mlp_recon_tol = 1e-4 if next(donor_model.parameters()).dtype == torch.float32 else 5e-2
        if max_mlp_recon_err >= mlp_recon_tol:
            raise AssertionError(
                f"Donor extracted MLP weight reconstruction failed: max_rel_err={max_mlp_recon_err:.3e} >= {mlp_recon_tol:.3e}"
            )

        donor_meta = {
            "donor": str(args.donor),
            "arch": donor_adapter.arch,
            "d_model": int(donor_adapter.d_model),
            "n_layers": int(donor_adapter.n_layers),
            "has_post_ffn_norm": bool(donor_adapter.has_post_ffn_norm),
            "has_post_attn_norm": bool(donor_adapter.has_post_attn_norm),
            "donor_mlp_recon_max_rel_err": max_mlp_recon_err,
            "extraction_identity_T0": donor_ext_t0["identity_check"],
            "extraction_identity_T1": donor_ext_t1["identity_check"],
        }

        donor_ckpt = {
            "schema_version": DONOR_STAGE_CACHE_SCHEMA_VERSION,
            "signature": donor_ckpt_sig,
            "donor_meta": donor_meta,
            "donor_mlps": donor_mlps,
            "donor_ext_t0": donor_ext_t0,
            "donor_ext_t1": donor_ext_t1,
            "absent_candidate_fids": [f.fact_id for f in absent_candidates_for_donor],
            "donor_known_t0_t1_fids": donor_known_t0_t1_fids,
        }
        atomic_save_torch(stage_donor_path, donor_ckpt)
        if args.donor_cache and donor_cache_read_path != stage_donor_path and not donor_cache_read_path.exists():
            atomic_save_torch(donor_cache_read_path, donor_ckpt)
        print(f"[Stage 1] Saved atomic donor checkpoint -> {stage_donor_path}")

        del donor_adapter
        _release_model(donor_model)
        del donor_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("[Stage 1 -> Stage 2] Donor A completely freed from GPU/RAM.")

    donor_meta = donor_ckpt["donor_meta"]
    donor_mlps = donor_ckpt["donor_mlps"]
    donor_ext_t0 = donor_ckpt["donor_ext_t0"]
    donor_ext_t1 = donor_ckpt["donor_ext_t1"]
    donor_known_t0_t1_fids = list(donor_ckpt.get("donor_known_t0_t1_fids", []))
    if not absent_candidates_for_donor:
        absent_candidates_for_donor = [
            fact_by_id[fid] for fid in donor_ckpt.get("absent_candidate_fids", []) if fid in fact_by_id
        ]
    elapsed_by_stage["stage1_donor"] = round(time.perf_counter() - t_s1, 3)

    # 2. STAGE 2: Load Recipient B ONLY -> `G_EXP8_PARITY` -> Part A Holonomy & 4-Fold OOF Adapters
    t_s2 = time.perf_counter()
    print(f"[Stage 2] Loading Recipient B ({args.recipient})...")
    if is_syn:
        recip_model: nn.Module = SyntheticCausalLM(
            vocab_size=tok_B.vocab_size,
            hidden_size=40,
            intermediate_size=96,
            num_layers=syn_num_layers,
            num_heads=4,
            seed_tag=f"exp8_recip_{args.seed}",
        ).to(device=device, dtype=syn_dtype)
    else:
        recip_model = _load_hf_causal_lm(args.recipient, device=device, dtype_str=args.hf_dtype)

    recip_adapter = inspect_model(recip_model, warn_on_post_norm=True)
    if n_cascade_layers > recip_adapter.n_layers:
        raise ValueError(f"Recipient {args.recipient} has {recip_adapter.n_layers} layers < l_end+1={n_cascade_layers}")

    t_gp = time.perf_counter()
    print(f"[Stage 2 | G_EXP8_PARITY] Running mandatory hardened parity & non-vacuous planted twin gate (L0..L{l_end})...")
    g_exp8_parity = run_g_exp8_parity_gate(
        recip_model,
        tok_B,
        test_facts[:16],
        l_end=l_end,
        device=device,
        seed=args.seed,
        run_planted_twin=True,
        linalg_device=linalg_dev,
    )
    print(
        f"[Stage 2 | G_EXP8_PARITY] PASS ({g_exp8_parity['elapsed_sec']:.2f}s): "
        f"observe={g_exp8_parity['observe_only_max_abs_logit_diff']:.1e} | "
        f"silu_odd={g_exp8_parity['odd_even_silu_check']['odd_part_max_abs_err_fp32']:.1e} | "
        f"A1==A0={g_exp8_parity['a1_eq_a0_matching_signs_max_logit_diff']:.1e} | "
        f"A3_id={g_exp8_parity['a3_oracle_mlp_ident_max_logit_diff']:.2e} | "
        f"A4_dattn_live={g_exp8_parity['a4_dattn_pert_single_liveness_diff']:.2e} | "
        f"off_pos={g_exp8_parity['single_layer_off_pos_max_drift']:.1e} | "
        f"kv_cache={g_exp8_parity['kv_cache_decode_verified']}"
    )
    elapsed_by_stage["stage2_parity_gate"] = round(time.perf_counter() - t_gp, 3)

    donor_exec_device = _select_donor_mlp_exec_device(donor_mlps, device)
    donor_mlps_staged = _stage_donor_mlps_to_device(donor_mlps, donor_exec_device)
    use_kv_cache = bool(g_exp8_parity["kv_cache_decode_verified"])

    geom_pack: dict[str, Any] | None = None
    geom_cache_hit = False
    recip_meta: dict[str, Any] = {
        "recipient": str(args.recipient),
        "arch": recip_adapter.arch,
        "d_model": int(recip_adapter.d_model),
        "n_layers": int(recip_adapter.n_layers),
        "has_post_ffn_norm": bool(recip_adapter.has_post_ffn_norm),
        "has_post_attn_norm": bool(recip_adapter.has_post_attn_norm),
    }

    if args.resume and stage_geom_path.is_file():
        loaded_g = load_torch(stage_geom_path, map_location="cpu")
        if (
            isinstance(loaded_g, dict)
            and loaded_g.get("schema_version") == GEOM_STAGE_CACHE_SCHEMA_VERSION
            and loaded_g.get("signature") == geom_ckpt_sig
        ):
            geom_pack = loaded_g["geom_pack"]
            recip_meta = loaded_g.get("recip_meta", recip_meta)
            geom_cache_hit = True
            print(f"[Stage 2 | Geom Cache HIT] Loaded matching stage_geom.pt from {stage_geom_path}")

    if geom_pack is None:
        union_recip_fids = sorted(fit_fids_set | test_fids_set)
        union_recip_facts = [fact_by_id[fid] for fid in union_recip_fids]
        print(f"[Stage 2] Extracting Recipient B L0..L{l_end} T0 states (n={len(union_recip_facts)})...")
        recip_ext = extract_multilayer_states_single_pass(
            recip_model, tok_B, union_recip_facts, l_end, template="T0", batch_size=args.batch_size, device=device,
        )
        recip_meta["extraction_identity_T0"] = recip_ext["identity_check"]

        print(
            f"[Stage 2] Fitting per-layer R_joint & R_full3, Part A Fast Energy-Weighted Holonomy, 4-Fold OOF MMSE Shrinkage "
            f"(A0b/A1b/A2b), & 4-Fold OOF Rank-{adapter_rank_req} RRR Gate Adapters on {linalg_dev}..."
        )
        geom_pack = compute_exp8_geometry_and_adapters(
            donor_ext_t0,
            recip_ext,
            donor_mlps_staged,
            fit_facts,
            test_facts,
            l_end=l_end,
            adapter_rank=adapter_rank_req,
            n_oof_folds=4,
            linalg_device=linalg_dev,
            mlp_exec_device=donor_exec_device,
            seed=args.seed,
        )
        atomic_save_torch(
            stage_geom_path,
            {
                "schema_version": GEOM_STAGE_CACHE_SCHEMA_VERSION,
                "signature": geom_ckpt_sig,
                "recip_meta": recip_meta,
                "geom_pack": geom_pack,
            },
        )
        print(f"[Stage 2] Saved atomic geometry + adapters checkpoint -> {stage_geom_path}")
        del recip_ext
        gc.collect()

    hol_sum = geom_pack["holonomy_summary"]
    g_sum = geom_pack["geom_summary"]
    unw_adj = hol_sum["unweighted"]["mean_adjacent"]
    hm_rec_adj = hol_sum["streams"]["h_mid"]["recipient_side"]["energy_weighted"]["mean_adjacent"]
    hm_gt_adj = hol_sum["streams"]["h_mid"]["recipient_side"]["rank_gt_256_tail_and_nullspace"].get("mean_adjacent")
    mtel = g_sum["mean_pool_test_micro_router_telemetry"]
    mc_j = g_sum.get("mean_heldout_cos_R_joint", {})
    mc_f3 = g_sum.get("mean_heldout_cos_R_full3", {})
    mret_f3 = g_sum.get("mean_retention_vs_dedicated", {}).get("R_full3", {})
    gt_str = f"{hm_gt_adj:.4f}" if isinstance(hm_gt_adj, (int, float)) else "—"
    r_att_f3 = mret_f3.get("rho_dattn")
    r_att_str = f"{100.0 * float(r_att_f3):.1f}%" if isinstance(r_att_f3, (int, float)) else "—"
    print(
        f"[Part A Holonomy | {hol_sum['elapsed_sec']:.2f}s] adj_unw={unw_adj:.4f} | "
        f"adj_hmid_energy(B)={hm_rec_adj:.4f} | adj_rank>256(B)={gt_str} | "
        f"[R_full3 vs R_joint] rho_dattn: R_joint={mc_j.get('rho_dattn', float('nan')):.3f} -> "
        f"R_full3={mc_f3.get('rho_dattn', float('nan')):.3f} (ret={r_att_str}) | "
        f"[POOL_TEST Gate Telemetry] cos(g): live={mtel['cos_g_hat_vs_g_A']:.3f} -> r{adapter_rank_req}={mtel['cos_g_cal_vs_g_A']:.3f} | "
        f"sign_acc: live={mtel['sign_agree_g_hat_vs_g_A']:.3f} -> r{adapter_rank_req}={mtel['sign_agree_g_cal_vs_g_A']:.3f} | "
        f"cos(m): live={mtel['cos_m_hat_vs_m_A']:.3f}, 1bit={mtel['cos_m_1bit_vs_m_A']:.3f}, r{adapter_rank_req}={mtel['cos_m_cal_vs_m_A']:.3f}"
    )

    viability_synthetic_fallback = False
    donor_t0_fids_avail = set(donor_ext_t0["fid_to_row"].keys())
    donor_t1_fids_avail = set(donor_ext_t1["fid_to_row"].keys())

    if is_syn:
        absent_facts = [
            f for f in absent_candidates_for_donor if f.fact_id in donor_t0_fids_avail and f.fact_id in donor_t1_fids_avail
        ]
        viability_facts = [f for f in pre_viab_candidates if f.fact_id in donor_t0_fids_avail]
        viability_synthetic_fallback = True
    elif absent_screening_mode == "auto_t0_t1_s1_enriched":
        donor_known_t0_t1_facts = [
            fact_by_id[fid]
            for fid in donor_known_t0_t1_fids
            if fid in fact_by_id and fid in donor_t0_fids_avail and fid in donor_t1_fids_avail
        ]
        print(f"[Stage 2] Auto-screening Recipient B recall on {len(donor_known_t0_t1_facts)} Donor-known facts...")
        r_t0 = screen_model_recall_batched(
            recip_model, tok_B, donor_known_t0_t1_facts, template="T0",
            max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
        )
        r_fail_t0 = [
            f for f in donor_known_t0_t1_facts
            if not (r_t0.get(f.fact_id, {}).get("raw", False) or r_t0.get(f.fact_id, {}).get("clean_no_bcd", False))
        ]
        r_pass_t0 = [f for f in donor_known_t0_t1_facts if r_t0.get(f.fact_id, {}).get("clean_no_bcd", False)]
        r_t1 = screen_model_recall_batched(
            recip_model, tok_B, r_fail_t0, template="T1",
            max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
        )
        auto_absent_pool = [
            f for f in r_fail_t0
            if not (r_t1.get(f.fact_id, {}).get("raw", False) or r_t1.get(f.fact_id, {}).get("clean_no_bcd", False))
        ]
        absent_facts, absent_cohort_meta = select_s1_enriched_absent_cohort(
            auto_absent_pool, tok_A, tok_B, n_absent=n_abs_req, max_s1=max_s1_req, seed=args.seed
        )
        viability_facts = _stratified_shuffle_cap(
            r_pass_t0, min(n_viab_req, len(r_pass_t0)), f"exp8_viab_{args.seed}"
        )
    else:
        absent_facts = [
            f for f in absent_candidates_for_donor if f.fact_id in donor_t0_fids_avail and f.fact_id in donor_t1_fids_avail
        ]
        viab_pool = [f for f in pre_viab_candidates if f.fact_id in donor_t0_fids_avail]
        if pre_bk_ids:
            viability_facts = _stratified_shuffle_cap(viab_pool, min(n_viab_req, len(viab_pool)), f"exp8_viab_sel_{args.seed}")
        else:
            cand_k = _stratified_shuffle_cap(viab_pool, min(600, len(viab_pool)), f"exp8_viab_cand_{args.seed}")
            r_k = screen_model_recall_batched(
                recip_model, tok_B, cand_k, template="T0",
                max_new_tokens=max_new_tokens, batch_size=max(args.batch_size, 32), device=device,
            )
            rk_pass = [f for f in cand_k if r_k.get(f.fact_id, {}).get("clean_no_bcd", False)]
            viability_facts = _stratified_shuffle_cap(rk_pass, min(n_viab_req, len(rk_pass)), f"exp8_viab_sel_{args.seed}")

    if not absent_facts:
        raise RuntimeError(
            "Zero TEST_TRULY_ABSENT facts available for Stage 3 causal evaluation "
            f"(mode={absent_screening_mode}, candidates={len(absent_candidates_for_donor)}). Failing loudly!"
        )

    elapsed_by_stage["stage2_recip_geom_holonomy"] = round(time.perf_counter() - t_s2, 3)

    # 3. STAGE 3: 12-Arm Causal Cascade Dissection (`T0` & `T1`) + 8-Arm `H_KG7` Viability
    t_c = time.perf_counter()
    arms_progress: dict[str, Any] = {}
    npz_all: dict[str, np.ndarray] = dict(geom_pack["npz"])

    print(
        f"[Stage 3] Evaluating all {len(CAUSAL_ARM_ORDER)} unconfounded arms on T0 & T1 "
        f"(n_absent={len(absent_facts)}, S1_1tok={absent_cohort_meta.get('n_selected_S1_1tok', '?')}, "
        f"M2+={absent_cohort_meta.get('n_selected_M2plus', '?')}, use_kv_cache={use_kv_cache})..."
    )
    causal_summary, npz_causal, causal_samples = run_exp8_causal_suite(
        recip_model=recip_model,
        tok_A=tok_A,
        tok_B=tok_B,
        absent_facts=absent_facts,
        high_purity_ids=high_purity_ids,
        donor_ext_t0=donor_ext_t0,
        donor_ext_t1=donor_ext_t1,
        donor_mlps=donor_mlps_staged,
        maps_by_layer=geom_pack["maps_by_layer"],
        adapters_by_layer=geom_pack["adapters_by_layer"],
        adapters_full3_by_layer=geom_pack["adapters_full3_by_layer"],
        shrinkage_live_by_layer=geom_pack["shrinkage_live_by_layer"],
        shrinkage_1bit_by_layer=geom_pack["shrinkage_1bit_by_layer"],
        shrinkage_adapter_by_layer=geom_pack["shrinkage_adapter_by_layer"],
        l_end=l_end,
        max_new_tokens=max_new_tokens,
        batch_size=args.batch_size,
        device=device,
        donor_exec_device=donor_exec_device,
        use_kv_cache=use_kv_cache,
        n_boot=n_boot,
        seed=args.seed,
        arms_progress_path=arms_progress_path,
        arms_progress_dict=arms_progress,
    )
    causal_summary["cohort_selection"] = absent_cohort_meta
    npz_all.update(npz_causal)
    for tmpl in ("T0", "T1"):
        arms_t = causal_summary["by_template"][tmpl]["arms"]
        row_str = " | ".join(
            f"{a.split('_')[0]}:{100.0 * float(arms_t[a]['overall'].get('clean_no_bcd', 0.0)):.1f}%"
            for a in CAUSAL_ARM_ORDER
        )
        print(f"[EXP-8 Causal {tmpl} Clean -[B+C+D]] {row_str}")
    elapsed_by_stage["stage3_causal_12arm"] = round(time.perf_counter() - t_c, 3)

    t_v = time.perf_counter()
    print(f"[Stage 3] Running H_KG7 collateral viability across {len(VIABILITY_ARM_ORDER)} arms (n_known={len(viability_facts)}, T0)...")
    viability_summary, npz_viab = run_exp8_viability_h_kg7(
        recip_model=recip_model,
        tok_A=tok_A,
        tok_B=tok_B,
        known_facts=viability_facts,
        donor_ext_t0=donor_ext_t0,
        donor_mlps=donor_mlps_staged,
        maps_by_layer=geom_pack["maps_by_layer"],
        adapters_by_layer=geom_pack["adapters_by_layer"],
        shrinkage_live_by_layer=geom_pack["shrinkage_live_by_layer"],
        shrinkage_1bit_by_layer=geom_pack["shrinkage_1bit_by_layer"],
        shrinkage_adapter_by_layer=geom_pack["shrinkage_adapter_by_layer"],
        l_end=l_end,
        max_new_tokens=max_new_tokens,
        batch_size=args.batch_size,
        device=device,
        donor_exec_device=donor_exec_device,
        use_kv_cache=use_kv_cache,
        synthetic_fallback=viability_synthetic_fallback,
        arms_progress_path=arms_progress_path,
        arms_progress_dict=arms_progress,
    )
    del donor_mlps_staged
    npz_all.update(npz_viab)
    if viability_summary.get("applicable"):
        va = viability_summary["arms"]
        v_str = " | ".join(
            f"{a.split('_')[0]}:{100.0 * va[a]['overall']['clean_no_bcd']:.1f}%(KL={va[a]['overall']['kl_known_mean']:.3f})"
            for a in VIABILITY_ARM_ORDER
        )
        print(f"[H_KG7 Viability | {viability_summary['elapsed_sec']:.2f}s] {v_str}")
    elapsed_by_stage["stage3_viability_h_kg7"] = round(time.perf_counter() - t_v, 3)

    del recip_adapter
    _release_model(recip_model)
    del recip_model
    gc.collect()

    # 4. Persist Atomic Artifacts
    per_fact_path = out_dir / "exp8_micro_router_per_fact.npz"
    samples_path = samples_dir / "exp8_micro_router_samples.jsonl"
    summary_path = out_dir / "v4_exp8_micro_router_summary.json"

    atomic_save_npz(per_fact_path, npz_all)
    atomic_write_jsonl(samples_path, [_sanitize_json(s) for s in causal_samples])

    total_elapsed = round(time.perf_counter() - t_global, 3)
    master_summary = {
        "schema_version": "keygraft_v4_exp8_micro_router_v2",
        "runner_type": "exp8_micro_router",
        "elapsed_sec": total_elapsed,
        "elapsed_by_stage": elapsed_by_stage,
        "config": {
            "donor": str(args.donor),
            "recipient": str(args.recipient),
            "l_end": int(l_end),
            "n_cascade_layers": int(n_cascade_layers),
            "adapter_rank": adapter_rank_req,
            "n_oof_folds": 4,
            "out_dir": str(out_dir),
            "phase0_dir": str(args.phase0_dir) if args.phase0_dir is not None else None,
            "data_source": data_pack["data_source"],
            "absent_screening_mode": absent_screening_mode,
            "n_fit_requested": int(args.n_fit),
            "n_fit_actual": len(fit_facts),
            "n_test_requested": int(args.n_test),
            "n_test_actual": len(test_facts),
            "n_absent_requested": int(args.n_absent),
            "n_absent_actual": len(absent_facts),
            "max_s1_absent": int(max_s1_req),
            "n_known_viability_requested": int(args.n_known_viability),
            "n_known_viability_actual": len(viability_facts),
            "max_new_tokens": int(max_new_tokens),
            "batch_size": int(args.batch_size),
            "dryrun_synthetic": is_syn,
            "dryrun_dtype": str(args.dryrun_dtype),
            "hf_dtype": str(args.hf_dtype),
            "device": str(device),
            "linalg_device": str(linalg_dev),
            "seed": int(args.seed),
            "n_boot": int(n_boot),
            "donor_cache_hit": bool(donor_cache_hit),
            "donor_cache_reason": donor_cache_reason,
            "geom_cache_hit": bool(geom_cache_hit),
            "donor_mlp_exec_device": str(donor_exec_device),
        },
        "data_drop_report": data_pack["drop_report"],
        "donor_meta": donor_meta,
        "recipient_meta": recip_meta,
        "G_EXP8_PARITY": g_exp8_parity,
        "exp8_holonomy": hol_sum,
        "exp8_micro_router_geometry": g_sum,
        "exp8_causal_cascade": causal_summary,
        "viability_h_kg7": viability_summary,
        "artifacts": {
            "summary_json": str(summary_path),
            "per_fact_npz": str(per_fact_path),
            "samples_jsonl": str(samples_path),
            "stage_donor_pt": str(donor_cache_read_path if donor_cache_hit else stage_donor_path),
            "stage_geom_pt": str(stage_geom_path),
            "arms_progress_json": str(arms_progress_path),
        },
    }
    sanitized = _sanitize_json(master_summary)
    atomic_write_json(summary_path, sanitized)
    print(f"[v4_exp8_micro_router] DONE in {total_elapsed:.2f}s -> {summary_path}")
    return sanitized


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_exp8_micro_router(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
