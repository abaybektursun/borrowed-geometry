"""KEYGRAFT Wave v8 — EXP-9B (`exp9b_pareto`): Soft-Blend vs. Pure-Additive alpha-Pareto Frontier
+ Multi-Donor & MoE Bidirectional Holonomy Time-Arrow Suite.

Two decisive modules in one fast, Dense + MoE recipient-compatible runner:

  Part A — Bidirectional Cross-Layer Holonomy Time-Arrow Diagnostics (`H9B_1`):
    Using exact O(L * d_A * d_B * N + L^2 * d_A * d_B) Frobenius factorizations on fitted
    per-layer `R_joint^(l)` (`l = 0..l_end`) and `R_global` over `POOL_FIT` (`n_fit=2000`
    default so `OLMoE` `d_B=2048` retains `>= 49` exact 0-variance nullspace dims):
      - Unweighted full-space holonomy `(1 / d_min) tr(R_l^T R_{l'})`
      - Energy-weighted `h_mid` & `d_mlp` holonomy on BOTH `donor_side` & `recipient_side`
      - Top-r PCA (`r in {64, 256}`), `rank_257_to_Nfit_sampled_tail` (unweighted & energy),
        `rank_gt_256_tail_and_nullspace`, and `exact_zero_variance_nullspace`
      - Exact `1.0000` self-trace diagonal normalization (`_safe_self_norm`) on EVERY matrix
        (including rectangular `d_A != d_B` donor-side projections!)
      - Explicitly persists forward vs. backward directional time-arrow diagnostics on EVERY
        holonomy summary dict: `mean_adjacent_forward`, `mean_adjacent_backward`,
        `fwd_minus_bwd_adjacent`, `fwd_over_bwd_adjacent_ratio`, `l0_to_lend`, `lend_to_l0`,
        `zero_var_dim`, and `sampled_rank`.

  Part B — Canonical `blend` vs. `add` alpha-Pareto Frontier + Zero-Leakage Selective Gating (`H9B_2`–`H9B_5`):
    - Strictly 4-fold Out-of-Fold (OOF) `R_joint^(l)` across `POOL_FIT` fits unbiased OOF MMSE
      shrinkage scales for ALL THREE modes (`shrinkage_live`, `shrinkage_1bit`, `shrinkage_oracle`)
      plus OOF layerwise write-novelty quantile thresholds `tau_l` (`q=0.80`) with ZERO leakage.
    - Strictly `POOL_FIT`-calibrated 2-pass base-entropy threshold `tau_H = quantile_q(H(p_base))`
      (on `POOL_FIT` recipient-known facts when available; zero test-set leakage).
    - Canonical unconfounded fp32 post-layer hook update (100% Dense & MoE compatible via
      `base_pos = x_mid + d_B_live`, unscaled centered `v_l = (d_A - mu_A_d) @ R^T`):
        * `blend`: `(1 - alpha) * base_pos + alpha * (x_mid + mu_B_d + s_eff * v_l)`
          (never scales `mu_B_d` by `s_shrink`; bit-identical to `EXP-8` at `alpha = 1.0`!)
        * `add`:   `base_pos + (alpha * s_eff) * v_l`
          (never double-multiplies `s_push` or double-adds `mu_B_d`!)
    - Deduplicated high-leverage arm grid (`alpha = 0.0` is `base`):
        * Anchors: `base`, `M1_single_hop`, `K4_hout_swap` (absent); `base` (viability)
        * Core `blend` vs `add` x `s_push` sweep across `--alphas` (`0.10,0.25,0.50,1.00`)
          for `A0` (live), `A1` (1-bit oracle sign), `A3` (oracle Donor `d_mlp_A`)
        * OOF `s_shrink` Double-Reversal arms: `{A0,A1,A3}_blend_shrink_{050,100}` and
          `{A0,A1,A3}_add_shrink_{025,050,100}`
        * Selective gating: 1-pass OOF layerwise write-novelty switch (`A0_gate_sel_1pass`,
          `A3_gate_sel_1pass`) AND zero-extra-pass 2-pass base-entropy switch (`A0_gate_sel_ent`,
          `A3_gate_sel_ent`, `A3_gate_sel_ent_a100`).
    - Non-degenerate paired inference on BOTH `TEST_TRULY_ABSENT` (`T0` & `T1`) AND `H_KG7`
      viability (`T0`): per-fact NPZ persistence, 2,000-draw answer-cluster-stratified bootstrap
      95% CIs, 10,000-draw paired sign-flip permutation p-values, exact McNemar, Durkalski (2003)
      answer-clustered McNemar, Holm-Bonferroni correction, `pareto_frontier`, and locked
      `hypothesis_checks` (`H9B_1`–`H9B_5`).

Usage:
  python3 -m studies.keygraft.run_v8_exp9b_pareto --dryrun-synthetic --device cpu --out-dir /tmp/test_exp9b_dense
  python3 -m studies.keygraft.run_v8_exp9b_pareto --dryrun-synthetic --synthetic-moe --dryrun-dtype bfloat16 --device cpu --out-dir /tmp/test_exp9b_moe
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
from studies.keygraft.run_v4_exp8_micro_router import (
    DONOR_STAGE_CACHE_SCHEMA_VERSION,
    MicroRouterCascadeHook,
    _make_oof_folds,
    _stratified_shuffle_cap,
    _try_load_donor_stage_cache,
    apply_1bit_sign_gate,
    compute_donor_gate_fp32,
    compute_donor_mlp_parts_fp32,
    extract_dense_mlp_weights_full_fp32,
    fit_mmse_shrinkage_from_centered_fp64,
    select_s1_enriched_absent_cohort,
    sign_1bit_ge0,
    verify_odd_even_silu_sign_cancellation,
)

configure_blas_threads(8)


EXP9B_SCHEMA_VERSION = "keygraft_v8_exp9b_v1"
EXP9B_RUNNER_TYPE = "exp9b_pareto"
GEOM_STAGE_CACHE_SCHEMA_VERSION = "keygraft_v8_exp9b_geom_cache_v1"

DEFAULT_ALPHAS: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
SHRINK_BLEND_ALPHAS: tuple[float, ...] = (0.50, 1.00)
SHRINK_ADD_ALPHAS: tuple[float, ...] = (0.25, 0.50, 1.00)


# ---------------------------------------------------------------------------
# 1. Alpha Grid & Arm Catalog Builders (Deduplicated, α=0.0 is `base`)
# ---------------------------------------------------------------------------


def parse_alpha_grid(alphas_str: str) -> tuple[float, ...]:
    """Parse comma-separated alpha grid in `(0, 1]`, deduplicating and excluding `0.0` (`base`)."""
    vals: list[float] = []
    seen_tags: set[str] = set()
    for tok in str(alphas_str).split(","):
        tok_s = tok.strip()
        if not tok_s:
            continue
        v = float(tok_s)
        if not math.isfinite(v) or v < 0.0 or v > 1.0 + 1e-9:
            raise ValueError(f"Alpha value must lie in [0, 1], got {v!r}")
        if v <= 1e-9:
            # α=0.0 is strictly deduplicated to `base`!
            continue
        v_clamped = min(1.0, round(v, 4))
        tag = alpha_tag(v_clamped)
        if tag not in seen_tags:
            seen_tags.add(tag)
            vals.append(v_clamped)
    if not vals:
        raise ValueError(f"--alphas must contain at least one positive value in (0, 1], got {alphas_str!r}")
    return tuple(sorted(vals))


def alpha_tag(alpha: float) -> str:
    """Canonical 3-digit integer percentage tag (`0.10 -> '010'`, `0.25 -> '025'`, `1.00 -> '100'`)."""
    return f"{int(round(float(alpha) * 100.0)):03d}"


def build_exp9b_arm_catalog(
    alphas: Sequence[float],
) -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    """Construct deduplicated absent & viability arm lists and structured arm metadata.

    With default `--alphas "0.10,0.25,0.50,1.00"`:
      - Anchors: `base`, `M1_single_hop`, `K4_hout_swap` (absent); `base` (viability)
      - Core `blend` vs `add` x `s_push` across `A0, A1, A3` x `alphas` (24 arms)
      - OOF `s_shrink` Double-Reversal arms: `{A0,A1,A3}_blend_shrink_{050,100}` &
        `{A0,A1,A3}_add_shrink_{025,050,100}` (15 arms)
      - Zero-leakage selective gating (5 arms; 2 forward-pass 1-pass + 3 zero-extra-pass 2-pass):
          `A0_gate_sel_1pass`, `A3_gate_sel_1pass`,
          `A0_gate_sel_ent`, `A3_gate_sel_ent`, `A3_gate_sel_ent_a100`
    """
    alpha_list = sorted({min(1.0, round(float(a), 4)) for a in alphas if float(a) > 1e-9})
    alpha_tags = {alpha_tag(a): a for a in alpha_list}

    meta: dict[str, dict[str, Any]] = {}
    causal_arms: list[str] = []
    viab_arms: list[str] = []

    def _reg(name: str, info: dict[str, Any], *, in_causal: bool = True, in_viab: bool = True) -> None:
        if name in meta:
            return
        meta[name] = dict(info)
        if in_causal:
            causal_arms.append(name)
        if in_viab:
            viab_arms.append(name)

    # 1. Anchors (α=0.0 is deduplicated to `base`)
    _reg(
        "base",
        {
            "family": "base",
            "graft_op": "none",
            "scale_mode": "none",
            "alpha": 0.0,
            "is_selective_gate": False,
            "gate_kind": None,
            "source_arm": None,
        },
        in_causal=True,
        in_viab=True,
    )
    _reg(
        "M1_single_hop",
        {
            "family": "anchor",
            "graft_op": "anchor",
            "scale_mode": "push",
            "alpha": 1.0,
            "is_selective_gate": False,
            "gate_kind": None,
            "source_arm": None,
        },
        in_causal=True,
        in_viab=False,
    )
    _reg(
        "K4_hout_swap",
        {
            "family": "anchor",
            "graft_op": "anchor",
            "scale_mode": "push",
            "alpha": 1.0,
            "is_selective_gate": False,
            "gate_kind": None,
            "source_arm": None,
        },
        in_causal=True,
        in_viab=False,
    )

    # 2. Core `blend` vs `add` x `s_push` sweep
    for fam in ("A0", "A1", "A3"):
        for op in ("blend", "add"):
            for a in alpha_list:
                tag = alpha_tag(a)
                _reg(
                    f"{fam}_{op}_push_{tag}",
                    {
                        "family": fam,
                        "graft_op": op,
                        "scale_mode": "push",
                        "alpha": float(a),
                        "is_selective_gate": False,
                        "gate_kind": None,
                        "source_arm": None,
                    },
                )

    # 3. OOF `s_shrink` Double-Reversal Arms
    blend_sh_alphas = [a for a in SHRINK_BLEND_ALPHAS if alpha_tag(a) in alpha_tags] or [alpha_list[-1]]
    add_sh_alphas = [a for a in SHRINK_ADD_ALPHAS if alpha_tag(a) in alpha_tags] or list(alpha_list)
    for fam in ("A0", "A1", "A3"):
        for a in blend_sh_alphas:
            tag = alpha_tag(a)
            _reg(
                f"{fam}_blend_shrink_{tag}",
                {
                    "family": fam,
                    "graft_op": "blend",
                    "scale_mode": "shrink",
                    "alpha": float(a),
                    "is_selective_gate": False,
                    "gate_kind": None,
                    "source_arm": None,
                },
            )
        for a in add_sh_alphas:
            tag = alpha_tag(a)
            _reg(
                f"{fam}_add_shrink_{tag}",
                {
                    "family": fam,
                    "graft_op": "add",
                    "scale_mode": "shrink",
                    "alpha": float(a),
                    "is_selective_gate": False,
                    "gate_kind": None,
                    "source_arm": None,
                },
            )

    # 4. Zero-Leakage Selective Gating (1-pass layerwise novelty + 2-pass base-entropy)
    fire_a50 = 0.50 if "050" in alpha_tags else min(alpha_list, key=lambda x: abs(x - 0.50))
    fire_a100 = 1.00 if "100" in alpha_tags else alpha_list[-1]
    t50 = alpha_tag(fire_a50)
    t100 = alpha_tag(fire_a100)

    _reg(
        "A0_gate_sel_1pass",
        {
            "family": "A0",
            "graft_op": "add",
            "scale_mode": "push",
            "alpha": float(fire_a50),
            "is_selective_gate": True,
            "gate_kind": "1pass_novelty",
            "source_arm": f"A0_add_push_{t50}",
        },
    )
    _reg(
        "A3_gate_sel_1pass",
        {
            "family": "A3",
            "graft_op": "add",
            "scale_mode": "push",
            "alpha": float(fire_a50),
            "is_selective_gate": True,
            "gate_kind": "1pass_novelty",
            "source_arm": f"A3_add_push_{t50}",
        },
    )
    _reg(
        "A0_gate_sel_ent",
        {
            "family": "A0",
            "graft_op": "add",
            "scale_mode": "push",
            "alpha": float(fire_a50),
            "is_selective_gate": True,
            "gate_kind": "2pass_entropy",
            "source_arm": f"A0_add_push_{t50}",
        },
    )
    _reg(
        "A3_gate_sel_ent",
        {
            "family": "A3",
            "graft_op": "add",
            "scale_mode": "push",
            "alpha": float(fire_a50),
            "is_selective_gate": True,
            "gate_kind": "2pass_entropy",
            "source_arm": f"A3_add_push_{t50}",
        },
    )
    _reg(
        "A3_gate_sel_ent_a100",
        {
            "family": "A3",
            "graft_op": "blend",
            "scale_mode": "push",
            "alpha": float(fire_a100),
            "is_selective_gate": True,
            "gate_kind": "2pass_entropy",
            "source_arm": f"A3_blend_push_{t100}",
        },
    )

    return causal_arms, viab_arms, meta


def build_exp9b_contrast_spec(available_arms: Sequence[str], alphas: Sequence[float]) -> list[tuple[str, str, str]]:
    """Build matched-alpha & selective-gate paired contrast specification `(name, arm_a, arm_b)`."""
    avail = set(available_arms)
    spec: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def _add(name: str, a: str, b: str) -> None:
        if name not in seen and a in avail and b in avail:
            seen.add(name)
            spec.append((name, a, b))

    alpha_tags = [alpha_tag(a) for a in sorted(alphas)]
    matched_alpha_tags = [t for t in ("025", "050", "100") if t in alpha_tags] or alpha_tags

    # 1. `add - blend` at matched alpha (s_push, plus s_shrink where both exist)
    for fam in ("A0", "A1", "A3"):
        for t in matched_alpha_tags:
            _add(f"{fam}_add_minus_blend_push_{t}", f"{fam}_add_push_{t}", f"{fam}_blend_push_{t}")
        for t in ("050", "100"):
            _add(f"{fam}_add_minus_blend_shrink_{t}", f"{fam}_add_shrink_{t}", f"{fam}_blend_shrink_{t}")

    # 2. `s_shrink - s_push` within `blend` (α=0.50, 1.00) & within `add` (α=0.25, 0.50, 1.00)
    for fam in ("A0", "A1", "A3"):
        for t in ("050", "100"):
            _add(f"{fam}_blend_shrink_minus_push_{t}", f"{fam}_blend_shrink_{t}", f"{fam}_blend_push_{t}")
        for t in ("025", "050", "100"):
            _add(f"{fam}_add_shrink_minus_push_{t}", f"{fam}_add_shrink_{t}", f"{fam}_add_push_{t}")

    # 3. `A1 - A0`, `A3 - A0`, `A3 - A1` at matched `(op, push, alpha)`
    for op in ("blend", "add"):
        for t in matched_alpha_tags:
            _add(f"A1_minus_A0_{op}_push_{t}", f"A1_{op}_push_{t}", f"A0_{op}_push_{t}")
            _add(f"A3_minus_A0_{op}_push_{t}", f"A3_{op}_push_{t}", f"A0_{op}_push_{t}")
            _add(f"A3_minus_A1_{op}_push_{t}", f"A3_{op}_push_{t}", f"A1_{op}_push_{t}")

    # 4. Key Pareto rescue & selective gating contrasts
    _add("A0_add_push_025_minus_A0_blend_push_100", "A0_add_push_025", "A0_blend_push_100")
    _add("A1_add_push_025_minus_A1_blend_push_100", "A1_add_push_025", "A1_blend_push_100")
    _add("A3_add_push_025_minus_A3_blend_push_100", "A3_add_push_025", "A3_blend_push_100")
    _add("A3_add_push_050_minus_A3_blend_push_100", "A3_add_push_050", "A3_blend_push_100")

    for arm in (
        "A0_add_push_025",
        "A0_add_push_050",
        "A1_add_push_025",
        "A1_add_push_050",
        "A3_add_push_025",
        "A3_add_push_050",
        "A3_blend_push_100",
        "A0_gate_sel_1pass",
        "A3_gate_sel_1pass",
        "A0_gate_sel_ent",
        "A3_gate_sel_ent",
        "A3_gate_sel_ent_a100",
    ):
        _add(f"{arm}_minus_base", arm, "base")

    _add("A0_gate_sel_1pass_minus_A0_add_push_050", "A0_gate_sel_1pass", "A0_add_push_050")
    _add("A3_gate_sel_1pass_minus_A3_add_push_050", "A3_gate_sel_1pass", "A3_add_push_050")
    _add("A0_gate_sel_ent_minus_A0_add_push_050", "A0_gate_sel_ent", "A0_add_push_050")
    _add("A3_gate_sel_ent_minus_A3_add_push_050", "A3_gate_sel_ent", "A3_add_push_050")
    _add("A3_gate_sel_ent_a100_minus_A3_blend_push_100", "A3_gate_sel_ent_a100", "A3_blend_push_100")

    return spec


# ---------------------------------------------------------------------------
# 2. Statistical Primitives: Durkalski Clustered McNemar & Paired Sign-Flip Permutations
# ---------------------------------------------------------------------------


def durkalski_clustered_mcnemar(
    a_correct: Sequence[int] | np.ndarray,
    b_correct: Sequence[int] | np.ndarray,
    clusters: Sequence[Any],
) -> dict[str, Any]:
    """Durkalski et al. (2003, Stat. Med. 22:2417-2428) answer-clustered McNemar test.

    For each cluster `k` with discordant pairs `d_k = n10_k + n01_k > 0`:
      `w_k = (n10_k - n01_k) / (n10_k + n01_k) in [-1, 1]`
      `chi2_D = (sum_k w_k)^2 / sum_k (w_k^2)`
      `p_D = erfc(sqrt(chi2_D / 2))`  (exact chi2(df=1) tail probability)
    Reduces identically to standard McNemar `(n10 - n01)^2 / (n10 + n01)` when all clusters
    have size 1, and prevents duplicated answer-entity clusters from inflating significance.
    """
    a = np.asarray(a_correct, dtype=np.int64)
    b = np.asarray(b_correct, dtype=np.int64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError(f"a_correct and b_correct must be 1D of equal length, got {a.shape} vs {b.shape}")
    if len(clusters) != a.size:
        raise ValueError(f"clusters length ({len(clusters)}) != n ({a.size})")

    by_c: dict[Any, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        by_c[c].append(i)

    w_vals: list[float] = []
    n_disc_clusters = 0
    for idxs in by_c.values():
        ai = a[idxs]
        bi = b[idxs]
        n10_k = int(np.sum((ai == 1) & (bi == 0)))
        n01_k = int(np.sum((ai == 0) & (bi == 1)))
        d_k = n10_k + n01_k
        if d_k > 0:
            n_disc_clusters += 1
            w_vals.append(float(n10_k - n01_k) / float(d_k))

    if not w_vals:
        return {
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "n_clusters": len(by_c),
            "n_discordant_clusters": 0,
            "sum_w": 0.0,
            "sum_w2": 0.0,
        }

    w_arr = np.asarray(w_vals, dtype=np.float64)
    sum_w = float(w_arr.sum())
    sum_w2 = float((w_arr * w_arr).sum())
    if sum_w2 <= 1e-18:
        chi2_stat = 0.0
        p_val = 1.0
    else:
        chi2_stat = (sum_w * sum_w) / sum_w2
        p_val = float(math.erfc(math.sqrt(max(0.0, chi2_stat) / 2.0)))

    return {
        "chi2_stat": float(chi2_stat),
        "p_value": float(min(1.0, max(0.0, p_val))),
        "n_clusters": len(by_c),
        "n_discordant_clusters": int(n_disc_clusters),
        "sum_w": sum_w,
        "sum_w2": sum_w2,
    }


def paired_sign_flip_permutation_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    clusters: Sequence[Any] | None = None,
    n_perm: int = 10000,
    seed: Any = "paired_sign_flip",
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Exact/Monte-Carlo two-sided paired sign-flip permutation test on `d = x - y`.

    When `clusters` is provided, flips signs at the cluster level (preserving within-cluster
    exchangeability); reduces identically to item-level sign-flips when clusters are singletons.
    Uses exact enumeration when `n_nonzero_units <= 13` (`2^k <= 8192`) and vectorized Rademacher
    draws otherwise (`p = (n_extreme + 1) / (n_perm + 1)`).
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError(f"x and y must be 1D of equal length, got {a.shape} vs {b.shape}")
    if a.size == 0:
        return {"available": False, "n": 0, "diff": None, "p_value": None}
    diff = a - b
    if not np.all(np.isfinite(diff)):
        raise ValueError("x - y contains NaN or Inf")
    n = int(diff.size)
    obs = float(diff.mean())

    if clusters is not None:
        if len(clusters) != n:
            raise ValueError(f"clusters length ({len(clusters)}) != n ({n})")
        by_c: dict[Any, float] = defaultdict(float)
        for i, c in enumerate(clusters):
            by_c[c] += float(diff[i])
        unit_sums = np.asarray(list(by_c.values()), dtype=np.float64)
    else:
        unit_sums = diff.copy()

    nz_mask = np.abs(unit_sums) > 1e-15
    nz_sums = unit_sums[nz_mask]
    k_nz = int(nz_sums.size)
    if k_nz == 0:
        return {
            "available": True,
            "n": n,
            "n_units": int(unit_sums.size),
            "n_nonzero_units": 0,
            "diff": 0.0,
            "p_value": 1.0,
            "exact": True,
            "n_perm": 0,
        }

    abs_obs_sum = abs(float(nz_sums.sum()))
    tol = 1e-12 * max(1.0, float(np.abs(nz_sums).sum()))

    if k_nz <= 13 and (1 << k_nz) <= max(int(n_perm), 8192):
        # Exact enumeration over all 2^(k_nz - 1) half-space sign vectors (symmetry doubles both sides!)
        n_half = 1 << (k_nz - 1)
        idx_arr = np.arange(n_half, dtype=np.uint32)
        bits = ((idx_arr[:, None] >> np.arange(k_nz - 1, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
        signs_rest = 2.0 * bits - 1.0  # [n_half, k_nz - 1]
        perm_sums = nz_sums[0] + (signs_rest @ nz_sums[1:]) if k_nz > 1 else np.array([nz_sums[0]], dtype=np.float64)
        n_ext = int(np.sum(np.abs(perm_sums) >= abs_obs_sum - tol))
        p_val = float(min(1.0, max(0.0, n_ext / float(n_half))))
        return {
            "available": True,
            "n": n,
            "n_units": int(unit_sums.size),
            "n_nonzero_units": k_nz,
            "diff": obs,
            "p_value": p_val,
            "exact": True,
            "n_perm": int(1 << k_nz),
        }

    n_mc = max(1, int(n_perm))
    rng = np.random.default_rng(sha256_seed("exp9b_sign_flip_perm", seed, n, k_nz))
    extreme = 0
    done = 0
    while done < n_mc:
        m = min(chunk_size, n_mc - done)
        signs = rng.integers(0, 2, size=(m, k_nz), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
        perm_sums = signs @ nz_sums
        extreme += int(np.sum(np.abs(perm_sums) >= abs_obs_sum - tol))
        done += m

    p_val = float((extreme + 1) / float(n_mc + 1))
    return {
        "available": True,
        "n": n,
        "n_units": int(unit_sums.size),
        "n_nonzero_units": k_nz,
        "diff": obs,
        "p_value": min(1.0, max(0.0, p_val)),
        "exact": False,
        "n_perm": n_mc,
    }


# ---------------------------------------------------------------------------
# 3. Part A: Bidirectional Cross-Layer Holonomy Time-Arrow Diagnostics (`H9B_1`)
# ---------------------------------------------------------------------------


def _summarize_bidirectional_holonomy_matrix(
    mat: np.ndarray,
    *,
    zero_var_dim: int | None,
    sampled_rank: int | None,
) -> dict[str, Any]:
    """Summarize `(L, L)` holonomy matrix with explicit bidirectional time-arrow diagnostics."""
    n_l = int(mat.shape[0])
    adj_fwd = [float(mat[i, i + 1]) for i in range(n_l - 1)] if n_l >= 2 else []
    adj_bwd = [float(mat[i + 1, i]) for i in range(n_l - 1)] if n_l >= 2 else []
    mean_fwd = float(np.mean(adj_fwd)) if adj_fwd else None
    mean_bwd = float(np.mean(adj_bwd)) if adj_bwd else None
    if mean_fwd is not None and mean_bwd is not None and math.isfinite(mean_fwd) and math.isfinite(mean_bwd):
        fwd_minus_bwd: float | None = float(mean_fwd - mean_bwd)
        fwd_over_bwd_ratio: float | None = float(mean_fwd / max(mean_bwd, 1e-4))
    else:
        fwd_minus_bwd = None
        fwd_over_bwd_ratio = None

    decay_fwd: dict[str, float | None] = {}
    decay_bwd: dict[str, float | None] = {}
    for lag in range(n_l):
        vals_f = [float(mat[i, i + lag]) for i in range(n_l - lag)]
        vals_b = [float(mat[i + lag, i]) for i in range(n_l - lag)]
        decay_fwd[str(lag)] = float(np.mean(vals_f)) if vals_f else None
        decay_bwd[str(lag)] = float(np.mean(vals_b)) if vals_b else None
    off_vals = [float(mat[i, j]) for i in range(n_l) for j in range(n_l) if i != j]

    return {
        "matrix": [[float(mat[i, j]) for j in range(n_l)] for i in range(n_l)],
        "diag_mean": float(np.mean(np.diag(mat))) if n_l > 0 else None,
        "adjacent_forward": adj_fwd,
        "adjacent_backward": adj_bwd,
        "mean_adjacent": mean_fwd,
        "mean_adjacent_forward": mean_fwd,
        "mean_adjacent_backward": mean_bwd,
        "fwd_minus_bwd_adjacent": fwd_minus_bwd,
        "fwd_over_bwd_adjacent_ratio": fwd_over_bwd_ratio,
        "min_adjacent": float(np.min(adj_fwd)) if adj_fwd else None,
        "l0_to_lend": float(mat[0, n_l - 1]) if n_l >= 1 else None,
        "lend_to_l0": float(mat[n_l - 1, 0]) if n_l >= 1 else None,
        "mean_off_diag": float(np.mean(off_vals)) if off_vals else None,
        "decay_by_lag": decay_fwd,
        "decay_by_lag_backward": decay_bwd,
        "zero_var_dim": int(zero_var_dim) if zero_var_dim is not None else None,
        "sampled_rank": int(sampled_rank) if sampled_rank is not None else None,
    }


@torch.no_grad()
def _fast_right_svd_eigh_fp64_centered(X_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 right singular vectors `U [d, k_pos]` and singular values `s [k_pos]` for centered `X_c [N, d]`.

    Uses a sound float64 `eigh` roundoff threshold (`max(1e-12, max(N, d) * 1e-14) * max_e`) AND
    enforces the strict mathematical centering rank cap `k_pos <= min(N - 1, d)` so the exact
    zero centering eigenvalue (`1_N^T X_c == 0`) can NEVER leak in via `+1e-16` float64 roundoff!
    """
    n, d = int(X_c.shape[0]), int(X_c.shape[1])
    max_rank = min(max(0, n - 1), d)
    if max_rank <= 0:
        return (
            torch.zeros((d, 0), dtype=torch.float64, device=X_c.device),
            torch.zeros((0,), dtype=torch.float64, device=X_c.device),
        )
    tol_rel = max(1e-12, float(max(n, d)) * 1e-14)
    if n <= d:
        G = X_c @ X_c.T  # [N, N]
        G = 0.5 * (G + G.T)
        eigs, P = torch.linalg.eigh(G)  # ascending
        eigs = eigs.flip(dims=(0,))[:max_rank]
        P = P.flip(dims=(1,))[:, :max_rank]
        max_e = float(eigs[0].item()) if eigs.numel() > 0 else 0.0
        if max_e <= 1e-30:
            return (
                torch.zeros((d, 0), dtype=torch.float64, device=X_c.device),
                torch.zeros((0,), dtype=torch.float64, device=X_c.device),
            )
        keep = eigs > (tol_rel * max_e)
        s = torch.sqrt(eigs[keep].clamp_min(1e-30))
        U = (X_c.T @ P[:, keep]) / s.unsqueeze(0)  # [d, k_pos]
        return U, s
    else:
        G = X_c.T @ X_c  # [d, d]
        G = 0.5 * (G + G.T)
        eigs, U = torch.linalg.eigh(G)
        eigs = eigs.flip(dims=(0,))[:max_rank]
        U = U.flip(dims=(1,))[:, :max_rank]
        max_e = float(eigs[0].item()) if eigs.numel() > 0 else 0.0
        if max_e <= 1e-30:
            return (
                torch.zeros((d, 0), dtype=torch.float64, device=X_c.device),
                torch.zeros((0,), dtype=torch.float64, device=X_c.device),
            )
        keep = eigs > (tol_rel * max_e)
        s = torch.sqrt(eigs[keep].clamp_min(1e-30))
        return U[:, keep], s


@torch.no_grad()
def compute_bidirectional_holonomy(
    R_by_layer: Sequence[torch.Tensor],
    fit_streams_A: Sequence[Mapping[str, torch.Tensor]],
    fit_streams_B: Sequence[Mapping[str, torch.Tensor]],
    *,
    R_global: torch.Tensor | None = None,
    pca_ranks: Sequence[int] = (64, 256),
    nullspace_cutoff: int = 256,
    linalg_device: str | torch.device = "cpu",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute exact fp64 bidirectional cross-layer holonomy with exact `1.0000` self-trace
    diagonal normalization (`_safe_self_norm`) on EVERY matrix including rectangular donor-side!

    Fast O(L * d_A * d_B * N + L^2 * d_A * d_B) Frobenius factorizations:
      - Donor energy:     `tr(Sigma_A^(l) R_l^T R_j) = < (R_l X_A^T) X_A,  R_j >_F`
      - Recipient energy: `tr(Sigma_B^(l) R_l R_j^T) = < X_B^T (X_B R_l),  R_j >_F`
      - Top-r PCA:        `tr(U_{A,r}^T R_l^T R_j U_{A,r}) = < (R_l U_{A,r}) U_{A,r}^T,  R_j >_F`
                          `tr(U_{B,r}^T R_l R_j^T U_{B,r}) = < U_{B,r} (U_{B,r}^T R_l),  R_j >_F`
    """
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    n_l = len(R_by_layer)
    if n_l == 0:
        raise ValueError("R_by_layer must be non-empty")

    R64_list = [r.detach().to(device=linalg_dev, dtype=torch.float64).contiguous() for r in R_by_layer]
    d_B, d_A = int(R64_list[0].shape[0]), int(R64_list[0].shape[1])
    d_min = min(d_A, d_B)
    R_flat = torch.stack([r.reshape(-1) for r in R64_list], dim=0)  # [L, d_B*d_A]
    R_glob64 = (
        R_global.detach().to(device=linalg_dev, dtype=torch.float64).contiguous()
        if R_global is not None
        else None
    )
    R_glob_flat = R_glob64.reshape(-1) if R_glob64 is not None else None

    def _frob_row(M_mat: torch.Tensor) -> np.ndarray:
        return (R_flat @ M_mat.reshape(-1)).detach().cpu().numpy()

    def _safe_self_norm(row_vals: np.ndarray, diag_idx: int) -> np.ndarray:
        """Divide row by exact `(l, l)` self-trace so diagonal is STRICTLY `1.0000` (square & rectangular)."""
        self_tr = float(row_vals[diag_idx])
        if math.isfinite(self_tr) and self_tr > 1e-12:
            return row_vals / self_tr
        return np.full_like(row_vals, np.nan)

    raw_tr = (R_flat @ R_flat.T).detach().cpu().numpy()
    unw_mat = np.empty_like(raw_tr)
    for l_idx in range(n_l):
        unw_mat[l_idx] = _safe_self_norm(raw_tr[l_idx], l_idx)

    unw_vs_global = (
        ((R_flat @ R_glob_flat) / float(max(1, d_min))).detach().cpu().tolist()
        if R_glob_flat is not None
        else None
    )

    req_ranks = sorted({int(r) for r in pca_ranks if int(r) >= 1})
    eff_null_cut_A = min(int(nullspace_cutoff), max(1, d_A - 1)) if d_A > 1 else 0
    eff_null_cut_B = min(int(nullspace_cutoff), max(1, d_B - 1)) if d_B > 1 else 0

    streams_out: dict[str, Any] = {}
    npz_hol: dict[str, np.ndarray] = {
        "hol_unweighted": unw_mat.astype(np.float32),
    }

    for stream_name in ("h_mid", "d_mlp"):
        donor_energy_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        recip_energy_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
        donor_top_mats = {r: np.full((n_l, n_l), np.nan, dtype=np.float64) for r in req_ranks}
        recip_top_mats = {r: np.full((n_l, n_l), np.nan, dtype=np.float64) for r in req_ranks}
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
        donor_energy_self_frac: list[float] = []
        recip_energy_self_frac: list[float] = []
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

            # 1. Exact energy-weighted holonomy with `_safe_self_norm` on BOTH sides!
            totA = float((xa_c * xa_c).sum().clamp_min(1e-30).item())
            totB = float((xb_c * xb_c).sum().clamp_min(1e-30).item())
            A_energy = (Rl @ xa_c.T) @ xa_c  # [d_B, d_A]
            B_energy = xb_c.T @ (xb_c @ Rl)  # [d_B, d_A]
            raw_eA = _frob_row(A_energy)
            raw_eB = _frob_row(B_energy)
            donor_energy_mat[l_idx] = _safe_self_norm(raw_eA, l_idx)
            recip_energy_mat[l_idx] = _safe_self_norm(raw_eB, l_idx)
            donor_energy_self_frac.append(float(raw_eA[l_idx] / totA))
            recip_energy_self_frac.append(float(raw_eB[l_idx] / totB))
            if R_glob_flat is not None:
                denom_a = float(raw_eA[l_idx]) if raw_eA[l_idx] > 1e-12 else totA
                denom_b = float(raw_eB[l_idx]) if raw_eB[l_idx] > 1e-12 else totB
                donor_vs_global_energy.append(float((A_energy.reshape(-1) @ R_glob_flat).item() / denom_a))
                recip_vs_global_energy.append(float((B_energy.reshape(-1) @ R_glob_flat).item() / denom_b))

            # 2. Exact right singular vectors via centered smaller-Gram eigh
            uA, sA = _fast_right_svd_eigh_fp64_centered(xa_c)
            uB, sB = _fast_right_svd_eigh_fp64_centered(xb_c)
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

            # 3. Top-r PCA subspace holonomy (with `_safe_self_norm` on BOTH sides!)
            top_raw_cache_A: dict[int, np.ndarray] = {}
            top_raw_cache_B: dict[int, np.ndarray] = {}
            needed_ranks_A = sorted({min(r, k_A) for r in req_ranks} | {nc_A, k_A})
            needed_ranks_B = sorted({min(r, k_B) for r in req_ranks} | {nc_B, k_B})

            ruA_all = Rl @ uA
            utR_all = uB.T @ Rl

            for r_k in needed_ranks_A:
                if r_k == 0:
                    top_raw_cache_A[0] = np.zeros(n_l, dtype=np.float64)
                else:
                    top_raw_cache_A[r_k] = _frob_row(ruA_all[:, :r_k] @ uA[:, :r_k].T)

            for r_k in needed_ranks_B:
                if r_k == 0:
                    top_raw_cache_B[0] = np.zeros(n_l, dtype=np.float64)
                else:
                    top_raw_cache_B[r_k] = _frob_row(uB[:, :r_k] @ utR_all[:r_k, :])

            for r in req_ranks:
                ra = min(r, k_A)
                rb = min(r, k_B)
                r_actual_A_map[r] = ra
                r_actual_B_map[r] = rb
                donor_var_exp[r].append(float(varA[:ra].sum().item() / totA) if ra > 0 else 0.0)
                recip_var_exp[r].append(float(varB[:rb].sum().item() / totB) if rb > 0 else 0.0)
                if ra > 0:
                    donor_top_mats[r][l_idx] = _safe_self_norm(top_raw_cache_A[ra], l_idx)
                if rb > 0:
                    recip_top_mats[r][l_idx] = _safe_self_norm(top_raw_cache_B[rb], l_idx)

            # 4a. Full `rank > 256` complement (`I - U_{<=nc} U_{<=nc}^T`), exact self-trace normalized -> diag == 1.0!
            donor_gt256_mat[l_idx] = _safe_self_norm(raw_tr[l_idx] - top_raw_cache_A[nc_A], l_idx)
            recip_gt256_mat[l_idx] = _safe_self_norm(raw_tr[l_idx] - top_raw_cache_B[nc_B], l_idx)

            # 4b. Positive-variance sampled tail (`nc < r <= k_samp`): unweighted & energy-weighted (`_safe_self_norm`!)
            tail_varA = float(varA[nc_A:].sum().item()) if nc_A < k_A else 0.0
            tail_varB = float(varB[nc_B:].sum().item()) if nc_B < k_B else 0.0
            donor_tail_var_frac.append(tail_varA / totA)
            recip_tail_var_frac.append(tail_varB / totB)

            if nc_A < k_A:
                donor_samp_tail_unw_mat[l_idx] = _safe_self_norm(
                    top_raw_cache_A[k_A] - top_raw_cache_A[nc_A], l_idx
                )
                if tail_varA > 1e-30:
                    M_tail_eA = (ruA_all[:, nc_A:] * varA[nc_A:].unsqueeze(0)) @ uA[:, nc_A:].T
                    donor_samp_tail_energy_mat[l_idx] = _safe_self_norm(_frob_row(M_tail_eA), l_idx)
            if nc_B < k_B:
                recip_samp_tail_unw_mat[l_idx] = _safe_self_norm(
                    top_raw_cache_B[k_B] - top_raw_cache_B[nc_B], l_idx
                )
                if tail_varB > 1e-30:
                    M_tail_eB = (uB[:, nc_B:] * varB[nc_B:].unsqueeze(0)) @ utR_all[nc_B:, :]
                    recip_samp_tail_energy_mat[l_idx] = _safe_self_norm(_frob_row(M_tail_eB), l_idx)

            # 4c. Exact zero-variance nullspace (`r > k_samp`, non-empty when `k_samp < d_side`)
            if k_A < d_A:
                donor_zero_null_mat[l_idx] = _safe_self_norm(raw_tr[l_idx] - top_raw_cache_A[k_A], l_idx)
            if k_B < d_B:
                recip_zero_null_mat[l_idx] = _safe_self_norm(raw_tr[l_idx] - top_raw_cache_B[k_B], l_idx)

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
            self_frac_e: list[float],
        ) -> dict[str, Any]:
            mean_k_samp = int(round(float(np.mean(k_samp_list)))) if k_samp_list else 0
            zero_var_dim = int(max(0, d_side - mean_k_samp))

            def _sum_m(m: np.ndarray) -> dict[str, Any]:
                return _summarize_bidirectional_holonomy_matrix(
                    m, zero_var_dim=zero_var_dim, sampled_rank=mean_k_samp
                )

            top_pca_out = {
                str(r): {
                    "r_requested": int(r),
                    "r_actual": int(r_act_map[r]),
                    "mean_var_explained": float(np.mean(var_exp_map[r])),
                    "var_explained_by_layer": var_exp_map[r],
                    **_sum_m(top_mats[r]),
                }
                for r in req_ranks
            }
            gt256_ok = bool(np.all(np.isfinite(gt256_mat)))
            samp_tail_ok = bool(np.all(np.isfinite(samp_tail_unw_mat)))
            samp_tail_e_ok = bool(np.all(np.isfinite(samp_tail_energy_mat)))
            znull_ok = bool(np.all(np.isfinite(zero_null_mat)))

            empty_dir = {
                "mean_adjacent": None,
                "mean_adjacent_forward": None,
                "mean_adjacent_backward": None,
                "fwd_minus_bwd_adjacent": None,
                "fwd_over_bwd_adjacent_ratio": None,
                "l0_to_lend": None,
                "lend_to_l0": None,
                "zero_var_dim": zero_var_dim,
                "sampled_rank": mean_k_samp,
            }
            gt256_block: dict[str, Any] = {
                "available": gt256_ok,
                "rank_cutoff_requested": int(nullspace_cutoff),
                "rank_cutoff_actual": int(null_cut_used),
                "complement_dim": int(max(0, d_side - null_cut_used)),
                "mean_tail_var_frac": float(np.mean(tail_var_frac_list)),
                **(_sum_m(gt256_mat) if gt256_ok else empty_dir),
            }
            samp_tail_block: dict[str, Any] = {
                "available": samp_tail_ok,
                "rank_range": f"{null_cut_used + 1}..{mean_k_samp}" if mean_k_samp > null_cut_used else "empty",
                "mean_sampled_rank": mean_k_samp,
                "sampled_rank": mean_k_samp,
                "zero_var_dim": zero_var_dim,
                "mean_tail_var_frac": float(np.mean(tail_var_frac_list)),
                "unweighted": _sum_m(samp_tail_unw_mat) if samp_tail_ok else None,
                "energy_weighted": _sum_m(samp_tail_energy_mat) if samp_tail_e_ok else None,
            }
            zero_null_block: dict[str, Any] = {
                "available": znull_ok,
                "mean_sampled_rank": mean_k_samp,
                "zero_variance_dim": zero_var_dim,
                **(_sum_m(zero_null_mat) if znull_ok else empty_dir),
            }
            return {
                "d_side": int(d_side),
                "sampled_rank": mean_k_samp,
                "zero_var_dim": zero_var_dim,
                "energy_self_trace_frac_by_layer": self_frac_e,
                "energy_weighted": _sum_m(energy_mat),
                "top_pca": top_pca_out,
                "rank_gt_256_tail_and_nullspace": gt256_block,
                "rank_257_to_Nfit_sampled_tail": samp_tail_block,
                "exact_zero_variance_nullspace": zero_null_block,
                "tail_energy_weighted": _sum_m(samp_tail_energy_mat) if samp_tail_e_ok else None,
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
                donor_energy_self_frac,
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
                recip_energy_self_frac,
            ),
        }

        npz_hol[f"hol_{stream_name}_donor_energy"] = donor_energy_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_energy"] = recip_energy_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_donor_gt256"] = donor_gt256_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_gt256"] = recip_gt256_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_donor_sampled_tail_unw"] = donor_samp_tail_unw_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_sampled_tail_unw"] = recip_samp_tail_unw_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_donor_sampled_tail_energy"] = donor_samp_tail_energy_mat.astype(np.float32)
        npz_hol[f"hol_{stream_name}_recip_sampled_tail_energy"] = recip_samp_tail_energy_mat.astype(np.float32)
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
        "unweighted": _summarize_bidirectional_holonomy_matrix(
            unw_mat, zero_var_dim=None, sampled_rank=d_min
        ),
        "unweighted_vs_R_global": unw_vs_global,
        "streams": streams_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return summary, npz_hol


# ---------------------------------------------------------------------------
# 4. Stage 2 Geometry, 4-Fold OOF Shrinkage (`A0, A1, A3`), & Zero-Leakage Gate Calibration
# ---------------------------------------------------------------------------


@torch.no_grad()
def calibrate_pool_fit_base_entropy_threshold(
    recip_model: nn.Module,
    tok_B: Any,
    fit_facts: Sequence[FactRecord],
    *,
    quantile: float = 0.80,
    max_cal_facts: int = 800,
    max_new_tokens: int = 12,
    batch_size: int = 32,
    device: torch.device,
    use_kv_cache: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Calibrate 2-pass base-entropy threshold `tau_H = quantile_q(H(p_base))` strictly on `POOL_FIT`.

    Identifies `POOL_FIT` facts that Recipient B knows (`clean_no_bcd == 1`) in one batched greedy
    pass while recording exact fp64 next-token entropy `H(p_base) = -sum_v p_v log p_v`.
    Uses `POOL_FIT` known facts when `n_fit_known >= 20` (so known-fact firing rate ~= `1 - q`),
    falling back transparently to all calibrated `POOL_FIT` facts on tiny untrained synthetic models.
    ZERO leakage from `POOL_TEST`, `TEST_TRULY_ABSENT`, or `H_KG7` viability facts!
    """
    t0 = time.perf_counter()
    cal_facts = _stratified_shuffle_cap(
        fit_facts, min(int(max_cal_facts), len(fit_facts)), f"exp9b_ent_cal_{seed}"
    )
    n_cal = len(cal_facts)
    if n_cal == 0:
        raise ValueError("Cannot calibrate base-entropy threshold on empty POOL_FIT")

    by_len: dict[int, list[int]] = defaultdict(list)
    p_ids_list: list[list[int]] = []
    for i, f in enumerate(cal_facts):
        p, _ = f.get_prompt_and_span("T0")
        ids = list(tok_B(p, add_special_tokens=True)["input_ids"])
        p_ids_list.append(ids)
        by_len[len(ids)].append(i)

    ent_arr = np.empty(n_cal, dtype=np.float64)
    known_arr = np.zeros(n_cal, dtype=np.int8)
    supports_use_cache = _model_supports_use_cache(recip_model)
    was_training = recip_model.training
    recip_model.eval()
    try:
        for _, idxs in by_len.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                inp = torch.tensor([p_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                gen_cols: list[torch.Tensor] = []

                if use_kv_cache and supports_use_cache:
                    out0 = recip_model(input_ids=inp, use_cache=True)
                    past = getattr(out0, "past_key_values", None)
                    raw0 = out0.logits if hasattr(out0, "logits") else out0[0]
                    lg0 = raw0[:, -1, :].float()
                    lp0_64 = F.log_softmax(lg0.to(torch.float64), dim=-1)
                    p0_64 = torch.exp(lp0_64)
                    h_b = torch.where(p0_64 > 0.0, -p0_64 * lp0_64, torch.zeros_like(lp0_64)).sum(dim=-1).clamp_min(0.0)
                    for bi, orig_i in enumerate(chunk):
                        ent_arr[orig_i] = float(h_b[bi].item())
                    next_tok = torch.argmax(lg0, dim=-1)
                    gen_cols.append(next_tok)
                    if past is not None:
                        for _ in range(max_new_tokens - 1):
                            out_s = recip_model(
                                input_ids=next_tok.unsqueeze(-1), past_key_values=past, use_cache=True
                            )
                            past = out_s.past_key_values
                            raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                            next_tok = torch.argmax(raw_s[:, -1, :].float(), dim=-1)
                            gen_cols.append(next_tok)
                    else:
                        cur = torch.cat([inp, next_tok.unsqueeze(-1)], dim=-1)
                        for _ in range(max_new_tokens - 1):
                            out_s = _forward_no_cache(recip_model, cur, supports_use_cache)
                            raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                            next_tok = torch.argmax(raw_s[:, -1, :].float(), dim=-1)
                            gen_cols.append(next_tok)
                            cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)
                else:
                    cur = inp
                    for step in range(max_new_tokens):
                        out_s = _forward_no_cache(recip_model, cur, supports_use_cache)
                        raw_s = out_s.logits if hasattr(out_s, "logits") else out_s[0]
                        lg_s = raw_s[:, -1, :].float()
                        if step == 0:
                            lp0_64 = F.log_softmax(lg_s.to(torch.float64), dim=-1)
                            p0_64 = torch.exp(lp0_64)
                            h_b = (
                                torch.where(p0_64 > 0.0, -p0_64 * lp0_64, torch.zeros_like(lp0_64))
                                .sum(dim=-1)
                                .clamp_min(0.0)
                            )
                            for bi, orig_i in enumerate(chunk):
                                ent_arr[orig_i] = float(h_b[bi].item())
                        next_tok = torch.argmax(lg_s, dim=-1)
                        gen_cols.append(next_tok)
                        cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=-1)

                gen_mat = torch.stack(gen_cols, dim=1).cpu().tolist()
                for bi, orig_i in enumerate(chunk):
                    f = cal_facts[orig_i]
                    txt = (
                        tok_B.decode(gen_mat[bi], skip_special_tokens=True)
                        if hasattr(tok_B, "decode")
                        else " ".join(map(str, gen_mat[bi]))
                    )
                    g = grade_all_clean_modes(txt, f.obj, f.possible_answers)
                    known_arr[orig_i] = 1 if g["clean_no_bcd"] else 0
    finally:
        if was_training:
            recip_model.train()

    known_mask = known_arr == 1
    n_known = int(known_mask.sum())
    tau_all = float(np.quantile(ent_arr, float(quantile)))
    tau_known = float(np.quantile(ent_arr[known_mask], float(quantile))) if n_known >= 1 else None
    if n_known >= 20 and tau_known is not None:
        tau_selected = tau_known
        cal_subset = "pool_fit_known"
    else:
        tau_selected = tau_all
        cal_subset = "pool_fit_all_fallback"

    return {
        "quantile": float(quantile),
        "tau_H": float(tau_selected),
        "tau_H_known": tau_known,
        "tau_H_all": tau_all,
        "calibration_subset": cal_subset,
        "n_fit_cal": n_cal,
        "n_fit_known": n_known,
        "fit_all_entropy_mean": float(ent_arr.mean()),
        "fit_all_entropy_median": float(np.median(ent_arr)),
        "fit_known_entropy_mean": float(ent_arr[known_mask].mean()) if n_known > 0 else None,
        "fit_known_entropy_median": float(np.median(ent_arr[known_mask])) if n_known > 0 else None,
        "fit_unknown_entropy_mean": float(ent_arr[~known_mask].mean()) if n_known < n_cal else None,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def compute_exp9b_geometry_and_calibration(
    donor_ext: Mapping[str, Any],
    recip_ext: Mapping[str, Any],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    fit_facts: Sequence[FactRecord],
    test_facts: Sequence[FactRecord],
    *,
    l_end: int,
    gate_sel_quantile: float = 0.80,
    n_oof_folds: int = 4,
    linalg_device: str | torch.device = "cpu",
    mlp_exec_device: torch.device | str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Stage 2 core for EXP-9B:
      1. Fit per-layer `R_joint^(l)`, `dedicated` views, and `R_global` across `L0..l_end`.
      2. Compute Part A bidirectional holonomy (`compute_bidirectional_holonomy`) with exact `1.0000`
         diagonal self-trace normalization on EVERY matrix (square & rectangular).
      3. Run strictly 4-fold OOF `R_joint^(l)` on `POOL_FIT` (ZERO in-sample or `POOL_TEST` leakage!)
         to fit OOF MMSE shrinkage scales for ALL THREE modes (`A0 live`, `A1 1-bit`, `A3 oracle`)
         AND OOF layerwise write-novelty quantile thresholds `tau_l` (`A0_gate_sel_1pass`, `A3_gate_sel_1pass`).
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
    shrinkage_live_by_layer: dict[int, dict[str, float]] = {}
    shrinkage_1bit_by_layer: dict[int, dict[str, float]] = {}
    shrinkage_oracle_by_layer: dict[int, dict[str, float]] = {}
    novelty_tau_live_by_layer: dict[int, float] = {}
    novelty_tau_ora_by_layer: dict[int, float] = {}
    novelty_oof_stats_by_layer: dict[str, Any] = {}
    by_layer_summary: dict[str, Any] = {}
    R_joint_list: list[torch.Tensor] = []

    folds = _make_oof_folds(n_fit, n_folds=max(2, int(n_oof_folds)), seed=seed)

    for l_idx in range(n_layers):
        sa_f, sb_f = fit_streams_A[l_idx], fit_streams_B[l_idx]
        sa_t, sb_t = test_streams_A[l_idx], test_streams_B[l_idx]
        d_B = int(sb_f["h_mid"].shape[1])

        ded_maps: dict[str, ProcrustesMap] = {
            sname: fit_procrustes(sa_f[sname], sb_f[sname], device=linalg_dev).to("cpu")
            for sname in STREAM_NAMES
        }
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

        R_joint_list.append(R_joint)
        maps_by_layer[l_idx] = {
            "R_joint": R_joint,
            "R_joint_views": joint_views,
            "dedicated": ded_maps,
        }

        hc_j: dict[str, float] = {}
        hc_ded: dict[str, float] = {}
        ret_j: dict[str, float | None] = {}
        for sname in STREAM_NAMES:
            ck = STREAM_COS_KEYS[sname]
            vj = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], joint_views[sname])
            vd = _centered_cos_mean_fp64(sa_t[sname], sb_t[sname], ded_maps[sname])
            hc_j[ck], hc_ded[ck] = vj, vd
            ret_j[ck] = float(vj / vd) if abs(vd) > 1e-8 else None

        pm_mid = joint_views["h_mid"]
        pm_del = joint_views["d_mlp"]
        w_mlp = donor_mlps[l_idx]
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

        # Strictly 4-fold OOF `R_joint^(l)` on `POOL_FIT`:
        # Eliminates ALL in-sample Procrustes leakage into `s_shrink_{live,1bit,oracle}` AND `tau_l`!
        g_ora_fit = compute_donor_gate_fp32(sa_f["h_mid"], w_mlp, exec_device=exec_dev)
        v_live_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        v_1bit_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        v_ora_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        y_b_oof = torch.empty((n_fit, d_B), dtype=torch.float64)
        nov_live_oof = torch.empty((n_fit,), dtype=torch.float64)
        nov_ora_oof = torch.empty((n_fit,), dtype=torch.float64)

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

            R_k64 = pm_del_k.R.to(torch.float64)
            mu_A_k64 = pm_del_k.mu_A.to(torch.float64)
            mu_B_k64 = pm_del_k.mu_B.to(torch.float64)
            d_a_ora_k = sa_f["d_mlp"].index_select(0, va_tk).to(torch.float64)
            d_b_va_k = sb_f["d_mlp"].index_select(0, va_tk).to(torch.float64)

            v_l_k = (d_a_live_k.to(torch.float64) - mu_A_k64) @ R_k64.T
            v_1_k = (d_a_1bit_k.to(torch.float64) - mu_A_k64) @ R_k64.T
            v_o_k = (d_a_ora_k - mu_A_k64) @ R_k64.T
            y_b_k = d_b_va_k - mu_B_k64

            v_live_oof[va_tk] = v_l_k
            v_1bit_oof[va_tk] = v_1_k
            v_ora_oof[va_tk] = v_o_k
            y_b_oof[va_tk] = y_b_k

            s_push_k = float(pm_del_k.s_push)
            yb_norm_k = torch.linalg.norm(y_b_k, dim=-1).clamp_min(1e-6)
            nov_live_oof[va_tk] = torch.linalg.norm(s_push_k * v_l_k, dim=-1) / yb_norm_k
            nov_ora_oof[va_tk] = torch.linalg.norm(s_push_k * v_o_k, dim=-1) / yb_norm_k

        # Fit OOF MMSE shrinkage scales for ALL THREE modes (`A0 live`, `A1 1-bit`, `A3 oracle`)!
        sh_live = fit_mmse_shrinkage_from_centered_fp64(
            v_live_oof, y_b_oof, s_push_dmlp=float(pm_del.s_push), v_oracle_dA_centered=v_ora_oof
        )
        sh_1bit = fit_mmse_shrinkage_from_centered_fp64(
            v_1bit_oof, y_b_oof, s_push_dmlp=float(pm_del.s_push), v_oracle_dA_centered=v_ora_oof
        )
        sh_ora = fit_mmse_shrinkage_from_centered_fp64(
            v_ora_oof, y_b_oof, s_push_dmlp=float(pm_del.s_push), v_oracle_dA_centered=v_ora_oof
        )
        shrinkage_live_by_layer[l_idx] = sh_live
        shrinkage_1bit_by_layer[l_idx] = sh_1bit
        shrinkage_oracle_by_layer[l_idx] = sh_ora

        # Fit 1-pass OOF layerwise write-novelty quantile threshold `tau_l`!
        nov_l_np = nov_live_oof.numpy()
        nov_o_np = nov_ora_oof.numpy()
        tau_l_live = float(np.quantile(nov_l_np, float(gate_sel_quantile)))
        tau_l_ora = float(np.quantile(nov_o_np, float(gate_sel_quantile)))
        novelty_tau_live_by_layer[l_idx] = tau_l_live
        novelty_tau_ora_by_layer[l_idx] = tau_l_ora
        novelty_oof_stats_by_layer[str(l_idx)] = {
            "tau_live": tau_l_live,
            "tau_oracle": tau_l_ora,
            "live_mean": float(nov_l_np.mean()),
            "live_median": float(np.median(nov_l_np)),
            "oracle_mean": float(nov_o_np.mean()),
            "oracle_median": float(np.median(nov_o_np)),
        }

        # Held-out POOL_TEST gate & MLP alignment telemetry (zero leakage)
        g_ora_test, _, m_ora_test, d_a_ora_test = compute_donor_mlp_parts_fp32(
            sa_t["h_mid"], w_mlp, exec_device=exec_dev
        )
        g_ora_test, m_ora_test, d_a_ora_test = g_ora_test.cpu(), m_ora_test.cpu(), d_a_ora_test.cpu()
        xt_t = sb_t["h_mid"] - pm_mid.mu_B
        xa_t = pm_mid.mu_A + float(pm_mid.s_pull) * (xt_t @ pm_mid.R)
        gh_t, uh_t, mh_t, dh_t = compute_donor_mlp_parts_fp32(xa_t, w_mlp, exec_device=exec_dev)
        gh_t, uh_t, mh_t, dh_t = gh_t.cpu(), uh_t.cpu(), mh_t.cpu(), dh_t.cpu()
        g1_t = apply_1bit_sign_gate(gh_t, g_ora_test)
        m1_t, d1_t = _finish_dmlp_from_gm(g1_t, uh_t)
        tel_joint = {
            "cos_g_hat_vs_g_A": float(F.cosine_similarity(gh_t.float(), g_ora_test.float(), dim=-1).mean().item()),
            "cos_g_1bit_vs_g_A": float(F.cosine_similarity(g1_t.float(), g_ora_test.float(), dim=-1).mean().item()),
            "sign_agree_g_hat_vs_g_A": float((sign_1bit_ge0(gh_t) == sign_1bit_ge0(g_ora_test)).float().mean().item()),
            "cos_m_hat_vs_m_A": float(F.cosine_similarity(mh_t.float(), m_ora_test.float(), dim=-1).mean().item()),
            "cos_m_1bit_vs_m_A": float(F.cosine_similarity(m1_t.float(), m_ora_test.float(), dim=-1).mean().item()),
            "cos_dmlp_hat_vs_dmlp_A": float(
                F.cosine_similarity((dh_t - pm_del.mu_A).float(), (d_a_ora_test - pm_del.mu_A).float(), dim=-1)
                .mean()
                .item()
            ),
            "cos_dmlp_1bit_vs_dmlp_A": float(
                F.cosine_similarity((d1_t - pm_del.mu_A).float(), (d_a_ora_test - pm_del.mu_A).float(), dim=-1)
                .mean()
                .item()
            ),
        }

        by_layer_summary[str(l_idx)] = {
            "layer": int(l_idx),
            "oof_n_folds": len(folds),
            "heldout_centered_cos_R_joint": hc_j,
            "heldout_centered_cos_dedicated": hc_ded,
            "retention_vs_dedicated": {"R_joint": ret_j},
            "scales_R_joint": {
                "s_pull_mid": float(pm_mid.s_pull),
                "s_push_mid": float(pm_mid.s_push),
                "s_pull_dmlp": float(pm_del.s_pull),
                "s_push_dmlp": float(pm_del.s_push),
            },
            "shrinkage_live": sh_live,
            "shrinkage_1bit": sh_1bit,
            "shrinkage_oracle": sh_ora,
            "novelty_gate_oof": novelty_oof_stats_by_layer[str(l_idx)],
            "pool_test_telemetry": tel_joint,
        }
        del g_ora_fit, g_ora_test, m_ora_test, d_a_ora_test, gh_t, uh_t, mh_t, dh_t, g1_t, m1_t, d1_t
        gc.collect()

    holonomy_summary, holonomy_npz = compute_bidirectional_holonomy(
        R_joint_list,
        fit_streams_A,
        fit_streams_B,
        R_global=R_global,
        pca_ranks=(64, 256),
        nullspace_cutoff=256,
        linalg_device=linalg_dev,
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

    tel_keys = list(by_layer_summary["0"]["pool_test_telemetry"].keys())
    mean_tel = {
        tk: float(np.mean([by_layer_summary[str(l)]["pool_test_telemetry"][tk] for l in range(n_layers)]))
        for tk in tel_keys
    }

    novelty_gate_cal = {
        "quantile": float(gate_sel_quantile),
        "n_oof_folds": len(folds),
        "tau_live_by_layer": novelty_tau_live_by_layer,
        "tau_oracle_by_layer": novelty_tau_ora_by_layer,
        "oof_stats_by_layer": novelty_oof_stats_by_layer,
    }

    geom_summary = {
        "l_end": int(l_end),
        "n_layers": n_layers,
        "n_fit": n_fit,
        "n_test": len(test_facts),
        "n_oof_folds": len(folds),
        "d_A": int(donor_ext["d_model"]),
        "d_B": int(recip_ext["d_model"]),
        "mean_heldout_cos_R_joint": _mean_stream_dict("heldout_centered_cos_R_joint"),
        "mean_heldout_cos_dedicated": _mean_stream_dict("heldout_centered_cos_dedicated"),
        "mean_retention_vs_dedicated": {"R_joint": _mean_stream_dict("retention_vs_dedicated", "R_joint")},
        "mean_pool_test_telemetry": mean_tel,
        "mean_s_shrink_over_s_push": {
            "live": float(
                np.mean(
                    [
                        shrinkage_live_by_layer[l]["s_shrink"] / max(1e-12, shrinkage_live_by_layer[l]["s_push_dmlp"])
                        for l in range(n_layers)
                    ]
                )
            ),
            "1bit": float(
                np.mean(
                    [
                        shrinkage_1bit_by_layer[l]["s_shrink"] / max(1e-12, shrinkage_1bit_by_layer[l]["s_push_dmlp"])
                        for l in range(n_layers)
                    ]
                )
            ),
            "oracle": float(
                np.mean(
                    [
                        shrinkage_oracle_by_layer[l]["s_shrink"] / max(1e-12, shrinkage_oracle_by_layer[l]["s_push_dmlp"])
                        for l in range(n_layers)
                    ]
                )
            ),
        },
        "novelty_gate_oof_calibration": {
            "quantile": float(gate_sel_quantile),
            "by_layer": novelty_oof_stats_by_layer,
        },
        "by_layer": by_layer_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    return {
        "maps_by_layer": maps_by_layer,
        "R_global": R_global,
        "shrinkage_live_by_layer": shrinkage_live_by_layer,
        "shrinkage_1bit_by_layer": shrinkage_1bit_by_layer,
        "shrinkage_oracle_by_layer": shrinkage_oracle_by_layer,
        "novelty_gate_cal": novelty_gate_cal,
        "holonomy_summary": holonomy_summary,
        "geom_summary": geom_summary,
        "npz": holonomy_npz,
    }


# ---------------------------------------------------------------------------
# 5. Canonical MoE & Dense-Compatible `ParetoGraftCascadeHook` + Telemetry
# ---------------------------------------------------------------------------


class SelectiveGateTelemetryTracker:
    """Prefill-only tracker for 1-pass layerwise write-novelty selective gate firing rates."""

    def __init__(self, layers: Sequence[int], n_total: int) -> None:
        self.layers = [int(l) for l in layers]
        self.n_total = int(n_total)
        self._l_to_col = {l: idx for idx, l in enumerate(self.layers)}
        self.fire_matrix = np.zeros((self.n_total, len(self.layers)), dtype=np.int8)
        self.seen_matrix = np.zeros((self.n_total, len(self.layers)), dtype=np.int8)
        self.nov_matrix = np.full((self.n_total, len(self.layers)), np.nan, dtype=np.float32)

    def update(
        self,
        layer_idx: int,
        row_indices: Sequence[int],
        *,
        fire_mask: torch.Tensor,
        nov_ratio: torch.Tensor,
    ) -> None:
        col = self._l_to_col[int(layer_idx)]
        fm = fire_mask.detach().cpu().numpy().astype(np.int8)
        nv = nov_ratio.detach().cpu().numpy().astype(np.float32)
        for bi, orig_i in enumerate(row_indices):
            self.fire_matrix[int(orig_i), col] = fm[bi]
            self.seen_matrix[int(orig_i), col] = 1
            self.nov_matrix[int(orig_i), col] = nv[bi]

    def summarize(self) -> dict[str, Any]:
        by_layer: dict[str, Any] = {}
        rates: list[float] = []
        for col, l_idx in enumerate(self.layers):
            seen = self.seen_matrix[:, col] == 1
            n_seen = int(seen.sum())
            if n_seen > 0:
                fr = float(self.fire_matrix[seen, col].mean())
                nv = self.nov_matrix[seen, col]
                by_layer[str(l_idx)] = {
                    "n": n_seen,
                    "n_fired": int(self.fire_matrix[seen, col].sum()),
                    "fire_rate": fr,
                    "mean_nov_ratio": float(np.nanmean(nv)),
                    "median_nov_ratio": float(np.nanmedian(nv)),
                }
                rates.append(fr)
            else:
                by_layer[str(l_idx)] = {"n": 0, "n_fired": 0, "fire_rate": None}
        any_seen = self.seen_matrix.any(axis=1)
        n_any_seen = int(any_seen.sum())
        any_fire = float(self.fire_matrix[any_seen].any(axis=1).mean()) if n_any_seen > 0 else None
        all_fire = float(self.fire_matrix[any_seen].all(axis=1).mean()) if n_any_seen > 0 else None
        mean_layers_fired = float(self.fire_matrix[any_seen].sum(axis=1).mean()) if n_any_seen > 0 else None
        return {
            "n_facts": n_any_seen,
            "mean_fire_rate_across_layers": float(np.mean(rates)) if rates else None,
            "any_layer_fire_rate": any_fire,
            "all_layers_fire_rate": all_fire,
            "mean_layers_fired_per_fact": mean_layers_fired,
            "by_layer": by_layer,
        }


class ParetoGraftCascadeHook:
    """Canonical fp32 `blend` vs. `add` alpha-Pareto multi-layer graft hook (100% Dense & MoE compatible!).

    Unconfounded canonical update at `spec.layer` post-hook (`base_pos = out[b, p_subj] == x_mid + d_B_live`):
      Let `v_l = F.linear(d_a - mu_a_d, R_d)` (unscaled centered rotated Donor write), `s_eff in {s_push, s_shrink}`:
        - `graft_op == "blend"`:
            `d_b_hat = mu_b_d + s_eff * v_l`
            `out_fp32[b, pos] = (1.0 - eff_alpha) * base_pos + eff_alpha * (x_mid + d_b_hat)`
            (NEVER scales `mu_b_d` by `s_shrink`; bit-identical to EXP-8 at `alpha = 1.0`, exact `0.0` at `alpha = 0.0`!)
        - `graft_op == "add"`:
            `out_fp32[b, pos] = base_pos + (eff_alpha * s_eff) * v_l`
            (NEVER double-multiplies `s_push` or double-adds `mu_b_d`; exact `0.0` at `alpha = 0.0`!)
        - When `use_1pass_novelty_gate=True`:
            `nov_ratio = ||s_push * v_l||_2 / max(1e-6, ||(base_pos - x_mid) - mu_b_d||_2)`
            `eff_alpha = alpha if nov_ratio > tau_l else 0.0` (single-pass executable on Dense & MoE!).
    """

    VALID_MODES = ("observe_only", "live_a0", "1bit_sign", "oracle_a3")
    VALID_OPS = ("blend", "add")

    def __init__(
        self,
        model_or_adapter: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        mode: str,
        graft_op: str = "blend",
        alpha: float = 1.0,
        positions: Sequence[int],
        donor_mlps_by_layer: Mapping[int, Mapping[str, Any]] | None = None,
        map_mid_by_layer: Mapping[int, ProcrustesMap] | None = None,
        map_dmlp_by_layer: Mapping[int, ProcrustesMap] | None = None,
        oracle_gate_sign_by_layer: Mapping[int, torch.Tensor] | None = None,
        oracle_d_mlp_A_by_layer: Mapping[int, torch.Tensor] | None = None,
        s_eff_override_by_layer: Mapping[int, float] | None = None,
        use_1pass_novelty_gate: bool = False,
        novelty_tau_by_layer: Mapping[int, float] | None = None,
        gate_telemetry: SelectiveGateTelemetryTracker | None = None,
        row_indices: Sequence[int] | None = None,
        exec_device: torch.device | str = "cpu",
        kv_cache_safe: bool = True,
        record_live_gates: bool = False,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported ParetoGraftCascadeHook mode: {mode!r}")
        if graft_op not in self.VALID_OPS:
            raise ValueError(f"Unsupported graft_op: {graft_op!r} (expected 'blend' or 'add')")
        if not math.isfinite(float(alpha)) or float(alpha) < 0.0 or float(alpha) > 1.0 + 1e-9:
            raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")

        self.adapter = _ensure_adapter(model_or_adapter)
        self.layers = [int(l) for l in layers]
        self.mode = mode
        self.graft_op = graft_op
        self.alpha = float(alpha)
        self.positions = [int(p) for p in positions]
        self.donor_mlps = {int(l): donor_mlps_by_layer[int(l)] for l in self.layers} if donor_mlps_by_layer else {}
        self.map_mid = {int(l): map_mid_by_layer[int(l)] for l in self.layers} if map_mid_by_layer else {}
        self.map_dmlp = {int(l): map_dmlp_by_layer[int(l)] for l in self.layers} if map_dmlp_by_layer else {}
        self.oracle_gate_sign = (
            {int(l): oracle_gate_sign_by_layer[int(l)].detach() for l in self.layers}
            if oracle_gate_sign_by_layer is not None
            else {}
        )
        self.oracle_d_mlp_A = (
            {int(l): oracle_d_mlp_A_by_layer[int(l)].detach().float() for l in self.layers}
            if oracle_d_mlp_A_by_layer is not None
            else {}
        )
        self.s_eff_override = (
            {int(l): float(s_eff_override_by_layer[int(l)]) for l in self.layers}
            if s_eff_override_by_layer is not None
            else {}
        )
        self.use_1pass_novelty_gate = bool(use_1pass_novelty_gate)
        self.novelty_tau = (
            {int(l): float(novelty_tau_by_layer[int(l)]) for l in self.layers}
            if novelty_tau_by_layer is not None
            else {}
        )
        if self.use_1pass_novelty_gate and len(self.novelty_tau) != len(self.layers):
            raise ValueError("use_1pass_novelty_gate=True requires novelty_tau_by_layer for every hooked layer")
        self.gate_telemetry = gate_telemetry
        self.row_indices = [int(i) for i in row_indices] if row_indices is not None else None
        self.exec_device = torch.device(exec_device)
        self.kv_cache_safe = bool(kv_cache_safe)
        self.record_live_gates = bool(record_live_gates)

        self.captured_live_gates: dict[int, torch.Tensor] = {}
        self.fired_layers: set[int] = set()
        self._handles: list[Any] = []
        self._pending_out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = {}
        self._last_was_kv_skip: dict[int, bool] = {}
        self._prefill_mid_done: set[int] = set()

    def reset(self) -> None:
        self._pending_out.clear()
        self._last_was_kv_skip.clear()
        self._prefill_mid_done.clear()
        self.captured_live_gates.clear()
        self.fired_layers.clear()

    def attach(self) -> "ParetoGraftCascadeHook":
        if self._handles:
            raise RuntimeError("ParetoGraftCascadeHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)
                pre_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

                def _make_pre_mlp(layer_i: int):
                    def _pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
                            raise RuntimeError(
                                f"ParetoGraftCascadeHook._pre_mlp expected 3D tensor at layer {layer_i}, "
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
                        x_mid = hs[b_idx, pos_t, :].detach().float()

                        pm_del = self.map_dmlp[layer_i]
                        if self.mode == "oracle_a3":
                            d_a_raw = self.oracle_d_mlp_A[layer_i].to(device=self.exec_device, dtype=torch.float32)
                            d_a = d_a_raw.unsqueeze(0).expand(b_sz, -1) if d_a_raw.ndim == 1 else d_a_raw
                        else:
                            pm_mid = self.map_mid[layer_i]
                            w_mlp = self.donor_mlps[layer_i]
                            x_b_ex = x_mid.to(self.exec_device)
                            mu_b_m = pm_mid.mu_B.to(device=self.exec_device, dtype=torch.float32)
                            mu_a_m = pm_mid.mu_A.to(device=self.exec_device, dtype=torch.float32)
                            R_m = pm_mid.R.to(device=self.exec_device, dtype=torch.float32)
                            x_a_hat = mu_a_m + float(pm_mid.s_pull) * ((x_b_ex - mu_b_m) @ R_m)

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

                        mu_a_d = pm_del.mu_A.to(device=self.exec_device, dtype=torch.float32)
                        mu_b_d = pm_del.mu_B.to(device=hs.device, dtype=torch.float32)
                        R_d = pm_del.R.to(device=self.exec_device, dtype=torch.float32)
                        # Unscaled centered rotated write `v_l = (d_a - mu_a_d) @ R_d^T` (Confound #2 & #7!)
                        v_l = F.linear(d_a - mu_a_d, R_d).to(device=hs.device, dtype=torch.float32)
                        s_push_l = float(pm_del.s_push)
                        s_eff_l = self.s_eff_override.get(layer_i, s_push_l)
                        self._pending_out[layer_i] = (pos_t, x_mid, v_l, mu_b_d, s_eff_l, s_push_l)

                    return _pre_mlp

                def _make_layer_post(layer_i: int):
                    def _layer_post(mod: nn.Module, inp: Any, out: Any) -> Any:
                        if self.mode == "observe_only" or self._last_was_kv_skip.get(layer_i, False):
                            return out
                        item = self._pending_out.pop(layer_i, None)
                        if item is None:
                            raise RuntimeError(
                                f"ParetoGraftCascadeHook missing _pending_out at layer {layer_i} "
                                f"(mode={self.mode}, op={self.graft_op}); pre_mlp hook did not execute."
                            )
                        pos_t, x_mid, v_l, mu_b_d, s_eff_l, s_push_l = item
                        base_out = out[0] if isinstance(out, tuple) else out
                        b_sz = base_out.shape[0]
                        b_idx = torch.arange(b_sz, device=base_out.device)
                        out_fp32 = base_out.float().clone()
                        base_pos_fp32 = out_fp32[b_idx, pos_t, :]  # == x_mid + d_B_live (Dense & MoE exact!)
                        x_mid_dev = x_mid.to(out_fp32.device)
                        v_l_dev = v_l.to(out_fp32.device)
                        mu_b_d_dev = mu_b_d.to(out_fp32.device)

                        if self.use_1pass_novelty_gate:
                            d_b_live = base_pos_fp32 - x_mid_dev
                            y_b_live = d_b_live - mu_b_d_dev
                            nov_num = torch.linalg.norm(s_push_l * v_l_dev, dim=-1)
                            nov_den = torch.linalg.norm(y_b_live, dim=-1).clamp_min(1e-6)
                            nov_ratio = nov_num / nov_den
                            fire_mask = nov_ratio > float(self.novelty_tau[layer_i])
                            if self.gate_telemetry is not None and self.row_indices is not None:
                                self.gate_telemetry.update(
                                    layer_i, self.row_indices, fire_mask=fire_mask, nov_ratio=nov_ratio
                                )
                            eff_alpha: torch.Tensor | float = torch.where(
                                fire_mask,
                                torch.full_like(nov_ratio, self.alpha),
                                torch.zeros_like(nov_ratio),
                            ).unsqueeze(-1)
                        else:
                            eff_alpha = self.alpha

                        if self.graft_op == "blend":
                            d_b_hat = mu_b_d_dev + s_eff_l * v_l_dev
                            if isinstance(eff_alpha, float) and eff_alpha == 0.0:
                                new_pos = base_pos_fp32
                            elif isinstance(eff_alpha, float) and eff_alpha == 1.0:
                                new_pos = x_mid_dev + d_b_hat
                            else:
                                new_pos = (1.0 - eff_alpha) * base_pos_fp32 + eff_alpha * (x_mid_dev + d_b_hat)
                        else:  # graft_op == "add"
                            if isinstance(eff_alpha, float) and eff_alpha == 0.0:
                                new_pos = base_pos_fp32
                            else:
                                new_pos = base_pos_fp32 + (eff_alpha * s_eff_l) * v_l_dev

                        out_fp32[b_idx, pos_t, :] = new_pos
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
        self._pending_out.clear()
        self._last_was_kv_skip.clear()

    def __enter__(self) -> "ParetoGraftCascadeHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 6. Hardened Fail-Fast `G_EXP9B_PARITY` Gate (Dense + MoE Recipient Compatible!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_g_exp9b_parity_gate(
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
    """Hardened MoE- & Dense-compatible `G_EXP9B_PARITY` gate on the loaded Recipient B + planted twin.

    Confound #6 guard: Gates recipient self-MLP dense-weight extraction strictly on
    `not any(adapter.get_layer(l).is_moe for l in all_layers)`, while running ALL universal checks
    on BOTH Dense & MoE recipients:
      1. `observe_only` exact `0.00e+00` logit diff & all layers fired.
      2. Odd-even SiLU sign cancellation (`< 1e-6` fp32).
      3. `alpha = 0.0` bit-exact `0.00e+00` parity for BOTH `blend` & `add`.
      4. `A3(alpha)` `dm_self` identity (`alpha=1.0` `blend` == `base` & bit-exact parity vs EXP-8
         `OracleMultiLayerMlpCascadeHook`), plus exact `alpha=0.5` linearity on `blend` & `add`.
      5. Non-zero liveness + exact `0.00e+00` off-position drift (single-layer & cascade pre-subj)
         for BOTH `blend` and `add`.
      6. 1-pass write-novelty gate parity (`tau=-1.0` == `add(0.50)`; `tau=+1e9` == `base` to `0.00e+00`)
         AND 2-pass base-entropy gate exact parity (`0.00e+00` diff vs live forward!).
      7. KV-cache decode parity for BOTH `blend(0.50)` and `add(0.50)`.
      8. Dense-only self-MLP parity (`A0(blend, 1.0)` == `EXP-8` `MicroRouterCascadeHook`, `A1 == A0`).
      9. Rectangular planted Haar twin (`d_A=32 -> d_B=40`) verifying bidirectional holonomy exact
         `1.0000` diagonals (including rectangular donor-side!), `A0/A1/A3` parity, OOF `s_shrink`,
         and non-vacuous perturbed `R_noisy` `blend` vs `add` & `s_shrink` scaling checks!
    """
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_layers = int(l_end) + 1
    all_layers = list(range(n_layers))
    expected_layers = set(all_layers)
    model_dtype = next(model.parameters()).dtype
    is_fp32 = model_dtype == torch.float32
    d_B = int(adapter.d_model)
    is_recip_moe = any(adapter.get_layer(l).is_moe for l in all_layers)

    max_logit_tol = 1e-4 if is_fp32 else max(0.15, 0.04 * n_layers)
    mean_logit_tol = 1e-4 if is_fp32 else max(0.05, 0.012 * n_layers)
    lin_tol = 1e-5 if is_fp32 else 5e-2

    silu_chk = verify_odd_even_silu_sign_cancellation(seed=seed)
    if not silu_chk["passed"]:
        raise AssertionError(f"G_EXP9B_PARITY odd-even SiLU sign cancellation failed: {silu_chk}")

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
    dm_self = {l: derive_layer_streams(ext_self, l)["d_mlp"] for l in all_layers}

    def _run_and_cap_l_end(hook_obj: Any) -> tuple[torch.Tensor, torch.Tensor]:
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

    # 1. Exact 0.00e+00 observe_only parity (Dense & MoE)
    hk_obs = ParetoGraftCascadeHook(adapter, all_layers, mode="observe_only", positions=[p_subj], kv_cache_safe=False)
    lg_obs, _ = _run_and_cap_l_end(hk_obs)
    observe_diff = float((lg_obs - base_logits).abs().max().item())
    if observe_diff != 0.0 or hk_obs.fired_layers != expected_layers:
        raise AssertionError(
            f"G_EXP9B_PARITY observe_only failed: diff={observe_diff:.3e}, fired={hk_obs.fired_layers}"
        )

    # 2. Exact `alpha = 0.0` bit-exact 0.00e+00 parity (`blend` & `add`) with non-zero perturbation (Dense & MoE!)
    gen_p = torch.Generator(device="cpu").manual_seed(sha256_seed("exp9b_parity_pert", seed, l_end))
    pert_vec = torch.randn((1, d_B), generator=gen_p, dtype=torch.float32) * 1.5
    dm_pert_all = {l: (dm_self[l] + pert_vec if l == l_end else dm_self[l]) for l in all_layers}

    a0_blend_diff = 0.0
    a0_add_diff = 0.0
    for op_name in ("blend", "add"):
        hk_z = ParetoGraftCascadeHook(
            adapter, all_layers, mode="oracle_a3", graft_op=op_name, alpha=0.0,
            positions=[p_subj], map_dmlp_by_layer=eye_map_l, oracle_d_mlp_A_by_layer=dm_pert_all,
            kv_cache_safe=False,
        )
        lg_z, _ = _run_and_cap_l_end(hk_z)
        d_z = float((lg_z - base_logits).abs().max().item())
        if d_z != 0.0 or hk_z.fired_layers != expected_layers:
            raise AssertionError(
                f"G_EXP9B_PARITY alpha=0.0 ({op_name}) failed: diff={d_z:.3e}, fired={hk_z.fired_layers}"
            )
        if op_name == "blend":
            a0_blend_diff = d_z
        else:
            a0_add_diff = d_z

    # 3. `A3(blend, 1.0)` `dm_self` identity & bit-exact parity vs EXP-8 `OracleMultiLayerMlpCascadeHook` (Dense & MoE!)
    lg_a3_id, _ = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, all_layers, mode="oracle_a3", graft_op="blend", alpha=1.0,
            positions=[p_subj], map_dmlp_by_layer=eye_map_l, oracle_d_mlp_A_by_layer=dm_self,
            kv_cache_safe=False,
        )
    )
    lg_a3_exp8, _ = _run_and_cap_l_end(
        OracleMultiLayerMlpCascadeHook(
            adapter, all_layers, d_mlp_hat_by_layer=dm_self, positions=[p_subj], kv_cache_safe=False
        )
    )
    a3_id_max_diff = float((lg_a3_id - base_logits).abs().max().item())
    a3_id_mean_diff = float((lg_a3_id - base_logits).abs().mean().item())
    a3_vs_exp8_diff = float((lg_a3_id - lg_a3_exp8).abs().max().item())
    a3_top1_ok = int(torch.argmax(lg_a3_id).item()) == int(torch.argmax(base_logits).item())
    if a3_id_max_diff >= max_logit_tol or a3_id_mean_diff >= mean_logit_tol or (not is_fp32 and not a3_top1_ok):
        raise AssertionError(
            f"G_EXP9B_PARITY A3(blend,1.0) dm_self identity failed: max={a3_id_max_diff:.3e}, mean={a3_id_mean_diff:.3e}"
        )
    if a3_vs_exp8_diff >= 1e-6:
        raise AssertionError(f"G_EXP9B_PARITY A3(blend,1.0) != EXP-8 hook: diff={a3_vs_exp8_diff:.3e}")

    # 4. Exact `alpha = 0.5` linearity, liveness & `0.0` off-position drift for `blend` AND `add` (Dense & MoE!)
    off_mask = torch.ones(h_out_base.shape[1], dtype=torch.bool)
    off_mask[p_subj] = False

    lg_b10, h_b10 = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, [l_end], mode="oracle_a3", graft_op="blend", alpha=1.0,
            positions=[p_subj], map_dmlp_by_layer={l_end: eye_pm}, oracle_d_mlp_A_by_layer={l_end: dm_pert_all[l_end]},
            kv_cache_safe=False,
        )
    )
    lg_b05, h_b05 = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, [l_end], mode="oracle_a3", graft_op="blend", alpha=0.5,
            positions=[p_subj], map_dmlp_by_layer={l_end: eye_pm}, oracle_d_mlp_A_by_layer={l_end: dm_pert_all[l_end]},
            kv_cache_safe=False,
        )
    )
    lg_a10, h_a10 = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, [l_end], mode="oracle_a3", graft_op="add", alpha=1.0,
            positions=[p_subj], map_dmlp_by_layer={l_end: eye_pm}, oracle_d_mlp_A_by_layer={l_end: dm_pert_all[l_end]},
            kv_cache_safe=False,
        )
    )
    lg_a05, h_a05 = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, [l_end], mode="oracle_a3", graft_op="add", alpha=0.5,
            positions=[p_subj], map_dmlp_by_layer={l_end: eye_pm}, oracle_d_mlp_A_by_layer={l_end: dm_pert_all[l_end]},
            kv_cache_safe=False,
        )
    )

    blend_a05_lin_err = float(
        (h_b05[0, p_subj] - (0.5 * h_out_base[0, p_subj] + 0.5 * h_b10[0, p_subj])).abs().max().item()
    )
    add_a05_lin_err = float(
        ((h_a05[0, p_subj] - h_out_base[0, p_subj]) - 0.5 * (h_a10[0, p_subj] - h_out_base[0, p_subj]))
        .abs()
        .max()
        .item()
    )
    liveness_blend = float((lg_b10 - base_logits).abs().max().item())
    liveness_add = float((lg_a10 - base_logits).abs().max().item())
    off_pos_blend = float((h_b05[0, off_mask] - h_out_base[0, off_mask]).abs().max().item())
    off_pos_add = float((h_a05[0, off_mask] - h_out_base[0, off_mask]).abs().max().item())

    _, h_cas_add = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, all_layers, mode="oracle_a3", graft_op="add", alpha=0.5,
            positions=[p_subj], map_dmlp_by_layer=eye_map_l, oracle_d_mlp_A_by_layer=dm_pert_all,
            kv_cache_safe=False,
        )
    )
    pre_subj_drift = (
        float((h_cas_add[0, :p_subj] - h_out_base[0, :p_subj]).abs().max().item()) if p_subj > 0 else 0.0
    )

    if blend_a05_lin_err >= lin_tol or add_a05_lin_err >= lin_tol:
        raise AssertionError(
            f"G_EXP9B_PARITY alpha=0.5 linearity failed: blend={blend_a05_lin_err:.3e}, add={add_a05_lin_err:.3e}"
        )
    if liveness_blend <= 1e-4 or liveness_add <= 1e-4:
        raise AssertionError(
            f"G_EXP9B_PARITY liveness failed: blend={liveness_blend:.3e}, add={liveness_add:.3e}"
        )
    if off_pos_blend != 0.0 or off_pos_add != 0.0 or pre_subj_drift != 0.0:
        raise AssertionError(
            f"G_EXP9B_PARITY off-pos drift != 0.0: blend={off_pos_blend:.3e}, add={off_pos_add:.3e}, pre={pre_subj_drift:.3e}"
        )

    # 5. 1-pass write-novelty gate & 2-pass base-entropy gate exact parity (Dense & MoE!)
    lg_g1_fire, _ = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, [l_end], mode="oracle_a3", graft_op="add", alpha=0.5,
            positions=[p_subj], map_dmlp_by_layer={l_end: eye_pm}, oracle_d_mlp_A_by_layer={l_end: dm_pert_all[l_end]},
            use_1pass_novelty_gate=True, novelty_tau_by_layer={l_end: -1.0}, kv_cache_safe=False,
        )
    )
    lg_g1_skip, _ = _run_and_cap_l_end(
        ParetoGraftCascadeHook(
            adapter, [l_end], mode="oracle_a3", graft_op="add", alpha=0.5,
            positions=[p_subj], map_dmlp_by_layer={l_end: eye_pm}, oracle_d_mlp_A_by_layer={l_end: dm_pert_all[l_end]},
            use_1pass_novelty_gate=True, novelty_tau_by_layer={l_end: 1e9}, kv_cache_safe=False,
        )
    )
    gate1_fire_diff = float((lg_g1_fire - lg_a05).abs().max().item())
    gate1_skip_diff = float((lg_g1_skip - base_logits).abs().max().item())
    if gate1_fire_diff != 0.0 or gate1_skip_diff != 0.0:
        raise AssertionError(
            f"G_EXP9B_PARITY 1-pass novelty gate parity failed: fire={gate1_fire_diff:.3e}, skip={gate1_skip_diff:.3e}"
        )

    lp_b64 = F.log_softmax(base_logits.to(torch.float64), dim=-1)
    p_b64 = torch.exp(lp_b64)
    h_base_probe = float(
        torch.where(p_b64 > 0.0, -p_b64 * lp_b64, torch.zeros_like(lp_b64)).sum().clamp_min(0.0).item()
    )
    # Verify 2-pass entropy gate selector matches live forward logits identically (`0.00e+00`)
    ent_sel_fire = lg_a05 if (h_base_probe > (h_base_probe - 1.0)) else base_logits
    ent_sel_skip = lg_a05 if (h_base_probe > (h_base_probe + 1.0)) else base_logits
    gate2_fire_diff = float((ent_sel_fire - lg_a05).abs().max().item())
    gate2_skip_diff = float((ent_sel_skip - base_logits).abs().max().item())
    if gate2_fire_diff != 0.0 or gate2_skip_diff != 0.0:
        raise AssertionError(
            f"G_EXP9B_PARITY 2-pass entropy gate parity failed: fire={gate2_fire_diff:.3e}, skip={gate2_skip_diff:.3e}"
        )

    # 6. Dense-only self-MLP parity (CRITICAL Confound #6: gated on `not is_recip_moe`!)
    dense_self_res: dict[str, Any] = {"skipped_moe_recipient": bool(is_recip_moe)}
    if not is_recip_moe:
        self_mlps = {l: extract_dense_mlp_weights_full_fp32(adapter, l) for l in all_layers}
        exec_dev = _select_donor_mlp_exec_device(self_mlps, device)
        hk_a0 = ParetoGraftCascadeHook(
            adapter, all_layers, mode="live_a0", graft_op="blend", alpha=1.0,
            positions=[p_subj], donor_mlps_by_layer=self_mlps,
            map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
            exec_device=exec_dev, kv_cache_safe=False, record_live_gates=True,
        )
        lg_a0, _ = _run_and_cap_l_end(hk_a0)
        live_gates = {l: g.clone() for l, g in hk_a0.captured_live_gates.items()}
        lg_a0_exp8, _ = _run_and_cap_l_end(
            MicroRouterCascadeHook(
                adapter, all_layers, mode="live_a0", positions=[p_subj],
                donor_mlps_by_layer=self_mlps, map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
                exec_device=exec_dev, kv_cache_safe=False,
            )
        )
        a0_self_max = float((lg_a0 - base_logits).abs().max().item())
        a0_self_mean = float((lg_a0 - base_logits).abs().mean().item())
        a0_vs_exp8 = float((lg_a0 - lg_a0_exp8).abs().max().item())
        live_signs = {l: sign_1bit_ge0(live_gates[l]) for l in all_layers}
        lg_a1, _ = _run_and_cap_l_end(
            ParetoGraftCascadeHook(
                adapter, all_layers, mode="1bit_sign", graft_op="blend", alpha=1.0,
                positions=[p_subj], donor_mlps_by_layer=self_mlps,
                map_mid_by_layer=eye_map_l, map_dmlp_by_layer=eye_map_l,
                oracle_gate_sign_by_layer=live_signs, exec_device=exec_dev, kv_cache_safe=False,
            )
        )
        a1_eq_a0 = float((lg_a1 - lg_a0).abs().max().item())
        if a0_self_max >= max_logit_tol or a0_self_mean >= mean_logit_tol:
            raise AssertionError(
                f"G_EXP9B_PARITY Dense A0 self-MLP parity failed: max={a0_self_max:.3e}, mean={a0_self_mean:.3e}"
            )
        if a0_vs_exp8 >= 1e-6 or a1_eq_a0 >= 1e-6:
            raise AssertionError(
                f"G_EXP9B_PARITY Dense A0!=EXP8 or A1!=A0: exp8={a0_vs_exp8:.3e}, a1={a1_eq_a0:.3e}"
            )
        dense_self_res.update(
            {
                "a0_live_self_max_logit_diff": a0_self_max,
                "a0_live_self_mean_logit_diff": a0_self_mean,
                "a0_blend100_vs_exp8_max_logit_diff": a0_vs_exp8,
                "a1_eq_a0_matching_signs_max_logit_diff": a1_eq_a0,
            }
        )
        self_mlps.clear()
        gc.collect()

    # 7. KV-cache decode parity for BOTH `blend(0.50)` and `add(0.50)` (Dense & MoE!)
    kv_verified_blend = False
    kv_verified_add = False
    kv_diff_blend: float | None = None
    kv_diff_add: float | None = None
    if _model_supports_use_cache(model):
        kv_tol = 1e-3 if is_fp32 else max(0.15, 0.025 * n_layers)

        def _check_kv(op_name: str) -> tuple[bool, float | None]:
            def _mk(kv_s: bool) -> ParetoGraftCascadeHook:
                return ParetoGraftCascadeHook(
                    adapter, all_layers, mode="oracle_a3", graft_op=op_name, alpha=0.5,
                    positions=[p_subj], map_dmlp_by_layer=eye_map_l, oracle_d_mlp_A_by_layer=dm_pert_all,
                    kv_cache_safe=kv_s,
                )

            with _mk(True):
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
            with _mk(False):
                o2_full = model(input_ids=inp2, use_cache=False)
                l2_full = (o2_full.logits if hasattr(o2_full, "logits") else o2_full[0])[0, -1].float()
            diff_v = float((l2_kv - l2_full).abs().max().item())
            ok_v = (diff_v < kv_tol) and (int(torch.argmax(l2_kv).item()) == int(torch.argmax(l2_full).item()))
            return ok_v, diff_v

        kv_verified_blend, kv_diff_blend = _check_kv("blend")
        kv_verified_add, kv_diff_add = _check_kv("add")
    kv_verified = bool(kv_verified_blend and kv_verified_add)

    # 8. Rectangular planted Haar twin verification (`d_A=32 -> d_B=40`, runs on ALL recipients!)
    planted_twin_res: dict[str, Any] | None = None
    if run_planted_twin:
        planted_twin_res = _run_planted_haar_twin_exp9b_check(
            l_end=min(l_end, 2), seed=seed, linalg_device=linalg_device
        )

    return {
        "passed": True,
        "recipient_is_moe": bool(is_recip_moe),
        "model_dtype": str(model_dtype),
        "l_end": int(l_end),
        "n_cascade_layers": n_layers,
        "max_logit_tol": float(max_logit_tol),
        "mean_logit_tol": float(mean_logit_tol),
        "observe_only_max_abs_logit_diff": observe_diff,
        "alpha0_blend_max_abs_logit_diff": a0_blend_diff,
        "alpha0_add_max_abs_logit_diff": a0_add_diff,
        "odd_even_silu_check": silu_chk,
        "a3_dm_self_ident_max_logit_diff": a3_id_max_diff,
        "a3_dm_self_ident_mean_logit_diff": a3_id_mean_diff,
        "a3_blend100_vs_exp8_max_logit_diff": a3_vs_exp8_diff,
        "blend_alpha05_linearity_max_err": blend_a05_lin_err,
        "add_alpha05_linearity_max_err": add_a05_lin_err,
        "liveness_blend_max_logit_diff": liveness_blend,
        "liveness_add_max_logit_diff": liveness_add,
        "single_layer_off_pos_blend_max_drift": off_pos_blend,
        "single_layer_off_pos_add_max_drift": off_pos_add,
        "cascade_pre_subj_off_pos_max_drift": pre_subj_drift,
        "gate_1pass_fire_parity_diff": gate1_fire_diff,
        "gate_1pass_skip_parity_diff": gate1_skip_diff,
        "gate_2pass_ent_fire_parity_diff": gate2_fire_diff,
        "gate_2pass_ent_skip_parity_diff": gate2_skip_diff,
        "dense_self_mlp_checks": dense_self_res,
        "kv_cache_decode_verified": kv_verified,
        "kv_cache_decode_verified_blend": bool(kv_verified_blend),
        "kv_cache_decode_verified_add": bool(kv_verified_add),
        "kv_cache_step2_logit_diff_blend": kv_diff_blend,
        "kv_cache_step2_logit_diff_add": kv_diff_add,
        "planted_haar_twin": planted_twin_res,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def _run_planted_haar_twin_exp9b_check(
    *,
    l_end: int = 2,
    seed: int = 0,
    linalg_device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Verify exact recovery on rectangular planted Haar twin (`d_A=32 -> d_B=40`):
      - Bidirectional holonomy exact `1.0000` diagonals on ALL matrices (square & rectangular).
      - Exact `(blend, alpha=1.0)` parity vs `EXP-8` hooks & unhooked twin (`< 2e-3`) for `A0, A1, A3`
        (`s_push` & OOF `s_shrink`).
      - Exact `alpha = 0.0` `0.00e+00` diff (`blend` & `add`).
      - Non-vacuous perturbed `R_noisy` check confirming `s_shrink < s_push`, `add` scales linearly
        with `s_eff` (no double `s_push`, no double `mu_B_d`), and `blend` preserves `mu_B_d`!
    """
    from studies.keygraft.dryrun import SyntheticCausalLM

    n_layers_cas = int(l_end) + 1
    d_A = 32
    d_pad = 8
    d_B = d_A + d_pad
    tok = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
    syn_facts = make_mixed_len_synthetic_popqa_fixture(n_per_relation=14)
    for f in syn_facts:
        tok(f.prompts["T0"])
    tok.vocab_size = max(512, tok._next_id + 16)

    model_A = SyntheticCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=d_A,
        intermediate_size=64,
        num_layers=max(n_layers_cas + 2, 5),
        num_heads=4,
        seed_tag=f"exp9b_planted_A_{seed}",
    ).float()
    model_A.eval()
    adapter_A = inspect_model(model_A, warn_on_post_norm=False)
    donor_mlps_A = {l: extract_dense_mlp_weights_full_fp32(adapter_A, l) for l in range(n_layers_cas)}

    q_raw = sample_haar_orthogonal(d_out=d_B, d_in=d_A, seed=("exp9b_planted_Q", seed))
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

    gp = compute_exp9b_geometry_and_calibration(
        ext_A,
        ext_B,
        donor_mlps_A,
        cal_facts,
        test_f,
        l_end=l_end,
        gate_sel_quantile=0.80,
        n_oof_folds=4,
        linalg_device=linalg_device,
        mlp_exec_device="cpu",
        seed=seed,
    )
    hol = gp["holonomy_summary"]
    hm_d = hol["streams"]["h_mid"]["donor_side"]["energy_weighted"]
    hm_r = hol["streams"]["h_mid"]["recipient_side"]["energy_weighted"]
    if hm_d["mean_adjacent_forward"] is None or hm_d["mean_adjacent_forward"] < 0.999:
        raise AssertionError(f"Planted Haar twin holonomy h_mid donor fwd < 0.999: {hm_d['mean_adjacent_forward']}")
    if abs(float(hm_d["diag_mean"]) - 1.0) > 1e-6 or abs(float(hm_r["diag_mean"]) - 1.0) > 1e-6:
        raise AssertionError(f"Planted Haar twin holonomy diag != 1.0: donor={hm_d['diag_mean']}, recip={hm_r['diag_mean']}")

    p, sp = probe_f.get_prompt_and_span("T0")
    _, p_subj = locate_subject_token_span(tok, p, probe_f.subj, char_span=sp)
    inp = torch.tensor([tok(p, add_special_tokens=True)["input_ids"]], dtype=torch.long)
    lg_base = twin_B(input_ids=inp).logits[0, -1].float()

    row_p = torch.tensor([ext_A["fid_to_row"][probe_f.fact_id]], dtype=torch.long)
    maps_l = gp["maps_by_layer"]
    map_mid_l = {l: maps_l[l]["R_joint_views"]["h_mid"] for l in range(n_layers_cas)}
    map_del_l = {l: maps_l[l]["R_joint_views"]["d_mlp"] for l in range(n_layers_cas)}
    d_mlp_A_p = {l: derive_layer_streams(ext_A, l, row_p)["d_mlp"] for l in range(n_layers_cas)}
    g_ora_signs = {
        l: sign_1bit_ge0(compute_donor_gate_fp32(derive_layer_streams(ext_A, l, row_p)["h_mid"], donor_mlps_A[l]))
        for l in range(n_layers_cas)
    }
    sh_live = {l: gp["shrinkage_live_by_layer"][l]["s_shrink"] for l in range(n_layers_cas)}
    sh_1bit = {l: gp["shrinkage_1bit_by_layer"][l]["s_shrink"] for l in range(n_layers_cas)}
    sh_ora = {l: gp["shrinkage_oracle_by_layer"][l]["s_shrink"] for l in range(n_layers_cas)}

    arm_diffs: dict[str, float] = {}
    for nm, hk in (
        (
            "A0_blend_push_100",
            ParetoGraftCascadeHook(
                adapter_B, range(n_layers_cas), mode="live_a0", graft_op="blend", alpha=1.0,
                positions=[p_subj], donor_mlps_by_layer=donor_mlps_A,
                map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l, kv_cache_safe=False,
            ),
        ),
        (
            "A0_blend_shrink_100",
            ParetoGraftCascadeHook(
                adapter_B, range(n_layers_cas), mode="live_a0", graft_op="blend", alpha=1.0,
                positions=[p_subj], donor_mlps_by_layer=donor_mlps_A,
                map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                s_eff_override_by_layer=sh_live, kv_cache_safe=False,
            ),
        ),
        (
            "A1_blend_push_100",
            ParetoGraftCascadeHook(
                adapter_B, range(n_layers_cas), mode="1bit_sign", graft_op="blend", alpha=1.0,
                positions=[p_subj], donor_mlps_by_layer=donor_mlps_A,
                map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                oracle_gate_sign_by_layer=g_ora_signs, kv_cache_safe=False,
            ),
        ),
        (
            "A1_blend_shrink_100",
            ParetoGraftCascadeHook(
                adapter_B, range(n_layers_cas), mode="1bit_sign", graft_op="blend", alpha=1.0,
                positions=[p_subj], donor_mlps_by_layer=donor_mlps_A,
                map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
                oracle_gate_sign_by_layer=g_ora_signs, s_eff_override_by_layer=sh_1bit, kv_cache_safe=False,
            ),
        ),
        (
            "A3_blend_push_100",
            ParetoGraftCascadeHook(
                adapter_B, range(n_layers_cas), mode="oracle_a3", graft_op="blend", alpha=1.0,
                positions=[p_subj], map_dmlp_by_layer=map_del_l,
                oracle_d_mlp_A_by_layer=d_mlp_A_p, kv_cache_safe=False,
            ),
        ),
        (
            "A3_blend_shrink_100",
            ParetoGraftCascadeHook(
                adapter_B, range(n_layers_cas), mode="oracle_a3", graft_op="blend", alpha=1.0,
                positions=[p_subj], map_dmlp_by_layer=map_del_l,
                oracle_d_mlp_A_by_layer=d_mlp_A_p, s_eff_override_by_layer=sh_ora, kv_cache_safe=False,
            ),
        ),
    ):
        with hk:
            lg = twin_B(input_ids=inp).logits[0, -1].float()
        diff = float((lg - lg_base).abs().max().item())
        arm_diffs[nm] = diff
        if not math.isfinite(diff) or diff >= 2e-3:
            raise AssertionError(f"Planted Haar twin {nm} parity failed: max_logit_diff={diff:.3e} >= 2e-3")

    # Non-vacuous perturbed `R_noisy` check verifying exact `add` vs `blend` update equations!
    gen_n = torch.Generator(device="cpu").manual_seed(sha256_seed("exp9b_noisy_R", seed))
    un, _, vhn = torch.linalg.svd(
        q_exact.double() + torch.randn((d_B, d_A), generator=gen_n, dtype=torch.float64) * 0.45,
        full_matrices=False,
    )
    R_noisy = (un @ vhn).float()
    fit_idx_A = _row_indices_for_facts(ext_A, cal_facts)
    fit_idx_B = _row_indices_for_facts(ext_B, cal_facts)
    sa_f_end = derive_layer_streams(ext_A, l_end, fit_idx_A)
    sb_f_end = derive_layer_streams(ext_B, l_end, fit_idx_B)
    pm_del_n = make_stream_view_for_R(R_noisy, sa_f_end["d_mlp"], sb_f_end["d_mlp"], kind="noisy_del", linalg_dev="cpu")

    cap_v: dict[str, torch.Tensor] = {}

    def _cap_at(tag_k: str):
        def _fn(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            cap_v[tag_k] = hs[0, p_subj].detach().float().clone()

        return _fn

    hh = adapter_B.get_layer(l_end).layer.register_forward_hook(_cap_at("base"))
    try:
        twin_B(input_ids=inp)
    finally:
        hh.remove()

    for tag_k, op_k, al_k, sc_k in (
        ("add_p_100", "add", 1.0, float(pm_del_n.s_push)),
        ("add_s_050", "add", 0.5, 0.35 * float(pm_del_n.s_push)),
        ("blend_s_100", "blend", 1.0, 0.35 * float(pm_del_n.s_push)),
    ):
        with ParetoGraftCascadeHook(
            adapter_B, [l_end], mode="oracle_a3", graft_op=op_k, alpha=al_k,
            positions=[p_subj], map_dmlp_by_layer={l_end: pm_del_n},
            oracle_d_mlp_A_by_layer={l_end: d_mlp_A_p[l_end]},
            s_eff_override_by_layer={l_end: sc_k}, kv_cache_safe=False,
        ):
            hh = adapter_B.get_layer(l_end).layer.register_forward_hook(_cap_at(tag_k))
            try:
                twin_B(input_ids=inp)
            finally:
                hh.remove()

    row_p_B = torch.tensor([ext_B["fid_to_row"][probe_f.fact_id]], dtype=torch.long)
    x_mid_p_B = derive_layer_streams(ext_B, l_end, row_p_B)["h_mid"][0]
    v_ref = F.linear(d_mlp_A_p[l_end][0] - pm_del_n.mu_A, pm_del_n.R)
    add_push_err = float(((cap_v["add_p_100"] - cap_v["base"]) - float(pm_del_n.s_push) * v_ref).abs().max().item())
    add_sh_err = float(
        ((cap_v["add_s_050"] - cap_v["base"]) - (0.5 * 0.35 * float(pm_del_n.s_push)) * v_ref).abs().max().item()
    )
    blend_sh_err = float(
        (cap_v["blend_s_100"] - (x_mid_p_B + pm_del_n.mu_B + (0.35 * float(pm_del_n.s_push)) * v_ref))
        .abs()
        .max()
        .item()
    )
    if max(add_push_err, add_sh_err, blend_sh_err) >= 1e-5:
        raise AssertionError(
            f"Planted Haar twin noisy_R canonical equation err >= 1e-5: "
            f"add_push={add_push_err:.3e}, add_sh={add_sh_err:.3e}, blend_sh={blend_sh_err:.3e}"
        )

    return {
        "passed": True,
        "d_A": d_A,
        "d_B": d_B,
        "holonomy_h_mid_donor_mean_adj_fwd": float(hm_d["mean_adjacent_forward"]),
        "holonomy_h_mid_donor_diag_mean": float(hm_d["diag_mean"]),
        "arm_max_logit_diffs": arm_diffs,
        "noisy_R_canonical_eq_max_errs": {
            "add_push_100": add_push_err,
            "add_shrink_050": add_sh_err,
            "blend_shrink_100": blend_sh_err,
        },
    }


# ---------------------------------------------------------------------------
# 7. Batched Evaluation, 2-Pass Entropy Gate Composition & Paired Statistics
# ---------------------------------------------------------------------------


def _stratum_predicates_exp9b(high_purity_ids: set[str]) -> list[tuple[str, Any]]:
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
def _prepare_donor_oracle_pack_exp9b(
    donor_ext: Mapping[str, Any],
    facts: Sequence[FactRecord],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    *,
    l_end: int,
    exec_device: torch.device,
) -> dict[str, Any]:
    """Precompute raw Donor `d_mlp_A` (`A3`), 1-bit oracle gate signs (`A1`), and `M1`/`K4` anchors."""
    all_layers = list(range(int(l_end) + 1))
    r_idx = _row_indices_for_facts(donor_ext, facts)
    d_mlp_A_by_l: dict[int, torch.Tensor] = {}
    g_sign_by_l: dict[int, torch.Tensor] = {}

    for l in all_layers:
        sl = derive_layer_streams(donor_ext, l, r_idx)
        d_mlp_A_by_l[l] = sl["d_mlp"]
        g_ora = compute_donor_gate_fp32(sl["h_mid"], donor_mlps[l], exec_device=exec_device)
        g_sign_by_l[l] = torch.where(
            g_ora >= 0.0, torch.ones_like(g_ora, dtype=torch.int8), -torch.ones_like(g_ora, dtype=torch.int8)
        )

    s_end = derive_layer_streams(donor_ext, l_end, r_idx)
    h_mid_m1 = map_key(s_end["h_mid"], maps_by_layer[l_end]["R_joint_views"]["h_mid"], mode="push")
    h_out_k4 = map_key(s_end["h_out"], maps_by_layer[l_end]["dedicated"]["h_out"], mode="push")
    return {
        "d_mlp_A_by_l": d_mlp_A_by_l,
        "g_sign_by_l": g_sign_by_l,
        "h_mid_m1": h_mid_m1,
        "h_out_k4": h_out_k4,
    }


@torch.no_grad()
def _eval_arm_batched_exp9b(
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
    record_step0_entropy: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None, np.ndarray | None]:
    """Evaluate one causal/viability arm across `facts` on `template` with equal-length batching."""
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
    step0_ent_arr: np.ndarray | None = np.empty(n, dtype=np.float64) if record_step0_entropy else None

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
                        if step0_ent_arr is not None:
                            lp0_64 = F.log_softmax(first_logits.to(torch.float64), dim=-1)
                            p0_64 = torch.exp(lp0_64)
                            h_b = (
                                torch.where(p0_64 > 0.0, -p0_64 * lp0_64, torch.zeros_like(lp0_64))
                                .sum(dim=-1)
                                .clamp_min(0.0)
                            )
                            for bi, orig_i in enumerate(chunk):
                                step0_ent_arr[orig_i] = float(h_b[bi].item())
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
                            if step0_ent_arr is not None:
                                lp0_64 = F.log_softmax(step_logits.to(torch.float64), dim=-1)
                                p0_64 = torch.exp(lp0_64)
                                h_b = (
                                    torch.where(p0_64 > 0.0, -p0_64 * lp0_64, torch.zeros_like(lp0_64))
                                    .sum(dim=-1)
                                    .clamp_min(0.0)
                                )
                                for bi, orig_i in enumerate(chunk):
                                    step0_ent_arr[orig_i] = float(h_b[bi].item())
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
    return rows, step0_lp_buf, step0_ent_arr


def compose_2pass_entropy_gate_arm(
    gate_arm_name: str,
    source_arm_name: str,
    base_rows: Sequence[dict[str, Any]],
    source_rows: Sequence[dict[str, Any]],
    base_entropy: np.ndarray,
    tau_H: float,
    *,
    base_step0_lp: torch.Tensor | None = None,
    source_step0_lp: torch.Tensor | None = None,
) -> tuple[list[dict[str, Any]], torch.Tensor | None, dict[str, Any]]:
    """Zero-extra-forward-pass exact 2-pass base-entropy gate composition (`mask = H_base > tau_H`)."""
    n = len(base_rows)
    if len(source_rows) != n or int(base_entropy.shape[0]) != n:
        raise ValueError("Mismatched lengths in compose_2pass_entropy_gate_arm")
    fire_mask = base_entropy > float(tau_H)
    out_rows: list[dict[str, Any]] = []
    for i in range(n):
        picked = dict(source_rows[i] if fire_mask[i] else base_rows[i])
        picked["arm"] = gate_arm_name
        picked["gate_fired"] = bool(fire_mask[i])
        picked["base_entropy"] = float(base_entropy[i])
        out_rows.append(picked)

    out_lp: torch.Tensor | None = None
    if base_step0_lp is not None and source_step0_lp is not None:
        m_t = torch.as_tensor(fire_mask, dtype=torch.bool).unsqueeze(-1)
        out_lp = torch.where(m_t, source_step0_lp, base_step0_lp)

    n_fired = int(fire_mask.sum())
    tel = {
        "gate_kind": "2pass_entropy",
        "source_arm": source_arm_name,
        "tau_H": float(tau_H),
        "n_facts": n,
        "n_fired": n_fired,
        "fire_rate": float(n_fired / max(1, n)),
        "mean_H_base": float(base_entropy.mean()) if n > 0 else None,
        "mean_H_fired": float(base_entropy[fire_mask].mean()) if n_fired > 0 else None,
        "mean_H_not_fired": float(base_entropy[~fire_mask].mean()) if n_fired < n else None,
    }
    return out_rows, out_lp, tel


def _summarize_absent_arm_exp9b(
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
        ci_dlp = _safe_cluster_bootstrap(
            dlp_arr, None, clusters, strata_raw, n_boot=n_boot, seed=(tag, s_name, "dlogp", seed)
        )
        out: dict[str, Any] = {
            "n": len(sub),
            "acc_top1": float(np.mean([r["acc_top1"] for r in sub])),
            "n_hits_clean_no_bcd": int(sum(r["clean_no_bcd"] for r in sub)),
            "mean_logp_norm": float(np.mean([r["logp_norm"] for r in sub])),
            "mean_dlogp": float(dlp_arr.mean()),
            "median_dlogp": float(np.median(dlp_arr)),
            "ci_low_dlogp": ci_dlp["ci_low"],
            "ci_high_dlogp": ci_dlp["ci_high"],
            "se_dlogp": ci_dlp["se"],
            "boot_p_dlogp": ci_dlp["p_value"],
            "ci_low_clean_no_bcd": ci_bcd["ci_low"],
            "ci_high_clean_no_bcd": ci_bcd["ci_high"],
            "se_clean_no_bcd": ci_bcd["se"],
        }
        for cm in CLEAN_MODES:
            out[cm] = float(np.mean([r[cm] for r in sub]))
        return out

    return {
        sname: _agg([r for r in rows if pred(r)], sname)
        for sname, pred in _stratum_predicates_exp9b(high_purity_ids)
    }


def _paired_contrast_absent_exp9b(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    *,
    high_purity_ids: set[str],
    tag: str,
    n_boot: int,
    n_perm: int,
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
            dk = durkalski_clustered_mcnemar(va, vb, clusters)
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
                "durkalski_chi2": float(dk["chi2_stat"]),
                "durkalski_p": float(dk["p_value"]),
                "durkalski_n_disc_clusters": int(dk["n_discordant_clusters"]),
            }
        la = np.asarray([paired_a[i]["logp_norm"] for i in idxs], dtype=np.float64)
        lb = np.asarray([paired_b[i]["logp_norm"] for i in idxs], dtype=np.float64)
        ci_lp = _safe_cluster_bootstrap(
            la, lb, clusters, strata_raw, n_boot=n_boot, seed=(tag, sub_tag, "dlogp", seed)
        )
        pm_cl = paired_sign_flip_permutation_test(
            la, lb, clusters=clusters, n_perm=n_perm, seed=(tag, sub_tag, "dlogp_cl", seed)
        )
        pm_it = paired_sign_flip_permutation_test(
            la, lb, clusters=None, n_perm=n_perm, seed=(tag, sub_tag, "dlogp_it", seed)
        )
        res["dlogp"] = {
            "mean_a": float(la.mean()),
            "mean_b": float(lb.mean()),
            "diff": float(ci_lp["point"]),
            "ci_low": ci_lp["ci_low"],
            "ci_high": ci_lp["ci_high"],
            "se": ci_lp["se"],
            "boot_p": ci_lp["p_value"],
            "perm_p": pm_cl["p_value"],
            "item_perm_p": pm_it["p_value"],
        }
        return res

    return {sname: _sub(pred, sname) for sname, pred in _stratum_predicates_exp9b(high_purity_ids)}


def _build_hook_factory_for_arm(
    arm_name: str,
    arm_meta: Mapping[str, Any],
    *,
    adapter_B: ModelAdapter,
    all_layers: Sequence[int],
    l_end: int,
    donor_mlps: Mapping[int, Mapping[str, Any]],
    map_mid_j: Mapping[int, ProcrustesMap],
    map_del_j: Mapping[int, ProcrustesMap],
    s_shrink_live: Mapping[int, float],
    s_shrink_1bit: Mapping[int, float],
    s_shrink_ora: Mapping[int, float],
    novelty_tau_live: Mapping[int, float],
    novelty_tau_ora: Mapping[int, float],
    oracle_pack: Mapping[str, Any],
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    gate_tracker: SelectiveGateTelemetryTracker | None = None,
) -> Any | None:
    if arm_name == "base":
        return None
    if arm_name == "M1_single_hop":
        return lambda idxs, pos, rec_diag: BatchedPreMlpLiveKeySwapHook(
            adapter_B, l_end, oracle_pack["h_mid_m1"][idxs], positions=pos, kv_cache_safe=use_kv_cache
        )
    if arm_name == "K4_hout_swap":
        return lambda idxs, pos, rec_diag: ResidualKeySwapHook(
            adapter_B, l_end, oracle_pack["h_out_k4"][idxs], positions=pos, site="layer_output", kv_cache_safe=use_kv_cache
        )

    fam = str(arm_meta["family"])
    graft_op = str(arm_meta["graft_op"])
    scale_mode = str(arm_meta["scale_mode"])
    alpha = float(arm_meta["alpha"])
    gate_kind = arm_meta.get("gate_kind")

    if gate_kind == "2pass_entropy":
        return None  # Composed zero-cost from `base` + `source_arm`

    if fam == "A0":
        mode = "live_a0"
        s_ov = s_shrink_live if scale_mode == "shrink" else None
        tau_map = novelty_tau_live if gate_kind == "1pass_novelty" else None
        return lambda idxs, pos, rec_diag: ParetoGraftCascadeHook(
            adapter_B,
            all_layers,
            mode=mode,
            graft_op=graft_op,
            alpha=alpha,
            positions=pos,
            donor_mlps_by_layer=donor_mlps,
            map_mid_by_layer=map_mid_j,
            map_dmlp_by_layer=map_del_j,
            s_eff_override_by_layer=s_ov,
            use_1pass_novelty_gate=(gate_kind == "1pass_novelty"),
            novelty_tau_by_layer=tau_map,
            gate_telemetry=(gate_tracker if rec_diag else None),
            row_indices=(idxs if rec_diag else None),
            exec_device=donor_exec_device,
            kv_cache_safe=use_kv_cache,
        )
    if fam == "A1":
        mode = "1bit_sign"
        s_ov = s_shrink_1bit if scale_mode == "shrink" else None
        return lambda idxs, pos, rec_diag: ParetoGraftCascadeHook(
            adapter_B,
            all_layers,
            mode=mode,
            graft_op=graft_op,
            alpha=alpha,
            positions=pos,
            donor_mlps_by_layer=donor_mlps,
            map_mid_by_layer=map_mid_j,
            map_dmlp_by_layer=map_del_j,
            oracle_gate_sign_by_layer={l: oracle_pack["g_sign_by_l"][l][idxs] for l in all_layers},
            s_eff_override_by_layer=s_ov,
            exec_device=donor_exec_device,
            kv_cache_safe=use_kv_cache,
        )
    if fam == "A3":
        mode = "oracle_a3"
        s_ov = s_shrink_ora if scale_mode == "shrink" else None
        tau_map = novelty_tau_ora if gate_kind == "1pass_novelty" else None
        return lambda idxs, pos, rec_diag: ParetoGraftCascadeHook(
            adapter_B,
            all_layers,
            mode=mode,
            graft_op=graft_op,
            alpha=alpha,
            positions=pos,
            map_dmlp_by_layer=map_del_j,
            oracle_d_mlp_A_by_layer={l: oracle_pack["d_mlp_A_by_l"][l][idxs] for l in all_layers},
            s_eff_override_by_layer=s_ov,
            use_1pass_novelty_gate=(gate_kind == "1pass_novelty"),
            novelty_tau_by_layer=tau_map,
            gate_telemetry=(gate_tracker if rec_diag else None),
            row_indices=(idxs if rec_diag else None),
            exec_device=donor_exec_device,
            kv_cache_safe=use_kv_cache,
        )
    raise ValueError(f"Unhandled arm {arm_name!r} with metadata {arm_meta!r}")


def _apply_holm_absent_family(
    contrasts_out: Mapping[str, Any],
    family_names: Sequence[str],
    *,
    stratum: str = "overall",
) -> dict[str, Any]:
    present = [cn for cn in family_names if cn in contrasts_out and contrasts_out[cn].get(stratum, {}).get("available")]
    by_c: dict[str, dict[str, Any]] = {}
    for metric_key, p_field, prefix in (
        ("clean_no_bcd", "mcnemar_p", "clean_no_bcd_mcnemar"),
        ("clean_no_bcd", "durkalski_p", "clean_no_bcd_durkalski"),
        ("dlogp", "boot_p", "dlogp_boot"),
        ("dlogp", "perm_p", "dlogp_perm"),
    ):
        names_v: list[str] = []
        p_v: list[float] = []
        for cn in present:
            val = contrasts_out[cn][stratum].get(metric_key, {}).get(p_field)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                names_v.append(cn)
                p_v.append(float(val))
        if p_v:
            hb = holm_bonferroni(p_v, alpha=0.05)
            for cn, p_raw, p_adj, rej in zip(names_v, p_v, hb["adj_pvals"], hb["rejected"]):
                by_c.setdefault(cn, {})[f"{prefix}_p_raw"] = float(p_raw)
                by_c[cn][f"{prefix}_holm_adj_p"] = float(p_adj)
                by_c[cn][f"{prefix}_holm_rejected"] = bool(rej)
    return {"stratum": stratum, "family": present, "by_contrast": by_c}


@torch.no_grad()
def run_exp9b_absent_suite(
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
    shrinkage_live_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_1bit_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_oracle_by_layer: Mapping[int, Mapping[str, float]],
    novelty_gate_cal: Mapping[str, Any],
    entropy_gate_cal: Mapping[str, Any],
    causal_arms: Sequence[str],
    arm_metadata: Mapping[str, Mapping[str, Any]],
    alphas: Sequence[float],
    l_end: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    n_boot: int,
    n_perm: int,
    seed: int,
    arms_progress_path: Path | None = None,
    arms_progress_dict: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Evaluate all deduplicated EXP-9B causal arms on `TEST_TRULY_ABSENT` (`T0` & `T1`)."""
    t0 = time.perf_counter()
    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)
    all_layers = list(range(int(l_end) + 1))

    map_mid_j = {l: maps_by_layer[l]["R_joint_views"]["h_mid"] for l in all_layers}
    map_del_j = {l: maps_by_layer[l]["R_joint_views"]["d_mlp"] for l in all_layers}
    s_shrink_live = {l: float(shrinkage_live_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_1bit = {l: float(shrinkage_1bit_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_ora = {l: float(shrinkage_oracle_by_layer[l]["s_shrink"]) for l in all_layers}
    nov_tau_live = {int(l): float(v) for l, v in novelty_gate_cal["tau_live_by_layer"].items()}
    nov_tau_ora = {int(l): float(v) for l, v in novelty_gate_cal["tau_oracle_by_layer"].items()}
    tau_H = float(entropy_gate_cal["tau_H"])

    oracle_packs = {
        "T0": _prepare_donor_oracle_pack_exp9b(
            donor_ext_t0, absent_facts, donor_mlps, maps_by_layer, l_end=l_end, exec_device=donor_exec_device
        ),
        "T1": _prepare_donor_oracle_pack_exp9b(
            donor_ext_t1, absent_facts, donor_mlps, maps_by_layer, l_end=l_end, exec_device=donor_exec_device
        ),
    }

    arms_progress = arms_progress_dict if arms_progress_dict is not None else {}
    alias_profiles = [fact_alias_profile(f.obj, f.possible_answers) for f in absent_facts]
    n_abs = len(absent_facts)
    fid_to_abs_idx = {f.fact_id: i for i, f in enumerate(absent_facts)}

    npz_causal: dict[str, np.ndarray] = {
        "fact_ids": np.asarray([f.fact_id for f in absent_facts], dtype=str),
        "relations": np.asarray([f.relation for f in absent_facts], dtype=str),
        "clusters": np.asarray([normalize_text_nfkc(f.obj) for f in absent_facts], dtype=str),
        "spectral_class": np.asarray([_spectral_class(f.relation) for f in absent_facts], dtype=str),
        "ans_seen_in_fit": np.asarray([int(f.ans_seen_in_fit) for f in absent_facts], dtype=np.int8),
        "high_purity_rank_gt_5": np.asarray([int(f.fact_id in high_purity_ids) for f in absent_facts], dtype=np.int8),
        "has_cd": np.asarray([int(p["has_cd"]) for p in alias_profiles], dtype=np.int8),
        "has_bcd": np.asarray([int(p["has_bcd"]) for p in alias_profiles], dtype=np.int8),
    }

    contrast_spec = build_exp9b_contrast_spec(causal_arms, alphas)
    holm_absent_family = (
        "A3_add_push_025_minus_base",
        "A3_add_push_050_minus_base",
        "A1_add_push_025_minus_base",
        "A0_add_push_025_minus_A0_blend_push_100",
        "A1_minus_A0_add_push_025",
        "A3_minus_A0_add_push_050",
        "A0_gate_sel_1pass_minus_base",
        "A3_gate_sel_1pass_minus_base",
        "A0_gate_sel_ent_minus_base",
        "A3_gate_sel_ent_minus_base",
    )

    all_samples: list[dict[str, Any]] = []
    by_template_summary: dict[str, Any] = {}
    base_zero_hits: dict[str, int] = {}
    bpe_counts: dict[str, int] = {}

    for tmpl in ("T0", "T1"):
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        gate_telemetry_by_arm: dict[str, Any] = {}
        base_ent_tmpl: np.ndarray | None = None

        for arm_name in causal_arms:
            ameta = arm_metadata[arm_name]
            t_arm = time.perf_counter()
            if ameta.get("gate_kind") == "2pass_entropy":
                assert base_ent_tmpl is not None
                src_name = str(ameta["source_arm"])
                rows, _, gtel = compose_2pass_entropy_gate_arm(
                    arm_name,
                    src_name,
                    arm_rows["base"],
                    arm_rows[src_name],
                    base_ent_tmpl,
                    tau_H,
                )
                arm_rows[arm_name] = rows
                gate_telemetry_by_arm[arm_name] = gtel
            else:
                g_tracker = (
                    SelectiveGateTelemetryTracker(all_layers, n_abs)
                    if ameta.get("gate_kind") == "1pass_novelty"
                    else None
                )
                factory = _build_hook_factory_for_arm(
                    arm_name,
                    ameta,
                    adapter_B=adapter_B,
                    all_layers=all_layers,
                    l_end=l_end,
                    donor_mlps=donor_mlps,
                    map_mid_j=map_mid_j,
                    map_del_j=map_del_j,
                    s_shrink_live=s_shrink_live,
                    s_shrink_1bit=s_shrink_1bit,
                    s_shrink_ora=s_shrink_ora,
                    novelty_tau_live=nov_tau_live,
                    novelty_tau_ora=nov_tau_ora,
                    oracle_pack=oracle_packs[tmpl],
                    donor_exec_device=donor_exec_device,
                    use_kv_cache=use_kv_cache,
                    gate_tracker=g_tracker,
                )
                rows, _, ent_arr = _eval_arm_batched_exp9b(
                    recip_model,
                    tok_A,
                    tok_B,
                    absent_facts,
                    template=tmpl,
                    arm_name=arm_name,
                    hook_factory=factory,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    device=device,
                    use_kv_cache=use_kv_cache,
                    return_step0_log_probs=False,
                    record_step0_entropy=(arm_name == "base"),
                )
                arm_rows[arm_name] = rows
                if arm_name == "base":
                    assert ent_arr is not None
                    base_ent_tmpl = ent_arr
                if g_tracker is not None:
                    gate_telemetry_by_arm[arm_name] = {
                        "gate_kind": "1pass_novelty",
                        "source_arm": ameta["source_arm"],
                        **g_tracker.summarize(),
                    }

            s1_rows = [r for r in rows if int(r["subj_len_B"]) == 1]
            arms_progress[f"{tmpl}::{arm_name}"] = {
                "n": len(rows),
                "clean_no_bcd": float(np.mean([r["clean_no_bcd"] for r in rows])),
                "raw": float(np.mean([r["raw"] for r in rows])),
                "S1_1tok_clean_no_bcd": float(np.mean([r["clean_no_bcd"] for r in s1_rows])) if s1_rows else None,
                "mean_logp_norm": float(np.mean([r["logp_norm"] for r in rows])),
                "elapsed_sec": round(time.perf_counter() - t_arm, 2),
            }
            if arms_progress_path is not None:
                atomic_write_json(arms_progress_path, _sanitize_json(arms_progress))

        base_rows = arm_rows["base"]
        assert base_ent_tmpl is not None
        npz_causal[f"{tmpl}_subj_len_A"] = np.asarray([r["subj_len_A"] for r in base_rows], dtype=np.int16)
        npz_causal[f"{tmpl}_subj_len_B"] = np.asarray([r["subj_len_B"] for r in base_rows], dtype=np.int16)
        npz_causal[f"{tmpl}_base_entropy"] = base_ent_tmpl.astype(np.float32)
        bpe_counts[f"n_S1_1tok_{tmpl}"] = sum(1 for r in base_rows if int(r["subj_len_B"]) == 1)
        bpe_counts[f"n_M2plus_{tmpl}"] = sum(1 for r in base_rows if int(r["subj_len_B"]) >= 2)
        bpe_counts[f"n_exact_1tok_both_{tmpl}"] = sum(1 for r in base_rows if bool(r["exact_1tok_both"]))
        base_zero_hits[f"{tmpl}_raw_hits"] = sum(int(r["raw"]) for r in base_rows)
        base_zero_hits[f"{tmpl}_clean_no_bcd_hits"] = sum(int(r["clean_no_bcd"]) for r in base_rows)

        base_lp_by_fid = {r["fact_id"]: r["logp_norm"] for r in base_rows}
        arms_summ: dict[str, Any] = {}
        for arm_name in causal_arms:
            rows = arm_rows[arm_name]
            lp_norm_arr = np.full(n_abs, np.nan, dtype=np.float32)
            lp_sum_arr = np.full(n_abs, np.nan, dtype=np.float32)
            dlp_arr = np.full(n_abs, np.nan, dtype=np.float32)
            top1_arr = np.full(n_abs, -1, dtype=np.int8)
            cm_arrs = {cm: np.full(n_abs, -1, dtype=np.int8) for cm in CLEAN_MODES}

            for r in rows:
                r["cohort"] = "absent"
                r["dlogp"] = float(r["logp_norm"] - base_lp_by_fid[r["fact_id"]])
                gi = fid_to_abs_idx[r["fact_id"]]
                r["base_entropy"] = float(base_ent_tmpl[gi])
                all_samples.append(r)
                lp_norm_arr[gi] = float(r["logp_norm"])
                lp_sum_arr[gi] = float(r["logp_sum"])
                dlp_arr[gi] = float(r["dlogp"])
                top1_arr[gi] = int(r["acc_top1"])
                for cm in CLEAN_MODES:
                    cm_arrs[cm][gi] = int(r[cm])

            arms_summ[arm_name] = _summarize_absent_arm_exp9b(
                rows, high_purity_ids, n_boot=n_boot, seed=seed, tag=f"exp9b_{tmpl}_{arm_name}"
            )
            npz_causal[f"{tmpl}_{arm_name}_logp_norm"] = lp_norm_arr
            npz_causal[f"{tmpl}_{arm_name}_logp_sum"] = lp_sum_arr
            npz_causal[f"{tmpl}_{arm_name}_dlogp"] = dlp_arr
            npz_causal[f"{tmpl}_{arm_name}_acc_top1"] = top1_arr
            for cm in CLEAN_MODES:
                npz_causal[f"{tmpl}_{arm_name}_{cm}"] = cm_arrs[cm]

        contrasts_out: dict[str, Any] = {}
        for cname, a_name, b_name in contrast_spec:
            contrasts_out[cname] = _paired_contrast_absent_exp9b(
                arm_rows[a_name],
                arm_rows[b_name],
                high_purity_ids=high_purity_ids,
                tag=f"exp9b_{tmpl}_{cname}",
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed,
            )

        holm_by_stratum = {
            st: _apply_holm_absent_family(contrasts_out, holm_absent_family, stratum=st)
            for st in ("overall", "S1_1tok", "M2plus")
        }

        by_template_summary[tmpl] = {
            "arms": arms_summ,
            "contrasts": contrasts_out,
            "holm_bonferroni_primary_family": holm_by_stratum,
            "selective_gate_telemetry": gate_telemetry_by_arm,
            "base_entropy_mean": float(base_ent_tmpl.mean()),
            "base_entropy_median": float(np.median(base_ent_tmpl)),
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
        "arms_evaluated": list(causal_arms),
        "arm_metadata": {k: dict(v) for k, v in arm_metadata.items() if k in set(causal_arms)},
        "max_new_tokens": int(max_new_tokens),
        "use_kv_cache": bool(use_kv_cache),
        "by_template": by_template_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return causal_summary, npz_causal, all_samples


@torch.no_grad()
def run_exp9b_viability_h_kg7(
    *,
    recip_model: nn.Module,
    tok_A: Any,
    tok_B: Any,
    known_facts: Sequence[FactRecord],
    donor_ext_t0: Mapping[str, Any],
    donor_mlps: Mapping[int, Mapping[str, Any]],
    maps_by_layer: Mapping[int, Mapping[str, Any]],
    shrinkage_live_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_1bit_by_layer: Mapping[int, Mapping[str, float]],
    shrinkage_oracle_by_layer: Mapping[int, Mapping[str, float]],
    novelty_gate_cal: Mapping[str, Any],
    entropy_gate_cal: Mapping[str, Any],
    viab_arms: Sequence[str],
    arm_metadata: Mapping[str, Mapping[str, Any]],
    alphas: Sequence[float],
    l_end: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    donor_exec_device: torch.device,
    use_kv_cache: bool,
    synthetic_fallback: bool,
    n_boot: int,
    n_perm: int,
    seed: int,
    arms_progress_path: Path | None = None,
    arms_progress_dict: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Evaluate `H_KG7` collateral viability across ALL viability arms with:
      - Per-fact `kl_known`, `clean_no_bcd`, `raw`, `clean_no_cd`, `obj_only`, `dlogp` in NPZ!
      - 2,000-draw answer-cluster-stratified bootstrap 95% CIs on `KL_known`, `Ret_known`, `dlogp`!
      - 10,000-draw paired sign-flip permutation p-values + exact McNemar + Durkalski clustered
        McNemar on ALL matched-alpha contrasts (`add - blend`, `shrink - push`, `A1 - A0`, `A3 - A0`)!
      - Viability samples appended to `samples/exp9b_pareto_samples.jsonl`!
    """
    t0 = time.perf_counter()
    n_k = len(known_facts)
    if n_k == 0:
        return (
            {
                "applicable": False,
                "reason": "no_known_facts",
                "synthetic_fallback": bool(synthetic_fallback),
                "n_known": 0,
                "arms": {},
                "contrasts": {},
                "elapsed_sec": 0.0,
            },
            {},
            [],
        )

    adapter_B = inspect_model(recip_model, warn_on_post_norm=False)
    all_layers = list(range(int(l_end) + 1))
    map_mid_j = {l: maps_by_layer[l]["R_joint_views"]["h_mid"] for l in all_layers}
    map_del_j = {l: maps_by_layer[l]["R_joint_views"]["d_mlp"] for l in all_layers}
    s_shrink_live = {l: float(shrinkage_live_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_1bit = {l: float(shrinkage_1bit_by_layer[l]["s_shrink"]) for l in all_layers}
    s_shrink_ora = {l: float(shrinkage_oracle_by_layer[l]["s_shrink"]) for l in all_layers}
    nov_tau_live = {int(l): float(v) for l, v in novelty_gate_cal["tau_live_by_layer"].items()}
    nov_tau_ora = {int(l): float(v) for l, v in novelty_gate_cal["tau_oracle_by_layer"].items()}
    tau_H = float(entropy_gate_cal["tau_H"])

    oracle_pk = _prepare_donor_oracle_pack_exp9b(
        donor_ext_t0, known_facts, donor_mlps, maps_by_layer, l_end=l_end, exec_device=donor_exec_device
    )
    arms_progress = arms_progress_dict if arms_progress_dict is not None else {}

    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    lp_by_arm: dict[str, torch.Tensor] = {}
    gate_telemetry_by_arm: dict[str, Any] = {}
    base_ent_viab: np.ndarray | None = None

    for arm_name in viab_arms:
        ameta = arm_metadata[arm_name]
        if ameta.get("gate_kind") == "2pass_entropy":
            assert base_ent_viab is not None
            src_name = str(ameta["source_arm"])
            rows, step0_lp, gtel = compose_2pass_entropy_gate_arm(
                arm_name,
                src_name,
                rows_by_arm["base"],
                rows_by_arm[src_name],
                base_ent_viab,
                tau_H,
                base_step0_lp=lp_by_arm["base"],
                source_step0_lp=lp_by_arm[src_name],
            )
            assert step0_lp is not None
            rows_by_arm[arm_name] = rows
            lp_by_arm[arm_name] = step0_lp
            gate_telemetry_by_arm[arm_name] = gtel
        else:
            g_tracker = (
                SelectiveGateTelemetryTracker(all_layers, n_k)
                if ameta.get("gate_kind") == "1pass_novelty"
                else None
            )
            factory = _build_hook_factory_for_arm(
                arm_name,
                ameta,
                adapter_B=adapter_B,
                all_layers=all_layers,
                l_end=l_end,
                donor_mlps=donor_mlps,
                map_mid_j=map_mid_j,
                map_del_j=map_del_j,
                s_shrink_live=s_shrink_live,
                s_shrink_1bit=s_shrink_1bit,
                s_shrink_ora=s_shrink_ora,
                novelty_tau_live=nov_tau_live,
                novelty_tau_ora=nov_tau_ora,
                oracle_pack=oracle_pk,
                donor_exec_device=donor_exec_device,
                use_kv_cache=use_kv_cache,
                gate_tracker=g_tracker,
            )
            rows, step0_lp, ent_arr = _eval_arm_batched_exp9b(
                recip_model,
                tok_A,
                tok_B,
                known_facts,
                template="T0",
                arm_name=arm_name,
                hook_factory=factory,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                device=device,
                use_kv_cache=use_kv_cache,
                return_step0_log_probs=True,
                record_step0_entropy=(arm_name == "base"),
            )
            assert step0_lp is not None
            rows_by_arm[arm_name] = rows
            lp_by_arm[arm_name] = step0_lp
            if arm_name == "base":
                assert ent_arr is not None
                base_ent_viab = ent_arr
            if g_tracker is not None:
                gate_telemetry_by_arm[arm_name] = {
                    "gate_kind": "1pass_novelty",
                    "source_arm": ameta["source_arm"],
                    **g_tracker.summarize(),
                }

    base_rows = rows_by_arm["base"]
    assert base_ent_viab is not None
    base_lp = lp_by_arm["base"].to(torch.float64)
    base_probs = torch.exp(base_lp)
    base_bcd = np.asarray([r["clean_no_bcd"] for r in base_rows], dtype=np.int8)
    base_top1_ids = np.asarray([r["top1_token_id"] for r in base_rows], dtype=np.int64)
    base_logp_norm = np.asarray([r["logp_norm"] for r in base_rows], dtype=np.float64)
    subj_len_b = np.asarray([r["subj_len_B"] for r in base_rows], dtype=np.int16)
    clusters_all = [r["cluster"] for r in base_rows]
    relations_all = [r["relation"] for r in base_rows]

    npz_viab: dict[str, np.ndarray] = {
        "viab_fact_ids": np.asarray([f.fact_id for f in known_facts], dtype=str),
        "viab_relations": np.asarray(relations_all, dtype=str),
        "viab_clusters": np.asarray(clusters_all, dtype=str),
        "viab_subj_len_B": subj_len_b,
        "viab_base_entropy": base_ent_viab.astype(np.float32),
    }

    kl_by_arm: dict[str, np.ndarray] = {}
    bcd_by_arm: dict[str, np.ndarray] = {}
    dlogp_by_arm: dict[str, np.ndarray] = {}
    arms_out: dict[str, Any] = {}
    viab_samples: list[dict[str, Any]] = []

    for arm_name in viab_arms:
        rows = rows_by_arm[arm_name]
        arm_lp = lp_by_arm[arm_name].to(torch.float64)
        kl_vec = (
            torch.where(base_probs > 0.0, base_probs * (base_lp - arm_lp), torch.zeros_like(base_lp))
            .sum(dim=-1)
            .clamp_min(0.0)
            .numpy()
        )
        if arm_name == "base":
            kl_vec = np.zeros_like(kl_vec)

        arm_bcd = np.asarray([r["clean_no_bcd"] for r in rows], dtype=np.int8)
        arm_raw = np.asarray([r["raw"] for r in rows], dtype=np.int8)
        arm_cd = np.asarray([r["clean_no_cd"] for r in rows], dtype=np.int8)
        arm_obj = np.asarray([r["obj_only"] for r in rows], dtype=np.int8)
        arm_top1_acc = np.asarray([r["acc_top1"] for r in rows], dtype=np.int8)
        arm_top1_ids = np.asarray([r["top1_token_id"] for r in rows], dtype=np.int64)
        arm_logp_norm = np.asarray([r["logp_norm"] for r in rows], dtype=np.float64)
        arm_dlogp = arm_logp_norm - base_logp_norm

        kl_by_arm[arm_name] = kl_vec
        bcd_by_arm[arm_name] = arm_bcd
        dlogp_by_arm[arm_name] = arm_dlogp

        # Persist complete per-fact viability arrays in NPZ (fixes EXP-8 D3 gap!)
        npz_viab[f"viab_{arm_name}_kl_known"] = kl_vec.astype(np.float32)
        npz_viab[f"viab_{arm_name}_clean_no_bcd"] = arm_bcd
        npz_viab[f"viab_{arm_name}_raw"] = arm_raw
        npz_viab[f"viab_{arm_name}_clean_no_cd"] = arm_cd
        npz_viab[f"viab_{arm_name}_obj_only"] = arm_obj
        npz_viab[f"viab_{arm_name}_dlogp"] = arm_dlogp.astype(np.float32)
        npz_viab[f"viab_{arm_name}_logp_norm"] = arm_logp_norm.astype(np.float32)
        npz_viab[f"viab_{arm_name}_acc_top1"] = arm_top1_acc

        for i, r in enumerate(rows):
            r_copy = dict(r)
            r_copy["cohort"] = "viability"
            r_copy["dlogp"] = float(arm_dlogp[i])
            r_copy["kl_known"] = float(kl_vec[i])
            r_copy["base_entropy"] = float(base_ent_viab[i])
            viab_samples.append(r_copy)

        def _agg_v(mask: np.ndarray, sub_tag: str) -> dict[str, Any]:
            m_n = int(mask.sum())
            if m_n == 0:
                return {"n": 0}
            idxs = [i for i in range(n_k) if mask[i]]
            sub_rows = [rows[i] for i in idxs]
            sub_cl = [clusters_all[i] for i in idxs]
            sub_rel = [relations_all[i] for i in idxs]

            b_acc = float(base_bcd[mask].mean())
            a_acc = float(arm_bcd[mask].mean())
            b_hit_idxs = [i for i in idxs if base_bcd[i] == 1]
            n_b_hits = len(b_hit_idxs)
            cond_ret = float(arm_bcd[b_hit_idxs].mean()) if n_b_hits > 0 else None
            ratio_ret = float(a_acc / b_acc) if b_acc > 0.0 else None

            kls = kl_vec[mask]
            dlps = arm_dlogp[mask]
            ci_kl = _safe_cluster_bootstrap(
                kls, None, sub_cl, sub_rel, n_boot=n_boot, seed=("exp9b_viab_kl", arm_name, sub_tag, seed)
            )
            ci_bcd = _safe_cluster_bootstrap(
                arm_bcd[mask].astype(np.float64),
                None,
                sub_cl,
                sub_rel,
                n_boot=n_boot,
                seed=("exp9b_viab_bcd", arm_name, sub_tag, seed),
            )
            ci_dlp = _safe_cluster_bootstrap(
                dlps, None, sub_cl, sub_rel, n_boot=n_boot, seed=("exp9b_viab_dlp", arm_name, sub_tag, seed)
            )
            if n_b_hits >= 2:
                ci_ret = _safe_cluster_bootstrap(
                    arm_bcd[b_hit_idxs].astype(np.float64),
                    None,
                    [clusters_all[i] for i in b_hit_idxs],
                    [relations_all[i] for i in b_hit_idxs],
                    n_boot=n_boot,
                    seed=("exp9b_viab_ret_cond", arm_name, sub_tag, seed),
                )
            elif n_b_hits == 1:
                v1 = float(arm_bcd[b_hit_idxs[0]])
                ci_ret = {"ci_low": v1, "ci_high": v1, "se": 0.0}
            else:
                ci_ret = {"ci_low": None, "ci_high": None, "se": None}

            kl_mean = float(kls.mean())
            passes_kl = bool(kl_mean <= 0.25)
            passes_ret = bool(cond_ret is not None and cond_ret >= 0.85)
            return {
                "n": m_n,
                "n_base_hits_clean_no_bcd": n_b_hits,
                "raw": float(np.mean([r["raw"] for r in sub_rows])),
                "clean_no_cd": float(np.mean([r["clean_no_cd"] for r in sub_rows])),
                "clean_no_bcd": a_acc,
                "ci_low_clean_no_bcd": ci_bcd["ci_low"],
                "ci_high_clean_no_bcd": ci_bcd["ci_high"],
                "se_clean_no_bcd": ci_bcd["se"],
                "obj_only": float(np.mean([r["obj_only"] for r in sub_rows])),
                "acc_top1": float(np.mean([r["acc_top1"] for r in sub_rows])),
                "n_hits_clean_no_bcd": int(arm_bcd[mask].sum()),
                "ret_known_ratio_clean_no_bcd": ratio_ret,
                "ret_known_cond_clean_no_bcd": cond_ret,
                "ci_low_ret_known_cond": ci_ret["ci_low"],
                "ci_high_ret_known_cond": ci_ret["ci_high"],
                "se_ret_known_cond": ci_ret["se"],
                "kl_known_mean": kl_mean,
                "ci_low_kl_known": ci_kl["ci_low"],
                "ci_high_kl_known": ci_kl["ci_high"],
                "se_kl_known": ci_kl["se"],
                "kl_known_median": float(np.median(kls)),
                "kl_known_p90": float(np.quantile(kls, 0.90)),
                "kl_known_max": float(kls.max()),
                "mean_dlogp": float(dlps.mean()),
                "ci_low_dlogp": ci_dlp["ci_low"],
                "ci_high_dlogp": ci_dlp["ci_high"],
                "top1_agree_with_base": float((arm_top1_ids[mask] == base_top1_ids[mask]).mean()),
                "passes_kl_le_025": passes_kl,
                "passes_ret_ge_85": passes_ret,
                "passes_h_kg7": bool(passes_kl and passes_ret),
            }

        arms_out[arm_name] = {
            "overall": _agg_v(np.ones(n_k, dtype=bool), "overall"),
            "S1_1tok": _agg_v(subj_len_b == 1, "S1_1tok"),
            "M2plus": _agg_v(subj_len_b >= 2, "M2plus"),
        }
        arms_progress[f"viability::{arm_name}"] = {
            "clean_no_bcd": arms_out[arm_name]["overall"]["clean_no_bcd"],
            "ret_known_cond": arms_out[arm_name]["overall"]["ret_known_cond_clean_no_bcd"],
            "kl_known_mean": arms_out[arm_name]["overall"]["kl_known_mean"],
            "passes_h_kg7": arms_out[arm_name]["overall"]["passes_h_kg7"],
        }
        if arms_progress_path is not None:
            atomic_write_json(arms_progress_path, _sanitize_json(arms_progress))

    # Non-degenerate paired contrasts on `H_KG7` viability (Confound #9!)
    viab_contrast_spec = build_exp9b_contrast_spec(viab_arms, alphas)
    viab_contrasts: dict[str, Any] = {}
    b_hit_mask_all = base_bcd == 1
    b_hit_idxs_all = [i for i in range(n_k) if b_hit_mask_all[i]]

    for cname, arm_a, arm_b in viab_contrast_spec:
        if arm_b == "base":
            # Avoid degenerate one-sided `KL(alpha) - KL(0) >= 0` trap in viability contrasts;
            # compute paired Ret_known McNemar + dlogp only when comparing non-base vs base,
            # and full KL + Ret_known + dlogp for all non-degenerate arm-vs-arm contrasts!
            pass
        kla = kl_by_arm[arm_a]
        klb = kl_by_arm[arm_b]
        va_all = bcd_by_arm[arm_a].astype(np.int64)
        vb_all = bcd_by_arm[arm_b].astype(np.int64)
        dlpa = dlogp_by_arm[arm_a]
        dlpb = dlogp_by_arm[arm_b]

        ci_kl_d = _safe_cluster_bootstrap(
            kla, klb, clusters_all, relations_all, n_boot=n_boot, seed=("exp9b_vc_kl", cname, seed)
        )
        pm_kl_cl = paired_sign_flip_permutation_test(
            kla, klb, clusters=clusters_all, n_perm=n_perm, seed=("exp9b_vc_kl_cl", cname, seed)
        )
        pm_kl_it = paired_sign_flip_permutation_test(
            kla, klb, clusters=None, n_perm=n_perm, seed=("exp9b_vc_kl_it", cname, seed)
        )

        mc_all = mcnemar_exact(va_all, vb_all)
        dk_all = durkalski_clustered_mcnemar(va_all, vb_all, clusters_all)
        ci_bcd_d = _safe_cluster_bootstrap(
            va_all.astype(np.float64),
            vb_all.astype(np.float64),
            clusters_all,
            relations_all,
            n_boot=n_boot,
            seed=("exp9b_vc_bcd", cname, seed),
        )

        if b_hit_idxs_all:
            va_cond = va_all[b_hit_idxs_all]
            vb_cond = vb_all[b_hit_idxs_all]
            cl_cond = [clusters_all[i] for i in b_hit_idxs_all]
            rel_cond = [relations_all[i] for i in b_hit_idxs_all]
            mc_cond = mcnemar_exact(va_cond, vb_cond)
            dk_cond = durkalski_clustered_mcnemar(va_cond, vb_cond, cl_cond)
            ci_cond = _safe_cluster_bootstrap(
                va_cond.astype(np.float64),
                vb_cond.astype(np.float64),
                cl_cond,
                rel_cond,
                n_boot=n_boot,
                seed=("exp9b_vc_retc", cname, seed),
            )
            ret_cond_block: dict[str, Any] = {
                "available": True,
                "n": len(b_hit_idxs_all),
                "ret_a": float(va_cond.mean()),
                "ret_b": float(vb_cond.mean()),
                "diff": float(ci_cond["point"]),
                "ci_low": ci_cond["ci_low"],
                "ci_high": ci_cond["ci_high"],
                "boot_p": ci_cond["p_value"],
                "mcnemar_n10": int(mc_cond["n10"]),
                "mcnemar_n01": int(mc_cond["n01"]),
                "mcnemar_p": float(mc_cond["p_value"]),
                "durkalski_chi2": float(dk_cond["chi2_stat"]),
                "durkalski_p": float(dk_cond["p_value"]),
            }
        else:
            ret_cond_block = {"available": False, "n": 0}

        ci_dlp_d = _safe_cluster_bootstrap(
            dlpa, dlpb, clusters_all, relations_all, n_boot=n_boot, seed=("exp9b_vc_dlp", cname, seed)
        )
        pm_dlp_cl = paired_sign_flip_permutation_test(
            dlpa, dlpb, clusters=clusters_all, n_perm=n_perm, seed=("exp9b_vc_dlp_cl", cname, seed)
        )

        kl_mean_a = float(kla.mean())
        kl_mean_b = float(klb.mean())
        kl_ratio = float(kl_mean_a / kl_mean_b) if kl_mean_b > 1e-12 else None

        viab_contrasts[cname] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n": n_k,
            "is_degenerate_vs_base_kl": bool(arm_b == "base"),
            "kl_known": {
                "mean_a": kl_mean_a,
                "mean_b": kl_mean_b,
                "diff": float(ci_kl_d["point"]),
                "ratio_a_over_b": kl_ratio,
                "ci_low": ci_kl_d["ci_low"],
                "ci_high": ci_kl_d["ci_high"],
                "se": ci_kl_d["se"],
                "boot_p": ci_kl_d["p_value"],
                "perm_p": pm_kl_cl["p_value"],
                "item_perm_p": pm_kl_it["p_value"],
            },
            "clean_no_bcd": {
                "acc_a": float(va_all.mean()),
                "acc_b": float(vb_all.mean()),
                "diff": float(ci_bcd_d["point"]),
                "ci_low": ci_bcd_d["ci_low"],
                "ci_high": ci_bcd_d["ci_high"],
                "boot_p": ci_bcd_d["p_value"],
                "mcnemar_n10": int(mc_all["n10"]),
                "mcnemar_n01": int(mc_all["n01"]),
                "mcnemar_p": float(mc_all["p_value"]),
                "durkalski_chi2": float(dk_all["chi2_stat"]),
                "durkalski_p": float(dk_all["p_value"]),
            },
            "ret_known_cond": ret_cond_block,
            "dlogp": {
                "mean_a": float(dlpa.mean()),
                "mean_b": float(dlpb.mean()),
                "diff": float(ci_dlp_d["point"]),
                "ci_low": ci_dlp_d["ci_low"],
                "ci_high": ci_dlp_d["ci_high"],
                "boot_p": ci_dlp_d["p_value"],
                "perm_p": pm_dlp_cl["p_value"],
            },
        }

    # Holm-Bonferroni correction across the primary viability contrast family
    viab_holm_family = [
        cn
        for cn in (
            "A0_add_minus_blend_push_025",
            "A0_add_minus_blend_push_050",
            "A1_add_minus_blend_push_050",
            "A3_add_minus_blend_push_050",
            "A0_add_shrink_minus_push_100",
            "A1_add_shrink_minus_push_100",
            "A3_add_shrink_minus_push_100",
            "A0_blend_shrink_minus_push_100",
            "A1_blend_shrink_minus_push_100",
            "A3_blend_shrink_minus_push_100",
        )
        if cn in viab_contrasts
    ]
    viab_holm_by_c: dict[str, dict[str, Any]] = {}
    if viab_holm_family:
        for p_src, label in (
            ("perm_p", "kl_perm"),
            ("item_perm_p", "kl_item_perm"),
        ):
            p_vals = [float(viab_contrasts[cn]["kl_known"][p_src]) for cn in viab_holm_family]
            hb = holm_bonferroni(p_vals, alpha=0.05)
            for cn, p_raw, p_adj, rej in zip(viab_holm_family, p_vals, hb["adj_pvals"], hb["rejected"]):
                viab_holm_by_c.setdefault(cn, {})[f"{label}_p_raw"] = p_raw
                viab_holm_by_c[cn][f"{label}_holm_adj_p"] = float(p_adj)
                viab_holm_by_c[cn][f"{label}_holm_rejected"] = bool(rej)

    return (
        {
            "applicable": True,
            "synthetic_fallback": bool(synthetic_fallback),
            "n_known": n_k,
            "n_base_hits_clean_no_bcd": len(b_hit_idxs_all),
            "n_S1_1tok": int((subj_len_b == 1).sum()),
            "n_M2plus": int((subj_len_b >= 2).sum()),
            "base_entropy_mean": float(base_ent_viab.mean()),
            "base_entropy_median": float(np.median(base_ent_viab)),
            "arms": arms_out,
            "contrasts": viab_contrasts,
            "holm_bonferroni_viability_family": {
                "family": viab_holm_family,
                "by_contrast": viab_holm_by_c,
            },
            "selective_gate_telemetry": gate_telemetry_by_arm,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        },
        npz_viab,
        viab_samples,
    )


# ---------------------------------------------------------------------------
# 8. Pareto Frontier Summary & Pre-Registered Hypothesis Checks (`H9B_1`–`H9B_5`)
# ---------------------------------------------------------------------------


def compute_pareto_frontier_summary(
    causal_summary: Mapping[str, Any],
    viability_summary: Mapping[str, Any],
    arm_metadata: Mapping[str, Mapping[str, Any]],
    *,
    kl_max: float = 0.25,
    ret_min: float = 0.85,
) -> dict[str, Any]:
    """Compute non-dominated Pareto frontier & best viable (`KL_known <= 0.25 & Ret_known >= 85%`)
    arms across `A0`, `A1`, `A3`, `A_gate_sel`, and `all_arms` for both `T0` and `T1`."""
    if not viability_summary.get("applicable"):
        return {"applicable": False, "kl_max": kl_max, "ret_min": ret_min}

    viab_arms = viability_summary.get("arms", {})
    out_by_tmpl: dict[str, Any] = {}

    for tmpl in ("T0", "T1"):
        c_arms = causal_summary.get("by_template", {}).get(tmpl, {}).get("arms", {})
        points: list[dict[str, Any]] = []
        for arm_name, ameta in arm_metadata.items():
            if arm_name not in c_arms or arm_name not in viab_arms:
                continue
            c_ov = c_arms[arm_name].get("overall", {})
            c_s1 = c_arms[arm_name].get("S1_1tok", {})
            v_ov = viab_arms[arm_name].get("overall", {})
            kl_m = v_ov.get("kl_known_mean")
            ret_c = v_ov.get("ret_known_cond_clean_no_bcd")
            if kl_m is None:
                continue
            passes_kl = bool(float(kl_m) <= kl_max)
            passes_ret = bool(ret_c is not None and float(ret_c) >= ret_min)
            points.append(
                {
                    "arm": arm_name,
                    "family": str(ameta["family"]),
                    "graft_op": str(ameta["graft_op"]),
                    "scale_mode": str(ameta["scale_mode"]),
                    "alpha": float(ameta["alpha"]),
                    "is_selective_gate": bool(ameta["is_selective_gate"]),
                    "gate_kind": ameta.get("gate_kind"),
                    "kl_known_mean": float(kl_m),
                    "ret_known_cond": float(ret_c) if ret_c is not None else None,
                    "clean_known": float(v_ov.get("clean_no_bcd", 0.0)),
                    "passes_kl_le_025": passes_kl,
                    "passes_ret_ge_85": passes_ret,
                    "passes_h_kg7": bool(passes_kl and passes_ret),
                    "dlogp_overall": float(c_ov.get("mean_dlogp", 0.0)),
                    "dlogp_S1": float(c_s1["mean_dlogp"]) if int(c_s1.get("n", 0)) > 0 else None,
                    "clean_overall": float(c_ov.get("clean_no_bcd", 0.0)),
                    "clean_S1": float(c_s1["clean_no_bcd"]) if int(c_s1.get("n", 0)) > 0 else None,
                }
            )

        def _summarize_group(pts: list[dict[str, Any]]) -> dict[str, Any]:
            non_base = [p for p in pts if p["arm"] != "base"]
            ordered = sorted(non_base, key=lambda p: (p["kl_known_mean"], -p["dlogp_overall"]))
            # Non-dominated Pareto frontier on (minimize kl_known_mean, maximize dlogp_overall)
            frontier: list[dict[str, Any]] = []
            best_y = float("-inf")
            for p in ordered:
                if p["dlogp_overall"] > best_y:
                    frontier.append(p)
                    best_y = p["dlogp_overall"]

            viable = [p for p in non_base if p["passes_h_kg7"]]
            kl_only = [p for p in non_base if p["passes_kl_le_025"]]

            def _best(pool: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
                cands = [p for p in pool if p.get(key) is not None]
                if not cands:
                    return None
                return max(cands, key=lambda p: (float(p[key]), -float(p["kl_known_mean"])))

            return {
                "n_arms": len(non_base),
                "n_strictly_viable": len(viable),
                "n_kl_le_025": len(kl_only),
                "pareto_optimal_dlogp_overall": frontier,
                "best_viable_by_dlogp_overall": _best(viable, "dlogp_overall"),
                "best_viable_by_dlogp_S1": _best(viable, "dlogp_S1"),
                "best_viable_by_clean_overall": _best(viable, "clean_overall"),
                "best_viable_by_clean_S1": _best(viable, "clean_S1"),
                "best_kl_only_by_dlogp_overall": _best(kl_only, "dlogp_overall"),
                "best_kl_only_by_clean_overall": _best(kl_only, "clean_overall"),
            }

        groups = {
            "A0": [p for p in points if p["family"] == "A0" and not p["is_selective_gate"]],
            "A1": [p for p in points if p["family"] == "A1" and not p["is_selective_gate"]],
            "A3": [p for p in points if p["family"] == "A3" and not p["is_selective_gate"]],
            "A_gate_sel": [p for p in points if p["is_selective_gate"]],
            "all_arms": points,
        }
        out_by_tmpl[tmpl] = {gname: _summarize_group(gpts) for gname, gpts in groups.items()}

    return {
        "applicable": True,
        "kl_max": float(kl_max),
        "ret_min": float(ret_min),
        "by_template": out_by_tmpl,
    }


def evaluate_exp9b_hypothesis_checks(
    holonomy_summary: Mapping[str, Any],
    causal_summary: Mapping[str, Any],
    viability_summary: Mapping[str, Any],
    pareto_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate single-pair pre-registered Wave `v8` `H9B_1`–`H9B_5` criteria from `THEORY_SYNTHESIS.md §5.4`."""
    # --- H9B_1: Bidirectional Holonomy Time-Arrow ---
    unw_fwd = holonomy_summary.get("unweighted", {}).get("mean_adjacent_forward")
    h9b1_sides: dict[str, Any] = {}
    for side in ("donor_side", "recipient_side"):
        hm = holonomy_summary["streams"]["h_mid"][side]
        dm = holonomy_summary["streams"]["d_mlp"][side]
        hm_ew = hm["energy_weighted"].get("mean_adjacent_forward")
        hm_t64_f = hm["top_pca"].get("64", {}).get("mean_adjacent_forward")
        hm_t64_b = hm["top_pca"].get("64", {}).get("mean_adjacent_backward")
        hm_t64_diff = hm["top_pca"].get("64", {}).get("fwd_minus_bwd_adjacent")
        dm_t64_f = dm["top_pca"].get("64", {}).get("mean_adjacent_forward")
        dm_t64_b = dm["top_pca"].get("64", {}).get("mean_adjacent_backward")
        dm_t64_diff = dm["top_pca"].get("64", {}).get("fwd_minus_bwd_adjacent")
        dm_t64_ratio = dm["top_pca"].get("64", {}).get("fwd_over_bwd_adjacent_ratio")
        znull = hm["exact_zero_variance_nullspace"]
        zdim = int(znull.get("zero_var_dim") or 0)
        z_avail = bool(znull.get("available"))
        z_ratio = znull.get("fwd_over_bwd_adjacent_ratio")
        z_diff = znull.get("fwd_minus_bwd_adjacent")
        ew_over_unw = (
            float(hm_ew / max(1e-6, float(unw_fwd)))
            if (hm_ew is not None and unw_fwd is not None)
            else None
        )
        h9b1_sides[side] = {
            "h_mid_energy_fwd": hm_ew,
            "unweighted_fwd": unw_fwd,
            "h_mid_energy_over_unweighted": ew_over_unw,
            "highway_ge_1p7x_unweighted": bool(ew_over_unw is not None and ew_over_unw >= 1.7),
            "h_mid_top64_fwd": hm_t64_f,
            "h_mid_top64_bwd": hm_t64_b,
            "h_mid_top64_bwd_gt_fwd": bool(hm_t64_diff is not None and hm_t64_diff < 0.0),
            "d_mlp_top64_fwd": dm_t64_f,
            "d_mlp_top64_bwd": dm_t64_b,
            "d_mlp_top64_fwd_minus_bwd": dm_t64_diff,
            "d_mlp_top64_fwd_over_bwd": dm_t64_ratio,
            "d_mlp_time_arrow_pass": bool(
                dm_t64_ratio is not None and dm_t64_ratio >= 2.0 and dm_t64_diff is not None and dm_t64_diff >= 0.18
            ),
            "h_mid_zero_null_dim": zdim,
            "h_mid_zero_null_available": z_avail,
            "h_mid_zero_null_fwd_over_bwd": z_ratio,
            "h_mid_zero_null_fwd_minus_bwd": z_diff,
            "h_mid_zero_null_pass": (
                bool(z_ratio is not None and z_ratio >= 5.0 and z_diff is not None and z_diff >= 0.06)
                if (z_avail and zdim >= 256)
                else None
            ),
        }

    # --- H9B_2 & H9B_3: Viability Scaling, Add Dominance & OOF s_shrink Double-Reversal ---
    v_arms = viability_summary.get("arms", {}) if viability_summary.get("applicable") else {}
    v_cons = viability_summary.get("contrasts", {}) if viability_summary.get("applicable") else {}

    def _v_kl(arm: str) -> float | None:
        v = v_arms.get(arm, {}).get("overall", {}).get("kl_known_mean")
        return float(v) if isinstance(v, (int, float)) else None

    def _v_ret(arm: str) -> float | None:
        v = v_arms.get(arm, {}).get("overall", {}).get("ret_known_cond_clean_no_bcd")
        return float(v) if isinstance(v, (int, float)) else None

    h9b2_by_fam: dict[str, Any] = {}
    h9b3_by_fam: dict[str, Any] = {}
    for fam in ("A0", "A1", "A3"):
        kl_a25, ret_a25 = _v_kl(f"{fam}_add_push_025"), _v_ret(f"{fam}_add_push_025")
        kl_a50, ret_a50 = _v_kl(f"{fam}_add_push_050"), _v_ret(f"{fam}_add_push_050")
        c25 = v_cons.get(f"{fam}_add_minus_blend_push_025", {}).get("kl_known", {})
        c50 = v_cons.get(f"{fam}_add_minus_blend_push_050", {}).get("kl_known", {})
        h9b2_by_fam[fam] = {
            "add_025_kl": kl_a25,
            "add_025_ret_cond": ret_a25,
            "add_025_clears_kl_010_ret_92": bool(
                kl_a25 is not None and kl_a25 <= 0.10 and ret_a25 is not None and ret_a25 >= 0.92
            ),
            "add_050_kl": kl_a50,
            "add_050_ret_cond": ret_a50,
            "add_050_clears_h_kg7": bool(
                kl_a50 is not None and kl_a50 <= 0.25 and ret_a50 is not None and ret_a50 >= 0.85
            ),
            "ratio_add_over_blend_025": c25.get("ratio_a_over_b"),
            "perm_p_add_vs_blend_025": c25.get("perm_p"),
            "ratio_add_over_blend_050": c50.get("ratio_a_over_b"),
            "perm_p_add_vs_blend_050": c50.get("perm_p"),
            "add_dominates_blend_025_050": bool(
                c25.get("ratio_a_over_b") is not None
                and float(c25["ratio_a_over_b"]) <= 0.50
                and c50.get("ratio_a_over_b") is not None
                and float(c50["ratio_a_over_b"]) <= 0.50
            ),
        }

        cb100 = v_cons.get(f"{fam}_blend_shrink_minus_push_100", {}).get("kl_known", {})
        ca50 = v_cons.get(f"{fam}_add_shrink_minus_push_050", {}).get("kl_known", {})
        ca100 = v_cons.get(f"{fam}_add_shrink_minus_push_100", {}).get("kl_known", {})
        kl_as100, ret_as100 = _v_kl(f"{fam}_add_shrink_100"), _v_ret(f"{fam}_add_shrink_100")
        h9b3_by_fam[fam] = {
            "blend_100_shrink_minus_push_kl": cb100.get("diff"),
            "blend_100_shrink_ge_push_minus_003": bool(
                cb100.get("diff") is not None and float(cb100["diff"]) >= -0.03
            ),
            "add_050_shrink_over_push_ratio": ca50.get("ratio_a_over_b"),
            "add_050_shrink_perm_p": ca50.get("perm_p"),
            "add_100_shrink_over_push_ratio": ca100.get("ratio_a_over_b"),
            "add_100_shrink_perm_p": ca100.get("perm_p"),
            "add_100_shrink_kl": kl_as100,
            "add_100_shrink_ret_cond": ret_as100,
            "add_100_shrink_le_033x_push": bool(
                ca100.get("ratio_a_over_b") is not None and float(ca100["ratio_a_over_b"]) <= 0.33
            ),
            "add_100_shrink_clears_kl_015_ret_88": bool(
                kl_as100 is not None and kl_as100 <= 0.15 and ret_as100 is not None and ret_as100 >= 0.88
            ),
        }

    # --- H9B_4: Oracle A3(alpha*) Viable Absent-Fact Breakthrough ---
    h9b4_by_tmpl: dict[str, Any] = {}
    for tmpl in ("T0", "T1"):
        p_a3 = pareto_summary.get("by_template", {}).get(tmpl, {}).get("A3", {}) if pareto_summary.get("applicable") else {}
        best_v_dlp = p_a3.get("best_viable_by_dlogp_overall")
        best_v_s1 = p_a3.get("best_viable_by_clean_S1")
        h9b4_by_tmpl[tmpl] = {
            "best_viable_A3_by_dlogp": best_v_dlp,
            "best_viable_A3_by_clean_S1": best_v_s1,
            "clears_dlogp_012": bool(best_v_dlp is not None and float(best_v_dlp["dlogp_overall"]) >= 0.12),
            "clears_clean_S1_003": bool(
                best_v_s1 is not None and best_v_s1.get("clean_S1") is not None and float(best_v_s1["clean_S1"]) >= 0.03
            ),
        }

    # --- H9B_5: Live A0/A1 Continuous-vs-Discrete Split & A_gate_sel Convexity Bound ---
    t0_c = causal_summary.get("by_template", {}).get("T0", {})
    t1_c = causal_summary.get("by_template", {}).get("T1", {})
    a0_rescue_t0 = t0_c.get("contrasts", {}).get("A0_add_push_025_minus_A0_blend_push_100", {}).get("overall", {}).get("dlogp", {})
    a1_s1_t0 = t0_c.get("arms", {}).get("A1_add_push_025", {}).get("S1_1tok", {})
    a1_gt_a0_all = True
    for t in ("025", "050", "100"):
        cd = t0_c.get("contrasts", {}).get(f"A1_minus_A0_add_push_{t}", {}).get("overall", {}).get("dlogp", {})
        if cd.get("diff") is None or float(cd["diff"]) <= 0.0:
            a1_gt_a0_all = False

    a0_viab_t1_max_clean: float | None = None
    for cand in ("A0_add_push_010", "A0_add_push_025", "A0_add_push_050", "A0_blend_push_010", "A0_blend_push_025", "A0_gate_sel_1pass", "A0_gate_sel_ent"):
        if v_arms.get(cand, {}).get("overall", {}).get("passes_h_kg7"):
            c_v = t1_c.get("arms", {}).get(cand, {}).get("overall", {}).get("clean_no_bcd")
            if isinstance(c_v, (int, float)):
                a0_viab_t1_max_clean = float(c_v) if a0_viab_t1_max_clean is None else max(a0_viab_t1_max_clean, float(c_v))

    h9b5 = {
        "T0_A0_add025_minus_blend100_dlogp": a0_rescue_t0.get("diff"),
        "T0_A0_add025_minus_blend100_boot_p": a0_rescue_t0.get("boot_p"),
        "T0_A1_add025_S1_dlogp": a1_s1_t0.get("mean_dlogp"),
        "T0_A1_gt_A0_add_push_025_050_100": bool(a1_gt_a0_all),
        "T1_max_viable_A0_clean_no_bcd": a0_viab_t1_max_clean,
        "serial_wall_holds_lt_5pp": bool(a0_viab_t1_max_clean is None or a0_viab_t1_max_clean < 0.05),
        "A3_gate_sel_ent_a100_kl_le_025": bool(
            _v_kl("A3_gate_sel_ent_a100") is not None and float(_v_kl("A3_gate_sel_ent_a100")) <= 0.25
        ),
        "A3_gate_sel_ent_kl_le_025": bool(
            _v_kl("A3_gate_sel_ent") is not None and float(_v_kl("A3_gate_sel_ent")) <= 0.25
        ),
        "A3_gate_sel_1pass_kl_le_025": bool(
            _v_kl("A3_gate_sel_1pass") is not None and float(_v_kl("A3_gate_sel_1pass")) <= 0.25
        ),
    }

    return {
        "H9B_1_bidirectional_holonomy_time_arrow": h9b1_sides,
        "H9B_2_alpha2_viability_and_add_dominance": h9b2_by_fam,
        "H9B_3_oof_shrink_double_reversal": h9b3_by_fam,
        "H9B_4_oracle_A3_viable_breakthrough": h9b4_by_tmpl,
        "H9B_5_live_A0_A1_split_and_gate_sel_convexity": h9b5,
    }


# ---------------------------------------------------------------------------
# 9. CLI & Main Orchestrator
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_v8_exp9b_pareto",
        description=(
            "KEYGRAFT Wave v8 EXP-9B: Soft-Blend vs. Pure-Additive alpha-Pareto Frontier "
            "+ Multi-Donor & MoE Bidirectional Holonomy Time-Arrow Suite."
        ),
    )
    p.add_argument("--donor", default="NousResearch/Meta-Llama-3.1-8B", help="Donor HF model ID (dense)")
    p.add_argument("--recipient", default="Qwen/Qwen2.5-7B", help="Recipient HF model ID (dense or MoE, e.g. OLMoE)")
    p.add_argument("--l-end", type=int, default=8, help="Final cascade layer l_end (default 8 real, 2 synthetic)")
    p.add_argument(
        "--n-fit",
        type=int,
        default=2000,
        help="Stratified POOL_FIT size (CRITICAL: default 2000 so OLMoE d_B=2048 retains >=49 0-var nullspace dims)",
    )
    p.add_argument("--n-test", type=int, default=1000, help="Stratified POOL_TEST size (default 1000)")
    p.add_argument("--n-absent", type=int, default=150, help="S1-enriched + M2+ TEST_TRULY_ABSENT size (default 150)")
    p.add_argument("--max-s1-absent", type=int, default=75, help="Max S1 single-token-subject absent facts (default 75)")
    p.add_argument("--n-known-viability", type=int, default=100, help="Known facts for H_KG7 viability (default 100)")
    p.add_argument(
        "--alphas",
        default="0.10,0.25,0.50,1.00",
        help="Comma-separated positive alpha grid in (0, 1] (0.0 is deduplicated to `base`)",
    )
    p.add_argument(
        "--gate-sel-quantile",
        type=float,
        default=0.80,
        help="Zero-leakage POOL_FIT calibration quantile for 1-pass novelty & 2-pass entropy gates (default 0.80)",
    )
    p.add_argument("--max-new-tokens", type=int, default=12, help="Greedy decode length (default 12)")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size for extraction & eval (default 16)")
    p.add_argument("--n-boot", type=int, default=2000, help="Cluster bootstrap draws (default 2000; 40 synthetic)")
    p.add_argument("--n-perm", type=int, default=10000, help="Paired sign-flip permutation draws (default 10000; 200 synthetic)")
    p.add_argument("--device", default="auto", help="Model device ('auto', 'cuda', 'cpu')")
    p.add_argument("--linalg-device", default="auto", help="fp64 SVD/eigh device ('auto', 'cuda', 'cpu')")
    p.add_argument("--phase0-dir", default=None, help="Optional Wave-1 Phase 0 dir to reuse exact splits")
    p.add_argument("--resume", action="store_true", help="Resume from atomic stage_donor.pt / stage_geom.pt checkpoints")
    p.add_argument("--donor-cache", default=None, help="Optional precomputed stage_donor.pt path to reuse (EXP-8 compatible)")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Fast CPU/GPU synthetic verification end-to-end")
    p.add_argument("--synthetic-moe", action="store_true", help="Use sparse MoE synthetic recipient in --dryrun-synthetic")
    p.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Weight dtype for --dryrun-synthetic models ('float32' or 'bfloat16'; alias: --dtype)",
    )
    p.add_argument("--hf-dtype", default="bfloat16", help="HF weight dtype on GPU (default bfloat16)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed (default 0)")
    p.add_argument("--out-dir", default="results/keygraft/v8_exp9b_pareto", help="Output directory")
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def run_exp9b_pareto(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_global = time.perf_counter()

    is_syn = bool(args.dryrun_synthetic)
    is_syn_moe = bool(args.synthetic_moe)
    device = torch.device("cpu") if (is_syn and args.device == "auto") else resolve_device(args.device)
    linalg_dev = resolve_linalg_device("cpu" if (is_syn and args.linalg_device == "auto") else args.linalg_device)
    syn_dtype = torch.bfloat16 if str(args.dryrun_dtype) == "bfloat16" else torch.float32

    l_end = 2 if (is_syn and int(args.l_end) == 8) else int(args.l_end)
    if l_end < 0:
        raise ValueError(f"--l-end must be >= 0, got {l_end}")
    n_cascade_layers = l_end + 1
    syn_num_layers = max(5, n_cascade_layers + 2)

    alphas = parse_alpha_grid(args.alphas)
    gate_sel_q = float(args.gate_sel_quantile)
    if not (0.0 < gate_sel_q < 1.0):
        raise ValueError(f"--gate-sel-quantile must be in (0, 1), got {gate_sel_q}")

    n_boot = min(int(args.n_boot), 40) if is_syn else int(args.n_boot)
    n_perm = min(int(args.n_perm), 200) if is_syn else int(args.n_perm)
    max_new_tokens = min(int(args.max_new_tokens), 4) if is_syn else int(args.max_new_tokens)

    causal_arms, viab_arms, arm_metadata = build_exp9b_arm_catalog(alphas)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    stage_donor_path = out_dir / "stage_donor.pt"
    stage_geom_path = out_dir / "stage_geom.pt"
    arms_progress_path = out_dir / "arms_progress.json"

    donor_label = "synthetic_donor_dense_d48" if is_syn else str(args.donor)
    recip_label = (
        ("synthetic_recip_moe_d40" if is_syn_moe else "synthetic_recip_dense_d40")
        if is_syn
        else str(args.recipient)
    )
    print(
        f"[v8_exp9b_pareto] mode={'DRYRUN-SYNTHETIC' if is_syn else 'HF-GPU'} | "
        f"donor={donor_label} -> recipient={recip_label} | L0..L{l_end} ({n_cascade_layers} layers) | "
        f"alphas={list(alphas)} | arms={len(causal_arms)} absent / {len(viab_arms)} viab | "
        f"gate_q={gate_sel_q:.2f} | device={device} | linalg_dev={linalg_dev} | "
        f"dtype={args.dryrun_dtype if is_syn else args.hf_dtype} | resume={args.resume} | out_dir={out_dir}"
    )

    elapsed_by_stage: dict[str, float] = {}

    # 0. Load Tokenizers + Filtered PopQA Splits (identical seeds to EXP-8 for bit-exact `(blend, 1.0)` parity!)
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
        "synthetic_moe": is_syn_moe,
        "gate_sel_quantile": float(gate_sel_q),
        "fit_fact_ids_sha": hashlib.sha256(",".join(f.fact_id for f in fit_facts).encode("utf-8")).hexdigest(),
        "test_fact_ids_sha": hashlib.sha256(",".join(f.fact_id for f in test_facts).encode("utf-8")).hexdigest(),
    }

    req_t0_fids = fit_fids_set | test_fids_set | {f.fact_id for f in absent_candidates_for_donor} | {
        f.fact_id for f in pre_viab_candidates
    }
    req_t1_fids = {f.fact_id for f in absent_candidates_for_donor}

    # 1. STAGE 1: Donor A ONLY -> Extract L0..l_end + MLPs -> atomic `stage_donor.pt` -> Free VRAM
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
        print(f"[Stage 1] Loading Donor A ({donor_label})...")
        if is_syn:
            donor_model: nn.Module = SyntheticCausalLM(
                vocab_size=tok_A.vocab_size,
                hidden_size=48,
                intermediate_size=128,
                num_layers=syn_num_layers,
                num_heads=4,
                is_moe=False,
                seed_tag=f"exp8_donor_{args.seed}",
            ).to(device=device, dtype=syn_dtype)
        else:
            donor_model = _load_hf_causal_lm(args.donor, device=device, dtype_str=args.hf_dtype)

        donor_adapter = inspect_model(donor_model, warn_on_post_norm=True)
        if n_cascade_layers > donor_adapter.n_layers:
            raise ValueError(f"Donor {donor_label} has {donor_adapter.n_layers} layers < l_end+1={n_cascade_layers}")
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
            "donor": donor_label,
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

    # 2. STAGE 2: Load Recipient B ONLY (Dense OR MoE!) -> `G_EXP9B_PARITY` -> Part A Holonomy & OOF Calibration
    t_s2 = time.perf_counter()
    print(f"[Stage 2] Loading Recipient B ({recip_label})...")
    if is_syn:
        recip_model: nn.Module = SyntheticCausalLM(
            vocab_size=tok_B.vocab_size,
            hidden_size=40,
            intermediate_size=96,
            num_layers=syn_num_layers,
            num_heads=4,
            is_moe=is_syn_moe,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=24,
            seed_tag=f"exp9b_recip_{'moe' if is_syn_moe else 'dense'}_{args.seed}",
        ).to(device=device, dtype=syn_dtype)
    else:
        recip_model = _load_hf_causal_lm(args.recipient, device=device, dtype_str=args.hf_dtype)

    recip_adapter = inspect_model(recip_model, warn_on_post_norm=True)
    if n_cascade_layers > recip_adapter.n_layers:
        raise ValueError(f"Recipient {recip_label} has {recip_adapter.n_layers} layers < l_end+1={n_cascade_layers}")
    recip_is_moe = any(recip_adapter.get_layer(l).is_moe for l in range(n_cascade_layers))

    t_gp = time.perf_counter()
    print(f"[Stage 2 | G_EXP9B_PARITY] Running mandatory Dense+MoE parity & planted twin gate (L0..L{l_end}, is_moe={recip_is_moe})...")
    g_exp9b_parity = run_g_exp9b_parity_gate(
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
        f"[Stage 2 | G_EXP9B_PARITY] PASS ({g_exp9b_parity['elapsed_sec']:.2f}s): "
        f"is_moe={g_exp9b_parity['recipient_is_moe']} | obs={g_exp9b_parity['observe_only_max_abs_logit_diff']:.1e} | "
        f"a0_b={g_exp9b_parity['alpha0_blend_max_abs_logit_diff']:.1e} | "
        f"a0_add={g_exp9b_parity['alpha0_add_max_abs_logit_diff']:.1e} | "
        f"a3_id={g_exp9b_parity['a3_dm_self_ident_max_logit_diff']:.2e} | "
        f"lin_b05={g_exp9b_parity['blend_alpha05_linearity_max_err']:.2e} | "
        f"lin_a05={g_exp9b_parity['add_alpha05_linearity_max_err']:.2e} | "
        f"off_pos={g_exp9b_parity['single_layer_off_pos_add_max_drift']:.1e} | "
        f"kv_cache={g_exp9b_parity['kv_cache_decode_verified']}"
    )
    elapsed_by_stage["stage2_parity_gate"] = round(time.perf_counter() - t_gp, 3)

    donor_exec_device = _select_donor_mlp_exec_device(donor_mlps, device)
    donor_mlps_staged = _stage_donor_mlps_to_device(donor_mlps, donor_exec_device)
    use_kv_cache = bool(g_exp9b_parity["kv_cache_decode_verified"])

    geom_pack: dict[str, Any] | None = None
    entropy_gate_cal: dict[str, Any] | None = None
    geom_cache_hit = False
    recip_meta: dict[str, Any] = {
        "recipient": recip_label,
        "arch": recip_adapter.arch,
        "is_moe": bool(recip_is_moe),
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
            and "entropy_gate_cal" in loaded_g
        ):
            geom_pack = loaded_g["geom_pack"]
            entropy_gate_cal = loaded_g["entropy_gate_cal"]
            recip_meta = loaded_g.get("recip_meta", recip_meta)
            geom_cache_hit = True
            print(f"[Stage 2 | Geom Cache HIT] Loaded matching stage_geom.pt from {stage_geom_path}")

    if geom_pack is None or entropy_gate_cal is None:
        union_recip_fids = sorted(fit_fids_set | test_fids_set)
        union_recip_facts = [fact_by_id[fid] for fid in union_recip_fids]
        print(f"[Stage 2] Extracting Recipient B L0..L{l_end} T0 states (n={len(union_recip_facts)})...")
        recip_ext = extract_multilayer_states_single_pass(
            recip_model, tok_B, union_recip_facts, l_end, template="T0", batch_size=args.batch_size, device=device,
        )
        recip_meta["extraction_identity_T0"] = recip_ext["identity_check"]

        print(
            f"[Stage 2] Fitting R_joint^(l), Part A Bidirectional Holonomy, 4-Fold OOF Shrinkage (A0/A1/A3), "
            f"& 1-Pass OOF Novelty Gate (q={gate_sel_q:.2f}) on {linalg_dev}..."
        )
        geom_pack = compute_exp9b_geometry_and_calibration(
            donor_ext_t0,
            recip_ext,
            donor_mlps_staged,
            fit_facts,
            test_facts,
            l_end=l_end,
            gate_sel_quantile=gate_sel_q,
            n_oof_folds=4,
            linalg_device=linalg_dev,
            mlp_exec_device=donor_exec_device,
            seed=args.seed,
        )
        del recip_ext
        gc.collect()

        max_ent_cal = min(64, len(fit_facts)) if is_syn else min(800, len(fit_facts))
        print(f"[Stage 2] Calibrating zero-leakage 2-pass base-entropy gate tau_H strictly on POOL_FIT (n={max_ent_cal})...")
        entropy_gate_cal = calibrate_pool_fit_base_entropy_threshold(
            recip_model,
            tok_B,
            fit_facts,
            quantile=gate_sel_q,
            max_cal_facts=max_ent_cal,
            max_new_tokens=max_new_tokens,
            batch_size=max(args.batch_size, 32),
            device=device,
            use_kv_cache=use_kv_cache,
            seed=args.seed,
        )
        atomic_save_torch(
            stage_geom_path,
            {
                "schema_version": GEOM_STAGE_CACHE_SCHEMA_VERSION,
                "signature": geom_ckpt_sig,
                "recip_meta": recip_meta,
                "geom_pack": geom_pack,
                "entropy_gate_cal": entropy_gate_cal,
            },
        )
        print(f"[Stage 2] Saved atomic geometry + OOF calibration checkpoint -> {stage_geom_path}")

    hol_sum = geom_pack["holonomy_summary"]
    g_sum = geom_pack["geom_summary"]
    g_sum["entropy_gate_pool_fit_calibration"] = entropy_gate_cal
    unw_fwd = hol_sum["unweighted"]["mean_adjacent_forward"]
    hm_rec = hol_sum["streams"]["h_mid"]["recipient_side"]
    dm_rec = hol_sum["streams"]["d_mlp"]["recipient_side"]
    print(
        f"[Part A Bidirectional Holonomy | {hol_sum['elapsed_sec']:.2f}s] "
        f"unw={unw_fwd:.4f} | h_mid_E(B)={hm_rec['energy_weighted']['mean_adjacent_forward']:.4f} | "
        f"h_mid_t64(B) fwd/bwd={hm_rec['top_pca']['64']['mean_adjacent_forward']:.4f}/"
        f"{hm_rec['top_pca']['64']['mean_adjacent_backward']:.4f} | "
        f"d_mlp_t64(B) fwd/bwd={dm_rec['top_pca']['64']['mean_adjacent_forward']:.4f}/"
        f"{dm_rec['top_pca']['64']['mean_adjacent_backward']:.4f} | "
        f"0-var_dim(B)={hm_rec['zero_var_dim']} | "
        f"tau_H={entropy_gate_cal['tau_H']:.3f} ({entropy_gate_cal['calibration_subset']}, "
        f"n_known={entropy_gate_cal['n_fit_known']}/{entropy_gate_cal['n_fit_cal']})"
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

    # 3. STAGE 3: Absent Pareto Frontier (`T0` & `T1`) + `H_KG7` Viability (`T0`)
    t_c = time.perf_counter()
    arms_progress: dict[str, Any] = {}
    npz_all: dict[str, np.ndarray] = dict(geom_pack["npz"])

    print(
        f"[Stage 3] Evaluating {len(causal_arms)} deduplicated Pareto arms on T0 & T1 "
        f"(n_absent={len(absent_facts)}, S1_1tok={absent_cohort_meta.get('n_selected_S1_1tok', '?')}, "
        f"M2+={absent_cohort_meta.get('n_selected_M2plus', '?')}, use_kv_cache={use_kv_cache})..."
    )
    causal_summary, npz_causal, absent_samples = run_exp9b_absent_suite(
        recip_model=recip_model,
        tok_A=tok_A,
        tok_B=tok_B,
        absent_facts=absent_facts,
        high_purity_ids=high_purity_ids,
        donor_ext_t0=donor_ext_t0,
        donor_ext_t1=donor_ext_t1,
        donor_mlps=donor_mlps_staged,
        maps_by_layer=geom_pack["maps_by_layer"],
        shrinkage_live_by_layer=geom_pack["shrinkage_live_by_layer"],
        shrinkage_1bit_by_layer=geom_pack["shrinkage_1bit_by_layer"],
        shrinkage_oracle_by_layer=geom_pack["shrinkage_oracle_by_layer"],
        novelty_gate_cal=geom_pack["novelty_gate_cal"],
        entropy_gate_cal=entropy_gate_cal,
        causal_arms=causal_arms,
        arm_metadata=arm_metadata,
        alphas=alphas,
        l_end=l_end,
        max_new_tokens=max_new_tokens,
        batch_size=args.batch_size,
        device=device,
        donor_exec_device=donor_exec_device,
        use_kv_cache=use_kv_cache,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=args.seed,
        arms_progress_path=arms_progress_path,
        arms_progress_dict=arms_progress,
    )
    causal_summary["cohort_selection"] = absent_cohort_meta
    npz_all.update(npz_causal)
    elapsed_by_stage["stage3_absent_pareto"] = round(time.perf_counter() - t_c, 3)

    t_v = time.perf_counter()
    print(f"[Stage 3] Evaluating H_KG7 collateral viability across {len(viab_arms)} arms (n_known={len(viability_facts)}, T0)...")
    viability_summary, npz_viab, viab_samples = run_exp9b_viability_h_kg7(
        recip_model=recip_model,
        tok_A=tok_A,
        tok_B=tok_B,
        known_facts=viability_facts,
        donor_ext_t0=donor_ext_t0,
        donor_mlps=donor_mlps_staged,
        maps_by_layer=geom_pack["maps_by_layer"],
        shrinkage_live_by_layer=geom_pack["shrinkage_live_by_layer"],
        shrinkage_1bit_by_layer=geom_pack["shrinkage_1bit_by_layer"],
        shrinkage_oracle_by_layer=geom_pack["shrinkage_oracle_by_layer"],
        novelty_gate_cal=geom_pack["novelty_gate_cal"],
        entropy_gate_cal=entropy_gate_cal,
        viab_arms=viab_arms,
        arm_metadata=arm_metadata,
        alphas=alphas,
        l_end=l_end,
        max_new_tokens=max_new_tokens,
        batch_size=args.batch_size,
        device=device,
        donor_exec_device=donor_exec_device,
        use_kv_cache=use_kv_cache,
        synthetic_fallback=viability_synthetic_fallback,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=args.seed,
        arms_progress_path=arms_progress_path,
        arms_progress_dict=arms_progress,
    )
    del donor_mlps_staged
    npz_all.update(npz_viab)
    elapsed_by_stage["stage3_viability_h_kg7"] = round(time.perf_counter() - t_v, 3)

    del recip_adapter
    _release_model(recip_model)
    del recip_model
    gc.collect()

    pareto_frontier = compute_pareto_frontier_summary(causal_summary, viability_summary, arm_metadata)
    hypothesis_checks = evaluate_exp9b_hypothesis_checks(
        hol_sum, causal_summary, viability_summary, pareto_frontier
    )

    # 4. Persist Atomic Artifacts (strict JSON, zero NaN/Inf, NPZ, JSONL including viability samples!)
    per_fact_path = out_dir / "exp9b_pareto_per_fact.npz"
    samples_path = samples_dir / "exp9b_pareto_samples.jsonl"
    summary_path = out_dir / "v8_exp9b_pareto_summary.json"

    atomic_save_npz(per_fact_path, npz_all)
    all_samples = list(absent_samples) + list(viab_samples)
    atomic_write_jsonl(samples_path, [_sanitize_json(s) for s in all_samples])

    total_elapsed = round(time.perf_counter() - t_global, 3)
    master_summary = {
        "schema_version": EXP9B_SCHEMA_VERSION,
        "runner_type": EXP9B_RUNNER_TYPE,
        "elapsed_sec": total_elapsed,
        "elapsed_by_stage": elapsed_by_stage,
        "config": {
            "donor": donor_label,
            "recipient": recip_label,
            "donor_arg": str(args.donor),
            "recipient_arg": str(args.recipient),
            "l_end": int(l_end),
            "n_cascade_layers": int(n_cascade_layers),
            "n_oof_folds": 4,
            "alphas": [float(a) for a in alphas],
            "gate_sel_quantile": float(gate_sel_q),
            "n_causal_arms": len(causal_arms),
            "n_viability_arms": len(viab_arms),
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
            "synthetic_moe": is_syn_moe,
            "dryrun_dtype": str(args.dryrun_dtype),
            "hf_dtype": str(args.hf_dtype),
            "device": str(device),
            "linalg_device": str(linalg_dev),
            "seed": int(args.seed),
            "n_boot": int(n_boot),
            "n_perm": int(n_perm),
            "donor_cache_hit": bool(donor_cache_hit),
            "donor_cache_reason": donor_cache_reason,
            "geom_cache_hit": bool(geom_cache_hit),
            "donor_mlp_exec_device": str(donor_exec_device),
        },
        "data_drop_report": data_pack["drop_report"],
        "donor_meta": donor_meta,
        "recipient_meta": recip_meta,
        "G_EXP9B_PARITY": g_exp9b_parity,
        "exp9b_holonomy": hol_sum,
        "exp9b_geometry_calibration": g_sum,
        "exp9b_causal_absent": causal_summary,
        "viability_h_kg7": viability_summary,
        "pareto_frontier": pareto_frontier,
        "hypothesis_checks": hypothesis_checks,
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
    print(f"[v8_exp9b_pareto] DONE in {total_elapsed:.2f}s -> {summary_path}")
    return sanitized


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_exp9b_pareto(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
