"""KEYGRAFT Wave v8.1 Surgical Oral-Polish Runner (`run_v81_polish.py`).

Closes all 4 remaining empirical vulnerabilities in KEYGRAFT v8.0 in ~20-25 GPU-min on Colab G4 (96 GB):

  - Block A — Causal gamma_1-Threshold Proof of the Fiber-Width Phase Transition (`H9A_1` Tier 2 -> 4)
              + `MC-1` Super-Ceiling Decomposition (`G10_self_swap_dual`):
      * Sub-block A1 (`Mistral-7B-v0.1 L8 -> Qwen2.5-7B L8`, D=18,944, n=250):
          Fix `sgn(g_self)` across all D coordinates and compress `|g_live|` into
          `B in {1, 2, 4, 8, 16, inf}` equal-count quantile bins (bin RMS `rms_b(|g_live|)`),
          where `B=1` is exact `G10_full_flat_rms` and `B=inf` is exact `G10_sign_only`.
          Logs exact empirical `gamma_1(B)`, coordinate projection homogeneity
          `E[a_tilde_B * |g_live|] / E[a_tilde_B^2]`, `rho_g`, analytical odd-even `R_mse^odd(B)`,
          empirical `R_mse`, `Clean -[B+C+D]`, `DeltaLogP_step0`, exact McNemar p & Durkalski p vs `G00`.
          Also runs `G00, G01_norm_matched, G10, G11, C11_self_swap_dual, G10_self_swap_dual, G10_dual`
          to close `MC-1` super-ceiling decomposition at zero extra model-load cost.
      * Sub-block A2 (optional `--run-narrow-moe`: `Mistral-7B-v0.1 L8 -> Qwen3-30B-A3B-Base L12`,
          D_exp=768, n=250):
          Runs `G00, G01_norm_matched, G10, G10_sign_only, G10_full_flat_rms (B=1), B=2, B=4, G11,
          C11_self_swap_dual, G10_self_swap_dual, G10_dual` for `N_donor = 2` narrow-fiber replication
          and MoE `MC-1` super-ceiling decomposition.

  - Block B — Out-of-Domain Non-PopQA Generalization (`Llama-3.1-8B L8 -> Qwen2.5-7B L8`, n=200):
      * Combines non-PopQA CounterFact (`NeelNanda/counterfact-tracing` / `azhx/counterfact`,
        strictly excluding all PopQA-16 Wikidata properties) AND a built-in 240-fact non-encyclopedic
        linguistic/commonsense/scientific relation suite across 6 zero-PopQA-overlap relations
        (`chemical_symbol`, `currency_of`, `antonym_of`, `french_translation`, `organ_system`,
        `unit_of_measurement`).
      * Fits `R_joint` strictly on benign PopQA `FIT_ALIGN` (`n_fit=3000`, ZERO non-PopQA facts or
        overlapping subjects in `FIT_ALIGN`), then evaluates:
          - Law I (`R_joint` retention on OOD relations),
          - Law III (`G10 - G01_norm_matched` bulk-vs-causal double dissociation on OOD),
          - Law IV (`G01_norm_matched < G00` directional desynchronization on deep 19L Dense),
          - Law V (5-layer blind forward `S_nat_band_k` vs `S_q2pi_band_fwd_write_k` AND supervised
            5L `S_jlens_band_k` vs `S_q2pi_band_jlens_write_k` on OOD).

  - Block C — Full-Rank (`n_fit = 5,000 > d_A = 4,096 > d_B = 3,584`) Plaquette Holonomy Time-Arrow
              Check (Closes Limitation #6!):
      * On `Llama-3.1-8B -> Qwen2.5-7B` (`L0..L8`), computes exact 4-edge plaquette holonomy
        (`H_fwd` vs `H_bwd`, verifying exact `diag = 1.0000`) stratified into:
        `Top-64`, `Mid-65..256`, `Tail-257..3072`, and `Bottom-512` (full-rank low-variance tail,
        ZERO sample-deficiency nullspace!) on both `h_mid` and `d_mlp` (donor & recipient sides).

Usage:
  python3 -m studies.keygraft.run_v81_polish --dryrun-synthetic --device cpu --dtype float32 --out-dir /tmp/v81_syn
  python3 -m studies.keygraft.run_v81_polish --blocks A,B,C --run-narrow-moe --out-dir results/keygraft/v81_polish
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erf as _scipy_erf

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, fit_shuffled_procrustes, map_key
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_save_torch,
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    load_torch,
)
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    FactRecord,
    build_swap_pairs,
    compute_dataset_manifest_sha256,
    filter_facts_for_tokenizers,
    has_surface_leakage,
    locate_subject_last_token,
    normalize_text_nfkc,
    read_jsonl_strict,
    summarize_dataset,
)
from studies.keygraft.lib.hooks import FastOrthogonalTransform, ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import LayerSpec, ModelAdapter, apply_activation_fp32, inspect_model, run_startup_sanity
from studies.keygraft.lib.stats import holm_bonferroni, mcnemar_exact, paired_bootstrap_ci, sha256_seed
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    fact_alias_profile,
    fit_joint_procrustes,
    grade_all_clean_modes,
    resolve_linalg_device,
)

configure_blas_threads(8)

from studies.keygraft.run_phase0 import (
    _sanitize_for_strict_json,
    build_synthetic_tokenizer,
    free_model_vram,
    resolve_device,
)
from studies.keygraft.run_v4_exp5_moe import (
    _batched_greedy_decode,
    _call_model_forward,
    _compute_experts_down_batch_fp32,
    _resolve_target_gold_ids,
    _summarize_routing_overlap_arrays,
    extract_layer_states_and_active_energy,
    load_hf_causal_lm_v4,
    load_hf_tokenizer_v4,
    load_popqa_filtered,
    screen_t0_recall_batched,
    select_stratified_fit_facts,
    subsample_pairs_deterministic,
)
from studies.keygraft.run_v4_exp6_cascade import (
    _centered_cos_mean_fp64,
    _row_indices_for_facts,
    derive_layer_streams,
    extract_multilayer_states_single_pass,
    fit_multi_block_procrustes_R,
    make_stream_view_for_R,
)
from studies.keygraft.run_v4_exp7_swiglu import (
    TargetSwiGLURef,
    _apply_act_np_fp64,
    _compute_dense_down_batch_fp32,
    _compute_dense_gate_up_batch_fp32,
    _compute_experts_down_no_bias_fp32,
    _compute_experts_gate_up_batch_fp32,
    capture_swiglu_targets_for_prompts,
)
from studies.keygraft.run_v8_exp9a_swiglu import (
    CausalExp9aSwiGLUClampHook,
    DualPosResidualSwapHook,
    OfflineExp9aSwiGLUAuditor,
    _apply_strict_monotone_gate_transform,
    _even_silu_np_fp64,
    _make_perturbed_ref,
    dedup_mcnemar_exact,
    durkalski_clustered_mcnemar,
    extract_layer_h_out_at_ans,
    extract_jlens_band_grads,
    run_g_exp9a_parity_check,
)
from studies.keygraft.run_v8_exp9b_pareto import (
    _fast_right_svd_eigh_fp64_centered,
    _summarize_bidirectional_holonomy_matrix,
)

RUNNER_TYPE = "v81_polish"
SCHEMA_VERSION = "keygraft_v81_polish_v1"

DEFAULT_QUANTILE_BINS: tuple[int | None, ...] = (1, 2, 4, 8, 16, None)
NARROW_MOE_QUANTILE_BINS: tuple[int | None, ...] = (1, 2, 4, None)

POPQA_16_RELATIONS_SET: frozenset[str] = frozenset(ALL_RELATIONS)

# All Wikidata property IDs overlapping PopQA-16 (plus closely related country properties P27/P495)
POPQA_OVERLAP_WIKIDATA_PIDS: frozenset[str] = frozenset(
    {
        "P36",    # capital
        "P1376",  # capital of
        "P17",    # country
        "P27",    # country of citizenship
        "P495",   # country of origin
        "P19",    # place of birth
        "P106",   # occupation
        "P641",   # sport
        "P140",   # religion
        "P462",   # color
        "P22",    # father
        "P25",    # mother
        "P50",    # author
        "P57",    # director
        "P86",    # composer
        "P162",   # producer
        "P58",    # screenwriter
        "P136",   # genre
    }
)


# ---------------------------------------------------------------------------
# 1. Block A Math: Quantile-Bin Amplitude Compression & Exact Analytical Theory
# ---------------------------------------------------------------------------


def bin_key_str(n_bins: int | None) -> str:
    """Canonical string tag for quantile bin count `B in {1, 2, 4, 8, 16, inf}`."""
    if n_bins is None:
        return "inf"
    if isinstance(n_bins, float) and math.isinf(n_bins):
        return "inf"
    return str(int(n_bins))


def bin_arm_name(n_bins: int | None) -> str:
    """Canonical arm name for quantile-bin amplitude sweep."""
    if n_bins is None or (isinstance(n_bins, float) and math.isinf(n_bins)):
        return "G10_sign_only"
    if int(n_bins) == 1:
        return "G10_full_flat_rms"
    return f"G10_qbin_B{int(n_bins)}"


def compress_magnitude_quantile_bins_fp32(
    abs_g: torch.Tensor,
    n_bins: int | None,
) -> torch.Tensor:
    """Compress non-negative magnitude profile `|g_live|` `[..., D]` into `B` equal-count quantile bins.

    Within each quantile bin `b`, every coordinate's magnitude is replaced by that bin's exact RMS
    `rms_b(|g_live|) = sqrt(mean_{j in bin b} |g_live, j|^2)`.

    Exact mathematical boundary identities:
      - `n_bins == 1`: exact `rms(|g_live|) * 1_D` (`G10_full_flat_rms`).
      - `n_bins is None` or `n_bins >= D`: exact `|g_live|` (`G10_sign_only`).
      - For EVERY `B`, exact row-wise energy conservation holds: `rms(a_tilde_B) == rms(|g_live|)`.
    """
    a = abs_g.float().abs()
    was_1d = a.ndim == 1
    if was_1d:
        a = a.unsqueeze(0)
    if a.ndim != 2:
        raise ValueError(f"Expected 1D or 2D tensor for quantile-bin compression, got shape {tuple(abs_g.shape)}")

    m_rows, d_dim = int(a.shape[0]), int(a.shape[1])
    if d_dim < 1:
        raise ValueError(f"Last dimension must be >= 1, got {d_dim}")

    if n_bins is None or (isinstance(n_bins, float) and math.isinf(n_bins)):
        out = a.clone()
        return out.squeeze(0) if was_1d else out

    b_int = int(n_bins)
    if b_int < 1:
        raise ValueError(f"n_bins must be >= 1 or None/inf, got {n_bins!r}")
    if b_int >= d_dim:
        out = a.clone()
        return out.squeeze(0) if was_1d else out
    if b_int == 1:
        rms_all = torch.sqrt((a * a).mean(dim=-1, keepdim=True).clamp_min(0.0))
        out = rms_all.expand_as(a).clone()
        return out.squeeze(0) if was_1d else out

    sorted_a, sort_idx = torch.sort(a, dim=-1)
    if d_dim % b_int == 0:
        per_bin = d_dim // b_int
        grouped = sorted_a.view(m_rows, b_int, per_bin)
        bin_rms = torch.sqrt((grouped * grouped).mean(dim=-1, keepdim=True).clamp_min(0.0))
        rep_sorted = bin_rms.expand_as(grouped).reshape(m_rows, d_dim)
    else:
        bin_ids = (torch.arange(d_dim, device=a.device, dtype=torch.long) * b_int) // d_dim  # [D] in 0..B-1
        bin_ids_2d = bin_ids.unsqueeze(0).expand(m_rows, d_dim)
        sq_sum = torch.zeros((m_rows, b_int), device=a.device, dtype=torch.float32)
        sq_sum.scatter_add_(1, bin_ids_2d, sorted_a * sorted_a)
        cnts = torch.bincount(bin_ids, minlength=b_int).to(device=a.device, dtype=torch.float32).clamp_min(1.0)
        bin_rms = torch.sqrt((sq_sum / cnts.unsqueeze(0)).clamp_min(0.0))  # [M, B]
        rep_sorted = bin_rms.gather(1, bin_ids_2d)

    out = torch.empty_like(a)
    out.scatter_(-1, sort_idx, rep_sorted)
    return out.squeeze(0) if was_1d else out


def compute_quantile_bin_silu_theory(
    rho_g: float,
    alpha_tau: float = 1.0,
    sigma_g: float = 1.0,
    n_bins_list: Sequence[int | None] = DEFAULT_QUANTILE_BINS,
    *,
    n_tau_nodes: int = 44,
    n_y_nodes: int = 88,
    n_even_nodes: int = 24,
) -> dict[str, Any]:
    """Exact 0-free-parameter bivariate scale-mixture analytical theory for quantile-bin `|g_live|` compression.

    Scale-mixture model:
        `(g_o, g_l) = sigma_g * tau * (Z_o, Z_l)`,  `Corr(Z_o, Z_l) = rho_g`,
        `tau = exp(s_t * W - s_t^2)`, `W ~ N(0, 1)`, `s_t = sqrt(-2 log alpha_tau)`
    so `E[tau^2] = 1` and `E[tau] / rms(tau) = alpha_tau` identically (reducing identically to
    exact bivariate Gaussian when `alpha_tau == 1.0`, and matching heavy-tailed kurtosis sweeps
    when `alpha_tau < 1.0`).

    Computes for every `B in n_bins_list`:
      - `gamma_1_theory(B)` = `E[|g_l| * a_tilde_B] / (rms(|g_l|) * rms(a_tilde_B))`
      - `R_mse_odd_analytical(B)` = exact odd-part MSE recovery `1 - E[(s_o a_tilde_B - g_o)^2] / E[(g_l - g_o)^2]`
      - `R_mse_odd_overshoot(B)` = `1 - (1 - gamma_1_theory(B)) / (1 - rho_g)` (exact at B=1)
      - `R_proj_odd_analytical(B)` = exact odd-part projection share
      - `R_mse_full_analytical(B)` = exact full odd+even SiLU MSE recovery
      - `R_proj_full_analytical(B)` = exact full odd+even SiLU projection share
    """
    rho = float(np.clip(float(rho_g), -1.0 + 1e-9, 1.0 - 1e-9))
    a_tau = float(np.clip(float(alpha_tau), 1e-4, 1.0))
    sig = max(1e-8, float(sigma_g))
    s_rho = math.sqrt(max(1e-12, 1.0 - rho * rho))
    s_t = math.sqrt(max(0.0, -2.0 * math.log(a_tau)))

    if s_t < 1e-8:
        tau_nodes = np.array([1.0], dtype=np.float64)
        tau_w = np.array([1.0], dtype=np.float64)
    else:
        xw, ww = np.polynomial.hermite.hermgauss(int(n_tau_nodes))
        w = math.sqrt(2.0) * xw.astype(np.float64)
        tau_nodes = np.exp(s_t * w - s_t * s_t)
        tau_w = ww.astype(np.float64) / math.sqrt(math.pi)

    # Half-normal |Z_l| via Gauss-Legendre on [0, 10]
    xg, wg = np.polynomial.legendre.leggauss(int(n_y_nodes))
    y_nodes = 5.0 * (xg.astype(np.float64) + 1.0)
    y_w = 5.0 * wg.astype(np.float64) * (2.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * y_nodes * y_nodes)

    # Exact folded-normal conditional mean E[|Z_o| | |Z_l| = y]
    mu_y = rho * y_nodes
    m_y = s_rho * math.sqrt(2.0 / math.pi) * np.exp(-0.5 * (mu_y / s_rho) ** 2) + mu_y * _scipy_erf(
        mu_y / (math.sqrt(2.0) * s_rho)
    )

    # Exact even-part moments E[E(sig*tau*|Z_o|) | tau, |Z_l|=y] and E[E(sig*tau*|Z_o|)^2] via GH
    xe, we = np.polynomial.hermite.hermgauss(int(n_even_nodes))
    z_perp = math.sqrt(2.0) * xe.astype(np.float64)  # [K]
    p_perp = we.astype(np.float64) / math.sqrt(math.pi)  # [K]

    # Product grid flattened over (tau, y)
    tau_grid = np.broadcast_to(tau_nodes[:, None], (tau_nodes.size, y_nodes.size)).reshape(-1)
    y_grid = np.broadcast_to(y_nodes[None, :], (tau_nodes.size, y_nodes.size)).reshape(-1)
    m_grid = np.broadcast_to(m_y[None, :], (tau_nodes.size, y_nodes.size)).reshape(-1)
    p = (tau_w[:, None] * y_w[None, :]).reshape(-1)
    p = p / float(p.sum())

    a_l = sig * tau_grid * y_grid
    e_ao = sig * tau_grid * m_grid

    # Even SiLU values on live |g_l| and conditional mean/second moment of target E(|g_o|)
    e_live = _even_silu_np_fp64(a_l)
    # zo_cond[n, k] = sig * tau_n * |rho * y_n + s_rho * z_perp_k|
    zo_cond = sig * tau_grid[:, None] * np.abs(rho * y_grid[:, None] + s_rho * z_perp[None, :])
    e_zo_cond = _even_silu_np_fp64(zo_cond)  # [N_grid, K]
    cond_mean_eo = e_zo_cond @ p_perp  # E[E(a_o) | tau, y]
    m_even = float(np.sum(p * (e_live * e_live)))
    a_even = float(np.sum(p * e_live * cond_mean_eo))

    var_l = float(np.sum(p * a_l * a_l))
    odd_gap2 = 0.5 * var_l * (1.0 - rho)  # E[(0.5*g_l - 0.5*g_o)^2] = 0.25 * 2 * sig^2 * (1 - rho)
    even_gap2 = max(1e-30, 2.0 * (m_even - a_even))  # E[(E(a_l) - E(a_o))^2]
    full_gap2 = odd_gap2 + even_gap2
    omega_odd = float(odd_gap2 / max(1e-30, full_gap2))
    mu_abs = float((2.0 / math.pi) * (s_rho + rho * math.asin(rho)))

    # Sort all quadrature nodes by live magnitude `a_l` for exact equal-mass quantile bins
    order = np.argsort(a_l, kind="mergesort")
    a_l = a_l[order]
    e_ao = e_ao[order]
    e_live = e_live[order]
    cond_mean_eo = cond_mean_eo[order]
    p = p[order]
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    prev_cdf = np.concatenate([[0.0], cdf[:-1]])

    by_bin: dict[str, dict[str, float]] = {}
    for b_val in n_bins_list:
        b_key = bin_key_str(b_val)
        if b_val is None or (isinstance(b_val, float) and math.isinf(b_val)):
            eta_odd = float(np.sum(p * a_l * e_ao)) / max(1e-30, var_l)
            g1_th = 1.0
            # Odd error: 0.25 * (2*var_l - 2*var_l*eta_odd) = 0.5 * var_l * (1 - eta_odd)
            odd_err2 = 0.5 * var_l * max(0.0, 1.0 - eta_odd)
            # Odd projection: E[(0.5*s_o*a_l - 0.5*g_l) * (0.5*g_o - 0.5*g_l)]
            # = 0.25 * (E[a_l*a_o] - E[s_o*s_l*a_l^2] - E[g_l*g_o] + E[g_l^2])
            # Exact Nabeya odd identity: 0.5 * (1 + (2/pi)*(sqrt(1-rho^2) - arcsin(rho))) * odd_gap2
            r_proj_odd = 0.5 * (1.0 + (2.0 / math.pi) * (s_rho - math.asin(rho)))
            even_err2 = even_gap2  # E(a_l) == E(a_l), exact cancellation!
            even_proj = 0.0
        else:
            b_int = int(b_val)
            edges = np.linspace(0.0, 1.0, b_int + 1)
            eta_num = 0.0
            g1_num = 0.0
            e_tilde2_sum = 0.0
            e_tilde_eo_sum = 0.0
            e_tilde_el_sum = 0.0
            # Odd cross-term E[s_o * a_tilde_B * g_l] = E[s_o * s_l * a_tilde_B * a_l]:
            # By symmetry of (Z_o, Z_l), E[s_o * s_l | |Z_l| = y] = erf(rho * y / (sqrt(2) * s_rho))!
            e_s_prod_y = _scipy_erf(rho * y_grid[order] / (math.sqrt(2.0) * s_rho))
            s_prod_al_at_num = 0.0

            for b in range(b_int):
                lo, hi = float(edges[b]), float(edges[b + 1])
                ov = np.maximum(0.0, np.minimum(cdf, hi) - np.maximum(prev_cdf, lo))
                mass = float(ov.sum())
                if mass <= 1e-18:
                    continue
                c_b = math.sqrt(max(0.0, float(np.sum(ov * a_l * a_l)) / mass))
                e_cb = float(0.5 * c_b * math.tanh(0.5 * c_b))
                eta_num += c_b * float(np.sum(ov * e_ao))
                g1_num += c_b * float(np.sum(ov * a_l))
                s_prod_al_at_num += c_b * float(np.sum(ov * a_l * e_s_prod_y))
                e_tilde2_sum += mass * (e_cb * e_cb)
                e_tilde_eo_sum += e_cb * float(np.sum(ov * cond_mean_eo))
                e_tilde_el_sum += e_cb * float(np.sum(ov * e_live))

            eta_odd = eta_num / max(1e-30, var_l)
            g1_th = g1_num / max(1e-30, var_l)
            odd_err2 = 0.5 * var_l * max(0.0, 1.0 - eta_odd)
            # Odd projection = 0.25 * (eta_num - s_prod_al_at_num - rho*var_l + var_l)
            odd_proj = 0.25 * (eta_num - s_prod_al_at_num + var_l * (1.0 - rho))
            r_proj_odd = float(odd_proj / max(1e-30, odd_gap2))
            even_err2 = max(0.0, e_tilde2_sum + m_even - 2.0 * e_tilde_eo_sum)
            # Even projection = E[(E(a_tilde) - E(a_l)) * (E(a_o) - E(a_l))]
            even_proj = (e_tilde_eo_sum - e_tilde_el_sum) - (a_even - m_even)

        r_mse_odd = 1.0 - odd_err2 / max(1e-30, odd_gap2)
        r_mse_odd_overshoot = 1.0 - (1.0 - g1_th) / max(1e-30, 1.0 - rho)
        r_mse_even = 1.0 - even_err2 / max(1e-30, even_gap2)
        r_mse_full = 1.0 - (odd_err2 + even_err2) / max(1e-30, full_gap2)
        r_proj_full = (r_proj_odd * odd_gap2 + even_proj) / max(1e-30, full_gap2)

        by_bin[b_key] = {
            "B": b_key,
            "gamma_1_theory": float(g1_th),
            "R_mse_odd_analytical": float(r_mse_odd),
            "R_mse_odd_overshoot": float(r_mse_odd_overshoot),
            "R_mse_even_analytical": float(r_mse_even),
            "R_mse_full_analytical": float(r_mse_full),
            "R_proj_odd_analytical": float(r_proj_odd),
            "R_proj_full_analytical": float(r_proj_full),
        }

    return {
        "rho_g": rho,
        "alpha_tau": a_tau,
        "sigma_g": sig,
        "omega_odd": omega_odd,
        "mu_abs": mu_abs,
        "by_bin": by_bin,
    }


def compute_quantile_bin_moments_fp64(
    g_live: torch.Tensor,
    g_self: torch.Tensor,
    n_bins_list: Sequence[int | None] = DEFAULT_QUANTILE_BINS,
    *,
    act_name: str = "silu",
) -> dict[str, Any]:
    """Compute exact empirical fp64 quantile-bin `gamma_1(B)`, `proj_homogeneity(B)`, `rho_g`, and `R_mse(B)`."""
    gl = g_live.detach().float()
    gs = g_self.detach().float()
    if gl.ndim == 1:
        gl = gl.unsqueeze(0)
        gs = gs.unsqueeze(0)

    al = gl.abs()
    sgn_s = torch.where(gs >= 0.0, torch.ones_like(gs), -torch.ones_like(gs))
    gl64 = gl.to(torch.float64)
    gs64 = gs.to(torch.float64)
    al64 = al.to(torch.float64)

    sum_gl2 = float((gl64 * gl64).sum().item())
    sum_gs2 = float((gs64 * gs64).sum().item())
    sum_gl_gs = float((gl64 * gs64).sum().item())
    nc = max(1, int(gl64.numel()))
    rho_g = float(sum_gl_gs / max(1e-30, math.sqrt(sum_gl2 * sum_gs2)))
    sigma_g = float(math.sqrt(max(1e-30, sum_gl2 / nc)))
    mean_abs_gl = float(al64.mean().item())
    alpha_tau_hat = float(mean_abs_gl / max(1e-12, math.sqrt(2.0 / math.pi) * sigma_g))

    odd_l = 0.5 * gl64
    odd_s = 0.5 * gs64
    odd_gap2 = max(1e-30, float(((odd_l - odd_s) ** 2).sum().item()))

    phi_l = apply_activation_fp32(gl, act_name).to(torch.float64)
    phi_s = apply_activation_fp32(gs, act_name).to(torch.float64)
    full_gap = phi_s - phi_l
    full_gap2 = max(1e-30, float((full_gap * full_gap).sum().item()))

    theory = compute_quantile_bin_silu_theory(
        rho_g=rho_g,
        alpha_tau=min(1.0, max(1e-4, alpha_tau_hat)),
        sigma_g=sigma_g,
        n_bins_list=n_bins_list,
    )

    by_bin: dict[str, dict[str, float]] = {}
    for b_val in n_bins_list:
        b_key = bin_key_str(b_val)
        at = compress_magnitude_quantile_bins_fp32(al, b_val)
        at64 = at.to(torch.float64)
        sum_al_at = float((al64 * at64).sum().item())
        sum_at2 = max(1e-30, float((at64 * at64).sum().item()))
        gamma_1 = float(sum_al_at / max(1e-30, math.sqrt(sum_gl2 * sum_at2)))
        proj_hom = float(sum_al_at / sum_at2)

        gt = sgn_s * at
        odd_t = 0.5 * gt.to(torch.float64)
        odd_err2 = float(((odd_t - odd_s) ** 2).sum().item())
        phi_t = apply_activation_fp32(gt, act_name).to(torch.float64)
        full_err2 = float(((phi_t - phi_s) ** 2).sum().item())
        full_proj = float(((phi_t - phi_l) * full_gap).sum().item())

        r_odd_emp = 1.0 - odd_err2 / odd_gap2
        r_full_emp = 1.0 - full_err2 / full_gap2
        r_proj_emp = full_proj / full_gap2
        th_b = theory["by_bin"][b_key]
        by_bin[b_key] = {
            "B": b_key,
            "gamma_1_emp": gamma_1,
            "proj_homogeneity_emp": proj_hom,
            "R_mse_odd_emp": float(r_odd_emp),
            "R_mse_full_emp": float(r_full_emp),
            "R_proj_full_emp": float(r_proj_emp),
            "R_mse_odd_analytical": float(th_b["R_mse_odd_analytical"]),
            "R_mse_odd_overshoot": float(1.0 - (1.0 - gamma_1) / max(1e-12, 1.0 - rho_g)),
            "R_mse_full_analytical": float(th_b["R_mse_full_analytical"]),
            "gamma_1_theory": float(th_b["gamma_1_theory"]),
        }

    return {
        "rho_g": rho_g,
        "sigma_g": sigma_g,
        "alpha_tau_hat": alpha_tau_hat,
        "omega_odd_theory": float(theory["omega_odd"]),
        "by_bin": by_bin,
    }


class QuantileBinOfflineAuditor(OfflineExp9aSwiGLUAuditor):
    """Zero-extra-pass offline auditor recording exact quantile-bin moments across `B in {1,2,4,8,16,inf}`."""

    def __init__(
        self,
        adapter: ModelAdapter,
        post_layers: Sequence[int],
        *,
        n_bins_list: Sequence[int | None] = DEFAULT_QUANTILE_BINS,
        audit_k_grid: Sequence[int] = (8, 64),
        q2pi_seed: int = 0,
        q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
    ) -> None:
        super().__init__(
            adapter,
            post_layers,
            audit_k_grid=audit_k_grid,
            q2pi_seed=q2pi_seed,
            q2pi_cache=q2pi_cache,
        )
        self.n_bins_list: tuple[int | None, ...] = tuple(n_bins_list)
        self.bin_keys: tuple[str, ...] = tuple(bin_key_str(b) for b in self.n_bins_list)
        self._qb: dict[int, dict[str, Any]] = {
            li: {
                "n_coords": 0,
                "n_rows": 0,
                "sum_gl2": 0.0,
                "sum_gs2": 0.0,
                "sum_gl_gs": 0.0,
                "sum_abs_gl": 0.0,
                "sum_odd_gap2": 0.0,
                "sum_full_gap2": 0.0,
                "bins": {
                    bk: {
                        "sum_al_at": 0.0,
                        "sum_at2": 0.0,
                        "sum_odd_err2": 0.0,
                        "sum_full_err2": 0.0,
                        "sum_full_proj": 0.0,
                    }
                    for bk in self.bin_keys
                },
            }
            for li in self.post_layers
        }

    @torch.no_grad()
    def update(
        self,
        layer_idx: int,
        g_live: torch.Tensor,
        u_live: torch.Tensor,
        g_self: torch.Tensor,
        u_self: torch.Tensor,
        *,
        act_name: str,
        expert_id: int | None = None,
    ) -> None:
        super().update(layer_idx, g_live, u_live, g_self, u_self, act_name=act_name, expert_id=expert_id)
        if layer_idx not in self._qb or g_live.numel() == 0:
            return
        gl = g_live.float()
        gs = g_self.float()
        al = gl.abs()
        sgn_s = torch.where(gs >= 0.0, torch.ones_like(gs), -torch.ones_like(gs))

        gl64 = gl.to(torch.float64)
        gs64 = gs.to(torch.float64)
        al64 = al.to(torch.float64)
        phi_l = apply_activation_fp32(gl, act_name).to(torch.float64)
        phi_s = apply_activation_fp32(gs, act_name).to(torch.float64)
        full_gap = phi_s - phi_l
        odd_s = 0.5 * gs64
        odd_l = 0.5 * gl64

        st = self._qb[layer_idx]
        st["n_coords"] += int(gl.numel())
        st["n_rows"] += int(gl.shape[0])
        st["sum_gl2"] += float((gl64 * gl64).sum().item())
        st["sum_gs2"] += float((gs64 * gs64).sum().item())
        st["sum_gl_gs"] += float((gl64 * gs64).sum().item())
        st["sum_abs_gl"] += float(al64.sum().item())
        st["sum_odd_gap2"] += float(((odd_l - odd_s) ** 2).sum().item())
        st["sum_full_gap2"] += float((full_gap * full_gap).sum().item())

        for b_val, bk in zip(self.n_bins_list, self.bin_keys):
            at = compress_magnitude_quantile_bins_fp32(al, b_val)
            at64 = at.to(torch.float64)
            gt = sgn_s * at
            odd_t = 0.5 * gt.to(torch.float64)
            phi_t = apply_activation_fp32(gt, act_name).to(torch.float64)

            bst = st["bins"][bk]
            bst["sum_al_at"] += float((al64 * at64).sum().item())
            bst["sum_at2"] += float((at64 * at64).sum().item())
            bst["sum_odd_err2"] += float(((odd_t - odd_s) ** 2).sum().item())
            bst["sum_full_err2"] += float(((phi_t - phi_s) ** 2).sum().item())
            bst["sum_full_proj"] += float(((phi_t - phi_l) * full_gap).sum().item())

    def finalize(self, n_pairs: int) -> dict[str, Any]:
        out = super().finalize(n_pairs=n_pairs)
        per_layer_qb: dict[str, Any] = {}
        agg_by_bin: dict[str, dict[str, list[float]]] = {
            bk: defaultdict(list) for bk in self.bin_keys
        }
        rho_vals: list[float] = []
        alpha_vals: list[float] = []
        sigma_vals: list[float] = []

        sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
        for li in self.post_layers:
            st = self._qb[li]
            if st["n_rows"] == 0:
                continue
            nc = max(1, int(st["n_coords"]))
            s_gl2 = max(1e-30, float(st["sum_gl2"]))
            s_gs2 = max(1e-30, float(st["sum_gs2"]))
            rho_g = float(st["sum_gl_gs"] / math.sqrt(s_gl2 * s_gs2))
            sigma_g = float(math.sqrt(s_gl2 / nc))
            alpha_tau_raw = float((st["sum_abs_gl"] / nc) / max(1e-12, sqrt_2_over_pi * sigma_g))
            alpha_tau_c = float(np.clip(alpha_tau_raw, 1e-4, 1.0))
            odd_gap2 = max(1e-30, float(st["sum_odd_gap2"]))
            full_gap2 = max(1e-30, float(st["sum_full_gap2"]))

            rho_vals.append(rho_g)
            alpha_vals.append(alpha_tau_raw)
            sigma_vals.append(sigma_g)

            th = compute_quantile_bin_silu_theory(
                rho_g=rho_g,
                alpha_tau=alpha_tau_c,
                sigma_g=sigma_g,
                n_bins_list=self.n_bins_list,
            )
            layer_bins: dict[str, Any] = {}
            for bk in self.bin_keys:
                bst = st["bins"][bk]
                s_at2 = max(1e-30, float(bst["sum_at2"]))
                g1_emp = float(bst["sum_al_at"] / math.sqrt(s_gl2 * s_at2))
                proj_hom = float(bst["sum_al_at"] / s_at2)
                r_odd_emp = 1.0 - float(bst["sum_odd_err2"]) / odd_gap2
                r_full_emp = 1.0 - float(bst["sum_full_err2"]) / full_gap2
                r_proj_emp = float(bst["sum_full_proj"]) / full_gap2
                r_odd_ov = 1.0 - (1.0 - g1_emp) / max(1e-12, 1.0 - rho_g)
                th_b = th["by_bin"][bk]
                rec = {
                    "gamma_1_emp": g1_emp,
                    "proj_homogeneity_emp": proj_hom,
                    "gamma_1_theory": float(th_b["gamma_1_theory"]),
                    "R_mse_odd_emp": float(r_odd_emp),
                    "R_mse_odd_analytical": float(th_b["R_mse_odd_analytical"]),
                    "R_mse_odd_overshoot": float(r_odd_ov),
                    "R_mse_full_emp": float(r_full_emp),
                    "R_mse_full_analytical": float(th_b["R_mse_full_analytical"]),
                    "R_proj_full_emp": float(r_proj_emp),
                }
                layer_bins[bk] = rec
                for k_m, v_m in rec.items():
                    agg_by_bin[bk][k_m].append(float(v_m))

            per_layer_qb[str(li)] = {
                "rho_g_emp": rho_g,
                "sigma_g_emp": sigma_g,
                "alpha_tau_hat": alpha_tau_raw,
                "omega_odd_theory": float(th["omega_odd"]),
                "by_bin": layer_bins,
            }

        summary_by_bin: dict[str, Any] = {}
        for bk in self.bin_keys:
            d = agg_by_bin[bk]
            summary_by_bin[bk] = {
                k_m: (float(np.mean(vals)) if vals else None)
                for k_m, vals in d.items()
            }

        out["quantile_bin_audit"] = {
            "n_bins_list": [bin_key_str(b) for b in self.n_bins_list],
            "rho_g_mean": float(np.mean(rho_vals)) if rho_vals else None,
            "sigma_g_mean": float(np.mean(sigma_vals)) if sigma_vals else None,
            "alpha_tau_hat_mean": float(np.mean(alpha_vals)) if alpha_vals else None,
            "summary_by_bin": summary_by_bin,
            "per_layer": per_layer_qb,
        }
        return out


# ---------------------------------------------------------------------------
# 2. V81SwiGLUClampHook (Adds `gate_quantile_bins` to Battle-Tested EXP-9A Hook)
# ---------------------------------------------------------------------------


class V81SwiGLUClampHook(CausalExp9aSwiGLUClampHook):
    """Extends `CausalExp9aSwiGLUClampHook` with `mode='gate_quantile_bins'` for Dense & MoE."""

    VALID_MODES: tuple[str, ...] = CausalExp9aSwiGLUClampHook.VALID_MODES + ("gate_quantile_bins",)

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        mode: str,
        n_bins: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, layers, mode=mode, **kwargs)
        self.n_bins = n_bins

    def _eval_dense_slot_fp32(
        self,
        spec: LayerSpec,
        u_rows_fp32: torch.Tensor,
        row_b: torch.Tensor,
        slot: str,
        refs: Sequence[TargetSwiGLURef],
        *,
        need_unclamped: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.mode != "gate_quantile_bins":
            return super()._eval_dense_slot_fp32(
                spec, u_rows_fp32, row_b, slot, refs, need_unclamped=need_unclamped
            )
        li = spec.layer_idx
        dev = u_rows_fp32.device
        g_attr = "dense_gate_by_layer" if slot == "subj" else "ans_dense_gate_by_layer"
        g_live, u_live = _compute_dense_gate_up_batch_fp32(spec, u_rows_fp32)
        g_self = torch.stack([getattr(r, g_attr)[li] for r in refs], dim=0).to(device=dev, dtype=torch.float32)

        sgn_self = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
        a_tilde = compress_magnitude_quantile_bins_fp32(g_live.abs(), self.n_bins)
        m_patched = apply_activation_fp32(sgn_self * a_tilde, spec.act_name) * u_live
        m_live = apply_activation_fp32(g_live, spec.act_name) * u_live
        recomp_unclamped = _compute_dense_down_batch_fp32(spec, m_live, include_bias=True) if need_unclamped else None
        if self.use_delta_clamp:
            delta_fp32 = _compute_dense_down_batch_fp32(spec, m_patched - m_live, include_bias=False)
            return recomp_unclamped, delta_fp32
        return recomp_unclamped, _compute_dense_down_batch_fp32(spec, m_patched, include_bias=True)

    def _eval_moe_slot_fp32(
        self,
        spec: LayerSpec,
        u_rows_fp32: torch.Tensor,
        row_b: torch.Tensor,
        swap_idx: torch.Tensor,
        swap_w: torch.Tensor,
        slot: str,
        refs: Sequence[TargetSwiGLURef],
        *,
        need_unclamped: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.mode != "gate_quantile_bins":
            return super()._eval_moe_slot_fp32(
                spec, u_rows_fp32, row_b, swap_idx, swap_w, slot, refs, need_unclamped=need_unclamped
            )
        li = spec.layer_idx
        m_sz, d_model = int(u_rows_fp32.shape[0]), int(u_rows_fp32.shape[1])
        dev = u_rows_fp32.device
        g_attr = "expert_gate_by_layer" if slot == "subj" else "ans_expert_gate_by_layer"

        recomp_unclamped = (
            self._eval_moe_unclamped_fp32(spec, u_rows_fp32, swap_idx, swap_w) if need_unclamped else None
        )
        swap_idx_cpu = swap_idx.detach().cpu().tolist()
        swap_w_cpu = swap_w.detach().cpu().tolist()
        delta_out = torch.zeros((m_sz, d_model), device=dev, dtype=torch.float32)

        by_e_shared: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for b in range(m_sz):
            ref_g_map = getattr(refs[b], g_attr)[li]
            for s in range(len(swap_idx_cpu[b])):
                e = int(swap_idx_cpu[b][s])
                if e in ref_g_map:
                    by_e_shared[e].append((b, float(swap_w_cpu[b][s])))

        for e, items in sorted(by_e_shared.items()):
            b_rows = [it[0] for it in items]
            b_t = torch.tensor(b_rows, dtype=torch.long, device=dev)
            w_vec = torch.tensor([it[1] for it in items], dtype=torch.float32, device=dev).unsqueeze(-1)
            g_live, u_live = _compute_experts_gate_up_batch_fp32(spec, e, u_rows_fp32.index_select(0, b_t))
            g_self = torch.stack([getattr(refs[b], g_attr)[li][e] for b in b_rows], dim=0).to(
                device=dev, dtype=torch.float32
            )
            sgn_self = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
            a_tilde = compress_magnitude_quantile_bins_fp32(g_live.abs(), self.n_bins)
            m_patched = apply_activation_fp32(sgn_self * a_tilde, spec.act_name) * u_live
            m_live = apply_activation_fp32(g_live, spec.act_name) * u_live
            delta_y = _compute_experts_down_no_bias_fp32(spec, e, m_patched - m_live) * w_vec
            delta_out.index_add_(0, b_t, delta_y)

        if self.use_delta_clamp:
            return recomp_unclamped, delta_out
        assert recomp_unclamped is not None
        return recomp_unclamped, recomp_unclamped + delta_out


@torch.no_grad()
def verify_v81_hook_parity(
    adapter: ModelAdapter,
    tokenizer: Any,
    sample_facts: Sequence[FactRecord],
    *,
    l_B: int,
    post_layers: Sequence[int],
    device: torch.device,
) -> dict[str, Any]:
    """Fail-fast v8.1 parity gate verifying:
      1. `gate_quantile_bins(B=1)` == `gate_full_flat_rms` (`< 1e-5`),
      2. `gate_quantile_bins(B=inf)` == `gate_sign_only` (`< 1e-5`),
      3. `gate_quantile_bins(B=4)` has `0.0` monotone amplitude drift on `g_self`,
      4. `G10_self_swap_dual` (`DualPosResidualSwapHook` + `swiglu_gate_only` `subj_and_ans`)
         self-swap identity parity (`< 1e-5` on fp32, `< 1e-3` on bf16) & `0.0` off-position drift!
    """
    post_layers_l = [int(l) for l in post_layers]
    f0 = sample_facts[0]
    pr, sp = f0.get_prompt_and_span("T0")
    p_s0 = locate_subject_last_token(tokenizer, pr, f0.subj, char_span=sp)
    ids0 = list(tokenizer(pr, add_special_tokens=True)["input_ids"])
    p_a0 = len(ids0) - 1
    inp0 = torch.tensor([ids0], dtype=torch.long, device=device)

    model = adapter.model
    model_dtype = next(model.parameters()).dtype
    is_fp32 = model_dtype == torch.float32
    n_post = max(1, len(post_layers_l))
    id_tol = 1e-5 if is_fp32 else max(5e-2, 3e-3 * n_post)
    bin_tol = 1e-5 if is_fp32 else max(5e-2, 3e-3 * n_post)

    out_base = _call_model_forward(model, inp0, use_cache=False)
    base_logits = (out_base.logits if hasattr(out_base, "logits") else out_base[0])[:, -1, :].detach().float().cpu()

    self_ref = capture_swiglu_targets_for_prompts(
        adapter, [ids0], [p_s0], post_layers_l, batch_size=1, device=device, capture_ans=True
    )[0]
    first_l = post_layers_l[0]
    pert_ref = _make_perturbed_ref(self_ref, first_l)
    mono_ref = _apply_strict_monotone_gate_transform(pert_ref, first_l)

    def _run_l0(mode: str, ref: TargetSwiGLURef, n_bins: int | None = None) -> torch.Tensor:
        with V81SwiGLUClampHook(
            adapter,
            [first_l],
            mode=mode,
            n_bins=n_bins,
            positions=[p_s0],
            target_refs=[ref],
            clamp_positions="subj",
            kv_cache_safe=False,
        ):
            o = _call_model_forward(model, inp0, use_cache=False)
            return (o.logits if hasattr(o, "logits") else o[0])[:, -1, :].detach().float().cpu()

    lg_b1 = _run_l0("gate_quantile_bins", pert_ref, n_bins=1)
    lg_flat = _run_l0("gate_full_flat_rms", pert_ref)
    b1_vs_flat_diff = float((lg_b1 - lg_flat).abs().max().item())

    lg_binf = _run_l0("gate_quantile_bins", pert_ref, n_bins=None)
    lg_sign = _run_l0("gate_sign_only", pert_ref)
    binf_vs_sign_diff = float((lg_binf - lg_sign).abs().max().item())

    lg_b4_a = _run_l0("gate_quantile_bins", pert_ref, n_bins=4)
    lg_b4_b = _run_l0("gate_quantile_bins", mono_ref, n_bins=4)
    b4_mono_diff = float((lg_b4_a - lg_b4_b).abs().max().item())

    # G10_self_swap_dual identity parity: DualPosResidualSwapHook at l_B + swiglu_gate_only dual post-l_B
    cap_lb = ResidualCaptureHook(adapter, layers=[l_B], site="layer_output", to_cpu=True)
    with cap_lb:
        _call_model_forward(model, inp0, use_cache=False)
    h_lb = cap_lb.captured[l_B][0]
    z_s0 = h_lb[p_s0].unsqueeze(0)
    z_a0 = h_lb[p_a0].unsqueeze(0)

    with DualPosResidualSwapHook(
        adapter,
        l_B,
        z_subj=z_s0,
        z_ans=z_a0,
        subj_positions=[p_s0],
        ans_positions=[p_a0],
        site="layer_output",
        kv_cache_safe=False,
        record_off_pos_drift=True,
    ) as dhk, V81SwiGLUClampHook(
        adapter,
        post_layers_l,
        mode="swiglu_gate_only",
        positions=[p_s0],
        ans_positions=[p_a0],
        clamp_positions="subj_and_ans",
        target_refs=[self_ref],
        kv_cache_safe=False,
        record_layer_diffs=True,
    ) as chk:
        o_sd = _call_model_forward(model, inp0, use_cache=False)
        lg_sd = (o_sd.logits if hasattr(o_sd, "logits") else o_sd[0])[:, -1, :].detach().float().cpu()
        dual_swap_off_drift = float(dhk.max_off_pos_drift)
        dual_clamp_off_drift = float(chk.max_off_pos_drift)
        fired_all = chk.fired_layers == set(post_layers_l)

    g10_self_swap_dual_diff = float((lg_sd - base_logits).abs().max().item())

    passed = bool(
        b1_vs_flat_diff < bin_tol
        and binf_vs_sign_diff < bin_tol
        and b4_mono_diff == 0.0
        and g10_self_swap_dual_diff < id_tol
        and dual_swap_off_drift == 0.0
        and dual_clamp_off_drift == 0.0
        and fired_all
    )
    report = {
        "passed": passed,
        "model_dtype": str(model_dtype),
        "n_post_layers": len(post_layers_l),
        "id_tol": float(id_tol),
        "bin_tol": float(bin_tol),
        "b1_vs_flat_rms_max_abs": b1_vs_flat_diff,
        "binf_vs_sign_only_max_abs": binf_vs_sign_diff,
        "b4_monotone_invariance_max_abs": b4_mono_diff,
        "g10_self_swap_dual_identity_max_abs": g10_self_swap_dual_diff,
        "g10_self_swap_dual_swap_off_pos_drift": dual_swap_off_drift,
        "g10_self_swap_dual_clamp_off_pos_drift": dual_clamp_off_drift,
        "all_post_layers_fired": fired_all,
    }
    if not passed:
        raise RuntimeError(f"[G_V81_PARITY FAILED] {report}")
    return report


@torch.no_grad()
def evaluate_v81_arm(
    adapter: ModelAdapter,
    tokenizer: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    pair_indices_global: Sequence[int],
    *,
    arm_name: str,
    l_B: int,
    hook_layers: Sequence[int],
    z_swap_all: torch.Tensor | None,
    dual_swap_pair: tuple[torch.Tensor, torch.Tensor] | None,
    clamp_mode: str | None,
    target_refs_by_id: Mapping[str, TargetSwiGLURef],
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
    use_kv_cache: bool,
    clamp_positions: str = "subj",
    k: int = 8,
    n_bins: int | None = None,
    q2pi_seed: int = 0,
    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
    rand_idx_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    jlens_grads_by_layer: Mapping[int, torch.Tensor] | None = None,
    offline_auditor: OfflineExp9aSwiGLUAuditor | None = None,
    block_tag: str = "A",
) -> dict[str, Any]:
    """Evaluate one v8.1 arm across `pairs` with 4-level clean grading + exact step-0 & full-obj logp."""
    n = len(pairs)
    h_layers = [int(l) for l in hook_layers]
    is_moe = bool(adapter.get_layer(h_layers[0]).is_moe)
    host_prompts: list[str] = []
    host_ids_list: list[list[int]] = []
    host_pos_list: list[int] = []
    gold_ans_ids_list: list[list[int]] = []

    by_len: dict[int, list[int]] = defaultdict(list)
    for i, (host_f, target_f) in enumerate(pairs):
        prompt, span = host_f.get_prompt_and_span("T0")
        p_subj = locate_subject_last_token(tokenizer, prompt, host_f.subj, char_span=span)
        ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        gold_ids = _resolve_target_gold_ids(tokenizer, prompt, target_f.obj)
        host_prompts.append(prompt)
        host_ids_list.append(ids)
        host_pos_list.append(p_subj)
        gold_ans_ids_list.append(gold_ids)
        by_len[len(ids)].append(i)

    acc_raw = np.zeros(n, dtype=np.int8)
    acc_no_cd = np.zeros(n, dtype=np.int8)
    acc_no_bcd = np.zeros(n, dtype=np.int8)
    acc_obj_only = np.zeros(n, dtype=np.int8)
    logp_step0 = np.full(n, np.nan, dtype=np.float32)
    logp_obj_sum = np.full(n, np.nan, dtype=np.float32)
    logp_obj_mean = np.full(n, np.nan, dtype=np.float32)
    gen_texts: list[str] = [""] * n
    write_errs_all: list[float] = []

    n_hl = len(h_layers)
    shared_frac = np.full((n, n_hl), np.nan, dtype=np.float32)
    jaccard = np.full((n, n_hl), np.nan, dtype=np.float32)
    top1_match = np.full((n, n_hl), np.nan, dtype=np.float32)

    was_training = adapter.model.training
    adapter.model.eval()
    try:
        done = 0
        for _slen, indices in by_len.items():
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                p_len = len(host_ids_list[chunk[0]])
                pos_t = torch.tensor([host_pos_list[i] for i in chunk], dtype=torch.long, device=device)
                ans_pos_t = torch.full((len(chunk),), p_len - 1, dtype=torch.long, device=device)
                chunk_refs = [target_refs_by_id[pairs[i][1].fact_id] for i in chunk]
                chunk_jlens = (
                    {li: jlens_grads_by_layer[li][chunk] for li in h_layers if li in jlens_grads_by_layer}
                    if jlens_grads_by_layer is not None
                    else None
                )

                swap_hook: ResidualKeySwapHook | DualPosResidualSwapHook | None = None
                if dual_swap_pair is not None:
                    z_s_all, z_a_all = dual_swap_pair
                    swap_hook = DualPosResidualSwapHook(
                        adapter,
                        layer_idx=l_B,
                        z_subj=z_s_all[chunk].to(device=device, dtype=torch.float32),
                        z_ans=z_a_all[chunk].to(device=device, dtype=torch.float32),
                        subj_positions=pos_t,
                        ans_positions=ans_pos_t,
                        site="layer_output",
                        kv_cache_safe=use_kv_cache,
                    )
                elif z_swap_all is not None:
                    swap_hook = ResidualKeySwapHook(
                        adapter,
                        layer_idx=l_B,
                        z_hat_B=z_swap_all[chunk].to(device=device, dtype=torch.float32),
                        positions=pos_t,
                        site="layer_output",
                        kv_cache_safe=use_kv_cache,
                    )

                need_refs_for_hook = (clamp_mode != "observe_only") or (offline_auditor is not None)
                clamp_hook = (
                    V81SwiGLUClampHook(
                        adapter,
                        h_layers,
                        mode=clamp_mode,
                        n_bins=n_bins,
                        positions=pos_t,
                        ans_positions=ans_pos_t,
                        clamp_positions=clamp_positions,
                        target_refs=chunk_refs if need_refs_for_hook else None,
                        k=k,
                        q2pi_seed=q2pi_seed,
                        q2pi_cache=q2pi_cache,
                        rand_idx_cache=rand_idx_cache,
                        jlens_grads_by_layer=chunk_jlens,
                        kv_cache_safe=use_kv_cache,
                        offline_auditor=offline_auditor if clamp_mode == "observe_only" else None,
                    )
                    if clamp_mode is not None
                    else None
                )

                if swap_hook is not None:
                    swap_hook.attach()
                if clamp_hook is not None:
                    clamp_hook.attach()
                try:
                    gen_lists, step0_logits = _batched_greedy_decode(
                        adapter.model,
                        [host_ids_list[i] for i in chunk],
                        max_new_tokens=max_new_tokens,
                        device=device,
                        use_kv_cache=use_kv_cache,
                    )
                    step0_lp = F.log_softmax(step0_logits, dim=-1)

                    if clamp_hook is not None:
                        if clamp_hook.write_norm_rel_errs:
                            write_errs_all.extend(clamp_hook.write_norm_rel_errs)
                        if is_moe and clamp_mode == "observe_only":
                            for li_pos, li in enumerate(h_layers):
                                obs = clamp_hook.observed_routing.get(li)
                                if obs is not None:
                                    obs_idx_l = obs["top_k_index"].tolist()
                                    obs_t1_l = obs["top1_index"].tolist()
                                    for bi, orig_i in enumerate(chunk):
                                        tref = chunk_refs[bi]
                                        s_set = set(int(e) for e in obs_idx_l[bi])
                                        t_set = set(int(e) for e in tref.top_idx_by_layer[li].tolist())
                                        inter = len(s_set & t_set)
                                        shared_frac[orig_i, li_pos] = float(inter / max(1, len(t_set)))
                                        jaccard[orig_i, li_pos] = float(inter / max(1, len(s_set | t_set)))
                                        top1_match[orig_i, li_pos] = (
                                            1.0 if int(obs_t1_l[bi]) == int(tref.top1_by_layer[li]) else 0.0
                                        )
                finally:
                    if clamp_hook is not None:
                        clamp_hook.remove()
                    if swap_hook is not None:
                        swap_hook.remove()

                for bi, orig_i in enumerate(chunk):
                    _, target_f = pairs[orig_i]
                    g_text = tokenizer.decode(gen_lists[bi], skip_special_tokens=True)
                    gen_texts[orig_i] = g_text
                    grades = grade_all_clean_modes(g_text, target_f.obj, target_f.possible_answers)
                    acc_raw[orig_i] = 1 if grades["raw"] else 0
                    acc_no_cd[orig_i] = 1 if grades["clean_no_cd"] else 0
                    acc_no_bcd[orig_i] = 1 if grades["clean_no_bcd"] else 0
                    acc_obj_only[orig_i] = 1 if grades["obj_only"] else 0
                    g0 = gold_ans_ids_list[orig_i][0]
                    lp0 = float(step0_lp[bi, g0].item())
                    logp_step0[orig_i] = lp0
                    if len(gold_ans_ids_list[orig_i]) == 1:
                        logp_obj_sum[orig_i] = lp0
                        logp_obj_mean[orig_i] = lp0

                # Multi-token teacher-forced gold `obj` logp with explicit `ans_pos_tf = p_len_m - 1`
                multi_by_alen: dict[int, list[int]] = defaultdict(list)
                for orig_i in chunk:
                    if len(gold_ans_ids_list[orig_i]) > 1:
                        multi_by_alen[len(gold_ans_ids_list[orig_i])].append(orig_i)

                for a_len, m_idxs in multi_by_alen.items():
                    p_len_m = len(host_ids_list[m_idxs[0]])
                    seqs = [host_ids_list[i] + gold_ans_ids_list[i][:-1] for i in m_idxs]
                    inp_tf = torch.tensor(seqs, dtype=torch.long, device=device)
                    pos_tf = torch.tensor([host_pos_list[i] for i in m_idxs], dtype=torch.long, device=device)
                    ans_pos_tf = torch.full((len(m_idxs),), p_len_m - 1, dtype=torch.long, device=device)
                    refs_tf = [target_refs_by_id[pairs[i][1].fact_id] for i in m_idxs]
                    tf_jlens = (
                        {li: jlens_grads_by_layer[li][m_idxs] for li in h_layers if li in jlens_grads_by_layer}
                        if jlens_grads_by_layer is not None
                        else None
                    )

                    sw_tf: ResidualKeySwapHook | DualPosResidualSwapHook | None = None
                    if dual_swap_pair is not None:
                        z_s_all, z_a_all = dual_swap_pair
                        sw_tf = DualPosResidualSwapHook(
                            adapter,
                            layer_idx=l_B,
                            z_subj=z_s_all[m_idxs].to(device=device, dtype=torch.float32),
                            z_ans=z_a_all[m_idxs].to(device=device, dtype=torch.float32),
                            subj_positions=pos_tf,
                            ans_positions=ans_pos_tf,
                            site="layer_output",
                            kv_cache_safe=False,
                        )
                    elif z_swap_all is not None:
                        sw_tf = ResidualKeySwapHook(
                            adapter,
                            layer_idx=l_B,
                            z_hat_B=z_swap_all[m_idxs].to(device=device, dtype=torch.float32),
                            positions=pos_tf,
                            site="layer_output",
                            kv_cache_safe=False,
                        )

                    cl_tf = (
                        V81SwiGLUClampHook(
                            adapter,
                            h_layers,
                            mode=clamp_mode,
                            n_bins=n_bins,
                            positions=pos_tf,
                            ans_positions=ans_pos_tf,
                            clamp_positions=clamp_positions,
                            target_refs=refs_tf,
                            k=k,
                            q2pi_seed=q2pi_seed,
                            q2pi_cache=q2pi_cache,
                            rand_idx_cache=rand_idx_cache,
                            jlens_grads_by_layer=tf_jlens,
                            kv_cache_safe=False,
                        )
                        if (clamp_mode is not None and clamp_mode != "observe_only")
                        else None
                    )
                    if sw_tf is not None:
                        sw_tf.attach()
                    if cl_tf is not None:
                        cl_tf.attach()
                    try:
                        out_tf = _call_model_forward(adapter.model, inp_tf, use_cache=False)
                        logits_tf = out_tf.logits if hasattr(out_tf, "logits") else out_tf[0]
                        pred_logits = logits_tf[:, p_len_m - 1 : p_len_m + a_len - 1, :].float()
                        lp_tf = F.log_softmax(pred_logits, dim=-1)
                        tgt_toks = torch.tensor([gold_ans_ids_list[i] for i in m_idxs], dtype=torch.long, device=device)
                        tok_lp = lp_tf.gather(-1, tgt_toks.unsqueeze(-1)).squeeze(-1)
                        sums = tok_lp.sum(dim=-1).cpu().tolist()
                        for bi, orig_i in enumerate(m_idxs):
                            sv = float(sums[bi])
                            logp_obj_sum[orig_i] = sv
                            logp_obj_mean[orig_i] = sv / float(a_len)
                        if cl_tf is not None and cl_tf.write_norm_rel_errs:
                            write_errs_all.extend(cl_tf.write_norm_rel_errs)
                    finally:
                        if cl_tf is not None:
                            cl_tf.remove()
                        if sw_tf is not None:
                            sw_tf.remove()

                done += len(chunk)
                if done == n or done % max(128, batch_size * 8) < batch_size:
                    print(
                        f"  [v8.1 {block_tag} | {arm_name}] {done}/{n} | raw={100.0 * acc_raw[:done].mean():.1f}% "
                        f"clean_no_bcd={100.0 * acc_no_bcd[:done].mean():.1f}%"
                    )
    finally:
        if was_training:
            adapter.model.train()

    samples: list[dict[str, Any]] = []
    for i, (host_f, target_f) in enumerate(pairs):
        prof = fact_alias_profile(target_f.obj, target_f.possible_answers)
        samples.append(
            {
                "block": block_tag,
                "pair_idx": int(pair_indices_global[i]),
                "arm": arm_name,
                "source": target_f.source,
                "relation": target_f.relation,
                "relation_type": target_f.relation_type,
                "host_fact_id": host_f.fact_id,
                "target_fact_id": target_f.fact_id,
                "host_subj": host_f.subj,
                "target_subj": target_f.subj,
                "target_obj": target_f.obj,
                "target_obj_id": target_f.obj_id,
                "has_bcd": bool(prof["has_bcd"]),
                "host_prompt": host_prompts[i],
                "generated_text": gen_texts[i],
                "acc_raw": bool(acc_raw[i]),
                "acc_clean_no_cd": bool(acc_no_cd[i]),
                "acc_clean_no_bcd": bool(acc_no_bcd[i]),
                "acc_obj_only": bool(acc_obj_only[i]),
                "logp_step0": float(logp_step0[i]),
                "logp_obj_sum": float(logp_obj_sum[i]),
                "logp_obj_mean": float(logp_obj_mean[i]),
            }
        )

    return {
        "arm": arm_name,
        "hook_layers": h_layers,
        "n": n,
        "acc_raw": acc_raw,
        "acc_clean_no_cd": acc_no_cd,
        "acc_clean_no_bcd": acc_no_bcd,
        "acc_obj_only": acc_obj_only,
        "logp_step0": logp_step0,
        "logp_obj_sum": logp_obj_sum,
        "logp_obj_mean": logp_obj_mean,
        "shared_frac_by_layer": shared_frac,
        "jaccard_by_layer": jaccard,
        "top1_match_by_layer": top1_match,
        "write_norm_rel_errs": write_errs_all,
        "samples": samples,
    }


def _compute_paired_contrast_v81(
    xa: np.ndarray,
    xb: np.ndarray,
    *,
    arm_a: str,
    arm_b: str,
    clusters: Sequence[str],
    strata: Sequence[str],
    target_fact_ids: Sequence[str],
    is_binary: bool,
    n_boot: int,
    seed_tag: str,
) -> dict[str, Any]:
    """Compute exact paired contrast with cluster bootstrap CI + exact/Dedup/Durkalski McNemar."""
    fa = np.asarray(xa, dtype=np.float64)
    fb = np.asarray(xb, dtype=np.float64)
    ci = paired_bootstrap_ci(fa, fb, n_boot=n_boot, seed=("v81_c", seed_tag, arm_a, arm_b), clusters=clusters, strata=strata)
    out: dict[str, Any] = {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "val_a": float(fa.mean()),
        "val_b": float(fb.mean()),
        "diff": float(ci["point"]),
        "ci_low": float(ci["ci_low"]),
        "ci_high": float(ci["ci_high"]),
        "se": float(ci["se"]),
        "cluster_boot_p": float(ci["p_value"]),
    }
    if is_binary:
        ai = fa.astype(np.int64)
        bi = fb.astype(np.int64)
        mc = mcnemar_exact(ai, bi)
        dk = durkalski_clustered_mcnemar(ai, bi, clusters)
        dt = dedup_mcnemar_exact(ai, bi, target_fact_ids)
        do = dedup_mcnemar_exact(ai, bi, clusters)
        out["mcnemar"] = mc
        out["mcnemar_p"] = float(mc["p_value"])
        out["durkalski"] = dk
        out["durkalski_p"] = float(dk["p_value"])
        out["dedup_target_mcnemar_p"] = float(dt["p_value"])
        out["dedup_object_mcnemar_p"] = float(do["p_value"])
    return out


def _apply_holm_family(contrasts: Mapping[str, Mapping[str, Any]], keys: Sequence[str], p_field: str) -> dict[str, Any]:
    valid_keys = [k for k in keys if k in contrasts and contrasts[k].get(p_field) is not None]
    if not valid_keys:
        return {"family_size": 0, "p_field": p_field, "by_contrast": {}}
    p_vals = [float(contrasts[k][p_field]) for k in valid_keys]
    hb = holm_bonferroni(p_vals, alpha=0.05)
    return {
        "family_size": len(valid_keys),
        "p_field": p_field,
        "n_rejected_0p05": int(hb["n_rejected"]),
        "by_contrast": {
            k: {"raw_p": float(pr), "holm_adj_p": float(pa), "rejected_0p05": bool(rj)}
            for k, pr, pa, rj in zip(valid_keys, p_vals, hb["adj_pvals"], hb["rejected"])
        },
    }


def _summarize_v81_arm_suite(
    arm_results: Mapping[str, dict[str, Any]],
    arm_order: Sequence[str],
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    contrast_specs: Sequence[tuple[str, str, str]],
    *,
    n_boot: int,
    seed_prefix: str,
    indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Summarize Clean -[B+C+D], Raw, Obj-Only, and DeltaLogP_step0 across `arm_order` and `contrast_specs`."""
    n_tot = len(pairs)
    idx_arr = np.arange(n_tot, dtype=np.int64) if indices is None else np.asarray(list(indices), dtype=np.int64)
    n = int(idx_arr.size)
    if n < 2:
        return {"status": "too_few_samples", "n": n}

    clusters = [pairs[i][1].obj_id for i in idx_arr]
    strata = [pairs[i][1].relation for i in idx_arr]
    target_ids = [pairs[i][1].fact_id for i in idx_arr]

    out: dict[str, Any] = {"status": "ok", "n": n, "n_unique_objects": len(set(clusters)), "n_unique_targets": len(set(target_ids))}
    base_lp0 = arm_results["base"]["logp_step0"][idx_arr].astype(np.float64)

    for metric_name, mkey, is_bin, sub_base in (
        ("clean_no_bcd", "acc_clean_no_bcd", True, False),
        ("raw", "acc_raw", True, False),
        ("obj_only", "acc_obj_only", True, False),
        ("delta_logp_step0", "logp_step0", False, True),
    ):
        vals = {
            a: (
                arm_results[a][mkey][idx_arr].astype(np.float64) - base_lp0
                if sub_base
                else arm_results[a][mkey][idx_arr].astype(np.float64)
            )
            for a in arm_order
            if a in arm_results
        }
        arms_s: dict[str, Any] = {}
        for a, arr in vals.items():
            ci_a = paired_bootstrap_ci(
                arr, n_boot=n_boot, seed=(seed_prefix, metric_name, "arm", a), clusters=clusters, strata=strata
            )
            arms_s[a] = {
                "mean": float(arr.mean()),
                "ci_low": float(ci_a["ci_low"]),
                "ci_high": float(ci_a["ci_high"]),
                "se": float(ci_a["se"]),
                "n_hits": int(arr.sum()) if is_bin else None,
            }
        cons_s: dict[str, Any] = {}
        con_keys: list[str] = []
        for cname, a_name, b_name in contrast_specs:
            if a_name in vals and b_name in vals:
                cons_s[cname] = _compute_paired_contrast_v81(
                    vals[a_name],
                    vals[b_name],
                    arm_a=a_name,
                    arm_b=b_name,
                    clusters=clusters,
                    strata=strata,
                    target_fact_ids=target_ids,
                    is_binary=is_bin,
                    n_boot=n_boot,
                    seed_tag=f"{seed_prefix}_{metric_name}_{cname}",
                )
                con_keys.append(cname)
        hb_primary = _apply_holm_family(cons_s, con_keys, "mcnemar_p" if is_bin else "cluster_boot_p")
        hb_durk = _apply_holm_family(cons_s, con_keys, "durkalski_p") if is_bin else None
        out[metric_name] = {
            "arms": arms_s,
            "contrasts": cons_s,
            "holm_primary": hb_primary,
            **({"holm_durkalski": hb_durk} if hb_durk is not None else {}),
        }
    return out


# ---------------------------------------------------------------------------
# 3. Block B Data: Built-In Non-Encyclopedic Suite + CounterFact Non-PopQA Loader
# ---------------------------------------------------------------------------


BUILTIN_OOD_TEMPLATES: dict[str, dict[str, tuple[str, str]]] = {
    "chemical_symbol": {
        "T0": ("In chemistry, the periodic table symbol for the element ", " is"),
        "T1": ("On the periodic table, the chemical symbol representing ", " is"),
    },
    "currency_of": {
        "T0": ("In economics, the official national currency of ", " is the"),
        "T1": ("Financially, the official currency used in ", " is the"),
    },
    "antonym_of": {
        "T0": ("In English vocabulary, the direct opposite of the word ", " is"),
        "T1": ("Semantically, the primary antonym of the word ", " is"),
    },
    "french_translation": {
        "T0": ("In French, the standard translation of the English word ", " is"),
        "T1": ("Translated into French, the English word ", " is"),
    },
    "organ_system": {
        "T0": ("In human anatomy, the ", " is part of the"),
        "T1": ("Physiologically, the human ", " belongs to the"),
    },
    "unit_of_measurement": {
        "T0": ("In physics, the standard unit used to measure ", " is the"),
        "T1": ("Scientifically, the standard unit of ", " is the"),
    },
}

BUILTIN_OOD_RELATIONS: tuple[str, ...] = tuple(BUILTIN_OOD_TEMPLATES.keys())

# Curated non-encyclopedic linguistic, commonsense & scientific relations (240 facts total; 40/relation;
# zero PopQA-16 relation overlap; zero duplicate subjects across all 6 relations; zero surface leakage!)
BUILTIN_OOD_RAW_FACTS: dict[str, list[tuple[str, str]]] = {
    "chemical_symbol": [
        ("Gold", "Au"),
        ("Iron", "Fe"),
        ("Sodium", "Na"),
        ("Potassium", "K"),
        ("Silver", "Ag"),
        ("Copper", "Cu"),
        ("Mercury", "Hg"),
        ("Lead", "Pb"),
        ("Tin", "Sn"),
        ("Tungsten", "W"),
        ("Carbon", "C"),
        ("Oxygen", "O"),
        ("Nitrogen", "N"),
        ("Hydrogen", "H"),
        ("Helium", "He"),
        ("Neon", "Ne"),
        ("Argon", "Ar"),
        ("Calcium", "Ca"),
        ("Magnesium", "Mg"),
        ("Aluminum", "Al"),
        ("Silicon", "Si"),
        ("Phosphorus", "P"),
        ("Sulfur", "S"),
        ("Chlorine", "Cl"),
        ("Zinc", "Zn"),
        ("Nickel", "Ni"),
        ("Platinum", "Pt"),
        ("Uranium", "U"),
        ("Titanium", "Ti"),
        ("Cobalt", "Co"),
        ("Chromium", "Cr"),
        ("Manganese", "Mn"),
        ("Boron", "B"),
        ("Fluorine", "F"),
        ("Bromine", "Br"),
        ("Iodine", "I"),
        ("Lithium", "Li"),
        ("Barium", "Ba"),
        ("Radium", "Ra"),
        ("Xenon", "Xe"),
    ],
    "currency_of": [
        ("Japan", "Yen"),
        ("Switzerland", "Franc"),
        ("India", "Rupee"),
        ("Russia", "Ruble"),
        ("Brazil", "Real"),
        ("Mexico", "Peso"),
        ("China", "Yuan"),
        ("South Korea", "Won"),
        ("Thailand", "Baht"),
        ("Turkey", "Lira"),
        ("Poland", "Zloty"),
        ("Sweden", "Krona"),
        ("Norway", "Krone"),
        ("Israel", "Shekel"),
        ("South Africa", "Rand"),
        ("Vietnam", "Dong"),
        ("Hungary", "Forint"),
        ("Indonesia", "Rupiah"),
        ("Malaysia", "Ringgit"),
        ("Saudi Arabia", "Riyal"),
        ("United Kingdom", "Pound"),
        ("Nigeria", "Naira"),
        ("Kenya", "Shilling"),
        ("Bangladesh", "Taka"),
        ("Morocco", "Dirham"),
        ("Romania", "Leu"),
        ("Bulgaria", "Lev"),
        ("Ukraine", "Hryvnia"),
        ("Czech Republic", "Koruna"),
        ("United States", "Dollar"),
        ("Germany", "Euro"),
        ("Iran", "Rial"),
        ("Ghana", "Cedi"),
        ("Ethiopia", "Birr"),
        ("Cambodia", "Riel"),
        ("Laos", "Kip"),
        ("Myanmar", "Kyat"),
        ("Peru", "Sol"),
        ("Guatemala", "Quetzal"),
        ("Paraguay", "Guarani"),
    ],
    "antonym_of": [
        ("hot", "cold"),
        ("dark", "bright"),
        ("fast", "slow"),
        ("tall", "short"),
        ("rich", "poor"),
        ("happy", "sad"),
        ("strong", "weak"),
        ("hard", "soft"),
        ("young", "old"),
        ("clean", "dirty"),
        ("open", "closed"),
        ("full", "empty"),
        ("loud", "quiet"),
        ("heavy", "light"),
        ("sharp", "dull"),
        ("sweet", "sour"),
        ("thick", "thin"),
        ("wide", "narrow"),
        ("deep", "shallow"),
        ("brave", "cowardly"),
        ("early", "late"),
        ("cheap", "expensive"),
        ("smooth", "rough"),
        ("dry", "wet"),
        ("ancient", "modern"),
        ("polite", "rude"),
        ("generous", "stingy"),
        ("fresh", "stale"),
        ("guilty", "innocent"),
        ("humble", "arrogant"),
        ("lazy", "diligent"),
        ("major", "minor"),
        ("natural", "artificial"),
        ("permanent", "temporary"),
        ("private", "public"),
        ("rare", "common"),
        ("rigid", "flexible"),
        ("safe", "dangerous"),
        ("simple", "complex"),
        ("victory", "defeat"),
    ],
    "french_translation": [
        ("water", "eau"),
        ("bread", "pain"),
        ("milk", "lait"),
        ("cheese", "fromage"),
        ("apple", "pomme"),
        ("house", "maison"),
        ("book", "livre"),
        ("sun", "soleil"),
        ("moon", "lune"),
        ("dog", "chien"),
        ("cat", "chat"),
        ("bird", "oiseau"),
        ("horse", "cheval"),
        ("fish", "poisson"),
        ("tree", "arbre"),
        ("flower", "fleur"),
        ("fire", "feu"),
        ("snow", "neige"),
        ("rain", "pluie"),
        ("wind", "vent"),
        ("night", "nuit"),
        ("day", "jour"),
        ("week", "semaine"),
        ("month", "mois"),
        ("hand", "main"),
        ("king", "roi"),
        ("queen", "reine"),
        ("man", "homme"),
        ("woman", "femme"),
        ("child", "enfant"),
        ("friend", "ami"),
        ("door", "porte"),
        ("chair", "chaise"),
        ("bridge", "pont"),
        ("road", "route"),
        ("sky", "ciel"),
        ("sea", "mer"),
        ("mountain", "montagne"),
        ("wine", "vin"),
        ("salt", "sel"),
    ],
    "organ_system": [
        ("heart", "circulatory"),
        ("aorta", "circulatory"),
        ("artery", "circulatory"),
        ("vena cava", "circulatory"),
        ("lungs", "respiratory"),
        ("trachea", "respiratory"),
        ("diaphragm", "respiratory"),
        ("larynx", "respiratory"),
        ("stomach", "digestive"),
        ("esophagus", "digestive"),
        ("liver", "digestive"),
        ("gallbladder", "digestive"),
        ("brain", "nervous"),
        ("cerebellum", "nervous"),
        ("hippocampus", "nervous"),
        ("spinal cord", "nervous"),
        ("femur", "skeletal"),
        ("sternum", "skeletal"),
        ("clavicle", "skeletal"),
        ("patella", "skeletal"),
        ("biceps", "muscular"),
        ("triceps", "muscular"),
        ("quadriceps", "muscular"),
        ("deltoid", "muscular"),
        ("thyroid gland", "endocrine"),
        ("pituitary gland", "endocrine"),
        ("adrenal gland", "endocrine"),
        ("pineal gland", "endocrine"),
        ("kidney", "urinary"),
        ("bladder", "urinary"),
        ("ureter", "urinary"),
        ("urethra", "urinary"),
        ("spleen", "lymphatic"),
        ("thymus", "lymphatic"),
        ("lymph node", "lymphatic"),
        ("tonsil", "lymphatic"),
        ("epidermis", "integumentary"),
        ("dermis", "integumentary"),
        ("hair follicle", "integumentary"),
        ("sweat gland", "integumentary"),
    ],
    "unit_of_measurement": [
        ("force", "Newton"),
        ("energy", "Joule"),
        ("power", "Watt"),
        ("pressure", "Pascal"),
        ("frequency", "Hertz"),
        ("electric current", "Ampere"),
        ("electric charge", "Coulomb"),
        ("electric potential", "Volt"),
        ("electrical resistance", "Ohm"),
        ("capacitance", "Farad"),
        ("inductance", "Henry"),
        ("magnetic flux", "Weber"),
        ("magnetic flux density", "Tesla"),
        ("luminous flux", "Lumen"),
        ("illuminance", "Lux"),
        ("radioactivity", "Becquerel"),
        ("absorbed radiation dose", "Gray"),
        ("catalytic activity", "Katal"),
        ("thermodynamic temperature", "Kelvin"),
        ("amount of substance", "Mole"),
        ("luminous intensity", "Candela"),
        ("electric conductance", "Siemens"),
        ("length", "Meter"),
        ("mass", "Kilogram"),
        ("time", "Second"),
        ("solid angle", "Steradian"),
        ("plane angle", "Radian"),
        ("sound intensity level", "Decibel"),
        ("astronomical distance", "Parsec"),
        ("nuclear cross section", "Barn"),
        ("dynamic viscosity", "Poise"),
        ("kinematic viscosity", "Stokes"),
        ("optical power", "Diopter"),
        ("atmospheric pressure", "Bar"),
        ("radiation dose equivalent", "Sievert"),
        ("magnetic field strength", "Oersted"),
        ("atomic mass", "Dalton"),
        ("electrical impedance", "Ohm"),
        ("work", "Joule"),
        ("torque", "Newton"),
    ],
}

# Curated non-PopQA CounterFact Wikidata relations with guaranteed BOS-less safe (prefix, suffix) templates
COUNTERFACT_NON_POPQA_RELATIONS: dict[str, tuple[str, tuple[str, str], tuple[str, str]]] = {
    "P159": (
        "company_headquarters",
        ("The corporate headquarters of ", " is located in the city of"),
        ("The headquarters of ", " is situated in the city of"),
    ),
    "P103": (
        "native_language",
        ("The native language spoken by ", " is"),
        ("Linguistically, the mother tongue of ", " is"),
    ),
    "P176": (
        "product_manufacturer",
        ("The product ", " is manufactured by"),
        ("Commercially, ", " is produced by the company"),
    ),
    "P101": (
        "works_in_field",
        ("Professionally, ", " works in the field of"),
        ("Academically, ", " specializes in the field of"),
    ),
    "P37": (
        "official_language",
        ("The official language of ", " is"),
        ("Legally, the official language spoken in ", " is"),
    ),
    "P131": (
        "located_in",
        ("Geographically, ", " is located in"),
        ("On the map, ", " is situated within"),
    ),
    "P1303": (
        "plays_instrument",
        ("As a musician, ", " plays the"),
        ("Musically, ", " performs on the"),
    ),
    "P127": (
        "owned_by",
        ("The organization ", " is owned by"),
        ("Corporately, ", " is a subsidiary owned by"),
    ),
    "P20": (
        "died_in",
        ("Historically, ", " died in the city of"),
        ("In biographical records, ", " passed away in"),
    ),
    "P178": (
        "developed_by",
        ("The software or system ", " was developed by"),
        ("Technically, ", " was created and developed by"),
    ),
    "P30": (
        "continent",
        ("Geographically, ", " is located on the continent of"),
        ("On Earth, ", " lies in the continent of"),
    ),
    "P108": (
        "employer",
        ("Historically, ", " was employed by"),
        ("In their career, ", " worked for"),
    ),
    "P449": (
        "original_network",
        ("The television series ", " originally aired on"),
        ("On television, ", " first broadcast on"),
    ),
    "P264": (
        "record_label",
        ("Musically, ", " recorded for the label"),
        ("In music, ", " released albums with"),
    ),
    "P937": (
        "work_location",
        ("During their career, ", " worked in the city of"),
        ("Professionally, ", " was based in the city of"),
    ),
    "P364": (
        "original_language",
        ("The original language of ", " is"),
        ("Originally, ", " was created in the language of"),
    ),
}


def _make_custom_fact_record(
    *,
    fact_id: str,
    subj: str,
    relation: str,
    relation_type: str,
    obj: str,
    templates: Mapping[str, tuple[str, str]],
    source: str,
) -> FactRecord:
    """Build a `FactRecord` with exact template-computed `[c0, c1)` subject spans (never `str.find`)."""
    subj_c = str(subj).strip()
    obj_c = str(obj).strip()
    if not subj_c or not obj_c:
        raise ValueError(f"Empty subject or object for fact_id={fact_id!r}")
    prompts: dict[str, str] = {}
    spans: dict[str, tuple[int, int]] = {}
    for tk, (pre, suf) in templates.items():
        if not (len(pre) > 0 and pre.endswith(" ")):
            raise ValueError(f"Unsafe prefix for {relation}/{tk}: {pre!r}")
        if not (len(suf) > 1 and suf.startswith(" ") and suf == suf.rstrip()):
            raise ValueError(f"Unsafe suffix for {relation}/{tk}: {suf!r}")
        c0 = len(pre)
        c1 = c0 + len(subj_c)
        pr = f"{pre}{subj_c}{suf}"
        if pr != pr.rstrip() or pr[c0:c1] != subj_c:
            raise AssertionError(f"Span mismatch on {fact_id}: {pr[c0:c1]!r} != {subj_c!r}")
        prompts[tk] = pr
        spans[tk] = (c0, c1)

    subj_norm = normalize_text_nfkc(subj_c)
    obj_norm = normalize_text_nfkc(obj_c)
    subj_id = f"{source}_s_{hashlib.sha256(subj_norm.encode('utf-8')).hexdigest()[:12]}"
    obj_id = f"{source}_o_{hashlib.sha256(obj_norm.encode('utf-8')).hexdigest()[:12]}"
    return FactRecord(
        fact_id=fact_id,
        subj_id=subj_id,
        subj=subj_c,
        relation=relation,
        relation_type=relation_type,
        obj=obj_c,
        obj_id=obj_id,
        possible_answers=[obj_c],
        prompts=prompts,
        subject_spans=spans,
        split="POOL_TEST",
        source=source,
    )


def build_builtin_non_popqa_suite() -> list[FactRecord]:
    """Build the verified 240-fact built-in non-encyclopedic linguistic/commonsense/scientific OOD suite.

    Enforces at construction time:
      - Zero relation overlap with PopQA-16 (`ALL_RELATIONS`),
      - Zero duplicate normalized subjects across ALL 6 relations,
      - Zero surface leakage (`has_surface_leakage == False`),
      - Exact `(c0, c1)` subject spans satisfying BOS & BOS-less prefix invariants.
    """
    overlap_rels = set(BUILTIN_OOD_RELATIONS) & POPQA_16_RELATIONS_SET
    if overlap_rels:
        raise AssertionError(f"Built-in OOD suite overlaps PopQA-16 relations: {overlap_rels}")

    records: list[FactRecord] = []
    seen_subj_norms: set[str] = set()
    for rel in BUILTIN_OOD_RELATIONS:
        tmap = BUILTIN_OOD_TEMPLATES[rel]
        items = BUILTIN_OOD_RAW_FACTS[rel]
        for idx, (subj, obj) in enumerate(items):
            ns = normalize_text_nfkc(subj)
            if ns in seen_subj_norms:
                raise AssertionError(f"Duplicate subject {subj!r} in built-in OOD suite (rel={rel})")
            seen_subj_norms.add(ns)
            rec = _make_custom_fact_record(
                fact_id=f"ood_builtin_{rel}_{idx:03d}",
                subj=subj,
                relation=rel,
                relation_type="OOD-NonEncyclopedic",
                obj=obj,
                templates=tmap,
                source="builtin_non_encyclopedic",
            )
            if any(has_surface_leakage(rec.prompts[tk], rec.possible_answers, subject=rec.subj) for tk in tmap):
                raise AssertionError(
                    f"Surface leakage detected in built-in OOD fact {rec.fact_id}: subj={subj!r}, obj={obj!r}"
                )
            records.append(rec)
    return records


def parse_counterfact_rows_non_popqa(
    rows: Sequence[Mapping[str, Any]],
    *,
    exclude_subjects_norm: set[str] | None = None,
    max_per_relation: int = 80,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Parse `NeelNanda/counterfact-tracing` OR `azhx/counterfact` rows into non-PopQA `FactRecord`s.

    Strictly filters OUT all PopQA-16 Wikidata property IDs (`POPQA_OVERLAP_WIKIDATA_PIDS`),
    deduplicates by normalized subject, drops surface leakage & excluded `FIT_ALIGN` subjects,
    and deterministically caps per relation.
    """
    excl = exclude_subjects_norm or set()
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    seen_subj_norms: set[str] = set()
    stats: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        stats["rows_seen"] += 1
        # Support both `azhx/counterfact` (`requested_rewrite` nested dict) and `NeelNanda/counterfact-tracing` (flat)
        rw = row.get("requested_rewrite")
        if isinstance(rw, Mapping):
            pid = str(rw.get("relation_id", "")).strip()
            subj = str(rw.get("subject", "")).strip()
            tt = rw.get("target_true")
            obj = str(tt.get("str", "") if isinstance(tt, Mapping) else (tt or "")).strip()
            case_id = str(row.get("case_id", idx))
        else:
            pid = str(row.get("relation_id", "")).strip()
            subj = str(row.get("subject", "")).strip()
            tt = row.get("target_true")
            obj = str(tt.get("str", "") if isinstance(tt, Mapping) else (tt or "")).strip()
            case_id = str(row.get("case_id", row.get("id", idx)))

        if not pid or not subj or not obj:
            stats["dropped_empty"] += 1
            continue
        if pid in POPQA_OVERLAP_WIKIDATA_PIDS:
            stats["dropped_popqa_overlap_pid"] += 1
            continue
        if pid not in COUNTERFACT_NON_POPQA_RELATIONS:
            stats["dropped_uncurated_pid"] += 1
            continue

        rel_name, t0_tpl, t1_tpl = COUNTERFACT_NON_POPQA_RELATIONS[pid]
        if rel_name in POPQA_16_RELATIONS_SET:
            raise AssertionError(f"CounterFact relation {rel_name!r} overlaps PopQA-16!")

        ns = normalize_text_nfkc(subj)
        if ns in excl:
            stats["dropped_fit_subject_overlap"] += 1
            continue
        if ns in seen_subj_norms:
            stats["dropped_duplicate_subject"] += 1
            continue

        tmap = {"T0": t0_tpl, "T1": t1_tpl}
        rec = _make_custom_fact_record(
            fact_id=f"ood_cf_{pid}_{case_id}",
            subj=subj,
            relation=rel_name,
            relation_type="OOD-CounterFact",
            obj=obj,
            templates=tmap,
            source="counterfact_non_popqa",
        )
        if any(has_surface_leakage(rec.prompts[tk], rec.possible_answers, subject=rec.subj) for tk in tmap):
            stats["dropped_surface_leakage"] += 1
            continue

        seen_subj_norms.add(ns)
        by_rel[rel_name].append(rec)
        stats["kept_before_cap"] += 1

    out: list[FactRecord] = []
    for rel_name in sorted(by_rel.keys()):
        ordered = sorted(
            by_rel[rel_name],
            key=lambda r: hashlib.sha256(f"v81_cf|{rel_name}|{r.fact_id}".encode("utf-8")).hexdigest(),
        )
        out.extend(ordered[: int(max_per_relation)])

    stats["kept_after_cap"] = len(out)
    return out, dict(sorted(stats.items()))


def load_counterfact_non_popqa(
    *,
    exclude_subjects_norm: set[str] | None = None,
    max_per_relation: int = 80,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Load CounterFact from HF (`NeelNanda/counterfact-tracing` then `azhx/counterfact`) and filter PopQA-16 out."""
    from datasets import load_dataset

    errors: list[str] = []
    for repo_id in ("NeelNanda/counterfact-tracing", "azhx/counterfact"):
        try:
            ds = load_dataset(repo_id, split="train")
        except Exception as exc:
            errors.append(f"{repo_id} download failed: {type(exc).__name__}: {exc}")
            continue
        # Parse strictly OUTSIDE the download try/except so parser/schema bugs fail loudly!
        recs, stats = parse_counterfact_rows_non_popqa(
            ds,
            exclude_subjects_norm=exclude_subjects_norm,
            max_per_relation=max_per_relation,
        )
        if recs:
            return recs, {"dataset_repo": repo_id, **stats}
        errors.append(f"{repo_id}: returned 0 filtered rows ({stats})")

    raise RuntimeError(f"Failed to load non-PopQA CounterFact dataset: {'; '.join(errors)}")


def load_ood_non_popqa_dataset(
    tok_A: Any,
    tok_B: Any,
    *,
    fit_facts: Sequence[FactRecord],
    dryrun_synthetic: bool = False,
    include_counterfact: bool = True,
    include_builtin: bool = True,
    cf_max_per_relation: int = 80,
) -> tuple[list[FactRecord], dict[str, Any]]:
    """Build combined strictly non-PopQA OOD dataset (zero PopQA relations, zero FIT_ALIGN subject overlap)."""
    fit_subj_norms = {normalize_text_nfkc(f.subj) for f in fit_facts}
    fit_rels = {f.relation for f in fit_facts}

    raw_ood: list[FactRecord] = []
    used_subj_norms: set[str] = set(fit_subj_norms)
    cf_report: dict[str, Any] = {"enabled": False}
    builtin_report: dict[str, Any] = {"enabled": False}

    if include_builtin:
        b_all = build_builtin_non_popqa_suite()
        b_kept = []
        n_overlap = 0
        for rec in b_all:
            ns = normalize_text_nfkc(rec.subj)
            if ns in used_subj_norms:
                n_overlap += 1
                continue
            used_subj_norms.add(ns)
            b_kept.append(rec)
        raw_ood.extend(b_kept)
        builtin_report = {
            "enabled": True,
            "raw_total": len(b_all),
            "dropped_fit_subj_overlap": n_overlap,
            "kept_before_tok": len(b_kept),
        }

    if include_counterfact and not dryrun_synthetic:
        cf_recs, cf_stats = load_counterfact_non_popqa(
            exclude_subjects_norm=used_subj_norms,
            max_per_relation=cf_max_per_relation,
        )
        for rec in cf_recs:
            used_subj_norms.add(normalize_text_nfkc(rec.subj))
        raw_ood.extend(cf_recs)
        cf_report = {"enabled": True, **cf_stats}
    elif include_counterfact and dryrun_synthetic:
        cf_report = {"enabled": False, "note": "skipped HF CounterFact download in --dryrun-synthetic"}

    # Strict zero-overlap invariants before tokenizer filtering
    ood_rels = {f.relation for f in raw_ood}
    assert not (ood_rels & POPQA_16_RELATIONS_SET), f"OOD overlaps PopQA-16 relations: {ood_rels & POPQA_16_RELATIONS_SET}"
    assert not (ood_rels & fit_rels), f"OOD overlaps FIT_ALIGN relations: {ood_rels & fit_rels}"
    ood_subjs = {normalize_text_nfkc(f.subj) for f in raw_ood}
    assert not (ood_subjs & fit_subj_norms), f"OOD overlaps FIT_ALIGN subjects: {len(ood_subjs & fit_subj_norms)}"

    kept, tok_drop = filter_facts_for_tokenizers(
        raw_ood,
        {"donor": tok_A, "recipient": tok_B},
        templates=("T0",),
        drop_surface_leakage=True,
        check_answer_prefix_invariance=True,
    )
    by_source = Counter(f.source for f in kept)
    by_rel = Counter(f.relation for f in kept)
    report = {
        "n_raw": len(raw_ood),
        "n_kept": len(kept),
        "by_source": dict(sorted(by_source.items())),
        "by_relation": dict(sorted(by_rel.items())),
        "builtin": builtin_report,
        "counterfact": cf_report,
        "tokenizer_drop_report": tok_drop,
        "zero_popqa_relation_overlap": True,
        "zero_fit_subject_overlap": True,
    }
    return kept, report


def _select_balanced_ood_pairs(
    all_pairs: Sequence[tuple[FactRecord, FactRecord]],
    max_pairs: int,
    *,
    seed: str = "keygraft_v81_ood_pairs",
) -> list[tuple[FactRecord, FactRecord]]:
    """Deterministically select up to `max_pairs` balanced across `builtin_non_encyclopedic` and `counterfact_non_popqa`."""
    if len(all_pairs) <= max_pairs:
        return list(all_pairs)
    by_src: dict[str, list[tuple[FactRecord, FactRecord]]] = defaultdict(list)
    for pair in all_pairs:
        by_src[pair[1].source].append(pair)

    if len(by_src) <= 1:
        return subsample_pairs_deterministic(all_pairs, max_pairs=max_pairs, seed=seed)

    sources = sorted(by_src.keys())
    half = max_pairs // len(sources)
    chosen: list[tuple[FactRecord, FactRecord]] = []
    leftover: list[tuple[FactRecord, FactRecord]] = []
    for src in sources:
        ranked = sorted(
            by_src[src],
            key=lambda ht: hashlib.sha256(f"{seed}|{src}|{ht[0].fact_id}|{ht[1].fact_id}".encode("utf-8")).hexdigest(),
        )
        chosen.extend(ranked[:half])
        leftover.extend(ranked[half:])
    if len(chosen) < max_pairs and leftover:
        rem = max_pairs - len(chosen)
        chosen.extend(subsample_pairs_deterministic(leftover, max_pairs=rem, seed=f"{seed}_rem"))
    return chosen[:max_pairs]


# ---------------------------------------------------------------------------
# 4. Block C: Full-Rank (n_fit > d_B) 4-Edge Plaquette Holonomy Stratification
# ---------------------------------------------------------------------------


def _fit_multi_block_procrustes_R_fp64(
    blocks_A: Sequence[torch.Tensor],
    blocks_B: Sequence[torch.Tensor],
    *,
    device: str | torch.device | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact fp64 orthogonal Procrustes `R64 [d_B, d_A]` over Frobenius-normalized centered blocks (no fp32 cast)."""
    if not blocks_A or len(blocks_A) != len(blocks_B):
        raise ValueError("blocks_A and blocks_B must be non-empty sequences of equal length")
    linalg_dev = resolve_linalg_device(device)
    with torch.no_grad():
        d_a = int(blocks_A[0].shape[1])
        d_b = int(blocks_B[0].shape[1])
        M = torch.zeros((d_b, d_a), dtype=torch.float64, device=linalg_dev)
        for za_in, zb_in in zip(blocks_A, blocks_B):
            za = za_in.to(device=linalg_dev, dtype=torch.float64)
            zb = zb_in.to(device=linalg_dev, dtype=torch.float64)
            za_c = za - za.mean(dim=0, keepdim=True)
            zb_c = zb - zb.mean(dim=0, keepdim=True)
            na = torch.linalg.norm(za_c).clamp_min(eps)
            nb = torch.linalg.norm(zb_c).clamp_min(eps)
            M = M + (zb_c / nb).T @ (za_c / na)
        u64, _, vh64 = torch.linalg.svd(M, full_matrices=False)
        R64 = u64 @ vh64
        d_min = min(d_a, d_b)
        tr_rtr = float((R64 * R64).sum().item())
        if abs(tr_rtr - float(d_min)) >= 1e-6:
            raise AssertionError(
                f"fp64 Procrustes orthogonality invariant failed: tr(R^T R)={tr_rtr:.9f} vs {d_min}"
            )
        return R64.detach().cpu().contiguous()


def _resolve_full_rank_strata_bounds(
    k_samp: int,
    *,
    d_min: int | None = None,
    top_cut: int = 64,
    mid_cut: int = 256,
    tail_cut: int = 3072,
    bottom_dim: int = 512,
) -> dict[str, tuple[int, int]]:
    """Compute exact 0-indexed `[start, end)` bounds for `Top-64`, `Mid-65..256`, `Tail-257..3072`,
    `Bottom-512`, and symmetric `Bottom-512 (In-Rank)` (`[min(d_A, d_B) - 512, min(d_A, d_B))`).

    When `k_samp >= 3584` (real `Qwen2.5-7B` `d_B=3584` & `Llama-3.1-8B` `d_A=4096`), returns exact:
      - `top_64`: `[0, 64)`
      - `mid_65_256`: `[64, 256)`
      - `tail_257_3072`: `[256, 3072)`
      - `bottom_512`: `[k_samp - 512, k_samp)` (`[3072, 3584)` on Qwen2.5; `[3584, 4096)` on Llama-3.1)
      - `bottom_512_in_rank`: `[d_min - 512, d_min)` (`[3072, 3584)` on BOTH donor & recipient, avoiding `ker(R)`!)
    When `k_samp < top_cut + bottom_dim` (tiny synthetic test matrices), scales proportionally so
    every stratum is strictly non-empty and cleanly bounded inside `[0, k_samp)`.
    """
    if k_samp < 4:
        raise ValueError(f"Need sampled_rank >= 4 for 4-stratum holonomy, got {k_samp}")
    eff_in_rank = min(k_samp, int(d_min)) if d_min is not None else k_samp

    if k_samp >= max(mid_cut + 1, top_cut + bottom_dim) and k_samp > tail_cut:
        r1 = int(top_cut)
        r2 = int(mid_cut)
        r3 = int(tail_cut)
        r_bot = int(bottom_dim)
        bot_start = max(r2, k_samp - r_bot)
        ir_start = max(r2, eff_in_rank - r_bot)
        bounds = {
            "top_64": (0, r1),
            "mid_65_256": (r1, r2),
            "tail_257_3072": (r2, min(r3, bot_start)),
            "bottom_512": (bot_start, k_samp),
            "bottom_512_in_rank": (ir_start, eff_in_rank),
        }
        if bot_start > r3:
            bounds["tail_257_to_bottom"] = (r2, bot_start)
        return bounds

    # Compact / synthetic scaling
    r1 = max(1, min(int(top_cut), k_samp // 8))
    r2 = max(r1 + 1, min(int(mid_cut), k_samp // 4))
    r_bot = max(1, min(int(bottom_dim), k_samp // 4))
    bot_start = max(r2 + 1, k_samp - r_bot)
    if bot_start >= k_samp:
        bot_start = k_samp - 1
    r_bot_ir = max(1, min(int(bottom_dim), eff_in_rank // 4))
    ir_start = max(0, eff_in_rank - r_bot_ir)
    if ir_start >= eff_in_rank:
        ir_start = max(0, eff_in_rank - 1)
    return {
        "top_64": (0, r1),
        "mid_65_256": (r1, r2),
        "tail_257_3072": (r2, bot_start),
        "bottom_512": (bot_start, k_samp),
        "bottom_512_in_rank": (ir_start, eff_in_rank),
    }


@torch.no_grad()
def compute_full_rank_plaquette_holonomy(
    R_by_layer: Sequence[torch.Tensor],
    fit_streams_A: Sequence[Mapping[str, torch.Tensor]],
    fit_streams_B: Sequence[Mapping[str, torch.Tensor]],
    *,
    R_global: torch.Tensor | None = None,
    top_cut: int = 64,
    mid_cut: int = 256,
    tail_cut: int = 3072,
    bottom_dim: int = 512,
    linalg_device: str | torch.device = "auto",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute exact fp64 full-rank 4-edge plaquette holonomy (`H_fwd` vs `H_bwd`, `diag == 1.0000` exact!)
    stratified into `Top-64`, `Mid-65..256`, `Tail-257..3072`, and `Bottom-512` on both `h_mid` and `d_mlp`
    across BOTH donor and recipient sides.
    """
    t0 = time.perf_counter()
    linalg_dev = resolve_linalg_device(linalg_device)
    n_l = len(R_by_layer)
    if n_l < 2:
        raise ValueError(f"compute_full_rank_plaquette_holonomy requires >= 2 layers, got {n_l}")

    R64_list = [r.detach().to(device=linalg_dev, dtype=torch.float64).contiguous() for r in R_by_layer]
    d_B, d_A = int(R64_list[0].shape[0]), int(R64_list[0].shape[1])
    d_min = min(d_A, d_B)
    n_fit = int(fit_streams_A[0]["h_mid"].shape[0])
    R_flat = torch.stack([r.reshape(-1) for r in R64_list], dim=0)  # [L, d_B*d_A]
    R_glob_flat = (
        R_global.detach().to(device=linalg_dev, dtype=torch.float64).contiguous().reshape(-1)
        if R_global is not None
        else None
    )

    def _frob_row(M_mat: torch.Tensor) -> np.ndarray:
        return (R_flat @ M_mat.reshape(-1)).detach().cpu().numpy()

    def _safe_self_norm(row_vals: np.ndarray, diag_idx: int) -> np.ndarray:
        self_tr = float(row_vals[diag_idx])
        if math.isfinite(self_tr) and self_tr > 1e-12:
            normed = row_vals / self_tr
            if abs(float(normed[diag_idx]) - 1.0) > 1e-9:
                raise AssertionError(f"Self-trace diag != 1.0: {normed[diag_idx]}")
            return normed
        return np.full_like(row_vals, np.nan)

    raw_tr = (R_flat @ R_flat.T).detach().cpu().numpy()
    unw_mat = np.empty_like(raw_tr)
    for l_idx in range(n_l):
        unw_mat[l_idx] = _safe_self_norm(raw_tr[l_idx], l_idx)

    npz_out: dict[str, np.ndarray] = {"hol_unweighted": unw_mat.astype(np.float32)}
    streams_out: dict[str, Any] = {}

    for stream_name in ("h_mid", "d_mlp"):
        streams_out[stream_name] = {}
        for side_name, streams_list, d_side, is_donor in (
            ("donor_side", fit_streams_A, d_A, True),
            ("recipient_side", fit_streams_B, d_B, False),
        ):
            energy_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
            zero_null_mat = np.full((n_l, n_l), np.nan, dtype=np.float64)
            strata_unw_mats: dict[str, np.ndarray] = {}
            strata_eng_mats: dict[str, np.ndarray] = {}
            strata_bounds_seen: dict[str, tuple[int, int]] = {}
            strata_var_frac: dict[str, list[float]] = defaultdict(list)
            strata_self_tr_frac: dict[str, list[float]] = defaultdict(list)
            strata_sv_min: dict[str, list[float]] = defaultdict(list)
            strata_sv_max: dict[str, list[float]] = defaultdict(list)
            k_samp_list: list[int] = []
            vs_glob_e: list[float] = []

            # Pass 1 per (stream, side): exact fp64 right SVDs across all layers -> ONE consistent
            # stratum partition resolved against `min(k_samp_list)` so every layer uses identical bounds!
            layer_svd_cache: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            for l_idx in range(n_l):
                Rl = R64_list[l_idx]
                x = streams_list[l_idx][stream_name].detach().to(device=linalg_dev, dtype=torch.float64)
                x_c = x - x.mean(dim=0, keepdim=True)
                tot_var = float((x_c * x_c).sum().clamp_min(1e-30).item())

                # Full energy-weighted holonomy
                M_e = ((Rl @ x_c.T) @ x_c) if is_donor else (x_c.T @ (x_c @ Rl))
                raw_e = _frob_row(M_e)
                energy_mat[l_idx] = _safe_self_norm(raw_e, l_idx)
                if R_glob_flat is not None:
                    denom = float(raw_e[l_idx]) if raw_e[l_idx] > 1e-12 else tot_var
                    vs_glob_e.append(float((M_e.reshape(-1) @ R_glob_flat).item() / denom))

                U, s = _fast_right_svd_eigh_fp64_centered(x_c)
                k_samp_list.append(int(U.shape[1]))
                layer_svd_cache.append((U, s, tot_var))

            min_k_samp = int(min(k_samp_list))
            max_k_samp = int(max(k_samp_list))
            bounds = _resolve_full_rank_strata_bounds(
                min_k_samp, d_min=d_min, top_cut=top_cut, mid_cut=mid_cut, tail_cut=tail_cut, bottom_dim=bottom_dim
            )
            for s_key, (a_i, b_i) in bounds.items():
                if not (0 <= a_i < b_i <= min_k_samp):
                    raise AssertionError(
                        f"Invalid consistent stratum bounds {s_key}=({a_i}, {b_i}) for min_k_samp={min_k_samp}"
                    )
                strata_unw_mats[s_key] = np.full((n_l, n_l), np.nan, dtype=np.float64)
                strata_eng_mats[s_key] = np.full((n_l, n_l), np.nan, dtype=np.float64)
                strata_bounds_seen[s_key] = (a_i, b_i)

            # Pass 2 per (stream, side): evaluate every stratum using the exact shared `bounds`
            for l_idx in range(n_l):
                Rl = R64_list[l_idx]
                U, s, tot_var = layer_svd_cache[l_idx]
                k_samp = int(U.shape[1])
                var_s = s * s
                RU = (Rl @ U) if is_donor else (U.T @ Rl)

                for s_key, (a_i, b_i) in bounds.items():
                    if is_donor:
                        M_su = RU[:, a_i:b_i] @ U[:, a_i:b_i].T
                        M_se = (RU[:, a_i:b_i] * var_s[a_i:b_i].unsqueeze(0)) @ U[:, a_i:b_i].T
                    else:
                        M_su = U[:, a_i:b_i] @ RU[a_i:b_i, :]
                        M_se = (U[:, a_i:b_i] * var_s[a_i:b_i].unsqueeze(0)) @ RU[a_i:b_i, :]
                    raw_su = _frob_row(M_su)
                    strata_unw_mats[s_key][l_idx] = _safe_self_norm(raw_su, l_idx)
                    strata_eng_mats[s_key][l_idx] = _safe_self_norm(_frob_row(M_se), l_idx)
                    strata_self_tr_frac[s_key].append(float(raw_su[l_idx]) / float(max(1, b_i - a_i)))
                    strata_var_frac[s_key].append(float(var_s[a_i:b_i].sum().item() / tot_var))
                    strata_sv_min[s_key].append(float(s[b_i - 1].item()))
                    strata_sv_max[s_key].append(float(s[a_i].item()))

                if k_samp < d_side:
                    M_all_samp = (RU @ U.T) if is_donor else (U @ RU)
                    zero_null_mat[l_idx] = _safe_self_norm(raw_tr[l_idx] - _frob_row(M_all_samp), l_idx)

            del layer_svd_cache
            mean_k_samp = int(round(float(np.mean(k_samp_list))))
            zero_var_dim = int(max(0, d_side - mean_k_samp))
            full_rank_verified = bool(min_k_samp == d_side and zero_var_dim == 0)

            strata_summary: dict[str, Any] = {}
            for s_key, (a_i, b_i) in strata_bounds_seen.items():
                u_mat = strata_unw_mats[s_key]
                e_mat = strata_eng_mats[s_key]
                u_ok = bool(np.all(np.isfinite(u_mat)))
                e_ok = bool(np.all(np.isfinite(e_mat)))
                if u_ok:
                    assert float(np.max(np.abs(np.diag(u_mat) - 1.0))) < 1e-6
                if e_ok:
                    assert float(np.max(np.abs(np.diag(e_mat) - 1.0))) < 1e-6
                strata_summary[s_key] = {
                    "rank_start_1idx": int(a_i + 1),
                    "rank_end_1idx": int(b_i),
                    "dim": int(b_i - a_i),
                    "mean_self_trace_frac": (
                        float(np.mean(strata_self_tr_frac[s_key])) if strata_self_tr_frac[s_key] else None
                    ),
                    "mean_var_explained": float(np.mean(strata_var_frac[s_key])) if strata_var_frac[s_key] else None,
                    "sv_min_mean": float(np.mean(strata_sv_min[s_key])) if strata_sv_min[s_key] else None,
                    "sv_max_mean": float(np.mean(strata_sv_max[s_key])) if strata_sv_max[s_key] else None,
                    "unweighted": (
                        _summarize_bidirectional_holonomy_matrix(
                            u_mat, zero_var_dim=zero_var_dim, sampled_rank=mean_k_samp
                        )
                        if u_ok
                        else None
                    ),
                    "energy_weighted": (
                        _summarize_bidirectional_holonomy_matrix(
                            e_mat, zero_var_dim=zero_var_dim, sampled_rank=mean_k_samp
                        )
                        if e_ok
                        else None
                    ),
                }
                side_tag = "donor" if is_donor else "recip"
                npz_out[f"hol_{stream_name}_{side_tag}_{s_key}_unw"] = u_mat.astype(np.float32)
                npz_out[f"hol_{stream_name}_{side_tag}_{s_key}_eng"] = e_mat.astype(np.float32)

            znull_ok = bool(np.all(np.isfinite(zero_null_mat)))
            side_tag = "donor" if is_donor else "recip"
            npz_out[f"hol_{stream_name}_{side_tag}_energy"] = energy_mat.astype(np.float32)

            streams_out[stream_name][side_name] = {
                "d_side": int(d_side),
                "n_fit": int(n_fit),
                "sampled_rank_mean": mean_k_samp,
                "sampled_rank_min": min_k_samp,
                "sampled_rank_max": max_k_samp,
                "sampled_rank_by_layer": [int(k) for k in k_samp_list],
                "strata_bounds_consistent_across_layers": True,
                "zero_var_dim": zero_var_dim,
                "full_rank_verified": full_rank_verified,
                "energy_weighted": _summarize_bidirectional_holonomy_matrix(
                    energy_mat, zero_var_dim=zero_var_dim, sampled_rank=mean_k_samp
                ),
                "strata": strata_summary,
                "exact_zero_variance_nullspace": {
                    "available": znull_ok,
                    "zero_var_dim": zero_var_dim,
                    **(
                        _summarize_bidirectional_holonomy_matrix(
                            zero_null_mat, zero_var_dim=zero_var_dim, sampled_rank=mean_k_samp
                        )
                        if znull_ok
                        else {"mean_adjacent_forward": None, "mean_adjacent_backward": None}
                    ),
                },
                "vs_R_global_energy_weighted": vs_glob_e if R_glob_flat is not None else None,
            }

    def _side_stratum(stream: str, side: str, stratum: str) -> Mapping[str, Any]:
        return streams_out[stream][side]["strata"][stratum]["unweighted"] or {}

    limitation6_check = {
        "n_fit": int(n_fit),
        "d_A": int(d_A),
        "d_B": int(d_B),
        "n_fit_gt_d_B": bool(n_fit > d_B),
        "n_fit_gt_d_A": bool(n_fit > d_A),
        "full_rank_donor_h_mid": bool(streams_out["h_mid"]["donor_side"]["full_rank_verified"]),
        "full_rank_recipient_h_mid": bool(streams_out["h_mid"]["recipient_side"]["full_rank_verified"]),
        "full_rank_donor_d_mlp": bool(streams_out["d_mlp"]["donor_side"]["full_rank_verified"]),
        "full_rank_recipient_d_mlp": bool(streams_out["d_mlp"]["recipient_side"]["full_rank_verified"]),
        "h_mid_top64_donor_fwd": _side_stratum("h_mid", "donor_side", "top_64").get("mean_adjacent_forward"),
        "h_mid_top64_donor_bwd": _side_stratum("h_mid", "donor_side", "top_64").get("mean_adjacent_backward"),
        "h_mid_top64_recip_fwd": _side_stratum("h_mid", "recipient_side", "top_64").get("mean_adjacent_forward"),
        "h_mid_top64_recip_bwd": _side_stratum("h_mid", "recipient_side", "top_64").get("mean_adjacent_backward"),
        "d_mlp_top64_donor_fwd": _side_stratum("d_mlp", "donor_side", "top_64").get("mean_adjacent_forward"),
        "d_mlp_top64_donor_bwd": _side_stratum("d_mlp", "donor_side", "top_64").get("mean_adjacent_backward"),
        "d_mlp_top64_recip_fwd": _side_stratum("d_mlp", "recipient_side", "top_64").get("mean_adjacent_forward"),
        "d_mlp_top64_recip_bwd": _side_stratum("d_mlp", "recipient_side", "top_64").get("mean_adjacent_backward"),
        "h_mid_bottom512_donor_fwd": _side_stratum("h_mid", "donor_side", "bottom_512").get("mean_adjacent_forward"),
        "h_mid_bottom512_donor_bwd": _side_stratum("h_mid", "donor_side", "bottom_512").get("mean_adjacent_backward"),
        "h_mid_bottom512_donor_ratio": _side_stratum("h_mid", "donor_side", "bottom_512").get("fwd_over_bwd_adjacent_ratio"),
        "h_mid_bottom512_in_rank_donor_fwd": _side_stratum("h_mid", "donor_side", "bottom_512_in_rank").get("mean_adjacent_forward"),
        "h_mid_bottom512_in_rank_donor_bwd": _side_stratum("h_mid", "donor_side", "bottom_512_in_rank").get("mean_adjacent_backward"),
        "h_mid_bottom512_in_rank_donor_ratio": _side_stratum("h_mid", "donor_side", "bottom_512_in_rank").get("fwd_over_bwd_adjacent_ratio"),
        "h_mid_bottom512_recip_fwd": _side_stratum("h_mid", "recipient_side", "bottom_512").get("mean_adjacent_forward"),
        "h_mid_bottom512_recip_bwd": _side_stratum("h_mid", "recipient_side", "bottom_512").get("mean_adjacent_backward"),
        "h_mid_bottom512_recip_ratio": _side_stratum("h_mid", "recipient_side", "bottom_512").get("fwd_over_bwd_adjacent_ratio"),
        "h_mid_bottom512_in_rank_recip_fwd": _side_stratum("h_mid", "recipient_side", "bottom_512_in_rank").get("mean_adjacent_forward"),
        "h_mid_bottom512_in_rank_recip_bwd": _side_stratum("h_mid", "recipient_side", "bottom_512_in_rank").get("mean_adjacent_backward"),
        "h_mid_bottom512_in_rank_recip_ratio": _side_stratum("h_mid", "recipient_side", "bottom_512_in_rank").get("fwd_over_bwd_adjacent_ratio"),
        "d_mlp_bottom512_donor_fwd": _side_stratum("d_mlp", "donor_side", "bottom_512").get("mean_adjacent_forward"),
        "d_mlp_bottom512_donor_bwd": _side_stratum("d_mlp", "donor_side", "bottom_512").get("mean_adjacent_backward"),
        "d_mlp_bottom512_in_rank_donor_fwd": _side_stratum("d_mlp", "donor_side", "bottom_512_in_rank").get("mean_adjacent_forward"),
        "d_mlp_bottom512_in_rank_donor_bwd": _side_stratum("d_mlp", "donor_side", "bottom_512_in_rank").get("mean_adjacent_backward"),
        "d_mlp_bottom512_recip_fwd": _side_stratum("d_mlp", "recipient_side", "bottom_512").get("mean_adjacent_forward"),
        "d_mlp_bottom512_recip_bwd": _side_stratum("d_mlp", "recipient_side", "bottom_512").get("mean_adjacent_backward"),
        "d_mlp_bottom512_in_rank_recip_fwd": _side_stratum("d_mlp", "recipient_side", "bottom_512_in_rank").get("mean_adjacent_forward"),
        "d_mlp_bottom512_in_rank_recip_bwd": _side_stratum("d_mlp", "recipient_side", "bottom_512_in_rank").get("mean_adjacent_backward"),
    }

    summary = {
        "n_layers": n_l,
        "n_fit": n_fit,
        "d_A": d_A,
        "d_B": d_B,
        "d_min": d_min,
        "unweighted": _summarize_bidirectional_holonomy_matrix(
            unw_mat, zero_var_dim=0, sampled_rank=d_min
        ),
        "streams": streams_out,
        "limitation6_full_rank_check": limitation6_check,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return summary, npz_out


# ---------------------------------------------------------------------------
# 5. Block Runners (Block A: A1 + optional A2; Block B: OOD; Block C: Full-Rank)
# ---------------------------------------------------------------------------


def _run_block_a_subpair(
    *,
    sub_tag: str,
    donor_name: str,
    recip_name: str,
    l_A: int,
    l_B: int,
    bins_to_eval: Sequence[int | None],
    n_fit: int,
    max_pairs: int,
    max_new_tokens: int,
    batch_size: int,
    n_boot: int,
    q2pi_seed: int,
    device: torch.device,
    linalg_dev: str,
    device_map: str,
    is_syn: bool,
    syn_moe: bool,
    syn_dtype: torch.dtype,
    out_dir: Path,
    donor_cache_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one Block A sub-block (A1 Dense `D=18944` or A2 MoE `D_exp=768`)."""
    t0 = time.perf_counter()
    print(f"\n[v8.1 Block {sub_tag}] {donor_name} (L{l_A}) -> {recip_name} (L{l_B}) | max_pairs={max_pairs}")

    if is_syn:
        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=2048)
    else:
        tok_A = load_hf_tokenizer_v4(donor_name)
        tok_B = load_hf_tokenizer_v4(recip_name)

    facts, drop_report = load_popqa_filtered(tok_A, tok_B, dryrun_synthetic=is_syn)
    dataset_summary = summarize_dataset(facts)
    manifest_sha = str(dataset_summary.get("manifest_sha256") or compute_dataset_manifest_sha256(facts))
    pool_fit_all = [f for f in facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in facts if f.split == "POOL_TEST"]
    fit_facts = select_stratified_fit_facts(pool_fit_all, n_fit=min(n_fit, len(pool_fit_all)))
    test_facts = list(pool_test_all[:48] if is_syn else pool_test_all)
    test_idx_map = {f.fact_id: i for i, f in enumerate(test_facts)}

    # Step 1: Donor Pass (with optional stage cache reuse across A1 & A2!)
    cache_p = donor_cache_path or (out_dir / f"cache_donor_{sub_tag}.pt")
    donor_hit = False
    donor_pass_t0: dict[str, bool] = {}
    donor_fit_ext: dict[str, Any] = {}
    donor_test_ext: dict[str, Any] = {}
    donor_meta: dict[str, Any] = {}

    if cache_p.is_file():
        cached = load_torch(cache_p, map_location="cpu")
        ck = cached.get("cache_key", {}) if isinstance(cached, dict) else {}
        if (
            isinstance(cached, dict)
            and ck.get("donor") == donor_name
            and ck.get("l_A") == int(l_A)
            and ck.get("n_fit_actual") == len(fit_facts)
            and ck.get("n_test_actual") == len(test_facts)
            and ck.get("max_new_tokens") == int(max_new_tokens)
            and ck.get("manifest_sha") == manifest_sha
            and bool(ck.get("is_syn", False)) == bool(is_syn)
            and (not is_syn or str(ck.get("syn_dtype", "")) == str(syn_dtype))
        ):
            donor_hit = True
            donor_pass_t0 = cached["donor_pass_t0"]
            donor_fit_ext = cached["donor_fit_ext"]
            donor_test_ext = cached["donor_test_ext"]
            donor_meta = dict(cached["donor_meta"])
            print(f"  [v8.1 Block {sub_tag}] Donor cache HIT -> {cache_p}")

    if not donor_hit:
        if is_syn:
            from studies.keygraft.dryrun import SyntheticCausalLM

            donor: nn.Module = SyntheticCausalLM(
                vocab_size=2048,
                hidden_size=40,
                intermediate_size=96,
                num_layers=4,
                is_moe=False,
                seed_tag="v81_donor_a",
            ).to(device=device, dtype=syn_dtype)
        else:
            donor = load_hf_causal_lm_v4(donor_name, device=device, device_map_mode=device_map)

        donor_adapter = inspect_model(donor, warn_on_post_norm=True)
        donor_sanity = run_startup_sanity(donor, tok_A, device=device)
        donor_meta = {
            "donor": donor_name,
            "l_A": l_A,
            "arch": donor_adapter.arch,
            "d_model": donor_adapter.d_model,
            "n_layers": donor_adapter.n_layers,
            "startup_sanity_passed": bool(donor_sanity["passed"]),
        }
        donor_pass_t0, _ = screen_t0_recall_batched(
            donor, tok_A, test_facts, max_new_tokens=max_new_tokens, batch_size=batch_size,
            device=device, use_kv_cache=not is_syn, label=f"donor_{sub_tag}",
        )
        donor_fit_ext = extract_layer_states_and_active_energy(
            donor_adapter, tok_A, fit_facts, l_A, batch_size=batch_size, device=device,
            accumulate_active_energy=False, label=f"donor_{sub_tag}_fit",
        )
        donor_test_ext = extract_layer_states_and_active_energy(
            donor_adapter, tok_A, test_facts, l_A, batch_size=batch_size, device=device,
            accumulate_active_energy=False, label=f"donor_{sub_tag}_test",
        )
        free_model_vram(donor)
        del donor_adapter, donor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        atomic_save_torch(
            cache_p,
            {
                "donor_pass_t0": donor_pass_t0,
                "donor_fit_ext": donor_fit_ext,
                "donor_test_ext": donor_test_ext,
                "donor_meta": donor_meta,
                "cache_key": {
                    "donor": donor_name,
                    "l_A": int(l_A),
                    "n_fit_actual": len(fit_facts),
                    "n_test_actual": len(test_facts),
                    "max_new_tokens": int(max_new_tokens),
                    "manifest_sha": manifest_sha,
                    "is_syn": is_syn,
                    "syn_dtype": str(syn_dtype) if is_syn else None,
                },
            },
        )

    # Step 2: Load Recipient B & Run Fail-Fast Parity Gates
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        recipient: nn.Module = SyntheticCausalLM(
            vocab_size=2048,
            hidden_size=32,
            intermediate_size=64,
            num_layers=6,
            is_moe=syn_moe,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=24,
            seed_tag=f"v81_recip_{sub_tag}_{'moe' if syn_moe else 'dense'}",
        ).to(device=device, dtype=syn_dtype)
    else:
        recipient = load_hf_causal_lm_v4(recip_name, device=device, device_map_mode=device_map)

    adapter_B = inspect_model(recipient, warn_on_post_norm=True)
    post_layers = list(range(l_B + 1, adapter_B.n_layers))
    first_spec = adapter_B.get_layer(post_layers[0])
    recip_is_moe = bool(first_spec.is_moe)
    if recip_is_moe:
        post_layers = [l for l in post_layers if adapter_B.get_layer(l).is_moe]
    else:
        post_layers = [l for l in post_layers if adapter_B.get_layer(l).dense_mlp is not None]
    d_fiber = int(first_spec.d_exp if recip_is_moe else first_spec.d_act)
    primary_k = (6 if is_syn else 8) if recip_is_moe else (16 if is_syn else 64)
    primary_k = max(1, min(primary_k, d_fiber - 1))

    recip_sanity = run_startup_sanity(recipient, tok_B, device=device)
    g_exp9a_parity = run_g_exp9a_parity_check(
        adapter_B,
        tok_B,
        test_facts[:3],
        l_B=l_B,
        post_layers=post_layers,
        band_layers=[],
        device=device,
        primary_k=primary_k,
        n_prompts=2,
        check_dual_pos=True,
    )
    g_v81_parity = verify_v81_hook_parity(
        adapter_B, tok_B, test_facts[:2], l_B=l_B, post_layers=post_layers, device=device
    )
    use_kv_cache = bool(g_exp9a_parity["supports_kv_cache"])

    # Step 3: Screen Recipient B -> TEST_BOTH_KNOWN pairs -> Fit Procrustes R_out
    recip_pass_t0, _ = screen_t0_recall_batched(
        recipient, tok_B, test_facts, max_new_tokens=max_new_tokens, batch_size=batch_size,
        device=device, use_kv_cache=use_kv_cache, label=f"recip_{sub_tag}",
    )
    test_both_known = [
        f for f in test_facts if donor_pass_t0.get(f.fact_id, False) and recip_pass_t0.get(f.fact_id, False)
    ]
    syn_bk_fallback = False
    if is_syn and len(test_both_known) < 8:
        syn_bk_fallback = True
        test_both_known = list(test_facts)

    all_bk_pairs = build_swap_pairs(test_both_known, seed="keygraft_v4_exp5_moe")
    max_pairs_eff = min(max_pairs, 10) if is_syn else max_pairs
    test_pairs = subsample_pairs_deterministic(all_bk_pairs, max_pairs=max_pairs_eff)
    n_pairs = len(test_pairs)
    if n_pairs == 0:
        raise RuntimeError(f"[{sub_tag}] Zero TEST_BOTH_KNOWN swap pairs!")

    recip_fit_ext = extract_layer_states_and_active_energy(
        adapter_B, tok_B, fit_facts, l_B, batch_size=batch_size, device=device,
        accumulate_active_energy=False, label=f"recip_{sub_tag}_fit",
    )
    recip_test_ext = extract_layer_states_and_active_energy(
        adapter_B, tok_B, test_facts, l_B, batch_size=batch_size, device=device,
        accumulate_active_energy=False, label=f"recip_{sub_tag}_test",
    )
    recip_test_h_out_ans = extract_layer_h_out_at_ans(
        adapter_B, tok_B, test_facts, l_B, batch_size=batch_size, device=device
    )

    map_out = fit_procrustes(donor_fit_ext["h_out"], recip_fit_ext["h_out"], device=linalg_dev).to("cpu")

    # Step 4: Clean Target SwiGLU Reference Capture (p_subj + t_ans)
    unique_targets = {t_f.fact_id: t_f for _, t_f in test_pairs}
    uniq_target_ids = sorted(unique_targets.keys())
    uniq_prompt_ids, uniq_subj_pos = [], []
    for tid in uniq_target_ids:
        tf = unique_targets[tid]
        pr, sp = tf.get_prompt_and_span("T0")
        uniq_subj_pos.append(locate_subject_last_token(tok_B, pr, tf.subj, char_span=sp))
        uniq_prompt_ids.append(list(tok_B(pr, add_special_tokens=True)["input_ids"]))

    uniq_refs = capture_swiglu_targets_for_prompts(
        adapter_B, uniq_prompt_ids, uniq_subj_pos, post_layers, batch_size=batch_size,
        device=device, capture_ans=True,
    )
    target_refs_by_id = dict(zip(uniq_target_ids, uniq_refs))

    target_indices_p = [test_idx_map[t.fact_id] for _, t in test_pairs]
    z_A_targets = torch.from_numpy(donor_test_ext["h_out"][target_indices_p])
    z_B_targets = torch.from_numpy(recip_test_ext["h_out"][target_indices_p])
    z_B_targets_ans = torch.from_numpy(recip_test_h_out_ans[target_indices_p])
    z_hat_out = map_key(z_A_targets, map_out, mode="push")

    # Step 5: Causal Sweep (Quantile-Bin B sweep + G01_norm_matched, G10, G11 + MC-1 Super-Ceiling)
    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] = {}
    auditor = QuantileBinOfflineAuditor(
        adapter_B,
        post_layers,
        n_bins_list=DEFAULT_QUANTILE_BINS,
        audit_k_grid=[primary_k],
        q2pi_seed=q2pi_seed,
        q2pi_cache=q2pi_cache,
    )

    # (arm_name, z_swap, dual_pair, clamp_mode, clamp_pos, n_bins)
    arm_specs: list[tuple[str, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None, str | None, str, int | None]] = [
        ("base", None, None, None, "subj", None),
        ("G00", z_hat_out, None, "observe_only", "subj", None),
        ("G01_norm_matched", z_hat_out, None, "swiglu_up_only_norm_matched", "subj", None),
        ("G10", z_hat_out, None, "swiglu_gate_only", "subj", None),
        ("G11", z_hat_out, None, "swiglu_both", "subj", None),
    ]
    for b_val in bins_to_eval:
        arm_specs.append((bin_arm_name(b_val), z_hat_out, None, "gate_quantile_bins", "subj", b_val))
    arm_specs.extend(
        [
            ("C11_self_swap_dual", None, (z_B_targets, z_B_targets_ans), None, "subj_and_ans", None),
            ("G10_self_swap_dual", None, (z_B_targets, z_B_targets_ans), "swiglu_gate_only", "subj_and_ans", None),
            ("G10_dual", z_hat_out, None, "swiglu_gate_only", "subj_and_ans", None),
        ]
    )

    arm_results: dict[str, dict[str, Any]] = {}
    arm_order: list[str] = []
    all_pair_indices = list(range(n_pairs))

    for arm_name, z_mat, d_pair, c_mode, c_pos, b_val in arm_specs:
        res = evaluate_v81_arm(
            adapter_B,
            tok_B,
            test_pairs,
            all_pair_indices,
            arm_name=arm_name,
            l_B=l_B,
            hook_layers=post_layers,
            z_swap_all=z_mat,
            dual_swap_pair=d_pair,
            clamp_mode=c_mode,
            target_refs_by_id=target_refs_by_id,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
            use_kv_cache=use_kv_cache,
            clamp_positions=c_pos,
            k=primary_k,
            n_bins=b_val,
            q2pi_seed=q2pi_seed,
            q2pi_cache=q2pi_cache,
            offline_auditor=auditor if arm_name == "G00" else None,
            block_tag=sub_tag,
        )
        arm_results[arm_name] = res
        arm_order.append(arm_name)

    offline_audit = auditor.finalize(n_pairs=n_pairs)

    # Mandatory fp32 write-norm audit on G01_norm_matched
    g01_errs = arm_results["G01_norm_matched"]["write_norm_rel_errs"]
    g01_max_err = float(max(g01_errs)) if g01_errs else float("inf")
    if not (len(g01_errs) > 0 and g01_max_err < 1e-5):
        raise RuntimeError(f"[{sub_tag}] G01_norm_matched write-norm audit failed: max_rel_err={g01_max_err:.3e}")

    # Build paired contrasts
    contrast_specs: list[tuple[str, str, str]] = [
        ("G10_minus_G00", "G10", "G00"),
        ("G01_norm_matched_minus_G00", "G01_norm_matched", "G00"),
        ("G10_minus_G01_norm_matched", "G10", "G01_norm_matched"),
        ("G11_minus_G10", "G11", "G10"),
        ("G10_self_swap_dual_minus_C11_self_swap_dual", "G10_self_swap_dual", "C11_self_swap_dual"),
        ("G10_dual_minus_C11_self_swap_dual", "G10_dual", "C11_self_swap_dual"),
        ("G10_dual_minus_G10_self_swap_dual", "G10_dual", "G10_self_swap_dual"),
        ("G10_dual_minus_G00", "G10_dual", "G00"),
    ]
    for b_val in bins_to_eval:
        aname = bin_arm_name(b_val)
        contrast_specs.append((f"{aname}_minus_G00", aname, "G00"))
        if aname != "G10_sign_only":
            contrast_specs.append((f"{aname}_minus_G10_sign_only", aname, "G10_sign_only"))

    stats = _summarize_v81_arm_suite(
        arm_results, arm_order, test_pairs, contrast_specs, n_boot=n_boot, seed_prefix=f"v81_{sub_tag}"
    )

    # Assemble clean joined Quantile-Bin Phase-Transition Curve
    qb_sum = offline_audit["quantile_bin_audit"]["summary_by_bin"]
    rho_mean = offline_audit["quantile_bin_audit"]["rho_g_mean"]
    alpha_mean = offline_audit["quantile_bin_audit"]["alpha_tau_hat_mean"]
    clean_blk = stats["clean_no_bcd"]
    dlp0_blk = stats["delta_logp_step0"]

    quantile_bin_curve: list[dict[str, Any]] = []
    first_positive_b: str | None = None
    first_positive_gamma1: float | None = None
    for b_val in bins_to_eval:
        bk = bin_key_str(b_val)
        aname = bin_arm_name(b_val)
        qb_row = qb_sum.get(bk, {})
        c_clean = clean_blk["contrasts"].get(f"{aname}_minus_G00", {})
        c_dlp = dlp0_blk["contrasts"].get(f"{aname}_minus_G00", {})
        hb_mc = clean_blk["holm_primary"]["by_contrast"].get(f"{aname}_minus_G00", {})
        hb_dk = clean_blk["holm_durkalski"]["by_contrast"].get(f"{aname}_minus_G00", {})
        diff_clean = c_clean.get("diff")
        if first_positive_b is None and diff_clean is not None and diff_clean > 0.0:
            first_positive_b = bk
            first_positive_gamma1 = qb_row.get("gamma_1_emp")
        quantile_bin_curve.append(
            {
                "B": bk,
                "arm": aname,
                "gamma_1_emp": qb_row.get("gamma_1_emp"),
                "proj_homogeneity_emp": qb_row.get("proj_homogeneity_emp"),
                "gamma_1_theory": qb_row.get("gamma_1_theory"),
                "rho_g_emp": rho_mean,
                "alpha_tau_hat": alpha_mean,
                "R_mse_odd_analytical": qb_row.get("R_mse_odd_analytical"),
                "R_mse_odd_overshoot": qb_row.get("R_mse_odd_overshoot"),
                "R_mse_odd_emp": qb_row.get("R_mse_odd_emp"),
                "R_mse_full_analytical": qb_row.get("R_mse_full_analytical"),
                "R_mse_full_emp": qb_row.get("R_mse_full_emp"),
                "clean_no_bcd": clean_blk["arms"][aname]["mean"],
                "clean_ci_low": clean_blk["arms"][aname]["ci_low"],
                "clean_ci_high": clean_blk["arms"][aname]["ci_high"],
                "delta_clean_vs_G00": diff_clean,
                "mcnemar_p_vs_G00": c_clean.get("mcnemar_p"),
                "durkalski_p_vs_G00": c_clean.get("durkalski_p"),
                "dedup_object_p_vs_G00": c_clean.get("dedup_object_mcnemar_p"),
                "holm_mcnemar_p_vs_G00": hb_mc.get("holm_adj_p"),
                "holm_durkalski_p_vs_G00": hb_dk.get("holm_adj_p"),
                "delta_logp_step0": dlp0_blk["arms"][aname]["mean"],
                "delta_logp_step0_vs_G00": c_dlp.get("diff"),
                "delta_logp_step0_boot_p_vs_G00": c_dlp.get("cluster_boot_p"),
            }
        )

    # MC-1 Super-Ceiling Decomposition Summary
    a_g00 = clean_blk["arms"]["G00"]["mean"]
    a_c11d = clean_blk["arms"]["C11_self_swap_dual"]["mean"]
    a_g10sd = clean_blk["arms"]["G10_self_swap_dual"]["mean"]
    a_g10d = clean_blk["arms"]["G10_dual"]["mean"]
    mc1_decomp = {
        "G00_clean": a_g00,
        "C11_self_swap_dual_clean": a_c11d,
        "G10_self_swap_dual_clean": a_g10sd,
        "G10_dual_clean": a_g10d,
        "host_interference_lift_G10_self_swap_dual_minus_C11_self_swap_dual": clean_blk["contrasts"][
            "G10_self_swap_dual_minus_C11_self_swap_dual"
        ],
        "cross_model_gap_G10_dual_minus_G10_self_swap_dual": clean_blk["contrasts"][
            "G10_dual_minus_G10_self_swap_dual"
        ],
        "G10_dual_closure_of_C11_self_swap_dual": (
            float((a_g10d - a_g00) / (a_c11d - a_g00)) if abs(a_c11d - a_g00) > 1e-9 else None
        ),
        "G10_dual_closure_of_G10_self_swap_dual": (
            float((a_g10d - a_g00) / (a_g10sd - a_g00)) if abs(a_g10sd - a_g00) > 1e-9 else None
        ),
    }

    # Save per-pair NPZ and annotate sample delta_logp_step0
    base_lp0 = arm_results["base"]["logp_step0"]
    base_lpm = arm_results["base"]["logp_obj_mean"]
    samples_all: list[dict[str, Any]] = []
    npz_payload: dict[str, Any] = {
        "host_fact_id": np.asarray([h.fact_id for h, _ in test_pairs], dtype=str),
        "target_fact_id": np.asarray([t.fact_id for _, t in test_pairs], dtype=str),
        "relation": np.asarray([t.relation for _, t in test_pairs], dtype=str),
        "target_obj_id": np.asarray([t.obj_id for _, t in test_pairs], dtype=str),
    }
    for aname in arm_order:
        r = arm_results[aname]
        npz_payload[f"{aname}_acc_clean_no_bcd"] = r["acc_clean_no_bcd"]
        npz_payload[f"{aname}_acc_raw"] = r["acc_raw"]
        npz_payload[f"{aname}_logp_step0"] = r["logp_step0"]
        npz_payload[f"{aname}_delta_logp_step0"] = (r["logp_step0"] - base_lp0).astype(np.float32)
        for i, rec in enumerate(r["samples"]):
            rec["delta_logp_step0"] = float(r["logp_step0"][i] - base_lp0[i])
            rec["delta_logp_obj_mean"] = float(r["logp_obj_mean"][i] - base_lpm[i])
        samples_all.extend(r["samples"])

    npz_path = out_dir / f"block_{sub_tag}_per_pair.npz"
    atomic_save_npz(npz_path, npz_payload)

    routing_summary = (
        _summarize_routing_overlap_arrays(
            post_layers,
            arm_results["G00"]["shared_frac_by_layer"],
            arm_results["G00"]["jaccard_by_layer"],
            arm_results["G00"]["top1_match_by_layer"],
        )
        if recip_is_moe
        else None
    )

    sub_summary = {
        "sub_block": sub_tag,
        "donor": donor_name,
        "recipient": recip_name,
        "l_A": l_A,
        "l_B": l_B,
        "post_layers": post_layers,
        "is_moe": recip_is_moe,
        "d_fiber": d_fiber,
        "dryrun_synthetic": is_syn,
        "n_fit_requested": int(n_fit),
        "n_fit": len(fit_facts),
        "max_pairs_requested": int(max_pairs),
        "n_pairs": n_pairs,
        "synthetic_both_known_fallback": syn_bk_fallback,
        "donor_meta": donor_meta,
        "recipient_meta": {
            "arch": adapter_B.arch,
            "d_model": adapter_B.d_model,
            "n_layers": adapter_B.n_layers,
            "is_moe": recip_is_moe,
            "d_fiber": d_fiber,
            "startup_sanity_passed": bool(recip_sanity["passed"]),
        },
        "tokenizer_drop_report": drop_report,
        "G_EXP9A_PARITY": g_exp9a_parity,
        "G_V81_PARITY": g_v81_parity,
        "write_energy_audit": {
            "G01_norm_matched": {
                "n_checked": len(g01_errs),
                "max_rel_err_fp32": g01_max_err,
                "passed": True,
            }
        },
        "quantile_bin_curve": quantile_bin_curve,
        "phase_transition_crossing": {
            "first_positive_B": first_positive_b,
            "first_positive_gamma_1_emp": first_positive_gamma1,
        },
        "mc1_super_ceiling_decomposition": mc1_decomp,
        "offline_audit": offline_audit,
        "c00_routing_overlap": routing_summary,
        "statistics": stats,
        "per_pair_npz": str(npz_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    del auditor, q2pi_cache, target_refs_by_id, arm_results, uniq_refs
    free_model_vram(recipient)
    del adapter_B, recipient
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sub_summary, samples_all


def _run_blocks_bc_shared_llama_qwen25(
    *,
    run_b: bool,
    run_c: bool,
    args: argparse.Namespace,
    device: torch.device,
    linalg_dev: str,
    is_syn: bool,
    syn_dtype: torch.dtype,
    n_boot: int,
    out_dir: Path,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any] | None]:
    """Run Block B (OOD Non-PopQA) and/or Block C (Full-Rank Plaquette Holonomy) sharing ONE
    Llama-3.1-8B load and ONE Qwen2.5-7B load when both blocks are active!
    """
    t_all = time.perf_counter()
    donor_name = "synthetic_llama_d40" if is_syn else str(args.donor_b)
    recip_name = "synthetic_qwen25_d32" if is_syn else str(args.recip_b)
    l_A_b = 1 if is_syn else int(args.l_a_b)
    l_B_b = 1 if is_syn else int(args.l_b_b)
    l_end_c = 3 if is_syn else int(args.l_end_c)
    l_end_extract = max(l_end_c if run_c else 0, l_A_b if run_b else 0, l_B_b if run_b else 0)

    n_fit_b_req = 48 if is_syn else int(args.n_fit_b)
    n_fit_c_req = 80 if is_syn else int(args.n_fit_c)  # strictly > max(d_A=40, d_B=32) in syn, > max(4096, 3584) in real!
    # Always exclude the fixed union `max(n_fit_b, n_fit_c)` PopQA subjects from Block B OOD
    # regardless of whether Block C runs or is skipped/resumed (strict `--blocks` / `--resume` invariance!).
    n_fit_excl_req = max(n_fit_b_req, n_fit_c_req)
    n_fit_extract_req = max(n_fit_b_req if run_b else 0, n_fit_c_req if run_c else 0)

    print(
        f"\n[v8.1 Blocks {'B+C' if (run_b and run_c) else ('B' if run_b else 'C')}] "
        f"{donor_name} -> {recip_name} | run_b={run_b} (n_fit_b={n_fit_b_req}) | "
        f"run_c={run_c} (n_fit_c={n_fit_c_req}, L0..L{l_end_c})"
    )

    if is_syn:
        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=2048)
    else:
        tok_A = load_hf_tokenizer_v4(donor_name)
        tok_B = load_hf_tokenizer_v4(recip_name)

    popqa_facts, popqa_drop = load_popqa_filtered(tok_A, tok_B, dryrun_synthetic=is_syn)
    pool_fit_all = [f for f in popqa_facts if f.split == "POOL_FIT"]
    fit_facts_excl = select_stratified_fit_facts(pool_fit_all, n_fit=min(n_fit_excl_req, len(pool_fit_all)))
    fit_facts_max = fit_facts_excl[: min(n_fit_extract_req, len(fit_facts_excl))]
    fit_facts_b = fit_facts_excl[: min(n_fit_b_req, len(fit_facts_excl))]
    fit_facts_c = fit_facts_excl[: min(n_fit_c_req, len(fit_facts_excl))]

    ood_facts: list[FactRecord] = []
    ood_report: dict[str, Any] = {}
    if run_b:
        ood_facts, ood_report = load_ood_non_popqa_dataset(
            tok_A,
            tok_B,
            fit_facts=fit_facts_excl,
            dryrun_synthetic=is_syn,
            include_counterfact=bool(args.ood_counterfact),
            include_builtin=bool(args.ood_builtin),
            cf_max_per_relation=int(args.cf_max_per_relation),
        )
        print(
            f"  [v8.1 Block B] OOD Non-PopQA loaded: kept={len(ood_facts)} "
            f"| by_source={ood_report['by_source']} | n_rels={len(ood_report['by_relation'])}"
        )

    # ------------------------------------------------------------------
    # Pass 1: Load Donor A (`Llama-3.1-8B`) ONCE -> extract & free VRAM!
    # ------------------------------------------------------------------
    t_d = time.perf_counter()
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        donor: nn.Module = SyntheticCausalLM(
            vocab_size=2048,
            hidden_size=40,
            intermediate_size=96,
            num_layers=max(5, l_end_extract + 1),
            is_moe=False,
            seed_tag="v81_bc_donor_llama",
        ).to(device=device, dtype=syn_dtype)
    else:
        donor = load_hf_causal_lm_v4(donor_name, device=device, device_map_mode=args.device_map)

    donor_adapter = inspect_model(donor, warn_on_post_norm=True)
    donor_sanity = run_startup_sanity(donor, tok_A, device=device)
    donor_meta = {
        "donor": donor_name,
        "arch": donor_adapter.arch,
        "d_model": donor_adapter.d_model,
        "n_layers": donor_adapter.n_layers,
        "startup_sanity_passed": bool(donor_sanity["passed"]),
    }

    donor_fit_ml = extract_multilayer_states_single_pass(
        donor,
        tok_A,
        fit_facts_max,
        l_end=l_end_extract,
        template="T0",
        batch_size=int(args.batch_size),
        device=device,
    )
    donor_ood_pass_t0: dict[str, bool] = {}
    donor_ood_ext: dict[str, Any] = {}
    if run_b:
        donor_ood_pass_t0, _ = screen_t0_recall_batched(
            donor,
            tok_A,
            ood_facts,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=not is_syn,
            label="donor_B_ood",
        )
        donor_ood_ext = extract_layer_states_and_active_energy(
            donor_adapter,
            tok_A,
            ood_facts,
            l_A_b,
            batch_size=int(args.batch_size),
            device=device,
            accumulate_active_energy=False,
            label="donor_B_ood_L8",
        )

    free_model_vram(donor)
    del donor_adapter, donor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    donor_elapsed = round(time.perf_counter() - t_d, 2)
    print(f"  [v8.1 Blocks B/C] Donor pass complete & freed in {donor_elapsed}s")

    # ------------------------------------------------------------------
    # Pass 2: Load Recipient B (`Qwen2.5-7B`) ONCE -> Run Block C & Block B!
    # ------------------------------------------------------------------
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        recipient: nn.Module = SyntheticCausalLM(
            vocab_size=2048,
            hidden_size=32,
            intermediate_size=96,
            num_layers=8,  # l_B=1 -> 6 post layers [2..7] so 5L J-Lens band [2..6] is a strict subset!
            is_moe=False,
            seed_tag="v81_bc_recip_qwen25",
        ).to(device=device, dtype=syn_dtype)
    else:
        recipient = load_hf_causal_lm_v4(recip_name, device=device, device_map_mode=args.device_map)

    adapter_B = inspect_model(recipient, warn_on_post_norm=True)
    recip_sanity = run_startup_sanity(recipient, tok_B, device=device)
    recip_meta = {
        "recipient": recip_name,
        "arch": adapter_B.arch,
        "d_model": adapter_B.d_model,
        "n_layers": adapter_B.n_layers,
        "startup_sanity_passed": bool(recip_sanity["passed"]),
    }

    recip_fit_ml = extract_multilayer_states_single_pass(
        recipient,
        tok_B,
        fit_facts_max,
        l_end=l_end_extract,
        template="T0",
        batch_size=int(args.batch_size),
        device=device,
    )

    block_c_summary: dict[str, Any] | None = None
    if run_c:
        t_c = time.perf_counter()
        print(f"  [v8.1 Block C] Computing full-rank plaquette holonomy (L0..L{l_end_c}, n_fit={len(fit_facts_c)}) on {linalg_dev}...")
        idx_c_A = _row_indices_for_facts(donor_fit_ml, fit_facts_c)
        idx_c_B = _row_indices_for_facts(recip_fit_ml, fit_facts_c)
        n_l_c = l_end_c + 1

        fit_streams_A_c: list[dict[str, torch.Tensor]] = []
        fit_streams_B_c: list[dict[str, torch.Tensor]] = []
        global_A: list[torch.Tensor] = []
        global_B: list[torch.Tensor] = []
        R_joint_layers: list[torch.Tensor] = []
        per_layer_fit_meta: dict[str, Any] = {}

        for li in range(n_l_c):
            sa = derive_layer_streams(donor_fit_ml, li, idx_c_A)
            sb = derive_layer_streams(recip_fit_ml, li, idx_c_B)
            fit_streams_A_c.append(sa)
            fit_streams_B_c.append(sb)
            global_A.extend([sa["h_mid"], sa["d_mlp"]])
            global_B.extend([sb["h_mid"], sb["d_mlp"]])
            # Keep exact fp64 Procrustes rotation (zero fp32 roundtrip before holonomy!)
            R_j64 = _fit_multi_block_procrustes_R_fp64(
                [sa["h_mid"], sa["d_mlp"]],
                [sb["h_mid"], sb["d_mlp"]],
                device=linalg_dev,
            )
            R_joint_layers.append(R_j64)
            # Compute fp64 spread scales & train cosine for logging
            xm_a_c = sa["h_mid"].to(torch.float64) - sa["h_mid"].to(torch.float64).mean(dim=0, keepdim=True)
            xm_b_c = sb["h_mid"].to(torch.float64) - sb["h_mid"].to(torch.float64).mean(dim=0, keepdim=True)
            dm_a_c = sa["d_mlp"].to(torch.float64) - sa["d_mlp"].to(torch.float64).mean(dim=0, keepdim=True)
            dm_b_c = sb["d_mlp"].to(torch.float64) - sb["d_mlp"].to(torch.float64).mean(dim=0, keepdim=True)
            s_push_mid = float((torch.linalg.norm(xm_b_c) / torch.linalg.norm(xm_a_c @ R_j64.T).clamp_min(1e-8)).item())
            s_push_del = float((torch.linalg.norm(dm_b_c) / torch.linalg.norm(dm_a_c @ R_j64.T).clamp_min(1e-8)).item())
            train_cos_mid = float(F.cosine_similarity(xm_a_c @ R_j64.T, xm_b_c, dim=-1).mean().item())
            per_layer_fit_meta[str(li)] = {
                "s_push_mid": s_push_mid,
                "s_push_delta": s_push_del,
                "train_cos_mid": train_cos_mid,
                "R_dtype": str(R_j64.dtype),
            }

        R_global64 = _fit_multi_block_procrustes_R_fp64(global_A, global_B, device=linalg_dev)
        hol_summary, hol_npz = compute_full_rank_plaquette_holonomy(
            R_joint_layers,
            fit_streams_A_c,
            fit_streams_B_c,
            R_global=R_global64,
            linalg_device=linalg_dev,
        )
        hol_npz_path = out_dir / "block_C_holonomy.npz"
        atomic_save_npz(hol_npz_path, hol_npz)

        block_c_summary = _sanitize_for_strict_json(
            {
                "block": "C",
                "schema_version": SCHEMA_VERSION,
                "dryrun_synthetic": is_syn,
                "donor": donor_name,
                "recipient": recip_name,
                "l_end": l_end_c,
                "n_fit_requested": int(n_fit_c_req),
                "n_fit": len(fit_facts_c),
                "linalg_device": str(linalg_dev),
                "donor_meta": donor_meta,
                "recipient_meta": recip_meta,
                "popqa_drop_report": popqa_drop,
                "per_layer_R_joint_fit": per_layer_fit_meta,
                "full_rank_plaquette_holonomy": hol_summary,
                "holonomy_npz": str(hol_npz_path),
                "elapsed_sec": round(time.perf_counter() - t_c, 2),
            }
        )
        atomic_write_json(out_dir / "block_C.done.json", block_c_summary)
        print(
            f"  [v8.1 Block C] DONE in {block_c_summary['elapsed_sec']}s -> block_C.done.json "
            f"| full_rank_recip_hmid={hol_summary['limitation6_full_rank_check']['full_rank_recipient_h_mid']}"
        )
        del fit_streams_A_c, fit_streams_B_c, global_A, global_B, R_joint_layers, R_global64, hol_npz

    block_b_summary: dict[str, Any] | None = None
    block_b_samples: list[dict[str, Any]] = []
    if run_b:
        t_b = time.perf_counter()
        print(f"  [v8.1 Block B] Evaluating strict OOD Laws I, III, IV, V (n_fit={len(fit_facts_b)}, PopQA-only FIT_ALIGN)...")
        post_layers = [l for l in range(l_B_b + 1, adapter_B.n_layers) if adapter_B.get_layer(l).dense_mlp is not None]
        eval_band = max(1, min(int(args.eval_jlens_band), len(post_layers)))
        band_layers = post_layers[:eval_band]
        d_fiber = int(adapter_B.get_layer(post_layers[0]).d_act)
        primary_k = max(1, min((16 if is_syn else int(args.dense_primary_k)), d_fiber - 1))

        g_exp9a_parity_b = run_g_exp9a_parity_check(
            adapter_B,
            tok_B,
            ood_facts[:3],
            l_B=l_B_b,
            post_layers=post_layers,
            band_layers=band_layers,
            device=device,
            primary_k=primary_k,
            n_prompts=2,
            check_dual_pos=False,
        )
        use_kv_cache = bool(g_exp9a_parity_b["supports_kv_cache"])

        # Fit R_joint + dedicated R_mid, R_delta, R_out + R_shuf STRICTLY on PopQA POOL_FIT (`fit_facts_b`)!
        idx_b_A = _row_indices_for_facts(donor_fit_ml, fit_facts_b)
        idx_b_B = _row_indices_for_facts(recip_fit_ml, fit_facts_b)
        sa_fit = derive_layer_streams(donor_fit_ml, l_A_b, idx_b_A)
        sb_fit = derive_layer_streams(recip_fit_ml, l_B_b, idx_b_B)

        joint_res = fit_joint_procrustes(
            sa_fit["h_mid"], sb_fit["h_mid"], sa_fit["d_mlp"], sb_fit["d_mlp"], device=linalg_dev
        )
        R_joint = joint_res["R"].detach().cpu().float()
        pm_joint_mid = joint_res["map_mid_view"]
        pm_joint_del = joint_res["map_delta_view"]
        pm_joint_out = make_stream_view_for_R(
            R_joint, sa_fit["h_out"], sb_fit["h_out"], kind="R_joint_h_out", linalg_dev=linalg_dev
        )

        pm_ded_mid = fit_procrustes(sa_fit["h_mid"], sb_fit["h_mid"], device=linalg_dev).to("cpu")
        pm_ded_del = fit_procrustes(sa_fit["d_mlp"], sb_fit["d_mlp"], device=linalg_dev).to("cpu")
        pm_ded_out = fit_procrustes(sa_fit["h_out"], sb_fit["h_out"], device=linalg_dev).to("cpu")
        pm_shuf_out = fit_shuffled_procrustes(
            sa_fit["h_out"], sb_fit["h_out"], seed="keygraft_v81_ood_shuf", device=linalg_dev
        ).to("cpu")

        # Extract Recipient L8 OOD states & screen Recipient OOD recall
        recip_ood_pass_t0, _ = screen_t0_recall_batched(
            recipient,
            tok_B,
            ood_facts,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=use_kv_cache,
            label="recip_B_ood",
        )
        recip_ood_ext = extract_layer_states_and_active_energy(
            adapter_B,
            tok_B,
            ood_facts,
            l_B_b,
            batch_size=int(args.batch_size),
            device=device,
            accumulate_active_energy=False,
            label="recip_B_ood_L8",
        )

        # ---- Law I: R_joint Retention on Strict OOD Non-PopQA Relations ----
        def _eval_law1_slice(idxs: Sequence[int]) -> dict[str, Any]:
            idx_t = torch.tensor(list(idxs), dtype=torch.long)
            if idx_t.numel() < 2:
                return {"n": int(idx_t.numel()), "available": False}
            xa_mid = torch.from_numpy(donor_ood_ext["h_mid"])[idx_t]
            xb_mid = torch.from_numpy(recip_ood_ext["h_mid"])[idx_t]
            xa_del = torch.from_numpy(donor_ood_ext["d_mlp"])[idx_t]
            xb_del = torch.from_numpy(recip_ood_ext["d_mlp"])[idx_t]
            xa_out = torch.from_numpy(donor_ood_ext["h_out"])[idx_t]
            xb_out = torch.from_numpy(recip_ood_ext["h_out"])[idx_t]

            k_mid_j = _centered_cos_mean_fp64(xa_mid, xb_mid, pm_joint_mid)
            k_mid_d = _centered_cos_mean_fp64(xa_mid, xb_mid, pm_ded_mid)
            rho_del_j = _centered_cos_mean_fp64(xa_del, xb_del, pm_joint_del)
            rho_del_d = _centered_cos_mean_fp64(xa_del, xb_del, pm_ded_del)
            c_out_j = _centered_cos_mean_fp64(xa_out, xb_out, pm_joint_out)
            c_out_d = _centered_cos_mean_fp64(xa_out, xb_out, pm_ded_out)
            c_out_shuf = _centered_cos_mean_fp64(xa_out, xb_out, pm_shuf_out)
            return {
                "n": int(idx_t.numel()),
                "available": True,
                "kappa_mid_R_joint": k_mid_j,
                "kappa_mid_R_mid": k_mid_d,
                "retention_mid": float(k_mid_j / k_mid_d) if abs(k_mid_d) > 1e-8 else None,
                "rho_dmlp_R_joint": rho_del_j,
                "rho_dmlp_R_delta": rho_del_d,
                "retention_dmlp": float(rho_del_j / rho_del_d) if abs(rho_del_d) > 1e-8 else None,
                "cos_hout_R_joint": c_out_j,
                "cos_hout_R_out": c_out_d,
                "retention_hout": float(c_out_j / c_out_d) if abs(c_out_d) > 1e-8 else None,
                "cos_hout_R_shuffled": c_out_shuf,
            }

        law1_by_source: dict[str, Any] = {}
        for src in sorted({f.source for f in ood_facts}):
            src_idxs = [i for i, f in enumerate(ood_facts) if f.source == src]
            law1_by_source[src] = _eval_law1_slice(src_idxs)
        law1_by_relation: dict[str, Any] = {}
        for rel in sorted({f.relation for f in ood_facts}):
            rel_idxs = [i for i, f in enumerate(ood_facts) if f.relation == rel]
            law1_by_relation[rel] = _eval_law1_slice(rel_idxs)

        ood_idx_map = {f.fact_id: i for i, f in enumerate(ood_facts)}
        ood_both_known = [
            f for f in ood_facts if donor_ood_pass_t0.get(f.fact_id, False) and recip_ood_pass_t0.get(f.fact_id, False)
        ]
        syn_ood_fallback = False
        if is_syn and len(ood_both_known) < 8:
            syn_ood_fallback = True
            ood_both_known = list(ood_facts)

        law1_ood = {
            "all_ood_facts": _eval_law1_slice(list(range(len(ood_facts)))),
            "ood_both_known_facts": _eval_law1_slice([ood_idx_map[f.fact_id] for f in ood_both_known]),
            "by_source": law1_by_source,
            "by_relation": law1_by_relation,
        }

        all_ood_pairs = build_swap_pairs(ood_both_known, seed="keygraft_v81_ood_swap")
        max_pairs_b_eff = min(int(args.max_pairs_b), 12) if is_syn else int(args.max_pairs_b)
        ood_pairs = _select_balanced_ood_pairs(all_ood_pairs, max_pairs=max_pairs_b_eff)
        n_ood_pairs = len(ood_pairs)
        if n_ood_pairs == 0:
            raise RuntimeError("[Block B] Zero OOD_BOTH_KNOWN swap pairs!")

        # Clean target SwiGLU capture for OOD pairs
        uniq_t = {t_f.fact_id: t_f for _, t_f in ood_pairs}
        uniq_tids = sorted(uniq_t.keys())
        uniq_pids, uniq_ppos = [], []
        for tid in uniq_tids:
            tf = uniq_t[tid]
            pr, sp = tf.get_prompt_and_span("T0")
            uniq_ppos.append(locate_subject_last_token(tok_B, pr, tf.subj, char_span=sp))
            uniq_pids.append(list(tok_B(pr, add_special_tokens=True)["input_ids"]))

        uniq_refs_b = capture_swiglu_targets_for_prompts(
            adapter_B, uniq_pids, uniq_ppos, post_layers, batch_size=int(args.batch_size),
            device=device, capture_ans=False,
        )
        target_refs_b = dict(zip(uniq_tids, uniq_refs_b))

        tgt_idxs_b = [ood_idx_map[t.fact_id] for _, t in ood_pairs]
        z_A_ood = torch.from_numpy(donor_ood_ext["h_out"][tgt_idxs_b])
        z_B_ood = torch.from_numpy(recip_ood_ext["h_out"][tgt_idxs_b])
        # Strict OOD R_joint projection!
        z_hat_ood = map_key(z_A_ood, pm_joint_out, mode="push")
        z_hat_ood_shuf = map_key(z_A_ood, pm_shuf_out, mode="push")

        q2pi_cache_b: dict[tuple[Any, ...], FastOrthogonalTransform] = {}
        auditor_b = OfflineExp9aSwiGLUAuditor(
            adapter_B, post_layers, audit_k_grid=[primary_k], q2pi_seed=int(args.q2pi_seed), q2pi_cache=q2pi_cache_b
        )

        # ---- Laws III & IV Causal Arms on OOD ----
        arm_results_b: dict[str, dict[str, Any]] = {}
        arm_order_b: list[str] = []
        pair_idxs_b = list(range(n_ood_pairs))

        for arm_name, z_mat, c_mode in (
            ("base", None, None),
            ("C_shuf", z_hat_ood_shuf, None),
            ("G00", z_hat_ood, "observe_only"),
            ("G10", z_hat_ood, "swiglu_gate_only"),
            ("G01_norm_matched", z_hat_ood, "swiglu_up_only_norm_matched"),
            ("G11", z_hat_ood, "swiglu_both"),
            ("C11_self_swap", z_B_ood, None),
        ):
            res = evaluate_v81_arm(
                adapter_B,
                tok_B,
                ood_pairs,
                pair_idxs_b,
                arm_name=arm_name,
                l_B=l_B_b,
                hook_layers=post_layers,
                z_swap_all=z_mat,
                dual_swap_pair=None,
                clamp_mode=c_mode,
                target_refs_by_id=target_refs_b,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                device=device,
                use_kv_cache=use_kv_cache,
                clamp_positions="subj",
                k=primary_k,
                q2pi_seed=int(args.q2pi_seed),
                q2pi_cache=q2pi_cache_b,
                offline_auditor=auditor_b if arm_name == "G00" else None,
                block_tag="B_OOD",
            )
            arm_results_b[arm_name] = res
            arm_order_b.append(arm_name)

        offline_audit_b = auditor_b.finalize(n_pairs=n_ood_pairs)

        # ---- Law V: 5-Layer Blind Forward vs Supervised J-Lens on OOD ----
        print(f"  [v8.1 Block B] Extracting 5-layer J-Lens grads on OOD band {band_layers} (n={n_ood_pairs})...")
        jlens_grads_b, jlens_diag_b = extract_jlens_band_grads(
            adapter_B,
            tok_B,
            ood_pairs,
            l_B=l_B_b,
            band_layers=band_layers,
            z_swap_all=z_hat_ood,
            target_refs_by_id=target_refs_b,
            primary_k=primary_k,
            device=device,
            q2pi_seed=int(args.q2pi_seed),
            q2pi_cache=q2pi_cache_b,
        )
        for arm_name, c_mode, use_jg in (
            ("S_nat_band_k", "sparse_nat_def", False),
            ("S_q2pi_band_fwd_write_k", "sparse_q2pi_exp_write", False),
            ("S_jlens_band_k", "sparse_jlens_nat", True),
            ("S_q2pi_band_jlens_write_k", "sparse_jlens_q2pi_write", True),
        ):
            res = evaluate_v81_arm(
                adapter_B,
                tok_B,
                ood_pairs,
                pair_idxs_b,
                arm_name=arm_name,
                l_B=l_B_b,
                hook_layers=band_layers,
                z_swap_all=z_hat_ood,
                dual_swap_pair=None,
                clamp_mode=c_mode,
                target_refs_by_id=target_refs_b,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                device=device,
                use_kv_cache=use_kv_cache,
                clamp_positions="subj",
                k=primary_k,
                q2pi_seed=int(args.q2pi_seed),
                q2pi_cache=q2pi_cache_b,
                jlens_grads_by_layer=jlens_grads_b if use_jg else None,
                block_tag="B_OOD",
            )
            arm_results_b[arm_name] = res
            arm_order_b.append(arm_name)

        # Mandatory fp32 write-norm audit on ALL write-matched arms in Block B
        write_audit_b: dict[str, Any] = {}
        for wm_arm in ("G01_norm_matched", "S_q2pi_band_fwd_write_k", "S_q2pi_band_jlens_write_k"):
            errs = arm_results_b[wm_arm]["write_norm_rel_errs"]
            mx = float(max(errs)) if errs else float("inf")
            ok_w = bool(len(errs) > 0 and mx < 1e-5)
            write_audit_b[wm_arm] = {"n_checked": len(errs), "max_rel_err_fp32": mx, "passed": ok_w}
            if not ok_w:
                raise RuntimeError(f"[Block B] Write-norm audit failed on {wm_arm}: max_rel_err={mx:.3e}")

        ood_contrasts: list[tuple[str, str, str]] = [
            ("G00_minus_C_shuf", "G00", "C_shuf"),
            ("G10_minus_G00", "G10", "G00"),
            ("G10_minus_G01_norm_matched", "G10", "G01_norm_matched"),
            ("G01_norm_matched_minus_G00", "G01_norm_matched", "G00"),
            ("G11_minus_G10", "G11", "G10"),
            ("S_nat_band_k_minus_S_q2pi_band_fwd_write_k", "S_nat_band_k", "S_q2pi_band_fwd_write_k"),
            ("S_jlens_band_k_minus_S_q2pi_band_jlens_write_k", "S_jlens_band_k", "S_q2pi_band_jlens_write_k"),
            ("S_jlens_band_k_minus_S_nat_band_k", "S_jlens_band_k", "S_nat_band_k"),
        ]

        stats_b_all = _summarize_v81_arm_suite(
            arm_results_b, arm_order_b, ood_pairs, ood_contrasts, n_boot=n_boot, seed_prefix="v81_B_all"
        )
        stats_b_by_source: dict[str, Any] = {}
        for src in sorted({t.source for _, t in ood_pairs}):
            s_idxs = [i for i, (_, t) in enumerate(ood_pairs) if t.source == src]
            stats_b_by_source[src] = _summarize_v81_arm_suite(
                arm_results_b, arm_order_b, ood_pairs, ood_contrasts,
                n_boot=n_boot, seed_prefix=f"v81_B_{src}", indices=s_idxs,
            )

        # Save per-pair NPZ & samples
        base_lp0_b = arm_results_b["base"]["logp_step0"]
        base_lpm_b = arm_results_b["base"]["logp_obj_mean"]
        npz_b: dict[str, Any] = {
            "host_fact_id": np.asarray([h.fact_id for h, _ in ood_pairs], dtype=str),
            "target_fact_id": np.asarray([t.fact_id for _, t in ood_pairs], dtype=str),
            "source": np.asarray([t.source for _, t in ood_pairs], dtype=str),
            "relation": np.asarray([t.relation for _, t in ood_pairs], dtype=str),
            "target_obj_id": np.asarray([t.obj_id for _, t in ood_pairs], dtype=str),
        }
        for aname in arm_order_b:
            r = arm_results_b[aname]
            npz_b[f"{aname}_acc_clean_no_bcd"] = r["acc_clean_no_bcd"]
            npz_b[f"{aname}_acc_raw"] = r["acc_raw"]
            npz_b[f"{aname}_logp_step0"] = r["logp_step0"]
            npz_b[f"{aname}_delta_logp_step0"] = (r["logp_step0"] - base_lp0_b).astype(np.float32)
            for i, rec in enumerate(r["samples"]):
                rec["delta_logp_step0"] = float(r["logp_step0"][i] - base_lp0_b[i])
                rec["delta_logp_obj_mean"] = float(r["logp_obj_mean"][i] - base_lpm_b[i])
            block_b_samples.extend(r["samples"])

        npz_b_path = out_dir / "block_B_per_pair.npz"
        samples_b_path = out_dir / "block_B_samples.jsonl"
        atomic_save_npz(npz_b_path, npz_b)
        atomic_write_jsonl(samples_b_path, [_sanitize_for_strict_json(s) for s in block_b_samples])

        cb = stats_b_all["clean_no_bcd"]["contrasts"]
        law_checks_ood = {
            "law_I_R_joint_retention_mid": law1_ood["all_ood_facts"].get("retention_mid"),
            "law_I_R_joint_retention_dmlp": law1_ood["all_ood_facts"].get("retention_dmlp"),
            "law_I_R_joint_retention_hout": law1_ood["all_ood_facts"].get("retention_hout"),
            "law_III_bulk_gate_over_up_ratio_mse": offline_audit_b.get("summary_across_layers", {}).get("gate_over_up_ratio_mse_mean"),
            "law_III_G10_minus_G01_norm_matched_clean": cb.get("G10_minus_G01_norm_matched", {}).get("diff"),
            "law_III_G10_minus_G01_norm_matched_mcnemar_p": cb.get("G10_minus_G01_norm_matched", {}).get("mcnemar_p"),
            "law_III_G10_minus_G01_norm_matched_durkalski_p": cb.get("G10_minus_G01_norm_matched", {}).get("durkalski_p"),
            "law_IV_G01_norm_matched_minus_G00_clean": cb.get("G01_norm_matched_minus_G00", {}).get("diff"),
            "law_IV_G01_norm_matched_minus_G00_mcnemar_p": cb.get("G01_norm_matched_minus_G00", {}).get("mcnemar_p"),
            "law_IV_G11_minus_G10_clean": cb.get("G11_minus_G10", {}).get("diff"),
            "law_V_blind_S_nat_minus_S_q2pi_clean": cb.get("S_nat_band_k_minus_S_q2pi_band_fwd_write_k", {}).get("diff"),
            "law_V_blind_S_nat_minus_S_q2pi_mcnemar_p": cb.get("S_nat_band_k_minus_S_q2pi_band_fwd_write_k", {}).get("mcnemar_p"),
            "law_V_blind_S_nat_minus_S_q2pi_durkalski_p": cb.get("S_nat_band_k_minus_S_q2pi_band_fwd_write_k", {}).get("durkalski_p"),
            "law_V_jlens_S_jlens_minus_S_q2pi_clean": cb.get("S_jlens_band_k_minus_S_q2pi_band_jlens_write_k", {}).get("diff"),
            "law_V_jlens_S_jlens_minus_S_q2pi_mcnemar_p": cb.get("S_jlens_band_k_minus_S_q2pi_band_jlens_write_k", {}).get("mcnemar_p"),
            "law_V_jlens_S_jlens_minus_S_q2pi_durkalski_p": cb.get("S_jlens_band_k_minus_S_q2pi_band_jlens_write_k", {}).get("durkalski_p"),
        }

        block_b_summary = _sanitize_for_strict_json(
            {
                "block": "B",
                "schema_version": SCHEMA_VERSION,
                "dryrun_synthetic": is_syn,
                "donor": donor_name,
                "recipient": recip_name,
                "l_A": l_A_b,
                "l_B": l_B_b,
                "post_layers": post_layers,
                "band_layers": band_layers,
                "primary_k": primary_k,
                "n_fit_requested": int(n_fit_b_req),
                "n_fit_popqa_only": len(fit_facts_b),
                "n_fit_excluded_subjects_popqa": len(fit_facts_excl),
                "max_pairs_requested": int(args.max_pairs_b),
                "n_ood_filtered": len(ood_facts),
                "n_ood_both_known": len(ood_both_known),
                "n_ood_pairs": n_ood_pairs,
                "ood_pairs_by_source": dict(sorted(Counter(t.source for _, t in ood_pairs).items())),
                "ood_pairs_by_relation": dict(sorted(Counter(t.relation for _, t in ood_pairs).items())),
                "synthetic_ood_fallback": syn_ood_fallback,
                "donor_meta": donor_meta,
                "recipient_meta": recip_meta,
                "ood_dataset_report": ood_report,
                "G_EXP9A_PARITY": g_exp9a_parity_b,
                "write_energy_audit": write_audit_b,
                "law_I_ood_R_joint_retention": law1_ood,
                "offline_gaussian_null_audit": offline_audit_b,
                "jlens_band_extraction": jlens_diag_b,
                "statistics_all": stats_b_all,
                "statistics_by_source": stats_b_by_source,
                "law_checks_ood": law_checks_ood,
                "per_pair_npz": str(npz_b_path),
                "samples_jsonl": str(samples_b_path),
                "elapsed_sec": round(time.perf_counter() - t_b, 2),
            }
        )
        atomic_write_json(out_dir / "block_B.done.json", block_b_summary)
        print(f"  [v8.1 Block B] DONE in {block_b_summary['elapsed_sec']}s -> block_B.done.json")
        del auditor_b, q2pi_cache_b, target_refs_b, jlens_grads_b, arm_results_b, uniq_refs_b

    free_model_vram(recipient)
    del adapter_B, recipient
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[v8.1 Blocks B/C] Total elapsed: {time.perf_counter() - t_all:.1f}s")
    return block_b_summary, block_b_samples, block_c_summary


# ---------------------------------------------------------------------------
# 6. CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_blocks_arg(blocks_str: str) -> tuple[str, ...]:
    valid = {"A", "B", "C"}
    seen: list[str] = []
    for tok in str(blocks_str).split(","):
        t = tok.strip().upper()
        if not t:
            continue
        if t not in valid:
            raise ValueError(f"Unknown block {t!r}; expected subset of A,B,C")
        if t not in seen:
            seen.append(t)
    if not seen:
        raise ValueError("--blocks must specify at least one of A,B,C")
    return tuple(seen)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KEYGRAFT v8.1 Surgical Oral-Polish Runner (Blocks A, B, C)"
    )
    parser.add_argument("--blocks", type=str, default="A,B,C", help="Comma-separated subset of A,B,C (default: A,B,C)")
    parser.add_argument("--out-dir", type=str, default="results/keygraft/v81_polish")
    parser.add_argument("--device", type=str, default="auto", help="Model execution device ('auto'|'cpu'|'cuda')")
    parser.add_argument(
        "--dtype",
        "--dryrun-dtype",
        dest="dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Dtype for synthetic dryrun verification (real CUDA models use bf16 via load_hf_causal_lm_v4)",
    )
    parser.add_argument("--linalg-device", type=str, default="auto", help="fp64 SVD/eigh device ('auto'|'cpu'|'cuda')")
    parser.add_argument("--device-map", type=str, choices=("single", "auto"), default="single")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Fast CPU/GPU synthetic verification across all blocks")
    parser.add_argument("--resume", action="store_true", help="Skip blocks with existing block_{X}.done.json")

    # Block A options
    parser.add_argument("--donor-a1", type=str, default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--recip-a1", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--l-a1", type=int, default=8)
    parser.add_argument("--l-b1", type=int, default=8)
    parser.add_argument("--n-fit-a", type=int, default=5000)
    parser.add_argument("--max-pairs-a", type=int, default=250)
    parser.add_argument(
        "--run-narrow-moe",
        action="store_true",
        help="Also run Sub-block A2 (`Mistral-7B-v0.1 L8 -> Qwen3-30B-A3B-Base L12`, D_exp=768, n=250)",
    )
    parser.add_argument("--donor-a2", type=str, default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--recip-a2", type=str, default="Qwen/Qwen3-30B-A3B-Base")
    parser.add_argument("--l-a2", type=int, default=8)
    parser.add_argument("--l-b2", type=int, default=12)
    parser.add_argument("--max-pairs-a2", type=int, default=250)
    parser.add_argument("--donor-cache-mistral", type=str, default=None)

    # Block B options
    parser.add_argument("--donor-b", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--recip-b", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--l-a-b", type=int, default=8)
    parser.add_argument("--l-b-b", type=int, default=8)
    parser.add_argument("--n-fit-b", type=int, default=3000)
    parser.add_argument("--max-pairs-b", type=int, default=200)
    parser.add_argument("--eval-jlens-band", type=int, default=5)
    parser.add_argument("--dense-primary-k", type=int, default=64)
    parser.add_argument("--ood-counterfact", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ood-builtin", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cf-max-per-relation", type=int, default=80)

    # Block C options
    parser.add_argument("--l-end-c", type=int, default=8)
    parser.add_argument("--n-fit-c", type=int, default=5000)

    # Shared eval params
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--q2pi-seed", type=int, default=0)
    return parser.parse_args(argv)


def _resume_matches(loaded: Mapping[str, Any], expected: Mapping[str, Any], *, label: str) -> bool:
    """Strictly verify cached checkpoint fingerprint before allowing `--resume` reuse."""
    for key, exp_val in expected.items():
        if key not in loaded or loaded.get(key) != exp_val:
            print(
                f"[v8.1 Resume] Mismatch on {label} ({key}: cached={loaded.get(key)!r} != "
                f"requested={exp_val!r}) -> recomputing"
            )
            return False
    return True


def run_v81_polish(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_start = time.perf_counter()

    blocks = parse_blocks_arg(args.blocks)
    is_syn = bool(args.dryrun_synthetic)
    device = resolve_device(args.device)
    if is_syn and args.device == "auto":
        device = torch.device("cpu")
    linalg_dev = resolve_linalg_device(args.linalg_device)
    syn_dtype = torch.bfloat16 if str(args.dtype) == "bfloat16" else torch.float32
    n_boot = min(int(args.n_boot), 50) if is_syn else int(args.n_boot)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[KEYGRAFT v8.1 Polish] blocks={blocks} | dryrun_synthetic={is_syn} | device={device} | "
        f"dtype={args.dtype} | linalg_dev={linalg_dev} | narrow_moe={args.run_narrow_moe} | out_dir={out_dir}"
    )

    combined_blocks: dict[str, Any] = {}
    all_samples: list[dict[str, Any]] = []

    # ---- Block A (independent atomic checkpointing for A1 Dense & A2 Narrow MoE) ----
    if "A" in blocks:
        t_a = time.perf_counter()
        donor_a1_eff = "synthetic_mistral_d40" if is_syn else str(args.donor_a1)
        recip_a1_eff = "synthetic_qwen25_d32" if is_syn else str(args.recip_a1)
        l_a1_eff = 1 if is_syn else int(args.l_a1)
        l_b1_eff = 1 if is_syn else int(args.l_b1)
        n_fit_a_eff = 64 if is_syn else int(args.n_fit_a)

        done_a1 = out_dir / "block_A1.done.json"
        samples_a1_path = out_dir / "block_A1_samples.jsonl"
        expected_a1 = {
            "dryrun_synthetic": is_syn,
            "donor": donor_a1_eff,
            "recipient": recip_a1_eff,
            "l_A": l_a1_eff,
            "l_B": l_b1_eff,
            "n_fit_requested": n_fit_a_eff,
            "max_pairs_requested": int(args.max_pairs_a),
        }

        a1_sum: dict[str, Any] | None = None
        a1_samples: list[dict[str, Any]] = []
        if args.resume and done_a1.is_file():
            loaded_a1 = load_json(done_a1)
            if _resume_matches(loaded_a1, expected_a1, label="block_A1"):
                print(f"[v8.1 Block A1] RESUME HIT -> {done_a1}")
                a1_sum = loaded_a1
                if samples_a1_path.is_file():
                    a1_samples = read_jsonl_strict(samples_a1_path)

        if a1_sum is None:
            a1_cache = (
                Path(args.donor_cache_mistral)
                if args.donor_cache_mistral
                else (out_dir / "cache_donor_A1_mistral.pt")
            )
            a1_sum_raw, a1_samples = _run_block_a_subpair(
                sub_tag="A1_dense",
                donor_name=donor_a1_eff,
                recip_name=recip_a1_eff,
                l_A=l_a1_eff,
                l_B=l_b1_eff,
                bins_to_eval=DEFAULT_QUANTILE_BINS,
                n_fit=n_fit_a_eff,
                max_pairs=int(args.max_pairs_a),
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                n_boot=n_boot,
                q2pi_seed=int(args.q2pi_seed),
                device=device,
                linalg_dev=linalg_dev,
                device_map=str(args.device_map),
                is_syn=is_syn,
                syn_moe=False,
                syn_dtype=syn_dtype,
                out_dir=out_dir,
                donor_cache_path=a1_cache,
            )
            atomic_write_jsonl(samples_a1_path, [_sanitize_for_strict_json(s) for s in a1_samples])
            a1_sum = _sanitize_for_strict_json(
                {**a1_sum_raw, "schema_version": SCHEMA_VERSION, "samples_jsonl": str(samples_a1_path)}
            )
            atomic_write_json(done_a1, a1_sum)
            print(f"[v8.1 Block A1] DONE in {a1_sum['elapsed_sec']}s -> block_A1.done.json")

        block_a_samples = list(a1_samples)
        a2_sum: dict[str, Any] | None = None

        if args.run_narrow_moe:
            # Explicit VRAM & GC barrier between A1 (7B Dense) and A2 (30B-A3B MoE)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            donor_a2_eff = "synthetic_mistral_d40" if is_syn else str(args.donor_a2)
            recip_a2_eff = "synthetic_qwen3_moe_d32" if is_syn else str(args.recip_a2)
            l_a2_eff = 1 if is_syn else int(args.l_a2)
            l_b2_eff = 1 if is_syn else int(args.l_b2)

            done_a2 = out_dir / "block_A2.done.json"
            samples_a2_path = out_dir / "block_A2_samples.jsonl"
            expected_a2 = {
                "dryrun_synthetic": is_syn,
                "donor": donor_a2_eff,
                "recipient": recip_a2_eff,
                "l_A": l_a2_eff,
                "l_B": l_b2_eff,
                "n_fit_requested": n_fit_a_eff,
                "max_pairs_requested": int(args.max_pairs_a2),
            }

            a2_samples: list[dict[str, Any]] = []
            if args.resume and done_a2.is_file():
                loaded_a2 = load_json(done_a2)
                if _resume_matches(loaded_a2, expected_a2, label="block_A2"):
                    print(f"[v8.1 Block A2] RESUME HIT -> {done_a2}")
                    a2_sum = loaded_a2
                    if samples_a2_path.is_file():
                        a2_samples = read_jsonl_strict(samples_a2_path)

            if a2_sum is None:
                # Dedicated A2 donor cache path (prevents Qwen3 vs Qwen2.5 tokenizer manifest clobbering A1 cache!)
                a2_cache = out_dir / "cache_donor_A2_mistral.pt"
                a2_sum_raw, a2_samples = _run_block_a_subpair(
                    sub_tag="A2_narrow_moe",
                    donor_name=donor_a2_eff,
                    recip_name=recip_a2_eff,
                    l_A=l_a2_eff,
                    l_B=l_b2_eff,
                    bins_to_eval=NARROW_MOE_QUANTILE_BINS,
                    n_fit=n_fit_a_eff,
                    max_pairs=int(args.max_pairs_a2),
                    max_new_tokens=int(args.max_new_tokens),
                    batch_size=int(args.batch_size),
                    n_boot=n_boot,
                    q2pi_seed=int(args.q2pi_seed),
                    device=device,
                    linalg_dev=linalg_dev,
                    device_map=str(args.device_map),
                    is_syn=is_syn,
                    syn_moe=True,
                    syn_dtype=syn_dtype,
                    out_dir=out_dir,
                    donor_cache_path=a2_cache,
                )
                atomic_write_jsonl(samples_a2_path, [_sanitize_for_strict_json(s) for s in a2_samples])
                a2_sum = _sanitize_for_strict_json(
                    {**a2_sum_raw, "schema_version": SCHEMA_VERSION, "samples_jsonl": str(samples_a2_path)}
                )
                atomic_write_json(done_a2, a2_sum)
                print(f"[v8.1 Block A2] DONE in {a2_sum['elapsed_sec']}s -> block_A2.done.json")

            block_a_samples.extend(a2_samples)

        samples_a_path = out_dir / "block_A_samples.jsonl"
        atomic_write_jsonl(samples_a_path, [_sanitize_for_strict_json(s) for s in block_a_samples])
        block_a_payload = _sanitize_for_strict_json(
            {
                "block": "A",
                "schema_version": SCHEMA_VERSION,
                "dryrun_synthetic": is_syn,
                "run_narrow_moe": bool(args.run_narrow_moe),
                "A1_dense_quantile_sweep": a1_sum,
                "A2_narrow_moe": a2_sum,
                "samples_jsonl": str(samples_a_path),
                "elapsed_sec": round(time.perf_counter() - t_a, 2),
            }
        )
        atomic_write_json(out_dir / "block_A.done.json", block_a_payload)
        combined_blocks["A"] = block_a_payload
        all_samples.extend(block_a_samples)
        print(f"[v8.1 Block A] DONE in {block_a_payload['elapsed_sec']}s -> block_A.done.json")

    # ---- Blocks B & C (strict resume fingerprint + single-load sharing when both run) ----
    need_b = "B" in blocks
    need_c = "C" in blocks

    donor_bc_eff = "synthetic_llama_d40" if is_syn else str(args.donor_b)
    recip_bc_eff = "synthetic_qwen25_d32" if is_syn else str(args.recip_b)
    expected_b = {
        "dryrun_synthetic": is_syn,
        "donor": donor_bc_eff,
        "recipient": recip_bc_eff,
        "l_A": 1 if is_syn else int(args.l_a_b),
        "l_B": 1 if is_syn else int(args.l_b_b),
        "n_fit_requested": 48 if is_syn else int(args.n_fit_b),
        "max_pairs_requested": int(args.max_pairs_b),
    }
    expected_c = {
        "dryrun_synthetic": is_syn,
        "donor": donor_bc_eff,
        "recipient": recip_bc_eff,
        "l_end": 3 if is_syn else int(args.l_end_c),
        "n_fit_requested": 80 if is_syn else int(args.n_fit_c),
    }

    if need_b and args.resume and (out_dir / "block_B.done.json").is_file():
        loaded_b = load_json(out_dir / "block_B.done.json")
        if _resume_matches(loaded_b, expected_b, label="block_B"):
            print(f"[v8.1 Block B] RESUME HIT -> {out_dir / 'block_B.done.json'}")
            combined_blocks["B"] = loaded_b
            if (out_dir / "block_B_samples.jsonl").is_file():
                all_samples.extend(read_jsonl_strict(out_dir / "block_B_samples.jsonl"))
            need_b = False

    if need_c and args.resume and (out_dir / "block_C.done.json").is_file():
        loaded_c = load_json(out_dir / "block_C.done.json")
        if _resume_matches(loaded_c, expected_c, label="block_C"):
            print(f"[v8.1 Block C] RESUME HIT -> {out_dir / 'block_C.done.json'}")
            combined_blocks["C"] = loaded_c
            need_c = False

    if need_b or need_c:
        b_sum, b_samples, c_sum = _run_blocks_bc_shared_llama_qwen25(
            run_b=need_b,
            run_c=need_c,
            args=args,
            device=device,
            linalg_dev=linalg_dev,
            is_syn=is_syn,
            syn_dtype=syn_dtype,
            n_boot=n_boot,
            out_dir=out_dir,
        )
        if b_sum is not None:
            combined_blocks["B"] = b_sum
            all_samples.extend(b_samples)
        if c_sum is not None:
            combined_blocks["C"] = c_sum

    # ---- Write Combined Summary & Combined Samples JSONL Atomically ----
    samples_combined_path = out_dir / "v81_polish_samples.jsonl"
    summary_path = out_dir / "v81_polish_summary.json"
    atomic_write_jsonl(samples_combined_path, [_sanitize_for_strict_json(s) for s in all_samples])

    summary = _sanitize_for_strict_json(
        {
            "runner_type": RUNNER_TYPE,
            "schema_version": SCHEMA_VERSION,
            "blocks_requested": list(blocks),
            "blocks_completed": sorted(combined_blocks.keys()),
            "dryrun_synthetic": is_syn,
            "device": str(device),
            "dtype": str(args.dtype),
            "linalg_device": str(linalg_dev),
            "run_narrow_moe": bool(args.run_narrow_moe),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "blocks": combined_blocks,
            "artifacts": {
                "summary_json": str(summary_path),
                "samples_jsonl": str(samples_combined_path),
                "block_A_done": str(out_dir / "block_A.done.json") if "A" in combined_blocks else None,
                "block_A1_done": str(out_dir / "block_A1.done.json") if "A" in combined_blocks else None,
                "block_A2_done": (
                    str(out_dir / "block_A2.done.json")
                    if ("A" in combined_blocks and combined_blocks["A"].get("A2_narrow_moe") is not None)
                    else None
                ),
                "block_B_done": str(out_dir / "block_B.done.json") if "B" in combined_blocks else None,
                "block_C_done": str(out_dir / "block_C.done.json") if "C" in combined_blocks else None,
            },
        }
    )
    atomic_write_json(summary_path, summary)
    print(f"\n[KEYGRAFT v8.1 Polish] COMPLETE in {summary['elapsed_sec']:.1f}s -> {summary_path}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_v81_polish(args)


if __name__ == "__main__":
    main()
