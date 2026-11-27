"""KEYGRAFT Wave v8 — EXP-9A: Complete MC-1/2/3/9/10 SwiGLU Micro-Router & Dual-Position Causal Isolation Suite.

Unified Dense + MoE counterfactual SwiGLU runner implementing all three unconfounded
Wave v8 EXP-9A experimental blocks across 3 donor families x 4 recipient architectures:
  - Block A (MC-10a/b Sign x Amplitude x Support & Law IV G01_norm_matched at p_subj):
      * `base`, `C_shuf`, `G00`, (`C10_router` on MoEs), `G10`, `G01`, `G01_norm_matched`,
        `G11`, `C11_self_swap`
      * `G10_sign_only` (full-D `sgn(g_self) * |g_live|`, exact EXP-7 parity)
      * `G10_full_flat_rms` (full-D `sgn(g_self) * rms(|g_live|)`, zero per-neuron amplitude bits)
      * `G10_topk_sign_only` (`sgn(g_self) * |g_live|` on `S_k = topk(|g_self|, k)`, complement at `g_live`)
      * `G10_topk_mag_only` (`sgn(g_live) * |g_self|` on `S_k`, complement at `g_live`)
      * `G10_topk_abs_full` (`g_self` on `S_k`, complement at `g_live` — exact 2x2 factorial on `S_k`)
      * `G10_topk_bin` (bit-identical to EXP-7, complement at `phi_live`)
  - Block B (MC-10c Random Native Write-Matched + 5-Layer Selection-Symmetric J-Lens vs Forward-Deficit):
      * Full post-layers at primary k (`k=8` MoE / `k=64` Dense):
        `S_nat_k`, `S_q2pi_exp_write_k`, `S_rand_write_matched_k`
      * 5-layer rescue band `band_layers = post_layers[:eval_jlens_band]`:
        Single-backward simultaneous multi-layer J-Lens extraction (`eps_y` probes with all
        model parameters frozen) followed by 4 selection-symmetric causal arms:
        `S_nat_band_k`, `S_q2pi_band_fwd_write_k`, `S_jlens_band_k`, `S_q2pi_band_jlens_write_k`.
  - Block C (MC-1/2/3/9 Complete Position-Matched Dual-Pos & t_ans-Only Factorial):
      * `G00_dual` (= `G00`), `C11_self_swap_dual` (distinct `h_out_self[p_subj_target]` and
        `h_out_self[t_ans_target]` patched at Layer `l_B` with explicit `ans_pos_tf = p_len_m - 1`),
      * `G10_dual`, `G01_dual`, `G11_dual`,
      * `G10_ans_only`, `G01_ans_only`, `G11_ans_only`, `G10_ans_only_no_key`,
      * MoE `C10_router_ans_only`, `C10_router_dual`.

Statistical Inference:
  - 4-level alias-sanitized grading (`Clean -[B+C+D]`, `Raw`, `Clean -[C+D]`, `Obj-Only`)
    + `ΔLogP_step0` + `ΔLogP_obj_mean` + `Type-I` / `Type-II` stratification.
  - Exact two-sided McNemar, Holm-Bonferroni FWER, unique-target dedup McNemar (Dedup-T),
    unique-object dedup McNemar (Dedup-O), Durkalski et al. (2003) object-clustered McNemar,
    and 2,000-draw answer-cluster-stratified bootstrap 95% CIs.
  - Hardened fail-fast `G_EXP9A_PARITY` gate before any causal sweep.

Usage:
  python3 -m studies.keygraft.run_v8_exp9a_swiglu --dryrun-synthetic --device cpu --out-dir /tmp/exp9a_dense
  python3 -m studies.keygraft.run_v8_exp9a_swiglu --dryrun-synthetic --synthetic-moe --dryrun-dtype bfloat16 --device cpu --out-dir /tmp/exp9a_moe
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.align import fit_procrustes, fit_shuffled_procrustes, map_key
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_save_torch,
    atomic_write_json,
    atomic_write_jsonl,
    load_torch,
)
from studies.keygraft.lib.data import (
    FactRecord,
    build_swap_pairs,
    compute_dataset_manifest_sha256,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
    summarize_dataset,
)
from studies.keygraft.lib.hooks import (
    FastOrthogonalTransform,
    ResidualCaptureHook,
    ResidualKeySwapHook,
    _ensure_adapter,
    _normalize_positions,
)
from studies.keygraft.lib.models import (
    LayerSpec,
    ModelAdapter,
    apply_activation_fp32,
    inspect_model,
    run_startup_sanity,
)
from studies.keygraft.lib.stats import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)
from studies.keygraft.lib.v4_utils import (
    configure_blas_threads,
    fact_alias_profile,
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
    DONOR_STAGE_CACHE_SCHEMA_VERSION as EXP5_DONOR_CACHE_SCHEMA_VERSION,
    _batched_greedy_decode,
    _call_model_forward,
    _compute_experts_down_batch_fp32,
    _compute_shared_expert_batch_fp32,
    _extract_router_tuple_parts,
    _model_accepts_use_cache,
    _reshape_token_tensor_to_3d,
    _resolve_live_routing_at_pos,
    _resolve_target_gold_ids,
    _should_norm_topk_prob,
    _summarize_routing_overlap_arrays,
    extract_layer_states_and_active_energy,
    load_hf_causal_lm_v4,
    load_hf_tokenizer_v4,
    load_popqa_filtered,
    screen_t0_recall_batched,
    select_stratified_fit_facts,
    subsample_pairs_deterministic,
)
from studies.keygraft.run_v4_exp7_swiglu import (
    DONOR_STAGE_CACHE_SCHEMA_VERSION as EXP7_DONOR_CACHE_SCHEMA_VERSION,
    OfflineSwiGLUAuditor,
    TargetSwiGLURef,
    _apply_act_np_fp64,
    _apply_post_ffn_gain_if_any,
    _classify_swiglu_regime,
    _compute_dense_down_batch_fp32,
    _compute_dense_gate_up_batch_fp32,
    _compute_experts_down_no_bias_fp32,
    _compute_experts_gate_up_batch_fp32,
    _get_cached_q2pi,
    _make_perturbed_ref,
    capture_swiglu_targets_for_prompts,
    compute_swiglu_gaussian_null,
    lemma3a_chi_tail_energy,
    lemma3b_craig_bessel_expected_pos,
)

RUNNER_TYPE = "exp9a_swiglu"
SCHEMA_VERSION = "keygraft_v8_exp9a_v1"
DONOR_STAGE_CACHE_SCHEMA_VERSION = "keygraft_v8_exp9a_donor_cache_v1"
COMPATIBLE_DONOR_CACHE_SCHEMAS: tuple[str, ...] = (
    DONOR_STAGE_CACHE_SCHEMA_VERSION,
    EXP7_DONOR_CACHE_SCHEMA_VERSION,
    EXP5_DONOR_CACHE_SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# 1. Exact MC-10 Pointwise Odd-Even SiLU Decomposition & Analytical Theory
# ---------------------------------------------------------------------------


def silu_odd_even_decomp_fp32(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pointwise odd-even SiLU decomposition: SiLU(s*a) = 0.5*s*a + 0.5*a*tanh(a/2)."""
    g32 = g.float()
    odd = 0.5 * g32
    a = g32.abs()
    even = 0.5 * a * torch.tanh(0.5 * a)
    return odd, even


def _even_silu_np_fp64(a: np.ndarray) -> np.ndarray:
    """Exact even SiLU part E(a) = 0.5 * a * tanh(a / 2) >= 0 for a >= 0 in fp64."""
    aa = np.abs(a.astype(np.float64))
    return 0.5 * aa * np.tanh(0.5 * aa)


def compute_mc10_silu_sign_theory(
    rho_g: float,
    sigma_g: float = 1.0,
    alpha_tau: float = 1.0,
    *,
    n_nodes: int = 80,
) -> dict[str, float]:
    """Exact Theorem 1.2 scale-mixture closed-form shares for `G10_sign_only` & `G10_full_flat_rms`.

    Evaluates exact even moments via 1D/2D Gauss-Hermite quadrature and exact Nabeya odd
    identities in fp64:
      - omega_odd = (0.25 * sigma_g^2 * (1 - rho_g)) / (0.25 * sigma_g^2 * (1 - rho_g) + (M_even - A_even))
      - R_MSE(sign_only)      = omega_odd * (mu_abs(rho_g) - rho_g) / (1 - rho_g)
      - R_proj(sign_only)     = (omega_odd / 2) * [1 + (2/pi) * (sqrt(1 - rho_g^2) - arcsin(rho_g))]
      - R_MSE(full_flat_rms)  = omega_odd * (alpha_tau * sqrt(2/pi) - rho_g) / (1 - rho_g)
                                + (1 - omega_odd) * [1 - (Var_even + (E(sigma_g) - mu_even)^2) / (2*(M_even - A_even))]
      - R_proj(full_flat_rms) = (omega_odd / 2) * (1 + alpha_tau * sqrt(2/pi)) + (1 - omega_odd) / 2
    """
    rho = float(np.clip(float(rho_g), -1.0 + 1e-12, 1.0 - 1e-12))
    sig = max(1e-8, float(sigma_g))
    a_tau = float(np.clip(float(alpha_tau), 1e-6, 1.0))

    x_gh, w_gh = np.polynomial.hermite.hermgauss(int(n_nodes))
    z = math.sqrt(2.0) * x_gh.astype(np.float64)
    p = w_gh.astype(np.float64) / math.sqrt(math.pi)

    e_1d = _even_silu_np_fp64(sig * z)
    mu_even = float(np.sum(p * e_1d))
    m_even = float(np.sum(p * (e_1d ** 2)))
    var_even = max(0.0, m_even - mu_even * mu_even)

    s_rho = math.sqrt(max(0.0, 1.0 - rho * rho))
    zo = z[:, None]
    zl = rho * zo + s_rho * z[None, :]
    w2d = p[:, None] * p[None, :]
    eo = e_1d[:, None]
    el = _even_silu_np_fp64(sig * zl)
    a_even = float(np.sum(w2d * eo * el))

    even_gap = max(1e-30, m_even - a_even)
    odd_gap = 0.25 * (sig ** 2) * (1.0 - rho)
    omega_odd = float(odd_gap / max(1e-30, odd_gap + even_gap))

    mu_abs = (2.0 / math.pi) * (s_rho + rho * math.asin(rho))
    sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
    e_sig = float(0.5 * sig * math.tanh(0.5 * sig))

    r_mse_sign = omega_odd * (mu_abs - rho) / max(1e-30, 1.0 - rho)
    r_proj_sign = 0.5 * omega_odd * (1.0 + (2.0 / math.pi) * (s_rho - math.asin(rho)))

    r_mse_flat = omega_odd * (a_tau * sqrt_2_over_pi - rho) / max(1e-30, 1.0 - rho) + (1.0 - omega_odd) * (
        1.0 - (var_even + (e_sig - mu_even) ** 2) / (2.0 * even_gap)
    )
    r_proj_flat = 0.5 * omega_odd * (1.0 + a_tau * sqrt_2_over_pi) + 0.5 * (1.0 - omega_odd)

    return {
        "rho_g": rho,
        "sigma_g": sig,
        "alpha_tau": a_tau,
        "omega_odd": omega_odd,
        "mu_abs": mu_abs,
        "mu_even": mu_even,
        "M_even": m_even,
        "Var_even": var_even,
        "A_even": a_even,
        "E_sigma_g": e_sig,
        "R_mse_sign_only": float(r_mse_sign),
        "R_proj_sign_only": float(r_proj_sign),
        "R_mse_full_flat_rms": float(r_mse_flat),
        "R_proj_full_flat_rms": float(r_proj_flat),
        "flat_over_sign_mse_ratio": float(r_mse_flat / r_mse_sign) if abs(r_mse_sign) > 1e-12 else float("nan"),
        "flat_over_sign_proj_ratio": float(r_proj_flat / r_proj_sign) if abs(r_proj_sign) > 1e-12 else float("nan"),
    }


def compute_mc10_silu_quadrature(
    rho_g: float,
    sigma_g: float = 1.0,
    *,
    n_nodes: int = 80,
) -> dict[str, float]:
    """Exact quadrant-split 2D Gauss-Legendre quadrature of `G10_sign_only` & `G10_full_flat_rms` (alpha_tau=1).

    Splits the bivariate normal plane along the sign boundaries `g_o = 0` and `g_l = 0` so
    `sgn(g_o)` and `|g_l|` are strictly C-infinity analytic inside each quadrant (avoiding O(1/N)
    Gauss-Hermite discontinuity error at 0 and achieving < 1e-12 accuracy).
    """
    rho = float(np.clip(float(rho_g), -1.0 + 1e-12, 1.0 - 1e-12))
    sig = max(1e-8, float(sigma_g))
    s_rho = math.sqrt(max(1e-30, 1.0 - rho * rho))

    # Map [-1, 1] -> [0, L] with L=12 (exp(-72) ~= 5e-32 < fp64 machine epsilon)
    t_gl, w_gl = np.polynomial.legendre.leggauss(int(n_nodes))
    half_l = 6.0
    u = half_l * (t_gl.astype(np.float64) + 1.0)
    wu = half_l * w_gl.astype(np.float64)

    x = u[:, None]  # > 0
    y = u[None, :]  # > 0
    w2d = wu[:, None] * wu[None, :]
    inv_2s2 = 1.0 / (2.0 * (1.0 - rho * rho))
    norm_c = 1.0 / (2.0 * math.pi * s_rho)

    # Integrate all 4 smooth quadrants: (++), (+-), (-+), (--) (SiLU is asymmetric in +-g_o!)
    w_same = w2d * norm_c * np.exp(-((x * x - 2.0 * rho * x * y + y * y) * inv_2s2))
    w_opp = w2d * norm_c * np.exp(-((x * x + 2.0 * rho * x * y + y * y) * inv_2s2))

    go_p = sig * x
    go_n = -sig * x
    gl_p = sig * y
    gl_n = -sig * y

    phi_10_p = _apply_act_np_fp64(go_p, "silu")
    phi_10_n = _apply_act_np_fp64(go_n, "silu")
    phi_00_p = _apply_act_np_fp64(gl_p, "silu")
    phi_00_n = _apply_act_np_fp64(gl_n, "silu")

    # sgn(g_o) == +1 on (++),(+-) -> +|g_l| = +sig*y; sgn(g_o) == -1 on (-+),(--) -> -|g_l| = -sig*y
    phi_sign_p = phi_00_p
    phi_sign_n = phi_00_n
    phi_flat_p = float(_apply_act_np_fp64(np.array([sig], dtype=np.float64), "silu")[0])
    phi_flat_n = float(_apply_act_np_fp64(np.array([-sig], dtype=np.float64), "silu")[0])

    gap_pp = phi_10_p - phi_00_p
    gap_pn = phi_10_p - phi_00_n
    gap_np = phi_10_n - phi_00_p
    gap_nn = phi_10_n - phi_00_n

    mse_00 = float(
        np.sum(
            w_same * (gap_pp ** 2 + gap_nn ** 2)
            + w_opp * (gap_pn ** 2 + gap_np ** 2)
        )
    )
    mse_sign = float(
        np.sum(
            (w_same + w_opp) * ((phi_sign_p - phi_10_p) ** 2 + (phi_sign_n - phi_10_n) ** 2)
        )
    )
    mse_flat = float(
        np.sum(
            (w_same + w_opp) * ((phi_flat_p - phi_10_p) ** 2 + (phi_flat_n - phi_10_n) ** 2)
        )
    )

    r_mse_sign = 1.0 - mse_sign / max(1e-30, mse_00)
    r_mse_flat = 1.0 - mse_flat / max(1e-30, mse_00)
    r_proj_sign = float(
        np.sum(
            w_same * ((phi_sign_p - phi_00_p) * gap_pp + (phi_sign_n - phi_00_n) * gap_nn)
            + w_opp * ((phi_sign_p - phi_00_n) * gap_pn + (phi_sign_n - phi_00_p) * gap_np)
        )
    ) / max(1e-30, mse_00)
    r_proj_flat = float(
        np.sum(
            w_same * ((phi_flat_p - phi_00_p) * gap_pp + (phi_flat_n - phi_00_n) * gap_nn)
            + w_opp * ((phi_flat_p - phi_00_n) * gap_pn + (phi_flat_n - phi_00_p) * gap_np)
        )
    ) / max(1e-30, mse_00)

    return {
        "rho_g": rho,
        "sigma_g": sig,
        "R_mse_sign_only": float(r_mse_sign),
        "R_proj_sign_only": float(r_proj_sign),
        "R_mse_full_flat_rms": float(r_mse_flat),
        "R_proj_full_flat_rms": float(r_proj_flat),
    }


# ---------------------------------------------------------------------------
# 2. Extended fp32 SwiGLU Primitives, Down-Projection Adjoints & Random Native Basis
# ---------------------------------------------------------------------------


def _compute_dense_down_adjoint_fp32(
    spec: LayerSpec,
    g_grad_fp32: torch.Tensor,  # [M, d_model]
) -> torch.Tensor:
    """Exact fp32 adjoint `W_down^T @ g_grad` for Dense MLP -> [M, d_ff]."""
    mlp = spec.dense_mlp
    if mlp is None:
        raise ValueError(f"Layer {spec.layer_idx} has no dense_mlp module")
    dw = mlp.down_proj.weight.detach().to(device=g_grad_fp32.device, dtype=torch.float32)  # [d_model, d_ff]
    return g_grad_fp32 @ dw


def _compute_experts_down_adjoint_fp32(
    spec: LayerSpec,
    e: int,
    g_grad_fp32: torch.Tensor,  # [M, d_model]
) -> torch.Tensor:
    """Exact fp32 adjoint `W_down_e^T @ g_grad` matching `_compute_experts_down_no_bias_fp32` -> [M, d_exp]."""
    experts = spec.experts
    if experts is None:
        raise ValueError(f"Layer {spec.layer_idx} has no experts module")
    dev = g_grad_fp32.device
    if spec.experts_format == "fused_3d":
        dn_w = experts.down_proj[int(e)].detach().to(device=dev, dtype=torch.float32)
        d_exp = int(spec.d_exp) if spec.d_exp is not None else int(min(dn_w.shape))
        if dn_w.shape[1] == d_exp:
            # Forward was F.linear(a, dn_w) = a @ dn_w.T -> adjoint is g @ dn_w
            return g_grad_fp32 @ dn_w
        if dn_w.shape[0] == d_exp:
            # Forward was a @ dn_w -> adjoint is g @ dn_w.T = F.linear(g, dn_w)
            return F.linear(g_grad_fp32, dn_w)
        raise ValueError(
            f"Layer {spec.layer_idx} fused down_proj[{e}] shape {tuple(dn_w.shape)} incompatible with d_exp={d_exp}"
        )
    if spec.experts_format == "module_list":
        exp_mod = experts[int(e)]  # type: ignore[index]
        dw = exp_mod.down_proj.weight.detach().to(device=dev, dtype=torch.float32)  # [d_model, d_exp]
        return g_grad_fp32 @ dw
    raise ValueError(f"Unsupported experts_format={spec.experts_format!r} at layer {spec.layer_idx}")


def _get_cached_rand_indices(
    cache: dict[tuple[Any, ...], torch.Tensor],
    *,
    layer_idx: int,
    d_act: int,
    k_eff: int,
    seed: int,
    device: torch.device,
    expert_id: int | None = None,
) -> torch.Tensor:
    """Deterministic static random native subset `I_rand` of size `k_eff` per `(seed, layer, expert)`."""
    e_key = int(expert_id) if expert_id is not None else -1
    key = (int(layer_idx), e_key, int(d_act), int(k_eff), int(seed))
    idx = cache.get(key)
    if idx is None:
        seed_int = sha256_seed("exp9a_rand_nat", int(seed), int(layer_idx), e_key)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_int)
        idx = torch.randperm(int(d_act), generator=gen, dtype=torch.long)[: int(k_eff)].to(device)
        cache[key] = idx
    elif idx.device != device:
        idx = idx.to(device)
        cache[key] = idx
    return idx


def _apply_exp9a_swiglu_intervention_fp32(
    mode: str,
    g_live: torch.Tensor,  # [M, D]
    u_live: torch.Tensor,  # [M, D]
    g_self: torch.Tensor,  # [M, D]
    u_self: torch.Tensor,  # [M, D]
    *,
    act_name: str,
    k: int,
    layer_idx: int,
    expert_id: int | None = None,
    q2pi_seed: int = 0,
    q2pi_tr: FastOrthogonalTransform | None = None,
    rand_idx_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    v_vec: torch.Tensor | None = None,  # [M, D] J-Lens gradient vector
    write_fn: Any = None,  # Callable[[torch.Tensor], torch.Tensor] bias-free effective write [M, d_model]
) -> tuple[torch.Tensor, list[float]]:
    """Apply an exact fp32 EXP-9A SwiGLU counterfactual mode to `[M, D]` rows -> `(m_patched, write_rel_errs)`."""
    d_dim = int(g_live.shape[-1])
    k_eff = max(0, min(int(k), d_dim))
    write_errs: list[float] = []

    if mode == "swiglu_gate_only":
        return apply_activation_fp32(g_self, act_name) * u_live, write_errs
    if mode == "swiglu_up_only":
        return apply_activation_fp32(g_live, act_name) * u_self, write_errs
    if mode == "swiglu_up_only_norm_matched":
        assert write_fn is not None, "swiglu_up_only_norm_matched requires write_fn"
        phi_live = apply_activation_fp32(g_live, act_name)
        m_00 = phi_live * u_live
        m_01_raw = phi_live * u_self
        w_00 = write_fn(m_00)
        w_01 = write_fn(m_01_raw)
        norm_00 = torch.linalg.norm(w_00, dim=-1, keepdim=True)
        norm_01 = torch.linalg.norm(w_01, dim=-1, keepdim=True)
        nonzero = (norm_00 > 1e-12) & (norm_01 > 1e-12)
        scale = torch.where(nonzero, norm_00 / norm_01.clamp_min(1e-12), torch.zeros_like(norm_00))
        m_01 = m_01_raw * scale
        if bool(nonzero.any().item()):
            w_chk = write_fn(m_01)
            norm_chk = torch.linalg.norm(w_chk, dim=-1, keepdim=True)
            rel_e = ((norm_chk - norm_00).abs() / norm_00.clamp_min(1e-12))[nonzero]
            write_errs.extend(float(v) for v in rel_e.detach().cpu().tolist())
        return m_01, write_errs
    if mode in ("swiglu_both", "oracle_both"):
        return apply_activation_fp32(g_self, act_name) * u_self, write_errs

    # Block A: Complete Sign x Amplitude x Support Factorization (MC-10a/b)
    if mode == "gate_sign_only":
        sgn_self = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
        return apply_activation_fp32(sgn_self * g_live.abs(), act_name) * u_live, write_errs
    if mode == "gate_full_flat_rms":
        sgn_self = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
        rms_live = torch.sqrt((g_live * g_live).mean(dim=-1, keepdim=True).clamp_min(0.0))
        return apply_activation_fp32(sgn_self * rms_live, act_name) * u_live, write_errs
    if mode in ("gate_topk_sign_only", "gate_topk_mag_only", "gate_topk_abs_full"):
        if k_eff == 0:
            return apply_activation_fp32(g_live, act_name) * u_live, write_errs
        top_idx = torch.topk(g_self.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
        gs_sub = g_self.gather(-1, top_idx)
        gl_sub = g_live.gather(-1, top_idx)
        sgn_s = torch.where(gs_sub >= 0.0, torch.ones_like(gs_sub), -torch.ones_like(gs_sub))
        sgn_l = torch.where(gl_sub >= 0.0, torch.ones_like(gl_sub), -torch.ones_like(gl_sub))
        if mode == "gate_topk_sign_only":
            rep = sgn_s * gl_sub.abs()
        elif mode == "gate_topk_mag_only":
            rep = sgn_l * gs_sub.abs()
        else:
            rep = gs_sub
        g_out = g_live.clone()
        g_out.scatter_(-1, top_idx, rep)
        return apply_activation_fp32(g_out, act_name) * u_live, write_errs
    if mode == "gate_topk_bin":
        # BIT-IDENTICAL to EXP-7 (`phi_live` preserved on D-k complement!)
        phi_live = apply_activation_fp32(g_live, act_name)
        if k_eff == 0:
            return phi_live * u_live, write_errs
        phi_live_top = torch.topk(phi_live, k=k_eff, dim=-1, largest=True, sorted=False).values
        alpha_c = torch.sqrt((phi_live_top ** 2).mean(dim=-1, keepdim=True).clamp_min(0.0))
        g_self_topv, top_idx = torch.topk(g_self, k=k_eff, dim=-1, largest=True, sorted=False)
        pos_mask = g_self_topv > 0.0
        cur_vals = phi_live.gather(-1, top_idx)
        rep_vals = torch.where(pos_mask, alpha_c.expand_as(cur_vals), cur_vals)
        phi_out = phi_live.clone()
        phi_out.scatter_(-1, top_idx, rep_vals)
        return phi_out * u_live, write_errs

    # Block B: Sparse Forward-Deficit, Random Native Write-Matched & J-Lens Modes
    m_live = apply_activation_fp32(g_live, act_name) * u_live
    if k_eff == 0:
        return m_live, write_errs
    m_self = apply_activation_fp32(g_self, act_name) * u_self
    deficit = m_self - m_live

    if mode == "sparse_nat_def":
        if k_eff >= d_dim:
            return m_self, write_errs
        idx_nat = torch.topk(deficit.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
        delta_nat = torch.zeros_like(deficit)
        delta_nat.scatter_(-1, idx_nat, deficit.gather(-1, idx_nat))
        return m_live + delta_nat, write_errs

    if mode == "sparse_q2pi_exp_write":
        assert q2pi_tr is not None and write_fn is not None, "sparse_q2pi_exp_write requires q2pi_tr and write_fn"
        if k_eff >= d_dim:
            return m_self, write_errs
        d_rot = q2pi_tr.forward(deficit)
        idx_rot = torch.topk(d_rot.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
        d_rot_masked = torch.zeros_like(d_rot)
        d_rot_masked.scatter_(-1, idx_rot, d_rot.gather(-1, idx_rot))
        delta_rot_raw = q2pi_tr.inverse(d_rot_masked)

        idx_nat = torch.topk(deficit.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
        delta_nat = torch.zeros_like(deficit)
        delta_nat.scatter_(-1, idx_nat, deficit.gather(-1, idx_nat))

        w_nat = write_fn(delta_nat)
        w_rot = write_fn(delta_rot_raw)
        norm_nat = torch.linalg.norm(w_nat, dim=-1, keepdim=True)
        norm_rot = torch.linalg.norm(w_rot, dim=-1, keepdim=True)
        nonzero = (norm_nat > 1e-12) & (norm_rot > 1e-12)
        scale = torch.where(nonzero, norm_nat / norm_rot.clamp_min(1e-12), torch.zeros_like(norm_nat))
        delta_matched = delta_rot_raw * scale
        if bool(nonzero.any().item()):
            w_chk = write_fn(delta_matched)
            norm_chk = torch.linalg.norm(w_chk, dim=-1, keepdim=True)
            rel_e = ((norm_chk - norm_nat).abs() / norm_nat.clamp_min(1e-12))[nonzero]
            write_errs.extend(float(v) for v in rel_e.detach().cpu().tolist())
        return m_live + delta_matched, write_errs

    if mode == "sparse_rand_write_matched":
        assert write_fn is not None, "sparse_rand_write_matched requires write_fn"
        if k_eff >= d_dim:
            return m_self, write_errs
        r_cache = rand_idx_cache if rand_idx_cache is not None else {}
        idx_rand = _get_cached_rand_indices(
            r_cache,
            layer_idx=layer_idx,
            d_act=d_dim,
            k_eff=k_eff,
            seed=q2pi_seed,
            device=deficit.device,
            expert_id=expert_id,
        )
        idx_exp = idx_rand.unsqueeze(0).expand(deficit.shape[0], -1)
        delta_rand_raw = torch.zeros_like(deficit)
        delta_rand_raw.scatter_(-1, idx_exp, deficit.gather(-1, idx_exp))

        idx_nat = torch.topk(deficit.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
        delta_nat = torch.zeros_like(deficit)
        delta_nat.scatter_(-1, idx_nat, deficit.gather(-1, idx_nat))

        w_nat = write_fn(delta_nat)
        w_rand = write_fn(delta_rand_raw)
        norm_nat = torch.linalg.norm(w_nat, dim=-1, keepdim=True)
        norm_rand = torch.linalg.norm(w_rand, dim=-1, keepdim=True)

        # Guard against degenerate zero random subset when native deficit is non-zero
        degen = (norm_nat > 1e-12) & (norm_rand <= 1e-12)
        if bool(degen.any().item()):
            e_key = int(expert_id) if expert_id is not None else -1
            fb_gen = torch.Generator(device="cpu")
            fb_gen.manual_seed(sha256_seed("exp9a_rand_nat_fb", int(q2pi_seed), int(layer_idx), e_key))
            fb_signs = (
                torch.randint(0, 2, (k_eff,), generator=fb_gen, dtype=torch.int64).to(torch.float32) * 2.0 - 1.0
            ).to(deficit.device)
            fb_vec = torch.zeros_like(deficit)
            fb_vec.scatter_(-1, idx_exp, fb_signs.unsqueeze(0).expand(deficit.shape[0], -1))
            delta_rand_raw = torch.where(degen, fb_vec, delta_rand_raw)
            w_rand = write_fn(delta_rand_raw)
            norm_rand = torch.linalg.norm(w_rand, dim=-1, keepdim=True)

        nonzero = (norm_nat > 1e-12) & (norm_rand > 1e-12)
        scale = torch.where(nonzero, norm_nat / norm_rand.clamp_min(1e-12), torch.zeros_like(norm_nat))
        delta_matched = delta_rand_raw * scale
        if bool(nonzero.any().item()):
            w_chk = write_fn(delta_matched)
            norm_chk = torch.linalg.norm(w_chk, dim=-1, keepdim=True)
            rel_e = ((norm_chk - norm_nat).abs() / norm_nat.clamp_min(1e-12))[nonzero]
            write_errs.extend(float(v) for v in rel_e.detach().cpu().tolist())
        return m_live + delta_matched, write_errs

    if mode in ("sparse_jlens_nat", "sparse_jlens_q2pi_write"):
        assert v_vec is not None, f"Mode {mode} requires v_vec"
        if k_eff >= d_dim:
            return m_self, write_errs
        a_nat = deficit * v_vec
        idx_nat = torch.topk(a_nat, k=k_eff, dim=-1, largest=True, sorted=False).indices
        delta_nat = torch.zeros_like(deficit)
        delta_nat.scatter_(-1, idx_nat, deficit.gather(-1, idx_nat))
        if mode == "sparse_jlens_nat":
            return m_live + delta_nat, write_errs

        assert q2pi_tr is not None and write_fn is not None, "sparse_jlens_q2pi_write requires q2pi_tr and write_fn"
        d_rot = q2pi_tr.forward(deficit)
        v_rot = q2pi_tr.forward(v_vec)
        a_rot = d_rot * v_rot
        idx_rot = torch.topk(a_rot, k=k_eff, dim=-1, largest=True, sorted=False).indices
        d_rot_masked = torch.zeros_like(d_rot)
        d_rot_masked.scatter_(-1, idx_rot, d_rot.gather(-1, idx_rot))
        delta_rot_raw = q2pi_tr.inverse(d_rot_masked)

        w_nat = write_fn(delta_nat)
        w_rot = write_fn(delta_rot_raw)
        norm_nat = torch.linalg.norm(w_nat, dim=-1, keepdim=True)
        norm_rot = torch.linalg.norm(w_rot, dim=-1, keepdim=True)
        nonzero = (norm_nat > 1e-12) & (norm_rot > 1e-12)
        scale = torch.where(nonzero, norm_nat / norm_rot.clamp_min(1e-12), torch.zeros_like(norm_nat))
        delta_matched = delta_rot_raw * scale
        if bool(nonzero.any().item()):
            w_chk = write_fn(delta_matched)
            norm_chk = torch.linalg.norm(w_chk, dim=-1, keepdim=True)
            rel_e = ((norm_chk - norm_nat).abs() / norm_nat.clamp_min(1e-12))[nonzero]
            write_errs.extend(float(v) for v in rel_e.detach().cpu().tolist())
        return m_live + delta_matched, write_errs

    raise ValueError(f"Unhandled EXP-9A SwiGLU intervention mode: {mode!r}")


# ---------------------------------------------------------------------------
# 3. Extended Zero-Extra-Pass Offline Auditor (Gaussian-Null + MC-10 Odd-Even)
# ---------------------------------------------------------------------------


class OfflineExp9aSwiGLUAuditor(OfflineSwiGLUAuditor):
    """Zero-extra-pass offline auditor extending EXP-7 with MC-10 `sign_only` & `full_flat_rms` moments."""

    def __init__(
        self,
        adapter: ModelAdapter,
        post_layers: Sequence[int],
        *,
        audit_k_grid: Sequence[int],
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
        self._mc10: dict[int, dict[str, float]] = {
            li: {
                "sum_abs_gs": 0.0,
                "sum_phi_gap2": 0.0,
                "sum_phi_sign_err2": 0.0,
                "sum_phi_flat_err2": 0.0,
                "sum_phi_sign_proj": 0.0,
                "sum_phi_flat_proj": 0.0,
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
        if layer_idx not in self._mc10 or g_live.numel() == 0:
            return
        gs = g_self.float()
        gl = g_live.float()
        sgn_s = torch.where(gs >= 0.0, torch.ones_like(gs), -torch.ones_like(gs))
        rms_l = torch.sqrt((gl * gl).mean(dim=-1, keepdim=True).clamp_min(0.0))

        phi_10 = apply_activation_fp32(gs, act_name)
        phi_00 = apply_activation_fp32(gl, act_name)
        phi_sign = apply_activation_fp32(sgn_s * gl.abs(), act_name)
        phi_flat = apply_activation_fp32(sgn_s * rms_l, act_name)
        gap = phi_10 - phi_00

        mc = self._mc10[layer_idx]
        mc["sum_abs_gs"] += float(gs.abs().sum(dtype=torch.float64).item())
        mc["sum_phi_gap2"] += float((gap * gap).sum(dtype=torch.float64).item())
        mc["sum_phi_sign_err2"] += float(((phi_sign - phi_10) ** 2).sum(dtype=torch.float64).item())
        mc["sum_phi_flat_err2"] += float(((phi_flat - phi_10) ** 2).sum(dtype=torch.float64).item())
        mc["sum_phi_sign_proj"] += float(((phi_sign - phi_00) * gap).sum(dtype=torch.float64).item())
        mc["sum_phi_flat_proj"] += float(((phi_flat - phi_00) * gap).sum(dtype=torch.float64).item())

    def finalize(self, n_pairs: int) -> dict[str, Any]:
        out = super().finalize(n_pairs=n_pairs)
        emp_r_mse_sign: list[float] = []
        emp_r_proj_sign: list[float] = []
        emp_r_mse_flat: list[float] = []
        emp_r_proj_flat: list[float] = []
        th_r_mse_sign: list[float] = []
        th_r_proj_sign: list[float] = []
        th_r_mse_flat: list[float] = []
        th_r_proj_flat: list[float] = []
        alpha_tau_vals: list[float] = []

        sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
        for li in self.post_layers:
            st = self._stats[li]
            mc = self._mc10[li]
            nc = max(1, int(st["n_coords"]))
            pl = out["per_layer"][str(li)]
            rho_g = float(pl["rho_g_hat"])
            sig_g = max(1e-8, float(pl["sigma_g_hat"]))
            mean_abs_gs = mc["sum_abs_gs"] / nc
            rms_gs = math.sqrt(max(1e-30, st["sum_g_s2"] / nc))
            alpha_tau_raw = mean_abs_gs / max(1e-12, sqrt_2_over_pi * rms_gs)
            alpha_tau_c = float(np.clip(alpha_tau_raw, 1e-6, 1.0))

            gap2 = max(1e-30, mc["sum_phi_gap2"])
            r_mse_s = 1.0 - mc["sum_phi_sign_err2"] / gap2
            r_mse_f = 1.0 - mc["sum_phi_flat_err2"] / gap2
            r_proj_s = mc["sum_phi_sign_proj"] / gap2
            r_proj_f = mc["sum_phi_flat_proj"] / gap2

            th = compute_mc10_silu_sign_theory(rho_g=rho_g, sigma_g=sig_g, alpha_tau=alpha_tau_c, n_nodes=80)
            pl["mc10_odd_even"] = {
                "alpha_tau_hat": float(alpha_tau_raw),
                "empirical_gate_R_mse_sign_only": float(r_mse_s),
                "empirical_gate_R_proj_sign_only": float(r_proj_s),
                "empirical_gate_R_mse_full_flat_rms": float(r_mse_f),
                "empirical_gate_R_proj_full_flat_rms": float(r_proj_f),
                "theory_theorem_1_2": th,
            }
            if st["n_rows"] > 0:
                alpha_tau_vals.append(float(alpha_tau_raw))
                emp_r_mse_sign.append(float(r_mse_s))
                emp_r_proj_sign.append(float(r_proj_s))
                emp_r_mse_flat.append(float(r_mse_f))
                emp_r_proj_flat.append(float(r_proj_f))
                th_r_mse_sign.append(float(th["R_mse_sign_only"]))
                th_r_proj_sign.append(float(th["R_proj_sign_only"]))
                th_r_mse_flat.append(float(th["R_mse_full_flat_rms"]))
                th_r_proj_flat.append(float(th["R_proj_full_flat_rms"]))

        out["summary_across_layers"]["mc10_odd_even"] = {
            "alpha_tau_hat_mean": float(np.mean(alpha_tau_vals)) if alpha_tau_vals else None,
            "emp_gate_R_mse_sign_only_mean": float(np.mean(emp_r_mse_sign)) if emp_r_mse_sign else None,
            "emp_gate_R_proj_sign_only_mean": float(np.mean(emp_r_proj_sign)) if emp_r_proj_sign else None,
            "emp_gate_R_mse_full_flat_rms_mean": float(np.mean(emp_r_mse_flat)) if emp_r_mse_flat else None,
            "emp_gate_R_proj_full_flat_rms_mean": float(np.mean(emp_r_proj_flat)) if emp_r_proj_flat else None,
            "theory_R_mse_sign_only_mean": float(np.mean(th_r_mse_sign)) if th_r_mse_sign else None,
            "theory_R_proj_sign_only_mean": float(np.mean(th_r_proj_sign)) if th_r_proj_sign else None,
            "theory_R_mse_full_flat_rms_mean": float(np.mean(th_r_mse_flat)) if th_r_mse_flat else None,
            "theory_R_proj_full_flat_rms_mean": float(np.mean(th_r_proj_flat)) if th_r_proj_flat else None,
        }
        return out


# ---------------------------------------------------------------------------
# 4. DualPosResidualSwapHook & CausalExp9aSwiGLUClampHook
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_layer_h_out_at_ans(
    adapter: ModelAdapter,
    tokenizer: Any,
    facts: Sequence[FactRecord],
    layer_idx: int,
    *,
    batch_size: int = 16,
    device: torch.device,
) -> np.ndarray:
    """Capture exact fp32 `h_out` at `layer_idx` at `t_ans = len(prompt_ids) - 1` for each fact."""
    n = len(facts)
    d_model = adapter.d_model
    out_arr = np.empty((n, d_model), dtype=np.float32)
    prompt_ids_list: list[list[int]] = []
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(facts):
        pr, _ = f.get_prompt_and_span("T0")
        ids = list(tokenizer(pr, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        by_len[len(ids)].append(i)

    cap = ResidualCaptureHook(adapter, layers=[layer_idx], site="layer_output", to_cpu=True)
    was_training = adapter.model.training
    adapter.model.eval()
    try:
        cap.attach()
        for slen, idxs in by_len.items():
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                ans_pos = torch.full((len(chunk),), slen - 1, dtype=torch.long, device=device)
                cap.clear()
                cap.set_positions(ans_pos)
                _call_model_forward(adapter.model, inp, use_cache=False)
                h_ans = cap.captured[layer_idx].numpy()
                for bi, orig_i in enumerate(chunk):
                    out_arr[orig_i] = h_ans[bi]
    finally:
        cap.remove()
        if was_training:
            adapter.model.train()
    return out_arr


class DualPosResidualSwapHook:
    """Position-matched dual residual swap at Layer `l_B` for `C11_self_swap_dual`.

    Patches `host[p_subj] <- z_subj` AND `host[t_ans] <- z_ans` using DISTINCT target vectors,
    with strict `p_subj == t_ans` deduplication (never overwriting `z_subj`), explicit
    `ans_positions` (so multi-token teacher forcing patches `p_len - 1`, NEVER `-1`), exact
    `0.0` off-position drift, and full KV-cache decode safety.
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layer_idx: int,
        *,
        z_subj: torch.Tensor,  # [B, d_B] or [d_B]
        z_ans: torch.Tensor,  # [B, d_B] or [d_B]
        subj_positions: int | Sequence[int] | torch.Tensor,
        ans_positions: int | Sequence[int] | torch.Tensor,
        site: str = "layer_output",
        kv_cache_safe: bool = True,
        record_off_pos_drift: bool = False,
    ) -> None:
        if site not in ("layer_input", "layer_output"):
            raise ValueError(f"Unsupported site {site!r}")
        self.adapter = _ensure_adapter(model)
        self.layer_idx = int(layer_idx)
        self.z_subj = z_subj.detach().float()
        self.z_ans = z_ans.detach().float()
        self.subj_positions = subj_positions
        self.ans_positions = ans_positions
        self.site = site
        self.kv_cache_safe = bool(kv_cache_safe)
        self.record_off_pos_drift = bool(record_off_pos_drift)

        self.max_off_pos_drift: float = 0.0
        self.applied_count: int = 0
        self._prefill_applied: bool = False
        self._handle: Any = None

    def reset(self) -> None:
        self._prefill_applied = False
        self.max_off_pos_drift = 0.0
        self.applied_count = 0

    @staticmethod
    def _max_nonneg(pos_arg: int | Sequence[int] | torch.Tensor) -> int:
        if isinstance(pos_arg, int):
            return pos_arg if pos_arg >= 0 else -1
        if isinstance(pos_arg, torch.Tensor):
            vals = pos_arg.detach().cpu().reshape(-1).tolist()
        else:
            vals = [int(v) for v in pos_arg]
        nonneg = [v for v in vals if v >= 0]
        return max(nonneg) if nonneg else -1

    def _expand_z(self, z: torch.Tensor, b_sz: int, d_b: int, device: torch.device) -> torch.Tensor:
        zt = z.to(device=device, dtype=torch.float32)
        if zt.ndim == 1:
            if zt.shape[0] != d_b:
                raise ValueError(f"z dim {zt.shape[0]} != d_B {d_b}")
            return zt.unsqueeze(0).expand(b_sz, d_b)
        if zt.ndim == 2 and zt.shape == (b_sz, d_b):
            return zt
        raise ValueError(f"z shape {tuple(zt.shape)} incompatible with [B={b_sz}, d_B={d_b}]")

    def _apply_swap(self, hs: torch.Tensor) -> torch.Tensor:
        if hs.ndim != 3:
            raise ValueError(f"Expected 3D hidden_states [B, T, d], got {tuple(hs.shape)}")
        b_sz, seq_len, d_b = hs.shape
        out_dtype = hs.dtype

        if self.kv_cache_safe:
            if seq_len == 1 and self._prefill_applied:
                return hs
            max_p = max(self._max_nonneg(self.subj_positions), self._max_nonneg(self.ans_positions))
            if max_p >= 0 and seq_len <= max_p:
                return hs

        pos_s = _normalize_positions(self.subj_positions, b_sz, seq_len, hs.device)
        pos_a = _normalize_positions(self.ans_positions, b_sz, seq_len, hs.device)
        if pos_s.ndim != 1 or pos_a.ndim != 1:
            raise ValueError(f"DualPosResidualSwapHook expects 1D positions [B], got {pos_s.shape}, {pos_a.shape}")

        z_s = self._expand_z(self.z_subj, b_sz, d_b, hs.device)
        z_a = self._expand_z(self.z_ans, b_sz, d_b, hs.device)

        hs_mod = hs.clone()
        b_idx = torch.arange(b_sz, device=hs.device)
        hs_mod[b_idx, pos_s] = z_s.to(out_dtype)

        # Strict p_subj == t_ans deduplication: patch t_ans ONLY when distinct from p_subj!
        distinct_b = torch.nonzero(pos_a != pos_s, as_tuple=False).reshape(-1)
        if distinct_b.numel() > 0:
            hs_mod[distinct_b, pos_a.index_select(0, distinct_b)] = z_a.index_select(0, distinct_b).to(out_dtype)

        if self.record_off_pos_drift:
            mask = torch.zeros((b_sz, seq_len), dtype=torch.bool, device=hs.device)
            mask[b_idx, pos_s] = True
            if distinct_b.numel() > 0:
                mask[distinct_b, pos_a.index_select(0, distinct_b)] = True
            off_mask = ~mask
            if bool(off_mask.any().item()):
                drift = float((hs_mod[off_mask] - hs[off_mask]).abs().max().item())
                self.max_off_pos_drift = max(self.max_off_pos_drift, drift)

        self._prefill_applied = True
        self.applied_count += 1
        return hs_mod

    def attach(self) -> "DualPosResidualSwapHook":
        if self._handle is not None:
            raise RuntimeError("DualPosResidualSwapHook already attached")
        self.reset()
        spec = self.adapter.get_layer(self.layer_idx)
        if self.site == "layer_input":
            def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                if args and isinstance(args[0], torch.Tensor):
                    return (self._apply_swap(args[0]), *args[1:]), kwargs
                if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                    nk = dict(kwargs)
                    nk["hidden_states"] = self._apply_swap(kwargs["hidden_states"])
                    return args, nk
                return args, kwargs

            self._handle = spec.layer.register_forward_pre_hook(_pre, with_kwargs=True)
        else:
            def _post(mod: nn.Module, inp: Any, out: Any) -> Any:
                if isinstance(out, tuple):
                    return (self._apply_swap(out[0]), *out[1:])
                return self._apply_swap(out)

            self._handle = spec.layer.register_forward_hook(_post)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "DualPosResidualSwapHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class CausalExp9aSwiGLUClampHook:
    """Unified fp32 EXP-9A counterfactual SwiGLU hook supporting ALL Block A, B, and C modes."""

    VALID_MODES: tuple[str, ...] = (
        "observe_only",
        "oracle_router_only",
        "swiglu_gate_only",
        "swiglu_up_only",
        "swiglu_up_only_norm_matched",
        "swiglu_both",
        "oracle_both",
        "gate_sign_only",
        "gate_full_flat_rms",
        "gate_topk_sign_only",
        "gate_topk_mag_only",
        "gate_topk_abs_full",
        "gate_topk_bin",
        "sparse_nat_def",
        "sparse_q2pi_exp_write",
        "sparse_rand_write_matched",
        "sparse_jlens_nat",
        "sparse_jlens_q2pi_write",
    )
    VALID_CLAMP_POSITIONS: tuple[str, ...] = ("subj", "ans", "subj_and_ans")

    _WRITE_MATCHED_MODES: frozenset[str] = frozenset(
        {
            "swiglu_up_only_norm_matched",
            "sparse_q2pi_exp_write",
            "sparse_rand_write_matched",
            "sparse_jlens_q2pi_write",
        }
    )
    _Q2PI_MODES: frozenset[str] = frozenset({"sparse_q2pi_exp_write", "sparse_jlens_q2pi_write"})
    _JLENS_MODES: frozenset[str] = frozenset({"sparse_jlens_nat", "sparse_jlens_q2pi_write"})

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        *,
        mode: str,
        positions: int | Sequence[int] | torch.Tensor | None = None,
        target_refs: Sequence[TargetSwiGLURef] | None = None,
        clamp_positions: str = "subj",
        ans_positions: int | Sequence[int] | torch.Tensor | None = None,
        k: int = 8,
        q2pi_seed: int = 0,
        q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
        rand_idx_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
        jlens_grads_by_layer: Mapping[int, torch.Tensor] | None = None,  # layer -> [B, d_model] fp32
        kv_cache_safe: bool = True,
        use_delta_clamp: bool = True,
        record_layer_diffs: bool = False,
        offline_auditor: OfflineSwiGLUAuditor | None = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported CausalExp9aSwiGLUClampHook mode {mode!r}")
        if clamp_positions not in self.VALID_CLAMP_POSITIONS:
            raise ValueError(f"Unsupported clamp_positions {clamp_positions!r}")
        if mode != "observe_only" and target_refs is None:
            raise ValueError(f"mode={mode!r} requires target_refs")
        if mode in self._JLENS_MODES and jlens_grads_by_layer is None:
            raise ValueError(f"mode={mode!r} requires jlens_grads_by_layer")
        if clamp_positions in ("subj", "subj_and_ans") and positions is None:
            raise ValueError(f"clamp_positions={clamp_positions!r} requires `positions`")

        self.adapter = _ensure_adapter(model)
        self.layers = [int(l) for l in layers]
        self.mode = mode
        self.positions = positions
        self.clamp_positions = clamp_positions
        self.ans_positions = ans_positions
        self.target_refs = list(target_refs) if target_refs is not None else None
        self.k = int(k)
        self.q2pi_seed = int(q2pi_seed)
        self.q2pi_cache = q2pi_cache if q2pi_cache is not None else {}
        self.rand_idx_cache = rand_idx_cache if rand_idx_cache is not None else {}
        self.jlens_grads_by_layer = (
            {int(l): v.detach().float() for l, v in jlens_grads_by_layer.items()}
            if jlens_grads_by_layer is not None
            else None
        )
        self.kv_cache_safe = bool(kv_cache_safe)
        self.use_delta_clamp = bool(use_delta_clamp)
        self.record_layer_diffs = bool(record_layer_diffs)
        self.offline_auditor = offline_auditor

        self.observed_routing: dict[int, dict[str, torch.Tensor]] = {}
        self.observed_routing_ans: dict[int, dict[str, torch.Tensor]] = {}
        self.fired_layers: set[int] = set()
        self.layer_max_abs_diffs: dict[int, float] = {}
        self.layer_max_rel_l2_errs: dict[int, float] = {}
        self.layer_max_off_pos_drifts: dict[int, float] = {}
        self.max_off_pos_drift: float = 0.0
        self.write_norm_rel_errs: list[float] = []

        self._handles: list[Any] = []
        self._prefill_done: set[int] = set()
        self._last_mlp_in: dict[int, torch.Tensor] = {}
        self._last_experts_cap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_router_cap: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}

    def reset(self) -> None:
        self._prefill_done.clear()
        self._last_mlp_in.clear()
        self._last_experts_cap.clear()
        self._last_router_cap.clear()
        self.observed_routing.clear()
        self.observed_routing_ans.clear()
        self.fired_layers.clear()
        self.layer_max_abs_diffs.clear()
        self.layer_max_rel_l2_errs.clear()
        self.layer_max_off_pos_drifts.clear()
        self.max_off_pos_drift = 0.0
        self.write_norm_rel_errs.clear()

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
        li = spec.layer_idx
        dev = u_rows_fp32.device
        g_attr = "dense_gate_by_layer" if slot == "subj" else "ans_dense_gate_by_layer"
        u_attr = "dense_up_by_layer" if slot == "subj" else "ans_dense_up_by_layer"

        g_live, u_live = _compute_dense_gate_up_batch_fp32(spec, u_rows_fp32)
        g_self = torch.stack([getattr(r, g_attr)[li] for r in refs], dim=0).to(device=dev, dtype=torch.float32)
        u_self = torch.stack([getattr(r, u_attr)[li] for r in refs], dim=0).to(device=dev, dtype=torch.float32)

        q2pi_tr = (
            _get_cached_q2pi(
                self.q2pi_cache,
                tag="exp7_q2pi_dense",
                layer_idx=li,
                d_act=int(g_live.shape[-1]),
                seed=self.q2pi_seed,
                device=dev,
            )
            if self.mode in self._Q2PI_MODES
            else None
        )
        v_vec: torch.Tensor | None = None
        if self.mode in self._JLENS_MODES:
            assert self.jlens_grads_by_layer is not None
            g_grad = self.jlens_grads_by_layer[li].to(device=dev, dtype=torch.float32).index_select(0, row_b)
            v_vec = _compute_dense_down_adjoint_fp32(spec, g_grad)

        def _dense_write(da: torch.Tensor) -> torch.Tensor:
            return _apply_post_ffn_gain_if_any(spec, _compute_dense_down_batch_fp32(spec, da, include_bias=False))

        m_patched, w_errs = _apply_exp9a_swiglu_intervention_fp32(
            self.mode,
            g_live,
            u_live,
            g_self,
            u_self,
            act_name=spec.act_name,
            k=self.k,
            layer_idx=li,
            expert_id=None,
            q2pi_seed=self.q2pi_seed,
            q2pi_tr=q2pi_tr,
            rand_idx_cache=self.rand_idx_cache,
            v_vec=v_vec,
            write_fn=_dense_write if self.mode in self._WRITE_MATCHED_MODES else None,
        )
        if w_errs:
            self.write_norm_rel_errs.extend(w_errs)

        m_live = apply_activation_fp32(g_live, spec.act_name) * u_live
        recomp_unclamped = _compute_dense_down_batch_fp32(spec, m_live, include_bias=True) if need_unclamped else None
        if self.use_delta_clamp:
            delta_fp32 = _compute_dense_down_batch_fp32(spec, m_patched - m_live, include_bias=False)
            return recomp_unclamped, delta_fp32
        recomp_clamped = _compute_dense_down_batch_fp32(spec, m_patched, include_bias=True)
        return recomp_unclamped, recomp_clamped

    def _eval_moe_unclamped_fp32(
        self,
        spec: LayerSpec,
        u_rows_fp32: torch.Tensor,
        idx_t: torch.Tensor,
        w_t: torch.Tensor,
    ) -> torch.Tensor:
        m_sz, d_model = int(u_rows_fp32.shape[0]), int(u_rows_fp32.shape[1])
        dev = u_rows_fp32.device
        y_out = torch.zeros((m_sz, d_model), device=dev, dtype=torch.float32)
        idx_cpu = idx_t.detach().cpu().tolist()
        w_cpu = w_t.detach().cpu().tolist()
        by_e: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for b in range(m_sz):
            for s in range(len(idx_cpu[b])):
                by_e[int(idx_cpu[b][s])].append((b, float(w_cpu[b][s])))
        for e, items in sorted(by_e.items()):
            b_idx = torch.tensor([it[0] for it in items], dtype=torch.long, device=dev)
            w_vec = torch.tensor([it[1] for it in items], dtype=torch.float32, device=dev).unsqueeze(-1)
            g_e, u_e = _compute_experts_gate_up_batch_fp32(spec, e, u_rows_fp32.index_select(0, b_idx))
            m_e = apply_activation_fp32(g_e, spec.act_name) * u_e
            dn_e = _compute_experts_down_batch_fp32(spec, e, m_e)
            y_out.index_add_(0, b_idx, dn_e * w_vec)
        if spec.shared_expert is not None:
            y_out = y_out + _compute_shared_expert_batch_fp32(spec, u_rows_fp32)
        return y_out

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
        li = spec.layer_idx
        m_sz, d_model = int(u_rows_fp32.shape[0]), int(u_rows_fp32.shape[1])
        dev = u_rows_fp32.device

        if slot == "subj":
            idx_attr, w_attr = "top_idx_by_layer", "top_w_by_layer"
            g_attr, u_attr, se_attr = "expert_gate_by_layer", "expert_up_by_layer", "shared_out_by_layer"
        elif slot == "ans":
            idx_attr, w_attr = "ans_top_idx_by_layer", "ans_top_w_by_layer"
            g_attr, u_attr, se_attr = "ans_expert_gate_by_layer", "ans_expert_up_by_layer", "ans_shared_out_by_layer"
        else:
            raise ValueError(f"Unsupported slot {slot!r}")

        recomp_unclamped = (
            self._eval_moe_unclamped_fp32(spec, u_rows_fp32, swap_idx, swap_w)
            if (need_unclamped or self.mode in ("oracle_router_only", "oracle_both"))
            else None
        )

        # Router-modifying modes (`oracle_router_only`, `oracle_both`)
        if self.mode in ("oracle_router_only", "oracle_both"):
            use_idx = torch.stack([getattr(r, idx_attr)[li] for r in refs], dim=0).to(device=dev, dtype=torch.long)
            use_w = torch.stack([getattr(r, w_attr)[li] for r in refs], dim=0).to(device=dev, dtype=torch.float32)
            y_clamped = torch.zeros((m_sz, d_model), device=dev, dtype=torch.float32)
            idx_cpu = use_idx.detach().cpu().tolist()
            w_cpu = use_w.detach().cpu().tolist()
            by_e: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for b in range(m_sz):
                for s in range(len(idx_cpu[b])):
                    by_e[int(idx_cpu[b][s])].append((b, float(w_cpu[b][s])))
            for e, items in sorted(by_e.items()):
                b_rows = [it[0] for it in items]
                b_t = torch.tensor(b_rows, dtype=torch.long, device=dev)
                w_vec = torch.tensor([it[1] for it in items], dtype=torch.float32, device=dev).unsqueeze(-1)
                if self.mode == "oracle_router_only":
                    g_e, u_e = _compute_experts_gate_up_batch_fp32(spec, e, u_rows_fp32.index_select(0, b_t))
                    m_e = apply_activation_fp32(g_e, spec.act_name) * u_e
                else:
                    g_s = torch.stack([getattr(refs[b], g_attr)[li][e] for b in b_rows], dim=0).to(
                        device=dev, dtype=torch.float32
                    )
                    u_s = torch.stack([getattr(refs[b], u_attr)[li][e] for b in b_rows], dim=0).to(
                        device=dev, dtype=torch.float32
                    )
                    m_e = apply_activation_fp32(g_s, spec.act_name) * u_s
                dn_e = _compute_experts_down_batch_fp32(spec, e, m_e)
                y_clamped.index_add_(0, b_t, dn_e * w_vec)
            if spec.shared_expert is not None:
                if self.mode == "oracle_both" and all(li in getattr(r, se_attr) for r in refs):
                    y_clamped = y_clamped + torch.stack([getattr(r, se_attr)[li] for r in refs], dim=0).to(
                        device=dev, dtype=torch.float32
                    )
                else:
                    y_clamped = y_clamped + _compute_shared_expert_batch_fp32(spec, u_rows_fp32)
            assert recomp_unclamped is not None
            return recomp_unclamped, (y_clamped - recomp_unclamped) if self.use_delta_clamp else y_clamped

        # Shared-expert per-expert SwiGLU interventions (routing untouched!)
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

        g_grad_layer_dev = (
            self.jlens_grads_by_layer[li].to(device=dev, dtype=torch.float32)
            if (self.mode in self._JLENS_MODES and self.jlens_grads_by_layer is not None)
            else None
        )

        for e, items in sorted(by_e_shared.items()):
            b_rows = [it[0] for it in items]
            b_t = torch.tensor(b_rows, dtype=torch.long, device=dev)
            w_vec = torch.tensor([it[1] for it in items], dtype=torch.float32, device=dev).unsqueeze(-1)

            g_live, u_live = _compute_experts_gate_up_batch_fp32(spec, e, u_rows_fp32.index_select(0, b_t))
            g_self = torch.stack([getattr(refs[b], g_attr)[li][e] for b in b_rows], dim=0).to(
                device=dev, dtype=torch.float32
            )
            u_self = torch.stack([getattr(refs[b], u_attr)[li][e] for b in b_rows], dim=0).to(
                device=dev, dtype=torch.float32
            )

            q2pi_tr = (
                _get_cached_q2pi(
                    self.q2pi_cache,
                    tag="exp7_q2pi_exp",
                    layer_idx=li,
                    d_act=int(g_live.shape[-1]),
                    seed=self.q2pi_seed,
                    device=dev,
                    expert_id=e,
                )
                if self.mode in self._Q2PI_MODES
                else None
            )

            v_vec: torch.Tensor | None = None
            if g_grad_layer_dev is not None:
                global_rows = row_b.index_select(0, b_t)
                g_grad_e = g_grad_layer_dev.index_select(0, global_rows)
                v_vec = w_vec * _compute_experts_down_adjoint_fp32(spec, e, g_grad_e)

            def _exp_write(da: torch.Tensor, e_id: int = e) -> torch.Tensor:
                return _apply_post_ffn_gain_if_any(spec, _compute_experts_down_no_bias_fp32(spec, e_id, da))

            m_patched, w_errs = _apply_exp9a_swiglu_intervention_fp32(
                self.mode,
                g_live,
                u_live,
                g_self,
                u_self,
                act_name=spec.act_name,
                k=self.k,
                layer_idx=li,
                expert_id=e,
                q2pi_seed=self.q2pi_seed,
                q2pi_tr=q2pi_tr,
                rand_idx_cache=self.rand_idx_cache,
                v_vec=v_vec,
                write_fn=_exp_write if self.mode in self._WRITE_MATCHED_MODES else None,
            )
            if w_errs:
                self.write_norm_rel_errs.extend(w_errs)

            m_live = apply_activation_fp32(g_live, spec.act_name) * u_live
            delta_y = _compute_experts_down_no_bias_fp32(spec, e, m_patched - m_live) * w_vec
            delta_out.index_add_(0, b_t, delta_y)

        if self.use_delta_clamp:
            return recomp_unclamped, delta_out
        assert recomp_unclamped is not None
        return recomp_unclamped, recomp_unclamped + delta_out

    def _run_offline_audit_on_prefill(
        self,
        spec: LayerSpec,
        u_subj_fp32: torch.Tensor,
        swap_idx_subj: torch.Tensor | None,
    ) -> None:
        if self.offline_auditor is None or self.target_refs is None:
            return
        li = spec.layer_idx
        dev = u_subj_fp32.device
        b_sz = int(u_subj_fp32.shape[0])
        if not spec.is_moe:
            g_live, u_live = _compute_dense_gate_up_batch_fp32(spec, u_subj_fp32)
            g_self = torch.stack([r.dense_gate_by_layer[li] for r in self.target_refs], dim=0).to(
                device=dev, dtype=torch.float32
            )
            u_self = torch.stack([r.dense_up_by_layer[li] for r in self.target_refs], dim=0).to(
                device=dev, dtype=torch.float32
            )
            self.offline_auditor.update(li, g_live, u_live, g_self, u_self, act_name=spec.act_name)
            return

        assert swap_idx_subj is not None
        idx_cpu = swap_idx_subj.detach().cpu().tolist()
        by_e: dict[int, list[int]] = defaultdict(list)
        for b in range(b_sz):
            ref_g_map = self.target_refs[b].expert_gate_by_layer[li]
            for e in set(int(x) for x in idx_cpu[b]):
                if e in ref_g_map:
                    by_e[e].append(b)
        for e, b_rows in sorted(by_e.items()):
            b_t = torch.tensor(b_rows, dtype=torch.long, device=dev)
            g_live, u_live = _compute_experts_gate_up_batch_fp32(spec, e, u_subj_fp32.index_select(0, b_t))
            g_self = torch.stack([self.target_refs[b].expert_gate_by_layer[li][e] for b in b_rows], dim=0).to(
                device=dev, dtype=torch.float32
            )
            u_self = torch.stack([self.target_refs[b].expert_up_by_layer[li][e] for b in b_rows], dim=0).to(
                device=dev, dtype=torch.float32
            )
            self.offline_auditor.update(li, g_live, u_live, g_self, u_self, act_name=spec.act_name, expert_id=e)

    def attach(self) -> "CausalExp9aSwiGLUClampHook":
        if self._handles:
            raise RuntimeError("CausalExp9aSwiGLUClampHook already attached")
        self.reset()
        try:
            for l_idx in self.layers:
                spec = self.adapter.get_layer(l_idx)

                def _mk_mlp_pre(li: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if args and isinstance(args[0], torch.Tensor):
                            self._last_mlp_in[li] = args[0].detach()

                    return _pre

                self._handles.append(spec.mlp_block.register_forward_pre_hook(_mk_mlp_pre(l_idx)))

                if spec.is_moe and spec.experts_format == "fused_3d" and spec.experts is not None:
                    def _mk_exp_pre(li: int):
                        def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                            if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                                self._last_experts_cap[li] = (args[1].detach(), args[2].detach())

                        return _pre

                    self._handles.append(spec.experts.register_forward_pre_hook(_mk_exp_pre(l_idx)))

                if spec.is_moe and spec.router is not None:
                    def _mk_rtr_post(li: int):
                        def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                            self._last_router_cap[li] = _extract_router_tuple_parts(out)

                        return _post

                    self._handles.append(spec.router.register_forward_hook(_mk_rtr_post(l_idx)))

                def _mk_mlp_post(li: int, sp: LayerSpec):
                    def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                        u_in = self._last_mlp_in.pop(li, None)
                        exp_cap = self._last_experts_cap.pop(li, None)
                        rtr_cap = self._last_router_cap.pop(li, None)

                        is_tuple = isinstance(out, tuple)
                        hs_out = out[0] if is_tuple else out
                        if not isinstance(hs_out, torch.Tensor) or hs_out.ndim != 3:
                            raise RuntimeError(
                                f"CausalExp9aSwiGLUClampHook layer {li}: expected 3D Tensor from mlp_block, "
                                f"got {type(hs_out).__name__} with shape {getattr(hs_out, 'shape', None)}"
                            )

                        b_sz, seq_len, _ = hs_out.shape
                        if self.kv_cache_safe and seq_len == 1 and li in self._prefill_done:
                            return None

                        if u_in is None:
                            if inp and isinstance(inp[0], torch.Tensor):
                                u_in = inp[0].detach()
                            else:
                                raise RuntimeError(f"Layer {li}: failed to capture mlp_block input tensor")

                        b_idx = torch.arange(b_sz, device=hs_out.device)
                        u_3d = _reshape_token_tensor_to_3d(u_in, b_sz, seq_len)

                        pos_subj: torch.Tensor | None = None
                        if self.positions is not None:
                            pos_subj = _normalize_positions(self.positions, b_sz, seq_len, hs_out.device)
                            if pos_subj.ndim != 1:
                                raise ValueError(f"Expected 1 subj pos per batch item, got {pos_subj.shape}")

                        if self.ans_positions is not None:
                            pos_ans = _normalize_positions(self.ans_positions, b_sz, seq_len, hs_out.device)
                            if pos_ans.ndim != 1:
                                raise ValueError(f"Expected 1 ans pos per batch item, got {pos_ans.shape}")
                        else:
                            pos_ans = torch.full((b_sz,), seq_len - 1, dtype=torch.long, device=hs_out.device)

                        is_prefill = li not in self._prefill_done
                        need_subj = (pos_subj is not None) and (
                            (self.clamp_positions in ("subj", "subj_and_ans")) or is_prefill
                        )
                        need_ans = (self.clamp_positions in ("ans", "subj_and_ans")) or (is_prefill and sp.is_moe)

                        u_subj_fp32: torch.Tensor | None = None
                        swap_idx_subj: torch.Tensor | None = None
                        swap_w_subj: torch.Tensor | None = None
                        swap_top1_subj: torch.Tensor | None = None
                        if need_subj:
                            assert pos_subj is not None
                            u_subj_fp32 = u_3d[b_idx, pos_subj].float()
                            if sp.is_moe:
                                swap_idx_subj, swap_w_subj, swap_top1_subj = _resolve_live_routing_at_pos(
                                    sp, b_sz, seq_len, pos_subj, u_subj_fp32, exp_cap, rtr_cap
                                )

                        u_ans_fp32: torch.Tensor | None = None
                        swap_idx_ans: torch.Tensor | None = None
                        swap_w_ans: torch.Tensor | None = None
                        swap_top1_ans: torch.Tensor | None = None
                        if need_ans:
                            if need_subj and pos_subj is not None and torch.equal(pos_ans, pos_subj):
                                u_ans_fp32 = u_subj_fp32
                                swap_idx_ans = swap_idx_subj
                                swap_w_ans = swap_w_subj
                                swap_top1_ans = swap_top1_subj
                            else:
                                u_ans_fp32 = u_3d[b_idx, pos_ans].float()
                                if sp.is_moe:
                                    swap_idx_ans, swap_w_ans, swap_top1_ans = _resolve_live_routing_at_pos(
                                        sp, b_sz, seq_len, pos_ans, u_ans_fp32, exp_cap, rtr_cap
                                    )

                        if is_prefill:
                            if sp.is_moe:
                                if swap_idx_subj is not None and swap_w_subj is not None and swap_top1_subj is not None:
                                    self.observed_routing[li] = {
                                        "top_k_index": swap_idx_subj.detach().cpu(),
                                        "top_k_weights": swap_w_subj.detach().cpu(),
                                        "top1_index": swap_top1_subj.detach().cpu(),
                                    }
                                if swap_idx_ans is not None and swap_w_ans is not None and swap_top1_ans is not None:
                                    self.observed_routing_ans[li] = {
                                        "top_k_index": swap_idx_ans.detach().cpu(),
                                        "top_k_weights": swap_w_ans.detach().cpu(),
                                        "top1_index": swap_top1_ans.detach().cpu(),
                                    }
                            if self.mode == "observe_only" and self.offline_auditor is not None and u_subj_fp32 is not None:
                                self._run_offline_audit_on_prefill(sp, u_subj_fp32, swap_idx_subj)

                        self.fired_layers.add(li)
                        self._prefill_done.add(li)
                        if self.mode == "observe_only":
                            return None

                        assert self.target_refs is not None
                        hs_mod = hs_out.clone()
                        clamped_mask = torch.zeros((b_sz, seq_len), dtype=torch.bool, device=hs_out.device)
                        need_unclamped = self.record_layer_diffs or (not self.use_delta_clamp)

                        def _apply_slot(
                            row_b: torch.Tensor,
                            row_pos: torch.Tensor,
                            u_rows: torch.Tensor,
                            s_idx: torch.Tensor | None,
                            s_w: torch.Tensor | None,
                            slot_name: str,
                            slot_refs: Sequence[TargetSwiGLURef],
                        ) -> None:
                            if sp.is_moe:
                                assert s_idx is not None and s_w is not None
                                recomp_uncl, upd = self._eval_moe_slot_fp32(
                                    sp, u_rows, row_b, s_idx, s_w, slot_name, slot_refs, need_unclamped=need_unclamped
                                )
                            else:
                                recomp_uncl, upd = self._eval_dense_slot_fp32(
                                    sp, u_rows, row_b, slot_name, slot_refs, need_unclamped=need_unclamped
                                )

                            if self.record_layer_diffs and recomp_uncl is not None:
                                orig_p = hs_out[row_b, row_pos].detach().float()
                                raw_err = recomp_uncl - orig_p
                                abs_d = float(raw_err.abs().max().item())
                                rel_l2 = float(
                                    (
                                        torch.linalg.norm(raw_err, dim=-1)
                                        / torch.linalg.norm(orig_p, dim=-1).clamp_min(1e-8)
                                    ).max().item()
                                )
                                self.layer_max_abs_diffs[li] = max(self.layer_max_abs_diffs.get(li, 0.0), abs_d)
                                self.layer_max_rel_l2_errs[li] = max(self.layer_max_rel_l2_errs.get(li, 0.0), rel_l2)

                            if self.use_delta_clamp:
                                hs_mod[row_b, row_pos] = hs_out[row_b, row_pos] + upd.to(hs_out.dtype)
                            else:
                                hs_mod[row_b, row_pos] = upd.to(hs_out.dtype)

                        if self.clamp_positions in ("subj", "subj_and_ans"):
                            assert pos_subj is not None and u_subj_fp32 is not None
                            _apply_slot(b_idx, pos_subj, u_subj_fp32, swap_idx_subj, swap_w_subj, "subj", self.target_refs)
                            clamped_mask[b_idx, pos_subj] = True

                        if self.clamp_positions == "ans":
                            assert u_ans_fp32 is not None
                            _apply_slot(b_idx, pos_ans, u_ans_fp32, swap_idx_ans, swap_w_ans, "ans", self.target_refs)
                            clamped_mask[b_idx, pos_ans] = True
                        elif self.clamp_positions == "subj_and_ans":
                            assert pos_subj is not None and u_ans_fp32 is not None
                            distinct_b = torch.nonzero(pos_ans != pos_subj, as_tuple=False).reshape(-1)
                            if distinct_b.numel() > 0:
                                d_list = distinct_b.detach().cpu().tolist()
                                pos_ans_d = pos_ans.index_select(0, distinct_b)
                                _apply_slot(
                                    distinct_b,
                                    pos_ans_d,
                                    u_ans_fp32.index_select(0, distinct_b),
                                    swap_idx_ans.index_select(0, distinct_b) if swap_idx_ans is not None else None,
                                    swap_w_ans.index_select(0, distinct_b) if swap_w_ans is not None else None,
                                    "ans",
                                    [self.target_refs[b] for b in d_list],
                                )
                                clamped_mask[distinct_b, pos_ans_d] = True

                        if self.record_layer_diffs:
                            off_mask = ~clamped_mask
                            off_drift = (
                                float((hs_mod[off_mask] - hs_out[off_mask]).abs().max().item())
                                if bool(off_mask.any().item())
                                else 0.0
                            )
                            self.layer_max_off_pos_drifts[li] = max(self.layer_max_off_pos_drifts.get(li, 0.0), off_drift)
                            self.max_off_pos_drift = max(self.max_off_pos_drift, off_drift)

                        return (hs_mod, *out[1:]) if is_tuple else hs_mod

                    return _post

                self._handles.append(spec.mlp_block.register_forward_hook(_mk_mlp_post(l_idx, spec)))
        except Exception:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._last_mlp_in.clear()
        self._last_experts_cap.clear()
        self._last_router_cap.clear()

    def __enter__(self) -> "CausalExp9aSwiGLUClampHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 5. Simultaneous Multi-Layer 1-Backward J-Lens Extractor (Block B)
# ---------------------------------------------------------------------------


def extract_jlens_band_grads(
    adapter: ModelAdapter,
    tokenizer: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    *,
    l_B: int,
    band_layers: Sequence[int],
    z_swap_all: torch.Tensor,
    target_refs_by_id: Mapping[str, TargetSwiGLURef],
    primary_k: int,
    device: torch.device,
    q2pi_seed: int = 0,
    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Compute exact 1-backward gradients `g_grad_l` at ALL `band_layers` simultaneously via ONE G00 backward/pair.

    Freezes all model weights (`requires_grad=False`) and inserts zero-valued residual probes `eps_y_l`
    (`[1, d_model]`, `requires_grad=True`) at `p_subj` for every `l in band_layers`. Stores compact
    `g_grad_by_layer[l]` (`[n_pairs, d_model]` fp32 CPU) so peak memory stays tiny even on 30B MoE
    while supporting exact `v_l = W_down^T @ g_grad_l` (Dense) and `v_e = w_e * W_down_e^T @ g_grad_l` (MoE).
    """
    b_layers = [int(l) for l in band_layers]
    n_pairs = len(pairs)
    if n_pairs == 0 or not b_layers:
        return {}, {"applicable": False, "n_pairs": n_pairs, "band_layers": b_layers}

    d_model = int(adapter.d_model)
    first_spec = adapter.get_layer(b_layers[0])
    is_moe = bool(first_spec.is_moe)
    d_fiber = int(first_spec.d_exp if is_moe else first_spec.d_act)
    k_eff = max(1, min(int(primary_k), d_fiber - 1))
    q_cache = q2pi_cache if q2pi_cache is not None else {}

    g_grad_by_layer: dict[int, torch.Tensor] = {
        li: torch.zeros((n_pairs, d_model), dtype=torch.float32) for li in b_layers
    }

    per_l_acc: dict[int, dict[str, list[float]]] = {
        li: {
            "grad_norm": [],
            "rho_dv": [],
            "nat_jlens_pos_share": [],
            "nat_fwd_def_jlens_share": [],
            "rot_jlens_pos_share": [],
            "idx_jaccard": [],
        }
        for li in b_layers
    }
    all_finite = True
    any_zero_grad = False

    prev_req = [p.requires_grad for p in adapter.model.parameters()]
    for p in adapter.model.parameters():
        p.requires_grad_(False)
    was_training = adapter.model.training
    adapter.model.eval()

    try:
        for i, (host_f, target_f) in enumerate(pairs):
            prompt, span = host_f.get_prompt_and_span("T0")
            p_subj = locate_subject_last_token(tokenizer, prompt, host_f.subj, char_span=span)
            ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
            gold0 = _resolve_target_gold_ids(tokenizer, prompt, target_f.obj)[0]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            tgt_ref = target_refs_by_id[target_f.fact_id]

            cap_u: dict[int, torch.Tensor] = {}
            cap_exp: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            cap_rtr: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
            cap_eps: dict[int, torch.Tensor] = {}
            seq_len_box = [len(ids)]
            handles: list[Any] = []

            try:
                for li in b_layers:
                    sp = adapter.get_layer(li)

                    def _mk_pre(l_i: int):
                        def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                            if args and isinstance(args[0], torch.Tensor):
                                cap_u[l_i] = args[0].detach()

                        return _pre

                    handles.append(sp.mlp_block.register_forward_pre_hook(_mk_pre(li)))

                    if sp.is_moe and sp.experts_format == "fused_3d" and sp.experts is not None:
                        def _mk_epre(l_i: int):
                            def _epre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                                if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                                    cap_exp[l_i] = (args[1].detach(), args[2].detach())

                            return _epre

                        handles.append(sp.experts.register_forward_pre_hook(_mk_epre(li)))

                    if sp.is_moe and sp.router is not None:
                        def _mk_rpost(l_i: int):
                            def _rpost(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
                                cap_rtr[l_i] = _extract_router_tuple_parts(out_a)

                            return _rpost

                        handles.append(sp.router.register_forward_hook(_mk_rpost(li)))

                    def _mk_post(l_i: int):
                        def _post(mod: nn.Module, inp_a: Any, out_a: Any) -> Any:
                            is_tup = isinstance(out_a, tuple)
                            hs = out_a[0] if is_tup else out_a
                            seq_l = int(hs.shape[1])
                            seq_len_box[0] = seq_l
                            eps_y = torch.zeros(
                                (1, int(hs.shape[-1])), device=hs.device, dtype=hs.dtype, requires_grad=True
                            )
                            cap_eps[l_i] = eps_y
                            one_hot = torch.zeros((1, seq_l, 1), device=hs.device, dtype=hs.dtype)
                            one_hot[0, p_subj, 0] = 1.0
                            hs_mod = hs + one_hot * eps_y.unsqueeze(1)
                            return (hs_mod, *out_a[1:]) if is_tup else hs_mod

                        return _post

                    handles.append(sp.mlp_block.register_forward_hook(_mk_post(li)))

                with ResidualKeySwapHook(
                    adapter,
                    layer_idx=l_B,
                    z_hat_B=z_swap_all[i : i + 1].to(device=device, dtype=torch.float32),
                    positions=[p_subj],
                    site="layer_output",
                    kv_cache_safe=False,
                ):
                    with torch.enable_grad():
                        out = _call_model_forward(adapter.model, inp, use_cache=False)
                        logits_last = (out.logits if hasattr(out, "logits") else out[0])[0, -1, :].float()
                        logp_g0 = F.log_softmax(logits_last, dim=-1)[gold0]
                        eps_list = [cap_eps[li] for li in b_layers]
                        grads = torch.autograd.grad(logp_g0, eps_list, retain_graph=False, create_graph=False)
            finally:
                for h in reversed(handles):
                    h.remove()

            with torch.no_grad():
                seq_l = seq_len_box[0]
                for li, g_raw in zip(b_layers, grads):
                    sp = adapter.get_layer(li)
                    g_vec = g_raw.squeeze(0).detach().float()  # [d_model]
                    gnorm = float(torch.linalg.norm(g_vec).item())
                    if not (bool(torch.isfinite(g_vec).all().item()) and math.isfinite(gnorm)):
                        all_finite = False
                    if gnorm <= 0.0:
                        any_zero_grad = True
                    g_grad_by_layer[li][i] = g_vec.cpu()
                    per_l_acc[li]["grad_norm"].append(gnorm)

                    u_3d = _reshape_token_tensor_to_3d(cap_u[li], 1, seq_l)
                    u_p = u_3d[0, p_subj].unsqueeze(0).float()

                    def _audit_dv(d_vec: torch.Tensor, v_vec: torch.Tensor, expert_id: int | None = None) -> None:
                        dn = float(torch.linalg.norm(d_vec).item())
                        vn = float(torch.linalg.norm(v_vec).item())
                        if dn <= 1e-12 or vn <= 1e-12:
                            return
                        per_l_acc[li]["rho_dv"].append(float((d_vec @ v_vec).item() / (dn * vn)))
                        tr = _get_cached_q2pi(
                            q_cache,
                            tag="exp7_q2pi_exp" if is_moe else "exp7_q2pi_dense",
                            layer_idx=li,
                            d_act=int(d_vec.shape[0]),
                            seed=q2pi_seed,
                            device=d_vec.device,
                            expert_id=expert_id if is_moe else None,
                        )
                        d_rot = tr.forward(d_vec.unsqueeze(0)).squeeze(0)
                        v_rot = tr.forward(v_vec.unsqueeze(0)).squeeze(0)
                        a_nat = d_vec * v_vec
                        a_rot = d_rot * v_rot
                        pos_nat = float(a_nat.clamp_min(0.0).sum().item())
                        pos_rot = float(a_rot.clamp_min(0.0).sum().item())
                        if pos_nat <= 1e-12 or pos_rot <= 1e-12:
                            return
                        j_nat = torch.topk(a_nat, k=k_eff, largest=True, sorted=False).indices
                        f_nat = torch.topk(d_vec.abs(), k=k_eff, largest=True, sorted=False).indices
                        j_rot = torch.topk(a_rot, k=k_eff, largest=True, sorted=False).indices
                        s_j = set(j_nat.detach().cpu().tolist())
                        s_f = set(f_nat.detach().cpu().tolist())
                        per_l_acc[li]["idx_jaccard"].append(float(len(s_j & s_f) / max(1, len(s_j | s_f))))
                        per_l_acc[li]["nat_jlens_pos_share"].append(float(a_nat[j_nat].clamp_min(0.0).sum().item() / pos_nat))
                        per_l_acc[li]["nat_fwd_def_jlens_share"].append(float(a_nat[f_nat].sum().item() / pos_nat))
                        per_l_acc[li]["rot_jlens_pos_share"].append(float(a_rot[j_rot].clamp_min(0.0).sum().item() / pos_rot))

                    if not sp.is_moe:
                        g_l, u_l = _compute_dense_gate_up_batch_fp32(sp, u_p)
                        m_l = apply_activation_fp32(g_l[0], sp.act_name) * u_l[0]
                        g_s = tgt_ref.dense_gate_by_layer[li].to(device=device, dtype=torch.float32)
                        u_s = tgt_ref.dense_up_by_layer[li].to(device=device, dtype=torch.float32)
                        m_s = apply_activation_fp32(g_s, sp.act_name) * u_s
                        v_v = _compute_dense_down_adjoint_fp32(sp, g_vec.unsqueeze(0)).squeeze(0)
                        _audit_dv(m_s - m_l, v_v)
                    else:
                        pos_t = torch.tensor([p_subj], dtype=torch.long, device=device)
                        idx_p, w_p, _ = _resolve_live_routing_at_pos(
                            sp, 1, seq_l, pos_t, u_p, cap_exp.get(li), cap_rtr.get(li)
                        )
                        ref_g_map = tgt_ref.expert_gate_by_layer[li]
                        ref_u_map = tgt_ref.expert_up_by_layer[li]
                        for e_id, w_val in zip(idx_p[0].cpu().tolist(), w_p[0].cpu().tolist()):
                            ei = int(e_id)
                            if ei not in ref_g_map:
                                continue
                            g_l, u_l = _compute_experts_gate_up_batch_fp32(sp, ei, u_p)
                            m_l = apply_activation_fp32(g_l[0], sp.act_name) * u_l[0]
                            g_s = ref_g_map[ei].to(device=device, dtype=torch.float32)
                            u_s = ref_u_map[ei].to(device=device, dtype=torch.float32)
                            m_s = apply_activation_fp32(g_s, sp.act_name) * u_s
                            v_e = float(w_val) * _compute_experts_down_adjoint_fp32(sp, ei, g_vec.unsqueeze(0)).squeeze(0)
                            _audit_dv(m_s - m_l, v_e, expert_id=ei)

            del out, logits_last, logp_g0, eps_list, grads, cap_u, cap_exp, cap_rtr, cap_eps
            if (i + 1) == n_pairs or (i + 1) % 64 == 0:
                print(f"  [EXP-9A J-Lens band {b_layers[0]}..{b_layers[-1]}] extracted {i + 1}/{n_pairs} pairs")
    finally:
        for p, req in zip(adapter.model.parameters(), prev_req):
            p.requires_grad_(req)
        if was_training:
            adapter.model.train()

    per_layer_out: dict[str, Any] = {}
    for li in b_layers:
        a = per_l_acc[li]
        rho_m = float(np.mean(a["rho_dv"])) if a["rho_dv"] else 0.0
        per_layer_out[str(li)] = {
            "layer_idx": li,
            "grad_norm_mean": float(np.mean(a["grad_norm"])) if a["grad_norm"] else 0.0,
            "grad_norm_min": float(np.min(a["grad_norm"])) if a["grad_norm"] else 0.0,
            "n_fiber_instances": len(a["rho_dv"]),
            "mean_rho_dv": rho_m,
            "craig_bessel_E_pos_theory": lemma3b_craig_bessel_expected_pos(rho_m),
            "nat_jlens_pos_share_mean": float(np.mean(a["nat_jlens_pos_share"])) if a["nat_jlens_pos_share"] else None,
            "nat_fwd_def_jlens_share_mean": (
                float(np.mean(a["nat_fwd_def_jlens_share"])) if a["nat_fwd_def_jlens_share"] else None
            ),
            "rot_jlens_pos_share_mean": float(np.mean(a["rot_jlens_pos_share"])) if a["rot_jlens_pos_share"] else None,
            "idx_jaccard_jlens_vs_fwd_def_mean": float(np.mean(a["idx_jaccard"])) if a["idx_jaccard"] else None,
            "lemma3a_chi_tail_f_E": lemma3a_chi_tail_energy(k_eff, d_fiber),
        }

    diag = {
        "applicable": True,
        "band_layers": b_layers,
        "n_pairs": n_pairs,
        "primary_k": k_eff,
        "is_moe": is_moe,
        "d_fiber": d_fiber,
        "all_finite_nonzero": bool(all_finite and not any_zero_grad),
        "all_finite": bool(all_finite),
        "any_zero_grad": bool(any_zero_grad),
        "per_layer": per_layer_out,
    }
    return g_grad_by_layer, diag


# ---------------------------------------------------------------------------
# 6. Hardened Fail-Fast `G_EXP9A_PARITY` Gate
# ---------------------------------------------------------------------------


def _apply_strict_monotone_gate_transform(ref: TargetSwiGLURef, layer_idx: int) -> TargetSwiGLURef:
    """Strictly monotone sign- & rank-preserving transform on `g_self`: alters EVERY amplitude."""

    def _tr(t: torch.Tensor) -> torch.Tensor:
        sgn = torch.where(t >= 0.0, torch.ones_like(t), -torch.ones_like(t))
        return sgn * (t.abs().pow(1.6) * 2.7 + 0.05)

    out = TargetSwiGLURef(is_moe=ref.is_moe)
    if not ref.is_moe:
        out.dense_gate_by_layer[layer_idx] = _tr(ref.dense_gate_by_layer[layer_idx])
        out.dense_up_by_layer[layer_idx] = ref.dense_up_by_layer[layer_idx].clone()
        return out
    out.top_idx_by_layer[layer_idx] = ref.top_idx_by_layer[layer_idx].clone()
    out.top_w_by_layer[layer_idx] = ref.top_w_by_layer[layer_idx].clone()
    out.top1_by_layer[layer_idx] = ref.top1_by_layer[layer_idx]
    out.expert_gate_by_layer[layer_idx] = {e: _tr(t) for e, t in ref.expert_gate_by_layer[layer_idx].items()}
    out.expert_up_by_layer[layer_idx] = {e: t.clone() for e, t in ref.expert_up_by_layer[layer_idx].items()}
    return out


def run_g_exp9a_parity_check(
    adapter: ModelAdapter,
    tokenizer: Any,
    test_facts: Sequence[FactRecord],
    *,
    l_B: int,
    post_layers: Sequence[int],
    band_layers: Sequence[int],
    device: torch.device,
    primary_k: int = 8,
    n_prompts: int = 3,
    check_dual_pos: bool = True,
) -> dict[str, Any]:
    """Fail-fast `G_EXP9A_PARITY` gate verifying EVERY Wave v8 EXP-9A mathematical & engineering invariant."""
    post_layers_l = [int(l) for l in post_layers]
    band_layers_l = [int(l) for l in band_layers]
    if not post_layers_l:
        raise RuntimeError("G_EXP9A_PARITY requires non-empty post_layers")
    expected_layer_set = set(post_layers_l)
    l0_spec = adapter.get_layer(post_layers_l[0])
    is_moe = bool(l0_spec.is_moe)
    d_fiber = int(l0_spec.d_exp if is_moe else l0_spec.d_act)
    k_chk = max(1, min(int(primary_k), max(1, d_fiber // 2)))

    sample_facts = list(test_facts[: max(1, min(int(n_prompts), len(test_facts)))])
    prompt_ids_list: list[list[int]] = []
    subj_pos_list: list[int] = []
    ans_pos_list: list[int] = []
    for f in sample_facts:
        pr, sp = f.get_prompt_and_span("T0")
        p_subj = locate_subject_last_token(tokenizer, pr, f.subj, char_span=sp)
        ids = list(tokenizer(pr, add_special_tokens=True)["input_ids"])
        prompt_ids_list.append(ids)
        subj_pos_list.append(p_subj)
        ans_pos_list.append(len(ids) - 1)

    model = adapter.model
    model_dtype = next(model.parameters()).dtype
    is_fp32 = model_dtype == torch.float32
    delta_logit_tol = 1e-4 if is_fp32 else 1e-3
    raw_rel_l2_tol = 1e-4 if is_fp32 else 2e-2
    raw_mean_logit_tol = 1e-4 if is_fp32 else max(5e-2, 3e-3 * len(post_layers_l))
    write_err_tol = 1e-5
    tel_tol = 1e-5 if is_fp32 else 1e-3

    with torch.no_grad():
        self_refs = capture_swiglu_targets_for_prompts(
            adapter,
            prompt_ids_list,
            subj_pos_list,
            post_layers_l,
            batch_size=1,
            device=device,
            capture_ans=True,
        )

        # Unhooked baselines for B=1 and B=2
        base_logits_list: list[torch.Tensor] = []
        for ids in prompt_ids_list:
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = _call_model_forward(model, inp, use_cache=False)
            base_logits_list.append((out.logits if hasattr(out, "logits") else out[0])[:, -1, :].detach().float().cpu())

        b2_inp = torch.tensor([prompt_ids_list[0], prompt_ids_list[0]], dtype=torch.long, device=device)
        out_b2_base = _call_model_forward(model, b2_inp, use_cache=False)
        base_logits_b2 = (out_b2_base.logits if hasattr(out_b2_base, "logits") else out_b2_base[0])[:, -1, :].detach().float().cpu()

        # (1) observe_only == 0.0
        obs_max_abs = 0.0
        for i, ids in enumerate(prompt_ids_list):
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with CausalExp9aSwiGLUClampHook(
                adapter, post_layers_l, mode="observe_only", positions=[subj_pos_list[i]], kv_cache_safe=False
            ) as hk_obs:
                out_o = _call_model_forward(model, inp, use_cache=False)
                lg_o = (out_o.logits if hasattr(out_o, "logits") else out_o[0])[:, -1, :].detach().float().cpu()
                if hk_obs.fired_layers != expected_layer_set:
                    raise RuntimeError(f"[G_EXP9A_PARITY] observe_only fired={sorted(hk_obs.fired_layers)}")
            obs_max_abs = max(obs_max_abs, float((lg_o - base_logits_list[i]).abs().max().item()))
        observe_only_ok = bool(obs_max_abs == 0.0)

        # (2) Self-clamp delta parity across ALL identity-preserving modes
        dummy_grads_b1 = {li: torch.ones((1, adapter.d_model), dtype=torch.float32) for li in post_layers_l}
        check_modes = [
            "swiglu_both",
            "swiglu_gate_only",
            "swiglu_up_only",
            "swiglu_up_only_norm_matched",
            "gate_sign_only",
            "gate_topk_sign_only",
            "gate_topk_mag_only",
            "gate_topk_abs_full",
            "sparse_nat_def",
            "sparse_q2pi_exp_write",
            "sparse_rand_write_matched",
            "sparse_jlens_nat",
            "sparse_jlens_q2pi_write",
        ]
        if is_moe:
            check_modes.extend(["oracle_router_only", "oracle_both"])

        mode_reports: dict[str, Any] = {}
        worst_delta = 0.0
        worst_layer_rel_l2 = 0.0
        all_layers_fired = True

        for mode in check_modes:
            m_max_abs = 0.0
            m_rel_l2 = 0.0
            for i, ids in enumerate(prompt_ids_list):
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                with CausalExp9aSwiGLUClampHook(
                    adapter,
                    post_layers_l,
                    mode=mode,
                    positions=[subj_pos_list[i]],
                    target_refs=[self_refs[i]],
                    clamp_positions="subj",
                    k=k_chk,
                    jlens_grads_by_layer=dummy_grads_b1 if mode in CausalExp9aSwiGLUClampHook._JLENS_MODES else None,
                    kv_cache_safe=False,
                    use_delta_clamp=True,
                    record_layer_diffs=True,
                ) as hk:
                    out_m = _call_model_forward(model, inp, use_cache=False)
                    lg_m = (out_m.logits if hasattr(out_m, "logits") else out_m[0])[:, -1, :].detach().float().cpu()
                    if hk.fired_layers != expected_layer_set:
                        all_layers_fired = False
                    if hk.layer_max_rel_l2_errs:
                        m_rel_l2 = max(m_rel_l2, max(hk.layer_max_rel_l2_errs.values()))
                m_max_abs = max(m_max_abs, float((lg_m - base_logits_list[i]).abs().max().item()))
            worst_delta = max(worst_delta, m_max_abs)
            worst_layer_rel_l2 = max(worst_layer_rel_l2, m_rel_l2)
            mode_reports[mode] = {"max_abs_logit_diff": m_max_abs, "max_layer_raw_recomp_rel_l2_err": m_rel_l2}

        # (3) B=2 self-clamp check strictly against B=2 unhooked baseline
        self_refs_b2 = capture_swiglu_targets_for_prompts(
            adapter,
            [prompt_ids_list[0], prompt_ids_list[0]],
            [subj_pos_list[0], subj_pos_list[0]],
            post_layers_l,
            batch_size=2,
            device=device,
            capture_ans=True,
        )
        b2_mode = "oracle_both" if is_moe else "swiglu_both"
        with CausalExp9aSwiGLUClampHook(
            adapter,
            post_layers_l,
            mode=b2_mode,
            positions=[subj_pos_list[0], subj_pos_list[0]],
            target_refs=self_refs_b2,
            clamp_positions="subj",
            kv_cache_safe=False,
            use_delta_clamp=True,
        ) as hk_b2:
            out_b2 = _call_model_forward(model, b2_inp, use_cache=False)
            lg_b2 = (out_b2.logits if hasattr(out_b2, "logits") else out_b2[0])[:, -1, :].detach().float().cpu()
            all_layers_fired = all_layers_fired and (hk_b2.fired_layers == expected_layer_set)
        b2_diff = float((lg_b2 - base_logits_b2).abs().max().item())
        worst_delta = max(worst_delta, b2_diff)

        # Raw recomputation end-to-end check
        raw_max_abs = 0.0
        raw_mean_vals: list[float] = []
        raw_top1_hits = 0
        for i, ids in enumerate(prompt_ids_list):
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with CausalExp9aSwiGLUClampHook(
                adapter,
                post_layers_l,
                mode=b2_mode,
                positions=[subj_pos_list[i]],
                target_refs=[self_refs[i]],
                clamp_positions="subj",
                kv_cache_safe=False,
                use_delta_clamp=False,
            ):
                out_r = _call_model_forward(model, inp, use_cache=False)
                lg_r = (out_r.logits if hasattr(out_r, "logits") else out_r[0])[:, -1, :].detach().float().cpu()
            dv = (lg_r - base_logits_list[i]).abs()
            raw_max_abs = max(raw_max_abs, float(dv.max().item()))
            raw_mean_vals.append(float(dv.mean().item()))
            if int(lg_r.argmax(dim=-1).item()) == int(base_logits_list[i].argmax(dim=-1).item()):
                raw_top1_hits += 1
        raw_mean_abs = float(np.mean(raw_mean_vals))
        raw_top1_rate = float(raw_top1_hits / len(prompt_ids_list))

        first_l = post_layers_l[0]
        first_spec = adapter.get_layer(first_l)
        inp0 = torch.tensor([prompt_ids_list[0]], dtype=torch.long, device=device)
        p_s0 = subj_pos_list[0]
        p_a0 = ans_pos_list[0]

        def _capture_first_l_out(
            hook_kwargs: dict[str, Any] | None = None,
        ) -> tuple[torch.Tensor, CausalExp9aSwiGLUClampHook | None]:
            buf: dict[str, torch.Tensor] = {}

            def _obs(m: nn.Module, i_a: Any, o_a: Any) -> None:
                buf["val"] = (o_a[0] if isinstance(o_a, tuple) else o_a).detach().clone()

            if hook_kwargs is None:
                h = first_spec.mlp_block.register_forward_hook(_obs)
                try:
                    _call_model_forward(model, inp0, use_cache=False)
                finally:
                    h.remove()
                return buf["val"], None
            with CausalExp9aSwiGLUClampHook(adapter, [first_l], **hook_kwargs) as hk_loc:
                h = first_spec.mlp_block.register_forward_hook(_obs)
                try:
                    _call_model_forward(model, inp0, use_cache=False)
                finally:
                    h.remove()
                return buf["val"], hk_loc

        orig_l0, _ = _capture_first_l_out(None)
        pert_ref0 = _make_perturbed_ref(self_refs[0], first_l)

        # (4) Exact 0.0 off-position drift on external non-zero perturbation
        mod_l0, hk_ext = _capture_first_l_out(
            {
                "mode": "swiglu_both",
                "positions": [p_s0],
                "target_refs": [pert_ref0],
                "clamp_positions": "subj",
                "kv_cache_safe": False,
                "use_delta_clamp": True,
                "record_layer_diffs": True,
            }
        )
        assert hk_ext is not None
        seq_t = int(orig_l0.shape[1])
        off_idxs = [t for t in range(seq_t) if t != p_s0]
        ext_off_drift = float((mod_l0[0, off_idxs] - orig_l0[0, off_idxs]).abs().max().item()) if off_idxs else 0.0
        ext_pos_delta = float((mod_l0[0, p_s0] - orig_l0[0, p_s0]).abs().max().item())
        off_pos_ok = bool(ext_off_drift == 0.0 and hk_ext.max_off_pos_drift == 0.0 and ext_pos_delta > 0.0)

        # (5) Monotone positive gate-transform invariance (0.0 diff) on ALL 4 amplitude-free gate modes!
        mono_ref0 = _apply_strict_monotone_gate_transform(pert_ref0, first_l)
        mono_diffs: dict[str, float] = {}
        for m_mode in ("gate_sign_only", "gate_full_flat_rms", "gate_topk_sign_only", "gate_topk_bin"):
            oa, _ = _capture_first_l_out(
                {"mode": m_mode, "positions": [p_s0], "target_refs": [pert_ref0], "k": k_chk, "kv_cache_safe": False}
            )
            ob, _ = _capture_first_l_out(
                {"mode": m_mode, "positions": [p_s0], "target_refs": [mono_ref0], "k": k_chk, "kv_cache_safe": False}
            )
            mono_diffs[m_mode] = float((oa - ob).abs().max().item())
        monotone_inv_ok = all(v == 0.0 for v in mono_diffs.values())

        # Algebraic boundary checks on S_k modes
        out_g10, _ = _capture_first_l_out(
            {"mode": "swiglu_gate_only", "positions": [p_s0], "target_refs": [pert_ref0], "kv_cache_safe": False}
        )
        out_gsign, _ = _capture_first_l_out(
            {"mode": "gate_sign_only", "positions": [p_s0], "target_refs": [pert_ref0], "kv_cache_safe": False}
        )
        out_abs_kD, _ = _capture_first_l_out(
            {"mode": "gate_topk_abs_full", "positions": [p_s0], "target_refs": [pert_ref0], "k": d_fiber, "kv_cache_safe": False}
        )
        out_abs_k0, _ = _capture_first_l_out(
            {"mode": "gate_topk_abs_full", "positions": [p_s0], "target_refs": [pert_ref0], "k": 0, "kv_cache_safe": False}
        )
        out_tsign_kD, _ = _capture_first_l_out(
            {"mode": "gate_topk_sign_only", "positions": [p_s0], "target_refs": [pert_ref0], "k": d_fiber, "kv_cache_safe": False}
        )
        out_tsign_k0, _ = _capture_first_l_out(
            {"mode": "gate_topk_sign_only", "positions": [p_s0], "target_refs": [pert_ref0], "k": 0, "kv_cache_safe": False}
        )
        out_tmag_k0, _ = _capture_first_l_out(
            {"mode": "gate_topk_mag_only", "positions": [p_s0], "target_refs": [pert_ref0], "k": 0, "kv_cache_safe": False}
        )
        alg_checks = {
            "topk_abs_kD_vs_G10": float((out_abs_kD - out_g10).abs().max().item()),
            "topk_abs_k0_vs_G00": float((out_abs_k0 - orig_l0).abs().max().item()),
            "topk_sign_kD_vs_G10_sign_only": float((out_tsign_kD - out_gsign).abs().max().item()),
            "topk_sign_k0_vs_G00": float((out_tsign_k0 - orig_l0).abs().max().item()),
            "topk_mag_k0_vs_G00": float((out_tmag_k0 - orig_l0).abs().max().item()),
        }
        algebraic_ok = bool(
            alg_checks["topk_abs_kD_vs_G10"] <= tel_tol
            and alg_checks["topk_abs_k0_vs_G00"] == 0.0
            and alg_checks["topk_sign_kD_vs_G10_sign_only"] <= tel_tol
            and alg_checks["topk_sign_k0_vs_G00"] == 0.0
            and alg_checks["topk_mag_k0_vs_G00"] == 0.0
        )

    # (6) Simultaneous multi-layer J-Lens backward gradient check (outside no_grad!)
    jlens_gate_report: dict[str, Any] = {"applicable": len(band_layers_l) > 0, "passed": True}
    jlens_grad_first_l: torch.Tensor | None = None
    if band_layers_l:
        pair0 = [(sample_facts[0], sample_facts[min(1, len(sample_facts) - 1)])]
        tgt_id0 = pair0[0][1].fact_id
        tgt_ref0 = self_refs[min(1, len(self_refs) - 1)]
        z_probe = torch.zeros((1, adapter.d_model), dtype=torch.float32)
        g_band, j_diag = extract_jlens_band_grads(
            adapter,
            tokenizer,
            pair0,
            l_B=l_B,
            band_layers=band_layers_l,
            z_swap_all=z_probe,
            target_refs_by_id={tgt_id0: tgt_ref0},
            primary_k=k_chk,
            device=device,
        )
        # Cross-check simultaneous multi-layer grad against single-layer grad at band_layers[0]
        g_single, _ = extract_jlens_band_grads(
            adapter,
            tokenizer,
            pair0,
            l_B=l_B,
            band_layers=[band_layers_l[0]],
            z_swap_all=z_probe,
            target_refs_by_id={tgt_id0: tgt_ref0},
            primary_k=k_chk,
            device=device,
        )
        sim_vs_single_diff = float((g_band[band_layers_l[0]] - g_single[band_layers_l[0]]).abs().max().item())
        no_leftover_param_grads = all(p.grad is None for p in model.parameters())
        layer_norms = {str(li): float(torch.linalg.norm(g_band[li]).item()) for li in band_layers_l}
        all_pos_finite = all(
            bool(torch.isfinite(g_band[li]).all().item()) and layer_norms[str(li)] > 0.0 for li in band_layers_l
        )
        jlens_tol = 1e-5 if is_fp32 else 1e-3
        jlens_passed = bool(all_pos_finite and no_leftover_param_grads and sim_vs_single_diff <= jlens_tol)
        jlens_grad_first_l = g_band[band_layers_l[0]]
        jlens_gate_report = {
            "applicable": True,
            "passed": jlens_passed,
            "band_layers": band_layers_l,
            "all_finite_nonzero": all_pos_finite,
            "no_leftover_param_grads": no_leftover_param_grads,
            "sim_vs_single_max_abs_diff": sim_vs_single_diff,
            "layer_grad_norms": layer_norms,
        }

    with torch.no_grad():
        # (7) fp32 write-norm matching (< 1e-5) for ALL write-matched modes
        we_modes: list[tuple[str, dict[str, Any]]] = [
            ("G01_norm_matched", {"mode": "swiglu_up_only_norm_matched"}),
            ("S_q2pi_exp_write_k", {"mode": "sparse_q2pi_exp_write", "k": k_chk}),
            ("S_rand_write_matched_k", {"mode": "sparse_rand_write_matched", "k": k_chk}),
        ]
        if jlens_grad_first_l is not None:
            we_modes.append(
                (
                    "S_q2pi_band_jlens_write_k",
                    {
                        "mode": "sparse_jlens_q2pi_write",
                        "k": k_chk,
                        "jlens_grads_by_layer": {first_l: jlens_grad_first_l},
                    },
                )
            )

        write_parity_by_mode: dict[str, Any] = {}
        write_energy_ok = True
        for label, extra_kw in we_modes:
            kw = {
                "positions": [p_s0],
                "target_refs": [pert_ref0],
                "clamp_positions": "subj",
                "kv_cache_safe": False,
                "use_delta_clamp": True,
                **extra_kw,
            }
            _, hk_w = _capture_first_l_out(kw)
            assert hk_w is not None
            errs = hk_w.write_norm_rel_errs
            mx = float(max(errs)) if errs else float("inf")
            ok_m = bool(len(errs) > 0 and mx < write_err_tol)
            write_energy_ok = write_energy_ok and ok_m
            write_parity_by_mode[label] = {
                "n_checked": len(errs),
                "max_rel_err_fp32": mx,
                "tol": write_err_tol,
                "passed": ok_m,
            }

        # (8) KV-cache greedy equivalence check
        supports_kv_cache = False
        kv_parity_max_diff: float | None = None

        def _run_kv_parity_clamp(clamp_pos_arg: str) -> tuple[bool, float]:
            toks_u: list[int] = []
            lg_u_last: torch.Tensor | None = None
            cur_u = inp0.clone()
            with CausalExp9aSwiGLUClampHook(
                adapter,
                post_layers_l,
                mode=b2_mode,
                positions=[p_s0],
                ans_positions=[p_a0],
                clamp_positions=clamp_pos_arg,
                target_refs=[self_refs[0]],
                kv_cache_safe=False,
                use_delta_clamp=True,
            ):
                for _step in range(3):
                    ou = _call_model_forward(model, cur_u, use_cache=False)
                    lu = ou.logits[:, -1, :].detach().float().cpu()
                    nt = int(lu.argmax(dim=-1).item())
                    toks_u.append(nt)
                    lg_u_last = lu
                    cur_u = torch.cat([cur_u, torch.tensor([[nt]], dtype=torch.long, device=device)], dim=-1)

            toks_c: list[int] = []
            lg_c_last: torch.Tensor | None = None
            with CausalExp9aSwiGLUClampHook(
                adapter,
                post_layers_l,
                mode=b2_mode,
                positions=[p_s0],
                ans_positions=[p_a0],
                clamp_positions=clamp_pos_arg,
                target_refs=[self_refs[0]],
                kv_cache_safe=True,
                use_delta_clamp=True,
            ):
                oc = _call_model_forward(model, inp0, use_cache=True)
                past_kv = oc.past_key_values
                for _step in range(3):
                    lc = oc.logits[:, -1, :].detach().float().cpu()
                    nt = int(lc.argmax(dim=-1).item())
                    toks_c.append(nt)
                    lg_c_last = lc
                    if _step < 2:
                        oc = _call_model_forward(
                            model,
                            torch.tensor([[nt]], dtype=torch.long, device=device),
                            use_cache=True,
                            past_key_values=past_kv,
                        )
                        past_kv = oc.past_key_values
            assert lg_u_last is not None and lg_c_last is not None
            diff_v = float((lg_c_last - lg_u_last).abs().max().item())
            kv_tol = 1e-4 if is_fp32 else 1e-1
            return bool(toks_c == toks_u and diff_v < kv_tol), diff_v

        if _model_accepts_use_cache(model):
            out_probe = _call_model_forward(model, inp0, use_cache=True)
            if getattr(out_probe, "past_key_values", None) is not None:
                supports_kv_cache, kv_parity_max_diff = _run_kv_parity_clamp("subj")

        # (9) Dual-pos & C11_self_swap_dual distinct vector + teacher-forced ans_pos_tf + dedup check!
        dual_pos_passed = True
        dual_pos_report: dict[str, Any] | None = None
        if check_dual_pos:
            # Capture true layer l_B h_out for prompt 0
            cap_lb = ResidualCaptureHook(adapter, layers=[l_B], site="layer_output", to_cpu=True)
            with cap_lb:
                _call_model_forward(model, inp0, use_cache=False)
            h_lb_0 = cap_lb.captured[l_B][0]  # [seq_t, d_model]
            z_s0 = h_lb_0[p_s0].unsqueeze(0)
            z_a0 = h_lb_0[p_a0].unsqueeze(0)

            # C11_self_swap_dual self-swap parity (B=1 & B=2)
            with DualPosResidualSwapHook(
                adapter,
                l_B,
                z_subj=z_s0,
                z_ans=z_a0,
                subj_positions=[p_s0],
                ans_positions=[p_a0],
                kv_cache_safe=False,
                record_off_pos_drift=True,
            ) as dhk1:
                o_d1 = _call_model_forward(model, inp0, use_cache=False)
                lg_d1 = (o_d1.logits if hasattr(o_d1, "logits") else o_d1[0])[:, -1, :].detach().float().cpu()
            c11_dual_b1_diff = float((lg_d1 - base_logits_list[0]).abs().max().item())

            # Capture matched-batch B=2 Layer l_B h_out (avoids H100 bf16 B=1 vs B=2 GEMM ULP drift)
            cap_lb_b2 = ResidualCaptureHook(adapter, layers=[l_B], site="layer_output", to_cpu=True)
            with cap_lb_b2:
                _call_model_forward(model, b2_inp, use_cache=False)
            h_lb_b2 = cap_lb_b2.captured[l_B]  # [2, seq_t, d_model]
            with DualPosResidualSwapHook(
                adapter,
                l_B,
                z_subj=h_lb_b2[:, p_s0, :],
                z_ans=h_lb_b2[:, p_a0, :],
                subj_positions=[p_s0, p_s0],
                ans_positions=[p_a0, p_a0],
                kv_cache_safe=False,
                record_off_pos_drift=True,
            ) as dhk2:
                o_d2 = _call_model_forward(model, b2_inp, use_cache=False)
                lg_d2 = (o_d2.logits if hasattr(o_d2, "logits") else o_d2[0])[:, -1, :].detach().float().cpu()
            c11_dual_b2_diff = float((lg_d2 - base_logits_b2).abs().max().item())

            # Distinct p_subj vs t_ans vector perturbation at Layer l_B
            z_s_pert = z_s0 + 1.75
            z_a_pert = z_a0 - 2.35
            z_s_pert_cast = z_s_pert[0].to(model_dtype).float()
            z_a_pert_cast = z_a_pert[0].to(model_dtype).float()
            lb_buf: dict[str, torch.Tensor] = {}

            def _obs_lb(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
                lb_buf["val"] = (out_a[0] if isinstance(out_a, tuple) else out_a).detach().float().cpu()

            with DualPosResidualSwapHook(
                adapter,
                l_B,
                z_subj=z_s_pert,
                z_ans=z_a_pert,
                subj_positions=[p_s0],
                ans_positions=[p_a0],
                kv_cache_safe=False,
                record_off_pos_drift=True,
            ) as dhk_ext:
                h_lb = adapter.get_layer(l_B).layer.register_forward_hook(_obs_lb)
                try:
                    _call_model_forward(model, inp0, use_cache=False)
                finally:
                    h_lb.remove()
            h_lb_mod = lb_buf["val"][0]
            dtype_tol = 1e-5
            subj_match_err = float((h_lb_mod[p_s0] - z_s_pert_cast).abs().max().item())
            ans_match_err = float((h_lb_mod[p_a0] - z_a_pert_cast).abs().max().item())
            subj_vs_ans_sep = float((h_lb_mod[p_s0] - h_lb_mod[p_a0]).abs().max().item())
            off_lb_idxs = [t for t in range(seq_t) if t not in (p_s0, p_a0)]
            c11_dual_off_drift = (
                float((h_lb_mod[off_lb_idxs] - h_lb_0[off_lb_idxs]).abs().max().item()) if off_lb_idxs else 0.0
            )

            # p_subj == t_ans deduplication on DualPosResidualSwapHook vs ResidualKeySwapHook
            with DualPosResidualSwapHook(
                adapter,
                l_B,
                z_subj=z_s_pert,
                z_ans=z_a_pert,
                subj_positions=[p_a0],
                ans_positions=[p_a0],
                kv_cache_safe=False,
            ):
                o_dd = _call_model_forward(model, inp0, use_cache=False)
                lg_dd = (o_dd.logits if hasattr(o_dd, "logits") else o_dd[0])[:, -1, :].detach().float().cpu()
            with ResidualKeySwapHook(
                adapter,
                l_B,
                z_hat_B=z_s_pert,
                positions=[p_a0],
                site="layer_output",
                kv_cache_safe=False,
            ):
                o_ds = _call_model_forward(model, inp0, use_cache=False)
                lg_ds = (o_ds.logits if hasattr(o_ds, "logits") else o_ds[0])[:, -1, :].detach().float().cpu()
            c11_dual_dedup_diff = float((lg_dd - lg_ds).abs().max().item())

            # Teacher-forced multi-token `ans_pos_tf = p_len - 1` check (extended sequence with 2 extra tokens!)
            ext_ids = prompt_ids_list[0] + [prompt_ids_list[0][-1], prompt_ids_list[0][-1]]
            inp_ext = torch.tensor([ext_ids], dtype=torch.long, device=device)
            p_len_orig = len(prompt_ids_list[0])
            ans_pos_tf = p_len_orig - 1  # explicit, NEVER -1!

            cap_lb_ext = ResidualCaptureHook(adapter, layers=[l_B], site="layer_output", to_cpu=True)
            with cap_lb_ext:
                _call_model_forward(model, inp_ext, use_cache=False)
            h_lb_ext_base = cap_lb_ext.captured[l_B][0]

            with DualPosResidualSwapHook(
                adapter,
                l_B,
                z_subj=z_s_pert,
                z_ans=z_a_pert,
                subj_positions=[p_s0],
                ans_positions=[ans_pos_tf],
                kv_cache_safe=False,
                record_off_pos_drift=True,
            ) as dhk_tf:
                h_lb2 = adapter.get_layer(l_B).layer.register_forward_hook(_obs_lb)
                try:
                    _call_model_forward(model, inp_ext, use_cache=False)
                finally:
                    h_lb2.remove()
            h_lb_ext_mod = lb_buf["val"][0]
            tf_ans_patched_err = float((h_lb_ext_mod[ans_pos_tf] - z_a_pert_cast).abs().max().item())
            tf_suffix_drift = float(
                (h_lb_ext_mod[p_len_orig:] - h_lb_ext_base[p_len_orig:]).abs().max().item()
            )

            # CausalExp9aSwiGLUClampHook dual-pos self-clamp + p_subj == t_ans dedup + ans_pos_tf check
            dual_clamp_worst = 0.0
            for d_mode in ("swiglu_gate_only", "swiglu_up_only", "swiglu_both"):
                for i, ids in enumerate(prompt_ids_list):
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    with CausalExp9aSwiGLUClampHook(
                        adapter,
                        post_layers_l,
                        mode=d_mode,
                        positions=[subj_pos_list[i]],
                        ans_positions=[ans_pos_list[i]],
                        clamp_positions="subj_and_ans",
                        target_refs=[self_refs[i]],
                        kv_cache_safe=False,
                        use_delta_clamp=True,
                        record_layer_diffs=True,
                    ) as hk_d:
                        od = _call_model_forward(model, inp, use_cache=False)
                        lgd = (od.logits if hasattr(od, "logits") else od[0])[:, -1, :].detach().float().cpu()
                        if hk_d.max_off_pos_drift != 0.0:
                            dual_pos_passed = False
                    dual_clamp_worst = max(dual_clamp_worst, float((lgd - base_logits_list[i]).abs().max().item()))

            # CausalExp9aSwiGLUClampHook p_subj == t_ans dedup
            mod_dd_s, _ = _capture_first_l_out(
                {"mode": "swiglu_both", "positions": [p_a0], "ans_positions": [p_a0], "clamp_positions": "subj", "target_refs": [pert_ref0], "kv_cache_safe": False}
            )
            mod_dd_d, _ = _capture_first_l_out(
                {"mode": "swiglu_both", "positions": [p_a0], "ans_positions": [p_a0], "clamp_positions": "subj_and_ans", "target_refs": [pert_ref0], "kv_cache_safe": False}
            )
            clamp_dedup_diff = float((mod_dd_d - mod_dd_s).abs().max().item())

            # CausalExp9aSwiGLUClampHook teacher-forced ans_pos_tf suffix zero-drift
            tf_buf: dict[str, torch.Tensor] = {}

            def _obs_f0(mod: nn.Module, i_a: Any, o_a: Any) -> None:
                tf_buf["val"] = (o_a[0] if isinstance(o_a, tuple) else o_a).detach().clone()

            h_f0 = first_spec.mlp_block.register_forward_hook(_obs_f0)
            try:
                _call_model_forward(model, inp_ext, use_cache=False)
            finally:
                h_f0.remove()
            f0_ext_orig = tf_buf["val"]

            with CausalExp9aSwiGLUClampHook(
                adapter,
                [first_l],
                mode="swiglu_gate_only",
                positions=[p_s0],
                ans_positions=[ans_pos_tf],
                clamp_positions="ans",
                target_refs=[pert_ref0],
                kv_cache_safe=False,
                record_layer_diffs=True,
            ) as hk_ctf:
                h_f1 = first_spec.mlp_block.register_forward_hook(_obs_f0)
                try:
                    _call_model_forward(model, inp_ext, use_cache=False)
                finally:
                    h_f1.remove()
            f0_ext_mod = tf_buf["val"]
            clamp_tf_suffix_drift = float((f0_ext_mod[0, p_len_orig:] - f0_ext_orig[0, p_len_orig:]).abs().max().item())
            clamp_tf_ans_delta = float((f0_ext_mod[0, ans_pos_tf] - f0_ext_orig[0, ans_pos_tf]).abs().max().item())

            if supports_kv_cache:
                dual_kv_ok, _ = _run_kv_parity_clamp("subj_and_ans")
                if not dual_kv_ok:
                    supports_kv_cache = False

            dual_pos_passed = bool(
                dual_pos_passed
                and c11_dual_b1_diff < delta_logit_tol
                and c11_dual_b2_diff < delta_logit_tol
                and dhk1.max_off_pos_drift == 0.0
                and dhk2.max_off_pos_drift == 0.0
                and dhk_ext.max_off_pos_drift == 0.0
                and dhk_tf.max_off_pos_drift == 0.0
                and c11_dual_off_drift == 0.0
                and subj_match_err <= dtype_tol
                and ans_match_err <= dtype_tol
                and (p_s0 == p_a0 or subj_vs_ans_sep > 0.0)
                and c11_dual_dedup_diff == 0.0
                and tf_ans_patched_err <= dtype_tol
                and tf_suffix_drift == 0.0
                and dual_clamp_worst < delta_logit_tol
                and clamp_dedup_diff == 0.0
                and clamp_tf_suffix_drift == 0.0
                and clamp_tf_ans_delta > 0.0
                and hk_ctf.max_off_pos_drift == 0.0
            )
            dual_pos_report = {
                "passed": dual_pos_passed,
                "c11_dual_self_b1_diff": c11_dual_b1_diff,
                "c11_dual_self_b2_diff": c11_dual_b2_diff,
                "c11_dual_subj_match_err": subj_match_err,
                "c11_dual_ans_match_err": ans_match_err,
                "c11_dual_subj_vs_ans_sep": subj_vs_ans_sep,
                "c11_dual_off_pos_drift": c11_dual_off_drift,
                "c11_dual_p_subj_eq_t_ans_dedup_diff": c11_dual_dedup_diff,
                "c11_dual_tf_ans_patched_err": tf_ans_patched_err,
                "c11_dual_tf_suffix_drift": tf_suffix_drift,
                "clamp_dual_self_max_diff": dual_clamp_worst,
                "clamp_p_subj_eq_t_ans_dedup_diff": clamp_dedup_diff,
                "clamp_tf_suffix_drift": clamp_tf_suffix_drift,
                "clamp_tf_ans_delta": clamp_tf_ans_delta,
            }

    delta_ok = bool(math.isfinite(worst_delta) and worst_delta < delta_logit_tol)
    layer_rel_ok = bool(math.isfinite(worst_layer_rel_l2) and worst_layer_rel_l2 < raw_rel_l2_tol)
    raw_end2end_ok = bool(
        math.isfinite(raw_mean_abs)
        and raw_mean_abs < raw_mean_logit_tol
        and (raw_top1_rate == 1.0 or (not is_fp32 and raw_max_abs < 0.05))
    )
    jlens_ok = bool(jlens_gate_report["passed"])
    passed = bool(
        observe_only_ok
        and all_layers_fired
        and delta_ok
        and layer_rel_ok
        and raw_end2end_ok
        and off_pos_ok
        and monotone_inv_ok
        and algebraic_ok
        and write_energy_ok
        and jlens_ok
        and dual_pos_passed
    )

    diag: dict[str, Any] = {
        "passed": passed,
        "observe_only_ok": observe_only_ok,
        "observe_only_max_abs_logit_diff": obs_max_abs,
        "all_layers_fired": all_layers_fired,
        "delta_clamp_ok": delta_ok,
        "raw_layer_rel_l2_ok": layer_rel_ok,
        "raw_end2end_ok": raw_end2end_ok,
        "off_pos_zero_drift_ok": off_pos_ok,
        "monotone_gate_invariance_ok": monotone_inv_ok,
        "monotone_gate_invariance_max_diffs": mono_diffs,
        "algebraic_boundary_ok": algebraic_ok,
        "algebraic_boundary_checks": alg_checks,
        "write_energy_match_ok": write_energy_ok,
        "write_energy_parity": write_parity_by_mode,
        "jlens_band_parity": jlens_gate_report,
        "dual_pos_passed": dual_pos_passed,
        "dual_pos": dual_pos_report,
        "model_dtype": str(model_dtype),
        "is_moe": is_moe,
        "experts_format": l0_spec.experts_format,
        "effective_norm_topk_prob": bool(_should_norm_topk_prob(l0_spec)) if is_moe else False,
        "d_fiber": d_fiber,
        "n_post_layers": len(post_layers_l),
        "n_band_layers": len(band_layers_l),
        "max_abs_logit_diff": worst_delta,
        "batched_b2_max_abs_logit_diff": b2_diff,
        "max_layer_raw_recomp_rel_l2_err": worst_layer_rel_l2,
        "raw_recomp_max_abs_logit_diff": raw_max_abs,
        "raw_recomp_mean_abs_logit_diff": raw_mean_abs,
        "raw_recomp_top1_match_rate": raw_top1_rate,
        "external_off_pos_max_drift": ext_off_drift,
        "external_perturb_pos_max_delta": ext_pos_delta,
        "supports_kv_cache": supports_kv_cache,
        "kv_cache_parity_max_diff": kv_parity_max_diff,
        "modes": mode_reports,
    }
    if not passed:
        raise RuntimeError(
            f"[G_EXP9A_PARITY FAILED] observe={observe_only_ok}({obs_max_abs:.1e}) | "
            f"delta={delta_ok}({worst_delta:.2e}) | rel_l2={layer_rel_ok}({worst_layer_rel_l2:.2e}) | "
            f"raw={raw_end2end_ok}({raw_mean_abs:.2e}, top1={raw_top1_rate:.2f}) | "
            f"off_pos={off_pos_ok}({ext_off_drift:.1e}) | mono={monotone_inv_ok}({mono_diffs}) | "
            f"alg={algebraic_ok} | write={write_energy_ok}({write_parity_by_mode}) | "
            f"jlens={jlens_ok} | dual={dual_pos_passed}"
        )
    return diag


def _verify_synthetic_fused3d_exp9a_parity(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    check_dual_pos: bool = True,
) -> dict[str, Any]:
    """Verify `G_EXP9A_PARITY` on synthetic transformers-5.x `fused_3d` MoEs (OLMoE & Qwen3-MoE)."""
    from types import SimpleNamespace
    from studies.keygraft.dryrun import SyntheticCausalSelfAttention, SyntheticRMSNorm, SyntheticSwiGLUMLP

    class _SynthTopKRouter(nn.Module):
        def __init__(self, d: int, num_experts: int, top_k: int, norm_topk_prob: bool) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.top_k = top_k
            self.norm_topk_prob = norm_topk_prob
            self.weight = nn.Parameter(torch.randn(num_experts, d) * 0.2)

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            logits = F.linear(flat, self.weight)
            probs = F.softmax(logits.float(), dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
            if self.norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return logits, topk_w.to(logits.dtype), topk_idx

    class _SynthFused3DExperts(nn.Module):
        def __init__(self, num_experts: int, d: int, d_exp: int) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_exp, d) * 0.15)
            self.down_proj = nn.Parameter(torch.randn(num_experts, d, d_exp) * 0.15)
            self.act_fn = nn.SiLU()

        def forward(
            self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            for e in range(self.num_experts):
                mask = top_k_index == e
                if not bool(mask.any().item()):
                    continue
                tok_idx, slot_idx = torch.where(mask)
                gate, up = F.linear(hidden_states[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
                h = self.act_fn(gate) * up
                contrib = F.linear(h, self.down_proj[e]) * top_k_weights[tok_idx, slot_idx].unsqueeze(-1)
                out.index_add_(0, tok_idx, contrib.to(out.dtype))
            return out

    class _SynthFusedMoeBlock(nn.Module):
        def __init__(self, d: int, e: int, k: int, d_exp: int, norm_topk_prob: bool, with_shared: bool) -> None:
            super().__init__()
            self.norm_topk_prob = norm_topk_prob
            self.top_k = k
            self.gate = _SynthTopKRouter(d, e, k, norm_topk_prob)
            self.experts = _SynthFused3DExperts(e, d, d_exp)
            self.shared_expert = SyntheticSwiGLUMLP(d, d_exp) if with_shared else None

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            b, t, d = hidden_states.shape
            flat = hidden_states.reshape(-1, d)
            _, top_k_weights, top_k_index = self.gate(flat)
            out = self.experts(flat, top_k_index, top_k_weights).reshape(b, t, d)
            if self.shared_expert is not None:
                out = out + self.shared_expert(hidden_states)
            return out

    class _SynthFusedLayer(nn.Module):
        def __init__(self, d: int, e: int, k: int, d_exp: int, norm_topk_prob: bool, with_shared: bool) -> None:
            super().__init__()
            self.input_layernorm = SyntheticRMSNorm(d)
            self.self_attn = SyntheticCausalSelfAttention(d, num_heads=4)
            self.post_attention_layernorm = SyntheticRMSNorm(d)
            self.mlp = _SynthFusedMoeBlock(d, e, k, d_exp, norm_topk_prob, with_shared)

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
            hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
            return hidden_states

    class _SynthFusedLM(nn.Module):
        def __init__(self, norm_topk_prob: bool, with_shared: bool, seed: int) -> None:
            super().__init__()
            torch.manual_seed(seed)
            self.config = SimpleNamespace(
                vocab_size=256,
                hidden_size=32,
                num_hidden_layers=4,
                num_experts=6,
                num_experts_per_tok=2,
                norm_topk_prob=norm_topk_prob,
            )
            bb = nn.Module()
            bb.embed_tokens = nn.Embedding(256, 32)
            bb.layers = nn.ModuleList(
                [_SynthFusedLayer(32, 6, 2, 16, norm_topk_prob, with_shared) for _ in range(4)]
            )
            bb.norm = SyntheticRMSNorm(32)
            self.model = bb
            self.lm_head = nn.Linear(32, 256, bias=False)
            self.eval()

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            x = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))

    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    syn_facts = make_synthetic_popqa_fixture(n_per_relation=8)[:3]
    reports: dict[str, Any] = {}
    for tag, ntp, sh, sd in (
        ("fused_3d_olmoe_style_norm_false", False, False, 109),
        ("fused_3d_qwen3_style_norm_true_shared", True, True, 209),
    ):
        m = _SynthFusedLM(norm_topk_prob=ntp, with_shared=sh, seed=sd).to(device=device, dtype=dtype)
        ad = inspect_model(m, warn_on_post_norm=False)
        assert ad.get_layer(1).experts_format == "fused_3d"
        rep = run_g_exp9a_parity_check(
            ad,
            tok,
            syn_facts,
            l_B=0,
            post_layers=[1, 2, 3],
            band_layers=[1, 2],
            device=device,
            primary_k=4,
            n_prompts=3,
            check_dual_pos=check_dual_pos,
        )
        reports[tag] = {
            "passed": rep["passed"],
            "dual_pos_passed": rep["dual_pos_passed"],
            "jlens_passed": rep["jlens_band_parity"]["passed"],
            "max_abs_logit_diff": rep["max_abs_logit_diff"],
            "write_energy_match_ok": rep["write_energy_match_ok"],
        }
    return reports


# ---------------------------------------------------------------------------
# 7. Causal Arm Evaluation (Greedy Decode + Teacher-Forced Multi-Token Gold LogP)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_exp9a_arm(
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
    q2pi_seed: int = 0,
    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
    rand_idx_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
    jlens_grads_by_layer: Mapping[int, torch.Tensor] | None = None,
    offline_auditor: OfflineSwiGLUAuditor | None = None,
) -> dict[str, Any]:
    """Evaluate one EXP-9A arm across `pairs` with 4-level clean grading + exact step-0 & full-obj logp."""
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
    ans_shared_frac = np.full((n, n_hl), np.nan, dtype=np.float32)
    ans_jaccard = np.full((n, n_hl), np.nan, dtype=np.float32)
    ans_top1_match = np.full((n, n_hl), np.nan, dtype=np.float32)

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
                    CausalExp9aSwiGLUClampHook(
                        adapter,
                        h_layers,
                        mode=clamp_mode,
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
                                        top1_match[orig_i, li_pos] = 1.0 if int(obs_t1_l[bi]) == int(tref.top1_by_layer[li]) else 0.0
                                obs_a = clamp_hook.observed_routing_ans.get(li)
                                if obs_a is not None:
                                    obs_a_idx_l = obs_a["top_k_index"].tolist()
                                    obs_a_t1_l = obs_a["top1_index"].tolist()
                                    for bi, orig_i in enumerate(chunk):
                                        tref = chunk_refs[bi]
                                        if li not in tref.ans_top_idx_by_layer:
                                            continue
                                        s_set = set(int(e) for e in obs_a_idx_l[bi])
                                        t_set = set(int(e) for e in tref.ans_top_idx_by_layer[li].tolist())
                                        inter = len(s_set & t_set)
                                        ans_shared_frac[orig_i, li_pos] = float(inter / max(1, len(t_set)))
                                        ans_jaccard[orig_i, li_pos] = float(inter / max(1, len(s_set | t_set)))
                                        ans_top1_match[orig_i, li_pos] = 1.0 if int(obs_a_t1_l[bi]) == int(tref.ans_top1_by_layer[li]) else 0.0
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

                # Exact multi-token teacher-forced gold `obj` logp: explicit `ans_pos_tf = p_len_m - 1`, NEVER `-1`!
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
                        CausalExp9aSwiGLUClampHook(
                            adapter,
                            h_layers,
                            mode=clamp_mode,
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
                        f"  [EXP-9A {arm_name}] {done}/{n} | raw={100.0 * acc_raw[:done].mean():.1f}% "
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
                "pair_idx": int(pair_indices_global[i]),
                "arm": arm_name,
                "clamp_positions": (
                    "subj_and_ans"
                    if dual_swap_pair is not None
                    else (clamp_positions if clamp_mode is not None else "none")
                ),
                "host_fact_id": host_f.fact_id,
                "target_fact_id": target_f.fact_id,
                "relation": target_f.relation,
                "relation_type": target_f.relation_type,
                "host_subj": host_f.subj,
                "target_subj": target_f.subj,
                "target_obj": target_f.obj,
                "target_obj_id": target_f.obj_id,
                "has_cd": bool(prof["has_cd"]),
                "has_bcd": bool(prof["has_bcd"]),
                "ans_seen_in_fit": bool(target_f.ans_seen_in_fit),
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
        "clamp_positions": "subj_and_ans" if dual_swap_pair is not None else clamp_positions,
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
        "ans_shared_frac_by_layer": ans_shared_frac,
        "ans_jaccard_by_layer": ans_jaccard,
        "ans_top1_match_by_layer": ans_top1_match,
        "write_norm_rel_errs": write_errs_all,
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 8. Clustered & Deduplicated McNemar + Complete EXP-9A Statistical Engine
# ---------------------------------------------------------------------------


def durkalski_clustered_mcnemar(
    a_correct: Any,
    b_correct: Any,
    clusters: Sequence[Any],
) -> dict[str, Any]:
    """Exact Durkalski et al. (2003, Statistics in Medicine 22:2417-2428) clustered McNemar test.

    Weights each cluster k equally by 1 / n_k:
      D_k = (1 / n_k) * sum_{i in k} (a_{k,i} - b_{k,i}) = b_k - c_k
      Z   = (sum_k D_k) / sqrt(sum_k D_k^2),  chi2 = Z^2,  p = erfc(|Z| / sqrt(2)).

    Reduces identically to standard McNemar chi2 = (n10 - n01)^2 / (n10 + n01) when all n_k == 1,
    and is strictly invariant to duplicating identical observations inside an existing cluster.
    """
    a = np.asarray(a_correct, dtype=np.int64)
    b = np.asarray(b_correct, dtype=np.int64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError(f"Expected equal-length 1D binary arrays, got {a.shape} vs {b.shape}")
    if len(clusters) != int(a.size):
        raise ValueError(f"clusters length ({len(clusters)}) != array length ({a.size})")

    by_cluster: dict[Any, list[int]] = defaultdict(list)
    for idx, c in enumerate(clusters):
        by_cluster[c].append(idx)

    d_vals = np.empty(len(by_cluster), dtype=np.float64)
    for ci, idxs in enumerate(by_cluster.values()):
        diff_c = a[idxs] - b[idxs]
        d_vals[ci] = float(diff_c.mean())

    sum_d = float(d_vals.sum())
    sum_d2 = float((d_vals * d_vals).sum())
    n_disc_clusters = int(np.sum(d_vals != 0.0))
    if sum_d2 <= 1e-30:
        z_stat = 0.0
        chi2_stat = 0.0
        p_val = 1.0
    else:
        z_stat = sum_d / math.sqrt(sum_d2)
        chi2_stat = z_stat * z_stat
        p_val = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))

    return {
        "n": int(a.size),
        "n_clusters": int(len(by_cluster)),
        "n_discordant_clusters": n_disc_clusters,
        "mean_D": float(d_vals.mean()) if d_vals.size > 0 else 0.0,
        "sum_D": sum_d,
        "sum_D2": sum_d2,
        "z_stat": float(z_stat),
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_val),
    }


def dedup_mcnemar_exact(
    a_correct: Any,
    b_correct: Any,
    keys: Sequence[Any],
) -> dict[str, Any]:
    """Deterministic first-occurrence unique-key deduplicated exact two-sided McNemar test."""
    a = np.asarray(a_correct, dtype=np.int64)
    b = np.asarray(b_correct, dtype=np.int64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or len(keys) != int(a.size):
        raise ValueError("Mismatched lengths in dedup_mcnemar_exact")
    seen: set[Any] = set()
    keep: list[int] = []
    for i, k in enumerate(keys):
        if k not in seen:
            seen.add(k)
            keep.append(i)
    if not keep:
        return {"n_unique": 0, "p_value": 1.0}
    mc = mcnemar_exact(a[keep], b[keep])
    mc["n_unique"] = len(keep)
    return mc


def _compute_exp9a_stats_block(
    vals_by_arm: Mapping[str, np.ndarray],
    arm_order: Sequence[str],
    *,
    clusters: Sequence[str],
    strata: Sequence[str],
    target_fact_ids: Sequence[str],
    is_binary: bool,
    is_moe: bool,
    has_band: bool,
    has_dual: bool,
    n_boot: int,
    seed_prefix: str,
) -> dict[str, Any]:
    """Compute exact EXP-9A per-arm CIs, simplex, MC-10 decomposition, I_Sk interaction & all contrasts."""
    n = int(vals_by_arm["G00"].size)
    if n < 2:
        return {"status": "too_few_samples", "n": n}

    arms_out: dict[str, Any] = {}
    for a in arm_order:
        if a not in vals_by_arm:
            continue
        arr = np.asarray(vals_by_arm[a], dtype=np.float64)
        ci_a = paired_bootstrap_ci(arr, n_boot=n_boot, seed=(seed_prefix, "arm", a), clusters=clusters, strata=strata)
        arms_out[a] = {
            "mean": float(arr.mean()),
            "ci_low": float(ci_a["ci_low"]),
            "ci_high": float(ci_a["ci_high"]),
            "se": float(ci_a["se"]),
            "n_hits": int(arr.sum()) if is_binary else None,
        }

    def _contrast(a_name: str, b_name: str, tag: str) -> dict[str, Any]:
        xa = np.asarray(vals_by_arm[a_name], dtype=np.float64)
        xb = np.asarray(vals_by_arm[b_name], dtype=np.float64)
        ci = paired_bootstrap_ci(xa, xb, n_boot=n_boot, seed=(seed_prefix, "c", tag), clusters=clusters, strata=strata)
        res: dict[str, Any] = {
            "arm_a": a_name,
            "arm_b": b_name,
            "val_a": float(xa.mean()),
            "val_b": float(xb.mean()),
            "diff": float(ci["point"]),
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
            "se": float(ci["se"]),
            "cluster_boot_p": float(ci["p_value"]),
        }
        if is_binary:
            ai = xa.astype(np.int64)
            bi = xb.astype(np.int64)
            mc = mcnemar_exact(ai, bi)
            dt = dedup_mcnemar_exact(ai, bi, target_fact_ids)
            do = dedup_mcnemar_exact(ai, bi, clusters)
            dk = durkalski_clustered_mcnemar(ai, bi, clusters)
            res["mcnemar"] = mc
            res["mcnemar_p"] = float(mc["p_value"])
            res["dedup_target_mcnemar"] = dt
            res["dedup_target_mcnemar_p"] = float(dt["p_value"])
            res["dedup_object_mcnemar"] = do
            res["dedup_object_mcnemar_p"] = float(do["p_value"])
            res["durkalski_clustered_mcnemar"] = dk
            res["durkalski_p"] = float(dk["p_value"])
        return res

    g00 = np.asarray(vals_by_arm["G00"], dtype=np.float64)
    g10 = np.asarray(vals_by_arm["G10"], dtype=np.float64)
    g01 = np.asarray(vals_by_arm["G01"], dtype=np.float64)
    g11 = np.asarray(vals_by_arm["G11"], dtype=np.float64)
    c_self = np.asarray(vals_by_arm["C11_self_swap"], dtype=np.float64)

    gap_g11 = float((g11 - g00).mean())
    lift_g10 = float((g10 - g00).mean())
    lift_g01 = float((g01 - g00).mean())
    syn_vec = (g11 - g00) - (g10 - g00) - (g01 - g00)
    syn_ci = paired_bootstrap_ci(syn_vec, n_boot=n_boot, seed=(seed_prefix, "syn"), clusters=clusters, strata=strata)
    syn_pt = float(syn_ci["point"])
    gap_self = float((c_self - g00).mean())

    g11_ok = abs(gap_g11) > 1e-12
    s_gate = (lift_g10 / gap_g11) if g11_ok else None
    s_up = (lift_g01 / gap_g11) if g11_ok else None
    s_syn = (syn_pt / gap_g11) if g11_ok else None
    ratio_gu = (lift_g10 / lift_g01) if abs(lift_g01) > 1e-12 else None

    simplex = {
        "gap_G11_minus_G00": gap_g11,
        "lift_G10_minus_G00": lift_g10,
        "lift_G01_minus_G00": lift_g01,
        "synergy_point": syn_pt,
        "synergy_ci_low": float(syn_ci["ci_low"]),
        "synergy_ci_high": float(syn_ci["ci_high"]),
        "synergy_p_value": float(syn_ci["p_value"]),
        "S_gate": s_gate,
        "S_up": s_up,
        "S_syn": s_syn,
        "gate_over_up_ratio": ratio_gu,
        "total_ceiling_gap_C11_self_swap_minus_G00": gap_self,
        "G11_ceiling_closure": (gap_g11 / gap_self) if abs(gap_self) > 1e-12 else None,
        "regime_classification": _classify_swiglu_regime(gap_g11, s_gate, s_up, s_syn, ratio_gu, is_binary),
    }

    # MC-10 Sign x Amplitude x Support decomposition + exact 2x2 bilinear interaction I_Sk
    g_sign = np.asarray(vals_by_arm["G10_sign_only"], dtype=np.float64)
    g_flat = np.asarray(vals_by_arm["G10_full_flat_rms"], dtype=np.float64)
    g_tsign = np.asarray(vals_by_arm["G10_topk_sign_only"], dtype=np.float64)
    g_tmag = np.asarray(vals_by_arm["G10_topk_mag_only"], dtype=np.float64)
    g_tabs = np.asarray(vals_by_arm["G10_topk_abs_full"], dtype=np.float64)
    g_tbin = np.asarray(vals_by_arm["G10_topk_bin"], dtype=np.float64)

    lift_sign = float((g_sign - g00).mean())
    lift_flat = float((g_flat - g00).mean())
    lift_tsign = float((g_tsign - g00).mean())
    lift_tmag = float((g_tmag - g00).mean())
    lift_tabs = float((g_tabs - g00).mean())
    lift_tbin = float((g_tbin - g00).mean())
    bulk_tail_lift = float((g_sign - g_tsign).mean())

    g10_ok = abs(lift_g10) > 1e-12
    sign_ok = abs(lift_sign) > 1e-12
    mc10_decomp = {
        "lift_G10_minus_G00": lift_g10,
        "lift_G10_sign_only_minus_G00": lift_sign,
        "lift_G10_full_flat_rms_minus_G00": lift_flat,
        "lift_G10_topk_sign_only_minus_G00": lift_tsign,
        "lift_G10_topk_mag_only_minus_G00": lift_tmag,
        "lift_G10_topk_abs_full_minus_G00": lift_tabs,
        "lift_G10_topk_bin_minus_G00": lift_tbin,
        "bulk_tail_sign_lift": bulk_tail_lift,
        "sign_only_share_of_G10": (lift_sign / lift_g10) if g10_ok else None,
        "flat_rms_share_of_G10": (lift_flat / lift_g10) if g10_ok else None,
        "flat_rms_share_of_sign_only": (lift_flat / lift_sign) if sign_ok else None,
        "topk_sign_share_of_G10": (lift_tsign / lift_g10) if g10_ok else None,
        "bulk_tail_share_of_sign_only": (bulk_tail_lift / lift_sign) if sign_ok else None,
        "topk_mag_share_of_G10": (lift_tmag / lift_g10) if g10_ok else None,
        "topk_abs_full_share_of_G10": (lift_tabs / lift_g10) if g10_ok else None,
        "topk_bin_share_of_G10": (lift_tbin / lift_g10) if g10_ok else None,
    }

    i_sk_vec = (g_tabs - g00) - (g_tsign - g00) - (g_tmag - g00)
    i_sk_ci = paired_bootstrap_ci(i_sk_vec, n_boot=n_boot, seed=(seed_prefix, "I_Sk"), clusters=clusters, strata=strata)
    topk_interaction = {
        "formula": "(G10_topk_abs_full - G00) - (G10_topk_sign_only - G00) - (G10_topk_mag_only - G00)",
        "point": float(i_sk_ci["point"]),
        "ci_low": float(i_sk_ci["ci_low"]),
        "ci_high": float(i_sk_ci["ci_high"]),
        "se": float(i_sk_ci["se"]),
        "cluster_boot_p": float(i_sk_ci["p_value"]),
    }

    # Complete paired contrasts across Blocks A, B, C
    contrast_pairs: list[tuple[str, str, str]] = [
        # Block A
        ("G00", "C_shuf", "g00_shuf"),
        ("G10", "G00", "g10_g00"),
        ("G01", "G00", "g01_g00"),
        ("G10", "G01", "g10_g01"),
        ("G11", "G00", "g11_g00"),
        ("C11_self_swap", "G00", "self_g00"),
        ("C11_self_swap", "G11", "self_g11"),
        ("G10_sign_only", "G00", "sign_g00"),
        ("G10_full_flat_rms", "G00", "flat_g00"),
        ("G10_full_flat_rms", "G10_sign_only", "flat_sign"),
        ("G10_sign_only", "G10_topk_sign_only", "sign_tsign"),
        ("G10_topk_sign_only", "G00", "tsign_g00"),
        ("G10_topk_mag_only", "G00", "tmag_g00"),
        ("G10_topk_abs_full", "G00", "tabs_g00"),
        ("G10_full_flat_rms", "G10_topk_mag_only", "flat_tmag"),
        ("G10_sign_only", "G10_topk_mag_only", "sign_tmag"),
        ("G10_topk_bin", "G00", "tbin_g00"),
        ("G10_topk_bin", "G10_topk_sign_only", "tbin_tsign"),
        ("G01_norm_matched", "G00", "g01nm_g00"),
        ("G01_norm_matched", "G01", "g01nm_g01"),
        ("G10", "G01_norm_matched", "g10_g01nm"),
        # Block B (full post_layers)
        ("S_nat_k", "G00", "snat_g00"),
        ("S_q2pi_exp_write_k", "G00", "sq2pi_g00"),
        ("S_rand_write_matched_k", "G00", "srand_g00"),
        ("S_nat_k", "S_q2pi_exp_write_k", "snat_sq2pi"),
        ("S_nat_k", "S_rand_write_matched_k", "snat_srand"),
        ("S_q2pi_exp_write_k", "S_rand_write_matched_k", "sq2pi_srand"),
    ]
    if is_moe:
        contrast_pairs.extend(
            [
                ("C10_router", "G00", "c10_g00"),
                ("G11", "C10_router", "g11_c10"),
                ("G10", "C10_router", "g10_c10"),
            ]
        )
    if has_band:
        contrast_pairs.extend(
            [
                ("S_nat_band_k", "G00", "snatb_g00"),
                ("S_jlens_band_k", "G00", "sjb_g00"),
                ("S_jlens_band_k", "S_nat_band_k", "sjb_snatb"),
                ("S_jlens_band_k", "S_q2pi_band_jlens_write_k", "sjb_sqjb"),
                ("S_nat_band_k", "S_q2pi_band_fwd_write_k", "snatb_sqfb"),
                ("S_q2pi_band_jlens_write_k", "S_q2pi_band_fwd_write_k", "sqjb_sqfb"),
            ]
        )
    if has_dual:
        contrast_pairs.extend(
            [
                ("C11_self_swap_dual", "C11_self_swap", "selfd_self"),
                ("C11_self_swap_dual", "G00", "selfd_g00"),
                ("C11_self_swap_dual", "G11_dual", "selfd_g11d"),
                ("G10_ans_only", "G00", "g10a_g00"),
                ("G01_ans_only", "G00", "g01a_g00"),
                ("G11_ans_only", "G00", "g11a_g00"),
                ("G10_ans_only_no_key", "base", "g10ank_base"),
                ("G10_ans_only_no_key", "G00", "g10ank_g00"),
                ("G10_ans_only", "G10_ans_only_no_key", "g10a_g10ank"),
                ("G10_ans_only", "G01_ans_only", "g10a_g01a"),
                ("G11_ans_only", "G10_ans_only", "g11a_g10a"),
                ("G10_dual", "G00_dual", "g10d_g00d"),
                ("G01_dual", "G00_dual", "g01d_g00d"),
                ("G11_dual", "G00_dual", "g11d_g00d"),
                ("G10_dual", "G01_dual", "g10d_g01d"),
                ("G10_dual", "G11_dual", "g10d_g11d"),
                ("G11_dual", "G10_dual", "g11d_g10d"),
                ("G10_dual", "G10", "g10d_g10"),
                ("G01_dual", "G01", "g01d_g01"),
                ("G11_dual", "G11", "g11d_g11"),
            ]
        )
        if is_moe:
            contrast_pairs.extend(
                [
                    ("C10_router_ans_only", "G00", "c10a_g00"),
                    ("C10_router_dual", "G00", "c10d_g00"),
                    ("G10_ans_only", "C10_router_ans_only", "g10a_c10a"),
                    ("G10_dual", "C10_router_dual", "g10d_c10d"),
                    ("G11_dual", "C10_router_dual", "g11d_c10d"),
                    ("C10_router_dual", "C10_router", "c10d_c10"),
                ]
            )

    contrasts: dict[str, Any] = {}
    for a_name, b_name, tag in contrast_pairs:
        if a_name in vals_by_arm and b_name in vals_by_arm:
            contrasts[f"{a_name}_minus_{b_name}"] = _contrast(a_name, b_name, tag)

    # Dual-pos 2x2 simplex with position-matched C11_self_swap_dual ceiling
    dual_simplex: dict[str, Any] | None = None
    if has_dual and all(k in vals_by_arm for k in ("G00_dual", "G10_dual", "G01_dual", "G11_dual", "C11_self_swap_dual")):
        g00d = np.asarray(vals_by_arm["G00_dual"], dtype=np.float64)
        g10d = np.asarray(vals_by_arm["G10_dual"], dtype=np.float64)
        g01d = np.asarray(vals_by_arm["G01_dual"], dtype=np.float64)
        g11d = np.asarray(vals_by_arm["G11_dual"], dtype=np.float64)
        cselfd = np.asarray(vals_by_arm["C11_self_swap_dual"], dtype=np.float64)

        gap_g11d = float((g11d - g00d).mean())
        lift_g10d = float((g10d - g00d).mean())
        lift_g01d = float((g01d - g00d).mean())
        synd_vec = (g11d - g00d) - (g10d - g00d) - (g01d - g00d)
        synd_ci = paired_bootstrap_ci(synd_vec, n_boot=n_boot, seed=(seed_prefix, "dsyn"), clusters=clusters, strata=strata)
        gap_selfd = float((cselfd - g00d).mean())
        gap_selfs = float((c_self - g00d).mean())

        d_ok = abs(gap_g11d) > 1e-12
        sd_gate = (lift_g10d / gap_g11d) if d_ok else None
        sd_up = (lift_g01d / gap_g11d) if d_ok else None
        sd_syn = (float(synd_ci["point"]) / gap_g11d) if d_ok else None
        sd_rat = (lift_g10d / lift_g01d) if abs(lift_g01d) > 1e-12 else None
        dual_simplex = {
            "gap_G11_dual_minus_G00": gap_g11d,
            "lift_G10_dual_minus_G00": lift_g10d,
            "lift_G01_dual_minus_G00": lift_g01d,
            "synergy_point": float(synd_ci["point"]),
            "synergy_ci_low": float(synd_ci["ci_low"]),
            "synergy_ci_high": float(synd_ci["ci_high"]),
            "synergy_p_value": float(synd_ci["p_value"]),
            "S_gate": sd_gate,
            "S_up": sd_up,
            "S_syn": sd_syn,
            "gate_over_up_ratio": sd_rat,
            "gap_C11_self_swap_dual_minus_G00": gap_selfd,
            "G11_dual_closure_of_C11_self_swap_dual": (gap_g11d / gap_selfd) if abs(gap_selfd) > 1e-12 else None,
            "G11_dual_closure_of_C11_self_swap_single": (gap_g11d / gap_selfs) if abs(gap_selfs) > 1e-12 else None,
            "regime_classification": _classify_swiglu_regime(gap_g11d, sd_gate, sd_up, sd_syn, sd_rat, is_binary),
        }

    # Step-down Holm-Bonferroni FWER correction across pre-registered EXP-9A primary contrast family
    primary_family_keys = [
        "G10_full_flat_rms_minus_G00",
        "G10_sign_only_minus_G10_topk_sign_only",
        "G10_full_flat_rms_minus_G10_topk_mag_only",
        "G10_minus_G01_norm_matched",
        "G01_norm_matched_minus_G00",
        "S_nat_k_minus_S_rand_write_matched_k",
        "S_nat_k_minus_S_q2pi_exp_write_k",
        "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k",
        "S_nat_band_k_minus_S_q2pi_band_fwd_write_k",
        "G10_ans_only_minus_G10_ans_only_no_key",
        "G10_ans_only_minus_G01_ans_only",
        "G10_dual_minus_G01_dual",
        "G10_ans_only_minus_C10_router_ans_only",
        "G10_dual_minus_C10_router_dual",
    ]
    fam_keys = [k for k in primary_family_keys if k in contrasts]

    def _holm_block(p_field: str, src_label: str) -> dict[str, Any]:
        p_vals = [float(contrasts[k][p_field]) for k in fam_keys]
        hb = holm_bonferroni(p_vals, alpha=0.05) if p_vals else {"adj_pvals": [], "rejected": [], "n_rejected": 0}
        return {
            "alpha": 0.05,
            "p_source": src_label,
            "n_tests": len(fam_keys),
            "n_rejected": int(hb["n_rejected"]),
            "by_contrast": {
                k: {"raw_p": float(pr), "holm_adj_p": float(pa), "rejected_0p05": bool(rj)}
                for k, pr, pa, rj in zip(fam_keys, p_vals, hb["adj_pvals"], hb["rejected"])
            },
        }

    holm_primary = _holm_block(
        "mcnemar_p" if is_binary else "cluster_boot_p",
        "mcnemar_exact" if is_binary else "cluster_bootstrap",
    )
    holm_durkalski = _holm_block("durkalski_p", "durkalski_clustered_mcnemar") if is_binary else None

    out: dict[str, Any] = {
        "status": "ok",
        "n": n,
        "is_binary": is_binary,
        "arms": arms_out,
        "swiglu_2x2_simplex": simplex,
        "mc10_sign_amp_support_decomp": mc10_decomp,
        "topk_2x2_interaction_I_Sk": topk_interaction,
        "contrasts": contrasts,
        "holm_bonferroni_primary_family": holm_primary,
    }
    if holm_durkalski is not None:
        out["holm_bonferroni_durkalski_family"] = holm_durkalski
    if dual_simplex is not None:
        out["dual_pos_2x2_simplex"] = dual_simplex
    return out


# ---------------------------------------------------------------------------
# 9. Donor Stage Cache Loader (Strict Hash Discipline — Confound 5)
# ---------------------------------------------------------------------------


def _try_load_donor_stage_cache(
    cache_path: Path,
    *,
    donor_name: str,
    l_A: int,
    n_fit: int,
    dataset_manifest_sha256: str,
    fit_fact_ids: Sequence[str],
    test_fact_ids: Sequence[str],
    max_new_tokens: int,
    is_syn: bool,
    dryrun_dtype: str,
) -> tuple[dict[str, Any] | None, str]:
    """Validate & load `stage_donor.pt` with strict full key discipline (accepts exp9a, exp7, exp5_moe)."""
    if not cache_path.is_file():
        return None, f"cache file not found at {cache_path}"
    cached = load_torch(cache_path, map_location="cpu")
    if not isinstance(cached, dict):
        return None, "cache payload is not a dict"

    sv = cached.get("schema_version")
    if sv not in COMPATIBLE_DONOR_CACHE_SCHEMAS:
        return None, f"schema_version mismatch ({sv!r} not in {COMPATIBLE_DONOR_CACHE_SCHEMAS})"

    req = ("donor_pass_t0", "donor_fit_ext", "donor_test_ext", "donor_meta", "dataset_manifest_sha256")
    missing = [k for k in req if k not in cached]
    if missing:
        return None, f"missing keys {missing}"

    ck = cached.get("cache_key", {})
    if not isinstance(ck, dict):
        return None, "missing cache_key metadata"
    if ck.get("donor") != donor_name:
        return None, f"donor mismatch ({ck.get('donor')!r} != {donor_name!r})"
    if ck.get("l_A") != int(l_A):
        return None, f"l_A mismatch ({ck.get('l_A')!r} != {int(l_A)!r})"
    if ck.get("n_fit") != int(n_fit):
        return None, f"n_fit mismatch ({ck.get('n_fit')!r} != {int(n_fit)!r})"
    if cached.get("dataset_manifest_sha256") != dataset_manifest_sha256:
        return None, f"manifest_sha256 mismatch ({cached.get('dataset_manifest_sha256')!r} != {dataset_manifest_sha256!r})"
    if bool(ck.get("dryrun_synthetic", False)) != bool(is_syn):
        return None, f"dryrun_synthetic mismatch ({ck.get('dryrun_synthetic')!r} != {is_syn!r})"
    if is_syn and str(ck.get("dryrun_dtype", "float32")) != str(dryrun_dtype):
        return None, f"dryrun_dtype mismatch ({ck.get('dryrun_dtype')!r} != {dryrun_dtype!r})"
    if is_syn and ck.get("synthetic_seed_tag") != "v4_exp7_donor":
        return None, f"synthetic_seed_tag mismatch ({ck.get('synthetic_seed_tag')!r} != 'v4_exp7_donor')"
    if ck.get("max_new_tokens") is not None and int(ck["max_new_tokens"]) != int(max_new_tokens):
        return None, f"max_new_tokens mismatch ({ck.get('max_new_tokens')!r} != {int(max_new_tokens)!r})"
    if list(ck.get("fit_fact_ids", [])) != list(fit_fact_ids):
        return None, "fit_fact_ids sequence mismatch"
    if list(ck.get("test_fact_ids", [])) != list(test_fact_ids):
        return None, "test_fact_ids sequence mismatch"

    return cached, f"ok ({sv})"


# ---------------------------------------------------------------------------
# 10. CLI & Main EXP-9A Runner
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KEYGRAFT Wave v8 EXP-9A: Complete MC-1/2/3/9/10 SwiGLU Micro-Router & Dual-Position Causal Isolation Suite"
    )
    parser.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--recipient", type=str, default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--l-a", type=int, default=None, help="Donor layer index (default: 8 real, 1 synthetic)")
    parser.add_argument("--l-b", type=int, default=None, help="Recipient layer index (default: 5 real, 1 synthetic)")
    parser.add_argument("--out-dir", type=str, default="results/keygraft/v8_exp9a_swiglu")
    parser.add_argument("--n-fit", type=int, default=5000, help="Stratified POOL_FIT count for Procrustes")
    parser.add_argument("--max-pairs", type=int, default=350, help="Max TEST_BOTH_KNOWN swap pairs")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=2000, help="Cluster bootstrap draws (50 in synthetic dryrun)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--linalg-device", type=str, default="auto", help="Procrustes fp64 SVD device ('auto'|'cpu'|'cuda')")
    parser.add_argument("--device-map", type=str, choices=("single", "auto"), default="single")
    parser.add_argument(
        "--also-eval-dual-pos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate Block C position-matched dual-pos & t_ans-only factorial (default: True)",
    )
    parser.add_argument(
        "--eval-jlens-band",
        type=int,
        default=5,
        help="Number of post-layers for Block B simultaneous J-Lens vs Forward-Deficit causal band (default: 5; 0 disables)",
    )
    parser.add_argument("--moe-primary-k", type=int, default=None, help="Primary MoE per-expert k (default: 8 real, 6 synthetic)")
    parser.add_argument("--dense-primary-k", type=int, default=None, help="Primary Dense MLP k (default: 64 real, 24 synthetic)")
    parser.add_argument("--q2pi-seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume Donor Pass 1 from stage_donor.pt if compatible")
    parser.add_argument("--donor-cache", type=str, default=None, help="Optional explicit path to stage_donor.pt")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Fast synthetic CPU/GPU verification")
    parser.add_argument("--synthetic-moe", action="store_true", help="Use MoE synthetic recipient in --dryrun-synthetic")
    parser.add_argument(
        "--dryrun-dtype",
        "--dtype",
        dest="dryrun_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
    )
    return parser.parse_args(argv)


def run_exp9a_swiglu(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_start = time.perf_counter()
    elapsed_by_stage: dict[str, float] = {}

    device = resolve_device(args.device)
    if args.dryrun_synthetic and args.device == "auto":
        device = torch.device("cpu")
    linalg_dev = resolve_linalg_device(args.linalg_device)
    dryrun_dtype_str = str(getattr(args, "dryrun_dtype", "float32"))
    syn_dtype = torch.bfloat16 if dryrun_dtype_str == "bfloat16" else torch.float32
    also_eval_dual_pos = bool(getattr(args, "also_eval_dual_pos", True))
    eval_jlens_band = max(0, int(getattr(args, "eval_jlens_band", 5)))
    resume_flag = bool(getattr(args, "resume", False))
    donor_cache_arg = getattr(args, "donor_cache", None)
    is_syn = bool(args.dryrun_synthetic)
    syn_moe = bool(getattr(args, "synthetic_moe", False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    l_A = int(args.l_a) if args.l_a is not None else (1 if is_syn else 8)
    l_B = int(args.l_b) if args.l_b is not None else (1 if is_syn else 5)
    n_boot = min(int(args.n_boot), 50) if is_syn else int(args.n_boot)

    donor_name = "synthetic_donor_dense_d32" if is_syn else str(args.donor)
    recip_name = (
        ("synthetic_recip_moe_d40" if syn_moe else "synthetic_recip_dense_d40")
        if is_syn
        else str(args.recipient)
    )
    print(
        f"[v8 EXP-9A SwiGLU] donor={donor_name} (L{l_A}) -> recipient={recip_name} (L{l_B}) | "
        f"n_fit={args.n_fit} | max_pairs={args.max_pairs} | dual_pos={also_eval_dual_pos} | "
        f"jlens_band={eval_jlens_band} | device={device} | linalg_dev={linalg_dev} | "
        f"dryrun_dtype={dryrun_dtype_str} | out_dir={out_dir}"
    )

    # ------------------------------------------------------------------
    # Step 0: Tokenizers & Filtered PopQA Dataset (exact exp5/exp7 parity)
    # ------------------------------------------------------------------
    if is_syn:
        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=1024)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=1024)
    else:
        print("[v8 EXP-9A] Loading donor & recipient tokenizers...")
        tok_A = load_hf_tokenizer_v4(donor_name)
        tok_B = load_hf_tokenizer_v4(recip_name)

    facts, drop_report = load_popqa_filtered(tok_A, tok_B, dryrun_synthetic=is_syn)
    dataset_summary = summarize_dataset(facts)
    dataset_manifest_sha256 = str(
        dataset_summary.get("manifest_sha256") or compute_dataset_manifest_sha256(facts)
    )
    pool_fit_all = [f for f in facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in facts if f.split == "POOL_TEST"]
    fit_facts = select_stratified_fit_facts(pool_fit_all, n_fit=int(args.n_fit))
    test_facts = list(pool_test_all)
    if is_syn:
        test_facts = test_facts[:48]
    test_idx_map = {f.fact_id: i for i, f in enumerate(test_facts)}
    fit_fact_ids = [f.fact_id for f in fit_facts]
    test_fact_ids = [f.fact_id for f in test_facts]

    print(
        f"[v8 EXP-9A] PopQA filtered: total={len(facts)} | POOL_FIT_sel={len(fit_facts)}/{len(pool_fit_all)} "
        f"| POOL_TEST={len(test_facts)} | manifest={dataset_manifest_sha256[:12]}..."
    )

    # ------------------------------------------------------------------
    # Step 1: Donor Pass 1 (with atomic `stage_donor.pt` reuse) -> FREE DONOR A!
    # ------------------------------------------------------------------
    t_s1 = time.perf_counter()
    default_donor_cache_path = out_dir / "stage_donor.pt"
    donor_cache_read_path = Path(donor_cache_arg) if donor_cache_arg else default_donor_cache_path
    donor_cache_hit = False

    donor_pass_t0: dict[str, bool]
    donor_fit_ext: dict[str, Any]
    donor_test_ext: dict[str, Any]
    donor_meta: dict[str, Any]

    if resume_flag or (donor_cache_arg is not None):
        cached_donor, cache_reason = _try_load_donor_stage_cache(
            donor_cache_read_path,
            donor_name=donor_name,
            l_A=l_A,
            n_fit=int(args.n_fit),
            dataset_manifest_sha256=dataset_manifest_sha256,
            fit_fact_ids=fit_fact_ids,
            test_fact_ids=test_fact_ids,
            max_new_tokens=int(args.max_new_tokens),
            is_syn=is_syn,
            dryrun_dtype=dryrun_dtype_str,
        )
        if cached_donor is not None:
            donor_cache_hit = True
            donor_pass_t0 = cached_donor["donor_pass_t0"]
            donor_fit_ext = cached_donor["donor_fit_ext"]
            donor_test_ext = cached_donor["donor_test_ext"]
            donor_meta = dict(cached_donor["donor_meta"])
            print(f"[v8 EXP-9A][Pass 1] DONOR CACHE HIT ({donor_cache_read_path}, {cache_reason}) — skipping Donor A!")
        else:
            print(f"[v8 EXP-9A][Pass 1] Donor cache miss ({cache_reason}); running fresh Donor A Pass 1...")

    if not donor_cache_hit:
        print(f"[v8 EXP-9A][Pass 1] Loading Donor A: {donor_name}...")
        if is_syn:
            from studies.keygraft.dryrun import SyntheticCausalLM

            donor: nn.Module = SyntheticCausalLM(
                vocab_size=1024,
                hidden_size=32,
                intermediate_size=96,
                num_layers=4,
                is_moe=False,
                seed_tag="v4_exp7_donor",
            ).to(device=device, dtype=syn_dtype)
        else:
            donor = load_hf_causal_lm_v4(donor_name, device=device, device_map_mode=args.device_map)

        donor_adapter = inspect_model(donor, warn_on_post_norm=True)
        if not (0 <= l_A < donor_adapter.n_layers):
            raise ValueError(f"l_A={l_A} out of range for donor with {donor_adapter.n_layers} layers")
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
            donor,
            tok_A,
            test_facts,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=not is_syn,
            label="donor_A",
        )
        donor_fit_ext = extract_layer_states_and_active_energy(
            donor_adapter,
            tok_A,
            fit_facts,
            l_A,
            batch_size=int(args.batch_size),
            device=device,
            accumulate_active_energy=False,
            label="donor_A_fit",
        )
        donor_test_ext = extract_layer_states_and_active_energy(
            donor_adapter,
            tok_A,
            test_facts,
            l_A,
            batch_size=int(args.batch_size),
            device=device,
            accumulate_active_energy=False,
            label="donor_A_test",
        )

        print("[v8 EXP-9A][Pass 1] Freeing Donor A completely from VRAM & RAM...")
        free_model_vram(donor)
        del donor_adapter
        del donor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        donor_stage_payload = {
            "schema_version": DONOR_STAGE_CACHE_SCHEMA_VERSION,
            "donor_pass_t0": donor_pass_t0,
            "donor_fit_ext": donor_fit_ext,
            "donor_test_ext": donor_test_ext,
            "w_down_A_cpu": None,
            "donor_active_energy_cpu": None,
            "donor_meta": donor_meta,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "cache_key": {
                "donor": donor_name,
                "l_A": int(l_A),
                "n_fit": int(args.n_fit),
                "n_fit_actual": len(fit_facts),
                "n_test_actual": len(test_facts),
                "max_new_tokens": int(args.max_new_tokens),
                "dryrun_synthetic": is_syn,
                "synthetic_seed_tag": "v4_exp7_donor" if is_syn else None,
                "dryrun_dtype": dryrun_dtype_str,
                "dataset_manifest_sha256": dataset_manifest_sha256,
                "fit_fact_ids": fit_fact_ids,
                "test_fact_ids": test_fact_ids,
            },
        }
        atomic_save_torch(default_donor_cache_path, donor_stage_payload)
        if donor_cache_arg and donor_cache_read_path != default_donor_cache_path and not donor_cache_read_path.exists():
            atomic_save_torch(donor_cache_read_path, donor_stage_payload)
    elapsed_by_stage["donor_pass1"] = round(time.perf_counter() - t_s1, 2)

    # ------------------------------------------------------------------
    # Step 2: Load Recipient B -> Mandatory Fail-Fast `G_EXP9A_PARITY`!
    # ------------------------------------------------------------------
    t_s2 = time.perf_counter()
    print(f"[v8 EXP-9A][Pass 2] Loading Recipient B: {recip_name}...")
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        # 8 layers (l_B=1 -> 6 post-layers [2..7]) so default 5-layer J-Lens band is a genuine strict subset!
        recipient: nn.Module = SyntheticCausalLM(
            vocab_size=1024,
            hidden_size=40,
            intermediate_size=96,
            num_layers=8,
            is_moe=syn_moe,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=32,
            seed_tag="v8_exp9a_recip_moe" if syn_moe else "v8_exp9a_recip_dense",
        ).to(device=device, dtype=syn_dtype)
    else:
        recipient = load_hf_causal_lm_v4(recip_name, device=device, device_map_mode=args.device_map)

    adapter_B = inspect_model(recipient, warn_on_post_norm=True)
    if not (0 <= l_B < adapter_B.n_layers - 1):
        raise ValueError(f"l_B={l_B} must satisfy 0 <= l_B < L_B - 1 ({adapter_B.n_layers - 1})")
    post_layers = list(range(l_B + 1, adapter_B.n_layers))
    first_post_spec = adapter_B.get_layer(post_layers[0])
    recip_is_moe = bool(first_post_spec.is_moe)
    if recip_is_moe:
        post_layers = [l for l in post_layers if adapter_B.get_layer(l).is_moe]
    else:
        post_layers = [l for l in post_layers if adapter_B.get_layer(l).dense_mlp is not None]
    if not post_layers:
        raise ValueError(f"No valid SwiGLU post-layers found after l_B={l_B}")

    band_layers = post_layers[: min(eval_jlens_band, len(post_layers))] if eval_jlens_band > 0 else []
    d_fiber = int(first_post_spec.d_exp if recip_is_moe else first_post_spec.d_act)
    if recip_is_moe:
        primary_k = int(args.moe_primary_k) if args.moe_primary_k is not None else (6 if is_syn else 8)
        primary_k = max(1, min(primary_k, d_fiber - 1))
        audit_k_grid = sorted({k for k in ((2, 6, 12) if is_syn else (2, 8, 32)) if 1 <= k < d_fiber} | {primary_k})
    else:
        primary_k = int(args.dense_primary_k) if args.dense_primary_k is not None else (24 if is_syn else 64)
        primary_k = max(1, min(primary_k, d_fiber - 1))
        audit_k_grid = sorted({k for k in ((8, 24) if is_syn else (16, 64, 256)) if 1 <= k < d_fiber} | {primary_k})

    recip_sanity = run_startup_sanity(recipient, tok_B, device=device)

    print(
        f"[v8 EXP-9A][G_EXP9A_PARITY] Verifying hardened parity across {len(post_layers)} post_layers "
        f"& {len(band_layers)} band_layers (is_moe={recip_is_moe}, D={d_fiber}, k={primary_k}, dual={also_eval_dual_pos})..."
    )
    g_exp9a_parity = run_g_exp9a_parity_check(
        adapter_B,
        tok_B,
        test_facts[:3],
        l_B=l_B,
        post_layers=post_layers,
        band_layers=band_layers,
        device=device,
        primary_k=primary_k,
        n_prompts=3,
        check_dual_pos=also_eval_dual_pos,
    )
    print(
        f"[v8 EXP-9A][G_EXP9A_PARITY] PASSED! observe={g_exp9a_parity['observe_only_max_abs_logit_diff']:.1e} | "
        f"delta_max={g_exp9a_parity['max_abs_logit_diff']:.3e} | "
        f"off_pos={g_exp9a_parity['external_off_pos_max_drift']:.1e} | "
        f"mono_ok={g_exp9a_parity['monotone_gate_invariance_ok']} | "
        f"write_ok={g_exp9a_parity['write_energy_match_ok']} | "
        f"jlens_ok={g_exp9a_parity['jlens_band_parity']['passed']} | "
        f"dual_ok={g_exp9a_parity['dual_pos_passed']}"
    )

    fused3d_syn_parity: dict[str, Any] | None = None
    if is_syn and recip_is_moe:
        fused3d_syn_parity = _verify_synthetic_fused3d_exp9a_parity(
            device, dtype=syn_dtype, check_dual_pos=also_eval_dual_pos
        )
    use_kv_cache = bool(g_exp9a_parity["supports_kv_cache"])
    elapsed_by_stage["parity_gate"] = round(time.perf_counter() - t_s2, 2)

    # ------------------------------------------------------------------
    # Step 3: Screen Recipient B -> TEST_BOTH_KNOWN Pairs -> Fit fp64 Procrustes R_out
    # ------------------------------------------------------------------
    t_s3 = time.perf_counter()
    recip_pass_t0, _ = screen_t0_recall_batched(
        recipient,
        tok_B,
        test_facts,
        max_new_tokens=int(args.max_new_tokens),
        batch_size=int(args.batch_size),
        device=device,
        use_kv_cache=use_kv_cache,
        label="recip_B",
    )
    test_both_known = [
        f for f in test_facts if donor_pass_t0.get(f.fact_id, False) and recip_pass_t0.get(f.fact_id, False)
    ]
    synthetic_bk_fallback = False
    if is_syn and len(test_both_known) < 8:
        synthetic_bk_fallback = True
        test_both_known = list(test_facts)

    all_bk_pairs = build_swap_pairs(test_both_known, seed="keygraft_v4_exp5_moe")
    max_pairs_eff = min(int(args.max_pairs), 12) if is_syn else int(args.max_pairs)
    test_pairs = subsample_pairs_deterministic(all_bk_pairs, max_pairs=max_pairs_eff)
    n_pairs = len(test_pairs)
    if n_pairs == 0:
        raise RuntimeError(
            f"Zero TEST_BOTH_KNOWN swap pairs! donor_hits={sum(donor_pass_t0.values())}, recip_hits={sum(recip_pass_t0.values())}"
        )

    recip_fit_ext = extract_layer_states_and_active_energy(
        adapter_B,
        tok_B,
        fit_facts,
        l_B,
        batch_size=int(args.batch_size),
        device=device,
        accumulate_active_energy=False,
        label="recip_B_fit",
    )
    recip_test_ext = extract_layer_states_and_active_energy(
        adapter_B,
        tok_B,
        test_facts,
        l_B,
        batch_size=int(args.batch_size),
        device=device,
        accumulate_active_energy=False,
        label="recip_B_test",
    )
    # Extract distinct h_out[t_ans] at Layer l_B for C11_self_swap_dual (Confound 4!)
    recip_test_h_out_ans: np.ndarray | None = None
    if also_eval_dual_pos:
        recip_test_h_out_ans = extract_layer_h_out_at_ans(
            adapter_B,
            tok_B,
            test_facts,
            l_B,
            batch_size=int(args.batch_size),
            device=device,
        )

    print(f"[v8 EXP-9A] Fitting fp64 Procrustes R_out & R_shuffled on {linalg_dev}...")
    map_out = fit_procrustes(donor_fit_ext["h_out"], recip_fit_ext["h_out"], device=linalg_dev).to("cpu")
    map_shuf = fit_shuffled_procrustes(
        donor_fit_ext["h_out"], recip_fit_ext["h_out"], seed="keygraft_v4_exp5_moe_shuf", device=linalg_dev
    ).to("cpu")
    elapsed_by_stage["recipient_screen_fit"] = round(time.perf_counter() - t_s3, 2)

    # ------------------------------------------------------------------
    # Step 4: Single-Pass Clean Target SwiGLU Reference Capture (p_subj + t_ans)
    # ------------------------------------------------------------------
    t_s4 = time.perf_counter()
    unique_targets: dict[str, FactRecord] = {t_f.fact_id: t_f for _, t_f in test_pairs}
    uniq_target_ids = sorted(unique_targets.keys())
    uniq_prompt_ids: list[list[int]] = []
    uniq_subj_pos: list[int] = []
    for tid in uniq_target_ids:
        tf = unique_targets[tid]
        pr, sp = tf.get_prompt_and_span("T0")
        uniq_subj_pos.append(locate_subject_last_token(tok_B, pr, tf.subj, char_span=sp))
        uniq_prompt_ids.append(list(tok_B(pr, add_special_tokens=True)["input_ids"]))

    need_capture_ans = also_eval_dual_pos or recip_is_moe
    print(
        f"[v8 EXP-9A] Capturing clean target SwiGLU (g_self, u_self) for {len(uniq_target_ids)} unique targets "
        f"across {len(post_layers)} layers (capture_ans={need_capture_ans})..."
    )
    uniq_refs = capture_swiglu_targets_for_prompts(
        adapter_B,
        uniq_prompt_ids,
        uniq_subj_pos,
        post_layers,
        batch_size=int(args.batch_size),
        device=device,
        capture_ans=need_capture_ans,
    )
    target_refs_by_id = {tid: ref for tid, ref in zip(uniq_target_ids, uniq_refs)}
    elapsed_by_stage["target_capture"] = round(time.perf_counter() - t_s4, 2)

    # ------------------------------------------------------------------
    # Step 5: Causal Sweeps Across Blocks A, B, and C (Atomic arms_progress.json)
    # ------------------------------------------------------------------
    target_indices_p = [test_idx_map[t.fact_id] for _, t in test_pairs]
    z_A_targets = torch.from_numpy(donor_test_ext["h_out"][target_indices_p])
    z_B_targets = torch.from_numpy(recip_test_ext["h_out"][target_indices_p])
    z_B_targets_ans = (
        torch.from_numpy(recip_test_h_out_ans[target_indices_p])
        if recip_test_h_out_ans is not None
        else None
    )
    z_hat_out = map_key(z_A_targets, map_out, mode="push")
    z_hat_shuf = map_key(z_A_targets, map_shuf, mode="push")

    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] = {}
    rand_idx_cache: dict[tuple[Any, ...], torch.Tensor] = {}
    offline_auditor = OfflineExp9aSwiGLUAuditor(
        adapter_B,
        post_layers,
        audit_k_grid=audit_k_grid,
        q2pi_seed=int(args.q2pi_seed),
        q2pi_cache=q2pi_cache,
    )

    arm_results: dict[str, dict[str, Any]] = {}
    all_pair_indices = list(range(n_pairs))
    arms_progress_path = out_dir / "arms_progress.json"
    arms_progress: dict[str, Any] = {}

    def _record_progress(arm_name: str, block_tag: str, res: dict[str, Any]) -> None:
        arms_progress[arm_name] = {
            "block": block_tag,
            "clean_no_bcd": float(np.mean(res["acc_clean_no_bcd"])),
            "raw": float(np.mean(res["acc_raw"])),
            "obj_only": float(np.mean(res["acc_obj_only"])),
            "mean_logp_step0": float(np.mean(res["logp_step0"])),
            "mean_logp_obj_mean": float(np.mean(res["logp_obj_mean"])),
        }
        atomic_write_json(arms_progress_path, arms_progress)

    # ---- Block A: MC-10a/b Sign x Amplitude x Support & G01_norm_matched ----
    t_ba = time.perf_counter()
    block_a_specs: list[tuple[str, torch.Tensor | None, str | None, str, int]] = [
        ("base", None, None, "subj", primary_k),
        ("C_shuf", z_hat_shuf, None, "subj", primary_k),
        ("G00", z_hat_out, "observe_only", "subj", primary_k),
    ]
    if recip_is_moe:
        block_a_specs.append(("C10_router", z_hat_out, "oracle_router_only", "subj", primary_k))
    block_a_specs.extend(
        [
            ("G10", z_hat_out, "swiglu_gate_only", "subj", primary_k),
            ("G01", z_hat_out, "swiglu_up_only", "subj", primary_k),
            ("G01_norm_matched", z_hat_out, "swiglu_up_only_norm_matched", "subj", primary_k),
            ("G11", z_hat_out, "swiglu_both", "subj", primary_k),
            ("C11_self_swap", z_B_targets, None, "subj", primary_k),
            ("G10_sign_only", z_hat_out, "gate_sign_only", "subj", primary_k),
            ("G10_full_flat_rms", z_hat_out, "gate_full_flat_rms", "subj", primary_k),
            ("G10_topk_sign_only", z_hat_out, "gate_topk_sign_only", "subj", primary_k),
            ("G10_topk_mag_only", z_hat_out, "gate_topk_mag_only", "subj", primary_k),
            ("G10_topk_abs_full", z_hat_out, "gate_topk_abs_full", "subj", primary_k),
            ("G10_topk_bin", z_hat_out, "gate_topk_bin", "subj", primary_k),
        ]
    )
    block_a_names: list[str] = []
    for arm_name, z_mat, c_mode, c_pos, k_arg in block_a_specs:
        print(f"[v8 EXP-9A][Block A] Running `{arm_name}` (n={n_pairs}, mode={c_mode}, k={k_arg})...")
        res = evaluate_exp9a_arm(
            adapter_B,
            tok_B,
            test_pairs,
            all_pair_indices,
            arm_name=arm_name,
            l_B=l_B,
            hook_layers=post_layers,
            z_swap_all=z_mat,
            dual_swap_pair=None,
            clamp_mode=c_mode,
            target_refs_by_id=target_refs_by_id,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=use_kv_cache,
            clamp_positions=c_pos,
            k=k_arg,
            q2pi_seed=int(args.q2pi_seed),
            q2pi_cache=q2pi_cache,
            rand_idx_cache=rand_idx_cache,
            offline_auditor=offline_auditor if arm_name == "G00" else None,
        )
        arm_results[arm_name] = res
        block_a_names.append(arm_name)
        _record_progress(arm_name, "A", res)
    offline_audit_summary = offline_auditor.finalize(n_pairs=n_pairs)
    elapsed_by_stage["block_a_arms"] = round(time.perf_counter() - t_ba, 2)

    # ---- Block B: MC-10c Random Native Write-Matched + 5-Layer J-Lens Band ----
    t_bb = time.perf_counter()
    block_b_names: list[str] = []
    for arm_name, c_mode in (
        ("S_nat_k", "sparse_nat_def"),
        ("S_q2pi_exp_write_k", "sparse_q2pi_exp_write"),
        ("S_rand_write_matched_k", "sparse_rand_write_matched"),
    ):
        print(f"[v8 EXP-9A][Block B] Running `{arm_name}` across all {len(post_layers)} post_layers (k={primary_k})...")
        res = evaluate_exp9a_arm(
            adapter_B,
            tok_B,
            test_pairs,
            all_pair_indices,
            arm_name=arm_name,
            l_B=l_B,
            hook_layers=post_layers,
            z_swap_all=z_hat_out,
            dual_swap_pair=None,
            clamp_mode=c_mode,
            target_refs_by_id=target_refs_by_id,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=use_kv_cache,
            clamp_positions="subj",
            k=primary_k,
            q2pi_seed=int(args.q2pi_seed),
            q2pi_cache=q2pi_cache,
            rand_idx_cache=rand_idx_cache,
        )
        arm_results[arm_name] = res
        block_b_names.append(arm_name)
        _record_progress(arm_name, "B", res)

    jlens_band_diag: dict[str, Any] = {"applicable": False, "band_layers": []}
    if band_layers:
        t_jl = time.perf_counter()
        print(
            f"[v8 EXP-9A][Block B] Extracting simultaneous 1-backward J-Lens grads across "
            f"{len(band_layers)} band_layers {band_layers} (n={n_pairs})..."
        )
        jlens_grads_by_layer, jlens_band_diag = extract_jlens_band_grads(
            adapter_B,
            tok_B,
            test_pairs,
            l_B=l_B,
            band_layers=band_layers,
            z_swap_all=z_hat_out,
            target_refs_by_id=target_refs_by_id,
            primary_k=primary_k,
            device=device,
            q2pi_seed=int(args.q2pi_seed),
            q2pi_cache=q2pi_cache,
        )
        elapsed_by_stage["jlens_band_grads"] = round(time.perf_counter() - t_jl, 2)

        for arm_name, c_mode, use_jgrads in (
            ("S_nat_band_k", "sparse_nat_def", False),
            ("S_q2pi_band_fwd_write_k", "sparse_q2pi_exp_write", False),
            ("S_jlens_band_k", "sparse_jlens_nat", True),
            ("S_q2pi_band_jlens_write_k", "sparse_jlens_q2pi_write", True),
        ):
            print(f"[v8 EXP-9A][Block B] Running band arm `{arm_name}` on layers {band_layers} (k={primary_k})...")
            res = evaluate_exp9a_arm(
                adapter_B,
                tok_B,
                test_pairs,
                all_pair_indices,
                arm_name=arm_name,
                l_B=l_B,
                hook_layers=band_layers,
                z_swap_all=z_hat_out,
                dual_swap_pair=None,
                clamp_mode=c_mode,
                target_refs_by_id=target_refs_by_id,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                device=device,
                use_kv_cache=use_kv_cache,
                clamp_positions="subj",
                k=primary_k,
                q2pi_seed=int(args.q2pi_seed),
                q2pi_cache=q2pi_cache,
                rand_idx_cache=rand_idx_cache,
                jlens_grads_by_layer=jlens_grads_by_layer if use_jgrads else None,
            )
            arm_results[arm_name] = res
            block_b_names.append(arm_name)
            _record_progress(arm_name, "B", res)
    elapsed_by_stage["block_b_arms"] = round(time.perf_counter() - t_bb, 2)

    # ---- Block C: MC-1/2/3/9 Complete Position-Matched Dual-Pos & t_ans-Only Factorial ----
    t_bc = time.perf_counter()
    block_c_names: list[str] = []
    if also_eval_dual_pos:
        assert z_B_targets_ans is not None
        # G00_dual has zero post-layer clamping -> bit-identical to G00!
        g00_copy = dict(arm_results["G00"])
        g00_copy["arm"] = "G00_dual"
        g00_copy["clamp_positions"] = "subj_and_ans"
        g00_copy["samples"] = [dict(s, arm="G00_dual", clamp_positions="subj_and_ans") for s in arm_results["G00"]["samples"]]
        arm_results["G00_dual"] = g00_copy
        block_c_names.append("G00_dual")
        _record_progress("G00_dual", "C", g00_copy)

        # (arm_name, z_swap_all, dual_swap_pair, clamp_mode, clamp_pos)
        block_c_specs: list[tuple[str, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None, str | None, str]] = [
            ("C11_self_swap_dual", None, (z_B_targets, z_B_targets_ans), None, "subj_and_ans"),
            ("G10_dual", z_hat_out, None, "swiglu_gate_only", "subj_and_ans"),
            ("G01_dual", z_hat_out, None, "swiglu_up_only", "subj_and_ans"),
            ("G11_dual", z_hat_out, None, "swiglu_both", "subj_and_ans"),
            ("G10_ans_only", z_hat_out, None, "swiglu_gate_only", "ans"),
            ("G01_ans_only", z_hat_out, None, "swiglu_up_only", "ans"),
            ("G11_ans_only", z_hat_out, None, "swiglu_both", "ans"),
            ("G10_ans_only_no_key", None, None, "swiglu_gate_only", "ans"),
        ]
        if recip_is_moe:
            block_c_specs.extend(
                [
                    ("C10_router_ans_only", z_hat_out, None, "oracle_router_only", "ans"),
                    ("C10_router_dual", z_hat_out, None, "oracle_router_only", "subj_and_ans"),
                ]
            )

        for arm_name, z_mat, d_pair, c_mode, c_pos in block_c_specs:
            print(f"[v8 EXP-9A][Block C] Running `{arm_name}` (mode={c_mode}, pos={c_pos})...")
            res = evaluate_exp9a_arm(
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
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                device=device,
                use_kv_cache=use_kv_cache,
                clamp_positions=c_pos,
                k=primary_k,
                q2pi_seed=int(args.q2pi_seed),
                q2pi_cache=q2pi_cache,
                rand_idx_cache=rand_idx_cache,
            )
            arm_results[arm_name] = res
            block_c_names.append(arm_name)
            _record_progress(arm_name, "C", res)
    elapsed_by_stage["block_c_arms"] = round(time.perf_counter() - t_bc, 2)

    # ------------------------------------------------------------------
    # Step 6: Complete Statistics, Write-Norm Audit, Hypothesis Checks & Persistence
    # ------------------------------------------------------------------
    t_s6 = time.perf_counter()
    all_evaluated_arms = block_a_names + block_b_names + block_c_names
    base_lp0 = arm_results["base"]["logp_step0"]
    base_lpm = arm_results["base"]["logp_obj_mean"]
    all_samples: list[dict[str, Any]] = []
    for arm_name in all_evaluated_arms:
        res = arm_results[arm_name]
        for i, rec in enumerate(res["samples"]):
            rec["delta_logp_step0"] = float(res["logp_step0"][i] - base_lp0[i])
            rec["delta_logp_obj_mean"] = float(res["logp_obj_mean"][i] - base_lpm[i])
        all_samples.extend(res["samples"])

    # Runtime fp32 write-norm matching audit for ALL write-matched arms!
    write_matched_arms = (
        "G01_norm_matched",
        "S_q2pi_exp_write_k",
        "S_rand_write_matched_k",
        "S_q2pi_band_fwd_write_k",
        "S_q2pi_band_jlens_write_k",
    )
    write_energy_audit: dict[str, Any] = {}
    for arm_name in write_matched_arms:
        if arm_name not in arm_results:
            continue
        errs = arm_results[arm_name]["write_norm_rel_errs"]
        mx = float(max(errs)) if errs else float("inf")
        mn = float(np.mean(errs)) if errs else float("inf")
        ok_w = bool(len(errs) > 0 and mx < 1e-5)
        write_energy_audit[arm_name] = {
            "n_checked": len(errs),
            "max_rel_err_fp32": mx,
            "mean_rel_err_fp32": mn,
            "tol": 1e-5,
            "passed": ok_w,
        }
        if not ok_w:
            raise RuntimeError(f"[EXP-9A WRITE-NORM AUDIT FAILED] arm={arm_name}: n={len(errs)}, max_rel_err={mx:.3e}")

    pair_clusters = [t.obj_id for _, t in test_pairs]
    pair_strata = [t.relation for _, t in test_pairs]
    pair_target_ids = [t.fact_id for _, t in test_pairs]
    type_i_mask = np.array([t.relation_type == "Type-I" for _, t in test_pairs], dtype=bool)
    type_ii_mask = np.array([t.relation_type == "Type-II" for _, t in test_pairs], dtype=bool)
    alias_profiles = [fact_alias_profile(t.obj, t.possible_answers) for _, t in test_pairs]
    has_cd_arr = np.array([1 if p["has_cd"] else 0 for p in alias_profiles], dtype=np.int8)
    has_bcd_arr = np.array([1 if p["has_bcd"] else 0 for p in alias_profiles], dtype=np.int8)
    no_bcd_fact_mask = has_bcd_arr == 0
    all_mask = np.ones(n_pairs, dtype=bool)

    slice_defs: tuple[tuple[str, str, np.ndarray, bool, bool, str], ...] = (
        ("all_pairs__clean_no_bcd", "acc_clean_no_bcd", all_mask, True, False, "all_nobcd"),
        ("all_pairs__raw", "acc_raw", all_mask, True, False, "all_raw"),
        ("all_pairs__clean_no_cd", "acc_clean_no_cd", all_mask, True, False, "all_nocd"),
        ("all_pairs__obj_only", "acc_obj_only", all_mask, True, False, "all_obj"),
        ("type_I__clean_no_bcd", "acc_clean_no_bcd", type_i_mask, True, False, "t1_nobcd"),
        ("type_II__clean_no_bcd", "acc_clean_no_bcd", type_ii_mask, True, False, "t2_nobcd"),
        ("continuous_all__delta_logp_step0", "logp_step0", all_mask, False, True, "all_dlp0"),
        ("continuous_all__delta_logp_obj_mean", "logp_obj_mean", all_mask, False, True, "all_dlpm"),
    )

    stats_blocks: dict[str, Any] = {}
    has_band = len(band_layers) > 0
    for sname, mkey, msk, is_bin, sub_b, stag in slice_defs:
        idxs = np.where(msk)[0]
        if idxs.size < 2:
            stats_blocks[sname] = {"status": "too_few_samples", "n": int(idxs.size)}
            continue
        base_v = arm_results["base"][mkey][idxs].astype(np.float64)
        vals = {
            a: (
                arm_results[a][mkey][idxs].astype(np.float64) - base_v
                if sub_b
                else arm_results[a][mkey][idxs].astype(np.float64)
            )
            for a in all_evaluated_arms
        }
        stats_blocks[sname] = _compute_exp9a_stats_block(
            vals,
            all_evaluated_arms,
            clusters=[pair_clusters[i] for i in idxs],
            strata=[pair_strata[i] for i in idxs],
            target_fact_ids=[pair_target_ids[i] for i in idxs],
            is_binary=is_bin,
            is_moe=recip_is_moe,
            has_band=has_band,
            has_dual=also_eval_dual_pos,
            n_boot=n_boot,
            seed_prefix=stag,
        )

    c00_routing_summary = (
        _summarize_routing_overlap_arrays(
            post_layers,
            arm_results["G00"]["shared_frac_by_layer"],
            arm_results["G00"]["jaccard_by_layer"],
            arm_results["G00"]["top1_match_by_layer"],
        )
        if recip_is_moe
        else None
    )
    c00_routing_summary_ans = (
        _summarize_routing_overlap_arrays(
            post_layers,
            arm_results["G00"]["ans_shared_frac_by_layer"],
            arm_results["G00"]["ans_jaccard_by_layer"],
            arm_results["G00"]["ans_top1_match_by_layer"],
        )
        if recip_is_moe
        else None
    )

    # Pre-registered Wave v8 EXP-9A Hypothesis Checks (`H9A_1` - `H9A_5`)
    bcd_s = stats_blocks.get("all_pairs__clean_no_bcd", {})
    t2_s = stats_blocks.get("type_II__clean_no_bcd", {})
    dlp0_s = stats_blocks.get("continuous_all__delta_logp_step0", {})

    def _get_c(blk: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        cons = blk.get("contrasts", {}) if isinstance(blk, Mapping) else {}
        return cons.get(key, {}) if isinstance(cons, Mapping) else {}

    bcd_mc10 = bcd_s.get("mc10_sign_amp_support_decomp", {}) if isinstance(bcd_s, Mapping) else {}
    dlp0_mc10 = dlp0_s.get("mc10_sign_amp_support_decomp", {}) if isinstance(dlp0_s, Mapping) else {}
    bcd_hb = bcd_s.get("holm_bonferroni_primary_family", {}).get("by_contrast", {}) if isinstance(bcd_s, Mapping) else {}
    bcd_hbd = bcd_s.get("holm_bonferroni_durkalski_family", {}).get("by_contrast", {}) if isinstance(bcd_s, Mapping) else {}
    bcd_dsx = bcd_s.get("dual_pos_2x2_simplex", {}) if isinstance(bcd_s, Mapping) else {}

    hypothesis_checks: dict[str, Any] = {
        "H9A_1_zero_amp_full_1bit_sign": {
            "G10_full_flat_rms_minus_G00_clean": _get_c(bcd_s, "G10_full_flat_rms_minus_G00").get("diff"),
            "G10_full_flat_rms_minus_G00_mcnemar_p": _get_c(bcd_s, "G10_full_flat_rms_minus_G00").get("mcnemar_p"),
            "G10_full_flat_rms_minus_G00_holm_p": bcd_hb.get("G10_full_flat_rms_minus_G00", {}).get("holm_adj_p"),
            "G10_full_flat_rms_minus_G00_durkalski_p": _get_c(bcd_s, "G10_full_flat_rms_minus_G00").get("durkalski_p"),
            "G10_full_flat_rms_minus_G00_dlp0": _get_c(dlp0_s, "G10_full_flat_rms_minus_G00").get("diff"),
            "G10_full_flat_rms_minus_G00_dlp0_boot_p": _get_c(dlp0_s, "G10_full_flat_rms_minus_G00").get("cluster_boot_p"),
            "G10_full_flat_rms_minus_G10_sign_only_clean": _get_c(bcd_s, "G10_full_flat_rms_minus_G10_sign_only").get("diff"),
            "G10_full_flat_rms_minus_G10_sign_only_dlp0": _get_c(dlp0_s, "G10_full_flat_rms_minus_G10_sign_only").get("diff"),
            "flat_rms_share_of_G10_clean": bcd_mc10.get("flat_rms_share_of_G10"),
            "flat_rms_share_of_G10_sign_only_clean": bcd_mc10.get("flat_rms_share_of_sign_only"),
            "flat_rms_share_of_G10_dlp0": dlp0_mc10.get("flat_rms_share_of_G10"),
            "flat_rms_share_of_G10_sign_only_dlp0": dlp0_mc10.get("flat_rms_share_of_sign_only"),
        },
        "H9A_2_bulk_tail_sign_and_topk_factorial": {
            "bulk_tail_share_of_sign_only_clean": bcd_mc10.get("bulk_tail_share_of_sign_only"),
            "bulk_tail_share_of_sign_only_dlp0": dlp0_mc10.get("bulk_tail_share_of_sign_only"),
            "topk_sign_share_of_G10_clean": bcd_mc10.get("topk_sign_share_of_G10"),
            "G10_sign_only_minus_G10_topk_sign_only_clean": _get_c(bcd_s, "G10_sign_only_minus_G10_topk_sign_only").get("diff"),
            "G10_sign_only_minus_G10_topk_sign_only_holm_p": bcd_hb.get("G10_sign_only_minus_G10_topk_sign_only", {}).get("holm_adj_p"),
            "G10_sign_only_minus_G10_topk_sign_only_durkalski_p": _get_c(bcd_s, "G10_sign_only_minus_G10_topk_sign_only").get("durkalski_p"),
            "G10_full_flat_rms_minus_G10_topk_mag_only_clean": _get_c(bcd_s, "G10_full_flat_rms_minus_G10_topk_mag_only").get("diff"),
            "G10_full_flat_rms_minus_G10_topk_mag_only_mcnemar_p": _get_c(bcd_s, "G10_full_flat_rms_minus_G10_topk_mag_only").get("mcnemar_p"),
            "G10_full_flat_rms_minus_G10_topk_mag_only_dlp0": _get_c(dlp0_s, "G10_full_flat_rms_minus_G10_topk_mag_only").get("diff"),
            "G10_full_flat_rms_minus_G10_topk_mag_only_dlp0_boot_p": _get_c(dlp0_s, "G10_full_flat_rms_minus_G10_topk_mag_only").get("cluster_boot_p"),
            "G10_sign_only_minus_G10_topk_mag_only_clean": _get_c(bcd_s, "G10_sign_only_minus_G10_topk_mag_only").get("diff"),
            "bilinear_interaction_I_Sk_clean": (bcd_s.get("topk_2x2_interaction_I_Sk", {}) if isinstance(bcd_s, Mapping) else {}).get("point"),
            "bilinear_interaction_I_Sk_dlp0": (dlp0_s.get("topk_2x2_interaction_I_Sk", {}) if isinstance(dlp0_s, Mapping) else {}).get("point"),
            "bilinear_interaction_I_Sk_dlp0_boot_p": (dlp0_s.get("topk_2x2_interaction_I_Sk", {}) if isinstance(dlp0_s, Mapping) else {}).get("cluster_boot_p"),
        },
        "H9A_3_g01_norm_matched_law_iv": {
            "n_post_layers": len(post_layers),
            "G01_norm_matched_minus_G00_clean": _get_c(bcd_s, "G01_norm_matched_minus_G00").get("diff"),
            "G01_norm_matched_minus_G00_mcnemar_p": _get_c(bcd_s, "G01_norm_matched_minus_G00").get("mcnemar_p"),
            "G01_norm_matched_minus_G00_durkalski_p": _get_c(bcd_s, "G01_norm_matched_minus_G00").get("durkalski_p"),
            "G01_norm_matched_minus_G00_type_II_clean": _get_c(t2_s, "G01_norm_matched_minus_G00").get("diff"),
            "G01_norm_matched_minus_G01_clean": _get_c(bcd_s, "G01_norm_matched_minus_G01").get("diff"),
            "G01_norm_matched_minus_G01_mcnemar_p": _get_c(bcd_s, "G01_norm_matched_minus_G01").get("mcnemar_p"),
            "G10_minus_G01_norm_matched_clean": _get_c(bcd_s, "G10_minus_G01_norm_matched").get("diff"),
            "G10_minus_G01_norm_matched_mcnemar_p": _get_c(bcd_s, "G10_minus_G01_norm_matched").get("mcnemar_p"),
            "G10_minus_G01_norm_matched_holm_p": bcd_hb.get("G10_minus_G01_norm_matched", {}).get("holm_adj_p"),
            "G10_minus_G01_norm_matched_durkalski_p": _get_c(bcd_s, "G10_minus_G01_norm_matched").get("durkalski_p"),
            "write_norm_max_rel_err_fp32": write_energy_audit.get("G01_norm_matched", {}).get("max_rel_err_fp32"),
        },
        "H9A_4_rand_native_and_5layer_jlens": {
            "primary_k": primary_k,
            "band_layers": band_layers,
            "S_nat_k_minus_S_rand_write_matched_k_clean": _get_c(bcd_s, "S_nat_k_minus_S_rand_write_matched_k").get("diff"),
            "S_nat_k_minus_S_rand_write_matched_k_holm_p": bcd_hb.get("S_nat_k_minus_S_rand_write_matched_k", {}).get("holm_adj_p"),
            "S_nat_k_minus_S_rand_write_matched_k_durkalski_p": _get_c(bcd_s, "S_nat_k_minus_S_rand_write_matched_k").get("durkalski_p"),
            "S_rand_write_matched_k_minus_G00_clean": _get_c(bcd_s, "S_rand_write_matched_k_minus_G00").get("diff"),
            "S_nat_k_minus_S_q2pi_exp_write_k_clean": _get_c(bcd_s, "S_nat_k_minus_S_q2pi_exp_write_k").get("diff"),
            "S_jlens_band_k_minus_S_nat_band_k_clean": _get_c(bcd_s, "S_jlens_band_k_minus_S_nat_band_k").get("diff"),
            "S_jlens_band_k_minus_S_nat_band_k_dlp0": _get_c(dlp0_s, "S_jlens_band_k_minus_S_nat_band_k").get("diff"),
            "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k_clean": _get_c(bcd_s, "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k").get("diff"),
            "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k_holm_p": bcd_hb.get("S_jlens_band_k_minus_S_q2pi_band_jlens_write_k", {}).get("holm_adj_p"),
            "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k_durkalski_p": _get_c(bcd_s, "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k").get("durkalski_p"),
            "S_nat_band_k_minus_S_q2pi_band_fwd_write_k_clean": _get_c(bcd_s, "S_nat_band_k_minus_S_q2pi_band_fwd_write_k").get("diff"),
            "S_nat_band_k_minus_S_q2pi_band_fwd_write_k_holm_p": bcd_hb.get("S_nat_band_k_minus_S_q2pi_band_fwd_write_k", {}).get("holm_adj_p"),
            "S_nat_band_k_minus_S_q2pi_band_fwd_write_k_durkalski_p": _get_c(bcd_s, "S_nat_band_k_minus_S_q2pi_band_fwd_write_k").get("durkalski_p"),
        },
        "H9A_5_dual_pos_ceiling_and_t_ans_isolation": {
            "applicable": also_eval_dual_pos,
            "is_moe": recip_is_moe,
            "C11_self_swap_dual_minus_C11_self_swap_clean": _get_c(bcd_s, "C11_self_swap_dual_minus_C11_self_swap").get("diff"),
            "C11_self_swap_dual_minus_C11_self_swap_mcnemar_p": _get_c(bcd_s, "C11_self_swap_dual_minus_C11_self_swap").get("mcnemar_p"),
            "G11_dual_closure_of_C11_self_swap_dual": bcd_dsx.get("G11_dual_closure_of_C11_self_swap_dual"),
            "G11_dual_closure_of_C11_self_swap_single": bcd_dsx.get("G11_dual_closure_of_C11_self_swap_single"),
            "G10_ans_only_minus_G10_ans_only_no_key_clean": _get_c(bcd_s, "G10_ans_only_minus_G10_ans_only_no_key").get("diff"),
            "G10_ans_only_minus_G10_ans_only_no_key_holm_p": bcd_hb.get("G10_ans_only_minus_G10_ans_only_no_key", {}).get("holm_adj_p"),
            "G10_ans_only_minus_G10_ans_only_no_key_durkalski_p": _get_c(bcd_s, "G10_ans_only_minus_G10_ans_only_no_key").get("durkalski_p"),
            "G10_ans_only_minus_G01_ans_only_clean": _get_c(bcd_s, "G10_ans_only_minus_G01_ans_only").get("diff"),
            "G10_ans_only_minus_G01_ans_only_holm_p": bcd_hb.get("G10_ans_only_minus_G01_ans_only", {}).get("holm_adj_p"),
            "G10_dual_minus_G01_dual_clean": _get_c(bcd_s, "G10_dual_minus_G01_dual").get("diff"),
            "G10_dual_minus_G01_dual_holm_p": bcd_hb.get("G10_dual_minus_G01_dual", {}).get("holm_adj_p"),
            "G10_dual_minus_G11_dual_clean": _get_c(bcd_s, "G10_dual_minus_G11_dual").get("diff"),
            "C10_router_ans_only_minus_G00_clean": _get_c(bcd_s, "C10_router_ans_only_minus_G00").get("diff") if recip_is_moe else None,
            "C10_router_ans_only_minus_G00_dedup_obj_p": _get_c(bcd_s, "C10_router_ans_only_minus_G00").get("dedup_object_mcnemar_p") if recip_is_moe else None,
            "C10_router_ans_only_minus_G00_durkalski_p": _get_c(bcd_s, "C10_router_ans_only_minus_G00").get("durkalski_p") if recip_is_moe else None,
            "C10_router_dual_minus_G00_clean": _get_c(bcd_s, "C10_router_dual_minus_G00").get("diff") if recip_is_moe else None,
            "C10_router_dual_minus_G00_dedup_obj_p": _get_c(bcd_s, "C10_router_dual_minus_G00").get("dedup_object_mcnemar_p") if recip_is_moe else None,
            "C10_router_dual_minus_G00_durkalski_p": _get_c(bcd_s, "C10_router_dual_minus_G00").get("durkalski_p") if recip_is_moe else None,
            "G10_ans_only_minus_C10_router_ans_only_clean": _get_c(bcd_s, "G10_ans_only_minus_C10_router_ans_only").get("diff") if recip_is_moe else None,
            "G10_ans_only_minus_C10_router_ans_only_holm_durkalski_p": bcd_hbd.get("G10_ans_only_minus_C10_router_ans_only", {}).get("holm_adj_p") if recip_is_moe else None,
            "G10_dual_minus_C10_router_dual_clean": _get_c(bcd_s, "G10_dual_minus_C10_router_dual").get("diff") if recip_is_moe else None,
            "G10_dual_minus_C10_router_dual_holm_durkalski_p": bcd_hbd.get("G10_dual_minus_C10_router_dual", {}).get("holm_adj_p") if recip_is_moe else None,
        },
    }

    # Persist per-pair NPZ, samples JSONL, and strict JSON summary
    npz_payload: dict[str, Any] = {
        "host_fact_id": np.asarray([h.fact_id for h, _ in test_pairs], dtype=str),
        "target_fact_id": np.asarray([t.fact_id for _, t in test_pairs], dtype=str),
        "relation": np.asarray([t.relation for _, t in test_pairs], dtype=str),
        "relation_type": np.asarray([t.relation_type for _, t in test_pairs], dtype=str),
        "target_obj": np.asarray([t.obj for _, t in test_pairs], dtype=str),
        "target_obj_id": np.asarray([t.obj_id for _, t in test_pairs], dtype=str),
        "has_cd": has_cd_arr,
        "has_bcd": has_bcd_arr,
        "post_layers": np.asarray(post_layers, dtype=np.int32),
        "band_layers": np.asarray(band_layers, dtype=np.int32),
    }
    if recip_is_moe:
        npz_payload["g00_shared_frac_by_layer"] = arm_results["G00"]["shared_frac_by_layer"]
        npz_payload["g00_jaccard_by_layer"] = arm_results["G00"]["jaccard_by_layer"]
        npz_payload["g00_top1_match_by_layer"] = arm_results["G00"]["top1_match_by_layer"]
        npz_payload["g00_ans_shared_frac_by_layer"] = arm_results["G00"]["ans_shared_frac_by_layer"]
        npz_payload["g00_ans_jaccard_by_layer"] = arm_results["G00"]["ans_jaccard_by_layer"]
        npz_payload["g00_ans_top1_match_by_layer"] = arm_results["G00"]["ans_top1_match_by_layer"]
    for arm_name in all_evaluated_arms:
        r = arm_results[arm_name]
        npz_payload[f"{arm_name}_acc_raw"] = r["acc_raw"]
        npz_payload[f"{arm_name}_acc_clean_no_cd"] = r["acc_clean_no_cd"]
        npz_payload[f"{arm_name}_acc_clean_no_bcd"] = r["acc_clean_no_bcd"]
        npz_payload[f"{arm_name}_acc_obj_only"] = r["acc_obj_only"]
        npz_payload[f"{arm_name}_logp_step0"] = r["logp_step0"]
        npz_payload[f"{arm_name}_logp_obj_sum"] = r["logp_obj_sum"]
        npz_payload[f"{arm_name}_logp_obj_mean"] = r["logp_obj_mean"]
        npz_payload[f"{arm_name}_delta_logp_step0"] = (r["logp_step0"] - base_lp0).astype(np.float32)
        npz_payload[f"{arm_name}_delta_logp_obj_mean"] = (r["logp_obj_mean"] - base_lpm).astype(np.float32)

    per_pair_path = out_dir / "exp9a_swiglu_per_pair.npz"
    samples_path = samples_dir / "exp9a_swiglu_samples.jsonl"
    summary_path = out_dir / "v8_exp9a_swiglu_summary.json"

    atomic_save_npz(per_pair_path, npz_payload)
    atomic_write_jsonl(samples_path, [_sanitize_for_strict_json(s) for s in all_samples])
    elapsed_by_stage["stats_and_save"] = round(time.perf_counter() - t_s6, 2)

    summary: dict[str, Any] = {
        "runner_type": RUNNER_TYPE,
        "schema_version": SCHEMA_VERSION,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "elapsed_by_stage": elapsed_by_stage,
        "dryrun_synthetic": is_syn,
        "dryrun_dtype": dryrun_dtype_str,
        "synthetic_both_known_fallback": synthetic_bk_fallback,
        "device": str(device),
        "linalg_device": str(linalg_dev),
        "config": {
            "donor": donor_name,
            "recipient": recip_name,
            "recipient_is_moe": recip_is_moe,
            "l_A": l_A,
            "l_B": l_B,
            "post_layers": post_layers,
            "band_layers": band_layers,
            "eval_jlens_band": eval_jlens_band,
            "n_fit_requested": int(args.n_fit),
            "n_fit_actual": len(fit_facts),
            "max_pairs_requested": int(args.max_pairs),
            "n_pairs_evaluated": n_pairs,
            "max_new_tokens": int(args.max_new_tokens),
            "batch_size": int(args.batch_size),
            "n_boot": n_boot,
            "device": str(device),
            "linalg_device": str(linalg_dev),
            "device_map": str(args.device_map),
            "also_eval_dual_pos": also_eval_dual_pos,
            "primary_k": primary_k,
            "q2pi_seed": int(args.q2pi_seed),
            "resume": resume_flag,
            "donor_cache_hit": donor_cache_hit,
            "donor_cache_path": str(donor_cache_read_path if donor_cache_hit else default_donor_cache_path),
        },
        "dataset": dataset_summary,
        "tokenizer_drop_report": drop_report,
        "donor_meta": {
            **donor_meta,
            "t0_recall_pool_test": float(sum(donor_pass_t0.values()) / max(1, len(test_facts))),
            "t0_hits_pool_test": int(sum(donor_pass_t0.values())),
            "resid_decomp_max_rel_err_test": donor_test_ext["resid_decomp_max_rel_err"],
        },
        "recipient_meta": {
            "recipient": recip_name,
            "l_B": l_B,
            "arch": adapter_B.arch,
            "d_model": adapter_B.d_model,
            "n_layers": adapter_B.n_layers,
            "is_moe": recip_is_moe,
            "d_ff_or_exp": d_fiber,
            "num_experts": first_post_spec.num_experts,
            "top_k": first_post_spec.top_k,
            "experts_format": first_post_spec.experts_format,
            "startup_sanity_passed": bool(recip_sanity["passed"]),
            "t0_recall_pool_test": float(sum(recip_pass_t0.values()) / max(1, len(test_facts))),
            "t0_hits_pool_test": int(sum(recip_pass_t0.values())),
            "n_test_both_known": len(test_both_known),
            "n_total_bk_swap_pairs": len(all_bk_pairs),
            "resid_decomp_max_rel_err_test": recip_test_ext["resid_decomp_max_rel_err"],
        },
        "procrustes_scales": {
            "R_out": {
                "s_pk": map_out.s_pk,
                "s_push": map_out.s_push,
                "s_pull": map_out.s_pull,
                "rho_push": map_out.metadata.get("rho_push"),
                "train_cos_mean": map_out.metadata.get("train_cos_mean"),
            },
            "R_shuffled": {
                "s_pk": map_shuf.s_pk,
                "s_push": map_shuf.s_push,
                "s_pull": map_shuf.s_pull,
            },
        },
        "G_EXP9A_PARITY": g_exp9a_parity,
        "G_EXP9A_PARITY_synthetic_fused3d": fused3d_syn_parity,
        "offline_gaussian_null_audit": offline_audit_summary,
        "jlens_band_extraction": jlens_band_diag,
        "exp9a_swiglu_causal": {
            "n_pairs": n_pairs,
            "n_type_I": int(type_i_mask.sum()),
            "n_type_II": int(type_ii_mask.sum()),
            "n_pairs_without_bcd_aliases": int(no_bcd_fact_mask.sum()),
            "n_unique_targets": len(set(pair_target_ids)),
            "n_unique_objects": len(set(pair_clusters)),
            "is_moe": recip_is_moe,
            "primary_k": primary_k,
            "post_layers": post_layers,
            "band_layers": band_layers,
            "also_eval_dual_pos": also_eval_dual_pos,
            "arms_by_block": {
                "block_a": block_a_names,
                "block_b": block_b_names,
                "block_c": block_c_names,
            },
            "arms_evaluated": all_evaluated_arms,
            "c00_routing_overlap": c00_routing_summary,
            "c00_routing_overlap_ans": c00_routing_summary_ans,
            "write_energy_audit": write_energy_audit,
            "statistics": stats_blocks,
        },
        "hypothesis_checks": hypothesis_checks,
        "artifacts": {
            "summary_json": str(summary_path),
            "per_pair_npz": str(per_pair_path),
            "samples_jsonl": str(samples_path),
            "arms_progress_json": str(arms_progress_path),
            "stage_donor_pt": str(donor_cache_read_path if donor_cache_hit else default_donor_cache_path),
        },
    }

    sanitized = _sanitize_for_strict_json(summary)
    atomic_write_json(summary_path, sanitized)
    print(f"[v8 EXP-9A] Completed in {summary['elapsed_sec']:.1f}s -> {summary_path}")

    free_model_vram(recipient)
    del adapter_B
    del recipient
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sanitized


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_exp9a_swiglu(args)


if __name__ == "__main__":
    main()
