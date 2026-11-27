"""KEYGRAFT v4 — EXP-7: SwiGLU Gate vs. Up "Micro-Router" 2x2 + 4-Step Gate Telescoping + Finite-d_exp Sparse Q_{2Pi}.

Unified Dense + MoE counterfactual SwiGLU runner supporting:
  1. MoE recipients:
     - `allenai/OLMoE-1B-7B-0924` (`fused_3d`, E=64, K=8, d_exp=1024, norm_topk_prob=False)
     - `Qwen/Qwen3-30B-A3B-Base` (`fused_3d`, E=128, K=8, d_exp=768, norm_topk_prob=True)
     - `module_list` MoEs & `SyntheticCausalLM(is_moe=True)` (plus optional `shared_expert`)
  2. Dense MLP recipients:
     - `Qwen/Qwen2.5-7B` (d_ff=18944)
     - `Qwen/Qwen3-8B-Base` (d_ff=12288)
     - `LlamaForCausalLM` / `MistralForCausalLM` / `SyntheticCausalLM(is_moe=False)`

Implements:
  - Exact 2D Gauss-Hermite Gaussian-null quadrature for SwiGLU (G00, G10, G01, G11)
    and exact Lemma 3a Chi-tail + Lemma 3b Craig-Bessel analytical formulas.
  - Zero-extra-pass offline layerwise Gaussian-null & Lemma 3a audit during `G00` capture.
  - `CausalSwiGLUClampHook`: unified fp32 counterfactual SwiGLU hook supporting:
      * 2x2 Gate vs. Up factorial (`G00`, `G10`, `G01`, `G11`, plus MoE `C10_router`)
      * 4-step gate telescoping (`G00 -> G10_sign_only -> G10_topk_bin -> G10_topk_amp -> G10`),
        where `G10_topk_bin` uses strictly 1 scalar RMS from `g_live` (0 oracle amplitude bits!)
      * Gradient-free forward-deficit sparse basis-privilege sweep (`S_nat_k`,
        `S_q2pi_exp_write_k`, `S_q2pi_exp_raw_k`, and MoE `S_q2pi_union_write_k`) with
        exact fp32 write-norm matching (`< 1e-5`).
      * Optional dual-position `[p_subj, t_ans]` block (`--also-eval-dual-pos`) with
        strict `p_subj == t_ans` deduplication (zero double-clamping) and `0.0` off-position drift.
  - Mandatory fail-fast `G_SWIGLU_PARITY` gate verifying `observe_only` (`0.0`), self-clamp
    delta-parity (`B=1` & `B=2`), depth-scaled raw recomputation with bf16 tie guard,
    `0.0` off-position drift, KV-cache equivalence, `< 1e-5` fp32 write-norm matching,
    and exact telescoping + zero-oracle-amplitude monotonicity invariants.
  - Optional 1-backward Lemma 3b J-Lens vs. forward-deficit diagnostic (`--eval-jlens-diag N`).
  - Donor Pass 1 atomic cache (`stage_donor.pt`, `--resume` & `--donor-cache` compatible
    with `run_v4_exp5_moe.py` caches).

Usage:
  python3 -m studies.keygraft.run_v4_exp7_swiglu --dryrun-synthetic --synthetic-moe --also-eval-dual-pos --device cpu --out-dir /tmp/exp7_moe
  python3 -m studies.keygraft.run_v4_exp7_swiglu --dryrun-synthetic --device cpu --out-dir /tmp/exp7_dense
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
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
    ResidualKeySwapHook,
    _ensure_adapter,
    _normalize_positions,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import (
    LayerSpec,
    ModelAdapter,
    apply_activation_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
    run_startup_sanity,
)
from studies.keygraft.lib.stats import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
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


_STD_NORMAL = NormalDist(0.0, 1.0)
DONOR_STAGE_CACHE_SCHEMA_VERSION = "keygraft_v4_exp7_donor_cache_v1"
COMPATIBLE_DONOR_CACHE_SCHEMAS: tuple[str, ...] = (
    DONOR_STAGE_CACHE_SCHEMA_VERSION,
    EXP5_DONOR_CACHE_SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# 1. Exact Analytical Math: 2D Gauss-Hermite SwiGLU Null, Lemma 3a, Lemma 3b
# ---------------------------------------------------------------------------


def _apply_act_np_fp64(x: np.ndarray, act_name: str) -> np.ndarray:
    """Stable fp64 numpy activation matching PyTorch `apply_activation_fp32`."""
    if act_name == "silu":
        # Stable sigmoid(x) without overflow for large negative x
        pos = x >= 0.0
        sig = np.empty_like(x, dtype=np.float64)
        sig[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        ex = np.exp(x[~pos])
        sig[~pos] = ex / (1.0 + ex)
        return x * sig
    if act_name == "relu":
        return np.maximum(x, 0.0)
    if act_name == "gelu_tanh":
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))
    if act_name == "gelu":
        from scipy.special import erf

        return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))
    raise ValueError(f"Unsupported activation name: {act_name!r}")


def compute_swiglu_gaussian_null(
    rho: float,
    c_gu: float = 0.0,
    sigma_g: float = 1.0,
    *,
    act_name: str = "silu",
    n_nodes: int = 80,
) -> dict[str, float]:
    """Exact 2D Gauss-Hermite isotropic Gaussian null for SwiGLU (G00, G10, G01, G11).

    Evaluates the exact 4x4 Kronecker covariance reduction from `exp7_plan.md` §1.1:
      Sigma_{4x4} = [[1, c_gu], [c_gu, 1]] (x) [[1, rho], [rho, 1]]
    with `phi(g) = act(sigma_g * g)`.
    """
    rho_c = float(np.clip(float(rho), -1.0 + 1e-12, 1.0 - 1e-12))
    c_c = float(np.clip(float(c_gu), -1.0 + 1e-12, 1.0 - 1e-12))
    sig_g = max(1e-8, float(sigma_g))

    x_gh, w_gh = np.polynomial.hermite.hermgauss(int(n_nodes))
    z = math.sqrt(2.0) * x_gh.astype(np.float64)
    p = w_gh.astype(np.float64) / math.sqrt(math.pi)

    phi_1d = _apply_act_np_fp64(sig_g * z, act_name)
    a0 = float(np.sum(p * (phi_1d ** 2)))
    b0 = float(np.sum(p * (z ** 2) * (phi_1d ** 2)))
    m1 = float(np.sum(p * z * phi_1d))

    # 2D Gauss-Hermite grid: g_s = z_i, g_c = rho * z_i + sqrt(1 - rho^2) * z_j
    s_rho = math.sqrt(max(0.0, 1.0 - rho_c * rho_c))
    gs = z[:, None]
    gc = rho_c * gs + s_rho * z[None, :]
    phi_s = phi_1d[:, None]
    phi_c = _apply_act_np_fp64(sig_g * gc, act_name)
    w2d = p[:, None] * p[None, :]
    prod_phi = phi_s * phi_c

    a_rho = float(np.sum(w2d * prod_phi))
    c01 = float(np.sum(w2d * (gs ** 2) * prod_phi))
    c00 = float(np.sum(w2d * (gs * gc) * prod_phi))

    c2 = c_c * c_c
    r2 = rho_c * rho_c

    # Exact first & second moments (symmetric in +-c_gu)
    mu_11 = c_c * m1
    mu_00 = mu_11
    mu_10 = c_c * rho_c * m1
    mu_01 = mu_10

    e_11 = (1.0 - c2) * a0 + c2 * b0
    e_00 = e_11
    e_10 = (1.0 - c2 * r2) * a0 + (c2 * r2) * b0
    e_01 = e_10

    # Exact inner products E[m_a m_11]
    ip_10 = rho_c * e_11
    ip_01 = (1.0 - c2) * a_rho + c2 * c01
    ip_00 = (1.0 - c2) * rho_c * a_rho + c2 * c00

    var_11 = max(1e-30, e_11 - mu_11 * mu_11)
    mse_00 = max(1e-30, e_00 + e_11 - 2.0 * ip_00)

    def _arm_stats(e_a: float, mu_a: float, ip_a: float) -> tuple[float, float, float, float, float]:
        cos_a = ip_a / math.sqrt(max(1e-30, e_a * e_11))
        var_a = max(1e-30, e_a - mu_a * mu_a)
        corr_a = (ip_a - mu_a * mu_11) / math.sqrt(var_a * var_11)
        r2_ols_a = corr_a * corr_a
        mse_a = max(0.0, e_a + e_11 - 2.0 * ip_a)
        r2_mse_a = 1.0 - (mse_a / var_11)
        rec_mse_a = 1.0 - (mse_a / mse_00)
        return cos_a, corr_a, r2_ols_a, r2_mse_a, rec_mse_a

    cos_00, corr_00, r2_ols_00, r2_mse_00, rec_00 = _arm_stats(e_00, mu_00, ip_00)
    cos_10, corr_10, r2_ols_10, r2_mse_10, rec_10 = _arm_stats(e_10, mu_10, ip_10)
    cos_01, corr_01, r2_ols_01, r2_mse_01, rec_01 = _arm_stats(e_01, mu_01, ip_01)

    s_gate_mse = rec_10
    s_up_mse = rec_01
    s_syn_mse = 1.0 - s_gate_mse - s_up_mse
    ratio_mse = (s_gate_mse / s_up_mse) if abs(s_up_mse) > 1e-12 else float("nan")

    cos_gap = max(1e-30, 1.0 - cos_00)
    s_gate_cos = (cos_10 - cos_00) / cos_gap
    s_up_cos = (cos_01 - cos_00) / cos_gap
    s_syn_cos = 1.0 - s_gate_cos - s_up_cos
    ratio_cos = (s_gate_cos / s_up_cos) if abs(s_up_cos) > 1e-12 else float("nan")

    return {
        "rho": rho_c,
        "c_gu": c_c,
        "sigma_g": sig_g,
        "A0": a0,
        "B0": b0,
        "A_rho": a_rho,
        "r_phi": a_rho / max(1e-30, a0),
        "cos_G00": cos_00,
        "cos_G10": cos_10,
        "cos_G01": cos_01,
        "cos_G11": 1.0,
        "corr_G00": corr_00,
        "corr_G10": corr_10,
        "corr_G01": corr_01,
        "R2_OLS_G00": r2_ols_00,
        "R2_OLS_G10": r2_ols_10,
        "R2_OLS_G01": r2_ols_01,
        "R2_MSE_G00": r2_mse_00,
        "R2_MSE_G10": r2_mse_10,
        "R2_MSE_G01": r2_mse_01,
        "Rec_MSE_G00": rec_00,
        "Rec_MSE_G10": rec_10,
        "Rec_MSE_G01": rec_01,
        "Rec_MSE_G11": 1.0,
        "S_gate_mse": s_gate_mse,
        "S_up_mse": s_up_mse,
        "S_syn_mse": s_syn_mse,
        "gate_over_up_ratio_mse": ratio_mse,
        "S_gate_cos": s_gate_cos,
        "S_up_cos": s_up_cos,
        "S_syn_cos": s_syn_cos,
        "gate_over_up_ratio_cos": ratio_cos,
    }


def lemma3a_chi_tail_energy(k: int, d: int) -> float:
    """Exact Lemma 3a Chi-tail energy share f_E(k; D) = f + 2 * z_{f/2} * phi(z_{f/2})."""
    if d <= 0 or k <= 0:
        return 0.0
    if k >= d:
        return 1.0
    f = float(k) / float(d)
    z = float(_STD_NORMAL.inv_cdf(1.0 - 0.5 * f))
    phi_z = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return float(min(1.0, max(0.0, f + 2.0 * z * phi_z)))


def lemma3a_iso_energy_rec_mse(eta_nat: float, f_e: float) -> float:
    """Exact Lemma 3a iso-energy rescaled Q_{2Pi} MSE recovery: 2 * sqrt(eta_nat * f_E) - eta_nat."""
    return float(2.0 * math.sqrt(max(0.0, float(eta_nat)) * max(0.0, float(f_e))) - float(eta_nat))


def lemma3b_craig_bessel_expected_pos(rho_dv: float) -> float:
    """Exact Lemma 3b Craig-Bessel positive expectation E[(Z_1 Z_2)_+] for Corr(Z_1, Z_2) = rho_dv."""
    r = float(np.clip(float(rho_dv), -1.0, 1.0))
    return float((math.sqrt(max(0.0, 1.0 - r * r)) + r * (0.5 * math.pi + math.asin(r))) / math.pi)


# ---------------------------------------------------------------------------
# 2. Unified Dense & MoE fp32 Gate/Up/Down Primitives + Write-Energy Matching
# ---------------------------------------------------------------------------


def _compute_dense_gate_up_batch_fp32(
    spec: LayerSpec,
    u_rows_fp32: torch.Tensor,  # [M, d_model]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Dense MLP `(gate, up)` pre-activations in fp32 -> ([M, d_ff], [M, d_ff])."""
    mlp = spec.dense_mlp
    if mlp is None:
        raise ValueError(f"Layer {spec.layer_idx} has no dense_mlp module")
    dev = u_rows_fp32.device
    gw = mlp.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
    gb = mlp.gate_proj.bias.detach().to(device=dev, dtype=torch.float32) if mlp.gate_proj.bias is not None else None
    uw = mlp.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
    ub = mlp.up_proj.bias.detach().to(device=dev, dtype=torch.float32) if mlp.up_proj.bias is not None else None
    return F.linear(u_rows_fp32, gw, gb), F.linear(u_rows_fp32, uw, ub)


def _compute_dense_down_batch_fp32(
    spec: LayerSpec,
    m_rows_fp32: torch.Tensor,  # [M, d_ff]
    *,
    include_bias: bool = True,
) -> torch.Tensor:
    """Compute Dense MLP `W_down @ m (+ b_down)` in fp32 -> [M, d_model]."""
    mlp = spec.dense_mlp
    if mlp is None:
        raise ValueError(f"Layer {spec.layer_idx} has no dense_mlp module")
    dev = m_rows_fp32.device
    dw = mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
    db = (
        mlp.down_proj.bias.detach().to(device=dev, dtype=torch.float32)
        if (include_bias and mlp.down_proj.bias is not None)
        else None
    )
    return F.linear(m_rows_fp32, dw, db)


def _compute_experts_gate_up_batch_fp32(
    spec: LayerSpec,
    e: int,
    u_rows_fp32: torch.Tensor,  # [M, d_model]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute MoE expert `e` `(gate, up)` pre-activations in fp32 -> ([M, d_exp], [M, d_exp])."""
    experts = spec.experts
    if experts is None:
        raise ValueError(f"Layer {spec.layer_idx} has no experts module")
    d_in = int(u_rows_fp32.shape[-1])
    dev = u_rows_fp32.device
    if spec.experts_format == "fused_3d":
        gu_w = experts.gate_up_proj[int(e)].detach().to(device=dev, dtype=torch.float32)
        if gu_w.shape[1] == d_in:
            gu = F.linear(u_rows_fp32, gu_w)
        elif gu_w.shape[0] == d_in:
            gu = u_rows_fp32 @ gu_w
        else:
            raise ValueError(
                f"Layer {spec.layer_idx} fused gate_up_proj[{e}] shape {tuple(gu_w.shape)} "
                f"incompatible with hidden dim {d_in}"
            )
        gate, up = gu.chunk(2, dim=-1)
        return gate, up
    elif spec.experts_format == "module_list":
        exp_mod = experts[int(e)]  # type: ignore[index]
        gw = exp_mod.gate_proj.weight.detach().to(device=dev, dtype=torch.float32)
        gb = (
            exp_mod.gate_proj.bias.detach().to(device=dev, dtype=torch.float32)
            if exp_mod.gate_proj.bias is not None
            else None
        )
        uw = exp_mod.up_proj.weight.detach().to(device=dev, dtype=torch.float32)
        ub = (
            exp_mod.up_proj.bias.detach().to(device=dev, dtype=torch.float32)
            if exp_mod.up_proj.bias is not None
            else None
        )
        return F.linear(u_rows_fp32, gw, gb), F.linear(u_rows_fp32, uw, ub)
    else:
        raise ValueError(f"Unsupported experts_format={spec.experts_format!r} at layer {spec.layer_idx}")


def _compute_experts_down_no_bias_fp32(
    spec: LayerSpec,
    e: int,
    a_rows_fp32: torch.Tensor,  # [M, d_exp]
) -> torch.Tensor:
    """Compute linear `W_down_e @ delta_a` WITHOUT bias (for exact delta & write-norm math)."""
    experts = spec.experts
    if experts is None:
        raise ValueError(f"Layer {spec.layer_idx} has no experts module")
    d_exp = int(a_rows_fp32.shape[-1])
    dev = a_rows_fp32.device
    if spec.experts_format == "fused_3d":
        dn_w = experts.down_proj[int(e)].detach().to(device=dev, dtype=torch.float32)
        if dn_w.shape[1] == d_exp:
            return F.linear(a_rows_fp32, dn_w)
        elif dn_w.shape[0] == d_exp:
            return a_rows_fp32 @ dn_w
        raise ValueError(
            f"Layer {spec.layer_idx} fused down_proj[{e}] shape {tuple(dn_w.shape)} incompatible with d_exp={d_exp}"
        )
    elif spec.experts_format == "module_list":
        exp_mod = experts[int(e)]  # type: ignore[index]
        dw = exp_mod.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
        return F.linear(a_rows_fp32, dw, None)
    raise ValueError(f"Unsupported experts_format={spec.experts_format!r} at layer {spec.layer_idx}")


def _apply_post_ffn_gain_if_any(spec: LayerSpec, write_vec_fp32: torch.Tensor) -> torch.Tensor:
    """Multiply residual-space write vector by `post_ffn_norm` effective gain when present."""
    if spec.post_ffn_norm is None:
        return write_vec_fp32
    gamma, _, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)
    return write_vec_fp32 * gamma.to(device=write_vec_fp32.device, dtype=torch.float32)


def compute_layer_c_gu_weight(spec: LayerSpec) -> float:
    """Exact mean within-neuron cosine cos(w_{g,j}, w_{u,j}) across all rows of layer `spec`."""
    if spec.is_moe:
        assert spec.experts is not None
        if spec.experts_format == "fused_3d":
            gu_raw = spec.experts.gate_up_proj.detach()
            d_in = int(spec.d_model)
            n_exp = int(gu_raw.shape[0])
            chunk_sz = 16
            sum_cos = 0.0
            n_vals = 0
            for e0 in range(0, n_exp, chunk_sz):
                gu_c = gu_raw[e0 : e0 + chunk_sz].float()
                if gu_c.shape[2] == d_in:
                    # [chunk, 2*d_exp, d_model]
                    wg, wu = gu_c.chunk(2, dim=1)
                    cos_v = F.cosine_similarity(wg, wu, dim=-1)
                elif gu_c.shape[1] == d_in:
                    # [chunk, d_model, 2*d_exp]
                    wg, wu = gu_c.chunk(2, dim=2)
                    cos_v = F.cosine_similarity(wg, wu, dim=1)
                else:
                    raise ValueError(f"Unexpected fused gate_up_proj shape {tuple(gu_raw.shape)} for d_model={d_in}")
                sum_cos += float(cos_v.sum(dtype=torch.float64).item())
                n_vals += int(cos_v.numel())
            return float(sum_cos / max(1, n_vals))
        elif spec.experts_format == "module_list":
            vals: list[float] = []
            for exp_mod in spec.experts:  # type: ignore[union-attr]
                wg = exp_mod.gate_proj.weight.detach().float()
                wu = exp_mod.up_proj.weight.detach().float()
                vals.append(float(F.cosine_similarity(wg, wu, dim=-1).mean().item()))
            return float(np.mean(vals)) if vals else 0.0
        return 0.0
    assert spec.dense_mlp is not None
    wg = spec.dense_mlp.gate_proj.weight.detach().float()
    wu = spec.dense_mlp.up_proj.weight.detach().float()
    return float(F.cosine_similarity(wg, wu, dim=-1).mean().item())


def _get_cached_q2pi(
    cache: dict[tuple[Any, ...], FastOrthogonalTransform],
    *,
    tag: str,
    layer_idx: int,
    d_act: int,
    seed: int,
    device: torch.device,
    expert_id: int | None = None,
) -> FastOrthogonalTransform:
    """Retrieve or lazily construct a cached `FastOrthogonalTransform` on `device`."""
    key = (tag, int(layer_idx), expert_id, int(d_act), int(seed))
    tr = cache.get(key)
    if tr is None:
        seed_tag = f"{tag}_e{expert_id}" if expert_id is not None else tag
        tr = make_q2pi_transform(layer_idx=int(layer_idx), d_act=int(d_act), seed=int(seed), tag=seed_tag, device=device)
        cache[key] = tr
    elif tr.device != device:
        tr.to(device)
    return tr


def _apply_swiglu_intervention_fp32(
    mode: str,
    g_live: torch.Tensor,  # [M, D]
    u_live: torch.Tensor,  # [M, D]
    g_self: torch.Tensor,  # [M, D]
    u_self: torch.Tensor,  # [M, D]
    *,
    act_name: str,
    k: int,
    q2pi_tr: FastOrthogonalTransform | None = None,
    write_fn: Any = None,  # Callable[[torch.Tensor], torch.Tensor] returning effective write vector [M, d_model]
) -> tuple[torch.Tensor, list[float]]:
    """Apply an exact fp32 SwiGLU counterfactual mode to `[M, D]` rows -> `(m_patched, write_rel_errs)`.

    Supports all single-fiber modes (`swiglu_gate_only`, `swiglu_up_only`, `swiglu_both`,
    `gate_sign_only`, `gate_topk_bin`, `gate_topk_amp`, `sparse_nat_def`, `sparse_q2pi_exp_raw`,
    `sparse_q2pi_exp_write`).
    """
    d_dim = int(g_live.shape[-1])
    k_eff = max(0, min(int(k), d_dim))
    write_errs: list[float] = []

    if mode == "swiglu_gate_only":
        return apply_activation_fp32(g_self, act_name) * u_live, write_errs
    if mode == "swiglu_up_only":
        return apply_activation_fp32(g_live, act_name) * u_self, write_errs
    if mode in ("swiglu_both", "oracle_both"):
        return apply_activation_fp32(g_self, act_name) * u_self, write_errs
    if mode == "gate_sign_only":
        # Strictly 1 binary sign bit/neuron from g_self; preserves 100% of |g_live|!
        sgn_self = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
        return apply_activation_fp32(sgn_self * g_live.abs(), act_name) * u_live, write_errs
    if mode == "gate_topk_bin":
        # Zero-Oracle-Amplitude Discrete Micro-Router:
        # Uses ONLY the discrete top-k positive index set of g_self, filled with a SINGLE
        # scalar RMS computed strictly from g_live's own top-k gates (0 per-neuron oracle bits!).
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
    if mode == "gate_topk_amp":
        phi_live = apply_activation_fp32(g_live, act_name)
        if k_eff == 0:
            return phi_live * u_live, write_errs
        phi_self = apply_activation_fp32(g_self, act_name)
        if k_eff >= d_dim:
            return phi_self * u_live, write_errs
        top_idx = torch.topk(g_self, k=k_eff, dim=-1, largest=True, sorted=False).indices
        phi_out = phi_live.clone()
        phi_out.scatter_(-1, top_idx, phi_self.gather(-1, top_idx))
        return phi_out * u_live, write_errs

    # Sparse forward-deficit basis-privilege modes (`m_live + delta_a`)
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

    if mode in ("sparse_q2pi_exp_raw", "sparse_q2pi_exp_write"):
        assert q2pi_tr is not None, f"Mode {mode} requires q2pi_tr"
        d_rot = q2pi_tr.forward(deficit)
        if k_eff >= d_dim:
            delta_rot_raw = deficit
        else:
            idx_rot = torch.topk(d_rot.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
            d_rot_masked = torch.zeros_like(d_rot)
            d_rot_masked.scatter_(-1, idx_rot, d_rot.gather(-1, idx_rot))
            delta_rot_raw = q2pi_tr.inverse(d_rot_masked)

        if mode == "sparse_q2pi_exp_raw":
            return m_live + delta_rot_raw, write_errs

        # Exact fp32 write-space norm matching: ||W_down_eff @ delta_rot||_2 == ||W_down_eff @ delta_nat||_2
        assert write_fn is not None, "sparse_q2pi_exp_write requires write_fn"
        if k_eff >= d_dim:
            delta_nat = deficit
        else:
            idx_nat = torch.topk(deficit.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
            delta_nat = torch.zeros_like(deficit)
            delta_nat.scatter_(-1, idx_nat, deficit.gather(-1, idx_nat))

        w_nat = write_fn(delta_nat)  # [M, d_model]
        w_rot = write_fn(delta_rot_raw)  # [M, d_model]
        norm_nat = torch.linalg.norm(w_nat, dim=-1, keepdim=True)
        norm_rot = torch.linalg.norm(w_rot, dim=-1, keepdim=True)
        nonzero = (norm_nat > 1e-12) & (norm_rot > 1e-12)
        scale = torch.where(nonzero, norm_nat / norm_rot.clamp_min(1e-12), torch.zeros_like(norm_nat))
        delta_matched = delta_rot_raw * scale

        # Record exact fp32 relative write-norm error for every non-trivial row
        if bool(nonzero.any().item()):
            w_chk = write_fn(delta_matched)
            norm_chk = torch.linalg.norm(w_chk, dim=-1, keepdim=True)
            rel_e = ((norm_chk - norm_nat).abs() / norm_nat.clamp_min(1e-12))[nonzero]
            write_errs.extend(float(v) for v in rel_e.detach().cpu().tolist())
        return m_live + delta_matched, write_errs

    raise ValueError(f"Unhandled single-fiber SwiGLU intervention mode: {mode!r}")


# ---------------------------------------------------------------------------
# 3. Zero-Extra-Pass Offline Layerwise Gaussian-Null & Lemma 3a Chi-Tail Audit
# ---------------------------------------------------------------------------


class OfflineSwiGLUAuditor:
    """Zero-extra-pass layerwise Gaussian-null & Lemma 3a Chi-tail accumulator run inside `G00`."""

    def __init__(
        self,
        adapter: ModelAdapter,
        post_layers: Sequence[int],
        *,
        audit_k_grid: Sequence[int],
        q2pi_seed: int = 0,
        q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
    ) -> None:
        self.adapter = adapter
        self.post_layers = [int(l) for l in post_layers]
        self.is_moe = bool(adapter.get_layer(self.post_layers[0]).is_moe)
        first_spec = adapter.get_layer(self.post_layers[0])
        self.d_fiber = int(first_spec.d_exp if first_spec.is_moe else first_spec.d_act)
        self.audit_k_grid = sorted({int(k) for k in audit_k_grid if 1 <= int(k) < self.d_fiber})
        if not self.audit_k_grid:
            self.audit_k_grid = [max(1, self.d_fiber // 4)]
        self.q2pi_seed = int(q2pi_seed)
        self.q2pi_cache = q2pi_cache if q2pi_cache is not None else {}

        self.c_gu_weight_by_layer: dict[int, float] = {
            li: compute_layer_c_gu_weight(adapter.get_layer(li)) for li in self.post_layers
        }
        self._stats: dict[int, dict[str, Any]] = {}
        for li in self.post_layers:
            self._stats[li] = {
                "n_rows": 0,
                "n_coords": 0,
                "sum_g_s": 0.0,
                "sum_g_c": 0.0,
                "sum_g_s2": 0.0,
                "sum_g_c2": 0.0,
                "sum_g_sc": 0.0,
                "sum_u_s": 0.0,
                "sum_u_c": 0.0,
                "sum_u_s2": 0.0,
                "sum_u_c2": 0.0,
                "sum_u_sc": 0.0,
                "sum_gu_s": 0.0,
                # Pooled SwiGLU arm moments
                "sum_m11": 0.0,
                "sum_m11_2": 0.0,
                "sum_m00": 0.0,
                "sum_m00_2": 0.0,
                "sum_m00_m11": 0.0,
                "sum_m10": 0.0,
                "sum_m10_2": 0.0,
                "sum_m10_m11": 0.0,
                "sum_m01": 0.0,
                "sum_m01_2": 0.0,
                "sum_m01_m11": 0.0,
                # Lemma 3a per-k accumulators
                "l3a_n": 0,
                "l3a_eta_nat": {k: 0.0 for k in self.audit_k_grid},
                "l3a_f_e_emp": {k: 0.0 for k in self.audit_k_grid},
                "l3a_rec_iso_emp": {k: 0.0 for k in self.audit_k_grid},
            }

    @torch.no_grad()
    def update(
        self,
        layer_idx: int,
        g_live: torch.Tensor,  # [M, D] fp32
        u_live: torch.Tensor,  # [M, D] fp32
        g_self: torch.Tensor,  # [M, D] fp32
        u_self: torch.Tensor,  # [M, D] fp32
        *,
        act_name: str,
        expert_id: int | None = None,
    ) -> None:
        if layer_idx not in self._stats or g_live.numel() == 0:
            return
        st = self._stats[layer_idx]
        m_rows, d_dim = int(g_live.shape[0]), int(g_live.shape[1])

        gs = g_self.float()
        gc = g_live.float()
        us = u_self.float()
        uc = u_live.float()

        phi_s = apply_activation_fp32(gs, act_name)
        phi_c = apply_activation_fp32(gc, act_name)
        m11 = phi_s * us
        m00 = phi_c * uc
        m10 = phi_s * uc
        m01 = phi_c * us

        st["n_rows"] += m_rows
        st["n_coords"] += m_rows * d_dim
        st["sum_g_s"] += float(gs.sum(dtype=torch.float64).item())
        st["sum_g_c"] += float(gc.sum(dtype=torch.float64).item())
        st["sum_g_s2"] += float((gs * gs).sum(dtype=torch.float64).item())
        st["sum_g_c2"] += float((gc * gc).sum(dtype=torch.float64).item())
        st["sum_g_sc"] += float((gs * gc).sum(dtype=torch.float64).item())

        st["sum_u_s"] += float(us.sum(dtype=torch.float64).item())
        st["sum_u_c"] += float(uc.sum(dtype=torch.float64).item())
        st["sum_u_s2"] += float((us * us).sum(dtype=torch.float64).item())
        st["sum_u_c2"] += float((uc * uc).sum(dtype=torch.float64).item())
        st["sum_u_sc"] += float((us * uc).sum(dtype=torch.float64).item())
        st["sum_gu_s"] += float((gs * us).sum(dtype=torch.float64).item())

        st["sum_m11"] += float(m11.sum(dtype=torch.float64).item())
        st["sum_m11_2"] += float((m11 * m11).sum(dtype=torch.float64).item())
        st["sum_m00"] += float(m00.sum(dtype=torch.float64).item())
        st["sum_m00_2"] += float((m00 * m00).sum(dtype=torch.float64).item())
        st["sum_m00_m11"] += float((m00 * m11).sum(dtype=torch.float64).item())
        st["sum_m10"] += float(m10.sum(dtype=torch.float64).item())
        st["sum_m10_2"] += float((m10 * m10).sum(dtype=torch.float64).item())
        st["sum_m10_m11"] += float((m10 * m11).sum(dtype=torch.float64).item())
        st["sum_m01"] += float(m01.sum(dtype=torch.float64).item())
        st["sum_m01_2"] += float((m01 * m01).sum(dtype=torch.float64).item())
        st["sum_m01_m11"] += float((m01 * m11).sum(dtype=torch.float64).item())

        # Exact Lemma 3a Chi-tail check on d = m11 - m00
        d_vec = m11 - m00
        d_norm2 = (d_vec * d_vec).sum(dim=-1)
        valid = d_norm2 > 1e-18
        if bool(valid.any().item()):
            dv = d_vec[valid]
            dn2 = d_norm2[valid]
            tr = _get_cached_q2pi(
                self.q2pi_cache,
                tag="exp7_q2pi_exp" if self.is_moe else "exp7_q2pi_dense",
                layer_idx=layer_idx,
                d_act=d_dim,
                seed=self.q2pi_seed,
                device=dv.device,
                expert_id=expert_id if self.is_moe else None,
            )
            d_rot = tr.forward(dv)
            max_k = max(self.audit_k_grid)
            nat_sq_top = torch.topk(dv * dv, k=max_k, dim=-1, largest=True, sorted=True).values
            rot_sq_top = torch.topk(d_rot * d_rot, k=max_k, dim=-1, largest=True, sorted=True).values
            nat_cum = torch.cumsum(nat_sq_top, dim=-1) / dn2.unsqueeze(-1)
            rot_cum = torch.cumsum(rot_sq_top, dim=-1) / dn2.unsqueeze(-1)
            st["l3a_n"] += int(dv.shape[0])
            for k in self.audit_k_grid:
                eta_k = nat_cum[:, k - 1].clamp(0.0, 1.0)
                fe_k = rot_cum[:, k - 1].clamp(0.0, 1.0)
                rec_iso_k = 2.0 * torch.sqrt(eta_k * fe_k) - eta_k
                st["l3a_eta_nat"][k] += float(eta_k.sum(dtype=torch.float64).item())
                st["l3a_f_e_emp"][k] += float(fe_k.sum(dtype=torch.float64).item())
                st["l3a_rec_iso_emp"][k] += float(rec_iso_k.sum(dtype=torch.float64).item())

    def finalize(self, n_pairs: int) -> dict[str, Any]:
        per_layer: dict[str, Any] = {}
        layer_emp_list: list[dict[str, float]] = []
        layer_nul_list: list[dict[str, float]] = []
        rho_vals: list[float] = []
        c_gu_w_vals: list[float] = []
        c_gu_a_vals: list[float] = []
        sig_g_vals: list[float] = []
        l3a_by_k_acc: dict[int, dict[str, list[float]]] = {
            k: {"f_E_emp": [], "eta_nat": [], "rec_iso_emp": []} for k in self.audit_k_grid
        }

        for li in self.post_layers:
            st = self._stats[li]
            nc = max(1, int(st["n_coords"]))
            spec = self.adapter.get_layer(li)

            mu_gs = st["sum_g_s"] / nc
            mu_gc = st["sum_g_c"] / nc
            mu_us = st["sum_u_s"] / nc
            mu_uc = st["sum_u_c"] / nc
            e_gs2 = st["sum_g_s2"] / nc
            e_gc2 = st["sum_g_c2"] / nc
            e_gsc = st["sum_g_sc"] / nc
            e_us2 = st["sum_u_s2"] / nc
            e_uc2 = st["sum_u_c2"] / nc
            e_usc = st["sum_u_sc"] / nc
            e_gus = st["sum_gu_s"] / nc

            var_gs = max(1e-30, e_gs2 - mu_gs * mu_gs)
            var_gc = max(1e-30, e_gc2 - mu_gc * mu_gc)
            var_us = max(1e-30, e_us2 - mu_us * mu_us)
            var_uc = max(1e-30, e_uc2 - mu_uc * mu_uc)
            rho_g = (e_gsc - mu_gs * mu_gc) / math.sqrt(var_gs * var_gc)
            rho_u = (e_usc - mu_us * mu_uc) / math.sqrt(var_us * var_uc)
            rho_hat = 0.5 * (rho_g + rho_u)
            c_gu_act = (e_gus - mu_gs * mu_us) / math.sqrt(var_gs * var_us)
            c_gu_w = float(self.c_gu_weight_by_layer[li])
            sigma_g_hat = math.sqrt(max(1e-12, var_gs))

            mu11 = st["sum_m11"] / nc
            e11 = st["sum_m11_2"] / nc
            var11 = max(1e-30, e11 - mu11 * mu11)

            def _emp_arm(s_m: float, s_m2: float, s_m11: float, mse00_ref: float | None = None) -> dict[str, float]:
                mu_a = s_m / nc
                e_a = s_m2 / nc
                ip_a = s_m11 / nc
                cos_a = ip_a / math.sqrt(max(1e-30, e_a * e11))
                var_a = max(1e-30, e_a - mu_a * mu_a)
                corr_a = (ip_a - mu_a * mu11) / math.sqrt(var_a * var11)
                mse_a = max(0.0, e_a + e11 - 2.0 * ip_a)
                r2_mse_a = 1.0 - (mse_a / var11)
                rec_mse_a = (1.0 - mse_a / max(1e-30, mse00_ref)) if mse00_ref is not None else 0.0
                return {
                    "cos": cos_a,
                    "corr": corr_a,
                    "R2_OLS": corr_a * corr_a,
                    "R2_MSE": r2_mse_a,
                    "mse": mse_a,
                    "Rec_MSE": rec_mse_a,
                }

            a00 = _emp_arm(st["sum_m00"], st["sum_m00_2"], st["sum_m00_m11"])
            mse00 = max(1e-30, a00["mse"])
            a10 = _emp_arm(st["sum_m10"], st["sum_m10_2"], st["sum_m10_m11"], mse00)
            a01 = _emp_arm(st["sum_m01"], st["sum_m01_2"], st["sum_m01_m11"], mse00)

            s_gate_mse = a10["Rec_MSE"]
            s_up_mse = a01["Rec_MSE"]
            s_syn_mse = 1.0 - s_gate_mse - s_up_mse
            ratio_mse = (s_gate_mse / s_up_mse) if abs(s_up_mse) > 1e-12 else float("nan")

            cos_gap = max(1e-30, 1.0 - a00["cos"])
            s_gate_cos = (a10["cos"] - a00["cos"]) / cos_gap
            s_up_cos = (a01["cos"] - a00["cos"]) / cos_gap
            s_syn_cos = 1.0 - s_gate_cos - s_up_cos

            emp_dict = {
                "cos_G00": a00["cos"],
                "cos_G10": a10["cos"],
                "cos_G01": a01["cos"],
                "R2_OLS_G00": a00["R2_OLS"],
                "R2_OLS_G10": a10["R2_OLS"],
                "R2_OLS_G01": a01["R2_OLS"],
                "R2_MSE_G00": a00["R2_MSE"],
                "R2_MSE_G10": a10["R2_MSE"],
                "R2_MSE_G01": a01["R2_MSE"],
                "Rec_MSE_G10": a10["Rec_MSE"],
                "Rec_MSE_G01": a01["Rec_MSE"],
                "S_gate_mse": s_gate_mse,
                "S_up_mse": s_up_mse,
                "S_syn_mse": s_syn_mse,
                "gate_over_up_ratio_mse": ratio_mse,
                "S_gate_cos": s_gate_cos,
                "S_up_cos": s_up_cos,
                "S_syn_cos": s_syn_cos,
            }

            nul_dict = compute_swiglu_gaussian_null(
                rho=rho_hat, c_gu=c_gu_w, sigma_g=sigma_g_hat, act_name=spec.act_name, n_nodes=80
            )

            l3a_layer: dict[str, Any] = {}
            l3n = max(1, int(st["l3a_n"]))
            for k in self.audit_k_grid:
                fe_th = lemma3a_chi_tail_energy(k, self.d_fiber)
                fe_emp = float(st["l3a_f_e_emp"][k] / l3n) if st["l3a_n"] > 0 else float("nan")
                eta_m = float(st["l3a_eta_nat"][k] / l3n) if st["l3a_n"] > 0 else float("nan")
                rec_iso_emp = float(st["l3a_rec_iso_emp"][k] / l3n) if st["l3a_n"] > 0 else float("nan")
                rec_iso_th = lemma3a_iso_energy_rec_mse(eta_m, fe_th) if math.isfinite(eta_m) else float("nan")
                l3a_layer[str(k)] = {
                    "k": int(k),
                    "d_fiber": self.d_fiber,
                    "frac_k_over_d": float(k / self.d_fiber),
                    "f_E_theory": fe_th,
                    "f_E_emp": fe_emp,
                    "abs_err_pp": abs(fe_emp - fe_th) * 100.0 if math.isfinite(fe_emp) else float("nan"),
                    "eta_nat_mean": eta_m,
                    "rec_mse_rot_raw_emp": fe_emp,
                    "rec_mse_rot_iso_emp": rec_iso_emp,
                    "rec_mse_rot_iso_theory": rec_iso_th,
                }
                if math.isfinite(fe_emp):
                    l3a_by_k_acc[k]["f_E_emp"].append(fe_emp)
                    l3a_by_k_acc[k]["eta_nat"].append(eta_m)
                    l3a_by_k_acc[k]["rec_iso_emp"].append(rec_iso_emp)

            per_layer[str(li)] = {
                "layer_idx": li,
                "n_instances": int(st["n_rows"]),
                "rho_hat": rho_hat,
                "rho_g_hat": rho_g,
                "rho_u_hat": rho_u,
                "c_gu_weight": c_gu_w,
                "c_gu_act": c_gu_act,
                "sigma_g_hat": sigma_g_hat,
                "empirical": emp_dict,
                "gaussian_null": nul_dict,
                "lemma3a_by_k": l3a_layer,
            }
            if st["n_rows"] > 0:
                layer_emp_list.append(emp_dict)
                layer_nul_list.append(nul_dict)
                rho_vals.append(rho_hat)
                c_gu_w_vals.append(c_gu_w)
                c_gu_a_vals.append(c_gu_act)
                sig_g_vals.append(sigma_g_hat)

        def _mean_dict(dicts: list[dict[str, float]]) -> dict[str, float | None]:
            if not dicts:
                return {}
            out_m: dict[str, float | None] = {}
            for k in dicts[0]:
                vals = [float(d[k]) for d in dicts if k in d and math.isfinite(float(d[k]))]
                out_m[k] = float(np.mean(vals)) if vals else None
            return out_m

        l3a_summary: dict[str, Any] = {}
        all_errs_pp: list[float] = []
        for k in self.audit_k_grid:
            fe_th = lemma3a_chi_tail_energy(k, self.d_fiber)
            fe_list = l3a_by_k_acc[k]["f_E_emp"]
            eta_list = l3a_by_k_acc[k]["eta_nat"]
            iso_list = l3a_by_k_acc[k]["rec_iso_emp"]
            fe_mean = float(np.mean(fe_list)) if fe_list else float("nan")
            eta_mean = float(np.mean(eta_list)) if eta_list else float("nan")
            iso_mean = float(np.mean(iso_list)) if iso_list else float("nan")
            err_pp = abs(fe_mean - fe_th) * 100.0 if math.isfinite(fe_mean) else float("nan")
            if math.isfinite(err_pp):
                all_errs_pp.append(err_pp)
            l3a_summary[str(k)] = {
                "k": int(k),
                "d_fiber": self.d_fiber,
                "frac_k_over_d": float(k / self.d_fiber),
                "f_E_theory": fe_th,
                "f_E_emp_mean": fe_mean if math.isfinite(fe_mean) else None,
                "abs_err_pp": err_pp if math.isfinite(err_pp) else None,
                "eta_nat_mean": eta_mean if math.isfinite(eta_mean) else None,
                "rec_mse_rot_raw_emp": fe_mean if math.isfinite(fe_mean) else None,
                "rec_mse_rot_iso_emp": iso_mean if math.isfinite(iso_mean) else None,
                "rec_mse_rot_iso_theory": (
                    lemma3a_iso_energy_rec_mse(eta_mean, fe_th) if math.isfinite(eta_mean) else None
                ),
            }

        return {
            "n_pairs": int(n_pairs),
            "n_post_layers": len(self.post_layers),
            "is_moe": self.is_moe,
            "d_fiber": self.d_fiber,
            "audit_k_grid": list(self.audit_k_grid),
            "summary_across_layers": {
                "rho_hat_mean": float(np.mean(rho_vals)) if rho_vals else None,
                "c_gu_weight_mean": float(np.mean(c_gu_w_vals)) if c_gu_w_vals else None,
                "c_gu_act_mean": float(np.mean(c_gu_a_vals)) if c_gu_a_vals else None,
                "sigma_g_hat_mean": float(np.mean(sig_g_vals)) if sig_g_vals else None,
                "empirical": _mean_dict(layer_emp_list),
                "gaussian_null": _mean_dict(layer_nul_list),
                "lemma3a_chi_tail": l3a_summary,
                "lemma3a_mean_abs_err_pp": float(np.mean(all_errs_pp)) if all_errs_pp else None,
                "lemma3a_max_abs_err_pp": float(np.max(all_errs_pp)) if all_errs_pp else None,
            },
            "per_layer": per_layer,
        }


# ---------------------------------------------------------------------------
# 4. TargetSwiGLURef & Unified Dense + MoE CausalSwiGLUClampHook
# ---------------------------------------------------------------------------


@dataclass
class TargetSwiGLURef:
    """Clean target SwiGLU pre-activations `(g_self, u_self)` (+ MoE routing) at `p_subj` and optional `t_ans`."""

    is_moe: bool
    # Dense captures (layer -> [d_ff] fp32 CPU)
    dense_gate_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    dense_up_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    ans_dense_gate_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    ans_dense_up_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    # MoE captures
    top_idx_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    top_w_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    top1_by_layer: dict[int, int] = field(default_factory=dict)
    expert_gate_by_layer: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    expert_up_by_layer: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    shared_out_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    # Optional MoE t_ans captures
    ans_top_idx_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    ans_top_w_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    ans_top1_by_layer: dict[int, int] = field(default_factory=dict)
    ans_expert_gate_by_layer: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    ans_expert_up_by_layer: dict[int, dict[int, torch.Tensor]] = field(default_factory=dict)
    ans_shared_out_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)


@torch.no_grad()
def capture_swiglu_targets_for_prompts(
    adapter: ModelAdapter,
    prompt_ids_list: Sequence[list[int]],
    subj_pos_list: Sequence[int],
    layers: Sequence[int],
    *,
    batch_size: int = 16,
    device: torch.device,
    capture_ans: bool = False,
    ans_pos_list: Sequence[int] | None = None,
) -> list[TargetSwiGLURef]:
    """Capture exact fp32 clean target SwiGLU `(g_self, u_self)` (+ MoE routing) in ONE batched forward pass."""
    target_layers = [int(l) for l in layers]
    n = len(prompt_ids_list)
    if ans_pos_list is not None:
        if len(ans_pos_list) != n:
            raise ValueError(f"ans_pos_list len ({len(ans_pos_list)}) != prompt_ids_list len ({n})")
        capture_ans = True

    is_moe_model = bool(adapter.get_layer(target_layers[0]).is_moe)
    refs: list[TargetSwiGLURef | None] = [None] * n

    by_len: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(prompt_ids_list):
        by_len[len(ids)].append(i)

    last_mlp_in: dict[int, torch.Tensor] = {}
    last_exp_cap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    last_rtr_cap: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
    batch_capture: dict[int, tuple[dict[str, Any], dict[str, Any] | None]] = {}
    cur_pos: dict[str, torch.Tensor | None] = {"pos": None, "ans_pos": None}
    handles: list[Any] = []

    def _cap_slot(
        sp: LayerSpec,
        b_sz: int,
        seq_len: int,
        pos_dev: torch.Tensor,
        u_3d: torch.Tensor,
        exp_cap: tuple[torch.Tensor, torch.Tensor] | None,
        rtr_cap: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None,
    ) -> dict[str, Any]:
        b_idx = torch.arange(b_sz, device=pos_dev.device)
        u_p_fp32 = u_3d[b_idx, pos_dev].float()
        if not sp.is_moe:
            g_p, u_p = _compute_dense_gate_up_batch_fp32(sp, u_p_fp32)
            return {"dense_g": g_p.detach().cpu(), "dense_u": u_p.detach().cpu()}

        idx_p, w_p, top1_p = _resolve_live_routing_at_pos(sp, b_sz, seq_len, pos_dev, u_p_fp32, exp_cap, rtr_cap)
        idx_cpu = idx_p.detach().cpu()
        w_cpu = w_p.detach().cpu()
        top1_cpu = top1_p.detach().cpu()
        g_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(b_sz)]
        u_per_b: list[dict[int, torch.Tensor]] = [{} for _ in range(b_sz)]

        by_e: dict[int, list[int]] = defaultdict(list)
        idx_list = idx_cpu.tolist()
        for b in range(b_sz):
            for e in idx_list[b]:
                by_e[int(e)].append(b)
        for e, b_rows in by_e.items():
            uniq_b = sorted(set(b_rows))
            b_t = torch.tensor(uniq_b, dtype=torch.long, device=u_p_fp32.device)
            g_e, u_e = _compute_experts_gate_up_batch_fp32(sp, e, u_p_fp32.index_select(0, b_t))
            g_e_cpu = g_e.detach().cpu()
            u_e_cpu = u_e.detach().cpu()
            for j, b in enumerate(uniq_b):
                g_per_b[b][e] = g_e_cpu[j]
                u_per_b[b][e] = u_e_cpu[j]

        se_cpu = _compute_shared_expert_batch_fp32(sp, u_p_fp32).detach().cpu() if sp.shared_expert is not None else None
        return {
            "top_idx": idx_cpu,
            "top_w": w_cpu,
            "top1": top1_cpu,
            "exp_g": g_per_b,
            "exp_u": u_per_b,
            "se": se_cpu,
        }

    try:
        for l_idx in target_layers:
            spec = adapter.get_layer(l_idx)

            def _mk_mlp_pre(li: int):
                def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if args and isinstance(args[0], torch.Tensor):
                        last_mlp_in[li] = args[0].detach()
                return _pre

            handles.append(spec.mlp_block.register_forward_pre_hook(_mk_mlp_pre(l_idx)))

            if spec.is_moe and spec.experts_format == "fused_3d" and spec.experts is not None:
                def _mk_exp_pre(li: int):
                    def _pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                            last_exp_cap[li] = (args[1].detach(), args[2].detach())
                    return _pre

                handles.append(spec.experts.register_forward_pre_hook(_mk_exp_pre(l_idx)))

            if spec.is_moe and spec.router is not None:
                def _mk_rtr_post(li: int):
                    def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                        last_rtr_cap[li] = _extract_router_tuple_parts(out)
                    return _post

                handles.append(spec.router.register_forward_hook(_mk_rtr_post(l_idx)))

            def _mk_mlp_post(li: int, sp: LayerSpec):
                def _post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    u_in = last_mlp_in.pop(li, None)
                    exp_cap = last_exp_cap.pop(li, None)
                    rtr_cap = last_rtr_cap.pop(li, None)
                    pos_t = cur_pos["pos"]
                    if pos_t is None or u_in is None:
                        return
                    hs_out = out[0] if isinstance(out, tuple) else out
                    b_sz, seq_len, _ = hs_out.shape
                    pos_dev = _normalize_positions(pos_t, b_sz, seq_len, hs_out.device)
                    u_3d = _reshape_token_tensor_to_3d(u_in, b_sz, seq_len)

                    subj_cap = _cap_slot(sp, b_sz, seq_len, pos_dev, u_3d, exp_cap, rtr_cap)
                    ans_cap: dict[str, Any] | None = None
                    if capture_ans:
                        ans_raw = cur_pos["ans_pos"]
                        if ans_raw is not None:
                            ans_dev = _normalize_positions(ans_raw, b_sz, seq_len, hs_out.device)
                        else:
                            ans_dev = torch.full((b_sz,), seq_len - 1, dtype=torch.long, device=hs_out.device)
                        if torch.equal(ans_dev, pos_dev):
                            ans_cap = subj_cap
                        else:
                            ans_cap = _cap_slot(sp, b_sz, seq_len, ans_dev, u_3d, exp_cap, rtr_cap)
                    batch_capture[li] = (subj_cap, ans_cap)
                return _post

            handles.append(spec.mlp_block.register_forward_hook(_mk_mlp_post(l_idx, spec)))

        was_training = adapter.model.training
        adapter.model.eval()
        try:
            for _slen, indices in by_len.items():
                for start in range(0, len(indices), batch_size):
                    chunk = indices[start : start + batch_size]
                    inp = torch.tensor([prompt_ids_list[i] for i in chunk], dtype=torch.long, device=device)
                    pos_t = torch.tensor([int(subj_pos_list[i]) for i in chunk], dtype=torch.long, device=device)
                    ans_t = (
                        torch.tensor([int(ans_pos_list[i]) for i in chunk], dtype=torch.long, device=device)
                        if ans_pos_list is not None
                        else None
                    )
                    batch_capture.clear()
                    cur_pos["pos"] = pos_t
                    cur_pos["ans_pos"] = ans_t
                    _call_model_forward(adapter.model, inp, use_cache=False)
                    cur_pos["pos"] = None
                    cur_pos["ans_pos"] = None

                    for bi, orig_i in enumerate(chunk):
                        ref = TargetSwiGLURef(is_moe=is_moe_model)
                        for li in target_layers:
                            subj_cap, ans_cap = batch_capture[li]
                            if not adapter.get_layer(li).is_moe:
                                ref.dense_gate_by_layer[li] = subj_cap["dense_g"][bi]
                                ref.dense_up_by_layer[li] = subj_cap["dense_u"][bi]
                                if ans_cap is not None:
                                    ref.ans_dense_gate_by_layer[li] = ans_cap["dense_g"][bi]
                                    ref.ans_dense_up_by_layer[li] = ans_cap["dense_u"][bi]
                            else:
                                ref.top_idx_by_layer[li] = subj_cap["top_idx"][bi]
                                ref.top_w_by_layer[li] = subj_cap["top_w"][bi]
                                ref.top1_by_layer[li] = int(subj_cap["top1"][bi].item())
                                ref.expert_gate_by_layer[li] = subj_cap["exp_g"][bi]
                                ref.expert_up_by_layer[li] = subj_cap["exp_u"][bi]
                                if subj_cap["se"] is not None:
                                    ref.shared_out_by_layer[li] = subj_cap["se"][bi]
                                if ans_cap is not None:
                                    ref.ans_top_idx_by_layer[li] = ans_cap["top_idx"][bi]
                                    ref.ans_top_w_by_layer[li] = ans_cap["top_w"][bi]
                                    ref.ans_top1_by_layer[li] = int(ans_cap["top1"][bi].item())
                                    ref.ans_expert_gate_by_layer[li] = ans_cap["exp_g"][bi]
                                    ref.ans_expert_up_by_layer[li] = ans_cap["exp_u"][bi]
                                    if ans_cap["se"] is not None:
                                        ref.ans_shared_out_by_layer[li] = ans_cap["se"][bi]
                        refs[orig_i] = ref
        finally:
            if was_training:
                adapter.model.train()
    finally:
        for h in reversed(handles):
            h.remove()
        last_mlp_in.clear()
        last_exp_cap.clear()
        last_rtr_cap.clear()

    return [r for r in refs if r is not None]


class CausalSwiGLUClampHook:
    """Unified fp32 counterfactual SwiGLU clamping hook for BOTH MoE and Dense MLPs.

    Guarantees:
      - Bit-exact `0.0` drift on EVERY token position `t not in clamped_positions(b)`.
      - Strict `p_subj == t_ans` deduplication in `clamp_positions="subj_and_ans"` (never double-clamps!).
      - Exact KV-cache decode safety (`kv_cache_safe=True` skips `seq_len == 1` post-prefill steps).
      - All SwiGLU, `Q_{2Pi}`, and write-norm matching math executes strictly in `fp32`.
      - Supports optional zero-extra-pass `OfflineSwiGLUAuditor` inside `mode="observe_only"`.
    """

    VALID_MODES: tuple[str, ...] = (
        "observe_only",
        "oracle_router_only",
        "swiglu_gate_only",
        "swiglu_up_only",
        "swiglu_both",
        "oracle_both",
        "gate_sign_only",
        "gate_topk_bin",
        "gate_topk_amp",
        "sparse_nat_def",
        "sparse_q2pi_exp_raw",
        "sparse_q2pi_exp_write",
        "sparse_q2pi_union_write",
    )
    VALID_CLAMP_POSITIONS: tuple[str, ...] = ("subj", "ans", "subj_and_ans")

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
        kv_cache_safe: bool = True,
        use_delta_clamp: bool = True,
        record_layer_diffs: bool = False,
        offline_auditor: OfflineSwiGLUAuditor | None = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported CausalSwiGLUClampHook mode {mode!r}; expected {self.VALID_MODES}")
        if clamp_positions not in self.VALID_CLAMP_POSITIONS:
            raise ValueError(
                f"Unsupported clamp_positions {clamp_positions!r}; expected {self.VALID_CLAMP_POSITIONS}"
            )
        if mode != "observe_only" and target_refs is None:
            raise ValueError(f"CausalSwiGLUClampHook mode={mode!r} requires target_refs")
        if clamp_positions in ("subj", "subj_and_ans") and positions is None:
            raise ValueError(f"clamp_positions={clamp_positions!r} requires `positions` (p_subj)")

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
        u_rows_fp32: torch.Tensor,  # [M, d_model]
        slot: str,
        refs: Sequence[TargetSwiGLURef],
        *,
        need_unclamped: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute Dense MLP `(recomp_unclamped_or_None, delta_or_clamped)` in fp32."""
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
            if self.mode in ("sparse_q2pi_exp_raw", "sparse_q2pi_exp_write")
            else None
        )

        def _dense_write(da: torch.Tensor) -> torch.Tensor:
            return _apply_post_ffn_gain_if_any(spec, _compute_dense_down_batch_fp32(spec, da, include_bias=False))

        m_patched, w_errs = _apply_swiglu_intervention_fp32(
            self.mode,
            g_live,
            u_live,
            g_self,
            u_self,
            act_name=spec.act_name,
            k=self.k,
            q2pi_tr=q2pi_tr,
            write_fn=_dense_write if self.mode == "sparse_q2pi_exp_write" else None,
        )
        if w_errs:
            self.write_norm_rel_errs.extend(w_errs)

        m_live = apply_activation_fp32(g_live, spec.act_name) * u_live
        recomp_unclamped = _compute_dense_down_batch_fp32(spec, m_live, include_bias=True) if need_unclamped else None
        if self.use_delta_clamp:
            # Exact bias-canceling delta: F.linear(m_patched - m_live, W_down) -> bit-exact 0.0 on self-clamp!
            delta_fp32 = _compute_dense_down_batch_fp32(spec, m_patched - m_live, include_bias=False)
            return recomp_unclamped, delta_fp32
        recomp_clamped = _compute_dense_down_batch_fp32(spec, m_patched, include_bias=True)
        return recomp_unclamped, recomp_clamped

    def _eval_moe_unclamped_fp32(
        self,
        spec: LayerSpec,
        u_rows_fp32: torch.Tensor,  # [M, d_model]
        idx_t: torch.Tensor,  # [M, K]
        w_t: torch.Tensor,  # [M, K]
    ) -> torch.Tensor:
        """Exact fp32 unclamped MoE output `[M, d_model]` for raw-parity verification."""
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
        u_rows_fp32: torch.Tensor,  # [M, d_model]
        swap_idx: torch.Tensor,  # [M, K]
        swap_w: torch.Tensor,  # [M, K]
        slot: str,
        refs: Sequence[TargetSwiGLURef],
        *,
        need_unclamped: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute MoE `(recomp_unclamped_or_None, delta_or_clamped)` in fp32 for any EXP-7 mode."""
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

        # Case A: Router-modifying modes (`oracle_router_only`, `oracle_both`)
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

        # Case B: Shared-expert union Q_{2Pi} (`sparse_q2pi_union_write`)
        swap_idx_cpu = swap_idx.detach().cpu().tolist()
        swap_w_cpu = swap_w.detach().cpu().tolist()
        if self.mode == "sparse_q2pi_union_write":
            delta_out = torch.zeros((m_sz, d_model), device=dev, dtype=torch.float32)
            for b in range(m_sz):
                ref_g_map = getattr(refs[b], g_attr)[li]
                ref_u_map = getattr(refs[b], u_attr)[li]
                # Deduplicate expert IDs while preserving sorted deterministic order for the union fiber
                w_by_e: dict[int, float] = {}
                for e_id, w_val in zip(swap_idx_cpu[b], swap_w_cpu[b]):
                    ei = int(e_id)
                    if ei in ref_g_map:
                        w_by_e[ei] = w_by_e.get(ei, 0.0) + float(w_val)
                shared_es = sorted(w_by_e.keys())
                if not shared_es:
                    continue

                u_b = u_rows_fp32[b : b + 1]  # [1, d_model]
                deficits: list[torch.Tensor] = []
                for ei in shared_es:
                    g_l, u_l = _compute_experts_gate_up_batch_fp32(spec, ei, u_b)
                    m_l = apply_activation_fp32(g_l[0], spec.act_name) * u_l[0]
                    g_s = ref_g_map[ei].to(device=dev, dtype=torch.float32)
                    u_s = ref_u_map[ei].to(device=dev, dtype=torch.float32)
                    m_s = apply_activation_fp32(g_s, spec.act_name) * u_s
                    deficits.append(m_s - m_l)

                d_exp = int(deficits[0].shape[0])
                d_union = torch.cat(deficits, dim=0)  # [m_sh * d_exp]
                d_tot = int(d_union.shape[0])
                k_eff = max(0, min(self.k, d_tot))
                if k_eff == 0:
                    continue

                # Native union top-k deficit
                if k_eff >= d_tot:
                    delta_nat_u = d_union
                    delta_rot_raw_u = d_union
                else:
                    idx_nat = torch.topk(d_union.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
                    delta_nat_u = torch.zeros_like(d_union)
                    delta_nat_u.scatter_(0, idx_nat, d_union.gather(0, idx_nat))

                    tr_u = _get_cached_q2pi(
                        self.q2pi_cache,
                        tag="exp7_q2pi_union",
                        layer_idx=li,
                        d_act=d_tot,
                        seed=self.q2pi_seed,
                        device=dev,
                    )
                    d_rot_u = tr_u.forward(d_union.unsqueeze(0)).squeeze(0)
                    idx_rot = torch.topk(d_rot_u.abs(), k=k_eff, dim=-1, largest=True, sorted=False).indices
                    d_rot_masked = torch.zeros_like(d_rot_u)
                    d_rot_masked.scatter_(0, idx_rot, d_rot_u.gather(0, idx_rot))
                    delta_rot_raw_u = tr_u.inverse(d_rot_masked.unsqueeze(0)).squeeze(0)

                def _union_write(vec_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    raw_y = torch.zeros((1, d_model), device=dev, dtype=torch.float32)
                    for r_i, ei in enumerate(shared_es):
                        blk = vec_u[r_i * d_exp : (r_i + 1) * d_exp].unsqueeze(0)
                        raw_y = raw_y + w_by_e[ei] * _compute_experts_down_no_bias_fp32(spec, ei, blk)
                    eff_y = _apply_post_ffn_gain_if_any(spec, raw_y)
                    return raw_y.squeeze(0), eff_y.squeeze(0)

                _, eff_nat = _union_write(delta_nat_u)
                raw_rot, eff_rot = _union_write(delta_rot_raw_u)
                n_nat = float(torch.linalg.norm(eff_nat).item())
                n_rot = float(torch.linalg.norm(eff_rot).item())
                if n_nat > 1e-12 and n_rot > 1e-12:
                    scale = n_nat / n_rot
                    raw_matched = raw_rot * scale
                    eff_matched = eff_rot * scale
                    n_chk = float(torch.linalg.norm(eff_matched).item())
                    self.write_norm_rel_errs.append(abs(n_chk - n_nat) / n_nat)
                    delta_out[b] = raw_matched
            if self.use_delta_clamp:
                return recomp_unclamped, delta_out
            assert recomp_unclamped is not None
            return recomp_unclamped, recomp_unclamped + delta_out

        # Case C: Shared-expert per-expert SwiGLU interventions (2x2, 4-step telescoping, per-expert sparse Q_{2Pi})
        # Routing `(swap_idx, swap_w)` is untouched; only shared experts `e in E_live & E_self` change!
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
                if self.mode in ("sparse_q2pi_exp_raw", "sparse_q2pi_exp_write")
                else None
            )

            def _exp_write(da: torch.Tensor, e_id: int = e) -> torch.Tensor:
                return _apply_post_ffn_gain_if_any(spec, _compute_experts_down_no_bias_fp32(spec, e_id, da))

            m_patched, w_errs = _apply_swiglu_intervention_fp32(
                self.mode,
                g_live,
                u_live,
                g_self,
                u_self,
                act_name=spec.act_name,
                k=self.k,
                q2pi_tr=q2pi_tr,
                write_fn=_exp_write if self.mode == "sparse_q2pi_exp_write" else None,
            )
            if w_errs:
                self.write_norm_rel_errs.extend(w_errs)

            m_live = apply_activation_fp32(g_live, spec.act_name) * u_live
            delta_m = m_patched - m_live
            delta_y = _compute_experts_down_no_bias_fp32(spec, e, delta_m) * w_vec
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

    def attach(self) -> "CausalSwiGLUClampHook":
        if self._handles:
            raise RuntimeError("CausalSwiGLUClampHook already attached")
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
                                f"CausalSwiGLUClampHook layer {li}: expected 3D Tensor from mlp_block, "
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
                            # Guaranteed 0.0 modification passthrough!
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
                                    sp, u_rows, s_idx, s_w, slot_name, slot_refs, need_unclamped=need_unclamped
                                )
                            else:
                                recomp_uncl, upd = self._eval_dense_slot_fp32(
                                    sp, u_rows, slot_name, slot_refs, need_unclamped=need_unclamped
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
                            # CRITICAL INVARIANT — ZERO DOUBLE-CLAMPING when pos_ans[b] == pos_subj[b]!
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

    def __enter__(self) -> "CausalSwiGLUClampHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 5. Fail-Fast `G_SWIGLU_PARITY` Gate (Dense + MoE fused_3d & module_list)
# ---------------------------------------------------------------------------


def _make_perturbed_ref(
    ref: TargetSwiGLURef,
    layer_idx: int,
    *,
    g_scale: float = 1.35,
    g_shift: float = 0.25,
    u_scale: float = 1.25,
    u_shift: float = -0.20,
    ans_g_shift: float = -0.30,
    ans_u_shift: float = 0.35,
    keep_g_exact: bool = False,
    keep_u_exact: bool = False,
) -> TargetSwiGLURef:
    """Construct a single-layer perturbed copy of `ref` for non-zero parity & telescoping checks."""
    out = TargetSwiGLURef(is_moe=ref.is_moe)
    if not ref.is_moe:
        g0 = ref.dense_gate_by_layer[layer_idx]
        u0 = ref.dense_up_by_layer[layer_idx]
        out.dense_gate_by_layer[layer_idx] = g0.clone() if keep_g_exact else (g0 * g_scale + g_shift)
        out.dense_up_by_layer[layer_idx] = u0.clone() if keep_u_exact else (u0 * u_scale + u_shift)
        if layer_idx in ref.ans_dense_gate_by_layer:
            ag0 = ref.ans_dense_gate_by_layer[layer_idx]
            au0 = ref.ans_dense_up_by_layer[layer_idx]
            out.ans_dense_gate_by_layer[layer_idx] = ag0.clone() if keep_g_exact else (ag0 * g_scale + ans_g_shift)
            out.ans_dense_up_by_layer[layer_idx] = au0.clone() if keep_u_exact else (au0 * u_scale + ans_u_shift)
        return out

    out.top_idx_by_layer[layer_idx] = ref.top_idx_by_layer[layer_idx].clone()
    out.top_w_by_layer[layer_idx] = ref.top_w_by_layer[layer_idx].clone()
    out.top1_by_layer[layer_idx] = ref.top1_by_layer[layer_idx]
    out.expert_gate_by_layer[layer_idx] = {
        e: (t.clone() if keep_g_exact else (t * g_scale + g_shift))
        for e, t in ref.expert_gate_by_layer[layer_idx].items()
    }
    out.expert_up_by_layer[layer_idx] = {
        e: (t.clone() if keep_u_exact else (t * u_scale + u_shift))
        for e, t in ref.expert_up_by_layer[layer_idx].items()
    }
    if layer_idx in ref.shared_out_by_layer:
        out.shared_out_by_layer[layer_idx] = ref.shared_out_by_layer[layer_idx].clone()
    if layer_idx in ref.ans_top_idx_by_layer:
        out.ans_top_idx_by_layer[layer_idx] = ref.ans_top_idx_by_layer[layer_idx].clone()
        out.ans_top_w_by_layer[layer_idx] = ref.ans_top_w_by_layer[layer_idx].clone()
        out.ans_top1_by_layer[layer_idx] = ref.ans_top1_by_layer[layer_idx]
        out.ans_expert_gate_by_layer[layer_idx] = {
            e: (t.clone() if keep_g_exact else (t * g_scale + ans_g_shift))
            for e, t in ref.ans_expert_gate_by_layer[layer_idx].items()
        }
        out.ans_expert_up_by_layer[layer_idx] = {
            e: (t.clone() if keep_u_exact else (t * u_scale + ans_u_shift))
            for e, t in ref.ans_expert_up_by_layer[layer_idx].items()
        }
        if layer_idx in ref.ans_shared_out_by_layer:
            out.ans_shared_out_by_layer[layer_idx] = ref.ans_shared_out_by_layer[layer_idx].clone()
    return out


def _apply_monotone_transform_to_ref_gate(ref: TargetSwiGLURef, layer_idx: int) -> TargetSwiGLURef:
    """Strictly monotone sign-preserving transform on `g_self`: preserves rank & sign, alters EVERY amplitude."""
    def _tr(t: torch.Tensor) -> torch.Tensor:
        return torch.sign(t) * (t.abs().pow(1.6) * 2.7 + 0.05)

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


@torch.no_grad()
def run_g_swiglu_parity_check(
    adapter: ModelAdapter,
    tokenizer: Any,
    test_facts: Sequence[FactRecord],
    post_layers: Sequence[int],
    *,
    device: torch.device,
    primary_k: int = 8,
    union_k: int = 16,
    n_prompts: int = 3,
    check_dual_pos: bool = False,
) -> dict[str, Any]:
    """Fail-fast `G_SWIGLU_PARITY` gate verifying all 5 engineering invariants across Dense & MoE:

      (a) `observe_only` (`G00`) exact `0.0` logit diff;
      (b) self-clamp `G11` (plus `G10`, `G01`, `G10_sign_only`, `G10_topk_amp`, and MoE `C10_router`/`oracle_both`)
          exact delta-clamp parity (`B=1` & `B=2`) AND raw recomputation within depth-scaled bf16 tol with
          the bf16 tiny-margin tie guard `top1 == 1.0 or (not is_fp32 and max_abs < 0.05)`;
      (c) exact `0.0` off-position drift for ALL `t != pos` (and `t not in (p_subj, t_ans)`) + KV-cache decode safety;
      (d) exact `< 1e-5` fp32 write-norm matching for `S_q2pi_exp_write_k` & (MoE) `S_q2pi_union_write_k`;
      (e) exact telescoping consistency (`G10`/`G01` -> `G11` marginals, `G10_topk_amp(k=D) == G10`,
          `G10_topk_amp(k=0) == G00`, and `G10_topk_bin` bit-exact invariance under strictly monotone
          amplitude transforms on `g_self`, proving ZERO per-neuron oracle amplitude bits leak).
    """
    post_layers_l = [int(l) for l in post_layers]
    if not post_layers_l:
        raise RuntimeError("G_SWIGLU_PARITY requires non-empty post_layers")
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

    # 1. Capture self-references (with ans=True if dual_pos check requested)
    self_refs = capture_swiglu_targets_for_prompts(
        adapter,
        prompt_ids_list,
        subj_pos_list,
        post_layers_l,
        batch_size=1,
        device=device,
        capture_ans=True,
    )

    # 2. Unhooked baselines for B=1 and B=2
    base_logits_list: list[torch.Tensor] = []
    for ids in prompt_ids_list:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = _call_model_forward(model, inp, use_cache=False)
        logits = (out.logits if hasattr(out, "logits") else out[0])[:, -1, :].detach().float().cpu()
        base_logits_list.append(logits)

    b2_inp = torch.tensor([prompt_ids_list[0], prompt_ids_list[0]], dtype=torch.long, device=device)
    out_b2_base = _call_model_forward(model, b2_inp, use_cache=False)
    base_logits_b2 = (out_b2_base.logits if hasattr(out_b2_base, "logits") else out_b2_base[0])[:, -1, :].detach().float().cpu()

    # (a) observe_only (G00) MUST produce strictly 0.0 logit diff!
    obs_max_abs = 0.0
    for i, ids in enumerate(prompt_ids_list):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with CausalSwiGLUClampHook(
            adapter,
            post_layers_l,
            mode="observe_only",
            positions=[subj_pos_list[i]],
            kv_cache_safe=False,
        ) as hk_obs:
            out_o = _call_model_forward(model, inp, use_cache=False)
            lg_o = (out_o.logits if hasattr(out_o, "logits") else out_o[0])[:, -1, :].detach().float().cpu()
            if hk_obs.fired_layers != expected_layer_set:
                raise RuntimeError(
                    f"[G_SWIGLU_PARITY FAILED] observe_only fired={sorted(hk_obs.fired_layers)} != {sorted(expected_layer_set)}"
                )
        obs_max_abs = max(obs_max_abs, float((lg_o - base_logits_list[i]).abs().max().item()))
    observe_only_ok = bool(obs_max_abs == 0.0)

    # (b) Self-clamp delta parity across all identity-preserving modes
    check_modes = ["swiglu_both", "swiglu_gate_only", "swiglu_up_only", "gate_sign_only", "gate_topk_amp", "sparse_nat_def"]
    if is_moe:
        check_modes.extend(["oracle_router_only", "oracle_both"])

    mode_reports: dict[str, Any] = {}
    worst_delta = 0.0
    worst_layer_rel_l2 = 0.0
    all_layers_fired = True

    for mode in check_modes:
        m_max_abs = 0.0
        m_mean_vals: list[float] = []
        m_top1 = 0
        m_rel_l2 = 0.0
        for i, ids in enumerate(prompt_ids_list):
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with CausalSwiGLUClampHook(
                adapter,
                post_layers_l,
                mode=mode,
                positions=[subj_pos_list[i]],
                target_refs=[self_refs[i]],
                clamp_positions="subj",
                k=k_chk,
                kv_cache_safe=False,
                use_delta_clamp=True,
                record_layer_diffs=True,
            ) as hk:
                out_m = _call_model_forward(model, inp, use_cache=False)
                lg_m = (out_m.logits if hasattr(out_m, "logits") else out_m[0])[:, -1, :].detach().float().cpu()
                if hk.fired_layers != expected_layer_set:
                    all_layers_fired = False
                    raise RuntimeError(
                        f"[G_SWIGLU_PARITY FAILED] mode={mode} prompt={i} fired={sorted(hk.fired_layers)} != {sorted(expected_layer_set)}"
                    )
                if hk.layer_max_rel_l2_errs:
                    m_rel_l2 = max(m_rel_l2, max(hk.layer_max_rel_l2_errs.values()))
            dv = (lg_m - base_logits_list[i]).abs()
            m_max_abs = max(m_max_abs, float(dv.max().item()))
            m_mean_vals.append(float(dv.mean().item()))
            if int(lg_m.argmax(dim=-1).item()) == int(base_logits_list[i].argmax(dim=-1).item()):
                m_top1 += 1
        worst_delta = max(worst_delta, m_max_abs)
        worst_layer_rel_l2 = max(worst_layer_rel_l2, m_rel_l2)
        mode_reports[mode] = {
            "max_abs_logit_diff": m_max_abs,
            "mean_abs_logit_diff": float(np.mean(m_mean_vals)),
            "top1_exact_match": f"{m_top1}/{len(prompt_ids_list)}",
            "max_layer_raw_recomp_rel_l2_err": m_rel_l2,
        }

    # B=2 self-clamp check strictly against B=2 unhooked baseline!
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
    with CausalSwiGLUClampHook(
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
        if hk_b2.fired_layers != expected_layer_set:
            all_layers_fired = False
    b2_diff = float((lg_b2 - base_logits_b2).abs().max().item())
    worst_delta = max(worst_delta, b2_diff)

    # Raw recomputation (`use_delta_clamp=False`) on G11 / oracle_both across all 3 prompts
    raw_max_abs = 0.0
    raw_mean_vals: list[float] = []
    raw_top1_hits = 0
    for i, ids in enumerate(prompt_ids_list):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with CausalSwiGLUClampHook(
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

    # Helper to capture first post-layer mlp_block output under any hook config
    first_l = post_layers_l[0]
    first_spec = adapter.get_layer(first_l)
    inp0 = torch.tensor([prompt_ids_list[0]], dtype=torch.long, device=device)
    p_s0 = subj_pos_list[0]
    p_a0 = ans_pos_list[0]

    def _capture_first_l_out(hook_kwargs: dict[str, Any] | None = None) -> tuple[torch.Tensor, CausalSwiGLUClampHook | None]:
        buf: dict[str, torch.Tensor] = {}

        def _obs_l0(m: nn.Module, inp_a: Any, out_a: Any) -> None:
            buf["val"] = (out_a[0] if isinstance(out_a, tuple) else out_a).detach().clone()

        if hook_kwargs is None:
            h = first_spec.mlp_block.register_forward_hook(_obs_l0)
            try:
                _call_model_forward(model, inp0, use_cache=False)
            finally:
                h.remove()
            return buf["val"], None

        with CausalSwiGLUClampHook(adapter, [first_l], **hook_kwargs) as hk_loc:
            h = first_spec.mlp_block.register_forward_hook(_obs_l0)
            try:
                _call_model_forward(model, inp0, use_cache=False)
            finally:
                h.remove()
            return buf["val"], hk_loc

    orig_l0, _ = _capture_first_l_out(None)
    pert_ref0 = _make_perturbed_ref(self_refs[0], first_l)

    # (c) External non-zero perturbation check -> exact 0.0 off-position drift!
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

    # (d) Exact < 1e-5 fp32 write-norm matching check for sparse Q_{2Pi} (exp & MoE union)
    _, hk_we_exp = _capture_first_l_out(
        {
            "mode": "sparse_q2pi_exp_write",
            "positions": [p_s0],
            "target_refs": [pert_ref0],
            "clamp_positions": "subj",
            "k": k_chk,
            "kv_cache_safe": False,
            "use_delta_clamp": True,
        }
    )
    assert hk_we_exp is not None
    exp_we_max = max(hk_we_exp.write_norm_rel_errs) if hk_we_exp.write_norm_rel_errs else float("inf")
    exp_we_n = len(hk_we_exp.write_norm_rel_errs)

    union_we_max = 0.0
    union_we_n = 0
    if is_moe:
        u_k_chk = max(1, min(int(union_k), d_fiber * max(1, int(l0_spec.top_k or 2)) - 1))
        _, hk_we_u = _capture_first_l_out(
            {
                "mode": "sparse_q2pi_union_write",
                "positions": [p_s0],
                "target_refs": [pert_ref0],
                "clamp_positions": "subj",
                "k": u_k_chk,
                "kv_cache_safe": False,
                "use_delta_clamp": True,
            }
        )
        assert hk_we_u is not None
        union_we_max = max(hk_we_u.write_norm_rel_errs) if hk_we_u.write_norm_rel_errs else float("inf")
        union_we_n = len(hk_we_u.write_norm_rel_errs)

    write_energy_ok = bool(
        exp_we_n > 0
        and exp_we_max < write_err_tol
        and ((not is_moe) or (union_we_n > 0 and union_we_max < write_err_tol))
    )

    # (e) Exact telescoping & zero-oracle-amplitude monotonicity invariants at first_l!
    out_g10, _ = _capture_first_l_out(
        {"mode": "swiglu_gate_only", "positions": [p_s0], "target_refs": [pert_ref0], "kv_cache_safe": False}
    )
    out_amp_kD, _ = _capture_first_l_out(
        {"mode": "gate_topk_amp", "positions": [p_s0], "target_refs": [pert_ref0], "k": d_fiber, "kv_cache_safe": False}
    )
    out_amp_k0, _ = _capture_first_l_out(
        {"mode": "gate_topk_amp", "positions": [p_s0], "target_refs": [pert_ref0], "k": 0, "kv_cache_safe": False}
    )
    topk_amp_kD_diff = float((out_amp_kD - out_g10).abs().max().item())
    topk_amp_k0_diff = float((out_amp_k0 - orig_l0).abs().max().item())

    # Zero-oracle-amplitude proof for `gate_topk_bin`: strictly monotone rescaling of g_self MUST give 0.0 diff!
    mono_ref0 = _apply_monotone_transform_to_ref_gate(pert_ref0, first_l)
    out_bin_a, _ = _capture_first_l_out(
        {"mode": "gate_topk_bin", "positions": [p_s0], "target_refs": [pert_ref0], "k": k_chk, "kv_cache_safe": False}
    )
    out_bin_b, _ = _capture_first_l_out(
        {"mode": "gate_topk_bin", "positions": [p_s0], "target_refs": [mono_ref0], "k": k_chk, "kv_cache_safe": False}
    )
    topk_bin_mono_diff = float((out_bin_a - out_bin_b).abs().max().item())

    # Marginal Gate/Up 2x2 identities:
    # (1) u_self == u_live -> G10 == G11 and G01 == G00
    ref_u_eq = _make_perturbed_ref(self_refs[0], first_l, keep_u_exact=True)
    out_ueq_g10, _ = _capture_first_l_out(
        {"mode": "swiglu_gate_only", "positions": [p_s0], "target_refs": [ref_u_eq], "kv_cache_safe": False}
    )
    out_ueq_g01, _ = _capture_first_l_out(
        {"mode": "swiglu_up_only", "positions": [p_s0], "target_refs": [ref_u_eq], "kv_cache_safe": False}
    )
    out_ueq_g11, _ = _capture_first_l_out(
        {"mode": "swiglu_both", "positions": [p_s0], "target_refs": [ref_u_eq], "kv_cache_safe": False}
    )
    marg_ueq_10_11 = float((out_ueq_g10 - out_ueq_g11).abs().max().item())
    marg_ueq_01_00 = float((out_ueq_g01 - orig_l0).abs().max().item())

    # (2) g_self == g_live -> G01 == G11 and G10 == G00
    ref_g_eq = _make_perturbed_ref(self_refs[0], first_l, keep_g_exact=True)
    out_geq_g10, _ = _capture_first_l_out(
        {"mode": "swiglu_gate_only", "positions": [p_s0], "target_refs": [ref_g_eq], "kv_cache_safe": False}
    )
    out_geq_g01, _ = _capture_first_l_out(
        {"mode": "swiglu_up_only", "positions": [p_s0], "target_refs": [ref_g_eq], "kv_cache_safe": False}
    )
    out_geq_g11, _ = _capture_first_l_out(
        {"mode": "swiglu_both", "positions": [p_s0], "target_refs": [ref_g_eq], "kv_cache_safe": False}
    )
    marg_geq_01_11 = float((out_geq_g01 - out_geq_g11).abs().max().item())
    marg_geq_10_00 = float((out_geq_g10 - orig_l0).abs().max().item())

    tel_tol = 1e-5 if is_fp32 else 1e-3
    telescoping_ok = bool(
        topk_amp_kD_diff <= tel_tol
        and topk_amp_k0_diff == 0.0
        and topk_bin_mono_diff == 0.0
        and marg_ueq_10_11 <= tel_tol
        and marg_ueq_01_00 <= tel_tol
        and marg_geq_01_11 <= tel_tol
        and marg_geq_10_00 <= tel_tol
    )

    # KV-cache greedy equivalence check (3 steps)
    supports_kv_cache = False
    kv_parity_max_diff: float | None = None
    kv_dual_parity_max_diff: float | None = None

    def _run_kv_parity(clamp_pos_arg: str) -> tuple[bool, float]:
        toks_u: list[int] = []
        lg_u_last: torch.Tensor | None = None
        cur_u = inp0.clone()
        with CausalSwiGLUClampHook(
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
        with CausalSwiGLUClampHook(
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
            supports_kv_cache, kv_parity_max_diff = _run_kv_parity("subj")

    # Optional dual-position `[p_subj, t_ans]` parity check
    dual_pos_report: dict[str, Any] | None = None
    dual_pos_passed = True
    if check_dual_pos:
        dual_worst_delta = 0.0
        dual_worst_rel = 0.0
        dual_worst_off = 0.0
        dual_fired = True
        for d_mode in ("swiglu_gate_only", "swiglu_up_only", "swiglu_both"):
            for i, ids in enumerate(prompt_ids_list):
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                with CausalSwiGLUClampHook(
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
                    dual_fired = dual_fired and (hk_d.fired_layers == expected_layer_set)
                    if hk_d.layer_max_rel_l2_errs:
                        dual_worst_rel = max(dual_worst_rel, max(hk_d.layer_max_rel_l2_errs.values()))
                    dual_worst_off = max(dual_worst_off, hk_d.max_off_pos_drift)
                dual_worst_delta = max(dual_worst_delta, float((lgd - base_logits_list[i]).abs().max().item()))

        # B=2 dual-pos check against B=2 unhooked baseline
        with CausalSwiGLUClampHook(
            adapter,
            post_layers_l,
            mode="swiglu_both",
            positions=[p_s0, p_s0],
            ans_positions=[p_a0, p_a0],
            clamp_positions="subj_and_ans",
            target_refs=self_refs_b2,
            kv_cache_safe=False,
            use_delta_clamp=True,
            record_layer_diffs=True,
        ) as hk_d2:
            od2 = _call_model_forward(model, b2_inp, use_cache=False)
            lgd2 = (od2.logits if hasattr(od2, "logits") else od2[0])[:, -1, :].detach().float().cpu()
            dual_fired = dual_fired and (hk_d2.fired_layers == expected_layer_set)
            dual_worst_off = max(dual_worst_off, hk_d2.max_off_pos_drift)
        d2_diff = float((lgd2 - base_logits_b2).abs().max().item())
        dual_worst_delta = max(dual_worst_delta, d2_diff)

        # External dual-pos non-zero perturbation check + p_subj==t_ans dedup check!
        mod_dual, hk_dext = _capture_first_l_out(
            {
                "mode": "swiglu_both",
                "positions": [p_s0],
                "ans_positions": [p_a0],
                "clamp_positions": "subj_and_ans",
                "target_refs": [pert_ref0],
                "kv_cache_safe": False,
                "use_delta_clamp": True,
                "record_layer_diffs": True,
            }
        )
        assert hk_dext is not None
        off_dual = [t for t in range(seq_t) if t not in (p_s0, p_a0)]
        ext_dual_off = float((mod_dual[0, off_dual] - orig_l0[0, off_dual]).abs().max().item()) if off_dual else 0.0
        ext_dual_subj = float((mod_dual[0, p_s0] - orig_l0[0, p_s0]).abs().max().item())
        ext_dual_ans = float((mod_dual[0, p_a0] - orig_l0[0, p_a0]).abs().max().item())

        # Verify p_subj == t_ans deduplication directly!
        mod_dedup_subj, _ = _capture_first_l_out(
            {
                "mode": "swiglu_both",
                "positions": [p_a0],
                "ans_positions": [p_a0],
                "clamp_positions": "subj",
                "target_refs": [pert_ref0],
                "kv_cache_safe": False,
                "use_delta_clamp": True,
            }
        )
        mod_dedup_dual, _ = _capture_first_l_out(
            {
                "mode": "swiglu_both",
                "positions": [p_a0],
                "ans_positions": [p_a0],
                "clamp_positions": "subj_and_ans",
                "target_refs": [pert_ref0],
                "kv_cache_safe": False,
                "use_delta_clamp": True,
            }
        )
        dedup_diff = float((mod_dedup_dual - mod_dedup_subj).abs().max().item())

        if supports_kv_cache:
            dual_kv_ok, kv_dual_parity_max_diff = _run_kv_parity("subj_and_ans")
            if not dual_kv_ok:
                supports_kv_cache = False

        dual_pos_passed = bool(
            dual_fired
            and dual_worst_delta < delta_logit_tol
            and dual_worst_rel < raw_rel_l2_tol
            and dual_worst_off == 0.0
            and ext_dual_off == 0.0
            and ext_dual_subj > 0.0
            and ext_dual_ans > 0.0
            and dedup_diff == 0.0
        )
        dual_pos_report = {
            "passed": dual_pos_passed,
            "all_layers_fired": dual_fired,
            "delta_max_abs_logit_diff": dual_worst_delta,
            "batched_b2_max_abs_logit_diff": d2_diff,
            "max_layer_raw_recomp_rel_l2_err": dual_worst_rel,
            "internal_off_pos_max_drift": dual_worst_off,
            "external_off_pos_max_drift": ext_dual_off,
            "external_perturb_subj_max_delta": ext_dual_subj,
            "external_perturb_ans_max_delta": ext_dual_ans,
            "p_subj_eq_t_ans_dedup_max_diff": dedup_diff,
            "kv_cache_parity_max_diff": kv_dual_parity_max_diff,
        }

    delta_ok = bool(math.isfinite(worst_delta) and worst_delta < delta_logit_tol)
    layer_rel_ok = bool(math.isfinite(worst_layer_rel_l2) and worst_layer_rel_l2 < raw_rel_l2_tol)
    raw_end2end_ok = bool(
        math.isfinite(raw_mean_abs)
        and raw_mean_abs < raw_mean_logit_tol
        and (raw_top1_rate == 1.0 or (not is_fp32 and raw_max_abs < 0.05))
    )
    passed = bool(
        observe_only_ok
        and all_layers_fired
        and delta_ok
        and layer_rel_ok
        and raw_end2end_ok
        and off_pos_ok
        and write_energy_ok
        and telescoping_ok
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
        "write_energy_match_ok": write_energy_ok,
        "telescoping_consistency_ok": telescoping_ok,
        "check_dual_pos": bool(check_dual_pos),
        "dual_pos_passed": bool(dual_pos_passed),
        "model_dtype": str(model_dtype),
        "is_moe": is_moe,
        "experts_format": l0_spec.experts_format,
        "effective_norm_topk_prob": bool(_should_norm_topk_prob(l0_spec)) if is_moe else False,
        "d_fiber": d_fiber,
        "n_post_layers": len(post_layers_l),
        "tol": float(delta_logit_tol),
        "raw_layer_rel_l2_tol": float(raw_rel_l2_tol),
        "raw_mean_logit_tol": float(raw_mean_logit_tol),
        "max_abs_logit_diff": worst_delta,
        "batched_b2_max_abs_logit_diff": b2_diff,
        "max_layer_raw_recomp_rel_l2_err": worst_layer_rel_l2,
        "raw_recomp_max_abs_logit_diff": raw_max_abs,
        "raw_recomp_mean_abs_logit_diff": raw_mean_abs,
        "raw_recomp_top1_match_rate": raw_top1_rate,
        "external_off_pos_max_drift": ext_off_drift,
        "external_perturb_pos_max_delta": ext_pos_delta,
        "write_energy_parity": {
            "exp_write_max_rel_err": exp_we_max,
            "exp_write_n_checked": exp_we_n,
            "union_write_max_rel_err": union_we_max if is_moe else None,
            "union_write_n_checked": union_we_n if is_moe else 0,
            "tol": write_err_tol,
        },
        "telescoping_checks": {
            "topk_amp_kD_vs_G10_max_diff": topk_amp_kD_diff,
            "topk_amp_k0_vs_G00_max_diff": topk_amp_k0_diff,
            "topk_bin_monotone_invariance_max_diff": topk_bin_mono_diff,
            "marginal_u_eq_G10_vs_G11_max_diff": marg_ueq_10_11,
            "marginal_u_eq_G01_vs_G00_max_diff": marg_ueq_01_00,
            "marginal_g_eq_G01_vs_G11_max_diff": marg_geq_01_11,
            "marginal_g_eq_G10_vs_G00_max_diff": marg_geq_10_00,
        },
        "supports_kv_cache": supports_kv_cache,
        "kv_cache_parity_max_diff": kv_parity_max_diff,
        "modes": mode_reports,
    }
    if dual_pos_report is not None:
        diag["dual_pos"] = dual_pos_report

    if not passed:
        raise RuntimeError(
            f"[G_SWIGLU_PARITY FAILED] observe_ok={observe_only_ok} (diff={obs_max_abs:.2e}), "
            f"delta_ok={delta_ok} (max={worst_delta:.2e}), rel_l2_ok={layer_rel_ok} ({worst_layer_rel_l2:.2e}), "
            f"raw_ok={raw_end2end_ok} (mean={raw_mean_abs:.2e}, max={raw_max_abs:.2e}, top1={raw_top1_rate:.2f}), "
            f"off_pos_ok={off_pos_ok} (drift={ext_off_drift:.2e}, delta={ext_pos_delta:.2e}), "
            f"write_ok={write_energy_ok} (exp={exp_we_max:.2e}, union={union_we_max:.2e}), "
            f"tel_ok={telescoping_ok} ({diag['telescoping_checks']}), dual_ok={dual_pos_passed}!"
        )
    return diag


def _verify_synthetic_fused3d_swiglu_parity(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    check_dual_pos: bool = False,
) -> dict[str, Any]:
    """Verify `CausalSwiGLUClampHook` & `G_SWIGLU_PARITY` on synthetic transformers-5.x `fused_3d` MoE blocks."""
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
                num_hidden_layers=3,
                num_experts=6,
                num_experts_per_tok=2,
                norm_topk_prob=norm_topk_prob,
            )
            bb = nn.Module()
            bb.embed_tokens = nn.Embedding(256, 32)
            bb.layers = nn.ModuleList(
                [_SynthFusedLayer(32, 6, 2, 16, norm_topk_prob, with_shared) for _ in range(3)]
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
        ("fused_3d_olmoe_style_norm_false", False, False, 107),
        ("fused_3d_qwen3_style_norm_true_shared", True, True, 207),
    ):
        m = _SynthFusedLM(norm_topk_prob=ntp, with_shared=sh, seed=sd).to(device=device, dtype=dtype)
        ad = inspect_model(m, warn_on_post_norm=False)
        assert ad.get_layer(1).experts_format == "fused_3d"
        rep = run_g_swiglu_parity_check(
            ad,
            tok,
            syn_facts,
            post_layers=[1, 2],
            device=device,
            primary_k=4,
            union_k=8,
            n_prompts=3,
            check_dual_pos=check_dual_pos,
        )
        reports[tag] = {
            "passed": rep["passed"],
            "dual_pos_passed": rep["dual_pos_passed"],
            "max_abs_logit_diff": rep["max_abs_logit_diff"],
            "exp_write_max_rel_err": rep["write_energy_parity"]["exp_write_max_rel_err"],
            "union_write_max_rel_err": rep["write_energy_parity"]["union_write_max_rel_err"],
        }
    return reports


# ---------------------------------------------------------------------------
# 6. Optional 1-Backward Lemma 3b J-Lens vs. Forward-Deficit Diagnostic
# ---------------------------------------------------------------------------


def run_jlens_diagnostic(
    adapter: ModelAdapter,
    tokenizer: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    *,
    l_B: int,
    diag_layer: int,
    z_swap_all: torch.Tensor,
    target_refs_by_id: Mapping[str, TargetSwiGLURef],
    k_grid: Sequence[int],
    device: torch.device,
    q2pi_seed: int = 0,
    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] | None = None,
) -> dict[str, Any]:
    """Fast 1-backward Lemma 3b Craig-Bessel diagnostic comparing J-lens vs. forward-deficit at `diag_layer`.

    Uses a lightweight out-of-place residual probe `eps_y` (`[1, d_model]`, `requires_grad=True`)
    with all model parameters frozen (`requires_grad=False`) so peak backward memory stays tiny
    even on 30B MoE models.
    """
    n_diag = len(pairs)
    if n_diag == 0:
        return {"applicable": False, "n_pairs": 0}
    spec = adapter.get_layer(diag_layer)
    is_moe = bool(spec.is_moe)
    d_fiber = int(spec.d_exp if is_moe else spec.d_act)
    ks = sorted({int(k) for k in k_grid if 1 <= int(k) < d_fiber})
    if not ks:
        ks = [max(1, d_fiber // 4)]
    q_cache = q2pi_cache if q2pi_cache is not None else {}

    # Save & freeze all parameter grad flags
    prev_req = [p.requires_grad for p in adapter.model.parameters()]
    for p in adapter.model.parameters():
        p.requires_grad_(False)
    was_training = adapter.model.training
    adapter.model.eval()

    rho_dv_list: list[float] = []
    acc_by_k: dict[int, dict[str, list[float]]] = {
        k: {
            "nat_jlens_pos_share": [],
            "nat_fwd_def_jlens_share": [],
            "rot_jlens_pos_share": [],
            "rot_fwd_def_jlens_share": [],
            "idx_jaccard": [],
        }
        for k in ks
    }

    try:
        for i, (host_f, target_f) in enumerate(pairs):
            prompt, span = host_f.get_prompt_and_span("T0")
            p_subj = locate_subject_last_token(tokenizer, prompt, host_f.subj, char_span=span)
            ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
            gold0 = _resolve_target_gold_ids(tokenizer, prompt, target_f.obj)[0]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            tgt_ref = target_refs_by_id[target_f.fact_id]

            cap: dict[str, Any] = {}
            handles: list[Any] = []
            try:
                def _pre_mlp(mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if args and isinstance(args[0], torch.Tensor):
                        cap["u_in"] = args[0].detach()

                handles.append(spec.mlp_block.register_forward_pre_hook(_pre_mlp))

                if is_moe and spec.experts_format == "fused_3d" and spec.experts is not None:
                    def _pre_exp(mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                            cap["exp"] = (args[1].detach(), args[2].detach())

                    handles.append(spec.experts.register_forward_pre_hook(_pre_exp))

                if is_moe and spec.router is not None:
                    def _post_rtr(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
                        cap["rtr"] = _extract_router_tuple_parts(out_a)

                    handles.append(spec.router.register_forward_hook(_post_rtr))

                def _post_mlp(mod: nn.Module, inp_a: Any, out_a: Any) -> Any:
                    is_tup = isinstance(out_a, tuple)
                    hs = out_a[0] if is_tup else out_a
                    seq_l = int(hs.shape[1])
                    eps_y = torch.zeros(
                        (1, int(hs.shape[-1])), device=hs.device, dtype=hs.dtype, requires_grad=True
                    )
                    cap["eps_y"] = eps_y
                    cap["seq_len"] = seq_l
                    one_hot = torch.zeros((1, seq_l, 1), device=hs.device, dtype=hs.dtype)
                    one_hot[0, p_subj, 0] = 1.0
                    hs_mod = hs + one_hot * eps_y.unsqueeze(1)
                    return (hs_mod, *out_a[1:]) if is_tup else hs_mod

                handles.append(spec.mlp_block.register_forward_hook(_post_mlp))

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
                        eps_y = cap["eps_y"]
                        grad_eps = torch.autograd.grad(logp_g0, eps_y, retain_graph=False, create_graph=False)[0]
                        g_grad = grad_eps.squeeze(0).detach().float()  # [d_model]
            finally:
                for h in reversed(handles):
                    h.remove()

            with torch.no_grad():
                u_3d = _reshape_token_tensor_to_3d(cap["u_in"], 1, int(cap["seq_len"]))
                u_p = u_3d[0, p_subj].unsqueeze(0).float()

                def _eval_dv(d_vec: torch.Tensor, v_vec: torch.Tensor, expert_id: int | None = None) -> None:
                    dn = float(torch.linalg.norm(d_vec).item())
                    vn = float(torch.linalg.norm(v_vec).item())
                    if dn <= 1e-12 or vn <= 1e-12:
                        return
                    rho_dv_list.append(float((d_vec @ v_vec).item() / (dn * vn)))
                    tr = _get_cached_q2pi(
                        q_cache,
                        tag="exp7_q2pi_exp" if is_moe else "exp7_q2pi_dense",
                        layer_idx=diag_layer,
                        d_act=int(d_vec.shape[0]),
                        seed=q2pi_seed,
                        device=d_vec.device,
                        expert_id=expert_id if is_moe else None,
                    )
                    d_rot = tr.forward(d_vec.unsqueeze(0)).squeeze(0)
                    v_rot = tr.forward(v_vec.unsqueeze(0)).squeeze(0)
                    a_nat = d_vec * v_vec
                    a_rot = d_rot * v_rot
                    pos_sum_nat = float(a_nat.clamp_min(0.0).sum().item())
                    pos_sum_rot = float(a_rot.clamp_min(0.0).sum().item())
                    if pos_sum_nat <= 1e-12 or pos_sum_rot <= 1e-12:
                        return

                    for k in ks:
                        j_nat_idx = torch.topk(a_nat, k=k, largest=True, sorted=False).indices
                        f_nat_idx = torch.topk(d_vec.abs(), k=k, largest=True, sorted=False).indices
                        j_rot_idx = torch.topk(a_rot, k=k, largest=True, sorted=False).indices
                        f_rot_idx = torch.topk(d_rot.abs(), k=k, largest=True, sorted=False).indices

                        s_j = set(j_nat_idx.detach().cpu().tolist())
                        s_f = set(f_nat_idx.detach().cpu().tolist())
                        jacc = float(len(s_j & s_f) / max(1, len(s_j | s_f)))

                        acc_by_k[k]["nat_jlens_pos_share"].append(float(a_nat[j_nat_idx].clamp_min(0.0).sum().item() / pos_sum_nat))
                        acc_by_k[k]["nat_fwd_def_jlens_share"].append(float(a_nat[f_nat_idx].sum().item() / pos_sum_nat))
                        acc_by_k[k]["rot_jlens_pos_share"].append(float(a_rot[j_rot_idx].clamp_min(0.0).sum().item() / pos_sum_rot))
                        acc_by_k[k]["rot_fwd_def_jlens_share"].append(float(a_rot[f_rot_idx].sum().item() / pos_sum_rot))
                        acc_by_k[k]["idx_jaccard"].append(jacc)

                if not is_moe:
                    g_l, u_l = _compute_dense_gate_up_batch_fp32(spec, u_p)
                    m_l = (apply_activation_fp32(g_l[0], spec.act_name) * u_l[0])
                    g_s = tgt_ref.dense_gate_by_layer[diag_layer].to(device=device, dtype=torch.float32)
                    u_s = tgt_ref.dense_up_by_layer[diag_layer].to(device=device, dtype=torch.float32)
                    m_s = apply_activation_fp32(g_s, spec.act_name) * u_s
                    dw = spec.dense_mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
                    v_vec = g_grad @ dw  # [d_ff]
                    _eval_dv(m_s - m_l, v_vec)
                else:
                    pos_t = torch.tensor([p_subj], dtype=torch.long, device=device)
                    idx_p, w_p, _ = _resolve_live_routing_at_pos(
                        spec, 1, int(cap["seq_len"]), pos_t, u_p, cap.get("exp"), cap.get("rtr")
                    )
                    ref_g_map = tgt_ref.expert_gate_by_layer[diag_layer]
                    ref_u_map = tgt_ref.expert_up_by_layer[diag_layer]
                    for e_id, w_val in zip(idx_p[0].cpu().tolist(), w_p[0].cpu().tolist()):
                        ei = int(e_id)
                        if ei not in ref_g_map:
                            continue
                        g_l, u_l = _compute_experts_gate_up_batch_fp32(spec, ei, u_p)
                        m_l = apply_activation_fp32(g_l[0], spec.act_name) * u_l[0]
                        g_s = ref_g_map[ei].to(device=device, dtype=torch.float32)
                        u_s = ref_u_map[ei].to(device=device, dtype=torch.float32)
                        m_s = apply_activation_fp32(g_s, spec.act_name) * u_s
                        # Compute v_e = w_e * W_down_e^T @ g_grad in fp32
                        if spec.experts_format == "fused_3d":
                            dn_w = spec.experts.down_proj[ei].detach().to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
                            v_e = (g_grad @ dn_w) if dn_w.shape[0] == spec.d_model else (dn_w @ g_grad)
                        else:
                            dw = spec.experts[ei].down_proj.weight.detach().to(device=device, dtype=torch.float32)  # type: ignore[index]
                            v_e = g_grad @ dw
                        _eval_dv(m_s - m_l, float(w_val) * v_e, expert_id=ei)
    finally:
        for p, req in zip(adapter.model.parameters(), prev_req):
            p.requires_grad_(req)
        if was_training:
            adapter.model.train()

    mean_rho = float(np.mean(rho_dv_list)) if rho_dv_list else 0.0
    by_k_out: dict[str, Any] = {}
    for k in ks:
        d_k = acc_by_k[k]
        by_k_out[str(k)] = {
            "k": int(k),
            "n_instances": len(d_k["nat_jlens_pos_share"]),
            "nat_jlens_pos_share_mean": float(np.mean(d_k["nat_jlens_pos_share"])) if d_k["nat_jlens_pos_share"] else None,
            "nat_fwd_def_jlens_share_mean": float(np.mean(d_k["nat_fwd_def_jlens_share"])) if d_k["nat_fwd_def_jlens_share"] else None,
            "rot_jlens_pos_share_mean": float(np.mean(d_k["rot_jlens_pos_share"])) if d_k["rot_jlens_pos_share"] else None,
            "rot_fwd_def_jlens_share_mean": float(np.mean(d_k["rot_fwd_def_jlens_share"])) if d_k["rot_fwd_def_jlens_share"] else None,
            "idx_jaccard_jlens_vs_fwd_def_mean": float(np.mean(d_k["idx_jaccard"])) if d_k["idx_jaccard"] else None,
            "lemma3a_chi_tail_f_E": lemma3a_chi_tail_energy(k, d_fiber),
        }

    return {
        "applicable": True,
        "layer_idx": int(diag_layer),
        "n_pairs": int(n_diag),
        "n_fiber_instances": len(rho_dv_list),
        "is_moe": is_moe,
        "d_fiber": d_fiber,
        "k_eval": ks,
        "mean_rho_dv": mean_rho,
        "craig_bessel_E_pos_theory": lemma3b_craig_bessel_expected_pos(mean_rho),
        "by_k": by_k_out,
    }


# ---------------------------------------------------------------------------
# 7. Causal Arm Evaluation (Greedy Decode + Step-0 & Full-Object Gold LogP)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_exp7_arm(
    adapter: ModelAdapter,
    tokenizer: Any,
    pairs: Sequence[tuple[FactRecord, FactRecord]],
    pair_indices_global: Sequence[int],
    *,
    arm_name: str,
    l_B: int,
    post_layers: Sequence[int],
    z_swap_all: torch.Tensor | None,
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
    offline_auditor: OfflineSwiGLUAuditor | None = None,
) -> dict[str, Any]:
    """Evaluate one EXP-7 arm across `pairs` with 4-level clean grading + exact step-0 & full-obj logp."""
    n = len(pairs)
    is_moe = bool(adapter.get_layer(int(post_layers[0])).is_moe)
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

    n_pl = len(post_layers)
    shared_frac = np.full((n, n_pl), np.nan, dtype=np.float32)
    jaccard = np.full((n, n_pl), np.nan, dtype=np.float32)
    top1_match = np.full((n, n_pl), np.nan, dtype=np.float32)
    ans_shared_frac = np.full((n, n_pl), np.nan, dtype=np.float32)
    ans_jaccard = np.full((n, n_pl), np.nan, dtype=np.float32)
    ans_top1_match = np.full((n, n_pl), np.nan, dtype=np.float32)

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

                swap_hook = (
                    ResidualKeySwapHook(
                        adapter,
                        layer_idx=l_B,
                        z_hat_B=z_swap_all[chunk].to(device=device, dtype=torch.float32),
                        positions=pos_t,
                        site="layer_output",
                        kv_cache_safe=use_kv_cache,
                    )
                    if z_swap_all is not None
                    else None
                )
                need_refs_for_hook = (clamp_mode != "observe_only") or (offline_auditor is not None)
                clamp_hook = (
                    CausalSwiGLUClampHook(
                        adapter,
                        post_layers,
                        mode=clamp_mode,
                        positions=pos_t,
                        ans_positions=ans_pos_t,
                        clamp_positions=clamp_positions,
                        target_refs=chunk_refs if need_refs_for_hook else None,
                        k=k,
                        q2pi_seed=q2pi_seed,
                        q2pi_cache=q2pi_cache,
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
                            for li_pos, li in enumerate(post_layers):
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

                # Exact multi-token teacher-forced gold `obj` logp (clamping prompt `t_ans = p_len - 1`, NOT `seq_len - 1`!)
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

                    sw_tf = (
                        ResidualKeySwapHook(
                            adapter,
                            layer_idx=l_B,
                            z_hat_B=z_swap_all[m_idxs].to(device=device, dtype=torch.float32),
                            positions=pos_tf,
                            site="layer_output",
                            kv_cache_safe=False,
                        )
                        if z_swap_all is not None
                        else None
                    )
                    cl_tf = (
                        CausalSwiGLUClampHook(
                            adapter,
                            post_layers,
                            mode=clamp_mode,
                            positions=pos_tf,
                            ans_positions=ans_pos_tf,
                            clamp_positions=clamp_positions,
                            target_refs=refs_tf,
                            k=k,
                            q2pi_seed=q2pi_seed,
                            q2pi_cache=q2pi_cache,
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
                        f"  [EXP-7 {arm_name}] {done}/{n} | raw={100.0 * acc_raw[:done].mean():.1f}% "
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
                "clamp_positions": clamp_positions if clamp_mode is not None else "none",
                "host_fact_id": host_f.fact_id,
                "target_fact_id": target_f.fact_id,
                "relation": target_f.relation,
                "relation_type": target_f.relation_type,
                "host_subj": host_f.subj,
                "target_subj": target_f.subj,
                "target_obj": target_f.obj,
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
        "clamp_positions": clamp_positions,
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
# 8. Statistical Aggregation: Simplex, 4-Step Telescoping, Holm-Bonferroni
# ---------------------------------------------------------------------------


def _classify_swiglu_regime(
    gap_g11: float,
    s_gate: float | None,
    s_up: float | None,
    s_syn: float | None,
    ratio: float | None,
    is_binary: bool,
) -> str:
    min_gap = 0.03 if is_binary else 0.15
    if gap_g11 < min_gap or s_gate is None or s_up is None or s_syn is None:
        return "Indeterminate (small gap)"
    if s_syn >= 0.40 and s_gate <= 0.35 and s_up <= 0.35:
        return "Regime C: Bilinear Double-Key"
    if ratio is not None and ratio >= 1.50 and s_gate > s_up:
        return "Regime B: Gate Micro-Router"
    if ratio is not None and ratio <= 0.67 and s_up > s_gate:
        return "Regime D: Up-Dominant Linear Payload"
    if ratio is not None and 0.80 <= ratio <= 1.25:
        return "Regime A: Gaussian Bulk"
    return "Intermediate / Mixed"


def _compute_exp7_stats_block(
    vals_by_arm: Mapping[str, np.ndarray],
    arm_order: Sequence[str],
    clusters: Sequence[str],
    strata: Sequence[str],
    *,
    is_binary: bool,
    is_moe: bool,
    sparsity_grid: Sequence[int],
    primary_k: int,
    union_k: int | None,
    n_boot: int,
    seed_prefix: str,
) -> dict[str, Any]:
    """Compute exact EXP-7 per-arm CIs, 2x2 simplex, 4-step telescoping, paired contrasts & Holm-Bonferroni."""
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
            "diff": float(ci["point"]),
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
            "se": float(ci["se"]),
            "cluster_boot_p": float(ci["p_value"]),
        }
        if is_binary:
            mc = mcnemar_exact(xa.astype(np.int64), xb.astype(np.int64))
            res["mcnemar"] = mc
            res["mcnemar_p"] = float(mc["p_value"])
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
    ceil_closure = (gap_g11 / gap_self) if abs(gap_self) > 1e-12 else None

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
        "G11_ceiling_closure": ceil_closure,
        "regime_classification": _classify_swiglu_regime(gap_g11, s_gate, s_up, s_syn, ratio_gu, is_binary),
    }

    # 4-Step Gate Telescoping: G00 -> G10_sign_only -> G10_topk_bin -> G10_topk_amp -> G10
    g_sign = np.asarray(vals_by_arm["G10_sign_only"], dtype=np.float64)
    g_bin = np.asarray(vals_by_arm["G10_topk_bin"], dtype=np.float64)
    g_amp = np.asarray(vals_by_arm["G10_topk_amp"], dtype=np.float64)
    g10_ok = abs(lift_g10) > 1e-12
    telescoping = {
        "lift_G10_minus_G00": lift_g10,
        "lift_sign_only_minus_G00": float((g_sign - g00).mean()),
        "lift_topk_bin_minus_G00": float((g_bin - g00).mean()),
        "lift_topk_amp_minus_G00": float((g_amp - g00).mean()),
        "step_pure_amp_topk_amp_minus_topk_bin": float((g_amp - g_bin).mean()),
        "step_bulk_tail_G10_minus_topk_amp": float((g10 - g_amp).mean()),
        "sign_only_share_of_G10": (float((g_sign - g00).mean()) / lift_g10) if g10_ok else None,
        "topk_bin_share_of_G10": (float((g_bin - g00).mean()) / lift_g10) if g10_ok else None,
        "topk_amp_share_of_G10": (float((g_amp - g00).mean()) / lift_g10) if g10_ok else None,
        "pure_amp_within_topk_share": (float((g_amp - g_bin).mean()) / lift_g10) if g10_ok else None,
        "bulk_tail_share": (float((g10 - g_amp).mean()) / lift_g10) if g10_ok else None,
    }

    # Paired contrasts
    contrasts: dict[str, Any] = {
        "G00_minus_C_shuf": _contrast("G00", "C_shuf", "g00_shuf"),
        "G10_minus_G00": _contrast("G10", "G00", "g10_g00"),
        "G01_minus_G00": _contrast("G01", "G00", "g01_g00"),
        "G10_minus_G01": _contrast("G10", "G01", "g10_g01"),
        "G11_minus_G00": _contrast("G11", "G00", "g11_g00"),
        "C11_self_swap_minus_G00": _contrast("C11_self_swap", "G00", "self_g00"),
        "C11_self_swap_minus_G11": _contrast("C11_self_swap", "G11", "self_g11"),
        "G10_sign_only_minus_G00": _contrast("G10_sign_only", "G00", "sign_g00"),
        "G10_topk_bin_minus_G00": _contrast("G10_topk_bin", "G00", "bin_g00"),
        "G10_topk_bin_minus_G10_sign_only": _contrast("G10_topk_bin", "G10_sign_only", "bin_sign"),
        "G10_topk_amp_minus_G10_topk_bin": _contrast("G10_topk_amp", "G10_topk_bin", "amp_bin"),
        "G10_minus_G10_topk_amp": _contrast("G10", "G10_topk_amp", "g10_amp"),
    }
    if is_moe and "C10_router" in vals_by_arm:
        contrasts["C10_router_minus_G00"] = _contrast("C10_router", "G00", "c10_g00")
        contrasts["G11_minus_C10_router"] = _contrast("G11", "C10_router", "g11_c10")

    primary_family_keys = ["G10_minus_G01", "G10_topk_bin_minus_G00", "G11_minus_G00"]

    sparse_summary: dict[str, Any] = {}
    for kv in sparsity_grid:
        nat_a = f"S_nat_k{kv}"
        rot_w = f"S_q2pi_exp_write_k{kv}"
        if nat_a in vals_by_arm and rot_w in vals_by_arm:
            c_nat_g00 = f"{nat_a}_minus_G00"
            c_nat_rot = f"{nat_a}_minus_{rot_w}"
            contrasts[c_nat_g00] = _contrast(nat_a, "G00", f"nat{kv}_g00")
            contrasts[c_nat_rot] = _contrast(nat_a, rot_w, f"nat{kv}_rotw{kv}")
            primary_family_keys.append(c_nat_rot)
            sparse_summary[str(kv)] = {
                "k": int(kv),
                "nat_mean": arms_out[nat_a]["mean"],
                "q2pi_write_mean": arms_out[rot_w]["mean"],
                "nat_minus_q2pi_write": contrasts[c_nat_rot]["diff"],
                "p_value": contrasts[c_nat_rot]["mcnemar_p"] if is_binary else contrasts[c_nat_rot]["cluster_boot_p"],
            }

    raw_kp = f"S_q2pi_exp_raw_k{primary_k}"
    nat_kp = f"S_nat_k{primary_k}"
    rotw_kp = f"S_q2pi_exp_write_k{primary_k}"
    if raw_kp in vals_by_arm and nat_kp in vals_by_arm and rotw_kp in vals_by_arm:
        contrasts[f"{nat_kp}_minus_{raw_kp}"] = _contrast(nat_kp, raw_kp, f"nat{primary_k}_raw{primary_k}")
        contrasts[f"{rotw_kp}_minus_{raw_kp}"] = _contrast(rotw_kp, raw_kp, f"rotw{primary_k}_raw{primary_k}")
        if str(primary_k) in sparse_summary:
            sparse_summary[str(primary_k)]["q2pi_raw_mean"] = arms_out[raw_kp]["mean"]

    if is_moe and union_k is not None:
        u_arm = f"S_q2pi_union_write_k{union_k}"
        if u_arm in vals_by_arm and nat_kp in vals_by_arm and rotw_kp in vals_by_arm:
            contrasts[f"{nat_kp}_minus_{u_arm}"] = _contrast(nat_kp, u_arm, f"nat{primary_k}_union{union_k}")
            contrasts[f"{rotw_kp}_minus_{u_arm}"] = _contrast(rotw_kp, u_arm, f"rotw{primary_k}_union{union_k}")

    # Exact Holm-Bonferroni step-down correction across primary hypothesis family
    fam_keys = [k for k in primary_family_keys if k in contrasts]
    p_list = [
        float(contrasts[k]["mcnemar_p"] if is_binary else contrasts[k]["cluster_boot_p"])
        for k in fam_keys
    ]
    hb = holm_bonferroni(p_list, alpha=0.05) if p_list else {"adj_pvals": [], "rejected": [], "n_rejected": 0, "alpha": 0.05}
    holm_out = {
        "alpha": 0.05,
        "p_source": "mcnemar_exact" if is_binary else "cluster_bootstrap",
        "n_tests": len(fam_keys),
        "n_rejected": int(hb["n_rejected"]),
        "by_contrast": {
            k: {
                "raw_p": float(p_raw),
                "holm_adj_p": float(p_adj),
                "rejected_0p05": bool(rej),
            }
            for k, p_raw, p_adj, rej in zip(fam_keys, p_list, hb["adj_pvals"], hb["rejected"])
        },
    }

    return {
        "status": "ok",
        "n": n,
        "is_binary": is_binary,
        "arms": arms_out,
        "swiglu_2x2_simplex": simplex,
        "gate_telescoping": telescoping,
        "sparse_q2pi_summary": sparse_summary,
        "contrasts": contrasts,
        "holm_bonferroni_primary_family": holm_out,
    }


def _compute_exp7_dual_pos_stats_block(
    vals_by_arm: Mapping[str, np.ndarray],
    clusters: Sequence[str],
    strata: Sequence[str],
    *,
    is_binary: bool,
    n_boot: int,
    seed_prefix: str,
) -> dict[str, Any]:
    """Compute exact 4-arm `[p_subj, t_ans]` dual-pos SwiGLU 2x2 simplex & paired dual-vs-subj contrasts."""
    n = int(vals_by_arm["G00_dual"].size)
    if n < 2:
        return {"status": "too_few_samples", "n": n}

    arms_out: dict[str, Any] = {}
    for a in ("G00_dual", "G10_dual", "G01_dual", "G11_dual"):
        arr = np.asarray(vals_by_arm[a], dtype=np.float64)
        ci_a = paired_bootstrap_ci(arr, n_boot=n_boot, seed=(seed_prefix, "darm", a), clusters=clusters, strata=strata)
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
        ci = paired_bootstrap_ci(xa, xb, n_boot=n_boot, seed=(seed_prefix, "dc", tag), clusters=clusters, strata=strata)
        res: dict[str, Any] = {
            "arm_a": a_name,
            "arm_b": b_name,
            "diff": float(ci["point"]),
            "ci_low": float(ci["ci_low"]),
            "ci_high": float(ci["ci_high"]),
            "se": float(ci["se"]),
            "cluster_boot_p": float(ci["p_value"]),
        }
        if is_binary:
            mc = mcnemar_exact(xa.astype(np.int64), xb.astype(np.int64))
            res["mcnemar"] = mc
            res["mcnemar_p"] = float(mc["p_value"])
        return res

    g00 = np.asarray(vals_by_arm["G00_dual"], dtype=np.float64)
    g10 = np.asarray(vals_by_arm["G10_dual"], dtype=np.float64)
    g01 = np.asarray(vals_by_arm["G01_dual"], dtype=np.float64)
    g11 = np.asarray(vals_by_arm["G11_dual"], dtype=np.float64)
    c_self = np.asarray(vals_by_arm["C11_self_swap"], dtype=np.float64)

    gap_g11 = float((g11 - g00).mean())
    lift_g10 = float((g10 - g00).mean())
    lift_g01 = float((g01 - g00).mean())
    syn_vec = (g11 - g00) - (g10 - g00) - (g01 - g00)
    syn_ci = paired_bootstrap_ci(syn_vec, n_boot=n_boot, seed=(seed_prefix, "dsyn"), clusters=clusters, strata=strata)
    syn_pt = float(syn_ci["point"])
    gap_self = float((c_self - g00).mean())

    g11_ok = abs(gap_g11) > 1e-12
    s_gate = (lift_g10 / gap_g11) if g11_ok else None
    s_up = (lift_g01 / gap_g11) if g11_ok else None
    s_syn = (syn_pt / gap_g11) if g11_ok else None
    ratio_gu = (lift_g10 / lift_g01) if abs(lift_g01) > 1e-12 else None

    return {
        "status": "ok",
        "n": n,
        "is_binary": is_binary,
        "arms": arms_out,
        "swiglu_2x2_simplex": {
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
        },
        "contrasts": {
            "G10_dual_minus_G00_dual": _contrast("G10_dual", "G00_dual", "g10d_g00d"),
            "G01_dual_minus_G00_dual": _contrast("G01_dual", "G00_dual", "g01d_g00d"),
            "G10_dual_minus_G01_dual": _contrast("G10_dual", "G01_dual", "g10d_g01d"),
            "G11_dual_minus_G00_dual": _contrast("G11_dual", "G00_dual", "g11d_g00d"),
            "G10_dual_minus_G10": _contrast("G10_dual", "G10", "g10d_g10"),
            "G01_dual_minus_G01": _contrast("G01_dual", "G01", "g01d_g01"),
            "G11_dual_minus_G11": _contrast("G11_dual", "G11", "g11d_g11"),
            "C11_self_swap_minus_G11_dual": _contrast("C11_self_swap", "G11_dual", "self_g11d"),
        },
    }


# ---------------------------------------------------------------------------
# 9. Donor Stage Cache Loader (Compatible with `run_v4_exp5_moe.py` Caches!)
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
    """Validate & load `stage_donor.pt` (accepts BOTH `exp7` and `exp5_moe` donor caches!)."""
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
# 10. CLI & Main EXP-7 Runner
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Empty integer list: {raw!r}")
    return vals


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KEYGRAFT v4 EXP-7: SwiGLU Gate vs. Up Micro-Router 2x2, 4-Step Gate Telescoping & Sparse Q_{2Pi}"
    )
    parser.add_argument("--donor", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    parser.add_argument("--recipient", type=str, default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--l-a", type=int, default=None, help="Donor layer index (default: 8 real, 1 synthetic)")
    parser.add_argument("--l-b", type=int, default=None, help="Recipient layer index (default: 5 real, 1 synthetic)")
    parser.add_argument("--out-dir", type=str, default="results/keygraft/v4_exp7_swiglu")
    parser.add_argument("--n-fit", type=int, default=5000, help="Stratified POOL_FIT count for Procrustes")
    parser.add_argument("--max-pairs", type=int, default=350, help="Max TEST_BOTH_KNOWN swap pairs")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=2000, help="Cluster bootstrap draws (50 in synthetic dryrun)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--linalg-device", type=str, default="auto", help="Procrustes fp64 SVD device ('auto'|'cpu'|'cuda')")
    parser.add_argument("--device-map", type=str, choices=("single", "auto"), default="single")
    parser.add_argument("--clamp-positions", type=str, choices=("subj", "ans", "subj_and_ans"), default="subj")
    parser.add_argument(
        "--also-eval-dual-pos",
        action="store_true",
        help="Add fast 4-arm [p_subj, t_ans] dual-position G00_dual/G10_dual/G01_dual/G11_dual block",
    )
    parser.add_argument(
        "--eval-jlens-diag",
        type=int,
        default=0,
        help="Optional 1-backward Lemma 3b Craig-Bessel diagnostic on first N pairs at primary post-layer (default 0)",
    )
    parser.add_argument("--moe-k-grid", type=str, default=None, help="Comma-separated MoE per-expert k grid (default: 2,8,32 real)")
    parser.add_argument("--moe-primary-k", type=int, default=None, help="Primary MoE per-expert k for telescoping/raw Q2Pi (default: 8 real)")
    parser.add_argument("--moe-union-k", type=int, default=None, help="MoE shared-expert union k_tot (default: 52 real)")
    parser.add_argument("--dense-k-grid", type=str, default=None, help="Comma-separated Dense MLP k grid (default: 16,64 real)")
    parser.add_argument("--dense-primary-k", type=int, default=None, help="Primary Dense MLP k for telescoping/raw Q2Pi (default: 64 real)")
    parser.add_argument("--q2pi-seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume Donor Pass 1 from stage_donor.pt if compatible")
    parser.add_argument("--donor-cache", type=str, default=None, help="Optional explicit path to stage_donor.pt (supports exp5_moe caches)")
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


def run_exp7_swiglu(args: argparse.Namespace) -> dict[str, Any]:
    configure_blas_threads(8)
    t_start = time.perf_counter()
    elapsed_by_stage: dict[str, float] = {}

    device = resolve_device(args.device)
    if args.dryrun_synthetic and args.device == "auto":
        device = torch.device("cpu")
    linalg_dev = resolve_linalg_device(args.linalg_device)
    dryrun_dtype_str = str(getattr(args, "dryrun_dtype", "float32"))
    syn_dtype = torch.bfloat16 if dryrun_dtype_str == "bfloat16" else torch.float32
    clamp_positions = str(getattr(args, "clamp_positions", "subj"))
    also_eval_dual_pos = bool(getattr(args, "also_eval_dual_pos", False))
    eval_jlens_n = max(0, int(getattr(args, "eval_jlens_diag", 0)))
    resume_flag = bool(getattr(args, "resume", False))
    donor_cache_arg = getattr(args, "donor_cache", None)
    is_syn = bool(args.dryrun_synthetic)
    syn_moe = bool(getattr(args, "synthetic_moe", False))

    if also_eval_dual_pos and clamp_positions != "subj":
        raise ValueError(f"--also-eval-dual-pos requires --clamp-positions subj (got {clamp_positions!r})")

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
        f"[v4 EXP-7 SwiGLU] donor={donor_name} (L{l_A}) -> recipient={recip_name} (L{l_B}) | "
        f"n_fit={args.n_fit} | max_pairs={args.max_pairs} | dual_pos={also_eval_dual_pos} | "
        f"jlens_diag={eval_jlens_n} | device={device} | linalg_dev={linalg_dev} | "
        f"dryrun_dtype={dryrun_dtype_str} | out_dir={out_dir}"
    )

    # ------------------------------------------------------------------
    # Step 0: Tokenizers & Filtered PopQA Dataset (exact exp5_moe split parity!)
    # ------------------------------------------------------------------
    if is_syn:
        tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=1024)
        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=1024)
    else:
        print("[v4 EXP-7] Loading donor & recipient tokenizers...")
        tok_A = load_hf_tokenizer_v4(donor_name)
        tok_B = load_hf_tokenizer_v4(recip_name)

    facts, drop_report = load_popqa_filtered(tok_A, tok_B, dryrun_synthetic=is_syn)
    dataset_summary = summarize_dataset(facts)
    dataset_manifest_sha256 = str(
        dataset_summary.get("manifest_sha256") or compute_dataset_manifest_sha256(facts)
    )
    pool_fit_all = [f for f in facts if f.split == "POOL_FIT"]
    pool_test_all = [f for f in facts if f.split == "POOL_TEST"]
    # Uses identical seed ("keygraft_v4_exp5_fit") so exp5_moe donor caches match 100%!
    fit_facts = select_stratified_fit_facts(pool_fit_all, n_fit=int(args.n_fit))
    test_facts = list(pool_test_all)
    if is_syn:
        test_facts = test_facts[:48]
    test_idx_map = {f.fact_id: i for i, f in enumerate(test_facts)}
    fit_fact_ids = [f.fact_id for f in fit_facts]
    test_fact_ids = [f.fact_id for f in test_facts]

    print(
        f"[v4 EXP-7] PopQA filtered: total={len(facts)} | POOL_FIT_sel={len(fit_facts)}/{len(pool_fit_all)} "
        f"| POOL_TEST={len(test_facts)} | manifest={dataset_manifest_sha256[:12]}..."
    )

    # ------------------------------------------------------------------
    # Step 1: Donor Pass 1 (with atomic `stage_donor.pt` resume / exp5 cache reuse) -> FREE DONOR A!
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
            print(f"[v4 EXP-7][Pass 1] DONOR CACHE HIT ({donor_cache_read_path}, {cache_reason}) — skipping Donor A!")
        else:
            print(f"[v4 EXP-7][Pass 1] Donor cache miss ({cache_reason}); running fresh Donor A Pass 1...")

    if not donor_cache_hit:
        print(f"[v4 EXP-7][Pass 1] Loading Donor A: {donor_name}...")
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

        # CRITICAL: Free Donor A completely in caller scope BEFORE loading Recipient B!
        print("[v4 EXP-7][Pass 1] Freeing Donor A completely from VRAM & RAM...")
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
    # Step 2: Load Recipient B (MoE OR Dense) -> Mandatory Fail-Fast `G_SWIGLU_PARITY`!
    # ------------------------------------------------------------------
    t_s2 = time.perf_counter()
    print(f"[v4 EXP-7][Pass 2] Loading Recipient B: {recip_name}...")
    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        recipient: nn.Module = SyntheticCausalLM(
            vocab_size=1024,
            hidden_size=40,
            intermediate_size=96,
            num_layers=4,
            is_moe=syn_moe,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=32,
            seed_tag="v4_exp7_recip_moe" if syn_moe else "v4_exp7_recip_dense",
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

    d_fiber = int(first_post_spec.d_exp if recip_is_moe else first_post_spec.d_act)
    # Resolve sparsity grids & primary k cleanly for real vs synthetic dimensions
    if recip_is_moe:
        raw_grid = _parse_int_csv(args.moe_k_grid) if args.moe_k_grid else ([2, 6, 12] if is_syn else [2, 8, 32])
        sparsity_grid = sorted({max(1, min(k, d_fiber - 1)) for k in raw_grid})
        primary_k = int(args.moe_primary_k) if args.moe_primary_k is not None else (6 if is_syn else 8)
        primary_k = max(1, min(primary_k, d_fiber - 1))
        if primary_k not in sparsity_grid:
            sparsity_grid = sorted(set(sparsity_grid) | {primary_k})
        union_k: int | None = int(args.moe_union_k) if args.moe_union_k is not None else (12 if is_syn else 52)
        audit_k_grid = sorted(set(sparsity_grid))
    else:
        raw_grid = _parse_int_csv(args.dense_k_grid) if args.dense_k_grid else ([8, 24] if is_syn else [16, 64])
        sparsity_grid = sorted({max(1, min(k, d_fiber - 1)) for k in raw_grid})
        primary_k = int(args.dense_primary_k) if args.dense_primary_k is not None else (24 if is_syn else 64)
        primary_k = max(1, min(primary_k, d_fiber - 1))
        if primary_k not in sparsity_grid:
            sparsity_grid = sorted(set(sparsity_grid) | {primary_k})
        union_k = None
        audit_k_grid = sorted({k for k in (set(sparsity_grid) | ({256} if not is_syn else set())) if k < d_fiber})

    recip_sanity = run_startup_sanity(recipient, tok_B, device=device)
    need_dual_pos_parity = (clamp_positions != "subj") or also_eval_dual_pos

    print(
        f"[v4 EXP-7][G_SWIGLU_PARITY] Verifying bit-exact SwiGLU parity across {len(post_layers)} post_layers "
        f"(is_moe={recip_is_moe}, D={d_fiber}, check_dual_pos={need_dual_pos_parity})..."
    )
    g_swiglu_parity = run_g_swiglu_parity_check(
        adapter_B,
        tok_B,
        test_facts[:3],
        post_layers,
        device=device,
        primary_k=primary_k,
        union_k=union_k if union_k is not None else 16,
        n_prompts=3,
        check_dual_pos=need_dual_pos_parity,
    )
    print(
        f"[v4 EXP-7][G_SWIGLU_PARITY] PASSED! observe={g_swiglu_parity['observe_only_max_abs_logit_diff']:.1e} | "
        f"delta_max={g_swiglu_parity['max_abs_logit_diff']:.3e} | "
        f"off_pos={g_swiglu_parity['external_off_pos_max_drift']:.1e} | "
        f"write_err={g_swiglu_parity['write_energy_parity']['exp_write_max_rel_err']:.2e} | "
        f"bin_mono={g_swiglu_parity['telescoping_checks']['topk_bin_monotone_invariance_max_diff']:.1e} | "
        f"dual_pos={g_swiglu_parity['dual_pos_passed']}"
    )

    fused3d_syn_parity: dict[str, Any] | None = None
    if is_syn and recip_is_moe:
        fused3d_syn_parity = _verify_synthetic_fused3d_swiglu_parity(
            device, dtype=syn_dtype, check_dual_pos=need_dual_pos_parity
        )
    use_kv_cache = bool(g_swiglu_parity["supports_kv_cache"])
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

    print(f"[v4 EXP-7] Fitting fp64 Procrustes R_out & R_shuffled on {linalg_dev}...")
    map_out = fit_procrustes(donor_fit_ext["h_out"], recip_fit_ext["h_out"], device=linalg_dev).to("cpu")
    map_shuf = fit_shuffled_procrustes(
        donor_fit_ext["h_out"], recip_fit_ext["h_out"], seed="keygraft_v4_exp5_moe_shuf", device=linalg_dev
    ).to("cpu")
    elapsed_by_stage["recipient_screen_fit"] = round(time.perf_counter() - t_s3, 2)

    # ------------------------------------------------------------------
    # Step 4: Single-Pass Clean Target SwiGLU Reference Capture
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

    need_capture_ans = also_eval_dual_pos or (clamp_positions != "subj") or recip_is_moe
    print(
        f"[v4 EXP-7] Capturing clean target SwiGLU (g_self, u_self) for {len(uniq_target_ids)} unique targets "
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
    # Step 5: Causal Forward Arms + Zero-Extra-Pass Offline Gaussian-Null Audit (in G00)
    # ------------------------------------------------------------------
    t_s5 = time.perf_counter()
    target_indices_p = [test_idx_map[t.fact_id] for _, t in test_pairs]
    z_A_targets = torch.from_numpy(donor_test_ext["h_out"][target_indices_p])
    z_B_targets = torch.from_numpy(recip_test_ext["h_out"][target_indices_p])
    z_hat_out = map_key(z_A_targets, map_out, mode="push")
    z_hat_shuf = map_key(z_A_targets, map_shuf, mode="push")

    q2pi_cache: dict[tuple[Any, ...], FastOrthogonalTransform] = {}
    offline_auditor = OfflineSwiGLUAuditor(
        adapter_B,
        post_layers,
        audit_k_grid=audit_k_grid,
        q2pi_seed=int(args.q2pi_seed),
        q2pi_cache=q2pi_cache,
    )

    # Arm specs: (arm_name, z_swap_mat, clamp_mode, clamp_pos, k_arg)
    arm_specs: list[tuple[str, torch.Tensor | None, str | None, str, int]] = [
        ("base", None, None, clamp_positions, primary_k),
        ("C_shuf", z_hat_shuf, None, clamp_positions, primary_k),
        ("G00", z_hat_out, "observe_only", clamp_positions, primary_k),
    ]
    if recip_is_moe:
        arm_specs.append(("C10_router", z_hat_out, "oracle_router_only", clamp_positions, primary_k))
    arm_specs.extend(
        [
            ("G10", z_hat_out, "swiglu_gate_only", clamp_positions, primary_k),
            ("G01", z_hat_out, "swiglu_up_only", clamp_positions, primary_k),
            ("G10_sign_only", z_hat_out, "gate_sign_only", clamp_positions, primary_k),
            ("G10_topk_bin", z_hat_out, "gate_topk_bin", clamp_positions, primary_k),
            ("G10_topk_amp", z_hat_out, "gate_topk_amp", clamp_positions, primary_k),
            ("G11", z_hat_out, "swiglu_both", clamp_positions, primary_k),
            ("C11_self_swap", z_B_targets, None, clamp_positions, primary_k),
        ]
    )

    for kv in sparsity_grid:
        arm_specs.append((f"S_nat_k{kv}", z_hat_out, "sparse_nat_def", clamp_positions, kv))
        arm_specs.append((f"S_q2pi_exp_write_k{kv}", z_hat_out, "sparse_q2pi_exp_write", clamp_positions, kv))
    arm_specs.append((f"S_q2pi_exp_raw_k{primary_k}", z_hat_out, "sparse_q2pi_exp_raw", clamp_positions, primary_k))
    if recip_is_moe and union_k is not None:
        arm_specs.append((f"S_q2pi_union_write_k{union_k}", z_hat_out, "sparse_q2pi_union_write", clamp_positions, union_k))

    primary_arm_names = [a[0] for a in arm_specs]
    arm_results: dict[str, dict[str, Any]] = {}
    all_pair_indices = list(range(n_pairs))

    arms_progress_path = out_dir / "arms_progress.json"
    arms_progress: dict[str, Any] = {}
    for arm_name, z_swap_mat, clamp_mode, arm_clamp_pos, arm_k in arm_specs:
        print(f"[v4 EXP-7] Running arm `{arm_name}` (n={n_pairs}, mode={clamp_mode}, k={arm_k}, pos={arm_clamp_pos})...")
        arm_res = evaluate_exp7_arm(
            adapter_B,
            tok_B,
            test_pairs,
            all_pair_indices,
            arm_name=arm_name,
            l_B=l_B,
            post_layers=post_layers,
            z_swap_all=z_swap_mat,
            clamp_mode=clamp_mode,
            target_refs_by_id=target_refs_by_id,
            max_new_tokens=int(args.max_new_tokens),
            batch_size=int(args.batch_size),
            device=device,
            use_kv_cache=use_kv_cache,
            clamp_positions=arm_clamp_pos,
            k=arm_k,
            q2pi_seed=int(args.q2pi_seed),
            q2pi_cache=q2pi_cache,
            offline_auditor=offline_auditor if arm_name == "G00" else None,
        )
        arm_results[arm_name] = arm_res
        arms_progress[arm_name] = {
            "clean_no_bcd": float(np.mean(arm_res["acc_clean_no_bcd"])),
            "raw": float(np.mean(arm_res["acc_raw"])),
            "obj_only": float(np.mean(arm_res["acc_obj_only"])),
            "mean_logp_step0": float(np.mean(arm_res["logp_step0"])),
            "mean_logp_obj_mean": float(np.mean(arm_res["logp_obj_mean"])),
        }
        atomic_write_json(arms_progress_path, arms_progress)
    elapsed_by_stage["causal_arms"] = round(time.perf_counter() - t_s5, 2)

    offline_audit_summary = offline_auditor.finalize(n_pairs=n_pairs)

    # Optional Dual-Position `[p_subj, t_ans]` 4-Arm Block (`G00_dual` [= G00], `G10_dual`, `G01_dual`, `G11_dual`)
    t_s5b = time.perf_counter()
    dual_arm_names_run: list[str] = []
    if also_eval_dual_pos:
        dual_specs = [
            ("G10_dual", z_hat_out, "swiglu_gate_only", "subj_and_ans", primary_k),
            ("G01_dual", z_hat_out, "swiglu_up_only", "subj_and_ans", primary_k),
            ("G11_dual", z_hat_out, "swiglu_both", "subj_and_ans", primary_k),
        ]
        # G00_dual has zero post-layer clamping, so it is bit-identical to G00!
        g00_copy = dict(arm_results["G00"])
        g00_copy["arm"] = "G00_dual"
        g00_copy["clamp_positions"] = "subj_and_ans"
        g00_copy["samples"] = [dict(s, arm="G00_dual", clamp_positions="subj_and_ans") for s in arm_results["G00"]["samples"]]
        arm_results["G00_dual"] = g00_copy
        dual_arm_names_run.append("G00_dual")

        for arm_name, z_swap_mat, clamp_mode, arm_clamp_pos, arm_k in dual_specs:
            print(f"[v4 EXP-7] Running dual-pos arm `{arm_name}` (n={n_pairs}, mode={clamp_mode}, pos={arm_clamp_pos})...")
            arm_results[arm_name] = evaluate_exp7_arm(
                adapter_B,
                tok_B,
                test_pairs,
                all_pair_indices,
                arm_name=arm_name,
                l_B=l_B,
                post_layers=post_layers,
                z_swap_all=z_swap_mat,
                clamp_mode=clamp_mode,
                target_refs_by_id=target_refs_by_id,
                max_new_tokens=int(args.max_new_tokens),
                batch_size=int(args.batch_size),
                device=device,
                use_kv_cache=use_kv_cache,
                clamp_positions=arm_clamp_pos,
                k=arm_k,
                q2pi_seed=int(args.q2pi_seed),
                q2pi_cache=q2pi_cache,
            )
            dual_arm_names_run.append(arm_name)
    elapsed_by_stage["dual_pos_arms"] = round(time.perf_counter() - t_s5b, 2)

    # Optional Lemma 3b 1-Backward J-Lens Diagnostic
    t_s5c = time.perf_counter()
    if eval_jlens_n > 0:
        n_jl = min(eval_jlens_n, n_pairs)
        print(f"[v4 EXP-7] Running 1-backward Lemma 3b J-Lens diagnostic on first {n_jl} pairs at L{post_layers[0]}...")
        jlens_diag_res = run_jlens_diagnostic(
            adapter_B,
            tok_B,
            test_pairs[:n_jl],
            l_B=l_B,
            diag_layer=post_layers[0],
            z_swap_all=z_hat_out[:n_jl],
            target_refs_by_id=target_refs_by_id,
            k_grid=sparsity_grid,
            device=device,
            q2pi_seed=int(args.q2pi_seed),
            q2pi_cache=q2pi_cache,
        )
    else:
        jlens_diag_res = {"applicable": False, "n_requested": 0}
    elapsed_by_stage["jlens_diag"] = round(time.perf_counter() - t_s5c, 2)

    # ------------------------------------------------------------------
    # Step 6: Statistics, Write-Energy Audit, Hypothesis Checks & Atomic Persistence
    # ------------------------------------------------------------------
    t_s6 = time.perf_counter()
    all_evaluated_arms = primary_arm_names + dual_arm_names_run
    base_lp0 = arm_results["base"]["logp_step0"]
    base_lpm = arm_results["base"]["logp_obj_mean"]
    all_samples: list[dict[str, Any]] = []
    for arm_name in all_evaluated_arms:
        res = arm_results[arm_name]
        for i, rec in enumerate(res["samples"]):
            rec["delta_logp_step0"] = float(res["logp_step0"][i] - base_lp0[i])
            rec["delta_logp_obj_mean"] = float(res["logp_obj_mean"][i] - base_lpm[i])
        all_samples.extend(res["samples"])

    # Runtime fp32 write-norm matching audit across all write-matched sparse arms
    write_energy_audit: dict[str, Any] = {}
    for arm_name in primary_arm_names:
        if "write_k" in arm_name:
            errs = arm_results[arm_name]["write_norm_rel_errs"]
            mx = float(max(errs)) if errs else 0.0
            mn = float(np.mean(errs)) if errs else 0.0
            write_energy_audit[arm_name] = {
                "n_checked": len(errs),
                "max_rel_err_fp32": mx,
                "mean_rel_err_fp32": mn,
                "tol": 1e-5,
                "passed": bool(len(errs) > 0 and mx < 1e-5),
            }

    pair_clusters = [t.obj_id for _, t in test_pairs]
    pair_strata = [t.relation for _, t in test_pairs]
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
            for a in primary_arm_names
        }
        stats_blocks[sname] = _compute_exp7_stats_block(
            vals,
            primary_arm_names,
            clusters=[pair_clusters[i] for i in idxs],
            strata=[pair_strata[i] for i in idxs],
            is_binary=is_bin,
            is_moe=recip_is_moe,
            sparsity_grid=sparsity_grid,
            primary_k=primary_k,
            union_k=union_k,
            n_boot=n_boot,
            seed_prefix=stag,
        )

    dual_pos_summary: dict[str, Any] | None = None
    if also_eval_dual_pos:
        dp_stats: dict[str, Any] = {}
        dp_req_keys = ("G00_dual", "G10_dual", "G01_dual", "G11_dual", "G10", "G01", "G11", "C11_self_swap")
        for sname, mkey, msk, is_bin, sub_b, stag in slice_defs:
            idxs = np.where(msk)[0]
            if idxs.size < 2:
                dp_stats[sname] = {"status": "too_few_samples", "n": int(idxs.size)}
                continue
            base_v = arm_results["base"][mkey][idxs].astype(np.float64)
            vals = {
                a: (
                    arm_results[a][mkey][idxs].astype(np.float64) - base_v
                    if sub_b
                    else arm_results[a][mkey][idxs].astype(np.float64)
                )
                for a in dp_req_keys
            }
            dp_stats[sname] = _compute_exp7_dual_pos_stats_block(
                vals,
                clusters=[pair_clusters[i] for i in idxs],
                strata=[pair_strata[i] for i in idxs],
                is_binary=is_bin,
                n_boot=n_boot,
                seed_prefix=f"dp_{stag}",
            )
        dual_pos_summary = {
            "n_pairs": n_pairs,
            "positions": "[p_subj, t_ans]",
            "arms_evaluated": ["G00_dual", "G10_dual", "G01_dual", "G11_dual"],
            "statistics": dp_stats,
        }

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

    # Objective pre-registered hypothesis readout (`H7_1`..`H7_5`)
    bcd_s = stats_blocks.get("all_pairs__clean_no_bcd", {})
    bcd_sx = bcd_s.get("swiglu_2x2_simplex", {}) if isinstance(bcd_s, Mapping) else {}
    bcd_gt = bcd_s.get("gate_telescoping", {}) if isinstance(bcd_s, Mapping) else {}
    bcd_con = bcd_s.get("contrasts", {}) if isinstance(bcd_s, Mapping) else {}
    bcd_hb = bcd_s.get("holm_bonferroni_primary_family", {}).get("by_contrast", {}) if isinstance(bcd_s, Mapping) else {}
    nat_vs_rot_key = f"S_nat_k{primary_k}_minus_S_q2pi_exp_write_k{primary_k}"
    hypothesis_checks = {
        "H7_1_gate_micro_router": {
            "S_gate": bcd_sx.get("S_gate"),
            "S_up": bcd_sx.get("S_up"),
            "S_syn": bcd_sx.get("S_syn"),
            "gate_over_up_ratio": bcd_sx.get("gate_over_up_ratio"),
            "G10_minus_G01": bcd_con.get("G10_minus_G01", {}).get("diff"),
            "mcnemar_p": bcd_con.get("G10_minus_G01", {}).get("mcnemar_p"),
            "holm_adj_p": bcd_hb.get("G10_minus_G01", {}).get("holm_adj_p"),
            "regime": bcd_sx.get("regime_classification"),
        },
        "H7_2_discrete_gate_support": {
            "sign_only_share_of_G10": bcd_gt.get("sign_only_share_of_G10"),
            "topk_bin_share_of_G10": bcd_gt.get("topk_bin_share_of_G10"),
            "topk_amp_share_of_G10": bcd_gt.get("topk_amp_share_of_G10"),
            "G10_topk_bin_minus_G00": bcd_con.get("G10_topk_bin_minus_G00", {}).get("diff"),
            "mcnemar_p": bcd_con.get("G10_topk_bin_minus_G00", {}).get("mcnemar_p"),
        },
        "H7_3_sparse_basis_privilege": {
            "primary_k": primary_k,
            "nat_minus_q2pi_write_primary_k": bcd_con.get(nat_vs_rot_key, {}).get("diff"),
            "mcnemar_p": bcd_con.get(nat_vs_rot_key, {}).get("mcnemar_p"),
            "holm_adj_p": bcd_hb.get(nat_vs_rot_key, {}).get("holm_adj_p"),
        },
        "H7_4_lemma3a_chi_tail": {
            "mean_abs_err_pp": offline_audit_summary["summary_across_layers"]["lemma3a_mean_abs_err_pp"],
            "max_abs_err_pp": offline_audit_summary["summary_across_layers"]["lemma3a_max_abs_err_pp"],
        },
        "H7_5_mlp_ceiling_closure": {
            "is_moe": recip_is_moe,
            "G11_ceiling_closure": bcd_sx.get("G11_ceiling_closure"),
            "G11_minus_G00": bcd_con.get("G11_minus_G00", {}).get("diff"),
            "C11_self_swap_minus_G00": bcd_con.get("C11_self_swap_minus_G00", {}).get("diff"),
        },
    }

    # Save strict per-pair NPZ & strict `\n`-only JSONL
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
    }
    if recip_is_moe:
        npz_payload["g00_shared_frac_by_layer"] = arm_results["G00"]["shared_frac_by_layer"]
        npz_payload["g00_jaccard_by_layer"] = arm_results["G00"]["jaccard_by_layer"]
        npz_payload["g00_top1_match_by_layer"] = arm_results["G00"]["top1_match_by_layer"]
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

    per_pair_path = out_dir / "exp7_swiglu_per_pair.npz"
    samples_path = samples_dir / "exp7_swiglu_samples.jsonl"
    summary_path = out_dir / "v4_exp7_swiglu_summary.json"

    atomic_save_npz(per_pair_path, npz_payload)
    atomic_write_jsonl(samples_path, [_sanitize_for_strict_json(s) for s in all_samples])
    elapsed_by_stage["stats_and_save"] = round(time.perf_counter() - t_s6, 2)

    summary: dict[str, Any] = {
        "schema_version": "keygraft_v4_exp7_swiglu_v1",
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
            "n_fit_requested": int(args.n_fit),
            "n_fit_actual": len(fit_facts),
            "max_pairs_requested": int(args.max_pairs),
            "n_pairs_evaluated": n_pairs,
            "max_new_tokens": int(args.max_new_tokens),
            "n_boot": n_boot,
            "device": str(device),
            "linalg_device": str(linalg_dev),
            "device_map": str(args.device_map),
            "clamp_positions": clamp_positions,
            "also_eval_dual_pos": also_eval_dual_pos,
            "eval_jlens_diag": eval_jlens_n,
            "sparsity_grid": sparsity_grid,
            "primary_k": primary_k,
            "union_k": union_k,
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
        "G_SWIGLU_PARITY": g_swiglu_parity,
        "G_SWIGLU_PARITY_synthetic_fused3d": fused3d_syn_parity,
        "offline_gaussian_null_audit": offline_audit_summary,
        "exp7_swiglu_causal": {
            "n_pairs": n_pairs,
            "n_type_I": int(type_i_mask.sum()),
            "n_type_II": int(type_ii_mask.sum()),
            "n_pairs_without_bcd_aliases": int(no_bcd_fact_mask.sum()),
            "is_moe": recip_is_moe,
            "clamp_positions": clamp_positions,
            "arms_evaluated": primary_arm_names,
            "primary_k": primary_k,
            "sparsity_grid": sparsity_grid,
            "union_k": union_k,
            "c00_routing_overlap": c00_routing_summary,
            "c00_routing_overlap_ans": c00_routing_summary_ans,
            "write_energy_audit": write_energy_audit,
            "statistics": stats_blocks,
        },
        "jlens_diagnostic_lemma3b": jlens_diag_res,
        "hypothesis_checks": hypothesis_checks,
        "artifacts": {
            "summary_json": str(summary_path),
            "per_pair_npz": str(per_pair_path),
            "samples_jsonl": str(samples_path),
            "stage_donor_pt": str(donor_cache_read_path if donor_cache_hit else default_donor_cache_path),
        },
    }
    if dual_pos_summary is not None:
        summary["exp7_dual_pos_2x2"] = dual_pos_summary

    atomic_write_json(summary_path, _sanitize_for_strict_json(summary))
    print(f"[v4 EXP-7] Completed in {summary['elapsed_sec']:.1f}s -> {summary_path}")

    free_model_vram(recipient)
    del adapter_B
    del recipient
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_exp7_swiglu(args)


if __name__ == "__main__":
    main()
