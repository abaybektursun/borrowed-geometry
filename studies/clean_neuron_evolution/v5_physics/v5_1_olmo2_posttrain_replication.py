"""V5.1 Control C3: OLMo-2-1124-7B Second Post-Training Lineage Replication + Norm-Matched Isotropic Random Null.

Breaks the N=1 post-training lineage bottleneck by replicating Law 3 weight-space,
spectral rank-compression, and Fisher-valley physics on the verified 5-stage open
`allenai/OLMo-2-1124-7B` lineage:
  1. stage1 : allenai/OLMo-2-1124-7B          @ stage1-step928646-tokens3896B
  2. base   : allenai/OLMo-2-1124-7B          @ main (post-Stage-2 Dolmino soup)
  3. sft    : allenai/OLMo-2-1124-7B-SFT      @ main
  4. dpo    : allenai/OLMo-2-1124-7B-DPO      @ main
  5. rlvr   : allenai/OLMo-2-1124-7B-Instruct @ main

Streams 1 model at a time, extracts probe layers [4, 12, 20, 28] MLP weights
(gate_proj, up_proj, down_proj) to CPU fp32, computes Stage-1 F1 & E_tok + per-stage
Jaccard on unpadded WikiText-103 (128 docs x 192; 16 in --smoke), and evicts the HF
cache after every stage.

For every transition (stage1->base, base->sft, sft->dpo, dpo->rlvr, base->rlvr):
  1. d_ang (both chordal AND geodesic arccos), d_rad, R_ang/rad (ratio_of_medians &
     ratio_of_means), PAIRED WITH an exact norm-matched isotropic Gaussian random
     perturbation null (Delta w_rand ~ N(0, I) scaled per neuron to
     ||Delta w_rand||_2 == ||Delta w_obs||_2), logging R_ang_rad_obs,
     R_ang_rad_isotropic_null, and R_obs / R_null.
  2. eff_rank_pr and native_basis_excess_kurtosis (top-16 SVs) broken out BOTH by
     layer depth (L4, L12, L20, L28) AND by projection (gate_proj, up_proj, down_proj).
  3. Pi_loc and Spearman(Stage1_F1, ||Delta w_j||^2) (all, lexical, contextual) +
     exact p-values + Frobenius norms ||Delta W_gate||_F, ||Delta W_up||_F, ||Delta W_down||_F.

Also computes the exact isotropic random null R_ang_rad_isotropic_null for our existing
OLMo-3-7B transition sizes (d_ang = 0.618, 0.327, 0.247, 0.0006, 0.0014, 0.0023) for
side-by-side comparison.

Saves atomically to `<out_dir>/v5_1_c3_olmo2_posttrain_replication.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    StageSpec,
    analyze_delta_w_spectrum,
    capture_activations_corpus,
    compute_etok_stratification,
    compute_fisher_valley_metrics,
    compute_neuron_f1_and_quantiles,
    compute_top1pct_jaccard,
    evict_hf_repo_cache,
    extract_mlp_weights_cpu,
    load_hf_model_and_tokenizer,
    load_wikitext103_tokens,
    release_model,
)

# ---------------------------------------------------------------------------
# Verified OLMo-2-1124-7B 5-Stage Lineage & OLMo-3-7B Reference Transitions
# ---------------------------------------------------------------------------

PROBE_LAYERS: Tuple[int, ...] = (4, 12, 20, 28)
PROJECTIONS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

# Standard normal 75th percentile Phi^{-1}(0.75) = median(|Z|) for Z ~ N(0, 1)
PHI_INV_075: float = 0.6744897501960817
SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)

OLMO2_STAGES: Tuple[StageSpec, ...] = (
    StageSpec("stage1", "allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B", parent=None),
    StageSpec("base", "allenai/OLMo-2-1124-7B", "main", parent="stage1"),
    StageSpec("sft", "allenai/OLMo-2-1124-7B-SFT", "main", parent="base"),
    StageSpec("dpo", "allenai/OLMo-2-1124-7B-DPO", "main", parent="sft"),
    StageSpec("rlvr", "allenai/OLMo-2-1124-7B-Instruct", "main", parent="dpo"),
)

OLMO2_TRANSITIONS: Tuple[Tuple[str, str], ...] = (
    ("stage1", "base"),
    ("base", "sft"),
    ("sft", "dpo"),
    ("dpo", "rlvr"),
    ("base", "rlvr"),
)

OLMO3_REFERENCE_TRANSITIONS: Tuple[Dict[str, Any], ...] = (
    {"transition": "stage1->stage2", "d_ang_obs": 0.618, "d_rad_obs": 0.30468, "r_ang_rad_obs": 2.06, "dim": 12288},
    {"transition": "stage2->base", "d_ang_obs": 0.327, "d_rad_obs": 0.03728, "r_ang_rad_obs": 8.92, "dim": 12288},
    {"transition": "base->sft", "d_ang_obs": 0.247, "d_rad_obs": 0.03202, "r_ang_rad_obs": 7.74, "dim": 12288},
    {"transition": "sft->dpo", "d_ang_obs": 0.0006, "d_rad_obs": 0.000002, "r_ang_rad_obs": 451.78, "dim": 12288},
    {"transition": "dpo->rlvr", "d_ang_obs": 0.0014, "d_rad_obs": 0.000009, "r_ang_rad_obs": 185.81, "dim": 12288},
    {"transition": "base->rl_zero_math", "d_ang_obs": 0.0023, "d_rad_obs": 0.000018, "r_ang_rad_obs": 156.59, "dim": 12288},
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [V5.1-C3] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure Math: Angular/Radial Kinematics + Exact Norm-Matched Isotropic Null
# ---------------------------------------------------------------------------

def _angular_radial_stats_fp64(
    w_a64: torch.Tensor,
    w_b64: torch.Tensor,
    eps: float = 1e-15,
) -> Dict[str, Any]:
    """Compute exact fp64 chordal & geodesic d_ang, d_rad, and R_ang/rad summary stats.

    Uses 2 * arcsin(clamp(||wb_hat - wa_hat||_2 / 2, 0, 1)) for geodesic arccos angle,
    which is algebraically identical to arccos(wa_hat . wb_hat) and avoids catastrophic
    cancellation for tiny angles (1e-5 to 1e-3 rad).
    """
    ra = torch.linalg.norm(w_a64, dim=-1).clamp_min(eps)
    rb = torch.linalg.norm(w_b64, dim=-1).clamp_min(eps)
    wa_hat = w_a64 / ra.unsqueeze(-1)
    wb_hat = w_b64 / rb.unsqueeze(-1)

    d_ang_chordal = torch.linalg.norm(wb_hat - wa_hat, dim=-1)
    d_ang_geodesic = 2.0 * torch.arcsin((0.5 * d_ang_chordal).clamp(0.0, 1.0))
    d_rad = torch.abs(torch.log(rb) - torch.log(ra))

    dc_np = d_ang_chordal.cpu().numpy().astype(np.float64)
    dg_np = d_ang_geodesic.cpu().numpy().astype(np.float64)
    dr_np = d_rad.cpu().numpy().astype(np.float64)

    med_dc = float(np.median(dc_np))
    mean_dc = float(np.mean(dc_np))
    med_dg = float(np.median(dg_np))
    mean_dg = float(np.mean(dg_np))
    med_dr = float(np.median(dr_np))
    mean_dr = float(np.mean(dr_np))

    return {
        "d_ang_chordal_mean": mean_dc,
        "d_ang_chordal_median": med_dc,
        "d_ang_geodesic_mean": mean_dg,
        "d_ang_geodesic_median": med_dg,
        "d_ang_geodesic_mean_deg": float(math.degrees(mean_dg)),
        "d_ang_geodesic_median_deg": float(math.degrees(med_dg)),
        "d_rad_mean": mean_dr,
        "d_rad_median": med_dr,
        "r_ang_rad_ratio_of_medians": float(med_dc / max(med_dr, eps)),
        "r_ang_rad_ratio_of_means": float(mean_dc / max(mean_dr, eps)),
        "r_ang_rad_geodesic_ratio_of_medians": float(med_dg / max(med_dr, eps)),
        "r_ang_rad_geodesic_ratio_of_means": float(mean_dg / max(mean_dr, eps)),
    }


def compute_angular_radial_with_isotropic_null(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    seed: int = 42,
    n_null_draws: int = 1,
    eps: float = 1e-15,
) -> Dict[str, Any]:
    """Compute observed d_ang/d_rad/R_ang/rad paired with an exact norm-matched isotropic Gaussian null.

    For every neuron j in 0..N-1:
      Delta w_obs,j = w_b,j - w_a,j
      z_j ~ N(0, I_D)
      Delta w_rand,j = ||Delta w_obs,j||_2 * z_j / ||z_j||_2
      w_b_rand,j = w_a,j + Delta w_rand,j

    So ||Delta w_rand,j||_2 == ||Delta w_obs,j||_2 identically for every neuron j.
    Logs R_ang_rad_obs, R_ang_rad_isotropic_null, and R_obs / R_null (for both
    ratio_of_medians and ratio_of_means, chordal and geodesic).
    """
    wa64 = w_a.detach().to(device="cpu", dtype=torch.float64)
    wb64 = w_b.detach().to(device="cpu", dtype=torch.float64)
    if wa64.shape != wb64.shape or wa64.ndim != 2:
        raise ValueError(f"Expected matching 2D weight shapes, got {tuple(wa64.shape)} vs {tuple(wb64.shape)}")
    if n_null_draws < 1:
        raise ValueError(f"n_null_draws must be >= 1, got {n_null_draws}")

    n_neurons, dim = wa64.shape
    obs = _angular_radial_stats_fp64(wa64, wb64, eps=eps)

    dw_obs = wb64 - wa64
    dw_norm = torch.linalg.norm(dw_obs, dim=-1)  # [N]
    ra = torch.linalg.norm(wa64, dim=-1).clamp_min(eps)
    rel_eps = (dw_norm / ra).cpu().numpy().astype(np.float64)
    med_eps = float(np.median(rel_eps))
    mean_eps = float(np.mean(rel_eps))

    # Exact norm-matched isotropic Gaussian random perturbation null
    null_dc_list: List[np.ndarray] = []
    null_dg_list: List[np.ndarray] = []
    null_dr_list: List[np.ndarray] = []

    gen = torch.Generator(device="cpu")
    for draw_idx in range(n_null_draws):
        gen.manual_seed(int(seed) + draw_idx * 10007)
        # Generate in fp32 for speed/memory, promote to fp64 for exact norm & angle math
        z = torch.randn((n_neurons, dim), generator=gen, dtype=torch.float32).to(torch.float64)
        z_norm = torch.linalg.norm(z, dim=-1).clamp_min(eps)
        dw_rand = z * (dw_norm / z_norm).unsqueeze(-1)
        wb_rand = wa64 + dw_rand

        rb_rand = torch.linalg.norm(wb_rand, dim=-1).clamp_min(eps)
        wa_hat = wa64 / ra.unsqueeze(-1)
        wb_rand_hat = wb_rand / rb_rand.unsqueeze(-1)

        dc_n = torch.linalg.norm(wb_rand_hat - wa_hat, dim=-1)
        dg_n = 2.0 * torch.arcsin((0.5 * dc_n).clamp(0.0, 1.0))
        dr_n = torch.abs(torch.log(rb_rand) - torch.log(ra))

        null_dc_list.append(dc_n.numpy())
        null_dg_list.append(dg_n.numpy())
        null_dr_list.append(dr_n.numpy())

    null_dc = np.concatenate(null_dc_list)
    null_dg = np.concatenate(null_dg_list)
    null_dr = np.concatenate(null_dr_list)

    null_med_dc = float(np.median(null_dc))
    null_mean_dc = float(np.mean(null_dc))
    null_med_dg = float(np.median(null_dg))
    null_mean_dg = float(np.mean(null_dg))
    null_med_dr = float(np.median(null_dr))
    null_mean_dr = float(np.mean(null_dr))

    r_null_med = float(null_med_dc / max(null_med_dr, eps))
    r_null_mean = float(null_mean_dc / max(null_mean_dr, eps))
    r_null_geo_med = float(null_med_dg / max(null_med_dr, eps))
    r_null_geo_mean = float(null_mean_dg / max(null_mean_dr, eps))

    r_obs_med = obs["r_ang_rad_ratio_of_medians"]
    r_obs_mean = obs["r_ang_rad_ratio_of_means"]
    r_obs_geo_med = obs["r_ang_rad_geodesic_ratio_of_medians"]
    r_obs_geo_mean = obs["r_ang_rad_geodesic_ratio_of_means"]

    return {
        "n_neurons": int(n_neurons),
        "dim": int(dim),
        "n_null_draws": int(n_null_draws),
        "rel_step_eps_median": med_eps,
        "rel_step_eps_mean": mean_eps,
        # Observed kinematics
        "d_ang_chordal_mean": obs["d_ang_chordal_mean"],
        "d_ang_chordal_median": obs["d_ang_chordal_median"],
        "d_ang_geodesic_mean": obs["d_ang_geodesic_mean"],
        "d_ang_geodesic_median": obs["d_ang_geodesic_median"],
        "d_ang_geodesic_mean_deg": obs["d_ang_geodesic_mean_deg"],
        "d_ang_geodesic_median_deg": obs["d_ang_geodesic_median_deg"],
        "d_rad_mean": obs["d_rad_mean"],
        "d_rad_median": obs["d_rad_median"],
        # Observed R_ang/rad
        "R_ang_rad_obs_ratio_of_medians": r_obs_med,
        "R_ang_rad_obs_ratio_of_means": r_obs_mean,
        "R_ang_rad_geodesic_obs_ratio_of_medians": r_obs_geo_med,
        "R_ang_rad_geodesic_obs_ratio_of_means": r_obs_geo_mean,
        # Exact norm-matched isotropic Gaussian random perturbation null
        "d_ang_chordal_null_mean": null_mean_dc,
        "d_ang_chordal_null_median": null_med_dc,
        "d_ang_geodesic_null_mean": null_mean_dg,
        "d_ang_geodesic_null_median": null_med_dg,
        "d_rad_null_mean": null_mean_dr,
        "d_rad_null_median": null_med_dr,
        "R_ang_rad_isotropic_null_ratio_of_medians": r_null_med,
        "R_ang_rad_isotropic_null_ratio_of_means": r_null_mean,
        "R_ang_rad_geodesic_isotropic_null_ratio_of_medians": r_null_geo_med,
        "R_ang_rad_geodesic_isotropic_null_ratio_of_means": r_null_geo_mean,
        # Ratio R_obs / R_null (1.0 == pure high-dim Pythagorean geometry)
        "R_obs_over_R_null_ratio_of_medians": float(r_obs_med / max(r_null_med, eps)),
        "R_obs_over_R_null_ratio_of_means": float(r_obs_mean / max(r_null_mean, eps)),
        "R_obs_over_R_null_geodesic_ratio_of_medians": float(r_obs_geo_med / max(r_null_geo_med, eps)),
        "R_obs_over_R_null_geodesic_ratio_of_means": float(r_obs_geo_mean / max(r_null_geo_mean, eps)),
        # Analytical asymptotes for reference
        "asymptote_small_eps_sqrt_D_over_06745": float(math.sqrt(dim) / PHI_INV_075),
        "asymptote_large_eps_2_over_eps": float(2.0 / max(med_eps, eps)),
    }


def isotropic_null_for_relative_step(
    rel_step_eps: float,
    dim: int,
    n_samples: int = 100_000,
    seed: int = 42,
    eps_guard: float = 1e-15,
) -> Dict[str, float]:
    """Exact high-dimensional isotropic Gaussian perturbation null for scalar step size epsilon = ||dw||/||w||.

    By rotational invariance of S^{D-1}, the cosine c = <w_hat, z / ||z||> for z ~ N(0, I_D)
    has exact distribution c = Z_1 / sqrt(Z_1^2 + Chi^2_{D-1}). Thus:
      r'/r   = sqrt(1 + 2*eps*c + eps^2)
      d_rad  = 0.5 * |ln(1 + 2*eps*c + eps^2)|
      cos(psi) = (1 + eps*c) / sqrt(1 + 2*eps*c + eps^2)
      d_ang_chordal = sqrt(2 * (1 - cos(psi)))
      d_ang_geodesic = 2 * arcsin(d_ang_chordal / 2)
    """
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    if rel_step_eps <= 0.0:
        raise ValueError(f"rel_step_eps must be > 0, got {rel_step_eps}")

    rng = np.random.default_rng(int(seed))
    z1 = rng.standard_normal(n_samples)
    chi2_rest = rng.chisquare(df=dim - 1, size=n_samples)
    c = z1 / np.sqrt(z1 * z1 + chi2_rest)

    e = float(rel_step_eps)
    r2 = 1.0 + 2.0 * e * c + e * e
    r_ratio = np.sqrt(np.maximum(r2, eps_guard))
    d_rad = 0.5 * np.abs(np.log(np.maximum(r2, eps_guard)))

    # Exact numerically stable chordal norm ||(w_hat + e*u)/r_ratio - w_hat||_2
    # = sqrt(2 * (1 - (1 + e*c)/r_ratio)) computed stably via 1 - cos = (r_ratio - (1 + e*c)) / r_ratio
    # Use: r_ratio^2 - (1 + e*c)^2 = e^2 * (1 - c^2), so
    # 1 - cos(psi) = e^2 * (1 - c^2) / (r_ratio * (r_ratio + 1 + e*c))
    one_minus_cos = (e * e * np.maximum(1.0 - c * c, 0.0)) / np.maximum(r_ratio * (r_ratio + 1.0 + e * c), eps_guard)
    d_ang_chordal = np.sqrt(np.maximum(2.0 * one_minus_cos, 0.0))
    d_ang_geodesic = 2.0 * np.arcsin(np.clip(0.5 * d_ang_chordal, 0.0, 1.0))

    med_dc = float(np.median(d_ang_chordal))
    mean_dc = float(np.mean(d_ang_chordal))
    med_dg = float(np.median(d_ang_geodesic))
    mean_dg = float(np.mean(d_ang_geodesic))
    med_dr = float(np.median(d_rad))
    mean_dr = float(np.mean(d_rad))

    return {
        "dim": int(dim),
        "rel_step_eps": e,
        "n_samples": int(n_samples),
        "d_ang_chordal_null_median": med_dc,
        "d_ang_chordal_null_mean": mean_dc,
        "d_ang_geodesic_null_median": med_dg,
        "d_ang_geodesic_null_mean": mean_dg,
        "d_rad_null_median": med_dr,
        "d_rad_null_mean": mean_dr,
        "R_ang_rad_isotropic_null_ratio_of_medians": float(med_dc / max(med_dr, eps_guard)),
        "R_ang_rad_isotropic_null_ratio_of_means": float(mean_dc / max(mean_dr, eps_guard)),
        "R_ang_rad_geodesic_isotropic_null_ratio_of_medians": float(med_dg / max(med_dr, eps_guard)),
        "R_ang_rad_geodesic_isotropic_null_ratio_of_means": float(mean_dg / max(mean_dr, eps_guard)),
        "asymptote_small_eps_sqrt_D_over_06745": float(math.sqrt(dim) / PHI_INV_075),
        "asymptote_large_eps_2_over_eps": float(2.0 / max(e, eps_guard)),
    }


def chordal_d_ang_to_isotropic_eps(d_ang_chordal: float) -> float:
    """Invert high-dim orthogonal step relation d_ang^2 = 2*(1 - 1/sqrt(1 + eps^2)) for eps."""
    if not (0.0 < d_ang_chordal < math.sqrt(2.0)):
        raise ValueError(f"d_ang_chordal must be in (0, sqrt(2)), got {d_ang_chordal}")
    cos_psi = 1.0 - 0.5 * (d_ang_chordal ** 2)
    return float(math.sqrt(max(1.0 / (cos_psi * cos_psi) - 1.0, 0.0)))


def compute_olmo3_reference_isotropic_nulls(
    transitions: Sequence[Dict[str, Any]] = OLMO3_REFERENCE_TRANSITIONS,
    n_samples: int = 100_000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Compute exact isotropic random null R_ang/rad for existing OLMo-3-7B transition sizes."""
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(transitions):
        d_ang = float(row["d_ang_obs"])
        dim = int(row.get("dim", 12288))
        rel_eps = chordal_d_ang_to_isotropic_eps(d_ang)
        null_stats = isotropic_null_for_relative_step(
            rel_step_eps=rel_eps,
            dim=dim,
            n_samples=n_samples,
            seed=seed + idx * 101,
        )
        r_obs = row.get("r_ang_rad_obs")
        r_null_med = null_stats["R_ang_rad_isotropic_null_ratio_of_medians"]
        r_null_mean = null_stats["R_ang_rad_isotropic_null_ratio_of_means"]
        out.append({
            "transition": str(row["transition"]),
            "dim": dim,
            "d_ang_obs": d_ang,
            "d_rad_obs": row.get("d_rad_obs"),
            "R_ang_rad_obs": r_obs,
            "inferred_rel_step_eps": rel_eps,
            "d_ang_chordal_null_median": null_stats["d_ang_chordal_null_median"],
            "d_ang_geodesic_null_median": null_stats["d_ang_geodesic_null_median"],
            "d_rad_null_median": null_stats["d_rad_null_median"],
            "R_ang_rad_isotropic_null_ratio_of_medians": r_null_med,
            "R_ang_rad_isotropic_null_ratio_of_means": r_null_mean,
            "R_obs_over_R_null_ratio_of_medians": (
                float(r_obs / r_null_med) if (r_obs is not None and r_null_med > 0) else None
            ),
            "R_obs_over_R_null_ratio_of_means": (
                float(r_obs / r_null_mean) if (r_obs is not None and r_null_mean > 0) else None
            ),
            "asymptote_small_eps_sqrt_D_over_06745": null_stats["asymptote_small_eps_sqrt_D_over_06745"],
            "asymptote_large_eps_2_over_eps": null_stats["asymptote_large_eps_2_over_eps"],
        })
    return out


# ---------------------------------------------------------------------------
# Transition Analyzer (Kinematics + Null + Spectral Depth/Proj + Fisher-Valley)
# ---------------------------------------------------------------------------

def _mean_nonnull(vals: Sequence[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def analyze_transition_probe_layers(
    w_a_probe: Dict[int, Dict[str, torch.Tensor]],
    w_b_probe: Dict[int, Dict[str, torch.Tensor]],
    stage1_f1_by_layer: Dict[int, np.ndarray],
    stage1_etok_by_layer: Dict[int, np.ndarray],
    probe_layers: Sequence[int] = PROBE_LAYERS,
    top_k_sv: int = 16,
    seed: int = 42,
    n_null_draws: int = 1,
) -> Dict[str, Any]:
    """Compute all C3 transition metrics for (w_a -> w_b) across probe layers."""
    layers_out: Dict[str, Any] = {}
    spectral_by_layer: Dict[str, Any] = {}
    spectral_by_proj_accum: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PROJECTIONS}

    for l_idx, l in enumerate(probe_layers):
        l_int = int(l)
        wa_g = w_a_probe[l_int]["gate_proj"].to(torch.float32)
        wa_u = w_a_probe[l_int]["up_proj"].to(torch.float32)
        wa_d = w_a_probe[l_int]["down_proj"].to(torch.float32)

        wb_g = w_b_probe[l_int]["gate_proj"].to(torch.float32)
        wb_u = w_b_probe[l_int]["up_proj"].to(torch.float32)
        wb_d = w_b_probe[l_int]["down_proj"].to(torch.float32)

        # Concatenated per-neuron vector [w_g, w_u, w_d^T] in R^{3 * d_model}
        wa_cat = torch.cat([wa_g, wa_u, wa_d.t()], dim=1)
        wb_cat = torch.cat([wb_g, wb_u, wb_d.t()], dim=1)

        kin_all = compute_angular_radial_with_isotropic_null(
            wa_cat, wb_cat, seed=seed + l_idx * 1009, n_null_draws=n_null_draws
        )
        kin_gate = compute_angular_radial_with_isotropic_null(
            wa_g, wb_g, seed=seed + l_idx * 1009 + 1, n_null_draws=n_null_draws
        )
        kin_up = compute_angular_radial_with_isotropic_null(
            wa_u, wb_u, seed=seed + l_idx * 1009 + 2, n_null_draws=n_null_draws
        )
        kin_down = compute_angular_radial_with_isotropic_null(
            wa_d.t(), wb_d.t(), seed=seed + l_idx * 1009 + 3, n_null_draws=n_null_draws
        )

        # Frobenius norms & spectral delocalization per projection (use CUDA SVD when available for 100x speedup)
        dw_g = wb_g - wa_g
        dw_u = wb_u - wa_u
        dw_d = wb_d - wa_d

        svd_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        spec_g = analyze_delta_w_spectrum(dw_g.to(svd_dev), neuron_axis=0, top_k_sv=top_k_sv)
        spec_u = analyze_delta_w_spectrum(dw_u.to(svd_dev), neuron_axis=0, top_k_sv=top_k_sv)
        spec_d = analyze_delta_w_spectrum(dw_d.to(svd_dev), neuron_axis=1, top_k_sv=top_k_sv)
        if svd_dev.type == "cuda":
            torch.cuda.empty_cache()

        frob_g = float(spec_g["frob_norm"])
        frob_u = float(spec_u["frob_norm"])
        frob_d = float(spec_d["frob_norm"])
        frob_total = float(math.sqrt(frob_g ** 2 + frob_u ** 2 + frob_d ** 2))

        proj_specs = {
            "gate_proj": spec_g,
            "up_proj": spec_u,
            "down_proj": spec_d,
        }
        for p_name, p_spec in proj_specs.items():
            spectral_by_proj_accum[p_name].append({
                "layer": l_int,
                "frob_norm": p_spec["frob_norm"],
                "eff_rank_pr": p_spec["eff_rank_pr"],
                "eff_rank_entropy": p_spec["eff_rank_entropy"],
                "mean_excess_kurtosis": p_spec["mean_excess_kurtosis"],
                "median_excess_kurtosis": p_spec["median_excess_kurtosis"],
                "mean_ipr": p_spec["mean_ipr"],
            })

        spectral_by_layer[f"L{l_int}"] = {
            "layer": l_int,
            "mean_eff_rank_pr": float(np.mean([spec_g["eff_rank_pr"], spec_u["eff_rank_pr"], spec_d["eff_rank_pr"]])),
            "mean_eff_rank_entropy": float(
                np.mean([spec_g["eff_rank_entropy"], spec_u["eff_rank_entropy"], spec_d["eff_rank_entropy"]])
            ),
            "mean_excess_kurtosis": float(
                np.mean([spec_g["mean_excess_kurtosis"], spec_u["mean_excess_kurtosis"], spec_d["mean_excess_kurtosis"]])
            ),
            "mean_median_excess_kurtosis": float(
                np.mean([
                    spec_g["median_excess_kurtosis"],
                    spec_u["median_excess_kurtosis"],
                    spec_d["median_excess_kurtosis"],
                ])
            ),
            "frob_norm_total": frob_total,
            "projections": proj_specs,
        }

        # Fisher-valley Pi_loc & Spearman(Stage1_F1, ||Delta w_j||^2) (all, lexical, contextual)
        dw_sq = (wb_cat - wa_cat).to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
        f1_s1 = np.asarray(stage1_f1_by_layer[l_int], dtype=np.float64)
        etok_s1 = np.asarray(stage1_etok_by_layer[l_int], dtype=np.float64)

        lex_mask = etok_s1 > 0.85
        ctx_mask = etok_s1 < 0.70

        fv_all = compute_fisher_valley_metrics(f1_s1, dw_sq, top_frac=0.08)
        fv_lex = (
            compute_fisher_valley_metrics(f1_s1[lex_mask], dw_sq[lex_mask], top_frac=0.08)
            if int(lex_mask.sum()) >= 10
            else None
        )
        fv_ctx = (
            compute_fisher_valley_metrics(f1_s1[ctx_mask], dw_sq[ctx_mask], top_frac=0.08)
            if int(ctx_mask.sum()) >= 10
            else None
        )

        layers_out[f"L{l_int}"] = {
            "layer": l_int,
            "kinematics_all": kin_all,
            "kinematics_by_projection": {
                "gate_proj": kin_gate,
                "up_proj": kin_up,
                "down_proj": kin_down,
            },
            "frobenius_norms": {
                "gate_proj": frob_g,
                "up_proj": frob_u,
                "down_proj": frob_d,
                "mlp_total": frob_total,
            },
            "fisher_valley": {
                "all": fv_all,
                "lexical": fv_lex,
                "contextual": fv_ctx,
                "n_lexical": int(lex_mask.sum()),
                "n_contextual": int(ctx_mask.sum()),
            },
        }

    # Aggregate spectral metrics by projection (across probe layers)
    spectral_by_projection: Dict[str, Any] = {}
    all_proj_records: List[Dict[str, Any]] = []
    for p_name in PROJECTIONS:
        recs = spectral_by_proj_accum[p_name]
        all_proj_records.extend(recs)
        spectral_by_projection[p_name] = {
            "mean_frob_norm": float(np.mean([r["frob_norm"] for r in recs])),
            "mean_eff_rank_pr": float(np.mean([r["eff_rank_pr"] for r in recs])),
            "min_eff_rank_pr": float(np.min([r["eff_rank_pr"] for r in recs])),
            "max_eff_rank_pr": float(np.max([r["eff_rank_pr"] for r in recs])),
            "mean_eff_rank_entropy": float(np.mean([r["eff_rank_entropy"] for r in recs])),
            "mean_excess_kurtosis": float(np.mean([r["mean_excess_kurtosis"] for r in recs])),
            "mean_median_excess_kurtosis": float(np.mean([r["median_excess_kurtosis"] for r in recs])),
            "by_layer": {f"L{r['layer']}": r for r in recs},
        }

    spectral_overall = {
        "n_matrices": len(all_proj_records),
        "mean_frob_norm": float(np.mean([r["frob_norm"] for r in all_proj_records])),
        "mean_eff_rank_pr": float(np.mean([r["eff_rank_pr"] for r in all_proj_records])),
        "min_eff_rank_pr": float(np.min([r["eff_rank_pr"] for r in all_proj_records])),
        "max_eff_rank_pr": float(np.max([r["eff_rank_pr"] for r in all_proj_records])),
        "mean_eff_rank_entropy": float(np.mean([r["eff_rank_entropy"] for r in all_proj_records])),
        "mean_excess_kurtosis": float(np.mean([r["mean_excess_kurtosis"] for r in all_proj_records])),
        "mean_median_excess_kurtosis": float(np.mean([r["median_excess_kurtosis"] for r in all_proj_records])),
        "median_of_matrix_median_kurtosis": float(np.median([r["median_excess_kurtosis"] for r in all_proj_records])),
    }

    # Aggregate kinematics & Fisher-valley across probe layers
    layer_vals = list(layers_out.values())
    summary_across_layers = {
        "d_ang_chordal_mean": float(np.mean([v["kinematics_all"]["d_ang_chordal_mean"] for v in layer_vals])),
        "d_ang_geodesic_mean": float(np.mean([v["kinematics_all"]["d_ang_geodesic_mean"] for v in layer_vals])),
        "d_ang_geodesic_mean_deg": float(np.mean([v["kinematics_all"]["d_ang_geodesic_mean_deg"] for v in layer_vals])),
        "d_rad_mean": float(np.mean([v["kinematics_all"]["d_rad_mean"] for v in layer_vals])),
        "R_ang_rad_obs_ratio_of_medians": float(
            np.mean([v["kinematics_all"]["R_ang_rad_obs_ratio_of_medians"] for v in layer_vals])
        ),
        "R_ang_rad_obs_ratio_of_means": float(
            np.mean([v["kinematics_all"]["R_ang_rad_obs_ratio_of_means"] for v in layer_vals])
        ),
        "R_ang_rad_isotropic_null_ratio_of_medians": float(
            np.mean([v["kinematics_all"]["R_ang_rad_isotropic_null_ratio_of_medians"] for v in layer_vals])
        ),
        "R_ang_rad_isotropic_null_ratio_of_means": float(
            np.mean([v["kinematics_all"]["R_ang_rad_isotropic_null_ratio_of_means"] for v in layer_vals])
        ),
        "R_obs_over_R_null_ratio_of_medians": float(
            np.mean([v["kinematics_all"]["R_obs_over_R_null_ratio_of_medians"] for v in layer_vals])
        ),
        "R_obs_over_R_null_ratio_of_means": float(
            np.mean([v["kinematics_all"]["R_obs_over_R_null_ratio_of_means"] for v in layer_vals])
        ),
        "frobenius_norms_mean": {
            "gate_proj": float(np.mean([v["frobenius_norms"]["gate_proj"] for v in layer_vals])),
            "up_proj": float(np.mean([v["frobenius_norms"]["up_proj"] for v in layer_vals])),
            "down_proj": float(np.mean([v["frobenius_norms"]["down_proj"] for v in layer_vals])),
            "mlp_total": float(np.mean([v["frobenius_norms"]["mlp_total"] for v in layer_vals])),
        },
        "pi_loc_all": float(np.mean([v["fisher_valley"]["all"]["pi_loc"] for v in layer_vals])),
        "pi_loc_lexical": _mean_nonnull([
            v["fisher_valley"]["lexical"]["pi_loc"] if v["fisher_valley"]["lexical"] is not None else None
            for v in layer_vals
        ]),
        "pi_loc_contextual": _mean_nonnull([
            v["fisher_valley"]["contextual"]["pi_loc"] if v["fisher_valley"]["contextual"] is not None else None
            for v in layer_vals
        ]),
        "spearman_f1_dw2_all": float(np.mean([v["fisher_valley"]["all"]["spearman_f1_dw2"] for v in layer_vals])),
        "spearman_f1_dw2_lexical": _mean_nonnull([
            v["fisher_valley"]["lexical"]["spearman_f1_dw2"] if v["fisher_valley"]["lexical"] is not None else None
            for v in layer_vals
        ]),
        "spearman_f1_dw2_contextual": _mean_nonnull([
            v["fisher_valley"]["contextual"]["spearman_f1_dw2"] if v["fisher_valley"]["contextual"] is not None else None
            for v in layer_vals
        ]),
        "max_spearman_pval_all": float(np.max([v["fisher_valley"]["all"]["spearman_pval"] for v in layer_vals])),
    }

    return {
        "summary_across_layers": summary_across_layers,
        "spectral_overall": spectral_overall,
        "spectral_by_layer": spectral_by_layer,
        "spectral_by_projection": spectral_by_projection,
        "layers": layers_out,
    }


# ---------------------------------------------------------------------------
# Streaming OLMo-2-1124-7B Runner
# ---------------------------------------------------------------------------

def run_olmo2_posttrain_replication(
    out_dir: Path,
    smoke: bool = False,
    seed: int = 42,
    device_str: str = "auto",
    dtype_str: str = "bf16",
    evict_cache: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Stream all 5 OLMo-2-1124-7B stages, compute all transitions + nulls, save atomically."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_c3_olmo2_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[dtype_str]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    n_docs = 16 if smoke else 128
    seq_len = 192
    batch_size = 8
    n_track_neurons = 64 if smoke else 256
    probe_layers = list(PROBE_LAYERS)

    _log(
        f"Starting V5.1 Control C3 (OLMo-2-1124-7B) | smoke={smoke} | n_docs={n_docs}x{seq_len} | "
        f"device={device} | dtype={dtype} | evict_cache={evict_cache}"
    )

    # Build fixed unpadded WikiText-103 token corpus using Stage-1 tokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(OLMO2_STAGES[0].repo_id, revision=OLMO2_STAGES[0].revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    wiki_ids = load_wikitext103_tokens(tok, n_docs=n_docs, seq_len=seq_len, seed=seed)
    pad_id = tok.pad_token_id
    n_pad_tokens = int((wiki_ids == pad_id).sum().item()) if pad_id is not None else 0
    _log(f"Loaded unpadded WikiText-103 corpus: shape={tuple(wiki_ids.shape)}, n_pad_tokens={n_pad_tokens}")

    s1_ref_path = cache_dir / "stage1_ref.pt"
    stage_summaries: Dict[str, Any] = {}
    rng_track = np.random.default_rng(seed)

    # Stream 1 model at a time across the 5 stages
    for stage in OLMO2_STAGES:
        w_path = cache_dir / f"weights_{stage.name}.pt"
        s_json_path = cache_dir / f"stage_{stage.name}.json"

        can_resume = (
            (not force)
            and w_path.exists()
            and s_json_path.exists()
            and (stage.name != "stage1" or s1_ref_path.exists())
        )
        if can_resume:
            _log(f"Resuming cached stage '{stage.name}' from {s_json_path}")
            stage_summaries[stage.name] = json.loads(s_json_path.read_text())
            continue

        model, _ = load_hf_model_and_tokenizer(stage.repo_id, stage.revision, device, dtype)
        adapter = MLPAdapter.from_model(model)

        # Extract probe-layer MLP weights to CPU fp32
        w_probe = extract_mlp_weights_cpu(adapter, probe_layers, dtype=torch.float32)
        torch.save(w_probe, w_path)

        # Capture unpadded WikiText-103 activations on probe layers
        acts = capture_activations_corpus(adapter, wiki_ids, probe_layers, batch_size, device)

        s1_ref = torch.load(s1_ref_path, weights_only=False) if s1_ref_path.exists() else None
        new_s1_ref: Dict[str, Any] = {"tracked_neurons": {}, "top1pct": {}, "f1_top1pct": {}, "etok": {}}

        layer_act_stats: Dict[str, Any] = {}
        for l in probe_layers:
            a_3d = acts[l]
            a_flat = a_3d[:, 1:, :].reshape(-1, adapter.d_mlp)
            q_stats = compute_neuron_f1_and_quantiles(a_flat, top_frac=0.01, q_bulk=0.922)
            etok = compute_etok_stratification(a_3d.to(device), wiki_ids.to(device), top_frac=0.01)

            lex_mask = etok > 0.85
            ctx_mask = etok < 0.70

            k_top = max(1, int(round(0.01 * a_flat.shape[0])))
            if stage.name == "stage1":
                f1_arr = q_stats["f1_top1pct"]
                n_top_half = min(n_track_neurons // 2, adapter.d_mlp)
                top_half = np.argsort(f1_arr)[-n_top_half:]
                rem = np.setdiff1d(np.arange(adapter.d_mlp), top_half)
                rnd_half = rng_track.choice(rem, size=min(n_track_neurons - top_half.size, rem.size), replace=False)
                tracked = np.sort(np.concatenate([top_half, rnd_half]))
                new_s1_ref["tracked_neurons"][l] = tracked
                new_s1_ref["f1_top1pct"][l] = f1_arr
                new_s1_ref["etok"][l] = etok
            else:
                assert s1_ref is not None, "stage1_ref.pt missing before downstream stage"
                tracked = s1_ref["tracked_neurons"][l]

            _, top_idx_t = torch.topk(
                a_flat[:, tracked].abs().to(torch.float32), k=k_top, dim=0, largest=True, sorted=False
            )
            top_idx_np = top_idx_t.cpu().numpy().astype(np.int32)

            if stage.name == "stage1":
                new_s1_ref["top1pct"][l] = top_idx_np
                jacc_all = np.ones(tracked.size, dtype=np.float64)
                etok_ref = etok[tracked]
            else:
                assert s1_ref is not None
                jacc_all = compute_top1pct_jaccard(s1_ref["top1pct"][l], top_idx_np)
                etok_ref = s1_ref["etok"][l][tracked]

            tr_lex = etok_ref > 0.85
            tr_ctx = etok_ref < 0.70

            layer_act_stats[f"L{l}"] = {
                "layer": int(l),
                "d_mlp": int(adapter.d_mlp),
                "f1_top1pct_mean": float(np.mean(q_stats["f1_top1pct"])),
                "f1_top1pct_lexical": float(np.mean(q_stats["f1_top1pct"][lex_mask])) if lex_mask.any() else None,
                "f1_top1pct_contextual": float(np.mean(q_stats["f1_top1pct"][ctx_mask])) if ctx_mask.any() else None,
                "f1_bot92_2pct_mean": float(np.mean(q_stats["f1_bot92_2pct"])),
                "jaccard_stage1_top1pct_mean": float(np.mean(jacc_all)),
                "jaccard_stage1_lexical": float(np.mean(jacc_all[tr_lex])) if tr_lex.any() else None,
                "jaccard_stage1_contextual": float(np.mean(jacc_all[tr_ctx])) if tr_ctx.any() else None,
                "n_lexical": int(lex_mask.sum()),
                "n_contextual": int(ctx_mask.sum()),
            }

        if stage.name == "stage1":
            torch.save(new_s1_ref, s1_ref_path)

        l_list = list(layer_act_stats.values())
        stage_summary = {
            "stage": stage.name,
            "repo_id": stage.repo_id,
            "revision": stage.revision,
            "parent": stage.parent,
            "summary_across_layers": {
                "f1_top1pct_mean": float(np.mean([v["f1_top1pct_mean"] for v in l_list])),
                "f1_top1pct_lexical": _mean_nonnull([v["f1_top1pct_lexical"] for v in l_list]),
                "f1_top1pct_contextual": _mean_nonnull([v["f1_top1pct_contextual"] for v in l_list]),
                "f1_bot92_2pct_mean": float(np.mean([v["f1_bot92_2pct_mean"] for v in l_list])),
                "jaccard_stage1_top1pct_mean": float(np.mean([v["jaccard_stage1_top1pct_mean"] for v in l_list])),
                "jaccard_stage1_lexical": _mean_nonnull([v["jaccard_stage1_lexical"] for v in l_list]),
                "jaccard_stage1_contextual": _mean_nonnull([v["jaccard_stage1_contextual"] for v in l_list]),
            },
            "layers": layer_act_stats,
        }
        atomic_write_json(s_json_path, stage_summary)
        stage_summaries[stage.name] = stage_summary

        release_model(model)
        if evict_cache:
            evict_hf_repo_cache(stage.repo_id)

    # Analyze all 5 transitions in fp32/fp64 from cached probe-layer weights
    s1_ref = torch.load(s1_ref_path, weights_only=False)
    transitions_out: Dict[str, Any] = {}
    for t_idx, (src, dst) in enumerate(OLMO2_TRANSITIONS):
        t_name = f"{src}->{dst}"
        _log(f"Analyzing transition {t_name}...")
        w_src = torch.load(cache_dir / f"weights_{src}.pt", weights_only=False)
        w_dst = torch.load(cache_dir / f"weights_{dst}.pt", weights_only=False)
        transitions_out[t_name] = analyze_transition_probe_layers(
            w_a_probe=w_src,
            w_b_probe=w_dst,
            stage1_f1_by_layer=s1_ref["f1_top1pct"],
            stage1_etok_by_layer=s1_ref["etok"],
            probe_layers=probe_layers,
            top_k_sv=16,
            seed=seed + t_idx * 10007,
            n_null_draws=1,
        )
        del w_src, w_dst

    # Side-by-side exact isotropic random null for OLMo-3-7B transition sizes
    olmo3_nulls = compute_olmo3_reference_isotropic_nulls(
        OLMO3_REFERENCE_TRANSITIONS, n_samples=100_000, seed=seed
    )

    # Evaluate pre-registered C3 replication gates
    d_ang_sft = transitions_out["base->sft"]["summary_across_layers"]["d_ang_geodesic_mean"]
    d_ang_dpo = transitions_out["sft->dpo"]["summary_across_layers"]["d_ang_geodesic_mean"]
    d_ang_rlvr = transitions_out["dpo->rlvr"]["summary_across_layers"]["d_ang_geodesic_mean"]
    rank_stage2 = transitions_out["stage1->base"]["spectral_overall"]["mean_eff_rank_pr"]
    rank_sft = transitions_out["base->sft"]["spectral_overall"]["mean_eff_rank_pr"]
    rank_dpo = transitions_out["sft->dpo"]["spectral_overall"]["mean_eff_rank_pr"]
    rank_rlvr = transitions_out["dpo->rlvr"]["spectral_overall"]["mean_eff_rank_pr"]
    rank_base_rlvr = transitions_out["base->rlvr"]["spectral_overall"]["mean_eff_rank_pr"]
    kurt_rlvr = transitions_out["dpo->rlvr"]["spectral_overall"]["mean_median_excess_kurtosis"]

    gates = {
        "step_size_cliff_sft_over_dpo": float(d_ang_sft / max(d_ang_dpo, 1e-15)),
        "step_size_cliff_sft_over_rlvr": float(d_ang_sft / max(d_ang_rlvr, 1e-15)),
        "rank_compression_stage2_over_dpo": float(rank_stage2 / max(rank_dpo, 1e-15)),
        "rank_compression_stage2_over_rlvr": float(rank_stage2 / max(rank_rlvr, 1e-15)),
        "rank_compression_stage2_over_base_rlvr": float(rank_stage2 / max(rank_base_rlvr, 1e-15)),
        "rank_sft_mean_pr": float(rank_sft),
        "rlvr_median_excess_kurtosis": float(kurt_rlvr),
        "pass_step_size_cliff_gt_10x": bool(
            (d_ang_sft / max(d_ang_dpo, 1e-15) > 10.0) or (d_ang_sft / max(d_ang_rlvr, 1e-15) > 10.0)
        ),
        "pass_rank_compression": bool(rank_rlvr < rank_stage2 and rank_dpo < rank_stage2),
        "pass_delocalized_kurtosis_lt_3": bool(kurt_rlvr < 3.0),
    }

    result = {
        "control": "V5.1-C3",
        "lineage": "OLMo-2-1124-7B",
        "smoke": bool(smoke),
        "seed": int(seed),
        "probe_layers": probe_layers,
        "corpus": {
            "name": "Salesforce/wikitext:wikitext-103-raw-v1:test",
            "n_docs": int(n_docs),
            "seq_len": int(seq_len),
            "n_pad_tokens": int(n_pad_tokens),
        },
        "stages": stage_summaries,
        "transitions": transitions_out,
        "olmo3_reference_isotropic_nulls": olmo3_nulls,
        "gates": gates,
        "elapsed_sec": float(time.time() - t0),
    }

    out_path = out_dir / "v5_1_c3_olmo2_posttrain_replication.json"
    atomic_write_json(out_path, result)
    _log(f"Saved atomic C3 results to {out_path} in {result['elapsed_sec']:.1f}s")

    # Print concise summary table
    for t_name, t_data in transitions_out.items():
        s = t_data["summary_across_layers"]
        sp = t_data["spectral_overall"]
        _log(
            f"  {t_name:14s} | d_ang={s['d_ang_geodesic_mean']:.5f} rad ({s['d_ang_geodesic_mean_deg']:.3f} deg) "
            f"| d_rad={s['d_rad_mean']:.6f} | R_obs={s['R_ang_rad_obs_ratio_of_medians']:.2f} "
            f"| R_null={s['R_ang_rad_isotropic_null_ratio_of_medians']:.2f} "
            f"| R_obs/R_null={s['R_obs_over_R_null_ratio_of_medians']:.2f} "
            f"| PR={sp['mean_eff_rank_pr']:.1f} | kurt={sp['mean_median_excess_kurtosis']:.3f} "
            f"| Pi_loc={s['pi_loc_all']:.4f} | rho={s['spearman_f1_dw2_all']:+.4f}"
        )

    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V5.1 Control C3: OLMo-2-1124-7B Post-Training Lineage Replication + Norm-Matched Isotropic Null"
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_1"),
        help="Output directory for v5_1_c3_olmo2_posttrain_replication.json",
    )
    p.add_argument("--smoke", action="store_true", help="Fast smoke run (16 docs x 192)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--no_evict_cache", action="store_true", help="Disable HF hub cache eviction between stages")
    p.add_argument("--force", action="store_true", help="Recompute even if cached stage files exist")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_olmo2_posttrain_replication(
        out_dir=args.out_dir,
        smoke=args.smoke,
        seed=args.seed,
        device_str=args.device,
        dtype_str=args.dtype,
        evict_cache=not args.no_evict_cache,
        force=args.force,
    )


if __name__ == "__main__":
    main()
