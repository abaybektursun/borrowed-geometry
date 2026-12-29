"""V5.2 E4 Part 2 Add-on: Neuron-Level Model A / Model B bf16 Nulls & Saved Per-Neuron Fisher Arrays.

Closes Audit Gate 2a (Claude Code P0 #2 & Codex P1 naming check) without modifying or
invalidating `v5_2_e4_bf16_null_and_fp32_fisher.py`:
  1. Recomputes the exact pure-fp32 (`allow_tf32=False`) 4-estimator Fisher tensors
     (`F_exact_tok`, `F_true_sampled_tok`, `F_pos_local_diag`, `F_seq_mean`) on BOTH
     WikiText-103 (`128x192`) and E3 clean GSM8K CoT (`64` seqs) importing the exact
     audited functions & seeds from `v5_2_e4_bf16_null_and_fp32_fisher.py`.
  2. Asserts exact reproduction against `v5_2_e4_bf16_null_and_fp32_fisher.json`
     (`|rho_diff| < 1e-4` across all 4 estimators x 4 layers x 2 corpora x 2 transitions).
  3. Saves all per-neuron Fisher arrays (`F_jj_total`, `F_jj_gate`, `F_jj_up`, `F_jj_down`),
     base neuron norms `||W_base,j||^2`, and observed `||DeltaW_j||^2` to a compact `.npz`
     for deterministic offline re-auditing.
  4. Evaluates K=10 neuron-level Model A (global Frobenius-matched bf16-rounded isotropic)
     and Model B (per-neuron norm-matched bf16-rounded isotropic) nulls for BOTH
     `Spearman(F_j, ||DeltaW_j||^2)` and `Pi_loc(F_j, ||DeltaW_j||^2)`, plus within-decile
     base-neuron-norm `||W_base,j||^2`-stratified Spearman and `Spearman(F_j, ||W_base,j||^2)`.
  5. Reports BOTH `SB(mean_layer_r_half)` and `mean(layer_r_SB)` explicitly.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats as scipy_stats

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher import (
    DEFAULT_BISECT_STEPS,
    DEFAULT_MAX_COT_LEN,
    DEFAULT_SEQ_LEN,
    DEFAULT_TOP_FRAC_PI_LOC,
    PART2_MODEL_SPECS,
    PROBE_LAYERS,
    PROJECTIONS,
    build_wikitext_seq_specs,
    classify_dtype_transition,
    collect_provenance,
    compute_f_exact_tok_fp32,
    compute_f_pos_local_diag_fp32,
    compute_f_seq_mean_fp32,
    compute_f_true_sampled_tok_fp32,
    compute_pi_loc,
    compute_spearman_safe,
    configure_checkpointed_eval_mode,
    enforce_fp32_precision,
    evict_hf_repo_cache,
    fit_model_a_global_bf16_null,
    fit_model_b_per_neuron_bf16_null,
    inspect_and_extract_probe_weights_hf,
    load_e3_cot_rollouts,
    load_unpadded_wikitext103_tokens,
    param_fisher_to_neuron_fisher,
    release_model,
    resolve_part2_commit_shas,
    spearman_brown,
    summarize_k_draws,
    validate_and_hash_cot_rollouts_file,
)


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [V5.2-E4-NEURON-NULL] {msg}", flush=True)


def compute_neuron_sq_norms(
    tensors_by_proj: Mapping[str, torch.Tensor],
) -> Dict[str, np.ndarray]:
    """Compute per-neuron squared L2 norms across gate/up rows and down cols in fp64."""
    g2 = tensors_by_proj["gate_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
    u2 = tensors_by_proj["up_proj"].detach().to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
    d2 = tensors_by_proj["down_proj"].detach().to(torch.float64).pow(2).sum(dim=0).cpu().numpy()
    return {
        "gate": g2,
        "up": u2,
        "down": d2,
        "total": g2 + u2 + d2,
    }


def compute_decile_stratified_neuron_spearman(
    f_vals: np.ndarray,
    dw2_vals: np.ndarray,
    w_norm2_vals: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Weighted within-bin Spearman(F_j, ||DeltaW_j||^2) stratified by base neuron norm ||W_base,j||^2 deciles."""
    f = np.asarray(f_vals, dtype=np.float64)
    y = np.asarray(dw2_vals, dtype=np.float64)
    w = np.asarray(w_norm2_vals, dtype=np.float64)
    mask = np.isfinite(f) & np.isfinite(y) & np.isfinite(w)
    f, y, w = f[mask], y[mask], w[mask]
    n = int(f.size)
    if n < max(n_bins * 5, 20):
        return {"weighted_mean_rho": None, "n_valid": n, "n_bins_used": 0, "bins": []}

    order = np.argsort(w, kind="mergesort")
    splits = np.array_split(order, int(n_bins))
    bins_out: List[Dict[str, Any]] = []
    num = 0.0
    den = 0
    for b_idx, idxs in enumerate(splits):
        if idxs.size < 5:
            continue
        sp = compute_spearman_safe(f[idxs], y[idxs])
        rho = sp["rho"]
        if rho is not None and math.isfinite(rho):
            num += float(rho) * int(idxs.size)
            den += int(idxs.size)
            bins_out.append({
                "decile": int(b_idx),
                "n": int(idxs.size),
                "w_norm2_min": float(w[idxs[0]]),
                "w_norm2_max": float(w[idxs[-1]]),
                "rho": float(rho),
            })
    return {
        "weighted_mean_rho": float(num / den) if den > 0 else None,
        "n_valid": n,
        "n_bins_used": len(bins_out),
        "bins": bins_out,
    }


def generate_neuron_level_bf16_nulls(
    w_base: Mapping[int, Mapping[str, torch.Tensor]],
    dw_by_transition: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]],
    probe_layers: Sequence[int],
    k_null: int = 10,
    bisect_steps: int = DEFAULT_BISECT_STEPS,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Generate K=10 neuron-level squared-norm draws for BOTH Model A (global Frobenius bf16)
    and Model B (per-neuron norm-matched bf16) across all transitions and probe layers.

    Stores ONLY compact per-neuron `[d_mlp]` fp64 squared-norm arrays (`10 x 11008 x 8B ~ 0.88 MB`),
    freeing each 45M-parameter matrix immediately after norm reduction.
    """
    compute_dev = device if device is not None else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    layers = [int(l) for l in probe_layers]
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}

    for t_idx, (t_name, dw_layers) in enumerate(dw_by_transition.items()):
        _log(f"Generating neuron-level Model A & Model B bf16 nulls for {t_name} (K={k_null})...")
        out[t_name] = {}
        for l_idx, l in enumerate(layers):
            d_mlp = int(w_base[l]["gate_proj"].shape[0])
            ma_draws = np.zeros((int(k_null), d_mlp), dtype=np.float64)
            mb_draws = np.zeros((int(k_null), d_mlp), dtype=np.float64)
            ma_frob_errs: List[float] = []
            mb_med_errs: List[float] = []

            for p_idx, p_name in enumerate(PROJECTIONS):
                wa_d = w_base[l][p_name].to(compute_dev)
                dw_obs_d = dw_layers[l][p_name].to(compute_dev)
                target_frob = float(torch.linalg.norm(dw_obs_d).item())
                axis = 0 if p_name in ("gate_proj", "up_proj") else 1
                # Neuron-axis vectors for Model B
                if axis == 0:
                    target_neuron_norms = torch.linalg.norm(dw_obs_d.to(torch.float64), dim=1).to(torch.float32)
                else:
                    target_neuron_norms = torch.linalg.norm(dw_obs_d.to(torch.float64), dim=0).to(torch.float32)

                for k in range(int(k_null)):
                    gen_a = torch.Generator(device="cpu").manual_seed(
                        int(seed) + 910001 * (t_idx + 1) + 10007 * (l_idx + 1) + 997 * (p_idx + 1) + 41 * k
                    )
                    z_a = torch.randn(wa_d.shape, generator=gen_a, dtype=torch.float32).to(compute_dev)
                    dw_a, info_a = fit_model_a_global_bf16_null(
                        wa_d, target_frob=target_frob, z=z_a, n_steps=bisect_steps
                    )
                    ma_frob_errs.append(float(info_a["achieved_rel_frob_err"]))
                    if axis == 0:
                        ma_draws[k] += dw_a.to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
                    else:
                        ma_draws[k] += dw_a.to(torch.float64).pow(2).sum(dim=0).cpu().numpy()
                    del z_a, dw_a

                    gen_b = torch.Generator(device="cpu").manual_seed(
                        int(seed) + 970003 * (t_idx + 1) + 10007 * (l_idx + 1) + 997 * (p_idx + 1) + 53 * k
                    )
                    z_b = torch.randn(wa_d.shape, generator=gen_b, dtype=torch.float32).to(compute_dev)
                    dw_b, info_b = fit_model_b_per_neuron_bf16_null(
                        wa_d,
                        target_norms=target_neuron_norms,
                        z=z_b,
                        neuron_axis=axis,  # type: ignore[arg-type]
                        n_steps=bisect_steps,
                    )
                    if axis == 0:
                        mb_draws[k] += dw_b.to(torch.float64).pow(2).sum(dim=1).cpu().numpy()
                    else:
                        mb_draws[k] += dw_b.to(torch.float64).pow(2).sum(dim=0).cpu().numpy()
                    mb_med_errs.append(float(info_b["median_achieved_rel_err"]))
                    del z_b, dw_b

                del wa_d, dw_obs_d, target_neuron_norms
            out[t_name][l] = {
                "model_a_dw2_draws": ma_draws,
                "model_b_dw2_draws": mb_draws,
                "model_a_max_rel_frob_err": float(max(ma_frob_errs)),
                "model_b_max_median_rel_err": float(max(mb_med_errs)),
            }
        if compute_dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def evaluate_neuron_level_with_bf16_nulls(
    neuron_full: Mapping[int, Mapping[str, np.ndarray]],
    neuron_a: Mapping[int, Mapping[str, np.ndarray]],
    neuron_b: Mapping[int, Mapping[str, np.ndarray]],
    w_base_norms: Mapping[int, Mapping[str, np.ndarray]],
    dw_obs_norms_by_trans: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    null_draws_by_trans: Mapping[str, Mapping[int, Mapping[str, Any]]],
    top_frac: float = DEFAULT_TOP_FRAC_PI_LOC,
    n_deciles: int = 10,
) -> Dict[str, Any]:
    """Evaluate observed neuron-level Fisher vs DeltaW^2 against Model A & Model B bf16 nulls
    and base-norm decile stratification, reporting BOTH SB(mean r_half) and mean(SB_l)."""
    layers = sorted(int(l) for l in neuron_full.keys())

    # Split-half reliability with explicit dual summary (fixing Codex naming note)
    r_half_list: List[float] = []
    r_sb_list: List[float] = []
    sh_by_layer: Dict[str, Any] = {}
    for l in layers:
        sp = compute_spearman_safe(neuron_a[l]["F_jj_total"], neuron_b[l]["F_jj_total"])
        rh = float(sp["rho"])
        rsb = float(spearman_brown(rh))
        r_half_list.append(rh)
        r_sb_list.append(rsb)
        sh_by_layer[f"L{l}"] = {"r_half": rh, "r_SB": rsb}

    reliability = {
        "mean_layer_r_half": float(np.mean(r_half_list)),
        "SB_of_mean_layer_r_half": float(spearman_brown(float(np.mean(r_half_list)))),
        "mean_of_layer_r_SB": float(np.mean(r_sb_list)),
        "by_layer": sh_by_layer,
    }

    per_layer: Dict[str, Any] = {}
    for l in layers:
        f_tot = np.asarray(neuron_full[l]["F_jj_total"], dtype=np.float64)
        w2_tot = np.asarray(w_base_norms[l]["total"], dtype=np.float64)
        sp_f_w = compute_spearman_safe(f_tot, w2_tot)

        trans_out: Dict[str, Any] = {}
        for t_name in dw_obs_norms_by_trans:
            dw2_obs = np.asarray(dw_obs_norms_by_trans[t_name][l]["total"], dtype=np.float64)
            obs_sp = compute_spearman_safe(f_tot, dw2_obs)
            obs_pi = compute_pi_loc(f_tot, dw2_obs, top_frac=top_frac)["pi_loc"]
            obs_dec = compute_decile_stratified_neuron_spearman(f_tot, dw2_obs, w2_tot, n_bins=n_deciles)

            ma_draws = null_draws_by_trans[t_name][l]["model_a_dw2_draws"]
            mb_draws = null_draws_by_trans[t_name][l]["model_b_dw2_draws"]

            ma_rhos, ma_pis, ma_decs = [], [], []
            for k in range(ma_draws.shape[0]):
                ma_rhos.append(compute_spearman_safe(f_tot, ma_draws[k])["rho"])
                ma_pis.append(compute_pi_loc(f_tot, ma_draws[k], top_frac=top_frac)["pi_loc"])
                ma_decs.append(
                    compute_decile_stratified_neuron_spearman(f_tot, ma_draws[k], w2_tot, n_bins=n_deciles)[
                        "weighted_mean_rho"
                    ]
                )

            mb_rhos, mb_pis = [], []
            for k in range(mb_draws.shape[0]):
                mb_rhos.append(compute_spearman_safe(f_tot, mb_draws[k])["rho"])
                mb_pis.append(compute_pi_loc(f_tot, mb_draws[k], top_frac=top_frac)["pi_loc"])

            ma_rho_sum = summarize_k_draws(ma_rhos)
            ma_pi_sum = summarize_k_draws(ma_pis)
            ma_dec_sum = summarize_k_draws(ma_decs)
            mb_rho_sum = summarize_k_draws(mb_rhos)
            mb_pi_sum = summarize_k_draws(mb_pis)

            trans_out[t_name] = {
                "obs_spearman_F_vs_dw2": float(obs_sp["rho"]),
                "obs_pi_loc": float(obs_pi),
                "obs_decile_stratified_spearman": obs_dec["weighted_mean_rho"],
                "obs_spearman_W2_vs_dw2": float(compute_spearman_safe(w2_tot, dw2_obs)["rho"]),
                "model_a_null_spearman": ma_rho_sum,
                "model_a_null_pi_loc": ma_pi_sum,
                "model_a_null_decile_stratified_spearman": ma_dec_sum,
                "model_a_null_spearman_W2_vs_dw2": summarize_k_draws(
                    [compute_spearman_safe(w2_tot, ma_draws[k])["rho"] for k in range(ma_draws.shape[0])]
                ),
                "obs_minus_model_a_spearman": float(obs_sp["rho"]) - float(ma_rho_sum["mean"]),
                "obs_minus_model_a_pi_loc": float(obs_pi) - float(ma_pi_sum["mean"]),
                "obs_clears_model_a_max": bool(float(obs_sp["rho"]) > float(ma_rho_sum["max"])),
                "obs_below_model_a_min": bool(float(obs_sp["rho"]) < float(ma_rho_sum["min"])),
                "model_b_null_spearman": mb_rho_sum,
                "model_b_null_pi_loc": mb_pi_sum,
            }

        per_layer[f"L{l}"] = {
            "spearman_F_vs_W_base_norm2": float(sp_f_w["rho"]),
            "transitions": trans_out,
        }

    # Layer macro means (exact draw-by-draw K-summary for macro means too!)
    macro_transitions: Dict[str, Any] = {}
    for t_name in dw_obs_norms_by_trans:
        k_draws = int(null_draws_by_trans[t_name][layers[0]]["model_a_dw2_draws"].shape[0])
        obs_rhos = [per_layer[f"L{l}"]["transitions"][t_name]["obs_spearman_F_vs_dw2"] for l in layers]
        obs_pis = [per_layer[f"L{l}"]["transitions"][t_name]["obs_pi_loc"] for l in layers]
        obs_decs = [per_layer[f"L{l}"]["transitions"][t_name]["obs_decile_stratified_spearman"] for l in layers]

        ma_macro_rhos = []
        ma_macro_pis = []
        ma_macro_decs = []
        mb_macro_rhos = []
        mb_macro_pis = []
        for k in range(k_draws):
            ma_macro_rhos.append(float(np.mean([
                compute_spearman_safe(
                    neuron_full[l]["F_jj_total"],
                    null_draws_by_trans[t_name][l]["model_a_dw2_draws"][k],
                )["rho"]
                for l in layers
            ])))
            ma_macro_pis.append(float(np.mean([
                compute_pi_loc(
                    neuron_full[l]["F_jj_total"],
                    null_draws_by_trans[t_name][l]["model_a_dw2_draws"][k],
                    top_frac=top_frac,
                )["pi_loc"]
                for l in layers
            ])))
            ma_macro_decs.append(float(np.mean([
                compute_decile_stratified_neuron_spearman(
                    neuron_full[l]["F_jj_total"],
                    null_draws_by_trans[t_name][l]["model_a_dw2_draws"][k],
                    w_base_norms[l]["total"],
                    n_bins=n_deciles,
                )["weighted_mean_rho"]
                for l in layers
            ])))
            mb_macro_rhos.append(float(np.mean([
                compute_spearman_safe(
                    neuron_full[l]["F_jj_total"],
                    null_draws_by_trans[t_name][l]["model_b_dw2_draws"][k],
                )["rho"]
                for l in layers
            ])))
            mb_macro_pis.append(float(np.mean([
                compute_pi_loc(
                    neuron_full[l]["F_jj_total"],
                    null_draws_by_trans[t_name][l]["model_b_dw2_draws"][k],
                    top_frac=top_frac,
                )["pi_loc"]
                for l in layers
            ])))

        ma_r_s = summarize_k_draws(ma_macro_rhos)
        ma_p_s = summarize_k_draws(ma_macro_pis)
        ma_d_s = summarize_k_draws(ma_macro_decs)
        obs_r_m = float(np.mean(obs_rhos))
        obs_p_m = float(np.mean(obs_pis))
        obs_d_m = float(np.mean(obs_decs))
        macro_transitions[t_name] = {
            "obs_macro_spearman": obs_r_m,
            "obs_macro_pi_loc": obs_p_m,
            "obs_macro_decile_stratified_spearman": obs_d_m,
            "model_a_null_macro_spearman": ma_r_s,
            "model_a_null_macro_pi_loc": ma_p_s,
            "model_a_null_macro_decile_stratified_spearman": ma_d_s,
            "obs_minus_model_a_macro_spearman": obs_r_m - float(ma_r_s["mean"]),
            "obs_minus_model_a_macro_pi_loc": obs_p_m - float(ma_p_s["mean"]),
            "obs_clears_model_a_max": bool(obs_r_m > float(ma_r_s["max"])),
            "obs_below_model_a_min": bool(obs_r_m < float(ma_r_s["min"])),
            "model_b_null_macro_spearman": summarize_k_draws(mb_macro_rhos),
            "model_b_null_macro_pi_loc": summarize_k_draws(mb_macro_pis),
            "n_layers_obs_gt_model_a_max": int(
                sum(1 for l in layers if per_layer[f"L{l}"]["transitions"][t_name]["obs_clears_model_a_max"])
            ),
            "n_layers_obs_lt_model_a_min": int(
                sum(1 for l in layers if per_layer[f"L{l}"]["transitions"][t_name]["obs_below_model_a_min"])
            ),
        }

    return {
        "split_half_reliability": reliability,
        "mean_spearman_F_vs_W_base_norm2": float(
            np.mean([per_layer[f"L{l}"]["spearman_F_vs_W_base_norm2"] for l in layers])
        ),
        "layer_macro_means": macro_transitions,
        "per_layer": per_layer,
    }


def verify_parity_against_e4_json(
    addon_corpora: Mapping[str, Any],
    e4_json_path: Path,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """Assert exact numerical parity between recomputed neuron correlations and saved E4 JSON."""
    ref = json.loads(e4_json_path.read_text(encoding="utf-8"))
    ref_corpora = ref["part2_c4_hardened"]["corpora"]
    max_rho_diff = 0.0
    max_pi_diff = 0.0
    n_checked = 0
    for corpus_name, c_data in addon_corpora.items():
        for est_name, e_data in c_data["estimators"].items():
            ref_e = ref_corpora[corpus_name]["estimators"][est_name]
            for l_key, l_data in e_data["per_layer"].items():
                ref_l = ref_e["per_layer"][l_key]
                for t_name, t_data in l_data["transitions"].items():
                    ref_t = ref_l["transitions"][t_name]
                    rho_diff = abs(t_data["obs_spearman_F_vs_dw2"] - float(ref_t["neuron_spearman_F_vs_dw2"]["rho"]))
                    pi_diff = abs(t_data["obs_pi_loc"] - float(ref_t["neuron_pi_loc_fisher"]))
                    max_rho_diff = max(max_rho_diff, rho_diff)
                    max_pi_diff = max(max_pi_diff, pi_diff)
                    n_checked += 1
                    assert rho_diff <= tol, (
                        f"Parity failure {corpus_name}/{est_name}/{l_key}/{t_name}: "
                        f"rho_diff={rho_diff:.6e} > {tol}"
                    )
                    assert pi_diff <= tol, (
                        f"Parity failure {corpus_name}/{est_name}/{l_key}/{t_name}: "
                        f"pi_diff={pi_diff:.6e} > {tol}"
                    )
    return {
        "e4_reference_json": str(e4_json_path),
        "n_cells_checked": n_checked,
        "max_abs_rho_diff": float(max_rho_diff),
        "max_abs_pi_diff": float(max_pi_diff),
        "tol": float(tol),
        "all_pass": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V5.2 E4 Part 2 Neuron-Level bf16 Null Add-on")
    parser.add_argument("--out_dir", type=Path, default=Path("studies/clean_neuron_evolution/results/v5_2"))
    parser.add_argument(
        "--cot_rollouts_path",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2/v5_2_e3_clean_cot_rollouts.json"),
    )
    parser.add_argument(
        "--e4_reference_json",
        type=Path,
        default=Path("studies/clean_neuron_evolution/results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json"),
    )
    parser.add_argument("--k_null", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--git_commit", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evict_cache", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    enforce_fp32_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = list(PROBE_LAYERS)
    n_wt_seqs = 16 if args.smoke else 128
    n_cot_seqs = 8 if args.smoke else 64
    k_null = min(int(args.k_null), 2) if args.smoke else int(args.k_null)

    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cot_val = validate_and_hash_cot_rollouts_file(args.cot_rollouts_path, n_cot_seqs=n_cot_seqs, smoke=args.smoke)
    resolved_shas = resolve_part2_commit_shas()
    _log(f"Starting neuron-level bf16 null add-on | device={device} | K={k_null} | script_sha256={script_sha256[:12]}")

    # 1. Extract probe weights & verify BF16->BF16 dtype transitions
    w_base, meta_base = inspect_and_extract_probe_weights_hf(
        PART2_MODEL_SPECS["base"][0], PART2_MODEL_SPECS["base"][1], layers, resolved_sha=resolved_shas["base"]
    )
    w_sft, meta_sft = inspect_and_extract_probe_weights_hf(
        PART2_MODEL_SPECS["sft"][0], PART2_MODEL_SPECS["sft"][1], layers, resolved_sha=resolved_shas["sft"]
    )
    if args.evict_cache:
        evict_hf_repo_cache(PART2_MODEL_SPECS["sft"][0])
    w_rl, meta_rl = inspect_and_extract_probe_weights_hf(
        PART2_MODEL_SPECS["rl_zero"][0], PART2_MODEL_SPECS["rl_zero"][1], layers, resolved_sha=resolved_shas["rl_zero"]
    )
    if args.evict_cache:
        evict_hf_repo_cache(PART2_MODEL_SPECS["rl_zero"][0])

    dw_by_transition = {
        "base_to_think_sft": {l: {p: w_sft[l][p] - w_base[l][p] for p in PROJECTIONS} for l in layers},
        "base_to_rl_zero_math": {l: {p: w_rl[l][p] - w_base[l][p] for p in PROJECTIONS} for l in layers},
    }
    dtype_audits = {
        "base_to_think_sft": classify_dtype_transition(meta_base["native_dtype"], meta_sft["native_dtype"]),
        "base_to_rl_zero_math": classify_dtype_transition(meta_base["native_dtype"], meta_rl["native_dtype"]),
    }
    for t_name, da in dtype_audits.items():
        assert da["bf16_forensics_applicable"], f"Expected BF16->BF16 for {t_name}, got {da}"
    del w_sft, w_rl

    w_base_norms = {l: compute_neuron_sq_norms(w_base[l]) for l in layers}
    dw_obs_norms_by_trans = {
        t_name: {l: compute_neuron_sq_norms(dw_layers[l]) for l in layers}
        for t_name, dw_layers in dw_by_transition.items()
    }

    # 2. Generate K=10 neuron-level Model A & Model B bf16 nulls BEFORE loading 29.2 GB fp32 model
    null_draws_by_trans = generate_neuron_level_bf16_nulls(
        w_base=w_base,
        dw_by_transition=dw_by_transition,
        probe_layers=layers,
        k_null=k_null,
        bisect_steps=DEFAULT_BISECT_STEPS,
        seed=args.seed,
        device=device,
    )
    del w_base, dw_by_transition
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Prepare corpora (exact same loaders & seeds as E4 Part 2)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(PART2_MODEL_SPECS["base"][0], revision=resolved_shas["base"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    wt_tokens, wt_pad = load_unpadded_wikitext103_tokens(
        tokenizer, n_docs=n_wt_seqs, seq_len=DEFAULT_SEQ_LEN, seed=args.seed
    )
    wt_specs = build_wikitext_seq_specs(wt_tokens)
    cot_specs, cot_meta = load_e3_cot_rollouts(
        args.cot_rollouts_path,
        tokenizer=tokenizer,
        n_seqs=n_cot_seqs,
        max_cot_len=DEFAULT_MAX_COT_LEN,
        require_full_count=not args.smoke,
        require_non_smoke=not args.smoke,
    )

    corpora_queue = [
        ("wikitext", wt_specs, {"n_seqs": len(wt_specs), "seq_len": DEFAULT_SEQ_LEN, "pad_count": wt_pad}),
        ("gsm8k_cot", cot_specs, cot_meta),
    ]

    # 4. Load Olmo-3-1025-7B in pure fp32 with non-reentrant activation checkpointing
    _log(f"Loading {PART2_MODEL_SPECS['base'][0]} @ {resolved_shas['base'][:10]} in pure fp32...")
    model = AutoModelForCausalLM.from_pretrained(
        PART2_MODEL_SPECS["base"][0],
        revision=resolved_shas["base"],
        torch_dtype=torch.float32,
        device_map=None,
    )
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    adapter = MLPAdapter.from_model(model)
    configure_checkpointed_eval_mode(model, adapter)

    npz_arrays: Dict[str, np.ndarray] = {}
    for l in layers:
        npz_arrays[f"w_base_norm2_L{l}_total"] = w_base_norms[l]["total"]
        for t_name in dw_obs_norms_by_trans:
            npz_arrays[f"dw_obs_norm2_{t_name}_L{l}_total"] = dw_obs_norms_by_trans[t_name][l]["total"]
            npz_arrays[f"dw_model_a_norm2_{t_name}_L{l}_total"] = null_draws_by_trans[t_name][l]["model_a_dw2_draws"]
            npz_arrays[f"dw_model_b_norm2_{t_name}_L{l}_total"] = null_draws_by_trans[t_name][l]["model_b_dw2_draws"]

    corpora_out: Dict[str, Any] = {}
    try:
        for c_idx, (corpus_name, seq_specs, corpus_meta) in enumerate(corpora_queue):
            _log(f"=== Corpus: {corpus_name} ({len(seq_specs)} seqs) ===")
            c_seed = args.seed + c_idx * 10000
            est_results: Dict[str, Any] = {}

            est_specs = [
                ("F_seq_mean", lambda: compute_f_seq_mean_fp32(model, adapter, seq_specs, layers, device=device, capture_act_stats=False)),
                ("F_exact_tok", lambda: compute_f_exact_tok_fp32(model, adapter, seq_specs, layers, device=device, positions_per_seq=2, seed=c_seed + 1)),
                ("F_true_sampled_tok", lambda: compute_f_true_sampled_tok_fp32(model, adapter, seq_specs, layers, device=device, positions_per_seq=1, seed=c_seed + 2)),
                ("F_pos_local_diag", lambda: compute_f_pos_local_diag_fp32(model, adapter, seq_specs, layers, device=device)),
            ]

            for est_name, fn in est_specs:
                res = fn()
                est_halves = res[0]
                est_meta = res[-1]
                nf = param_fisher_to_neuron_fisher(est_halves["full"])
                na = param_fisher_to_neuron_fisher(est_halves["half_A"])
                nb = param_fisher_to_neuron_fisher(est_halves["half_B"])
                del est_halves
                gc.collect()

                for l in layers:
                    for fk in ("F_jj_total", "F_jj_gate", "F_jj_up", "F_jj_down"):
                        npz_arrays[f"{corpus_name}__{est_name}__L{l}__full__{fk}"] = nf[l][fk]
                    npz_arrays[f"{corpus_name}__{est_name}__L{l}__half_A__F_jj_total"] = na[l]["F_jj_total"]
                    npz_arrays[f"{corpus_name}__{est_name}__L{l}__half_B__F_jj_total"] = nb[l]["F_jj_total"]

                ev = evaluate_neuron_level_with_bf16_nulls(
                    neuron_full=nf,
                    neuron_a=na,
                    neuron_b=nb,
                    w_base_norms=w_base_norms,
                    dw_obs_norms_by_trans=dw_obs_norms_by_trans,
                    null_draws_by_trans=null_draws_by_trans,
                )
                ev["meta"] = est_meta
                est_results[est_name] = ev

                rl_m = ev["layer_macro_means"]["base_to_rl_zero_math"]
                sft_m = ev["layer_macro_means"]["base_to_think_sft"]
                _log(
                    f"  [{corpus_name}/{est_name}] "
                    f"SFT obs={sft_m['obs_macro_spearman']:+.4f} vs ModelA={sft_m['model_a_null_macro_spearman']['mean']:+.4f} "
                    f"(dec={sft_m['obs_macro_decile_stratified_spearman']:+.4f}) | "
                    f"RL obs={rl_m['obs_macro_spearman']:+.4f} vs ModelA={rl_m['model_a_null_macro_spearman']['mean']:+.4f} "
                    f"[{rl_m['model_a_null_macro_spearman']['min']:+.4f},{rl_m['model_a_null_macro_spearman']['max']:+.4f}] "
                    f"(dec={rl_m['obs_macro_decile_stratified_spearman']:+.4f} vs ModelA_dec={rl_m['model_a_null_macro_decile_stratified_spearman']['mean']:+.4f})"
                )

            corpora_out[corpus_name] = {
                "corpus": corpus_name,
                "corpus_meta": corpus_meta,
                "estimators": est_results,
            }
    finally:
        release_model(model)

    # 5. Parity verification against v5_2_e4_bf16_null_and_fp32_fisher.json (non-smoke)
    parity_report: Optional[Dict[str, Any]] = None
    if (not args.smoke) and args.e4_reference_json.exists():
        parity_report = verify_parity_against_e4_json(corpora_out, args.e4_reference_json, tol=1e-4)
        _log(
            f"Parity gate PASSED ({parity_report['n_cells_checked']} cells, "
            f"max|rho_diff|={parity_report['max_abs_rho_diff']:.2e}, max|pi_diff|={parity_report['max_abs_pi_diff']:.2e})"
        )

    # 6. Save compact per-neuron NPZ + JSON
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / "v5_2_e4_neuron_fisher_arrays.npz"
    np.savez_compressed(npz_path, **npz_arrays)
    npz_sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()

    prov = collect_provenance()
    if args.git_commit:
        prov["git_commit_explicit"] = args.git_commit
    prov["script_path"] = "studies/clean_neuron_evolution/v5_physics/v5_2_e4_neuron_null_addon.py"
    prov["script_sha256"] = script_sha256

    payload = {
        "experiment": "v5_2_e4_neuron_level_bf16_null_addon",
        "provenance": prov,
        "models_provenance": {"base": meta_base, "sft": meta_sft, "rl_zero": meta_rl},
        "transition_dtype_audits": dtype_audits,
        "cot_validation": cot_val,
        "config": {
            "probe_layers": layers,
            "k_null": k_null,
            "bisect_steps": DEFAULT_BISECT_STEPS,
            "n_wt_seqs": n_wt_seqs,
            "n_cot_seqs": n_cot_seqs,
            "max_cot_len": DEFAULT_MAX_COT_LEN,
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "precision": "fp32_no_tf32_fp64_accum",
        },
        "parity_vs_e4_json": parity_report,
        "neuron_arrays_npz": {
            "path": str(npz_path),
            "sha256": npz_sha256,
            "n_arrays": len(npz_arrays),
        },
        "corpora": corpora_out,
        "elapsed_sec": float(time.time() - t0),
    }
    out_json = args.out_dir / "v5_2_e4_neuron_level_bf16_null.json"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log(f"Saved {out_json} & {npz_path} (sha256={npz_sha256[:12]}) in {payload['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
