"""Generate 4 publication-grade 300-DPI figures directly from verified Wave-3 Frontier JSONs.

Figures written to `studies/wave3_frontier/figures/`:
  1. `fig1_rosetta_moe_scaling_and_inversion.png` — Track A MoE sparsity scaling, code/math rescue, & MoE prose-hub collapse.
  2. `fig2_plato_basis_dual_family_and_fvu.png`  — Track B Llama L16 + Gemma-2 L10 Pareto curves, Two-Site Law, & depth profile.
  3. `fig3_jlens_inversion_and_remedies.png`     — Track B Theorem 1 J-Lens inversion, pure-noise FGSM proof, & unsup_jlens/Q_resid remedies.
  4. `fig4_workspace_dissociation_jkl.png`       — Track C exact J_KL / Global Fisher / Murphy-Brostow high-rank sweep (rescale == 1.0).

All numbers are loaded strictly from disk artifacts (`results/wave3_frontier/`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_RED = "#DC2626"
C_GRAY = "#5C6470"
C_DARK = "#1F2937"


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 8.0,
            "legend.framealpha": 0.94,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_all_track_b_cells(root: Path) -> dict[str, dict[str, Any]]:
    cells: dict[str, dict[str, Any]] = {}
    for d in sorted(root.glob("plato_basis_v2_*")):
        sp = d / "plato_basis_v2_summary.json"
        if not sp.exists():
            continue
        data = _load_json(sp)
        for cid, cdata in data.get("cells", {}).items():
            cells[f"{cdata['model_family']}_{cid}"] = cdata
    return cells


def _pick_layer_pair(reg_dict: dict[str, Any], prefer_index: int = -1) -> tuple[str, dict[str, Any]]:
    lps = reg_dict["layer_pairs"]
    keys = sorted(lps.keys())
    k = keys[prefer_index]
    return k, lps[k]


def make_fig1_rosetta(root: Path, out_dir: Path) -> Path | None:
    sp = root / "rosetta_v2" / "rosetta_v2_summary.json"
    if not sp.exists():
        return None
    data = _load_json(sp)
    targets = data.get("targets", {})
    if not targets:
        return None

    ordered_tgts = sorted(targets.keys(), key=lambda t: (int(targets[t].get("num_experts", 1)), t))
    short_names = [
        "Qwen2.5-7B\n(Dense, E=1)" if "Qwen2.5" in t
        else ("OLMoE-1B-7B\n(MoE, E=64)" if "OLMoE" in t else "Qwen3-30B-A3B\n(MoE, E=128)")
        for t in ordered_tgts
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    fig.suptitle(
        "Track A (ROSETTA-ATLAS v2): Zero-Corpus Dense → Sparse MoE Neuron Porting & Prose-Hub Rescue",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )

    # --- Panel A: MoE Sparsity Scaling Law (L20 -> late layer, mixed_60_20_20) ---
    ax = axes[0]
    methods_plot = [
        ("oracle_b_native", "Oracle B (50/50)", C_PURPLE, "D", "-."),
        ("rosetta_z_standardized", "ROSETTA-z (L20→late)", C_GREEN, "s", "-"),
        ("rosetta_atlas_k8", "ROSETTA-k8 (L20→late)", C_BLUE, "o", "-"),
        ("dravid_neutral_corr", "Dravid Neutral Corr", C_ORANGE, "^", "--"),
        ("shuffled_r", "Shuffled R (null)", C_GRAY, "x", ":"),
    ]
    x = np.arange(len(ordered_tgts))
    for mkey, mlabel, col, mk, ls in methods_plot:
        ys = []
        for t in ordered_tgts:
            reg_d = targets[t]["regimes"]["mixed_60_20_20"]
            _, lp = _pick_layer_pair(reg_d, prefer_index=-1)
            ys.append(float(lp["methods"][mkey]["median_coalition_top5_auroc"]))
        ax.plot(x, ys, label=mlabel, color=col, marker=mk, linestyle=ls, linewidth=2.2, markersize=7)
        for xi, yi in zip(x, ys):
            if mkey == "rosetta_z_standardized":
                if xi == 0:
                    ax.annotate(f"{yi:.3f}", (xi + 0.14, yi - 0.015), ha="left", fontsize=7.9, color=col, fontweight="bold")
                elif xi == 1:
                    ax.annotate(f"{yi:.3f}", (xi, yi - 0.048), ha="center", fontsize=8.0, color=col, fontweight="bold")
                else:
                    ax.annotate(f"{yi:.3f}", (xi, yi + 0.032), ha="center", fontsize=8.0, color=col, fontweight="bold")
            elif mkey == "rosetta_atlas_k8":
                dy = -0.045 if xi == 2 else 0.034
                ax.annotate(f"{yi:.3f}", (xi, yi + dy), ha="center", fontsize=8.0, color=col, fontweight="bold")
            elif mkey == "dravid_neutral_corr":
                dx = 0.14 if xi == 0 else 0.0
                dy = -0.012 if xi == 0 else -0.048
                ha = "left" if xi == 0 else "center"
                ax.annotate(f"{yi:.3f}", (xi + dx, yi + dy), ha=ha, fontsize=7.6, color=col, fontweight="bold")
    ax.axhline(0.50, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(0.36, 1.07)
    ax.set_ylabel("Median Top-5 Coalition AUROC (72 anchors, 24 concepts)")
    ax.set_title("A. MoE Sparsity Scaling Law (mixed_60_20_20)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    # --- Panel B: Code/Math 5-Concept Inversion Rescue on Qwen3-30B-A3B L20->L30 ---
    ax = axes[1]
    focus_t = "Qwen/Qwen3-30B-A3B"
    t_reg = targets[focus_t]["regimes"]
    cm_concepts = ["python_code", "math_equations", "json_objects", "sql_queries", "html_markup"]
    cm_labels = ["Python", "Math", "JSON", "SQL", "HTML"]
    _, lp_p = _pick_layer_pair(t_reg["prose_only"], prefer_index=-1)
    _, lp_m = _pick_layer_pair(t_reg["mixed_60_20_20"], prefer_index=-1)
    p_k8 = [float(lp_p["methods"]["rosetta_atlas_k8"]["per_concept_coalition_auroc"][c]) for c in cm_concepts]
    m_k8 = [float(lp_m["methods"]["rosetta_atlas_k8"]["per_concept_coalition_auroc"][c]) for c in cm_concepts]
    m_z = [float(lp_m["methods"]["rosetta_z_standardized"]["per_concept_coalition_auroc"][c]) for c in cm_concepts]
    xb = np.arange(len(cm_concepts))
    w = 0.26
    b1 = ax.bar(xb - w, p_k8, width=w, color=C_ORANGE, alpha=0.90, label="prose_only (ROSETTA-k8)")
    b2 = ax.bar(xb, m_k8, width=w, color=C_BLUE, alpha=0.92, label="mixed_60/20/20 (ROSETTA-k8)")
    b3 = ax.bar(xb + w, m_z, width=w, color=C_GREEN, alpha=0.92, label="mixed_60/20/20 (ROSETTA-z)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.axhline(0.50, color=C_RED, linestyle="--", linewidth=1.1, label="Chance / Inversion (0.50)")
    ax.set_xticks(xb)
    ax.set_xticklabels(cm_labels)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Concept Coalition AUROC (held-out B_eval)")
    ax.set_title("B. Code/Math Rescue (Qwen3-30B-A3B L20→L30)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)

    # --- Panel C: Mechanism Proof — Prose-Hub Routing Collapse & Expert Hit Rate (128E Qwen3 + 64E OLMoE) ---
    ax = axes[2]
    _, ol_p = _pick_layer_pair(targets["allenai/OLMoE-1B-7B-0924"]["regimes"]["prose_only"], prefer_index=0)
    _, ol_m = _pick_layer_pair(targets["allenai/OLMoE-1B-7B-0924"]["regimes"]["mixed_60_20_20"], prefer_index=0)
    _, q3_p24 = _pick_layer_pair(t_reg["prose_only"], prefer_index=0)
    _, q3_m24 = _pick_layer_pair(t_reg["mixed_60_20_20"], prefer_index=0)

    groups = [
        "Qwen3 L24\nCM5 Prose-Hub%",
        "Qwen3 L30\nCM5 Prose-Hub%",
        "Qwen3 L30\nTop1-in-Top8%",
        "OLMoE L8\nTop1-in-Top8%",
    ]
    vals_prose = [
        100.0 * float(q3_p24["methods"]["rosetta_atlas_k8"]["code_math_5_subset"]["mean_frac_ported_in_prose_hub_experts"]),
        100.0 * float(lp_p["methods"]["rosetta_atlas_k8"]["code_math_5_subset"]["mean_frac_ported_in_prose_hub_experts"]),
        100.0 * float(lp_p["methods"]["rosetta_z_standardized"]["moe_expert_overlap"]["top1_in_oracle_top8_rate"]),
        100.0 * float(ol_p["methods"]["rosetta_z_standardized"]["moe_expert_overlap"]["top1_in_oracle_top8_rate"]),
    ]
    vals_mixed = [
        100.0 * float(q3_m24["methods"]["rosetta_atlas_k8"]["code_math_5_subset"]["mean_frac_ported_in_prose_hub_experts"]),
        100.0 * float(lp_m["methods"]["rosetta_atlas_k8"]["code_math_5_subset"]["mean_frac_ported_in_prose_hub_experts"]),
        100.0 * float(lp_m["methods"]["rosetta_z_standardized"]["moe_expert_overlap"]["top1_in_oracle_top8_rate"]),
        100.0 * float(ol_m["methods"]["rosetta_z_standardized"]["moe_expert_overlap"]["top1_in_oracle_top8_rate"]),
    ]
    vals_shuf = [
        100.0 * float(q3_m24["methods"]["shuffled_r"]["code_math_5_subset"]["mean_frac_ported_in_prose_hub_experts"]),
        100.0 * float(lp_m["methods"]["shuffled_r"]["code_math_5_subset"]["mean_frac_ported_in_prose_hub_experts"]),
        100.0 * float(lp_m["methods"]["shuffled_r"]["moe_expert_overlap"]["top1_in_oracle_top8_rate"]),
        100.0 * float(ol_m["methods"]["shuffled_r"]["moe_expert_overlap"]["top1_in_oracle_top8_rate"]),
    ]
    xc = np.arange(len(groups))
    wc = 0.25
    c1 = ax.bar(xc - wc, vals_prose, width=wc, color=C_ORANGE, alpha=0.90, label="prose_only")
    c2 = ax.bar(xc, vals_mixed, width=wc, color=C_GREEN, alpha=0.92, label="mixed_60/20/20")
    c3 = ax.bar(xc + wc, vals_shuf, width=wc, color=C_GRAY, alpha=0.75, label="Shuffled R (null)")
    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.axvline(1.5, color="#9CA3AF", linestyle="--", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(groups, fontsize=8.0)
    ax.set_ylim(0.0, 112.0)
    ax.set_ylabel("Percentage of Ported Anchors (%)")
    ax.set_title("C. Mechanism: Prose-Hub Drop (83%→0%) & Expert Hit")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.14, wspace=0.25)
    out_path = out_dir / "fig1_rosetta_moe_scaling_and_inversion.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 1] Saved {out_path}")
    return out_path


def make_fig2_plato_basis_pareto(root: Path, out_dir: Path) -> Path | None:
    cells = _load_all_track_b_cells(root)
    if not cells:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=300)
    fig.suptitle(
        "Track B (PLATO-BASIS-TEST v2): Dual-Family Two-Site Law (Llama-3.1-8B & Gemma-2-9B, in_dist_cf)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Llama-3.1-8B L16 mlp_out (in_dist_cf, Blind |Δc|) — 8x vs 32x
    ax = axes[0, 0]
    c8 = cells["llama_L16_in_dist_cf_mlp_out_8x"]
    c32 = cells["llama_L16_in_dist_cf_mlp_out_32x"]
    ks = sorted(int(k) for k in c8["k_grid"])
    kk = [f"k{k}" for k in ks]
    ax.plot(ks, [c8["bases"]["swiglu_mlp"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk],
            color=C_BLUE, marker="o", linewidth=2.3, label="Native SwiGLU (14k)")
    ax.plot(ks, [c32["bases"]["llama_scope_sae"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk],
            color=C_GREEN, marker="^", linewidth=2.1, label=f"Llama-Scope 32x (131k, FVU={c32['sae_diagnostics']['clean']['fvu']:.2f})")
    ax.plot(ks, [c8["bases"]["llama_scope_sae"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk],
            color=C_ORANGE, marker="s", linewidth=2.0, label=f"Llama-Scope 8x (32k, FVU={c8['sae_diagnostics']['clean']['fvu']:.2f})")
    ax.plot(ks, [c8["bases"]["w_down_svd"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk],
            color=C_PURPLE, marker="v", linestyle="--", linewidth=1.7, label="W_down SVD (4k)")
    ax.plot(ks, [c8["bases"]["swiglu_mlp"]["matched_k"]["blind"][k]["q_resid_d_norm_matched"]["delta_lp0_vs_perturbed"] for k in kk],
            color=C_GRAY, marker="x", linestyle=":", linewidth=1.7, label="Q_resid Null (matched norm)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(-0.02, 0.92)
    ax.set_xlabel("Sparse Budget k (atoms)")
    ax.set_ylabel("Causal Log-Prob Recovery Δlp0 (nats)")
    ax.set_title("A. Llama-3.1-8B Peak MLP Site (L16 mlp_out, in_dist_cf)")
    ax.legend(loc="center right", fontsize=7.6, frameon=True)

    # Panel B: Gemma-2-9B Peak MLP Site (L10 mlp_out, in_dist_cf, Blind |Δc|)
    ax = axes[0, 1]
    cg = cells["gemma2_L10_in_dist_cf_mlp_out_16k"]
    ks_g = sorted(int(k) for k in cg["k_grid"])
    kk_g = [f"k{k}" for k in ks_g]
    ax.plot(ks_g, [cg["bases"]["geglu_mlp_exact_prenorm"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk_g],
            color=C_BLUE, marker="o", linewidth=2.3, label="Native GeGLU (exact pre-norm, 14k)")
    ax.plot(ks_g, [cg["bases"]["geglu_mlp_postnorm_lin"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk_g],
            color=C_SKY, marker="D", linestyle="-.", linewidth=1.9, label="Native GeGLU (linearized post-norm)")
    ax.plot(ks_g, [cg["bases"]["gemma_scope_sae"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk_g],
            color=C_ORANGE, marker="s", linewidth=2.1, label=f"Gemma-Scope 16k (FVU={cg['sae_diagnostics']['clean']['fvu']:.2f})")
    ax.plot(ks_g, [cg["bases"]["w_down_svd"]["matched_k"]["blind"][k]["native"]["delta_lp0_vs_perturbed"] for k in kk_g],
            color=C_PURPLE, marker="v", linestyle="--", linewidth=1.7, label="W_down SVD (3.6k)")
    ax.plot(ks_g, [cg["bases"]["geglu_mlp_exact_prenorm"]["matched_k"]["blind"][k]["q_resid_d_norm_matched"]["delta_lp0_vs_perturbed"] for k in kk_g],
            color=C_GRAY, marker="x", linestyle=":", linewidth=1.7, label="Q_resid Null (matched norm)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks_g)
    ax.set_xticklabels([str(k) for k in ks_g])
    ax.set_ylim(-0.02, 0.56)
    ax.set_xlabel("Sparse Budget k (atoms)")
    ax.set_ylabel("Causal Log-Prob Recovery Δlp0 (nats)")
    ax.set_title("B. Gemma-2-9B Peak MLP Site (L10 mlp_out, in_dist_cf)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel C: Two-Site Law Summary — mlp_out (MLP wins!) vs resid_post (SAE wins!)
    ax = axes[1, 0]
    site_bars = [
        ("Llama L16\nmlp_out (32x)", "llama_L16_in_dist_cf_mlp_out_32x", "swiglu_mlp", "llama_scope_sae", "w_down_svd"),
        ("Gemma L10\nmlp_out (16k)", "gemma2_L10_in_dist_cf_mlp_out_16k", "geglu_mlp_exact_prenorm", "gemma_scope_sae", "w_down_svd"),
        ("Llama L16\nresid_post (32x)", "llama_L16_in_dist_cf_resid_post_32x", "swiglu_mlp", "llama_scope_sae", "w_down_svd_resid"),
        ("Gemma L20\nresid_post (131k)", "gemma2_L20_in_dist_cf_resid_post_131k", "geglu_mlp_exact_prenorm", "gemma_scope_sae", "w_down_svd_resid"),
    ]
    lbls_c, v_mlp, v_sae, v_svd = [], [], [], []
    for lbl, cid, mk, sk, svk in site_bars:
        c = cells[cid]
        lbls_c.append(lbl)
        v_mlp.append(float(c["bases"][mk]["matched_k"]["blind"]["k64"]["basis_adv_qresid_matched_dlp0"]))
        v_sae.append(float(c["bases"][sk]["matched_k"]["blind"]["k64"]["basis_adv_qresid_matched_dlp0"]))
        v_svd.append(float(c["bases"][svk]["matched_k"]["blind"]["k64"]["basis_adv_qresid_matched_dlp0"]))
    xc = np.arange(len(lbls_c))
    w = 0.26
    b1 = ax.bar(xc - w, v_mlp, width=w, color=C_BLUE, label="Native MLP Adv (vs Q_resid)")
    b2 = ax.bar(xc, v_sae, width=w, color=C_ORANGE, label="Official SAE Adv (vs Q_resid)")
    b3 = ax.bar(xc + w, v_svd, width=w, color=C_PURPLE, label="W_down SVD Adv (vs Q_resid)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.12 if h >= 0 else -0.14
            ax.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.2f}", ha="center", va=va, fontsize=7.4, fontweight="bold")
    ax.axvline(1.5, color="#9CA3AF", linestyle="--", linewidth=1.1)
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(lbls_c, fontsize=8.3)
    ax.set_ylim(-1.1, 10.2)
    ax.set_ylabel("Blind k=64 Advantage over Q_resid Null (nats)")
    ax.set_title("C. Two-Site Law: Neurons Win mlp_out, SAEs Win resid_post")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel D: Multi-Layer Depth Profile (in_dist_cf, mlp_out)
    ax = axes[1, 1]
    depth_specs = [
        ("Llama L12", "llama_L12_in_dist_cf_mlp_out_8x", "swiglu_mlp", "llama_scope_sae"),
        ("Llama L16", "llama_L16_in_dist_cf_mlp_out_8x", "swiglu_mlp", "llama_scope_sae"),
        ("Llama L20", "llama_L20_in_dist_cf_mlp_out_8x", "swiglu_mlp", "llama_scope_sae"),
        ("Gemma L10", "gemma2_L10_in_dist_cf_mlp_out_16k", "geglu_mlp_exact_prenorm", "gemma_scope_sae"),
        ("Gemma L20", "gemma2_L20_in_dist_cf_mlp_out_16k", "geglu_mlp_exact_prenorm", "gemma_scope_sae"),
        ("Gemma L30", "gemma2_L30_in_dist_cf_mlp_out_16k", "geglu_mlp_exact_prenorm", "gemma_scope_sae"),
    ]
    d_lbls, d_mlp_adv, d_sae_adv, d_svd_adv = [], [], [], []
    for lbl, cid, mkey, skey in depth_specs:
        c = cells[cid]
        d_lbls.append(lbl)
        d_mlp_adv.append(float(c["bases"][mkey]["matched_k"]["blind"]["k64"]["basis_adv_qresid_matched_dlp0"]))
        d_sae_adv.append(float(c["bases"][skey]["matched_k"]["blind"]["k64"]["basis_adv_qresid_matched_dlp0"]))
        d_svd_adv.append(float(c["bases"]["w_down_svd"]["matched_k"]["blind"]["k64"]["basis_adv_qresid_matched_dlp0"]))
    xd = np.arange(len(d_lbls))
    w = 0.26
    ax.bar(xd - w, d_mlp_adv, width=w, color=C_BLUE, label="Native MLP Adv (vs Q_resid)")
    ax.bar(xd, d_sae_adv, width=w, color=C_ORANGE, label="Official SAE Adv (vs Q_resid)")
    ax.bar(xd + w, d_svd_adv, width=w, color=C_PURPLE, label="W_down SVD Adv (vs Q_resid)")
    ax.axvline(2.5, color="#9CA3AF", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls)
    ax.set_ylim(-0.10, 0.74)
    ax.set_ylabel("Blind k=64 Advantage over Q_resid Null (nats)")
    ax.set_title("D. Multi-Layer Replication Across Depth (mlp_out, in_dist_cf)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.07, hspace=0.30, wspace=0.22)
    out_path = out_dir / "fig2_plato_basis_dual_family_and_fvu.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 2] Saved {out_path}")
    return out_path


def make_fig3_jlens_theorem(root: Path, out_dir: Path) -> Path | None:
    cells = _load_all_track_b_cells(root)
    if not cells:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)
    fig.suptitle(
        "Track B (Theorem 1 Proof): Supervised J-Lens Sparsity Inversion, Pure-Noise FGSM Proof & Remedies",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Supervised J-Lens (k=64) Native vs Q2Pi vs Q_resid vs PURE NOISE (0% signal!)
    ax = axes[0]
    panel_a_specs = [
        ("Llama L16\nSwiGLU", "llama_L16_in_dist_cf_mlp_out_8x", "swiglu_mlp"),
        ("Llama L16\nSAE-8x M", "llama_L16_in_dist_cf_mlp_out_8x", "llama_scope_sae"),
        ("Llama L16\nSAE-32x M", "llama_L16_in_dist_cf_mlp_out_32x", "llama_scope_sae"),
        ("Gemma L10\nGeGLU", "gemma2_L10_in_dist_cf_mlp_out_16k", "geglu_mlp_exact_prenorm"),
        ("Gemma L10\nSAE-16k M", "gemma2_L10_in_dist_cf_mlp_out_16k", "gemma_scope_sae"),
        ("Gemma L20\nSAE-131k\n(L0=30)", "gemma2_L20_in_dist_cf_mlp_out_131k_average_l0_41", "gemma_scope_sae"),
    ]
    lbls, v_nat, v_q2, v_qr, v_pn = [], [], [], [], []
    for lbl, cid, bkey in panel_a_specs:
        c = cells[cid]
        e = c["bases"][bkey]["matched_k"]["jlens_signed"]["k64"]
        pn = c["bases"][bkey]["pure_noise"]["jlens_signed"]["k64"]
        lbls.append(lbl)
        v_nat.append(float(e["native"]["delta_lp0_vs_perturbed"]))
        v_q2.append(float(e["q2pi_D_norm_matched"]["delta_lp0_vs_perturbed"]))
        v_qr.append(float(e["q_resid_d_norm_matched"]["delta_lp0_vs_perturbed"]))
        v_pn.append(float(pn["norm_matched"]["delta_lp0_vs_perturbed"]))
    xa = np.arange(len(lbls))
    w = 0.20
    ax.bar(xa - 1.5 * w, v_nat, width=w, color=C_BLUE, label="Native Basis")
    ax.bar(xa - 0.5 * w, v_q2, width=w, color=C_ORANGE, label="Q2Pi Null (matched)")
    ax.bar(xa + 0.5 * w, v_qr, width=w, color=C_GREEN, label="Q_resid Null (matched)")
    ax.bar(xa + 1.5 * w, v_pn, width=w, color=C_RED, hatch="//", edgecolor="white", label="PURE NOISE ε~N(0,I)!")
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylim(0.0, 2.25)
    ax.set_ylabel("Supervised J-Lens Δlp0 at k=64 (nats)")
    ax.set_title("A. J-Lens Inversion & Pure-Noise FGSM Proof")
    ax.legend(loc="upper right", ncol=2, fontsize=7.2, frameon=True)

    # Panel B: Selector Comparison of Basis Advantage (Native - Q2Pi_matched) across SAEs & MLPs
    ax = axes[1]
    sel_order = [("blind", "Blind |Δc|"), ("unsup_jlens", "Unsup J-Lens\n(J_top16)"), ("jlens_signed", "Supervised\nJ-Lens")]
    sel_targets = [
        ("Llama L16 SwiGLU", "llama_L16_in_dist_cf_mlp_out_8x", "swiglu_mlp", C_BLUE),
        ("Llama L16 SAE-32x", "llama_L16_in_dist_cf_mlp_out_32x", "llama_scope_sae", C_GREEN),
        ("Gemma L10 GeGLU", "gemma2_L10_in_dist_cf_mlp_out_16k", "geglu_mlp_exact_prenorm", C_PURPLE),
        ("Gemma L10 SAE-16k", "gemma2_L10_in_dist_cf_mlp_out_16k", "gemma_scope_sae", C_ORANGE),
        ("Gemma L20 SAE-131k(L0=30)", "gemma2_L20_in_dist_cf_mlp_out_131k_average_l0_41", "gemma_scope_sae", C_RED),
    ]
    xb = np.arange(len(sel_order))
    w = 0.155
    for idx_t, (tlbl, cid, bkey, col) in enumerate(sel_targets):
        c = cells[cid]
        advs = [
            float(c["bases"][bkey]["matched_k"][skey]["k64"]["basis_adv_q2pi_matched_dlp0"])
            for skey, _ in sel_order
        ]
        ax.bar(xb + (idx_t - 2.0) * w, advs, width=w, color=col, label=tlbl)
    ax.axhline(0.0, color=C_DARK, linestyle="--", linewidth=1.1)
    ax.set_xticks(xb)
    ax.set_xticklabels([sl for _, sl in sel_order])
    ax.set_ylim(-1.12, 0.92)
    ax.set_ylabel("Basis Advantage (Native − Q2Pi_matched, k=64, nats)")
    ax.set_title("B. Remedy: Blind & Unsup J-Lens Cure Inversion")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)

    # Panel C: Pure-Noise Fabrication Curve across k on Llama L16 SAE-32x & Gemma L10 SAE-16k
    ax = axes[2]
    c_ll = cells["llama_L16_in_dist_cf_mlp_out_32x"]
    c_gm = cells["gemma2_L10_in_dist_cf_mlp_out_16k"]
    ks = sorted(int(k) for k in c_ll["k_grid"])
    ax.plot(ks, [float(c_ll["bases"]["llama_scope_sae"]["pure_noise"]["jlens_signed"][f"k{k}"]["norm_matched"]["delta_lp0_vs_perturbed"]) for k in ks],
            color=C_RED, marker="o", linewidth=2.3, label="Llama L16 SAE-32x: Supervised J-Lens (FGSM!)")
    ax.plot(ks, [float(c_gm["bases"]["gemma_scope_sae"]["pure_noise"]["jlens_signed"][f"k{k}"]["norm_matched"]["delta_lp0_vs_perturbed"]) for k in ks],
            color=C_ORANGE, marker="D", linestyle="--", linewidth=2.1, label="Gemma L10 SAE-16k: Supervised J-Lens (FGSM!)")
    ax.plot(ks, [float(c_ll["bases"]["llama_scope_sae"]["pure_noise"]["unsup_jlens"][f"k{k}"]["norm_matched"]["delta_lp0_vs_perturbed"]) for k in ks],
            color=C_GREEN, marker="s", linewidth=2.1, label="Llama L16 SAE-32x: Unsup J-Lens (J_top16)")
    ax.plot(ks, [float(c_gm["bases"]["gemma_scope_sae"]["pure_noise"]["unsup_jlens"][f"k{k}"]["norm_matched"]["delta_lp0_vs_perturbed"]) for k in ks],
            color=C_BLUE, marker="^", linestyle=":", linewidth=2.0, label="Gemma L10 SAE-16k: Unsup J-Lens (J_top16)")
    ax.axhline(0.0, color=C_DARK, linestyle=":", linewidth=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(-0.08, 2.85)
    ax.set_xlabel("Sparse Budget k (atoms)")
    ax.set_ylabel("Fabricated Δlp0 from Pure N(0,I) Noise (nats)")
    ax.set_title("C. Pure-Noise Fabrication vs k (Both Families)")
    ax.legend(loc="center right", fontsize=7.2, frameon=True)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.14, wspace=0.25)
    out_path = out_dir / "fig3_jlens_inversion_and_remedies.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 3] Saved {out_path}")
    return out_path


def make_fig4_workspace_dissociation(root: Path, out_dir: Path) -> Path | None:
    sp = root / "jspace_sweep_v2" / "jspace_sweep_v2_summary.json"
    if not sp.exists():
        return None
    data = _load_json(sp)
    res = data.get("results", {})
    b1_layers = res.get("B1_factual_2hop", {}).get("by_donor_layer", {})
    b2_layers = res.get("B2_nonverbal_probe", {}).get("by_donor_layer", {})
    if not b1_layers or not b2_layers:
        return None

    focus_l = sorted(b1_layers.keys())[-1]
    focus_b2 = focus_l if focus_l in b2_layers else next((k for k in b2_layers if k.startswith(focus_l + "_")), sorted(b2_layers.keys())[-1])
    l2_b2 = b2_layers[focus_b2]
    l2_b1 = b1_layers[focus_l]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.3), dpi=300)
    fig.suptitle(
        "Track C (Workspace Dissociation v2): Exact J_KL, Global Fisher & Murphy-Brostow High-Rank Sweep (rescale == 1.0)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Spectral Decay E_JKL(k)
    ax = axes[0]
    e_item = l2_b2["per_item_j_kl_spectrum"]["E_JKL_by_k"]
    ks_i = sorted(int(k[1:]) for k in e_item.keys())
    k90_m = float(l2_b2["per_item_j_kl_spectrum"].get("mean_k_star_90") or 0.0)
    ax.plot(
        ks_i,
        [float(e_item[f"k{k}"]["mean"]) for k in ks_i],
        color=C_BLUE,
        marker="o",
        linewidth=2.3,
        label=f"Per-item Exact J_KL (mean k*90={k90_m:.1f})",
    )
    gf_oos = l2_b2["global_fisher_spectrum"]["oos_test_E_JKL_by_k"]
    mb_oos = l2_b2["global_mb_spectrum"]["oos_test_E_JKL_by_k"]
    ks_g = sorted(int(k[1:]) for k in gf_oos.keys())
    if ks_g:
        ax.plot(
            ks_g,
            [float(gf_oos[f"k{k}"]) for k in ks_g],
            color=C_ORANGE,
            marker="s",
            linestyle="--",
            linewidth=2.1,
            label=f"Global KL Fisher OOS (r_eff={l2_b2['global_fisher_spectrum']['effective_rank']:.0f})",
        )
        ax.plot(
            ks_g,
            [float(mb_oos[f"k{k}"]) for k in ks_g],
            color=C_GREEN,
            marker="^",
            linestyle="-.",
            linewidth=2.1,
            label=f"Global MB Jacobian OOS (r_eff={l2_b2['global_mb_spectrum']['effective_rank']:.0f})",
        )
    ax.axhline(0.90, color=C_RED, linestyle=":", linewidth=1.2, label="90% KL Energy Threshold")
    ax.set_xscale("log", base=2)
    ax.set_ylim(0.0, 1.07)
    ax.set_xlabel("Subspace Rank k")
    ax.set_ylabel("Cumulative Exact J_KL Energy E(k)")
    ax.set_title(f"A. Exact J_KL & Global Spectral Decay ({focus_l})")
    ax.legend(loc="center right", fontsize=7.4, frameon=True)

    # Panel B: B2 Formal Tone AUROC across Per-Item k
    ax = axes[1]
    arms_b2 = l2_b2["arms"]
    full_f = float(arms_b2["full"]["per_attribute"]["formal_vs_casual_tone"]["auroc"])
    y_rem = [float(arms_b2[f"per_item_j_kl__non_j_remainder_raw_k{k}"]["per_attribute"]["formal_vs_casual_tone"]["auroc"]) for k in ks_i]
    y_jonly = [float(arms_b2[f"per_item_j_kl__j_space_only_orth_pad_k{k}"]["per_attribute"]["formal_vs_casual_tone"]["auroc"]) for k in ks_i]
    y_rk = [float(arms_b2[f"per_item_j_kl__rand_k_orth_pad_k{k}"]["per_attribute"]["formal_vs_casual_tone"]["auroc"]) for k in ks_i]
    y_rrem = [float(arms_b2[f"per_item_j_kl__rand_remainder_raw_k{k}"]["per_attribute"]["formal_vs_casual_tone"]["auroc"]) for k in ks_i]

    ax.axhline(full_f, color=C_DARK, linestyle="--", linewidth=1.3, label=f"Full Residual ({full_f:.3f})")
    ax.plot(ks_i, y_rem, color=C_BLUE, marker="o", linewidth=2.3, label="Non-J Remainder (raw, no rescale)")
    ax.plot(ks_i, y_jonly, color=C_ORANGE, marker="s", linewidth=2.1, label="J_KL-Space Only (orth_pad)")
    ax.plot(ks_i, y_rrem, color=C_SKY, marker="^", linestyle=":", linewidth=1.7, label="Random Complement (raw)")
    ax.plot(ks_i, y_rk, color=C_GRAY, marker="x", linestyle=":", linewidth=1.7, label="Random k-D (orth_pad)")
    ax.axhline(0.50, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks_i)
    ax.set_xticklabels([str(k) for k in ks_i])
    ax.set_ylim(0.42, 1.02)
    ax.set_xlabel("Per-Item Exact J_KL Rank k")
    ax.set_ylabel("B2 Formal-Tone Transfer AUROC")
    ax.set_title(f"B. Non-Verbalized Tone vs Rank k ({focus_l})")
    ax.legend(loc="center right", fontsize=7.3, frameon=True)

    # Panel C: B1 2-Hop Factual vs B2 Formal Tone Retention at Global k=1024 & Per-Item k*90
    ax = axes[2]
    crit = res["criterion_c_h1"][focus_l]
    k_star = int(crit["per_item_k_star_90"])
    k_gmax = int(crit["global_k_max"])
    arms_b1 = l2_b1["arms"]
    b1_full = max(float(arms_b1["full"]["net_delta_lp0"]), 1e-6)

    comp_keys = [
        (f"Per-item k={k_star}\nNon-J Rem", f"per_item_j_kl__non_j_remainder_raw_k{k_star}"),
        (f"Per-item k={k_star}\nJ-Only (pad)", f"per_item_j_kl__j_space_only_orth_pad_k{k_star}"),
        (f"Global Fisher\nk={k_gmax} Rem", f"global_fisher_j_kl__non_j_remainder_raw_k{k_gmax}"),
        (f"Global MB\nk={k_gmax} Rem", f"global_mb_jacobian__non_j_remainder_raw_k{k_gmax}"),
    ]
    c_lbls, b1_rets, b2_rets = [], [], []
    for clbl, akey in comp_keys:
        c_lbls.append(clbl)
        b1_rets.append(100.0 * float(arms_b1[akey]["net_delta_lp0"]) / b1_full)
        b2_rets.append(100.0 * float(arms_b2[akey]["per_attribute"]["formal_vs_casual_tone"]["auroc"]) / max(full_f, 1e-6))
    xc = np.arange(len(c_lbls))
    w = 0.34
    bars1 = ax.bar(xc - w / 2, b1_rets, width=w, color=C_ORANGE, label="B1 2-Hop Factual (% full Δlp0)")
    bars2 = ax.bar(xc + w / 2, b2_rets, width=w, color=C_BLUE, label="B2 Formal Tone (% full AUROC)")
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    ax.axhline(80.0, color=C_RED, linestyle="--", linewidth=1.1, label="Pre-registered 80% threshold")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.0)
    ax.set_ylim(0.0, 118.0)
    ax.set_ylabel("Retention vs Full Residual Transfer (%)")
    ax.set_title(f"C. B1 Factual vs B2 Tone Dissociation ({focus_l})")
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.14, wspace=0.24)
    out_path = out_dir / "fig4_workspace_dissociation_jkl.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Fig 4] Saved {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Wave-3 Frontier 300-DPI publication figures")
    parser.add_argument("--results-root", type=str, default="results/wave3_frontier")
    parser.add_argument("--out-dir", type=str, default="studies/wave3_frontier/figures")
    args = parser.parse_args()

    _set_pub_style()
    root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_rosetta(root, out_dir)
    make_fig2_plato_basis_pareto(root, out_dir)
    make_fig3_jlens_theorem(root, out_dir)
    make_fig4_workspace_dissociation(root, out_dir)


if __name__ == "__main__":
    main()
