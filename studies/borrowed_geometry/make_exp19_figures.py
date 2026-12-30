#!/usr/bin/env python3
"""Generate publication-grade Swiss-archival figures for the Two-Sides-of-One-Coin research flagship:
  Fig 1: Pure-Science Zero-Shared-World Operational Convergence (KS-4A, KS-4C, KS-4D)
  Fig 2: Practical Flagship `circuit-health` (M-CHI) 5-Architecture Calibration & Silent-Cliff ROC (Exp 19C, N=80)
  Fig 3: Real Published HF Model Zoo (7B-14B, N=30): 3-Scale DeepSeek-R1 Operator Rebirth & Paired Fused BnB Deltas (Exp 19D)
  Fig 4: Cross-Architecture Compression Vulnerability Fingerprint Heatmap (5 Families x 14 Regimes, Exp 19C)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Swiss archival editorial style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "legend.fontsize": 8.2,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D1D5DB",
})

PAL = {
    "navy": "#1D3557",
    "teal": "#0D9488",
    "crimson": "#C1121F",
    "amber": "#D97706",
    "slate": "#64748B",
    "violet": "#6D28D9",
    "green": "#15803D",
    "light_gray": "#CBD5E1",
}


def _calc_mchi(stage1: dict[str, Any]) -> float:
    p1 = stage1["induction_lag_margin"]
    p2 = stage1["multihop_pointer_chasing"]
    p4 = stage1["trace_termination_integrity"]
    m1 = 1.0 / (1.0 + math.exp(-0.5 * float(p1["mean_signed_margin"])))
    m2 = 1.0 / (1.0 + math.exp(-0.5 * float(p2["mean_cand_margin"])))
    t4 = max(0.0, float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"])))
    return 100.0 * (
        0.35 * (0.5 * float(p1["mean_top1_acc"]) + 0.5 * m1)
        + 0.35 * (0.5 * float(p2["mean_cand_acc"]) + 0.5 * m2)
        + 0.30 * t4
    )


def _load_exp19c() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for fp in sorted((RES / "exp19_health_card").rglob("ckpt_*.json")):
        rec = json.loads(fp.read_text())
        seen[(rec["model_key"], rec["regime"])] = rec
    recs = list(seen.values())
    for r in recs:
        r["mchi"] = _calc_mchi(r["stage1"])
    base = {r["model_key"]: r for r in recs if r["regime"] == "bf16_intact"}
    return recs, base


def _load_exp19d() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for z in ("qwen25_7b_zoo", "llama31_8b_zoo", "mistral_gemma_bnb", "qwen25_14b_zoo"):
        p = RES / "exp19_real_zoo" / z / "summary.json"
        if not p.exists():
            p = RES / "exp19_real_zoo" / z / "out" / "summary.json"
        d = json.loads(p.read_text())
        for r in d["records"]:
            r = dict(r)
            r["zoo"] = z
            r["mchi"] = float(r.get("margin_chi") or _calc_mchi(r["stage1"]))
            rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Figure 1: Pure-Science Zero-Shared-World Operational Convergence (KS-4A/C/D)
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    ks4a = json.loads((RES / "exp19_ks4/ks4a_constructed_v3/out/ks4a_constructed_v3.json").read_text())
    ks4c = json.loads((RES / "exp19_ks4/ks4c_disjoint_init/out/ks4c_disjoint_init.json").read_text())
    ks4d = json.loads((RES / "exp19_ks4/ks4d_shared_xtask/out/ks4d_shared_encoder_xtask.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: KS-4A Donor -> Constructed-4L v3 (L0..1 | L2..3) vs 18 Hard Nulls
    ax = axes[0]
    groups = [
        ("English-1B\n→ v3 (C1a)", [r for r in ks4a["items"] if r["src"] == "english_1000M" and r["dst"] == "constructed_4l_v3" and r["task"] == "c1a"]),
        ("English-1B\n→ v3 (C2)", [r for r in ks4a["items"] if r["src"] == "english_1000M" and r["dst"] == "constructed_4l_v3" and r["task"] == "c2"]),
        ("Proteins-1B\n→ v3 (C1a)", [r for r in ks4a["items"] if r["src"] == "proteins_1000M" and r["dst"] == "constructed_4l_v3" and r["task"] == "c1a"]),
        ("Proteins-1B\n→ v3 (C2)", [r for r in ks4a["items"] if r["src"] == "proteins_1000M" and r["dst"] == "constructed_4l_v3" and r["task"] == "c2"]),
        ("Qwen2.5-7B\n→ v3 (C1a)", [r for r in ks4a["items"] if r["src"] == "qwen25_7b" and r["dst"] == "constructed_4l_v3" and r["task"] == "c1a"]),
        ("Qwen2.5-7B\n→ v3 (C2)", [r for r in ks4a["items"] if r["src"] == "qwen25_7b" and r["dst"] == "constructed_4l_v3" and r["task"] == "c2"]),
        ("18 Hard Nulls\n→ v3 (All)", ks4a["null_items"]),
    ]
    x = np.arange(len(groups))
    w = 0.34
    od_means = [np.mean([r["O_d"]["margin_min6"] for r in g[1]]) for g in groups]
    od_sds = [np.std([r["O_d"]["margin_min6"] for r in g[1]], ddof=1) if len(g[1]) > 1 else 0.0 for g in groups]
    gc_means = [np.mean([r["GCPA"]["margin_min6"] for r in g[1]]) for g in groups]
    gc_sds = [np.std([r["GCPA"]["margin_min6"] for r in g[1]], ddof=1) if len(g[1]) > 1 else 0.0 for g in groups]

    bars1 = ax.bar(x - w / 2, od_means, w, yerr=od_sds, capsize=3, color=PAL["navy"], label="Rigid $O(d)\\times\\mathbb{R}_+$ (0/18 Null FP)", edgecolor="none", alpha=0.92)
    bars2 = ax.bar(x + w / 2, gc_means, w, yerr=gc_sds, capsize=3, color=PAL["teal"], label="Fixed-Spectrum GCPA (0/18 Null FP)", edgecolor="none", alpha=0.92)
    # Highlight null bars distinctly
    bars1[-1].set_color(PAL["slate"])
    bars2[-1].set_color(PAL["light_gray"])

    # Overlay individual seed dots
    for i, (_, items) in enumerate(groups):
        for r in items:
            ax.scatter(i - w / 2, r["O_d"]["margin_min6"], s=14, color="#111827", zorder=5, alpha=0.75)
            ax.scatter(i + w / 2, r["GCPA"]["margin_min6"], s=14, color="#0F766E" if i < len(groups) - 1 else "#475569", zorder=5, alpha=0.75)

    ax.axhline(0.05, color=PAL["crimson"], linestyle="--", linewidth=1.1, label="Pre-registered Pass Margin (+0.05)")
    ax.axhline(0.0, color="#334155", linewidth=0.7)
    ax.annotate("0/18 Pass\n(R² ≤ 0.15)", (6 - w / 2, 0.10), xytext=(-10, 26), textcoords="offset points",
                fontsize=7.3, color=PAL["slate"], fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.8)
    ax.set_ylabel("Margin Below 6-Way Bypass Ceiling (min6Byp − MSE)")
    ax.set_title("A. Zero-Shared-World Stitch Into 2 MB 0-SGD Constructed-4L v3 (KS-4A)")
    ax.set_ylim(-0.22, 0.90)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: KS-4C Disjoint-init_seed Proteins <-> English vs KS-4D Cross-Task Boundary
    ax2 = axes[1]
    c2_recs = [r for r in ks4c["records"] if r["task"] == "c2"]
    c1a_viable = [r for r in ks4c["records"] if r["task"] == "c1a" and r["O_d"]["r2"] > 0.15 or (r["task"] == "c1a" and r["GCPA"]["pass"])]
    # Collect KS-4D fixed-R recalibrated cross-task R^2
    xtask_r2 = []
    for rec in ks4d["xtask_real"]:
        for direction in ("a_to_b", "b_to_a"):
            if direction in rec.get("c1a_to_c2", {}):
                xtask_r2.append(float(rec["c1a_to_c2"][direction]["O_d_fixedR_recal_r2"]))

    cats = [
        "Disjoint-Init C2\nO(d) (6/6 Pass)",
        "Disjoint-Init C2\nGCPA (6/6 Pass)",
        "Disjoint-Init C1a*\nGCPA (4/4 Viable)",
        "Cross-Task C1a→C2\nFixed-R (0/12 Pass)",
    ]
    vals = [
        [r["O_d"]["r2"] for r in c2_recs],
        [r["GCPA"]["r2_task"] for r in c2_recs],
        [r["GCPA"]["r2_task"] for r in ks4c["records"] if r["task"] == "c1a" and r["GCPA"]["pass"]],
        xtask_r2,
    ]
    colors = [PAL["navy"], PAL["teal"], PAL["violet"], PAL["crimson"]]
    means = [float(np.mean(v)) for v in vals]
    sds = [float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for v in vals]
    x2 = np.arange(len(cats))
    ax2.bar(x2, means, 0.52, yerr=sds, capsize=4, color=colors, alpha=0.88)
    for i, v in enumerate(vals):
        jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0.0]
        ax2.scatter(np.full(len(v), i) + jitter, v, s=22, color="#111827", zorder=5, alpha=0.8)
    ax2.axhline(0.30, color=PAL["amber"], linestyle="--", linewidth=1.1, label="Pass Threshold ($R^2 \\geq 0.30$)")
    ax2.axhline(0.0, color="#334155", linewidth=0.7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylabel("Held-Out 4× OOD Stitched $R^2$ ($L=64$)")
    ax2.set_title("B. Disjoint-Init Proofs (KS-4C) & Task-Subspace Boundary (KS-4D)")
    ax2.set_ylim(-0.35, 0.85)
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Pure-Science Core: Task-Subspace Conditioned Zero-Shared-World Operational Convergence", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_zero_shared_world_ks4.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_zero_shared_world_ks4.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Practical Flagship Exp 19C Calibration (N=80, 5 Architectures)
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    recs, base = _load_exp19c()
    comp = [r for r in recs if r["regime"] not in ("bf16_intact", "base_pretrained")]
    dep = [r for r in comp if r["wikitext2_ppl"] <= 2.5 * base[r["model_key"]]["wikitext2_ppl"]]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0, 0.95]})

    arch_colors = {
        "qwen25_3b_inst": PAL["amber"],
        "qwen25_7b_inst": PAL["navy"],
        "llama31_8b_inst": PAL["teal"],
        "mistral7b_inst": PAL["crimson"],
        "gemma2_9b_it": PAL["violet"],
    }
    arch_labels = {
        "qwen25_3b_inst": "Qwen2.5-3B",
        "qwen25_7b_inst": "Qwen2.5-7B",
        "llama31_8b_inst": "Llama-3.1-8B",
        "mistral7b_inst": "Mistral-7B",
        "gemma2_9b_it": "Gemma-2-9B",
    }

    # Panel A: Deployable Regime (PPL <= 2.5x, n=43) ΔM-CHI vs ΔDownstream
    ax = axes[0]
    dm = np.array([base[r["model_key"]]["mchi"] - r["mchi"] for r in dep])
    yd = np.array([100.0 * r["delta_downstream_drop"] for r in dep])
    dp = np.array([r["delta_log_ppl_increase"] for r in dep])
    for mk in arch_labels:
        idx = [i for i, r in enumerate(dep) if r["model_key"] == mk]
        ax.scatter(dm[idx], yd[idx], s=44, color=arch_colors[mk], label=arch_labels[mk], alpha=0.88, edgecolors="#FFFFFF", linewidths=0.5)

    # Annotate 3 iconic silent cliffs cleanly without overlap
    annot_map = {
        ("mistral7b_inst", "shortgpt_25"): ("Mistral ShortGPT-25%\n(PPL 2.0×, Down -59pp)", (-112, -16)),
        ("qwen25_7b_inst", "attn_head_prune_15"): ("Qwen-7B Attn-15%\n(PPL 1.3×, Down -32pp)", (-85, 14)),
        ("qwen25_3b_inst", "w4a4_blk32"): ("Qwen-3B W4A4\n(PPL 1.2×, Down -23pp)", (10, 12)),
    }
    for r, x_v, y_v in zip(dep, dm, yd):
        key = (r["model_key"], r["regime"])
        if key in annot_map:
            lbl, offs = annot_map[key]
            ax.annotate(lbl, (x_v, y_v), xytext=offs, textcoords="offset points", fontsize=7.0, color="#111827",
                        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.65))

    r_m = spearmanr(dm, yd).statistic
    r_p = spearmanr(dp, yd).statistic
    ax.axvline(3.0, color=PAL["amber"], linestyle=":", lw=1.0, label="YELLOW / RED Gates (3, 8)")
    ax.axvline(8.0, color=PAL["crimson"], linestyle=":", lw=1.0)
    ax.set_xlabel("M-CHI Drop from BF16 Parent ($\\Delta$M-CHI)")
    ax.set_ylabel("Held-Out Downstream Accuracy Drop (pp)")
    ax.set_title(f"A. Deployable Regime ($\\leq 2.5\\times$ PPL, $n=43$)\nM-CHI $\\rho={r_m:+.3f}$ vs WT2-PPL $\\rho={r_p:+.3f}$ ($p=0.0063$)")
    ax.legend(loc="lower right", fontsize=7.2, ncol=2)

    # Panel B: Clinical Silent-Cliff ROC Curves (GSM8K drop >= 15pp inside deployable regime)
    ax2 = axes[1]
    yg = np.array([base[r["model_key"]]["heldout_gsm8k_acc"] - r["heldout_gsm8k_acc"] for r in dep])
    ds0 = np.array([r["stage0_weight_drift"]["mean_combined_weight_drift"] for r in dep])
    ybin = (yg >= 0.15).astype(int)
    for scores, name, col, ls in [
        (dm, "M-CHI (<30s Live Probe)", PAL["navy"], "-"),
        (dp, "WikiText-2 log-PPL", PAL["crimson"], "--"),
        (ds0, "Stage-0 Weight Drift", PAL["slate"], ":"),
    ]:
        fpr, tpr, _ = roc_curve(ybin, scores)
        auc = roc_auc_score(ybin, scores)
        ax2.plot(fpr, tpr, color=col, linestyle=ls, lw=2.1, label=f"{name} (AUROC = {auc:.3f})")
    ax2.plot([0, 1], [0, 1], color="#CBD5E1", lw=0.9, linestyle="-.")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("B. Silent Reasoning-Cliff Detection ROC\n(GSM8K Drop $\\geq 15$pp inside PPL $\\leq 2.5\\times$)")
    ax2.legend(loc="lower right", fontsize=7.8)

    # Panel C: Within-Model Compression Recipe Selection (N=381 non-trivial pairs, |ΔDown| >= 5pp)
    ax3 = axes[2]
    # Compute exact within-model pair error rates & regret
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in comp:
        by_model.setdefault(r["model_key"], []).append(r)
    errs = {"M-CHI": 0, "p1-Margin\nOnly": 0, "WT2-PPL": 0, "Stage-0\nWeight": 0}
    regrets = {k: [] for k in errs}
    n_pairs = 0
    for mk, items in by_model.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                dd = abs(a["heldout_downstream_mean"] - b["heldout_downstream_mean"])
                if dd < 0.05:
                    continue
                n_pairs += 1
                better = a if a["heldout_downstream_mean"] > b["heldout_downstream_mean"] else b
                sc = {
                    "M-CHI": (a["mchi"], b["mchi"]),
                    "p1-Margin\nOnly": (a["stage1"]["induction_lag_margin"]["mean_signed_margin"], b["stage1"]["induction_lag_margin"]["mean_signed_margin"]),
                    "WT2-PPL": (-a["wikitext2_ppl"], -b["wikitext2_ppl"]),
                    "Stage-0\nWeight": (-a["stage0_weight_drift"]["mean_combined_weight_drift"], -b["stage0_weight_drift"]["mean_combined_weight_drift"]),
                }
                for k, (sa, sb) in sc.items():
                    pick = a if sa >= sb else b
                    if pick is not better:
                        errs[k] += 1
                        regrets[k].append(100.0 * dd)
                    else:
                        regrets[k].append(0.0)

    labels = list(errs.keys())
    err_pct = [100.0 * errs[k] / n_pairs for k in labels]
    mean_reg = [float(np.mean(regrets[k])) for k in labels]
    bar_cols = [PAL["navy"], PAL["teal"], PAL["crimson"], PAL["slate"]]
    xp = np.arange(len(labels))
    bars = ax3.bar(xp, err_pct, 0.56, color=bar_cols, alpha=0.90)
    for b, ep, mr in zip(bars, err_pct, mean_reg):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{ep:.1f}%\n({mr:.2f}pp)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(xp)
    ax3.set_xticklabels(labels, fontsize=8.0)
    ax3.set_ylabel("Wrong Compression-Recipe Rate (%)")
    ax3.set_ylim(0, 78)
    ax3.set_title(f"C. Within-Model Recipe Selection\n($N={n_pairs}$ pairs, $|\\Delta$Down$|\\geq 5$pp; regret in parens)")

    fig.suptitle("Practical Flagship: 30-Second Circuit Health Card (M-CHI) Outperforms WikiText-2 PPL Across 5 Architectures (80 Checkpoints)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_circuit_health_calibration_5arch.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_circuit_health_calibration_5arch.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Real Published HF Zoo (N=30, 7B-14B) — R1 Rebirth & Fused BnB
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    rows = _load_exp19d()
    by_id = {r["id"]: r for r in rows}

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.08, 1.05]})

    # Panel A: 3-Scale DeepSeek-R1-Distill Operator Rebirth vs WikiText-2 PPL False Alarm
    ax = axes[0]
    scales = [
        ("Qwen-7B\n(Inst → R1)", "qwen25_7b_inst_bf16", "deepseek_r1_distill_qwen7b_bf16"),
        ("Llama-8B\n(Inst → R1)", "llama31_8b_inst_bf16", "deepseek_r1_distill_llama8b_bf16"),
        ("Qwen-14B\n(Inst → R1)", "qwen25_14b_inst_bf16", "deepseek_r1_distill_qwen14b_bf16"),
    ]
    x = np.arange(len(scales))
    w = 0.24
    p1_inst = [by_id[a]["stage1"]["induction_lag_margin"]["mean_signed_margin"] for _, a, _ in scales]
    p1_r1 = [by_id[b]["stage1"]["induction_lag_margin"]["mean_signed_margin"] for _, _, b in scales]
    ppl_ratio = [by_id[b]["wikitext2_ppl"] / by_id[a]["wikitext2_ppl"] for _, a, b in scales]

    ax.bar(x - w / 2, p1_inst, w, color=PAL["slate"], label="Instruct BF16 $p_1$ Induction Margin")
    ax.bar(x + w / 2, p1_r1, w, color=PAL["teal"], label="DeepSeek-R1-Distill BF16 $p_1$ Margin")
    for i, (v1, v2, pr) in enumerate(zip(p1_inst, p1_r1, ppl_ratio)):
        pct = 100.0 * (v2 - v1) / max(v1, 1e-6)
        ax.text(i + w / 2, v2 + 0.22, f"+{pct:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PAL["teal"])
        ax.text(i, max(v1, v2) + 1.15, f"WT2-PPL: {pr:.2f}×\n(False Alarm!)", ha="center", va="bottom", fontsize=7.6, color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.7))

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in scales], fontsize=8.8)
    ax.set_ylabel("Induction-Lag Logit Margin ($p_1$)")
    ax.set_ylim(0, 11.4)
    ax.set_title("A. 3-Scale DeepSeek-R1 Reasoning Distillation:\nAttention Operator Rebirth vs. WikiText-2 PPL False Alarm")
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel B: 18 Paired Real Fused BitsAndBytes Quantization Transitions (BF16 -> INT8/NF4/FP4)
    ax2 = axes[1]
    pairs = [
        ("qwen25_7b_inst_bf16", ["qwen25_7b_inst_int8", "qwen25_7b_inst_nf4", "qwen25_7b_inst_fp4"], "Qwen2.5-7B-Inst"),
        ("deepseek_r1_distill_qwen7b_bf16", ["deepseek_r1_distill_qwen7b_nf4"], "R1-Distill-Qwen-7B"),
        ("llama31_8b_inst_bf16", ["llama31_8b_inst_int8", "llama31_8b_inst_nf4", "llama31_8b_inst_fp4"], "Llama-3.1-8B-Inst"),
        ("deepseek_r1_distill_llama8b_bf16", ["deepseek_r1_distill_llama8b_nf4"], "R1-Distill-Llama-8B"),
        ("mistral7b_inst_bf16", ["mistral7b_inst_int8", "mistral7b_inst_nf4", "mistral7b_inst_fp4"], "Mistral-7B-Inst"),
        ("gemma2_9b_it_bf16", ["gemma2_9b_it_int8", "gemma2_9b_it_nf4", "gemma2_9b_it_fp4"], "Gemma-2-9B-IT"),
        ("qwen25_14b_inst_bf16", ["qwen25_14b_inst_int8", "qwen25_14b_inst_nf4", "qwen25_14b_inst_fp4"], "Qwen2.5-14B-Inst"),
        ("deepseek_r1_distill_qwen14b_bf16", ["deepseek_r1_distill_qwen14b_nf4"], "R1-Distill-Qwen-14B"),
    ]
    dms, ddowns, dppls, tags, cols = [], [], [], [], []
    for pk, kids, flab in pairs:
        p = by_id[pk]
        for ck in kids:
            c = by_id[ck]
            dm = c["mchi"] - p["mchi"]
            dd = 100.0 * (c["heldout_downstream_mean"] - p["heldout_downstream_mean"])
            dp = 100.0 * (c["wikitext2_ppl"] - p["wikitext2_ppl"]) / p["wikitext2_ppl"]
            dms.append(dm)
            ddowns.append(dd)
            dppls.append(dp)
            qtag = ck.split("_")[-1].upper()
            tags.append(f"{flab} {qtag}")
            cols.append(PAL["crimson"] if dm < -3.0 else (PAL["teal"] if "R1-" in flab else PAL["navy"]))

    ax2.axvspan(-8.5, -3.0, color="#FEF3C7", alpha=0.55, label="YELLOW Warning Zone ($\\Delta$M-CHI $\\in [-8, -3)$)")
    ax2.axvline(-3.0, color=PAL["amber"], linestyle="--", lw=1.1)
    ax2.axhline(0.0, color="#64748B", lw=0.7)
    ax2.axvline(0.0, color="#64748B", lw=0.7)
    ax2.scatter(dms, ddowns, s=58, c=cols, edgecolors="#FFFFFF", linewidths=0.7, zorder=5)
    for dm_v, dd_v, dp_v, tg in zip(dms, ddowns, dppls, tags):
        if "Qwen2.5-7B-Inst NF4" in tg:
            ax2.annotate(f"Qwen-7B NF4\n(PPL +{dp_v:.1f}%, GSM -15.6pp)", (dm_v, dd_v), xytext=(12, 8), textcoords="offset points",
                         fontsize=7.4, fontweight="bold", color=PAL["crimson"], arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=0.8))
        elif "Qwen2.5-7B-Inst FP4" in tg:
            ax2.annotate("Qwen-7B FP4", (dm_v, dd_v), xytext=(8, -12), textcoords="offset points", fontsize=7.3, color=PAL["crimson"])
        elif "R1-Distill-Qwen-14B" in tg:
            ax2.annotate(f"3× R1-Distill NF4\n(GREEN, PPL +4.3..6.9%)", (dm_v, dd_v), xytext=(-95, -26), textcoords="offset points",
                         fontsize=7.3, color=PAL["teal"], arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.8))
        elif "Gemma-2-9B-IT INT8" in tg:
            ax2.annotate("Llama-8B / Gemma-9B\nNF4/INT8 (GREEN)", (dm_v, dd_v), xytext=(-92, -6), textcoords="offset points", fontsize=7.2, color=PAL["navy"])

    r_pair = spearmanr(dms, ddowns).statistic
    r_ppl_pair = spearmanr([-x for x in dppls], ddowns).statistic
    ax2.set_xlabel("$\\Delta$M-CHI (Fused BnB Quant − BF16 Parent)")
    ax2.set_ylabel("$\\Delta$Downstream Accuracy (pp)")
    ax2.set_xlim(-8.5, 2.8)
    ax2.set_ylim(-9.8, 4.8)
    ax2.set_title(f"B. 18 Paired Real Fused BnB Quant Transitions (7B–14B)\n$\\Delta$M-CHI $\\rho={r_pair:+.3f}$ vs $(-\\Delta$PPL%) $\\rho={r_ppl_pair:+.3f}$")
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.suptitle("Real Published HuggingFace Model Zoo (30 Checkpoints, 5 Families, 7B–14B, Native Fused BitsAndBytes Kernels)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_real_hf_zoo_r1_rebirth.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_real_hf_zoo_r1_rebirth.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Cross-Architecture Compression Vulnerability Fingerprint Heatmap
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    recs, base = _load_exp19c()
    models = ["qwen25_3b_inst", "qwen25_7b_inst", "llama31_8b_inst", "mistral7b_inst", "gemma2_9b_it"]
    m_labels = ["Qwen2.5-3B", "Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B", "Gemma-2-9B"]
    regimes = [
        "w8a16_g128", "w4a16_g128", "w4a4_blk16", "w4a4_blk32", "w3a16_g128",
        "kv_q4", "kv_q3", "kv_q2", "k_q2_v_q4",
        "shortgpt_15", "shortgpt_25", "mlp_prune_25",
        "attn_head_prune_15", "attn_head_prune_30",
    ]
    present = sorted({r["regime"] for r in recs})
    regimes = [rg for rg in regimes if rg in present] + [rg for rg in present if rg not in regimes and rg not in ("bf16_intact", "base_pretrained")]

    by_mr = {(r["model_key"], r["regime"]): r for r in recs}
    mat_mchi = np.full((len(models), len(regimes)), np.nan)
    mat_down = np.full((len(models), len(regimes)), np.nan)
    for i, mk in enumerate(models):
        for j, rg in enumerate(regimes):
            if (mk, rg) in by_mr:
                r = by_mr[(mk, rg)]
                mat_mchi[i, j] = base[mk]["mchi"] - r["mchi"]
                mat_down[i, j] = 100.0 * r["delta_downstream_drop"]

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 6.2), sharex=True)
    for ax, mat, title, vmax, fmt in [
        (axes[0], mat_mchi, "Predicted Degradation: $\\Delta$M-CHI Drop (Zero Benchmark Data, <30s per Model)", 60.0, "{:.0f}"),
        (axes[1], mat_down, "Actual Ground-Truth Degradation: Held-Out Downstream Accuracy Drop (pp, Passkey+GSM8K+ARC)", 70.0, "{:.0f}"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=vmax)
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(m_labels, fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=10.0)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not np.isnan(v):
                    txt_col = "#FFFFFF" if v > vmax * 0.55 else "#111827"
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if v >= 15 else "normal")
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.015)
        cbar.ax.tick_params(labelsize=8)

    axes[1].set_xticks(np.arange(len(regimes)))
    axes[1].set_xticklabels(regimes, rotation=28, ha="right", fontsize=8.5)
    fig.suptitle("Cross-Architecture Compression Vulnerability Fingerprints: M-CHI Reproduces Ground-Truth Cliffs Across 5 LLM Families", fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_per_architecture_cliff_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_per_architecture_cliff_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"Generated 4 publication-grade figures (PNG+PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
