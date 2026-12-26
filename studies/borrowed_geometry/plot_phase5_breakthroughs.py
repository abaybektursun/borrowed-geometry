"""Publication-grade Phase V Breakthrough Figures (Swiss Archival Editorial Style).

Generates clean, high-DPI multi-panel figures directly from verified Phase V JSONs:
  - ``fig1_phi_phase_diagram.png``  : 95-ckpt Phi_Platonic vs beta_eff + Wang/Bento/ESM-2/RoBERTa AUROC
  - ``fig2_proteins_unlock.png``    : Finite-temperature Proteins 1000M C1a unlock, C2 duality & knockouts
  - ``fig3_gauge_showdown.png``     : Exp 17C.1 v2 Gauge Showdown + 17C.3 direct weight-space conjugation
  - ``fig4_inverted_4shell_moe.png``: Exp 17B-Pivot Inverted 4-Shell MoE Anatomy + 48-layer Logit Lens
  - ``fig5_pentagram_and_pythia.png``: Exp 17A.5 6-Node Rigid Procrustes + 17A.4 Pythia Autopsy + 17A.3 Two-Species & Volterra Floor
  - ``fig6_rrr_oos_and_reliability.png``: Exp 17A.4 RRR vs SVD (64× compression) + 17D v3 n=5 Reliability & Shuffled-P2 KO + 17D v4 OOS Phi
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


# Swiss editorial palette (high contrast, print & colorblind safe)
PAL = {
    "ink": "#14181F",
    "slate": "#4B5563",
    "grid": "#E5E7EB",
    "crimson": "#C81E32",
    "cobalt": "#1D4ED8",
    "teal": "#0F766E",
    "amber": "#D97706",
    "plum": "#7C3AED",
    "bg": "#FFFFFF",
    "shade": "#F3F4F6",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PAL["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["slate"])
    ax.spines["bottom"].set_color(PAL["slate"])
    ax.tick_params(colors=PAL["ink"], labelsize=9)
    ax.grid(True, color=PAL["grid"], linewidth=0.7, linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)


def plot_fig4_inverted_4shell_moe(pivot_dir: Path, out_path: Path) -> Path | None:
    p_arch = pivot_dir / "arch_induction_probes.json"
    p_sym = pivot_dir / "anti_confound_sym.json"
    p_asym = pivot_dir / "asymmetric_carves.json"
    p_ll = pivot_dir / "logit_lens_trivia.json"
    if not (p_arch.is_file() and p_sym.is_file() and p_asym.is_file() and p_ll.is_file()):
        return None

    d_arch = json.loads(p_arch.read_text())
    d_sym = json.loads(p_sym.read_text())
    d_asym = json.loads(p_asym.read_text())
    d_ll = json.loads(p_ll.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    fig.patch.set_facecolor(PAL["bg"])

    # --- Panel A: Per-Layer Induction Score vs Relative Depth (4 Architectures) ---
    ax = axes[0, 0]
    _style_ax(ax)
    ax.axvspan(0.25, 0.75, color="#FEF2F2", alpha=0.85, zorder=0, label="Mid-50% Desert (30B MoE)")
    arch_order = [
        ("qwen3_8b", "Qwen3-8B Dense (mid50=0.95)", PAL["cobalt"], "--", 1.4, 0.72),
        ("qwen3_14b", "Qwen3-14B Dense (mid50=0.97)", PAL["teal"], "-.", 1.4, 0.72),
        ("olmoe_1b_7b", "OLMoE-1B-7B MoE (mid50=0.85)", PAL["amber"], ":", 1.5, 0.80),
        ("qwen3_30b_a3b", "Qwen3-30B-A3B MoE (mid50=0.35)", PAL["crimson"], "-", 2.8, 1.0),
    ]
    for key, label, col, ls, lw, alp in arch_order:
        rec = d_arch["models"][key]
        ys = np.asarray(rec["per_layer_max_ind"], dtype=float)
        xs = np.linspace(0.0, 1.0, len(ys))
        ax.plot(xs, ys, label=label, color=col, linestyle=ls, linewidth=lw, alpha=alp)
    ax.set_title("A. Deep Sparse MoE Evacuates Induction Heads to Outer Shells", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Relative Layer Depth  l / (L - 1)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Max Head Induction Score", fontsize=9.5, color=PAL["ink"])
    ax.set_ylim(-0.03, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.02, 1.02)
    ax.legend(fontsize=7.6, ncol=2, loc="upper center", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel B: Anti-Confound Symmetric MoE Carving Curve (K=0..40) ---
    ax = axes[0, 1]
    _style_ax(ax)
    rbk = d_sym["results_by_k"]
    ks = sorted((int(str(k).lstrip("K")) for k in rbk.keys()))
    triv2 = [rbk[f"K{k}" if f"K{k}" in rbk else str(k)]["summary"]["trivia_2shot_acc"] * 100 for k in ks]
    triv0 = [rbk[f"K{k}" if f"K{k}" in rbk else str(k)]["summary"]["trivia_0shot_acc"] * 100 for k in ks]
    blank0 = [rbk[f"K{k}" if f"K{k}" in rbk else str(k)]["summary"]["trivia_0shot_blank_rate"] * 100 for k in ks]
    cloze = [rbk[f"K{k}" if f"K{k}" in rbk else str(k)]["summary"]["stem_cloze_acc"] * 100 for k in ks]
    mcq = [rbk[f"K{k}" if f"K{k}" in rbk else str(k)]["summary"]["stem_mcq_acc"] * 100 for k in ks]

    ax.plot(ks, triv2, "-o", color=PAL["crimson"], linewidth=2.6, markersize=6, label="Trivia 2-Shot (0% blank confound)")
    ax.plot(ks, cloze, "-s", color=PAL["cobalt"], linewidth=2.2, markersize=5.5, label="STEM Cloze (format-free)")
    ax.plot(ks, mcq, "--^", color=PAL["teal"], linewidth=1.9, markersize=5.5, label="STEM MCQ (letter format)")
    ax.plot(ks, triv0, ":d", color=PAL["slate"], linewidth=1.6, markersize=5, label="Trivia 0-Shot (raw)")
    ax.bar(ks, blank0, width=2.2, color=PAL["amber"], alpha=0.35, label="0-Shot ' __' blank rate")
    ax.axvline(32, color=PAL["crimson"], linestyle=":", linewidth=1.4, alpha=0.8)
    ax.annotate("K=32 (-19.3B MoE):\n95% Trivia intact\n(-59pp cliff at K=40)",
                xy=(32, 95), xytext=(15.5, 53),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2),
                fontsize=8.2, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PAL["crimson"], alpha=0.95))
    ax.set_title("B. Anti-Confound Carving: 95% Trivia Survives -19.3B Middle MoEs", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Stripped Middle MoE Layers K  (0.0001–0.0004% bias-only cal)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Accuracy / Rate (%)", fontsize=9.5, color=PAL["ink"])
    ax.set_xticks(ks)
    ax.set_ylim(-3, 108)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    # --- Panel C: Surgical Asymmetric Early-vs-Late Double Dissociation ---
    ax = axes[1, 0]
    _style_ax(ax)
    asym_map = d_asym.get("results_by_spec") or d_asym.get("carves") or d_asym.get("results") or {}
    specs = [
        ("asym_L12_31", "K=20\nCut Early\nL12..15"),
        ("asym_L16_35", "K=20\nCut Late\nL32..35"),
        ("asym_L8_35", "K=28\nCut Early\nL8..11"),
        ("asym_L12_39", "K=28\nCut Late\nL36..39"),
        ("asym_L4_39", "K=36\nCut Early\nL4..7"),
        ("asym_L8_43", "K=36\nCut Late\nL40..43"),
    ]
    x = np.arange(len(specs))
    w = 0.25
    t2_vals, mcq_vals, cpu_vals = [], [], []
    for sp, _ in specs:
        rec = asym_map[sp]
        t2_vals.append(rec["anti_confound_trivia"]["two_shot"]["top1_acc"] * 100)
        mcq_vals.append(rec["anti_confound_stem"]["mcq"]["acc"] * 100)
        cpu_vals.append(rec["carving_row"]["cpu_mean"] * 100)

    ax.bar(x - w, t2_vals, width=w, color=PAL["crimson"], label="Trivia 2-Shot (%)")
    ax.bar(x, mcq_vals, width=w, color=PAL["teal"], label="STEM MCQ (%)")
    ax.bar(x + w, cpu_vals, width=w, color=PAL["cobalt"], label="CPU Reasoning Mean (%)")
    for idx in (1.5, 3.5):
        ax.axvline(idx, color=PAL["slate"], linestyle="--", linewidth=0.9, alpha=0.5)
    ax.annotate("MCQ cliff\n55%→22%", xy=(3.0, 23), xytext=(3.18, 56),
                arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.2),
                fontsize=7.8, fontweight="bold", color=PAL["teal"], ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["teal"], alpha=0.96))
    ax.annotate("Trivia cliff\n80%→43%", xy=(5 - w, 45), xytext=(4.85, 76),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2),
                fontsize=7.8, fontweight="bold", color=PAL["crimson"], ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["crimson"], alpha=0.96))
    ax.set_title("C. Early-vs-Late Shell Double Dissociation (Exact Param-Matched)", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in specs], fontsize=8.0)
    ax.set_ylabel("Score (%)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(fontsize=8.0, ncol=3, loc="upper center", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel D: 48-Layer White-Box Logit Lens (Two-Shot Trivia) ---
    ax = axes[1, 1]
    _style_ax(ax)
    ax.axvspan(40, 46, color="#FEF2F2", alpha=0.9, zorder=0, label="Late Shell L40..46 Factual Ignition")
    ll_specs = [
        ("intact_K0", "Intact K=0 (61.1 GB, peak L46 = 0.948)", PAL["ink"], "-", 2.6),
        ("sym_K32", "Stripped K=32 L8..39 (22.4 GB, peak L46 = 0.824)", PAL["cobalt"], "-", 2.4),
        ("asym_L4_39", "Cut Early L4..7 (keeps L40..43, peak = 0.676)", PAL["teal"], "--", 2.0),
        ("asym_L8_43", "Cut Late L40..43 (flatlines L40..43, peak = 0.396)", PAL["crimson"], "-", 2.4),
    ]
    layers = np.arange(48)
    for key, label, col, ls, lw in ll_specs:
        probs = np.asarray(d_ll["models"][key]["trajectory"]["two_shot"]["mean_p_gold"], dtype=float)
        ax.plot(layers, probs, label=label, color=col, linestyle=ls, linewidth=lw)
    ax.annotate("L0..38 flat (<0.08)\nacross 39 layers!", xy=(22, 0.05), xytext=(8, 0.35),
                arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=1.1),
                fontsize=8.2, color=PAL["slate"],
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PAL["grid"], alpha=0.92))
    ax.set_title("D. 48-Layer Logit Lens: Factual Recall Ignites Exclusively at L40..46", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Decoder Layer Index (Qwen3-30B-A3B-Base, 48 Layers)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Mean Gold Answer Probability  P(gold)", fontsize=9.5, color=PAL["ink"])
    ax.set_xlim(0, 47)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(fontsize=7.7, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=PAL["grid"])

    fig.suptitle(
        "Inverted 4-Shell MoE Anatomy: Qwen3-30B-A3B Evacuates Both Induction & Factual Retrieval to Outer Shells",
        fontsize=13, fontweight="bold", color=PAL["ink"], y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig2_proteins_unlock(
    p17a2: Path,
    p_duality: Path,
    out_path: Path,
) -> Path | None:
    if not (p17a2.is_file() and p_duality.is_file()):
        return None
    d2 = json.loads(p17a2.read_text())
    dd = json.loads(p_duality.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    fig.patch.set_facecolor(PAL["bg"])

    # --- Panel A: Proteins 1000M Finite-Temperature C1a Unlock ---
    ax = axes[0, 0]
    _style_ax(ax)
    cells = [c for c in d2["proteins_cells"] if not c.get("is_row_shuffle")]
    rs_cell = [c for c in d2["proteins_cells"] if c.get("is_row_shuffle")]

    def _series(scope: str, rms: bool):
        pts = sorted(
            [(float(c["beta"]), float(c["eval_l64"])) for c in cells
             if c["scope"] == scope and bool(c["pre_readout_rmsnorm"]) == rms],
            key=lambda x: x[0],
        )
        return [p[0] for p in pts], [p[1] for p in pts]

    bx, by = _series("top8_ind_L6_8", False)
    ax.plot(bx, by, "-o", color=PAL["crimson"], lw=2.8, ms=7, label="Top-8 Ind Heads (5.6%), no RMSNorm")
    bx2, by2 = _series("all_L0_11", False)
    ax.plot(bx2, by2, "--s", color=PAL["cobalt"], lw=1.8, ms=5.5, alpha=0.85, label="All 144 Heads (L0..11), no RMSNorm")
    bx3, by3 = _series("top8_ind_L6_8", True)
    ax.plot(bx3, by3, ":^", color=PAL["slate"], lw=1.8, ms=5.5, alpha=0.85, label="Top-8 Ind Heads, with RMSNorm")
    if rs_cell:
        ax.scatter([rs_cell[0]["beta"]], [rs_cell[0]["eval_l64"]], marker="X", s=130, color=PAL["ink"], zorder=6,
                   label=f"RowShuffle(Proteins) @ β=8 ({rs_cell[0]['eval_l64']:.3f})")
    ax.axhline(1.0, color=PAL["slate"], ls=":", lw=1.0, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ax.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "4", "8"])
    ax.annotate("Critical Unlock\nβ=2 (rms1): 0.31\nβ=4 (rms0): 0.36\nβ=8 (rms0): 0.30",
                xy=(8.0, 0.296), xytext=(2.4, 0.54),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.3),
                fontsize=8.0, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PAL["crimson"], alpha=0.96))
    ax.set_title("A. Frozen Proteins 1000M Unlocks C1a via Top-8 Head Cooling", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Inverse Temperature Multiplier β (log₂ scale, ZERO weight updates)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("C1a Linear Regression MSE (4× OOD L=64)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylim(0.15, 1.32)
    ax.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    # --- Panel B: Pure Temperature Duality (C1a vs C2 at matched rms1) ---
    ax = axes[0, 1]
    _style_ax(ax)
    dfact = [r for r in dd["proteins_duality_factorial"] if not r["is_row_shuffle"]]
    betas = [1.0, 2.0, 4.0, 8.0]
    c1a_rms1 = [next(r["eval_l64"] for r in dfact if r["task"] == "c1a" and r["pre_readout_rmsnorm"] and r["beta"] == b) for b in betas]
    c2_rms1 = [next(r["eval_l64"] for r in dfact if r["task"] == "c2" and r["pre_readout_rmsnorm"] and r["beta"] == b) for b in betas]
    c2_l16 = [next(r["eval_l16"] for r in dfact if r["task"] == "c2" and r["pre_readout_rmsnorm"] and r["beta"] == b) for b in betas]

    ax.plot(betas, c2_rms1, "-o", color=PAL["crimson"], lw=2.6, ms=7, label="C2 Haar-LDS (4× OOD L=64, rms1)")
    ax.plot(betas, c1a_rms1, "-s", color=PAL["cobalt"], lw=2.6, ms=7, label="C1a Linear Reg (4× OOD L=64, rms1)")
    ax.plot(betas, c2_l16, "--^", color=PAL["teal"], lw=1.8, ms=5.5, label="C2 Haar-LDS (In-Dist L=16, rms1)")
    ax.axhline(1.0, color=PAL["slate"], ls=":", lw=1.0, alpha=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(betas)
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.annotate("C2 OOD blows up\n0.38 → 1.98", xy=(8.0, 1.977), xytext=(2.6, 1.68),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2),
                fontsize=8.2, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["crimson"], alpha=0.95))
    ax.annotate("C1a unlocks\n1.01 → 0.47", xy=(8.0, 0.473), xytext=(3.0, 0.62),
                arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=1.2),
                fontsize=8.2, fontweight="bold", color=PAL["cobalt"],
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["cobalt"], alpha=0.95))
    ax.set_title("B. Temperature Duality (Matched RMSNorm): Cooling Flips C2 → C1a", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Inverse Temperature Multiplier β on Top-8 Induction Heads", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Task MSE (lower is better)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylim(0.05, 2.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    # --- Panel C: Entropy- & Layer-Matched C2 Induction-Head Knockouts ---
    ax = axes[1, 0]
    _style_ax(ax)
    ks = [0, 1, 2, 4, 8]
    ko_eng = d2["c2_knockouts"]["english_1000M"]
    ko_prt = d2["c2_knockouts"]["proteins_1000M"]

    eng_top = [ko_eng["base_mse"]] + [ko_eng["by_k"][str(k)]["topk_mse"] for k in (1, 2, 4, 8)]
    eng_rnd = [ko_eng["base_mse"]] + [ko_eng["by_k"][str(k)]["rand_mean"] for k in (1, 2, 4, 8)]
    prt_top = [ko_prt["base_mse"]] + [ko_prt["by_k"][str(k)]["topk_mse"] for k in (1, 2, 4, 8)]
    prt_rnd = [ko_prt["base_mse"]] + [ko_prt["by_k"][str(k)]["rand_mean"] for k in (1, 2, 4, 8)]

    ax.plot(ks, eng_top, "-o", color=PAL["crimson"], lw=2.6, ms=6.5, label="English 1000M: Top-k Ind KO (18.3×, +43.7σ)")
    ax.plot(ks, eng_rnd, "--o", color=PAL["crimson"], lw=1.5, ms=4.5, alpha=0.5, label="English 1000M: Entropy-Matched Random")
    ax.plot(ks, prt_top, "-s", color=PAL["cobalt"], lw=2.6, ms=6.5, label="Proteins 1000M: Top-k Ind KO (17.4×, +16.7σ)")
    ax.plot(ks, prt_rnd, "--s", color=PAL["cobalt"], lw=1.5, ms=4.5, alpha=0.5, label="Proteins 1000M: Entropy-Matched Random")
    ax.set_title("C. Causal C2 Head Knockouts (Layer & Entropy Matched)", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Number of Ablated Attention Heads k  (out of 144 heads)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("C2 Haar-LDS MSE (L=64)", fontsize=9.5, color=PAL["ink"])
    ax.set_xticks(ks)
    ax.set_ylim(0.05, 1.52)
    ax.legend(fontsize=7.7, loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    # --- Panel D: 0-Forward-Pass Weight-Space Showdown (Phi_kcomp vs Wang vs Bento) ---
    ax = axes[1, 1]
    _style_ax(ax)
    mlm_by_id = {r["model_id"]: r for r in dd["mlm_trap"]}
    p1_items = p17a2.parent.parent / "exp17a_full_p1" / "17a1_phase_diagram" / "items"
    r_int = json.loads((p1_items / "genesis_integers_1000M.json").read_text())
    r_prt = json.loads((p1_items / "genesis_proteins_1000M.json").read_text())
    r_eng = json.loads((p1_items / "genesis_english_1000M.json").read_text())

    names = [
        "Integers 1B\n(Hard Null\nFAIL)",
        "RoBERTa\n(Bidir MLM\nFAIL)",
        "ESM-2 150M\n(Bidir MLM\nFAIL)",
        "Proteins 1B\n(Causal AR\nUNLOCK)",
        "English 1B\n(Causal AR\nPASS)",
    ]
    phi_vals = [
        float(r_int["phi_kcomp"]),
        float(mlm_by_id["roberta_base"]["phi_kcomp_mask_agnostic"]),
        float(mlm_by_id["esm2_t30_150M"]["phi_kcomp_mask_agnostic"]),
        float(r_prt["phi_kcomp"]),
        float(r_eng["phi_kcomp"]),
    ]
    wang_vals = [
        float(r_int["phi_wang_unsigned"]),
        float(mlm_by_id["roberta_base"]["phi_wang_unsigned"]),
        float(mlm_by_id["esm2_t30_150M"]["phi_wang_unsigned"]),
        float(r_prt["phi_wang_unsigned"]),
        float(r_eng["phi_wang_unsigned"]),
    ]
    bento_vals = [
        float(r_int["phi_bento_single_head"]),
        float(mlm_by_id["roberta_base"]["phi_bento_single_head"]),
        float(mlm_by_id["esm2_t30_150M"]["phi_bento_single_head"]),
        float(r_prt["phi_bento_single_head"]),
        float(r_eng["phi_bento_single_head"]),
    ]

    x = np.arange(len(names))
    w = 0.26
    ax.bar(x - w, phi_vals, width=w, color=PAL["crimson"], label="Φ_K-comp (Ours: Signed 2-Layer Wilson Loop)")
    ax.bar(x, wang_vals, width=w, color=PAL["cobalt"], label="Wang (2608.22007) Unsigned K-Comp")
    ax.bar(x + w, bento_vals, width=w, color=PAL["amber"], label="Bento (2611.12206) Single-Head")
    ax.axvline(2.5, color=PAL["slate"], ls="--", lw=1.2, alpha=0.75)
    ax.annotate("Wang (0.38) & Bento (0.81)\nINVERT on Integers Null!\nΦ_K-comp = 0.043 (10× lower)",
                xy=(0.1, 0.81), xytext=(1.15, 0.90),
                arrowprops=dict(arrowstyle="->", color=PAL["ink"], lw=1.1),
                fontsize=7.6, fontweight="bold", color=PAL["ink"], ha="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec=PAL["amber"], alpha=0.96))
    ax.set_title("D. Zero-Forward-Pass Showdown: Only Signed Φ Separates All Nulls", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylabel("Weight-Space Order Parameter", fontsize=9.5, color=PAL["ink"])
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    fig.suptitle(
        "Finite-Temperature Phase Unlock of Frozen Proteins 1000M, Causal C2 Knockouts & The MLM Trap",
        fontsize=13, fontweight="bold", color=PAL["ink"], y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig1_phi_phase_diagram(p17a1: Path, out_path: Path) -> Path | None:
    if not p17a1.is_file():
        return None
    d1 = json.loads(p17a1.read_text())
    rows = d1["rows"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    fig.patch.set_facecolor(PAL["bg"])

    # --- Panel A: Genesis Developmental Nucleation (0M -> 1000M) ---
    ax = axes[0, 0]
    _style_ax(ax)
    gen_specs = [
        ("english", "English 88M (Species II @ 30M)", PAL["crimson"], "-o", 2.7),
        ("proteins", "UniRef50 Proteins 88M (Nucleates @ 100M)", PAL["cobalt"], "-s", 2.5),
        ("integers", "Mixed Integers 88M (Hard Null, fails C1a/C2)", PAL["slate"], "--^", 2.0),
    ]
    for u, lbl, col, fmt, lw in gen_specs:
        pts = sorted(
            [(max(0.3, float(r["tokens_m"])), float(r["phi_kcomp"])) for r in rows
             if r["family"] == "genesis" and r["universe"] == u],
            key=lambda x: x[0],
        )
        ax.plot([p[0] for p in pts], [p[1] for p in pts], fmt, color=col, lw=lw, ms=6.2, label=lbl)
    ax.axvspan(10, 30, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.annotate("Exact Species-II\nNucleation (33× jump)\nmatches Shuffled-P2!",
                xy=(30, 0.185), xytext=(2.2, 0.30),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2),
                fontsize=8.0, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["crimson"], alpha=0.96))
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3, 10, 30, 100, 300, 1000])
    ax.set_xticklabels(["0M", "1M", "3M", "10M", "30M", "100M", "300M", "1B"])
    ax.set_ylim(-0.02, 0.54)
    ax.set_title("A. Zero-Forward-Pass Nucleation Across 3 Alien Pretraining Universes", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Pretraining Tokens (matched 88M architecture)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Signed 2-Layer Wilson Loop  Φ_K-comp", fontsize=9.5, color=PAL["ink"])
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel B: Pythia 70M -> 12B Universal Scaling Trajectories ---
    ax = axes[0, 1]
    _style_ax(ax)
    pythia_scales = [
        ("70m", "Pythia-70M", "#9CA3AF", ":", 1.5),
        ("160m", "Pythia-160M", "#6B7280", "-.", 1.6),
        ("410m", "Pythia-410M", PAL["crimson"], "-", 2.6),
        ("1b", "Pythia-1B", PAL["amber"], "--", 1.8),
        ("2.8b", "Pythia-2.8B", PAL["cobalt"], "-", 2.3),
        ("6.9b", "Pythia-6.9B", PAL["teal"], "-.", 2.0),
        ("12b", "Pythia-12B", PAL["plum"], "-", 2.3),
    ]
    for sc, lbl, col, ls, lw in pythia_scales:
        pts = sorted(
            [(max(0.5, float(r["tokens_m"]) / 1000.0), float(r["phi_kcomp"])) for r in rows
             if r["family"] == "pythia" and r["scale"] == sc],
            key=lambda x: x[0],
        )
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle=ls, marker="o", ms=4.5, color=col, lw=lw, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 2, 8, 32, 100, 300])
    ax.set_xticklabels(["step0", "2B", "8B", "32B", "100B", "300B"])
    ax.set_ylim(-0.02, 0.54)
    ax.set_title("B. Universal Platonic Emergence Across Pythia 70M → 12B (58 Ckpts)", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Pile Pretraining Tokens (log scale)", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Signed 2-Layer Wilson Loop  Φ_K-comp", fontsize=9.5, color=PAL["ink"])
    ax.legend(fontsize=7.6, ncol=2, loc="upper left", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel C: 95-Checkpoint Head-to-Head AUROC Benchmark ---
    ax = axes[1, 0]
    _style_ax(ax)
    ab = d1["auroc_baselines_with_integers_neg"]
    metrics = [
        ("phi_kcomp", "Φ_K-comp (Ours)\nSigned 2L Wilson Loop", PAL["crimson"]),
        ("phi_platonic", "Φ_Platonic (Ours)\nSigned 2L × P_prev", "#E11D48"),
        ("tau_k_max", "τ_K (Ours)\nOp-Norm Coupling", PAL["cobalt"]),
        ("phi_bento_single_head", "Bento (2611.12206)\nSingle-Head RoPE ρ", PAL["amber"]),
        ("max_abs_ov_id", "|OV_id|\nUnsigned Single-Head", PAL["teal"]),
        ("phi_wang_unsigned", "Wang (2608.22007)\nUnsigned K-Comp", PAL["slate"]),
    ]
    y_pos = np.arange(len(metrics))[::-1]
    vals = [float(ab[k]["auroc"]) for k, _, _ in metrics]
    cols = [c for _, _, c in metrics]
    bars = ax.barh(y_pos, vals, height=0.62, color=cols, edgecolor="none")
    for yp, val in zip(y_pos, vals):
        ax.text(min(val + 0.012, 1.01), yp, f"{val:.4f}", va="center", ha="left",
                fontsize=9.0, fontweight="bold", color=PAL["ink"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in metrics], fontsize=8.3)
    ax.set_xlim(0.5, 1.13)
    ax.axvline(1.0, color=PAL["crimson"], ls=":", lw=1.1, alpha=0.7)
    ax.set_title("C. 95-Checkpoint AUROC Showdown (n_pos=33, n_neg=23 incl. Integers)", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("AUROC (higher is better; perfect = 1.0000, p = 1.37×10⁻¹⁰)", fontsize=9.5, color=PAL["ink"])

    # --- Panel D: 2D Phase Diagram (Phi_K-comp vs Empirical Attention Logit RMS) ---
    ax = axes[1, 1]
    _style_ax(ax)
    emp_rows = [r for r in rows if r.get("empirical_logit_rms") is not None]
    ax.axhspan(1.0, 10.0, color="#ECFDF5", alpha=0.85, zorder=0, label="Critical Fock Band (RMS ∈ [1, 10])")
    ax.axhspan(30.0, 6000.0, color="#FEF2F2", alpha=0.7, zorder=0, label="Intact-MLP Tropical Freeze-Out (RMS > 30)")
    label_offsets = {
        "anchor_feynman_v2": (-0.18, 1.35, "Feynman v2\n(0-SGD, 1.00)"),
        "genesis_english_1000M": (0.03, 0.72, "English 1B"),
        "genesis_proteins_1000M": (0.03, 0.72, "Proteins 1B\n(unlocks @ β=4..8)"),
        "genesis_integers_1000M": (0.04, 1.10, "Integers 1B\n(Null, RMS=40)"),
        "anchor_qwen3_30b": (0.03, 1.25, "Qwen3-30B"),
        "anchor_qwen25_7b": (0.03, 1.30, "Qwen2.5-7B"),
        "anchor_olmoe_1b_7b": (0.03, 0.65, "OLMoE-1B-7B"),
        "pythia_410m_step143000": (0.03, 0.72, "Pythia-410M\n(RMS=3438! →\n0.153 MLP-free)"),
        "pythia_2.8b_step143000": (0.03, 0.65, "Pythia-2.8B (378)"),
        "pythia_6.9b_step143000": (0.03, 1.30, "Pythia-6.9B (708)"),
    }
    for r in emp_rows:
        cid = r["ckpt_id"]
        px, py = float(r["phi_kcomp"]), float(r["empirical_logit_rms"])
        is_pythia = cid.startswith("pythia_")
        is_null = bool(r["is_null"])
        col = PAL["slate"] if is_null else (PAL["amber"] if is_pythia else PAL["crimson"])
        mk = "X" if is_null else ("D" if is_pythia else "o")
        ax.scatter([px], [py], color=col, marker=mk, s=95, zorder=5, edgecolors="white", linewidths=0.8)
        if cid in label_offsets:
            dx, ym, txt = label_offsets[cid]
            ax.annotate(txt, xy=(px, py), xytext=(px + dx, py * ym),
                        fontsize=7.6, fontweight="bold" if not is_null else "normal",
                        color=PAL["ink"],
                        arrowprops=dict(arrowstyle="-", color=PAL["slate"], lw=0.7, alpha=0.6))
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.08)
    ax.set_ylim(0.5, 8000)
    ax.set_title("D. 2D Phase Space: Pythia's Intact MLP Explosion vs Fock Band", fontsize=11, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Signed 2-Layer Wilson Loop  Φ_K-comp", fontsize=9.5, color=PAL["ink"])
    ax.set_ylabel("Empirical Pre-Softmax Attention Logit RMS (log scale)", fontsize=9.5, color=PAL["ink"])
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor=PAL["grid"])

    fig.suptitle(
        "Weight-Only Phase Law of Platonic Operators: Perfect AUROC = 1.0000 Across 95 Checkpoints",
        fontsize=13, fontweight="bold", color=PAL["ink"], y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig3_gauge_showdown(
    p_pair1: Path,
    p_pair2: Path,
    p_kv: Path,
    out_path: Path,
) -> Path | None:
    if not (p_pair1.is_file() and p_pair2.is_file() and p_kv.is_file()):
        return None
    d1 = json.loads(p_pair1.read_text())["outcome_diagnostics"]
    d2 = json.loads(p_pair2.read_text())["outcome_diagnostics"]
    dkv = json.loads(p_kv.read_text())["alignment"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    fig.patch.set_facecolor(PAL["bg"])

    # --- Panel A: MLP ROM Unmasking (Grassmannian mean_cos2 Haar z-score) ---
    ax = axes[0, 0]
    _style_ax(ax)
    modes = [
        ("R_platos_key_intact", "Intact\n(+ MLPs)"),
        ("R_platos_key_attn_only_slice", "Attn-Only\n(Slice)"),
        ("R_platos_key_attn_only_full", "Attn-Only\n(Full)"),
    ]
    x = np.arange(len(modes))
    w = 0.34
    z1_64 = [float(d1["per_mode_overlap"][m]["mean_cos2_haar_z"]) for m, _ in modes]
    z2_64 = [float(d2["per_mode_overlap"][m]["mean_cos2_haar_z"]) for m, _ in modes]
    ax.bar(x - w / 2, z1_64, width=w, color=PAL["crimson"], label="Pair 1: Qwen2.5-7B ↔ Llama-3.1-8B (k=64)")
    ax.bar(x + w / 2, z2_64, width=w, color=PAL["cobalt"], label="Pair 2: Qwen2.5-7B ↔ Qwen3-30B-Base (k=64)")
    ax.axhline(2.0, color=PAL["slate"], ls="--", lw=1.0, alpha=0.7, label="2σ significance threshold")
    ax.axhline(0.0, color=PAL["ink"], lw=0.7)
    for xi, (v1, v2) in enumerate(zip(z1_64, z2_64)):
        ax.text(xi - w / 2, v1 + (0.35 if v1 >= 0 else -0.8), f"{v1:+.1f}σ", ha="center", va="bottom" if v1 >= 0 else "top", fontsize=8.3, fontweight="bold", color=PAL["crimson"])
        ax.text(xi + w / 2, v2 + (0.35 if v2 >= 0 else -0.8), f"{v2:+.1f}σ", ha="center", va="bottom" if v2 >= 0 else "top", fontsize=8.3, fontweight="bold", color=PAL["cobalt"])
    ax.annotate("At k=256 (Llama): +34.0σ!\nAt k=128 (Qwen3): +10.3σ!",
                xy=(0.83, 8.1), xytext=(-0.36, 5.4),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.1),
                fontsize=7.7, fontweight="bold", color=PAL["ink"],
                bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec=PAL["crimson"], alpha=0.96))
    ax.set_title("A. MLP ROM Unmasking: Stripping MLPs Reveals Shared Attention Subspace", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in modes], fontsize=8.8)
    ax.set_ylabel("Grassmannian Subspace Overlap z-score vs Haar", fontsize=9.2, color=PAL["ink"])
    ax.set_ylim(-3.2, 13.6)
    ax.set_yticks([-2, 0, 2, 4, 6, 8, 10])
    ax.legend(fontsize=7.6, loc="upper center", ncol=1, frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel B: 2-Seed O(r) Symmetry Proof (Pointwise rho_k vs Grassmannian cos2) ---
    ax = axes[0, 1]
    _style_ax(ax)
    s1 = d1["seed_stability_summary"]
    s2 = d2["seed_stability_summary"]
    cats = ["Pointwise ρ_64\n(Seed 1 vs Seed 2)", "Grassmannian cos²_64\n(U_seed-Invariant)", "Grassmannian max_k\n(Full Active Subspace)"]
    y1 = [float(s1["s1_vs_s2_rho_k_haar_z"]), float(s1["s1_vs_s2_mean_cos2_haar_z"]), float(s1["s1_vs_s2_max_mean_cos2_haar_z"])]
    y2 = [float(s2["s1_vs_s2_rho_k_haar_z"]), float(s2["s1_vs_s2_mean_cos2_haar_z"]), float(s2["s1_vs_s2_max_mean_cos2_haar_z"])]
    x = np.arange(len(cats))
    ax.bar(x - w / 2, y1, width=w, color=PAL["crimson"], label="Pair 1: Qwen2.5-7B ↔ Llama-3.1-8B")
    ax.bar(x + w / 2, y2, width=w, color=PAL["cobalt"], label="Pair 2: Qwen2.5-7B ↔ Qwen3-30B-Base")
    ax.axhline(2.0, color=PAL["slate"], ls="--", lw=1.0, alpha=0.7)
    for xi, (v1, v2) in enumerate(zip(y1, y2)):
        ax.text(xi - w / 2, max(v1, 0) + 1.8, f"{v1:+.1f}σ", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PAL["crimson"])
        ax.text(xi + w / 2, max(v2, 0) + 1.8, f"{v2:+.1f}σ", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PAL["cobalt"])
    ax.set_title("B. Exact O(r) Symmetry: Same Subspace (+89σ), Arbitrary Internal Basis", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Alignment z-score vs Haar Null", fontsize=9.2, color=PAL["ink"])
    ax.set_ylim(-6, 102)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel C: Zero-SGD Input-Locked Functional Orthogonality (Both Pairs!) ---
    ax = axes[1, 0]
    _style_ax(ax)
    g1_c1a = d1["input_locked_summary"]["per_task"]["c1a"]["gauges"]
    g1_c2 = d1["input_locked_summary"]["per_task"]["c2"]["gauges"]
    g2_c1a = d2["input_locked_summary"]["per_task"]["c1a"]["gauges"]
    g2_c2 = d2["input_locked_summary"]["per_task"]["c2"]["gauges"]

    groups = [
        "Llama C1a\n(Zero-SGD W_in)",
        "Llama C2\n(Zero-SGD W_in)",
        "Qwen3 C1a\n(Zero-SGD W_in)",
        "Qwen3 C2\n(Zero-SGD W_in)",
    ]
    tt_skill = [
        g1_c1a["R_test_tone_entry"]["skill_vs_native"] * 100,
        g1_c2["R_test_tone_entry"]["skill_vs_native"] * 100,
        g2_c1a["R_test_tone_entry"]["skill_vs_native"] * 100,
        g2_c2["R_test_tone_entry"]["skill_vs_native"] * 100,
    ]
    pk_int = [
        max(0.0, g1_c1a["R_platos_key_intact"]["skill_vs_native"] * 100),
        max(0.0, g1_c2["R_platos_key_intact"]["skill_vs_native"] * 100),
        max(0.0, g2_c1a["R_platos_key_intact"]["skill_vs_native"] * 100),
        max(0.0, g2_c2["R_platos_key_intact"]["skill_vs_native"] * 100),
    ]
    pk_ao = [
        max(0.0, g1_c1a["R_platos_key_attn_only_full"]["skill_vs_native"] * 100),
        max(0.0, g1_c2["R_platos_key_attn_only_full"]["skill_vs_native"] * 100),
        max(0.0, g2_c1a["R_platos_key_attn_only_full"]["skill_vs_native"] * 100),
        max(0.0, g2_c2["R_platos_key_attn_only_full"]["skill_vs_native"] * 100),
    ]
    x = np.arange(len(groups))
    bw = 0.26
    ax.bar(x - bw, tt_skill, width=bw, color=PAL["crimson"], label="R_test_tone (Zero-Text Physics Gauge)")
    ax.bar(x, pk_int, width=bw, color=PAL["amber"], label="R_platos_key (Intact English Gauge)")
    ax.bar(x + bw, pk_ao, width=bw, color=PAL["teal"], label="R_platos_key (MLP-Free English Gauge)")
    z_labels = ["+1561σ", "+51σ", "+1435σ", "+125σ"]
    for xi, (v, zl) in enumerate(zip(tt_skill, z_labels)):
        ax.text(xi - bw, v + 2.0, f"{v:.0f}%\n({zl})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PAL["crimson"])
    ax.annotate("ALL Plato's Key gauges:\n≤ 3.7% skill (indistinguishable\nfrom random orthogonal!)\nReverse PopQA: R_PK 94–100%, R_TT 0σ",
                xy=(1.5, 4.5), xytext=(1.75, 42),
                arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=1.1),
                fontsize=7.7, fontweight="bold", color=PAL["ink"], ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PAL["slate"], alpha=0.95))
    ax.set_title("C. Zero-SGD Input-Locked Transfer: 96–100% vs ≤3.7% Orthogonal Split", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylabel("Transferred Physics Skill (% of Native Ceiling)", fontsize=9.2, color=PAL["ink"])
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel D: 17C.3 Direct Weight-Space Operator Conjugation (Feynman v2 <-> ar_assoc) ---
    ax = axes[1, 1]
    _style_ax(ax)
    w_names = [
        "W_V Subspace\n(Value Write)",
        "Rᵀ W_OV R\n(Full OV Circuit)",
        "W_K Subspace\n(Key Match)",
        "Rᵀ W_QK R\n(Full QK Circuit)",
    ]
    w_zs = [
        float(dkv["V_z_score"]),
        float(dkv["ov_op_z_score"]),
        float(dkv["K_z_score"]),
        float(dkv["qk_op_z_score"]),
    ]
    w_cols = [PAL["crimson"], PAL["cobalt"], PAL["teal"], PAL["plum"]]
    y_pos = np.arange(len(w_names))[::-1]
    ax.barh(y_pos, w_zs, height=0.58, color=w_cols)
    for yp, zv in zip(y_pos, w_zs):
        ax.text(zv + 0.8, yp, f"+{zv:.2f}σ", va="center", ha="left", fontsize=9.2, fontweight="bold", color=PAL["ink"])
    ax.axvline(3.0, color=PAL["slate"], ls="--", lw=1.0, alpha=0.7)
    ax.text(3.6, 0.08, "3σ", fontsize=8.0, color=PAL["slate"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(w_names, fontsize=8.6)
    ax.set_xlim(0, 49.5)
    ax.set_title("D. 17C.3 Direct Weight-Space Conjugation (0-SGD Feynman ↔ Integers)", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Direct Parameter-Space Alignment z-score vs 50 Haar Draws (Mid-Gauge R²=0.809)", fontsize=8.8, color=PAL["ink"])

    fig.suptitle(
        "The Dual-Gauge Geometry of LLMs: MLP-Masked Shared Attention Spine (+34σ), Functional Orthogonality & Weight Conjugation",
        fontsize=12.6, fontweight="bold", color=PAL["ink"], y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig5_pentagram_and_pythia(
    results_root: Path,
    out_path: Path,
) -> Path | None:
    p_pent_dir = results_root / "exp17a_full_p2" / "17a5_pentagram" / "items"
    p_17a2 = results_root / "exp17a_full_p2" / "17a2_beta_unlock.json"
    p_17a3 = results_root / "exp17a_full_p2" / "17a3_two_species.json"
    p_17d3 = results_root / "exp17d_colab_v3" / "exp17d_v3" / "proteins_reliability_and_stitch.json"
    p_pythia_dir = results_root / "exp17a_full_p1" / "17a4_pythia_autopsy" / "items"
    if not (p_pent_dir.is_dir() and p_17a3.is_file() and p_pythia_dir.is_dir()):
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=220)
    fig.patch.set_facecolor(PAL["bg"])

    # --- Panel A: 6-Node Zero-Ontology Rigid Procrustes Matrix (C1a L=64, n_perm=50) ---
    ax = axes[0, 0]
    nodes = [
        ("feynman_v2", "Feynman v2\n(0-SGD)"),
        ("english_1000M", "English 1B\n(88M)"),
        ("proteins_1000M", "Proteins 1B\n(β*=8)"),
        ("qwen3_30b", "Qwen3-30B\n(MoE)"),
        ("pythia_410m", "Pythia-410M\n(NeoX)"),
        ("musicgen_medium", "MusicGen\n(Audio)"),
    ]
    n_idx = {nid: i for i, (nid, _) in enumerate(nodes)}
    N = len(nodes)
    mat_mse = np.full((N, N), np.nan, dtype=float)
    mat_pass = np.zeros((N, N), dtype=bool)
    mat_intact = np.full(N, np.nan, dtype=float)

    def _fill_pair(na: str, nb: str, st: dict[str, Any]) -> None:
        if na not in n_idx or nb not in n_idx:
            return
        ia, ib = n_idx[na], n_idx[nb]
        if np.isnan(mat_intact[ia]) or float(st["intact_a"]) < mat_intact[ia]:
            mat_intact[ia] = float(st["intact_a"])
        if np.isnan(mat_intact[ib]) or float(st["intact_b"]) < mat_intact[ib]:
            mat_intact[ib] = float(st["intact_b"])
        p_ab = st["a_to_b"]["procrustes"]
        p_ba = st["b_to_a"]["procrustes"]
        mat_mse[ia, ib] = float(p_ab["stitched_mse"])
        mat_pass[ia, ib] = bool(p_ab["airtight_pass"])
        mat_mse[ib, ia] = float(p_ba["stitched_mse"])
        mat_pass[ib, ia] = bool(p_ba["airtight_pass"])

    for p in sorted(p_pent_dir.glob("*_c1a.json")):
        if p.name.startswith("null_"):
            continue
        d = json.loads(p.read_text())
        _fill_pair(d["node_a"], d["node_b"], d)

    # Override cooled Proteins edges from 17A.2 (Qwen3 <-> Proteins@beta*=8) and 17D v3 (Feynman <-> Proteins@beta*=8)
    if p_17a2.is_file():
        d2 = json.loads(p_17a2.read_text())
        st_qp = d2.get("reverse_stitch", {}).get("cooled_beta_star")
        if st_qp:
            _fill_pair("qwen3_30b", "proteins_1000M", st_qp)
    if p_17d3.is_file():
        d3v = json.loads(p_17d3.read_text())
        st_fp = d3v.get("feynman_proteins_beta8_stitch", {}).get("cooled_beta8")
        if st_fp:
            _fill_pair("feynman_v2", "proteins_1000M", st_fp)

    for i in range(N):
        mat_mse[i, i] = mat_intact[i]

    cmap = plt.get_cmap("RdYlGn_r")
    im = ax.imshow(np.clip(mat_mse, 0.10, 1.05), cmap=cmap, vmin=0.10, vmax=1.05, aspect="auto")
    for i in range(N):
        for j in range(N):
            val = mat_mse[i, j]
            if np.isnan(val):
                continue
            if i == j:
                txt = f"Native\n{val:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["ink"],
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["slate"], alpha=0.92))
            else:
                star = " ★" if mat_pass[i, j] else ""
                txt = f"{val:.2f}{star}"
                col = "white" if (val < 0.30 or val > 0.88) else PAL["ink"]
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.0,
                        fontweight="bold" if mat_pass[i, j] else "normal", color=col)
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels([lbl for _, lbl in nodes], fontsize=7.8)
    ax.set_yticklabels([lbl for _, lbl in nodes], fontsize=7.8)
    ax.set_xlabel("Target Upper Half (L_cal=16 → L_test=64, ★ = Airtight O(d) PASS, p=0.0196)", fontsize=8.5, color=PAL["ink"])
    ax.set_ylabel("Source Lower Half", fontsize=9.0, color=PAL["ink"])
    ax.set_title("A. 6-Node Zero-Ontology Rigid Procrustes Matrix (0/6 Nulls Pass)", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("C1a MSE (L=64)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.8)

    # --- Panel B: Pythia 70M -> 12B (step143k / 300B tokens) Causal Autopsy ---
    ax = axes[0, 1]
    _style_ax(ax)
    pythia_scales = ["70m", "160m", "410m", "1b", "2.8b", "6.9b", "12b"]
    present = []
    for sc in pythia_scales:
        f_end = p_pythia_dir / f"{sc}_step143000_c1a.json"
        if f_end.is_file():
            present.append((sc.upper(), json.loads(f_end.read_text())))
    x = np.arange(len(present))
    w = 0.19
    v_int = [float(r["intact_l64"]) for _, r in present]
    v_att = [float(r["attn_only_circuit_l64"]) for _, r in present]
    v_bet = [float(r["attn_only_beta_best_l64"]) for _, r in present]
    v_rs = [float(r["row_shuffle_rung1_l64"]) if r.get("row_shuffle_rung1_l64") is not None else np.nan for _, r in present]

    ax.bar(x - 1.5 * w, v_int, width=w, color=PAL["slate"], alpha=0.80, label="Intact (+Parallel MLPs, RMS 378–3438)")
    ax.bar(x - 0.5 * w, v_att, width=w, color=PAL["amber"], label="0%-MLP Attn-Only (Circuit Slice, β=1)")
    ax.bar(x + 0.5 * w, v_bet, width=w, color=PAL["crimson"], label="0%-MLP Heated β=0.25–0.5 (0 Weight Updates!)")
    ax.bar(x + 1.5 * w, v_rs, width=w, color="#D1D5DB", edgecolor=PAL["ink"], linewidth=0.7, hatch="//", label="RowShuffle + Rung 1 Null Control")
    for xi, vb in enumerate(v_bet):
        ax.text(xi + 0.5 * w, vb + 0.032, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                color=PAL["crimson"], bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
    ax.axhline(1.0, color=PAL["slate"], ls=":", lw=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Pythia-\n{lbl}" for lbl, _ in present], fontsize=8.3)
    ax.set_ylabel("C1a Linear Regression MSE (4× OOD L=64)", fontsize=9.0, color=PAL["ink"])
    ax.set_ylim(0.0, 1.38)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_title("B. Pythia 300B Autopsy: Probed Slice + β-Heating Revives Every Scale", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.legend(fontsize=7.3, ncol=2, loc="upper center", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel C: Two-Species Shuffled-P2 Boundary (17A.3 + 17D v3 Knockout) ---
    ax = axes[1, 0]
    _style_ax(ax)
    d3 = json.loads(p_17a3.read_text())
    rows3 = {r["model_id"]: r for r in d3["rows"]}
    toks = [0.3, 10.0, 30.0, 100.0, 1000.0]
    eng_s = [rows3[f"genesis_english_{m}M"]["shuffled_p2_l64"] for m in (0, 10, 30, 100, 1000)]
    prt_s = [rows3[f"genesis_proteins_{m}M"]["shuffled_p2_l64"] for m in (0, 10, 30, 100, 1000)]
    int_s = [rows3[f"genesis_integers_{m}M"]["shuffled_p2_l64"] for m in (0, 10, 30, 100, 1000)]

    ax.plot(toks, eng_s, "-o", color=PAL["crimson"], lw=2.7, ms=6.5, label="English 88M (Species I→II snap @ 30M)")
    ax.plot(toks, prt_s, "-s", color=PAL["cobalt"], lw=2.2, ms=6.0, label="Proteins 88M (β=1, Species I local)")
    ax.plot(toks, int_s, "--^", color=PAL["slate"], lw=1.8, ms=5.5, label="Integers 88M (Hard Null)")
    # Cooled Proteins point at 1000M
    prt_cool = rows3["genesis_proteins_1000M_cooled"]["shuffled_p2_l64"]
    ax.scatter([1000.0], [prt_cool], marker="D", s=95, color=PAL["teal"], zorder=6,
               label=f"Proteins 1B Cooled β*=8 ({prt_cool:.2f}, +0.17 len gain)")
    ax.annotate("", xy=(1000.0, prt_cool + 0.02), xytext=(1000.0, prt_s[-1] - 0.02),
                arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=1.6))

    # Analytical & anchor horizontal reference lines
    ax.axhline(d3["analytical_baselines"]["Local-Frenet-Lag1-Nonlinear"]["shuffled"]["64"],
               color=PAL["amber"], ls=":", lw=1.5, label="Local-Frenet-Nonlinear (1.01 — collapses!)")
    ax.axhline(rows3["feynman_v2"]["shuffled_p2_l64"], color=PAL["plum"], ls="-.", lw=1.5,
               label=f"Feynman v2 (0.22) & Qwen3-30B (0.19) ≈ RBF (0.18)")

    ax.annotate("Exact 10M→30M Snap\n(0.98 → 0.20)\nKO 2 Ind heads: 5.1× (+9.5σ)\nKO 4 Ind heads: 0.18 → 1.05!",
                xy=(30.0, 0.202), xytext=(0.38, 0.56),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.3),
                fontsize=7.6, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PAL["crimson"], alpha=0.96))
    ax.set_xscale("log")
    ax.set_xticks(toks)
    ax.set_xticklabels(["0M", "10M", "30M", "100M", "1B"])
    ax.set_ylim(0.04, 1.48)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Pretraining Tokens (88M Matched Genesis Models)", fontsize=9.0, color=PAL["ink"])
    ax.set_ylabel("Shuffled-P2 Lorenz-63 MSE (L=64)", fontsize=9.0, color=PAL["ink"])
    ax.set_title("C. Two-Species Boundary: Shuffled-P2 Separates Global Induction vs Local", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.legend(fontsize=7.0, ncol=2, loc="upper center", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel D: Exact Nilpotent Volterra Causal Floor vs Symmetric Gram (17A.3) ---
    ax = axes[1, 1]
    _style_ax(ax)
    nf = d3["nilpotent_causal_floor"]
    ks = [1, 2, 3, 4, 6, 8, 12, 16]
    sym_y = [float(nf["sym_gd_curve"][str(k)]["mse"]) for k in ks]
    cau_y = [float(nf["causal_gd_curve"][str(k)]["mse"]) for k in ks]
    opt_y = [float(nf["opt_poly_curve"][str(k)]["mse"]) for k in ks]
    exp_k = [1, 2, 4, 8]
    exp_y = [float(nf["exp13a_reference_curve"][str(k)]) for k in exp_k]

    ax.plot(ks, sym_y, "-o", color=PAL["cobalt"], lw=2.5, ms=6, label="Symmetric Gram GD (Prefix-LM → Bayes 0.012)")
    ax.plot(ks, cau_y, "-s", color=PAL["crimson"], lw=2.5, ms=6, label="Causal Volterra GD (K^L=0 → Floor 0.111)")
    ax.plot(ks, opt_y, "--^", color=PAL["teal"], lw=2.0, ms=5.5, label="Optimal Degree-K Volterra Poly (Floor 0.098)")
    ax.plot(exp_k, exp_y, "-D", color=PAL["amber"], lw=2.4, ms=7, label="Empirical Looped Qwen3-30B (Exp 13A: 0.130)")
    ax.axhline(float(nf["bayes_mmse"]), color=PAL["cobalt"], ls=":", lw=1.2, alpha=0.8)
    ax.axhline(float(nf["volterra_exp_flow"]["mse"]), color=PAL["crimson"], ls=":", lw=1.2, alpha=0.8)
    ax.annotate("Impassable Causal Floor\n(9.2× above Bayes MMSE;\nExp 13A within +0.015!)",
                xy=(8, 0.111), xytext=(6.2, 0.175),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2),
                fontsize=7.9, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PAL["crimson"], alpha=0.96))
    ax.annotate("Bayes MMSE = 0.0121", xy=(12, 0.0121), xytext=(8.8, 0.036),
                arrowprops=dict(arrowstyle="->", color=PAL["cobalt"], lw=1.1),
                fontsize=7.8, fontweight="bold", color=PAL["cobalt"])
    ax.set_xlabel("Iteration / Looping Depth K  (d=8, L=64, σ=0.1, n=2,000 trials)", fontsize=9.0, color=PAL["ink"])
    ax.set_ylabel("Linear Regression MSE (lower is better)", fontsize=9.0, color=PAL["ink"])
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 0.27)
    ax.set_title("D. Nilpotent Volterra Theorem: Causal Attention Cannot Beat 0.098", fontsize=10.8, fontweight="bold", color=PAL["ink"], pad=10)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    fig.suptitle(
        "Complete Zero-Ontology Tetrahedron, Pythia 300B Temperature Revival, Two-Species Snap & Volterra Causal Floor",
        fontsize=12.6, fontweight="bold", color=PAL["ink"], y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig6_rrr_oos_and_reliability(
    results_root: Path,
    out_path: Path,
) -> Path | None:
    p_rrr_dir = results_root / "exp17a_full_p1" / "17a4_rrr" / "items"
    p_17d3 = results_root / "exp17d_colab_v3" / "exp17d_v3" / "proteins_reliability_and_stitch.json"
    p_17d4 = results_root / "exp17d_colab_v4" / "exp17d_v4" / "oos_phi_generalization.json"
    p_mlm = results_root / "exp17d_colab" / "exp17d" / "mlm_and_duality.json"
    if not (p_rrr_dir.is_dir() and p_17d3.is_file() and p_17d4.is_file() and p_mlm.is_file()):
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), dpi=220)
    fig.patch.set_facecolor(PAL["bg"])

    # --- Panel A: 17A.4 Exact fp64 RRR vs Naive SVD Rank Compression (Qwen3-30B <-> Qwen2.5-7B) ---
    ax = axes[0, 0]
    _style_ax(ax)
    d8_ab = json.loads((p_rrr_dir / "qwen3_30b_vs_qwen25_7b_a_to_b_d8.json").read_text())
    d8_ba = json.loads((p_rrr_dir / "qwen3_30b_vs_qwen25_7b_b_to_a_d8.json").read_text())
    d4_ba = json.loads((p_rrr_dir / "qwen3_30b_vs_qwen25_7b_b_to_a_d4.json").read_text())
    d2_ba = json.loads((p_rrr_dir / "qwen3_30b_vs_qwen25_7b_b_to_a_d2.json").read_text())

    def _xy(rec: dict[str, Any], key: str):
        rs = [int(r) for r in rec["ranks"]]
        ys = [float(rec[key][str(r)]) * 100.0 if isinstance(rec[key], dict) else float(rec[key][i]) * 100.0
              for i, r in enumerate(rs)]
        return rs, ys

    r_ab, y_rrr_ab = _xy(d8_ab, "rrr_skill_frac")
    _, y_svd_ab = _xy(d8_ab, "svd_skill_frac")
    r_ba, y_rrr_ba = _xy(d8_ba, "rrr_skill_frac")
    _, y_svd_ba = _xy(d8_ba, "svd_skill_frac")

    ax.plot(r_ba, y_rrr_ba, "-o", color=PAL["crimson"], lw=2.6, ms=5.5, label="Qwen2.5 → Qwen3 (d=8) RRR (r₉₀=16)")
    ax.plot(r_ba, y_svd_ba, "--o", color=PAL["crimson"], lw=1.6, ms=4.0, alpha=0.55, label="Qwen2.5 → Qwen3 (d=8) Naive SVD (r₉₀=128)")
    ax.plot(r_ab, y_rrr_ab, "-s", color=PAL["cobalt"], lw=2.6, ms=5.5, label="Qwen3 → Qwen2.5 (d=8) RRR (r₉₀=32)")
    ax.plot(r_ab, y_svd_ab, "--s", color=PAL["cobalt"], lw=1.6, ms=4.0, alpha=0.55, label="Qwen3 → Qwen2.5 (d=8) Naive SVD (r₉₀=2048)")
    ax.axhline(90.0, color=PAL["slate"], ls=":", lw=1.1, alpha=0.75)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "2048"], fontsize=8.0)
    ax.set_ylim(-4, 114)
    ax.annotate(
        f"64× Rank Compression!\nLinear Law r₉₀(d) ≈ 2d–3d:\n• d=2: r₉₀={d2_ba['r90_rrr']} vs SVD {d2_ba['r90_svd']}\n• d=4: r₉₀={d4_ba['r90_rrr']} vs SVD {d4_ba['r90_svd']}\n• d=8: r₉₀={d8_ba['r90_rrr']}/{d8_ab['r90_rrr']} vs SVD {d8_ba['r90_svd']}/{d8_ab['r90_svd']}",
        xy=(16, 92), xytext=(48, 22),
        arrowprops=dict(arrowstyle="->", color=PAL["ink"], lw=1.2),
        fontsize=7.6, fontweight="bold", color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec=PAL["amber"], alpha=0.96),
    )
    ax.set_title("A. Exact fp64 RRR vs Naive SVD: Platonic Channel Is <1% of Ambient Dim", fontsize=10.6, fontweight="bold", color=PAL["ink"], pad=10)
    ax.set_xlabel("Bridge Rank r  (log₂ scale; ambient dim = 2048 / 3584)", fontsize=9.0, color=PAL["ink"])
    ax.set_ylabel("Recovered Cross-Model Transfer Skill (%)", fontsize=9.0, color=PAL["ink"])
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel B: Proteins 1000M n=5 Seed Reliability (17D v3 Part A) ---
    ax = axes[0, 1]
    _style_ax(ax)
    d3 = json.loads(p_17d3.read_text())
    rows_rel = d3["proteins_reliability_rows"]
    conds = [
        ("b1.0_rms0_lr1e-02", "β=1, rms0\nlr=1e-2\n(20% pass)", PAL["slate"]),
        ("b2.0_rms1_lr1e-02", "β=2, rms1\nlr=1e-2\n(0% pass)", "#9CA3AF"),
        ("b8.0_rms1_lr3e-03", "β=8, rms1\nlr=3e-3\n(0% pass)", "#9CA3AF"),
        ("b4.0_rms0_lr1e-02", "β=4, rms0\nlr=1e-2\n(40% pass)", PAL["amber"]),
        ("b8.0_rms0_lr1e-02", "β=8, rms0\nlr=1e-2\n(40% pass)", PAL["cobalt"]),
        ("b8.0_rms0_lr3e-03", "β=8, rms0\nlr=3e-3\n(80% PASS!)", PAL["crimson"]),
        ("rs_b8.0_rms0_lr3e-03", "RowShuffle\nβ=8, rms0\n(0% null)", PAL["ink"]),
    ]
    x = np.arange(len(conds))
    rsum = d3["proteins_reliability_summary"]
    meds = [float(rsum[k]["median_l64"]) for k, _, _ in conds]
    cols = [c for _, _, c in conds]
    ax.bar(x, meds, width=0.56, color=cols, alpha=0.25, edgecolor=cols, linewidth=1.6, label="Condition Median L64 MSE")
    # Overlay individual seeds
    for xi, (k, _, col) in enumerate(conds):
        pts = [
            float(r["eval_l64"]) for r in rows_rel
            if f"{'rs_' if r['is_row_shuffle'] else ''}b{r['beta']}_rms{int(r['pre_readout_rmsnorm'])}_lr{r['lr']:.0e}" == k
        ]
        offsets = np.linspace(-0.14, 0.14, len(pts))
        ax.scatter(xi + offsets, pts, color=col, s=55, zorder=5, edgecolors="white", linewidths=0.8)
    ax.axhline(0.50, color=PAL["teal"], ls="--", lw=1.3, label="Unlock threshold (MSE < 0.50)")
    ax.axhline(1.00, color=PAL["slate"], ls=":", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in conds], fontsize=7.6)
    ax.set_ylabel("Proteins 1000M C1a MSE (4× OOD L=64)", fontsize=9.0, color=PAL["ink"])
    ax.set_ylim(0.18, 1.32)
    ax.set_title("B. Multi-Seed Proteins Unlock (n=5): rms0 + β=8 + lr=3e-3 → 80% Pass", fontsize=10.6, fontweight="bold", color=PAL["ink"], pad=10)
    ax.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel C: Strictly Held-Out OOS Generalization (8 Unseen Open Models, AUROC = 1.0000!) ---
    ax = axes[1, 0]
    _style_ax(ax)
    d4 = json.loads(p_17d4.read_text())
    dm = json.loads(p_mlm.read_text())
    oos_entries = []
    for r in d4["rows"]:
        oos_entries.append((r["model_id"], bool(r["expected_positive"]), float(r["phi_kcomp"]), float(r["phi_wang_unsigned"]), float(r["phi_bento_single_head"])))
    for r in dm["mlm_trap"]:
        oos_entries.append((r["model_id"], False, float(r["phi_kcomp_mask_agnostic"]), float(r["phi_wang_unsigned"]), float(r["phi_bento_single_head"])))

    order = [
        ("esm2_t12_35M", "ESM-2\n35M"),
        ("roberta_base", "RoBERTa\nBase"),
        ("bert_base_uncased", "BERT\nBase"),
        ("esm2_t30_150M", "ESM-2\n150M"),
        ("qwen25_1.5b", "Qwen2.5\n1.5B"),
        ("smollm2_360m", "SmolLM2\n360M"),
        ("qwen25_0.5b", "Qwen2.5\n0.5B"),
        ("smollm2_135m", "SmolLM2\n135M"),
    ]
    omap = {e[0]: e for e in oos_entries}
    x = np.arange(len(order))
    w = 0.27
    p_vals = [omap[k][2] for k, _ in order]
    w_vals = [omap[k][3] for k, _ in order]
    b_vals = [omap[k][4] for k, _ in order]
    ax.bar(x - w, p_vals, width=w, color=PAL["crimson"], label="Φ_K-comp (Ours: OOS 1.000, Pooled 103-ckpt 0.996)")
    ax.bar(x, w_vals, width=w, color=PAL["cobalt"], label="Wang Unsigned (Pooled 0.759)")
    ax.bar(x + w, b_vals, width=w, color=PAL["amber"], label="Bento Single-Head (Pooled 0.880; RoBERTa=0.63!)")
    ax.axvline(3.5, color=PAL["ink"], ls="--", lw=1.3, alpha=0.8)
    ax.text(1.5, 0.86, "Unseen Bidir MLM Encoders\n(All Φ_K-comp ≤ 0.207)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=PAL["slate"])
    ax.text(5.5, 0.86, "Unseen Causal Decoders\n(All Φ_K-comp ≥ 0.262)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=PAL["crimson"])
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax.set_ylabel("Zero-Forward-Pass Weight Order Parameter", fontsize=9.0, color=PAL["ink"])
    ax.set_ylim(0.0, 1.08)
    ax.set_title("C. Out-of-Sample Generalization Across 8 Unseen Architectures (AUROC=1.00)", fontsize=10.6, fontweight="bold", color=PAL["ink"], pad=10)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    # --- Panel D: Shuffled-P2 Causal Induction-Head Knockouts (English 1000M vs Feynman v2) ---
    ax = axes[1, 1]
    _style_ax(ax)
    ko_eng = d3["shuffled_p2_knockouts"]["english_1000M"]
    ko_fv2 = d3["shuffled_p2_knockouts"]["feynman_v2"]
    ks = [0, 1, 2, 4, 8]
    e_top = [ko_eng["base_mse"]] + [ko_eng["by_k"][str(k)]["topk_mse"] for k in (1, 2, 4, 8)]
    e_rnd = [ko_eng["base_mse"]] + [ko_eng["by_k"][str(k)]["rand_mean"] for k in (1, 2, 4, 8)]
    f_top = [ko_fv2["base_mse"]] + [ko_fv2["by_k"][str(k)]["topk_mse"] for k in (1, 2, 4, 8)]
    f_rnd = [ko_fv2["base_mse"]] + [ko_fv2["by_k"][str(k)]["rand_mean"] for k in (1, 2, 4, 8)]

    ax.plot(ks, e_top, "-o", color=PAL["crimson"], lw=2.7, ms=6.5, label="English 1B: Top-k Ind KO (k=2: 5.1×, +9.5σ)")
    ax.plot(ks, e_rnd, "--o", color=PAL["crimson"], lw=1.6, ms=4.5, alpha=0.55, label="English 1B: Entropy/Layer-Matched Random")
    ax.plot(ks, f_top, "-s", color=PAL["cobalt"], lw=2.3, ms=6.0, label="Feynman v2: Top-k Ind KO (8 symmetric copies)")
    ax.plot(ks, f_rnd, "--s", color=PAL["cobalt"], lw=1.5, ms=4.5, alpha=0.55, label="Feynman v2: Random Control")
    ax.axhline(1.0, color=PAL["slate"], ls=":", lw=1.0, alpha=0.65)
    ax.annotate("Just 4/144 heads\ndestroy Shuffled-P2!\n(0.18 → 1.05, +5.3σ)",
                xy=(4, 1.049), xytext=(4.5, 1.24),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.2),
                fontsize=7.9, fontweight="bold", color=PAL["crimson"],
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PAL["crimson"], alpha=0.96))
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Ablated Attention Heads k", fontsize=9.0, color=PAL["ink"])
    ax.set_ylabel("Shuffled-P2 Lorenz-63 MSE (L=64)", fontsize=9.0, color=PAL["ink"])
    ax.set_ylim(0.08, 1.62)
    ax.set_title("D. Causal Shuffled-P2 Knockouts: Sparse Emergent vs Symmetric Redundancy", fontsize=10.6, fontweight="bold", color=PAL["ink"], pad=10)
    ax.legend(fontsize=7.4, loc="upper left", frameon=True, facecolor="white", framealpha=0.96, edgecolor=PAL["grid"])

    fig.suptitle(
        "Phase V Hard-Science Fortification: 64× RRR Compression, Multi-Seed Unlock, 103-Ckpt OOS Φ & Shuffled-P2 Causality",
        fontsize=12.4, fontweight="bold", color=PAL["ink"], y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description="Render Phase V breakthrough figures.")
    p.add_argument("--results-root", default="studies/borrowed_geometry/results")
    p.add_argument("--fig-dir", default="studies/borrowed_geometry/results/phase5_figures")
    args = p.parse_args()
    root = Path(args.results_root)
    fdir = Path(args.fig_dir)
    f1 = plot_fig1_phi_phase_diagram(
        root / "exp17a_full_p1" / "17a1_phase_diagram.json",
        fdir / "fig1_phi_phase_diagram.png",
    )
    f2 = plot_fig2_proteins_unlock(
        root / "exp17a_full_p2" / "17a2_beta_unlock.json",
        root / "exp17d_colab" / "exp17d" / "mlm_and_duality.json",
        fdir / "fig2_proteins_unlock.png",
    )
    f3 = plot_fig3_gauge_showdown(
        root / "exp17c_showdown_v2" / "showdown" / "qwen25_7b_vs_pair1_tgt.json",
        root / "exp17c_showdown_v2" / "showdown" / "qwen25_7b_vs_qwen3_30b.json",
        root / "exp17c_stage0" / "phase_stage0c_feynman_kv.json",
        fdir / "fig3_gauge_showdown.png",
    )
    f4 = plot_fig4_inverted_4shell_moe(root / "exp17b_shell_pivot", fdir / "fig4_inverted_4shell_moe.png")
    f5 = plot_fig5_pentagram_and_pythia(root, fdir / "fig5_pentagram_and_pythia.png")
    f6 = plot_fig6_rrr_oos_and_reliability(root, fdir / "fig6_rrr_oos_and_reliability.png")
    print("Generated:", f1, f2, f3, f4, f5, f6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
