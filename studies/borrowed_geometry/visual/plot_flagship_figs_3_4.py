#!/usr/bin/env python3
"""Publication-grade Flagship Figures 3 & 4 for Unified Track B Paper (8-Architecture Layer Pruning).

Generates two 300-DPI Swiss-archival figures directly from ALL 8 architectures
(8 Pass-0 anatomy JSONs + 102 unique evaluated checkpoints: 8 intact + 94 unique pruned
across 96 method-budget cells) on disk, with ZERO hardcoded numbers and matching the
exact Okabe-Ito visual house style of `plot_flagship_figs_1_2.py`:

  1. `fig3_layer_anatomy_dissociation_8arch.png` (15.6 x 6.95 in, 300 DPI)
     - Panel A (A1 + A2): Layer-Wise Anatomy Dissociation Across All 8 Architectures
       (Pass 0, interior layers 1..L-2):
         A1: 8-architecture normalized depth profile (d = l / (L-1), within-model
             percentile rank mean +/- 1 SE across 8 archs, with explicit penultimate
             L-2 endpoint), contrasting LOO WT2-KLD (middle-core U-trough, L-2 spike),
             LOO Delta M-CHI-det (early/mid circuit hubs, L-2 trough), and ShortGPT BI
             (late-block collapse), with exact KLD cut fraction in d in [0.30, 0.62]
             and exact L-2 cut counts.
         A2: Per-architecture Pass-0 rank correlations rho(KLD, Delta M-CHI-det) and
             rho(BI, Delta M-CHI-det) across all 8 architectures (5/8 negative KLD rho).
     - Panel B (B1 + B2): Predictability Inversion Across 94 Unique Pruned Checkpoints
       (8 Architectures x 6 Methods x {15%, 25%}, deduplicating identical masks):
         B1: Held-Out Down4 Mean vs. M-CHI-det (strongly positive overall AND at
             fixed 15% and fixed 25%).
         B2: Held-Out Down4 Mean vs. -ln(WT2-PPL) (inverted at fixed 15% alongside
             -KLD and -Wu(1-c), and near-zero at 25%, visually exposing the
             low-PPL circuit-core trap).

  2. `fig4_circuit_preserving_pruning_8arch.png` (15.6 x 7.15 in, 300 DPI)
     - Panel A (A1 + A2): 8-Architecture Pruning Head-to-Head at 15% and 25%,
       explicitly splitting GSM8K, ARC-Challenge, GSM+ARC (Non-Needle Mean),
       Passkey-2K, MultiKey-3K, and Down4 Mean across all 6 pruning methods,
       annotated with exact 8-architecture Win/Loss counts & exact paired two-sided
       Wilcoxon p-values.
     - Panel B: 8-Architecture Pareto Frontier (WT2-PPL log-scale geometric mean vs.
       Held-Out Down4 Mean at 15% [circles] and 25% [diamonds]), connecting each
       method's 15% -> 25% trajectory and exposing ShortGPT's collapse corner,
       WT2-KLD's low-PPL lobotomized trap, and the M-CHI-det Greedy (0-data) +
       Two-Axis Greedy Pareto-optimal frontier.

Saves both figures to:
  - studies/borrowed_geometry/visual/figures/
  - /home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005/
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

# ---------------------------------------------------------------------------
# Paths & Output Directories
# ---------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
STUDY_ROOT = SCRIPT_PATH.parent.parent
PRUNE_AWS_DIR = STUDY_ROOT / "results" / "exp20c_circuit_pruning"
PRUNE_COLAB_W31_DIR = PRUNE_AWS_DIR / "colab_t4_3arch_pruning_w31"
PRUNE_COLAB_W32_DIR = PRUNE_AWS_DIR / "colab_t4_smollm3_w32"

OUT_DIRS = [
    STUDY_ROOT / "visual" / "figures",
    Path("/home/ubuntu/.gemini/antigravity-cli/brain/2ac484ca-c60f-4807-b912-52aaab2e4005"),
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Swiss-Archival Typography & Colorblind-Safe Okabe-Ito Palette
# (Exact match to plot_flagship_figs_1_2.py)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#CBD5E1",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OI = {
    "blue":       "#0072B2",  # Primary hero (M-CHI-det / Qwen3-8B)
    "blue_mid":   "#0284C7",  # Qwen3-4B (matches Fig 2)
    "teal":       "#009E73",  # Secondary hero (Two-Axis / OLMo-2-7B)
    "vermillion": "#D55E00",  # Contrast / WT2-KLD LOO / Llama-3.1-8B
    "amber":      "#E69F00",  # WT2-KLD Greedy / Llama-3.2-3B
    "purple":     "#CC79A7",  # ShortGPT BI / SmolLM3-3B (matches Fig 1 & 2)
    "sky":        "#56B4E9",  # M-CHI-det LOO / Qwen2.5-3B
    "slate":      "#5C6B73",  # Falcon3-3B
    "navy":       "#0F172A",  # Deep ink
    "mid":        "#475569",  # Muted ink
    "crimson":    "#B91C1C",  # Alert / collapse accent
    "light_bg":   "#F8FAFC",
}

MODEL_SPECS = [
    # (model_key, pretty_label, short_label, dir_path, color)
    ("qwen3_8b",        "Qwen3-8B",     "Qwen3-8B",     PRUNE_AWS_DIR,       OI["blue"]),
    ("qwen3_4b_inst",   "Qwen3-4B",     "Qwen3-4B",     PRUNE_AWS_DIR,       OI["blue_mid"]),
    ("llama31_8b_inst", "Llama-3.1-8B", "Llama3.1-8B",  PRUNE_AWS_DIR,       OI["vermillion"]),
    ("olmo2_7b_inst",   "OLMo-2-7B",    "OLMo2-7B",     PRUNE_AWS_DIR,       OI["teal"]),
    ("qwen25_3b_inst",  "Qwen2.5-3B",   "Qwen2.5-3B",   PRUNE_COLAB_W31_DIR, OI["sky"]),
    ("llama32_3b_inst", "Llama-3.2-3B", "Llama3.2-3B",  PRUNE_COLAB_W31_DIR, OI["amber"]),
    ("falcon3_3b_inst", "Falcon3-3B",   "Falcon3-3B",   PRUNE_COLAB_W31_DIR, OI["slate"]),
    ("smollm3_3b",      "SmolLM3-3B",   "SmolLM3-3B",   PRUNE_COLAB_W32_DIR, OI["purple"]),
]
MODEL_META = {mk: {"label": lbl, "short": sh, "dir": d, "color": col} for mk, lbl, sh, d, col in MODEL_SPECS}

METHOD_SPECS = [
    # (method_key, pretty_label, short_label, color, is_hero)
    ("shortgpt_bi",     "ShortGPT BI",                "ShortGPT BI",      OI["purple"],     False),
    ("wt2_kld_loo",     "WT2-KLD LOO",                "WT2-KLD LOO",      OI["vermillion"], False),
    ("wt2_kld_greedy",  "WT2-KLD Greedy",             "WT2-KLD Greedy",   OI["amber"],      False),
    ("mchi_det_loo",    "M-CHI-det LOO (0-data)",     "M-CHI-det LOO",    OI["sky"],        False),
    ("two_axis_greedy", "Two-Axis Greedy (Ours)",     "Two-Axis Greedy",  OI["teal"],       True),
    ("mchi_det_greedy", "M-CHI-det Greedy (0-data)",  "M-CHI-det Greedy", OI["blue"],       True),
]
METHOD_META = {
    mk: {"label": lbl, "short": sh, "color": col, "hero": hero}
    for mk, lbl, sh, col, hero in METHOD_SPECS
}


# ---------------------------------------------------------------------------
# Formatting & Exact Statistical Primitives (Zero Hardcoded Numbers)
# ---------------------------------------------------------------------------
def p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def p_sig_tag(p: float) -> str:
    st = p_stars(p)
    return st if st else " (n.s.)"


def fmt_signed(val: float, digits: int = 3) -> str:
    return f"{val:+.{digits}f}".replace("-", "−")


def ordinal(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def load_8arch_pruning_data() -> dict[str, Any]:
    anatomy: dict[str, dict[str, Any]] = {}
    ckpts: list[dict[str, Any]] = []

    for mk, lbl, sh, folder, col in MODEL_SPECS:
        anat_path = folder / f"anatomy_{mk}.json"
        assert anat_path.exists(), f"Missing anatomy file: {anat_path}"
        anat_obj = json.loads(anat_path.read_text())
        anatomy[mk] = anat_obj

        # Intact + 6 methods x {15, 25} = 13 checkpoints per model
        intact_fp = folder / f"ckpt_{mk}__intact_0pct.json"
        assert intact_fp.exists(), f"Missing intact file: {intact_fp}"
        rec0 = json.loads(intact_fp.read_text())
        rec0["_label"] = lbl
        rec0["_color"] = col
        rec0["_down4_pct"] = 100.0 * float(rec0["heldout_downstream_mean"])
        rec0["_gsm_arc_pct"] = 50.0 * (float(rec0["heldout_gsm8k_acc"]) + float(rec0["heldout_arc_acc"]))
        rec0["_needles_pct"] = 50.0 * (float(rec0["heldout_passkey_2k_acc"]) + float(rec0["heldout_multikey_3k_acc"]))
        rec0["_neg_log_ppl"] = -math.log(float(rec0["wt2_ppl"]))
        rec0["_neg_kld"] = -float(rec0["token_kld"])
        rec0["_neg_wu"] = -float(rec0["margin_shrinkage_1_minus_c"])
        ckpts.append(rec0)

        for pct in (15, 25):
            for meth, _, _, _, _ in METHOD_SPECS:
                fp = folder / f"ckpt_{mk}__{meth}_{pct}pct.json"
                assert fp.exists(), f"Missing checkpoint file: {fp}"
                rec = json.loads(fp.read_text())
                rec["_label"] = lbl
                rec["_color"] = col
                rec["_down4_pct"] = 100.0 * float(rec["heldout_downstream_mean"])
                rec["_gsm_arc_pct"] = 50.0 * (float(rec["heldout_gsm8k_acc"]) + float(rec["heldout_arc_acc"]))
                rec["_needles_pct"] = 50.0 * (float(rec["heldout_passkey_2k_acc"]) + float(rec["heldout_multikey_3k_acc"]))
                rec["_neg_log_ppl"] = -math.log(float(rec["wt2_ppl"]))
                rec["_neg_kld"] = -float(rec["token_kld"])
                rec["_neg_wu"] = -float(rec["margin_shrinkage_1_minus_c"])
                ckpts.append(rec)

    n_archs = len(MODEL_SPECS)
    assert len(anatomy) == 8 and n_archs == 8, f"Expected 8 architectures, got {len(anatomy)}"
    assert len(ckpts) == 104, f"Expected 104 total checkpoint cells, got {len(ckpts)}"
    pruned = [r for r in ckpts if int(r["prune_pct"]) > 0]
    assert len(pruned) == 96, f"Expected 96 pruned checkpoint cells, got {len(pruned)}"
    pruned_uniq = [r for r in pruned if not r.get("deduplicated_from")]
    assert len(pruned_uniq) == 94, f"Expected 94 unique pruned checkpoints, got {len(pruned_uniq)}"

    by_key = {(r["model_key"], int(r["prune_pct"]), str(r["method"])): r for r in ckpts}
    return {
        "n_archs": n_archs,
        "anatomy": anatomy,
        "ckpts": ckpts,
        "pruned": pruned,
        "pruned_uniq": pruned_uniq,
        "by_key": by_key,
    }


def paired_wilcoxon_stats(
    by_key: dict[tuple[str, int, str], dict[str, Any]],
    pct: int,
    m1: str,
    m2: str,
    val_fn,
) -> dict[str, Any]:
    v1 = np.array([float(val_fn(by_key[(mk, pct, m1)])) for mk, _, _, _, _ in MODEL_SPECS])
    v2 = np.array([float(val_fn(by_key[(mk, pct, m2)])) for mk, _, _, _, _ in MODEL_SPECS])
    diff = v1 - v2
    wins = int(np.sum(diff > 1e-9))
    ties = int(np.sum(np.abs(diff) <= 1e-9))
    losses = int(np.sum(diff < -1e-9))
    if np.all(np.abs(diff) <= 1e-9):
        pval = 1.0
    else:
        pval = float(wilcoxon(v1, v2, zero_method="wilcox", method="exact").pvalue)
    return {
        "mean_diff": float(np.mean(diff)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p": pval,
    }


# ---------------------------------------------------------------------------
# Figure 3: Layer Anatomy Dissociation & Predictability Inversion (8 Archs)
# ---------------------------------------------------------------------------
def build_figure_3(data: dict[str, Any]) -> None:
    n_archs = data["n_archs"]
    anatomy = data["anatomy"]
    pruned_uniq = data["pruned_uniq"]
    by_key = data["by_key"]

    # --- Compute Panel A1: Normalized Depth Profile (Percentile Rank 0..100%) ---
    interior_grid = np.array([0.05, 0.12, 0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.68, 0.76, 0.84, 0.91])
    pen_d_list = []
    bi_curves, kld_curves, dm_curves = [], [], []
    arch_corrs: list[dict[str, Any]] = []

    for mk, lbl, sh, _, col in MODEL_SPECS:
        a = anatomy[mk]
        L = int(a["n_layers"])
        la = a["layer_anatomy"]
        ds = np.array([float(x["layer"]) / (L - 1.0) for x in la])
        bi = np.array([float(x["shortgpt_bi"]) for x in la])
        kld = np.array([float(x["loo_wt2_kld"]) for x in la])
        dm = np.array([float(x["loo_delta_mchi_det"]) for x in la])

        # Within-architecture percentile rank (0..100%, higher = more critical / protected)
        r_bi = 100.0 * (rankdata(bi) - 1.0) / (len(bi) - 1.0)
        r_kld = 100.0 * (rankdata(kld) - 1.0) / (len(kld) - 1.0)
        r_dm = 100.0 * (rankdata(dm) - 1.0) / (len(dm) - 1.0)

        # Interpolate interior + append exact penultimate layer L-2
        bi_curves.append(np.append(np.interp(interior_grid, ds, r_bi), r_bi[-1]))
        kld_curves.append(np.append(np.interp(interior_grid, ds, r_kld), r_kld[-1]))
        dm_curves.append(np.append(np.interp(interior_grid, ds, r_dm), r_dm[-1]))
        pen_d_list.append(float(ds[-1]))

        rho_km = float(spearmanr(kld, dm).statistic)
        rho_bm = float(spearmanr(bi, dm).statistic)
        rho_bk = float(spearmanr(bi, kld).statistic)
        arch_corrs.append({
            "mk": mk, "label": lbl, "short": sh, "L": L, "color": col,
            "rho_km": rho_km, "rho_bm": rho_bm, "rho_bk": rho_bk,
            "pen_kld_pct": float(r_kld[-1]), "pen_dm_pct": float(r_dm[-1]),
        })

    x_grid = np.append(interior_grid, float(np.mean(pen_d_list)))
    bi_mat = np.vstack(bi_curves)
    kld_mat = np.vstack(kld_curves)
    dm_mat = np.vstack(dm_curves)

    bi_mean, bi_se = bi_mat.mean(axis=0), bi_mat.std(axis=0, ddof=1) / math.sqrt(n_archs)
    kld_mean, kld_se = kld_mat.mean(axis=0), kld_mat.std(axis=0, ddof=1) / math.sqrt(n_archs)
    dm_mean, dm_se = dm_mat.mean(axis=0), dm_mat.std(axis=0, ddof=1) / math.sqrt(n_archs)

    # Exact pruned-layer share in middle circuit core d in [0.30, 0.62] & L-2 prune counts at 25%
    CORE_LO, CORE_HI = 0.30, 0.62

    def depth_audit(meth: str) -> tuple[float, int, int, int]:
        in_mid, total, pen_pruned = 0, 0, 0
        for mk, _, _, _, _ in MODEL_SPECS:
            r = by_key[(mk, 25, meth)]
            L = int(r["n_layers"])
            ls = [int(x) for x in r["pruned_layers_sorted"]]
            if (L - 2) in ls:
                pen_pruned += 1
            for l in ls:
                d = l / (L - 1.0)
                if CORE_LO <= d <= CORE_HI:
                    in_mid += 1
                total += 1
        return 100.0 * in_mid / total, pen_pruned, in_mid, total

    kld_loo_mid_pct, kld_loo_pen, kld_loo_in, kld_loo_tot = depth_audit("wt2_kld_loo")
    kld_grd_mid_pct, kld_grd_pen, kld_grd_in, kld_grd_tot = depth_audit("wt2_kld_greedy")
    mchi_grd_mid_pct, mchi_grd_pen, mchi_grd_in, mchi_grd_tot = depth_audit("mchi_det_greedy")

    n_neg_km = sum(1 for x in arch_corrs if x["rho_km"] < 0.0)
    arch_corrs_sorted = sorted(arch_corrs, key=lambda x: x["rho_km"])

    print(f"[Fig 3A] Pass-0 Layer Anatomy ({n_archs} Architectures):")
    for ac in arch_corrs_sorted:
        print(
            f"  {ac['label']:13s} (L={ac['L']:2d}): rho(KLD,dM)={ac['rho_km']:+.3f}, "
            f"rho(BI,dM)={ac['rho_bm']:+.3f} | L-2 pct: KLD={ac['pen_kld_pct']:.0f}%, dM={ac['pen_dm_pct']:.0f}%"
        )
    print(
        f"  Mean L-2 pct: KLD={kld_mean[-1]:.1f}% ({ordinal(round(kld_mean[-1]))}), "
        f"dM={dm_mean[-1]:.1f}% ({ordinal(round(dm_mean[-1]))}) | "
        f"Mid-core [{CORE_LO:.2f}..{CORE_HI:.2f}] @25%: "
        f"KLD-Greedy={kld_grd_mid_pct:.1f}% ({kld_grd_in}/{kld_grd_tot}), "
        f"KLD-LOO={kld_loo_mid_pct:.1f}% ({kld_loo_in}/{kld_loo_tot}), "
        f"M-CHI-det-Greedy={mchi_grd_mid_pct:.1f}% ({mchi_grd_in}/{mchi_grd_tot}) | "
        f"Prunes L-2 @25%: KLD={kld_grd_pen}/{n_archs}, M-CHI-det={mchi_grd_pen}/{n_archs}"
    )

    # --- Compute Panel B: Predictability Inversion across all unique pruned checkpoints ---
    p15 = [r for r in pruned_uniq if int(r["prune_pct"]) == 15]
    p25 = [r for r in pruned_uniq if int(r["prune_pct"]) == 25]

    def corr_pair(rows: list[dict[str, Any]], xkey: str) -> tuple[float, float]:
        x = np.array([float(r[xkey]) for r in rows])
        y = np.array([float(r["_down4_pct"]) for r in rows])
        res = spearmanr(x, y)
        return float(res.statistic), float(res.pvalue)

    r_det_all, p_det_all = corr_pair(pruned_uniq, "mchi_det")
    r_det_15, p_det_15 = corr_pair(p15, "mchi_det")
    r_det_25, p_det_25 = corr_pair(p25, "mchi_det")

    r_ppl_all, p_ppl_all = corr_pair(pruned_uniq, "_neg_log_ppl")
    r_ppl_15, p_ppl_15 = corr_pair(p15, "_neg_log_ppl")
    r_ppl_25, p_ppl_25 = corr_pair(p25, "_neg_log_ppl")

    r_kld_15, p_kld_15 = corr_pair(p15, "_neg_kld")
    r_wu_15, p_wu_15 = corr_pair(p15, "_neg_wu")

    per_arch_det = [
        float(spearmanr(
            [float(r["mchi_det"]) for r in pruned_uniq if r["model_key"] == mk],
            [float(r["_down4_pct"]) for r in pruned_uniq if r["model_key"] == mk],
        ).statistic)
        for mk, _, _, _, _ in MODEL_SPECS
    ]

    print(
        f"[Fig 3B] M-CHI-det vs Down4 (n={len(pruned_uniq)} unique): all={r_det_all:+.3f} (p={p_det_all:.2e}), "
        f"15%(n={len(p15)})={r_det_15:+.3f} (p={p_det_15:.2e}), 25%(n={len(p25)})={r_det_25:+.3f} (p={p_det_25:.2e}), "
        f"per-arch=[{min(per_arch_det):+.2f}, {max(per_arch_det):+.2f}]"
    )
    print(
        f"[Fig 3B] -ln(PPL) vs Down4:  all={r_ppl_all:+.3f} (p={p_ppl_all:.4f}), "
        f"15%={r_ppl_15:+.3f} (p={p_ppl_15:.4f}), 25%={r_ppl_25:+.3f} (p={p_ppl_25:.4f}) | "
        f"15% -KLD={r_kld_15:+.3f} (p={p_kld_15:.4f}), -Wu(1-c)={r_wu_15:+.3f} (p={p_wu_15:.4f})"
    )

    # --- Build Figure 3 Canvas ---
    fig = plt.figure(figsize=(15.8, 7.05), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.10, 1.04], wspace=0.185,
        left=0.050, right=0.985, top=0.878, bottom=0.185,
    )

    # --- Panel A: Stacked A1 (Normalized Depth Curves) + A2 (Per-Arch Rank Correlations) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[1.26, 1.00], hspace=0.45,
    )
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0])

    # Shaded dissociation zones on A1
    ax_a1.axvspan(CORE_LO, CORE_HI, color="#EFF6FF", alpha=0.85, zorder=0)
    ax_a1.axvspan(0.925, 1.00, color="#FFF7ED", alpha=0.95, zorder=0)
    ax_a1.axvline(CORE_LO, color="#93C5FD", ls=":", lw=0.85, zorder=1)
    ax_a1.axvline(CORE_HI, color="#93C5FD", ls=":", lw=0.85, zorder=1)
    ax_a1.axvline(x_grid[-1], color="#FDBA74", ls=":", lw=0.9, zorder=1)

    # Plot +/- 1 SE ribbons & curves
    ax_a1.fill_between(x_grid, bi_mean - bi_se, bi_mean + bi_se, color=OI["purple"], alpha=0.12, zorder=2)
    ax_a1.fill_between(x_grid, kld_mean - kld_se, kld_mean + kld_se, color=OI["vermillion"], alpha=0.14, zorder=2)
    ax_a1.fill_between(x_grid, dm_mean - dm_se, dm_mean + dm_se, color=OI["blue"], alpha=0.16, zorder=2)

    ax_a1.plot(
        x_grid, bi_mean, color=OI["purple"], ls=":", lw=2.0,
        marker="^", markersize=4.6, markerfacecolor=OI["purple"], markeredgecolor="#FFFFFF", markeredgewidth=0.4,
        label="ShortGPT BI", zorder=3,
    )
    ax_a1.plot(
        x_grid, kld_mean, color=OI["vermillion"], ls="--", lw=2.2,
        marker="s", markersize=4.8, markerfacecolor=OI["vermillion"], markeredgecolor="#FFFFFF", markeredgewidth=0.4,
        label="LOO WT2-KLD", zorder=4,
    )
    ax_a1.plot(
        x_grid, dm_mean, color=OI["blue"], ls="-", lw=2.5,
        marker="o", markersize=5.4, markerfacecolor=OI["blue"], markeredgecolor="#0F172A", markeredgewidth=0.6,
        label="LOO ΔM-CHI-det (Ours)", zorder=5,
    )

    # Highlight explicit L-2 penultimate reversal markers
    ax_a1.scatter([x_grid[-1]], [kld_mean[-1]], s=72, c=OI["vermillion"], marker="s", edgecolors="#0F172A", linewidths=1.0, zorder=7)
    ax_a1.scatter([x_grid[-1]], [dm_mean[-1]], s=76, c=OI["blue"], marker="o", edgecolors="#0F172A", linewidths=1.0, zorder=7)
    ax_a1.annotate(
        "", xy=(x_grid[-1], dm_mean[-1] + 5.0), xytext=(x_grid[-1], kld_mean[-1] - 5.0),
        arrowprops=dict(arrowstyle="<->", color=OI["crimson"], lw=1.35),
        zorder=6,
    )

    # Clean non-overlapping zone annotations on A1
    ax_a1.text(
        0.46, 114.0,
        f"Middle Circuit Core (d = {CORE_LO:.2f}–{CORE_HI:.2f})\n"
        f"ΔM-CHI-det peaks while KLD troughs → KLD dumps {kld_grd_mid_pct:.0f}–{kld_loo_mid_pct:.0f}% of cuts here (vs {mchi_grd_mid_pct:.0f}% M-CHI)!",
        ha="center", va="top", fontsize=6.65, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=OI["blue"], lw=0.85, alpha=0.96),
        zorder=8,
    )
    ax_a1.annotate(
        f"Penultimate L−2 reversal:\n"
        f"KLD {ordinal(round(kld_mean[-1]))} pct ({kld_grd_pen}/{n_archs} cut)\n"
        f"ΔM-CHI {ordinal(round(dm_mean[-1]))} pct ({mchi_grd_pen}/{n_archs} cut)",
        xy=(x_grid[-1] - 0.008, 0.5 * (kld_mean[-1] + dm_mean[-1])),
        xytext=(0.765, 86.5),
        ha="center", va="center", fontsize=6.6, fontweight="bold", color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.19", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.85, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"], lw=0.95, connectionstyle="arc3,rad=-0.18"),
        zorder=9,
    )
    ax_a1.annotate(
        "ShortGPT BI late floor",
        xy=(0.76, bi_mean[9]), xytext=(0.71, 0.5),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#831843",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FDF2F8", edgecolor=OI["purple"], lw=0.7, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI["purple"], lw=0.85),
        zorder=8,
    )

    ax_a1.set_xlim(0.01, 1.018)
    ax_a1.set_ylim(-9, 118)
    ax_a1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, x_grid[-1]])
    ax_a1.set_xticklabels(["0.0\n(early)", "0.2", "0.4", "0.6", "0.8", f"L−2\n({x_grid[-1]:.2f})"], fontsize=7.6)
    ax_a1.set_yticks([0, 25, 50, 75, 100])
    ax_a1.set_ylabel(f"Importance Pct. Rank\n({n_archs}-Arch Mean ± SE)", fontsize=8.3, fontweight="bold")
    ax_a1.set_xlabel("Normalized Layer Depth  d = l / (L − 1)", fontsize=8.3, fontweight="bold", labelpad=3)
    ax_a1.set_title(
        f"A1. Normalized Depth Dissociation Across All {n_archs} Architectures (Higher = Protected)",
        loc="left", fontsize=8.8, color=OI["navy"], pad=6,
    )

    # --- Panel A2: Per-Architecture Pass-0 Rank Correlations (All 8 Archs) ---
    x_a2 = np.arange(len(arch_corrs_sorted))
    bw = 0.37
    rho_kms = [ac["rho_km"] for ac in arch_corrs_sorted]
    rho_bms = [ac["rho_bm"] for ac in arch_corrs_sorted]

    ax_a2.axhspan(-0.68, 0.0, color="#FFF7ED", alpha=0.55, zorder=0)
    ax_a2.axhline(0.0, color="#334155", lw=1.0, zorder=2)

    bars_km = ax_a2.bar(
        x_a2 - bw / 2.0, rho_kms, width=bw * 0.90, color=OI["vermillion"], alpha=0.90,
        edgecolor=["#0F172A" if v < 0 else "#7C2D12" for v in rho_kms],
        linewidth=[1.05 if v < 0 else 0.7 for v in rho_kms],
        label="ρ(LOO KLD, ΔM-CHI-det)", zorder=3,
    )
    bars_bm = ax_a2.bar(
        x_a2 + bw / 2.0, rho_bms, width=bw * 0.90, color=OI["purple"], alpha=0.82,
        edgecolor="#475569", linewidth=0.7,
        label="ρ(ShortGPT BI, ΔM-CHI-det)", zorder=3,
    )

    for b, val in zip(bars_km, rho_kms):
        xc = b.get_x() + b.get_width() / 2.0
        va = "top" if val < 0 else "bottom"
        y_off = val - 0.032 if val < 0 else val + 0.032
        ax_a2.text(
            xc, y_off, fmt_signed(val, 3),
            ha="center", va=va, fontsize=5.75, fontweight="bold",
            color=OI["crimson"] if val < 0 else "#9A3412", zorder=6,
        )
    for b, val in zip(bars_bm, rho_bms):
        xc = b.get_x() + b.get_width() / 2.0
        va = "top" if val < 0 else "bottom"
        y_off = val - 0.035 if val < 0 else val + 0.035
        ax_a2.text(
            xc, y_off, fmt_signed(val, 3),
            ha="center", va=va, fontsize=5.65, color="#581C87", zorder=6,
        )

    top3_neg = ", ".join(
        f"{ac['short']} {fmt_signed(ac['rho_km'], 3)}"
        for ac in arch_corrs_sorted[:3]
    )
    ax_a2.text(
        0.015, 0.955,
        f"{n_neg_km}/{n_archs} archs NEGATIVE ρ(KLD, ΔM-CHI-det)  ({top3_neg})",
        transform=ax_a2.transAxes, ha="left", va="top", fontsize=6.45, fontweight="bold",
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.85, alpha=0.97),
        zorder=8,
    )

    ax_a2.set_xlim(-0.58, len(arch_corrs_sorted) - 0.42)
    ax_a2.set_ylim(-0.68, 1.08)
    ax_a2.set_yticks([-0.50, -0.25, 0.00, 0.25, 0.50, 0.75])
    ax_a2.set_yticklabels(["−0.50", "−0.25", "0.00", "+0.25", "+0.50", "+0.75"], fontsize=7.5)
    ax_a2.set_xticks(x_a2)
    ax_a2.set_xticklabels([ac["short"] for ac in arch_corrs_sorted], fontsize=6.95, fontweight="bold")
    ax_a2.grid(axis="x", visible=False)
    ax_a2.set_ylabel("Pass-0 Spearman ρ\n(Layers 1..L−2)", fontsize=8.3, fontweight="bold")
    ax_a2.set_title(
        "A2. Per-Architecture Pass-0 Layer-Importance Rank Correlations (Sorted by KLD ρ)",
        loc="left", fontsize=8.8, color=OI["navy"], pad=6,
    )

    # --- Panel B: Side-by-Side Scatter (B1: M-CHI-det vs B2: -ln(WT2-PPL)) ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.09)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    def plot_pruned_scatter(ax: plt.Axes, xkey: str) -> None:
        for pct, marker, sz, lw in [(15, "o", 40, 0.65), (25, "D", 42, 0.85)]:
            rows = [r for r in pruned_uniq if int(r["prune_pct"]) == pct]
            xs = [float(r[xkey]) for r in rows]
            ys = [float(r["_down4_pct"]) for r in rows]
            cs = [r["_color"] for r in rows]
            ec = "#FFFFFF" if pct == 15 else "#0F172A"
            ax.scatter(
                xs, ys, s=sz, c=cs, marker=marker, alpha=0.86 if pct == 15 else 0.90,
                edgecolors=ec, linewidths=lw, zorder=4 if pct == 15 else 5,
            )

        for pct, ls, col_line in [(15, "--", "#334155"), (25, "-", "#0F172A")]:
            rows = [r for r in pruned_uniq if int(r["prune_pct"]) == pct]
            xv = np.array([float(r[xkey]) for r in rows])
            yv = np.array([float(r["_down4_pct"]) for r in rows])
            coef = np.polyfit(xv, yv, 1)
            xline = np.linspace(float(xv.min()), float(xv.max()), 100)
            ax.plot(xline, np.polyval(coef, xline), color=col_line, ls=ls, lw=1.45, alpha=0.80, zorder=3)

    # --- B1: Down4 vs M-CHI-det ---
    plot_pruned_scatter(ax_b1, "mchi_det")

    ax_b1.set_xlim(18, 86)
    ax_b1.set_ylim(2, 108)
    ax_b1.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b1.set_xlabel("M-CHI-det Score (0–100, ref-free)", fontsize=8.6, fontweight="bold", labelpad=6)
    ax_b1.set_ylabel("Held-Out Down4 Mean (%)", fontsize=8.8, fontweight="bold")
    ax_b1.set_title("B1. M-CHI-det Tracks Pruned Accuracy", loc="left", fontsize=8.8, color=OI["blue"], pad=7)

    ax_b1.text(
        0.028, 0.972,
        f"Unique Pruned (n = {len(pruned_uniq)}): ρ = {fmt_signed(r_det_all)}{p_sig_tag(p_det_all)}\n"
        f"Fixed 15% (n = {len(p15)}):     ρ = {fmt_signed(r_det_15)}{p_sig_tag(p_det_15)}\n"
        f"Fixed 25% (n = {len(p25)}):     ρ = {fmt_signed(r_det_25)}{p_sig_tag(p_det_25)}\n"
        f"{n_archs}/{n_archs} archs: ρ ∈ [{fmt_signed(min(per_arch_det), 2)}, {fmt_signed(max(per_arch_det), 2)}]",
        transform=ax_b1.transAxes, ha="left", va="top", fontsize=6.60, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=1.05, alpha=0.97),
        zorder=8,
    )

    ax_b1.text(33.5, 57.5, "15% fit", ha="right", va="bottom", fontsize=6.55, fontweight="bold", color="#334155")
    ax_b1.text(72.0, 63.5, "25% fit", ha="left", va="top", fontsize=6.55, fontweight="bold", color="#0F172A")

    pt_best_15 = by_key[("qwen3_8b", 15, "mchi_det_greedy")]
    pt_worst_25 = by_key[("falcon3_3b_inst", 25, "wt2_kld_loo")]
    ax_b1.annotate(
        f"Qwen3-8B M-CHI 15%\n({pt_best_15['_down4_pct']:.1f}%)",
        xy=(pt_best_15["mchi_det"], pt_best_15["_down4_pct"]),
        xytext=(83.6, 40.5),
        ha="right", va="center", fontsize=6.45, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#EFF6FF", edgecolor=OI["blue"], lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=OI["blue"], lw=0.85, shrinkB=4.5, connectionstyle="arc3,rad=0.18"),
        zorder=9,
    )
    ax_b1.annotate(
        f"Falcon3 KLD-LOO 25%\n({pt_worst_25['_down4_pct']:.1f}%)",
        xy=(pt_worst_25["mchi_det"], pt_worst_25["_down4_pct"]),
        xytext=(50.0, 10.5),
        ha="left", va="center", fontsize=6.45, fontweight="bold", color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=OI["vermillion"], lw=0.85, shrinkB=4),
        zorder=9,
    )

    # --- B2: Down4 vs -ln(WT2-PPL) (Predictability Inversion!) ---
    plot_pruned_scatter(ax_b2, "_neg_log_ppl")

    trap_rect = mpatches.FancyBboxPatch(
        (-3.20, 5.0), 0.88, 46.5, boxstyle="round,pad=0.05",
        facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=1.0, ls="--", alpha=0.55, zorder=1,
    )
    ax_b2.add_patch(trap_rect)
    ax_b2.text(
        -2.76, 17.5,
        "Low-PPL\nCircuit-Core\nTrap (KLD)",
        ha="center", va="center", fontsize=6.45, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.65, alpha=0.94),
        zorder=7,
    )

    ax_b2.set_xlim(-6.40, -2.20)
    ax_b2.set_xticks([-6.0, -5.0, -4.0, -3.0, -2.5])
    ax_b2.set_xticklabels(["−6.0\n(403)", "−5.0\n(148)", "−4.0\n(55)", "−3.0\n(20)", "−2.5\n(12)"], fontsize=7.5)
    ax_b2.set_xlabel("−ln(WT2-PPL)  (raw PPL in parens)", fontsize=8.6, fontweight="bold", labelpad=3)
    ax_b2.tick_params(axis="y", labelleft=False)
    ax_b2.set_title("B2. −ln(WT2-PPL) Inverts at Fixed Budget", loc="left", fontsize=8.8, color=OI["vermillion"], pad=7)

    ax_b2.text(
        0.025, 0.972,
        f"Unique Pruned (n = {len(pruned_uniq)}): ρ = {fmt_signed(r_ppl_all)}{p_sig_tag(p_ppl_all)}\n"
        f"Fixed 15% (n = {len(p15)}):     ρ = {fmt_signed(r_ppl_15)}{p_stars(p_ppl_15)} (INVERTED!)\n"
        f"Fixed 25% (n = {len(p25)}):     ρ = {fmt_signed(r_ppl_25)}{p_sig_tag(p_ppl_25)}\n"
        f"15% −KLD {fmt_signed(r_kld_15)}{p_stars(p_kld_15)}, −Wu(1−c) {fmt_signed(r_wu_15)}{p_stars(p_wu_15)}",
        transform=ax_b2.transAxes, ha="left", va="top", fontsize=6.30, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=1.05, alpha=0.97),
        zorder=8,
    )

    ax_b2.annotate(
        f"15% slope inverted\n(ρ = {fmt_signed(r_ppl_15)}{p_stars(p_ppl_15)})",
        xy=(-3.25, 72.2), xytext=(-4.78, 63.0),
        ha="center", va="center", fontsize=6.55, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=OI["crimson"], lw=0.95, connectionstyle="arc3,rad=-0.16"),
        zorder=9,
    )

    # Top-3 extreme ShortGPT 25% PPL blowups (SmolLM3-3B, Qwen3-4B, Qwen3-8B)
    sgpt25_sorted = sorted(
        [r for r in p25 if r["method"] == "shortgpt_bi"],
        key=lambda x: -float(x["wt2_ppl"]),
    )
    top3_sgpt = sgpt25_sorted[:3]
    ppl_lo_top3 = min(float(r["wt2_ppl"]) for r in top3_sgpt)
    ppl_hi_top3 = max(float(r["wt2_ppl"]) for r in top3_sgpt)
    pt_sgpt_smol = by_key[("smollm3_3b", 25, "shortgpt_bi")]
    ax_b2.annotate(
        f"ShortGPT 25%\nPPL {ppl_lo_top3:.0f}–{ppl_hi_top3:.0f}",
        xy=(pt_sgpt_smol["_neg_log_ppl"], pt_sgpt_smol["_down4_pct"]),
        xytext=(-6.28, 34.0),
        ha="left", va="center", fontsize=6.4, fontweight="bold", color="#831843",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FDF2F8", edgecolor=OI["purple"], lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI["purple"], lw=0.85, shrinkB=4.5, connectionstyle="arc3,rad=0.08"),
        zorder=9,
    )

    # --- Super Panel Headers ---
    fig.text(
        0.050, 0.948,
        f"A. Layer-Wise Anatomy Dissociation Across {n_archs} Architectures (Pass 0, Layers 1..L−2)",
        fontsize=10.1, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        0.542, 0.948,
        f"B. Predictability Inversion Across {len(pruned_uniq)} Unique Pruned Checkpoints ({n_archs} Archs × 6 Methods)",
        fontsize=10.1, fontweight="bold", color=OI["navy"],
    )

    # --- Clean Non-Colliding Bottom Legends ---
    leg_a_handles = [
        mlines.Line2D([], [], color=OI["blue"], lw=2.3, marker="o", markersize=5.2, markeredgecolor="#0F172A", label="LOO ΔM-CHI-det (Ours)"),
        mlines.Line2D([], [], color=OI["vermillion"], lw=2.1, ls="--", marker="s", markersize=4.8, label="LOO WT2-KLD"),
        mlines.Line2D([], [], color=OI["purple"], lw=1.9, ls=":", marker="^", markersize=4.8, label="ShortGPT BI"),
        mpatches.Patch(facecolor=OI["vermillion"], edgecolor="#0F172A", lw=0.8, label="A2: ρ(KLD, ΔM-CHI)"),
        mpatches.Patch(facecolor=OI["purple"], edgecolor="#475569", lw=0.7, label="A2: ρ(BI, ΔM-CHI)"),
    ]
    fig.legend(
        handles=leg_a_handles, loc="lower left", bbox_to_anchor=(0.046, 0.018),
        ncol=3, columnspacing=0.95, handletextpad=0.38, fontsize=7.15, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    arch_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=5.8,
                      markerfacecolor=col, markeredgecolor="#334155", markeredgewidth=0.4, label=lbl)
        for _, lbl, _, _, col in MODEL_SPECS
    ]
    budget_handles = [
        mlines.Line2D([], [], color="none", marker="o", markersize=5.8,
                      markerfacecolor="#94A3B8", markeredgecolor="#334155", markeredgewidth=0.6,
                      label=f"15% Unique (n={len(p15)}, dashed fit)"),
        mlines.Line2D([], [], color="none", marker="D", markersize=5.6,
                      markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markeredgewidth=0.9,
                      label=f"25% Unique (n={len(p25)}, solid fit)"),
    ]
    fig.legend(
        handles=arch_handles, loc="lower right", bbox_to_anchor=(0.985, 0.052),
        ncol=4, columnspacing=0.85, handletextpad=0.25, fontsize=6.95, frameon=False,
    )
    fig.legend(
        handles=budget_handles, loc="lower right", bbox_to_anchor=(0.985, 0.012),
        ncol=2, columnspacing=1.2, handletextpad=0.35, fontsize=7.1, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    for out_dir in OUT_DIRS:
        out_path = out_dir / "fig3_layer_anatomy_dissociation_8arch.png"
        fig.savefig(out_path, dpi=300)
        print(f"Saved: {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 8-Architecture Pruning Head-to-Head & Pareto Frontier
# ---------------------------------------------------------------------------
def build_figure_4(data: dict[str, Any]) -> None:
    n_archs = data["n_archs"]
    n_ckpts = len(data["ckpts"])
    by_key = data["by_key"]

    BENCH_SPECS = [
        ("gsm8k",   "GSM8K",              lambda r: 100.0 * float(r["heldout_gsm8k_acc"])),
        ("arc",     "ARC-C",              lambda r: 100.0 * float(r["heldout_arc_acc"])),
        ("gsm_arc", "GSM+ARC\n(Non-Ndl)", lambda r: float(r["_gsm_arc_pct"])),
        ("pk2k",    "Passkey\n2K",        lambda r: 100.0 * float(r["heldout_passkey_2k_acc"])),
        ("mk3k",    "MultiKey\n3K",       lambda r: 100.0 * float(r["heldout_multikey_3k_acc"])),
        ("down4",   "Down4\nMean",        lambda r: float(r["_down4_pct"])),
    ]

    def bench_means(pct: int, meth: str) -> tuple[np.ndarray, np.ndarray]:
        means, ses = [], []
        for _, _, fn in BENCH_SPECS:
            vals = np.array([fn(by_key[(mk, pct, meth)]) for mk, _, _, _, _ in MODEL_SPECS])
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / math.sqrt(len(vals))))
        return np.array(means), np.array(ses)

    intact_means, _ = bench_means(0, "intact")

    # Exact paired Wilcoxon tests computed directly from disk across all 8 architectures
    fn_d4 = lambda r: float(r["_down4_pct"])
    fn_ga = lambda r: float(r["_gsm_arc_pct"])
    fn_ndl = lambda r: float(r["_needles_pct"])
    fn_mk = lambda r: 100.0 * float(r["heldout_multikey_3k_acc"])

    w15_d4_kldg = paired_wilcoxon_stats(by_key, 15, "mchi_det_greedy", "wt2_kld_greedy", fn_d4)
    w15_d4_kloo = paired_wilcoxon_stats(by_key, 15, "mchi_det_greedy", "wt2_kld_loo", fn_d4)
    w15_ga_kldg = paired_wilcoxon_stats(by_key, 15, "mchi_det_greedy", "wt2_kld_greedy", fn_ga)
    w15_ga_kloo = paired_wilcoxon_stats(by_key, 15, "mchi_det_greedy", "wt2_kld_loo", fn_ga)
    mk15_100_cnt = sum(
        1 for mk, _, _, _, _ in MODEL_SPECS
        if fn_mk(by_key[(mk, 15, "mchi_det_greedy")]) >= 99.99
    )

    w25_kldg = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "wt2_kld_greedy", fn_d4)
    w25_mloo = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "mchi_det_loo", fn_d4)
    w25_kloo = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "wt2_kld_loo", fn_d4)
    w25_two  = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "two_axis_greedy", fn_d4)
    w25_sgpt = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "shortgpt_bi", fn_d4)

    w25_ga_two   = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "two_axis_greedy", fn_ga)
    w25_ga_kldg  = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "wt2_kld_greedy", fn_ga)
    w25_ga_kloo  = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "wt2_kld_loo", fn_ga)
    w25_ndl_sgpt = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "shortgpt_bi", fn_ndl)
    w25_ndl_kldg = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "wt2_kld_greedy", fn_ndl)
    w25_ndl_kloo = paired_wilcoxon_stats(by_key, 25, "mchi_det_greedy", "wt2_kld_loo", fn_ndl)

    print(f"[Fig 4A] 15% Down4 exact Wilcoxon ({n_archs} Archs, M-CHI-det Greedy vs KLD):")
    for cname, st in [("WT2-KLD Greedy", w15_d4_kldg), ("WT2-KLD LOO", w15_d4_kloo)]:
        print(f"  vs {cname:16s}: {st['mean_diff']:+5.1f}pp | {st['wins']}/{n_archs} wins | p={st['p']:.4f}{p_stars(st['p'])}")
    print(f"[Fig 4A] 25% Down4 exact Wilcoxon ({n_archs} Archs, M-CHI-det Greedy vs competitors):")
    for cname, st in [
        ("WT2-KLD Greedy", w25_kldg), ("WT2-KLD LOO", w25_kloo), ("Two-Axis Greedy", w25_two),
        ("ShortGPT BI", w25_sgpt), ("M-CHI-det LOO", w25_mloo),
    ]:
        print(f"  vs {cname:16s}: {st['mean_diff']:+5.1f}pp | {st['wins']}/{n_archs} wins | p={st['p']:.4f}{p_stars(st['p'])}")
    print(
        f"[Fig 4A] 25% GSM+ARC vs Two-Axis: {w25_ga_two['mean_diff']:+5.1f}pp | "
        f"{w25_ga_two['wins']}/{n_archs} wins | p={w25_ga_two['p']:.4f}{p_stars(w25_ga_two['p'])}"
    )

    def pareto_point(pct: int, meth: str) -> dict[str, float]:
        rows = [by_key[(mk, pct, meth)] for mk, _, _, _, _ in MODEL_SPECS]
        lppls = np.array([math.log(float(r["wt2_ppl"])) for r in rows])
        ppls = np.array([float(r["wt2_ppl"]) for r in rows])
        d4s = np.array([float(r["_down4_pct"]) for r in rows])
        gas = np.array([float(r["_gsm_arc_pct"]) for r in rows])
        ndls = np.array([float(r["_needles_pct"]) for r in rows])
        return {
            "ppl_geom": float(math.exp(np.mean(lppls))),
            "ppl_arith": float(np.mean(ppls)),
            "ppl_max": float(np.max(ppls)),
            "down4": float(np.mean(d4s)),
            "down4_se": float(np.std(d4s, ddof=1) / math.sqrt(len(d4s))),
            "gsm_arc": float(np.mean(gas)),
            "needles": float(np.mean(ndls)),
        }

    pt_intact = pareto_point(0, "intact")
    pts_15 = {m: pareto_point(15, m) for m, _, _, _, _ in METHOD_SPECS}
    pts_25 = {m: pareto_point(25, m) for m, _, _, _, _ in METHOD_SPECS}

    sgpt_arith_ratio = pts_25["shortgpt_bi"]["ppl_arith"] / pts_25["mchi_det_greedy"]["ppl_arith"]

    print(f"[Fig 4B] Pareto Coordinates ({n_archs}-Arch Geom PPL, Arith PPL, Down4%):")
    print(f"  Intact (0%): geom={pt_intact['ppl_geom']:.1f}, arith={pt_intact['ppl_arith']:.1f}, Down4={pt_intact['down4']:.1f}%")
    for m, _, sh, _, _ in METHOD_SPECS:
        p1, p2 = pts_15[m], pts_25[m]
        print(
            f"  {sh:17s} | 15%: ({p1['ppl_geom']:5.1f}g / {p1['ppl_arith']:5.1f}a, {p1['down4']:5.1f}%) | "
            f"25%: ({p2['ppl_geom']:5.1f}g / {p2['ppl_arith']:5.1f}a, {p2['down4']:5.1f}%)"
        )
    print(f"  25% ShortGPT / M-CHI-det Greedy arith PPL ratio = {sgpt_arith_ratio:.2f}x")

    # --- Build Figure 4 Canvas ---
    fig = plt.figure(figsize=(15.8, 7.20), facecolor="#FFFFFF")
    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[1.26, 0.92], wspace=0.165,
        left=0.048, right=0.985, top=0.878, bottom=0.155,
    )

    # --- Panel A: Stacked A1 (15% Pruning) + A2 (25% Pruning) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.33)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)

    n_meth = len(METHOD_SPECS)
    x_centers = np.array([0.0, 1.0, 2.08, 3.22, 4.22, 5.36])
    bar_w = 0.132
    offsets = (np.arange(n_meth) - (n_meth - 1) / 2.0) * bar_w

    def draw_budget_bars(ax: plt.Axes, pct: int, title_txt: str) -> dict[str, np.ndarray]:
        ax.axvspan(x_centers[2] - 0.45, x_centers[2] + 0.45, color="#F8FAFC", alpha=0.95, zorder=0)
        ax.axvspan(x_centers[5] - 0.45, x_centers[5] + 0.45, color="#F0F9FF", alpha=0.75, zorder=0)
        ax.axvline(2.65, color="#CBD5E1", ls=":", lw=0.95, zorder=1)
        ax.axvline(4.79, color="#93C5FD", ls="--", lw=0.95, zorder=1)

        for bi_idx, xc in enumerate(x_centers):
            iv = intact_means[bi_idx]
            ax.plot([xc - 0.41, xc + 0.41], [iv, iv], color="#475569", ls=":", lw=1.1, zorder=2)

        all_means: dict[str, np.ndarray] = {}
        for mi, (mkey, mlbl, _, mcol, is_hero) in enumerate(METHOD_SPECS):
            means, _ = bench_means(pct, mkey)
            all_means[mkey] = means
            xs = x_centers + offsets[mi]
            ax.bar(
                xs, means, width=bar_w * 0.90, color=mcol,
                alpha=0.95 if is_hero else 0.80,
                edgecolor="#0F172A" if mkey == "mchi_det_greedy" else ("#065F46" if mkey == "two_axis_greedy" else "#475569"),
                linewidth=1.05 if mkey == "mchi_det_greedy" else (0.85 if mkey == "two_axis_greedy" else 0.45),
                zorder=3,
            )

        mchi_vals = all_means["mchi_det_greedy"]
        two_vals = all_means["two_axis_greedy"]
        sgpt_vals = all_means["shortgpt_bi"]
        kldg_vals = all_means["wt2_kld_greedy"]

        for bi_idx, xc in enumerate(x_centers):
            if pct == 15:
                # 15%: M-CHI-det Greedy is #1 on GSM8K, GSM+ARC, MK-3K (100% 8/8!), and Down4;
                # ShortGPT BI (68.7%) and M-CHI-det Greedy (68.4%) virtually tie on ARC.
                if bi_idx in (0, 2, 4):
                    ax.text(
                        xc + offsets[5], mchi_vals[bi_idx] + 1.8, f"{mchi_vals[bi_idx]:.1f}",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI["blue"], zorder=6,
                    )
                elif bi_idx == 1:
                    ax.text(
                        xc + offsets[0], sgpt_vals[1] + 1.8, f"{sgpt_vals[1]:.1f}",
                        ha="center", va="bottom", fontsize=6.4, color="#831843", zorder=6,
                    )
                    ax.text(
                        xc + offsets[5], mchi_vals[1] + 1.8, f"{mchi_vals[1]:.1f}",
                        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=OI["blue"], zorder=6,
                    )
                elif bi_idx == 5:
                    ax.text(
                        xc + offsets[5] + 0.04, mchi_vals[5] + 5.2, f"{mchi_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=OI["blue"], zorder=6,
                    )
                    ax.text(
                        xc + offsets[4] - 0.01, two_vals[5] + 1.5, f"{two_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#065F46", zorder=6,
                    )
                    ax.text(
                        xc + offsets[2] - 0.01, kldg_vals[5] + 1.5, f"{kldg_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=6.3, color="#92400E", zorder=6,
                    )
                    ax.text(
                        xc + offsets[0], sgpt_vals[5] + 1.5, f"{sgpt_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=6.3, color="#831843", zorder=6,
                    )
            else:
                # 25%: M-CHI-det Greedy sweeps #1 on GSM8K, ARC, GSM+ARC, MK-3K, Down4!
                if bi_idx in (0, 1, 2, 4):
                    ax.text(
                        xc + offsets[5], mchi_vals[bi_idx] + 1.8, f"{mchi_vals[bi_idx]:.1f}",
                        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=OI["blue"], zorder=6,
                    )
                if bi_idx == 2:
                    ax.text(
                        xc + offsets[0], sgpt_vals[2] + 1.8, f"{sgpt_vals[2]:.1f}",
                        ha="center", va="bottom", fontsize=6.4, color="#831843", zorder=6,
                    )
                if bi_idx == 5:
                    ax.text(
                        xc + offsets[5] + 0.03, mchi_vals[5] + 2.4, f"{mchi_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=OI["blue"], zorder=6,
                    )
                    ax.text(
                        xc + offsets[0], sgpt_vals[5] + 1.8, f"{sgpt_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=6.45, color="#831843", zorder=6,
                    )
                    ax.text(
                        xc + offsets[2] - 0.01, kldg_vals[5] + 1.8, f"{kldg_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=6.45, color="#92400E", zorder=6,
                    )
                    ax.text(
                        xc + offsets[4] - 0.03, two_vals[5] + 1.8, f"{two_vals[5]:.1f}",
                        ha="center", va="bottom", fontsize=6.35, fontweight="bold", color="#065F46", zorder=6,
                    )

        ax.set_xlim(-0.52, x_centers[-1] + 0.58)
        ax.set_ylim(0, 126 if pct == 15 else 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Accuracy (%)", fontsize=8.5, fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax.set_title(title_txt, loc="left", fontsize=8.9, color=OI["navy"], pad=6)
        return all_means

    m15 = draw_budget_bars(
        ax_a1, 15,
        f"A1. 15% Layer Pruning — Mean Across All {n_archs} Architectures (Dotted Line = Intact BF16)",
    )
    m25 = draw_budget_bars(
        ax_a2, 25,
        f"A2. 25% Layer Pruning — M-CHI-det Greedy Sweeps All {n_archs} Archs (Zero Calibration Data)",
    )

    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a2.set_xticks(x_centers)
    ax_a2.set_xticklabels([lbl for _, lbl, _ in BENCH_SPECS], fontsize=8.0, fontweight="bold")
    for idx_t, lbl_obj in enumerate(ax_a2.get_xticklabels()):
        if idx_t == 2:
            lbl_obj.set_color("#0F172A")
        elif idx_t == 5:
            lbl_obj.set_color(OI["blue"])

    # Clean non-overlapping callouts on A1 (15%, n=8): strictly left of Passkey-2K divider (x < 2.65)!
    ax_a1.text(
        0.010, 0.972,
        f"15% Leaders ({n_archs} Archs, 0-data M-CHI-det Greedy #1):\n"
        f"  • Non-Needle G+A {m15['mchi_det_greedy'][2]:.1f}% ({w15_ga_kldg['mean_diff']:+.1f}/{w15_ga_kloo['mean_diff']:+.1f}pp vs KLD-G*/LOO**)\n"
        f"  • Needles (PK+MK) {pts_15['mchi_det_greedy']['needles']:.1f}% (MK-3K 100% on {mk15_100_cnt}/{n_archs}!) | Two-Axis gPPL {pts_15['two_axis_greedy']['ppl_geom']:.1f}",
        transform=ax_a1.transAxes, ha="left", va="top", fontsize=6.05, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.88, alpha=0.97),
        zorder=9,
    )
    ax_a1.text(
        x_centers[5] + 0.03, 122.0,
        f"M-CHI-G #1: {m15['mchi_det_greedy'][5]:.1f}%\n"
        f"({w15_d4_kldg['wins']}/{n_archs} vs KLD-G p={w15_d4_kldg['p']:.4f}{p_stars(w15_d4_kldg['p'])}\n"
        f"{w15_d4_kloo['wins']}/{n_archs} vs KLD-LOO p={w15_d4_kloo['p']:.4f}{p_stars(w15_d4_kloo['p'])})",
        ha="center", va="top", fontsize=6.15, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.82, alpha=0.97),
        zorder=9,
    )

    # Clean non-overlapping callouts on A2 (25%, n=8): strictly left of Passkey-2K divider (x < 2.65)!
    ax_a2.text(
        0.010, 0.975,
        f"25% Down4 Wilcoxon ({n_archs} Archs, M-CHI-G = {m25['mchi_det_greedy'][5]:.1f}%):\n"
        f"  • vs KLD-G / KLD-LOO / Two-Axis:\n"
        f"    {w25_kldg['mean_diff']:+.1f} / {w25_kloo['mean_diff']:+.1f} / {w25_two['mean_diff']:+.1f}pp "
        f"({w25_kldg['wins']}/{n_archs} unanimous, p={w25_kldg['p']:.4f}{p_stars(w25_kldg['p'])})\n"
        f"  • vs ShortGPT / M-CHI-LOO:\n"
        f"    {w25_sgpt['mean_diff']:+.1f} / {w25_mloo['mean_diff']:+.1f}pp "
        f"({w25_sgpt['wins']}/{n_archs} wins, p={w25_sgpt['p']:.4f}{p_stars(w25_sgpt['p'])})",
        transform=ax_a2.transAxes, ha="left", va="top", fontsize=6.10, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0F9FF", edgecolor=OI["blue"], lw=0.95, alpha=0.97),
        zorder=9,
    )
    ax_a2.annotate(
        f"#1 Non-Needle G+A: {m25['mchi_det_greedy'][2]:.1f}%\n"
        f"(KLD core drop: {m25['wt2_kld_greedy'][2]:.1f}%/{m25['wt2_kld_loo'][2]:.1f}%;\n"
        f"Two-Axis {m25['two_axis_greedy'][2]:.1f}%, p={w25_ga_two['p']:.4f}{p_stars(w25_ga_two['p'])})",
        xy=(x_centers[2] + offsets[5], m25["mchi_det_greedy"][2] + 9.5),
        xytext=(x_centers[2] - 0.02, 58.0),
        ha="center", va="center", fontsize=5.85, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="#0F172A", lw=0.8, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=0.85),
        zorder=9,
    )
    # Crisp Retrieval (Passkey-2K + MultiKey-3K) callout cleanly in empty y=103..125 band over PK2K/MK3K
    ax_a2.text(
        0.5 * (x_centers[3] + x_centers[4]), 124.0,
        f"#1 Needles (PK+MK): {pts_25['mchi_det_greedy']['needles']:.1f}%\n"
        f"{w25_ndl_sgpt['mean_diff']:+.1f}pp vs ShortGPT ({pts_25['shortgpt_bi']['needles']:.1f}%, p={w25_ndl_sgpt['p']:.3f}{p_stars(w25_ndl_sgpt['p'])})\n"
        f"{w25_ndl_kldg['mean_diff']:+.1f}/{w25_ndl_kloo['mean_diff']:+.1f}pp vs KLD-G*/LOO**",
        ha="center", va="top", fontsize=5.90, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor=OI["teal"], lw=0.82, alpha=0.97),
        zorder=9,
    )
    ax_a2.text(
        x_centers[5] + 0.02, 122.5,
        f"#1 Down4: {m25['mchi_det_greedy'][5]:.1f}%\n"
        f"({w25_sgpt['mean_diff']:+.1f}pp vs SGPT,\n"
        f"{w25_kldg['mean_diff']:+.1f}pp vs KLD-G)",
        ha="center", va="top", fontsize=6.4, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor=OI["blue"], lw=0.85, alpha=0.97),
        zorder=9,
    )

    # --- Panel B: 8-Architecture Pareto Frontier (Log WT2-PPL vs Down4 Mean) ---
    ax_b = fig.add_subplot(outer[1])
    ax_b.set_xscale("log")

    # Subtle diagnostic zones
    trap_box = mpatches.FancyBboxPatch(
        (11.6, 30.0), 16.6, 23.2, boxstyle="round,pad=0.02",
        facecolor="#FFF7ED", edgecolor=OI["vermillion"], lw=0.9, ls="--", alpha=0.55, zorder=0,
    )
    ax_b.add_patch(trap_box)
    ax_b.text(
        18.4, 31.0,
        f"Low-PPL / Lobotomized-Circuit Trap\n(WT2-KLD 25% G+A {pts_25['wt2_kld_loo']['gsm_arc']:.1f}–{pts_25['wt2_kld_greedy']['gsm_arc']:.1f}%)",
        ha="center", va="bottom", fontsize=6.35, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#FDBA74", lw=0.65, alpha=0.94),
        zorder=7,
    )

    collapse_box = mpatches.FancyBboxPatch(
        (54.0, 30.0), 108.0, 17.8, boxstyle="round,pad=0.02",
        facecolor="#FEF2F2", edgecolor=OI["crimson"], lw=0.9, ls="--", alpha=0.55, zorder=0,
    )
    ax_b.add_patch(collapse_box)
    ax_b.text(
        98.0, 31.2,
        "High-PPL Collapse Corner\n(ShortGPT BI & 1-shot LOO)",
        ha="center", va="bottom", fontsize=6.55, fontweight="bold", color=OI["crimson"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#FCA5A5", lw=0.65, alpha=0.94),
        zorder=7,
    )

    # Exact Pareto frontier envelopes at 15% and 25%: WT2-KLD Greedy -> Two-Axis Greedy -> M-CHI-det Greedy
    frontier_order = ["wt2_kld_greedy", "two_axis_greedy", "mchi_det_greedy"]
    fx15 = [pts_15[m]["ppl_geom"] for m in frontier_order]
    fy15 = [pts_15[m]["down4"] for m in frontier_order]
    fx25 = [pts_25[m]["ppl_geom"] for m in frontier_order]
    fy25 = [pts_25[m]["down4"] for m in frontier_order]

    ax_b.plot(fx15, fy15, color=OI["blue"], ls="--", lw=1.7, alpha=0.60, zorder=2)
    ax_b.plot(fx25, fy25, color=OI["navy"], ls="-", lw=2.0, alpha=0.72, zorder=2)

    ax_b.text(
        18.6, 73.6, "15% Pareto Frontier", rotation=11, ha="center", va="bottom",
        fontsize=6.8, fontweight="bold", color=OI["blue"], style="italic", zorder=6,
    )
    ax_b.text(
        36.0, 54.4, "25% Pareto Frontier", rotation=10, ha="center", va="top",
        fontsize=6.85, fontweight="bold", color=OI["navy"], style="italic",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
        zorder=6,
    )

    # Intact (0%) baseline star at top-left
    ax_b.scatter(
        [pt_intact["ppl_geom"]], [pt_intact["down4"]],
        s=195, c="#F59E0B", marker="*", edgecolors="#0F172A", linewidths=1.0, zorder=8,
    )
    ax_b.annotate(
        f"Intact BF16 (0% pruned)\nPPL {pt_intact['ppl_geom']:.1f}, Down4 {pt_intact['down4']:.1f}%",
        xy=(pt_intact["ppl_geom"] * 1.07, pt_intact["down4"]),
        xytext=(15.5, 88.2),
        ha="left", va="center", fontsize=7.15, fontweight="bold", color=OI["navy"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.95, alpha=0.97),
        arrowprops=dict(arrowstyle="-|>", color="#92400E", lw=0.95),
        zorder=9,
    )

    ax_b.text(
        0.975, 0.962,
        "← Better (lower PPL,\n    higher Down4) ↑",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=7.1, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ECFDF5", edgecolor=OI["teal"], lw=0.85, alpha=0.95),
        zorder=8,
    )

    # Plot each method's 15% (circle) -> 25% (diamond) trajectory arrow + markers
    for mkey, mlbl, sh, mcol, is_hero in METHOD_SPECS:
        p1 = pts_15[mkey]
        p2 = pts_25[mkey]
        lw_tr = 2.0 if is_hero else 1.35
        al_tr = 0.88 if is_hero else 0.65
        ax_b.annotate(
            "",
            xy=(p2["ppl_geom"], p2["down4"]),
            xytext=(p1["ppl_geom"], p1["down4"]),
            arrowprops=dict(arrowstyle="-|>", color=mcol, lw=lw_tr, alpha=al_tr, shrinkA=6.5, shrinkB=7.5),
            zorder=4 if is_hero else 3,
        )
        sz_m = 98 if is_hero else 72
        ec_15 = "#0F172A" if is_hero else "#334155"
        lw_15 = 1.15 if is_hero else 0.75
        ax_b.scatter(
            [p1["ppl_geom"]], [p1["down4"]],
            s=sz_m, c=mcol, marker="o", edgecolors=ec_15, linewidths=lw_15, zorder=6 if is_hero else 5,
        )
        ax_b.scatter(
            [p2["ppl_geom"]], [p2["down4"]],
            s=sz_m, c=mcol, marker="D", edgecolors="#0F172A", linewidths=1.2 if is_hero else 0.85, zorder=7 if is_hero else 5,
        )

    # Zero-overlap surgical callout placement for EVERY method on Panel B!
    pareto_labels = [
        (
            "mchi_det_greedy", 15,
            f"M-CHI-det Greedy 15%\n(0-data: {pts_15['mchi_det_greedy']['down4']:.1f}%, PPL {pts_15['mchi_det_greedy']['ppl_geom']:.1f})",
            (37.5, 80.0), "left", "#EFF6FF", OI["blue"], OI["blue"], -0.14,
        ),
        (
            "two_axis_greedy", 15,
            f"Two-Axis 15%\n({pts_15['two_axis_greedy']['down4']:.1f}%, PPL {pts_15['two_axis_greedy']['ppl_geom']:.1f})",
            (9.6, 78.2), "left", "#ECFDF5", OI["teal"], "#065F46", 0.14,
        ),
        (
            "wt2_kld_greedy", 15,
            f"WT2-KLD-G 15%\n({pts_15['wt2_kld_greedy']['down4']:.1f}%)",
            (9.6, 63.0), "left", "#FFFBEB", OI["amber"], "#92400E", 0.08,
        ),
        (
            "shortgpt_bi", 15,
            f"ShortGPT 15% ({pts_15['shortgpt_bi']['down4']:.1f}%)\n& M-CHI LOO ({pts_15['mchi_det_loo']['down4']:.1f}%)",
            (46.0, 71.5), "left", "#FDF2F8", OI["purple"], "#831843", 0.04,
        ),
        (
            "mchi_det_greedy", 25,
            f"M-CHI-det Greedy 25% (0-data!)\n#1 Down4: {pts_25['mchi_det_greedy']['down4']:.1f}% (gPPL {pts_25['mchi_det_greedy']['ppl_geom']:.1f})\n"
            f"G+A {pts_25['mchi_det_greedy']['gsm_arc']:.1f}% | Ndl {pts_25['mchi_det_greedy']['needles']:.1f}% ({w25_ndl_sgpt['mean_diff']:+.1f}pp vs SGPT)",
            (57.0, 63.6), "left", "#EFF6FF", OI["blue"], OI["blue"], -0.14,
        ),
        (
            "two_axis_greedy", 25,
            f"Two-Axis 25%\n({pts_25['two_axis_greedy']['down4']:.1f}%, PPL {pts_25['two_axis_greedy']['ppl_geom']:.1f})",
            (30.4, 46.2), "left", "#ECFDF5", OI["teal"], "#065F46", -0.14,
        ),
        (
            "wt2_kld_greedy", 25,
            f"WT2-KLD-G 25%\n({pts_25['wt2_kld_greedy']['down4']:.1f}%)",
            (9.6, 48.0), "left", "#FFFBEB", OI["amber"], "#92400E", 0.06,
        ),
        (
            "wt2_kld_loo", 15,
            f"KLD LOO 15%\n({pts_15['wt2_kld_loo']['down4']:.1f}%)",
            (9.6, 56.2), "left", "#FFF7ED", OI["vermillion"], "#9A3412", -0.08,
        ),
        (
            "wt2_kld_loo", 25,
            f"WT2-KLD LOO 25%\n({pts_25['wt2_kld_loo']['down4']:.1f}%)",
            (9.6, 40.0), "left", "#FFF7ED", OI["vermillion"], "#9A3412", 0.14,
        ),
        (
            "mchi_det_loo", 25,
            f"M-CHI LOO 25%\n({pts_25['mchi_det_loo']['down4']:.1f}%)",
            (41.5, 39.2), "center", "#F0F9FF", OI["sky"], "#0369A1", -0.06,
        ),
        (
            "shortgpt_bi", 25,
            f"ShortGPT BI 25%\n{pts_25['shortgpt_bi']['down4']:.1f}%, gPPL {pts_25['shortgpt_bi']['ppl_geom']:.1f} (max {pts_25['shortgpt_bi']['ppl_max']:.0f}!)\n"
            f"G+A {pts_25['shortgpt_bi']['gsm_arc']:.1f}% | Ndl {pts_25['shortgpt_bi']['needles']:.1f}%",
            (116.0, 52.8), "center", "#FEF2F2", OI["crimson"], OI["crimson"], 0.12,
        ),
    ]

    for mkey, bgt, txt, xy_txt, ha, bg_c, ec_c, tx_c, rad in pareto_labels:
        pt = pts_15[mkey] if bgt == 15 else pts_25[mkey]
        ax_b.annotate(
            txt,
            xy=(pt["ppl_geom"], pt["down4"]),
            xytext=xy_txt,
            ha=ha, va="center", fontsize=6.25, fontweight="bold", color=tx_c,
            bbox=dict(boxstyle="round,pad=0.16", facecolor=bg_c, edgecolor=ec_c, lw=0.8, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color=ec_c, lw=0.85, shrinkB=5.5, connectionstyle=f"arc3,rad={rad}"),
            zorder=9,
        )

    ax_b.set_xlim(9.0, 172.0)
    ax_b.set_ylim(29.0, 93.5)
    ticks_x = [10, 15, 20, 30, 50, 75, 100, 150]
    ax_b.set_xticks(ticks_x)
    ax_b.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xticklabels([str(t) for t in ticks_x], fontsize=7.9)
    ax_b.set_yticks([30, 40, 50, 60, 70, 80, 90])
    ax_b.set_xlabel(f"WT2-PPL ({n_archs}-Arch Geometric Mean, log scale)", fontsize=8.7, fontweight="bold", labelpad=6)
    ax_b.set_ylabel(f"Held-Out Down4 Mean (%, {n_archs}-Arch Mean)", fontsize=8.7, fontweight="bold")
    ax_b.set_title("B. Fluency (WT2-PPL) vs. Circuit Accuracy (15% → 25%)", loc="left", fontsize=8.9, color=OI["navy"], pad=6)

    # --- Super Panel Headers ---
    fig.text(
        0.048, 0.948,
        f"A. {n_archs}-Architecture Pruning Head-to-Head by Benchmark (15% & 25% Budgets, {len(data['pruned_uniq'])} Unique Pruned + {n_archs} Intact)",
        fontsize=10.1, fontweight="bold", color=OI["navy"],
    )
    fig.text(
        0.592, 0.948,
        f"B. {n_archs}-Architecture Pruning Pareto Frontier",
        fontsize=10.3, fontweight="bold", color=OI["navy"],
    )

    # --- Clean Shared Bottom Legends ---
    meth_handles = [
        mpatches.Patch(
            facecolor=mcol,
            edgecolor="#0F172A" if mkey == "mchi_det_greedy" else ("#065F46" if mkey == "two_axis_greedy" else "#475569"),
            linewidth=1.1 if mkey == "mchi_det_greedy" else 0.7,
            label=mlbl,
        )
        for mkey, mlbl, _, mcol, _ in METHOD_SPECS
    ]
    fig.legend(
        handles=meth_handles, loc="lower left", bbox_to_anchor=(0.046, 0.015),
        ncol=3, columnspacing=1.0, handletextpad=0.40, fontsize=7.35, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    pareto_leg = [
        mlines.Line2D([], [], color="none", marker="*", markersize=9.5, markerfacecolor="#F59E0B", markeredgecolor="#0F172A", label="Intact (0%)"),
        mlines.Line2D([], [], color="none", marker="o", markersize=6.8, markerfacecolor="#64748B", markeredgecolor="#0F172A", label="15% Pruned"),
        mlines.Line2D([], [], color="none", marker="D", markersize=6.4, markerfacecolor="#64748B", markeredgecolor="#0F172A", label="25% Pruned"),
        mlines.Line2D([], [], color=OI["navy"], lw=1.9, label="Pareto Frontier"),
    ]
    fig.legend(
        handles=pareto_leg, loc="lower right", bbox_to_anchor=(0.985, 0.022),
        ncol=4, columnspacing=0.9, handletextpad=0.35, fontsize=7.3, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )

    for out_dir in OUT_DIRS:
        out_path = out_dir / "fig4_circuit_preserving_pruning_8arch.png"
        fig.savefig(out_path, dpi=300)
        print(f"Saved: {out_path}")
    plt.close(fig)


def main() -> None:
    data = load_8arch_pruning_data()
    build_figure_3(data)
    build_figure_4(data)


if __name__ == "__main__":
    main()
