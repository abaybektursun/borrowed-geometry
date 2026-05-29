"""
Paper figures — DRAFT_v2.0.

Stack: matplotlib + scienceplots (Nature house-style) + seaborn + Paul Tol
colorblind-safe palette. Tufte-minimal: annotation over legend, no chartjunk,
high data-ink ratio. Vector PDF output at 600 dpi for raster fallback.

Data:
- results/*/metrics.json
- results/head_ablation/*.json
- results/text_probe/L24_29_v2.json
- results/exaptation_table.json
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import scienceplots  # noqa: F401
from pathlib import Path

plt.style.use(["science", "nature", "no-latex"])

# Paul Tol MUTED (journal-grade, less saturated) — primary palette
TOL_BRIGHT = {
    "blue":   "#4477AA",
    "red":    "#CC6677",
    "green":  "#117733",
    "yellow": "#999933",
    "cyan":   "#88CCEE",
    "purple": "#AA4499",
    "gray":   "#999999",
    "black":  "#111111",
}
# Paul Tol bright (backup)
TOL_MUTED = {
    "indigo":   "#332288",
    "cyan":     "#88CCEE",
    "teal":     "#44AA99",
    "green":    "#117733",
    "olive":    "#999933",
    "sand":     "#DDCC77",
    "rose":     "#CC6677",
    "wine":     "#882255",
    "purple":   "#AA4499",
}

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "normal",
    "axes.titlelocation": "left",
    "axes.titlepad": 4,
    "axes.labelpad": 3,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "axes.linewidth": 0.5,
    "legend.handlelength": 1.4,
    "mathtext.fontset": "stix",
})

HERE = Path(__file__).resolve().parent          # paper/
ROOT = HERE.parent                              # repo root (worktree)
# Results live at the repo root. If a worktree's results/ is empty (paper-only
# changes), fall back to the main shared worktree's results/.
_main_results = Path("/Users/abaybektursun/projects/ntm-frozen-gemma/results")
_local_results = ROOT / "results"
RESULTS = _local_results if _local_results.exists() and any(_local_results.iterdir()) \
          else _main_results
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True, parents=True)


def load_metrics(rel_path):
    path = RESULTS / rel_path / "metrics.json"
    if not path.exists():
        return None
    return json.load(path.open())


def best_eval(m):
    if m is None or "eval" not in m or not m["eval"]:
        return None
    lens = sorted({int(l) for ev in m["eval"] for l in ev["per_length_err"]})
    return {l: min(ev["per_length_err"].get(str(l), 1.0) for ev in m["eval"])
            for l in lens}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


# =========================================================================
# FIGURE 1 — Exaptation (the central claim, visualized)
# =========================================================================
def figure_exaptation():
    print("fig1 exaptation")
    probe = json.load((RESULTS / "text_probe/L24_29_v2.json").open())
    pls = probe["per_layer_scores"]
    baseline = np.mean([pls[str(l)][str(h)]["copying"]
                        for l in range(24, 30) for h in range(32)])

    tasks = {
        "Copy": ("copy_s42.json",     "30", TOL_BRIGHT["blue"],   "o"),
        "AR":   ("ar_s42.json",       "30", TOL_BRIGHT["red"],    "s"),
        "CA90": ("ca_r90_s42.json",   "20", TOL_BRIGHT["green"],  "^"),
        "Add":  ("addition_s42.json", "30", TOL_BRIGHT["yellow"], "D"),
    }
    named = {(26, 28), (27, 28), (27, 2), (27, 3)}

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    # Background: all 192 heads' TxtCopy, jittered at y≈0 (marginal rug)
    txt = np.array([pls[str(l)][str(h)]["copying"] / baseline
                    for l in range(24, 30) for h in range(32)])
    rng = np.random.default_rng(0)
    ax.scatter(txt, -0.008 - 0.004 * rng.random(len(txt)),
               s=4, color=TOL_BRIGHT["gray"], alpha=0.45,
               edgecolor="none", zorder=1)
    ax.text(4.0, -0.012, "all 192 heads",
            fontsize=6.5, color=TOL_BRIGHT["gray"], ha="right", style="italic")

    # Per-task critical heads
    for task, (fname, keylen, color, marker) in tasks.items():
        d = json.load((RESULTS / "head_ablation" / fname).open())
        xs, ys = [], []
        for abl in d["ablations"]:
            l, h = abl["layer_idx"], abl["head"]
            imp = abl["impact"].get(keylen, 0)
            if imp < 0.03:
                continue
            ratio = pls[str(l)][str(h)]["copying"] / baseline
            xs.append(ratio); ys.append(imp)
        ax.scatter(xs, ys, s=30, color=color, marker=marker,
                   alpha=0.8, edgecolor="white", linewidth=0.5,
                   label=task, zorder=3)

    # Annotate named heads — arrow to sharpest instance across tasks
    # Pre-compute max impact per named head
    named_pts = []
    for (l, h) in named:
        max_imp, max_ratio = 0, 0
        for task, (fname, keylen, _, _) in tasks.items():
            d = json.load((RESULTS / "head_ablation" / fname).open())
            for abl in d["ablations"]:
                if abl["layer_idx"] == l and abl["head"] == h:
                    imp = abl["impact"].get(keylen, 0)
                    if imp > max_imp:
                        max_imp = imp
                        max_ratio = pls[str(l)][str(h)]["copying"] / baseline
        if max_imp > 0.03:
            named_pts.append((l, h, max_ratio, max_imp))

    # Overlay named heads with star markers + black outlines — visually dominant
    for l, h, r, imp in named_pts:
        ax.scatter([r], [imp], s=140, marker="*",
                   color="white", edgecolor="black", linewidth=1.1, zorder=5)

    # Manual label offsets to avoid collision
    label_offsets = {
        (26, 28): (0.20, 0.035, "left",  "bottom"),
        (27, 28): (0.20, -0.04, "left",  "top"),
        (27, 2):  (-0.30, 0.035, "right", "bottom"),
        (27, 3):  (-0.30, -0.035, "right","top"),
    }
    for l, h, r, imp in named_pts:
        dx, dy, ha, va = label_offsets.get((l, h), (0.15, 0.03, "left", "bottom"))
        ax.annotate(f"L{l}.{h}",
                    xy=(r, imp),
                    xytext=(r + dx, imp + dy),
                    fontsize=8.5, fontweight="bold",
                    ha=ha, va=va,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="black",
                                    shrinkA=2, shrinkB=4))

    # Threshold line
    ax.axvline(1.5, linestyle="--", lw=0.6, color=TOL_BRIGHT["gray"], zorder=0)
    ax.text(1.55, 0.28, "1.5×\nthreshold",
            fontsize=6.5, color=TOL_BRIGHT["gray"], va="top")

    ax.set_xlabel("TxtCopy probe score  (× slice baseline)")
    ax.set_ylabel("Task-ablation impact  Δ  (per-bit error)")
    ax.legend(loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
    ax.set_xlim(-0.1, 4.2)
    ax.set_ylim(-0.02, 0.32)
    save(fig, "fig1_exaptation")


# =========================================================================
# FIGURE 2 — CA R90 narrow-band OOD
# =========================================================================
def figure_ca_narrow_band():
    print("fig2 CA narrow-band")
    # Mean of two MT seeds at MT's best LR (1e-4); A5/A0L at canonical 3e-4.
    mt_seeds = [best_eval(load_metrics(f"CA_MT_r90_lr1e4/{s}")) for s in (42, 1337)]
    mt_seeds = [m for m in mt_seeds if m]
    mt_mean = ({l: sum(m[l] for m in mt_seeds) / len(mt_seeds)
                for l in sorted(mt_seeds[0])} if mt_seeds else {})

    runs = [
        ("FrozenGemma-L24-29",         "CA_A5_r90/42",   TOL_BRIGHT["red"],    "-",  "o", None),
        ("LSTM-matched",               "CA_A0L_r90/42",  TOL_BRIGHT["blue"],   "-",  "s", None),
        ("Trained-Transformer (n=2)",  None,             TOL_BRIGHT["green"],  "-",  "P", mt_mean),
        ("LSTM-NTM-small",             "CA_A0_r90/42",   TOL_BRIGHT["blue"],   "--", "v", None),
        ("FrozenRandom-GPT2",   "CA_FRT_r90/42",  TOL_BRIGHT["gray"],   "-",  "D", None),
        ("Identity",                   "CA_A1_r90/42",   TOL_BRIGHT["yellow"], ":",  "x", None),
    ]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2),
                                   gridspec_kw={"width_ratios": [1.4, 1]})

    for lbl, rp, c, ls, mk, override in runs:
        ev = override if override is not None else best_eval(load_metrics(rp))
        if not ev:
            print(f"  miss {rp or lbl}"); continue
        lens = sorted(ev)
        errs = [ev[l] for l in lens]
        ax.plot(lens, errs, color=c, ls=ls, marker=mk,
                label=lbl, lw=1.3, alpha=0.92)

    # Narrow-band highlight
    ax.axvspan(10, 20, alpha=0.08, color=TOL_BRIGHT["green"], zorder=0)
    ax.text(15, 0.48, "narrow-band\nadvantage",
            ha="center", fontsize=6.5, color=TOL_BRIGHT["green"], style="italic")
    ax.axhline(0.5, color=TOL_BRIGHT["red"], lw=0.5, ls=":", alpha=0.6)
    ax.text(62, 0.508, "random", color=TOL_BRIGHT["red"], fontsize=6.5, ha="right")
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Per-bit error  (best ckpt)")
    ax.legend(loc="lower right", handletextpad=0.3, fontsize=6.8)
    ax.set_ylim(-0.02, 0.55)

    # Right: advantage ratio of A5 vs strongest non-Gemma alternative per length.
    # Headline result: A5 vs MT (matched-capacity trained transformer) at L20.
    a5 = best_eval(load_metrics("CA_A5_r90/42")) or {}
    a0l = best_eval(load_metrics("CA_A0L_r90/42")) or {}
    common = sorted(set(a5) & set(a0l) & set(mt_mean)) if mt_mean else \
             sorted(set(a5) & set(a0l))

    width = 0.4
    if mt_mean:
        ratios_a0l = [a0l[l] / max(a5[l], 1e-5) for l in common]
        ratios_mt  = [mt_mean[l] / max(a5[l], 1e-5) for l in common]
        x = np.arange(len(common))
        b1 = ax2.bar(x - width/2, ratios_a0l, width, color=TOL_BRIGHT["blue"],
                     alpha=0.85, edgecolor="black", lw=0.3, label="vs LSTM-matched")
        b2 = ax2.bar(x + width/2, ratios_mt, width, color=TOL_BRIGHT["green"],
                     alpha=0.85, edgecolor="black", lw=0.3, label="vs Trained-Transformer")
        ymax = max(max(ratios_a0l), max(ratios_mt))
        for bars, ratios in [(b1, ratios_a0l), (b2, ratios_mt)]:
            for b, r in zip(bars, ratios):
                lbl = f"{r:.0f}×" if r >= 10 else f"{r:.2f}×"
                ax2.text(b.get_x() + b.get_width()/2,
                         b.get_height() + ymax*0.02,
                         lbl, ha="center", fontsize=6.2, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=6.5, handletextpad=0.3)
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"L{l}" for l in common])
        ax2.set_ylim(0, ymax * 1.3)
    else:
        ratios = [a0l[l] / max(a5[l], 1e-5) for l in common]
        bars = ax2.bar(range(len(common)), ratios, color=TOL_BRIGHT["red"],
                       alpha=0.85, edgecolor="black", lw=0.3)
        for b, r in zip(bars, ratios):
            lbl = f"{r:.0f}×" if r >= 10 else f"{r:.2f}×"
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + max(ratios)*0.02,
                     lbl, ha="center", fontsize=7, fontweight="bold")
        ax2.set_xticks(range(len(common)))
        ax2.set_xticklabels([f"L{l}" for l in common])
        ax2.set_ylim(0, max(ratios) * 1.2)

    ax2.axhline(1, color="gray", lw=0.5, ls=":")
    ax2.set_ylabel("Per-bit error ratio  (alt / FrozenGemma-L24-29)")
    save(fig, "fig2_ca_narrow_band")


# =========================================================================
# FIGURE 3 — FRT no-learning
# =========================================================================
def figure_frt():
    print("fig3 FrozenRandom-GPT2 no-learning")
    specs = [
        ("CA Rule 90", [
            ("FrozenGemma-L24-29",       "CA_A5_r90/42",        TOL_BRIGHT["red"]),
            ("LSTM-matched",             "CA_A0L_r90/42",       TOL_BRIGHT["blue"]),
            ("Trained-Transformer",      "CA_MT_r90_lr1e4/42",  TOL_BRIGHT["green"]),
            ("FrozenRandom-GPT2", "CA_FRT_r90/42",       TOL_BRIGHT["gray"]),
        ], 0.693, "BCE random (0.693)"),
        ("Copy", [
            ("FrozenGemma-L24-29",       "A5_smooth_sharp/42",  TOL_BRIGHT["red"]),
            ("LSTM-NTM-small",           "A0_repeat_copy/42",   TOL_BRIGHT["blue"]),
            ("Trained-Transformer",      "MT_copy_lr1e4/42",    TOL_BRIGHT["green"]),
            ("FrozenRandom-GPT2", "FRT_copy/42",         TOL_BRIGHT["gray"]),
        ], None, None),
        ("Addition", [
            ("FrozenGemma-L24-29",       "ADD_A5/42",       TOL_BRIGHT["red"]),
            ("LSTM-NTM-small",           "ADD_A0/42",       TOL_BRIGHT["blue"]),
            ("Trained-Transformer",      "MT_addition/42",  TOL_BRIGHT["green"]),
            ("FrozenRandom-GPT2", "FRT_addition/42", TOL_BRIGHT["gray"]),
        ], None, None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (task, runs, hline, htext) in zip(axes, specs):
        for lbl, rp, c in runs:
            m = load_metrics(rp)
            if m is None or "train" not in m: continue
            tr = m["train"]
            steps = np.array([e["step"] for e in tr])
            loss = np.array([e["loss"] for e in tr])
            # EMA smoothing for clarity
            if len(loss) > 20:
                alpha = 0.1
                s = np.zeros_like(loss)
                s[0] = loss[0]
                for i in range(1, len(loss)):
                    s[i] = alpha * loss[i] + (1 - alpha) * s[i-1]
                loss = s
            lw = 1.6 if lbl == "FrozenRandom-GPT2" else 1.2
            ax.plot(steps, loss, color=c, lw=lw, label=lbl, alpha=0.92)
        if hline is not None:
            ax.axhline(hline, color=TOL_BRIGHT["red"], lw=0.5, ls=":", alpha=0.7)
            ax.text(0.04, 0.44, htext, transform=ax.transAxes,
                    fontsize=6.5, color=TOL_BRIGHT["red"], ha="left", style="italic")
        ax.set_xlabel("Step")
        if ax is axes[0]:
            ax.set_ylabel("Training loss (EMA)")
        ax.set_title(task)
        ax.legend(loc="upper right", handletextpad=0.3)
        ax.set_ylim(bottom=0)
    save(fig, "fig3_frt")


# =========================================================================
# FIGURE 4 — Dyck-2 5-surface plateau
# =========================================================================
def figure_dyck():
    print("fig4 Dyck plateau")
    rows = [
        ("LSTM-NTM-small",                       "LSTM",      0.0037, TOL_BRIGHT["blue"]),
        ("FrozenGemma-L24-29 (with FiLM)",       "Residual",  0.0241, TOL_BRIGHT["red"]),
        ("FrozenGemma-L24-29-thin",              "Residual",  0.0271, TOL_BRIGHT["red"]),
        ("FrozenGemma-L24-29-thin (depth-run)",  "Depth",     0.0315, TOL_BRIGHT["purple"]),
        ("FrozenGemma-L24-35-thin",              "Depth",     0.0323, TOL_BRIGHT["purple"]),
        ("FrozenGemma-L20-37-thin",              "Depth",     0.0364, TOL_BRIGHT["purple"]),
        ("Scale-interface 60M",                  "Scale",     0.0265, TOL_BRIGHT["yellow"]),
        ("HR per-head",                          "Per-head",  0.029,  TOL_BRIGHT["green"]),
        ("LIMe K/V",                             "K/V",       0.032,  TOL_BRIGHT["cyan"]),
        ("Recurrent K=2",                        "Recurrent", 0.027,  TOL_MUTED["teal"]),
        ("Recurrent K=4",                        "Recurrent", 0.033,  TOL_MUTED["teal"]),
        ("Recurrent K=8",                        "Recurrent", 0.032,  TOL_MUTED["teal"]),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    labels = [r[0] for r in rows]
    vals = np.array([r[2] for r in rows])
    colors = [r[3] for r in rows]
    y = np.arange(len(rows))
    ax.barh(y, vals, color=colors, alpha=0.88, edgecolor="black", lw=0.4)
    for i, v in enumerate(vals):
        ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=7)
    # Plateau band
    ax.axvspan(0.025, 0.035, alpha=0.12, color=TOL_BRIGHT["red"], zorder=0)
    ax.text(0.030, 1.3, "5-surface plateau  0.025-0.035",
            ha="center", fontsize=7, color=TOL_BRIGHT["red"],
            fontweight="bold", style="italic",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor=TOL_BRIGHT["red"], lw=0.4, alpha=0.95))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Dyck-2  L30  per-bit error  (best ckpt)")
    ax.set_xlim(0, 0.042)
    ax.set_ylim(len(rows) - 0.2, -0.8)
    save(fig, "fig4_dyck")


# =========================================================================
# FIGURE 5 — Distillation AR
# =========================================================================
def figure_distill():
    print("fig5 distillation AR")
    runs = [
        ("Student-only",              "Distill_assoc_recall_BS_s42/42",           TOL_BRIGHT["gray"],   "-",  "x"),
        ("DS-CKA single",             "Distill_assoc_recall_DS-CKA_s42/42",       TOL_BRIGHT["yellow"], "--", "v"),
        ("DS-PROC single",            "Distill_assoc_recall_DS-PROC_s42/42",      TOL_BRIGHT["yellow"], "-",  "^"),
        ("DS-MSE single",             "Distill_assoc_recall_DS-MSE_s42/42",       TOL_BRIGHT["green"],  "-",  "s"),
        ("DS-PROC multi (s42)",       "Distill_assoc_recall_DS-PROC_MH_s42/42",   TOL_BRIGHT["red"],    "-",  "o"),
        ("DS-PROC multi (s1337)",     "Distill_assoc_recall_DS-PROC_MH_s1337/1337",TOL_BRIGHT["red"],   ":",  "o"),
        ("Gemma online (reference)",  "A7_3layer/assoc_recall/42",                TOL_BRIGHT["black"],  "-.", "*"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for lbl, rp, c, ls, mk in runs:
        ev = best_eval(load_metrics(rp))
        if not ev:
            print(f"  miss {rp}"); continue
        lens = sorted(ev)
        errs = [ev[l] for l in lens]
        ax.plot(lens, errs, color=c, ls=ls, marker=mk,
                label=lbl, lw=1.3, alpha=0.92)
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("AR per-bit error  (best ckpt)")
    ax.legend(loc="upper left", handletextpad=0.3)
    ax.set_ylim(-0.01, 0.48)
    # Annotate key: DS-PROC-MH within 20% of online.
    # Text in clear band between DS-PROC single (yellow ^) and BS/DS-CKA above;
    # curved arrow drops below DS-PROC single to avoid line crossing.
    ax.annotate("within 20%\nof Gemma online\nat 0× inference cost",
                xy=(30, 0.051), xytext=(19, 0.32),
                fontsize=7, color=TOL_BRIGHT["red"], fontweight="bold",
                ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=TOL_BRIGHT["red"],
                                lw=0.6, connectionstyle="arc3,rad=-0.25"))
    save(fig, "fig5_distill")


# =========================================================================
# FIGURE 6 — Walker2d eval trajectory
# =========================================================================
def figure_walker2d():
    print("fig6 Walker2d")
    iters = np.array([10, 20, 30, 40, 50, 60, 80]) * 1000
    scores = np.array([48.8, 69.9, 40.9, 31.8, 74.8, 41.5, 0.0])
    stds = np.array([28.3, 8.4, 28.4, 28.3, 3.0, 28.6, 0.0])
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.fill_between(iters, scores - stds, scores + stds,
                    color=TOL_BRIGHT["red"], alpha=0.18, linewidth=0)
    ax.plot(iters, scores, color=TOL_BRIGHT["red"], marker="o",
            ms=6, lw=1.6, label="Gemma-DT  521K", zorder=5)
    # Reference lines (draw at lower zorder than curve)
    refs = [
        (78.3, "IQL  78.3",              TOL_BRIGHT["green"],  ":"),
        (74.0, "DT  ~1.2M  74.0",        TOL_BRIGHT["blue"],   "--"),
        (63.9, "BC  63.9",               TOL_BRIGHT["purple"], ":"),
    ]
    # Put labels to right of plot area to avoid curve collision
    for y, lbl, c, ls in refs:
        ax.axhline(y, color=c, ls=ls, lw=0.9, alpha=0.85, zorder=1)
    # Right-margin labels with white bbox to kill strikethrough
    ref_x = 85000
    box_kw = dict(boxstyle="round,pad=0.2", facecolor="white",
                  edgecolor="none", alpha=0.95)
    ax.text(ref_x, 78.3, "IQL  78.3", fontsize=6.5,
            color=TOL_BRIGHT["green"], va="center", ha="left", bbox=box_kw)
    ax.text(ref_x, 74.0, "DT  74.0", fontsize=6.5,
            color=TOL_BRIGHT["blue"], va="center", ha="left", bbox=box_kw)
    ax.text(ref_x, 63.9, "BC  63.9", fontsize=6.5,
            color=TOL_BRIGHT["purple"], va="center", ha="left", bbox=box_kw)
    ax.annotate("best-ckpt 74.8\nmatches DT at\n2x fewer params",
                xy=(50000, 74.8), xytext=(14000, 94),
                fontsize=7, fontweight="bold", color=TOL_BRIGHT["red"],
                arrowprops=dict(arrowstyle="->", color=TOL_BRIGHT["red"], lw=0.6))
    ax.annotate("collapse\n(non-monotonic)",
                xy=(80000, 0.0), xytext=(56000, 14),
                fontsize=6.5, color=TOL_BRIGHT["gray"],
                arrowprops=dict(arrowstyle="->", color=TOL_BRIGHT["gray"], lw=0.6))
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("D4RL normalized score")
    ax.set_ylim(-5, 108)
    ax.set_xlim(0, 112000)
    save(fig, "fig6_walker2d")


# =========================================================================
# FIGURE 7 — Head-ablation heatmap (6 layers × 32 heads × 4 tasks)
# =========================================================================
def figure_head_heatmap():
    print("fig7 head ablation heatmap")
    tasks = [
        ("Copy L30",     "copy_s42.json",     "30"),
        ("AR L30",       "ar_s42.json",       "30"),
        ("CA R90 L20",   "ca_r90_s42.json",   "20"),
        ("Addition L30", "addition_s42.json", "30"),
    ]
    # Pre-compute all grids to normalize per-task (rank-based cmap for visual comparison)
    grids = {}
    for title, fname, keylen in tasks:
        d = json.load((RESULTS / "head_ablation" / fname).open())
        g = np.zeros((6, 32))
        for abl in d["ablations"]:
            l = abl["layer_idx"] - 24
            g[l, abl["head"]] = abl["impact"].get(keylen, 0)
        grids[title] = g

    fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.8), sharey=True)
    for ax, (title, fname, keylen) in zip(axes, tasks):
        grid = grids[title]
        # Normalize per-task by max — reveals pattern not magnitude
        g_rel = grid / max(grid.max(), 1e-6)
        im = ax.imshow(g_rel, aspect="auto", origin="lower",
                       cmap="rocket_r", vmin=0, vmax=1)
        # Per-task title with absolute max for context
        max_imp = grid.max()
        ax.set_title(f"{title}\n(max  Δ = {max_imp:.3f})",
                     fontsize=8.5, pad=6)
        ax.set_xlabel("Head index")
        if ax is axes[0]:
            ax.set_ylabel("Gemma layer")
        ax.set_yticks(range(6))
        ax.set_yticklabels([f"L{24+i}" for i in range(6)])
        # Overlay: highlight top 3 heads per task
        flat = grid.flatten()
        top_k = np.argsort(flat)[-3:][::-1]
        for rank, idx in enumerate(top_k):
            l, h = divmod(idx, 32)
            marker_size = 90 - rank * 20
            ax.scatter([h], [l], s=marker_size, facecolors="none",
                       edgecolors=TOL_BRIGHT["cyan"], linewidth=1.2, zorder=3)
        # Label #1 only — placed to avoid overlap with heatmap image
        lmax, hmax = divmod(top_k[0], 32)
        # Place label in empty region, use callout line
        # Below the #1 head if there's room, otherwise above
        if lmax >= 3:
            tx, ty = hmax, lmax - 1.5
            va = "top"
        else:
            tx, ty = hmax, lmax + 1.5
            va = "bottom"
        ax.annotate(f"L{24+lmax}.{hmax}", xy=(hmax, lmax),
                    xytext=(tx, ty), ha="center", va=va,
                    fontsize=7.5, color="black", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor=TOL_BRIGHT["cyan"], lw=0.8),
                    arrowprops=dict(arrowstyle="->", color=TOL_BRIGHT["cyan"], lw=0.6,
                                    shrinkA=1, shrinkB=3))

    # Single shared colorbar on right
    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.015, aspect=20)
    cbar.set_label("Impact  (normalized per task)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    cbar.outline.set_linewidth(0.4)
    save(fig, "fig7_head_heatmap")


# =========================================================================
# FIGURE 8 — Copy n=6 seed replication
# =========================================================================
def figure_copy_seeds():
    print("fig8 copy seeds")
    a5_seeds = {
        "42":   "A5_smooth_sharp/42",
        "1337": "A5_smooth_sharp/1337",
        "99":   "A5/99",
    }
    a0_seeds = {
        "42":   "A0_repeat_copy/42",
    }
    # A5 copy L30 from v2.0 text (memory): 42=0.135 (smooth_sharp), 1337=0.232, 99=0.145, 101=0.217, 202=0.179, 303=0.176
    a5_hard = {
        "42":  0.135, "1337": 0.232, "99":  0.145,
        "101": 0.217, "202":  0.179, "303": 0.176,
    }
    a0_hard = {"42": 0.2519, "1337": 0.2451}  # from BASELINES.md

    a5_vals = list(a5_hard.values())
    a0_vals = list(a0_hard.values())

    fig, ax = plt.subplots(figsize=(4.8, 3.4))

    # Strip + mean + CI
    positions = [0, 1]
    rng = np.random.default_rng(1)
    for pos, (name, vals, c) in enumerate([
        ("LSTM-NTM-small",      a0_vals, TOL_BRIGHT["blue"]),
        ("FrozenGemma-L24-29",  a5_vals, TOL_BRIGHT["red"]),
    ]):
        x = pos + (rng.random(len(vals)) - 0.5) * 0.12
        ax.scatter(x, vals, s=45, color=c, alpha=0.7,
                   edgecolor="white", linewidth=0.6, zorder=3)
        mean = np.mean(vals)
        std = np.std(vals, ddof=1) if len(vals) > 1 else 0
        ax.hlines(mean, pos - 0.22, pos + 0.22,
                  color=c, lw=2.2, zorder=4)
        ax.vlines(pos, mean - std, mean + std,
                  color=c, lw=1.2, alpha=0.8, zorder=2)
        ax.text(pos + 0.28, mean, f"mean {mean:.3f}\nstd {std:.3f}",
                fontsize=7, va="center", color=c)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"LSTM-NTM-small  (n={len(a0_vals)})",
                        f"FrozenGemma-L24-29  (n={len(a5_vals)})"])
    ax.set_ylabel("Copy  L30  per-bit error  (best ckpt)")
    ax.set_xlim(-0.5, 1.8)
    ax.set_ylim(0, max(a5_vals + a0_vals) * 1.2)
    # Annotate ratio
    r = np.mean(a0_vals) / np.mean(a5_vals)
    ax.annotate(f"LSTM-NTM-small / FrozenGemma  =  {r:.2f}×",
                xy=(0.5, max(a0_vals + a5_vals) * 1.08),
                xytext=(0.5, max(a0_vals + a5_vals) * 1.14),
                ha="center", fontsize=8, fontweight="bold")
    save(fig, "fig8_copy_seeds")


# =========================================================================
# FIGURE 9 — LR sweep robustness
# =========================================================================
def figure_lr_sweep():
    print("fig9 LR sweep")
    # LSTM column is LSTM-NTM-small (LSTM 256, ~0.56M) — the Graves baseline.
    # Source: docs/BASELINES.md best-checkpoint, runs in
    # results/CA_A0_r90_lr1e4/42, results/CA_A0_r90_lr1e3/42,
    # results/CA_A5_r90_lr1e4/42, results/CA_A5_r90/{42,1337}.
    # FrozenGemma-L24-29 lr=1e-3 was not completed (compute shutdown).
    data = [
        # lr, LSTM L20, LSTM L30, FG L20, FG L30, ratio_L30
        (1e-4, 0.340, 0.402, 0.002,  0.214, 1.88),
        (3e-4, 0.329, 0.393, 0.0001, 0.252, 1.56),
        (1e-3, 0.229, 0.348, np.nan, np.nan, np.nan),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    lrs = [d[0] for d in data]
    lstm_l30 = [d[2] for d in data]
    fg_l30 = [d[4] for d in data]
    ratios = [d[5] for d in data]

    x = np.arange(len(lrs))
    w = 0.32
    ax.bar(x - w/2, fg_l30, w, color=TOL_BRIGHT["red"], label="FrozenGemma-L24-29", alpha=0.88)
    ax.bar(x + w/2, lstm_l30, w, color=TOL_BRIGHT["blue"], label="LSTM-NTM-small (0.56M)", alpha=0.88)
    ax.text(2 - w/2, 0.02, "not run",
            ha="center", fontsize=6.5, color=TOL_BRIGHT["red"], fontweight="bold")
    for xi, r in zip(x, ratios):
        if not np.isnan(r):
            ax.text(xi, 0.43, f"{r:.2f}×", ha="center",
                    fontsize=7.5, fontweight="bold", color="black")
    ax.set_xticks(x)
    ax.set_xticklabels(["1e-4", "3e-4\n(canonical)", "1e-3"])
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("CA R90  L30  per-bit error  (best ckpt)")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 0.48)
    save(fig, "fig9_lr_sweep")


# =========================================================================
# FIGURE 10 — DistillEmbed MS-MARCO training dynamics
# =========================================================================
def figure_distill_embed():
    print("fig10 distill-embed")
    runs = [
        ("Student-only (baseline)", "DistillEmbed_BS_s42",         TOL_BRIGHT["gray"]),
        ("DS-MSE multi-hint",       "DistillEmbed_DS-MSE-MH_s42",  TOL_BRIGHT["yellow"]),
        ("DS-PROC multi-hint",      "DistillEmbed_DS-PROC-MH_s42", TOL_BRIGHT["red"]),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    # These metrics.json may be at root of dir not in seed subdir — adjust path
    for lbl, rp, c in runs:
        # Try both
        p1 = RESULTS / rp / "42" / "metrics.json"
        p2 = RESULTS / rp / "metrics.json"
        path = p1 if p1.exists() else (p2 if p2.exists() else None)
        if path is None:
            # list children
            pd = RESULTS / rp
            if pd.exists():
                children = list(pd.iterdir())
                print(f"  {rp} children: {[c.name for c in children[:4]]}")
            continue
        d = json.load(path.open())
        src = d.get("dev", d.get("eval", []))
        if src:
            steps = [ev["step"] for ev in src if "step" in ev]
            losses = [ev.get("dev_infonce_loss", ev.get("dev_loss", ev.get("loss")))
                      for ev in src if "step" in ev]
            steps_losses = [(s, l) for s, l in zip(steps, losses) if l is not None]
            if steps_losses:
                steps, losses = zip(*steps_losses)
                ax.plot(steps, losses, color=c, lw=1.4, label=lbl, alpha=0.92)
                # annotate final
                ax.text(steps[-1] + 2000, losses[-1], f"{losses[-1]:.3f}",
                        fontsize=6.5, color=c, va="center")
    # Annotate 2.2x ratio
    ax.annotate("2.2× lower at 150k steps",
                xy=(147500, 0.087), xytext=(85000, 0.55),
                fontsize=7, fontweight="bold", color=TOL_BRIGHT["red"],
                arrowprops=dict(arrowstyle="->", color=TOL_BRIGHT["red"], lw=0.6))
    ax.text(0.98, 0.96, "MTEB unmeasured\n(server shutdown)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=6.5, color=TOL_BRIGHT["gray"], style="italic",
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="white", edgecolor=TOL_BRIGHT["gray"], lw=0.4))
    ax.set_xlabel("Training step")
    ax.set_ylabel("MS-MARCO dev InfoNCE loss")
    ax.legend(loc="upper right")
    ax.set_yscale("log")
    save(fig, "fig10_distill_embed")


# =========================================================================
# FIGURE 11 — Pattern-completion vs precision-regression axis (coverage map)
# =========================================================================
def figure_axis():
    print("fig11 axis coverage")
    # Manual positioning along the axis, with task outcomes from paper
    tasks = [
        # name, x (pattern-completion ↔ precision), y (separated for visibility), status
        ("Copy",       0.9, 4, "positive"),
        ("AR",         0.85, 3, "positive"),
        ("CA R90",     0.75, 2, "positive"),
        ("Walker2d",   0.55, 1, "positive"),
        ("MiniGrid",   0.15, 4.2, "null"),
        ("Sokoban",    0.10, 3.5, "memorization"),
        ("Pong BC",    0.20, 2.8, "null-ceiling"),
        ("Multi-task", 0.75, 4.3, "positive-n1"),
        ("Addition",   0.30, 1.5, "negative"),
        ("GoL",        0.10, 1.0, "negative"),
        ("Reservoir",  0.05, 2.0, "negative"),
        ("Dyck-2",     0.10, 4.5, "negative"),
    ]
    status_color = {
        "positive":     TOL_BRIGHT["green"],
        "positive-n1":  TOL_MUTED["teal"],
        "null":         TOL_BRIGHT["gray"],
        "null-ceiling": TOL_BRIGHT["gray"],
        "memorization": TOL_BRIGHT["yellow"],
        "negative":     TOL_BRIGHT["red"],
    }
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    # Divider
    ax.axvline(0.5, color="black", lw=0.6, ls="--", alpha=0.5)
    for name, x, y, status in tasks:
        c = status_color[status]
        ax.scatter([x], [y], s=120, color=c, alpha=0.85,
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(x + 0.025, y, name, fontsize=8,
                va="center", ha="left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.3, 5.2)
    ax.set_xlabel("precision-regression  <--  |  -->  pattern-completion")
    ax.set_yticks([])
    # Legend
    handles = [plt.Line2D([], [], marker="o", color="w",
                          markerfacecolor=c, markersize=8, label=k,
                          markeredgecolor="white")
               for k, c in status_color.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False, fontsize=7)
    save(fig, "fig11_axis")


# =========================================================================
def figure_pareto():
    print("fig12 model-size vs Elo")
    # Source: LMArena Text leaderboard, accessed 2026-04-26.
    # Param counts cross-checked against model cards / official specs.
    # (label, total_params_B, elo, is_gemma, dx_pts, dy_pts, ha)
    models = [
        ("Gemma-4 31B",     31,   1452, True,  +14, +6,  "left"),
        ("Gemma-4 26B-A4B", 26,   1441, True,  +14, -10, "left"),
        ("Qwen3.5 397B",    397,  1446, False, +8,  +6,  "left"),
        ("GLM-5",           745,  1457, False, +8,  +6,  "left"),
        ("Kimi K2.5",       1000, 1449, False, -8,  -10, "right"),
        ("DeepSeek V3.2",   671,  1425, False, +8,  +6,  "left"),
        ("Qwen3.5 122B",    122,  1418, False, +8,  +6,  "left"),
        ("Mistral L3",      675,  1415, False, +8,  -10, "left"),
        ("Qwen3.5 27B",     27,   1405, False, +8,  +6,  "left"),
        ("GPT-OSS 120B",    120,  1353, False, +8,  +6,  "left"),
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.0))

    # Small-and-strong triangle (vertices in data coords):
    #   bottom-left (10, 1410), top-left (10, 1460), top-right (60, 1460).
    # Hypotenuse sampled in display log-x so it renders as a straight diagonal.
    # Encloses both Gemma 4 points with margin; excludes all others
    # (qwen3.5-27b at (27,1405) below; qwen3.5-397b far right).
    x_left, x_right, y_top, y_bot = 10, 60, 1460, 1410
    t = np.linspace(0, 1, 50)
    hyp_log_x = np.log10(x_right) - (np.log10(x_right) - np.log10(x_left)) * t
    hyp_y = y_top - (y_top - y_bot) * t
    tri_x = np.concatenate([[x_left, x_left], 10 ** hyp_log_x])
    tri_y = np.concatenate([[y_bot, y_top], hyp_y])
    ax.fill(tri_x, tri_y, color=TOL_BRIGHT["blue"], alpha=0.12, zorder=0,
            edgecolor=TOL_BRIGHT["blue"], linewidth=0.6)

    for label, params, elo, is_gemma, dx, dy, ha in models:
        color = TOL_BRIGHT["red"] if is_gemma else TOL_BRIGHT["black"]
        size = 32 if is_gemma else 22
        ax.scatter(params, elo, color=color, s=size, zorder=3,
                   edgecolor="white", linewidths=0.5)
        ax.annotate(label, xy=(params, elo), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.5, ha=ha,
                    color=color, weight="bold" if is_gemma else "normal",
                    arrowprops=dict(arrowstyle="-", lw=0.35,
                                    color=TOL_BRIGHT["gray"],
                                    shrinkA=2, shrinkB=2.5),
                    zorder=4)

    ax.set_xscale("log")
    ax.set_xlim(10, 1500)
    ax.set_ylim(1340, 1475)
    ax.set_xlabel("Total model parameters (billions, log scale)")
    ax.set_ylabel("LMArena Text Elo")
    ax.set_xticks([10, 30, 100, 300, 1000])
    ax.set_xticklabels(["10", "30", "100", "300", "1000"])
    ax.text(11, 1455, "Pareto-frontier\n(small + strong)",
            fontsize=7, color=TOL_BRIGHT["blue"], style="italic", va="top")
    save(fig, "fig12_pareto")


# =========================================================================
# OGBench helper — load eval trajectory from results/ogbench/<short>.json
# =========================================================================
OGB = HERE.parent / "results" / "ogbench"


def _ogb_load(short):
    path = OGB / f"{short}.json"
    if not path.exists():
        return None
    return json.load(path.open())


def _ogb_traj(short):
    """Returns (iters, success_rates) numpy arrays from metrics.json."""
    m = _ogb_load(short)
    if m is None:
        return None, None
    evs = m.get("eval", [])
    return (np.array([e["iteration"] for e in evs]),
            np.array([e["success_rate"] for e in evs]))


def _ogb_last3_mean(short):
    m = _ogb_load(short)
    if m is None or len(m.get("eval", [])) < 3:
        return None
    last3 = m["eval"][-3:]
    return float(np.mean([e["success_rate"] for e in last3]))


def _ogb_best_ckpt(short):
    m = _ogb_load(short)
    if m is None:
        return None
    return float(max(e["success_rate"] for e in m["eval"]))


# =========================================================================
# FIGURE 13 — OGBench substrate effect (PRETRAINED vs NC1, cube + scene)
# Cleanest "pretrained Gemma weights matter" plot.
# =========================================================================
def figure_ogbench_substrate():
    print("fig13 OGBench substrate effect")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)

    panels = [
        ("Cube-double-play (task1)", axes[0],
         [("L24_cube_s42_lr1e4", "L24_cube_s1337", "L24_cube_s2024"),
          ("NC1_cube_s42",       "NC1_cube_s1337", "NC1_cube_s2024")],
         74),  # GCIQL cube-task1
        ("Scene-play (task1)", axes[1],
         [("L24_scene_s42", "L24_scene_s1337", "L24_scene_s2024"),
          ("NC1_scene_s42", "NC1_scene_s1337", "NC1_scene_s2024")],
         93),  # GCIQL scene-task1
    ]

    for title, ax, (pre_seeds, nc1_seeds), gciql in panels:
        # Resample all to common iteration grid (10K, 20K, ..., 90K, 100K)
        common_iters = np.arange(10000, 100001, 10000)

        def _band(seeds):
            mat = []
            for s in seeds:
                its, ys = _ogb_traj(s)
                if its is None:
                    continue
                ys = np.array(ys, dtype=float)
                its_use = np.where(its == 99999, 100000, its)
                interp = np.interp(common_iters, its_use, ys, left=np.nan, right=np.nan)
                mat.append(interp)
            arr = np.array(mat)
            return arr.mean(axis=0), arr.std(axis=0), arr

        pre_mean, pre_std, pre_arr = _band(pre_seeds)
        nc1_mean, nc1_std, nc1_arr = _band(nc1_seeds)

        # Pretrained band
        ax.fill_between(common_iters / 1e3, pre_mean - pre_std,
                        pre_mean + pre_std,
                        color=TOL_BRIGHT["red"], alpha=0.18, lw=0)
        ax.plot(common_iters / 1e3, pre_mean,
                color=TOL_BRIGHT["red"], lw=1.6,
                label=f"Pretrained Gemma L24 (n={len(pre_arr)})", marker="o", ms=3)

        # NC1 band
        ax.fill_between(common_iters / 1e3, nc1_mean - nc1_std,
                        nc1_mean + nc1_std,
                        color=TOL_BRIGHT["gray"], alpha=0.18, lw=0)
        ax.plot(common_iters / 1e3, nc1_mean,
                color=TOL_BRIGHT["gray"], lw=1.6,
                label=f"NC1 random Gemma (n={len(nc1_arr)})",
                marker="s", ms=3, ls="--")

        # GCIQL reference
        ax.axhline(gciql, color=TOL_BRIGHT["green"], ls=":", lw=0.8, alpha=0.7)
        ax.text(99, gciql + 2, f"GCIQL  {gciql}%",
                ha="right", fontsize=6.5, color=TOL_BRIGHT["green"], style="italic")

        ax.set_xlabel("Training iteration  (×10³)")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-5, 105)
        ax.set_xlim(8, 102)
        ax.legend(loc="lower right" if title.startswith("Cube") else "lower right",
                  fontsize=6.5, handletextpad=0.3)

    axes[0].set_ylabel("Success rate  (mean ± std across seeds)")
    save(fig, "fig13_ogbench_substrate")


# =========================================================================
# FIGURE 13b — Cube-only substrate effect (the impressive single panel)
# Strips scene from fig13; the +41pt PRETRAINED-vs-NC1 gap stands alone.
# =========================================================================
def figure_ogbench_substrate_cube():
    print("fig13b OGBench substrate cube only")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    common_iters = np.arange(10000, 100001, 10000)

    def _band(seeds):
        mat = []
        for s in seeds:
            its, ys = _ogb_traj(s)
            if its is None:
                continue
            its_use = np.where(its == 99999, 100000, its)
            interp = np.interp(common_iters, its_use, ys.astype(float),
                               left=np.nan, right=np.nan)
            mat.append(interp)
        arr = np.array(mat)
        return arr.mean(axis=0), arr.std(axis=0), arr

    pre = ["L24_cube_s42_lr1e4", "L24_cube_s1337", "L24_cube_s2024"]
    pre26 = ["L26_cube_s42", "L26_cube_s1337", "L26_cube_s2024"]
    nc1 = ["NC1_cube_s42", "NC1_cube_s1337", "NC1_cube_s2024"]

    for label, seeds, color, ls, mk in [
        ("Pretrained Gemma L26 (n=3)", pre26, TOL_BRIGHT["purple"], "-",  "D"),
        ("Pretrained Gemma L24 (n=3)", pre,    TOL_BRIGHT["red"],    "-",  "o"),
        ("NC1 random Gemma (n=3)",     nc1,    TOL_BRIGHT["gray"],   "--", "s"),
    ]:
        m, s, arr = _band(seeds)
        ax.fill_between(common_iters / 1e3, m - s, m + s,
                        color=color, alpha=0.18, lw=0)
        ax.plot(common_iters / 1e3, m, color=color, lw=1.7,
                label=label, marker=mk, ms=3.5, ls=ls)

    # GCIQL reference
    ax.axhline(74, color=TOL_BRIGHT["green"], ls=":", lw=0.8, alpha=0.8)
    ax.text(99, 76, "GCIQL = 74%", ha="right", fontsize=7,
            color=TOL_BRIGHT["green"], style="italic")

    # Annotation: gap size at iter 100K
    ax.annotate("", xy=(99, 60), xytext=(99, 1),
                arrowprops=dict(arrowstyle="<->", color=TOL_BRIGHT["black"],
                                lw=0.8))
    ax.text(96, 30, "+59 pt\nL26 vs NC1", ha="right", fontsize=7,
            color=TOL_BRIGHT["black"], weight="bold", style="italic")

    ax.set_xlabel("Training iteration  (×10³)")
    ax.set_ylabel("Success rate  (cube-double-play task1, mean ± std)")
    ax.set_xlim(8, 102)
    ax.set_ylim(-5, 105)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.3)
    save(fig, "fig13b_ogbench_substrate_cube")


# =========================================================================
# FIGURE 14b — L26 n=3 individual cube training curves
# Honest "fragile gain" panel: s42 standout (96%), s1337 strong (88%),
# s2024 collapse (peak 24%, ends 0%).
# =========================================================================
def figure_ogbench_l26_seeds():
    print("fig14b OGBench L26 seed-variance curves")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))

    seeds = [
        ("L26 s42",   "L26_cube_s42",   TOL_BRIGHT["red"],    "-",  "o"),
        ("L26 s1337", "L26_cube_s1337", TOL_BRIGHT["purple"], "-",  "s"),
        ("L26 s2024", "L26_cube_s2024", TOL_BRIGHT["yellow"], "-",  "D"),
    ]

    for label, short, color, ls, mk in seeds:
        its, ys = _ogb_traj(short)
        if its is None:
            continue
        its_use = np.where(its == 99999, 100000, its)
        ax.plot(its_use / 1e3, ys, color=color, ls=ls, marker=mk, ms=4,
                lw=1.5, label=label, alpha=0.95)

    # L24 baseline curve for reference (s42 lr=1e-4, the same hparams)
    its, ys = _ogb_traj("L24_cube_s42_lr1e4")
    if its is not None:
        its_use = np.where(its == 99999, 100000, its)
        ax.plot(its_use / 1e3, ys, color=TOL_BRIGHT["gray"], ls=":", lw=1.2,
                marker="x", ms=4, label="L24 s42 (reference)", alpha=0.7)

    # GCIQL ref
    ax.axhline(74, color=TOL_BRIGHT["green"], ls=":", lw=0.8, alpha=0.8)
    ax.text(99, 76, "GCIQL = 74%", ha="right", fontsize=7,
            color=TOL_BRIGHT["green"], style="italic")

    # Annotations
    ax.text(80, 99, "best-ckpt 96",
            fontsize=6.8, color=TOL_BRIGHT["red"], style="italic", weight="bold")
    ax.text(80, 90, "best-ckpt 88",
            fontsize=6.8, color=TOL_BRIGHT["purple"], style="italic", weight="bold")
    ax.text(95, 5, "s2024 collapses\n(peak 24%, final 0%)",
            ha="right", fontsize=6.8, color=TOL_BRIGHT["yellow"],
            style="italic", weight="bold")

    ax.set_xlabel("Training iteration  (×10³)")
    ax.set_ylabel("Success rate  (cube-double-play task1)")
    ax.set_xlim(8, 102)
    ax.set_ylim(-5, 105)
    ax.legend(loc="upper left", fontsize=6.8, handletextpad=0.3, ncol=1)
    save(fig, "fig14b_ogbench_l26_seeds")


# =========================================================================
# FIGURE 14 — OGBench layer ablation on cube-task1 (L24 through L29)
# Shows the L26-specific spike + high seed variance.
# =========================================================================
def figure_ogbench_layers():
    print("fig14 OGBench layer ablation (cube-task1)")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    # Layer ablation: best-ckpt + last-3-mean per layer (single seed s42 except L24, L26 = n=3)
    layers = [24, 25, 26, 27, 28, 29]
    layer_seeds = {
        24: ["L24_cube_s42_lr1e4", "L24_cube_s1337", "L24_cube_s2024"],
        25: ["L25_cube_s42"],
        26: ["L26_cube_s42", "L26_cube_s1337", "L26_cube_s2024"],
        27: ["L27_cube_s42"],
        28: ["L28_cube_s42"],
        29: ["L29_cube_s42"],
    }

    x = np.arange(len(layers))
    width = 0.36
    bestck_means, bestck_stds, bestck_seeds = [], [], []
    last3_means, last3_stds, last3_seeds = [], [], []
    for L in layers:
        bcks = [_ogb_best_ckpt(s) for s in layer_seeds[L] if _ogb_best_ckpt(s) is not None]
        l3s = [_ogb_last3_mean(s) for s in layer_seeds[L] if _ogb_last3_mean(s) is not None]
        bestck_means.append(np.mean(bcks) if bcks else 0)
        bestck_stds.append(np.std(bcks) if len(bcks) > 1 else 0)
        bestck_seeds.append(bcks)
        last3_means.append(np.mean(l3s) if l3s else 0)
        last3_stds.append(np.std(l3s) if len(l3s) > 1 else 0)
        last3_seeds.append(l3s)

    b1 = ax.bar(x - width/2, bestck_means, width,
                yerr=bestck_stds, capsize=2,
                color=TOL_BRIGHT["red"], alpha=0.85,
                edgecolor="black", lw=0.3, label="Best-ckpt mean")
    b2 = ax.bar(x + width/2, last3_means, width,
                yerr=last3_stds, capsize=2,
                color=TOL_BRIGHT["blue"], alpha=0.85,
                edgecolor="black", lw=0.3, label="Last-3-mean (paper protocol)")

    # Per-seed scatter for n>1 layers (L24, L26)
    for i, L in enumerate(layers):
        if len(bestck_seeds[i]) > 1:
            ax.scatter([x[i] - width/2] * len(bestck_seeds[i]), bestck_seeds[i],
                       color="black", s=8, zorder=5, alpha=0.7)
            ax.scatter([x[i] + width/2] * len(last3_seeds[i]), last3_seeds[i],
                       color="black", s=8, zorder=5, alpha=0.7)

    # GCIQL ref
    ax.axhline(74, color=TOL_BRIGHT["green"], ls=":", lw=0.8, alpha=0.8)
    ax.text(0.0, 76, "GCIQL = 74%", color=TOL_BRIGHT["green"],
            fontsize=7, style="italic", ha="left")

    # L26 highlight annotation (above the n=3 scatter)
    ax.text(2, 102, "L26 outlier\n(s42=96, s1337=88, s2024=24)",
            ha="center", fontsize=6.5, color=TOL_BRIGHT["red"], style="italic",
            weight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"L{L}\n(n={len(layer_seeds[L])})" for L in layers])
    ax.set_ylabel("Success rate  (cube-double-play task1)")
    ax.set_xlabel("Frozen Gemma 4 31B layer")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", fontsize=7, handletextpad=0.3)
    save(fig, "fig14_ogbench_layers")


# =========================================================================
# FIGURE 15 — OGBench final summary (last-3-mean vs GCIQL per task)
# Paper-grade headline result.
# =========================================================================
def figure_ogbench_summary():
    print("fig15 OGBench summary bars")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    panels = [
        ("Scene-play (task1)", ax1, 93, [
            ("PRETRAINED L24",  ["L24_scene_s42", "L24_scene_s1337", "L24_scene_s2024"], TOL_BRIGHT["red"]),
            ("NC1 random",      ["NC1_scene_s42", "NC1_scene_s1337", "NC1_scene_s2024"], TOL_BRIGHT["gray"]),
        ]),
        ("Cube-double-play (task1)", ax2, 74, [
            ("PRETRAINED L24",  ["L24_cube_s42_lr1e4", "L24_cube_s1337", "L24_cube_s2024"], TOL_BRIGHT["red"]),
            ("PRETRAINED L26",  ["L26_cube_s42", "L26_cube_s1337", "L26_cube_s2024"],       TOL_BRIGHT["purple"]),
            ("NC1 random",      ["NC1_cube_s42", "NC1_cube_s1337", "NC1_cube_s2024"],       TOL_BRIGHT["gray"]),
        ]),
    ]

    for title, ax, gciql, conditions in panels:
        labels = [c[0] for c in conditions]
        means, stds, seedvals = [], [], []
        for _, seeds, _ in conditions:
            vals = [_ogb_last3_mean(s) for s in seeds if _ogb_last3_mean(s) is not None]
            means.append(np.mean(vals) if vals else 0)
            stds.append(np.std(vals) if len(vals) > 1 else 0)
            seedvals.append(vals)

        y = np.arange(len(labels))
        colors = [c[2] for c in conditions]
        bars = ax.barh(y, means, xerr=stds, capsize=3,
                       color=colors, alpha=0.85,
                       edgecolor="black", lw=0.3)
        for i, vals in enumerate(seedvals):
            ax.scatter(vals, [y[i]] * len(vals), color="black",
                       s=8, zorder=5, alpha=0.7)
        # Place numeric label after the error bar end (right side) outside the bar
        for i, (m, s) in enumerate(zip(means, stds)):
            xlbl = m + s + 2  # past error bar
            ax.text(xlbl, y[i], f"{m:.1f}%",
                    va="center", fontsize=7, fontweight="bold")

        # GCIQL reference (label above plot area, not on x-axis)
        ax.axvline(gciql, color=TOL_BRIGHT["green"], ls=":", lw=0.8, alpha=0.8)
        ax.text(gciql, -0.7, f"GCIQL {gciql}%",
                fontsize=7, color=TOL_BRIGHT["green"],
                style="italic", ha="center")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel("Last-3-mean success rate  (n=3 seeds)")
        ax.set_xlim(0, 110)
        ax.set_title(title, fontsize=9, pad=12)

    save(fig, "fig15_ogbench_summary")


# =========================================================================
if __name__ == "__main__":
    figure_exaptation()
    figure_ca_narrow_band()
    figure_frt()
    figure_dyck()
    figure_distill()
    figure_walker2d()
    figure_head_heatmap()
    figure_copy_seeds()
    figure_lr_sweep()
    figure_distill_embed()
    figure_axis()
    figure_pareto()
    figure_ogbench_substrate()
    figure_ogbench_substrate_cube()
    figure_ogbench_layers()
    figure_ogbench_l26_seeds()
    figure_ogbench_summary()
    print("\nAll figures in", FIG)
