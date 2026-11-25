"""INSTRUMENTS E3 figure, panel c (studies/instruments/SPEC_instruments.md §16, fig_e3 panel c: the reader stage E3r), drawn from the verdict JSON only.
figures_e3.py draws panels a, b and d and is not edited.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e3r.py
        [--verdict studies/instruments/results/e3r/verdict_e3r.json] [--manifest studies/instruments/results/e3r/manifest.json]
        [--out studies/instruments/results/e3/figures]

Left: per layer band, the mean pole share of sets labelled coherent for driver sets (this batch) and clusterer sets (E0 and SPEC3 labels), on the
poles with sets of both kinds, with bootstrap intervals over poles; the paired difference printed between them. Right of it: the same_doc and mixed
controls (share labelled coherent, bootstrap over sets) with gate coh's lines (0.85 coherent; 0.15 coherent = 0.85 mixed). Right panel: R3's
difference (all poles, then per band) with its interval, the +-0.10 lines and 0. A verdict read from fabricated answers is stamped DRY RUN.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
INST = REPO / "studies/instruments"
INK, INK2, GRID, NULL = "#0b0b0b", "#52514e", "#d9d8d4", "#8a8984"
BLUE, AQUA = "#2a78d6", "#1baf7a"
BAND_NAME = {"low": "layers 1 to 3", "deep": "layers 4 to 31"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def bar(ax, x, y, ci, color, hatch=None):
    ax.bar(x, y, width=0.36, color=color, edgecolor="white", lw=2, hatch=hatch)
    if ci:
        ax.errorbar(x, y, yerr=[[y - ci[0]], [ci[1] - y]], color=INK, lw=1.3, capsize=4)
    ax.text(x, (ci[1] if ci else y) + 0.02, f"{y:.2f}", ha="center", va="bottom", color=INK, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(INST / "results/e3r/verdict_e3r.json"))
    ap.add_argument("--manifest", default=str(INST / "results/e3r/manifest.json"))
    ap.add_argument("--out", default=str(INST / "results/e3/figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V, M = json.loads(vp.read_text()), json.loads(pathlib.Path(a.manifest).read_text())
    dry = "dryrun-fabricated" in V["inputs"]["response_models"]
    g, R3, sh = V["gate_coh"], V["R3"], V["shares"]
    read = "value" in R3
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(vp)], capture_output=True, text=True, check=True).stdout.strip()

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [2.3, 1]})
    style(ax)
    style(bx)

    # ------------------------------------------------------------------ left: paired shares per band, then the controls
    ticks = []
    for i, b in enumerate(("low", "deep")):
        if read:
            rb = R3["by_band"][b]
            d, c = (rb["driver"]["share"], rb["driver"]["ci"]), (rb["clusterer"]["share"], rb["clusterer"]["ci"])
        else:
            d, c = (sh["driver_band"][b]["pole_mean_share"], None), (sh["clusterer_band"][b]["pole_mean_share"], None)
        bar(ax, i - 0.2, *d, BLUE)
        bar(ax, i + 0.2, *c, AQUA)
        ax.plot([i - 0.2, i + 0.2], [d[0], c[0]], color=INK2, lw=0.9, ls=":")
        if read:
            ax.text(i, 1.08, f"paired {rb['value']:+.3f}\n[{rb['lo']:+.3f}, {rb['hi']:+.3f}]", ha="center", fontsize=8.5, color=INK)
        ticks.append((i, f"{BAND_NAME[b]}\n{sh['driver_band'][b]['n_sets']} driver sets\n{sh['clusterer_band'][b]['n_sets']} clusterer sets\n"
                         f"{sh['driver_band'][b]['n_poles']} poles"))
    for j, (kind, name, gate) in enumerate((("same_doc", "same token,\nsame document (30)", 0.85), ("mixed", "mixed (30)", 0.15))):
        x = 2.2 + j * 0.7
        bar(ax, x, g[kind]["coherent_share"], g[kind]["coherent_ci"], NULL, hatch="//")
        ax.hlines(gate, x - 0.26, x + 0.26, color=INK, lw=1.2, ls=(0, (2, 1.5)), label="gate coh line" if j == 0 else None)
        ticks.append((x, f"control:\n{name}"))
    hs, ls = ax.get_legend_handles_labels()
    hs += [Patch(color=BLUE), Patch(color=AQUA)]
    ls += ["driver sets (V clusters, this batch)", "clusterer sets (C clusters, E0 and SPEC3 labels)"]
    ax.legend(hs, ls, loc="upper right", fontsize=8, frameon=False, labelcolor=INK2)
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8.5, color=INK)
    ax.set_ylim(0, 1.42)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(-0.6, 3.3)
    ax.set_ylabel("share of sets labelled coherent (mean over poles)", color=INK)
    ax.set_title("c. reader's coherent share, driver sets against clusterer sets, paired by pole", loc="left", fontsize=10, color=INK)

    # ------------------------------------------------------------------ right: R3
    bx.axhline(0, color=INK2, lw=0.8)
    for y in (0.10, -0.10):
        bx.axhline(y, color=INK, lw=1.1, ls="--")
    bx.text(2.45, 0.10, "+0.10", va="bottom", ha="right", fontsize=8, color=INK2)
    bx.text(2.45, -0.10, "-0.10", va="top", ha="right", fontsize=8, color=INK2)
    if read:
        rows = [("all poles", R3), ("layers 1-3", R3["by_band"]["low"]), ("layers 4-31", R3["by_band"]["deep"])]
        for i, (name, r) in enumerate(rows):
            bx.errorbar(i, r["value"], yerr=[[r["value"] - r["lo"]], [r["hi"] - r["value"]]], fmt="o", ms=8 if i == 0 else 6,
                        color=INK if i == 0 else INK2, capsize=5, lw=1.5)
            bx.text(i + 0.1, r["value"], f"{r['value']:+.3f}", va="center", fontsize=8.5, color=INK)
        top = max(0.3, max(r["hi"] for _, r in rows) + 0.08)
        bot = min(-0.3, min(r["lo"] for _, r in rows) - 0.08)
        bx.set_xticks(range(3), [n for n, _ in rows], color=INK, fontsize=8.5)
        bx.set_title(f"R3: {R3['reading']}\n(rule reads all poles; bands reported)", loc="left", fontsize=10, color=INK)
    else:
        bx.text(1, 0.15, "R3 cancelled:\ngate coh failed", ha="center", fontsize=10, color=INK)
        top, bot = 0.3, -0.3
        bx.set_xticks([])
        bx.set_title("R3", loc="left", fontsize=10, color=INK)
    bx.set_xlim(-0.5, 2.5)
    bx.set_ylim(bot, top)
    bx.set_ylabel("driver share - clusterer share (mean over poles)", color=INK)

    # ------------------------------------------------------------------ title, caption, footer
    if read:
        head = (f"Driver sets read coherent at {R3['driver']['share']:.2f}, clusterer sets at {R3['clusterer']['share']:.2f}: "
                f"R3 {R3['value']:+.3f} [{R3['lo']:+.3f}, {R3['hi']:+.3f}], {R3['reading']}")
    else:
        head = "Gate coh failed: the reader's labels are not used and R3 is cancelled"
    fig.suptitle(textwrap.fill(("DRY RUN, fabricated answers. " if dry else "") + head, 110), x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    idn = V["identity"]
    cap = (f"Items: {sh['driver_all']['n_sets']} driver sets (clusters of the masked driver partition V with at least 6 contexts, at most 12 passages "
           f"by rank) on {sh['driver_all']['n_poles']} poles of Olmo-3-1025-7B at T_15, against {sh['clusterer_all']['n_sets']} clusterer sets (C, sample 0, "
           f"labels from E0's and SPEC3 Stage 1's batches, not re-sent). Window {M['window']['before']} tokens before the marked token, "
           f"{M['window']['after']} after; reader {M['settings']['model']}, effort {M['settings']['effort']}; {V['inputs']['n_items']} requests, 30 "
           f"same-token-same-document and 30 mixed controls blind; {V['inputs']['n_declined']} declined (not coherent). Gate coh: same_doc "
           f"{g['same_doc']['labelled_as_constructed']}/30 coherent, mixed {g['mixed']['labelled_as_constructed']}/30 mixed -> "
           f"{'pass' if g['pass'] else 'FAIL'}. Identity: {idn['agree']} of {idn['n']} driver sets whose passages equal a clusterer set's got the bank's label.")
    foot = (f"verdict: {vp.relative_to(REPO) if vp.is_relative_to(REPO) else vp} (sha256 {hashlib.sha256(vp.read_bytes()).hexdigest()[:12]}); "
            f"commit {commit}{' (verdict not committed)' if dirty else ''}")
    fig.text(0.01, 0.125, textwrap.fill(cap, 190), fontsize=8, color=INK2, va="top")
    fig.text(0.01, 0.015, foot, fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.13, 1, 0.92))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e3_panel_c.{ext}", dpi=160 if ext == "png" else None)
    print("FIG_E3_PANEL_C", out / "fig_e3_panel_c.png", out / "fig_e3_panel_c.svg")


if __name__ == "__main__":
    main()
