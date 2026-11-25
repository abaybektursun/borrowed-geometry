"""INSTRUMENTS E3 figure (studies/instruments/SPEC_instruments.md §16, fig_e3, panels a, b and d; panel c is the reader stage, drawn with R3).

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e3.py
        [--verdict studies/instruments/results/e3/verdict_e3.json] [--partitions studies/instruments/results/e3/partitions.json]
        [--out studies/instruments/results/e3/figures]

Panel a: per pole (dots, one per included pole) ARI(V, C) with V masked and unmasked, ARI(K, C) and the ceiling ARI(C sample 0, C sample 1); a black
bar at each median with its bootstrap interval; each pole's null 95th percentile summarized by the median over poles (grey dashed line) and 0 (grey
line). Title: R1's reading with D, its interval and its lines (amendment 23). Panel b: held-out accuracy per pole, driver, token, majority (masked
V), means with bootstrap intervals (R2 reads the mean, amendment 25); title: R2's reading. Panel d: the detector's flagged share (amendment 24: best
silhouette above its column-shuffle null's p95 and ARI(V, C) above its null's p95) by layer band, layers 1 to 3 (the low band, amendment 26) and 4 to
31, mean of flags with a bootstrap interval, beside amendment 18's predicted intervals (hatched) and the 0.05 share a null pole is flagged at most
(grey dashed). Footer: verdict path and commit. A verdict read from a fabricated bank (partitions inputs under a dryrun directory) is stamped DRY RUN
in the title.
"""
import argparse
import json
import pathlib
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
E3 = REPO / "studies/instruments/results/e3"
INK, INK2, GRID, NULL = "#0b0b0b", "#52514e", "#d9d8d4", "#8a8984"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PRED = {"layers 1-3": (0.10, 0.50), "layers 4-31": (0.35, 0.75)}


def strip(ax, x, ys, color, rng):
    ys = np.asarray(ys, np.float64)
    ax.scatter(x + rng.uniform(-0.18, 0.18, ys.size), ys, s=14, color=color, alpha=0.55, lw=0, zorder=2)


def median_bar(ax, x, iv):
    ax.plot([x - 0.28, x + 0.28], [iv["value"]] * 2, color=INK, lw=2, zorder=3)
    ax.plot([x, x], [iv["lo"], iv["hi"]], color=INK, lw=1.2, zorder=3)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(E3 / "verdict_e3.json"))
    ap.add_argument("--partitions", default=str(E3 / "partitions.json"))
    ap.add_argument("--out", default=str(E3 / "figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V, P = json.loads(vp.read_text()), json.loads(pathlib.Path(a.partitions).read_text())
    dry = "dryrun" in pathlib.Path(P["inputs"]["bank"]).parts
    inc = [r for r in P["poles"].values() if not r["excluded"]]
    rep, R1, R2, det = V["reported"], V["R1"], V["R2"], V["detector"]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    rng = np.random.default_rng(0)
    fig, (ax, bx, dx) = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw={"width_ratios": [1.6, 1.2, 1]})
    for x in (ax, bx, dx):
        style(x)

    # ------------------------------------------------------------------ panel a
    ceil = [r["ceiling"]["ari"] for r in P["poles"].values() if r["ceiling"] is not None]
    cols = [("ARI(V, C)\nV masked", [r["masked"]["ari_VC"] for r in inc], BLUE, rep["masked"]["ari_VC"]),
            ("ARI(V, C)\nV unmasked", [r["unmasked"]["ari_VC"] for r in inc], BLUE, rep["unmasked"]["ari_VC"]),
            ("ARI(K, C)\ntoken partition", [r["ari_KC"] for r in inc], ORANGE, rep["ari_KC"]),
            ("ceiling\nARI(C s0, C s1)", ceil, AQUA, rep["ceiling_all_poles"]["ari"])]
    for i, (lab, ys, col, iv) in enumerate(cols):
        strip(ax, i, ys, col, rng)
        median_bar(ax, i, iv)
        ax.text(i + 0.32, iv["value"], f"{iv['value']:.2f}", color=INK, va="center", fontsize=9)
    ax.axhline(rep["masked"]["null_ari_p95_median"], color=NULL, ls="--", lw=1.2)
    ax.text(len(cols) - 0.5, rep["masked"]["null_ari_p95_median"], " null 95th pct.\n (median over poles)", color=INK2, fontsize=8, va="bottom", ha="right")
    ax.axhline(0, color=NULL, lw=0.8)
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], color=INK)
    ax.set_ylabel("adjusted Rand index with the clusterer's partition C", color=INK)
    d = R1 if "lo" in R1 else rep["masked"]["D_ari"]
    ax.set_title(f"a  R1: D = ARI(V,C) - ARI(K,C) = {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (median)\n-> {R1['reading']}"
                 f"  (H_input above +0.05, H_token below -0.05)", loc="left", color=INK, fontsize=10)

    # ------------------------------------------------------------------ panel b
    ho = rep["masked"]["heldout_mean"]
    for i, (k, lab, col) in enumerate((("driver", "driver\n(nearest centroid)", BLUE), ("token", "token\n(same marked token)", ORANGE),
                                        ("majority", "majority\nbaseline", NULL))):
        strip(bx, i, [r["masked"]["heldout"][k] for r in inc], col, rng)
        median_bar(bx, i, ho[k])
        bx.text(i + 0.32, ho[k]["value"], f"{ho[k]['value']:.2f}", color=INK, va="center", fontsize=9)
    bx.set_xticks(range(3), ["driver\ncentroid", "token\nsame string", "majority\nbaseline"], color=INK)
    bx.set_ylim(-0.05, 1.05)
    bx.set_ylabel("held-out accuracy (10 contexts per pole)", color=INK)
    d2 = R2 if "lo" in R2 else rep["masked"]["R2_D_mean"]
    bx.set_title(f"b  R2: mean(driver - token) = {d2['value']:+.3f} [{d2['lo']:+.3f}, {d2['hi']:+.3f}]\n-> {R2['reading']}  (bars: means)", loc="left",
                 color=INK, fontsize=10)

    # ------------------------------------------------------------------ panel d
    bands = [b for b, iv in det["flag_by_band"].items() if iv]
    for i, b in enumerate(bands):
        iv = det["flag_by_band"][b]
        lo, hi = PRED[b]
        dx.bar(i - 0.2, hi - lo, bottom=lo, width=0.3, color="none", edgecolor=INK2, hatch="//", lw=0.8)
        dx.bar(i + 0.2, iv["value"], width=0.3, color=BLUE, edgecolor="white", lw=2)
        dx.plot([i + 0.2] * 2, [iv["lo"], iv["hi"]], color=INK, lw=1.2)
        dx.text(i + 0.2, iv["hi"] + 0.02, f"{iv['value']:.2f}\n(n {iv['n']})", ha="center", color=INK, fontsize=9)
    dx.axhline(0.05, color=NULL, ls="--", lw=1.2)
    dx.text((len(bands) - 1) / 2, 0.05, "null\n<= 0.05", color=INK2, fontsize=8, va="bottom", ha="center")
    dx.set_xticks(range(len(bands)), [{"layers 1-3": "layers 1-3\n(low band; layer 0\nhas no drivers)", "layers 4-31": "layers 4-31"}[b] for b in bands], color=INK)
    dx.set_ylim(0, 1.1)
    dx.set_ylabel("share of poles flagged multi-job", color=INK)
    dx.set_title("d  share flagged multi-job, by band\nflag: silhouette and ARI(V,C)\neach above its null's p95\nhatched: predicted (am. 18); blue: observed",
                 loc="left", color=INK, fontsize=10)

    stamp = "DRY RUN (fabricated bank) - " if dry else ""
    fig.suptitle(f"{stamp}E3: does the neuron's input split its top contexts the way the clusterer does? Olmo-3-7B at T_15", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.text(0.01, 0.01, f"{V['inputs']['n_included']} poles included of {V['inputs']['n_poles']} (excluded: C with one cluster); 50 top contexts per pole; "
                         f"A = direct attribution at the marked token, B_t columns removed for 'masked'.  Verdict: {vp}  commit {commit}",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e3.{ext}", dpi=150)
    print("FIG_E3", out / "fig_e3.png", out / "fig_e3.svg")


if __name__ == "__main__":
    main()
