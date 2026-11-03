"""SPEC6 GENERIC figure from the verdict JSONs only (the frozen run and the exploratory finite-only run). PNG and SVG.

    python3 studies/reuse/scripts/figures_generic.py --verdict studies/reuse/results/generic/verdict_generic.json \
        --finite studies/reuse/results/generic/exploratory_finite/verdict_generic.json --out studies/reuse/results/generic/figures

Panel 1: the two-neuron null at T_15 under each exclusion (none, global 1%, global 3%, per-layer 1%), free scale and held scale, with intervals and
the count of non-finite pairs under the held scale; SPEC4's excluded null as the reference line. Panel 2: the cases' median falls free and held
(own', cross', random') and the reuse ratio I' free and held on the finite cases. Panel 3: the weights-only overlap W1, the proxy and the shuffled
control against the two-neuron 95th percentile (0.06) and the same-cluster halves (0.38).
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
FREE, HELD, REAL = "#0072B2", "#E69F00", "#B2182B"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, axis="y")
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--finite", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--recount", required=True, help="recount_fable_generic.json: the free null on the same pairs as the finite held null (like for like)")
    a = ap.parse_args()
    V, F, R = json.load(open(a.verdict)), json.load(open(a.finite)), json.load(open(a.recount))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160, gridspec_kw={"width_ratios": [1.3, 1.0, 0.8]})
    ax = axes[0]
    ex = ["none", "g1", "g3", "pl1"]; labels = ["no exclusion", "global 1%", "global 3%", "per-layer 1%"]
    x = np.arange(len(ex))
    series = (("free, all 56 pairs", FREE, -0.27, lambda e: V["reported"]["nulls"][f"{e}_free"]),
              ("free, the pairs finite under held", "#7FB8DC", 0.0, lambda e: R[f"I_{e}_free_on_finite_held"]),
              ("held, the same pairs", HELD, 0.27, lambda e: V["reported"]["nulls"][f"{e}_held"]))
    for name, col, off, get in series:
        vals = [get(e) for e in ex]
        ax.bar(x + off, [v["value"] for v in vals], 0.25, color=col, alpha=0.9, label=name)
        ax.errorbar(x + off, [v["value"] for v in vals], yerr=[[v["value"] - v["lo"] for v in vals], [v["hi"] - v["value"] for v in vals]], fmt="none", ecolor=INK, lw=1)
        if name.startswith("held"):
            for xi, v in zip(x + off, vals):
                n_fin = 56 - int(v.get("n_nonfinite") or 0)
                ax.text(xi, min(v["hi"], 0.36) + 0.012, f"{n_fin} of 56\nfinite", ha="center", va="bottom", fontsize=6.5, color=REAL)
    ax.axhline(0.065, color=MUTED, lw=1, ls=":"); ax.text(1.45, 0.075, "SPEC4 null′ 0.065", fontsize=7, color=MUTED, ha="center")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("two-neuron null at T_15 (mean of the tercile medians)", color=INK, fontsize=8)
    ax.set_ylim(0, 0.46)
    ax.set_title("The free null falls with every cut; the held null, where finite, is higher\nthan the free null on the same pairs", color=INK, fontsize=8.5)
    ax.legend(fontsize=8, frameon=False); style(ax)
    ax = axes[1]
    keys = ["own__g1", "cross__g1", "random__g1"]; names = ["own′", "cross′", "random′"]
    cm = F["reported"]["cases_falls_medians"]; x = np.arange(len(keys))
    ax.bar(x - 0.18, [cm[f"{k}__free"] for k in keys], 0.34, color=FREE, alpha=0.85, label="free")
    ax.bar(x + 0.18, [cm[f"{k}__held"] for k in keys], 0.34, color=HELD, alpha=0.85, label="held")
    ip = F["reported"]["I_prime"]
    ax.text(0.02, 0.97, f"I′ free {ip['free']['value']:.3f} [{ip['free']['lo']:.3f}, {ip['free']['hi']:.3f}]\nI′ held {ip['held']['value']:.3f} [{ip['held']['lo']:.3f}, {ip['held']['hi']:.3f}]\n"
            f"on the {ip['held']['n_rows']} finite cases of 149 (36 non-finite under held)", transform=ax.transAxes, va="top", fontsize=7.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9); ax.set_ylabel("median job fall over the finite live cases", color=INK, fontsize=8)
    ax.set_title("Cases at T_15 (113 finite): the median of every arm is larger with the scale held", color=INK, fontsize=8.5); ax.legend(fontsize=8, frameon=False, loc="upper right"); style(ax)
    ax = axes[2]
    wb = V["reported"]["W1_beside"]; ks = ["w1", "proxy_J", "w1_shuffled"]; names = ["weights only (ω)", "proxy (ω · activity)", "shuffled ω"]
    vals = [wb[k] for k in ks]; x = np.arange(len(ks))
    ax.bar(x, [v["value"] for v in vals], 0.5, color=FREE, alpha=0.85)
    ax.errorbar(x, [v["value"] for v in vals], yerr=[[v["value"] - v["lo"] for v in vals], [v["hi"] - v["value"] for v in vals]], fmt="none", ecolor=INK, lw=1)
    ax.axhline(0.06, color=REAL, lw=1, ls="--"); ax.text(2.4, 0.07, "two unrelated neurons, 95th pct 0.06", fontsize=7, color=REAL, ha="right")
    ax.axhline(0.38, color=MUTED, lw=1, ls=":"); ax.text(2.4, 0.39, "one cluster split in two, 0.38", fontsize=7, color=MUTED, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(0, 0.8)
    ax.set_ylabel("overlap with the attribution-ranked drivers D′(J), share of 50", color=INK, fontsize=8)
    ax.set_title("Weights alone rank an eighth of the drivers (the frozen line);\nthe activity proxy's two thirds is largely built in", color=INK, fontsize=8.5); style(ax)
    fig.text(0.5, 0.005, f"SPEC6: frozen verdict instrument artifact (held-scale gates failed); every rule not read; values exploratory; sources {pathlib.Path(a.verdict).as_posix()}, {pathlib.Path(a.finite).as_posix()}, {pathlib.Path(a.recount).as_posix()}",
             ha="center", va="bottom", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_generic.{ext}")
    print("FIGURES_GENERIC_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
