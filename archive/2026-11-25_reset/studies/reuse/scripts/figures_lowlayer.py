"""SPEC12 LOWLAYER figure from verdict_lowlayer.json only. PNG and SVG.

    uv run --no-project --with matplotlib --with numpy python studies/reuse/scripts/figures_lowlayer.py \
        --verdict studies/reuse/results/lowlayer/verdict_lowlayer.json --out studies/reuse/results/lowlayer/figures

Left: the three readings on the new low-layer set against SPEC5's deeper cases (layers 4 to 31, separate documents, the same
instrument): E1 (the break within one step of the birth) with each set's within-set shuffled null's 95th percentile drawn, the
two-step gain into the birth over the case's gain elsewhere with the line 1, and the seed-free E2 difference with the line 0.
Middle: the aligned median J/O* of the new set around the birth. Right: the births of the new set against the third set's low-layer stratum.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID, LOW, DEEP, LINE = "#222222", "#666666", "#DDDDDD", "#0072B2", "#E69F00", "#B2182B"


def iv(d):
    return d["value"], d["lo"], d["hi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R, rep = V["rules"], V["reported"]; S5 = rep["deeper_SPEC5"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160, gridspec_kw=dict(width_ratios=[1.3, 1, 0.9]))
    ax = axes[0]
    panels = [("E1: break within\none step of the birth", iv(R["E1"]), iv(S5["E1"]), R["E1"]["null_p95"], S5["E1"]["null_p95"], None),
              ("gain into the birth\nover elsewhere", iv(R["gain"]), iv(S5["gain"]), None, None, 1.0),
              ("E2: J's contexts jump\ntogether minus mixed", iv(R["E2"]), iv(S5["E2"]), None, None, 0.0)]
    x = np.arange(3); w = 0.34
    for i, (name, low, deep, nl, nd, line) in enumerate(panels):
        for j, (val, col, lab) in enumerate(((low, LOW, "new low-layer set (84 cases, 41 neurons)"), (deep, DEEP, "SPEC5 deeper cases (240; E2 on 231; layers 4 to 31)"))):
            v, lo, hi = val; xx = x[i] + (j - 0.5) * w
            ax.bar(xx, v, w * 0.92, color=col, alpha=0.9, label=lab if i == 0 else None)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, lw=1)
            ax.text(xx, hi + 0.03, f"{v:.2f}", ha="center", fontsize=7, color=INK)
        if nl is not None:
            ax.hlines(nl, x[i] - w, x[i], colors=LINE, linestyles="--", lw=1); ax.hlines(nd, x[i], x[i] + w, colors=LINE, linestyles="--", lw=1)
            ax.text(x[i], 0.78, f"within-set null 95th pct\n{nl:.2f} / {nd:.2f}", ha="center", fontsize=6.5, color=LINE)
        if line is not None:
            ax.hlines(line, x[i] - w, x[i] + w, colors=LINE, linestyles="--", lw=1); ax.text(x[i] + w, line + 0.03, f"line {line:g}", fontsize=6.5, color=LINE, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in panels], fontsize=7.5); ax.set_ylim(-0.1, 2.3)
    ax.set_title(f"low-layer births: E1 {R['E1']['reading']}, the gain {R['gain']['reading']}, E2 above 0;\nH_token-event {V['readings']['H_token-event']}, H_context-event {V['readings']['H_context-event']}", color=INK, fontsize=8.5)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    ax = axes[1]
    al = rep["JO_aligned_to_tb"]; ks = sorted(al, key=lambda k: int(k)); xs = [int(k) for k in ks]; ys = [al[k]["median"] for k in ks]; ns = [al[k]["n"] for k in ks]
    ax.plot(xs, ys, "-o", color=LOW, ms=4, lw=1.5)
    for xv, yv, n in zip(xs, ys, ns):
        ax.text(xv, yv + 0.03, str(n), fontsize=6, color=MUTED, ha="center")
    ax.axvline(0, color=LINE, lw=1, ls="--"); ax.text(-0.15, 0.55, "UNITE's birth t_b", color=LINE, fontsize=7, transform=ax.get_xaxis_transform(), ha="right")
    ax.set_xlabel("grid steps from the birth", color=INK, fontsize=8); ax.set_ylabel("median J/O* over the live cases (n above each point)", color=INK, fontsize=8)
    ax.set_title("the new cluster over the older one, aligned to the birth\n(reported, no rule)", color=INK, fontsize=8.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    ax = axes[2]
    bn, bo = rep["births"]["new_live"], rep["births"]["third_set_layers_0_3"]
    ts = list(range(4, 14)); xn = [bn.get(f"T_{t}", 0) for t in ts]; xo = [bo.get(f"T_{t}", 0) for t in ts]
    tot_n, tot_o = sum(xn), sum(xo)
    ax.bar(np.array(ts) - 0.2, np.array(xn) / tot_n, 0.4, color=LOW, label=f"new set ({tot_n})"); ax.bar(np.array(ts) + 0.2, np.array(xo) / tot_o, 0.4, color=MUTED, label=f"third set, layers 0 to 3 ({tot_o})")
    ax.set_xticks(ts); ax.set_xticklabels([f"T{t}" for t in ts], fontsize=7); ax.set_ylabel("share of cases", color=INK, fontsize=8)
    ax.set_title(f"births: {rep['births']['share_T12_T13_new_live']:.2f} at T_12 or T_13\nagainst {rep['births']['share_T12_T13_third_layers_0_3']:.2f} in the old stratum", color=INK, fontsize=8.5)
    ax.legend(fontsize=7, frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, axis="y"); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, labelsize=8)
    fig.text(0.5, 0.005, f"SPEC12 (reuse-freeze-12a, 12b), 64 new low-layer neurons, the W4 clusterer, 16 loads; 95% bootstrap over neurons; source {pathlib.Path(a.verdict).as_posix()}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig1_lowlayer.{ext}")
    print("FIGURES_LOWLAYER_OK", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
