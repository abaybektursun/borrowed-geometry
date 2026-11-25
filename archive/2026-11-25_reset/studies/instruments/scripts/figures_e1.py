"""INSTRUMENTS E1 figure (studies/instruments/SPEC_instruments.md §16, fig_e1 panels a to c; panel d is E1b's), drawn from the verdict JSON only.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e1.py
        [--verdict studies/instruments/results/e1/verdict_e1.json] [--out studies/instruments/results/e1/figures]

Panel a: the two-neuron null N(v, e) (SPEC4's construction, side J, 56 pairs) under the four written values, unexcluded and B_t-excluded, with
bootstrap intervals over pairs; the known numbers 0.163 and 0.065 marked on the mean. Panel b: G(v) = N(v, u) - N(v, e) per value, paired
intervals, R1's line 0.049 (half of the known G(mean) 0.098) and 0. Panel c: the first-order prediction against the measured fall (members-alone and
own arms, both sides, the four values pooled), the pooled least-squares line with its slope and r, and y = x (a fall carried entirely by the
first-order direct path). A verdict whose items are not the committed e1_items.json is stamped DRY RUN in the title.
"""
import argparse
import hashlib
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
E1 = REPO / "studies/instruments/results/e1"
ITEMS = REPO / "studies/instruments/inputs/e1_items.json"
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#d9d8d4", "#8a8984"
COLOR = {"u": "#2a78d6", "e": "#eb6834", "members": "#2a78d6", "own": "#eb6834"}
VALS = (("mean", "mean ā"), ("zero", "zero"), ("median", "median"), ("res_mean", "resample\n(4 draws)"))
KNOWN = {"u": 0.163, "e": 0.065}


def style(x):
    x.spines[["top", "right"]].set_visible(False)
    x.tick_params(colors=INK2, labelsize=9)
    x.yaxis.grid(True, color=GRID, lw=0.6)
    x.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(E1 / "verdict_e1.json"))
    ap.add_argument("--out", default=str(E1 / "figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V = json.loads(vp.read_text())
    dry = V["inputs"]["items_sha256"] != hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    A1, G, R, R4 = V["reported"]["A1"], V["reported"]["G"], V["rules"], V["reported"]["R4"]

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1.1, 1.3]})
    for x in (ax, bx, cx):
        style(x)

    # ------------------------------------------------------------------ panel a: the null under each value
    for i, (v, lab) in enumerate(VALS):
        for j, e in enumerate(("u", "e")):
            d = A1[f"{v}__{e}"]
            xpos = i + (j - 0.5) * 0.28
            ax.errorbar(xpos, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", ms=8, color=COLOR[e], ecolor=COLOR[e], elinewidth=2,
                        capsize=0, label=("unexcluded" if e == "u" else "1% excluded (B_t)") if i == 0 else None)
            ax.annotate(f"{d['value']:.3f}", (xpos, d["hi"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, color=INK2)
            if v == "mean":
                ax.plot([xpos - 0.11, xpos + 0.11], [KNOWN[e]] * 2, color=INK, lw=2)
    ax.annotate("known 0.163, 0.065 (SPEC4, SPEC6)", (0, KNOWN["u"]), textcoords="offset points", xytext=(28, 34), fontsize=8, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6})
    ax.set_xticks(range(len(VALS)), [lab for _, lab in VALS], color=INK)
    ax.set_ylabel("two-neuron null N: median cross / own fall (side J)", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("a. the null under each written value", loc="left", fontsize=10, color=INK)

    # ------------------------------------------------------------------ panel b: G(v) and R1's line
    for i, (v, lab) in enumerate(VALS):
        d = G[v]
        bx.errorbar(i, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", ms=8, color=INK if v == "mean" else COLOR["u"],
                    elinewidth=2, capsize=0)
        bx.annotate(f"{d['value']:.3f}", (i, d["hi"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8, color=INK2)
    bx.axhline(0.049, color=REF, lw=1.2, ls="--")
    bx.axhline(0.0, color=INK2, lw=0.8)
    bx.annotate("R1 line 0.049 (half of the known G(mean) 0.098)", (1.5, 0.049), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8,
                color=INK2)
    bx.set_xticks(range(len(VALS)), [lab for _, lab in VALS], color=INK)
    bx.set_ylabel("G(v) = N(v, unexcluded) - N(v, excluded)", color=INK, fontsize=9)
    r1 = R["R1"]
    bx.set_title(f"b. R1: D1 = G(mean) - G(resample) = {r1['value']:.3f} [{r1['lo']:.3f}, {r1['hi']:.3f}]", loc="left", fontsize=10, color=INK)

    # ------------------------------------------------------------------ panel c: first order
    pts = R4["points"]
    for arm, lab in (("members", "members-alone arm"), ("own_u", "own arm (unexcluded)")):
        q = [p for p in pts if p["arm"] == arm and np.isfinite(p["x"]) and np.isfinite(p["y"])]
        f = R4["members" if arm == "members" else "own"]
        cx.scatter([p["x"] for p in q], [p["y"] for p in q], s=22, color=COLOR["members" if arm == "members" else "own"], alpha=0.75, edgecolor="white", lw=0.6,
                   label=f"{lab}: slope {f['slope']:.2f}, r {f['r']:.2f}, n {f['n']}")
    xs = np.array([p["x"] for p in pts if np.isfinite(p["x"]) and np.isfinite(p["y"])])
    if xs.size:
        lo, hi = float(min(xs.min(), 0)), float(xs.max())
        pf = R4["pooled"]
        cx.plot([lo, hi], [lo, hi], color=REF, lw=1.2, ls="--", label="y = x (first order only)")
        if np.isfinite(pf["slope"]):
            cx.plot([lo, hi], [pf["slope"] * lo + pf["intercept"], pf["slope"] * hi + pf["intercept"]], color=INK, lw=2,
                    label=f"pooled: slope {pf['slope']:.2f} [{pf['slope_ci']['lo']:.2f}, {pf['slope_ci']['hi']:.2f}], r {pf['r']:.2f}")
    cx.set_xlabel("predicted fall  Σ (a_k − v_k) c_k / a_P", color=INK, fontsize=9)
    cx.set_ylabel("measured fall  (a_P before − after) / a_P before", color=INK, fontsize=9)
    cx.legend(frameon=False, fontsize=8, loc="upper left")
    cx.set_title("c. first-order share of the fall (R4)", loc="left", fontsize=10, color=INK)

    head = f"R1 {r1['reading']}; R2 {R['R2']['reading']} (D2 {R['R2']['value']:.3f}); known number {'reproduced' if V['gates']['known_number']['pass'] else 'NOT reproduced'}"
    fig.suptitle(("DRY RUN (not Olmo data): " if dry else "") + head, x=0.01, ha="left", fontsize=12, color=INK)
    kn = V["gates"]["known_number"]["value"]
    fig.text(0.01, 0.035, f"Olmo-3-1025-7B at T_15 (stage1-step1413814): {V['count']['pairs']} planted two-neuron pairs read on side J, {V['count']['cases']} cases; "
             "m 50 direct-attribution sets; the value written into down_proj's input at every window position (BOS left); resample = the mean over 4 seeded "
             f"draws; intervals: 2,000 bootstrap draws over pairs, seed 0. Known: N(mean, u) {kn['N_mean_unexcluded']:.3f}, N(mean, e) {kn['N_mean_excluded']:.3f}, "
             f"I_e(mean) {kn['I_excluded_mean']:.3f}; exit {V['exit']} ({V['exit_reason']}).", fontsize=7.5, color=INK2, wrap=True)
    fig.text(0.01, 0.008, f"{V['inputs']['run']} -> {vp.relative_to(REPO) if vp.is_relative_to(REPO) else vp}; commit {V['inputs']['git']}", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e1.{ext}", dpi=160)
    print("FIG_E1", out / "fig_e1.png", out / "fig_e1.svg")


if __name__ == "__main__":
    main()
