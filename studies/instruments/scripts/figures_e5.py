"""INSTRUMENTS E5 figure (studies/instruments/SPEC_instruments.md, section "E5"; §16), drawn from verdict_e5.json only.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e5.py
        [--verdict studies/instruments/results/e5/verdict_e5.json] [--out studies/instruments/results/e5/figures]

Panel a: side-J median falls over E1's 56 pairs (mean value written, unexcluded sets) under the four conditions: free (E1's write at every window
position), held (every reader's input held at its clean rms, lowest ablated layer to the target's), held, target layer only, and the marked token
only; left the cross set's fall with the 0.05 and 0.025 lines (T1 and T2), right the own set's fall with the 0.3 room line; bootstrap intervals over
pairs. Panel b: N_T4 (E1b's rule on Olmo-3) with its interval beside E1's 0.163 and E1b's 0.004 and 0.003 (points without intervals), the 0.10,
0.05 and 0.03 lines. Panel c: per model the per-member median residual write |ā| ||d|| s / rms(h) of the high-background members of the side-J cross
sets (one dot per member, log scale), with the median and 90th percentile. A verdict whose items are not the committed ones is stamped DRY RUN;
cancelled readings are stamped in their panel.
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
ITEMS = {"items_e1_sha256": REPO / "studies/instruments/inputs/e1_items.json", "items_e5_sha256": REPO / "studies/instruments/inputs/e5_items.json"}
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#d9d8d4", "#b4b2ad"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")            # the validated first three categorical slots (blue, orange, aqua), fixed order
CONDS = (("free", "free\n(E1's write)"), ("held", "hold,\nall layers"), ("held1", "hold,\ntarget layer"), ("marked", "marked\ntoken only"))
MODELS = (("o7", "Olmo-3\n7B, T_15"), ("g4", "gemma-3\n4b-pt"), ("q4b", "Qwen3\n4B-Base"))
REF_LABELS = ("E1\nOlmo-3\nSPEC4", "E1b\ngemma-3", "E1b\nQwen3")


def style(x):
    x.spines[["top", "right"]].set_visible(False)
    x.tick_params(colors=INK2, labelsize=8.5)
    x.yaxis.grid(True, color=GRID, lw=0.6)
    x.set_axisbelow(True)


def point(x, xp, d, color, label=None, ms=7):
    x.errorbar(xp, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", ms=ms, color=color, ecolor=color, elinewidth=2, capsize=0,
               label=label, markeredgecolor="white", markeredgewidth=1)


def hline(x, y, text):
    x.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)), zorder=0)
    x.annotate(text, (1.0, y), xycoords=("axes fraction", "data"), xytext=(2, 0), textcoords="offset points", fontsize=7.5, color=INK2, va="center")


def stamp(x, text):
    x.text(0.5, 0.97, text, transform=x.transAxes, ha="center", va="top", fontsize=8.5, color=INK, wrap=True,
           bbox=dict(facecolor="white", edgecolor=GREY, boxstyle="round,pad=0.3"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(REPO / "studies/instruments/results/e5/verdict_e5.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e5/figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V = json.loads(vp.read_text())
    dry = any(V["inputs"][k] != hashlib.sha256(p.read_bytes()).hexdigest() for k, p in ITEMS.items())
    R, md, t5 = V["readings"], V["reported"]["t12"]["medians"], V["reported"]["t5"]
    fig = plt.figure(figsize=(15, 6.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.25, 0.9, 1.1], wspace=0.42)
    ax_c, ax_o, ax_b, ax_m = (fig.add_subplot(gs[0, i]) for i in range(4))
    for x in (ax_c, ax_o, ax_b, ax_m):
        style(x)
    # panel a: cross and own falls under the four conditions
    for x, s, color, title in ((ax_c, "cross_u", SERIES[0], "cross set (an unrelated neuron's top 50)"), (ax_o, "own_u", SERIES[1], "own set (the target's top 50)")):
        for i, (c, _) in enumerate(CONDS):
            d = md[c][s]
            point(x, i, d, color)
            x.annotate(f"{d['value']:.3f}", (i, d["hi"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5, color=INK2)
        x.set_xticks(range(len(CONDS)), [lab for _, lab in CONDS], color=INK, fontsize=8)
        x.set_xlim(-0.5, len(CONDS) - 0.5)
        x.set_title(title, loc="left", fontsize=9.5, color=INK)
    hline(ax_c, 0.05, "0.05")
    hline(ax_c, 0.025, "0.025")
    hline(ax_o, 0.3, "0.3")
    ax_c.set_ylim(min(-0.01, min(md[c]["cross_u"]["lo"] for c, _ in CONDS) - 0.01), max(0.12, max(md[c]["cross_u"]["hi"] for c, _ in CONDS) + 0.02))
    ax_o.set_ylim(0, max(0.6, max(md[c]["own_u"]["hi"] for c, _ in CONDS) + 0.05))
    ax_c.set_ylabel("target activation fall, side J (fraction of a_P; median over 56 pairs)", color=INK, fontsize=8.5)
    ax_c.text(0, 1.13, f"a. T1: C_T1 {R['T1']['C']['value']:.3f} -> {R['T1']['reading']}\n    T2: C_T2 {R['T2']['C']['value']:.3f} -> {R['T2']['reading']}",
              transform=ax_c.transAxes, fontsize=9.5, color=INK, va="bottom")
    # panel b: N_T4 beside the earlier nulls
    N = R["T4"]["N"]
    point(ax_b, 0, N, SERIES[0], ms=8)
    ax_b.annotate(f"{N['value']:.3f}", (0, N["hi"]), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5, color=INK2)
    refs = list(V["reported"]["t4"]["references"].items())
    for i, (name, y) in enumerate(refs, start=1):
        ax_b.plot(i, y, "D", ms=6, color=INK2)
        ax_b.annotate(f"{y:.3f}", (i, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=INK2)
    for y, t in ((0.10, "0.10"), (0.05, "0.05"), (0.03, "0.03")):
        hline(ax_b, y, t)
    assert len(refs) == len(REF_LABELS), refs
    ax_b.set_xticks(range(len(refs) + 1), ["E5 T4\nOlmo-3\nE1b rule"] + list(REF_LABELS), fontsize=7.5, color=INK)
    ax_b.set_xlim(-0.5, len(refs) + 0.5)
    ax_b.set_ylim(min(-0.02, N["lo"] - 0.02), max(0.2, N["hi"] + 0.03))
    ax_b.set_ylabel("two-neuron null N: median cross / own, unexcluded (terciles weighted)", color=INK, fontsize=8)
    ax_b.text(0, 1.13, f"b. T4: N_T4 {N['value']:.3f} [{N['lo']:.3f}, {N['hi']:.3f}]\n    -> {R['T4']['reading']}", transform=ax_b.transAxes, fontsize=9.5,
              color=INK, va="bottom")
    # panel c: member writes
    rng = np.random.default_rng(0)
    for i, (mk, lab) in enumerate(MODELS):
        per = np.asarray(t5[mk]["per_member"], float)
        per = per[per > 0]
        if per.size:
            ax_m.scatter(i + rng.uniform(-0.18, 0.18, per.size), per, s=14, color=SERIES[i], alpha=0.75, edgecolors="white", linewidths=0.5, zorder=2)
            for q, w in ((t5[mk]["median"], 2.2), (t5[mk]["p90"], 1.0)):
                ax_m.plot([i - 0.3, i + 0.3], [q, q], color=INK, lw=w, zorder=3)
            ax_m.annotate(f"median {t5[mk]['median']:.3g}\np90 {t5[mk]['p90']:.3g}\nn {t5[mk]['n_members']}", (i, per.max()), textcoords="offset points",
                          xytext=(0, 5), fontsize=7, color=INK2, ha="center", va="bottom")
    ax_m.set_yscale("log")
    ax_m.set_xticks(range(len(MODELS)), [lab for _, lab in MODELS], fontsize=8, color=INK)
    ax_m.set_xlim(-0.5, len(MODELS) - 0.5)
    lo, hi = ax_m.get_ylim()
    ax_m.set_ylim(lo, hi * 3)
    ax_m.set_ylabel("member's residual write |ā| ||d|| s / rms(h) (median over 200 positions)", color=INK, fontsize=8)
    ax_m.text(0, 1.13, f"c. T5 (reported, no rule)\n    -> {R['T5']['reading'].replace('reported, no rule: ', '').replace(' (gemma', chr(10) + '    (gemma').replace(' member write is', chr(10) + '     member write is')}",
              transform=ax_m.transAxes, fontsize=9.5, color=INK, va="bottom")
    ax_m.set_title("dots: members; thick bar: median; thin: p90", loc="left", fontsize=8, color=INK2)
    for t, axes in (("T1", (ax_c,)), ("T2", (ax_c,)), ("T4", (ax_b,)), ("T5", (ax_m,))):
        if R[t]["reading"].startswith("cancelled"):
            for x in axes:
                stamp(x, f"{t} CANCELLED: {R[t]['reading'][len('cancelled: '):]}")
    fig.suptitle(("DRY RUN (not model data): " if dry else "") + "E5: why Olmo-3's unrelated-neuron knock-out lowers the target (four tests)", x=0.01, ha="left",
                 fontsize=12, color=INK, y=0.995)
    fig.text(0.01, 0.035, "Olmo-3-1025-7B at stage1-step1413814 (T_15), E1's 56 planted pairs (a_plant = a_A + λ a_B), side J, 12 contexts each, m 50 direct-attribution sets; "
             "the mean ā written into down_proj's input (BOS left); T1 holds the q/k/v/gate/up inputs of every window position at the clean forward's rms; "
             "T4 runs E1b's job (each side its own neuron's top-50 contexts, separate documents) on Olmo-3's harvest bank; T5 members: the global top-1% |ā| "
             f"neurons in the side-J unexcluded cross sets. Intervals: 2,000 bootstrap draws over pairs, seed 0. Exit {V['exit']} ({V['exit_reason']}).",
             fontsize=7.3, color=INK2, wrap=True)
    short = lambda q: str(pathlib.Path(q).relative_to(REPO)) if pathlib.Path(q).is_relative_to(REPO) else "/".join(pathlib.Path(q).parts[-4:])
    fig.text(0.01, 0.008, f"{short(V['inputs']['run'])} -> {short(vp)}; commit {V['inputs']['git']}", fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.05, right=0.93, top=0.78, bottom=0.2)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e5.{ext}", dpi=160)
    print("FIG_E5", out / "fig_e5.png", out / "fig_e5.svg")


if __name__ == "__main__":
    main()
