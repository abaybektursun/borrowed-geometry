"""MECHANICS figure (studies/mechanics/SPEC_mechanics.md §8): one figure, four panels, drawn from the verdict JSON and the bank (the verdict is run
first; nothing is recomputed here except the scatter of E).
  a  E against layer for every valid neuron, the E line, the null's 99.9th percentile, and the top induction heads' layers.
  b  the repeat-rate contrast: median repeat rate of the induction neurons against the matched random neurons, with intervals; the R3 lines
     (1.2 and 2 times the matched median) drawn.
  c  the audit shares: any-flag share of the not-understood poles against the understood poles, with intervals; the understood share drawn as the line.
  d  the reader: coherent share per family with intervals, the random family's share as the line, the controls against the 0.85 gate line;
     PENDING when the verdict has no R5 shares.

    uv run --no-project --with matplotlib --with numpy python studies/mechanics/scripts/figures_mechanics.py --bank <out> [--verdict <json>] [--png <path>]
        # defaults: <out>/verdict_mechanics.json, <out>/figure_mechanics.png
"""
import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, ACCENT, NULL = "#1f2328", "#8c959f", "#0b62c4", "#c4520b"


def err(ax, x, d, color, label=None):
    ax.errorbar([x], [d["value"]], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", color=color, capsize=4, label=label)


def note(ax, text):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=10, color=MUTED, wrap=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--verdict", default=None)
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    out = pathlib.Path(a.bank)
    vp = pathlib.Path(a.verdict) if a.verdict else out / "verdict_mechanics.json"
    V = json.loads(vp.read_text())
    assert V["failing_input"] is None, "the figure draws a verdict as read, not a failing input"
    R, ln = V["rules"], V["lines"]
    m = json.loads((out / "metrics.json").read_text())
    with np.load(out / "signatures.npz") as z:
        E, En, valid = z["E"], z["E_null"], z["valid"].astype(bool)
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    dry = m["t"] == "dry"
    fig.suptitle(f"MECHANICS screen{' DRY RUN (tiny model)' if dry else ''}: {m['revision']}, floors {V['floors_mode']}, verdict exit {V['exit']} "
                 f"({V['exit_reason'][:70]})", fontsize=11)

    # a: E against layer
    ax = axs[0, 0]
    L, W = E.shape
    li, ki = np.nonzero(valid)
    jit = np.random.default_rng(0).uniform(-0.35, 0.35, li.size)
    e = E[li, ki]
    above = e > ln["E"]
    ax.scatter(li[~above] + jit[~above], e[~above], s=1, color=MUTED, alpha=0.4, rasterized=True, label="neurons")
    ax.scatter(li[above] + jit[above], e[above], s=4, color=ACCENT, rasterized=True, label=f"above the line ({int(above.sum())})")
    ax.axhline(ln["E"], color=INK, lw=1, label=f"E line {ln['E']:.3g}")
    ax.axhline(float(np.quantile(En[valid], 0.999)), color=NULL, lw=1, ls="--", label="null E' 99.9th percentile")
    for i, h in enumerate(R["R1"]["top_heads"]):
        ax.axvline(h[0], color=NULL, lw=0.8, alpha=0.5, label="top induction heads' layers" if i == 0 else None)
    ax.set_xlabel("layer")
    ax.set_ylabel("E (units of s)")
    ax.set_title(f"a. induction excess; R1 N_ind {R['R1']['N_ind']}: {R['R1']['reading'][:40]}", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")

    # b: repeat-rate contrast
    ax = axs[0, 1]
    r3 = R["R3"]
    if "ratio" in r3:
        err(ax, 0, r3["median_induction"], ACCENT)
        err(ax, 1, r3["median_random"], NULL)
        mr = r3["median_random"]["value"]
        ax.axhline(mr, color=NULL, lw=1, label="matched random median (the null)")
        for k, ls in ((1.2, ":"), (2.0, "--")):
            ax.axhline(k * mr, color=INK, lw=0.8, ls=ls, label=f"{k} x matched median")
        ax.set_xticks([0, 1], [f"induction (n {r3['n_induction']})", f"matched random (n {r3['n_random']})"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel("median repeat rate (+ pole, banked contexts)")
        d = r3["ratio"]
        ax.set_title(f"b. R3 ratio {d['value']:.3g} [{d['lo']:.3g}, {d['hi']:.3g}]: {r3['reading'][:40]}", fontsize=10)
        ax.legend(fontsize=7)
    else:
        ax.set_title("b. R3 repeat-rate contrast", fontsize=10)
        note(ax, r3["reading"])

    # c: audit shares
    ax = axs[1, 0]
    r4 = R["R4"]
    err(ax, 0, r4["share_not_understood"], ACCENT)
    err(ax, 1, r4["share_understood"], NULL)
    ax.axhline(r4["share_understood"]["value"], color=NULL, lw=1, label="understood share (the comparison)")
    ax.set_xticks([0, 1], [f"not understood ({r4['n_poles_not_understood']} poles)", f"understood ({r4['n_poles_understood']} poles)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("share of poles with any mechanics flag")
    d = r4["difference"]
    label = r4['reading'][:40]
    if abs(d['value']) < 1e-9 and abs(d['hi'] - d['lo']) < 1e-9:  # the verdict's frozen reading; erratum M-a retags a zero-width difference as cancelled (no room)
        label = "cancelled, no room (erratum M-a); frozen: " + r4['reading'][:14]
    ax.set_title(f"c. R4 difference {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]: {label}", fontsize=10)
    ax.legend(fontsize=7)

    # d: reader shares
    ax = axs[1, 1]
    r5 = R["R5"]
    if "shares" in r5:
        fams = [f for f, s in r5["shares"].items() if s]
        for i, f in enumerate(fams):
            err(ax, i, r5["shares"][f], NULL if f == "random" else ACCENT)
        g = r5["gate_coh"]
        ax.plot([len(fams)], [g["same_doc"]["share"]], "s", color=INK)
        ax.plot([len(fams) + 1], [1 - g["mixed"]["share"]], "s", color=INK)
        ax.axhline(r5["shares"]["random"]["value"], color=NULL, lw=1, label="matched random share (the null)")
        ax.axhline(0.85, color=INK, lw=0.8, ls="--", label="gate coh 0.85 (same_doc coherent)")
        ax.axhline(0.15, color=INK, lw=0.8, ls=":", label="gate coh: mixed sets labelled coherent at most 0.15")
        ax.set_xticks(range(len(fams) + 2), [f"{f}\n(n {r5['shares'][f]['n'][0]})" for f in fams] + ["same_doc", "mixed"])
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("share labelled coherent")
        d = r5.get("difference")
        ax.set_title("d. R5 " + (f"difference {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]: " if d else "") + r5["reading"][:40], fontsize=10)
        ax.legend(fontsize=7)
    else:
        ax.set_title("d. R5 reader shares", fontsize=10)
        note(ax, "PENDING" if r5["reading_if_read"].startswith("PENDING") else r5["reading"])
    fig.tight_layout()
    png = pathlib.Path(a.png) if a.png else out / "figure_mechanics.png"
    fig.savefig(png, dpi=130)
    print(f"FIGURE {png} (verdict {vp}, exit {V['exit']}, floors {V['floors_mode']})")


if __name__ == "__main__":
    main()
