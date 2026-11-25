"""INSTRUMENTS E4 figure fig_e4 (studies/instruments/SPEC_instruments.md §16; amendment 40, EXPLORATORY), drawn from verdict_e4.json only.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_e4.py \
        [--verdict studies/instruments/results/e4/verdict_e4.json] [--out studies/instruments/results/e4/figures]

Panel a: I under zero (the collateral ratio, cross fall over own fall on side A) against s_proxy, one dot per live case, coloured by layer band.
Panel b: the same against s_true. On both: the program's fit at T_15 (I = 0.08 + 1.45 s, SPEC10) drawn as a dashed line; the no-forecast null
(I flat at its median) as a dotted line; the new least-squares fit of I on that panel's s with its 95% band (bootstrap over neurons, 2,000 draws,
seed 0, as the verdict's intervals). Titles state r with its interval and the rule's reading; panel b's title adds R2's criteria read on the
mean-value fit (reported R2_under_mean, beside the zero reading; READ_e4 item 5); a cancelled verdict is stamped. A verdict whose items are not
the committed e4_items.json is stamped DRY RUN.
"""
import argparse
import hashlib
import json
import pathlib
import textwrap

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
ITEMS = REPO / "studies/instruments/inputs/e4_items.json"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#d9d8d4", "#b4b2ad"
COLOR = {"low": "#2a78d6", "deep": "#eb6834"}
BAND = {"low": "layers 1-3", "deep": "layers 4-31"}
FIT = (0.08, 1.45)
N_BOOT, SEED = 2000, 0


def style(x):
    x.spines[["top", "right"]].set_visible(False)
    x.tick_params(colors=INK2, labelsize=9)
    x.grid(True, color=GRID, lw=0.6)
    x.set_axisbelow(True)


def band(pts: list, key: str, grid: np.ndarray) -> tuple:
    """Least-squares line of I_zero on `key` and its 95% band over a bootstrap of neurons."""
    neur = sorted({p["neuron"] for p in pts})
    by = {n: [p for p in pts if p["neuron"] == n] for n in neur}
    fit = lambda ps: np.polyfit([p[key] for p in ps], [p["I_zero"] for p in ps], 1)
    rng = np.random.default_rng(SEED)
    lines = []
    for _ in range(N_BOOT):
        ps = [p for i in rng.integers(0, len(neur), len(neur)) for p in by[neur[i]]]
        if len({p[key] for p in ps}) >= 2:
            s, c = fit(ps)
            lines.append(c + s * grid)
    s, c = fit(pts)
    L = np.array(lines)
    return c + s * grid, np.percentile(L, 2.5, axis=0), np.percentile(L, 97.5, axis=0), (s, c)


def panel(x, pts: list, key: str, label: str, rd: dict, reading: str):
    style(x)
    for b in ("low", "deep"):
        q = [p for p in pts if p["band"] == b]
        x.scatter([p[key] for p in q], [p["I_zero"] for p in q], s=22, color=COLOR[b], edgecolor="white", linewidth=0.6, label=f"{BAND[b]} ({len(q)})", zorder=3)
    lo, hi = 0.0, max(0.6, max(p[key] for p in pts) + 0.05)
    g = np.linspace(lo, hi, 50)
    y, ylo, yhi, (s, c) = band(pts, key, g)
    x.fill_between(g, ylo, yhi, color=GREY, alpha=0.45, lw=0, zorder=1, label="new fit, 95% band (neurons)")
    x.plot(g, y, color=INK, lw=2, zorder=2, label=f"new fit: I = {c:.2f} + {s:.2f} s")
    x.plot(g, FIT[0] + FIT[1] * g, color=INK2, lw=2, ls="--", zorder=2, label="program's fit (T_15): I = 0.08 + 1.45 s")
    x.axhline(float(np.median([p["I_zero"] for p in pts])), color=INK2, lw=1.2, ls=":", zorder=2, label="no forecast: median I")
    x.set_xlim(lo, hi)
    x.set_xlabel(label, color=INK, fontsize=9.5)
    x.set_ylabel("I under zero (cross fall / own fall, side A)", color=INK, fontsize=9.5)
    x.set_title(f"r(I, {key}) = {rd['point']:.2f} [{rd['lo']:.2f}, {rd['hi']:.2f}]; {reading}", loc="left", fontsize=9.5, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=str(REPO / "studies/instruments/results/e4/verdict_e4.json"))
    ap.add_argument("--out", default=str(REPO / "studies/instruments/results/e4/figures"))
    a = ap.parse_args()
    vp = pathlib.Path(a.verdict)
    V = json.loads(vp.read_text())
    dry = not ITEMS.exists() or V["inputs"]["items_sha256"] != hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    pts = [p for p in V["points"] if p["live_zero"] and np.isfinite(p["I_zero"])]
    R, rp = V["rules"], V["reported"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4))
    panel(ax[0], pts, "s_proxy", "s_proxy: shared fraction of the two proxy top-50 sets (weights x mean |a| x s_l)", R["R1"],
          "R1: " + R["R1"]["reading"].replace("EXPLORATORY: ", ""))
    m2 = rp["R2_under_mean"]
    panel(ax[1], pts, "s_true", "s_true: shared fraction of D'(A) and D'(B) (attribution top 50, B_t excluded)", rp["r_zero_s_true"],
          "R2 (zero): " + R["R2"]["reading"].replace("EXPLORATORY: ", "") + f"\nbeside, under the mean: I = {m2['intercept']['point']:.3f} "
          f"[{m2['intercept']['lo']:.3f}, {m2['intercept']['hi']:.3f}] + {m2['slope']['point']:.3f} [{m2['slope']['lo']:.3f}, {m2['slope']['hi']:.3f}] s:\n"
          + m2["reading"].replace("EXPLORATORY: ", ""))
    ax[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    head = ("DRY RUN (fabricated bank). " if dry else "") + "EXPLORATORY (amendment 40: Ward partition chosen after E3's unblinding). "
    fig.suptitle(head + f"\nE4: does the shared-driver fraction forecast the collateral ratio? R1 {R['R1']['reading'].replace('EXPLORATORY: ', '')}; "
                 f"median I under zero {rp['median_I']['zero']['point']:.2f}", x=0.01, ha="left", fontsize=11, color=INK)
    cap = (f"Olmo-3-1025-7B at T_15; {V['count']['cases']} cases (one per pole: its two largest Ward clusters, <= 12 contexts each from distinct documents), "
           f"{len(pts)} live under zero on {len({p['neuron'] for p in pts})} neurons; value written 0 with SPEC4's global top-1% exclusion; top 50, direct attribution.")
    if V["exit"] != 0:
        cap += f"  CANCELLED: {V['exit_reason']}"
    fig.text(0.01, 0.01, "\n".join(textwrap.wrap(cap, 190) + [f"{V['inputs']['run']} -> verdict_e4.json at {V['inputs']['git']}; exit {V['exit']}"]),
             fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_e4.{ext}", dpi=160)
    print("FIG_E4", out / "fig_e4.png", out / "fig_e4.svg", "DRY RUN" if dry else "")


if __name__ == "__main__":
    main()
