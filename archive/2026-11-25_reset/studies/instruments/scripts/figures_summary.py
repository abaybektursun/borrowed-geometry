"""INSTRUMENTS closeout figure fig_summary (studies/instruments/SPEC_instruments.md §16: the four primary rules side by side with their lines),
every number read from the verdict files, the coordinator's E2 recount and the reader's E3 recount.

    uv run --no-project --with matplotlib --with numpy python studies/instruments/scripts/figures_summary.py
        [--out studies/instruments/results/figures]

Top row, one panel per primary rule: the rule's statistic with its 95% bootstrap interval against the rule's lines. The three-way reading in each
title is computed here from the interval and the lines, and checked against the verdict's own reading and the spec's "§14, filled once" table.
  1. E1 R1: D1 = G(mean) - G(resample) against 0.049; G(v) under the four written values as small marks.
  2. E3 R1: ARI(V, C) - ARI(K, C) against -0.05 and +0.05; the exploratory Ward value hollow (results/e3/read/recount_e3.json, seed 1, the
     interval Result 14 and erratum E3-a quote).
  3. E2 R2: Q = R_P64 / R_E against 0.8 under amendment 39, parsed from studies/reproductions/instruments_e2/results/reads/recount_e2_fable.txt (the verdict cancels every rule
     under the frozen room gate); beside it R_E, R_D, R_P64 and the norm-matched random control R_norm against the 0.15 positive-control line.
  4. E4 R1 (exploratory): r(I, s_proxy) against 0.3 and 0; r(I, s_true) as a small mark.
Bottom row, three application results. A1: the two-neuron null N on Olmo-3 under the four written values, unexcluded and excluded, with
gemma-3-4b-pt's and Qwen3-4B-Base's mean-value nulls beside, 95th percentiles over pairs as ticks. A3: E2's dose, R against delta loss, P16, P64,
P256 joined, E, D, A, R_norm and R_KL labelled. A6: E4's I against s_proxy with the least-squares fit on s_proxy (computed here from the verdict's
277 points), the program's fit read from the verdict (fitted on s_true) and the no-forecast median. Footer: the files read, the last commit that
wrote each, and the commit the figure was drawn at.
"""
import argparse
import json
import pathlib
import re
import subprocess
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[3]
ST = REPO / "studies/instruments"
RES = ST / "results"
E2 = REPO / "studies/reproductions/instruments_e2/results"  # moved from results/e2/ on 2026-11-04
FILES = {"e1": RES / "e1/verdict_e1.json", "e1b": RES / "e1b/verdict_e1b.json", "e3": RES / "e3/verdict_e3.json", "e3r": RES / "e3r/verdict_e3r.json",
         "e2": E2 / "verdict_e2.json", "e4": RES / "e4/verdict_e4.json", "e2_recount": E2 / "reads/recount_e2_fable.txt",
         "e3_recount": RES / "e3/reads/recount_e3.json"}
TITLE = ("INSTRUMENTS: three instruments read against a ground truth or a matched null "
         "(Olmo-3-7B at T_15; Qwen3.5-0.8B; gemma-3-4b-pt; Qwen3-4B-Base)")
INK, INK2, GRID, NULL = "#0b0b0b", "#52514e", "#d9d8d4", "#8a8984"
BLUE, ORANGE = "#2a78d6", "#eb6834"
VALS = (("mean", "mean ā"), ("zero", "zero"), ("median", "median"), ("res_mean", "resample"))
RX = re.compile(r"^(R\d) (?:Q|D) = (.+?) ([+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\] \((.*)\)$")


def style(x):
    x.spines[["top", "right"]].set_visible(False)
    x.tick_params(colors=INK2, labelsize=8.5)
    x.yaxis.grid(True, color=GRID, lw=0.6)
    x.set_axisbelow(True)


def three_way(lo: float, hi: float, above: float, below: float, names: tuple) -> str:
    """The spec's three-way reading: interval entirely above `above` -> names[0]; entirely below `below` -> names[1]; otherwise not separated."""
    if lo > above:
        return names[0]
    if hi < below:
        return names[1]
    return "not separated"


def grid14() -> dict:
    """Rows of the spec's '§14, filled once' table: rule -> (predicted, outcome, reading)."""
    sec = (ST / "SPEC_instruments.md").read_text().split("## §14, filled once")[1]
    rows = {}
    for line in sec.splitlines():
        if line.startswith("| ") and not line.startswith("| rule"):
            c = [s.strip() for s in line.strip().strip("|").split("|")]
            rows[c[0]] = c[1:]
    return rows


def recount_e2() -> dict:
    """The amendment-39 readings printed by recount_e2_fable.py: R2 (Q), R3, R4, R6."""
    out = {}
    for line in FILES["e2_recount"].read_text().splitlines():
        m = RX.match(line)
        if m:
            out[m[1]] = {"expr": m[2], "value": float(m[3]), "lo": float(m[4]), "hi": float(m[5]), "note": m[6]}
    assert set(out) == {"R2", "R3", "R4", "R6"}, f"recount lines parsed: {sorted(out)}"
    return out


def iv(d: dict, k: str = "value") -> str:
    return f"{d[k]:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def ivs(d: dict, k: str = "value") -> str:
    return f"{d[k]:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def point(x, xpos, d, k="value", big=True, color=INK, hollow=False):
    x.errorbar(xpos, d[k], yerr=[[d[k] - d["lo"]], [d["hi"] - d[k]]], fmt="o", ms=9 if big else 6, color=color, ecolor=color,
               elinewidth=2.2 if big else 1.4, capsize=0, mfc="white" if hollow else color, mew=1.8 if hollow else 1, zorder=3)


def hline(x, y, text, ls="--", color=NULL, ha="right", xpos=1.0, va="bottom"):
    x.axhline(y, color=color, lw=1.2, ls=ls, zorder=1)
    x.text(xpos, y, text, transform=x.get_yaxis_transform(), ha=ha, va=va, fontsize=7.5, color=INK2)


def head(x, n: str, reading: str, detail: str, width: int = 62):
    x.set_title(f"{n}: {reading}\n" + textwrap.fill(detail, width), loc="left", fontsize=9.5, color=INK)


def caption(x, text: str, width: int, y: float = -0.16):
    x.text(0, y, textwrap.fill(text, width), transform=x.transAxes, ha="left", va="top", fontsize=7.5, color=INK2)


def last_commit(p: pathlib.Path) -> str:
    return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h", "--", str(p)], capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "figures"))
    a = ap.parse_args()
    V = {k: json.loads(p.read_text()) for k, p in FILES.items() if p.suffix == ".json"}
    G14, E2R = grid14(), recount_e2()
    ward = V["e3_recount"]["summary"]["seed1"]["ward_exploratory"]["D_ward_median"]
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    fig = plt.figure(figsize=(20, 12.2))
    gs = fig.add_gridspec(2, 12, height_ratios=[1, 1.05], hspace=0.64, wspace=1.6, left=0.045, right=0.99, top=0.885, bottom=0.135)
    p1, p2, p4 = fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]), fig.add_subplot(gs[0, 9:12])
    sub = gs[0, 6:9].subgridspec(1, 2, width_ratios=[0.8, 1.35], wspace=0.55)
    p3q, p3r = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    a1, a3, a6 = fig.add_subplot(gs[1, 0:5]), fig.add_subplot(gs[1, 5:8]), fig.add_subplot(gs[1, 8:12])
    for x in (p1, p2, p3q, p3r, p4, a1, a3, a6):
        style(x)

    # ------------------------------------------------------------------ 1. E1 R1
    R1, G = V["e1"]["rules"]["R1"], V["e1"]["reported"]["G"]
    r1 = three_way(R1["lo"], R1["hi"], R1["line"], R1["line"], ("H_value holds", "H_value refuted"))
    assert r1 == R1["reading"] and r1 in G14["E1 R1 (H_value)"][2], (r1, R1["reading"])
    point(p1, 0, R1)
    p1.annotate(f"D1 {R1['value']:.3f}", (0, R1["value"]), textcoords="offset points", xytext=(9, -3), fontsize=8, color=INK)
    for i, (v, lab) in enumerate(VALS):
        point(p1, 1.4 + i, G[v], big=False, color=BLUE)
        p1.annotate(f"{G[v]['value']:.3f}", (1.4 + i, G[v]["hi"]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=INK2)
    hline(p1, R1["line"], f"R1 line {R1['line']}", xpos=0.14, ha="left")
    hline(p1, 0, "0 (no generic term)", ls="-", xpos=1.0)
    p1.set_xticks([0] + [1.4 + i for i in range(4)], ["D1"] + [f"G({lab})" for _, lab in VALS], fontsize=8, color=INK)
    p1.set_xlim(-0.6, 5.0)
    p1.set_ylabel("difference in the two-neuron null\n(cross fall / own fall)", color=INK, fontsize=8.5)
    head(p1, "1. E1 R1", r1, f"D1 = G(mean) − G(resample) = {iv(R1)} against {R1['line']}", width=70)
    caption(p1, f"Olmo-3-7B at T_15, {R1['n']} planted two-neuron pairs; G(v) = N(v, unexcluded) − N(v, excluded), the generic term the global "
                f"top-1% exclusion removes under value v. R1m (median): {ivs(V['e1']['rules']['R1m'])}, {V['e1']['rules']['R1m']['reading']}.", 62)

    # ------------------------------------------------------------------ 2. E3 R1
    E3 = V["e3"]
    R1e3, L = E3["R1"], E3["R1"]["lines"]
    r2 = three_way(R1e3["lo"], R1e3["hi"], L["holds_above"], L["H_token_below"], ("H_input holds", "H_token holds"))
    assert r2 == R1e3["reading"] and r2 in G14["E3 R1 (input vs token)"][2], (r2, R1e3["reading"])
    point(p2, 0, R1e3)
    point(p2, 1, ward, hollow=True)
    p2.annotate(f"{R1e3['value']:+.3f}", (0, R1e3["value"]), textcoords="offset points", xytext=(9, -3), fontsize=8, color=INK)
    p2.annotate(f"{ward['value']:+.3f}\nexploratory", (1, ward["value"]), textcoords="offset points", xytext=(9, -8), fontsize=8, color=INK)
    hline(p2, L["holds_above"], f"H_input holds above {L['holds_above']:+.2f}", xpos=1.0)
    hline(p2, L["H_token_below"], f"H_token holds below {L['H_token_below']:+.2f}", xpos=1.0, va="top")
    hline(p2, 0, "", ls="-")
    p2.set_xticks([0, 1], ["frozen: average\nlinkage V", "Ward linkage\n(exploratory)"], fontsize=8, color=INK)
    p2.set_xlim(-0.6, 1.9)
    p2.set_ylim(L["H_token_below"] - 0.04, ward["hi"] + 0.03)
    p2.set_ylabel("ARI(driver partition, C) − ARI(K, C)", color=INK, fontsize=8.5)
    head(p2, "2. E3 R1", r2, f"ARI(V, C) − ARI(K, C) = {ivs(R1e3)} against ±{L['holds_above']}")
    rep, e3r = E3["reported"], V["e3r"]["R3"]
    caption(p2, f"Olmo-3-7B at T_15, {R1e3['n']} poles, median over poles. ARI(V, C) {rep['masked']['ari_VC']['value']:.3f}, ARI(K, C) "
                f"{rep['ari_KC']['value']:.3f}, null 95th pct. {rep['masked']['null_ari_p95_median']:.3f}, ceiling ARI(C s0, C s1) "
                f"{rep['ceiling_all_poles']['ari']['value']:.3f}. R2 held-out {ivs(E3['R2'])}: {E3['R2']['reading']}. E3r R3 reader "
                f"{ivs(e3r)}: {e3r['reading']}.", 62)

    # ------------------------------------------------------------------ 3. E2 R2 (amendment 39)
    V2, Q = V["e2"], E2R["R2"]
    P = V2["reported"]["per_arm"]
    assert V2["rules"]["R2"]["reading"] == "cancelled" and V2["exit"] != 0
    q_line = float(re.fullmatch(r"line (\d+\.\d+)", Q["note"])[1])
    r3 = three_way(Q["lo"], Q["hi"], q_line, q_line, ("H_recipe holds", "H_recipe refuted"))
    assert r3 in G14["E2 R2 (recipe)"][2], (r3, G14["E2 R2 (recipe)"])
    point(p3q, 0, Q)
    p3q.annotate(f"Q {Q['value']:.2f}", (0, Q["value"]), textcoords="offset points", xytext=(9, -3), fontsize=8, color=INK)
    hline(p3q, q_line, f"line {q_line}", xpos=0.0, ha="left", va="bottom")
    floor = P["R_norm"]["R"] / P["E"]["R"]
    hline(p3q, floor, f"random:\nR_norm/R_E\n{floor:.2f}", ls=":", xpos=1.0, va="bottom")
    p3q.set_xticks([0], ["Q = R_P64/R_E"], fontsize=8, color=INK)
    p3q.set_xlim(-0.6, 0.6)
    p3q.set_ylim(0, max(1.15, Q["hi"] + 0.08))
    p3q.set_ylabel("ratio of repetition-share reductions", color=INK, fontsize=8.5)
    for i, (k, lab, col) in enumerate((("E", "R_E", BLUE), ("D", "R_D", BLUE), ("P64", "R_P64", BLUE), ("R_norm", "R_norm\n(random)", NULL))):
        d = {"value": P[k]["R"], **P[k]["R_interval"]}
        point(p3r, i, d, big=False, color=col)
        p3r.annotate(f"{d['value']:.3f}", (i, d["hi"]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=INK2)
    p3r.set_xticks(range(4), ["R_E", "R_D", "R_P64", "R_norm\n(random)"], fontsize=8, color=INK)
    hline(p3r, V2["rules"]["R1"]["line"], f"positive-control line {V2['rules']['R1']['line']}", xpos=0.0, ha="left", va="bottom")
    hline(p3r, 0, "", ls="-")
    p3r.set_xlim(-0.5, 3.5)
    p3r.set_ylim(-0.02, 0.5)
    p3r.set_ylabel("R = rep(base) − rep(arm)", color=INK, fontsize=8.5)
    why = V2["rules"]["R2"]["why"].replace("gates failed: ", "").strip("[]'")
    head(p3q, "3. E2 R2", f"{r3} (amendment 39)", f"Q = R_P64 / R_E = {iv(Q)} against {q_line}; cancelled under the frozen gate ({why} gate failed)",
         width=66)
    rd = {k: G14[n][2].split(";")[0] for k, n in (("R3", "E2 R3 (product)"), ("R4", "E2 R4 (direction)"), ("R6", "E2 R6 (match)"))}
    caption(p3q, f"Qwen3.5-0.8B, {P['E']['n']} MATH-500 problems per arm; rep = share of answers with a repeated 10-gram. "
                 f"R3 {E2R['R3']['expr']} {ivs(E2R['R3'])}: {rd['R3']}; R4 {E2R['R4']['expr']} {ivs(E2R['R4'])}: {rd['R4']}; "
                 f"R6 {E2R['R6']['expr']} {ivs(E2R['R6'])}: {rd['R6']}.", 72)

    # ------------------------------------------------------------------ 4. E4 R1 (exploratory)
    V4 = V["e4"]
    R14, st = V4["rules"]["R1"], V4["reported"]["r_zero_s_true"]
    r4 = three_way(R14["lo"], R14["hi"], R14["line_holds"], R14["line_refuted"], ("holds", "refuted"))
    assert r4 in R14["reading"] and r4 in G14["E4 R1 (exploratory)"][2], (r4, R14["reading"])
    point(p4, 0, R14, k="point")
    point(p4, 1, st, k="point", big=False, color=BLUE)
    p4.annotate(f"r {R14['point']:.3f}", (0, R14["point"]), textcoords="offset points", xytext=(9, -3), fontsize=8, color=INK)
    p4.annotate(f"{st['point']:.3f}", (1, st["hi"]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=INK2)
    hline(p4, R14["line_holds"], f"holds above {R14['line_holds']}", xpos=1.0)
    hline(p4, R14["line_refuted"], f"refuted below {R14['line_refuted']}", ls="-", xpos=1.0, va="top")
    p4.set_xticks([0, 1], ["r(I, s_proxy)\nR1", "r(I, s_true)\nreported"], fontsize=8, color=INK)
    p4.set_xlim(-0.6, 1.6)
    p4.set_ylim(-0.12, 1.0)
    p4.set_ylabel("Pearson r over cases (bootstrap over neurons)", color=INK, fontsize=8.5)
    head(p4, "4. E4 R1, EXPLORATORY", r4, f"r(I, s_proxy) = {R14['point']:.3f} [{R14['lo']:.3f}, {R14['hi']:.3f}] against {R14['line_holds']}")
    R2e4 = V4["rules"]["R2"]
    caption(p4, f"Olmo-3-7B at T_15, {R14['n_rows']} cases on {R14['n_units']} neurons; the Ward partition was chosen after E3's unblinding "
                f"(amendment 40). I = collateral ratio under zero with the global exclusion; s = shared-driver fraction of the two sides' top-50 sets.", 62)

    # ------------------------------------------------------------------ A1. the false-positive line
    A1o = V["e1"]["reported"]["A1"]
    groups = [(f"Olmo-3\n{lab}", A1o, v) for v, lab in VALS]
    groups += [(f"{V['e1b']['models'][m]['repo'].split('/')[1]}\nmean ā", V["e1b"]["models"][m]["reported"]["A1"], "mean") for m in ("g4", "q4b")]
    xs = [0, 1, 2, 3, 4.5, 5.5]
    for (lab, A, v), x0 in zip(groups, xs):
        for j, (e, col) in enumerate((("u", BLUE), ("e", ORANGE))):
            d, xp = A[f"{v}__{e}"], x0 + (j - 0.5) * 0.32
            point(a1, xp, d, big=False, color=col)
            a1.plot([xp - 0.12, xp + 0.12], [d["p95"]] * 2, color=col, lw=2.2, solid_capstyle="butt", zorder=3)
            if e == "e":
                a1.annotate(f"{d['p95']:.3f}", (xp + 0.13, d["p95"]), va="center", fontsize=7, color=INK2)
    a1.axvline(3.75, color=GRID, lw=1)
    hline(a1, 0, "", ls="-")
    a1.set_xticks(xs, [g[0] for g in groups], fontsize=8, color=INK)
    a1.set_xlim(-0.5, 6.0)
    a1.set_ylabel(f"two-neuron null N\n(median cross fall / own fall over {A1o['mean__u']['n']} pairs)", color=INK, fontsize=8.5)
    a1.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=6, lw=1.4, label="unexcluded: N with 95% interval"),
                       Line2D([], [], color=ORANGE, marker="o", ms=6, lw=1.4, label="global top-1% excluded: N with 95% interval"),
                       Line2D([], [], color=INK2, lw=2.2, label="95th percentile over pairs (the false-positive line)")],
              frameon=False, fontsize=7.5, loc="upper right")
    a1.set_title("A1. the false-positive line for \"this set is special\": the null and its 95th percentile\nOlmo-3 at T_15 under four written "
                 "values; gemma-3-4b-pt and Qwen3-4B-Base at final weights under the mean", loc="left", fontsize=9.5, color=INK)
    caption(a1, "Each model's own global top-1% exclusion. Ticks are the 95th percentiles as the verdicts print them; Result 6 notes a floating-point "
                "tie at the percentile weight for three of Olmo's unexcluded values.", 120, y=-0.2)

    # ------------------------------------------------------------------ A3. E2's dose
    def arm(k):
        d = P[k]
        return d["delta_loss"], d["R"], d["delta_loss_interval"], d["R_interval"]

    def eb(k, col, ms):
        x0, y0, xi, yi = arm(k)
        a3.errorbar(x0, y0, xerr=[[x0 - xi["lo"]], [xi["hi"] - x0]], yerr=[[y0 - yi["lo"]], [yi["hi"] - y0]], fmt="o", ms=ms, color=col, ecolor=col,
                    elinewidth=1.1, capsize=0, zorder=3)

    dose = ("P16", "P64", "P256")
    a3.plot([arm(k)[0] for k in dose], [arm(k)[1] for k in dose], color=BLUE, lw=1.6, zorder=2)
    for k in dose:
        eb(k, BLUE, 7)
    for k in ("E", "D", "A"):
        eb(k, INK, 6)
    for k in ("R_norm", "R_KL"):
        eb(k, NULL, 6)
    off = {"P16": (8, -10), "P64": (-26, -13), "P256": (8, 2), "E": (-14, 9), "D": (7, 6), "A": (7, 4), "R_norm": (7, 4), "R_KL": (-34, 6)}
    for k, (dx, dy) in off.items():
        x0, y0, _, _ = arm(k)
        a3.annotate(k, (x0, y0), textcoords="offset points", xytext=(dx, dy), fontsize=8, color=INK)
    hline(a3, 0, "", ls="-")
    a3.set_xlim(0, None)
    a3.set_ylim(-0.03, 0.5)
    a3.set_xlabel("Δloss on held-out windows (nats per token)", color=INK, fontsize=8.5)
    a3.set_ylabel("R = rep(base) − rep(arm)", color=INK, fontsize=8.5)
    a3.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=6, lw=1.6, label="P_k: top-k columns by |u·W| × activation"),
                       Line2D([], [], color=INK, marker="o", ms=6, lw=0, label=f"E editor, D |u·W| alone, A activation alone ({V2['reported']['stability']['k']})"),
                       Line2D([], [], color=NULL, marker="o", ms=6, lw=0, label="random columns, norm- and KL-matched (null)")],
              frameon=False, fontsize=7.5, loc="upper left")
    a3.set_title("A3. a behaviour-edit recipe: effect against collateral\nQwen3.5-0.8B, the dose P16 < P64 < P256 (amendment 39)", loc="left",
                 fontsize=9.5, color=INK)
    caption(a3, f"Both intervals 95% bootstrap over {P['E']['n']} problems (R) and held-out windows (Δloss). Recovery of the editor's columns at k = 64: "
                f"{V2['reported']['recovery']['P64_and_E']} of {V2['reported']['recovery']['null']['of']} (null {V2['reported']['recovery']['null']['mean']}).",
            72, y=-0.2)

    # ------------------------------------------------------------------ A6. E4's forecast
    pts = [p for p in V4["points"] if p["live_zero"] and np.isfinite(p["I_zero"])]
    sx, iy = np.array([p["s_proxy"] for p in pts]), np.array([p["I_zero"] for p in pts])
    a6.scatter(sx, iy, s=14, color=BLUE, alpha=0.55, edgecolor="white", lw=0.4, zorder=3, label=f"cases ({len(pts)}): I under zero")
    b, c = np.polyfit(sx, iy, 1)
    g = np.linspace(0, sx.max() + 0.02, 50)
    pf = R2e4["program_fit"]
    a6.plot(g, c + b * g, color=INK, lw=2, zorder=4, label=f"least-squares fit on s_proxy: I = {c:.3f} + {b:.3f} s")
    a6.plot(g, pf["intercept"] + pf["slope"] * g, color=INK2, lw=1.6, ls="--", zorder=4,
            label=f"program's fit (T_15, on s_true): I = {pf['intercept']} + {pf['slope']} s")
    med = float(np.median(iy))
    a6.axhline(med, color=NULL, lw=1.2, ls=":", zorder=2, label=f"no forecast: median I {med:.3f}")
    a6.set_xlim(0, g[-1])
    a6.set_xlabel("s_proxy: shared fraction of the two proxy top-50 sets (weights × mean |a| × s_l)", color=INK, fontsize=8.5)
    a6.set_ylabel("I: cross fall / own fall (side A)", color=INK, fontsize=8.5)
    a6.legend(frameon=False, fontsize=7.5, loc="upper left")
    a6.set_title(f"A6 (exploratory). a collateral forecast from the weights and the side's mean activations (no attribution forward)\nr(I, s_proxy) {R14['point']:.2f}; "
                 f"r(I, s_true) {st['point']:.2f}", loc="left", fontsize=9.5, color=INK)
    sl, ic, m2 = R2e4["slope"], R2e4["intercept"], V4["reported"]["R2_under_mean"]
    miss = lambda d, x: max(d["lo"] - x, x - d["hi"], 0.0)
    caption(a6, f"R2 (fit on s_true, zero): I = {ic['point']:.3f} [{ic['lo']:.3f}, {ic['hi']:.3f}] + {sl['point']:.3f} [{sl['lo']:.3f}, {sl['hi']:.3f}] s; "
                f"{R2e4['reading'].replace('EXPLORATORY: ', '')} (the intercept's interval misses {pf['intercept']} by {miss(ic, pf['intercept']):.3f}, the "
                f"slope's misses {pf['slope']} by {miss(sl, pf['slope']):.3f}). Beside, under the mean: I = {m2['intercept']['point']:.3f} "
                f"[{m2['intercept']['lo']:.3f}, {m2['intercept']['hi']:.3f}] + {m2['slope']['point']:.3f} [{m2['slope']['lo']:.3f}, {m2['slope']['hi']:.3f}] s; "
                f"{m2['reading'].replace('EXPLORATORY: ', '')}. Exploratory.", 96, y=-0.2)

    # ------------------------------------------------------------------ title and footer
    fig.suptitle(TITLE, x=0.01, y=0.985, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.948, "Top: the four primary rules, each a statistic with its 95% bootstrap interval against the rule's lines; the reading is the "
                          "spec's three-way rule. Bottom: three application results.", fontsize=9, color=INK2)
    rel = lambda p: str(p.relative_to(REPO))
    foot = "; ".join(f"{rel(p)} ({last_commit(p)})" for p in FILES.values())
    fig.text(0.01, 0.008, textwrap.fill(f"Read from: {foot}. Drawn at commit {commit}.", 250), fontsize=7, color=INK2, va="bottom")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"fig_summary.{ext}", dpi=150)
    print("FIG_SUMMARY", out / "fig_summary.png", out / "fig_summary.svg")


if __name__ == "__main__":
    main()
