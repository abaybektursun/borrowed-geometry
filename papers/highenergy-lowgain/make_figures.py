#!/usr/bin/env python3
"""Figures for 'High Energy, Low Gain' — regenerated from banked verdict artifacts.

Every number is read from the machine-readable verdict JSONs; nothing is typed in.

Panel layout follows the paper's claim structure after GUTENBERG:
  A  the inversion ON THE PRIMARY OBJECT (O1, the 24-fine-tune invariant core) — one run,
     one instrument, both the unmatched-null reading and the matched-null reading
  B  the same contrast as RATIOS across objects and instruments (the only cross-substrate
     comparison the numeric firewall permits: ratios, never values)
  C  the dose ladder — it is read (O2)
  D  reader gain by site on TWO families (O2, O3): attenuated where the tensor is read,
     parity off-path, complement amplified
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
ART = REPO / "studies/lineage/paligemma1-pi0/research"

sys.path.insert(0, str(REPO / "infra/paper/scripts"))
import figstyle  # noqa: E402
from figstyle import OI  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

figstyle.apply()

gb1 = json.loads((ART / "gutenberg_gb1_verdict.json").read_text())
gb2 = json.loads((ART / "gutenberg_gb2_reader_gain.json").read_text())
am1 = json.loads((ART / "amundsen_am1_verdict.json").read_text())
am1b = json.loads((ART / "amundsen_am1b_verdict.json").read_text())
am3 = json.loads((ART / "amundsen_am3_verdict.json").read_text())
gain = json.loads((ART / "amundsen_reader_gain.json").read_text())

fig, axes = plt.subplots(2, 2, figsize=(figstyle.TEXTWIDTH_IN, 5.8),
                         constrained_layout=True)
axA, axB, axC, axD = axes.ravel()

# --- Panel A: the inversion on the primary object ---------------------------
q = gb1["sites"]["q"]["dnll"]
order = ["haar32", "core32", "specmatched32", "energymatched32"]
labels = ["Haar\n(unmatched)", "avoided\nband", "spectrum-\nmatched", "energy-\nmatched"]
colors = [OI["grey"], OI["blue"], OI["orange"], OI["vermillion"]]
vals = [q[k][0] for k in order]
los = [q[k][0] - q[k][1] for k in order]
his = [q[k][2] - q[k][0] for k in order]
x = np.arange(len(order))
axA.bar(x, vals, color=colors, width=0.62)
axA.errorbar(x, vals, yerr=[los, his], fmt="none", ecolor="0.25", elinewidth=1.1)
axA.set_yscale("log")
axA.set_xticks(x, labels, fontsize=6.4)
axA.set_ylabel(r"deletion cost  $\Delta$NLL (nats)")
ec = gb1["sites"]["q"]["E_over_C"]
core, haar = q["core32"][0], q["haar32"][0]
axA.set_title("A. Primary object, one run: both readings", fontsize=8.2)
axA.set_ylim(haar * 0.35, q["energymatched32"][0] * 4.2)
# the two readings of the SAME object, labelled on the bars they compare
axA.text(1, core * 1.55, f"{core / haar:.0f}× Haar\n(old reading)", ha="center",
         fontsize=6.2, color=OI["blue"], linespacing=1.15)
axA.text(3, q["energymatched32"][0] * 1.35, f"{ec[0]:.2f}× the band\n(matched reading)",
         ha="center", fontsize=6.2, color=OI["vermillion"], fontweight="bold",
         linespacing=1.15)

# --- Panel B: ratios across objects and instruments -------------------------
# Every row is the SAME statistic computed the SAME way: a paired bootstrap ratio of
# per-window costs with a 95% interval, read from its own banked artifact. Values never
# cross the substrate boundary; ratios do (Appendix E's firewall).
r14 = am1["E_over_C"]
rows = [
    ("O1 · 24-FT core\nq site (primary)", gb1["sites"]["q"]["E_over_C"], OI["blue"]),
    ("O1 · 24-FT core\nq+k site", gb1["sites"]["qk"]["E_over_C"], OI["sky"]),
    ("O3 · 14B census core\nq site", [r14["ratio"], r14["lo"], r14["hi"]], OI["green"]),
]
pts = [r[1][0] for r in rows]
lo = [r[1][1] for r in rows]
hi = [r[1][2] for r in rows]
ylab = [r[0] for r in rows]
cols = [r[2] for r in rows]
yy = np.arange(len(pts))[::-1]
axB.errorbar(pts, yy, xerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)],
             fmt="none", ecolor="0.35", elinewidth=1.2, capsize=2.5)
for xi, yi, c in zip(pts, yy, cols):
    axB.plot([xi], [yi], "o", color=c, markersize=5.5)
axB.axvline(1.0, color="0.35", lw=0.9, ls="--")
axB.text(1.08, yy.max() + 0.40, "parity", fontsize=6.0, color="0.35")
axB.set_yticks(yy, ylab, fontsize=6.2)
axB.set_xlabel("energy-matched cost ÷ avoided-band cost")
axB.set_xlim(0.0, max(hi) * 1.12)
axB.set_title("B. Holds across objects and instruments", fontsize=8.2)
axB.set_ylim(-0.75, len(pts) - 0.25)

# --- Panel C: dose ladder (it is read) --------------------------------------
lad = am3["ladder"]
# the band's two edges are the TWO controls (Haar and energy-matched), not two draws of one:
# am3["twins"] holds both and each matches one edge. Labelling it "the twin's band" overstated
# what it is (and understated the result, since the band's lower edge is the Haar arm).
axC.fill_between(lad, am3["twin_band_lo"], am3["twin_band_hi"],
                 color=OI["vermillion"], alpha=0.18,
                 label="band spanned by Haar and\nenergy-matched controls")
axC.plot(lad, am3["dppl_core"], "o-", color=OI["blue"], markersize=4,
         label="avoided subspace")
axC.set_yscale("symlog", linthresh=0.05)
axC.set_xlabel("dose (× matched realized motion)")
axC.set_ylabel(r"$\Delta$ppl")
rho = am3["spearman_magnitude"]["rho"]
p = am3["spearman_magnitude"]["p"]
axC.set_title(f"C. Read, but weakly (O2; ρ={rho:.2f}, p={p:.3f})", fontsize=8.2)
axC.legend(fontsize=6.0, loc="lower right")

# --- Panel D: reader gain by site, two families -----------------------------
sites = ["q_proj", "k_proj", "v_proj", "gate_proj"]
g2b = gain["per_site_median"]
g14 = gb2["qwen14b_median"]
core_g2b = [g2b[s]["core_over_haar"] for s in sites]
core_14b = [g14[s]["core32"] / g14[s]["haar32"] for s in sites]
anti_g2b = [g2b[s]["anti_over_haar"] for s in sites]
w = 0.26
xs = np.arange(len(sites))
axD.bar(xs - w, core_g2b, w, color=OI["blue"], label="avoided band, gemma-2b (O2)")
axD.bar(xs, core_14b, w, color=OI["sky"], label="avoided band, 14B (O3)")
axD.bar(xs + w, anti_g2b, w, color=OI["green"], label="complement, gemma-2b")
axD.axhline(1.0, color="0.35", lw=0.9, ls="--")
axD.text(-0.42, 1.07, "Haar parity", fontsize=5.8, color="0.35", ha="left")
axD.set_xticks(xs, ["q_proj\n(defines\nthe band)", "k_proj", "v_proj",
                    "gate_proj\n(off path)"], fontsize=6.2)
axD.set_ylabel("reader gain ÷ Haar (median)")
axD.set_ylim(0, max(anti_g2b) * 1.42)
axD.set_title("D. Low reader gain, two families", fontsize=8.2)
axD.legend(fontsize=5.8, loc="upper center", ncol=1, framealpha=0.92,
           handlelength=1.3, borderpad=0.4)

figstyle.provenance(
    fig, "gutenberg_gb1_verdict.json · gutenberg_gb2_reader_gain.json · amundsen_am1_verdict.json"
         " · amundsen_am1b_verdict.json · amundsen_am3_verdict.json · amundsen_reader_gain.json")
out = HERE / "figures" / "fig1_inversion.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(f"wrote {out}")
print(f"  A: core {core:.5f} vs ematch {q['energymatched32'][0]:.5f} "
      f"vs haar {haar:.5f} (E/C {ec[0]:.3f}, core/haar {core / haar:.1f}x)")
print(f"  B: ratios {[round(v, 3) for v in pts]}")
print(f"  D: core/haar g2b {[round(v, 3) for v in core_g2b]} | "
      f"14B {[round(v, 3) for v in core_14b]}")
