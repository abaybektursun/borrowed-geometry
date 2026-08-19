#!/usr/bin/env python3
"""Figures for 'High Energy, Low Gain' — regenerated from banked AMUNDSEN artifacts.

Every number is read from the machine-readable verdict JSONs; nothing is typed in.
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

figstyle.apply()

am1b = json.loads((ART / "amundsen_am1b_verdict.json").read_text())
am3 = json.loads((ART / "amundsen_am3_verdict.json").read_text())
gain = json.loads((ART / "amundsen_reader_gain.json").read_text())

fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3, figsize=(figstyle.TEXTWIDTH_IN, 2.5), constrained_layout=True
)

# --- Panel A: deletion cost per arm (the inversion) -------------------------
order = ["haar32", "core32", "specmatched32", "energymatched32", "magmatched32"]
labels = ["Haar", "avoided", "spectrum-m.", "energy-m.", "magnitude-m."]
colors = [OI["grey"], OI["blue"], OI["orange"], OI["vermillion"], OI["purple"]]
arms = am1b["arms"]
vals = [arms[k]["dppl"] for k in order]
los = [arms[k]["dppl"] - arms[k]["lo"] for k in order]
his = [arms[k]["hi"] - arms[k]["dppl"] for k in order]
x = range(len(order))
ax1.bar(x, vals, color=colors, width=0.62)
ax1.errorbar(x, vals, yerr=[los, his], fmt="none", ecolor="0.25", elinewidth=1.1)
ax1.set_yscale("log")
ax1.set_xticks(list(x), labels, fontsize=6.6, rotation=28, ha="right")
ax1.set_ylabel(r"deletion cost  $\Delta$NLL (nats)")
ax1.set_title("A. Cheapest in its energy class", fontsize=8.5)
r = am1b["S_over_C"]["ratio"]
ax1.annotate(f"{r:.1f}×", xy=(2, arms['specmatched32']['dppl']),
             xytext=(1.55, arms['specmatched32']['dppl'] * 1.7),
             fontsize=8, color=OI["vermillion"], fontweight="bold")

# --- Panel B: dose ladder (it is read) ---------------------------------------
lad = am3["ladder"]
ax2.fill_between(lad, am3["twin_band_lo"], am3["twin_band_hi"],
                 color=OI["vermillion"], alpha=0.18, label="energy-matched twin band")
ax2.plot(lad, am3["dppl_core"], "o-", color=OI["blue"], markersize=4,
         label="avoided subspace")
ax2.set_yscale("symlog", linthresh=0.05)
ax2.set_xlabel("dose (× matched realized motion)")
ax2.set_ylabel(r"$\Delta$ppl")
rho = am3["spearman_magnitude"]["rho"]
p = am3["spearman_magnitude"]["p"]
ax2.set_title(f"B. Read, but weakly (ρ={rho:.2f}, p={p:.3f})", fontsize=8.5)
ax2.legend(fontsize=6.2, loc="lower right")

# --- Panel C: reader gain per bank (the anatomy) -----------------------------
gm = gain["per_site_median"]["q_proj"]
banks = [("bottom-σ", gain["median"]["gain_bottomsigma32"], OI["grey"]),
         ("avoided", gm["core"], OI["blue"]),
         ("Haar", gm["haar"], OI["grey"]),
         ("anti (written)", gm["anti"], OI["green"]),
         ("top-σ", gain["median"]["gain_topsigma32"], OI["sky"])]
xb = range(len(banks))
ax3.bar(xb, [b[1] for b in banks], color=[b[2] for b in banks], width=0.62)
ax3.set_yscale("log")
ax3.set_xticks(list(xb), [b[0] for b in banks], fontsize=6.6, rotation=28, ha="right")
ax3.set_ylabel("reader gain (q_proj, median)")
ax3.axhline(gm["haar"], color="0.4", lw=0.8, ls="--")
ax3.set_title(f"C. Low reader gain ({gm['core_over_haar']:.2f}× Haar)", fontsize=8.5)

figstyle.provenance(
    fig, "amundsen_am1b_verdict.json · amundsen_am3_verdict.json · amundsen_reader_gain.json")
out = HERE / "figures" / "fig1_inversion.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(f"wrote {out}")
