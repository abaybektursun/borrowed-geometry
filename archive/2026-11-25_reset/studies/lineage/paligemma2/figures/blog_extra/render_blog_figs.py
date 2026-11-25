"""Render the two blog figures that have no committed plot (graft ladder, W12 gain/routing).
Numbers are the verified summary values from the conceptual note / W12 prereg; both are
DISCOVERY-grade (n=1). This is plotting, not an experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, os

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, RED, GREY = "#1f77b4", "#d2453c", "#888888"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12.5, "figure.dpi": 130})

# ---- Figure: graft rank ladder (GraftLM) -----------------------------------
fig, ax = plt.subplots(figsize=(6.6, 3.7))
x = np.arange(2); w = 0.38
kl   = [58, 88]     # % of KL (output-distribution) gap closed: rank-8, higher rank
task = [0, 0]       # % of task (RefCOCO acc@0.5) installed
ax.bar(x - w/2, kl,   w, color=BLUE, label="output-distribution (KL) gap closed")
ax.bar(x + w/2, task, w, color=RED,  label="task installed (RefCOCO acc@0.5)")
for xi, v in zip(x - w/2, kl):   ax.text(xi, v+2, f"{v}%", ha="center", fontsize=10, color=BLUE)
for xi, v in zip(x + w/2, task): ax.text(xi, v+2, "0%",   ha="center", fontsize=10, color=RED)
ax.set_xticks(x); ax.set_xticklabels(["rank-8 graft", "higher-rank graft"])
ax.set_ylim(0, 100); ax.set_ylabel("% recovered")
ax.set_title("Matching the outputs is cheap; installing the capability is not")
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.5, -0.02, "GraftLM · low-rank weight graft, base ← adapted · task installed = 0 at every rank · "
         "capability needs a ~full-eff-rank edit in the change-subspace (random subspace fails) · DISCOVERY, n=1",
         ha="center", fontsize=7.2, color=GREY)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_graft_ladder.png"), bbox_inches="tight"); plt.close(fig)

# ---- Figure: gain / routing / out-of-span (W12) ----------------------------
fig, ax = plt.subplots(figsize=(6.6, 3.9))
comps = ["gain\n(diagonal)", "routing\n(off-diagonal)", "out-of-span\n(new directions)"]
enrich = [18.0, 1.37, 1.0]          # enrichment over matched-random null
ax.bar(comps, enrich, color=[BLUE, "#b4541f", GREY], width=0.6)
ax.axhline(1.0, ls="--", lw=1, color=GREY)
ax.text(2.42, 1.05, "null (chance) = 1×", fontsize=8, color=GREY, ha="right")
ax.set_yscale("log"); ax.set_ylim(0.7, 30)
ax.set_ylabel("structure: enrichment over matched-random null  (×, log)")
ax.set_title("Enrichment ≠ energy ≠ function:\nthe most structured component does the least")
notes = ["18× — most structured\n~0.5% of energy\ncausally inert (R_cap 0.30)",
         "1.4× — ~chance\n~50% of in-span energy\ncarries the forgetting (R_cap 0.98)",
         "1× — at the null\nnecessary for the vision install\n(in-span-only recovers 0/300)"]
ymax = [18, 1.37, 1.0]
for i, (n, y) in enumerate(zip(notes, ymax)):
    ax.annotate(n, (i, y), xytext=(i, y*1.18 if i == 0 else y*1.9),
                ha="center", fontsize=7.6, color="#333")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.5, -0.04, "W12 · ΔW in the base model's singular basis (M = UᵀΔWV) vs a dimension-counting "
         "null · frozen pre-registration · DISCOVERY, n=1", ha="center", fontsize=7.2, color=GREY)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_w12_gain_routing.png"), bbox_inches="tight"); plt.close(fig)

print("wrote", os.listdir(OUT))
