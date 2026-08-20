#!/usr/bin/env python3
"""VESALIUS figure suite. Every panel: null overlaid, plain-language title,
how-to-read line, provenance footer. PNG for review + PDF for the paper."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CB = {"qwen": "#0072B2", "llama": "#D55E00", "gemma": "#009E73",
      "null": "#999999", "spike": "#CC79A7", "gate": "#0072B2", "o": "#E69F00"}
FOOT = "VESALIUS · freeze 2458f585 · banked actstats.npz (S3 pg-lineage) · 0 GPU"


def foot(ax, tag):
    ax.figure.text(0.005, 0.005, f"{FOOT} · {tag}", fontsize=5.5, color="#555")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cells"); p.add_argument("explore"); p.add_argument("metrics")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.cells)))
    ex = json.load(open(a.explore))
    m = json.load(open(a.metrics))
    for r in rows:
        for c in ("pos0_x_uniform", "depth_frac", "J32", "J32_layer_null_med",
                  "pr_pos0_eff", "top32_share_sum", "top32_share_rest"):
            r[c] = float(r[c])
        r["layer"] = int(r["layer"])

    order = ["gemma-2b", "Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B",
             "Qwen2.5-72B", "Llama-3.1-70B/a"]

    # ---- F1: first-token concentration vs depth, all models
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for g in order:
        sel = sorted([r for r in rows if r["rung"] == g and r["site"] == "gate_proj_in"],
                     key=lambda r: r["layer"])
        c = CB["llama"] if "Llama" in g else (CB["gemma"] if "gemma" in g else CB["qwen"])
        ls = {"Qwen2.5-7B": ":", "Qwen2.5-14B": "-.", "Qwen2.5-32B": "--"}.get(g, "-")
        ax.plot([r["depth_frac"] for r in sel], [r["pos0_x_uniform"] for r in sel],
                color=c, ls=ls, lw=1.6, label=g, alpha=0.9)
    ax.axhline(1.0, color=CB["null"], lw=1.2, ls="--")
    ax.text(0.52, 1.15, "uniform null (no positional concentration)", fontsize=7.5,
            color="#555")
    ax.axhline(20.0, color=CB["spike"], lw=1.0, ls=":")
    ax.text(0.52, 23, "SPIKE stratum bar (20x)", fontsize=7.5, color=CB["spike"])
    ax.set_yscale("log"); ax.set_xlabel("depth fraction (layer / last layer)")
    ax.set_ylabel("first-token energy, x uniform")
    ax.set_title("First-token energy concentrates at the two ENDS of the stack, and only\n"
                 "the two >=70B models clear 20x — both near the input (gate_proj_in)\n"
                 "How to read: one line per model across its full depth; y is log-scale "
                 "multiples of the uniform 1/512 null.",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.5, ncol=2); ax.grid(alpha=0.25)
    foot(ax, "F1 · vesalius_cells.csv")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    for e in ("png", "pdf"):
        fig.savefig(f"{a.out_dir}/F1_depth_profile.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---- F2: Q1 overlap vs its two nulls, by stratum
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    labels, obs, lnull, unull = [], [], [], []
    for key, lab in (("Q1_confirmation_SPIKE", "SPIKE\n(confirmation, n=5)"),
                     ("Q1_confirmation_LOW", "LOW\n(confirmation, n=811)"),
                     ("Q1_discovery_SPIKE", "SPIKE\n(discovery, n=2)")):
        v = m[key]
        labels.append(lab); obs.append(v["median_J"])
        lnull.append(v["median_layer_null"]); unull.append(v["median_uniform_null"])
    x = np.arange(len(labels))
    ax.bar(x - 0.26, obs, 0.25, color=CB["qwen"], label="observed J (k=32)")
    ax.bar(x, lnull, 0.25, color=CB["null"], label="layer-shuffle null (matched)")
    ax.bar(x + 0.26, unull, 0.25, color="#DDD", edgecolor="#999",
           label="uniform null (weak)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("median top-32 Jaccard, position-0 vs rest-of-sequence")
    ax.set_title("At k=32 the position-0 address does not separate from its matched null:\n"
                 "frozen verdict AMBIGUOUS — the object is ~1 coordinate wide, not 32\n"
                 "How to read: a claim needs the blue bar clear of the grey MATCHED null, "
                 "not merely of the weak uniform null.",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.25, axis="y")
    foot(ax, "F2 · vesalius_metrics.json Q1_*")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    for e in ("png", "pdf"):
        fig.savefig(f"{a.out_dir}/F2_overlap_vs_null.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---- F3: the sink hand-off — dominant position-0 coordinate vs depth
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.4), sharey=True)
    for ax, g in zip(axes.ravel(), order):
        s = ex["sinks"][g]
        tr = s["track"]
        cs = sorted({t["coord"] for t in tr},
                    key=lambda c: -sum(1 for t in tr if t["coord"] == c))
        pal = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]
        for i, c in enumerate(cs[:6]):
            pts = [(t["layer"], t["share"]) for t in tr if t["coord"] == c]
            ax.scatter(*zip(*pts), s=11, color=pal[i % 6], label=f"coord {c}")
        ax.axvline(s["handoff_layer"], color="#333", lw=1.0, ls="--")
        ax.set_title(f"{g}  (persistent coord from L{s['handoff_layer']})", fontsize=9)
        ax.set_xlabel("layer"); ax.set_ylim(0, 1.05); ax.grid(alpha=0.22)
        ax.legend(fontsize=6, loc="lower right", ncol=2)
    axes[0, 0].set_ylabel("share of position-0 energy")
    axes[1, 0].set_ylabel("share of position-0 energy")
    fig.suptitle("A handful of coordinates carry the first token across the whole stack, in "
                 "contiguous depth bands with sharp\nswitches between them. The banked "
                 "72B '108x at L1' and Llama '43x at L3' are each the LAST layer of the\n"
                 "first band, immediately before the first switch. Dashed line: first layer "
                 "of the most-persistent coordinate.",
                 fontsize=10, x=0.01, ha="left")
    foot(axes[1, 0], "F3 · vesalius_exploratory.json (EXPLORATORY)")
    fig.tight_layout(rect=[0, 0.02, 1, 0.87])
    for e in ("png", "pdf"):
        fig.savefig(f"{a.out_dir}/F3_sink_handoff.{e}", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---- F4: Q3 concentration recomputed without position 0
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    lo = [r for r in rows if r["pos0_x_uniform"] < 20]
    sp = [r for r in rows if r["pos0_x_uniform"] >= 20]
    ax.scatter([r["top32_share_sum"] for r in lo], [r["top32_share_rest"] for r in lo],
               s=5, alpha=0.3, color=CB["null"], label=f"LOW stratum (n={len(lo)})")
    ax.scatter([r["top32_share_sum"] for r in sp], [r["top32_share_rest"] for r in sp],
               s=52, color=CB["spike"], edgecolor="k", zorder=5,
               label=f"SPIKE stratum (n={len(sp)})")
    for r in sp:
        if abs(r["top32_share_rest"] - r["top32_share_sum"]) > 0.05:
            ax.annotate(r["cell"].replace("|", " "), (r["top32_share_sum"],
                        r["top32_share_rest"]), fontsize=6.5,
                        xytext=(6, -9), textcoords="offset points")
    ax.plot([0, 1], [0, 1], color="k", lw=0.9, ls="--")
    ax.text(0.55, 0.60, "no change when position 0 is removed", fontsize=7.5, rotation=38,
            color="#444")
    ax.set_xlabel("banked top-32 share (all positions)")
    ax.set_ylabel("top-32 share recomputed WITHOUT position 0")
    ax.set_title("Frozen verdict CONTAMINATED: at the spike cells the banked concentration\n"
                 "number is partly the first token — 0.441 -> 0.298 at Qwen2.5-72B L1\n"
                 "How to read: points on the diagonal are unaffected; points below it lose "
                 "concentration once the first token is excluded.",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.25)
    foot(ax, "F4 · vesalius_cells.csv top32_share_rest")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    for e in ("png", "pdf"):
        fig.savefig(f"{a.out_dir}/F4_concentration_without_pos0.{e}", dpi=170,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"[vesalius] 4 figures -> {a.out_dir}")


if __name__ == "__main__":
    main()
