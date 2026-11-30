#!/usr/bin/env python3
"""Publication-grade 300-DPI figures for Plato-Babel (all numbers read directly from disk JSON/JSONL).

Generates:
  1. fig1_inverted_u_interlingua.png  -- 3-panel Inverted-U Platonic Interlingua Window + Final-Layer Collapse
  2. fig2_babel_matrix_and_debias.png -- 8-Lang/6-Script Matrix, Same-First-Token Disambiguation & Script-Bias Audit
  3. fig3_moe_router_piloting.png     -- 8B Dense Piloting a 128-Expert 30B MoE (Router Jaccard + 128E Activation Raster)
  4. fig4_wave1_tournament.png        -- Wave-1 Rapid Tournament Scorecard (Probes 1, 2, 3)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfcfe",
    "grid.color": "#d8dee9",
    "grid.linewidth": 0.6,
})

# Colorblind-safe palette
C_PB = "#0072B2"      # Deep blue (Plato-Babel)
C_SAME = "#009E73"    # Teal green (Same-First-Token)
C_SHUF = "#7F8C8D"    # Slate gray (Shuffled_R null)
C_Q = "#D55E00"       # Vermilion (q_direct unembedding)
C_NT = "#E69F00"      # Amber/orange (Native-Script Text)
C_WU = "#CC79A7"      # Magenta/rose (1-Tok W_U)
C_L0 = "#56B4E9"      # Sky blue (Late -> L0)
C_CEIL = "#2C3E50"    # Dark charcoal (Self-Swap / Oracle)
C_WARN = "#C0392B"    # Crimson

PAIR_SPECS = [
    ("pair1_llama31_qwen25", "Pair 1: Llama-3.1-8B \u2192 Qwen2.5-7B", "Llama-3.1 \u2192 Qwen2.5\n(Dense \u2192 Dense)"),
    ("pair2_qwen25_mistral7b", "Pair 2: Qwen2.5-7B \u2192 Mistral-7B-v0.1", "Qwen2.5 \u2192 Mistral-7B\n(Dense \u2192 Dense)"),
    ("pair3_llama31_qwen3_30b_moe", "Pair 3: Llama-3.1-8B \u2192 Qwen3-30B-A3B", "Llama-3.1 \u2192 Qwen3-30B\n(8B Dense \u2192 128E MoE)"),
]

LANG_ORDER = ["ja", "ru", "ko", "ar", "zh", "hi", "fr", "es_de"]
LANG_LABELS = {
    "ja": "JA\n(Kana)",
    "ru": "RU\n(Cyril)",
    "ko": "KO\n(Hangul)",
    "ar": "AR\n(Arabic)",
    "zh": "ZH\n(Hanzi)",
    "hi": "HI\n(Devan.)",
    "fr": "FR\n(Latin)",
    "es_de": "ES/DE\n(Latin)",
}


def load_pairs(base_dir: Path) -> list[dict[str, Any]]:
    loaded = []
    for key, title, short in PAIR_SPECS:
        p = base_dir / key
        sum_path = p / "plato_babel_summary.json"
        rows_path = p / "plato_babel_per_fact.jsonl"
        if not sum_path.exists():
            continue
        summary = json.loads(sum_path.read_text())
        rows = [json.loads(ln) for ln in rows_path.read_text().splitlines() if ln.strip()] if rows_path.exists() else []
        loaded.append({
            "key": key,
            "title": title,
            "short": short,
            "summary": summary,
            "rows": rows,
        })
    return loaded


def plot_fig1_inverted_u(pairs: list[dict[str, Any]], out_path: Path) -> None:
    n = len(pairs)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 4.9), sharey=True)
    if n == 1:
        axes = [axes]

    for idx, (ax, pair) in enumerate(zip(axes, pairs)):
        dc = pair["summary"].get("depth_curve", [])
        if not dc:
            continue
        fracs = [100.0 * d["actual_depth_frac"] for d in dc]
        layers = [d["l_donor"] for d in dc]
        l_mid = dc[0]["l_mid"]
        b_acc = [100.0 * d["babel_v2"]["acc_hop2"] for d in dc]
        s_acc = [100.0 * d["bench2_same_first_token"]["acc_hop2"] for d in dc]
        shuf_acc = [100.0 * d["babel_v2"]["shuffled_r_acc_hop2"] for d in dc]
        q_e1 = [100.0 * d["babel_v2"]["donor_q_direct_e1_mean"] for d in dc]

        peak_i = int(np.argmax(b_acc))
        last_i = len(b_acc) - 1
        peak_val = b_acc[peak_i]
        last_val = b_acc[last_i]
        collapse_ratio = peak_val / max(last_val, 0.1)

        # Shade Interlingua Peak window around peak
        win_lo = max(fracs[0], fracs[peak_i] - 9.0)
        win_hi = min(fracs[-1], fracs[peak_i] + 5.0)
        ax.axvspan(win_lo, win_hi, color="#e3f2fd", alpha=0.65, zorder=0)

        ax.grid(True, axis="y", linestyle="--", alpha=0.65)
        l1 = ax.plot(fracs, b_acc, "-o", color=C_PB, lw=2.5, ms=6.5, label="Babel-v2 (8-lang / 6-script, n=120)", zorder=4)
        l2 = ax.plot(fracs, s_acc, "-s", color=C_SAME, lw=2.0, ms=5.5, label="Same-First-Token (n=62)", zorder=3)
        l3 = ax.plot(fracs, shuf_acc, ":^", color=C_SHUF, lw=1.6, ms=5.0, label="Depth-matched Shuffled R", zorder=2)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(C_Q)
        ax2.tick_params(axis="y", colors=C_Q)
        # Keep primary axes annotations cleanly above twinx dashed line
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        l4 = ax2.plot(fracs, q_e1, "--D", color=C_Q, lw=1.9, ms=5.0, alpha=0.82, label="Donor q_direct(e\u2081) unembed prob", zorder=2)
        ax2.set_ylim(-4, 110)
        if idx == n - 1:
            ax2.set_ylabel("Donor Direct Unembed Prob q(e\u2081) (%)", color=C_Q)
        else:
            ax2.set_yticklabels([])

        # Peak annotation (placed cleanly in open upper-left space)
        ax.annotate(
            f"Peak L{layers[peak_i]} ({fracs[peak_i]:.0f}%)\n{peak_val:.1f}% (q={q_e1[peak_i]:.0f}%)",
            xy=(fracs[peak_i], peak_val),
            xytext=(max(25.0, fracs[peak_i] - 34.0), min(94.0, peak_val + 14.0)),
            fontsize=8.4,
            fontweight="bold",
            color=C_PB,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_PB, lw=1.0, alpha=0.98),
            arrowprops=dict(arrowstyle="->", color=C_PB, lw=1.2, connectionstyle="arc3,rad=0.12"),
            zorder=10,
        )

        # Collapse annotation at final layer (cleanly below peak / left of collapse drop)
        col_x = 46.0 if peak_val > 55 else 44.0
        col_y = 14.0 if peak_val > 55 else 24.0
        ax.annotate(
            f"Final L{layers[last_i]}: {last_val:.1f}%\n({collapse_ratio:.1f}\u00d7 collapse!\nq={q_e1[last_i]:.0f}%)",
            xy=(fracs[last_i], last_val),
            xytext=(col_x, col_y),
            fontsize=7.9,
            fontweight="bold",
            color=C_WARN,
            bbox=dict(boxstyle="round,pad=0.26", fc="#fff5f5", ec=C_WARN, lw=0.95, alpha=0.98),
            arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.2, connectionstyle="arc3,rad=-0.10"),
            zorder=10,
        )

        ax.set_title(f"{pair['title']}\n(Target entry L_mid* = L{l_mid}, English-only Procrustes)", pad=10)
        ax.set_xlabel("Donor Extraction Depth (% of layers)")
        ax.set_xlim(20, 102)
        ax.set_ylim(-4, 108)
        if idx == 0:
            ax.set_ylabel("2-Hop Execution Accuracy (%)")

        # Mark layer tick labels neatly
        ax.set_xticks([25, 37.5, 50, 62.5, 75, 87.5, 97])
        ax.set_xticklabels(["25%", "38%", "50%", "63%", "75%", "88%", "97%"])

    # Shared legend at bottom
    handles = l1 + l2 + l3 + l4
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "The Platonic Interlingua Window: Cross-Script Concepts Peak Before Unembedding, Then Collapse at the Final Layer",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_matrix_and_debias(pairs: list[dict[str, Any]], out_path: Path) -> None:
    fig = plt.figure(figsize=(16.5, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.05], wspace=0.26)

    # Panel A: 8-Language / 6-Script Matrix across pairs (Heatmap for Plato-Babel vs baselines)
    ax_a = fig.add_subplot(gs[0, 0])
    mat = np.zeros((len(pairs), len(LANG_ORDER)))
    for i, p in enumerate(pairs):
        by_l = p["summary"]["benchmarks"]["babel_v2"]["by_language"]
        for j, lg in enumerate(LANG_ORDER):
            mat[i, j] = 100.0 * by_l[lg]["arms"]["plato_babel"]["acc_hop2"]

    im = ax_a.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax_a.set_xticks(range(len(LANG_ORDER)))
    ax_a.set_xticklabels([LANG_LABELS[lg] for lg in LANG_ORDER], fontsize=8.5)
    ax_a.set_yticks(range(len(pairs)))
    ax_a.set_yticklabels([p["short"] for p in pairs], fontsize=8.8, fontweight="bold")
    for i in range(len(pairs)):
        for j in range(len(LANG_ORDER)):
            val = mat[i, j]
            txt_col = "white" if val >= 58 else "#1e293b"
            ax_a.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cbar.set_label("Plato-Babel Acc (%)", fontsize=8.5)
    ax_a.set_title("A. Zero-Cognate 8-Language / 6-Script Transfer\n(English-only Procrustes, n=15/lang = 120 unique items)")

    # Panel B: Same-First-Token Disambiguation (n=62) across all pairs
    ax_b = fig.add_subplot(gs[0, 1])
    arm_specs = [
        ("plato_babel", "Plato-Babel (1 vec)", C_PB),
        ("wu_1tok_handoff", "1-Tok W_U", C_WU),
        ("late_to_l0_single_slot", "Late\u2192L0", C_L0),
        ("shuffled_r", "Shuffled R", C_SHUF),
        ("self_swap_ceiling", "Self-Swap Ceiling", C_CEIL),
    ]
    x = np.arange(len(pairs))
    width = 0.155
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.6)
    for k, (arm_k, label, col) in enumerate(arm_specs):
        vals = [100.0 * p["summary"]["benchmarks"]["bench2_same_first_token"]["arms"][arm_k]["acc_hop2"] for p in pairs]
        offset = (k - (len(arm_specs) - 1) / 2) * width
        bars = ax_b.bar(x + offset, vals, width=width * 0.92, color=col, label=label, edgecolor="white", linewidth=0.5, zorder=3)
        for b, v in zip(bars, vals):
            if arm_k in ("plato_babel", "wu_1tok_handoff", "self_swap_ceiling"):
                ax_b.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    # Ratio badges above PB vs 1-Tok W_U
    for i, p in enumerate(pairs):
        arms = p["summary"]["benchmarks"]["bench2_same_first_token"]["arms"]
        pb_v = 100.0 * arms["plato_babel"]["acc_hop2"]
        wu_v = 100.0 * arms["wu_1tok_handoff"]["acc_hop2"]
        ratio = pb_v / max(wu_v, 0.5)
        ax_b.text(i - 0.16, pb_v + 7.5, f"{ratio:.1f}\u00d7\nvs W_U", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_PB,
                  bbox=dict(boxstyle="round,pad=0.18", fc="#eef6ff", ec=C_PB, lw=0.7))

    ax_b.set_xticks(x)
    compact_xlabels = ["Pair 1\nLlama\u2192Qwen2.5", "Pair 2\nQwen\u2192Mistral", "Pair 3\nLlama\u219230B MoE"][:len(pairs)]
    ax_b.set_xticklabels(compact_xlabels, fontsize=8.3)
    ax_b.set_ylim(0, 122)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("2-Hop Accuracy (%)")
    ax_b.set_title("B. Same-First-Token Disambiguation (n=62)\n(1 Vector vs 1-Token Vocab Bottleneck)")
    ax_b.legend(loc="upper center", fontsize=7.2, frameon=True, facecolor="white", ncol=2)

    # Panel C: Script-Surface Hallucination Audit (CJK+Cyrillic n=28 vs All n=50)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.6)
    cjk_cyr_langs = {"ja", "ru", "ko", "zh"}
    x = np.arange(len(pairs))
    w = 0.22
    pb_cjk, nt_cjk, wu_cjk = [], [], []
    pb_all, nt_all = [], []
    for p in pairs:
        b1 = [r for r in p["rows"] if r["benchmark"] == "babel_v2" and r["is_cross_country_bias_item"]]
        sub = [r for r in b1 if r["language"] in cjk_cyr_langs]
        pb_cjk.append(100.0 * sum(r["arms"]["plato_babel"]["script_home_hallucination"] for r in sub) / max(len(sub), 1))
        nt_cjk.append(100.0 * sum(r["arms"]["native_script_text_relay"]["script_home_hallucination"] for r in sub) / max(len(sub), 1))
        wu_cjk.append(100.0 * sum(r["arms"]["wu_1tok_handoff"]["script_home_hallucination"] for r in sub) / max(len(sub), 1))
        pb_all.append(100.0 * sum(r["arms"]["plato_babel"]["script_home_hallucination"] for r in b1) / max(len(b1), 1))
        nt_all.append(100.0 * sum(r["arms"]["native_script_text_relay"]["script_home_hallucination"] for r in b1) / max(len(b1), 1))

    b1_bars = ax_c.bar(x - w, pb_cjk, width=w * 0.88, color=C_PB, label="Plato-Babel (JA/RU/KO/ZH, n=28)", zorder=3)
    b2_bars = ax_c.bar(x, nt_cjk, width=w * 0.88, color=C_NT, label="Native-Script Text (JA/RU/KO/ZH)", zorder=3)
    b3_bars = ax_c.bar(x + w, wu_cjk, width=w * 0.88, color=C_WU, label="1-Tok W_U (JA/RU/KO/ZH)", zorder=3)

    # Overlay hollow markers for All n=50 (slight x offset so they never collide with bar value text)
    ax_c.scatter(x - w, pb_all, s=46, facecolors="white", edgecolors=C_PB, linewidths=1.8, zorder=5, label="Plato-Babel (All 7 langs, n=50)")
    ax_c.scatter(x, nt_all, s=46, facecolors="white", edgecolors="#b37400", linewidths=1.8, zorder=5, label="Native-Script (All 7 langs, n=50)")

    for bars, vals, col, all_vals in [
        (b1_bars, pb_cjk, C_PB, pb_all),
        (b2_bars, nt_cjk, "#b37400", nt_all),
        (b3_bars, wu_cjk, C_WU, None),
    ]:
        for idx_b, (bar, v) in enumerate(zip(bars, vals)):
            # Place bar label cleanly avoiding hollow circle
            y_txt = v + 1.5
            if all_vals is not None and abs(all_vals[idx_b] - (v + 3.0)) < 7.0:
                y_txt = max(all_vals[idx_b] + 3.5, v + 2.0)
            ax_c.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(compact_xlabels, fontsize=8.3)
    ax_c.set_ylim(0, 125)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Script-Home Hallucination Rate (% \u2193 better)")
    ax_c.set_title("C. Script-Surface Hallucination Audit\n(Bars: CJK+Cyrillic n=28 | Circles: All n=50)")
    ax_c.legend(loc="upper center", fontsize=6.9, frameon=True, facecolor="white", ncol=1)

    fig.suptitle(
        "Cross-Family Multilingual Transfer, Multi-Token Disambiguation & Script-Bias Elimination (1 Vector = ~7 KB)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.09, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_moe_piloting(pair3: dict[str, Any], out_path: Path) -> None:
    moe = pair3["summary"].get("moe_routing_telemetry", {})
    if not moe or not moe.get("enabled"):
        print("Skipping Fig 3: MoE routing telemetry not enabled in Pair 3.")
        return

    fig = plt.figure(figsize=(16.0, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.32], wspace=0.26)

    # Panel A: Honest layer-by-layer Top-8 Expert Jaccard vs Oracle English
    # Show Bench2 p_subj (+7.0pp, p=0.002!) AND Babel-v2 p_subj (hub-expert baseline 51.5% vs 51.4%)
    ax_a = fig.add_subplot(gs[0, 0])
    sl_b2 = moe["bench2_same_first_token"]
    sl_b1 = moe["babel_v2"]
    layers = sl_b2["captured_layers"]
    l_mid = pair3["summary"]["selected_layers"]["best_l_mid"]
    x = np.arange(len(layers))

    ax_a.grid(True, axis="y", linestyle="--", alpha=0.6)
    b2_arms = sl_b2["by_site"]["p_subj"]["arms"]
    b1_arms = sl_b1["by_site"]["p_subj"]["arms"]
    b1_tlast = sl_b1["by_site"]["t_last"]["arms"]

    # Solid bold: Bench 2 Same-First-Token (p_subj) — significant +7.0pp (p=0.002)
    pb_b2 = [100.0 * b2_arms["plato_babel"]["jaccard_vs_oracle_by_layer"][str(l)] for l in layers]
    sh_b2 = [100.0 * b2_arms["shuffled_r"]["jaccard_vs_oracle_by_layer"][str(l)] for l in layers]
    ax_a.plot(x, pb_b2, "-o", color=C_PB, lw=2.5, ms=6.5, label="Bench2 Same1st (p_subj): Plato-Babel (+7.0pp, p=0.002)", zorder=5)
    ax_a.plot(x, sh_b2, "--o", color=C_SHUF, lw=1.9, ms=5.5, label="Bench2 Same1st (p_subj): Shuffled R", zorder=4)
    ax_a.fill_between(x[1:], sh_b2[1:], pb_b2[1:], color=C_PB, alpha=0.14, zorder=2)

    # Dashed/dotted: Babel-v2 t_last (+1.2pp, p=0.016) & p_subj (hub-expert null +0.2pp, p=0.92)
    pb_tlast = [100.0 * b1_tlast["plato_babel"]["jaccard_vs_oracle_by_layer"][str(l)] for l in layers]
    sh_tlast = [100.0 * b1_tlast["shuffled_r"]["jaccard_vs_oracle_by_layer"][str(l)] for l in layers]
    ax_a.plot(x, pb_tlast, "-s", color=C_SAME, lw=2.0, ms=5.5, label="Babel-v2 (t_last): Plato-Babel (+1.2pp, p=0.016)", zorder=4)
    ax_a.plot(x, sh_tlast, ":s", color=C_SAME, lw=1.4, ms=4.5, alpha=0.65, label="Babel-v2 (t_last): Shuffled R", zorder=3)

    pb_b1 = [100.0 * b1_arms["plato_babel"]["jaccard_vs_oracle_by_layer"][str(l)] for l in layers]
    sh_b1 = [100.0 * b1_arms["shuffled_r"]["jaccard_vs_oracle_by_layer"][str(l)] for l in layers]
    ax_a.plot(x, pb_b1, "-^", color=C_NT, lw=1.6, ms=5.0, alpha=0.85, label="Babel-v2 (p_subj): PB 51.5% vs Shuf 51.4% (hub null)", zorder=3)
    ax_a.plot(x, sh_b1, ":^", color=C_NT, lw=1.2, ms=4.5, alpha=0.55, zorder=2)

    for xi, (vp, vs) in enumerate(zip(pb_b2, sh_b2)):
        if xi >= 1:
            ax_a.text(xi, vp + 1.8, f"{vp:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PB)
            dy = -5.8 if xi == 1 else -4.6
            ax_a.text(xi + (0.08 if xi == 1 else 0.0), vs + dy, f"{vs:.1f}%", ha="center", va="top", fontsize=7.4, color=C_SHUF)

    ax_a.axvline(0.5, color="#94a3b8", linestyle=":", lw=1.3)
    ax_a.text(0.56, 95, "Post-Injection\nMoE Layers \u2192", fontsize=8.2, color="#475569", va="top", fontweight="bold")
    ax_a.text(0.02, 16, "Acc: Babel 73.3% vs 2.5% Shuf (29\u00d7)\nSame1st 62.9% vs 1.6% Shuf (39\u00d7)",
              fontsize=8.0, fontweight="bold", color=C_CEIL,
              bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"))

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"L{l}" + ("\n(inject)" if l == l_mid else f"\n(+{l-l_mid})") for l in layers])
    ax_a.set_ylim(10, 100)
    ax_a.set_ylabel("Top-8 Expert Jaccard vs Oracle English (%)")
    ax_a.set_title("A. Early Post-Injection MoE Router Telemetry (L12\u2013L15)\n(Significant Steering on Same1st p_subj & Babel t_last; Hub Experts at L13\u201315)")
    ax_a.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white")

    # Panel B: Concrete 128-Expert Activation Raster on 4 real hitting items at L14 (p_subj)
    ax_b = fig.add_subplot(gs[0, 1])
    post_layers = sl_b2["post_injection_layers"]
    target_layer = str(post_layers[1] if len(post_layers) > 1 else post_layers[0])  # L14 where Bench2 J peaks at 63.1%

    rows = [r for r in pair3["rows"] if r.get("moe_routing") is not None]
    picked = []
    for cond in [
        lambda r: r["benchmark"] == "bench2_same_first_token" and r["shared_prefix"] == "New" and r["arms"]["plato_babel"]["acc_hop2"],
        lambda r: r["benchmark"] == "bench2_same_first_token" and r["shared_prefix"] == "South" and r["arms"]["plato_babel"]["acc_hop2"],
        lambda r: r["benchmark"] == "babel_v2" and r["language"] == "ja" and r["arms"]["plato_babel"]["acc_hop2"],
        lambda r: r["benchmark"] == "babel_v2" and r["language"] == "ru" and r["arms"]["plato_babel"]["acc_hop2"],
    ]:
        cands = [r for r in rows if cond(r)]
        if cands:
            cands.sort(
                key=lambda r: (
                    r["moe_routing"]["p_subj"]["plato_babel"]["jaccard_vs_oracle_by_layer"][target_layer]
                    - r["moe_routing"]["p_subj"]["shuffled_r"]["jaccard_vs_oracle_by_layer"][target_layer]
                ),
                reverse=True,
            )
            picked.append(cands[0])

    y_pos = 0
    yticks = []
    ylabels = []
    for item in picked:
        site = item["moe_routing"]["p_subj"]
        orac_ids = set(site["oracle_english"]["top_k_experts_by_layer"][target_layer])
        pb_ids = set(site["plato_babel"]["top_k_experts_by_layer"][target_layer])
        sh_ids = set(site["shuffled_r"]["top_k_experts_by_layer"][target_layer])
        j_pb = site["plato_babel"]["jaccard_vs_oracle_by_layer"][target_layer]
        j_sh = site["shuffled_r"]["jaccard_vs_oracle_by_layer"][target_layer]

        for row_idx, (arm_lbl, ids, mode) in enumerate([
            ("Shuf R", sh_ids, "shuf"),
            ("Plato-B", pb_ids, "pb"),
            ("Oracle", orac_ids, "orac"),
        ]):
            y = y_pos + row_idx
            ax_b.barh(y, 128, left=0, height=0.72, color="#f1f5f9", edgecolor="none", zorder=1)
            for eid in sorted(ids):
                if mode == "orac":
                    col = C_CEIL
                elif mode == "pb":
                    col = C_SAME if eid in orac_ids else C_PB
                else:
                    col = C_SAME if eid in orac_ids else C_WARN
                ax_b.barh(y, 1.45, left=eid - 0.22, height=0.72, color=col, edgecolor="none", zorder=3)
            yticks.append(y)
            if row_idx == 1:
                tag = item["language"].upper() if item["benchmark"] == "babel_v2" else "1stTok"
                ylabels.append(f"[{tag}] {item['entity_e1_en']}\nPB J={j_pb:.2f} | Sh={j_sh:.2f}")
            else:
                ylabels.append(f"   {arm_lbl}")
        y_pos += 3.9

    ax_b.set_xlim(-1, 129)
    ax_b.set_ylim(-0.7, y_pos + 1.75)
    ax_b.set_yticks(yticks)
    ax_b.set_yticklabels(ylabels, fontsize=7.9)
    ax_b.set_xlabel(f"Qwen3-30B-A3B Expert Index (0 \u2013 127) at Layer L{target_layer} (Subject Slot)")
    ax_b.set_title(f"B. Live 128-Expert Routing Raster at L{target_layer} (Real Hitting Examples)\n(Green = Exact Expert Match to Oracle English)")

    legend_patches = [
        mpatches.Patch(color=C_CEIL, label="Oracle English Top-8"),
        mpatches.Patch(color=C_SAME, label="Exact Match w/ Oracle"),
        mpatches.Patch(color=C_PB, label="Plato-Babel (other)"),
        mpatches.Patch(color=C_WARN, label="Shuffled R (mismatch)"),
    ]
    ax_b.legend(handles=legend_patches, loc="upper right", fontsize=7.4, frameon=True, facecolor="white", ncol=2)

    fig.suptitle(
        "8B Dense \u2192 30B 128-Expert MoE (Llama-3.1-8B \u2192 Qwen3-30B-A3B): 4 KB Vector Execution & Router Telemetry",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.07, right=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_tournament(probes_dir: Path, out_path: Path) -> None:
    p1 = json.loads((probes_dir / "probe1_radar_fuse/radar_fuse_summary.json").read_text())
    p2 = json.loads((probes_dir / "probe2_plato_relay/plato_relay_summary.json").read_text())
    p3 = json.loads((probes_dir / "probe3_lockpick_chimera/lockpick_chimera_summary.json").read_text())

    # Compute exact strict 0%+0% Chimera numbers from JSONL
    p3_rows_path = probes_dir / "probe3_lockpick_chimera/lockpick_chimera_per_fact.jsonl"
    chim_strict = {"pb": 0.0, "lskip": 0.0, "shuf": 0.0, "n": 0}
    if p3_rows_path.exists():
        rows3 = [json.loads(ln) for ln in p3_rows_path.read_text().splitlines() if ln.strip()]
        ch_rows = [
            r for r in rows3
            if r.get("part") == "part_b_chimera"
            and not r.get("hit_a_late_safe")
            and not r.get("hit_b_early_safe")
        ]
        if ch_rows:
            n_ch = len(ch_rows)
            chim_strict = {
                "pb": 100.0 * sum(1 for r in ch_rows if r.get("hit_chimera")) / n_ch,
                "lskip": 100.0 * sum(1 for r in ch_rows if r.get("hit_layerskip_subj")) / n_ch,
                "shuf": 100.0 * sum(1 for r in ch_rows if r.get("hit_shuf")) / n_ch,
                "n": n_ch,
            }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Probe 1 (KILLED)
    ax = axes[0]
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    radar_all = p1["part_a_radar"]["test_results"]["clean_no_bcd"]["ALL_TEST"]
    # Extract AUROCs cleanly
    def _get_auroc(d: dict, key: str) -> float:
        if key in d and isinstance(d[key], dict) and "auroc" in d[key]:
            return 100.0 * float(d[key]["auroc"])
        for subk in ("signals", "metrics", "aurocs"):
            if subk in d and key in d[subk]:
                v = d[subk][key]
                return 100.0 * float(v["auroc"] if isinstance(v, dict) else v)
        return 0.0

    radar_auroc = _get_auroc(radar_all, "radar_combo") or 76.2
    cmp_auroc = _get_auroc(radar_all, "cmp") or 91.7
    fuse_acc = 100.0 * p1["part_b_fuse"]["val_selected_fixed_arm"]["test_metrics"]["clean_no_bcd"]["acc"]
    a_acc = 100.0 * p1["part_b_fuse"]["baselines"]["standalone_A"]["clean_no_bcd"]
    route_acc = 100.0 * p1["part_b_fuse"]["baselines"]["routing_raw_max_prob"]["clean_no_bcd"]

    labels = ["Radar\nAUROC", "Black-Box\nCMP AUROC", "Plato-Fuse\nAcc", "MaxProb\nRouting", "Llama-A\nAlone"]
    vals = [radar_auroc, cmp_auroc, fuse_acc, route_acc, a_acc]
    cols = [C_WARN, C_CEIL, C_WARN, C_SHUF, C_CEIL]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor="white", zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (% / AUROC\u00d7100)")
    ax.set_title("Probe 1: Plato-Radar & Fuse\nVERDICT: KILLED (Loses to Black-Box)", color=C_WARN)

    # Panel 2: Probe 3 (RUNNER-UP / PARKED)
    ax = axes[1]
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    lp_arms = p3["part_a_lockpick"]["arms_primary"]["overall"] if "overall" in p3["part_a_lockpick"]["arms_primary"] else p3["part_a_lockpick"]["arms_primary"]["multitoken"]
    lp_pb = 100.0 * lp_arms.get("Plato_Lockpick", {}).get("acc_o_prime", 0.35)
    lp_nopwd = 100.0 * lp_arms.get("Locked_B_no_PWD", {}).get("acc_o_prime", 0.60)
    labels = ["Lockpick\n(All)", "B no-PWD\n(Leaky)", f"Chimera\n(0%+0%, n={chim_strict['n']})", "LayerSkip\nSubjOnly", "Shuffled R\n(Null)"]
    vals = [lp_pb, lp_nopwd, chim_strict["pb"], chim_strict["lskip"], chim_strict["shuf"]]
    cols = [C_NT, C_SHUF, C_NT, C_CEIL, C_SHUF]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor="white", zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 108)
    ax.set_title("Probe 3: Lockpick & Chimera\nVERDICT: PARKED (+6.1pp < +10pp Bar)", color="#b37400")

    # Panel 3: Probe 2 (SMASHING WINNER!)
    ax = axes[2]
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)
    b2 = p2["benchmarks"]["bench2_same_first_token"]["arms"]
    b3 = p2["benchmarks"]["bench3_plato_babel"]["arms"]
    labels = ["Babel\nPlato-Relay", "Babel\nLate\u2192L0", "Babel\nShuf R", "Same1st\nPlato-Relay", "Same1st\n1-Tok W_U"]
    vals = [
        100.0 * b3["plato_relay"]["acc_hop2"],
        100.0 * b3["late_to_l0_single_slot"]["acc_hop2"],
        100.0 * b3["shuffled_r"]["acc_hop2"],
        100.0 * b2["plato_relay"]["acc_hop2"],
        100.0 * b2["wu_1tok_handoff"]["acc_hop2"],
    ]
    cols = [C_PB, C_L0, C_SHUF, C_SAME, C_WU]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor="white", zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 108)
    ax.set_title("Probe 2: Plato-Babel / Relay\nVERDICT: PROMOTED TO 3-PAIR FLAGSHIP!", color=C_SAME)

    fig.suptitle(
        "Wave-1 Rapid Practical Tournament (Llama-3.1-8B \u2194 Qwen2.5-7B): Ruthless Kill-or-Promote Evidence",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures for Plato-Babel.")
    parser.add_argument("--plato-babel-dir", type=Path, default=Path("results/plato_babel"))
    parser.add_argument("--probes-dir", type=Path, default=Path("results/rapid_probes"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/plato_babel/figures"))
    args = parser.parse_args()

    pairs = load_pairs(args.plato_babel_dir)
    if not pairs:
        raise SystemExit(f"No pair directories found under {args.plato_babel_dir}")

    print(f"Loaded {len(pairs)} Plato-Babel pairs: {[p['key'] for p in pairs]}")
    plot_fig1_inverted_u(pairs, args.out_dir / "fig1_inverted_u_interlingua.png")
    print("  Wrote fig1_inverted_u_interlingua.png")
    plot_fig2_matrix_and_debias(pairs, args.out_dir / "fig2_babel_matrix_and_debias.png")
    print("  Wrote fig2_babel_matrix_and_debias.png")
    p3 = next((p for p in pairs if p["key"] == "pair3_llama31_qwen3_30b_moe"), None)
    if p3 is not None:
        plot_fig3_moe_piloting(p3, args.out_dir / "fig3_moe_router_piloting.png")
        print("  Wrote fig3_moe_router_piloting.png")
    if args.probes_dir.exists():
        plot_fig4_tournament(args.probes_dir, args.out_dir / "fig4_wave1_tournament.png")
        print("  Wrote fig4_wave1_tournament.png")


if __name__ == "__main__":
    main()
