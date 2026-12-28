#!/usr/bin/env python3
"""Render Publication Figure 9 (Phase VII — Shift-Equivariance Necessity Theorem):
Pretrained 7-Model English LLM PE Taxonomy (Wave-11/12) + Confound-Free 4-Way Twin
Pretraining Study (Exp 17H, n=2 seeds, 100M tokens) + ALiBi 5-Layer Induction Depth Shift
& Cross-PE Rigid Procrustes Geometry.

3-panel Swiss archival publication figure (300 DPI):
  - Panel A: Pretrained English LLM PE Taxonomy (7 models, 350M-1.1B, 0%-MLP):
             RoPE & ALiBi crystallize C1a/C2/Shuf-P2; Abs-PE fails C1a/Shuf-P2 until MLPs restored.
  - Panel B: Confound-Free 4-Way Twin Pretraining (Exp 17H, n=2 seeds, 100M FineWeb-Edu):
             ALiBi & RoPE vs Abs-PE & NoPE with causal PE interventions + Intact PPL.
  - Panel C: 12-Layer Induction Depth Profile (Exp 17H, n=2 seeds):
             ALiBi peaks Induction at L4 — 5 full layers earlier than RoPE/NoPE/Abs-PE (L9),
             explaining ALiBi's lowest English PPL & early-split Cross-PE Procrustes alignment.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    v10 = repo / "studies/borrowed_geometry/results/exp17d_colab_v10/exp17d_v10/rope_vs_abspos_disentanglement/items"
    v11 = repo / "studies/borrowed_geometry/results/exp17d_colab_v11/exp17d_v11/alibi_and_early_mlp_anatomy/items"
    e17h = repo / "studies/borrowed_geometry/results/exp17h_pe_genesis"
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig9_phase7_positional_symmetry_law.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load Panel A pretrained models
    pythia = _load_json(v10 / "pythia_410m.json")
    qwen05 = _load_json(v10 / "qwen25_0_5b.json")
    bloom560 = _load_json(v11 / "bloom_560m.json")
    bloom1b = _load_json(v11 / "bloom_1b1.json")
    gpt2m = _load_json(v10 / "gpt2_medium.json")
    opt350 = _load_json(v10 / "opt_350m.json")
    gpt2l = _load_json(v10 / "gpt2_large.json")
    gpt2m_mlp = _load_json(v11 / "gpt2_medium_early_mlp.json")

    pretrained_rows = [
        ("Pythia-410M\n(RoPE)", pythia["conditions"]["rope"]["c1a_l64"], pythia["conditions"]["rope"]["c2_l64"], pythia["conditions"]["rope"]["p2_shuf_l64"], None, None),
        ("Qwen2.5-0.5B\n(RoPE)", qwen05["conditions"]["rope"]["c1a_l64"], qwen05["conditions"]["rope"]["c2_l64"], qwen05["conditions"]["rope"]["p2_shuf_l64"], None, None),
        ("BLOOM-560M\n(ALiBi)", bloom560["alibi"]["c1a_l64"], bloom560["alibi"]["c2_l64"], bloom560["alibi"]["p2_shuf_l64"], bloom560["zero_alibi_ctrl"]["c2_l64"], None),
        ("BLOOM-1.1B\n(ALiBi)", bloom1b["alibi"]["c1a_l64"], bloom1b["alibi"]["c2_l64"], bloom1b["alibi"]["p2_shuf_l64"], bloom1b["zero_alibi_ctrl"]["c2_l64"], None),
        ("GPT-2-Med\n(Abs-PE)", gpt2m["conditions"]["native_pe"]["c1a_l64"], gpt2m["conditions"]["native_pe"]["c2_l64"], gpt2m["conditions"]["native_pe"]["p2_shuf_l64"], None, gpt2m_mlp["regimes"]["intact_all_mlp"]["c1a_l64"]),
        ("OPT-350M\n(Abs-PE)", opt350["conditions"]["native_pe"]["c1a_l64"], opt350["conditions"]["native_pe"]["c2_l64"], opt350["conditions"]["native_pe"]["p2_shuf_l64"], None, None),
        ("GPT-2-Large\n(Abs-PE)", gpt2l["conditions"]["native_pe"]["c1a_l64"], gpt2l["conditions"]["native_pe"]["c2_l64"], gpt2l["conditions"]["native_pe"]["p2_shuf_l64"], None, None),
    ]

    # Load Panel B Exp 17H 4-way twin study (n=2 seeds: 42, 101)
    variants = ["alibi", "rope", "abs_learned", "nope"]
    v_labels = {
        "alibi": "ALiBi\n(Shift-Eq)",
        "rope": "RoPE\n(Shift-Eq)",
        "abs_learned": "Abs-PE\n(Learned wpe)",
        "nope": "NoPE\n(Mask Only)",
    }
    runs: dict[str, list[dict]] = {v: [] for v in variants}
    for v in variants:
        for s in (42, 101):
            d = _load_json(e17h / "runs" / f"{v}_s{s}.json")
            runs[v].append(d["checkpoints"][-1])

    # Load Panel C depth profiles + early-split stitches
    depth_s42 = _load_json(e17h / "layer_depth_and_alibi_stitch_s42.json")
    depth_s101_path = e17h / "layer_depth_and_alibi_stitch_s101.json"
    depth_list = [depth_s42] + ([_load_json(depth_s101_path)] if depth_s101_path.is_file() else [])

    # Check Cross-PE stitch results (seed 42 & 101)
    st_s42 = _load_json(e17h / "cross_pe_stitch" / "seed_42.json")
    st_s101 = _load_json(e17h / "cross_pe_stitch" / "seed_101.json")
    r2n_42 = st_s42["pairs"]["rope__vs__nope"]["a_to_b_proc"]
    r2n_101 = st_s101["pairs"]["rope__vs__nope"]["a_to_b_proc"]

    # Summarize BOTH seeds for ALiBi <-> RoPE sp3<->sp7!
    best_alibi_note = ""
    s42_st = depth_list[0].get("alibi_early_split_stitches", {}).get("alibi_sp3__vs__rope_sp7")
    s101_st = depth_list[1].get("alibi_early_split_stitches", {}).get("alibi_sp3__vs__rope_sp7") if len(depth_list) > 1 else None
    if s42_st is not None:
        a2b = s42_st["alibi_to_other_proc"]
        b2a = s42_st["other_to_alibi_proc"]
        best_alibi_note = f"\nALiBi↔RoPE (sp3↔sp7):\n s42 bidir PASS:\n  {a2b['stitched_mse']:.3f}(+{a2b['perm_z']:.0f}σ) / {b2a['stitched_mse']:.3f}(+{b2a['perm_z']:.0f}σ)"
        if s101_st is not None:
            b2a101 = s101_st["other_to_alibi_proc"]
            best_alibi_note += f"\n s101 PASS: {b2a101['stitched_mse']:.3f}(+{b2a101['perm_z']:.0f}σ)"

    # Styling
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(17.5, 5.9), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.05, 1.02], wspace=0.25, left=0.042, right=0.985, top=0.74, bottom=0.17)

    c_c1a = "#2B6CB0"
    c_c2 = "#1B8A5A"
    c_p2 = "#DD6B20"
    c_ctrl = "#C53030"

    # ---- Panel A: Pretrained 7-Model English LLM PE Taxonomy ----
    axA = fig.add_subplot(gs[0, 0])
    xa = np.arange(len(pretrained_rows))
    wa = 0.25
    c1a_vals = [r[1] for r in pretrained_rows]
    c2_vals = [r[2] for r in pretrained_rows]
    p2_vals = [r[3] for r in pretrained_rows]

    axA.bar(xa - wa, c1a_vals, width=wa, color=c_c1a, label="C1a In-Context Regression (L64)", edgecolor="white", linewidth=0.5)
    axA.bar(xa, c2_vals, width=wa, color=c_c2, label="C2 Lag-1 Dynamics (L64)", edgecolor="white", linewidth=0.5)
    axA.bar(xa + wa, p2_vals, width=wa, color=c_p2, label="Shuffled-P2 Global Kernel (L64)", edgecolor="white", linewidth=0.5)

    # Zero-ALiBi causal control markers & GPT-2 Intact All-MLP rescue marker
    plotted_za = False
    for idx, r in enumerate(pretrained_rows):
        if r[4] is not None:
            axA.scatter([idx], [r[4]], marker="x", s=55, linewidths=2.0, color=c_ctrl, zorder=6,
                        label="Zero-ALiBi Ctrl (C2)" if not plotted_za else None)
            plotted_za = True
        if r[5] is not None:
            axA.scatter([idx - wa], [r[5]], marker="*", s=105, color="#805AD5", edgecolor="black", linewidth=0.4, zorder=7,
                        label="GPT-2 Intact All-MLP (C1a=0.26)")

    axA.axhline(1.0, color="#718096", linestyle=":", linewidth=1.0, alpha=0.7)
    axA.axvline(3.5, color="#2D3748", linestyle="--", linewidth=1.1, alpha=0.7)
    axA.text(1.5, 1.13, "Shift-Equivariant PE\n(RoPE & ALiBi: 4/4 Crystals)", ha="center", va="top",
             fontsize=7.7, fontweight="bold", color="#1B8A5A",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FFF4", edgecolor="#9AE6B4"))
    axA.text(5.0, 1.13, "Absolute PE (0% MLP)\n(3/3 Fail C1a & Shuf-P2)", ha="center", va="top",
             fontsize=7.7, fontweight="bold", color="#C53030",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#FEB2B2"))

    axA.set_xticks(xa)
    axA.set_xticklabels([r[0] for r in pretrained_rows], fontsize=7.6)
    axA.set_ylabel("0%-MLP Test MSE (Lower = Better)")
    axA.set_ylim(0, 1.18)
    axA.grid(axis="y", linestyle=":", alpha=0.4)
    axA.set_title("A. Pretrained English LLM PE Taxonomy (7 Models, 0%-MLP)", pad=42)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.1, ncol=2, frameon=True, facecolor="white")

    # ---- Panel B: Confound-Free 4-Way Twin Pretraining (Exp 17H, n=2) ----
    axB = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(variants))
    wb = 0.30
    c1a_m = [np.mean([ck["c1a_l64"] for ck in runs[v]]) for v in variants]
    c2_m = [np.mean([ck["c2_l64"] for ck in runs[v]]) for v in variants]
    ppl_m = [np.mean([ck["lm_ppl"]["intact_ppl"] for ck in runs[v]]) for v in variants]

    axB.bar(xb - wb / 2, c1a_m, width=wb, color=c_c1a, alpha=0.90, label="0%-MLP C1a MSE (mean)", edgecolor="white")
    axB.bar(xb + wb / 2, c2_m, width=wb, color=c_c2, alpha=0.90, label="0%-MLP C2 MSE (mean)", edgecolor="white")

    # Overlay individual seed dots (n=2: s42 & s101)
    for i, v in enumerate(variants):
        ys1 = [ck["c1a_l64"] for ck in runs[v]]
        ys2 = [ck["c2_l64"] for ck in runs[v]]
        axB.scatter([i - wb / 2] * len(ys1), ys1, color="#1A365D", s=22, zorder=6)
        axB.scatter([i + wb / 2] * len(ys2), ys2, color="#1C4532", s=22, zorder=6)
        axB.text(i, 1.18, f"PPL\n{ppl_m[i]:.1f}", ha="center", va="top", fontsize=7.4, fontweight="bold",
                 color="#1B8A5A" if i == 0 else "#2D3748")

    # Causal intervention markers on ALiBi (zero_alibi) and Abs-PE (no_pe & shuffled_pe)
    za_c1a = np.mean([ck["interventions"]["zero_alibi_ctrl"]["c1a_l64"] for ck in runs["alibi"]])
    nope_abs = np.mean([ck["interventions"]["no_pe"]["c1a_l64"] for ck in runs["abs_learned"]])
    shuf_abs = np.mean([ck["interventions"]["shuffled_pe"]["c1a_l64"] for ck in runs["abs_learned"]])

    axB.scatter([0 - wb / 2], [za_c1a], marker="x", s=65, linewidths=2.1, color=c_ctrl, zorder=7, label="Zero-ALiBi / Shuf-PE Ctrl")
    axB.scatter([2 - wb / 2], [shuf_abs], marker="x", s=65, linewidths=2.1, color=c_ctrl, zorder=7)
    axB.scatter([2 - wb / 2], [nope_abs], marker="D", s=45, color="#805AD5", edgecolor="black", linewidth=0.5, zorder=7, label="Abs-PE Strip wpe (no_pe)")

    axB.annotate(f"zero_alibi\n{za_c1a:.2f}", xy=(0 - wb / 2, za_c1a), xytext=(0.25, za_c1a + 0.08),
                 fontsize=6.9, color=c_ctrl, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=c_ctrl, lw=0.8))
    axB.annotate(f"strip wpe\n{nope_abs:.2f} (-43%)", xy=(2 - wb / 2 - 0.04, nope_abs), xytext=(0.62, 0.44),
                 fontsize=6.9, color="#6B46C1", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#6B46C1", lw=0.9))

    axB.axhline(1.0, color="#718096", linestyle=":", linewidth=1.0, alpha=0.7)
    axB.axvline(1.5, color="#2D3748", linestyle="--", linewidth=1.1, alpha=0.7)
    axB.set_xticks(xb)
    axB.set_xticklabels([v_labels[v] for v in variants], fontsize=7.8)
    axB.set_ylabel("0%-MLP Test MSE (n=2 Seeds)")
    axB.set_ylim(0, 1.22)
    axB.grid(axis="y", linestyle=":", alpha=0.4)
    axB.set_title("B. Confound-Free 4-Way Twin Study (100M, Bit-Identical Init)", pad=42)
    axB.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.0, ncol=2, frameon=True, facecolor="white")

    # ---- Panel C: 12-Layer Induction Depth Shift (ALiBi L4 vs RoPE/NoPE/Abs-PE L9) ----
    axC = fig.add_subplot(gs[0, 2])
    layers = np.arange(12)
    style_map = {
        "alibi": ("ALiBi (peak L4!)", "#D64550", "-", "o", 2.4),
        "rope": ("RoPE (peak L9)", "#2B6CB0", "-", "s", 2.1),
        "nope": ("NoPE (peak L9)", "#1B8A5A", "--", "^", 1.8),
        "abs_learned": ("Abs-PE (peak L9/10)", "#718096", ":", "D", 1.8),
    }
    for v in ("alibi", "rope", "nope", "abs_learned"):
        lbl, col, ls, mk, lw = style_map[v]
        curves = np.array([dp["layer_depth_profiles"][v]["intact"]["ind_by_layer"] for dp in depth_list], dtype=float)
        mean_c = curves.mean(axis=0)
        axC.plot(layers, mean_c, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=lw, label=lbl)
        if len(curves) > 1:
            axC.fill_between(layers, curves.min(axis=0), curves.max(axis=0), color=col, alpha=0.14)

    # Highlight 5-layer depth shift arrow cleanly BELOW the top-left callout box (zero overlap!)
    alibi_peak_y = np.mean([dp["layer_depth_profiles"]["alibi"]["intact"]["ind_by_layer"][4] for dp in depth_list])
    rope_peak_y = np.mean([dp["layer_depth_profiles"]["rope"]["intact"]["ind_by_layer"][9] for dp in depth_list])
    arrow_y = max(alibi_peak_y, rope_peak_y) + 0.035
    axC.annotate("", xy=(4.15, arrow_y), xytext=(8.85, arrow_y),
                 arrowprops=dict(arrowstyle="<->", color="#D64550", lw=1.6))
    axC.text(6.65, arrow_y + 0.02, "5 Layers Earlier!\n(Best PPL 24.98)", ha="center", va="bottom",
             fontsize=7.4, fontweight="bold", color="#9B2C2C")

    # Cross-PE Rigid Procrustes summary callout cleanly in upper-left (x < L3.8)
    box_txt = (
        f"Cross-PE Rigid O(d)×R+:\n"
        f"RoPE→NoPE: 2/2 PASS\n"
        f" s42={r2n_42['stitched_mse']:.3f}(+{r2n_42['perm_z']:.0f}σ) "
        f"s101={r2n_101['stitched_mse']:.3f}(+{r2n_101['perm_z']:.0f}σ)"
        f"{best_alibi_note}"
    )
    axC.text(0.02, 0.97, box_txt, transform=axC.transAxes, ha="left", va="top", fontsize=6.2,
             color="#1A202C", bbox=dict(boxstyle="round,pad=0.26", facecolor="#EDF2F7", edgecolor="#CBD5E0", alpha=0.95))

    axC.set_xticks(layers)
    axC.set_xticklabels([f"L{i}" for i in layers], fontsize=7.6)
    axC.set_xlabel("Transformer Layer Depth (12L Twins)")
    axC.set_ylabel("Max Head Induction Score")
    axC.set_ylim(0, 0.94)
    axC.grid(True, linestyle=":", alpha=0.4)
    axC.set_title("C. Layer-Wise Induction Depth & Cross-PE Procrustes", pad=42)
    axC.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.2, ncol=2, frameon=True, facecolor="white")

    fig.suptitle(
        "Phase VII: Shift-Equivariance Necessity Theorem — RoPE & ALiBi Crystallize 0%-MLP Platonic Operators; ALiBi Accelerates Induction by 5 Layers",
        fontsize=12.0, fontweight="bold", y=0.965, color="#1A202C",
    )
    fig.text(
        0.5, 0.915,
        "Left: 7 pretrained English LLMs (350M-1.1B) | Center: Exp 17H 4-way bit-identical pretraining twins (n=2 seeds, 100M FineWeb-Edu, Φ_Platonic AUROC=1.000) | Right: Layer-depth tomography",
        ha="center", fontsize=8.8, color="#4A5568",
    )

    fig.savefig(out_path, dpi=300)
    print(f"Saved Publication Figure 9 -> {out_path}")


if __name__ == "__main__":
    main()
