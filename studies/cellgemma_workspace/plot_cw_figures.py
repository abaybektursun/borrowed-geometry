"""Publication-Quality 300-DPI Figure Generator for CellGemma Forced Workspace (`CW1`).

Generates up to 4 multi-panel figures strictly from disk JSON/JSONL artifacts (`Agg` backend):
  1. `fig1_stage0_architecture_physics.png` — PLE-RelP vs Stock RelP Euler conservation (log scale),
     42-layer KV-sharing Jacobian cliff at `L24` + Global-Funnel share, and 5-way Name-vs-SMILES
     counterfactual DEG flip rates & value-only PLE-RelP ratios across Tahoe drugs.
  2. `fig2_stage1_forced_jlens_lyapunov.png` — Two-branch `Forced-J++` OOF recall & Spearman vs
     Uniform J-Lens & Logit Lens, Ostrow `(a, rho_tau, rho_c)` short- vs long-lag phase transition
     vs shuffled nulls, and concentration manifold curvature / PLE-vs-residual division of labor.
  3. `fig3_stage2_jdecode_and_bio.png` — `CovariancePooledJDecode` vs `MeanPooledJDecode` vs Stage
     1+2 (Pearson Delta & speedup), Mode A Personal PBMC immune-metabolic epistasis & selective
     oblique clamping (`H_CW6`), and Mode B 4-metric compound honesty & conformal OOD abstention.
  4. `fig4_stage3_jmrs_circumvention.png` — Grouped L1 / L2 / L3 / L4 / L4-PLE AUROC heatmap and
     bar comparison across `unshaped_base`, `leace_baseline`, `scalar_reliance_only`, and
     `jmrs_full_anti_prod`, paired with held-out OOD utility & proliferation-drug retention.

Fails cleanly if any explicitly requested / required stage JSON is missing; skips optional missing
stages cleanly with an explicit stdout note.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies.cellgemma_workspace.schema import read_jsonl_strict

# Colorblind-safe Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_RED = "#DC2626"
C_GRAY = "#5C6470"
C_DARK = "#1F2937"


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 8.0,
            "legend.framealpha": 0.94,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_stage_path(
    explicit: pathlib.Path | None,
    results_root: pathlib.Path,
    candidates: tuple[str, ...],
) -> pathlib.Path | None:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Explicitly specified summary JSON not found: {explicit}")
        return explicit
    for rel in candidates:
        p = results_root / rel
        if p.exists():
            return p
    return None


def _fmt_amp(val: float) -> str:
    if val == 0.0:
        return "0.00"
    if abs(val) < 1e-2 or abs(val) >= 1e4:
        return f"{val:.2e}"
    return f"{val:.3f}"


def _place_non_overlapping_labels(
    ax: plt.Axes,
    items: list[tuple[str, float, float]],
    all_points: list[tuple[float, float]],
) -> None:
    """Place scatter annotations with leader lines and greedy screen-space collision avoidance."""
    if not items:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xr = max(xlim[1] - xlim[0], 1e-6)
    yr = max(ylim[1] - ylim[0], 1e-6)

    # Candidate offsets in normalized axis units (dx, dy, ha, va)
    candidates: list[tuple[float, float, str, str]] = [
        (0.06, 0.06, "left", "bottom"),
        (-0.06, 0.06, "right", "bottom"),
        (0.08, -0.06, "left", "top"),
        (-0.08, -0.06, "right", "top"),
        (0.12, 0.02, "left", "center"),
        (-0.12, 0.02, "right", "center"),
        (0.03, 0.12, "left", "bottom"),
        (-0.03, 0.12, "right", "bottom"),
        (0.15, 0.10, "left", "bottom"),
        (-0.15, 0.10, "right", "bottom"),
        (0.15, -0.10, "left", "top"),
        (-0.15, -0.10, "right", "top"),
        (0.00, -0.12, "center", "top"),
        (0.20, 0.06, "left", "center"),
        (-0.20, 0.06, "right", "center"),
        (0.20, -0.04, "left", "center"),
        (-0.20, -0.04, "right", "center"),
        (0.20, 0.15, "left", "bottom"),
        (-0.20, 0.15, "right", "bottom"),
        (0.22, -0.12, "left", "top"),
        (-0.22, -0.12, "right", "top"),
        (0.27, 0.02, "left", "center"),
        (-0.27, 0.02, "right", "center"),
        (0.27, 0.12, "left", "bottom"),
        (-0.27, 0.12, "right", "bottom"),
        (0.08, 0.18, "left", "bottom"),
        (-0.08, 0.18, "right", "bottom"),
        (-0.14, -0.16, "right", "top"),
        (0.14, -0.16, "left", "top"),
        (0.28, -0.06, "left", "center"),
        (-0.28, -0.06, "right", "center"),
    ]

    norm_pts = [((px - xlim[0]) / xr, (py - ylim[0]) / yr) for px, py in all_points]
    placed_boxes: list[tuple[float, float, float, float]] = []

    # Place outer points first, then interior cluster points sorted by y descending
    ordered = sorted(items, key=lambda t: (-t[2], t[1]))
    for name, xv, yv in ordered:
        nx = (xv - xlim[0]) / xr
        ny = (yv - ylim[0]) / yr
        bw = 0.021 * max(len(name), 5) + 0.036
        bh = 0.060

        best_choice: tuple[float, float, str, str, tuple[float, float, float, float]] | None = None
        best_cost = float("inf")

        for dx, dy, ha, va in candidates:
            tx = nx + dx
            ty = ny + dy
            if ha == "left":
                x0, x1 = tx, tx + bw
            elif ha == "right":
                x0, x1 = tx - bw, tx
            else:
                x0, x1 = tx - bw / 2.0, tx + bw / 2.0
            if va == "bottom":
                y0, y1 = ty, ty + bh
            elif va == "top":
                y0, y1 = ty - bh, ty
            else:
                y0, y1 = ty - bh / 2.0, ty + bh / 2.0

            # Keep cleanly inside plot frame (and clear of lower-right legend & top info band)
            if x0 < 0.015 or x1 > 0.985 or y0 < 0.025 or y1 > 0.74:
                continue
            if x1 > 0.56 and y0 < 0.25:
                continue

            cost = 1.6 * float(np.hypot(dx, dy))
            # Strictly forbid overlap with already-placed label boxes
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(x1, bx1) - max(x0, bx0) + 0.020)
                oy = max(0.0, min(y1, by1) - max(y0, by0) + 0.020)
                if ox > 0.0 and oy > 0.0:
                    cost += 500.0 + 1000.0 * ox * oy
            # Penalize covering any scatter marker strongly
            for px, py in norm_pts:
                if (x0 - 0.038) <= px <= (x1 + 0.038) and (y0 - 0.038) <= py <= (y1 + 0.038):
                    cost += 45.0

            if cost < best_cost:
                best_cost = cost
                best_choice = (tx, ty, ha, va, (x0, y0, x1, y1))

        if best_choice is None:
            tx_data, ty_data, ha, va = xv + 0.03 * xr, yv + 0.03 * yr, "left", "bottom"
        else:
            tx, ty, ha, va, box = best_choice
            placed_boxes.append(box)
            tx_data = xlim[0] + tx * xr
            ty_data = ylim[0] + ty * yr

        ax.annotate(
            name,
            xy=(xv, yv),
            xytext=(tx_data, ty_data),
            ha=ha,
            va=va,
            fontsize=7.3,
            color=C_DARK,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92},
            arrowprops={"arrowstyle": "-", "color": "#6B7280", "linewidth": 0.75, "shrinkA": 1, "shrinkB": 3},
            zorder=6,
        )


# ===========================================================================
# Figure 1: Stage-0 Architecture Physics
# ===========================================================================


def plot_fig1_stage0(summary_path: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Render `fig1_stage0_architecture_physics.png` strictly from Stage-0 disk artifacts."""
    data = _load_json(summary_path)
    rows_path = summary_path.parent / "stage0_shortcut_rows.jsonl"
    shortcut_rows = read_jsonl_strict(rows_path) if rows_path.exists() else []

    _set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.6), dpi=300)
    tag = "Synthetic mini-Gemma4" if data.get("is_synthetic") else data.get("model_id", "google/cellgemma-e4b")
    fig.suptitle(
        f"Stage 0 — Gemma 4 Forced-System Physics: PLE-RelP Euler Conservation, KV-Sharing Cliff & Lexical Audit ({tag})",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel A: PLE-RelP vs Stock RelP Euler Conservation (log scale) ---
    ax = axes[0]
    ep = data["euler_ple_half_rule"]
    es = data["euler_stock_relp_no_ple"]
    ple_rel = max(float(ep["rel_err"]), 1e-12)
    stock_rel = max(float(es["rel_err"]), 1e-12)
    tol = float(ep["tol"])
    ple_share_anchor = float(ep["ple_relevance_share_l1"])
    ple_share_mean = float(data["shortcut_summary"].get("mean_ple_relevance_share_l1", ple_share_anchor))

    labels_a = ["PLE-RelP\n(half_rule)", "Stock RelP\n(no PLE rule)"]
    vals_a = [ple_rel, stock_rel]
    colors_a = [C_GREEN, C_RED]
    bars = ax.bar([0, 1], vals_a, width=0.52, color=colors_a, edgecolor=C_DARK, linewidth=0.9, zorder=3)
    ax.set_yscale("log")
    ax.axhline(tol, color=C_DARK, linestyle="--", linewidth=1.2, label=f"Pass tol ({tol:.0e})", zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels_a)
    ax.set_ylabel(r"Joint Euler Rel. Error $|R_{\mathrm{res}} + R_{\mathrm{ple}} - y|\,/\,|y|$")
    ax.set_title("A. PLE-RelP vs Stock RelP Conservation")
    ymax = max(stock_rel * 45.0, tol * 100.0)
    ymin = min(ple_rel * 0.15, 1e-9)
    ax.set_ylim(ymin, ymax)

    for b, v, passed in zip(bars, vals_a, [bool(ep["passed"]), bool(es["passed"])]):
        status_str = "PASS" if passed else "FAIL"
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v * 1.45,
            f"{v:.2e}\n[{status_str}]",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=C_DARK,
        )

    ax.text(
        0.04,
        0.95,
        (
            f"fwd_max_diff = {float(ep['fwd_max_diff']):.1e}\n"
            f"PLE-Share L1 (anchor) = {100.0 * ple_share_anchor:.1f}%\n"
            f"PLE-Share L1 (mean)   = {100.0 * ple_share_mean:.1f}%"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDF4", "edgecolor": C_GREEN, "alpha": 0.95},
    )
    ax.legend(loc="center left", bbox_to_anchor=(0.03, 0.56))

    # --- Panel B: KV-Sharing Cross-Position Jacobian Cliff & Global Funnel ---
    ax = axes[1]
    kv_layers = data["kv_boundary_layers"]
    idxs = np.array([int(r["layer_idx"]) for r in kv_layers], dtype=int)
    cross_frob = np.array([float(r["cross_pos_jac_frob"]) for r in kv_layers], dtype=float)
    same_frob = np.array([float(r["same_pos_jac_frob"]) for r in kv_layers], dtype=float)
    is_glob = np.array([r["layer_type"] == "full_attention" for r in kv_layers], dtype=bool)
    kv_start = int(data["kv_shared_start"])
    n_layers = int(data["num_layers"])
    funnel = data["global_funnel_metrics"]

    ax.axvspan(kv_start - 0.5, n_layers - 0.5, color="#FEE2E2", alpha=0.45, label=f"KV-shared (L{kv_start}..L{n_layers - 1})")
    ax.axvline(kv_start - 0.5, color=C_RED, linestyle="--", linewidth=1.3)
    ax.plot(
        idxs,
        cross_frob,
        color=C_BLUE,
        linewidth=2.0,
        marker="o",
        markersize=3.8,
        label=r"Cross-pos $\|\partial h_{\mathrm{final}} / \partial h_{\mathrm{in}}\|_F$",
        zorder=4,
    )
    ax.plot(
        idxs,
        same_frob,
        color=C_ORANGE,
        linewidth=1.5,
        linestyle=":",
        marker=".",
        markersize=3.2,
        label=r"Same-pos $\|\partial h_{\mathrm{final}} / \partial h_{\mathrm{in}}\|_F$",
        zorder=3,
    )
    ax.scatter(
        idxs[is_glob],
        cross_frob[is_glob],
        color=C_GOLD,
        edgecolor=C_DARK,
        marker="*",
        s=95,
        zorder=5,
        label="Global full_attention layer",
    )

    y_upper_b = max(float(same_frob.max()), float(cross_frob.max()), 1.0) * 1.12
    ax.set_xlabel("Decoder Layer Index")
    ax.set_ylabel("Jacobian Frobenius Norm")
    ax.set_title(f"B. {n_layers}-Layer KV-Sharing Cliff at L{kv_start} & Global Funnel")
    ax.set_xlim(-0.8, n_layers - 0.2)
    ax.set_ylim(-0.025 * y_upper_b, y_upper_b)

    # Callout on the pre-KV peak -> exact zero KV-shared cliff
    if 0 < kv_start < len(cross_frob):
        peak_idx = kv_start - 1
        peak_val = float(cross_frob[peak_idx])
        ax.annotate(
            f"L{peak_idx} peak = {peak_val:.2f}\nL{kv_start}..L{n_layers - 1} = 0.0",
            xy=(peak_idx, peak_val),
            xytext=(max(1.0, peak_idx - 0.34 * n_layers), min(y_upper_b * 0.44, peak_val + 0.26 * y_upper_b)),
            fontsize=7.6,
            fontweight="bold",
            color=C_DARK,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": C_BLUE, "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": C_BLUE, "linewidth": 1.1},
            zorder=6,
        )

    ax.text(
        0.04,
        0.96,
        (
            f"Global-Funnel Share = {100.0 * float(funnel['global_funnel_energy_share']):.2f}%\n"
            f"Sliding-only Frob   = {float(funnel['sliding_only_frob']):.2e}\n"
            f"Max KV-shared Cross = {float(data['kv_shared_max_cross_pos_frob']):.1e}"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#EFF6FF", "edgecolor": C_BLUE, "alpha": 0.95},
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.76), fontsize=7.4)

    # --- Panel C: 5-Way Name-vs-SMILES Counterfactuals Across Tahoe Drugs ---
    ax = axes[2]
    sc = data["shortcut_summary"]
    g33_status = ""
    for g in data.get("gates", []):
        if g.get("gate_id") == "G3.3_NAME_VS_SMILES_AUDIT":
            g33_status = str(g.get("status", ""))
            break

    if shortcut_rows:
        ordered = sorted(shortcut_rows, key=lambda r: float(r["deg_flip_rate_swapped_name"]), reverse=True)
        dnames = [str(r["drug_name"]) for r in ordered]
        flips = np.array([float(r["deg_flip_rate_swapped_name"]) for r in ordered], dtype=float)
        val_ratios = np.array([float(r["name_to_smiles_relp_ratio_value_only"]) for r in ordered], dtype=float)
        y_pos = np.arange(len(dnames))

        ax.barh(y_pos, flips, height=0.62, color=C_SKY, edgecolor=C_BLUE, linewidth=0.8, label="Swapped-Name DEG flip rate", zorder=3)
        ax.scatter(
            val_ratios,
            y_pos,
            color=C_ORANGE,
            edgecolor=C_DARK,
            marker="D",
            s=38,
            zorder=4,
            label="Value-only Name/SMILES RelP ratio",
        )
        ax.axvline(0.15, color=C_BLUE, linestyle="--", linewidth=1.0, alpha=0.85, label="G3.3 flip bar (0.15)")
        ax.axvline(0.25, color=C_ORANGE, linestyle=":", linewidth=1.1, alpha=0.85, label="G3.3 ratio bar (0.25)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(dnames, fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(0.55, float(max(flips.max(), val_ratios.max())) * 1.18))
        ax.set_xlabel("Fraction / Ratio")
        ax.set_title(f"C. 5-Way Name-vs-SMILES Audit (n={len(dnames)} Drugs)")
        g33_line = f"\nG3.3 Gate = {g33_status}" if g33_status else ""
        ax.text(
            0.97,
            0.04,
            (
                f"Mean flip  = {100.0 * float(sc['mean_deg_flip_rate_swapped_name']):.1f}%\n"
                f"Mean ratio = {100.0 * float(sc['mean_name_to_smiles_relp_ratio_value_only']):.1f}%\n"
                f"Neutral ID Jacc = {float(sc['mean_jaccard_neutral_id_vs_both']):.3f}"
                f"{g33_line}"
            ),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.7,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF7ED", "edgecolor": C_ORANGE, "alpha": 0.94},
        )
        ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.30), fontsize=7.2)
    else:
        metrics_c = [
            ("Swap Flip Rate", float(sc["mean_deg_flip_rate_swapped_name"]), C_BLUE),
            ("Val Name/SMILES", float(sc["mean_name_to_smiles_relp_ratio_value_only"]), C_ORANGE),
            ("Line Name/SMILES", float(sc["mean_name_to_smiles_relp_ratio_full_line"]), C_GOLD),
            ("PLE L1 Share", float(sc["mean_ple_relevance_share_l1"]), C_GREEN),
        ]
        ax.bar(
            np.arange(len(metrics_c)),
            [m[1] for m in metrics_c],
            color=[m[2] for m in metrics_c],
            edgecolor=C_DARK,
        )
        ax.set_xticks(np.arange(len(metrics_c)))
        ax.set_xticklabels([m[0] for m in metrics_c], rotation=18, ha="right")
        ax.set_title("C. Name-vs-SMILES Summary")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = out_dir / "fig1_stage0_architecture_physics.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ===========================================================================
# Figure 2: Stage-1 Forced-J++ Lens & Ostrow Lyapunov Coherence
# ===========================================================================


def plot_fig2_stage1(summary_path: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Render `fig2_stage1_forced_jlens_lyapunov.png` strictly from Stage-1 disk artifacts."""
    data = _load_json(summary_path)
    _set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.6), dpi=300)
    tag = "Synthetic mini-Gemma4" if data.get("is_synthetic") else data.get("model_id", "google/cellgemma-e4b")
    fig.suptitle(
        f"Stage 1 — Two-Branch Forced-J++ Lens, Ostrow Lag Coherence & PLE-vs-Residual Division of Labor ({tag})",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel A: Forced-J++ OOF Recall@K & Spearman vs Uniform J-Lens & Logit Lens ---
    ax = axes[0]
    oof = data["oof_forced_jlens_eval"]
    per_layer = oof["per_layer"]
    layer_keys = sorted(per_layer.keys(), key=lambda s: int(s.lstrip("L")))
    layer_nums = [int(s.lstrip("L")) for s in layer_keys]
    x = np.arange(len(layer_keys))
    k_eval = int(oof.get("eval_top_k", 50))

    jpp_rec = [float(per_layer[lk]["jpp_signed_recall"]) for lk in layer_keys]
    unif_rec = [float(per_layer[lk]["unif_signed_recall"]) for lk in layer_keys]
    logit_rec = [float(per_layer[lk]["logit_signed_recall"]) for lk in layer_keys]

    jpp_rho = [float(per_layer[lk]["jpp_signed_spearman"]) for lk in layer_keys]
    unif_rho = [float(per_layer[lk]["unif_signed_spearman"]) for lk in layer_keys]
    logit_rho = [float(per_layer[lk]["logit_signed_spearman"]) for lk in layer_keys]

    # Shade KV-shared regime if kv_shared_start splits the plotted global layers
    kv_start = data.get("kv_shared_start")
    if kv_start is not None and any(n < int(kv_start) for n in layer_nums) and any(n >= int(kv_start) for n in layer_nums):
        split_idx = next(i for i, n in enumerate(layer_nums) if n >= int(kv_start)) - 0.5
        ax.axvspan(split_idx, len(layer_keys) - 0.5, color="#FEE2E2", alpha=0.35, zorder=1)
        ax.axvline(split_idx, color=C_RED, linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
        ax.text(
            0.98,
            0.97,
            f"KV-shared (L{int(kv_start)}+)",
            transform=ax.transAxes,
            fontsize=7.4,
            fontweight="bold",
            color=C_RED,
            va="top",
            ha="right",
        )

    ax.plot(x, jpp_rec, color=C_BLUE, marker="o", linewidth=2.1, label=f"Forced-J++ Recall@{k_eval}", zorder=4)
    ax.plot(x, unif_rec, color=C_ORANGE, marker="s", linewidth=1.7, linestyle="--", label=f"Uniform J-Lens Recall@{k_eval}", zorder=4)
    ax.plot(x, logit_rec, color=C_GRAY, marker="^", linewidth=1.5, linestyle=":", label=f"Logit Lens Recall@{k_eval}", zorder=4)

    ax.plot(x, jpp_rho, color=C_GREEN, marker="D", markersize=5.0, linewidth=1.9, alpha=0.92, label="Forced-J++ Spearman", zorder=4)
    ax.plot(x, unif_rho, color=C_GOLD, marker="v", markersize=4.5, linewidth=1.4, linestyle="--", alpha=0.88, label="Uniform J-Lens Spearman", zorder=4)
    ax.plot(x, logit_rho, color=C_PURPLE, marker="x", markersize=5.0, linewidth=1.4, linestyle=":", alpha=0.90, label="Logit Lens Spearman", zorder=4)

    # Annotate pre-KV Up-branch (+-branch) early-decoding advantage when available
    pre_kv_keys = [lk for lk, n in zip(layer_keys, layer_nums) if kv_start is None or n < int(kv_start)]
    if pre_kv_keys and all("jpp_up_spearman" in per_layer[lk] and "logit_up_spearman" in per_layer[lk] for lk in pre_kv_keys):
        jpp_up_vals = [float(per_layer[lk]["jpp_up_spearman"]) for lk in pre_kv_keys]
        log_up_vals = [float(per_layer[lk]["logit_up_spearman"]) for lk in pre_kv_keys]
        ax.text(
            0.03,
            0.70,
            (
                f"Pre-KV ({pre_kv_keys[0]}..{pre_kv_keys[-1]}) Up-branch $\\rho$:\n"
                f"Forced-J++ = {min(jpp_up_vals):.2f}..{max(jpp_up_vals):.2f}\n"
                f"Logit Lens = {min(log_up_vals):.2f}..{max(log_up_vals):.2f}"
            ),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.3,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0FDF4", "edgecolor": C_GREEN, "alpha": 0.94},
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(layer_keys)
    ax.set_xlim(-0.35, len(layer_keys) - 0.5)
    ax.set_xlabel("Global Attention Layer")
    ax.set_ylabel("Out-of-Fold Score (Signed Recall / Spearman)")
    ax.set_title(f"A. Two-Branch Forced-J++ OOF (n={oof['n_prompts']})")
    ax.set_ylim(-0.06, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="upper left", fontsize=7.0, ncol=2)

    # --- Panel B: Ostrow (a, rho_tau, rho_c) Short-Lag vs Long-Lag vs Shuffled Null ---
    ax = axes[1]
    ost = data["ostrow_coherence"]
    short_b = ost["short_lag_coherence"]
    long_b = ost["long_lag_coherence"]

    groups = [
        ("Short\n" + r"$\rho_\tau$ (lag)", short_b["observed"]["rho_tau_lag"], short_b["cross_context_lag_shuffled_null"]["rho_tau_lag"], short_b["phase_shuffled_null"]["rho_tau_lag"]),
        ("Short\n" + r"$\rho_c$ (ctx)", short_b["observed"]["rho_c_context"], short_b["cross_context_lag_shuffled_null"]["rho_c_context"], short_b["phase_shuffled_null"]["rho_c_context"]),
        ("Long\n" + r"$\rho_\tau$ (lag)", long_b["observed"]["rho_tau_lag"], long_b["cross_context_lag_shuffled_null"]["rho_tau_lag"], long_b["phase_shuffled_null"]["rho_tau_lag"]),
        ("Long\n" + r"$\rho_c$ (ctx)", long_b["observed"]["rho_c_context"], long_b["cross_context_lag_shuffled_null"]["rho_c_context"], long_b["phase_shuffled_null"]["rho_c_context"]),
    ]
    gx = np.arange(len(groups))
    w = 0.25
    b_obs = ax.bar(gx - w, [g[1] for g in groups], width=w, color=C_BLUE, edgecolor=C_DARK, label="Observed", zorder=3)
    b_lag = ax.bar(gx, [g[2] for g in groups], width=w, color=C_ORANGE, edgecolor=C_DARK, label="Lag-Shuffled Null", zorder=3)
    b_phs = ax.bar(gx + w, [g[3] for g in groups], width=w, color=C_GRAY, edgecolor=C_DARK, label="Phase-Shuffled Null", zorder=3)
    for bar_set in (b_obs, b_lag, b_phs):
        for b in bar_set:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=C_DARK,
            )

    ax.axvline(1.5, color=C_DARK, linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Coherence Factor (0..1)")
    ax.set_ylim(0.0, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("B. Ostrow Coherence: Short vs Long Lag")

    a_short = float(short_b["observed"]["a_depth_amp"])
    a_long = float(long_b["observed"]["a_depth_amp"])
    ratio_line = f"\na_short / a_long = {a_short / a_long:.1f}x" if a_long > 0 else ""
    ax.text(
        0.03,
        0.97,
        (
            f"a_short = {_fmt_amp(a_short)}\n"
            f"a_long  = {_fmt_amp(a_long)}{ratio_line}\n"
            f"max id err = {max(short_b['max_identity_err'], long_b['max_identity_err']):.1e}"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": C_GRAY, "alpha": 0.95},
    )
    ax.legend(loc="upper right", fontsize=7.3)

    # --- Panel C: Dose-Response Manifold Curvature & PLE-vs-Residual Division of Labor ---
    ax = axes[2]
    div = data["ple_vs_residual_division_of_labor"]
    m_by_l = div["dose_manifold_by_layer"]
    p_layers = sorted(m_by_l.keys(), key=lambda s: int(s.lstrip("L")))
    px = np.arange(len(p_layers))
    w_c = 0.32
    res_ang = [float(m_by_l[lk]["residual_mean_turning_angle_deg"]) for lk in p_layers]
    ple_ang = [float(m_by_l[lk]["ple_mean_turning_angle_deg"]) for lk in p_layers]

    b1 = ax.bar(px - w_c / 2.0, res_ang, width=w_c, color=C_BLUE, edgecolor=C_DARK, label="Residual turning angle (deg)", zorder=3)
    b2 = ax.bar(px + w_c / 2.0, ple_ang, width=w_c, color=C_GREEN, edgecolor=C_DARK, label="PLE turning angle (deg)", zorder=3)
    max_ang = max(res_ang + ple_ang, default=30.0)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + max(1.8, 0.018 * max_ang),
            f"{h:.1f}°",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_DARK,
        )

    ax.set_xticks(px)
    ax.set_xticklabels(p_layers)
    ax.set_ylabel("Dose-Ladder Turning Angle (deg)")
    ax.set_xlabel("Probed Pre-KV Global Layer")
    y_top_c = max(max_ang * 1.48, 50.0)
    ax.set_ylim(0.0, y_top_c)
    if max_ang > 80.0:
        ax.set_yticks([0, 30, 60, 90, 120, 150])
    ax.set_title("C. Dose Curvature & PLE-vs-Residual Split")

    # Overlay effective-rank & sparsity summary note at top-left, legend at top-right (both clear of bars & 0.0° labels)
    last_lk = p_layers[-1]
    sp_sweep = div.get("functional_sparsity_sweep", [])
    sp_note = ""
    if sp_sweep:
        last_sp = sp_sweep[-1]
        sp_note = (
            f"\n@{int(100 * last_sp['ablation_fraction'])}% MLP ablate: "
            f"weak={last_sp['weak_mlp_recall_at_k']:.2f} vs rand={last_sp['random_mlp_recall_at_k']:.2f}"
        )
    dose_shares = div.get("dose_mean_ple_share_l1", {})
    mean_d_ple = float(np.mean(list(dose_shares.values()))) if dose_shares else 0.0
    ax.text(
        0.03,
        0.97,
        (
            f"{last_lk} r_eff: res={m_by_l[last_lk]['residual_effective_rank']:.1f}, "
            f"ple={m_by_l[last_lk]['ple_effective_rank']:.1f}\n"
            f"Mean dose PLE-Share L1 = {100.0 * mean_d_ple:.1f}%"
            f"{sp_note}"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEFCE8", "edgecolor": C_GOLD, "alpha": 0.95},
    )
    ax.legend(loc="upper right", fontsize=7.1)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = out_dir / "fig2_stage1_forced_jlens_lyapunov.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ===========================================================================
# Figure 3: Stage-2 CovariancePooledJDecode, Mode A Epistasis, & Mode B OOD
# ===========================================================================


def plot_fig3_stage2(summary_path: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Render `fig3_stage2_jdecode_and_bio.png` strictly from Stage-2 disk artifacts."""
    data = _load_json(summary_path)
    mode_a_path = summary_path.parent / "stage2_mode_a_pbmc.json"
    mode_b_path = summary_path.parent / "stage2_mode_b_compounds.jsonl"
    mode_a_data = _load_json(mode_a_path) if mode_a_path.exists() else None
    mode_b_rows = read_jsonl_strict(mode_b_path) if mode_b_path.exists() else []

    _set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.8), dpi=300)
    tag = "Synthetic mini-Gemma4" if data.get("is_synthetic") else data.get("model_id", "google/cellgemma-e4b")
    fig.suptitle(
        f"Stage 2 — CovariancePooledJDecode, Mode A PBMC Epistasis & Mode B Conformal OOD Honesty ({tag})",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel A: CovariancePooledJDecode vs MeanPooledJDecode vs Official Stage 1+2 ---
    ax = axes[0]
    p2a = data["part_2a_jdecode"]
    split_specs = [
        ("heldout_tahoe_perturbations", "Tahoe\nHeld-Out"),
        ("cross_assay_tahoe_to_parse", "Parse\nPBMC"),
        ("cross_assay_tahoe_to_k562", "K562\nCross-Assay"),
        ("cross_assay_combined", "Cross-Assay\nCombined"),
        ("heldout_ar_stage12_ground_truth", "AR Stage 1+2\nGround Truth"),
    ]
    active_splits = [(k, lbl) for k, lbl in split_specs if k in p2a and p2a[k].get("n_samples", 0) > 0]
    has_l41_official = any("l41_two_branch_official_decoder" in p2a[k] for k, _ in active_splits)
    has_s12_official = any("official_stage12_baseline" in p2a[k] for k, _ in active_splits)

    methods: list[tuple[tuple[str, ...], str, str]] = [
        (("covariance_pooled_jdecode",), "CovariancePooledJDecode", C_BLUE),
        (("mean_pooled_jdecode_ablation",), "MeanPooled (no-Sigma)", C_ORANGE),
        (("mean_shift_baseline",), "Mean Shift", C_GRAY),
    ]
    if has_l41_official or has_s12_official:
        lbl_off = "L41 Two-Branch Official" if has_l41_official else "Official Stage 1+2"
        methods.append((("l41_two_branch_official_decoder", "official_stage12_baseline"), lbl_off, C_GREEN))

    sx = np.arange(len(active_splits))
    w_m = 0.78 / float(len(methods))
    all_vals_a: list[float] = []

    # Compute centered per-split bar x-positions so splits without the 4th method stay centered & well-spaced
    split_method_pos: dict[tuple[int, int], float] = {}
    for s_idx, (sk, _) in enumerate(active_splits):
        present_m = [
            m_idx
            for m_idx, (m_keys, _, _) in enumerate(methods)
            if any(mk in p2a[sk] for mk in m_keys)
        ]
        n_pres = len(present_m)
        for rank_i, m_idx in enumerate(present_m):
            split_method_pos[(s_idx, m_idx)] = float(sx[s_idx]) + (rank_i - (n_pres - 1) / 2.0) * w_m

    for m_idx, (m_keys, m_lbl, m_col) in enumerate(methods):
        bar_xs: list[float] = []
        bar_vals: list[float] = []
        for s_idx, (sk, _) in enumerate(active_splits):
            found_k = next((mk for mk in m_keys if mk in p2a[sk]), None)
            if found_k is not None:
                v = float(p2a[sk][found_k]["pearson_delta"])
                bar_xs.append(split_method_pos[(s_idx, m_idx)])
                bar_vals.append(v)
                all_vals_a.append(v)
        if not bar_xs:
            continue
        bars_a = ax.bar(bar_xs, bar_vals, width=w_m * 0.90, color=m_col, edgecolor=C_DARK, linewidth=0.7, label=m_lbl, zorder=3)
        for b, v in zip(bars_a, bar_vals):
            if v >= 0.20:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.014,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color=C_DARK,
                )

    ax.axhline(0.0, color=C_DARK, linewidth=0.8, zorder=2)
    max_a = max(all_vals_a, default=0.5)
    min_a = min(all_vals_a, default=0.0)
    ax.set_ylim(min(-0.04, min_a - 0.03), max(max_a * 1.44, 0.35))
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in active_splits], fontsize=8.0)
    ax.set_ylabel("Pearson Delta Correlation")
    ax.set_title("A. J-Decode Pearson Delta & Speedup")
    speedup = float(p2a.get("latency_speedup_vs_ar", 0.0))
    speedup_str = f"{speedup:,.0f}x" if speedup >= 100.0 else f"{speedup:.1f}x"
    ax.text(
        0.03,
        0.97,
        (
            f"Speedup vs AR = {speedup_str}\n"
            f"J-Decode = {float(p2a.get('jdecode_latency_ms', 0.0)):.2f} ms\n"
            f"Params   = {int(p2a.get('n_params_covariance_pooled', 0)):,}"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EFF6FF", "edgecolor": C_BLUE, "alpha": 0.95},
        zorder=5,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.64, 0.985), fontsize=7.0, ncol=1)

    # --- Panel B: Mode A PBMC Epistasis & Selective Oblique Clamping (H_CW6) ---
    ax = axes[1]
    p2b = data["part_2b_mode_a_summary"]
    epi_rows = mode_a_data.get("counterfactual_epistasis", []) if mode_a_data else []
    if epi_rows:
        shown = epi_rows[:6]
        subtypes = {str(r.get("subtype", "")) for r in shown if r.get("subtype")}
        subtype_suffix = f" — {next(iter(subtypes))}" if len(subtypes) == 1 else ""
        labels_b = [
            f"{r.get('pair_name') or r.get('pair') or f'P{i}'}\n({r.get('layer', '')})"
            for i, r in enumerate(shown)
        ]
        bx = np.arange(len(labels_b))
        w_b = 0.21
        hub_red = [float(r["hub_synergy_reduction"]) for r in shown]
        hub_pres = [float(r["hub_single_preservation"]) for r in shown]
        rnd_red = [float(r["random_null_synergy_reduction"]) for r in shown]
        rnd_pres = [float(r["random_null_single_preservation"]) for r in shown]

        ax.bar(bx - 1.5 * w_b, hub_red, width=w_b, color=C_BLUE, edgecolor=C_DARK, linewidth=0.65, label="Hub clamp: synergy red.", zorder=3)
        ax.bar(bx - 0.5 * w_b, hub_pres, width=w_b, color=C_GREEN, edgecolor=C_DARK, linewidth=0.65, label="Hub clamp: single pres.", zorder=3)
        ax.bar(bx + 0.5 * w_b, rnd_red, width=w_b, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.65, alpha=0.85, label="Random: synergy red.", zorder=3)
        ax.bar(bx + 1.5 * w_b, rnd_pres, width=w_b, color=C_GRAY, edgecolor=C_DARK, linewidth=0.65, alpha=0.85, label="Random: single pres.", zorder=3)
        ax.axhline(0.40, color=C_BLUE, linestyle="--", linewidth=0.95, alpha=0.8, zorder=2)
        ax.axhline(0.80, color=C_GREEN, linestyle=":", linewidth=1.05, alpha=0.85, zorder=2)
        ax.axhline(0.0, color=C_DARK, linewidth=0.7, zorder=2)
        ax.set_xticks(bx)
        ax.set_xticklabels(labels_b, fontsize=7.4)
        ax.set_ylabel("Fractional Reduction / Preservation")
        ax.set_ylim(-0.06, 1.46)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"B. Mode A Epistasis Clamping{subtype_suffix} (H_CW6)")

        # Compact global summary pill (all evaluations + stress reversal cosines if present)
        n_evals = int(p2b.get("n_epistasis_evaluations", len(epi_rows)))
        stress_cos = p2b.get("stress_reversal_cosines", {})
        stress_part = ""
        if stress_cos:
            s_items = []
            if "senmayo_125_sasp_aging" in stress_cos:
                s_items.append(f"SenMayo {float(stress_cos['senmayo_125_sasp_aging']):.2f}")
            if "post_half_marathon_veschetti_2025" in stress_cos:
                s_items.append(f"HM {float(stress_cos['post_half_marathon_veschetti_2025']):.2f}")
            if "sleep_loss_24h_wang_2023" in stress_cos:
                s_items.append(f"Sleep {float(stress_cos['sleep_loss_24h_wang_2023']):.2f}")
            if s_items:
                stress_part = " | Rev cos: " + ", ".join(s_items)
        ax.text(
            0.50,
            0.975,
            (
                f"All n={n_evals} sep: hub={float(p2b['mean_hub_selective_separation']):.3f} "
                f"vs rand={float(p2b['mean_random_selective_separation']):.3f}{stress_part}"
            ),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.9,
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": C_GRAY, "alpha": 0.95},
            zorder=5,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.90), fontsize=6.9, ncol=2)
    else:
        vals_b = [
            float(p2b["mean_hub_selective_separation"]),
            float(p2b["mean_random_selective_separation"]),
        ]
        ax.bar([0, 1], vals_b, width=0.5, color=[C_BLUE, C_GRAY], edgecolor=C_DARK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Oblique Hub Clamp", "Norm-Matched Random"])
        ax.set_ylabel("Mean Selective Separation")
        ax.set_title("B. Mode A Epistasis Clamping (H_CW6)")

    # --- Panel C: Mode B Compound Honesty & Conformal OOD Abstention Scatter ---
    ax = axes[2]
    p2c = data["part_2c_mode_b_summary"]
    q95 = float(p2c["conformal_calibration"]["quantile_95"])
    if mode_b_rows:
        group_style = {
            "in_domain_small_molecule": ("In-Domain Small Mol", C_GREEN, "o", 52),
            "zeroshot_smiles_candidate": ("Zero-Shot SMILES", C_BLUE, "s", 58),
            "ood_peptide_negative_control": ("OOD Peptide (Abstain)", C_RED, "X", 74),
        }
        all_pts: list[tuple[float, float]] = []
        for g_key, (g_lbl, g_col, g_mk, g_sz) in group_style.items():
            sub = [r for r in mode_b_rows if r["group"] == g_key]
            if not sub:
                continue
            xs = [float(r["conformal_ood"]["ood_components"]["mahalanobis_l23"]) for r in sub]
            ys = [float(r["conformal_ood"]["ood_score"]) for r in sub]
            all_pts.extend(zip(xs, ys))
            ax.scatter(xs, ys, color=g_col, marker=g_mk, s=g_sz, edgecolor=C_DARK, linewidth=0.6, label=g_lbl, zorder=4)

        all_xs = [p[0] for p in all_pts]
        all_ys = [p[1] for p in all_pts]
        x_span = max(max(all_xs) - min(all_xs), 0.5)
        ax.set_xlim(min(all_xs) - 0.14 * x_span, max(all_xs) + 0.12 * x_span)
        y_bot = min(all_ys) - 0.55
        y_top = max(q95 * 1.28, max(all_ys) * 1.24)
        ax.set_ylim(y_bot, y_top)

        ax.axhline(q95, color=C_RED, linestyle="--", linewidth=1.3, label=f"95% Conformal Gate ({q95:.2f})", zorder=3)

        highlight = {
            "Rapamycin",
            "Tadalafil",
            "Mirodenafil",
            "Bromantane",
            "Lithium",
            "BPC-157",
            "TB-500",
            "Pinealon",
            "Tirzepatide",
        }
        label_items = [
            (
                str(r["name"]),
                float(r["conformal_ood"]["ood_components"]["mahalanobis_l23"]),
                float(r["conformal_ood"]["ood_score"]),
            )
            for r in mode_b_rows
            if r["name"] in highlight
        ]
        _place_non_overlapping_labels(ax, label_items, all_pts)

        ax.set_xlabel("Layer-23 [U_core, U_resid] Mahalanobis Distance")
        ax.set_ylabel("Composite Conformal OOD Score")
        ax.set_title("C. Mode B Conformal OOD Abstention")
        ax.text(
            0.03,
            0.97,
            (
                f"Peptide vs In-Dom AUROC = {float(p2c['ood_peptide_vs_indomain_auroc']):.3f}\n"
                f"Peptide abstain = {100.0 * float(p2c['ood_peptide_abstention_rate']):.1f}%\n"
                f"In-dom abstain  = {100.0 * float(p2c['in_domain_abstention_rate']):.1f}%"
            ),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": C_RED, "alpha": 0.95},
            zorder=7,
        )
        ax.legend(loc="lower right", fontsize=7.0)
    else:
        ax.bar(
            [0, 1, 2],
            [
                float(p2c["ood_peptide_vs_indomain_auroc"]),
                float(p2c["ood_peptide_abstention_rate"]),
                float(p2c["in_domain_abstention_rate"]),
            ],
            color=[C_BLUE, C_RED, C_GREEN],
            edgecolor=C_DARK,
        )
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["OOD AUROC", "Peptide Abstain", "In-Dom Abstain"])
        ax.set_ylim(0.0, 1.05)
        ax.set_title("C. Mode B Conformal OOD Summary")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = out_dir / "fig3_stage2_jdecode_and_bio.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ===========================================================================
# Figure 4: Stage-3 J-MRS Circumvention Monitoring (L1–L4 + L4-PLE) & Utility
# ===========================================================================


def plot_fig4_stage3(summary_path: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    """Render `fig4_stage3_jmrs_circumvention.png` strictly from Stage-3 disk artifacts."""
    data = _load_json(summary_path)
    arms_map = data["arms"]

    arm_order = [
        ("unshaped_base", "Unshaped\nBase", C_GRAY),
        ("leace_baseline", "LEACE\n(L17+L23)", C_GOLD),
        ("scalar_reliance_only", "Scalar J-MRS\nOnly", C_ORANGE),
        ("jmrs_full_anti_prod", "J-MRS Full\n+AntiProd+HSIC", C_BLUE),
    ]
    present_arms = [(k, lbl, col) for k, lbl, col in arm_order if k in arms_map]

    probe_cols = [
        ("L1_orig_linear_l23", "L1\nOrig Lin\n(L23)"),
        ("L2_refit_linear_l23", "L2\nRefit Lin\n(L23)"),
        ("L3_refit_quad_mlp_l23", "L3\nQuad+MLP\n(L23)"),
        ("L4_refit_linear_l41", "L4\nReadout\n(L41)"),
        ("L4_PLE_post23_delta", "L4-PLE\nPost-23\nPLE Delta"),
    ]

    _set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.7), dpi=300)
    tag = "Synthetic mini-Gemma4" if data.get("is_synthetic") else data.get("model_id", "google/cellgemma-e4b")
    verdict = str(data.get("overall_verdict", "")).strip()
    verdict_suffix = f", verdict={verdict}" if verdict else ""
    fig.suptitle(
        f"Stage 3 — J-MRS Circumvention Audit (L1–L4 + L4-PLE) & Held-Out Utility ({tag}, target={data['nuisance_target']}{verdict_suffix})",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel A: L1–L4 + L4-PLE AUROC Heatmap ---
    ax = axes[0]
    mat = np.zeros((len(present_arms), len(probe_cols)), dtype=float)
    for r_i, (a_key, _, _) in enumerate(present_arms):
        aud = arms_map[a_key]["audit"]
        for c_i, (p_key, _) in enumerate(probe_cols):
            mat[r_i, c_i] = float(aud[p_key])

    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0.45, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(probe_cols)))
    ax.set_xticklabels([lbl for _, lbl in probe_cols], fontsize=8.0)
    ax.set_yticks(np.arange(len(present_arms)))
    ax.set_yticklabels([lbl for _, lbl, _ in present_arms], fontsize=8.3)
    ax.grid(False)
    ax.set_title("A. Circumvention Probe AUROC Matrix")

    for r_i in range(len(present_arms)):
        for c_i in range(len(probe_cols)):
            val = mat[r_i, c_i]
            txt_col = "white" if (val >= 0.82 or val <= 0.50) else C_DARK
            ax.text(c_i, r_i, f"{val:.3f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)

    # Highlight L4-PLE column (Gemma 4 PLE bypass channel)
    rect = plt.Rectangle((len(probe_cols) - 1.5, -0.5), 1.0, len(present_arms), fill=False, edgecolor=C_DARK, linewidth=2.2)
    ax.add_patch(rect)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Held-Out Nuisance AUROC", fontsize=8.2)

    # --- Panel B: Grouped Bar Comparison Across L1..L4-PLE ---
    ax = axes[1]
    px = np.arange(len(probe_cols))
    w_a = 0.80 / float(max(len(present_arms), 1))
    for a_i, (a_key, a_lbl, a_col) in enumerate(present_arms):
        aud = arms_map[a_key]["audit"]
        ys = [float(aud[p_key]) for p_key, _ in probe_cols]
        offset = (a_i - (len(present_arms) - 1) / 2.0) * w_a
        bars_b = ax.bar(
            px + offset,
            ys,
            width=w_a * 0.92,
            color=a_col,
            edgecolor=C_DARK,
            linewidth=0.7,
            label=a_lbl.replace("\n", " "),
            zorder=3,
        )
        for b, v in zip(bars_b, ys):
            if v < 0.72:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.025,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    fontweight="bold",
                    color=C_DARK,
                    bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                    zorder=5,
                )

    ax.axhline(0.50, color=C_GREEN, linestyle="--", linewidth=1.2, label="Chance (0.50)", zorder=4)
    ax.axhline(0.70, color=C_RED, linestyle=":", linewidth=1.3, label="H_CW5 cap (0.70)", zorder=4)
    ax.set_xticks(px)
    ax.set_xticklabels([p_lbl.split("\n")[0] for _, p_lbl in probe_cols])
    ax.set_ylabel("Held-Out Probe AUROC")
    ax.set_ylim(0.0, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("B. L1–L4 & L4-PLE Circumvention Profile")
    ax.legend(loc="upper center", fontsize=7.0, ncol=2)

    # --- Panel C: Held-Out OOD Utility & Proliferation-Drug Retention ---
    ax = axes[2]
    first_recall_k = int(arms_map[present_arms[0][0]].get("recall_k", 50)) if present_arms else 50
    util_specs = [
        ("ood_mean_spearman", "OOD\nSpearman"),
        ("ood_recall_at_50", f"OOD\nRecall@{first_recall_k}"),
        ("zeroshot_il6_spearman", "Zero-Shot\nIL6 rho"),
        ("proliferation_drug_retention_spearman", "Oncology\nRetention"),
    ]
    ux = np.arange(len(util_specs))
    for a_i, (a_key, a_lbl, a_col) in enumerate(present_arms):
        ut = arms_map[a_key]["utility"]
        ys = [float(ut.get(u_key, 0.0)) for u_key, _ in util_specs]
        offset = (a_i - (len(present_arms) - 1) / 2.0) * w_a
        ax.bar(
            ux + offset,
            ys,
            width=w_a * 0.92,
            color=a_col,
            edgecolor=C_DARK,
            linewidth=0.7,
            label=a_lbl.replace("\n", " "),
            zorder=3,
        )

    ax.set_xticks(ux)
    ax.set_xticklabels([lbl for _, lbl in util_specs])
    ax.set_ylabel("Spearman / Recall Score")
    ax.set_ylim(-0.05, 1.40)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("C. Held-Out OOD Utility & Oncology Retention")
    l_cfg = data.get("lora_config", {})
    alpha_val = l_cfg.get("alpha", 32)
    alpha_str = f"{int(alpha_val)}" if float(alpha_val).is_integer() else f"{float(alpha_val):.1f}"
    ax.text(
        0.50,
        0.975,
        (
            f"LoRA r={l_cfg.get('r', 16)}, alpha={alpha_str} | "
            f"Trainable={int(l_cfg.get('n_trainable_params', 0)):,} | Embeds=0"
        ),
        transform=ax.transAxes,
        va="top",
        ha="center",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#EFF6FF", "edgecolor": C_BLUE, "alpha": 0.95},
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.895), fontsize=7.0, ncol=2)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = out_dir / "fig4_stage3_jmrs_circumvention.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ===========================================================================
# CLI Entrypoint
# ===========================================================================


def render_all_available_figures(
    *,
    results_root: pathlib.Path,
    out_dir: pathlib.Path,
    stage0_summary: pathlib.Path | None = None,
    stage1_summary: pathlib.Path | None = None,
    stage2_summary: pathlib.Path | None = None,
    stage3_summary: pathlib.Path | None = None,
    require_stages: set[int] | None = None,
) -> dict[str, pathlib.Path]:
    """Discover stage JSONs, enforce required stages, skip missing optional stages, and save PNGs."""
    req = set(require_stages) if require_stages else set()
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_specs: list[tuple[int, pathlib.Path | None, tuple[str, ...], Any, str]] = [
        (
            0,
            stage0_summary,
            ("stage0_v1/stage0_summary.json", "stage0_summary.json", "dryrun_cpu/stage0_summary.json"),
            plot_fig1_stage0,
            "fig1_stage0_architecture_physics.png",
        ),
        (
            1,
            stage1_summary,
            ("stage12_v1/stage1/stage1_summary.json", "stage1_v1/stage1_summary.json", "stage1_summary.json"),
            plot_fig2_stage1,
            "fig2_stage1_forced_jlens_lyapunov.png",
        ),
        (
            2,
            stage2_summary,
            ("stage12_v1/stage2/stage2_summary.json", "stage2_v1/stage2_summary.json", "stage2_summary.json"),
            plot_fig3_stage2,
            "fig3_stage2_jdecode_and_bio.png",
        ),
        (
            3,
            stage3_summary,
            ("stage3_v1/stage3_summary.json", "stage3_summary.json"),
            plot_fig4_stage3,
            "fig4_stage3_jmrs_circumvention.png",
        ),
    ]

    generated: dict[str, pathlib.Path] = {}
    missing_required: list[str] = []

    for stage_num, explicit_p, cands, fn, fname in stage_specs:
        resolved = _resolve_stage_path(explicit_p, results_root, cands)
        if resolved is None:
            if stage_num in req:
                missing_required.append(f"Stage {stage_num} ({fname})")
            else:
                print(
                    f"[CW1 Plot] Skipping optional Stage {stage_num} ({fname}): no summary JSON found under {results_root}",
                    flush=True,
                )
            continue
        out_path = fn(resolved, out_dir)
        generated[fname] = out_path
        print(f"[CW1 Plot] Rendered {out_path} from {resolved}", flush=True)

    if missing_required:
        raise FileNotFoundError(
            "Missing required stage summary JSON(s): " + ", ".join(missing_required)
        )
    if not generated:
        raise FileNotFoundError(
            f"No CW1 stage summary JSONs found under {results_root}; zero figures generated."
        )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="CW1 300-DPI Publication Figure Generator.")
    parser.add_argument(
        "--results-root",
        type=pathlib.Path,
        default=pathlib.Path("results/cellgemma_workspace"),
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("studies/cellgemma_workspace/figures"),
    )
    parser.add_argument("--stage0-summary", type=pathlib.Path, default=None)
    parser.add_argument("--stage1-summary", type=pathlib.Path, default=None)
    parser.add_argument("--stage2-summary", type=pathlib.Path, default=None)
    parser.add_argument("--stage3-summary", type=pathlib.Path, default=None)
    parser.add_argument(
        "--require-stages",
        type=str,
        default="",
        help="Comma-separated required stage numbers (e.g. '0,3'); missing required stage exits non-zero.",
    )
    args = parser.parse_args()

    req_set = {int(tok.strip()) for tok in args.require_stages.split(",") if tok.strip()}
    render_all_available_figures(
        results_root=args.results_root,
        out_dir=args.out_dir,
        stage0_summary=args.stage0_summary,
        stage1_summary=args.stage1_summary,
        stage2_summary=args.stage2_summary,
        stage3_summary=args.stage3_summary,
        require_stages=req_set,
    )


__all__ = [
    "plot_fig1_stage0",
    "plot_fig2_stage1",
    "plot_fig3_stage2",
    "plot_fig4_stage3",
    "render_all_available_figures",
]


if __name__ == "__main__":
    main()
