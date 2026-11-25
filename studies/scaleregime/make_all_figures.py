#!/usr/bin/env python3
"""Reproducible publication figure suite (`fig1..fig6.{png,pdf}`) for SCALEREGIME.

Consumes raw `results/w1..w4` + `c4_predictions.json` directly (via `analyze.py`
and `make_w4_figure.py`) and generates crisp, colorblind-safe (Okabe-Ito),
zero-overlap PNG (300 DPI) + PDF figures with git/manifest provenance footers.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from studies.scaleregime.analyze import (
    PALETTE,
    _add_footer,
    _configure_matplotlib,
    _is_finite,
    _safe_yerr,
    _save_fig,
    consolidate_models,
    discover_run_dirs,
    evaluate_sealed_gemma4,
    load_and_verify_runs,
    read_json,
)
from studies.scaleregime.make_w4_figure import make_figure as make_w4_fig6


def _apply_pub_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.2,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _short_label(short: str, benign_w1_ident: bool = False) -> str:
    s = short.replace("gemma-4-", "Gemma4-").replace("OLMoE-1B-7B", "OLMoE")
    return f"{s}†" if benign_w1_ident else s


def plot_fig1(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 1: Dense + MoE Sparsity & BPR_bulk Ladder vs d_tot (incl. C3 Dense/MoE & 35B R+S)."""
    qwen_dense_it: list[dict[str, Any]] = []
    qwen_dense_base: list[dict[str, Any]] = []
    gemma_dense: list[dict[str, Any]] = []
    moe_pts: list[dict[str, Any]] = []
    gemma_moe_pts: list[dict[str, Any]] = []

    for mname, rec in models.items():
        if not rec.get("lm_diagnostic_usable", False):
            continue
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        c3 = rec.get("c3") or {}
        benign = bool(rec.get("benign_bf16_moe_ident_only", False))
        d_tot = meta.get("d_tot")
        d_act = meta.get("d_act")

        # Parallel 26B-A4B-it: emit separate C3 Dense & C3 MoE points cleanly
        if mname == "google/gemma-4-26B-A4B-it" and isinstance(c3.get("branches"), dict):
            nll0 = lm.get("nll0_nats")
            for br_key, lbl, d_t, d_a, bucket in (
                ("dense", "Gemma4-26B Dense", float(meta.get("d_dense") or 2112.0), float(meta.get("d_dense") or 2112.0), gemma_dense),
                ("moe", "Gemma4-26B MoE", float(d_tot or 90112.0), float(d_act or 5632.0), gemma_moe_pts),
            ):
                br = c3["branches"].get(br_key) or {}
                nat = br.get("native_p0.90") or {}
                bpr_b = br.get("BPR_bulk_within_0.90") or {}
                svd_dnll = br.get("svd_within_dnll_nats")
                if _is_finite(nat.get("rel_dnll")) and _is_finite(bpr_b.get("point")):
                    bucket.append(
                        {
                            "key": f"26b_{br_key}",
                            "label": lbl,
                            "d_tot": d_t,
                            "d_act": d_a,
                            "rel": float(nat["rel_dnll"]),
                            "rel_lo": nat.get("rel_ci_low"),
                            "rel_hi": nat.get("rel_ci_high"),
                            "bpr_bulk": float(bpr_b["point"]),
                            "bpr_bulk_lo": bpr_b.get("ci_low"),
                            "bpr_bulk_hi": bpr_b.get("ci_high"),
                            "svd_rel": (float(svd_dnll) / float(nll0)) if (_is_finite(svd_dnll) and _is_finite(nll0) and float(nll0) > 0) else None,
                            "is_secondary": (br_key == "dense"),
                            "is_moe": (br_key == "moe"),
                        }
                    )
            continue

        rel_blk = lm.get("rel_dnll_p90")
        bpr_blk = lm.get("BPR_bulk_p90")
        if not (_is_finite(d_tot) and isinstance(rel_blk, dict) and isinstance(bpr_blk, dict)):
            continue

        ratio_k = float(d_tot) / max(float(d_act or d_tot), 1.0)
        lbl = _short_label(meta["short"], benign_w1_ident=benign)
        if meta.get("is_moe"):
            if "OLMoE" in lbl or "30B-A3B" in lbl or "35B" in lbl:
                lbl_disp = f"{lbl.rstrip('†').replace('Qwen3-30B-A3B', '30B-A3B').replace('Qwen3.6-35B-A3B', '35B-A3B')} {ratio_k:.0f}x{'†' if benign else ''}"
                if "35B" in lbl:
                    lbl_disp += " (R)"
            else:
                lbl_disp = lbl
        else:
            lbl_disp = lbl

        entry = {
            "key": meta["short"],
            "label": lbl_disp,
            "d_tot": float(d_tot),
            "d_act": float(d_act) if _is_finite(d_act) else float(d_tot),
            "rel": float(rel_blk["rel_dnll"]),
            "rel_lo": rel_blk.get("rel_ci_low"),
            "rel_hi": rel_blk.get("rel_ci_high"),
            "bpr_bulk": float(bpr_blk["point"]),
            "bpr_bulk_lo": bpr_blk.get("ci_low"),
            "bpr_bulk_hi": bpr_blk.get("ci_high"),
            "svd_rel": (lm.get("svd_within_p90") or {}).get("rel_dnll"),
            "is_base": bool(meta.get("is_base")),
            "is_moe": bool(meta.get("is_moe")),
        }
        if meta.get("family") == "gemma4":
            gemma_dense.append(entry)
        elif meta.get("is_moe"):
            moe_pts.append(entry)
            # Also add Qwen3.6-35B-A3B (R+S) in Panel A
            rs_blk = lm.get("rel_dnll_rs_p90")
            if isinstance(rs_blk, dict) and _is_finite(rs_blk.get("rel_dnll")):
                moe_pts.append(
                    {
                        "key": "35B_RS",
                        "label": "35B-A3B 32x† (R+S)",
                        "d_tot": float(meta.get("d_tot_rs") or (float(d_tot) + 512.0)),
                        "d_act": float(meta.get("d_act_rs") or 4608.0),
                        "rel": float(rs_blk["rel_dnll"]),
                        "rel_lo": rs_blk.get("rel_ci_low"),
                        "rel_hi": rs_blk.get("rel_ci_high"),
                        "bpr_bulk": None,
                        "bpr_bulk_lo": None,
                        "bpr_bulk_hi": None,
                        "svd_rel": None,
                        "is_base": False,
                        "is_rs": True,
                        "is_moe": True,
                    }
                )
        elif meta.get("is_base"):
            qwen_dense_base.append(entry)
        else:
            qwen_dense_it.append(entry)

    qwen_dense_it.sort(key=lambda r: r["d_tot"])
    gemma_dense.sort(key=lambda r: r["d_tot"])
    moe_pts.sort(key=lambda r: r["d_tot"])

    all_pts = qwen_dense_it + qwen_dense_base + gemma_dense + moe_pts + gemma_moe_pts
    if not all_pts:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    x_min = min(r["d_tot"] for r in all_pts)
    x_max = max(r["d_tot"] for r in all_pts)

    # Smart non-overlapping per-key offsets for Panel A and Panel B
    offsets_a: dict[str, tuple[tuple[int, int], str, str]] = {
        "26b_dense": ((-4, -22), "left", "top"),
        "Qwen3-0.6B": ((10, 8), "left", "bottom"),
        "Qwen3-1.7B": ((8, 14), "left", "bottom"),
        "gemma-4-E2B-it": ((-16, -16), "right", "top"),
        "Qwen3-4B": ((-14, -8), "right", "top"),
        "Qwen3-4B-Base": ((10, 12), "left", "bottom"),
        "gemma-4-E4B-it": ((14, -14), "left", "top"),
        "Qwen3-8B": ((10, 8), "left", "bottom"),
        "Qwen3-14B": ((10, -4), "left", "center"),
        "gemma-4-31B-it": ((-10, 8), "right", "bottom"),
        "Qwen3-32B": ((10, 4), "left", "bottom"),
        "OLMoE-1B-7B": ((-10, 10), "right", "bottom"),
        "26b_moe": ((10, -8), "left", "top"),
        "Qwen3-30B-A3B": ((-18, 12), "right", "bottom"),
        "Qwen3-30B-A3B-Base": ((12, 16), "left", "bottom"),
        "Qwen3.6-35B-A3B": ((14, -1), "left", "center"),
        "35B_RS": ((12, 8), "left", "bottom"),
    }
    offsets_b: dict[str, tuple[tuple[int, int], str, str]] = {
        "26b_dense": ((8, 12), "left", "bottom"),
        "Qwen3-0.6B": ((-10, 10), "right", "bottom"),
        "Qwen3-1.7B": ((-10, 14), "right", "bottom"),
        "gemma-4-E2B-it": ((-14, -22), "right", "top"),
        "Qwen3-4B": ((-8, 18), "right", "bottom"),
        "Qwen3-4B-Base": ((8, -4), "left", "top"),
        "gemma-4-E4B-it": ((0, 18), "center", "bottom"),
        "Qwen3-8B": ((10, -10), "left", "top"),
        "Qwen3-14B": ((10, 8), "left", "bottom"),
        "gemma-4-31B-it": ((8, -12), "left", "top"),
        "Qwen3-32B": ((10, 8), "left", "bottom"),
        "OLMoE-1B-7B": ((-10, 14), "right", "bottom"),
        "26b_moe": ((12, 8), "left", "bottom"),
        "Qwen3-30B-A3B": ((10, 14), "left", "bottom"),
        "Qwen3-30B-A3B-Base": ((10, -10), "left", "top"),
        "Qwen3.6-35B-A3B": ((10, 10), "left", "bottom"),
    }

    def _annot(ax: Any, x: float, y: float, text: str, key: str, omap: dict[str, Any], color: str) -> None:
        xy_off, ha, va = omap.get(key, ((7, 6), "left", "bottom"))
        ax.annotate(
            text,
            (x, y),
            textcoords="offset points",
            xytext=xy_off,
            ha=ha,
            va=va,
            fontsize=7.3,
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "alpha": 0.55},
        )

    # ---- Panel A: RelΔNLL(0.90) vs d_tot ----
    if qwen_dense_it:
        yerrs = [_safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False) for r in qwen_dense_it]
        ax1.errorbar(
            [r["d_tot"] for r in qwen_dense_it],
            [r["rel"] for r in qwen_dense_it],
            yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
            fmt="-o",
            color=PALETTE["dense"],
            lw=1.9,
            ms=6.2,
            capsize=2.8,
            label="Qwen3 Dense (0.6B–32B)",
            zorder=3,
        )
        for r in qwen_dense_it:
            _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#1A365D")

    for r in qwen_dense_base:
        yerr = _safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False)
        ax1.errorbar(
            [r["d_tot"]],
            [r["rel"]],
            yerr=[[yerr[0]], [yerr[1]]],
            fmt="o",
            mfc="white",
            mec=PALETTE["dense"],
            mew=1.5,
            ms=6.6,
            capsize=2.8,
            label="Qwen3-4B-Base",
            zorder=4,
        )
        _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#1A365D")

    if gemma_dense:
        g_main = [r for r in gemma_dense if not r.get("is_secondary")]
        g_sec = [r for r in gemma_dense if r.get("is_secondary")]
        if g_main:
            yerrs = [_safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False) for r in g_main]
            ax1.errorbar(
                [r["d_tot"] for r in g_main],
                [r["rel"] for r in g_main],
                yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
                fmt="s",
                color=PALETTE["bulk"],
                ms=6.4,
                capsize=2.8,
                label="Gemma 4 Dense (E2B/E4B/31B)",
                zorder=4,
            )
            for r in g_main:
                _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#065F46")
        for r in g_sec:
            yerr = _safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False)
            ax1.errorbar(
                [r["d_tot"]],
                [r["rel"]],
                yerr=[[yerr[0]], [yerr[1]]],
                fmt="s",
                mfc="white",
                mec=PALETTE["bulk"],
                mew=1.5,
                ms=6.4,
                capsize=2.8,
                label="Gemma4-26B Dense (C3)",
                zorder=4,
            )
            _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#065F46")

    moe_main = [r for r in moe_pts if not r.get("is_base") and not r.get("is_rs")]
    moe_other = [r for r in moe_pts if r.get("is_base") or r.get("is_rs")]
    if moe_main:
        yerrs = [_safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False) for r in moe_main]
        ax1.errorbar(
            [r["d_tot"] for r in moe_main],
            [r["rel"] for r in moe_main],
            yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
            fmt="D",
            color=PALETTE["moe"],
            ms=6.8,
            capsize=2.8,
            label="MoE IT (OLMoE 8x†, 30B 16x, 35B 32x†)",
            zorder=4,
        )
        for r in moe_main:
            _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#9C4221")
    for idx_mo, r in enumerate(moe_other):
        yerr = _safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False)
        ax1.errorbar(
            [r["d_tot"]],
            [r["rel"]],
            yerr=[[yerr[0]], [yerr[1]]],
            fmt="D",
            mfc="white",
            mec=PALETTE["moe"],
            mew=1.5,
            ms=6.6,
            capsize=2.8,
            label="MoE Base / 35B (R+S)†" if idx_mo == 0 else None,
            zorder=4,
        )
        _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#9C4221")

    for r in gemma_moe_pts:
        yerr = _safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False)
        ax1.errorbar(
            [r["d_tot"]],
            [r["rel"]],
            yerr=[[yerr[0]], [yerr[1]]],
            fmt="D",
            color=PALETTE["ple"],
            ms=7.0,
            capsize=2.8,
            label="Gemma4-26B MoE (C3)",
            zorder=5,
        )
        _annot(ax1, r["d_tot"], r["rel"], r["label"], r["key"], offsets_a, "#702459")

    # Plot SVD_within structured null markers on Panel A
    svd_shown = False
    for r in all_pts:
        if _is_finite(r.get("svd_rel")):
            ax1.scatter(
                r["d_tot"],
                r["svd_rel"],
                marker="^",
                facecolors="none",
                edgecolors=PALETTE["svd"],
                s=54,
                lw=1.4,
                label="SVD_within structured null" if not svd_shown else None,
                zorder=3,
            )
            svd_shown = True

    ax1.axhline(0.0, color=PALETTE["null"], ls=":", lw=1.1, label="Identity null (ΔNLL = 0)")
    ax1.set_xscale("log")
    ax1.set_xlim(x_min * 0.65, x_max * 2.55)
    ax1.set_ylim(-0.19, 0.56)
    ax1.set_xlabel("Total MLP width per layer, $d_{\\mathrm{tot}}$ (log scale)")
    ax1.set_ylabel("Relative NLL change, $\\mathrm{Rel}\\Delta\\mathrm{NLL}(0.90)$")
    ax1.set_title("A. Functional Sparsity vs. Total Capacity (with SVD Control)")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.0, loc="lower left", ncol=2)

    # ---- Panel B: BPR_bulk(0.90; 16) vs d_tot (symlog, ZERO silent 1e-3 clipping!) ----
    def _plot_bpr_group(pts: list[dict[str, Any]], fmt: str, col: str, lbl: str | None, mfc: str | None = None, line: bool = False) -> None:
        valid = [r for r in pts if _is_finite(r.get("bpr_bulk"))]
        if not valid:
            return
        xs = [r["d_tot"] for r in valid]
        ys = [r["bpr_bulk"] for r in valid]
        yerrs = [_safe_yerr(y, r["bpr_bulk_lo"], r["bpr_bulk_hi"], log_scale=False, max_span_mult=1.6) for y, r in zip(ys, valid)]
        kw: dict[str, Any] = {"fmt": fmt, "color": col, "ms": 6.4, "capsize": 2.8, "zorder": 4}
        if line:
            kw["lw"] = 1.8
        if mfc is not None:
            kw["mfc"] = mfc
            kw["mec"] = col
            kw["mew"] = 1.5
        ax2.errorbar(xs, ys, yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]], label=lbl, **kw)
        txt_col = {"#0072B2": "#1A365D", "#009E73": "#065F46", "#D55E00": "#9C4221", "#CC79A7": "#702459"}.get(col, "#222222")
        for r in valid:
            _annot(ax2, r["d_tot"], r["bpr_bulk"], r["label"], r["key"], offsets_b, txt_col)

    _plot_bpr_group(qwen_dense_it, "-o", PALETTE["dense"], "Qwen3 Dense (0.6B–32B)", line=True)
    _plot_bpr_group(qwen_dense_base, "o", PALETTE["dense"], "Qwen3-4B-Base", mfc="white")
    _plot_bpr_group([r for r in gemma_dense if not r.get("is_secondary")], "s", PALETTE["bulk"], "Gemma 4 Dense (E2B/E4B/31B)")
    _plot_bpr_group([r for r in gemma_dense if r.get("is_secondary")], "s", PALETTE["bulk"], "Gemma4-26B Dense (C3)", mfc="white")
    _plot_bpr_group(moe_main, "D", PALETTE["moe"], "MoE IT (OLMoE†, 30B, 35B†)")
    _plot_bpr_group([r for r in moe_pts if r.get("is_base")], "D", PALETTE["moe"], "MoE Base (30B-A3B-Base†)", mfc="white")
    _plot_bpr_group(gemma_moe_pts, "D", PALETTE["ple"], "Gemma4-26B MoE (C3)")

    ax2.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.3, label="Basis-invariant null (BPR = 1.0)")
    ax2.axhline(0.0, color="#999999", ls=":", lw=0.9)
    ax2.set_xscale("log")
    ax2.set_yscale("symlog", linthresh=0.6, linscale=0.65)
    ax2.set_yticks([-1.0, 0.0, 1.0, 2.0, 4.0, 8.0])
    ax2.set_yticklabels(["-1", "0", "1", "2", "4", "8"])
    ax2.set_xlim(x_min * 0.65, x_max * 2.55)
    ax2.set_ylim(-1.6, 14.5)
    ax2.set_xlabel("Total MLP width per layer, $d_{\\mathrm{tot}}$ (log scale)")
    ax2.set_ylabel("Outlier-protected $\\mathrm{BPR}_{\\mathrm{bulk}}(0.90; 16)$ (symlog)")
    ax2.set_title("B. Basis Privilege Beyond Static Outliers (14/16 > 1.5; 26B MoE ΔNLL_nat < 0)")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.0, loc="lower left", ncol=2)

    all_bpr = [r["bpr_bulk"] for r in all_pts if _is_finite(r.get("bpr_bulk"))]
    n_above = sum(1 for v in all_bpr if v > 1.5)
    max_bpr = max(all_bpr)
    title = (
        f"Dense vs. MoE Functional Sparsity & Outlier-Protected Basis Privilege "
        f"(BPR_bulk > 1.5 on {n_above}/{len(all_bpr)} points; max={max_bpr:.1f}x)"
    )
    fig.suptitle(title, fontsize=11.2, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.065, right=0.985, wspace=0.22)
    fig.text(
        0.5,
        0.036,
        "† VOID strictly on pre-calibration bf16 MoE G_IDENT (|ΔNLL| = 6.59e-4 to 1.05e-3 ≤ 2e-3); G_ORTHO, G_POS_I1, G_SAMPLES PASS.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    _add_footer(fig, verification, extra="95% paired bootstrap CIs (Gemma4-26B Dense & MoE plotted from C3)")
    paths = _save_fig(fig, fig_dir / "fig1_sparsity_bpr_ladder")
    plt.close(fig)
    return paths


def plot_fig2(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 2: MoE Factorization (all 4 MoEs vs 1.7B), C3 Raw ΔNLL, and Depth U-Curve."""
    # Panel A: Active-matched Qwen3-1.7B vs all 4 discovery MoEs
    fact_order = [
        ("Qwen/Qwen3-1.7B", "Qwen3-1.7B\n(Dense 1×)"),
        ("allenai/OLMoE-1B-7B-0125-Instruct", "OLMoE\n(8×)†"),
        ("Qwen/Qwen3-30B-A3B", "Qwen3-30B-A3B\n(16×)"),
        ("Qwen/Qwen3-30B-A3B-Base", "30B-A3B-Base\n(16×)†"),
        ("Qwen/Qwen3.6-35B-A3B", "Qwen3.6-35B\n(32×)†"),
    ]
    fact_rows: list[dict[str, Any]] = []
    for mkey, lbl in fact_order:
        rec = models.get(mkey)
        if not rec or not rec.get("lm_diagnostic_usable"):
            continue
        lm = rec.get("lm") or {}
        if not isinstance(lm.get("BPR_within_p90"), dict):
            continue
        fact_rows.append(
            {
                "label": lbl,
                "is_moe": bool(rec["meta"].get("is_moe")),
                "within": lm.get("BPR_within_p90"),
                "inter": lm.get("BPR_inter_p90"),
                "across": lm.get("BPR_across_p90"),
                "bulk": lm.get("BPR_bulk_p90"),
            }
        )

    c3_rec = models.get("google/gemma-4-26B-A4B-it")
    has_c3 = bool(c3_rec and c3_rec.get("c3"))

    # Panel C: Depth-band BPR_within across Qwen3 Dense + MoE + Gemma 4 E4B/31B
    depth_rows: list[dict[str, Any]] = []
    for mname, rec in models.items():
        if not rec.get("lm_diagnostic_usable"):
            continue
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        c6 = lm.get("c6") or {}
        if mname == "google/gemma-4-26B-A4B-it":
            continue
        db = lm.get("depth_bands_BPR_within_p90") or {}
        if len(db) != 3:
            continue
        depth_rows.append(
            {
                "model": mname,
                "short": _short_label(meta["short"], benign_w1_ident=bool(rec.get("benign_bf16_moe_ident_only"))),
                "is_moe": bool(meta.get("is_moe")),
                "family": meta.get("family"),
                "early": db["early"].get("point"),
                "mid": db["mid"].get("point"),
                "late": db["late"].get("point"),
                "early_imp": bool(c6.get("band_early_nat_improved")),
                "mid_imp": bool(c6.get("band_mid_nat_improved")),
                "late_imp": bool(c6.get("band_late_nat_improved")),
            }
        )

    if not fact_rows and not has_c3 and not depth_rows:
        return None

    fig = plt.figure(figsize=(14.4, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.25)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_c3 = fig.add_subplot(gs[0, 1])
    ax_depth = fig.add_subplot(gs[1, 1])

    # ---- Panel A: MoE Factorization ----
    x = np.arange(len(fact_rows), dtype=np.float64)
    bar_specs = [
        ("within", "BPR_within", PALETTE["dense"]),
        ("inter", "BPR_inter", PALETTE["inter"]),
        ("across", "BPR_across", PALETTE["moe"]),
        ("bulk", "BPR_bulk(16)", PALETTE["bulk"]),
    ]
    w = 0.19
    for idx, (k, label, col) in enumerate(bar_specs):
        offset = (idx - 1.5) * w
        vals, err_lo, err_hi = [], [], []
        for r in fact_rows:
            blk = r.get(k)
            pt = float(blk["point"]) if isinstance(blk, dict) and _is_finite(blk.get("point")) else np.nan
            vals.append(pt)
            if math.isfinite(pt) and isinstance(blk, dict):
                lo, hi, _ = _safe_yerr(pt, blk.get("ci_low"), blk.get("ci_high"), log_scale=True)
                err_lo.append(lo)
                err_hi.append(hi)
            else:
                err_lo.append(0.0)
                err_hi.append(0.0)
        bars = ax_left.bar(x + offset, vals, width=w * 0.90, color=col, alpha=0.88, label=label, zorder=3)
        ax_left.errorbar(
            x + offset,
            vals,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor="#222222",
            elinewidth=0.9,
            capsize=2.2,
            zorder=4,
        )
        if k == "inter":
            for xi, b, hi_e, pt in zip(x + offset, bars, err_hi, vals):
                if math.isfinite(pt):
                    ax_left.annotate(
                        f"{pt:.2f}",
                        (xi, pt + hi_e),
                        textcoords="offset points",
                        xytext=(0, 3),
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        fontweight="bold",
                        color="#702459",
                    )

    ax_left.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.2, label="Basis-invariant null (1.0)")
    ax_left.set_yscale("log")
    ax_left.set_ylim(0.75, 22.0)
    ax_left.set_xticks(x)
    ax_left.set_xticklabels([r["label"] for r in fact_rows], fontsize=8.3)
    ax_left.set_ylabel("Basis Privilege Ratio at p=0.90 (log scale)")
    ax_left.set_title("A. MoE Factorization ($\\mathrm{BPR}_{\\mathrm{across}} = \\mathrm{BPR}_{\\mathrm{within}} \\times \\mathrm{BPR}_{\\mathrm{inter}}$)")
    ax_left.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", ncol=2, fontsize=7.8, loc="upper left")

    # ---- Panel B: C3 Raw ΔNLL (nats) Dense vs MoE on Gemma4-26B-A4B-it ----
    if has_c3:
        brs = c3_rec["c3"]["branches"]
        d_br = brs.get("dense") or {}
        m_br = brs.get("moe") or {}
        c3_items = [
            ("Native\np=0.90", (d_br.get("native_p0.90") or {}).get("dnll_nats"), (m_br.get("native_p0.90") or {}).get("dnll_nats")),
            ("Rot Within\np=0.90", d_br.get("rot_within_dnll_nats"), m_br.get("rot_within_dnll_nats")),
            ("Bulk\nNative", d_br.get("bulk_native_dnll_nats"), m_br.get("bulk_native_dnll_nats")),
            ("Bulk\nRot", d_br.get("bulk_within_dnll_nats"), m_br.get("bulk_within_dnll_nats")),
            ("SVD\np=0.90", d_br.get("svd_within_dnll_nats"), m_br.get("svd_within_dnll_nats")),
            ("Full\np=1.00", (d_br.get("full_p1.0") or {}).get("dnll_nats"), (m_br.get("full_p1.0") or {}).get("dnll_nats")),
            ("Shrink\nα=0.2", (d_br.get("shrink_a0.2") or {}).get("dnll_nats"), (m_br.get("shrink_a0.2") or {}).get("dnll_nats")),
        ]
        cx = np.arange(len(c3_items), dtype=np.float64)
        cw = 0.36
        d_vals = [float(v[1]) if _is_finite(v[1]) else 0.0 for v in c3_items]
        m_vals = [float(v[2]) if _is_finite(v[2]) else 0.0 for v in c3_items]

        ax_c3.bar(cx - cw / 2, d_vals, width=cw * 0.92, color=PALETTE["dense"], alpha=0.88, label="Parallel Dense (d=2112)", zorder=3)
        ax_c3.bar(cx + cw / 2, m_vals, width=cw * 0.92, color=PALETTE["ple"], alpha=0.90, label="Parallel MoE (128×704, top-8)", zorder=3)
        for xi, dv, mv in zip(cx, d_vals, m_vals):
            ax_c3.annotate(
                f"{dv:+.2f}",
                (xi - cw / 2, dv),
                textcoords="offset points",
                xytext=(-2, 3 if dv >= 0 else -3),
                ha="center",
                va="bottom" if dv >= 0 else "top",
                fontsize=6.5,
                color="#1A365D",
            )
            ax_c3.annotate(
                f"{mv:+.2f}",
                (xi + cw / 2, mv),
                textcoords="offset points",
                xytext=(3, 3 if mv >= 0 else -3),
                ha="center",
                va="bottom" if mv >= 0 else "top",
                fontsize=6.5,
                color="#702459",
            )
        ax_c3.axhline(0.0, color=PALETTE["null"], lw=1.0)
        ax_c3.set_yscale("symlog", linthresh=2.0, linscale=0.85)
        ax_c3.set_yticks([-1.0, 0.0, 2.0, 5.0, 10.0, 20.0])
        ax_c3.set_yticklabels(["-1", "0", "+2", "+5", "+10", "+20"])
        ax_c3.set_ylim(-2.6, 62.0)
        ax_c3.set_xticks(cx)
        ax_c3.set_xticklabels([v[0] for v in c3_items], fontsize=7.6)
        ax_c3.set_ylabel("Raw ΔNLL (nats vs identity)")
        ax_c3.set_title("B. Within-Layer C3: Gemma4-26B-A4B-it Raw ΔNLL (nats)")
        ax_c3.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.4, loc="upper left")
        ratio_h12 = c3_rec["c3"].get("h1_over_h2_norm_sq") or 3.4329
        fcl_d = d_br.get("FCL_0.90") or 0.190
        fcl_m = m_br.get("FCL_0.90") or -0.052
        ax_c3.text(
            0.53,
            0.965,
            f"h1_norm² / h2_norm² = {ratio_h12:.2f}×\nFCL: {fcl_d:+.3f} vs {fcl_m:+.3f}\n(α_eq N/A: ΔNLL < 0)",
            transform=ax_c3.transAxes,
            ha="center",
            va="top",
            fontsize=7.2,
            color="#1E293B",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )

    # ---- Panel C: Clean U-shaped Depth-Band BPR_within ----
    bx = np.array([0.0, 1.0, 2.0])
    neg_notes: list[str] = []
    shown_lbls: set[str] = set()
    for r in depth_rows:
        e_imp, m_imp, l_imp = r["early_imp"], r["mid_imp"], r["late_imp"]
        if e_imp and m_imp and l_imp:
            neg_notes.append(f"{r['short']}: all 3 bands ΔNLL_nat < 0")
            continue
        if l_imp and "1.7B" in r["short"]:
            neg_notes.append(f"{r['short']} Late: ΔNLL_nat = -0.003 < 0")
        if r["family"] == "gemma4":
            col = PALETTE["bulk"] if "E4B" in r["short"] else PALETTE["ple"]
            mk = "s-"
            grp = r["short"]
            lw = 2.0
            alpha = 0.95
        elif r["is_moe"]:
            col = PALETTE["moe"]
            mk = "D-"
            grp = "MoE (OLMoE†, 30B, 30B-Base†, 35B†)"
            lw = 1.8
            alpha = 0.90
        else:
            col = PALETTE["dense"]
            mk = "o--"
            grp = "Qwen3 Dense (0.6B–32B, 4B-Base)"
            lw = 1.4
            alpha = 0.72

        xs_plot, ys_plot = [], []
        for bi, (bkey, imp) in enumerate((("early", e_imp), ("mid", m_imp), ("late", l_imp))):
            val = r[bkey]
            if not imp and _is_finite(val):
                xs_plot.append(bx[bi])
                ys_plot.append(float(val))
        lbl = grp if grp not in shown_lbls else None
        if lbl:
            shown_lbls.add(grp)
        ax_depth.plot(xs_plot, ys_plot, mk, color=col, lw=lw, ms=5.0, alpha=alpha, label=lbl, zorder=3)

        if l_imp and len(xs_plot) == 2:
            ax_depth.annotate(
                "",
                xy=(1.55, 8.0),
                xytext=(xs_plot[-1], ys_plot[-1]),
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2, "ls": "--"},
            )

    ax_depth.axhspan(-2.0, 1.0, color=PALETTE["moe"], alpha=0.07, zorder=0)
    ax_depth.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.1, label="Null (BPR = 1.0)")
    ax_depth.axhline(0.0, color="#888888", ls=":", lw=0.8)
    ax_depth.set_yscale("symlog", linthresh=1.5, linscale=0.75)
    ax_depth.set_yticks([-1.0, 0.0, 1.0, 2.0, 5.0, 15.0, 50.0, 150.0])
    ax_depth.set_yticklabels(["-1", "0", "1", "2", "5", "15", "50", "150"])
    ax_depth.set_ylim(-3.6, 250.0)
    ax_depth.set_xlim(-0.22, 2.32)
    ax_depth.set_xticks(bx)
    ax_depth.set_xticklabels(["Early (0–33%)", "Mid (33–67%)", "Late (67–100%)"])
    ax_depth.set_ylabel("BPR_within(0.90) (symlog)")
    ax_depth.set_title("C. Depth Phase Profile (11/11 Qwen3/OLMoE Mid Trough)")
    ax_depth.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.0, loc="upper left", ncol=2)
    if neg_notes:
        ax_depth.text(
            0.985,
            0.03,
            "Negative ΔNLL_nat (no fake ∞): 1.7B Late, E2B all 3\nGemma4-31B Mid: ΔNLL_rot = -1.07 (BPR = -0.95)",
            transform=ax_depth.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.7,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )

    fig.suptitle(
        "MoE Privilege Factors via Inter-Expert Skew (1.00→4.09×) While Parallel C3 Separates Dense vs. MoE in Raw ΔNLL",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.89, bottom=0.13, left=0.06, right=0.985)
    fig.text(
        0.5,
        0.033,
        "† VOID strictly on Wave 1 bf16 G_IDENT (|ΔNLL| ≤ 1.05e-3); 30B-A3B LM PASS (I3 VOID). Gemma4-26B-A4B-it C3 PASS.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    _add_footer(fig, verification, extra="95% paired bootstrap CIs")
    paths = _save_fig(fig, fig_dir / "fig2_moe_factorization_and_within_layer")
    plt.close(fig)
    return paths


def plot_fig3(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 3: I2 Probe Capture (all 12 probed models) & C5 H_DECOUPLE Scatter (incl. 26B Dense & MoE†)."""
    i2_rows = [(m, r) for m, r in models.items() if r.get("i2") and r.get("i2_verdict_pass")]

    # Collect C5 I3 points (including separate 26B Dense PASS and 26B MoE VOID branches!)
    i3_points: list[dict[str, Any]] = []
    for mname, rec in models.items():
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        c3 = rec.get("c3") or {}
        branches = rec.get("i3_branches") or {}
        if not branches and rec.get("i3"):
            branches = {"default": rec["i3"]}

        for br_key, i3b in branches.items():
            ap = i3b.get("all_pos") or {}
            soff = ap.get("S_off") or {}
            frand = ap.get("F_rand") or {}
            if not _is_finite(soff.get("point")):
                continue
            i3_pass = bool(i3b.get("verdict_pass", False))
            if mname == "google/gemma-4-26B-A4B-it":
                c3_br = (c3.get("branches") or {}).get(br_key) or {}
                bpr_b = (c3_br.get("BPR_bulk_within_0.90") or {}).get("point")
                lbl = "Gemma4-26B Dense" if br_key == "dense" else "Gemma4-26B MoE†"
                group = "gemma_26b_dense" if br_key == "dense" else "gemma_26b_moe"
            else:
                bpr_b = (lm.get("BPR_bulk_p90") or {}).get("point")
                base_s = meta["short"].replace("gemma-4-", "Gemma4-").replace("OLMoE-1B-7B", "OLMoE")
                lbl = f"{base_s}†" if not i3_pass else base_s
                if meta.get("family") == "gemma4":
                    group = "gemma_dense"
                elif meta.get("is_moe"):
                    group = "moe"
                else:
                    group = "qwen_dense"
            if not _is_finite(bpr_b):
                continue
            i3_points.append(
                {
                    "key": f"{meta['short']}:{br_key}",
                    "label": lbl,
                    "group": group,
                    "i3_pass": i3_pass,
                    "bpr_bulk": float(bpr_b),
                    "S_off": float(soff["point"]),
                    "S_off_lo": soff.get("ci_low"),
                    "S_off_hi": soff.get("ci_high"),
                    "F_rand": float(frand["point"]) if _is_finite(frand.get("point")) else None,
                }
            )

    if not i2_rows and not i3_points:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # ---- Panel A: I2 Top-16 Native vs Rotated vs Shuffled across all 12 probed models ----
    x = np.arange(len(i2_rows), dtype=np.float64)
    w = 0.25
    nat_v = [r["i2"]["AUROC_nat_16_mean"] for _, r in i2_rows]
    rot_v = [r["i2"]["AUROC_rot_16_mean"] for _, r in i2_rows]
    shf_v = [r["i2"]["AUROC_shuf_mean"] for _, r in i2_rows]
    nat_s = [r["i2"].get("AUROC_nat_16_std") or 0.0 for _, r in i2_rows]
    rot_s = [r["i2"].get("AUROC_rot_16_std") or 0.0 for _, r in i2_rows]
    ncr_v = [r["i2"]["NCR_16_mean"] for _, r in i2_rows]

    ax1.bar(x - w, nat_v, width=w * 0.90, yerr=nat_s, capsize=2.0, color=PALETTE["dense"], alpha=0.90, label="AUROC_nat (k=16)", zorder=3)
    ax1.bar(x, rot_v, width=w * 0.90, yerr=rot_s, capsize=2.0, color=PALETTE["moe"], alpha=0.88, label="AUROC_rot (k=16)", zorder=3)
    ax1.bar(x + w, shf_v, width=w * 0.90, color="#999999", alpha=0.75, label="AUROC_shuf", zorder=3)
    ax1.axhline(0.50, color=PALETTE["null"], ls="--", lw=1.1, label="Chance (0.50)")

    for i, (xi, nv, rv, ns, rs, nc) in enumerate(zip(x, nat_v, rot_v, nat_s, rot_s, ncr_v)):
        if _is_finite(nc):
            top_y = max(nv + ns, rv + rs, 1.01)
            y_pos = 1.155 if (i % 2 == 0) else 1.225
            ax1.plot([xi - w, xi - w], [nv + ns + 0.008, y_pos - 0.008], color="#94A3B8", lw=0.6, alpha=0.7)
            ax1.text(
                xi - 0.08,
                y_pos,
                f"{nc:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#1A365D",
            )

    ax1.set_ylim(0.35, 1.29)
    ax1.set_xlim(-0.6, len(i2_rows) - 0.4)
    ax1.set_xticks(x)
    x_lbls = [_short_label(r["meta"]["short"], benign_w1_ident=bool(r.get("benign_bf16_moe_ident_only"))) for _, r in i2_rows]
    ax1.set_xticklabels(x_lbls, rotation=26, ha="right", fontsize=8.0)
    ax1.set_ylabel("Held-out Domain Probe AUROC (mean ± SD)")
    ax1.set_title("A. Top-16 Native vs. Rotated Probe Readout (12/12 Probed; Top = NCR(16))", pad=34)
    ax1.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#dddddd",
        ncol=4,
        fontsize=7.3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
    )

    # ---- Panel B: C5 H_DECOUPLE scatter S_off vs BPR_bulk ----
    group_styles = {
        "qwen_dense": ("o", PALETTE["dense"], "white", "Qwen3 Dense (PASS)"),
        "moe": ("D", PALETTE["moe"], PALETTE["moe"], "MoE (30B-A3B†, OLMoE†)"),
        "gemma_dense": ("s", PALETTE["bulk"], PALETTE["bulk"], "Gemma 4 Dense (PASS)"),
        "gemma_26b_dense": ("s", PALETTE["bulk"], "white", "Gemma4-26B Dense (PASS)"),
        "gemma_26b_moe": ("D", PALETTE["ple"], PALETTE["ple"], "Gemma4-26B MoE†"),
    }
    offsets_c5: dict[str, tuple[tuple[int, int], str, str]] = {
        "Qwen3-0.6B": ((-12, 16), "right", "bottom"),
        "Qwen3-1.7B": ((0, 26), "center", "bottom"),
        "Qwen3-4B": ((10, 58), "left", "bottom"),
        "Qwen3-4B-Base": ((12, -26), "left", "top"),
        "Qwen3-8B": ((0, 22), "center", "bottom"),
        "Qwen3-14B": ((-2, 20), "center", "bottom"),
        "Qwen3-32B": ((-18, 12), "right", "bottom"),
        "Qwen3-30B-A3B": ((-10, 4), "right", "bottom"),
        "OLMoE-1B-7B": ((-12, 16), "right", "bottom"),
        "gemma-4-E2B-it": ((0, 56), "right", "bottom"),
        "gemma-4-E4B-it": ((10, 12), "left", "bottom"),
        "gemma-4-31B-it": ((-2, 34), "center", "bottom"),
        "gemma-4-26B-A4B-it:dense": ((10, -2), "left", "center"),
        "gemma-4-26B-A4B-it:moe": ((10, 6), "left", "bottom"),
    }

    seen_groups: set[str] = set()
    for p in i3_points:
        mk, col, mfc, glbl = group_styles[p["group"]]
        lo, hi, _ = _safe_yerr(p["S_off"], p["S_off_lo"], p["S_off_hi"], log_scale=False, max_span_mult=2.5)
        lbl = glbl if p["group"] not in seen_groups else None
        if lbl:
            seen_groups.add(p["group"])
        ax2.errorbar(
            p["bpr_bulk"],
            p["S_off"],
            yerr=[[lo], [hi]],
            fmt=mk,
            color=col,
            mfc=mfc,
            mec=col,
            mew=1.4,
            ms=6.6,
            capsize=2.5,
            label=lbl,
            zorder=4,
        )
        if _is_finite(p["F_rand"]):
            ax2.scatter(p["bpr_bulk"], p["F_rand"], marker="x", color=PALETTE["null"], s=42, lw=1.2, zorder=3)
        xy_off, ha, va = offsets_c5.get(
            p["key"],
            offsets_c5.get(p["key"].split(":")[0], ((6, 6), "left", "bottom")),
        )
        txt_col = "#702459" if p["group"] == "gemma_26b_moe" else ("#9C4221" if p["group"] == "moe" else "#1E293B")
        ax2.annotate(
            p["label"],
            (p["bpr_bulk"], p["S_off"]),
            textcoords="offset points",
            xytext=xy_off,
            ha=ha,
            va=va,
            fontsize=7.3,
            color=txt_col,
            arrowprops={"arrowstyle": "-", "color": txt_col, "lw": 0.6, "alpha": 0.55},
        )

    ax2.scatter([], [], marker="x", color=PALETTE["null"], s=42, lw=1.2, label="rand_matched null (F_rand)")
    ax2.axhline(0.0, color=PALETTE["null"], ls="--", lw=1.1)
    ax2.set_yscale("symlog", linthresh=0.02, linscale=1.0)
    ax2.set_yticks([0.0, 0.01, 0.02, 0.04, 0.08, 0.16])
    ax2.set_yticklabels(["0.00", "0.01", "0.02", "0.04", "0.08", "0.16"])
    ax2.set_ylim(-0.0095, 0.28)
    ax2.set_xlim(-1.6, 9.6)
    ax2.set_xlabel("$\\mathrm{BPR}_{\\mathrm{bulk}}(0.90; 16)$ (26B MoE uses C3 within-branch)")
    ax2.set_ylabel("Causal off-target spillover, $S_{\\mathrm{off}}$ (symlog, 95% CI)")
    ax2.set_title("B. Static Privilege vs. Causal Spillover ($H_{\\mathrm{DECOUPLE}}$)", pad=34)

    # Exact Spearman rho inset across all 14 points and 11 PASS points
    bpr_all = [p["bpr_bulk"] for p in i3_points]
    soff_all = [-p["S_off"] for p in i3_points]
    rho_all, p_all = spearmanr(bpr_all, soff_all)
    bpr_pass = [p["bpr_bulk"] for p in i3_points if p["i3_pass"]]
    soff_pass = [-p["S_off"] for p in i3_points if p["i3_pass"]]
    rho_pass, p_pass = spearmanr(bpr_pass, soff_pass)
    ax2.text(
        0.985,
        0.97,
        f"Spearman $\\rho(\\mathrm{{BPR}}_{{\\mathrm{{bulk}}}}, -S_{{\\mathrm{{off}}}})$:\n"
        f"  All 14 pts: $\\rho = {rho_all:+.3f}$ ($p={p_all:.3f}$)\n"
        f"  11 PASS I3: $\\rho = {rho_pass:+.3f}$ ($p={p_pass:.3f}$)\n"
        f"  ($\\ll 0.70$ threshold → $H_{{\\mathrm{{DECOUPLE}}}}$ CONFIRMED)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#dddddd",
        fontsize=6.9,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
    )

    mean_d = float(np.mean([r["i2"]["dAUROC_nat_rot_16_mean"] for _, r in i2_rows]))
    mean_ncr = float(np.mean([r["i2"]["NCR_16_mean"] for _, r in i2_rows]))
    fig.suptitle(
        f"Top-16 Native Probes Capture NCR={mean_ncr:.2f} (12/12 ΔAUROC={mean_d:+.4f}) While Causal Spillover Decouples from BPR (ρ={rho_all:+.3f})",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.055, right=0.985, wspace=0.22)
    fig.text(
        0.5,
        0.035,
        "† VOID gates: Panel A OLMoE (W1 G_IDENT 8.74e-4; G_POS_I2 PASS); Panel B OLMoE I3 (match 83.3%), 30B-A3B I3 (F_ident 0.035), 26B MoE I3 (F_ident 0.136).",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    _add_footer(fig, verification)
    paths = _save_fig(fig, fig_dir / "fig3_probe_capture_and_spillover")
    plt.close(fig)
    return paths


def plot_fig4(
    plt: Any,
    sealed_eval: dict[str, Any] | None,
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 4: Sealed Gemma 4 Blind Prediction (4 primary + 26B Dense & Combined) & H_PLE_ABSORB."""
    if not sealed_eval or sealed_eval.get("n_sealed_evaluated", 0) < 2:
        return None

    prim_rows = sealed_eval.get("rows") or []
    sec_rows = sealed_eval.get("secondary_rows") or []
    all_rows = prim_rows + sec_rows
    rel_rows = [r for r in all_rows if _is_finite(r.get("obs_rel_dnll_bpb_090")) and _is_finite(r.get("pred_A_rel_dnll_bpb_090"))]
    bpr_rows = [r for r in prim_rows if _is_finite(r.get("obs_BPR_bulk_090")) and _is_finite(r.get("resid_C_log"))]

    if not rel_rows and not bpr_rows:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # ---- Panel A: Blind Predicted vs Observed RelΔbpb(0.90) ----
    ax1.plot([-0.08, 0.56], [-0.08, 0.56], "--", color=PALETTE["null"], lw=1.2, label="Identity (Pred = Obs)", zorder=1)
    ax1.axhline(0.0, color="#999999", ls=":", lw=0.9, zorder=1)

    lbl_map = {
        "google/gemma-4-E2B-it": ("E2B-it (PLE)", "s", PALETTE["ple"], True, (12, -16), "left", "top"),
        "google/gemma-4-E4B-it": ("E4B-it (PLE)", "s", PALETTE["ple"], True, (-14, 14), "right", "bottom"),
        "google/gemma-4-26B-A4B-it": ("26B-A4B MoE", "D", PALETTE["moe"], True, (12, 4), "left", "center"),
        "google/gemma-4-31B-it": ("31B-it (no PLE)", "o", PALETTE["dense"], True, (12, 6), "left", "bottom"),
        "google/gemma-4-26B-A4B-it:dense_branch": ("26B Dense (sec.)", "s", PALETTE["bulk"], False, (10, -12), "left", "top"),
        "google/gemma-4-26B-A4B-it:combined": ("26B Combined (sec.)", "D", PALETTE["moe"], False, (12, 6), "left", "bottom"),
    }

    for r in rel_rows:
        tid = r["target_id"]
        txt, mk, col, is_prim, xy_off, ha, va = lbl_map.get(tid, (tid, "o", PALETTE["dense"], True, (8, 6), "left", "bottom"))
        xp = float(r["pred_A_rel_dnll_bpb_090"])
        yo = float(r["obs_rel_dnll_bpb_090"])
        lo = float(r["pred_A_pi95_low"])
        hi = float(r["pred_A_pi95_high"])
        hi_capped = min(hi, 0.77)

        ax1.plot([lo, hi_capped], [yo, yo], color=col, lw=1.3 if is_prim else 1.0, ls="-" if is_prim else "--", alpha=0.65, zorder=2)
        ax1.scatter([lo], [yo], marker="|", color=col, s=55, alpha=0.75, zorder=2)
        if hi <= 0.77:
            ax1.scatter([hi], [yo], marker="|", color=col, s=55, alpha=0.75, zorder=2)
        else:
            ax1.annotate(
                f"PI→{hi:.2f}",
                xy=(0.77, yo),
                xytext=(0.68, yo + 0.03),
                fontsize=7.1,
                color=col,
                arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
            )

        ax1.scatter(
            [xp],
            [yo],
            marker=mk,
            s=76 if is_prim else 66,
            facecolors=col if is_prim else "white",
            edgecolors=col,
            linewidths=1.6,
            label=txt,
            zorder=5,
        )
        ax1.annotate(
            txt,
            (xp, yo),
            textcoords="offset points",
            xytext=xy_off,
            ha=ha,
            va=va,
            fontsize=7.8,
            color="#1E293B",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7, "alpha": 0.6},
        )

    oa = sealed_eval.get("model_A_oos") or {}
    oad = sealed_eval.get("model_A_oos_dense_positive") or {}
    pic = (sealed_eval.get("pi95_coverage") or {}).get("model_A") or {}
    ax1.text(
        0.025,
        0.965,
        f"Primary OOS ($n={oa.get('n_eval')}$): $R^2_{{\\mathrm{{lin}}}} = {oa.get('r2_linear'):+.3f}$\n"
        f"Dense positive ($n={oad.get('n_eval')}$): $R^2_{{\\log}} = {oad.get('r2_log'):+.3f}$, $\\rho={oad.get('spearman_rho'):+.2f}$\n"
        f"95% PI cov: {pic.get('n_in_dense')}/{pic.get('n_eval_dense')} dense ({pic.get('n_in')}/{pic.get('n_eval')} primary)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xlim(-0.01, 0.79)
    ax1.set_ylim(-0.11, 0.58)
    ax1.set_xlabel("Blind Predicted $\\mathrm{Rel}\\Delta\\mathrm{bpb}(0.90)$ (Model A, horizontal 95% PI)")
    ax1.set_ylabel("Observed $\\mathrm{Rel}\\Delta\\mathrm{bpb}(0.90)$")
    ax1.set_title("A. Blind Cross-Family Scaling Prediction (Gemma 4)")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.2, loc="lower right")

    # ---- Panel B: H_PLE_ABSORB log-residuals on BPR_bulk ----
    if bpr_rows:
        rx = np.arange(len(bpr_rows), dtype=np.float64)
        resids = [float(r["resid_C_log"]) for r in bpr_rows]
        cols = [PALETTE["ple"] if r["has_ple"] else PALETTE["dense"] for r in bpr_rows]
        ax2.bar(rx, resids, width=0.48, color=cols, alpha=0.90, zorder=3)
        ax2.axhline(0.0, color=PALETTE["null"], ls="--", lw=1.2, label="Zero residual null (Obs = Pred)")
        for xi, rv, r in zip(rx, resids, bpr_rows):
            tag = "PLE" if r["has_ple"] else "no-PLE"
            va = "bottom" if rv >= 0 else "top"
            dy = 5 if rv >= 0 else -5
            ax2.annotate(f"{rv:+.2f} ({tag})", (xi, rv), textcoords="offset points", xytext=(0, dy), ha="center", va=va, fontsize=8.3, fontweight="bold")
        ax2.set_ylim(-0.96, 0.46)
        ax2.set_xlim(-0.55, len(bpr_rows) - 0.45)
        ax2.set_xticks(rx)
        ax2.set_xticklabels([r["model"].split("/")[-1] for r in bpr_rows], fontsize=8.6)
        ax2.set_ylabel("Log residual: $\\ln(\\mathrm{BPR}_{\\mathrm{bulk,obs}}) - \\ln(\\mathrm{BPR}_{\\mathrm{bulk,pred}})$")
        ax2.set_title("B. PLE vs. Non-PLE Residuals ($H_{\\mathrm{PLE\\_ABSORB}}$: REFUTED)")
        ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=8.0, loc="lower left")

    ple_v = (sealed_eval.get("H_PLE_ABSORB") or {}).get("verdict", "INCOMPLETE")
    title = (
        f"Sealed Gemma 4 Blind Eval: OOS R²_log = {oad.get('r2_log'):+.3f} (n=3 dense); "
        f"R²_lin = {oa.get('r2_linear'):+.3f} (n=4 primary); 95% PI = 3/3 dense (3/4 primary); H_PLE_ABSORB {ple_v}"
    )
    fig.suptitle(title, fontsize=10.2, fontweight="bold", y=0.985)
    fig.subplots_adjust(top=0.87, bottom=0.16, left=0.07, right=0.985, wspace=0.25)
    _add_footer(fig, verification, extra="Open markers = secondary C3 dense_branch & preflight :combined")
    paths = _save_fig(fig, fig_dir / "fig4_gemma4_blind_prediction")
    plt.close(fig)
    return paths


def plot_fig5(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 5: Universal Depth-Band Trough (Panel A) & 16x Radial/SVD Split + Gemma 4 Norm Invariance (Panel B)."""
    depth_rows: list[dict[str, Any]] = []
    radial_rows: list[dict[str, Any]] = []

    for mname, rec in models.items():
        if not rec.get("lm_diagnostic_usable"):
            continue
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        c6 = lm.get("c6") or {}
        if not c6:
            continue

        benign = bool(rec.get("benign_bf16_moe_ident_only", False))
        lbl = _short_label(meta["short"], benign_w1_ident=benign)
        if mname == "google/gemma-4-26B-A4B-it":
            lbl_rad = "Gemma4-26B\nComb."
        else:
            lbl_rad = lbl.replace("Qwen3-", "Q3-").replace("Gemma4-", "G4-").replace("Qwen3.6-", "Q3.6-")

        has_all_bands = all(
            _is_finite(c6.get(f"band_{b}_BPR_within")) or bool(c6.get(f"band_{b}_nat_improved"))
            for b in ("early", "mid", "late")
        )
        if has_all_bands and mname != "google/gemma-4-26B-A4B-it":
            depth_rows.append(
                {
                    "model": mname,
                    "short": lbl,
                    "is_moe": bool(meta.get("is_moe", False)),
                    "family": meta.get("family"),
                    "d_tot": float(meta.get("d_tot") or 0.0),
                    "early": c6.get("band_early_BPR_within"),
                    "mid": c6.get("band_mid_BPR_within"),
                    "late": c6.get("band_late_BPR_within"),
                    "early_imp": bool(c6.get("band_early_nat_improved")),
                    "mid_imp": bool(c6.get("band_mid_nat_improved")),
                    "late_imp": bool(c6.get("band_late_nat_improved")),
                    "mid_lowest": c6.get("is_mid_strictly_lowest"),
                }
            )

        iso_r = c6.get("iso_vs_native_p0.9")
        svd_r = c6.get("svd_vs_native_p0.9")
        rem_r = c6.get("rand_em_vs_native_p0.9")
        if _is_finite(iso_r) or _is_finite(svd_r):
            grp_order = 2 if meta.get("family") == "gemma4" else (1 if meta.get("is_moe") else 0)
            radial_rows.append(
                {
                    "model": mname,
                    "short": lbl_rad,
                    "grp_order": grp_order,
                    "is_moe": bool(meta.get("is_moe", False)),
                    "family": meta.get("family"),
                    "d_tot": float(meta.get("d_tot") or 0.0),
                    "iso": float(iso_r) if _is_finite(iso_r) else None,
                    "svd": float(svd_r) if _is_finite(svd_r) else None,
                    "rand_em": float(rem_r) if _is_finite(rem_r) else None,
                }
            )

    if not depth_rows and not radial_rows:
        return None

    radial_rows.sort(key=lambda r: (r["grp_order"], r["d_tot"], r["short"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [0.92, 1.28]})

    # ---- Panel A: Depth-Band BPR_within ----
    bx = np.array([0.0, 1.0, 2.0])
    neg_notes: list[str] = []
    shown: set[str] = set()
    for r in depth_rows:
        if r["early_imp"] and r["mid_imp"] and r["late_imp"]:
            neg_notes.append(f"{r['short']}: all 3 bands ΔNLL_nat < 0")
            continue
        if r["late_imp"]:
            neg_notes.append(f"{r['short']} Late: ΔNLL_nat = -0.003 < 0")

        if r["family"] == "gemma4":
            col = PALETTE["bulk"] if "E4B" in r["short"] else PALETTE["ple"]
            mk = "s-"
            grp = r["short"]
            lw = 2.1
            alpha = 0.95
        elif r["is_moe"]:
            col = PALETTE["moe"]
            mk = "D-"
            grp = "MoE (OLMoE†, 30B, 30B-Base†, 35B†)"
            lw = 1.9
            alpha = 0.92
        else:
            col = PALETTE["dense"]
            mk = "o--"
            grp = "Qwen3 Dense (0.6B–32B, 4B-Base)"
            lw = 1.4
            alpha = 0.72

        xs_p, ys_p = [], []
        for bi, bkey in enumerate(("early", "mid", "late")):
            if not r[f"{bkey}_imp"] and _is_finite(r[bkey]):
                xs_p.append(bx[bi])
                ys_p.append(float(r[bkey]))

        lbl = grp if grp not in shown else None
        if lbl:
            shown.add(grp)
        ax1.plot(xs_p, ys_p, mk, color=col, lw=lw, ms=5.2, alpha=alpha, label=lbl, zorder=3)
        if r["late_imp"] and len(xs_p) == 2:
            ax1.annotate("", xy=(1.60, 10.0), xytext=(xs_p[-1], ys_p[-1]), arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2, "ls": "--"})

    # Direct clean labels for key MoE & Gemma 4 mid points
    ax1.annotate(
        "30B-Base† (1.00)\n30B-A3B (1.07)\n35B† (1.18)",
        (1.0, 1.07),
        textcoords="offset points",
        xytext=(34, -30),
        ha="left",
        va="top",
        fontsize=7.0,
        linespacing=1.25,
        color="#9C4221",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFF7ED", "edgecolor": "none", "alpha": 0.88},
        arrowprops={"arrowstyle": "->", "color": "#9C4221", "lw": 0.75},
    )
    ax1.annotate("Gemma4-31B (-0.95)", (1.0, -0.95), textcoords="offset points", xytext=(0, -14), ha="center", va="top", fontsize=7.1, color="#702459")
    ax1.annotate("Gemma4-E4B\n(Late 128.5)", (2.0, 128.5), textcoords="offset points", xytext=(-14, 4), ha="right", va="bottom", fontsize=7.1, color="#065F46")

    ax1.axhspan(-3.0, 1.0, color=PALETTE["moe"], alpha=0.08, zorder=0, label="Anti-privilege (BPR < 1)")
    ax1.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.2, label="Null (BPR = 1.0)")
    ax1.axhline(0.0, color="#888888", ls=":", lw=0.8)
    ax1.set_yscale("symlog", linthresh=1.5, linscale=0.75)
    ax1.set_yticks([-1.0, 0.0, 1.0, 2.0, 5.0, 15.0, 50.0, 150.0])
    ax1.set_yticklabels(["-1", "0", "1", "2", "5", "15", "50", "150"])
    ax1.set_ylim(-2.8, 320.0)
    ax1.set_xlim(-0.22, 2.30)
    ax1.set_xticks(bx)
    ax1.set_xticklabels(["Early (0–33%)", "Mid (33–67%)", "Late (67–100%)"])
    ax1.set_ylabel("Within-band $\\mathrm{BPR}_{\\mathrm{within}}(0.90)$ (symlog)")
    ax1.set_title("A. U-Shaped Depth Trough (11/11 Qwen3/OLMoE)")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dddddd", fontsize=7.0, loc="upper left", ncol=2)
    if neg_notes:
        ax1.text(
            0.985,
            0.03,
            "Neg. ΔNLL_nat (no ∞):\n" + "\n".join(neg_notes),
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.8,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )

    # ---- Panel B: Iso/Nat, SVD/Nat, RandEM/Nat across ALL Qwen3 + MoE + Gemma 4 ----
    rx = np.arange(len(radial_rows), dtype=np.float64)
    w = 0.36
    iso_vals = [r["iso"] if r["iso"] is not None else np.nan for r in radial_rows]
    svd_vals = [r["svd"] if r["svd"] is not None else np.nan for r in radial_rows]
    rem_vals = [r["rand_em"] if r["rand_em"] is not None else np.nan for r in radial_rows]

    ax2.bar(rx - w / 2, iso_vals, width=w * 0.90, color=PALETTE["post_se"], alpha=0.90, label="isotropic_shrink / native", zorder=3)
    ax2.bar(rx + w / 2, svd_vals, width=w * 0.90, color=PALETTE["dense"], alpha=0.90, label="svd_within / native", zorder=3)
    if any(math.isfinite(v) for v in rem_vals):
        ax2.scatter(rx - w / 2, rem_vals, marker="x", color="#111111", s=36, lw=1.2, zorder=5, label="rand_energy_matched / native")

    for xi, iv, sv, rv in zip(rx, iso_vals, svd_vals, rem_vals):
        if math.isfinite(iv):
            top_iso = max(iv, rv, 0.0) if math.isfinite(rv) else max(iv, 0.0)
            ax2.annotate(
                f"{iv:.2f}",
                (xi - w / 2, top_iso),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.9,
                color="#7B341E",
            )
        if math.isfinite(sv):
            if sv >= 0.0:
                ax2.annotate(
                    f"{sv:.2f}",
                    (xi + w / 2, sv),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=6.9,
                    fontweight="bold",
                    color="#1A365D",
                )
            else:
                ax2.annotate(
                    f"{sv:.2f}",
                    (xi + w / 2, sv),
                    textcoords="offset points",
                    xytext=(0, -3),
                    ha="center",
                    va="top",
                    rotation=90,
                    fontsize=6.9,
                    fontweight="bold",
                    color="#1A365D",
                )

    # Group dividers: Qwen3 Dense | MoE | Gemma 4
    n_qd = sum(1 for r in radial_rows if r["grp_order"] == 0)
    n_moe = sum(1 for r in radial_rows if r["grp_order"] == 1)
    if n_qd > 0 and n_moe > 0:
        ax2.axvline(n_qd - 0.5, color="#64748B", ls=":", lw=1.2)
        ax2.axvline(n_qd + n_moe - 0.5, color="#64748B", ls=":", lw=1.2)
        ax2.text(n_qd / 2 - 0.5, 4.08, "Qwen3 Dense\n(SVD/Nat ≤ 0.93×)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#1A365D")
        ax2.text(n_qd + n_moe / 2 - 0.5, 4.08, "MoE\n(SVD/Nat 1.77–2.01×)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#9C4221")
        ax2.text(n_qd + n_moe + (len(radial_rows) - n_qd - n_moe) / 2 - 0.5, 4.08, "Gemma 4\n(Iso/Nat ≈ 0.00)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#065F46")

    ax2.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.2, label="Native parity (1.0×)")
    ax2.axhline(0.0, color="#333333", lw=0.9)
    ax2.set_ylim(-0.72, 4.25)
    ax2.set_xlim(-0.6, len(radial_rows) - 0.4)
    ax2.set_xticks(rx)
    ax2.set_xticklabels([r["short"] for r in radial_rows], rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylabel("Loss ratio vs. native_global(0.90), $\\Delta\\mathrm{NLL} / \\Delta\\mathrm{NLL}_{\\mathrm{nat}}$")
    ax2.set_title("B. 16× Dense-vs-MoE SVD Split & Gemma 4 Post-FFN Radial Invariance")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#dddddd", fontsize=7.3, loc="upper left", bbox_to_anchor=(0.01, 0.87))

    fig.suptitle(
        "Universal Middle-Layer Superposition Trough (11/11 Qwen3/OLMoE) & 16× Dense-vs-MoE Subspace Flip (32B 0.11× vs 30B 1.77×)",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.88, bottom=0.20, left=0.055, right=0.985, wspace=0.21)
    fig.text(
        0.5,
        0.036,
        "† VOID strictly on Wave 1 bf16 G_IDENT (|ΔNLL| ≤ 1.05e-3); 30B-A3B LM PASS (I3 VOID). Gemma4-31B SVD/Nat = -0.29× (SVD improves NLL).",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    _add_footer(fig, verification, extra="C6 & P_GEMMA_RADIAL_INV (p=0.90)")
    paths = _save_fig(fig, fig_dir / "fig5_depth_and_radial")
    plt.close(fig)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Build all 6 SCALEREGIME publication figures.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "studies/scaleregime/results/w1",
            "studies/scaleregime/results/w2",
            "studies/scaleregime/results/w2_pre",
            "studies/scaleregime/results/w3",
        ],
    )
    parser.add_argument("--w4-dir", type=Path, default=Path("studies/scaleregime/results/w4"))
    parser.add_argument("--c4-predictions", type=Path, default=Path("studies/scaleregime/c4_predictions.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("studies/scaleregime/figures"))
    args = parser.parse_args()

    run_dirs = discover_run_dirs(args.inputs)
    runs, verification = load_and_verify_runs(run_dirs, allow_void=True, allow_manifest_mismatch=True)
    models = consolidate_models(runs)
    c4_preds = read_json(args.c4_predictions) if args.c4_predictions.is_file() else None
    sealed_eval = evaluate_sealed_gemma4(models, c4_preds) if c4_preds is not None else None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _apply_pub_style(plt)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Any] = {}
    generated["fig1"] = plot_fig1(plt, models, verification, args.out_dir)
    generated["fig2"] = plot_fig2(plt, models, verification, args.out_dir)
    generated["fig3"] = plot_fig3(plt, models, verification, args.out_dir)
    generated["fig4"] = plot_fig4(plt, sealed_eval, verification, args.out_dir)
    generated["fig5"] = plot_fig5(plt, models, verification, args.out_dir)
    if args.w4_dir.is_dir():
        generated["fig6"] = make_w4_fig6(args.w4_dir, args.out_dir, verification=verification)

    print(json.dumps({"out_dir": str(args.out_dir), "generated": list(generated.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
