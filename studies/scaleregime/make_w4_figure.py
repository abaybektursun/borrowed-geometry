"""Publication-grade Wave 4 figure generator (`fig6_w4_angular_and_adaptive`).

Reads all `metrics.json` directories under `--w4-dir` (discovery Qwen3/OLMoE + sealed
Gemma 4 models) and generates a crisp two-panel figure:
  - Panel A (W4-A): Middle-band angular vs radial loss dissection (`rescaled_native / native`
    vs `iso_shrink / native`, with 95% window-bootstrap CIs) on models with `|ΔNLL_mid| > 0.05`,
    with a hatched near-zero-denominator callout + raw `ΔNLL` inset for `Gemma4-E2B-it`
    (`ΔNLL_mid = -0.019` nats).
  - Panel B (W4-B): Exact-budget (`p_bar = 0.9000`, `Δbudget = 0.0`) depth-adaptive
    schedules (`mild 93/84/93`, `bell 96/78/96`, `reversed 80/95/80`) plotted as signed
    `ΔNLL_adaptive - ΔNLL_uniform` (nats, with 95% paired bootstrap CIs) so negative
    `ΔNLL_uniform` (`Gemma4-26B MoE = -0.495`) never flips sign.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = [
    ("qwen3_0_6b", "Qwen3-0.6B"),
    ("qwen3_1_7b", "Qwen3-1.7B"),
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen3_4b_base", "Qwen3-4B-Base"),
    ("qwen3_8b", "Qwen3-8B"),
    ("qwen3_14b", "Qwen3-14B"),
    ("qwen3_32b", "Qwen3-32B"),
    ("olmoe_1b_7b", "OLMoE-1B-7B (8x)"),
    ("qwen3_30b_a3b", "Qwen3-30B-A3B (16x)"),
    ("gemma4_e2b", "Gemma4-E2B-it"),
    ("gemma4_e4b", "Gemma4-E4B-it"),
    ("gemma4_26b_a4b_dense", "Gemma4-26B Dense"),
    ("gemma4_26b_a4b_moe", "Gemma4-26B MoE"),
    ("gemma4_31b", "Gemma4-31B-it"),
]


def _get_git_sha() -> str:
    try:
        repo_dir = Path(__file__).resolve().parent
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{out}-dirty" if dirty else out
    except Exception:
        return "unknown"


def _load_w4_records(w4_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for slug, label in MODEL_ORDER:
        mpath = w4_dir / slug / "metrics.json"
        if not mpath.is_file():
            continue
        data = json.loads(mpath.read_text(encoding="utf-8"))
        vpath = w4_dir / slug / "verdict.json"
        vdata = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
        records.append({"slug": slug, "label": label, "data": data, "verdict_obj": vdata})
        seen.add(slug)
    for p in sorted(w4_dir.iterdir()):
        if not p.is_dir() or p.name in seen:
            continue
        mpath = p / "metrics.json"
        if mpath.is_file():
            data = json.loads(mpath.read_text(encoding="utf-8"))
            vpath = p / "verdict.json"
            vdata = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
            records.append({"slug": p.name, "label": p.name, "data": data, "verdict_obj": vdata})
    return records


def _extract_ratio_ci(obj: dict[str, Any]) -> tuple[float, float, float]:
    pt = float(obj.get("point_exact", float("nan")))
    wb = obj.get("window_boot", {})
    lo = float(wb.get("ci_low", pt))
    hi = float(wb.get("ci_high", pt))
    return pt, lo, hi


def _extract_diff_ci(obj: dict[str, Any]) -> tuple[float, float, float]:
    pt = float(obj.get("dnll_diff_vs_uniform_nats", float("nan")))
    wb = obj.get("dnll_diff_vs_uniform_boot", {})
    lo = float(wb.get("ci_low", pt))
    hi = float(wb.get("ci_high", pt))
    return pt, lo, hi


def _short_gate_reason(label: str, vobj: dict[str, Any]) -> str:
    failed = vobj.get("failed_gates") or []
    gates = vobj.get("gates") or {}
    parts: list[str] = []
    for fg in failed:
        obs = (gates.get(fg) or {}).get("observed") or {}
        if fg == "G_IDENT" and "abs_diff" in obs:
            parts.append(f"G_IDENT {obs['abs_diff']:.2e}>5e-4")
        elif fg == "G_ORTHO" and "abs_dnll_rot_p0" in obs:
            parts.append(f"G_ORTHO {obs['abs_dnll_rot_p0']:.2e}>2e-3")
        elif fg == "G_POS_I1" and "dnll_p99" in obs:
            parts.append(f"G_POS_I1 ΔNLL(0.99)={obs['dnll_p99']:.2f}<0.50")
        else:
            parts.append(fg)
    return f"{label} ({', '.join(parts)})" if parts else label


def make_figure(w4_dir: Path, out_dir: Path, verification: dict[str, Any] | None = None) -> dict[str, Any]:
    records = _load_w4_records(w4_dir)
    if not records:
        raise RuntimeError(f"No W4 metrics.json found under {w4_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(records)
    x = np.arange(n, dtype=float)

    labels: list[str] = []
    void_notes: list[str] = []
    manifests: set[str] = set()

    resc_pts, resc_lo, resc_hi = [], [], []
    iso_pts, iso_lo, iso_hi = [], [], []
    mid_nat_vals: list[float] = []
    near_zero_indices: list[int] = []
    near_zero_notes: list[str] = []

    mild_pts, mild_lo, mild_hi = [], [], []
    bell_pts, bell_lo, bell_hi = [], [], []
    rev_pts, rev_lo, rev_hi = [], [], []
    summary_rows: list[dict[str, Any]] = []

    for idx, r in enumerate(records):
        d = r["data"]
        vobj = r["verdict_obj"]
        verdict = str(d.get("verdict", vobj.get("verdict", "UNKNOWN")))
        is_void = verdict != "PASS"
        lbl = f"{r['label']}†" if is_void else r["label"]
        labels.append(lbl)
        if is_void:
            void_notes.append(_short_gate_reason(r["label"], vobj))

        msha = (d.get("corpus") or {}).get("manifest_sha256")
        if msha:
            manifests.add(str(msha))

        arms = d.get("arms") or {}
        w4a = d.get("w4a") or {}
        w4b = d.get("w4b") or {}

        mid_nat = float((arms.get("band_mid_native_p0.90") or {}).get("dnll_nats_vs_base", float("nan")))
        mid_resc = float((arms.get("band_mid_rescaled_native_p0.90") or {}).get("dnll_nats_vs_base", float("nan")))
        mid_iso = float((arms.get("band_mid_iso_shrink_p0.90") or {}).get("dnll_nats_vs_base", float("nan")))
        mid_nat_vals.append(mid_nat)

        rp, rlo, rhi = _extract_ratio_ci(w4a["band_mid_rescaled_vs_native"])
        ip, ilo, ihi = _extract_ratio_ci(w4a["band_mid_iso_vs_native"])

        if not np.isfinite(mid_nat) or abs(mid_nat) <= 0.05:
            near_zero_indices.append(idx)
            near_zero_notes.append(
                f"{r['label']}: |ΔNLL_mid|={abs(mid_nat):.3f} ≤ 0.05\n"
                f"raw ΔNLL_mid: nat={mid_nat:+.3f}, resc={mid_resc:+.3f}, iso={mid_iso:+.4f}"
            )
            resc_pts.append(np.nan)
            resc_lo.append(0.0)
            resc_hi.append(0.0)
            iso_pts.append(np.nan)
            iso_lo.append(0.0)
            iso_hi.append(0.0)
        else:
            resc_pts.append(rp)
            resc_lo.append(max(0.0, rp - rlo))
            resc_hi.append(max(0.0, rhi - rp))
            iso_pts.append(ip)
            iso_lo.append(max(0.0, ip - ilo))
            iso_hi.append(max(0.0, ihi - ip))

        mp, mlo, mhi = _extract_diff_ci(w4b["rel_dnll_reduction_mild"])
        bp, blo, bhi = _extract_diff_ci(w4b["rel_dnll_reduction_bell"])
        vp, vlo, vhi = _extract_diff_ci(w4b["rel_dnll_change_reversed"])

        mild_pts.append(mp)
        mild_lo.append(max(0.0, mp - mlo))
        mild_hi.append(max(0.0, mhi - mp))

        bell_pts.append(bp)
        bell_lo.append(max(0.0, bp - blo))
        bell_hi.append(max(0.0, bhi - bp))

        rev_pts.append(vp)
        rev_lo.append(max(0.0, vp - vlo))
        rev_hi.append(max(0.0, vhi - vp))

        dnll_unif = float((w4b.get("uniform_p0.90") or {}).get("dnll_nats", float("nan")))
        summary_rows.append(
            {
                "slug": r["slug"],
                "label": lbl,
                "verdict": verdict,
                "failed_gates": vobj.get("failed_gates", []),
                "mid_native_dnll_nats": mid_nat,
                "mid_rescaled_vs_native": rp if abs(mid_nat) > 0.05 else None,
                "mid_iso_vs_native": ip if abs(mid_nat) > 0.05 else None,
                "mid_bpr_within": float(w4a["band_mid_BPR_within"]["point_exact"]),
                "w4b_uniform_dnll_nats": dnll_unif,
                "w4b_mild_dnll_diff_nats": mp,
                "w4b_bell_dnll_diff_nats": bp,
                "w4b_reversed_dnll_diff_nats": vp,
                "max_budget_diff": float(w4b.get("budget_parity", {}).get("max_kept_neuron_frac_diff", float("nan"))),
            }
        )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 8.8), sharex=True)
    w1 = 0.36

    # Panel A: W4-A Middle-Band Angular vs Radial Dissection
    ax1.bar(
        x - w1 / 2,
        resc_pts,
        width=w1,
        yerr=[resc_lo, resc_hi],
        capsize=2.5,
        color="#0072B2",
        alpha=0.90,
        label="Rescaled Native / Native (0% radial loss, 100% angular)",
        zorder=3,
    )
    ax1.bar(
        x + w1 / 2,
        iso_pts,
        width=w1,
        yerr=[iso_lo, iso_hi],
        capsize=2.5,
        color="#E69F00",
        alpha=0.92,
        label="Isotropic Shrink / Native (100% radial loss, 0% angular)",
        zorder=3,
    )
    for nz_i in near_zero_indices:
        ax1.bar(
            x[nz_i],
            0.98,
            width=w1 * 1.85,
            color="#E2E8F0",
            edgecolor="#64748B",
            hatch="///",
            alpha=0.55,
            zorder=2,
            label="Excluded near-zero denom (|ΔNLL_mid| ≤ 0.05)" if nz_i == near_zero_indices[0] else None,
        )
        ax1.annotate(
            "near-zero\ndenom\n(see box)",
            (x[nz_i], 0.50),
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="#1E293B",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#94A3B8", "alpha": 0.94},
            zorder=5,
        )
    if near_zero_notes:
        ax1.text(
            0.99,
            0.98,
            "\n".join(near_zero_notes),
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
            color="#1E293B",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.96},
        )

    # Callout for Gemma 4 post_feedforward_layernorm radial invariance
    g4_start = next((i for i, r in enumerate(records) if r["slug"].startswith("gemma4_")), None)
    if g4_start is not None:
        ax1.axvline(g4_start - 0.5, color="#94A3B8", ls=":", lw=1.1)
        ax1.text(
            g4_start - 0.62,
            1.22,
            "Qwen3 / OLMoE",
            ha="right",
            va="top",
            fontsize=8.1,
            color="#334155",
            fontweight="bold",
        )
        ax1.text(
            g4_start - 0.35,
            1.22,
            "Gemma 4 (post-FFN norm: Iso/Nat ≈ 0.00)",
            ha="left",
            va="top",
            fontsize=8.1,
            color="#009E73",
            fontweight="bold",
        )

    ax1.axhline(1.0, color="#4A5568", linestyle="--", linewidth=1.1, alpha=0.85, zorder=1)
    ax1.axhline(0.0, color="#2D3748", linewidth=0.9, zorder=1)
    ax1.set_ylim(-0.14, 1.56)
    ax1.set_ylabel("Ratio to Native Mid-Band ΔNLL")
    ax1.set_title("A. Wave 4-A: Middle-Band Loss Is Driven by Angular Distortion (0.89–1.07× Rescaled; Gemma 4 Iso/Nat ≈ 0)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.00), frameon=True, facecolor="white", framealpha=0.94, ncol=2, fontsize=7.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: W4-B Exact-Budget 90.0% Depth-Adaptive Schedules (signed nats diff vs uniform)
    w2 = 0.255
    ax2.axhspan(-5.5, 0.0, color="#009E73", alpha=0.07, zorder=0)
    ax2.axhspan(0.0, 6.5, color="#D55E00", alpha=0.04, zorder=0)
    ax2.bar(
        x - w2,
        mild_pts,
        width=w2 * 0.92,
        yerr=[mild_lo, mild_hi],
        capsize=2.0,
        color="#009E73",
        alpha=0.90,
        label="Adaptive Mild 93/84/93 (< 0 improves NLL)",
        zorder=3,
    )
    ax2.bar(
        x,
        bell_pts,
        width=w2 * 0.92,
        yerr=[bell_lo, bell_hi],
        capsize=2.0,
        color="#0072B2",
        alpha=0.85,
        label="Adaptive Bell 96/78/96 (< 0 improves NLL)",
        zorder=3,
    )
    ax2.bar(
        x + w2,
        rev_pts,
        width=w2 * 0.92,
        yerr=[rev_lo, rev_hi],
        capsize=2.0,
        color="#C53030",
        alpha=0.88,
        label="Reversed Control 80/95/80 (> 0 degrades NLL)",
        zorder=3,
    )
    if g4_start is not None:
        ax2.axvline(g4_start - 0.5, color="#94A3B8", ls=":", lw=1.1)

    # Callout on 26B MoE negative uniform baseline
    moe26_idx = next((i for i, r in enumerate(records) if r["slug"] == "gemma4_26b_a4b_moe"), None)
    if moe26_idx is not None:
        ax2.annotate(
            "ΔNLL_unif = -0.495\n(mild +0.37 worse)",
            (x[moe26_idx] - w2, mild_pts[moe26_idx]),
            textcoords="offset points",
            xytext=(12, 42),
            ha="center",
            fontsize=7.2,
            color="#1E293B",
            arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.8},
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )

    ax2.axhline(0.0, color="#1A202C", linewidth=1.1, zorder=2)
    ax2.set_yscale("symlog", linthresh=0.22, linscale=0.85)
    ax2.set_yticks([-3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 3.0])
    ax2.set_yticklabels(["-3.0", "-1.0", "-0.2", "0.0", "+0.2", "+1.0", "+3.0"])
    ax2.set_ylim(-5.2, 11.5)
    ax2.set_xlim(-0.65, n - 0.35)
    ax2.set_ylabel("Signed ΔNLL_adaptive − ΔNLL_uniform (nats)")
    ax2.set_title("B. Wave 4-B: Exact-Budget (90.0%, Δbudget = 0.0) Adaptive Schedules (< 0 Improves over Uniform)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, ncol=3, fontsize=7.9)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.suptitle(
        "Wave 4 Mechanistic Dissection & Exact-Budget Depth-Adaptive Sparsity (14 Models, 95% Paired Bootstrap CIs)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.91, bottom=0.17, left=0.075, right=0.985, hspace=0.22)

    git_sha = _get_git_sha()
    if verification and verification.get("lm_manifests"):
        m_keys = list(verification["lm_manifests"].keys())
        m_tag = m_keys[0][:12] if len(m_keys) == 1 else f"{len(m_keys)} manifests"
    elif manifests:
        m_tag = next(iter(manifests))[:12] if len(manifests) == 1 else f"{len(manifests)} manifests"
    else:
        m_tag = "unknown"

    if void_notes:
        fig.text(
            0.5,
            0.036,
            "† VOID runs: " + "; ".join(void_notes),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#444444",
        )
    fig.text(
        0.5,
        0.010,
        f"SCALEREGIME provenance | git={git_sha} | manifest={m_tag} | n={n} W4 models (Δbudget = 0.0000)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#555555",
    )

    png_path = out_dir / "fig6_w4_angular_and_adaptive.png"
    pdf_path = out_dir / "fig6_w4_angular_and_adaptive.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    summary = {"n_models": n, "png": str(png_path), "pdf": str(pdf_path), "rows": summary_rows}
    (out_dir / "w4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Wave 4 publication figure.")
    parser.add_argument("--w4-dir", type=Path, default=Path("studies/scaleregime/results/w4"))
    parser.add_argument("--out-dir", type=Path, default=Path("studies/scaleregime/figures"))
    args = parser.parse_args()
    summary = make_figure(args.w4_dir, args.out_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
