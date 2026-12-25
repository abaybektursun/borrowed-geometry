"""Zero-KeyError Unified Phase V Reporter (Exp 17A + Exp 17B + Exp 17C).

Reads any combination of ``exp17a``, ``exp17b``, and ``exp17c`` ``summary.json``
files (partial, ``--stage0``, ``--dry``, or full), validates schema metadata
defensively without ever raising ``KeyError``, writes ``RESULTS_EXP17.md``, and
renders 6 publication PNG figures (using ``matplotlib`` when installed, with a
zero-dependency pure-``numpy``/``zlib`` valid-PNG plot renderer fallback).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Defensive Formatting & Discovery Helpers (Zero-KeyError Invariant)
# ---------------------------------------------------------------------------

def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return default if cur is None else cur


def _fmt_f(val: Any, digits: int = 4, fallback: str = "—") -> str:
    if val is None or isinstance(val, bool):
        return fallback
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return fallback
        return f"{fv:.{digits}f}"
    except (TypeError, ValueError):
        return fallback


def _fmt_pct(val: Any, digits: int = 1, fallback: str = "—") -> str:
    if val is None or isinstance(val, bool):
        return fallback
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return fallback
        return f"{100.0 * fv:.{digits}f}%"
    except (TypeError, ValueError):
        return fallback


def _fmt_bool(val: Any, fallback: str = "—") -> str:
    if val is None:
        return fallback
    return "PASS" if bool(val) else "FAIL"


def _walk_dicts(obj: Any) -> list[dict[str, Any]]:
    """Recursively collect every nested ``dict`` in deterministic pre-order (cycle-safe)."""
    out: list[dict[str, Any]] = []
    seen: set[int] = set()

    def _rec(cur: Any) -> None:
        if isinstance(cur, dict):
            oid = id(cur)
            if oid in seen:
                return
            seen.add(oid)
            out.append(cur)
            for v in cur.values():
                _rec(v)
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                _rec(item)

    _rec(obj)
    return out


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _load_summary(path_or_dir: str | Path | None) -> tuple[dict[str, Any] | None, Path | None]:
    if not path_or_dir:
        return None, None
    p = Path(path_or_dir)
    cand = p if p.is_file() else (p / "summary.json")
    if not cand.is_file():
        return None, None
    try:
        with open(cand, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data, cand.parent
    except Exception:
        return None, None
    return None, None


# ---------------------------------------------------------------------------
# Pure-Python Valid PNG Renderer Fallback (Zero External Deps, Zero Warnings)
# ---------------------------------------------------------------------------

def _write_rgb_png(path: Path, img: np.ndarray) -> None:
    """Encode an ``(H, W, 3)`` uint8 RGB array as a valid standard PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, c = img.shape
    assert c == 3 and img.dtype == np.uint8

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thickness: int = 2) -> None:
    h, w, _ = img.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, steps + 1).astype(np.int32)
    ys = np.linspace(y0, y1, steps + 1).astype(np.int32)
    r = max(0, thickness // 2)
    for x, y in zip(xs, ys):
        xlo, xhi = max(0, int(x) - r), min(w, int(x) + r + 1)
        ylo, yhi = max(0, int(y) - r), min(h, int(y) + r + 1)
        if xlo < xhi and ylo < yhi:
            img[ylo:yhi, xlo:xhi] = color


def _draw_disc(img: np.ndarray, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    ylo, yhi = max(0, cy - radius), min(h, cy + radius + 1)
    xlo, xhi = max(0, cx - radius), min(w, cx + radius + 1)
    if xlo >= xhi or ylo >= yhi:
        return
    yy, xx = np.ogrid[ylo:yhi, xlo:xhi]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    img[ylo:yhi, xlo:xhi][mask] = color


def _blank_canvas(w: int = 640, h: int = 400) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Clean plot frame
    pad_l, pad_r, pad_t, pad_b = 60, 24, 32, 48
    img[pad_t : h - pad_b, pad_l : pad_l + 2] = (40, 40, 40)
    img[h - pad_b - 2 : h - pad_b, pad_l : w - pad_r] = (40, 40, 40)
    # Light gridlines
    for frac in (0.25, 0.5, 0.75):
        gy = int(pad_t + frac * (h - pad_t - pad_b))
        img[gy : gy + 1, pad_l + 2 : w - pad_r] = (232, 232, 232)
    return img


def _render_fallback_scatter(path: Path, xs: list[float], ys: list[float], colors: list[tuple[int, int, int]]) -> None:
    w, h = 640, 400
    img = _blank_canvas(w, h)
    pad_l, pad_r, pad_t, pad_b = 60, 24, 32, 48
    if xs and ys:
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if abs(xmax - xmin) < 1e-9:
            xmin, xmax = xmin - 0.5, xmax + 0.5
        if abs(ymax - ymin) < 1e-9:
            ymin, ymax = ymin - 0.5, ymax + 0.5
        for x, y, col in zip(xs, ys, colors):
            px = int(pad_l + (x - xmin) / (xmax - xmin) * (w - pad_l - pad_r - 12) + 6)
            py = int((h - pad_b - 6) - (y - ymin) / (ymax - ymin) * (h - pad_t - pad_b - 12))
            _draw_disc(img, px, py, 6, col)
    _write_rgb_png(path, img)


def _render_fallback_curves(path: Path, series: list[tuple[list[float], list[float], tuple[int, int, int]]]) -> None:
    w, h = 640, 400
    img = _blank_canvas(w, h)
    pad_l, pad_r, pad_t, pad_b = 60, 24, 32, 48
    all_x = [x for xs, _, _ in series for x in xs]
    all_y = [y for _, ys, _ in series for y in ys]
    if all_x and all_y:
        xmin, xmax = min(all_x), max(all_x)
        ymin, ymax = min(all_y), max(all_y)
        if abs(xmax - xmin) < 1e-9:
            xmin, xmax = xmin - 0.5, xmax + 0.5
        if abs(ymax - ymin) < 1e-9:
            ymin, ymax = ymin - 0.5, ymax + 0.5
        for xs, ys, col in series:
            pts = []
            for x, y in zip(xs, ys):
                px = int(pad_l + (x - xmin) / (xmax - xmin) * (w - pad_l - pad_r - 12) + 6)
                py = int((h - pad_b - 6) - (y - ymin) / (ymax - ymin) * (h - pad_t - pad_b - 12))
                pts.append((px, py))
            for i in range(len(pts) - 1):
                _draw_line(img, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], col, thickness=2)
            for px, py in pts:
                _draw_disc(img, px, py, 4, col)
    _write_rgb_png(path, img)


def _render_fallback_bars(path: Path, vals: list[float], colors: list[tuple[int, int, int]]) -> None:
    w, h = 640, 400
    img = _blank_canvas(w, h)
    pad_l, pad_r, pad_t, pad_b = 60, 24, 32, 48
    if vals:
        vmax = max(max(vals), 1e-6)
        n = len(vals)
        usable_w = w - pad_l - pad_r - 16
        bw = max(8, usable_w // max(n * 2, 1))
        step = usable_w / max(n, 1)
        for i, (v, col) in enumerate(zip(vals, colors)):
            x0 = int(pad_l + 8 + i * step)
            x1 = min(w - pad_r, x0 + bw)
            bh = int(max(0.0, min(1.0, v / vmax)) * (h - pad_t - pad_b - 12))
            y0 = h - pad_b - 2 - bh
            y1 = h - pad_b - 2
            if y0 < y1 and x0 < x1:
                img[y0:y1, x0:x1] = col
    _write_rgb_png(path, img)


# ---------------------------------------------------------------------------
# Figure Generation (Matplotlib Primary + Pure-PNG Fallback)
# ---------------------------------------------------------------------------

def generate_exp17a_figures(summary_a: dict[str, Any], fig_dir: Path) -> list[Path]:
    """Generate all 6 Exp 17A figures cleanly with zero warnings or exceptions."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    phases = _get(summary_a, "phases", default={}) or {}

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        has_mpl = True
    except Exception:
        plt = None  # type: ignore[assignment]
        has_mpl = False

    created: list[Path] = []

    # Fig 1: 2D (Phi_Platonic, beta_eff) Phase Diagram
    f1 = fig_dir / "fig1_phi_beta_phase_diagram.png"
    p1 = _get(phases, "17a1_phase_diagram", default={}) or {}
    rows1 = _get(p1, "rows", default=[]) or []
    xs1 = [float(r.get("phi_platonic", 0.0)) for r in rows1 if isinstance(r, dict)]
    ys1 = [float(r.get("beta_eff", 0.0)) for r in rows1 if isinstance(r, dict)]
    cols1 = [
        (210, 60, 60) if r.get("is_null") else ((230, 140, 20) if r.get("regime") == "tropical_1nn" else (30, 110, 200))
        for r in rows1 if isinstance(r, dict)
    ]
    if has_mpl and plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        if xs1:
            ax.scatter(xs1, ys1, c=[[c[0] / 255, c[1] / 255, c[2] / 255] for c in cols1], s=48, alpha=0.85)
        ax.set_xlabel("Phi_Platonic (2-Layer Signed K-Composition)")
        ax.set_ylabel("beta_eff (Effective Inverse Temperature)")
        ax.set_title("Exp 17A.1: 2D (Phi_Platonic, beta_eff) Phase Diagram")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(f1)
        plt.close(fig)
    else:
        _render_fallback_scatter(f1, xs1, ys1, cols1)
    created.append(f1)

    # Fig 2: Beta-Unlock & C2 Knockout (separate curve per (scope, pre_readout_rmsnorm)!)
    f2 = fig_dir / "fig2_beta_unlock_and_c2_knockout.png"
    p2 = _get(phases, "17a2_beta_unlock", default={}) or {}
    p_cells = [
        c for c in (_get(p2, "proteins_cells", default=[]) or [])
        if isinstance(c, dict) and not c.get("is_row_shuffle")
    ]
    grouped2: dict[tuple[str, bool], list[tuple[float, float]]] = {}
    for c in p_cells:
        bx = _safe_float(c.get("beta"))
        by = _safe_float(c.get("eval_l64"))
        if bx is None or by is None:
            continue
        key = (str(c.get("scope", "all")), bool(c.get("pre_readout_rmsnorm", True)))
        grouped2.setdefault(key, []).append((bx, by))
    palette2 = [
        ("#1f77b4", (31, 119, 180)),
        ("#ff7f0e", (255, 127, 14)),
        ("#2ca02c", (44, 160, 44)),
        ("#d62728", (214, 39, 40)),
        ("#9467bd", (148, 103, 189)),
    ]
    sorted_groups2 = sorted(grouped2.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    if has_mpl and plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        for idx_g, ((sc_g, rms_g), pts_g) in enumerate(sorted_groups2):
            pts_g.sort(key=lambda t: t[0])
            xs_g = [t[0] for t in pts_g]
            ys_g = [t[1] for t in pts_g]
            hex_c = palette2[idx_g % len(palette2)][0]
            ax.plot(xs_g, ys_g, "o-", color=hex_c, label=f"{sc_g} (rms={rms_g})")
        ax.set_xlabel("Inverse Temperature Scale beta")
        ax.set_ylabel("C1a L64 MSE (lower = better)")
        ax.set_title("Exp 17A.2: Proteins 1000M Beta-Thermometer Unlock")
        ax.grid(True, alpha=0.3)
        if sorted_groups2:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f2)
        plt.close(fig)
    else:
        ser2 = []
        for idx_g, (_, pts_g) in enumerate(sorted_groups2):
            pts_g.sort(key=lambda t: t[0])
            ser2.append(([t[0] for t in pts_g], [t[1] for t in pts_g], palette2[idx_g % len(palette2)][1]))
        _render_fallback_curves(f2, ser2)
    created.append(f2)

    # Fig 3: Two-Species & Nilpotent Volterra Floor (guarded against partial/missing "mse" keys!)
    f3 = fig_dir / "fig3_two_species_and_nilpotent_floor.png"
    p3 = _get(phases, "17a3_two_species", default={}) or {}
    nilp = _get(p3, "nilpotent_causal_floor", default={}) or {}
    cg = _get(nilp, "causal_gd_curve", default={}) or {}
    sg = _get(nilp, "sym_gd_curve", default={}) or {}
    cg_pts: list[tuple[int, float]] = []
    if isinstance(cg, dict):
        for k, v in cg.items():
            if str(k).isdigit() and isinstance(v, dict):
                mv = _safe_float(v.get("mse"))
                if mv is not None:
                    cg_pts.append((int(k), mv))
    cg_pts.sort(key=lambda t: t[0])
    sg_pts: list[tuple[int, float]] = []
    if isinstance(sg, dict):
        for k, v in sg.items():
            if str(k).isdigit() and isinstance(v, dict):
                mv = _safe_float(v.get("mse"))
                if mv is not None:
                    sg_pts.append((int(k), mv))
    sg_pts.sort(key=lambda t: t[0])
    if has_mpl and plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        if cg_pts:
            ax.plot([t[0] for t in cg_pts], [t[1] for t in cg_pts], "o-", color="#d62728", label="Causal Nilpotent GD")
        if sg_pts:
            ax.plot([t[0] for t in sg_pts], [t[1] for t in sg_pts], "s--", color="#2ca02c", label="Symmetric Batch GD")
        ax.set_xlabel("Depth K")
        ax.set_ylabel("MSE (C1a L64)")
        ax.set_title("Exp 17A.3: Nilpotent Causal Volterra Floor vs Batch GD")
        ax.grid(True, alpha=0.3)
        if cg_pts or sg_pts:
            ax.legend()
        fig.tight_layout()
        fig.savefig(f3)
        plt.close(fig)
    else:
        ser3 = []
        if cg_pts:
            ser3.append(([float(t[0]) for t in cg_pts], [t[1] for t in cg_pts], (214, 39, 40)))
        if sg_pts:
            ser3.append(([float(t[0]) for t in sg_pts], [t[1] for t in sg_pts], (44, 160, 44)))
        _render_fallback_curves(f3, ser3)
    created.append(f3)

    # Fig 4: Pythia 3-Way Causal Autopsy
    f4 = fig_dir / "fig4_pythia_autopsy.png"
    p4a = _get(phases, "17a4_pythia_autopsy", default={}) or {}
    rows4 = [r for r in (_get(p4a, "rows", default=[]) or []) if isinstance(r, dict)]
    vals4: list[float] = []
    cols4: list[tuple[int, int, int]] = []
    for r in rows4[:8]:
        vals4.extend([
            float(r.get("intact_l64", 1.0)),
            float(r.get("attn_only_circuit_l64", 1.0)),
            float(r.get("attn_only_rung1_l64", 1.0)),
            float(r.get("attn_only_beta_best_l64", 1.0)),
        ])
        cols4.extend([(44, 160, 44), (31, 119, 180), (255, 127, 14), (148, 103, 189)])
    if has_mpl and plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        if vals4:
            ax.bar(range(len(vals4)), vals4, color=[[c[0] / 255, c[1] / 255, c[2] / 255] for c in cols4])
        ax.set_ylabel("L64 MSE")
        ax.set_title("Exp 17A.4A: Pythia 4-Arm Causal Autopsy (Intact / AO / Rung-1 / Beta)")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(f4)
        plt.close(fig)
    else:
        _render_fallback_bars(f4, vals4, cols4)
    created.append(f4)

    # Fig 5: RRR vs SVD(S) Curve & Attention KL
    f5 = fig_dir / "fig5_rrr_vs_svd_kl.png"
    p4b = _get(phases, "17a4_rrr", default={}) or {}
    curves5 = [c for c in (_get(p4b, "curves", default=[]) or []) if isinstance(c, dict)]
    r5 = [float(x) for x in curves5[0].get("ranks", [])] if curves5 else []
    rrr5 = [float(x) for x in curves5[0].get("rrr_mse_l64", [])] if curves5 else []
    svd5 = [float(x) for x in curves5[0].get("svd_mse_l64", [])] if curves5 else []
    if has_mpl and plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        if r5:
            ax.plot(r5, rrr5, "o-", color="#1f77b4", label="Exact RRR SVD(Y_hat)")
            ax.plot(r5, svd5, "s--", color="#ff7f0e", label="Unweighted SVD(S)")
        ax.set_xlabel("Bridge Rank r")
        ax.set_ylabel("Stitched L64 MSE")
        ax.set_title("Exp 17A.4B: Exact RRR vs Unweighted SVD(S)")
        ax.grid(True, alpha=0.3)
        if r5:
            ax.legend()
        fig.tight_layout()
        fig.savefig(f5)
        plt.close(fig)
    else:
        ser5 = []
        if r5 and len(rrr5) == len(r5):
            ser5.append((r5, rrr5, (31, 119, 180)))
        if r5 and len(svd5) == len(r5):
            ser5.append((r5, svd5, (255, 127, 14)))
        _render_fallback_curves(f5, ser5)
    created.append(f5)

    # Fig 6: Airtight Topological-Cut Pentagram / Hexagram
    f6 = fig_dir / "fig6_airtight_pentagram.png"
    p5 = _get(phases, "17a5_pentagram", default={}) or {}
    pairs6 = [p for p in (_get(p5, "pairs", default=[]) or []) if isinstance(p, dict)]
    vals6: list[float] = []
    cols6: list[tuple[int, int, int]] = []
    for pr in pairs6:
        for dk in ("a_to_b", "b_to_a"):
            m = _get(pr, dk, "procrustes", default={}) or {}
            vals6.append(float(m.get("stitched_mse", 1.0)))
            cols6.append((44, 160, 44) if m.get("airtight_pass") else (214, 39, 40))
    if has_mpl and plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        if vals6:
            ax.bar(range(len(vals6)), vals6, color=[[c[0] / 255, c[1] / 255, c[2] / 255] for c in cols6])
        ax.set_ylabel("Procrustes Stitched MSE (Green=PASS, Red=FAIL)")
        ax.set_title("Exp 17A.5: Airtight Topological-Cut Pentagram")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(f6)
        plt.close(fig)
    else:
        _render_fallback_bars(f6, vals6, cols6)
    created.append(f6)

    return created


# ---------------------------------------------------------------------------
# Markdown Renderers (Exp 17A, Exp 17B, Exp 17C — Zero KeyError!)
# ---------------------------------------------------------------------------

def render_exp17a_markdown(summary_a: dict[str, Any]) -> str:
    lines: list[str] = []
    phases = _get(summary_a, "phases", default={}) or {}
    verdicts = _get(summary_a, "verdicts", default={}) or {}

    lines.append("## Exp 17A — Exact Physics Closure & Mathematical Theorem of Platonic Operators")
    lines.append("")
    lines.append(
        f"- **Schema:** `{summary_a.get('schema_version', 'unknown')}` | "
        f"**Dry:** `{summary_a.get('dry')}` | **Stage-0:** `{summary_a.get('stage0')}` | "
        f"**Device:** `{summary_a.get('device', '—')}` (`{summary_a.get('dtype', '—')}`) | "
        f"**Elapsed:** `{_fmt_f(summary_a.get('elapsed_sec'), 1)}s`"
    )
    lines.append("")

    # 17A.1
    p1 = _get(phases, "17a1_phase_diagram")
    if isinstance(p1, dict):
        lines.append("### 17A.1 — Exact 2D ($\\Phi_{\\text{Platonic}}, \\beta_{\\text{eff}}$) Phase Diagram")
        lines.append("")
        au = _get(p1, "auroc", default={}) or {}
        lines.append(
            f"- **Checkpoints:** `{p1.get('n_checkpoints', 0)}` | "
            f"**AUROC:** `{_fmt_f(au.get('auroc'), 4)}` (p=`{_fmt_f(au.get('p_value'), 6)}`) | "
            f"**Feynman v2 $\\Phi$:** `{_fmt_f(p1.get('feynman_v2_phi'), 6)}` | "
            f"**RowShuffle max $\\Phi$:** `{_fmt_f(p1.get('rowshuffle_max_phi'), 4)}` | "
            f"**$\\beta_{{\\text{{Prot}}}}/\\beta_{{\\text{{Eng}}}}$:** `{_fmt_f(p1.get('proteins_to_english_beta_ratio'), 2)}×`"
        )
        lines.append("")
        lines.append("| ckpt_id | family | universe | $\\Phi_{\\text{Platonic}}$ | $\\Phi_{\\text{K-comp}}$ | $\\beta_{\\text{eff}}$ | emp_rms | regime |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|")
        for r in (_get(p1, "rows", default=[]) or [])[:30]:
            if not isinstance(r, dict):
                continue
            lines.append(
                f"| `{r.get('ckpt_id', '—')}` | {r.get('family', '—')} | {r.get('universe', '—')} | "
                f"{_fmt_f(r.get('phi_platonic'), 4)} | {_fmt_f(r.get('phi_kcomp'), 4)} | "
                f"{_fmt_f(r.get('beta_eff'), 3)} | {_fmt_f(r.get('empirical_logit_rms'), 3)} | {r.get('regime', '—')} |"
            )
        lines.append("")

    # 17A.2
    p2 = _get(phases, "17a2_beta_unlock")
    if isinstance(p2, dict):
        lines.append("### 17A.2 — $\\beta$-Thermometer Unlock & Entropy-Matched C2 Knockout")
        lines.append("")
        lines.append(
            f"- **Best $\\beta^*$:** `{_fmt_f(p2.get('best_beta_star'), 3)}` (`{p2.get('best_scope_star', '—')}`) | "
            f"**Proteins C1a L64 ($\\beta=1.0 \\to \\beta^*$):** `{_fmt_f(p2.get('baseline_proteins_beta1_c1a_l64'), 4)}` $\\to$ `{_fmt_f(p2.get('best_proteins_c1a_l64'), 4)}` | "
            f"**RowShuffle($\\beta^*$):** `{_fmt_f(p2.get('rowshuffle_cooled_c1a_l64'), 4)}`"
        )
        lines.append("")
        ko = _get(p2, "c2_knockouts", default={}) or {}
        if ko:
            lines.append("| Model | k | Base MSE | Top-k MSE | Rand Mean | Selectivity | z-score |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for mname, kdata in ko.items():
                for kstr, kv in (_get(kdata, "by_k", default={}) or {}).items():
                    if not isinstance(kv, dict):
                        continue
                    lines.append(
                        f"| `{mname}` | {kstr} | {_fmt_f(kv.get('base_mse'), 4)} | "
                        f"{_fmt_f(kv.get('topk_mse'), 4)} | {_fmt_f(kv.get('rand_mean'), 4)} | "
                        f"{_fmt_f(kv.get('selectivity_ratio'), 2)}× | {_fmt_f(kv.get('z_score'), 2)} |"
                    )
            lines.append("")

    # 17A.3
    p3 = _get(phases, "17a3_two_species")
    if isinstance(p3, dict):
        lines.append("### 17A.3 — Two-Species Classification (Ordered vs Shuffled P2) & Nilpotent Floor")
        lines.append("")
        nilp = _get(p3, "nilpotent_causal_floor", default={}) or {}
        vf = _get(nilp, "volterra_exp_flow", default={}) or {}
        lines.append(
            f"- **Nilpotent Proof:** `||K^L||_F = {_fmt_f(nilp.get('nilpotent_K_pow_L_fro'), 1)}` | "
            f"**Bayes MMSE:** `{_fmt_f(nilp.get('bayes_mmse'), 4)}` | "
            f"**Volterra Exp Flow Floor:** `{_fmt_f(vf.get('mse'), 4)}` ($\\gamma^*={_fmt_f(vf.get('gamma_star'), 2)}$) | "
            f"**Exp 13A K=4 Gap:** `{_fmt_f(nilp.get('exp13a_k4_gap_above_volterra'), 4)}`"
        )
        lines.append("")
        lines.append("| model_id | Ordered P2 L64 | Shuffled P2 L64 | Zero-Shot L64 | $\\Delta_{\\text{shuf}}$ | Species |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for r in (_get(p3, "rows", default=[]) or []):
            if not isinstance(r, dict):
                continue
            lines.append(
                f"| `{r.get('model_id', '—')}` | {_fmt_f(r.get('ordered_p2_l64'), 4)} | "
                f"{_fmt_f(r.get('shuffled_p2_l64'), 4)} | {_fmt_f(r.get('zero_shot_ordered_to_shuffled_l64'), 4)} | "
                f"{_fmt_f(r.get('delta_shuf_l64'), 4)} | `{r.get('species', '—')}` |"
            )
        lines.append("")

    # 17A.4A
    p4a = _get(phases, "17a4_pythia_autopsy")
    if isinstance(p4a, dict):
        lines.append("### 17A.4A — Pythia 3-Way Causal Autopsy")
        lines.append("")
        lines.append("| scale | step | task | circuit_slice | Intact | AO-circuit | AO-Rung1 | RS+Rung1 | AO-beta* | SHA256 | Diagnosis |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|---|")
        for r in (_get(p4a, "rows", default=[]) or []):
            if not isinstance(r, dict):
                continue
            lines.append(
                f"| `{r.get('scale', '—')}` | `{r.get('step', '—')}` | `{r.get('task', '—')}` | "
                f"`{r.get('circuit_slice', '—')}` | {_fmt_f(r.get('intact_l64'), 4)} | "
                f"{_fmt_f(r.get('attn_only_circuit_l64'), 4)} | {_fmt_f(r.get('attn_only_rung1_l64'), 4)} | "
                f"{_fmt_f(r.get('row_shuffle_rung1_l64'), 4)} | {_fmt_f(r.get('attn_only_beta_best_l64'), 4)} | "
                f"{_fmt_bool(r.get('frozen_attn_sha256_ok'))} | `{r.get('diagnosis', '—')}` |"
            )
        lines.append("")

    # 17A.4B
    p4b = _get(phases, "17a4_rrr")
    if isinstance(p4b, dict):
        lines.append("### 17A.4B — Exact RRR (`SVD(Y_hat)`) vs Unweighted `SVD(S)` & Attention KL")
        lines.append("")
        lines.append("| pair_id | dir | d | Full MSE | $r_{90}^{\\text{RRR}}$ | $r_{90}^{\\text{SVD}}$ | $r_{95}^{\\text{RRR}}$ | $r_{95}^{\\text{SVD}}$ |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for c in (_get(p4b, "curves", default=[]) or []):
            if not isinstance(c, dict):
                continue
            lines.append(
                f"| `{c.get('pair_id', '—')}` | `{c.get('direction', '—')}` | {c.get('task_dim', '—')} | "
                f"{_fmt_f(c.get('full_mse_l64'), 4)} | {c.get('r90_rrr', '—')} | {c.get('r90_svd', '—')} | "
                f"{c.get('r95_rrr', '—')} | {c.get('r95_svd', '—')} |"
            )
        lines.append("")

    # 17A.5
    p5 = _get(phases, "17a5_pentagram")
    if isinstance(p5, dict):
        lines.append("### 17A.5 — Airtight Topological-Cut Pentagram / Hexagram")
        lines.append("")
        v5 = _get(p5, "verdict", default={}) or {}
        lines.append(
            f"- **n_perm (true derangements):** `{p5.get('n_perm', '—')}` | "
            f"**Directed Procrustes PASS:** `{v5.get('directed_procrustes_airtight_pass', 0)}/{v5.get('directed_pairs_total', 0)}` | "
            f"**Null False Positives:** `{v5.get('null_false_positives', 0)}`"
        )
        lines.append("")
        lines.append("| pair_id | dir | method | stitched | byp1 | byp2 | $R^2_{\\text{task}}$ | $p_{\\text{perm}}$ | status | PASS |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---|")
        for pr in (_get(p5, "pairs", default=[]) or []) + (_get(p5, "nulls", default=[]) or []):
            if not isinstance(pr, dict):
                continue
            for dk in ("a_to_b", "b_to_a"):
                for mk in ("ridge", "procrustes"):
                    m = _get(pr, dk, mk, default={}) or {}
                    lines.append(
                        f"| `{pr.get('pair_id', '—')}` | `{dk}` | `{mk}` | "
                        f"{_fmt_f(m.get('stitched_mse'), 4)} | {_fmt_f(m.get('byp1_mse'), 4)} | "
                        f"{_fmt_f(m.get('byp2_mse'), 4)} | {_fmt_f(m.get('r2_task'), 3)} | "
                        f"{_fmt_f(m.get('perm_p'), 4)} | `{m.get('status', '—')}` | {_fmt_bool(m.get('airtight_pass'))} |"
                    )
        lines.append("")

    if verdicts:
        lines.append("### Exp 17A Verdicts Snapshot")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(verdicts, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def render_exp17b_markdown(summary_b: dict[str, Any]) -> str:
    lines: list[str] = []
    phases = _get(summary_b, "phases", default={}) or {}
    verdicts = _get(summary_b, "verdicts", default={}) or {}

    lines.append("## Exp 17B — Working von Neumann Language Machine (`CPU x ROM`)")
    lines.append("")
    lines.append(
        f"- **Schema:** `{summary_b.get('schema_version', 'unknown')}` | "
        f"**Dry:** `{summary_b.get('dry')}` | **Stage-0:** `{summary_b.get('stage0')}` | "
        f"**Elapsed:** `{_fmt_f(summary_b.get('elapsed_sec'), 1)}s`"
    )
    lines.append("")

    # Recursively extract CarvingCurveRow (carving_curve, linear_bridge_rows, row_shuffle_control)
    # and CartridgeEvalResult from arbitrary nesting depth (Zero-KeyError!)
    carving_rows: list[dict[str, Any]] = []
    cart_rows: list[dict[str, Any]] = []
    for d in _walk_dicts(phases):
        if "n_facts" in d and any(k in d for k in ("direct_a_seen", "d_ff", "cross_cart_2hop_1step", "unplug_max_abs_logit_diff")):
            cart_rows.append(d)
        elif "k_stripped" in d and ("cal_mode" in d or "cpu_mean" in d) and "n_facts" not in d:
            carving_rows.append(d)

    if carving_rows:
        lines.append("### 17B Carving Curve, Linear Bridge & Row-Shuffle Control (Stage-0B)")
        lines.append("")
        lines.append("| model_id | K | Del (B) | GB | cal_mode | WT2 PPL | Trivia | 2-Hop | CPU Mean | SHA256 | Gate |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|")
        for r in carving_rows:
            lines.append(
                f"| `{r.get('model_id', '—')}` | {r.get('k_stripped', '—')} | "
                f"{_fmt_f(r.get('deleted_params_b'), 2)} | {_fmt_f(r.get('loaded_gb_bf16'), 2)} | "
                f"`{r.get('cal_mode', '—')}` | {_fmt_f(r.get('rom_wikitext_ppl'), 2)} | "
                f"{_fmt_pct(r.get('rom_trivia_top1'))} | {_fmt_pct(r.get('cpu_two_hop'))} | "
                f"{_fmt_pct(r.get('cpu_mean'))} | {_fmt_bool(r.get('frozen_core_sha256_ok'))} | {_fmt_bool(r.get('gate_pass'))} |"
            )
        lines.append("")

    if cart_rows:
        lines.append("### 17B Compositional Dual-Cartridge Evaluation")
        lines.append("")
        lines.append("| model_id | K | N | d_ff | Dir-A (seen/unseen) | Cross-Talk A | Unplug MaxDiff | 2-Hop A+B (1step) | 2-Hop None |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|")
        for c in cart_rows:
            cc1 = _get(c, "cross_cart_2hop_1step", default={}) or {}
            lines.append(
                f"| `{c.get('model_id', '—')}` | {c.get('k_stripped', '—')} | {c.get('n_facts', '—')} | "
                f"{c.get('d_ff', '—')} | {_fmt_pct(c.get('direct_a_seen'))} / {_fmt_pct(c.get('direct_a_unseen'))} | "
                f"{_fmt_pct(c.get('cross_talk_a_delta'))} | {_fmt_f(c.get('unplug_max_abs_logit_diff'), 6)} | "
                f"{_fmt_pct(cc1.get('ab'))} | {_fmt_pct(cc1.get('none'))} |"
            )
        lines.append("")

    if verdicts:
        lines.append("### Exp 17B Verdicts Snapshot")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(verdicts, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def render_exp17c_markdown(summary_c: dict[str, Any]) -> str:
    lines: list[str] = []
    phases = _get(summary_c, "phases", default={}) or {}
    verdicts = _get(summary_c, "verdicts", default={}) or {}

    lines.append("## Exp 17C — Zero-Text Test-Tone Gauge vs. *Plato's Key* & Cartridge Teleportation")
    lines.append("")
    lines.append(
        f"- **Schema:** `{summary_c.get('schema_version', 'unknown')}` | "
        f"**Dry:** `{summary_c.get('dry')}` | **Stage-0:** `{summary_c.get('stage0')}` | "
        f"**Elapsed:** `{_fmt_f(summary_c.get('elapsed_sec'), 1)}s`"
    )
    lines.append("")

    # Recursively extract GaugeShowdownPairResult & CartridgeTeleportResult at arbitrary nesting depth
    # (e.g. phases["stage0c_showdown"]["pairs"][pid] and phases["stage0c_teleport_billiards"]["directions"][d]["protocols"][p])
    showdowns: list[dict[str, Any]] = []
    teleports: list[dict[str, Any]] = []
    for d in _walk_dicts(phases):
        if "outcome" in d and "pair_id" in d:
            showdowns.append(d)
        if "teleported_l64" in d and "pair_id" in d:
            teleports.append(d)

    if showdowns:
        lines.append("### 17C.1 — Zero-Text Test-Tone vs *Plato's Key* Gauge Showdown")
        lines.append("")
        lines.append("| pair_id | src -> tgt | dims | VOID Check | Outcome |")
        lines.append("|---|---|---|---|---|")
        for s in showdowns:
            lines.append(
                f"| `{s.get('pair_id', '—')}` | `{s.get('src_model', '—')}` → `{s.get('tgt_model', '—')}` | "
                f"`{s.get('d_src', '—')} → {s.get('d_tgt', '—')}` | {_fmt_bool(s.get('void_check_passed'))} | "
                f"`{s.get('outcome', '—')}` |"
            )
        lines.append("")

    if teleports:
        lines.append("### 17C.2 — Rectangular Gauge-Exact Cartridge Teleportation vs Cross-LoRA")
        lines.append("")
        lines.append("| pair_id | dir | protocol | task | Target AO | Teleported | Cross-LoRA | Rand Orth | Gain vs Cross-LoRA | Stage-0C |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|")
        for t in teleports:
            lines.append(
                f"| `{t.get('pair_id', '—')}` | `{t.get('direction', '—')}` | `{t.get('protocol', '—')}` | "
                f"`{t.get('task', '—')}` | {_fmt_f(t.get('target_attn_only_l64'), 4)} | "
                f"{_fmt_f(t.get('teleported_l64'), 4)} | {_fmt_f(t.get('cross_lora_l64'), 4)} | "
                f"{_fmt_f(t.get('random_orth_l64'), 4)} | {_fmt_pct(t.get('rel_gain_vs_cross_lora'))} | "
                f"{_fmt_bool(t.get('stage0c_pass'))} |"
            )
        lines.append("")

    if verdicts:
        lines.append("### Exp 17C Verdicts Snapshot")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(verdicts, indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Unified CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-KeyError Unified Phase V Reporter (Exp 17A, 17B, 17C)"
    )
    p.add_argument(
        "--in-dir",
        type=str,
        default=None,
        help="Single Exp 17 output directory OR parent directory containing exp17a/, exp17b/, exp17c/",
    )
    p.add_argument("--exp17a-dir", type=str, default=None, help="Path to Exp 17A output dir or summary.json")
    p.add_argument("--exp17b-dir", type=str, default=None, help="Path to Exp 17B output dir or summary.json")
    p.add_argument("--exp17c-dir", type=str, default=None, help="Path to Exp 17C output dir or summary.json")
    p.add_argument("--out-md", type=str, default=None, help="Output Markdown path (default: {base}/RESULTS_EXP17.md)")
    p.add_argument("--fig-dir", type=str, default=None, help="Output PNG figures dir (default: {base}/figures)")
    p.add_argument("--no-figures", action="store_true", help="Skip PNG figure rendering")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    a_src: str | Path | None = args.exp17a_dir
    b_src: str | Path | None = args.exp17b_dir
    c_src: str | Path | None = args.exp17c_dir

    base_dir: Path | None = None
    if args.in_dir:
        in_p = Path(args.in_dir)
        base_dir = in_p if in_p.is_dir() else in_p.parent
        # Auto-detect single summary.json or subdirectories exp17a/exp17b/exp17c
        single, _ = _load_summary(in_p)
        if single is not None:
            exp_name = str(single.get("experiment", "")).lower()
            if exp_name.startswith("exp17a") and a_src is None:
                a_src = in_p
            elif exp_name.startswith("exp17b") and b_src is None:
                b_src = in_p
            elif exp_name.startswith("exp17c") and c_src is None:
                c_src = in_p
            elif a_src is None:
                a_src = in_p
        else:
            if a_src is None and (in_p / "exp17a" / "summary.json").is_file():
                a_src = in_p / "exp17a"
            if b_src is None and (in_p / "exp17b" / "summary.json").is_file():
                b_src = in_p / "exp17b"
            if c_src is None and (in_p / "exp17c" / "summary.json").is_file():
                c_src = in_p / "exp17c"

    sum_a, dir_a = _load_summary(a_src)
    sum_b, dir_b = _load_summary(b_src)
    sum_c, dir_c = _load_summary(c_src)

    if base_dir is None:
        base_dir = dir_a or dir_b or dir_c or Path("studies/borrowed_geometry/results/exp17")

    out_md = Path(args.out_md) if args.out_md else (base_dir / "RESULTS_EXP17.md")
    fig_dir = Path(args.fig_dir) if args.fig_dir else (base_dir / "figures")

    sections: list[str] = [
        f"# Phase V Master Results Report — Exp 17 (`{SCHEMA_VERSION}`)",
        "",
    ]

    generated_figs: list[Path] = []
    if sum_a is not None:
        sections.append(render_exp17a_markdown(sum_a))
        if not args.no_figures:
            generated_figs = generate_exp17a_figures(sum_a, fig_dir)
    if sum_b is not None:
        sections.append(render_exp17b_markdown(sum_b))
    if sum_c is not None:
        sections.append(render_exp17c_markdown(sum_c))

    if sum_a is None and sum_b is None and sum_c is None:
        sections.append("_No Exp 17A/17B/17C `summary.json` files found at the specified paths._")
        sections.append("")

    if generated_figs:
        sections.append("## Generated Figures")
        lines_fig = [f"- `{p.name}` (`{p}`)" for p in generated_figs]
        sections.append("\n".join(lines_fig))
        sections.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(sections), encoding="utf-8")
    print(
        f"[report_exp17] Wrote {out_md} (17A={sum_a is not None}, 17B={sum_b is not None}, "
        f"17C={sum_c is not None}, figs={len(generated_figs)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
