#!/usr/bin/env python3
"""Zero-KeyError Markdown Reporter for U1 (`studies/attribution_leakage/`).

Reads `summary.json` from a U1 results directory and prints three publication-ready
markdown tables:
  1. Stage-0A `C8` Rademacher Cure Table (`blind`, `unsup_jlens`, `atp_signed` pure-noise
     `raw dlp0`, `matched dlp0`, `odd_z_tilde_gold`, `even_z_tilde_gold`, `dneg_z_tilde_corrupt`
     across Gemma-2 131k and Llama resid_post).
  2. Stage-0A Gemma-2 Two-Site Scaling Table (Native GeGLU `exact_prenorm` & `postnorm_lin`
     vs `sae_131k` vs `w_down_svd` & `resid_pca_svd` across `raw`, `norm_matched`, and
     `odd_z_tilde_gold` with `adv_Q2` & `adv_Qr`).
  3. Stage-0B `RelP` / `IG-10` / `AtP` / `prompt_split` Leakage & Exact Theorem 1* Bessel-K0
     Fit Table (`pure_noise` raw/matched/odd, `adv_Q2`, `adv_Qr`, `raw` SVD-vs-SAE ratio,
     `pred_cos` vs `emp_cos`, `R^2`, and Case-B `relp_per_pert` at `k=64`).

Usage:
    python3 -m studies.attribution_leakage.report_u1 --results-dir results/attribution_leakage
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _fmt(val: Any, digits: int = 4, signed: bool = True) -> str:
    if not _is_num(val):
        return "—"
    v = float(val)
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _fmt_sci(val: Any) -> str:
    if not _is_num(val):
        return "—"
    return f"{float(val):.2e}"


def _fmt_ratio(num: Any, den: Any, digits: int = 2) -> str:
    if not (_is_num(num) and _is_num(den)):
        return "—"
    d = float(den)
    if abs(d) < 1e-8:
        return "—"
    return f"{float(num) / d:.{digits}f}x"


def _diff(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None, key: str) -> float | None:
    if a is None or b is None:
        return None
    va = a.get(key)
    vb = b.get(key)
    if not (_is_num(va) and _is_num(vb)):
        return None
    return float(va) - float(vb)


def _is_gemma2(model_name: str) -> bool:
    low = str(model_name).lower()
    return ("gemma2" in low) or ("gemma-2" in low) or ("gemma_2" in low)


def _is_llama(model_name: str) -> bool:
    return "llama" in str(model_name).lower()


def _short_model(model_name: str) -> str:
    s = str(model_name)
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s


def _cell_stage(cell: Mapping[str, Any]) -> str:
    meta = cell.get("metadata")
    if isinstance(meta, Mapping) and meta.get("stage"):
        return str(meta["stage"])
    cid = str(cell.get("cell_id", ""))
    if cid.startswith("stage0a"):
        return "stage0a"
    if cid.startswith("stage0b"):
        return "stage0b"
    if _is_gemma2(str(cell.get("model", ""))) or cell.get("site") == "resid_post":
        return "stage0a"
    return "stage0b"


def _index_cells(cells: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    """Index cells by `(model, layer, site, regime, basis, selector, k, variant)`."""
    idx: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for c in cells:
        if not isinstance(c, Mapping):
            continue
        try:
            key = (
                str(c["model"]),
                int(c["layer"]),
                str(c["site"]),
                str(c["regime"]),
                str(c["basis"]),
                str(c["selector"]),
                int(c["k"]),
                str(c["variant"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
        idx[key] = c
    return idx


def _render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "_(no matching cells)_\n"
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines) + "\n"


def _extract_gemma_fvu_notes(summary: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    units = summary.get("cell_meta", {}).get("units", {})
    if not isinstance(units, Mapping):
        return notes
    for slug, um in sorted(units.items()):
        if not isinstance(um, Mapping):
            continue
        if "clean_fvu_m_post" in um and "clean_fvu_m_raw" in um:
            notes.append(
                f"- `{slug}`: `clean_fvu_m_post`={_fmt(um.get('clean_fvu_m_post'), 4, signed=False)}, "
                f"`clean_fvu_m_raw`={_fmt(um.get('clean_fvu_m_raw'), 4, signed=False)}"
            )
    return notes


def build_report(summary: Mapping[str, Any], *, source_path: str = "") -> str:
    """Render the full U1 markdown report from a parsed `summary.json` dict."""
    cells = summary.get("cells") or []
    if not isinstance(cells, list):
        cells = []
    idx = _index_cells(cells)

    cfg = summary.get("config") if isinstance(summary.get("config"), Mapping) else {}
    is_syn = bool(summary.get("synthetic", cfg.get("synthetic", False)))
    stage_str = str(cfg.get("stage", "unknown"))
    n_eval = cfg.get("n_eval", "?")
    elapsed = _fmt(summary.get("elapsed_seconds"), 2, signed=False)

    # Structural invariant summary across all cells
    orth_vals = [float(c["q_resid_orth_err"]) for c in cells if _is_num(c.get("q_resid_orth_err"))]
    nm_vals = [float(c["max_norm_mismatch"]) for c in cells if _is_num(c.get("max_norm_mismatch"))]
    parity_vals = [c.get("suffix_cache_parity_ok") for c in cells if "suffix_cache_parity_ok" in c]
    corrupt_fracs = [
        float(c["corrupt_own_known_frac"])
        for c in cells
        if c.get("regime") == "in_dist_cf" and _is_num(c.get("corrupt_own_known_frac"))
    ]

    lines: list[str] = [
        "# U1 Report: Attribution-Faithfulness Circularity & Two-Site Basis Law",
        "",
        f"- **Source:** `{source_path or 'in-memory'}` | **Stage:** `{stage_str}` | "
        f"**Synthetic:** `{is_syn}` | **n_eval:** `{n_eval}` | **Cells:** `{len(cells)}` | "
        f"**Elapsed:** `{elapsed}s`",
        f"- **Invariants:** `max(q_resid_orth_err)`={_fmt_sci(max(orth_vals) if orth_vals else None)} | "
        f"`max(norm_mismatch)`={_fmt_sci(max(nm_vals) if nm_vals else None)} | "
        f"`suffix_parity_all_ok`=`{all(v is True for v in parity_vals) if parity_vals else False}` | "
        f"`min(in_dist_cf corrupt_own_known_frac)`={_fmt(min(corrupt_fracs) if corrupt_fracs else None, 3, signed=False)}",
        "",
    ]

    # Collect unique (model, layer, site, regime, basis, selector, k) tuples by stage
    combos_s0a: set[tuple[str, int, str, str, str, str, int]] = set()
    combos_s0b: set[tuple[str, int, str, str, str, str, int]] = set()
    for key, c in idx.items():
        combo = key[:7]
        if _cell_stage(c) == "stage0a":
            combos_s0a.add(combo)
        else:
            combos_s0b.add(combo)

    # =========================================================================
    # Table 1: Stage-0A C8 Rademacher Cure Table
    # =========================================================================
    lines.append("## 1. Stage-0A `C8` Rademacher Cure Table (`pure_noise`: `blind` & `unsup_jlens` vs `atp_signed`)")
    lines.append("")
    c8_selectors = ("blind", "unsup_jlens", "atp_signed")
    c8_rows: list[list[str]] = []
    c8_combos = sorted(
        [
            cb
            for cb in combos_s0a
            if cb[5] in c8_selectors
            and (
                (_is_gemma2(cb[0]) and cb[4] == "sae_131k")
                or (_is_llama(cb[0]) and cb[2] == "resid_post")
            )
        ],
        key=lambda x: (0 if _is_llama(x[0]) else 1, x[0], x[1], x[2], x[3], x[4], x[6], c8_selectors.index(x[5])),
    )
    for model, layer, site, regime, basis, sel, k in c8_combos:
        c_raw = idx.get((model, layer, site, regime, basis, sel, k, "pure_noise_raw"))
        c_nm = idx.get((model, layer, site, regime, basis, sel, k, "pure_noise_norm_matched"))
        if c_raw is None and c_nm is None:
            continue
        c8_rows.append(
            [
                f"{_short_model(model)} L{layer}",
                site,
                regime,
                basis,
                sel,
                str(k),
                _fmt(c_raw.get("dlp0") if c_raw else None),
                _fmt(c_nm.get("dlp0") if c_nm else None),
                _fmt(c_nm.get("odd_z_tilde_gold") if c_nm else None),
                _fmt(c_nm.get("even_z_tilde_gold") if c_nm else None),
                _fmt(c_nm.get("even_lp0") if c_nm else None),
                _fmt(c_nm.get("dneg_z_tilde_corrupt") if c_nm else None),
            ]
        )
    lines.append(
        _render_table(
            [
                "Model/Layer",
                "Site",
                "Regime",
                "Basis",
                "Selector",
                "k",
                "noise raw dlp0",
                "noise match dlp0",
                "odd_z_tilde_gold",
                "even_z_tilde_gold",
                "even_lp0",
                "dneg_z_tilde_corrupt",
            ],
            c8_rows,
        )
    )

    # =========================================================================
    # Table 2: Stage-0A Gemma-2 Two-Site Scaling Table
    # =========================================================================
    lines.append("## 2. Stage-0A Gemma-2 `131k` Two-Site Scaling Table (GeGLU vs `131k` SAE vs SVD/PCA)")
    lines.append("")
    fvu_notes = _extract_gemma_fvu_notes(summary)
    if fvu_notes:
        lines.append("**Gemma-2 `mlp_out` Post-FFN vs Raw FVU Audit:**")
        lines.extend(fvu_notes)
        lines.append("")

    g2_basis_order = (
        "geglu_mlp_exact_prenorm",
        "geglu_mlp_postnorm_lin",
        "sae_131k",
        "w_down_svd",
        "resid_pca_svd",
    )
    g2_sel_order = ("blind", "unsup_jlens", "atp_signed", "atp_unsigned")
    g2_combos = sorted(
        [cb for cb in combos_s0a if _is_gemma2(cb[0])],
        key=lambda x: (
            0 if x[2] == "mlp_out" else 1,
            x[3],
            g2_sel_order.index(x[5]) if x[5] in g2_sel_order else 99,
            x[6],
            g2_basis_order.index(x[4]) if x[4] in g2_basis_order else 99,
        ),
    )
    g2_rows: list[list[str]] = []
    for model, layer, site, regime, basis, sel, k in g2_combos:
        c_nat = idx.get((model, layer, site, regime, basis, sel, k, "native"))
        c_q2_raw = idx.get((model, layer, site, regime, basis, sel, k, "q2pi_D_raw"))
        c_q2_nm = idx.get((model, layer, site, regime, basis, sel, k, "q2pi_D_norm_matched"))
        c_qr_nm = idx.get((model, layer, site, regime, basis, sel, k, "q_resid_d_norm_matched"))
        if c_nat is None:
            continue
        g2_rows.append(
            [
                site,
                regime,
                sel,
                str(k),
                basis,
                _fmt(c_nat.get("dlp0")),
                _fmt(_diff(c_nat, c_q2_raw, "dlp0")),
                _fmt(_diff(c_nat, c_q2_nm, "dlp0")),
                _fmt(_diff(c_nat, c_qr_nm, "dlp0")),
                _fmt(c_nat.get("odd_z_tilde_gold")),
                _fmt(_diff(c_nat, c_q2_nm, "odd_z_tilde_gold")),
                _fmt(_diff(c_nat, c_qr_nm, "odd_z_tilde_gold")),
            ]
        )
    lines.append(
        _render_table(
            [
                "Site",
                "Regime",
                "Selector",
                "k",
                "Basis",
                "nat dlp0",
                "adv_Q2 (raw)",
                "adv_Q2 (match)",
                "adv_Qr (match)",
                "nat odd_ztg",
                "odd adv_Q2",
                "odd adv_Qr",
            ],
            g2_rows,
        )
    )

    # =========================================================================
    # Table 3: Stage-0B RelP / IG-10 / AtP / prompt_split Leakage & Theorem 1* Fit
    # =========================================================================
    lines.append("## 3. Stage-0B `RelP` / `IG-10` / `AtP` / `prompt_split` Leakage & Bessel-$K_0$ Fit")
    lines.append("")

    # 3A: Selector Leakage & Advantage Table
    lines.append("### 3A. Selector Leakage, De-Confounded Advantages, & Raw SVD-vs-SAE Ratio")
    lines.append("")
    s0b_basis_order = ("sae_8x", "sae_32x", "swiglu_mlp", "w_down_svd")
    s0b_sel_order = (
        "blind",
        "unsup_jlens",
        "prompt_split",
        "atp_unsigned",
        "atp_signed",
        "relp_1bwd_no_ah",
        "relp_1bwd_ah",
        "ig_10",
    )
    s0b_combos = sorted(
        combos_s0b,
        key=lambda x: (
            x[0],
            x[1],
            s0b_basis_order.index(x[4]) if x[4] in s0b_basis_order else 99,
            x[6],
            s0b_sel_order.index(x[5]) if x[5] in s0b_sel_order else 99,
        ),
    )
    s0b_rows: list[list[str]] = []
    for model, layer, site, regime, basis, sel, k in s0b_combos:
        c_nat = idx.get((model, layer, site, regime, basis, sel, k, "native"))
        c_q2_nm = idx.get((model, layer, site, regime, basis, sel, k, "q2pi_D_norm_matched"))
        c_qr_nm = idx.get((model, layer, site, regime, basis, sel, k, "q_resid_d_norm_matched"))
        c_pn_raw = idx.get((model, layer, site, regime, basis, sel, k, "pure_noise_raw"))
        c_pn_nm = idx.get((model, layer, site, regime, basis, sel, k, "pure_noise_norm_matched"))
        c_svd_nat = idx.get((model, layer, site, regime, "w_down_svd", sel, k, "native"))
        if c_nat is None:
            continue
        svd_ratio = (
            _fmt_ratio(c_svd_nat.get("dlp0"), c_nat.get("dlp0"))
            if (basis.startswith("sae_") and c_svd_nat is not None)
            else "—"
        )
        s0b_rows.append(
            [
                basis,
                sel,
                str(k),
                _fmt(c_nat.get("dlp0")),
                _fmt(c_pn_raw.get("dlp0") if c_pn_raw else None),
                _fmt(c_pn_nm.get("dlp0") if c_pn_nm else None),
                _fmt(c_pn_nm.get("odd_z_tilde_gold") if c_pn_nm else None),
                _fmt(_diff(c_nat, c_q2_nm, "dlp0")),
                _fmt(_diff(c_nat, c_qr_nm, "dlp0")),
                _fmt(_diff(c_nat, c_q2_nm, "odd_z_tilde_gold")),
                svd_ratio,
            ]
        )
    lines.append(
        _render_table(
            [
                "Basis",
                "Selector",
                "k",
                "nat dlp0",
                "noise raw dlp0",
                "noise match dlp0",
                "noise match odd_ztg",
                "adv_Q2 (match)",
                "adv_Qr (match)",
                "odd adv_Q2",
                "raw SVD/SAE",
            ],
            s0b_rows,
        )
    )

    # 3B: Theorem 1* Bessel-K0 Quantitative Fit Table
    lines.append("### 3B. Exact Theorem 1* Bessel-$K_0$ + $\\Sigma_W$ Quantitative Cosine Fit")
    lines.append("")
    t1_block = summary.get("theorem1_star") if isinstance(summary.get("theorem1_star"), Mapping) else {}
    t1_entries = t1_block.get("entries") if isinstance(t1_block.get("entries"), list) else []
    pn_fit = t1_block.get("pure_noise_lp0_fit") if isinstance(t1_block.get("pure_noise_lp0_fit"), Mapping) else {}
    q2_fit = t1_block.get("q2pi_lp0_fit") if isinstance(t1_block.get("q2pi_lp0_fit"), Mapping) else {}
    lines.append(
        f"- **Overall Fit (`g_eval = grad_lp0`, n={len(t1_entries)}):** "
        f"`R^2(pure_noise)`={_fmt(pn_fit.get('r2'), 4, signed=False)} "
        f"(MAE={_fmt(pn_fit.get('mae'), 4, signed=False)}, r={_fmt(pn_fit.get('pearson_r'), 4, signed=False)}) | "
        f"`R^2(Q_2Pi)`={_fmt(q2_fit.get('r2'), 4, signed=False)} "
        f"(MAE={_fmt(q2_fit.get('mae'), 4, signed=False)})"
    )
    lines.append("")

    t1_rows: list[list[str]] = []
    for ent in sorted(
        [e for e in t1_entries if isinstance(e, Mapping)],
        key=lambda e: (
            s0b_basis_order.index(str(e.get("basis", "")))
            if str(e.get("basis", "")) in s0b_basis_order
            else 99,
            str(e.get("selector", "")),
            int(e.get("k", 0)),
        ),
    ):
        t1_rows.append(
            [
                str(ent.get("basis", "—")),
                str(ent.get("selector", "—")),
                str(ent.get("k", "—")),
                str(int(ent["D_eff"])) if _is_num(ent.get("D_eff")) else "—",
                _fmt(ent.get("lam_eff"), 2, signed=False),
                _fmt(ent.get("cos_sg_grad"), 4),
                _fmt(ent.get("alpha_k"), 4, signed=False),
                _fmt(ent.get("pred_cos"), 4),
                _fmt(ent.get("emp_cos_pure_noise"), 4),
                _fmt(ent.get("emp_cos_q2pi"), 4),
                _fmt(ent.get("abs_err_pure_noise"), 4, signed=False),
            ]
        )
    lines.append(
        _render_table(
            [
                "Basis",
                "Selector",
                "k",
                "D_eff",
                "lam_eff",
                "cos(Sg,g)",
                "alpha_k",
                "pred_cos",
                "emp_cos_noise",
                "emp_cos_Q2",
                "|err_noise|",
            ],
            t1_rows,
        )
    )

    # 3C: Case-B `relp_per_pert` Check at k=64
    lines.append("### 3C. Case-B `relp_per_pert` Midpoint Check (`1-bwd` vs `0.5*(g_pert + g_end)`)")
    lines.append("")
    cb_map = summary.get("case_b_relp_per_pert")
    if not isinstance(cb_map, Mapping):
        cb_map = summary.get("cell_meta", {}).get("case_b_relp_per_pert", {})
    cb_rows: list[list[str]] = []
    if isinstance(cb_map, Mapping):
        for bname, cb in sorted(cb_map.items()):
            if not isinstance(cb, Mapping):
                continue
            n1 = (cb.get("native_1bwd") or {}).get("summary", {})
            nm = (cb.get("native_midpoint") or {}).get("summary", {})
            p1 = (cb.get("pure_noise_norm_matched_1bwd") or {}).get("summary", {})
            pm = (cb.get("pure_noise_norm_matched_midpoint") or {}).get("summary", {})
            dm = cb.get("delta_midpoint_minus_1bwd") or {}
            cb_rows.append(
                [
                    str(bname),
                    str(cb.get("k", "—")),
                    _fmt(cb.get("cos_g_pert_vs_g_end_native"), 4),
                    _fmt(cb.get("cos_g_pert_vs_g_end_pure_noise"), 4),
                    _fmt(n1.get("dlp0")),
                    _fmt(nm.get("dlp0")),
                    _fmt(dm.get("native_dlp0")),
                    _fmt(p1.get("odd_z_tilde_gold")),
                    _fmt(pm.get("odd_z_tilde_gold")),
                    _fmt(dm.get("pure_noise_norm_matched_odd_z_tilde_gold")),
                ]
            )
    lines.append(
        _render_table(
            [
                "Basis",
                "k",
                "cos(g0,g_end_nat)",
                "cos(g0,g_end_noise)",
                "nat 1bwd dlp0",
                "nat mid dlp0",
                "d_nat",
                "noise 1bwd odd_ztg",
                "noise mid odd_ztg",
                "d_noise",
            ],
            cb_rows,
        )
    )

    return "\n".join(lines).rstrip() + "\n"


def _resolve_summary_path(results_dir: Path | None, summary_path: Path | None) -> Path:
    if summary_path is not None:
        return summary_path
    assert results_dir is not None
    direct = results_dir / "summary.json"
    if direct.is_file():
        return direct
    nested = sorted(results_dir.rglob("summary.json"))
    if nested:
        return nested[0]
    raise FileNotFoundError(f"No summary.json found under {results_dir}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="U1 Markdown Table Reporter (zero-KeyError)")
    p.add_argument(
        "--results-dir",
        type=str,
        default="results/attribution_leakage",
        help="Directory containing summary.json",
    )
    p.add_argument("--summary", type=str, default=None, help="Explicit path to summary.json")
    p.add_argument("--out-md", type=str, default=None, help="Optional file path to also save markdown")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sp = _resolve_summary_path(
        Path(args.results_dir) if args.results_dir else None,
        Path(args.summary) if args.summary else None,
    )
    data = json.loads(sp.read_text(encoding="utf-8"))
    md = build_report(data, source_path=str(sp))
    if args.out_md:
        out_p = Path(args.out_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    print(md, end="", flush=True)


if __name__ == "__main__":
    main()
