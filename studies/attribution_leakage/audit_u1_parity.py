#!/usr/bin/env python3
"""Gate-4 Deterministic Metal & Parity Auditor for U1 (`studies/attribution_leakage/`).

Enforces strict scientific and algebraic parity across every U1 output artifact
(`summary.json` + `per_item.jsonl`):

  1. Strict JSON & JSONL loading with `parse_constant=_reject_constant`
     (hard-fails on any `NaN`, `Infinity`, `-Infinity` anywhere in the files).
  2. Exact 8-tuple cell bijection between `summary.json` and `per_item.jsonl`:
         (model, layer, site, regime, basis, selector, k, variant)
     plus exact integer item counts (`n_items` / `n`) and exact recomputed
     mean and SE (`ddof=1` / `sqrt(n)`) parity (`|diff| < 1e-4` for both means
     and SEs across every summary metric).
  3. Exact paired Rademacher (+dx / -dx) algebraic identities on EVERY paired
     row in `per_item.jsonl`:
       - `abs(odd_lp0 - 0.5 * (lp0_plus - lp0_minus)) < 1e-5`
       - `abs(even_lp0 - (0.5 * (lp0_plus + lp0_minus) - lp0_pert)) < 1e-5`
       - `abs(odd_z_tilde_gold - 0.5 * (ztg_plus - ztg_minus)) < 1e-5`
       - `abs(even_z_tilde_gold - (0.5 * (ztg_plus + ztg_minus) - ztg_pert)) < 1e-5`
  4. Strict structural invariants from `summary.json`:
       - `q_resid_orth_err < 1e-4`
       - `max_norm_mismatch < 1e-4`
       - `suffix_cache_parity_ok == True`
       - On Gemma-2 `mlp_out` (when non-synthetic): `clean_fvu_m_post < clean_fvu_m_raw`
       - On `in_dist_cf`: `corrupt_own_known_frac >= 0.95`
  5. Writes `gate4_u1_parity_report.json` (with `allow_nan=False`) and exits `0`
     iff `n_errors == 0`, else exits `1` printing exact failing keys.

Usage:
    .venv/bin/python studies/attribution_leakage/audit_u1_parity.py --results-dir results/attribution_leakage
    .venv/bin/python studies/attribution_leakage/audit_u1_parity.py --summary path/to/summary.json --per-item path/to/per_item.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

CELL_KEY_FIELDS: tuple[str, ...] = (
    "model",
    "layer",
    "site",
    "regime",
    "basis",
    "selector",
    "k",
    "variant",
)

MEAN_TOL: float = 1e-4
SE_TOL: float = 1e-4
PAIR_IDENTITY_TOL: float = 1e-5
ORTH_ERR_MAX: float = 1e-4
NORM_MISMATCH_MAX: float = 1e-4
CORRUPT_OWN_KNOWN_MIN: float = 0.95

# Keys in a summary cell that are structural/identifier metadata, NOT per-item averaged metrics
_NON_METRIC_CELL_KEYS: frozenset[str] = frozenset(
    {
        *CELL_KEY_FIELDS,
        "cell_id",
        "model_family",
        "layer_perturb",
        "layer_basis",
        "sae_width",
        "width",
        "d_model",
        "d_basis",
        "d_sae",
        "D",
        "D_eff",
        "f",
        "frac",
        "frac_of_basis",
        "n",
        "n_items",
        "n_eval",
        "n_corrupt_valid",
        "has_post_ffn_norm",
        "is_synthetic",
        "synthetic",
        "paired",
        "is_paired",
        "q_resid_orth_err",
        "max_norm_mismatch",
        "max_q2pi_norm_mismatch",
        "max_qresid_norm_mismatch",
        "suffix_cache_parity_ok",
        "clean_fvu_m_post",
        "clean_fvu_m_raw",
        "corrupt_own_known_frac",
        "clean_known_frac",
        "corrupt_own_known",
        "clean_known",
        "elapsed_seconds",
        "status",
        "metrics",
        "invariants",
        "diagnostics",
        "sae_diagnostics",
        "regime_diagnostics",
        "frame_metrics",
        "theorem1_star",
        "metadata",
    }
)


# ===========================================================================
# 1. Strict JSON / JSONL Loading (Hard-Fail on NaN / Infinity / -Infinity)
# ===========================================================================


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON numeric constant encountered: {token!r}")


def load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def load_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s, parse_constant=_reject_constant)
            except Exception as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSONL ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object, got {type(obj).__name__}")
            rows.append(obj)
    return rows


def scan_nonfinite(obj: Any, path: str = "", out: list[str] | None = None) -> list[str]:
    if out is None:
        out = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            out.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            scan_nonfinite(v, sub, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            scan_nonfinite(v, f"{path}[{i}]", out)
    return out


# ===========================================================================
# 2. Audit Accumulator & Statistical Helpers
# ===========================================================================


@dataclass
class U1ParityAudit:
    summary_path: str
    per_item_path: str
    status: str = "PASS"
    n_summary_cells: int = 0
    n_jsonl_rows: int = 0
    n_jsonl_cells: int = 0
    n_bijection_checks: int = 0
    n_mean_checks: int = 0
    n_se_checks: int = 0
    n_paired_rows_checked: int = 0
    n_identity_checks: int = 0
    n_invariant_checks: int = 0
    max_mean_diff: float = 0.0
    max_se_diff: float = 0.0
    max_odd_lp0_err: float = 0.0
    max_even_lp0_err: float = 0.0
    max_odd_ztg_err: float = 0.0
    max_even_ztg_err: float = 0.0
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.status = "FAIL"
        self.errors.append(msg)

    def check_mean(self, label: str, recomputed: float, reported: Any, tol: float = MEAN_TOL) -> None:
        self.n_mean_checks += 1
        if not _is_finite_number(reported):
            self.fail(f"{label}: expected finite numeric reported mean, got {reported!r}")
            return
        if not math.isfinite(recomputed):
            self.fail(f"{label}: non-finite recomputed mean={recomputed!r}")
            return
        diff = abs(float(recomputed) - float(reported))
        if diff > self.max_mean_diff:
            self.max_mean_diff = diff
        if diff >= tol:
            self.fail(
                f"{label}: mean mismatch |recomputed({recomputed:.8g}) - reported({float(reported):.8g})| "
                f"= {diff:.3e} >= {tol:.1e}"
            )

    def check_se(self, label: str, recomputed: float, reported: Any, tol: float = SE_TOL) -> None:
        self.n_se_checks += 1
        if not _is_finite_number(reported):
            self.fail(f"{label}: expected finite numeric reported SE, got {reported!r}")
            return
        if not math.isfinite(recomputed):
            self.fail(f"{label}: non-finite recomputed SE={recomputed!r}")
            return
        diff = abs(float(recomputed) - float(reported))
        if diff > self.max_se_diff:
            self.max_se_diff = diff
        if diff >= tol:
            self.fail(
                f"{label}: SE mismatch |recomputed({recomputed:.8g}) - reported({float(reported):.8g})| "
                f"= {diff:.3e} >= {tol:.1e}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary_path": self.summary_path,
            "per_item_path": self.per_item_path,
            "status": self.status,
            "passed": len(self.errors) == 0,
            "n_errors": len(self.errors),
            "n_summary_cells": self.n_summary_cells,
            "n_jsonl_rows": self.n_jsonl_rows,
            "n_jsonl_cells": self.n_jsonl_cells,
            "n_bijection_checks": self.n_bijection_checks,
            "n_mean_checks": self.n_mean_checks,
            "n_se_checks": self.n_se_checks,
            "n_paired_rows_checked": self.n_paired_rows_checked,
            "n_identity_checks": self.n_identity_checks,
            "n_invariant_checks": self.n_invariant_checks,
            "max_mean_diff": self.max_mean_diff,
            "max_se_diff": self.max_se_diff,
            "max_odd_lp0_err": self.max_odd_lp0_err,
            "max_even_lp0_err": self.max_even_lp0_err,
            "max_odd_ztg_err": self.max_odd_ztg_err,
            "max_even_ztg_err": self.max_even_ztg_err,
            "notes": self.notes,
            "errors": self.errors,
        }


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _recompute_mean_se(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, se


def _extract_cell_key(rec: Mapping[str, Any], source_desc: str, audit: U1ParityAudit) -> tuple[Any, ...] | None:
    missing = [f for f in CELL_KEY_FIELDS if f not in rec or rec[f] is None]
    if missing:
        audit.fail(f"{source_desc}: missing cell key field(s) {missing}")
        return None
    try:
        return (
            str(rec["model"]),
            int(rec["layer"]),
            str(rec["site"]),
            str(rec["regime"]),
            str(rec["basis"]),
            str(rec["selector"]),
            int(rec["k"]),
            str(rec["variant"]),
        )
    except (TypeError, ValueError) as exc:
        audit.fail(f"{source_desc}: malformed cell key fields ({exc})")
        return None


def _fmt_cell_key(key: tuple[Any, ...]) -> str:
    return (
        f"(model={key[0]}, L{key[1]}, site={key[2]}, regime={key[3]}, "
        f"basis={key[4]}, sel={key[5]}, k={key[6]}, var={key[7]})"
    )


def _extract_summary_cells(summary: Mapping[str, Any], audit: U1ParityAudit) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Extract normalized 8-tuple -> cell dict map from `summary['cells']` (list or dict)."""
    raw_cells = summary.get("cells")
    if raw_cells is None:
        raw_cells = summary.get("results")
    if raw_cells is None:
        audit.fail("summary.json: missing top-level 'cells' (or 'results') container")
        return {}

    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_cells, list):
        for i, item in enumerate(raw_cells):
            if not isinstance(item, dict):
                audit.fail(f"summary.cells[{i}]: expected object, got {type(item).__name__}")
                continue
            entries.append((f"summary.cells[{i}]", item))
    elif isinstance(raw_cells, dict):
        for cid, item in raw_cells.items():
            if not isinstance(item, dict):
                audit.fail(f"summary.cells[{cid!r}]: expected object, got {type(item).__name__}")
                continue
            entries.append((f"summary.cells[{cid!r}]", item))
    else:
        audit.fail(f"summary.cells: expected list or dict, got {type(raw_cells).__name__}")
        return {}

    cell_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    for desc, item in entries:
        key = _extract_cell_key(item, desc, audit)
        if key is None:
            continue
        if key in cell_map:
            audit.fail(f"{desc}: duplicate cell key {_fmt_cell_key(key)}")
            continue
        cell_map[key] = item
    return cell_map


# ===========================================================================
# 3. Per-Item Metric Extraction & Mean/SE Bijection Parity
# ===========================================================================


def _row_get_alias(row: Mapping[str, Any], aliases: Sequence[str]) -> tuple[bool, Any]:
    for a in aliases:
        if a in row and row[a] is not None:
            return True, row[a]
    return False, None


# Canonical derived fallbacks matching `schema.summarize_paired_arm(...)`
_DERIVED_ROW_EXTRACTORS: dict[str, Callable[[Mapping[str, Any]], float | None]] = {
    "dlp0": lambda r: (
        float(r["dlp0"])
        if _is_finite_number(r.get("dlp0"))
        else float(r["delta_lp0"])
        if _is_finite_number(r.get("delta_lp0"))
        else (float(r["lp0_plus"]) - float(r["lp0_pert"]))
        if (_is_finite_number(r.get("lp0_plus")) and _is_finite_number(r.get("lp0_pert")))
        else None
    ),
    "delta_lp0": lambda r: _DERIVED_ROW_EXTRACTORS["dlp0"](r),
    "dlp0_minus": lambda r: (
        float(r["dlp0_minus"])
        if _is_finite_number(r.get("dlp0_minus"))
        else (float(r["lp0_minus"]) - float(r["lp0_pert"]))
        if (_is_finite_number(r.get("lp0_minus")) and _is_finite_number(r.get("lp0_pert")))
        else None
    ),
    "dz_tilde_gold": lambda r: (
        float(r["dz_tilde_gold"])
        if _is_finite_number(r.get("dz_tilde_gold"))
        else float(r["delta_z_tilde_gold"])
        if _is_finite_number(r.get("delta_z_tilde_gold"))
        else (float(r["ztg_plus"]) - float(r["ztg_pert"]))
        if (_is_finite_number(r.get("ztg_plus")) and _is_finite_number(r.get("ztg_pert")))
        else (float(r["z_tilde_gold_plus"]) - float(r["z_tilde_gold_pert"]))
        if (_is_finite_number(r.get("z_tilde_gold_plus")) and _is_finite_number(r.get("z_tilde_gold_pert")))
        else None
    ),
    "delta_z_tilde_gold": lambda r: _DERIVED_ROW_EXTRACTORS["dz_tilde_gold"](r),
    "dneg_z_tilde_corrupt": lambda r: (
        float(r["dneg_z_tilde_corrupt"])
        if _is_finite_number(r.get("dneg_z_tilde_corrupt"))
        else float(r["delta_neg_z_tilde_corrupt"])
        if _is_finite_number(r.get("delta_neg_z_tilde_corrupt"))
        else (float(r["nztc_plus"]) - float(r["nztc_pert"]))
        if (_is_finite_number(r.get("nztc_plus")) and _is_finite_number(r.get("nztc_pert")))
        else (float(r["neg_z_tilde_corrupt_plus"]) - float(r["neg_z_tilde_corrupt_pert"]))
        if (
            _is_finite_number(r.get("neg_z_tilde_corrupt_plus"))
            and _is_finite_number(r.get("neg_z_tilde_corrupt_pert"))
        )
        else None
    ),
    "acc_plus": lambda r: (
        float(r["acc_plus"])
        if _is_finite_number(r.get("acc_plus"))
        else float(r["acc_top1_plus"])
        if _is_finite_number(r.get("acc_top1_plus"))
        else float(r["acc"])
        if _is_finite_number(r.get("acc"))
        else None
    ),
    "acc_pert": lambda r: (
        float(r["acc_pert"])
        if _is_finite_number(r.get("acc_pert"))
        else float(r["acc_top1_pert"])
        if _is_finite_number(r.get("acc_top1_pert"))
        else None
    ),
    "acc_minus": lambda r: (
        float(r["acc_minus"])
        if _is_finite_number(r.get("acc_minus"))
        else float(r["acc_top1_minus"])
        if _is_finite_number(r.get("acc_top1_minus"))
        else None
    ),
    "dacc_plus": lambda r: (
        float(r["dacc_plus"])
        if _is_finite_number(r.get("dacc_plus"))
        else (float(r["acc_plus"]) - float(r["acc_pert"]))
        if (_is_finite_number(r.get("acc_plus")) and _is_finite_number(r.get("acc_pert")))
        else None
    ),
}


def _collect_cell_metric_specs(cell: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Discover all `(reported_mean, reported_se)` pairs inside a `summary.json` cell.

    Supports all canonical schemas:
      1. `schema.summarize_paired_arm`: `{"odd_lp0": m, "odd_lp0_se": se}`
      2. Explicit `_mean` / `_se`: `{"odd_lp0_mean": m, "odd_lp0_se": se}`
      3. Prefix `mean_` / `se_`: `{"mean_odd_lp0": m, "se_odd_lp0": se}`
      4. Nested dict: `{"metrics": {"odd_lp0": {"mean": m, "se": se}}}` or `{"odd_lp0": {"mean": m, "se": se}}`
    """
    specs: dict[str, tuple[Any, Any]] = {}

    def _scan_mapping(m: Mapping[str, Any]) -> None:
        # 1. Nested {"mean": ..., "se": ...}
        for k, v in m.items():
            if k in _NON_METRIC_CELL_KEYS:
                continue
            if isinstance(v, Mapping) and "mean" in v:
                specs[k] = (v.get("mean"), v.get("se"))

        # 2. Explicit `<base>_mean` / `<base>_se`
        for k, v in m.items():
            if k in _NON_METRIC_CELL_KEYS or isinstance(v, Mapping):
                continue
            if k.endswith("_mean") and len(k) > 5:
                base = k[:-5]
                if base not in specs:
                    specs[base] = (v, m.get(f"{base}_se"))
            elif k.startswith("mean_") and len(k) > 5:
                base = k[5:]
                if base not in specs:
                    specs[base] = (v, m.get(f"se_{base}", m.get(f"{base}_se")))

        # 3. Direct `<base>` paired with `<base>_se` (schema.summarize_paired_arm!)
        for k, v in m.items():
            if k in _NON_METRIC_CELL_KEYS or isinstance(v, Mapping):
                continue
            if k.endswith("_se") and len(k) > 3:
                base = k[:-3]
                if base in _NON_METRIC_CELL_KEYS:
                    continue
                if base in m and not isinstance(m[base], Mapping) and base not in specs:
                    specs[base] = (m[base], v)

    if isinstance(cell.get("metrics"), Mapping):
        _scan_mapping(cell["metrics"])
    _scan_mapping(cell)
    return specs


def _extract_series_for_metric(
    rows: Sequence[Mapping[str, Any]],
    metric_name: str,
) -> tuple[list[float], int]:
    """Extract per-item numeric series for `metric_name` from `rows`.

    Returns `(finite_values, n_missing)` so missing values on non-nullable metrics
    are detected loudly.
    """
    vals: list[float] = []
    n_missing = 0
    derived = _DERIVED_ROW_EXTRACTORS.get(metric_name)

    for r in rows:
        if metric_name in r:
            raw = r[metric_name]
            if raw is None:
                n_missing += 1
            elif _is_finite_number(raw):
                vals.append(float(raw))
            else:
                n_missing += 1
        elif derived is not None:
            v = derived(r)
            if v is None:
                n_missing += 1
            else:
                vals.append(float(v))
        else:
            n_missing += 1
    return vals, n_missing


def _verify_cell_parity(
    audit: U1ParityAudit,
    key: tuple[Any, ...],
    cell: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    label_prefix = _fmt_cell_key(key)
    n_rows = len(rows)
    if n_rows == 0:
        audit.fail(f"{label_prefix}: 0 rows in per_item.jsonl")
        return

    # Verify reported item counts
    for n_key in ("n_items", "n", "n_eval"):
        if n_key in cell and cell[n_key] is not None:
            if int(cell[n_key]) != n_rows:
                audit.fail(
                    f"{label_prefix}.{n_key}: summary reports {cell[n_key]}, per_item.jsonl has {n_rows}"
                )

    specs = _collect_cell_metric_specs(cell)
    if not specs:
        audit.fail(f"{label_prefix}: no summary metric mean/SE pairs found in summary.json cell")
        return

    checked_any = False
    for m_name, (rep_mean, rep_se) in sorted(specs.items()):
        # Allow explicitly None unpaired metrics when summary reports both mean=None and se=None
        if rep_mean is None and rep_se is None:
            continue

        vals, n_missing = _extract_series_for_metric(rows, m_name)
        if not vals:
            audit.fail(
                f"{label_prefix}.{m_name}: reported mean={rep_mean!r}, se={rep_se!r}, "
                "but per_item.jsonl has 0 values for this metric"
            )
            continue

        # Corrupt-token metrics can validly have a subset of rows when `n_corrupt_valid` is tracked
        is_corrupt_metric = "corrupt" in m_name
        if n_missing > 0 and not is_corrupt_metric:
            audit.fail(
                f"{label_prefix}.{m_name}: {n_missing}/{n_rows} per_item.jsonl rows missing values"
            )
            continue
        if is_corrupt_metric and "n_corrupt_valid" in cell and cell["n_corrupt_valid"] is not None:
            if len(vals) != int(cell["n_corrupt_valid"]):
                audit.fail(
                    f"{label_prefix}.{m_name}: n_corrupt_valid={cell['n_corrupt_valid']} != "
                    f"non-null rows={len(vals)}"
                )

        rec_mean, rec_se = _recompute_mean_se(vals)
        audit.check_mean(f"{label_prefix}.{m_name}.mean", rec_mean, rep_mean)
        if rep_se is not None:
            audit.check_se(f"{label_prefix}.{m_name}.se", rec_se, rep_se)
        checked_any = True

    if not checked_any:
        audit.fail(f"{label_prefix}: 0 non-null metrics were parity-checked against per_item.jsonl")


# ===========================================================================
# 4. Paired Rademacher Odd/Even Algebraic Identity Verification
# ===========================================================================

_PAIRED_TRIGGER_KEYS: tuple[str, ...] = (
    "odd_lp0",
    "even_lp0",
    "lp0_minus",
    "odd_z_tilde_gold",
    "even_z_tilde_gold",
    "ztg_minus",
    "z_tilde_gold_minus",
)


def _is_paired_row(row: Mapping[str, Any]) -> bool:
    if row.get("paired") is True or row.get("is_paired") is True:
        return True
    return any(row.get(k) is not None for k in _PAIRED_TRIGGER_KEYS)


def _verify_paired_identities(audit: U1ParityAudit, rows: Sequence[Mapping[str, Any]]) -> None:
    """Verify exact odd/even algebraic identities on EVERY paired row in `per_item.jsonl`."""
    for idx, row in enumerate(rows):
        if not _is_paired_row(row):
            continue
        audit.n_paired_rows_checked += 1
        key = _extract_cell_key(row, f"per_item.jsonl:row[{idx}]", audit)
        row_tag = f"row[{idx}] {_fmt_cell_key(key) if key else ''} item={row.get('item_idx', row.get('item_id', '?'))}"

        # 1. lp0 odd & even identities
        req_lp0 = ("lp0_plus", "lp0_minus", "lp0_pert", "odd_lp0", "even_lp0")
        missing_lp0 = [k for k in req_lp0 if not _is_finite_number(row.get(k))]
        if missing_lp0:
            audit.fail(f"{row_tag}: paired row missing/non-finite lp0 fields {missing_lp0}")
        else:
            lp_p = float(row["lp0_plus"])
            lp_m = float(row["lp0_minus"])
            lp_0 = float(row["lp0_pert"])
            odd_lp = float(row["odd_lp0"])
            even_lp = float(row["even_lp0"])

            exp_odd_lp = 0.5 * (lp_p - lp_m)
            exp_even_lp = 0.5 * (lp_p + lp_m) - lp_0
            err_odd_lp = abs(odd_lp - exp_odd_lp)
            err_even_lp = abs(even_lp - exp_even_lp)
            audit.n_identity_checks += 2
            if err_odd_lp > audit.max_odd_lp0_err:
                audit.max_odd_lp0_err = err_odd_lp
            if err_even_lp > audit.max_even_lp0_err:
                audit.max_even_lp0_err = err_even_lp
            if err_odd_lp >= PAIR_IDENTITY_TOL:
                audit.fail(
                    f"{row_tag}: odd_lp0 identity violation |{odd_lp:.8g} - 0.5*({lp_p:.8g}-{lp_m:.8g})| "
                    f"= {err_odd_lp:.3e} >= {PAIR_IDENTITY_TOL:.1e}"
                )
            if err_even_lp >= PAIR_IDENTITY_TOL:
                audit.fail(
                    f"{row_tag}: even_lp0 identity violation |{even_lp:.8g} - (0.5*({lp_p:.8g}+{lp_m:.8g})-{lp_0:.8g})| "
                    f"= {err_even_lp:.3e} >= {PAIR_IDENTITY_TOL:.1e}"
                )

        # 2. z_tilde_gold odd & even identities (accept both `ztg_*` and `z_tilde_gold_*`)
        ok_p, ztg_p_raw = _row_get_alias(row, ("ztg_plus", "z_tilde_gold_plus"))
        ok_m, ztg_m_raw = _row_get_alias(row, ("ztg_minus", "z_tilde_gold_minus"))
        ok_0, ztg_0_raw = _row_get_alias(row, ("ztg_pert", "z_tilde_gold_pert"))
        ok_odd = _is_finite_number(row.get("odd_z_tilde_gold"))
        ok_even = _is_finite_number(row.get("even_z_tilde_gold"))

        if not (ok_p and ok_m and ok_0 and ok_odd and ok_even and _is_finite_number(ztg_p_raw) and _is_finite_number(ztg_m_raw) and _is_finite_number(ztg_0_raw)):
            missing_ztg = []
            if not (ok_p and _is_finite_number(ztg_p_raw)):
                missing_ztg.append("ztg_plus")
            if not (ok_m and _is_finite_number(ztg_m_raw)):
                missing_ztg.append("ztg_minus")
            if not (ok_0 and _is_finite_number(ztg_0_raw)):
                missing_ztg.append("ztg_pert")
            if not ok_odd:
                missing_ztg.append("odd_z_tilde_gold")
            if not ok_even:
                missing_ztg.append("even_z_tilde_gold")
            audit.fail(f"{row_tag}: paired row missing/non-finite z_tilde_gold fields {missing_ztg}")
        else:
            zp = float(ztg_p_raw)
            zm = float(ztg_m_raw)
            z0 = float(ztg_0_raw)
            odd_z = float(row["odd_z_tilde_gold"])
            even_z = float(row["even_z_tilde_gold"])

            exp_odd_z = 0.5 * (zp - zm)
            exp_even_z = 0.5 * (zp + zm) - z0
            err_odd_z = abs(odd_z - exp_odd_z)
            err_even_z = abs(even_z - exp_even_z)
            audit.n_identity_checks += 2
            if err_odd_z > audit.max_odd_ztg_err:
                audit.max_odd_ztg_err = err_odd_z
            if err_even_z > audit.max_even_ztg_err:
                audit.max_even_ztg_err = err_even_z
            if err_odd_z >= PAIR_IDENTITY_TOL:
                audit.fail(
                    f"{row_tag}: odd_z_tilde_gold identity violation |{odd_z:.8g} - 0.5*({zp:.8g}-{zm:.8g})| "
                    f"= {err_odd_z:.3e} >= {PAIR_IDENTITY_TOL:.1e}"
                )
            if err_even_z >= PAIR_IDENTITY_TOL:
                audit.fail(
                    f"{row_tag}: even_z_tilde_gold identity violation |{even_z:.8g} - (0.5*({zp:.8g}+{zm:.8g})-{z0:.8g})| "
                    f"= {err_even_z:.3e} >= {PAIR_IDENTITY_TOL:.1e}"
                )

        # 3. Optional neg_z_tilde_corrupt odd & even identities when present
        ok_cp, cp_raw = _row_get_alias(row, ("nztc_plus", "neg_z_tilde_corrupt_plus"))
        ok_cm, cm_raw = _row_get_alias(row, ("nztc_minus", "neg_z_tilde_corrupt_minus"))
        ok_c0, c0_raw = _row_get_alias(row, ("nztc_pert", "neg_z_tilde_corrupt_pert"))
        if ok_cp and ok_cm and ok_c0 and _is_finite_number(cp_raw) and _is_finite_number(cm_raw) and _is_finite_number(c0_raw):
            if _is_finite_number(row.get("odd_neg_z_tilde_corrupt")):
                err_oc = abs(float(row["odd_neg_z_tilde_corrupt"]) - 0.5 * (float(cp_raw) - float(cm_raw)))
                audit.n_identity_checks += 1
                if err_oc >= PAIR_IDENTITY_TOL:
                    audit.fail(f"{row_tag}: odd_neg_z_tilde_corrupt identity violation err={err_oc:.3e}")
            if _is_finite_number(row.get("even_neg_z_tilde_corrupt")):
                err_ec = abs(
                    float(row["even_neg_z_tilde_corrupt"])
                    - (0.5 * (float(cp_raw) + float(cm_raw)) - float(c0_raw))
                )
                audit.n_identity_checks += 1
                if err_ec >= PAIR_IDENTITY_TOL:
                    audit.fail(f"{row_tag}: even_neg_z_tilde_corrupt identity violation err={err_ec:.3e}")


# ===========================================================================
# 5. Structural Invariant Verification on `summary.json`
# ===========================================================================


def _find_all_field_occurrences(
    obj: Any,
    target_key: str,
    path: str = "",
    out: list[tuple[str, Any]] | None = None,
) -> list[tuple[str, Any]]:
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            if k == target_key:
                out.append((sub, v))
            _find_all_field_occurrences(v, target_key, sub, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _find_all_field_occurrences(v, target_key, f"{path}[{i}]", out)
    return out


def _find_paired_dict_fields(
    obj: Any,
    key_a: str,
    key_b: str,
    path: str = "",
    out: list[tuple[str, Any, Any]] | None = None,
) -> list[tuple[str, Any, Any]]:
    if out is None:
        out = []
    if isinstance(obj, dict):
        if key_a in obj or key_b in obj:
            out.append((path or "<root>", obj.get(key_a), obj.get(key_b)))
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            _find_paired_dict_fields(v, key_a, key_b, sub, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _find_paired_dict_fields(v, key_a, key_b, f"{path}[{i}]", out)
    return out


def _is_gemma2_model_name(name: str) -> bool:
    low = str(name).lower()
    return ("gemma2" in low) or ("gemma-2" in low) or ("gemma_2" in low)


def _detect_is_synthetic(summary: Mapping[str, Any]) -> bool:
    for k in ("synthetic", "dryrun_synthetic", "is_synthetic"):
        if summary.get(k) is True:
            return True
    cfg = summary.get("config")
    if isinstance(cfg, Mapping):
        for k in ("synthetic", "dryrun_synthetic", "is_synthetic"):
            if cfg.get(k) is True:
                return True
    return False


def _verify_structural_invariants(
    audit: U1ParityAudit,
    summary: Mapping[str, Any],
    summary_cells: Mapping[tuple[Any, ...], dict[str, Any]],
    *,
    allow_synthetic_accuracy: bool = False,
) -> None:
    is_synthetic = _detect_is_synthetic(summary)

    # 1. q_resid_orth_err < 1e-4
    orth_hits = _find_all_field_occurrences(summary, "q_resid_orth_err")
    if not orth_hits:
        audit.fail("summary.json: missing structural invariant 'q_resid_orth_err'")
    for path, val in orth_hits:
        audit.n_invariant_checks += 1
        if not _is_finite_number(val) or float(val) >= ORTH_ERR_MAX:
            audit.fail(
                f"invariant {path}: expected q_resid_orth_err < {ORTH_ERR_MAX:.1e}, got {val!r}"
            )

    # 2. max_norm_mismatch < 1e-4 (also checks max_q2pi_norm_mismatch & max_qresid_norm_mismatch)
    norm_hits = _find_all_field_occurrences(summary, "max_norm_mismatch")
    extra_norm_hits = _find_all_field_occurrences(summary, "max_q2pi_norm_mismatch") + _find_all_field_occurrences(
        summary, "max_qresid_norm_mismatch"
    )
    all_norm_hits = norm_hits + extra_norm_hits
    if not all_norm_hits:
        audit.fail("summary.json: missing structural invariant 'max_norm_mismatch'")
    for path, val in all_norm_hits:
        audit.n_invariant_checks += 1
        if not _is_finite_number(val) or float(val) >= NORM_MISMATCH_MAX:
            audit.fail(
                f"invariant {path}: expected norm mismatch < {NORM_MISMATCH_MAX:.1e}, got {val!r}"
            )

    # 3. suffix_cache_parity_ok == True
    parity_hits = _find_all_field_occurrences(summary, "suffix_cache_parity_ok")
    if not parity_hits:
        audit.fail("summary.json: missing structural invariant 'suffix_cache_parity_ok'")
    for path, val in parity_hits:
        audit.n_invariant_checks += 1
        if val is not True:
            audit.fail(f"invariant {path}: expected suffix_cache_parity_ok == True, got {val!r}")

    # 4. On Gemma-2 mlp_out: clean_fvu_m_post < clean_fvu_m_raw (when non-synthetic)
    has_gemma2_mlp = any(
        _is_gemma2_model_name(k[0]) and k[2] == "mlp_out" for k in summary_cells.keys()
    )
    if has_gemma2_mlp and not is_synthetic:
        fvu_pairs = _find_paired_dict_fields(summary, "clean_fvu_m_post", "clean_fvu_m_raw")
        if not fvu_pairs:
            audit.fail(
                "summary.json: Gemma-2 mlp_out cells present (non-synthetic), but missing "
                "'clean_fvu_m_post' and 'clean_fvu_m_raw'"
            )
        for path, m_post, m_raw in fvu_pairs:
            audit.n_invariant_checks += 1
            if not _is_finite_number(m_post) or not _is_finite_number(m_raw):
                audit.fail(
                    f"invariant {path}: Gemma-2 mlp_out non-numeric clean_fvu_m_post={m_post!r}, "
                    f"clean_fvu_m_raw={m_raw!r}"
                )
            elif not (float(m_post) < float(m_raw)):
                audit.fail(
                    f"invariant {path}: Gemma-2 mlp_out FVU check failed: "
                    f"clean_fvu_m_post ({float(m_post):.6f}) >= clean_fvu_m_raw ({float(m_raw):.6f})"
                )
    elif has_gemma2_mlp and is_synthetic:
        audit.notes.append("Skipped Gemma-2 clean_fvu_m_post < clean_fvu_m_raw check (synthetic run)")

    # 5. On in_dist_cf: corrupt_own_known_frac >= 0.95
    has_in_dist_cf = any(k[3] == "in_dist_cf" for k in summary_cells.keys())
    if has_in_dist_cf:
        if is_synthetic and allow_synthetic_accuracy:
            audit.notes.append("Skipped in_dist_cf corrupt_own_known_frac >= 0.95 (--allow-synthetic)")
        else:
            frac_hits = _find_all_field_occurrences(summary, "corrupt_own_known_frac")
            # Ignore None entries that belong specifically to plato_xfamily diagnostics!
            non_null_hits = [(p, v) for p, v in frac_hits if v is not None]
            if not non_null_hits:
                audit.fail(
                    "summary.json: in_dist_cf cells present, but missing numeric 'corrupt_own_known_frac'"
                )
            for path, val in non_null_hits:
                audit.n_invariant_checks += 1
                if not _is_finite_number(val) or float(val) < CORRUPT_OWN_KNOWN_MIN:
                    audit.fail(
                        f"invariant {path}: in_dist_cf corrupt_own_known_frac={val!r} < {CORRUPT_OWN_KNOWN_MIN}"
                    )


# ===========================================================================
# 6. Top-Level Audit Runners & CLI
# ===========================================================================


def audit_u1_run(
    summary_path: Path,
    per_item_path: Path,
    *,
    allow_synthetic_accuracy: bool = False,
) -> U1ParityAudit:
    """Audit one `(summary.json, per_item.jsonl)` pair and return `U1ParityAudit`."""
    audit = U1ParityAudit(summary_path=str(summary_path), per_item_path=str(per_item_path))

    if not summary_path.exists():
        audit.fail(f"Missing summary file: {summary_path}")
        return audit
    if not per_item_path.exists():
        audit.fail(f"Missing per_item JSONL file: {per_item_path}")
        return audit

    try:
        summary = load_json_strict(summary_path)
    except Exception as exc:
        audit.fail(f"Strict JSON load failed for {summary_path}: {exc}")
        return audit

    if not isinstance(summary, dict):
        audit.fail(f"summary.json root must be a JSON object, got {type(summary).__name__}")
        return audit

    nf_summary = scan_nonfinite(summary, path=summary_path.name)
    if nf_summary:
        audit.fail(f"{summary_path.name}: found {len(nf_summary)} non-finite value(s): {nf_summary[:5]}")

    try:
        rows = load_jsonl_strict(per_item_path)
    except Exception as exc:
        audit.fail(f"Strict JSONL load failed for {per_item_path}: {exc}")
        return audit

    audit.n_jsonl_rows = len(rows)
    if not rows:
        audit.fail(f"{per_item_path}: empty per_item.jsonl (0 rows)")
        return audit

    for i, r in enumerate(rows):
        nf_row = scan_nonfinite(r, path=f"{per_item_path.name}:L{i + 1}")
        if nf_row:
            audit.fail(f"{per_item_path.name}:L{i + 1}: non-finite value(s): {nf_row[:5]}")

    # 1. Extract summary cells and group per_item.jsonl rows by exact 8-tuple cell key
    summary_cells = _extract_summary_cells(summary, audit)
    audit.n_summary_cells = len(summary_cells)

    jsonl_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(rows):
        key = _extract_cell_key(r, f"{per_item_path.name}:L{i + 1}", audit)
        if key is not None:
            jsonl_groups[key].append(r)
    audit.n_jsonl_cells = len(jsonl_groups)

    # 2. Exact bijection check between summary cells and JSONL groups
    audit.n_bijection_checks += 1
    sum_keys = set(summary_cells.keys())
    jl_keys = set(jsonl_groups.keys())
    only_in_summary = sorted(sum_keys - jl_keys)
    only_in_jsonl = sorted(jl_keys - sum_keys)
    if only_in_summary:
        audit.fail(
            f"Bijection mismatch: {len(only_in_summary)} cell(s) in summary.json missing from per_item.jsonl: "
            + ", ".join(_fmt_cell_key(k) for k in only_in_summary[:10])
        )
    if only_in_jsonl:
        audit.fail(
            f"Bijection mismatch: {len(only_in_jsonl)} cell(s) in per_item.jsonl missing from summary.json: "
            + ", ".join(_fmt_cell_key(k) for k in only_in_jsonl[:10])
        )

    # 3. Recompute means & SEs for every shared cell
    for key in sorted(sum_keys & jl_keys):
        _verify_cell_parity(audit, key, summary_cells[key], jsonl_groups[key])

    # 4. Verify exact odd/even algebraic identities on every paired row
    _verify_paired_identities(audit, rows)

    # If any summary cell reports non-null odd_lp0 / even_lp0, require paired_rows_checked > 0
    summary_claims_paired = any(
        (c.get("odd_lp0") is not None or c.get("odd_lp0_mean") is not None)
        for c in summary_cells.values()
    )
    if summary_claims_paired and audit.n_paired_rows_checked == 0:
        audit.fail(
            "summary.json reports paired odd/even metrics, but 0 paired rows were found in per_item.jsonl"
        )

    # 5. Verify all structural invariants
    _verify_structural_invariants(
        audit,
        summary,
        summary_cells,
        allow_synthetic_accuracy=allow_synthetic_accuracy,
    )

    return audit


def discover_u1_runs(results_dir: Path) -> list[tuple[Path, Path]]:
    """Locate `(summary.json, per_item.jsonl)` pairs directly under or nested inside `results_dir`."""
    direct_sum = results_dir / "summary.json"
    direct_jl = results_dir / "per_item.jsonl"
    if direct_sum.exists() or direct_jl.exists():
        return [(direct_sum, direct_jl)]

    pairs: list[tuple[Path, Path]] = []
    for sp in sorted(results_dir.rglob("summary.json")):
        pairs.append((sp, sp.parent / "per_item.jsonl"))
    return pairs


def audit_u1_dir(
    results_dir: Path,
    *,
    allow_synthetic_accuracy: bool = False,
) -> dict[str, Any]:
    """Audit all U1 runs inside `results_dir` and build the Gate-4 JSON report."""
    pairs = discover_u1_runs(results_dir)
    if not pairs:
        return {
            "results_dir": str(results_dir),
            "passed": False,
            "n_runs": 0,
            "n_errors": 1,
            "errors": [f"No summary.json / per_item.jsonl found under {results_dir}"],
            "runs": [],
        }

    run_reports: list[dict[str, Any]] = []
    all_errors: list[str] = []
    for sp, jp in pairs:
        rep = audit_u1_run(sp, jp, allow_synthetic_accuracy=allow_synthetic_accuracy)
        rep_d = rep.to_dict()
        run_reports.append(rep_d)
        for err in rep.errors:
            all_errors.append(f"[{sp.parent.name}] {err}")

    return {
        "results_dir": str(results_dir),
        "passed": len(all_errors) == 0,
        "n_runs": len(run_reports),
        "n_errors": len(all_errors),
        "errors": all_errors,
        "runs": run_reports,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate-4 Deterministic Parity Auditor for U1 (attribution_leakage)")
    p.add_argument(
        "--results-dir",
        type=str,
        default="results/attribution_leakage",
        help="Directory containing summary.json & per_item.jsonl (or subdirectories thereof)",
    )
    p.add_argument("--summary", type=str, default=None, help="Explicit path to summary.json")
    p.add_argument("--per-item", type=str, default=None, help="Explicit path to per_item.jsonl")
    p.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Output path for gate4_u1_parity_report.json (default: <results-dir>/gate4_u1_parity_report.json)",
    )
    p.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Relax in_dist_cf corrupt_own_known_frac >= 0.95 ONLY when summary marks synthetic=True",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    if args.summary or args.per_item:
        if not (args.summary and args.per_item):
            print("ERROR: Must pass BOTH --summary and --per-item when overriding paths.", file=sys.stderr)
            sys.exit(2)
        sp = Path(args.summary)
        jp = Path(args.per_item)
        rep = audit_u1_run(sp, jp, allow_synthetic_accuracy=bool(args.allow_synthetic))
        report: dict[str, Any] = {
            "results_dir": str(sp.parent),
            "passed": len(rep.errors) == 0,
            "n_runs": 1,
            "n_errors": len(rep.errors),
            "errors": list(rep.errors),
            "runs": [rep.to_dict()],
        }
        out_path = Path(args.out_json) if args.out_json else (sp.parent / "gate4_u1_parity_report.json")
    else:
        rdir = Path(args.results_dir)
        report = audit_u1_dir(rdir, allow_synthetic_accuracy=bool(args.allow_synthetic))
        out_path = Path(args.out_json) if args.out_json else (rdir / "gate4_u1_parity_report.json")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    total_cells = sum(r.get("n_summary_cells", 0) for r in report["runs"])
    total_rows = sum(r.get("n_jsonl_rows", 0) for r in report["runs"])
    total_ids = sum(r.get("n_identity_checks", 0) for r in report["runs"])
    total_inv = sum(r.get("n_invariant_checks", 0) for r in report["runs"])

    print(
        f"[Gate-4 U1 Parity Audit] passed={report['passed']} n_errors={report['n_errors']} "
        f"| runs={report['n_runs']} cells={total_cells} rows={total_rows} "
        f"identity_checks={total_ids} invariant_checks={total_inv} -> {out_path}",
        flush=True,
    )
    if report["n_errors"] > 0:
        print("FAILING KEYS / ERRORS:", flush=True)
        for err in report["errors"]:
            print(f"  - {err}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
