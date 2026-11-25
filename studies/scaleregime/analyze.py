#!/usr/bin/env python3
"""SCALEREGIME Analysis, Sample Audit, C4 Blind Scaling-Law Fitter, and Publication Figures.

Owned exclusively by the Analysis & Figure Generation Engineer.
Consumes `metrics.json`, `verdict.json`, `controls.json`, and `samples/*.jsonl` produced by
`studies/scaleregime/run_model.py` (I1, I2, I4, C3) and `studies/scaleregime/run_i3.py` (I3).

Key guarantees (per CLAUDE.md & SPEC.md):
  1. Verifies `verdict.json == PASS` and `corpus.manifest_sha256` parity across all LM runs
     (failing loudly on VOID or manifest mismatch unless explicitly overridden).
  2. Reads `samples/*.jsonl` strictly with `\\n` split (NEVER `.splitlines()`, immune to U+2028/U+2029)
     and verifies >= 1 low-loss correct and >= 1 high-loss wrong real sample per arm.
  3. Fits C4 scaling laws strictly on discovery models (hard-refusing any `gemma-4` / sealed model),
     emitting deterministic `c4_predictions.json` and evaluating out-of-sample R^2, Spearman rho,
     and the `H_PLE_ABSORB` residual sign test when `--eval-sealed` is passed.
  4. Generates publication PNG + PDF figures directly from `metrics.json` (Agg backend), with
     explicit null lines, 95% CI error bars, declarative data-driven titles, and git-SHA footers,
     gracefully skipping figures whose wave data is not yet present.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr, t as student_t


# ---------------------------------------------------------------------------
# Physical Constants & C6 Group Definitions (THEORY_SYNTHESIS.md & SPEC.md)
# ---------------------------------------------------------------------------

# Exact asymptotic squared-L2 tail energy dropped at p=0.90 in Haar-random basis:
# eta_Gauss(0.90) = 0.90 - 2 * tau_0.90 * phi(tau_0.90) = 0.56071
ETA_GAUSS_P90 = 0.56071
NARROW_DENSE_MAX_DTOT = 9728.0  # Qwen3-0.6B (3072), 1.7B (6144), 4B (9728)
DEEP_MOE_MODELS = {
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3.6-35B-A3B",
    "google/gemma-4-26B-A4B-it",
}


# ---------------------------------------------------------------------------
# Canonical Model Roster Metadata (SPEC.md §3.1)
# ---------------------------------------------------------------------------

MODEL_ROSTER: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3.6-35B-A3B": {
        "short": "Qwen3.6-35B-A3B",
        "role": "Preflight MoE 32x",
        "family": "qwen3",
        "is_moe": True,
        "has_shared": True,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 40,
        "d": 2048,
        "d_act": 4096,
        "d_tot": 131072,
        "d_act_rs": 4608,
        "d_tot_rs": 131584,
        "top_k": 8,
        "order": 0,
    },
    "Qwen/Qwen3-0.6B": {
        "short": "Qwen3-0.6B",
        "role": "Qwen Dense",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 28,
        "d": 1024,
        "d_act": 3072,
        "d_tot": 3072,
        "top_k": None,
        "order": 1,
    },
    "Qwen/Qwen3-1.7B": {
        "short": "Qwen3-1.7B",
        "role": "Qwen Dense (Active Match)",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 28,
        "d": 2048,
        "d_act": 6144,
        "d_tot": 6144,
        "top_k": None,
        "order": 2,
    },
    "Qwen/Qwen3-4B": {
        "short": "Qwen3-4B",
        "role": "Qwen Dense",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 36,
        "d": 2560,
        "d_act": 9728,
        "d_tot": 9728,
        "top_k": None,
        "order": 3,
    },
    "Qwen/Qwen3-4B-Base": {
        "short": "Qwen3-4B-Base",
        "role": "Base Control",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": True,
        "has_ple": False,
        "L": 36,
        "d": 2560,
        "d_act": 9728,
        "d_tot": 9728,
        "top_k": None,
        "order": 4,
    },
    "Qwen/Qwen3-8B": {
        "short": "Qwen3-8B",
        "role": "Qwen Dense",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 36,
        "d": 4096,
        "d_act": 12288,
        "d_tot": 12288,
        "top_k": None,
        "order": 5,
    },
    "Qwen/Qwen3-14B": {
        "short": "Qwen3-14B",
        "role": "Qwen Dense",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 40,
        "d": 5120,
        "d_act": 17408,
        "d_tot": 17408,
        "top_k": None,
        "order": 6,
    },
    "Qwen/Qwen3-32B": {
        "short": "Qwen3-32B",
        "role": "Qwen Dense (Total Match)",
        "family": "qwen3",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 64,
        "d": 5120,
        "d_act": 25600,
        "d_tot": 25600,
        "top_k": None,
        "order": 7,
    },
    "Qwen/Qwen3-30B-A3B": {
        "short": "Qwen3-30B-A3B",
        "role": "Qwen MoE 16x",
        "family": "qwen3",
        "is_moe": True,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 48,
        "d": 2048,
        "d_act": 6144,
        "d_tot": 98304,
        "top_k": 8,
        "order": 8,
    },
    "Qwen/Qwen3-30B-A3B-Base": {
        "short": "Qwen3-30B-A3B-Base",
        "role": "Base MoE Control",
        "family": "qwen3",
        "is_moe": True,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": True,
        "has_ple": False,
        "L": 48,
        "d": 2048,
        "d_act": 6144,
        "d_tot": 98304,
        "top_k": 8,
        "order": 9,
    },
    "allenai/OLMoE-1B-7B-0125-Instruct": {
        "short": "OLMoE-1B-7B",
        "role": "MoE 8x (C4 point)",
        "family": "olmoe",
        "is_moe": True,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": False,
        "is_base": False,
        "has_ple": False,
        "L": 16,
        "d": 2048,
        "d_act": 8192,
        "d_tot": 65536,
        "top_k": 8,
        "order": 10,
    },
    "google/gemma-4-E2B-it": {
        "short": "gemma-4-E2B-it",
        "role": "Sealed Dense PLE",
        "family": "gemma4",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": True,
        "is_base": False,
        "has_ple": True,
        "L": 35,
        "d": 1536,
        "d_act": (15 * 6144 + 20 * 12288) / 35.0,  # 9654.857142857143
        "d_tot": (15 * 6144 + 20 * 12288) / 35.0,
        "top_k": None,
        "order": 11,
    },
    "google/gemma-4-E4B-it": {
        "short": "gemma-4-E4B-it",
        "role": "Sealed Dense PLE",
        "family": "gemma4",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": True,
        "is_base": False,
        "has_ple": True,
        "L": 42,
        "d": 2560,
        "d_act": 10240,
        "d_tot": 10240,
        "top_k": None,
        "order": 12,
    },
    "google/gemma-4-26B-A4B-it": {
        "short": "gemma-4-26B-A4B-it",
        "role": "Sealed Within-Layer Dense+MoE",
        "family": "gemma4",
        "is_moe": True,
        "has_shared": False,
        "is_parallel": True,
        "is_sealed": True,
        "is_base": False,
        "has_ple": False,
        "L": 30,
        "d": 2816,
        "d_act": 5632,       # MoE branch: 8 * 704
        "d_tot": 90112,      # MoE branch: 128 * 704
        "d_dense": 2112,
        "d_act_combined": 2112 + 5632,
        "d_tot_combined": 2112 + 90112,
        "top_k": 8,
        "order": 13,
    },
    "google/gemma-4-31B-it": {
        "short": "gemma-4-31B-it",
        "role": "Sealed Dense Total Match",
        "family": "gemma4",
        "is_moe": False,
        "has_shared": False,
        "is_parallel": False,
        "is_sealed": True,
        "is_base": False,
        "has_ple": False,
        "L": 60,
        "d": 5376,
        "d_act": 21504,
        "d_tot": 21504,
        "top_k": None,
        "order": 14,
    },
}

# Sealed Gemma 4 prediction targets (including E2B-it L0-14 / L15-34 & 26B-A4B-it branches)
SEALED_GEMMA4_TARGETS: list[dict[str, Any]] = [
    {
        "target_id": "google/gemma-4-E2B-it",
        "model": "google/gemma-4-E2B-it",
        "variant": "mean_layers",
        "primary_eval": True,
        "has_ple": True,
        "is_moe": False,
        "L": 35,
        "d": 1536,
        "d_act": (15 * 6144 + 20 * 12288) / 35.0,
        "d_tot": (15 * 6144 + 20 * 12288) / 35.0,
    },
    {
        "target_id": "google/gemma-4-E2B-it:L0-14",
        "model": "google/gemma-4-E2B-it",
        "variant": "L0-14",
        "primary_eval": False,
        "has_ple": True,
        "is_moe": False,
        "L": 35,
        "d": 1536,
        "d_act": 6144.0,
        "d_tot": 6144.0,
    },
    {
        "target_id": "google/gemma-4-E2B-it:L15-34",
        "model": "google/gemma-4-E2B-it",
        "variant": "L15-34",
        "primary_eval": False,
        "has_ple": True,
        "is_moe": False,
        "L": 35,
        "d": 1536,
        "d_act": 12288.0,
        "d_tot": 12288.0,
    },
    {
        "target_id": "google/gemma-4-E4B-it",
        "model": "google/gemma-4-E4B-it",
        "variant": "uniform",
        "primary_eval": True,
        "has_ple": True,
        "is_moe": False,
        "L": 42,
        "d": 2560,
        "d_act": 10240.0,
        "d_tot": 10240.0,
    },
    {
        "target_id": "google/gemma-4-26B-A4B-it",
        "model": "google/gemma-4-26B-A4B-it",
        "variant": "moe_branch",
        "primary_eval": True,
        "has_ple": False,
        "is_moe": True,
        "L": 30,
        "d": 2816,
        "d_act": 5632.0,
        "d_tot": 90112.0,
    },
    {
        "target_id": "google/gemma-4-26B-A4B-it:dense_branch",
        "model": "google/gemma-4-26B-A4B-it",
        "variant": "dense_branch",
        "primary_eval": False,
        "has_ple": False,
        "is_moe": False,
        "L": 30,
        "d": 2816,
        "d_act": 2112.0,
        "d_tot": 2112.0,
    },
    {
        "target_id": "google/gemma-4-26B-A4B-it:combined",
        "model": "google/gemma-4-26B-A4B-it",
        "variant": "combined",
        "primary_eval": False,
        "has_ple": False,
        "is_moe": True,
        "L": 30,
        "d": 2816,
        "d_act": 2112.0 + 5632.0,
        "d_tot": 2112.0 + 90112.0,
    },
    {
        "target_id": "google/gemma-4-31B-it",
        "model": "google/gemma-4-31B-it",
        "variant": "uniform",
        "primary_eval": True,
        "has_ple": False,
        "is_moe": False,
        "L": 60,
        "d": 5376,
        "d_act": 21504.0,
        "d_tot": 21504.0,
    },
]


# ---------------------------------------------------------------------------
# Low-level Utilities (Strict JSONL, Provenance, Formatting)
# ---------------------------------------------------------------------------


def is_sealed_model_name(model_name: str) -> bool:
    low = model_name.lower()
    if "gemma-4" in low or "gemma4" in low or "gemma_4" in low:
        return True
    meta = MODEL_ROSTER.get(model_name)
    return bool(meta and meta.get("is_sealed", False))


def get_git_sha() -> str:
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


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    """Read JSONL strictly split on '\\n' (NEVER .splitlines(), immune to U+2028/U+2029)."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL sample file not found: {path}")
    with open(path, "r", encoding="utf-8", newline="") as fh:
        raw = fh.read()
    if raw == "":
        return []
    if raw.endswith("\n"):
        raw = raw[:-1]
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw.split("\n"), start=1):
        if line == "":
            raise ValueError(f"Empty line at {path}:{lineno}")
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Non-object JSON record at {path}:{lineno}")
        records.append(obj)
    return records


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _fmt(val: Any, digits: int = 3, pct: bool = False) -> str:
    if not _is_finite(val):
        return "--"
    x = float(val)
    if pct:
        return f"{100.0 * x:.{digits}f}%"
    return f"{x:.{digits}f}"


def _fmt_ci(block: dict[str, Any] | None, digits: int = 2, pct: bool = False) -> str:
    if not isinstance(block, dict):
        return "--"
    pt = block.get("point_exact", block.get("point", block.get("rel_dnll")))
    if not _is_finite(pt):
        return "--"
    boot = block.get("window_boot", block.get("rel_dnll_window_boot", block))
    lo = boot.get("ci_low") if isinstance(boot, dict) else None
    hi = boot.get("ci_high") if isinstance(boot, dict) else None
    if block.get("dense_identity"):
        return "1.00"
    if _is_finite(lo) and _is_finite(hi):
        return f"{_fmt(pt, digits, pct)} [{_fmt(lo, digits, pct)}, {_fmt(hi, digits, pct)}]"
    return _fmt(pt, digits, pct)


def _extract_ratio_metric(block: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(block, dict):
        return None
    pt = block.get("point_exact")
    if not _is_finite(pt):
        wb = block.get("window_boot")
        pt = wb.get("point") if isinstance(wb, dict) else None
    if not _is_finite(pt):
        return None
    wb = block.get("window_boot") if isinstance(block.get("window_boot"), dict) else {}
    return {
        "point": float(pt),
        "ci_low": float(wb["ci_low"]) if _is_finite(wb.get("ci_low")) else None,
        "ci_high": float(wb["ci_high"]) if _is_finite(wb.get("ci_high")) else None,
        "numerator_dnll_nats": float(block["numerator_dnll_nats"]) if _is_finite(block.get("numerator_dnll_nats")) else None,
        "denominator_dnll_nats": float(block["denominator_dnll_nats"]) if _is_finite(block.get("denominator_dnll_nats")) else None,
        "dense_identity": bool(block.get("dense_identity", False)),
    }


def _extract_delta_metric(block: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(block, dict):
        return None
    if not _is_finite(block.get("dnll_nats")):
        return None
    dboot = block.get("dnll_window_boot") if isinstance(block.get("dnll_window_boot"), dict) else {}
    rboot = block.get("rel_dnll_window_boot") if isinstance(block.get("rel_dnll_window_boot"), dict) else {}
    return {
        "dnll_nats": float(block["dnll_nats"]),
        "dbpb": float(block["dbpb"]) if _is_finite(block.get("dbpb")) else None,
        "rel_dnll": float(block["rel_dnll"]) if _is_finite(block.get("rel_dnll")) else None,
        "dnll_ci_low": float(dboot["ci_low"]) if _is_finite(dboot.get("ci_low")) else None,
        "dnll_ci_high": float(dboot["ci_high"]) if _is_finite(dboot.get("ci_high")) else None,
        "rel_ci_low": float(rboot["ci_low"]) if _is_finite(rboot.get("ci_low")) else None,
        "rel_ci_high": float(rboot["ci_high"]) if _is_finite(rboot.get("ci_high")) else None,
    }


def resolve_model_meta(model_name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    if model_name in MODEL_ROSTER:
        meta = dict(MODEL_ROSTER[model_name])
        meta["is_synthetic"] = False
        return meta
    # Match by short name if someone passed a stripped ID
    for full_id, m in MODEL_ROSTER.items():
        if m["short"].lower() == model_name.lower():
            meta = dict(m)
            meta["is_synthetic"] = False
            return meta

    # Fallback inference from arch_summary / model_meta (e.g. synthetic_* runs)
    arch = metrics.get("arch_summary") or {}
    mmeta = metrics.get("model_meta") or {}
    is_synth = bool(mmeta.get("is_synthetic", model_name.startswith("synthetic")))
    is_moe = bool(arch.get("is_moe", metrics.get("architecture_kind") in ("moe", "parallel_dense_moe")))
    is_parallel = bool(arch.get("is_parallel_dense_moe", metrics.get("architecture_kind") == "parallel_dense_moe"))
    has_shared = bool(arch.get("has_shared_expert", False))
    n_layers = int(arch.get("n_layers", metrics.get("n_layers", mmeta.get("n_layers", 0)) or 0))
    d_model = int(arch.get("d_model", mmeta.get("d_model", 0) or 0))
    num_e = arch.get("num_experts_l0")
    d_exp = arch.get("d_exp_l0")
    d_dense = arch.get("d_dense_l0")

    if is_moe and num_e and d_exp:
        top_k = 2 if is_synth else 8
        d_act = float(min(int(num_e), top_k) * int(d_exp))
        d_tot = float(int(num_e) * int(d_exp))
    elif d_dense:
        top_k = None
        d_act = float(d_dense)
        d_tot = float(d_dense)
    else:
        top_k = None
        d_act = float(d_model) if d_model > 0 else None
        d_tot = float(d_model) if d_model > 0 else None

    role = "Synthetic Parallel" if is_parallel else ("Synthetic MoE" if is_moe else ("Synthetic Dense" if is_synth else "Model"))
    return {
        "short": model_name.split("/")[-1],
        "role": role,
        "family": "synthetic" if is_synth else "unknown",
        "is_moe": is_moe,
        "has_shared": has_shared,
        "is_parallel": is_parallel,
        "is_sealed": is_sealed_model_name(model_name),
        "is_base": model_name.lower().endswith("-base"),
        "has_ple": False,
        "is_synthetic": is_synth,
        "L": n_layers if n_layers > 0 else None,
        "d": d_model if d_model > 0 else None,
        "d_dense": float(d_dense) if d_dense else None,
        "d_act": d_act,
        "d_tot": d_tot,
        "top_k": top_k,
        "order": 100,
    }


# ---------------------------------------------------------------------------
# 1. Recursive Discovery, Verdict Gate Check, and Manifest Parity Check
# ---------------------------------------------------------------------------


def discover_run_dirs(inputs: Sequence[str]) -> list[Path]:
    """Recursively discover directories containing `metrics.json`."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw_in in inputs:
        p = Path(raw_in).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw_in}")
        if p.is_file():
            if p.name == "metrics.json":
                d = p.parent
                if d not in seen:
                    seen.add(d)
                    found.append(d)
            else:
                raise ValueError(f"Expected directory or metrics.json, got file: {raw_in}")
        else:
            for mf in sorted(p.rglob("metrics.json")):
                d = mf.parent
                if d not in seen:
                    seen.add(d)
                    found.append(d)
    if not found:
        raise ValueError(f"No metrics.json files found under inputs: {list(inputs)}")
    return found


def load_and_verify_runs(
    run_dirs: Sequence[Path],
    allow_void: bool = False,
    allow_manifest_mismatch: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load each run dir, verify verdict.json == PASS, controls.json, and manifest_sha256 parity."""
    runs: list[dict[str, Any]] = []
    void_runs: list[str] = []
    lm_manifests: dict[str, list[str]] = {}
    i2_manifests: dict[str, list[str]] = {}

    for rdir in run_dirs:
        mpath = rdir / "metrics.json"
        vpath = rdir / "verdict.json"
        cpath = rdir / "controls.json"
        sdir = rdir / "samples"

        metrics = read_json(mpath)
        verdict_obj = read_json(vpath) if vpath.is_file() else None
        controls_ok = False
        if cpath.is_file():
            _ = read_json(cpath)
            controls_ok = True

        run_kind = "i3" if metrics.get("instrument") == "I3" else "lm"
        model_name = str(metrics.get("model", rdir.name))
        verdict_str = (
            str(verdict_obj.get("verdict"))
            if isinstance(verdict_obj, dict) and verdict_obj.get("verdict") is not None
            else str(metrics.get("verdict", "MISSING"))
        )
        passed_gates = verdict_obj.get("passed_gates", []) if isinstance(verdict_obj, dict) else []
        failed_gates = verdict_obj.get("failed_gates", []) if isinstance(verdict_obj, dict) else []
        missing_gates = verdict_obj.get("missing_gates", []) if isinstance(verdict_obj, dict) else []

        verdict_pass = (verdict_str == "PASS") and (verdict_obj is not None)
        if not verdict_pass:
            void_runs.append(
                f"{model_name} ({rdir}): verdict={verdict_str} failed={failed_gates} missing={missing_gates}"
            )

        manifest_sha = None
        if run_kind == "lm":
            corpus = metrics.get("corpus") or {}
            manifest_sha = corpus.get("manifest_sha256")
            lm_manifests.setdefault(str(manifest_sha), []).append(f"{model_name} [{rdir.name}]")
            i2 = metrics.get("i2_probes")
            if isinstance(i2, dict) and i2.get("manifest_sha256"):
                i2_manifests.setdefault(str(i2["manifest_sha256"]), []).append(f"{model_name} [{rdir.name}]")

        runs.append(
            {
                "dir": rdir,
                "kind": run_kind,
                "model": model_name,
                "mode": metrics.get("mode", "i3" if run_kind == "i3" else "unknown"),
                "wave": metrics.get("wave"),
                "split": metrics.get("split"),
                "verdict": verdict_str,
                "verdict_pass": verdict_pass,
                "passed_gates": passed_gates,
                "failed_gates": failed_gates,
                "missing_gates": missing_gates,
                "controls_present": controls_ok,
                "samples_dir": sdir if sdir.is_dir() else None,
                "manifest_sha256": manifest_sha,
                "metrics": metrics,
                "verdict_obj": verdict_obj,
            }
        )

    lm_manifest_parity = len(lm_manifests) <= 1
    i2_manifest_parity = len(i2_manifests) <= 1

    verification = {
        "n_runs": len(runs),
        "all_verdicts_pass": len(void_runs) == 0,
        "void_runs": void_runs,
        "lm_manifest_parity": lm_manifest_parity,
        "lm_manifests": lm_manifests,
        "i2_manifest_parity": i2_manifest_parity,
        "i2_manifests": i2_manifests,
    }

    if void_runs and not allow_void:
        details = "\n  - ".join(void_runs)
        raise RuntimeError(
            f"VERDICT GATE FAILURE: {len(void_runs)} run(s) did not pass verdict.json == PASS "
            f"(pass --allow-void only for diagnostic inspection):\n  - {details}"
        )

    if (not lm_manifest_parity or not i2_manifest_parity) and not allow_manifest_mismatch:
        raise RuntimeError(
            "MANIFEST PARITY FAILURE: models were not evaluated on identical frozen manifests!\n"
            f"  LM manifests: {json.dumps(lm_manifests, indent=2)}\n"
            f"  I2 manifests: {json.dumps(i2_manifests, indent=2)}\n"
            "Pass --allow-manifest-mismatch only if intentionally combining distinct splits."
        )

    return runs, verification


# ---------------------------------------------------------------------------
# 2. Structured Metric Extraction & Model Consolidation
# ---------------------------------------------------------------------------


def _summarize_i2(i2_probes: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(i2_probes, dict) or not i2_probes.get("suites"):
        return None
    suites: dict[str, Any] = i2_probes["suites"]
    primary_gate_key = str(i2_probes.get("primary_gate_key", ""))
    if ":" in primary_gate_key:
        act_key, pool_mode = primary_gate_key.split(":", 1)
    else:
        act_key, pool_mode = "", "mean_pool"

    per_suite: dict[str, Any] = {}
    full_vals: list[float] = []
    shuf_vals: list[float] = []
    nat16_vals: list[float] = []
    rot16_vals: list[float] = []
    ncr16_vals: list[float] = []
    dauroc16_vals: list[float] = []
    ncr_by_k: dict[str, list[float]] = {}
    dauroc_by_k: dict[str, list[float]] = {}

    for sname, sdict in suites.items():
        if not isinstance(sdict, dict) or not sdict:
            continue
        chosen_act = act_key if act_key in sdict else (
            "d0.50_moe" if "d0.50_moe" in sdict else (
                "d0.50_dense" if "d0.50_dense" in sdict else sorted(sdict.keys())[0]
            )
        )
        pdict = sdict.get(chosen_act, {})
        chosen_pool = pool_mode if pool_mode in pdict else sorted(pdict.keys())[0]
        res = pdict.get(chosen_pool, {})
        if not isinstance(res, dict):
            continue

        af = res.get("AUROC_full")
        ash = res.get("AUROC_shuf")
        anat16 = (res.get("AUROC_nat") or {}).get("16")
        arot16 = (res.get("AUROC_rot") or {}).get("16")
        ncr16 = (res.get("NCR") or {}).get("16")
        d16 = (res.get("dAUROC_nat_rot") or {}).get("16")

        per_suite[sname] = {
            "act_key": chosen_act,
            "pool_mode": chosen_pool,
            "AUROC_full": float(af) if _is_finite(af) else None,
            "AUROC_shuf": float(ash) if _is_finite(ash) else None,
            "AUROC_nat_16": float(anat16) if _is_finite(anat16) else None,
            "AUROC_rot_16": float(arot16) if _is_finite(arot16) else None,
            "NCR_16": float(ncr16) if _is_finite(ncr16) else None,
            "dAUROC_nat_rot_16": float(d16) if _is_finite(d16) else None,
        }
        if _is_finite(af):
            full_vals.append(float(af))
        if _is_finite(ash):
            shuf_vals.append(float(ash))
        if _is_finite(anat16):
            nat16_vals.append(float(anat16))
        if _is_finite(arot16):
            rot16_vals.append(float(arot16))
        if _is_finite(ncr16):
            ncr16_vals.append(float(ncr16))
        if _is_finite(d16):
            dauroc16_vals.append(float(d16))

        for k_str, v in (res.get("NCR") or {}).items():
            if _is_finite(v):
                ncr_by_k.setdefault(str(k_str), []).append(float(v))
        for k_str, v in (res.get("dAUROC_nat_rot") or {}).items():
            if _is_finite(v):
                dauroc_by_k.setdefault(str(k_str), []).append(float(v))

    def _mean_std(xs: list[float]) -> tuple[float | None, float | None]:
        if not xs:
            return None, None
        arr = np.asarray(xs, dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0

    af_m, af_s = _mean_std(full_vals)
    ash_m, ash_s = _mean_std(shuf_vals)
    an16_m, an16_s = _mean_std(nat16_vals)
    ar16_m, ar16_s = _mean_std(rot16_vals)
    ncr16_m, ncr16_s = _mean_std(ncr16_vals)
    d16_m, d16_s = _mean_std(dauroc16_vals)

    return {
        "primary_gate_key": primary_gate_key,
        "n_suites": len(per_suite),
        "AUROC_full_mean": af_m,
        "AUROC_full_std": af_s,
        "AUROC_shuf_mean": ash_m,
        "AUROC_shuf_std": ash_s,
        "AUROC_nat_16_mean": an16_m,
        "AUROC_nat_16_std": an16_s,
        "AUROC_rot_16_mean": ar16_m,
        "AUROC_rot_16_std": ar16_s,
        "NCR_16_mean": ncr16_m,
        "NCR_16_std": ncr16_s,
        "dAUROC_nat_rot_16_mean": d16_m,
        "dAUROC_nat_rot_16_std": d16_s,
        "NCR_by_k_mean": {k: float(np.mean(vs)) for k, vs in ncr_by_k.items()},
        "dAUROC_by_k_mean": {k: float(np.mean(vs)) for k, vs in dauroc_by_k.items()},
        "per_suite": per_suite,
    }


def _summarize_c3(c3_parallel: dict[str, Any] | None, arms: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(c3_parallel, dict) or not c3_parallel.get("branches"):
        return None
    branches_out: dict[str, Any] = {}
    for br, bdata in c3_parallel["branches"].items():
        if not isinstance(bdata, dict):
            continue
        nat_blk = _extract_delta_metric(bdata.get("native_p0.90"))
        sh_blk = _extract_delta_metric(bdata.get("shrink_a0.2"))
        svd_arm = arms.get(f"c3_{br}_svd_within_p0.90")
        nat_arm = arms.get(f"c3_{br}_native_p0.9")
        bnat_arm = arms.get(f"c3_{br}_bulk_native_p0.90")
        rw_vals = [
            float(arms[f"c3_{br}_rot_within_p0.90_s{s}"]["dnll_nats_vs_base"])
            for s in (0, 1, 2)
            if isinstance(arms.get(f"c3_{br}_rot_within_p0.90_s{s}"), dict)
            and _is_finite(arms[f"c3_{br}_rot_within_p0.90_s{s}"].get("dnll_nats_vs_base"))
        ]
        bw_vals = [
            float(arms[f"c3_{br}_bulk_within_p0.90_s{s}"]["dnll_nats_vs_base"])
            for s in (0, 1, 2)
            if isinstance(arms.get(f"c3_{br}_bulk_within_p0.90_s{s}"), dict)
            and _is_finite(arms[f"c3_{br}_bulk_within_p0.90_s{s}"].get("dnll_nats_vs_base"))
        ]
        svd_dnll = float(svd_arm["dnll_nats_vs_base"]) if isinstance(svd_arm, dict) and _is_finite(svd_arm.get("dnll_nats_vs_base")) else None
        nat_dnll = float(nat_arm["dnll_nats_vs_base"]) if isinstance(nat_arm, dict) and _is_finite(nat_arm.get("dnll_nats_vs_base")) else None
        bnat_dnll = float(bnat_arm["dnll_nats_vs_base"]) if isinstance(bnat_arm, dict) and _is_finite(bnat_arm.get("dnll_nats_vs_base")) else None

        dnll_90_val = nat_blk.get("dnll_nats") if isinstance(nat_blk, dict) else nat_dnll
        dnll_sh_val = sh_blk.get("dnll_nats") if isinstance(sh_blk, dict) else None
        if _is_finite(dnll_90_val) and _is_finite(dnll_sh_val):
            if float(dnll_90_val) > 0.0 and float(dnll_sh_val) > 0.0:
                alpha_eq_val: float | None = 0.2 * math.sqrt(float(dnll_90_val) / float(dnll_sh_val))
            else:
                alpha_eq_val = None
        else:
            raw_aeq = bdata.get("alpha_eq_0.90")
            alpha_eq_val = float(raw_aeq) if (_is_finite(raw_aeq) and float(raw_aeq) > 0.0) else None

        branches_out[br] = {
            "native_p0.90": nat_blk,
            "full_p1.0": _extract_delta_metric(bdata.get("full_p1.0")),
            "shrink_a0.2": sh_blk,
            "FCL_0.90": float(bdata["FCL_0.90"]) if _is_finite(bdata.get("FCL_0.90")) else None,
            "FCL_0.90_boot": _extract_ratio_metric(bdata.get("FCL_0.90_boot")),
            "alpha_eq_0.90": alpha_eq_val,
            "BPR_within_0.90": _extract_ratio_metric(bdata.get("BPR_within_0.90")),
            "BPR_bulk_within_0.90": _extract_ratio_metric(bdata.get("BPR_bulk_within_0.90")),
            "BPR_inter_0.90": _extract_ratio_metric(bdata.get("BPR_inter_0.90")),
            "BPR_across_0.90": _extract_ratio_metric(bdata.get("BPR_across_0.90")),
            "BPR_within_per_expert_0.90": _extract_ratio_metric(bdata.get("BPR_within_per_expert_0.90")),
            "BPR_bulk_inter_0.90": _extract_ratio_metric(bdata.get("BPR_bulk_inter_0.90")),
            "BPR_bulk_across_0.90": _extract_ratio_metric(bdata.get("BPR_bulk_across_0.90")),
            "rot_within_dnll_nats": float(np.mean(rw_vals)) if rw_vals else None,
            "bulk_native_dnll_nats": bnat_dnll,
            "bulk_within_dnll_nats": float(np.mean(bw_vals)) if bw_vals else None,
            "svd_within_dnll_nats": svd_dnll,
            "svd_over_native": (svd_dnll / nat_dnll) if (svd_dnll is not None and nat_dnll and nat_dnll > 1e-12) else None,
        }
    h1_sq = c3_parallel.get("mean_h1_norm_sq")
    h2_sq = c3_parallel.get("mean_h2_norm_sq")
    return {
        "mean_h1_norm_sq": h1_sq,
        "mean_h2_norm_sq": h2_sq,
        "h1_over_h2_norm_sq": (float(h1_sq) / float(h2_sq)) if (_is_finite(h1_sq) and _is_finite(h2_sq) and float(h2_sq) > 0.0) else None,
        "branches": branches_out,
    }


def _summarize_i3(i3_metrics: dict[str, Any]) -> dict[str, Any]:
    overall = i3_metrics.get("overall") or {}
    out: dict[str, Any] = {
        "branch": i3_metrics.get("branch"),
        "n_pairs_total": i3_metrics.get("n_pairs_total"),
        "verdict": i3_metrics.get("verdict"),
        "all_pos": {},
        "marked_only": {},
        "per_depth_all_pos": {},
    }
    for mode_key in ("all_pos", "marked_only"):
        md = overall.get(mode_key)
        if not isinstance(md, dict):
            continue
        rnc = md.get("radial_norm_coupling") or {}
        ho = md.get("hub_overlap") or {}
        out[mode_key] = {
            "n_pairs": md.get("n_pairs"),
            "S_off": md.get("S_off"),
            "dS_off": md.get("dS_off"),
            "F_own": md.get("F_own"),
            "F_cross": md.get("F_cross"),
            "F_rand": md.get("F_rand"),
            "F_ident_max_abs": md.get("F_ident_max_abs"),
            "delta_norm_rel_cross": rnc.get("delta_norm_rel_cross"),
            "delta_norm_rel_rand": rnc.get("delta_norm_rel_rand"),
            "corr_f_cross_vs_neg_delta_norm_rel": rnc.get("corr_f_cross_vs_neg_delta_norm_rel"),
            "driver_jaccard": ho.get("driver_jaccard"),
            "hub_overlap_frac_over_m": ho.get("hub_overlap_frac_over_m"),
        }
    per_depth_all = (i3_metrics.get("per_depth") or {}).get("all_pos") or {}
    for dkey, dval in per_depth_all.items():
        if isinstance(dval, dict):
            out["per_depth_all_pos"][dkey] = {
                "S_off": dval.get("S_off"),
                "dS_off": dval.get("dS_off"),
                "F_own": dval.get("F_own"),
                "F_cross": dval.get("F_cross"),
                "F_rand": dval.get("F_rand"),
            }
    return out


def _extract_band_eta(
    metrics: dict[str, Any],
    band_name: str,
    is_moe: bool,
) -> float | None:
    """Compute mean per-layer eta_nat_p90 across the layer indices in depth_bands[band_name]."""
    depth_bands = metrics.get("depth_bands") or {}
    layer_ids = depth_bands.get(band_name)
    if not isinstance(layer_ids, list) or not layer_ids:
        return None
    arms = metrics.get("arms") or {}
    nat_arm = arms.get("native_global_p0.9") or {}
    per_layer = nat_arm.get("stats_per_layer")
    if per_layer is None:
        per_layer = (nat_arm.get("stats_summary") or {}).get("per_layer")
    if not per_layer:
        return None

    vals: list[float] = []
    for raw_idx in layer_ids:
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        entry = None
        if isinstance(per_layer, list):
            if 0 <= idx < len(per_layer) and isinstance(per_layer[idx], dict):
                entry = per_layer[idx]
        elif isinstance(per_layer, dict):
            # Prefer primary masked branch key; never dilute MoE routed eta_nat with unmasked _shared zeros.
            candidates = (
                (f"L{idx}_moe", f"L{idx}_routed", f"L{idx}", str(idx), f"L{idx}_dense")
                if is_moe
                else (f"L{idx}_dense", f"L{idx}", str(idx), f"L{idx}_moe")
            )
            for ck in candidates:
                cand = per_layer.get(ck)
                if isinstance(cand, dict):
                    entry = cand
                    break
        if isinstance(entry, dict):
            eta = entry.get("eta_nat", entry.get("eta_nat_p90"))
            if _is_finite(eta):
                vals.append(float(eta))
    if not vals:
        return None
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def _arm_dnll_nats(arms: dict[str, Any], contrasts: dict[str, Any], arm_name: str) -> float | None:
    c = contrasts.get(arm_name)
    if isinstance(c, dict) and _is_finite(c.get("dnll_nats")):
        return float(c["dnll_nats"])
    a = arms.get(arm_name)
    if isinstance(a, dict):
        if _is_finite(a.get("dnll_nats_vs_base")):
            return float(a["dnll_nats_vs_base"])
        if _is_finite(a.get("dnll_nats")):
            return float(a["dnll_nats"])
    return None


def _extract_c6_metrics(metrics: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Compute C6 (H_MID_ANTI & H_RADIAL_FLIP) metrics for a single LM run."""
    arms: dict[str, Any] = metrics.get("arms") or {}
    contrasts: dict[str, Any] = metrics.get("contrasts") or {}
    is_moe = bool(meta.get("is_moe", False))

    band_within: dict[str, dict[str, Any] | None] = {}
    band_across: dict[str, dict[str, Any] | None] = {}
    band_nat_improved: dict[str, bool] = {}
    band_eff_within: dict[str, float | None] = {}

    for b in ("early", "mid", "late"):
        bw = _extract_ratio_metric(contrasts.get(f"band_{b}_BPR_within_p0.9"))
        ba = _extract_ratio_metric(contrasts.get(f"band_{b}_BPR_across_p0.9")) if is_moe else None
        band_within[b] = bw
        band_across[b] = ba

        num = bw.get("numerator_dnll_nats") if isinstance(bw, dict) else None
        den = bw.get("denominator_dnll_nats") if isinstance(bw, dict) else None
        if num is None:
            num = _arm_dnll_nats(arms, contrasts, f"band_{b}_rot_within_p0.9_s0")
        if den is None:
            den = _arm_dnll_nats(arms, contrasts, f"band_{b}_native_global_p0.9")

        # If native masking improved loss (dnll_nat <= 0) while rotation hurt loss (dnll_rot > 0),
        # basis privilege is effectively +inf (strictly superior to any finite positive-dnll band).
        nat_imp = bool(_is_finite(den) and float(den) <= 0.0 and _is_finite(num) and float(num) > 0.0)
        band_nat_improved[b] = nat_imp
        if nat_imp:
            band_eff_within[b] = float("inf")
        elif isinstance(bw, dict) and _is_finite(bw.get("point")) and (_is_finite(den) and float(den) > 0.0):
            band_eff_within[b] = float(bw["point"])
        elif isinstance(bw, dict) and _is_finite(bw.get("point")) and den is None:
            band_eff_within[b] = float(bw["point"])
        else:
            band_eff_within[b] = None

    e_eff = band_eff_within["early"]
    m_eff = band_eff_within["mid"]
    l_eff = band_eff_within["late"]
    if m_eff is not None and e_eff is not None and l_eff is not None:
        if math.isinf(m_eff):
            is_mid_strictly_lowest: bool | None = False
        else:
            is_mid_strictly_lowest = bool(m_eff < min(e_eff, l_eff))
    else:
        is_mid_strictly_lowest = None

    eta_early = _extract_band_eta(metrics, "early", is_moe=is_moe)
    eta_mid = _extract_band_eta(metrics, "mid", is_moe=is_moe)
    eta_late = _extract_band_eta(metrics, "late", is_moe=is_moe)

    bpr_early_pt = band_within["early"]["point"] if isinstance(band_within["early"], dict) else None
    bpr_mid_pt = band_within["mid"]["point"] if isinstance(band_within["mid"], dict) else None
    bpr_late_pt = band_within["late"]["point"] if isinstance(band_within["late"], dict) else None

    geom_sparsity_mid = (ETA_GAUSS_P90 / eta_mid) if (_is_finite(eta_mid) and float(eta_mid) > 0.0) else None
    fpr_mid = (
        float(bpr_mid_pt) / geom_sparsity_mid
        if (_is_finite(bpr_mid_pt) and not band_nat_improved["mid"] and _is_finite(geom_sparsity_mid) and geom_sparsity_mid > 0.0)
        else None
    )

    dnll_nat = _arm_dnll_nats(arms, contrasts, "native_global_p0.9")
    dnll_iso = _arm_dnll_nats(arms, contrasts, "isotropic_shrink_matched_p0.9")
    dnll_rand_em = _arm_dnll_nats(arms, contrasts, "rand_energy_matched_p0.9")
    dnll_svd = _arm_dnll_nats(arms, contrasts, "svd_within_p0.9")

    iso_vs_native = (
        float(dnll_iso) / float(dnll_nat)
        if (_is_finite(dnll_iso) and _is_finite(dnll_nat) and float(dnll_nat) > 1e-12)
        else None
    )
    rand_em_vs_native = (
        float(dnll_rand_em) / float(dnll_nat)
        if (_is_finite(dnll_rand_em) and _is_finite(dnll_nat) and float(dnll_nat) > 1e-12)
        else None
    )
    svd_ratio_blk = _extract_ratio_metric(contrasts.get("svd_within_vs_native_p0.9"))
    if isinstance(svd_ratio_blk, dict) and _is_finite(svd_ratio_blk.get("point")):
        svd_vs_native: float | None = float(svd_ratio_blk["point"])
    elif _is_finite(dnll_svd) and _is_finite(dnll_nat) and float(dnll_nat) > 1e-12:
        svd_vs_native = float(dnll_svd) / float(dnll_nat)
    else:
        svd_vs_native = None

    return {
        "band_early_BPR_within": float(bpr_early_pt) if _is_finite(bpr_early_pt) else None,
        "band_mid_BPR_within": float(bpr_mid_pt) if _is_finite(bpr_mid_pt) else None,
        "band_late_BPR_within": float(bpr_late_pt) if _is_finite(bpr_late_pt) else None,
        "band_early_BPR_across": (
            float(band_across["early"]["point"])
            if isinstance(band_across["early"], dict) and _is_finite(band_across["early"].get("point"))
            else None
        ),
        "band_mid_BPR_across": (
            float(band_across["mid"]["point"])
            if isinstance(band_across["mid"], dict) and _is_finite(band_across["mid"].get("point"))
            else None
        ),
        "band_late_BPR_across": (
            float(band_across["late"]["point"])
            if isinstance(band_across["late"], dict) and _is_finite(band_across["late"].get("point"))
            else None
        ),
        "band_early_nat_improved": band_nat_improved["early"],
        "band_mid_nat_improved": band_nat_improved["mid"],
        "band_late_nat_improved": band_nat_improved["late"],
        "is_mid_strictly_lowest": is_mid_strictly_lowest,
        "eta_early_p90": eta_early,
        "eta_mid_p90": eta_mid,
        "eta_late_p90": eta_late,
        "eta_gauss_p90": ETA_GAUSS_P90,
        "geom_sparsity_mid": geom_sparsity_mid,
        "FPR_mid": fpr_mid,
        "dnll_native_p0.9": dnll_nat,
        "dnll_iso_shrink_p0.9": dnll_iso,
        "dnll_rand_em_p0.9": dnll_rand_em,
        "dnll_svd_within_p0.9": dnll_svd,
        "iso_vs_native_p0.9": iso_vs_native,
        "rand_em_vs_native_p0.9": rand_em_vs_native,
        "svd_vs_native_p0.9": svd_vs_native,
    }


def evaluate_c6_summary(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize C6 (H_MID_ANTI & H_RADIAL_FLIP) across discovery models (and per-model table)."""
    per_model: dict[str, dict[str, Any]] = {}

    def _summarize_cohort(cohort_items: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        # H_MID_ANTI
        depth_eval = [
            (m, meta, c6)
            for m, meta, c6 in cohort_items
            if c6.get("is_mid_strictly_lowest") is not None
        ]
        n_mid_lowest = sum(1 for _, _, c6 in depth_eval if c6["is_mid_strictly_lowest"] is True)
        fpr_eval = [(m, meta, c6) for m, meta, c6 in cohort_items if _is_finite(c6.get("FPR_mid"))]
        n_fpr_lt_05 = sum(1 for _, _, c6 in fpr_eval if float(c6["FPR_mid"]) < 0.50)
        both_eval = [
            (m, meta, c6)
            for m, meta, c6 in cohort_items
            if c6.get("is_mid_strictly_lowest") is not None and _is_finite(c6.get("FPR_mid"))
        ]
        n_both = sum(
            1
            for _, _, c6 in both_eval
            if c6["is_mid_strictly_lowest"] is True and float(c6["FPR_mid"]) < 0.50
        )

        deep_moe_bpr_mid: dict[str, float] = {}
        for m, meta, c6 in cohort_items:
            if m in DEEP_MOE_MODELS and _is_finite(c6.get("band_mid_BPR_within")) and not c6.get("band_mid_nat_improved"):
                deep_moe_bpr_mid[m] = float(c6["band_mid_BPR_within"])
        deep_moe_all_le_125 = (
            all(v <= 1.25 for v in deep_moe_bpr_mid.values()) if deep_moe_bpr_mid else None
        )

        if len(both_eval) >= 6:
            if n_both >= 6 and (deep_moe_all_le_125 is not False):
                h_mid_verdict = "SUPPORTED"
            elif len(both_eval) >= 8:
                h_mid_verdict = "REFUTED"
            else:
                h_mid_verdict = "INCOMPLETE"
        else:
            h_mid_verdict = "INCOMPLETE"

        # H_RADIAL_FLIP
        narrow_dense_iso: dict[str, float] = {}
        narrow_dense_svd: dict[str, float] = {}
        wide_dense_iso: dict[str, float] = {}
        wide_dense_svd: dict[str, float] = {}
        moe_iso: dict[str, float] = {}
        moe_svd: dict[str, float] = {}

        for m, meta, c6 in cohort_items:
            is_moe = bool(meta.get("is_moe", False))
            d_tot = meta.get("d_tot")
            is_narrow_dense = (not is_moe) and _is_finite(d_tot) and float(d_tot) <= NARROW_DENSE_MAX_DTOT
            iso_r = c6.get("iso_vs_native_p0.9")
            svd_r = c6.get("svd_vs_native_p0.9")
            if is_moe:
                if _is_finite(iso_r):
                    moe_iso[m] = float(iso_r)
                if _is_finite(svd_r):
                    moe_svd[m] = float(svd_r)
            elif is_narrow_dense:
                if _is_finite(iso_r):
                    narrow_dense_iso[m] = float(iso_r)
                if _is_finite(svd_r):
                    narrow_dense_svd[m] = float(svd_r)
            else:
                if _is_finite(iso_r):
                    wide_dense_iso[m] = float(iso_r)
                if _is_finite(svd_r):
                    wide_dense_svd[m] = float(svd_r)

        nd_iso_lt_075 = sum(1 for v in narrow_dense_iso.values() if v < 0.75)
        nd_all_iso_lt_075 = (
            all(v < 0.75 for v in narrow_dense_iso.values()) if narrow_dense_iso else None
        )
        nd_svd_max = max(narrow_dense_svd.values()) if narrow_dense_svd else None
        nd_all_svd_lt_110 = (
            all(v < 1.10 for v in narrow_dense_svd.values()) if narrow_dense_svd else None
        )
        moe_svd_min = min(moe_svd.values()) if moe_svd else None
        moe_all_svd_gt_150 = all(v > 1.50 for v in moe_svd.values()) if moe_svd else None
        svd_sep_gap = (
            float(moe_svd_min - nd_svd_max)
            if (moe_svd_min is not None and nd_svd_max is not None)
            else None
        )

        if narrow_dense_iso and narrow_dense_svd and moe_svd:
            radial_ok = bool(nd_all_iso_lt_075 and nd_all_svd_lt_110 and moe_all_svd_gt_150)
            if len(narrow_dense_iso) >= 2 and len(moe_svd) >= 2:
                h_rad_verdict = "SUPPORTED" if radial_ok else "REFUTED"
            else:
                h_rad_verdict = "INCOMPLETE"
        else:
            h_rad_verdict = "INCOMPLETE"

        return {
            "n_models": len(cohort_items),
            "H_MID_ANTI": {
                "n_depth_evaluated": len(depth_eval),
                "n_mid_lowest": n_mid_lowest,
                "n_fpr_evaluated": len(fpr_eval),
                "n_fpr_mid_lt_0_5": n_fpr_lt_05,
                "n_both_evaluated": len(both_eval),
                "n_both_mid_lowest_and_fpr_lt_0_5": n_both,
                "deep_moe_bpr_mid": deep_moe_bpr_mid,
                "deep_moe_all_le_1_25": deep_moe_all_le_125,
                "verdict": h_mid_verdict,
            },
            "H_RADIAL_FLIP": {
                "narrow_dense_iso_vs_native": narrow_dense_iso,
                "narrow_dense_n_iso_lt_0_75": nd_iso_lt_075,
                "narrow_dense_n_iso_evaluated": len(narrow_dense_iso),
                "narrow_dense_all_iso_lt_0_75": nd_all_iso_lt_075,
                "wide_dense_iso_vs_native": wide_dense_iso,
                "moe_iso_vs_native": moe_iso,
                "narrow_dense_svd_vs_native": narrow_dense_svd,
                "narrow_dense_svd_max": nd_svd_max,
                "narrow_dense_all_svd_lt_1_10": nd_all_svd_lt_110,
                "wide_dense_svd_vs_native": wide_dense_svd,
                "moe_svd_vs_native": moe_svd,
                "moe_svd_min": moe_svd_min,
                "moe_all_svd_gt_1_50": moe_all_svd_gt_150,
                "svd_separation_gap": svd_sep_gap,
                "verdict": h_rad_verdict,
            },
        }

    discovery_pass: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    discovery_all: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    sealed_all: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for mname, rec in models.items():
        lm = rec.get("lm")
        if not isinstance(lm, dict) or not isinstance(lm.get("c6"), dict):
            continue
        meta = rec["meta"]
        c6 = lm["c6"]
        is_moe = bool(meta.get("is_moe", False))
        d_tot = meta.get("d_tot")
        is_narrow_dense = (not is_moe) and _is_finite(d_tot) and float(d_tot) <= NARROW_DENSE_MAX_DTOT
        is_sealed = is_sealed_model_name(mname) or bool(meta.get("is_sealed", False))
        is_base = bool(meta.get("is_base", False))
        is_synth = bool(meta.get("is_synthetic", False))

        lm_ok = bool(rec.get("lm_verdict_pass", False))
        per_model[mname] = {
            "short": meta["short"],
            "verdict_pass": bool(rec.get("verdict_pass", False)),
            "lm_verdict_pass": lm_ok,
            "benign_bf16_moe_ident_only": bool(rec.get("benign_bf16_moe_ident_only", False)),
            "is_moe": is_moe,
            "is_narrow_dense": is_narrow_dense,
            "is_deep_moe": mname in DEEP_MOE_MODELS,
            "is_sealed": is_sealed,
            "is_base": is_base,
            **c6,
        }
        if is_synth or is_base:
            continue
        if is_sealed:
            if lm_ok:
                sealed_all.append((mname, meta, c6))
        else:
            discovery_all.append((mname, meta, c6))
            if lm_ok:
                discovery_pass.append((mname, meta, c6))

    primary = _summarize_cohort(discovery_pass)
    out: dict[str, Any] = {
        "eta_gauss_p90": ETA_GAUSS_P90,
        "per_model": per_model,
        "discovery_pass_only": primary,
        "H_MID_ANTI": primary["H_MID_ANTI"],
        "H_RADIAL_FLIP": primary["H_RADIAL_FLIP"],
    }
    if len(discovery_all) > len(discovery_pass):
        out["discovery_including_void_diagnostic"] = _summarize_cohort(discovery_all)
    if sealed_all:
        out["sealed_pass_only"] = _summarize_cohort(sealed_all)
    return out


def consolidate_models(runs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Merge LM/C3, I2, and I3 runs by model name with strict overall verdict and per-instrument verdicts."""
    models: dict[str, dict[str, Any]] = {}

    for run in runs:
        mname = run["model"]
        metrics = run["metrics"]
        meta = resolve_model_meta(mname, metrics)

        rec = models.setdefault(
            mname,
            {
                "model": mname,
                "meta": meta,
                "runs": [],
                "verdict": "PASS",
                "verdict_pass": True,
                "overall_verdict": "PASS",
                "overall_verdict_pass": True,
                "lm_verdict_pass": None,
                "c3_verdict_pass": None,
                "i2_verdict_pass": None,
                "i3_verdict_pass": None,
                "benign_bf16_moe_ident_only": False,
                "lm_diagnostic_usable": None,
                "passed_gates": [],
                "failed_gates": [],
                "manifest_sha256": None,
                "split": None,
                "wave": None,
                "lm": None,
                "c3": None,
                "i2": None,
                "i3": None,
                "i3_branches": {},
            },
        )

        vobj = run.get("verdict_obj") or {}
        g_ident_obs = ((vobj.get("gates") or {}).get("G_IDENT") or {}).get("observed") or {}
        g_ident_diff = g_ident_obs.get("abs_diff")
        rdir_str = str(run["dir"]).replace("\\", "/")
        is_w1 = (run.get("wave") == "w1") or ("/w1/" in rdir_str)
        run_benign_w1_ident = bool(
            run["kind"] == "lm"
            and is_w1
            and meta.get("is_moe")
            and not run["verdict_pass"]
            and run["failed_gates"] == ["G_IDENT"]
            and not run["missing_gates"]
            and _is_finite(g_ident_diff)
            and float(g_ident_diff) <= 2e-3
        )

        rec["runs"].append(
            {
                "dir": str(run["dir"]),
                "kind": run["kind"],
                "mode": run["mode"],
                "wave": run["wave"],
                "split": run["split"],
                "verdict": run["verdict"],
                "verdict_pass": bool(run["verdict_pass"]),
                "benign_bf16_moe_ident_only": run_benign_w1_ident,
                "failed_gates": list(run["failed_gates"]),
                "manifest_sha256": run["manifest_sha256"],
            }
        )
        # Keep overall_verdict strict and honest: any failed run marks overall_verdict VOID.
        if not run["verdict_pass"]:
            rec["verdict"] = "VOID"
            rec["verdict_pass"] = False
            rec["overall_verdict"] = "VOID"
            rec["overall_verdict_pass"] = False
        for g in run["passed_gates"]:
            if g not in rec["passed_gates"]:
                rec["passed_gates"].append(g)
        for g in run["failed_gates"]:
            if g not in rec["failed_gates"]:
                rec["failed_gates"].append(g)

        if run["kind"] == "i3":
            i3_sum = _summarize_i3(metrics)
            g_match_obs = ((vobj.get("gates") or {}).get("G_MATCH_I3") or {}).get("observed") or {}
            i3_sum["verdict_pass"] = bool(run["verdict_pass"])
            i3_sum["failed_gates"] = list(run["failed_gates"])
            i3_sum["dir"] = str(run["dir"])
            i3_sum["is_pre"] = "/w2_pre/" in rdir_str
            i3_sum["match_frac"] = g_match_obs.get("match_frac")

            br_key = str(i3_sum.get("branch") or ("moe" if meta.get("is_moe") else "dense"))
            existing_br = rec["i3_branches"].get(br_key)

            def _i3_priority(entry: dict[str, Any]) -> tuple[int, int, float]:
                return (
                    1 if entry.get("verdict_pass") else 0,
                    0 if entry.get("is_pre") else 1,
                    float(entry.get("match_frac") or 0.0),
                )

            if existing_br is None or _i3_priority(i3_sum) > _i3_priority(existing_br):
                rec["i3_branches"][br_key] = i3_sum

            # Choose primary rec["i3"]: for MoE prefer moe branch if present, else best available.
            if meta.get("is_moe") and "moe" in rec["i3_branches"]:
                rec["i3"] = rec["i3_branches"]["moe"]
            elif rec["i3_branches"]:
                best_k = max(rec["i3_branches"], key=lambda k: _i3_priority(rec["i3_branches"][k]))
                rec["i3"] = rec["i3_branches"][best_k]
            rec["i3_verdict_pass"] = all(bool(b.get("verdict_pass")) for b in rec["i3_branches"].values())
            continue

        # Standard LM or C3 run
        if run["mode"] == "c3":
            rec["c3_verdict_pass"] = (
                bool(run["verdict_pass"])
                if rec["c3_verdict_pass"] is None
                else (bool(rec["c3_verdict_pass"]) and bool(run["verdict_pass"]))
            )
            if rec["lm_verdict_pass"] is None:
                rec["lm_verdict_pass"] = bool(run["verdict_pass"])
        else:
            rec["lm_verdict_pass"] = (
                bool(run["verdict_pass"])
                if rec["lm_verdict_pass"] is None
                else (bool(rec["lm_verdict_pass"]) and bool(run["verdict_pass"]))
            )
        if run_benign_w1_ident:
            rec["benign_bf16_moe_ident_only"] = True
        elif rec["lm_verdict_pass"] is True:
            rec["benign_bf16_moe_ident_only"] = False
        rec["lm_diagnostic_usable"] = bool(rec["lm_verdict_pass"] or rec["benign_bf16_moe_ident_only"])

        if run["manifest_sha256"]:
            rec["manifest_sha256"] = run["manifest_sha256"]
        if run["split"]:
            rec["split"] = run["split"]
        if run["wave"]:
            rec["wave"] = run["wave"]

        arms: dict[str, Any] = metrics.get("arms") or {}
        contrasts: dict[str, Any] = metrics.get("contrasts") or {}
        ident_arm = arms.get("identity") or arms.get("unwrapped_base") or {}
        stats_ident = ident_arm.get("stats_summary") or {}
        nat90_arm = arms.get("native_global_p0.9") or {}
        stats_nat90 = nat90_arm.get("stats_summary") or {}

        nll0_nats = float(ident_arm["nll_nats"]) if _is_finite(ident_arm.get("nll_nats")) else None
        nll0_bpb = float(ident_arm["bpb"]) if _is_finite(ident_arm.get("bpb")) else None

        rel_p90 = _extract_delta_metric(contrasts.get("native_global_p0.9"))
        rel_p9219 = _extract_delta_metric(contrasts.get("native_global_p0.921875"))
        rel_rs_p90 = _extract_delta_metric(contrasts.get("native_global_rs_p0.9"))
        rel_rs_p9219 = _extract_delta_metric(contrasts.get("native_global_rs_p0.921875"))
        svd_p90 = _extract_delta_metric(contrasts.get("svd_within_p0.9"))
        rand_em_p90 = _extract_delta_metric(contrasts.get("rand_energy_matched_p0.9"))
        iso_shrink_p90 = _extract_delta_metric(contrasts.get("isotropic_shrink_matched_p0.9"))

        # Verify bpb relative delta explicitly (identically equals RelΔNLL when total UTF-8 bytes match)
        rel_bpb_p90 = None
        if nll0_bpb and nll0_bpb > 0 and _is_finite(nat90_arm.get("bpb")):
            rel_bpb_p90 = (float(nat90_arm["bpb"]) - nll0_bpb) / nll0_bpb
        nat9219_arm = arms.get("native_global_p0.921875") or {}
        rel_bpb_p9219 = None
        if nll0_bpb and nll0_bpb > 0 and _is_finite(nat9219_arm.get("bpb")):
            rel_bpb_p9219 = (float(nat9219_arm["bpb"]) - nll0_bpb) / nll0_bpb

        rel_dnll_p90_val = rel_p90.get("rel_dnll") if isinstance(rel_p90, dict) else None
        rel_bpb_diff = (
            abs(float(rel_bpb_p90) - float(rel_dnll_p90_val))
            if (_is_finite(rel_bpb_p90) and _is_finite(rel_dnll_p90_val))
            else None
        )
        rel_bpb_eq = (rel_bpb_diff < 1e-10) if rel_bpb_diff is not None else None
        if isinstance(rel_p90, dict) and rel_bpb_p90 is not None:
            rel_p90["rel_dbpb"] = float(rel_bpb_p90)
        if isinstance(rel_p9219, dict) and rel_bpb_p9219 is not None:
            rel_p9219["rel_dbpb"] = float(rel_bpb_p9219)

        c6_entry = _extract_c6_metrics(metrics, meta)

        lm_entry = {
            "mode": run["mode"],
            "split": run["split"],
            "n_windows": metrics.get("n_windows"),
            "seq_len": metrics.get("seq_len"),
            "nll0_nats": nll0_nats,
            "nll0_bpb": nll0_bpb,
            "bpb_0": nll0_bpb,
            "rel_dnll_p90": rel_p90,
            "rel_dbpb_p90": rel_bpb_p90,
            "rel_dbpb_p9219": rel_bpb_p9219,
            "rel_dbpb_vs_rel_dnll_abs_diff": rel_bpb_diff,
            "rel_dbpb_equals_rel_dnll": rel_bpb_eq,
            "rel_dnll_p9219": rel_p9219,
            "rel_dnll_rs_p90": rel_rs_p90,
            "rel_dnll_rs_p9219": rel_rs_p9219,
            "BPR_within_p90": _extract_ratio_metric(contrasts.get("BPR_within_p0.9")),
            "BPR_inter_p90": _extract_ratio_metric(contrasts.get("BPR_inter_p0.9")),
            "BPR_across_p90": _extract_ratio_metric(contrasts.get("BPR_across_p0.9")),
            "BPR_within_p9219": _extract_ratio_metric(contrasts.get("BPR_within_p0.921875")),
            "BPR_inter_p9219": _extract_ratio_metric(contrasts.get("BPR_inter_p0.921875")),
            "BPR_across_p9219": _extract_ratio_metric(contrasts.get("BPR_across_p0.921875")),
            "BPR_within_per_expert_p90": _extract_ratio_metric(contrasts.get("BPR_within_per_expert_p0.9")),
            "BPR_within_rs_p90": _extract_ratio_metric(contrasts.get("BPR_within_rs_p0.9")),
            "BPR_within_rs_p9219": _extract_ratio_metric(contrasts.get("BPR_within_rs_p0.921875")),
            "BPR_bulk_p90": _extract_ratio_metric(contrasts.get("BPR_bulk_p0.9")),
            "BPR_bulk_inter_p90": _extract_ratio_metric(contrasts.get("BPR_bulk_inter_p0.9")),
            "BPR_bulk_across_p90": _extract_ratio_metric(contrasts.get("BPR_bulk_across_p0.9")),
            "post_se_BPR_within_p90": _extract_ratio_metric(contrasts.get("post_se_BPR_within_p0.9")),
            "post_se_BPR_inter_p90": _extract_ratio_metric(contrasts.get("post_se_BPR_inter_p0.9")),
            "post_se_BPR_across_p90": _extract_ratio_metric(contrasts.get("post_se_BPR_across_p0.9")),
            "svd_within_p90": svd_p90,
            "svd_within_vs_native_p90": _extract_ratio_metric(contrasts.get("svd_within_vs_native_p0.9")),
            "rand_energy_matched_p90": rand_em_p90,
            "isotropic_shrink_matched_p90": iso_shrink_p90,
            "haar_equiv_p90": contrasts.get("haar_equiv_p0.90"),
            "depth_bands_BPR_within_p90": {
                b: _extract_ratio_metric(contrasts.get(f"band_{b}_BPR_within_p0.9"))
                for b in ("early", "mid", "late")
                if f"band_{b}_BPR_within_p0.9" in contrasts
            },
            "depth_bands_BPR_across_p90": {
                b: _extract_ratio_metric(contrasts.get(f"band_{b}_BPR_across_p0.9"))
                for b in ("early", "mid", "late")
                if f"band_{b}_BPR_across_p0.9" in contrasts
            },
            "c6": c6_entry,
            "routing_entropy_coupling": metrics.get("routing_entropy_coupling"),
            "r_eff_over_d_model": stats_ident.get("mean_r_eff_over_d_model"),
            "r_eff": stats_ident.get("mean_r_eff"),
            "N_eff": stats_ident.get("mean_n_eff"),
            "mean_eta_nat_p90": stats_nat90.get("mean_eta_nat"),
            "mean_excess_kurtosis": stats_ident.get("mean_excess_kurtosis"),
            "mean_gini_write_norm": stats_ident.get("mean_gini_write_norm"),
            "mean_static_top16_energy_share": stats_ident.get("mean_static_top16_energy_share"),
            "mean_dyn_top16_energy_share": stats_ident.get("mean_dyn_top16_energy_share"),
            "mean_h_route": stats_ident.get("mean_h_route"),
        }

        # Preserve full LM sweep if we already have one and a separate C3 or supplemental run comes in.
        # Prefer confirm over calib; for same-split supplemental runs (e.g., w0 v1 + v2), fill None fields.
        if rec["lm"] is None or (rec["lm"]["mode"] == "c3" and run["mode"] != "c3"):
            rec["lm"] = lm_entry
        elif rec["lm"].get("split") != "confirm" and run["split"] == "confirm" and run["mode"] != "c3":
            rec["lm"] = lm_entry
        elif run["mode"] == "c3":
            if rec["lm"]["routing_entropy_coupling"] is None:
                rec["lm"]["routing_entropy_coupling"] = lm_entry["routing_entropy_coupling"]
        elif rec["lm"].get("split") == run["split"]:
            for k, v in lm_entry.items():
                if k == "c6" and isinstance(v, dict) and isinstance(rec["lm"].get("c6"), dict):
                    for ck, cv in v.items():
                        if rec["lm"]["c6"].get(ck) is None and cv is not None:
                            rec["lm"]["c6"][ck] = cv
                elif rec["lm"].get(k) is None and v is not None:
                    rec["lm"][k] = v
                elif isinstance(rec["lm"].get(k), dict) and not rec["lm"][k] and isinstance(v, dict) and v:
                    rec["lm"][k] = v

        c3_sum = _summarize_c3(metrics.get("c3_parallel"), arms)
        if c3_sum is not None:
            rec["c3"] = c3_sum

        i2_sum = _summarize_i2(metrics.get("i2_probes"))
        if i2_sum is not None:
            rec["i2"] = i2_sum
            g_i2_pass = ("G_POS_I2" in run["passed_gates"]) and ("G_POS_I2" not in run["failed_gates"])
            g_samp_ok = "G_SAMPLES" not in run["failed_gates"]
            if "G_POS_I2" in (vobj.get("gates") or {}) or "G_POS_I2" in run["passed_gates"] or "G_POS_I2" in run["failed_gates"]:
                rec["i2_verdict_pass"] = bool(g_i2_pass and g_samp_ok and (run["verdict_pass"] or run_benign_w1_ident))
            else:
                rec["i2_verdict_pass"] = bool(run["verdict_pass"] or run_benign_w1_ident)

    # Return ordered dict by roster order then name
    ordered_keys = sorted(models.keys(), key=lambda k: (models[k]["meta"].get("order", 999), k))
    return {k: models[k] for k in ordered_keys}


# ---------------------------------------------------------------------------
# 3. Sample Audit Helper (`--audit-samples`, CLAUDE.md Instruments #6)
# ---------------------------------------------------------------------------


def _truncate(text: str, max_len: int = 84) -> str:
    clean = text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def _classify_sample(rec: dict[str, Any]) -> tuple[bool, bool]:
    """Return (is_low_correct, is_high_wrong) for a single JSONL sample record."""
    is_corr = rec.get("is_correct")
    bucket = rec.get("bucket")
    stype = rec.get("sample_type")
    low_ok = (is_corr is True) and (bucket == "low_loss" or stype == "low_loss_correct" or bucket is None)
    high_bad = (is_corr is False) and (bucket == "high_loss" or stype == "high_loss_wrong" or bucket is None)
    return low_ok, high_bad


def audit_samples(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Strictly verify all samples/*.jsonl with '\\n' split and format compact audit lines."""
    audit_report: dict[str, Any] = {
        "all_passed": True,
        "runs": {},
        "printable_lines": [],
    }

    for run in runs:
        rkey = f"{run['model']} ({run['dir'].name})"
        sdir: Path | None = run["samples_dir"]
        if sdir is None or not sdir.is_dir():
            audit_report["all_passed"] = False
            audit_report["runs"][rkey] = {
                "passed": False,
                "error": "Missing samples/ directory",
                "n_files": 0,
                "n_arms": 0,
            }
            continue

        jsonl_files = sorted(sdir.glob("*.jsonl"))
        if not jsonl_files:
            audit_report["all_passed"] = False
            audit_report["runs"][rkey] = {
                "passed": False,
                "error": "No .jsonl files in samples/",
                "n_files": 0,
                "n_arms": 0,
            }
            continue

        by_arm: dict[str, list[dict[str, Any]]] = {}
        parse_errors: list[str] = []
        schema_errors: list[str] = []

        for jf in jsonl_files:
            try:
                recs = read_jsonl_strict(jf)
            except Exception as exc:
                parse_errors.append(f"{jf.name}: {exc}")
                continue
            for idx, r in enumerate(recs):
                arm = str(r.get("arm", jf.stem))
                by_arm.setdefault(arm, []).append(r)
                prompt = r.get("prompt", r.get("prompt_text", ""))
                nll = r.get("nll", r.get("nll_nats"))
                gold = r.get("gold_token", r.get("gold_token_str"))
                top = r.get("top_token", r.get("top_token_str"))
                gprob = r.get("gold_prob")
                tprob = r.get("top_prob")
                if not isinstance(prompt, str) or len(prompt) == 0:
                    schema_errors.append(f"{jf.name}[{idx}] ({arm}): empty prompt")
                if not _is_finite(nll):
                    schema_errors.append(f"{jf.name}[{idx}] ({arm}): non-finite nll={nll}")
                if gold is None or top is None:
                    schema_errors.append(f"{jf.name}[{idx}] ({arm}): missing gold_token/top_token")
                if not (_is_finite(gprob) and _is_finite(tprob)):
                    schema_errors.append(f"{jf.name}[{idx}] ({arm}): missing/non-finite probabilities")

        arm_failures: list[str] = []
        for arm, recs in sorted(by_arm.items()):
            has_low_ok = any(_classify_sample(r)[0] for r in recs)
            has_high_bad = any(_classify_sample(r)[1] for r in recs)
            if not (has_low_ok and has_high_bad):
                arm_failures.append(f"{arm}: low_correct={has_low_ok}, high_wrong={has_high_bad}")

        run_passed = (not parse_errors) and (not schema_errors) and (not arm_failures) and (len(by_arm) > 0)
        if not run_passed:
            audit_report["all_passed"] = False

        audit_report["runs"][rkey] = {
            "passed": run_passed,
            "n_files": len(jsonl_files),
            "n_arms": len(by_arm),
            "parse_errors": parse_errors,
            "schema_errors": schema_errors,
            "arm_failures": arm_failures,
        }

        # Select spotlight arms to print 2 compact readable sample lines per arm
        if run["kind"] == "i3":
            spotlight = [a for a in ("identity", "own", "cross", "rand_matched") if a in by_arm]
        else:
            candidates = (
                "identity",
                "native_global_p0.9",
                "rot_within_p0.9_s0",
                "c3_dense_native_p0.9",
                "c3_dense_rot_within_p0.90_s0",
                "c3_moe_native_p0.9",
                "c3_moe_rot_within_p0.90_s0",
            )
            spotlight = [a for a in candidates if a in by_arm]
            if not spotlight:
                spotlight = sorted(by_arm.keys())[:3]

        audit_report["printable_lines"].append(
            f"=== SAMPLE AUDIT: {rkey} | files={len(jsonl_files)} arms={len(by_arm)} status={'PASS' if run_passed else 'FAIL'} ==="
        )
        for arm in spotlight:
            recs = by_arm[arm]
            low_rec = next((r for r in recs if _classify_sample(r)[0]), recs[0])
            high_rec = next((r for r in recs if _classify_sample(r)[1]), recs[-1])
            chosen = [low_rec] if low_rec is high_rec else [low_rec, high_rec]
            for r in chosen:
                tag = "LOW-OK" if r.get("is_correct") else "HIGH-ERR"
                nll = r.get("nll", r.get("nll_nats"))
                gold = str(r.get("gold_token", r.get("gold_token_str", "")))
                top = str(r.get("top_token", r.get("top_token_str", "")))
                gp = r.get("gold_prob")
                tp = r.get("top_prob")
                pr = _truncate(str(r.get("prompt", r.get("prompt_text", ""))), max_len=78)
                audit_report["printable_lines"].append(
                    f"  [{arm:<28} | {tag:<8}] nll={_fmt(nll, 3)} "
                    f"gold={gold!r}(p={_fmt(gp, 3)}) top={top!r}(p={_fmt(tp, 3)}) | prompt=\"{pr}\""
                )

    return audit_report


# ---------------------------------------------------------------------------
# 4. C4 Blind Scaling-Law Fitter (`--fit-c4`) & Sealed Evaluator (`--eval-sealed`)
# ---------------------------------------------------------------------------


def _ols_fit_and_stats(X: np.ndarray, y: np.ndarray, param_names: Sequence[str]) -> dict[str, Any]:
    """Fit OLS y = X @ beta and return coefficients, R^2, RMSE, LOO-CV R^2, and PI covariance."""
    n, p = X.shape
    rank = int(np.linalg.matrix_rank(X))
    if n < p:
        raise ValueError(f"Insufficient training rows ({n}) for {p} parameters ({list(param_names)})")
    if rank < p:
        raise ValueError(
            f"Design matrix is rank-deficient (rank={rank} < {p}) for {list(param_names)}; "
            "need both Dense and MoE discovery models with variation in d_tot and d_tot/d_act."
        )
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    resid = y - yhat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else float("nan")
    rmse = float(math.sqrt(ss_res / n))

    df_resid = int(n - p)
    xtx_inv = np.linalg.inv(X.T @ X)
    s2_resid = (ss_res / float(df_resid)) if df_resid >= 1 else None
    t_crit_95 = float(student_t.ppf(0.975, df=df_resid)) if df_resid >= 1 else None

    # Exact closed-form LOO-CV via hat matrix H = X (X^T X)^-1 X^T
    loo_r2 = None
    if df_resid >= 1:
        h_diag = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
        if np.all(h_diag < 1.0 - 1e-9):
            loo_resid = resid / (1.0 - h_diag)
            loo_ss = float(np.sum(loo_resid**2))
            loo_r2 = 1.0 - loo_ss / ss_tot if ss_tot > 1e-15 else None

    return {
        "params": {name: float(val) for name, val in zip(param_names, beta)},
        "beta": [float(val) for val in beta],
        "n_train": int(n),
        "n_params": int(p),
        "df_resid": df_resid,
        "s2_resid_log": float(s2_resid) if s2_resid is not None else None,
        "t_crit_95": t_crit_95,
        "xtx_inv": [[float(v) for v in row] for row in xtx_inv],
        "rank": rank,
        "in_sample_r2_log": float(r2) if math.isfinite(r2) else None,
        "in_sample_rmse_log": rmse,
        "loo_cv_r2_log": float(loo_r2) if (loo_r2 is not None and math.isfinite(loo_r2)) else None,
        "y_pred_log": [float(v) for v in yhat],
        "residuals_log": [float(v) for v in resid],
    }


def _ols_predict_with_pi95(fit: dict[str, Any], x_star: Sequence[float]) -> dict[str, float | None]:
    """Compute log- and linear-space point prediction and exact 95% OLS prediction interval."""
    x = np.asarray(x_star, dtype=np.float64)
    beta = np.asarray(fit["beta"], dtype=np.float64)
    y_log = float(np.dot(x, beta))
    y_lin = float(math.exp(y_log))
    s2 = fit.get("s2_resid_log")
    t_crit = fit.get("t_crit_95")
    xtx_inv_raw = fit.get("xtx_inv")
    if s2 is None or t_crit is None or xtx_inv_raw is None:
        return {
            "log_point": y_log,
            "log_pi95_low": None,
            "log_pi95_high": None,
            "point": y_lin,
            "pi95_low": None,
            "pi95_high": None,
            "se_pred_log": None,
        }
    xtx_inv = np.asarray(xtx_inv_raw, dtype=np.float64)
    lev = float(x @ xtx_inv @ x)
    se_pred = float(math.sqrt(max(float(s2) * (1.0 + lev), 0.0)))
    half = float(t_crit) * se_pred
    lo_log = y_log - half
    hi_log = y_log + half
    return {
        "log_point": y_log,
        "log_pi95_low": lo_log,
        "log_pi95_high": hi_log,
        "point": y_lin,
        "pi95_low": float(math.exp(lo_log)),
        "pi95_high": float(math.exp(hi_log)),
        "se_pred_log": se_pred,
    }


def fit_c4_scaling_laws(
    models: dict[str, dict[str, Any]],
    include_base: bool = False,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Fit C4 models strictly on discovery models (hard-refusing any gemma-4 / sealed model)."""
    rows_rel: list[dict[str, Any]] = []
    rows_bpr: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    refused_sealed: list[str] = []

    for mname, rec in models.items():
        meta = rec["meta"]
        # HARD BLINDING GUARD: refuse ANY Gemma 4 or sealed model from entering the fit!
        if (
            is_sealed_model_name(mname)
            or is_sealed_model_name(str(meta.get("short", "")))
            or meta.get("is_sealed", False)
            or meta.get("family") == "gemma4"
        ):
            excluded.append({"model": mname, "reason": "SEALED_GEMMA4_REFUSED"})
            refused_sealed.append(mname)
            continue
        if not rec.get("lm_verdict_pass", False):
            excluded.append({"model": mname, "reason": "VERDICT_VOID"})
            continue
        if meta.get("is_synthetic", False) and not allow_synthetic:
            excluded.append({"model": mname, "reason": "SYNTHETIC_EXCLUDED"})
            continue
        if meta.get("is_base", False) and not include_base:
            excluded.append({"model": mname, "reason": "BASE_CONTROL_EXCLUDED"})
            continue
        lm = rec.get("lm")
        if not isinstance(lm, dict):
            excluded.append({"model": mname, "reason": "NO_LM_METRICS"})
            continue

        d_tot = meta.get("d_tot")
        d_act = meta.get("d_act")
        d_mod = meta.get("d")
        n_layers = meta.get("L")
        if not (_is_finite(d_tot) and _is_finite(d_act) and _is_finite(d_mod) and _is_finite(n_layers)):
            excluded.append({"model": mname, "reason": "MISSING_ARCH_DIMS"})
            continue
        if float(d_tot) <= 0 or float(d_act) <= 0 or float(d_mod) <= 0 or float(n_layers) <= 0:
            excluded.append({"model": mname, "reason": "NONPOSITIVE_ARCH_DIMS"})
            continue

        # Target for Model A & B: Rel_dNLL_bpb(0.90) (fallback to rel_dnll_p90.rel_dnll)
        rel_val = lm.get("rel_dbpb_p90")
        if not _is_finite(rel_val) and isinstance(lm.get("rel_dnll_p90"), dict):
            rel_val = lm["rel_dnll_p90"].get("rel_dnll")
        if _is_finite(rel_val) and float(rel_val) > 0:
            rows_rel.append(
                {
                    "model": mname,
                    "d_tot": float(d_tot),
                    "d_act": float(d_act),
                    "d": float(d_mod),
                    "L": float(n_layers),
                    "d_over_L": float(d_mod) / float(n_layers),
                    "log_d_tot": math.log(float(d_tot)),
                    "log_sparsity_ratio": math.log(float(d_tot) / float(d_act)),
                    "log_d_over_L": math.log(float(d_mod) / float(n_layers)),
                    "rel_dnll_bpb_090": float(rel_val),
                    "log_y": math.log(float(rel_val)),
                }
            )

        bpr_blk = lm.get("BPR_bulk_p90")
        bpr_val = bpr_blk.get("point") if isinstance(bpr_blk, dict) else None
        if _is_finite(bpr_val) and float(bpr_val) > 0:
            rows_bpr.append(
                {
                    "model": mname,
                    "d_tot": float(d_tot),
                    "d_act": float(d_act),
                    "d": float(d_mod),
                    "L": float(n_layers),
                    "d_over_L": float(d_mod) / float(n_layers),
                    "log_d_tot": math.log(float(d_tot)),
                    "log_sparsity_ratio": math.log(float(d_tot) / float(d_act)),
                    "BPR_bulk_090": float(bpr_val),
                    "log_y": math.log(float(bpr_val)),
                }
            )

    # Double-check invariant: ZERO gemma-4 models in training sets
    for r in rows_rel + rows_bpr:
        if is_sealed_model_name(r["model"]):
            raise AssertionError(f"BLINDING VIOLATION: sealed model {r['model']} entered C4 fit!")

    if len(rows_rel) < 3:
        raise ValueError(
            f"C4 fit requires >= 3 discovery models with positive Rel_dNLL(0.90); found {len(rows_rel)}. "
            f"Excluded: {excluded}"
        )

    # Fit Model A: log(Rel_dNLL_bpb(0.90)) = b0 + b1*log(d_tot) + b2*log(d_tot/d_act)
    X_a = np.array([[1.0, r["log_d_tot"], r["log_sparsity_ratio"]] for r in rows_rel], dtype=np.float64)
    y_a = np.array([r["log_y"] for r in rows_rel], dtype=np.float64)
    fit_a = _ols_fit_and_stats(X_a, y_a, ("b0", "b1_log_d_tot", "b2_log_d_tot_over_d_act"))

    # Fit Model B (diagnostic d/L control): + b3*log(d/L)
    fit_b: dict[str, Any] | None = None
    fit_b_error: str | None = None
    try:
        X_b = np.array(
            [[1.0, r["log_d_tot"], r["log_sparsity_ratio"], r["log_d_over_L"]] for r in rows_rel],
            dtype=np.float64,
        )
        fit_b = _ols_fit_and_stats(X_b, y_a, ("b0", "b1_log_d_tot", "b2_log_d_tot_over_d_act", "b3_log_d_over_L"))
    except ValueError as exc:
        fit_b_error = str(exc)

    # Fit Model C: log(BPR_bulk(0.90)) = c0 + c1*log(d_tot) + c2*log(d_tot/d_act)
    fit_c: dict[str, Any] | None = None
    fit_c_error: str | None = None
    try:
        if len(rows_bpr) < 3:
            raise ValueError(f"Need >= 3 discovery models with BPR_bulk(0.90); found {len(rows_bpr)}")
        X_c = np.array([[1.0, r["log_d_tot"], r["log_sparsity_ratio"]] for r in rows_bpr], dtype=np.float64)
        y_c = np.array([r["log_y"] for r in rows_bpr], dtype=np.float64)
        fit_c = _ols_fit_and_stats(X_c, y_c, ("c0", "c1_log_d_tot", "c2_log_d_tot_over_d_act"))
    except ValueError as exc:
        fit_c_error = str(exc)

    # Generate deterministic blind predictions + 95% OLS prediction intervals for all sealed Gemma 4 targets
    preds: dict[str, dict[str, Any]] = {}

    for tgt in SEALED_GEMMA4_TARGETS:
        ld_tot = math.log(tgt["d_tot"])
        ld_rat = math.log(tgt["d_tot"] / tgt["d_act"])
        ld_dl = math.log(tgt["d"] / tgt["L"])

        pa = _ols_predict_with_pi95(fit_a, [1.0, ld_tot, ld_rat])
        pred_entry: dict[str, Any] = {
            "target_id": tgt["target_id"],
            "model": tgt["model"],
            "variant": tgt["variant"],
            "primary_eval": tgt["primary_eval"],
            "has_ple": tgt["has_ple"],
            "is_moe": tgt["is_moe"],
            "L": tgt["L"],
            "d": tgt["d"],
            "d_act": tgt["d_act"],
            "d_tot": tgt["d_tot"],
            "d_over_L": tgt["d"] / tgt["L"],
            "model_A_pred_log_rel_dnll_bpb_090": pa["log_point"],
            "model_A_pred_log_pi95_low": pa["log_pi95_low"],
            "model_A_pred_log_pi95_high": pa["log_pi95_high"],
            "model_A_pred_rel_dnll_bpb_090": pa["point"],
            "model_A_pred_pi95_low": pa["pi95_low"],
            "model_A_pred_pi95_high": pa["pi95_high"],
            "model_A_se_pred_log": pa["se_pred_log"],
        }
        if fit_b is not None:
            pb = _ols_predict_with_pi95(fit_b, [1.0, ld_tot, ld_rat, ld_dl])
            pred_entry["model_B_pred_log_rel_dnll_bpb_090"] = pb["log_point"]
            pred_entry["model_B_pred_log_pi95_low"] = pb["log_pi95_low"]
            pred_entry["model_B_pred_log_pi95_high"] = pb["log_pi95_high"]
            pred_entry["model_B_pred_rel_dnll_bpb_090"] = pb["point"]
            pred_entry["model_B_pred_pi95_low"] = pb["pi95_low"]
            pred_entry["model_B_pred_pi95_high"] = pb["pi95_high"]
            pred_entry["model_B_se_pred_log"] = pb["se_pred_log"]
        if fit_c is not None:
            pc = _ols_predict_with_pi95(fit_c, [1.0, ld_tot, ld_rat])
            pred_entry["model_C_pred_log_BPR_bulk_090"] = pc["log_point"]
            pred_entry["model_C_pred_log_pi95_low"] = pc["log_pi95_low"]
            pred_entry["model_C_pred_log_pi95_high"] = pc["log_pi95_high"]
            pred_entry["model_C_pred_BPR_bulk_090"] = pc["point"]
            pred_entry["model_C_pred_pi95_low"] = pc["pi95_low"]
            pred_entry["model_C_pred_pi95_high"] = pc["pi95_high"]
            pred_entry["model_C_se_pred_log"] = pc["se_pred_log"]
        preds[tgt["target_id"]] = pred_entry

    manifests = sorted({str(models[r["model"]].get("manifest_sha256")) for r in rows_rel})
    return {
        "log_base": "natural_log_e",
        "git_sha": get_git_sha(),
        "discovery_manifest_sha256": manifests[0] if len(manifests) == 1 else manifests,
        "sealed_models_refused_in_fit": True,
        "refused_sealed_models": refused_sealed,
        "training_models_rel": rows_rel,
        "training_models_bpr": rows_bpr,
        "excluded_models": excluded,
        "models": {
            "model_A_primary": {
                "formula": "ln(Rel_dNLL_bpb(0.90)) = b0 + b1*ln(d_tot) + b2*ln(d_tot/d_act)",
                **fit_a,
            },
            "model_B_d_over_L": (
                {
                    "formula": "ln(Rel_dNLL_bpb(0.90)) = b0 + b1*ln(d_tot) + b2*ln(d_tot/d_act) + b3*ln(d/L)",
                    **fit_b,
                }
                if fit_b is not None
                else {"error": fit_b_error}
            ),
            "model_C_BPR_bulk": (
                {
                    "formula": "ln(BPR_bulk(0.90)) = c0 + c1*ln(d_tot) + c2*ln(d_tot/d_act)",
                    **fit_c,
                }
                if fit_c is not None
                else {"error": fit_c_error}
            ),
        },
        "predictions": preds,
    }


def _fmt_pred_pi(pt: Any, lo: Any, hi: Any, digits: int = 4) -> str:
    if not _is_finite(pt):
        return "--"
    if _is_finite(lo) and _is_finite(hi):
        return f"{_fmt(pt, digits)} [{_fmt(lo, digits)}, {_fmt(hi, digits)}]"
    return _fmt(pt, digits)


def format_c4_spec_markdown(c4_preds: dict[str, Any]) -> str:
    """Render C4 blind predictions (point + 95% PI) as Markdown ready for SPEC.md §6."""
    preds_map = c4_preds.get("predictions") or {}
    ma = (c4_preds.get("models") or {}).get("model_A_primary") or {}
    mb = (c4_preds.get("models") or {}).get("model_B_d_over_L") or {}
    mc = (c4_preds.get("models") or {}).get("model_C_BPR_bulk") or {}

    lines: list[str] = []
    lines.append("### C4 Blind Gemma 4 Predictions (Committed Pre-Wave 3 — `scaleregime-pred-gemma4`)")
    lines.append("")
    if ma.get("params"):
        lines.append(
            f"- **Model A (`ln RelΔbpb(0.90)`):** `n={ma.get('n_train')}`, `df={ma.get('df_resid')}`, "
            f"`R²_log={_fmt(ma.get('in_sample_r2_log'), 3)}`, `LOO R²={_fmt(ma.get('loo_cv_r2_log'), 3)}`, "
            f"`params={ma['params']}`"
        )
    if mb.get("params"):
        lines.append(
            f"- **Model B (`+ ln(d/L)`):** `n={mb.get('n_train')}`, `df={mb.get('df_resid')}`, "
            f"`R²_log={_fmt(mb.get('in_sample_r2_log'), 3)}`, `LOO R²={_fmt(mb.get('loo_cv_r2_log'), 3)}`"
        )
    if mc.get("params"):
        lines.append(
            f"- **Model C (`ln BPR_bulk(0.90)`):** `n={mc.get('n_train')}`, `df={mc.get('df_resid')}`, "
            f"`R²_log={_fmt(mc.get('in_sample_r2_log'), 3)}`, `LOO R²={_fmt(mc.get('loo_cv_r2_log'), 3)}`"
        )
    lines.append("")
    lines.append(
        "| Sealed Target | Tier | d_tot | d_act | d/L | "
        "Pred RelΔbpb(0.90) [Model A, 95% PI] | Pred RelΔbpb(0.90) [Model B, 95% PI] | "
        "Pred BPR_bulk(0.90) [Model C, 95% PI] |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for tid, pinfo in preds_map.items():
        tier = "Primary" if pinfo.get("primary_eval") else "Secondary"
        pa_s = _fmt_pred_pi(
            pinfo.get("model_A_pred_rel_dnll_bpb_090"),
            pinfo.get("model_A_pred_pi95_low"),
            pinfo.get("model_A_pred_pi95_high"),
            digits=4,
        )
        pb_s = _fmt_pred_pi(
            pinfo.get("model_B_pred_rel_dnll_bpb_090"),
            pinfo.get("model_B_pred_pi95_low"),
            pinfo.get("model_B_pred_pi95_high"),
            digits=4,
        )
        pc_s = _fmt_pred_pi(
            pinfo.get("model_C_pred_BPR_bulk_090"),
            pinfo.get("model_C_pred_pi95_low"),
            pinfo.get("model_C_pred_pi95_high"),
            digits=2,
        )
        lines.append(
            f"| `{tid}` | {tier} | {pinfo['d_tot']:.1f} | {pinfo['d_act']:.1f} | {pinfo['d_over_L']:.1f} | "
            f"{pa_s} | {pb_s} | {pc_s} |"
        )

    lines.append("")
    lines.append("#### Ready-to-Paste `SPEC.md` §6 Sealed Gemma 4 Rows")
    lines.append("")
    lines.append(
        "| Model | Role | $\\text{NLL}_0$ (bpb) | $\\text{Rel}\\Delta\\text{NLL}_{\\text{nat}}(0.90)$ | "
        "$\\text{BPR}_{\\text{within}}(0.90)$ | $\\text{BPR}_{\\text{inter}}(0.90)$ | "
        "$\\text{BPR}_{\\text{bulk}}(0.90;16)$ | $\\text{NCR}(16)$ / $\\Delta\\text{AUROC}$ | "
        "$S_{\\text{off}}$ / $\\Delta S_{\\text{off}}$ | $r_{\\text{eff}}/d$ | "
        "Blind Pred (`bpb` $\\text{Rel}\\Delta$, 95% PI) | Gate |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    spec_rows = [
        ("google/gemma-4-E2B-it", "`gemma-4-E2B-it`", "**Sealed** Dense PLE", "`1.00`"),
        ("google/gemma-4-E4B-it", "`gemma-4-E4B-it`", "**Sealed** Dense PLE", "`1.00`"),
        ("google/gemma-4-26B-A4B-it:dense_branch", "`gemma-4-26B-A4B-it` (Dense)", "**Sealed** Within-Layer Dense", "`1.00`"),
        ("google/gemma-4-26B-A4B-it", "`gemma-4-26B-A4B-it` (MoE)", "**Sealed** Within-Layer MoE 16×", "—"),
        ("google/gemma-4-31B-it", "`gemma-4-31B-it`", "**Sealed** Dense Total Match", "`1.00`"),
    ]
    for tid, label, role, inter_col in spec_rows:
        pinfo = preds_map.get(tid) or {}
        pa_s = _fmt_pred_pi(
            pinfo.get("model_A_pred_rel_dnll_bpb_090"),
            pinfo.get("model_A_pred_pi95_low"),
            pinfo.get("model_A_pred_pi95_high"),
            digits=4,
        )
        lines.append(
            f"| {label} | {role} | — | — | — | {inter_col} | — | — | — | — | `{pa_s}` | PENDING |"
        )
    return "\n".join(lines)


def _oos_metrics(
    y_obs: Sequence[float],
    y_pred: Sequence[float],
    note_extra: str | None = None,
) -> dict[str, Any]:
    obs = np.asarray(y_obs, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    n = int(obs.size)
    if n < 2:
        return {
            "n": n,
            "n_eval": n,
            "n_log": int(np.sum((obs > 0) & (pred > 0))) if n else 0,
            "r2_linear": None,
            "r2_log": None,
            "rmse_log": None,
            "mae_linear": None,
            "spearman_rho": None,
            "spearman_p": None,
            "note": note_extra or "Insufficient observations (<2)",
        }
    ss_res_lin = float(np.sum((obs - pred) ** 2))
    ss_tot_lin = float(np.sum((obs - np.mean(obs)) ** 2))
    r2_lin = 1.0 - ss_res_lin / ss_tot_lin if ss_tot_lin > 1e-15 else None

    pos_mask = (obs > 0.0) & (pred > 0.0)
    n_log = int(np.sum(pos_mask))
    r2_log = None
    rmse_log = None
    if n_log >= 2:
        lo, lp = np.log(obs[pos_mask]), np.log(pred[pos_mask])
        ss_res_l = float(np.sum((lo - lp) ** 2))
        ss_tot_l = float(np.sum((lo - np.mean(lo)) ** 2))
        r2_log = 1.0 - ss_res_l / ss_tot_l if ss_tot_l > 1e-15 else None
        rmse_log = float(math.sqrt(ss_res_l / n_log))

    rho, pval = spearmanr(obs, pred)
    notes: list[str] = []
    if n_log < n:
        notes.append(f"r2_log computed on positive-only subset (n_log={n_log}/{n}; obs<=0 excluded from log)")
    if note_extra:
        notes.append(note_extra)
    return {
        "n": n,
        "n_eval": n,
        "n_log": n_log,
        "r2_linear": float(r2_lin) if (r2_lin is not None and math.isfinite(r2_lin)) else None,
        "r2_log": float(r2_log) if (r2_log is not None and math.isfinite(r2_log)) else None,
        "rmse_log": rmse_log,
        "mae_linear": float(np.mean(np.abs(obs - pred))),
        "spearman_rho": float(rho) if math.isfinite(float(rho)) else None,
        "spearman_p": float(pval) if math.isfinite(float(pval)) else None,
        "note": "; ".join(notes) if notes else "All evaluated observations positive",
    }


def evaluate_sealed_gemma4(
    models: dict[str, dict[str, Any]],
    c4_preds: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate out-of-sample R^2, Spearman rho, 95% PI coverage, and H_PLE_ABSORB on Gemma 4."""
    preds_map = c4_preds.get("predictions") or {}
    eval_rows: list[dict[str, Any]] = []
    secondary_rows: list[dict[str, Any]] = []

    def _in_pi(obs: float | None, lo: Any, hi: Any) -> bool | None:
        if not (_is_finite(obs) and _is_finite(lo) and _is_finite(hi)):
            return None
        return bool(float(lo) <= float(obs) <= float(hi))

    for tid, pinfo in preds_map.items():
        is_primary = bool(pinfo.get("primary_eval", False))
        variant = str(pinfo.get("variant", ""))
        mname = pinfo["model"]
        rec = models.get(mname)
        if rec is None:
            continue

        lm = rec.get("lm") or {}
        c3 = rec.get("c3") or {}
        obs_rel = None
        obs_bpr = None
        source_tag = ""

        if variant == "dense_branch":
            if not (rec.get("c3_verdict_pass") if rec.get("c3_verdict_pass") is not None else rec.get("lm_verdict_pass")):
                continue
            if isinstance(c3.get("branches"), dict):
                d_b = c3["branches"].get("dense") or {}
                if isinstance(d_b.get("native_p0.90"), dict):
                    obs_rel = d_b["native_p0.90"].get("rel_dnll")
                if isinstance(d_b.get("BPR_bulk_within_0.90"), dict):
                    obs_bpr = d_b["BPR_bulk_within_0.90"].get("point")
            source_tag = "c3.branches.dense"
            if not _is_finite(obs_rel) and not _is_finite(obs_bpr):
                continue
        elif variant == "moe_branch":
            if not (rec.get("c3_verdict_pass") if rec.get("c3_verdict_pass") is not None else rec.get("lm_verdict_pass")):
                continue
            if isinstance(c3.get("branches"), dict):
                moe_b = c3["branches"].get("moe") or {}
                if isinstance(moe_b.get("native_p0.90"), dict):
                    obs_rel = moe_b["native_p0.90"].get("rel_dnll")
                if isinstance(moe_b.get("BPR_bulk_within_0.90"), dict):
                    obs_bpr = moe_b["BPR_bulk_within_0.90"].get("point")
            source_tag = "c3.branches.moe"
            if not _is_finite(obs_rel) and not _is_finite(obs_bpr):
                continue
        elif variant == "combined":
            if not rec.get("lm_verdict_pass", False):
                continue
            obs_rel = lm.get("rel_dbpb_p90")
            if not _is_finite(obs_rel) and isinstance(lm.get("rel_dnll_p90"), dict):
                obs_rel = lm["rel_dnll_p90"].get("rel_dnll")
            if isinstance(lm.get("BPR_bulk_p90"), dict):
                obs_bpr = lm["BPR_bulk_p90"].get("point")
            source_tag = "preflight"
            if not _is_finite(obs_rel) and not _is_finite(obs_bpr):
                continue
        elif is_primary:
            if not rec.get("lm_verdict_pass", False):
                continue
            obs_rel = lm.get("rel_dbpb_p90")
            if not _is_finite(obs_rel) and isinstance(lm.get("rel_dnll_p90"), dict):
                obs_rel = lm["rel_dnll_p90"].get("rel_dnll")
            if isinstance(lm.get("BPR_bulk_p90"), dict):
                obs_bpr = lm["BPR_bulk_p90"].get("point")
            source_tag = "lm"
        else:
            continue

        row: dict[str, Any] = {
            "target_id": tid,
            "model": mname,
            "variant": variant,
            "source": source_tag,
            "primary_eval": is_primary,
            "has_ple": bool(pinfo.get("has_ple", False)),
            "is_moe": bool(pinfo.get("is_moe", False)),
            "obs_rel_dnll_bpb_090": float(obs_rel) if _is_finite(obs_rel) else None,
            "pred_A_rel_dnll_bpb_090": pinfo.get("model_A_pred_rel_dnll_bpb_090"),
            "pred_A_pi95_low": pinfo.get("model_A_pred_pi95_low"),
            "pred_A_pi95_high": pinfo.get("model_A_pred_pi95_high"),
            "in_pi95_A": _in_pi(obs_rel, pinfo.get("model_A_pred_pi95_low"), pinfo.get("model_A_pred_pi95_high")),
            "pred_B_rel_dnll_bpb_090": pinfo.get("model_B_pred_rel_dnll_bpb_090"),
            "pred_B_pi95_low": pinfo.get("model_B_pred_pi95_low"),
            "pred_B_pi95_high": pinfo.get("model_B_pred_pi95_high"),
            "in_pi95_B": _in_pi(obs_rel, pinfo.get("model_B_pred_pi95_low"), pinfo.get("model_B_pred_pi95_high")),
            "obs_BPR_bulk_090": float(obs_bpr) if _is_finite(obs_bpr) else None,
            "pred_C_BPR_bulk_090": pinfo.get("model_C_pred_BPR_bulk_090"),
            "pred_C_pi95_low": pinfo.get("model_C_pred_pi95_low"),
            "pred_C_pi95_high": pinfo.get("model_C_pred_pi95_high"),
            "in_pi95_C": _in_pi(obs_bpr, pinfo.get("model_C_pred_pi95_low"), pinfo.get("model_C_pred_pi95_high")),
        }
        if _is_finite(row["obs_rel_dnll_bpb_090"]) and _is_finite(row["pred_A_rel_dnll_bpb_090"]):
            obs_r = float(row["obs_rel_dnll_bpb_090"])
            prd_r = float(row["pred_A_rel_dnll_bpb_090"])
            row["resid_A_log"] = (math.log(obs_r) - math.log(prd_r)) if (obs_r > 0.0 and prd_r > 0.0) else None
            row["resid_A_linear"] = obs_r - prd_r
        if _is_finite(row["obs_BPR_bulk_090"]) and _is_finite(row["pred_C_BPR_bulk_090"]):
            obs_b = float(row["obs_BPR_bulk_090"])
            prd_b = float(row["pred_C_BPR_bulk_090"])
            row["resid_C_log"] = (math.log(obs_b) - math.log(prd_b)) if (obs_b > 0.0 and prd_b > 0.0) else None
            row["resid_C_linear"] = obs_b - prd_b
        if is_primary:
            eval_rows.append(row)
        else:
            secondary_rows.append(row)

    def _pairs(rows_list: list[dict[str, Any]], obs_k: str, pred_k: str) -> tuple[list[float], list[float]]:
        filtered = [
            (float(r[obs_k]), float(r[pred_k]))
            for r in rows_list
            if _is_finite(r.get(obs_k)) and _is_finite(r.get(pred_k))
        ]
        return [a for a, _ in filtered], [b for _, b in filtered]

    dense_primary = [r for r in eval_rows if not r["is_moe"]]
    combined_row = next((r for r in secondary_rows if r["variant"] == "combined"), None)
    eval_with_combined = dense_primary + ([combined_row] if combined_row is not None else [])

    rel_a_obs, rel_a_pred = _pairs(eval_rows, "obs_rel_dnll_bpb_090", "pred_A_rel_dnll_bpb_090")
    rel_b_obs, rel_b_pred = _pairs(eval_rows, "obs_rel_dnll_bpb_090", "pred_B_rel_dnll_bpb_090")
    bpr_c_obs, bpr_c_pred = _pairs(eval_rows, "obs_BPR_bulk_090", "pred_C_BPR_bulk_090")

    rel_a_d_obs, rel_a_d_pred = _pairs(dense_primary, "obs_rel_dnll_bpb_090", "pred_A_rel_dnll_bpb_090")
    rel_a_c_obs, rel_a_c_pred = _pairs(eval_with_combined, "obs_rel_dnll_bpb_090", "pred_A_rel_dnll_bpb_090")
    rel_b_c_obs, rel_b_c_pred = _pairs(eval_with_combined, "obs_rel_dnll_bpb_090", "pred_B_rel_dnll_bpb_090")
    bpr_c_d_obs, bpr_c_d_pred = _pairs(dense_primary, "obs_BPR_bulk_090", "pred_C_BPR_bulk_090")
    bpr_c_c_obs, bpr_c_c_pred = _pairs(eval_with_combined, "obs_BPR_bulk_090", "pred_C_BPR_bulk_090")

    # H_PLE_ABSORB sign test: PLE models (E2B-it, E4B-it) should have negative BPR_bulk log-residuals
    # and strictly more negative residuals than non-PLE 31B-it.
    ple_resids = {
        r["model"]: r["resid_C_log"]
        for r in eval_rows
        if r["has_ple"] and _is_finite(r.get("resid_C_log"))
    }
    non_ple_31b = next(
        (r["resid_C_log"] for r in eval_rows if "31b" in r["model"].lower() and _is_finite(r.get("resid_C_log"))),
        None,
    )
    if len(ple_resids) >= 2 and non_ple_31b is not None:
        all_ple_neg = all(v < 0.0 for v in ple_resids.values())
        ple_below_31b = all(v < non_ple_31b for v in ple_resids.values())
        ple_verdict = "SUPPORTED" if (all_ple_neg and ple_below_31b) else "REFUTED"
    else:
        all_ple_neg = None
        ple_below_31b = None
        ple_verdict = "INCOMPLETE"

    def _pi_cov(rows_list: list[dict[str, Any]], key: str) -> dict[str, int | None]:
        flags = [r[key] for r in rows_list if r.get(key) is not None]
        dense_flags = [r[key] for r in rows_list if (not r["is_moe"]) and r.get(key) is not None]
        all_flags = [r[key] for r in (rows_list + secondary_rows) if r.get(key) is not None]
        if not flags:
            return {"n_in": None, "n_eval": 0}
        return {
            "n_in": sum(1 for f in flags if f),
            "n_eval": len(flags),
            "n_in_dense": sum(1 for f in dense_flags if f),
            "n_eval_dense": len(dense_flags),
            "n_in_with_secondary": sum(1 for f in all_flags if f),
            "n_eval_with_secondary": len(all_flags),
        }

    return {
        "n_sealed_evaluated": len(eval_rows),
        "n_secondary_evaluated": len(secondary_rows),
        "note": (
            "Primary targets (n=4): E2B-it, E4B-it, 31B-it (lm) + 26B-A4B-it moe_branch (c3.branches.moe, "
            "obs RelΔ=-0.0502, BPR_bulk=-0.809). Secondary targets: 26B-A4B-it:dense_branch (c3.branches.dense) "
            "and 26B-A4B-it:combined (preflight). Negative observations are included in r2_linear and excluded from r2_log."
        ),
        "rows": eval_rows,
        "secondary_rows": secondary_rows,
        "model_A_oos": _oos_metrics(rel_a_obs, rel_a_pred, note_extra="Primary n=4 (E2B, E4B, 26B-MoE, 31B)"),
        "model_A_oos_dense_positive": _oos_metrics(rel_a_d_obs, rel_a_d_pred, note_extra="Positive-only dense primary n=3 (E2B, E4B, 31B)"),
        "model_A_oos_with_combined": _oos_metrics(rel_a_c_obs, rel_a_c_pred, note_extra="Dense primary n=3 + 26B:combined preflight (n=4)"),
        "model_B_oos": _oos_metrics(rel_b_obs, rel_b_pred, note_extra="Primary n=4"),
        "model_B_oos_with_combined": _oos_metrics(rel_b_c_obs, rel_b_c_pred, note_extra="Dense primary n=3 + 26B:combined preflight (n=4)"),
        "model_C_oos": _oos_metrics(bpr_c_obs, bpr_c_pred, note_extra="Primary n=4"),
        "model_C_oos_dense_positive": _oos_metrics(bpr_c_d_obs, bpr_c_d_pred, note_extra="Positive-only dense primary n=3"),
        "model_C_oos_with_combined": _oos_metrics(bpr_c_c_obs, bpr_c_c_pred, note_extra="Dense primary n=3 + 26B:combined preflight (n=4)"),
        "pi95_coverage": {
            "model_A": _pi_cov(eval_rows, "in_pi95_A"),
            "model_B": _pi_cov(eval_rows, "in_pi95_B"),
            "model_C": _pi_cov(eval_rows, "in_pi95_C"),
        },
        "H_PLE_ABSORB": {
            "ple_log_residuals": ple_resids,
            "gemma4_31b_log_residual": non_ple_31b,
            "all_ple_negative": all_ple_neg,
            "all_ple_below_31b": ple_below_31b,
            "verdict": ple_verdict,
        },
    }


# ---------------------------------------------------------------------------
# 5. Summary Table & Markdown Prediction Grid (SPEC.md §6)
# ---------------------------------------------------------------------------


def build_prediction_grid_md(
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    c4_preds: dict[str, Any] | None = None,
    sealed_eval: dict[str, Any] | None = None,
    c6_summary: dict[str, Any] | None = None,
) -> str:
    """Build Markdown Prediction Grid matching SPEC.md §6 plus full diagnostic tables."""
    git_sha = get_git_sha()
    preds_map = (c4_preds or {}).get("predictions") or {}

    lines: list[str] = []
    lines.append("# SCALEREGIME Prediction Grid & Diagnostic Summary")
    lines.append("")
    lines.append(
        f"- **Git SHA:** `{git_sha}` | **Runs:** `{verification['n_runs']}` | "
        f"**All Verdicts PASS:** `{verification['all_verdicts_pass']}` | "
        f"**LM Manifest Parity:** `{verification['lm_manifest_parity']}`"
    )
    for sha, mlist in verification.get("lm_manifests", {}).items():
        lines.append(f"- **LM Manifest SHA:** `{sha}` ({len(mlist)} run(s))")
    lines.append("")

    # Table 1: SPEC.md §6 Primary Prediction Grid
    lines.append("## 1. Primary Prediction Grid (`SPEC.md` §6)")
    lines.append("")
    lines.append(
        "| Model | Role | NLL_0 (nats / bpb) | RelΔNLL(0.90) / (0.9219) | "
        "BPR_within(0.90) [CI] | BPR_inter(0.90) [CI] | BPR_across(0.90) [CI] | "
        "BPR_bulk(0.90;16) [CI] | NCR(16) / ΔAUROC(16) | S_off / ΔS_off | r_eff/d | N_eff | "
        "Blind Pred (bpb RelΔ) | Gate |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    for mname, rec in models.items():
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        c3 = rec.get("c3")
        i2 = rec.get("i2") or {}
        i3 = rec.get("i3") or {}
        i3_all = i3.get("all_pos") or {}

        nll_str = f"{_fmt(lm.get('nll0_nats'), 3)} / {_fmt(lm.get('nll0_bpb'), 3)}" if lm else "--"

        r90 = (lm.get("rel_dnll_p90") or {}).get("rel_dnll") if lm else None
        r92 = (lm.get("rel_dnll_p9219") or {}).get("rel_dnll") if lm else None
        rel_str = f"{_fmt(r90, 4)} / {_fmt(r92, 4)}" if (r90 is not None or r92 is not None) else "--"

        ncr_str = (
            f"{_fmt(i2.get('NCR_16_mean'), 3)} / {_fmt(i2.get('dAUROC_nat_rot_16_mean'), 4)}"
            if i2
            else "--"
        )
        soff_str = (
            f"{_fmt((i3_all.get('S_off') or {}).get('point'), 3)} / {_fmt((i3_all.get('dS_off') or {}).get('point'), 3)}"
            if i3_all
            else "--"
        )

        pinfo = preds_map.get(mname)
        pred_str = _fmt(pinfo.get("model_A_pred_rel_dnll_bpb_090"), 4) if isinstance(pinfo, dict) else "--"
        if rec.get("overall_verdict_pass", rec["verdict_pass"]):
            gate_str = "PASS"
        elif rec.get("lm_verdict_pass") and rec.get("i3_verdict_pass") is False:
            gate_str = "VOID (LM:PASS/I3:VOID)"
        elif rec.get("benign_bf16_moe_ident_only"):
            gate_str = "VOID (G_IDENT†)"
        else:
            gate_str = rec["verdict"]

        # If parallel C3-only model (no standard native_global_p0.9), emit separate Dense & MoE branch rows!
        if c3 and lm.get("BPR_within_p90") is None:
            for br_key, br_label in (("dense", "Dense"), ("moe", "MoE")):
                br = (c3.get("branches") or {}).get(br_key)
                if not br:
                    continue
                br_rel = (br.get("native_p0.90") or {}).get("rel_dnll")
                br_bpr_w = _fmt_ci(br.get("BPR_within_0.90"), 2)
                br_bpr_i = "1.00" if br_key == "dense" else _fmt_ci(br.get("BPR_inter_0.90"), 2)
                br_bpr_a = br_bpr_w if br_key == "dense" else _fmt_ci(br.get("BPR_across_0.90"), 2)
                br_bpr_b = _fmt_ci(br.get("BPR_bulk_within_0.90"), 2)
                p_tid = f"{mname}:dense_branch" if br_key == "dense" else mname
                p_br = preds_map.get(p_tid)
                pred_br = _fmt(p_br.get("model_A_pred_rel_dnll_bpb_090"), 4) if isinstance(p_br, dict) else pred_str
                lines.append(
                    f"| `{meta['short']}` ({br_label}) | {meta['role']} ({br_label}) | {nll_str} | "
                    f"{_fmt(br_rel, 4)} / -- | {br_bpr_w} | {br_bpr_i} | {br_bpr_a} | {br_bpr_b} | "
                    f"{ncr_str} | {soff_str} | {_fmt(lm.get('r_eff_over_d_model'), 3)} | {_fmt(lm.get('N_eff'), 2)} | "
                    f"{pred_br} | {gate_str} |"
                )
        else:
            lines.append(
                f"| `{meta['short']}` | {meta['role']} | {nll_str} | {rel_str} | "
                f"{_fmt_ci(lm.get('BPR_within_p90'), 2)} | {_fmt_ci(lm.get('BPR_inter_p90'), 2)} | "
                f"{_fmt_ci(lm.get('BPR_across_p90'), 2)} | {_fmt_ci(lm.get('BPR_bulk_p90'), 2)} | "
                f"{ncr_str} | {soff_str} | {_fmt(lm.get('r_eff_over_d_model'), 3)} | {_fmt(lm.get('N_eff'), 2)} | "
                f"{pred_str} | {gate_str} |"
            )
            # If shared-expert R+S arms were also evaluated, include explicit R+S line
            if lm.get("rel_dnll_rs_p90") is not None:
                r90_rs = (lm.get("rel_dnll_rs_p90") or {}).get("rel_dnll")
                r92_rs = (lm.get("rel_dnll_rs_p9219") or {}).get("rel_dnll")
                lines.append(
                    f"| `{meta['short']}` (`R+S`) | {meta['role']} (Full MLP) | {nll_str} | "
                    f"{_fmt(r90_rs, 4)} / {_fmt(r92_rs, 4)} | {_fmt_ci(lm.get('BPR_within_rs_p90'), 2)} | -- | -- | -- | "
                    f"-- | -- | -- | -- | -- | {gate_str} |"
                )

    lines.append("")

    # Table 2: Mechanistic Controls (post_se, SVD null, Depth Bands, H_route)
    lines.append("## 2. Mechanistic Controls (Post-SE, SVD Null, Depth Bands, Router Entropy)")
    lines.append("")
    lines.append(
        "| Model | post_se BPR_within | SVD ΔNLL / Native ΔNLL (ratio) | "
        "Depth BPR (early / mid / late) | H_route partial ρ (dnll_nat / log_BPR_inter) |"
    )
    lines.append("|---|---:|---:|---:|---:|")

    for mname, rec in models.items():
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        if not lm:
            continue
        pse = _fmt_ci(lm.get("post_se_BPR_within_p90"), 2)
        svd_d = (lm.get("svd_within_p90") or {}).get("dnll_nats")
        nat_d = (lm.get("rel_dnll_p90") or {}).get("dnll_nats")
        svd_rat = (lm.get("svd_within_vs_native_p90") or {}).get("point")
        svd_str = (
            f"{_fmt(svd_d, 4)} / {_fmt(nat_d, 4)} ({_fmt(svd_rat, 2)}x)"
            if _is_finite(svd_d) and _is_finite(nat_d)
            else "--"
        )
        db = lm.get("depth_bands_BPR_within_p90") or {}
        if db:
            db_str = " / ".join(
                _fmt((db.get(b) or {}).get("point"), 2) for b in ("early", "mid", "late")
            )
        else:
            db_str = "--"
        hr = lm.get("routing_entropy_coupling") or {}
        if hr:
            r1 = (hr.get("partial_spearman_h_vs_dnll_nat_given_nll0") or {}).get("rho")
            r2 = (hr.get("partial_spearman_h_vs_log_bpr_inter_pos_given_nll0") or {}).get("rho")
            hr_str = f"{_fmt(r1, 3)} / {_fmt(r2, 3)}"
        else:
            hr_str = "--"
        lines.append(f"| `{meta['short']}` | {pse} | {svd_str} | {db_str} | {hr_str} |")

    # Table 3: C6 Mechanistic Laws (H_MID_ANTI & H_RADIAL_FLIP)
    if c6_summary and c6_summary.get("per_model"):
        lines.append("")
        lines.append("## 3. C6 Mechanistic Laws (`H_MID_ANTI` & `H_RADIAL_FLIP`)")
        lines.append("")
        hm = c6_summary.get("H_MID_ANTI") or {}
        hr = c6_summary.get("H_RADIAL_FLIP") or {}
        lines.append(
            f"- **`H_MID_ANTI` (PASS discovery):** `{hm.get('verdict')}` | "
            f"`mid_lowest={hm.get('n_mid_lowest')}/{hm.get('n_depth_evaluated')}` | "
            f"`FPR_mid<0.50={hm.get('n_fpr_mid_lt_0_5')}/{hm.get('n_fpr_evaluated')}` | "
            f"`deep_moe_all_le_1.25={hm.get('deep_moe_all_le_1_25')}`"
        )
        def _fmt_x(val: Any) -> str:
            return f"{_fmt(val, 2)}x" if _is_finite(val) else "--"

        lines.append(
            f"- **`H_RADIAL_FLIP` (PASS discovery):** `{hr.get('verdict')}` | "
            f"`narrow_dense_iso<0.75={hr.get('narrow_dense_n_iso_lt_0_75')}/{hr.get('narrow_dense_n_iso_evaluated')}` | "
            f"`narrow_dense_svd_max={_fmt_x(hr.get('narrow_dense_svd_max'))}` | "
            f"`moe_svd_min={_fmt_x(hr.get('moe_svd_min'))}`"
        )
        diag = c6_summary.get("discovery_including_void_diagnostic")
        if isinstance(diag, dict):
            dhm = diag.get("H_MID_ANTI") or {}
            dhr = diag.get("H_RADIAL_FLIP") or {}
            lines.append(
                f"- *Diagnostic (all loaded discovery incl. VOID):* "
                f"`mid_lowest={dhm.get('n_mid_lowest')}/{dhm.get('n_depth_evaluated')}`, "
                f"`FPR_mid<0.50={dhm.get('n_fpr_mid_lt_0_5')}/{dhm.get('n_fpr_evaluated')}`, "
                f"`narrow_dense_iso<0.75={dhr.get('narrow_dense_n_iso_lt_0_75')}/{dhr.get('narrow_dense_n_iso_evaluated')}`, "
                f"`narrow_dense_svd_max={_fmt_x(dhr.get('narrow_dense_svd_max'))}`, "
                f"`moe_svd_min={_fmt_x(dhr.get('moe_svd_min'))}`"
            )
        lines.append("")
        lines.append(
            "| Model | Gate | BPR_within (E / M / L) | BPR_across (E / M / L) | Mid Lowest? | "
            "η_mid(0.90) | FPR_mid | Iso / Nat | RandEM / Nat | SVD / Nat |"
        )
        lines.append("|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|")
        for mname, cm in c6_summary["per_model"].items():
            def _fmt_band(val: Any, nat_imp: bool) -> str:
                if nat_imp:
                    return f"∞ ({_fmt(val, 1)})"
                return _fmt(val, 2)

            bw_s = " / ".join([
                _fmt_band(cm.get("band_early_BPR_within"), bool(cm.get("band_early_nat_improved"))),
                _fmt_band(cm.get("band_mid_BPR_within"), bool(cm.get("band_mid_nat_improved"))),
                _fmt_band(cm.get("band_late_BPR_within"), bool(cm.get("band_late_nat_improved"))),
            ])
            if cm.get("is_moe") and any(_is_finite(cm.get(f"band_{b}_BPR_across")) for b in ("early", "mid", "late")):
                ba_s = " / ".join([
                    _fmt_band(cm.get("band_early_BPR_across"), bool(cm.get("band_early_nat_improved"))),
                    _fmt_band(cm.get("band_mid_BPR_across"), bool(cm.get("band_mid_nat_improved"))),
                    _fmt_band(cm.get("band_late_BPR_across"), bool(cm.get("band_late_nat_improved"))),
                ])
            else:
                ba_s = "--"
            ml_s = (
                "YES"
                if cm.get("is_mid_strictly_lowest") is True
                else ("NO" if cm.get("is_mid_strictly_lowest") is False else "--")
            )
            gate_s = (
                "PASS"
                if cm.get("lm_verdict_pass")
                else ("VOID†" if cm.get("benign_bf16_moe_ident_only") else "VOID")
            )
            lines.append(
                f"| `{cm['short']}` | {gate_s} | {bw_s} | {ba_s} | {ml_s} | "
                f"{_fmt(cm.get('eta_mid_p90'), 4)} | {_fmt(cm.get('FPR_mid'), 3)} | "
                f"{_fmt_x(cm.get('iso_vs_native_p0.9'))} | {_fmt_x(cm.get('rand_em_vs_native_p0.9'))} | "
                f"{_fmt_x(cm.get('svd_vs_native_p0.9'))} |"
            )

    # Table 4: C3 Within-Layer Parallel Dense vs MoE (if present)
    c3_models = [(m, r) for m, r in models.items() if r.get("c3")]
    if c3_models:
        lines.append("")
        lines.append("## 4. Within-Layer Parallel Dense vs. MoE (`C3`)")
        lines.append("")
        lines.append(
            "| Model | Branch | Native RelΔNLL(0.90) | BPR_within(0.90) [CI] | BPR_bulk(0.90) [CI] | "
            "BPR_inter(0.90) | FCL(0.90) [CI] | α_eq(0.90) | SVD / Native |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for mname, rec in c3_models:
            c3 = rec["c3"]
            short = rec["meta"]["short"]
            for br in ("dense", "moe"):
                b = (c3.get("branches") or {}).get(br)
                if not b:
                    continue
                lines.append(
                    f"| `{short}` | `{br}` | {_fmt((b.get('native_p0.90') or {}).get('rel_dnll'), 4)} | "
                    f"{_fmt_ci(b.get('BPR_within_0.90'), 2)} | {_fmt_ci(b.get('BPR_bulk_within_0.90'), 2)} | "
                    f"{'1.00' if br == 'dense' else _fmt_ci(b.get('BPR_inter_0.90'), 2)} | "
                    f"{_fmt_ci(b.get('FCL_0.90_boot'), 3)} | {_fmt(b.get('alpha_eq_0.90'), 3)} | "
                    f"{_fmt(b.get('svd_over_native'), 2)}x |"
                )

    # Table 5: C4 Blind Predictions & Sealed Evaluation (if present)
    if c4_preds:
        lines.append("")
        lines.append("## 5. C4 Blind Scaling-Law Predictions (Sealed Gemma 4)")
        lines.append("")
        lines.append(format_c4_spec_markdown(c4_preds))

    if sealed_eval and sealed_eval.get("n_sealed_evaluated", 0) > 0:
        lines.append("")
        lines.append("## 6. Sealed Gemma 4 Out-of-Sample Evaluation")
        lines.append("")
        oa = sealed_eval.get("model_A_oos") or {}
        oad = sealed_eval.get("model_A_oos_dense_positive") or {}
        oac = sealed_eval.get("model_A_oos_with_combined") or {}
        oc = sealed_eval.get("model_C_oos") or {}
        ple = sealed_eval.get("H_PLE_ABSORB") or {}
        pic = sealed_eval.get("pi95_coverage") or {}
        lines.append(
            f"- **Model A OOS (Primary `n={oa.get('n_eval')}` incl. 26B MoE):** "
            f"`R²_lin={_fmt(oa.get('r2_linear'), 3)}`, "
            f"`R²_log={_fmt(oa.get('r2_log'), 3)}` (`n_log={oa.get('n_log')}` positive dense), "
            f"`Spearman ρ={_fmt(oa.get('spearman_rho'), 3)}`, "
            f"`95% PI cov={pic.get('model_A')}`"
        )
        lines.append(
            f"- **Model A OOS (Dense `n={oad.get('n_eval')}` / With `:combined` `n={oac.get('n_eval')}`):** "
            f"Dense `R²_log={_fmt(oad.get('r2_log'), 3)}` (`ρ={_fmt(oad.get('spearman_rho'), 3)}`); "
            f"With `:combined` `R²_log={_fmt(oac.get('r2_log'), 3)}`, `R²_lin={_fmt(oac.get('r2_linear'), 3)}`"
        )
        lines.append(
            f"- **Model C OOS (`n={oc.get('n_eval')}`):** `R²_lin={_fmt(oc.get('r2_linear'), 3)}`, "
            f"`R²_log={_fmt(oc.get('r2_log'), 3)}` (`n_log={oc.get('n_log')}`), "
            f"`Spearman ρ={_fmt(oc.get('spearman_rho'), 3)}`, `95% PI cov={pic.get('model_C')}`"
        )
        lines.append(
            f"- **`H_PLE_ABSORB` Sign Test:** `{ple.get('verdict')}` "
            f"(PLE log-resids={ple.get('ple_log_residuals')}, 31B log-resid={_fmt(ple.get('gemma4_31b_log_residual'), 3)})"
        )

    lines.append("")
    return "\n".join(lines)


def print_terminal_summary(
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    c4_preds: dict[str, Any] | None = None,
    sealed_eval: dict[str, Any] | None = None,
    c6_summary: dict[str, Any] | None = None,
) -> None:
    """Print a crisp, scannable terminal table of all key SCALEREGIME metrics."""
    print("=" * 116)
    print(
        f"SCALEREGIME ANALYSIS | runs={verification['n_runs']} | "
        f"verdicts={'ALL PASS' if verification['all_verdicts_pass'] else 'VOID PRESENT'} | "
        f"manifest_parity={'PASS' if verification['lm_manifest_parity'] else 'MISMATCH'}"
    )
    print("=" * 116)
    header = (
        f"{'Model':<22} {'NLL0(n/b)':<14} {'RelΔ(.90/.92)':<15} {'BPR_w(.90)':<12} "
        f"{'BPR_i':<8} {'BPR_bulk':<10} {'postSE':<8} {'SVD/Nat':<8} {'r_eff/d':<8} {'NCR16':<7} {'S_off':<7} {'Gate':<5}"
    )
    print(header)
    print("-" * len(header))

    for mname, rec in models.items():
        short = rec["meta"]["short"][:22]
        lm = rec.get("lm") or {}
        c3 = rec.get("c3")
        i2 = rec.get("i2") or {}
        i3_all = (rec.get("i3") or {}).get("all_pos") or {}

        nll_s = f"{_fmt(lm.get('nll0_nats'), 2)}/{_fmt(lm.get('nll0_bpb'), 2)}" if lm else "--"
        ncr_s = _fmt(i2.get("NCR_16_mean"), 3) if i2 else "--"
        soff_s = _fmt((i3_all.get("S_off") or {}).get("point"), 3) if i3_all else "--"
        reff_s = _fmt(lm.get("r_eff_over_d_model"), 3) if lm else "--"

        if c3 and lm.get("BPR_within_p90") is None:
            for br in ("dense", "moe"):
                b = (c3.get("branches") or {}).get(br)
                if not b:
                    continue
                lbl = f"{short[:16]}[{br[0].upper()}]"
                rel_s = f"{_fmt((b.get('native_p0.90') or {}).get('rel_dnll'), 3)}/--"
                bw_s = _fmt((b.get("BPR_within_0.90") or {}).get("point"), 2)
                bi_s = "1.00" if br == "dense" else _fmt((b.get("BPR_inter_0.90") or {}).get("point"), 2)
                bb_s = _fmt((b.get("BPR_bulk_within_0.90") or {}).get("point"), 2)
                svd_s = f"{_fmt(b.get('svd_over_native'), 2)}x" if _is_finite(b.get("svd_over_native")) else "--"
                print(
                    f"{lbl:<22} {nll_s:<14} {rel_s:<15} {bw_s:<12} {bi_s:<8} {bb_s:<10} "
                    f"{'--':<8} {svd_s:<8} {reff_s:<8} {ncr_s:<7} {soff_s:<7} {rec['verdict']:<5}"
                )
        else:
            r90 = (lm.get("rel_dnll_p90") or {}).get("rel_dnll") if lm else None
            r92 = (lm.get("rel_dnll_p9219") or {}).get("rel_dnll") if lm else None
            rel_s = f"{_fmt(r90, 3)}/{_fmt(r92, 3)}" if (r90 is not None or r92 is not None) else "--"
            bw_s = _fmt((lm.get("BPR_within_p90") or {}).get("point"), 2)
            bi_s = _fmt((lm.get("BPR_inter_p90") or {}).get("point"), 2)
            bb_s = _fmt((lm.get("BPR_bulk_p90") or {}).get("point"), 2)
            pse_s = _fmt((lm.get("post_se_BPR_within_p90") or {}).get("point"), 2)
            svd_p = (lm.get("svd_within_vs_native_p90") or {}).get("point")
            svd_s = f"{_fmt(svd_p, 2)}x" if _is_finite(svd_p) else "--"
            print(
                f"{short:<22} {nll_s:<14} {rel_s:<15} {bw_s:<12} {bi_s:<8} {bb_s:<10} "
                f"{pse_s:<8} {svd_s:<8} {reff_s:<8} {ncr_s:<7} {soff_s:<7} {rec['verdict']:<5}"
            )

    if c6_summary and c6_summary.get("per_model"):
        print("-" * 116)
        c6_hdr = (
            f"{'[C6] Model':<22} {'BPR_w(E/M/L)':<21} {'MidLow':<7} {'eta_mid':<8} "
            f"{'FPR_mid':<8} {'Iso/Nat':<9} {'RndEM/N':<9} {'SVD/Nat':<9} {'Gate':<5}"
        )
        print(c6_hdr)
        for mname, cm in c6_summary["per_model"].items():
            short = str(cm["short"])[:22]
            e_s = "∞" if cm.get("band_early_nat_improved") else _fmt(cm.get("band_early_BPR_within"), 2)
            m_s = "∞" if cm.get("band_mid_nat_improved") else _fmt(cm.get("band_mid_BPR_within"), 2)
            l_s = "∞" if cm.get("band_late_nat_improved") else _fmt(cm.get("band_late_BPR_within"), 2)
            eml_s = f"{e_s}/{m_s}/{l_s}"
            ml_s = "YES" if cm.get("is_mid_strictly_lowest") is True else ("NO" if cm.get("is_mid_strictly_lowest") is False else "--")
            iso_s = f"{_fmt(cm.get('iso_vs_native_p0.9'), 2)}x" if _is_finite(cm.get("iso_vs_native_p0.9")) else "--"
            rem_s = f"{_fmt(cm.get('rand_em_vs_native_p0.9'), 2)}x" if _is_finite(cm.get("rand_em_vs_native_p0.9")) else "--"
            svd_s = f"{_fmt(cm.get('svd_vs_native_p0.9'), 2)}x" if _is_finite(cm.get("svd_vs_native_p0.9")) else "--"
            gt_s = (
                "PASS"
                if cm.get("lm_verdict_pass")
                else ("VOID†" if cm.get("benign_bf16_moe_ident_only") else "VOID")
            )
            print(
                f"{short:<22} {eml_s:<21} {ml_s:<7} {_fmt(cm.get('eta_mid_p90'), 4):<8} "
                f"{_fmt(cm.get('FPR_mid'), 3):<8} {iso_s:<9} {rem_s:<9} {svd_s:<9} {gt_s:<5}"
            )
        hm = c6_summary.get("H_MID_ANTI") or {}
        hr = c6_summary.get("H_RADIAL_FLIP") or {}
        _fx = lambda v: f"{_fmt(v, 2)}x" if _is_finite(v) else "--"
        print(
            f"[C6 VERDICT (PASS discovery)] H_MID_ANTI={hm.get('verdict')} "
            f"(mid_lowest={hm.get('n_mid_lowest')}/{hm.get('n_depth_evaluated')}, "
            f"FPR_mid<0.5={hm.get('n_fpr_mid_lt_0_5')}/{hm.get('n_fpr_evaluated')}) | "
            f"H_RADIAL_FLIP={hr.get('verdict')} "
            f"(narrow_dense_iso<0.75={hr.get('narrow_dense_n_iso_lt_0_75')}/{hr.get('narrow_dense_n_iso_evaluated')}, "
            f"nd_svd_max={_fx(hr.get('narrow_dense_svd_max'))}, moe_svd_min={_fx(hr.get('moe_svd_min'))})"
        )
        diag = c6_summary.get("discovery_including_void_diagnostic")
        if isinstance(diag, dict):
            dhm = diag.get("H_MID_ANTI") or {}
            dhr = diag.get("H_RADIAL_FLIP") or {}
            print(
                f"[C6 DIAGNOSTIC (incl. VOID)] mid_lowest={dhm.get('n_mid_lowest')}/{dhm.get('n_depth_evaluated')}, "
                f"FPR_mid<0.5={dhm.get('n_fpr_mid_lt_0_5')}/{dhm.get('n_fpr_evaluated')}, "
                f"narrow_dense_iso<0.75={dhr.get('narrow_dense_n_iso_lt_0_75')}/{dhr.get('narrow_dense_n_iso_evaluated')}, "
                f"nd_svd_max={_fx(dhr.get('narrow_dense_svd_max'))}, moe_svd_min={_fx(dhr.get('moe_svd_min'))}"
            )

    if c4_preds:
        print("-" * 116)
        ma = (c4_preds.get("models") or {}).get("model_A_primary") or {}
        print(
            f"[C4 FIT] Model A R²_log={_fmt(ma.get('in_sample_r2_log'), 3)} "
            f"LOO={_fmt(ma.get('loo_cv_r2_log'), 3)} params={ma.get('params')}"
        )
    if sealed_eval and sealed_eval.get("n_sealed_evaluated", 0) > 0:
        oa = sealed_eval.get("model_A_oos") or {}
        ple = sealed_eval.get("H_PLE_ABSORB") or {}
        print(
            f"[C4 SEALED EVAL] n={oa.get('n_eval')} R²_lin={_fmt(oa.get('r2_linear'), 3)} "
            f"R²_log(n={oa.get('n_log')})={_fmt(oa.get('r2_log'), 3)} "
            f"Spearman ρ={_fmt(oa.get('spearman_rho'), 3)} H_PLE_ABSORB={ple.get('verdict')}"
        )
    print("=" * 116)


# ---------------------------------------------------------------------------
# 6. Publication Figure Generation (`--make-figures`, matplotlib Agg backend)
# ---------------------------------------------------------------------------

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "dense": "#0072B2",      # Blue
    "moe": "#D55E00",        # Vermilion
    "bulk": "#009E73",       # Bluish green
    "inter": "#CC79A7",      # Reddish purple
    "post_se": "#E69F00",    # Orange
    "svd": "#56B4E9",        # Sky blue
    "null": "#444444",       # Charcoal
    "ple": "#CC79A7",        # Purple
    "non_ple": "#0072B2",    # Blue
}


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )
    return plt


def _safe_yerr(
    pt: float,
    ci_low: float | None,
    ci_high: float | None,
    log_scale: bool = False,
    max_span_mult: float = 4.0,
) -> tuple[float, float, bool]:
    """Compute non-negative (err_lo, err_hi, was_clipped) safe for linear or log axes."""
    if not (_is_finite(pt) and _is_finite(ci_low) and _is_finite(ci_high)):
        return 0.0, 0.0, False
    lo = float(ci_low)
    hi = float(ci_high)
    clipped = False
    if log_scale:
        floor = max(pt * 0.15, 1e-4)
        if lo < floor:
            lo = floor
            clipped = True
        cap = max(pt * max_span_mult, pt + 1.0)
        if hi > cap:
            hi = cap
            clipped = True
    else:
        span = max(abs(pt) * max_span_mult, 1.0)
        if pt - lo > span:
            lo = pt - span
            clipped = True
        if hi - pt > span:
            hi = pt + span
            clipped = True
    return max(0.0, pt - lo), max(0.0, hi - pt), clipped


def _add_footer(fig: Any, verification: dict[str, Any], extra: str = "") -> None:
    sha = get_git_sha()
    lm_shas = list((verification.get("lm_manifests") or {}).keys())
    m_tag = lm_shas[0][:12] if len(lm_shas) == 1 else f"{len(lm_shas)} manifests"
    txt = f"SCALEREGIME provenance | git={sha} | manifest={m_tag} | runs={verification.get('n_runs')}"
    if extra:
        txt += f" | {extra}"
    fig.text(0.5, 0.005, txt, ha="center", va="bottom", fontsize=7.5, color="#555555")


def _save_fig(fig: Any, out_base: Path) -> list[str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    pdf_path = out_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    return [str(png_path), str(pdf_path)]


def _make_fig1(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 1: Dense scale ladder vs MoE — RelΔNLL(0.90) and BPR_bulk(0.90) vs d_tot."""
    dense_pts: list[dict[str, Any]] = []
    moe_pts: list[dict[str, Any]] = []

    for mname, rec in models.items():
        if not rec.get("verdict_pass", False):
            continue
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        d_tot = meta.get("d_tot")
        d_act = meta.get("d_act")
        rel_blk = lm.get("rel_dnll_p90")
        bpr_blk = lm.get("BPR_bulk_p90") or lm.get("BPR_within_p90")
        if not (_is_finite(d_tot) and isinstance(rel_blk, dict) and isinstance(bpr_blk, dict)):
            continue
        entry = {
            "short": meta["short"],
            "d_tot": float(d_tot),
            "d_act": float(d_act) if _is_finite(d_act) else float(d_tot),
            "rel": float(rel_blk["rel_dnll"]),
            "rel_lo": rel_blk.get("rel_ci_low"),
            "rel_hi": rel_blk.get("rel_ci_high"),
            "bpr_bulk": float((lm.get("BPR_bulk_p90") or bpr_blk)["point"]),
            "bpr_bulk_lo": (lm.get("BPR_bulk_p90") or bpr_blk).get("ci_low"),
            "bpr_bulk_hi": (lm.get("BPR_bulk_p90") or bpr_blk).get("ci_high"),
            "bpr_within": float(lm["BPR_within_p90"]["point"]) if isinstance(lm.get("BPR_within_p90"), dict) else None,
            "svd_rel": (lm.get("svd_within_p90") or {}).get("rel_dnll"),
            "svd_ratio": (lm.get("svd_within_vs_native_p90") or {}).get("point"),
        }
        if meta.get("is_moe"):
            moe_pts.append(entry)
        else:
            dense_pts.append(entry)

    if len(dense_pts) + len(moe_pts) < 1:
        return None

    dense_pts.sort(key=lambda r: r["d_tot"])
    moe_pts.sort(key=lambda r: r["d_tot"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    any_clipped = False

    # Left panel: RelΔNLL(0.90) vs d_tot + SVD null markers
    all_x = [r["d_tot"] for r in dense_pts + moe_pts]
    x_min, x_max = min(all_x), max(all_x)

    def _annot_offset(x_val: float) -> tuple[tuple[int, int], str]:
        if x_max > x_min and x_val >= x_max * 0.85:
            return (-8, 6), "right"
        return (8, 6), "left"

    if dense_pts:
        xs = [r["d_tot"] for r in dense_pts]
        ys = [r["rel"] for r in dense_pts]
        yerrs = [_safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False) for r in dense_pts]
        any_clipped |= any(c for _, _, c in yerrs)
        ax1.errorbar(
            xs, ys,
            yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
            fmt="-o", color=PALETTE["dense"], lw=1.8, ms=6.5, capsize=3, label="Dense native (p=0.90)",
        )
        for r in dense_pts:
            if _is_finite(r["svd_rel"]):
                ax1.scatter(r["d_tot"], r["svd_rel"], marker="^", facecolors="none", edgecolors=PALETTE["svd"], s=55, lw=1.5)
            xy_off, ha = _annot_offset(r["d_tot"])
            ax1.annotate(r["short"], (r["d_tot"], r["rel"]), textcoords="offset points", xytext=xy_off, ha=ha, fontsize=7.6)

    if moe_pts:
        xs = [r["d_tot"] for r in moe_pts]
        ys = [r["rel"] for r in moe_pts]
        yerrs = [_safe_yerr(r["rel"], r["rel_lo"], r["rel_hi"], log_scale=False) for r in moe_pts]
        any_clipped |= any(c for _, _, c in yerrs)
        ax1.errorbar(
            xs, ys,
            yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
            fmt="D", color=PALETTE["moe"], ms=7.2, capsize=3, label="MoE native (p=0.90)",
        )
        for r in moe_pts:
            if _is_finite(r["svd_rel"]):
                ax1.scatter(r["d_tot"], r["svd_rel"], marker="^", facecolors="none", edgecolors=PALETTE["svd"], s=55, lw=1.5)
            ratio_k = r["d_tot"] / max(r["d_act"], 1.0)
            xy_off, ha = _annot_offset(r["d_tot"])
            ax1.annotate(f"{r['short']} ({ratio_k:.0f}x)", (r["d_tot"], r["rel"]), textcoords="offset points", xytext=xy_off, ha=ha, fontsize=7.6, color=PALETTE["moe"])

    # Dummy handle for SVD null markers
    if any(_is_finite(r["svd_rel"]) for r in dense_pts + moe_pts):
        ax1.scatter([], [], marker="^", facecolors="none", edgecolors=PALETTE["svd"], s=55, lw=1.5, label="SVD_within structured null")
    ax1.axhline(0.0, color=PALETTE["null"], ls=":", lw=1.1, label="Identity null (ΔNLL = 0)")
    ax1.set_xscale("log")
    ax1.set_xlim(x_min * 0.78, x_max * 1.28)
    ax1.set_xlabel("Total MLP width per layer, $d_{\\mathrm{tot}}$ (log scale)")
    ax1.set_ylabel("Relative NLL increase, $\\mathrm{Rel}\\Delta\\mathrm{NLL}(0.90)$")
    ax1.set_title("A. Functional Sparsity vs. Total Capacity")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#dddddd", loc="best")

    # Right panel: BPR_bulk(0.90; 16) vs d_tot with BPR = 1.0 null line & SVD/native ratio
    if dense_pts:
        xs = [r["d_tot"] for r in dense_pts]
        ys = [max(r["bpr_bulk"], 1e-3) for r in dense_pts]
        yerrs = [_safe_yerr(y, r["bpr_bulk_lo"], r["bpr_bulk_hi"], log_scale=True) for y, r in zip(ys, dense_pts)]
        any_clipped |= any(c for _, _, c in yerrs)
        ax2.errorbar(
            xs, ys,
            yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
            fmt="-o", color=PALETTE["dense"], lw=1.8, ms=6.5, capsize=3, label="Dense BPR_bulk(0.90; 16)",
        )
        for r in dense_pts:
            if _is_finite(r["svd_ratio"]):
                ax2.scatter(r["d_tot"], max(r["svd_ratio"], 1e-3), marker="^", facecolors="none", edgecolors=PALETTE["svd"], s=55, lw=1.5)
            xy_off, ha = _annot_offset(r["d_tot"])
            ax2.annotate(r["short"], (r["d_tot"], max(r["bpr_bulk"], 1e-3)), textcoords="offset points", xytext=xy_off, ha=ha, fontsize=7.6)

    if moe_pts:
        xs = [r["d_tot"] for r in moe_pts]
        ys = [max(r["bpr_bulk"], 1e-3) for r in moe_pts]
        yerrs = [_safe_yerr(y, r["bpr_bulk_lo"], r["bpr_bulk_hi"], log_scale=True) for y, r in zip(ys, moe_pts)]
        any_clipped |= any(c for _, _, c in yerrs)
        ax2.errorbar(
            xs, ys,
            yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
            fmt="D", color=PALETTE["moe"], ms=7.2, capsize=3, label="MoE BPR_bulk(0.90; 16)",
        )
        for r in moe_pts:
            if _is_finite(r["svd_ratio"]):
                ax2.scatter(r["d_tot"], max(r["svd_ratio"], 1e-3), marker="^", facecolors="none", edgecolors=PALETTE["svd"], s=55, lw=1.5)
            xy_off, ha = _annot_offset(r["d_tot"])
            ax2.annotate(r["short"], (r["d_tot"], max(r["bpr_bulk"], 1e-3)), textcoords="offset points", xytext=xy_off, ha=ha, fontsize=7.6, color=PALETTE["moe"])

    if any(_is_finite(r["svd_ratio"]) for r in dense_pts + moe_pts):
        ax2.scatter([], [], marker="^", facecolors="none", edgecolors=PALETTE["svd"], s=55, lw=1.5, label="SVD_within / native ratio")
    ax2.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.3, label="Basis-invariant null (BPR = 1.0)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(x_min * 0.78, x_max * 1.28)
    ax2.set_xlabel("Total MLP width per layer, $d_{\\mathrm{tot}}$ (log scale)")
    ax2.set_ylabel("Outlier-protected $\\mathrm{BPR}_{\\mathrm{bulk}}(0.90; 16)$ (log scale)")
    ax2.set_title("B. Basis Privilege Beyond Static Outliers")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#dddddd", loc="best")

    # Declarative data-driven title
    all_bpr = [r["bpr_bulk"] for r in dense_pts + moe_pts]
    n_above = sum(1 for v in all_bpr if v > 1.5)
    max_bpr = max(all_bpr)
    if moe_pts and dense_pts:
        moe_med = float(np.median([r["rel"] for r in moe_pts]))
        den_med = float(np.median([r["rel"] for r in dense_pts]))
        rel_cmp = "lower" if moe_med < den_med else "higher"
        title = (
            f"Native coordinates exceed rotated null on {n_above}/{len(all_bpr)} models "
            f"(max BPR_bulk={max_bpr:.1f}x); MoE median RelΔNLL is {rel_cmp} than dense ({moe_med:.3f} vs {den_med:.3f})"
        )
    else:
        title = (
            f"Native coordinates exceed rotated null on {n_above}/{len(all_bpr)} models "
            f"(max BPR_bulk={max_bpr:.1f}x at p=0.90)"
        )

    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    _add_footer(fig, verification, extra=("95% CIs clipped for small-N log display" if any_clipped else "95% paired bootstrap CIs"))
    paths = _save_fig(fig, fig_dir / "fig1_sparsity_bpr_ladder")
    plt.close(fig)
    return paths


def _make_fig2(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 2: MoE factorization (BPR_across = BPR_within x BPR_inter + bulk + post_se) & C3 + depth U-curve."""
    # Gather MoE models + active-matched dense control (Qwen3-1.7B or any dense model)
    fact_rows: list[dict[str, Any]] = []
    dense_candidates: list[dict[str, Any]] = []
    for mname, rec in models.items():
        if not rec.get("verdict_pass", False):
            continue
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        if not isinstance(lm.get("BPR_within_p90"), dict):
            continue
        row = {
            "short": meta["short"],
            "is_moe": bool(meta.get("is_moe")),
            "within": lm.get("BPR_within_p90"),
            "inter": lm.get("BPR_inter_p90"),
            "across": lm.get("BPR_across_p90"),
            "bulk": lm.get("BPR_bulk_p90"),
            "post_se": lm.get("post_se_BPR_within_p90"),
            "depth_bands": lm.get("depth_bands_BPR_within_p90") or {},
            "c6": lm.get("c6") or {},
        }
        if meta.get("is_moe"):
            fact_rows.append(row)
        else:
            dense_candidates.append(row)

    # Prefer Qwen3-1.7B as active-matched dense control; else include first dense model
    if dense_candidates:
        active_match = next((r for r in dense_candidates if "1.7b" in r["short"].lower()), dense_candidates[0])
        fact_rows = [active_match] + fact_rows

    # C3 parallel model (prefer gemma-4-26B-A4B-it, else first available parallel model)
    c3_rec = next((r for m, r in models.items() if r.get("c3") and "gemma-4-26b" in m.lower()), None)
    if c3_rec is None:
        c3_rec = next((r for r in models.values() if r.get("c3") and r.get("verdict_pass", False)), None)

    depth_rows = [r for r in (dense_candidates + [x for x in fact_rows if x["is_moe"]]) if len(r["depth_bands"]) == 3]
    has_left = any(r["is_moe"] for r in fact_rows) or len(fact_rows) >= 2
    has_c3 = c3_rec is not None
    has_depth = len(depth_rows) >= 1

    if not (has_left or has_c3 or has_depth):
        return None

    fig = plt.figure(figsize=(12.2, 5.4))
    if has_c3 and has_depth:
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.44, wspace=0.28)
        ax_left = fig.add_subplot(gs[:, 0])
        ax_c3 = fig.add_subplot(gs[0, 1])
        ax_depth = fig.add_subplot(gs[1, 1])
    elif has_c3:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.28)
        ax_left = fig.add_subplot(gs[0, 0])
        ax_c3 = fig.add_subplot(gs[0, 1])
        ax_depth = None
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)
        ax_left = fig.add_subplot(gs[0, 0])
        ax_c3 = None
        ax_depth = fig.add_subplot(gs[0, 1])

    any_clipped = False

    # Left panel: Grouped bars for BPR_within, BPR_inter, BPR_across, BPR_bulk, post_se
    if fact_rows:
        x = np.arange(len(fact_rows), dtype=np.float64)
        bar_specs = [
            ("within", "BPR_within", PALETTE["dense"]),
            ("inter", "BPR_inter", PALETTE["inter"]),
            ("across", "BPR_across", PALETTE["moe"]),
            ("bulk", "BPR_bulk(16)", PALETTE["bulk"]),
            ("post_se", "post_se BPR", PALETTE["post_se"]),
        ]
        width = 0.155
        for idx, (k, label, col) in enumerate(bar_specs):
            offset = (idx - 2.0) * width
            vals = []
            err_lo = []
            err_hi = []
            for r in fact_rows:
                blk = r.get(k)
                pt = float(blk["point"]) if isinstance(blk, dict) and _is_finite(blk.get("point")) else np.nan
                vals.append(max(pt, 1e-3) if math.isfinite(pt) else np.nan)
                if math.isfinite(pt) and isinstance(blk, dict):
                    lo, hi, cl = _safe_yerr(max(pt, 1e-3), blk.get("ci_low"), blk.get("ci_high"), log_scale=True)
                    any_clipped |= cl
                    err_lo.append(lo)
                    err_hi.append(hi)
                else:
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            ax_left.bar(x + offset, vals, width=width * 0.92, color=col, alpha=0.88, label=label)
            ax_left.errorbar(
                x + offset, vals, yerr=[err_lo, err_hi],
                fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2,
            )
        ax_left.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.2, label="Null (BPR = 1.0)")
        ax_left.set_yscale("log")
        ax_left.set_xticks(x)
        ax_left.set_xticklabels([r["short"] for r in fact_rows], rotation=15, ha="right")
        ax_left.set_ylabel("Basis Privilege Ratio at p=0.90 (log scale)")
        ax_left.set_title("A. MoE Factorization ($\\mathrm{BPR}_{\\mathrm{across}} = \\mathrm{BPR}_{\\mathrm{within}} \\times \\mathrm{BPR}_{\\mathrm{inter}}$) & Controls")
        ax_left.legend(frameon=False, ncol=2, fontsize=7.6, loc="best")
    else:
        ax_left.text(0.5, 0.5, "Awaiting MoE & active-matched dense runs", ha="center", va="center", transform=ax_left.transAxes)
        ax_left.set_axis_off()

    # Top-right panel: C3 Parallel Dense vs MoE (BPR^(b), FCL^(b), alpha_eq^(b))
    c3_summary_str = ""
    if ax_c3 is not None and c3_rec is not None:
        brs = c3_rec["c3"]["branches"]
        d_br = brs.get("dense") or {}
        m_br = brs.get("moe") or {}
        metrics_c3 = [
            ("BPR_within", d_br.get("BPR_within_0.90"), m_br.get("BPR_within_0.90"), 1.0),
            ("BPR_bulk", d_br.get("BPR_bulk_within_0.90"), m_br.get("BPR_bulk_within_0.90"), 1.0),
            ("FCL (x10)", d_br.get("FCL_0.90_boot"), m_br.get("FCL_0.90_boot"), 10.0),
            ("α_eq (x10)", {"point": d_br.get("alpha_eq_0.90")}, {"point": m_br.get("alpha_eq_0.90")}, 10.0),
        ]
        cx = np.arange(len(metrics_c3), dtype=np.float64)
        w = 0.34
        d_vals, d_lo, d_hi = [], [], []
        m_vals, m_lo, m_hi = [], [], []
        for _, d_blk, m_blk, scale in metrics_c3:
            dv = float((d_blk or {}).get("point") or 0.0) * scale
            mv = float((m_blk or {}).get("point") or 0.0) * scale
            d_vals.append(dv)
            m_vals.append(mv)
            dl, dh, cl1 = _safe_yerr(
                dv,
                (float(d_blk["ci_low"]) * scale) if isinstance(d_blk, dict) and _is_finite(d_blk.get("ci_low")) else None,
                (float(d_blk["ci_high"]) * scale) if isinstance(d_blk, dict) and _is_finite(d_blk.get("ci_high")) else None,
                log_scale=False,
                max_span_mult=1.2,
            )
            ml, mh, cl2 = _safe_yerr(
                mv,
                (float(m_blk["ci_low"]) * scale) if isinstance(m_blk, dict) and _is_finite(m_blk.get("ci_low")) else None,
                (float(m_blk["ci_high"]) * scale) if isinstance(m_blk, dict) and _is_finite(m_blk.get("ci_high")) else None,
                log_scale=False,
                max_span_mult=1.2,
            )
            any_clipped |= cl1 or cl2
            d_lo.append(dl)
            d_hi.append(dh)
            m_lo.append(ml)
            m_hi.append(mh)
        ax_c3.bar(cx - w / 2, d_vals, width=w, yerr=[d_lo, d_hi], capsize=2.5, color=PALETTE["dense"], alpha=0.88, label="Parallel Dense branch")
        ax_c3.bar(cx + w / 2, m_vals, width=w, yerr=[m_lo, m_hi], capsize=2.5, color=PALETTE["moe"], alpha=0.88, label="Parallel MoE branch")
        ax_c3.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.0, label="BPR = 1.0 null")
        ax_c3.set_xticks(cx)
        ax_c3.set_xticklabels([v[0] for v in metrics_c3])
        ax_c3.set_ylabel("Metric value (FCL & α_eq scaled ×10)")
        ax_c3.set_title(f"B. Within-Layer Parallel Dense vs. MoE ({c3_rec['meta']['short']})")
        ax_c3.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#dddddd", fontsize=7.6, loc="best")
        if _is_finite(d_vals[0]) and _is_finite(m_vals[0]):
            winner = "MoE" if m_vals[0] > d_vals[0] else "Dense"
            c3_summary_str = f"; C3 parallel {winner} leads BPR_within ({m_vals[0]:.1f}x vs {d_vals[0]:.1f}x)"

    # Bottom-right (or right) panel: Depth U-curve (H_DEPTH_PHASE)
    if ax_depth is not None and depth_rows:
        bx = np.array([0.0, 1.0, 2.0])
        pos_vals = [
            float(r["depth_bands"][b]["point"])
            for r in depth_rows
            for b in ("early", "mid", "late")
            if not (r.get("c6") or {}).get(f"band_{b}_nat_improved", False)
            and _is_finite(r["depth_bands"][b].get("point"))
            and float(r["depth_bands"][b]["point"]) > 0.0
        ]
        y_cap = max(max(pos_vals) * 1.6, 30.0) if pos_vals else 30.0
        for r in depth_rows:
            c6r = r.get("c6") or {}
            ys = []
            imp_idx = []
            for bi, b in enumerate(("early", "mid", "late")):
                if c6r.get(f"band_{b}_nat_improved", False):
                    ys.append(y_cap)
                    imp_idx.append(bi)
                else:
                    ys.append(max(float(r["depth_bands"][b]["point"]), 1e-2))
            col = PALETTE["moe"] if r["is_moe"] else PALETTE["dense"]
            mk = "D-" if r["is_moe"] else "o--"
            ax_depth.plot(bx, ys, mk, color=col, lw=1.6, ms=5.5, alpha=0.85, label=r["short"])
            for bi in imp_idx:
                ax_depth.scatter(bx[bi], ys[bi], marker="^", color=col, s=65, zorder=5)
                ax_depth.annotate("∞", (bx[bi], ys[bi]), textcoords="offset points", xytext=(4, -2), fontsize=8.0, color=col)
        ax_depth.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.1, label="Null (BPR = 1.0)")
        ax_depth.set_yscale("log")
        ax_depth.set_xticks(bx)
        ax_depth.set_xticklabels(["Early (0-33%)", "Mid (33-67%)", "Late (67-100%)"])
        ax_depth.set_ylabel("BPR_within(0.90) (log)")
        ax_depth.set_title("C. Depth Phase Profile ($H_{\\mathrm{DEPTH\\_PHASE}}$)" if ax_c3 else "B. Depth Phase Profile ($H_{\\mathrm{DEPTH\\_PHASE}}$)")
        ax_depth.legend(frameon=False, fontsize=7.4, loc="best")

    # Declarative title
    moe_only = [r for r in fact_rows if r["is_moe"]]
    if moe_only:
        b_in = float(np.median([r["inter"]["point"] for r in moe_only if isinstance(r.get("inter"), dict) and _is_finite(r["inter"].get("point"))]))
        b_wi = float(np.median([r["within"]["point"] for r in moe_only if isinstance(r.get("within"), dict) and _is_finite(r["within"].get("point"))]))
        title = f"MoE basis privilege factors into within-expert ({b_wi:.1f}x) × inter-expert ({b_in:.2f}x){c3_summary_str}"
    else:
        title = f"Within-layer parallel & depth-band basis privilege profile{c3_summary_str}"

    fig.suptitle(title, fontsize=10.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(top=0.88, bottom=0.14, left=0.07, right=0.98)
    _add_footer(fig, verification, extra=("95% CIs clipped for small-N log display" if any_clipped else "95% paired bootstrap CIs"))
    paths = _save_fig(fig, fig_dir / "fig2_moe_factorization_and_within_layer")
    plt.close(fig)
    return paths


def _make_fig3(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 3: I2 probe capture (NCR(16), AUROC_nat vs AUROC_rot vs shuf=0.5) & I3 spillover (H_DECOUPLE)."""
    i2_rows = [(m, r) for m, r in models.items() if r.get("i2") and r.get("verdict_pass", False)]
    i3_rows = [(m, r) for m, r in models.items() if r.get("i3") and r.get("verdict_pass", False)]

    if not i2_rows and not i3_rows:
        return None

    if i2_rows and i3_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    else:
        fig, ax_single = plt.subplots(1, 1, figsize=(6.5, 4.5))
        ax1 = ax_single if i2_rows else None
        ax2 = ax_single if i3_rows else None

    title_parts: list[str] = []

    if ax1 is not None and i2_rows:
        x = np.arange(len(i2_rows), dtype=np.float64)
        w = 0.25
        nat_v = [r["i2"]["AUROC_nat_16_mean"] for _, r in i2_rows]
        rot_v = [r["i2"]["AUROC_rot_16_mean"] for _, r in i2_rows]
        shf_v = [r["i2"]["AUROC_shuf_mean"] for _, r in i2_rows]
        nat_s = [r["i2"].get("AUROC_nat_16_std") or 0.0 for _, r in i2_rows]
        rot_s = [r["i2"].get("AUROC_rot_16_std") or 0.0 for _, r in i2_rows]
        ncr_v = [r["i2"]["NCR_16_mean"] for _, r in i2_rows]

        ax1.bar(x - w, nat_v, width=w * 0.92, yerr=nat_s, capsize=2.5, color=PALETTE["dense"], alpha=0.9, label="AUROC_nat(k=16)")
        ax1.bar(x, rot_v, width=w * 0.92, yerr=rot_s, capsize=2.5, color=PALETTE["moe"], alpha=0.88, label="AUROC_rot(k=16)")
        ax1.bar(x + w, shf_v, width=w * 0.92, color="#999999", alpha=0.75, label="AUROC_shuf")
        ax1.axhline(0.50, color=PALETTE["null"], ls="--", lw=1.2, label="Chance null (AUROC = 0.50)")
        for xi, nv, nc in zip(x, nat_v, ncr_v):
            if _is_finite(nv) and _is_finite(nc):
                ax1.annotate(f"NCR={nc:.2f}", (xi - w, nv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.6)
        ax1.set_ylim(0.35, 1.24)
        ax1.set_xticks(x)
        ax1.set_xticklabels([r["meta"]["short"] for _, r in i2_rows], rotation=15, ha="right")
        ax1.set_ylabel("Held-out Domain Probe AUROC (mean ± SD)")
        ax1.set_title("A. Top-16 Native vs. Rotated Probe Readout (I2)")
        ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", ncol=2, fontsize=7.6, loc="upper center")

        mean_d = float(np.mean([r["i2"]["dAUROC_nat_rot_16_mean"] for _, r in i2_rows if _is_finite(r["i2"].get("dAUROC_nat_rot_16_mean"))]))
        mean_ncr = float(np.mean([v for v in ncr_v if _is_finite(v)]))
        title_parts.append(f"Top-16 native probes capture NCR={mean_ncr:.2f} (ΔAUROC_nat-rot={mean_d:+.4f})")

    if ax2 is not None and i3_rows:
        # Check if we also have BPR_bulk on these I3 models for scatter; otherwise grouped bar vs rand_matched null
        paired = []
        for mname, rec in i3_rows:
            all_pos = (rec["i3"] or {}).get("all_pos") or {}
            soff = all_pos.get("S_off") or {}
            dsoff = all_pos.get("dS_off") or {}
            fcross = all_pos.get("F_cross") or {}
            frand = all_pos.get("F_rand") or {}
            bpr_b = ((rec.get("lm") or {}).get("BPR_bulk_p90") or {}).get("point")
            paired.append(
                {
                    "short": rec["meta"]["short"],
                    "is_moe": bool(rec["meta"].get("is_moe")),
                    "bpr_bulk": bpr_b,
                    "S_off": soff.get("point"),
                    "S_off_lo": soff.get("ci_low"),
                    "S_off_hi": soff.get("ci_high"),
                    "dS_off": dsoff.get("point"),
                    "F_cross": fcross.get("point"),
                    "F_cross_lo": fcross.get("ci_low"),
                    "F_cross_hi": fcross.get("ci_high"),
                    "F_rand": frand.get("point"),
                    "F_rand_lo": frand.get("ci_low"),
                    "F_rand_hi": frand.get("ci_high"),
                }
            )

        with_bpr = [p for p in paired if _is_finite(p["bpr_bulk"]) and _is_finite(p["S_off"])]
        if len(with_bpr) >= 2:
            for p in with_bpr:
                col = PALETTE["moe"] if p["is_moe"] else PALETTE["dense"]
                mk = "D" if p["is_moe"] else "o"
                lo, hi, _ = _safe_yerr(p["S_off"], p["S_off_lo"], p["S_off_hi"], log_scale=False)
                ax2.errorbar(
                    p["bpr_bulk"], p["S_off"], yerr=[[lo], [hi]],
                    fmt=mk, color=col, ms=7.2, capsize=3, label=f"{p['short']} (S_off)",
                )
                if _is_finite(p["F_rand"]):
                    ax2.scatter(p["bpr_bulk"], p["F_rand"], marker="x", color=PALETTE["null"], s=52, lw=1.4)
                ax2.annotate(p["short"], (p["bpr_bulk"], p["S_off"]), textcoords="offset points", xytext=(5, 5), fontsize=7.8)
            ax2.scatter([], [], marker="x", color=PALETTE["null"], s=52, label="rand_matched null (F_rand)")
            ax2.axhline(0.0, color=PALETTE["null"], ls="--", lw=1.2, label="Zero spillover null (0.0)")
            ax2.set_xlabel("$\\mathrm{BPR}_{\\mathrm{bulk}}(0.90; 16)$")
            ax2.set_ylabel("Causal off-target spillover, $S_{\\mathrm{off}}$ (95% CI)")
            ax2.set_title("B. Static Privilege vs. Causal Spillover ($H_{\\mathrm{DECOUPLE}}$)")
            ax2.legend(frameon=False, fontsize=7.6, loc="best")
        else:
            # Single-model or no-BPR I3 fallback: direct F_cross vs F_rand matched null bar comparison
            ix = np.arange(len(paired), dtype=np.float64)
            w = 0.25
            for idx, (key, lo_k, hi_k, lbl, col) in enumerate(
                [
                    ("S_off", "S_off_lo", "S_off_hi", "S_off (cross / own)", PALETTE["moe"]),
                    ("F_cross", "F_cross_lo", "F_cross_hi", "F_cross (driver ablate)", PALETTE["dense"]),
                    ("F_rand", "F_rand_lo", "F_rand_hi", "F_rand (matched null)", "#888888"),
                ]
            ):
                vals = [p[key] for p in paired]
                yerrs = [_safe_yerr(p[key], p[lo_k], p[hi_k], log_scale=False) for p in paired]
                ax2.bar(
                    ix + (idx - 1) * w, vals, width=w * 0.9,
                    yerr=[[e[0] for e in yerrs], [e[1] for e in yerrs]],
                    capsize=2.5, color=col, alpha=0.88, label=lbl,
                )
            ax2.axhline(0.0, color=PALETTE["null"], ls="--", lw=1.2, label="Zero spillover null")
            ax2.set_xticks(ix)
            ax2.set_xticklabels([p["short"] for p in paired], rotation=15, ha="right")
            ax2.set_ylabel("Fractional off-target drop (95% CI)")
            ax2.set_title("B. Causal Spillover vs. Energy/Write-Matched Null (I3)")
            ax2.legend(frameon=False, fontsize=7.8, loc="best")

        med_soff = float(np.median([p["S_off"] for p in paired if _is_finite(p["S_off"])]))
        med_dsoff = float(np.median([p["dS_off"] for p in paired if _is_finite(p["dS_off"])]))
        title_parts.append(f"median causal spillover S_off={med_soff:.3f} (ΔS_off vs matched null={med_dsoff:+.3f})")

    fig.suptitle("; ".join(title_parts), fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.93))
    _add_footer(fig, verification)
    paths = _save_fig(fig, fig_dir / "fig3_probe_capture_and_spillover")
    plt.close(fig)
    return paths


def _make_fig4(
    plt: Any,
    sealed_eval: dict[str, Any] | None,
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 4: Blind predicted vs observed Gemma 4 (Model A identity plot & Model C PLE residuals)."""
    if not sealed_eval or sealed_eval.get("n_sealed_evaluated", 0) < 2:
        return None
    rows = sealed_eval["rows"]
    rel_rows = [r for r in rows if _is_finite(r.get("obs_rel_dnll_bpb_090")) and _is_finite(r.get("pred_A_rel_dnll_bpb_090"))]
    bpr_rows = [r for r in rows if _is_finite(r.get("obs_BPR_bulk_090")) and _is_finite(r.get("pred_C_BPR_bulk_090"))]
    if not rel_rows and not bpr_rows:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # Left: Predicted vs Observed RelΔNLL(0.90) with y = x identity line
    if rel_rows:
        xs = [r["pred_A_rel_dnll_bpb_090"] for r in rel_rows]
        ys = [r["obs_rel_dnll_bpb_090"] for r in rel_rows]
        lo = min(min(xs), min(ys)) * 0.85
        hi = max(max(xs), max(ys)) * 1.15
        ax1.plot([lo, hi], [lo, hi], "--", color=PALETTE["null"], lw=1.2, label="Identity null (Pred = Obs)")
        for r in rel_rows:
            col = PALETTE["ple"] if r["has_ple"] else (PALETTE["moe"] if r["is_moe"] else PALETTE["non_ple"])
            mk = "s" if r["has_ple"] else ("D" if r["is_moe"] else "o")
            lbl_tag = "PLE" if r["has_ple"] else ("MoE" if r["is_moe"] else "Non-PLE Dense")
            ax1.scatter(r["pred_A_rel_dnll_bpb_090"], r["obs_rel_dnll_bpb_090"], color=col, marker=mk, s=70, label=f"{r['model'].split('/')[-1]} ({lbl_tag})")
            ax1.annotate(r["model"].split("/")[-1], (r["pred_A_rel_dnll_bpb_090"], r["obs_rel_dnll_bpb_090"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
        oa = sealed_eval.get("model_A_oos") or {}
        ax1.text(
            0.05, 0.92,
            f"OOS $R^2_{{\\log}} = {_fmt(oa.get('r2_log'), 3)}$\nSpearman $\\rho = {_fmt(oa.get('spearman_rho'), 3)}$",
            transform=ax1.transAxes, va="top", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
        )
        ax1.set_xlabel("Blind Predicted $\\mathrm{Rel}\\Delta\\mathrm{NLL}_{\\mathrm{bpb}}(0.90)$ (Model A)")
        ax1.set_ylabel("Observed $\\mathrm{Rel}\\Delta\\mathrm{NLL}_{\\mathrm{bpb}}(0.90)$")
        ax1.set_title("A. Blind Cross-Family Scaling Prediction (Gemma 4)")
        ax1.legend(frameon=False, fontsize=7.6, loc="lower right")
    else:
        ax1.set_axis_off()

    # Right: BPR_bulk log-residuals (PLE vs Non-PLE, H_PLE_ABSORB)
    if bpr_rows:
        rx = np.arange(len(bpr_rows), dtype=np.float64)
        resids = [r["resid_C_log"] for r in bpr_rows]
        cols = [PALETTE["ple"] if r["has_ple"] else (PALETTE["moe"] if r["is_moe"] else PALETTE["non_ple"]) for r in bpr_rows]
        ax2.bar(rx, resids, width=0.52, color=cols, alpha=0.9)
        ax2.axhline(0.0, color=PALETTE["null"], ls="--", lw=1.2, label="Zero residual null (Obs = Pred)")
        for xi, rv, r in zip(rx, resids, bpr_rows):
            tag = "PLE" if r["has_ple"] else "no-PLE"
            va = "bottom" if rv >= 0 else "top"
            dy = 4 if rv >= 0 else -4
            ax2.annotate(f"{rv:+.2f} ({tag})", (xi, rv), textcoords="offset points", xytext=(0, dy), ha="center", va=va, fontsize=8)
        ax2.set_xticks(rx)
        ax2.set_xticklabels([r["model"].split("/")[-1] for r in bpr_rows], rotation=15, ha="right")
        ax2.set_ylabel("Log residual: $\\ln(\\mathrm{BPR}_{\\mathrm{bulk,obs}}) - \\ln(\\mathrm{BPR}_{\\mathrm{bulk,pred}})$")
        ax2.set_title("B. PLE vs. Non-PLE Residuals ($H_{\\mathrm{PLE\\_ABSORB}}$)")
        ax2.legend(frameon=False, fontsize=8, loc="best")
    else:
        ax2.set_axis_off()

    oa = sealed_eval.get("model_A_oos") or {}
    ple_v = (sealed_eval.get("H_PLE_ABSORB") or {}).get("verdict", "INCOMPLETE")
    title = (
        f"Sealed Gemma 4 blind prediction achieves OOS R²_log={_fmt(oa.get('r2_log'), 3)} "
        f"(ρ={_fmt(oa.get('spearman_rho'), 3)}); H_PLE_ABSORB is {ple_v}"
    )
    fig.suptitle(title, fontsize=10.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.93))
    _add_footer(fig, verification)
    paths = _save_fig(fig, fig_dir / "fig4_gemma4_blind_prediction")
    plt.close(fig)
    return paths


def _make_fig5(
    plt: Any,
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    fig_dir: Path,
) -> list[str] | None:
    """Fig 5: C6 Depth-Band Anti-Privilege U-Curve (Panel A) & Law 3 Radial-vs-Directional Flip (Panel B)."""
    depth_rows: list[dict[str, Any]] = []
    radial_rows: list[dict[str, Any]] = []

    for mname, rec in models.items():
        if not rec.get("verdict_pass", False):
            continue
        meta = rec["meta"]
        lm = rec.get("lm") or {}
        c6 = lm.get("c6") or {}
        if not c6:
            continue

        has_all_bands = all(
            _is_finite(c6.get(f"band_{b}_BPR_within")) or bool(c6.get(f"band_{b}_nat_improved"))
            for b in ("early", "mid", "late")
        )
        if has_all_bands:
            depth_rows.append(
                {
                    "model": mname,
                    "short": meta["short"],
                    "is_moe": bool(meta.get("is_moe", False)),
                    "d_tot": float(meta.get("d_tot") or 0.0),
                    "early": c6.get("band_early_BPR_within"),
                    "mid": c6.get("band_mid_BPR_within"),
                    "late": c6.get("band_late_BPR_within"),
                    "early_imp": bool(c6.get("band_early_nat_improved")),
                    "mid_imp": bool(c6.get("band_mid_nat_improved")),
                    "late_imp": bool(c6.get("band_late_nat_improved")),
                    "fpr_mid": c6.get("FPR_mid"),
                    "mid_lowest": c6.get("is_mid_strictly_lowest"),
                }
            )

        iso_r = c6.get("iso_vs_native_p0.9")
        svd_r = c6.get("svd_vs_native_p0.9")
        rem_r = c6.get("rand_em_vs_native_p0.9")
        if _is_finite(iso_r) or _is_finite(svd_r):
            radial_rows.append(
                {
                    "model": mname,
                    "short": meta["short"],
                    "is_moe": bool(meta.get("is_moe", False)),
                    "d_tot": float(meta.get("d_tot") or 0.0),
                    "iso": float(iso_r) if _is_finite(iso_r) else None,
                    "svd": float(svd_r) if _is_finite(svd_r) else None,
                    "rand_em": float(rem_r) if _is_finite(rem_r) else None,
                }
            )

    if not depth_rows and not radial_rows:
        return None

    # Sort radial rows: Dense ascending by d_tot, then MoE ascending by d_tot
    radial_rows.sort(key=lambda r: (1 if r["is_moe"] else 0, r["d_tot"], r["short"]))

    if depth_rows and radial_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    else:
        fig, ax_single = plt.subplots(1, 1, figsize=(6.8, 4.6))
        ax1 = ax_single if depth_rows else None
        ax2 = ax_single if radial_rows else None

    title_parts: list[str] = []

    # Panel A: U-shaped BPR_within across Early / Mid / Late depth bands + anti-privilege zone (<1.0)
    if ax1 is not None and depth_rows:
        bx = np.array([0.0, 1.0, 2.0])
        pos_bprs = [
            float(r[b])
            for r in depth_rows
            for b in ("early", "mid", "late")
            if not r[f"{b}_imp"] and _is_finite(r[b]) and float(r[b]) > 0.0
        ]
        y_cap = max(max(pos_bprs) * 1.65, 35.0) if pos_bprs else 35.0
        y_min_obs = min(pos_bprs) if pos_bprs else 0.5
        y_floor = min(0.25, max(y_min_obs * 0.65, 0.08))

        # Highlight anti-privilege zone (BPR < 1.0)
        ax1.axhspan(y_floor, 1.0, color=PALETTE["moe"], alpha=0.10, zorder=0, label="Anti-privilege zone (BPR < 1.0)")
        ax1.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.3, zorder=1, label="Basis-invariant null (BPR = 1.0)")

        dense_idx = 0
        moe_idx = 0
        dense_shades = ["#0072B2", "#56B4E9", "#1B4F72", "#2E86C1", "#2874A6", "#154360"]
        moe_shades = ["#D55E00", "#E69F00", "#CC79A7", "#A04000"]

        any_nat_imp = False
        for r in depth_rows:
            if r["is_moe"]:
                col = moe_shades[moe_idx % len(moe_shades)]
                moe_idx += 1
                style = "D-"
            else:
                col = dense_shades[dense_idx % len(dense_shades)]
                dense_idx += 1
                style = "o--"

            ys: list[float] = []
            imp_pts: list[int] = []
            for bi, b in enumerate(("early", "mid", "late")):
                if r[f"{b}_imp"]:
                    ys.append(y_cap)
                    imp_pts.append(bi)
                    any_nat_imp = True
                else:
                    ys.append(max(float(r[b]), y_floor * 1.05))

            lbl = f"{r['short']} (FPR={r['fpr_mid']:.2f})" if _is_finite(r["fpr_mid"]) else r["short"]
            ax1.plot(bx, ys, style, color=col, lw=1.8, ms=6.0, alpha=0.90, label=lbl, zorder=3)
            for bi in imp_pts:
                ax1.scatter(bx[bi], ys[bi], marker="^", color=col, s=75, edgecolor="#111111", lw=0.7, zorder=5)
                ax1.annotate("nat<0 (∞)", (bx[bi], ys[bi]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.2, color=col)

        ax1.set_yscale("log")
        headroom = 3.2 if len(depth_rows) > 5 else (1.85 if any_nat_imp else 1.45)
        ax1.set_ylim(y_floor, y_cap * headroom)
        ax1.set_xlim(-0.25, 2.25)
        ax1.set_xticks(bx)
        ax1.set_xticklabels(["Early (0-33%)", "Mid (33-67%)", "Late (67-100%)"])
        ax1.set_ylabel("Within-band $\\mathrm{BPR}_{\\mathrm{within}}(0.90)$ (log scale)")
        ax1.set_title("A. U-Shaped Depth Privilege & Middle-Layer Trough ($H_{\\mathrm{MID\\_ANTI}}$)")
        if len(depth_rows) > 5:
            ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=6.5, ncol=2, loc="upper center")
        else:
            ax1.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=7.3, loc="best")

        n_ml = sum(1 for r in depth_rows if r["mid_lowest"] is True)
        n_fpr = sum(1 for r in depth_rows if _is_finite(r["fpr_mid"]) and float(r["fpr_mid"]) < 0.50)
        title_parts.append(f"Mid band lowest on {n_ml}/{len(depth_rows)} PASS models (FPR_mid<0.5 on {n_fpr}/{len(depth_rows)})")

    # Panel B: Law 3 Radial-vs-Directional flip (isotropic_shrink / native and svd_within / native)
    if ax2 is not None and radial_rows:
        rx = np.arange(len(radial_rows), dtype=np.float64)
        w = 0.34
        iso_vals = [r["iso"] if r["iso"] is not None else np.nan for r in radial_rows]
        svd_vals = [r["svd"] if r["svd"] is not None else np.nan for r in radial_rows]
        rem_vals = [r["rand_em"] if r["rand_em"] is not None else np.nan for r in radial_rows]

        ax2.bar(rx - w / 2, iso_vals, width=w * 0.92, color=PALETTE["post_se"], alpha=0.90, label="isotropic_shrink / native")
        ax2.bar(rx + w / 2, svd_vals, width=w * 0.92, color=PALETTE["dense"], alpha=0.90, label="svd_within / native")
        if any(math.isfinite(v) for v in rem_vals):
            ax2.scatter(rx - w / 2, rem_vals, marker="x", color="#111111", s=42, lw=1.3, zorder=5, label="rand_energy_matched / native")

        for xi, iv, sv, rv in zip(rx, iso_vals, svd_vals, rem_vals):
            if math.isfinite(iv):
                top_iso = max(iv, rv) if math.isfinite(rv) else iv
                ax2.annotate(f"{iv:.2f}x", (xi - w / 2, top_iso), textcoords="offset points", xytext=(0, 4), ha="center", va="bottom", fontsize=7.0)
            if math.isfinite(sv):
                ax2.annotate(f"{sv:.2f}x", (xi + w / 2, sv), textcoords="offset points", xytext=(0, 3), ha="center", va="bottom", fontsize=7.0)

        # Separator between Dense and MoE if both groups exist
        n_dense = sum(1 for r in radial_rows if not r["is_moe"])
        n_moe = len(radial_rows) - n_dense
        if n_dense > 0 and n_moe > 0:
            ax2.axvline(n_dense - 0.5, color="#777777", ls=":", lw=1.2)
            ax2.text(n_dense - 0.65, 0.97, "Dense", transform=ax2.get_xaxis_transform(), ha="right", va="top", fontsize=7.8, color="#444444")
            ax2.text(n_dense - 0.35, 0.97, "MoE", transform=ax2.get_xaxis_transform(), ha="left", va="top", fontsize=7.8, color=PALETTE["moe"])

        ax2.axhline(1.0, color=PALETTE["null"], ls="--", lw=1.3, label="Native parity (1.0x)")
        ax2.axhline(0.75, color=PALETTE["post_se"], ls=":", lw=1.0, alpha=0.8, label="Narrow-dense iso threshold (0.75x)")
        ax2.axhline(1.50, color=PALETTE["moe"], ls=":", lw=1.0, alpha=0.8, label="MoE SVD threshold (1.50x)")

        max_bar = max([v for v in iso_vals + svd_vals + rem_vals if math.isfinite(v)] + [1.6])
        ax2.set_ylim(0.0, max_bar * 1.24)
        ax2.set_xticks(rx)
        ax2.set_xticklabels([r["short"] for r in radial_rows], rotation=18, ha="right")
        ax2.set_ylabel("Loss ratio vs. native_global(0.90), $\\Delta\\mathrm{NLL} / \\Delta\\mathrm{NLL}_{\\mathrm{nat}}$")
        ax2.set_title("B. Radial-vs-Directional Flip ($H_{\\mathrm{RADIAL\\_FLIP}}$)")
        ax2.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="#dddddd", fontsize=7.2, loc="upper left")

        iso_valid = [r["iso"] for r in radial_rows if r["iso"] is not None]
        svd_valid = [r["svd"] for r in radial_rows if r["svd"] is not None]
        if iso_valid or svd_valid:
            iso_s = f"iso/nat={min(iso_valid):.2f}–{max(iso_valid):.2f}x" if iso_valid else ""
            svd_s = f"svd/nat={min(svd_valid):.2f}–{max(svd_valid):.2f}x" if svd_valid else ""
            title_parts.append("; ".join(x for x in (iso_s, svd_s) if x))

    fig.suptitle(" | ".join(title_parts) if title_parts else "C6 Depth-Band Privilege & Radial-vs-Directional Controls", fontsize=10.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.93))
    _add_footer(fig, verification, extra="C6: H_MID_ANTI & H_RADIAL_FLIP (p=0.90)")
    paths = _save_fig(fig, fig_dir / "fig5_depth_and_radial")
    plt.close(fig)
    return paths


def generate_figures(
    models: dict[str, dict[str, Any]],
    verification: dict[str, Any],
    sealed_eval: dict[str, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    from studies.scaleregime.make_all_figures import (
        _apply_pub_style,
        plot_fig1,
        plot_fig2,
        plot_fig3,
        plot_fig4,
        plot_fig5,
    )

    plt = _configure_matplotlib()
    _apply_pub_style(plt)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"generated": {}, "skipped": {}}

    specs = [
        ("fig1_sparsity_bpr_ladder", lambda: plot_fig1(plt, models, verification, fig_dir), "needs >=1 usable LM model with RelΔNLL(0.90) & BPR"),
        ("fig2_moe_factorization_and_within_layer", lambda: plot_fig2(plt, models, verification, fig_dir), "needs MoE factorization, C3 parallel, or depth-band data"),
        ("fig3_probe_capture_and_spillover", lambda: plot_fig3(plt, models, verification, fig_dir), "needs I2 probe and/or I3 causal spillover data"),
        ("fig4_gemma4_blind_prediction", lambda: plot_fig4(plt, sealed_eval, verification, fig_dir), "needs sealed Gemma 4 observations + C4 predictions (--eval-sealed)"),
        ("fig5_depth_and_radial", lambda: plot_fig5(plt, models, verification, fig_dir), "needs >=1 usable LM model with depth-band or radial/SVD controls"),
    ]
    for name, fn, reason in specs:
        paths = fn()
        if paths:
            report["generated"][name] = paths
        else:
            report["skipped"][name] = reason
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SCALEREGIME analysis, sample audit, C4 blind scaling-law fitter, and publication figures."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Result directories (or metrics.json paths); recursively discovers metrics.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="Output directory for summary.json, prediction_grid.md, c4_predictions.json, and figures/.",
    )
    parser.add_argument(
        "--audit-samples",
        action="store_true",
        help="Strictly verify samples/*.jsonl (\\n-only split) and print 2 readable samples per spotlight arm.",
    )
    parser.add_argument(
        "--fit-c4",
        action="store_true",
        help="Fit C4 scaling-law models strictly on discovery models (refusing any gemma-4) and save c4_predictions.json.",
    )
    parser.add_argument(
        "--eval-sealed",
        action="store_true",
        help="Evaluate sealed Gemma 4 out-of-sample R^2, Spearman rho, and H_PLE_ABSORB sign test.",
    )
    parser.add_argument(
        "--c4-predictions",
        type=str,
        default=None,
        help="Optional path to committed c4_predictions.json for --eval-sealed / Fig 4.",
    )
    parser.add_argument(
        "--include-base-in-c4",
        action="store_true",
        help="Optional sensitivity: include -Base control models in C4 discovery fit.",
    )
    parser.add_argument(
        "--allow-synthetic-c4",
        action="store_true",
        help="Allow synthetic_* smoke models in --fit-c4 for offline pipeline testing ONLY.",
    )
    parser.add_argument(
        "--make-figures",
        action="store_true",
        help="Generate publication PNG + PDF figures (gracefully skipping figures whose wave data is absent).",
    )
    parser.add_argument(
        "--allow-void",
        action="store_true",
        help="Do not exit non-zero if a run has verdict != PASS (VOID runs remain excluded from C4 & figures).",
    )
    parser.add_argument(
        "--allow-manifest-mismatch",
        action="store_true",
        help="Do not exit non-zero if LM/I2 runs have differing manifest_sha256 values.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover and verify runs
    run_dirs = discover_run_dirs(args.inputs)
    runs, verification = load_and_verify_runs(
        run_dirs,
        allow_void=args.allow_void,
        allow_manifest_mismatch=args.allow_manifest_mismatch,
    )
    models = consolidate_models(runs)
    c6_summary = evaluate_c6_summary(models)

    # 2. Optional Sample Audit
    sample_audit: dict[str, Any] | None = None
    if args.audit_samples:
        sample_audit = audit_samples(runs)
        for line in sample_audit["printable_lines"]:
            print(line)
        if not sample_audit["all_passed"]:
            print("[SAMPLE AUDIT] WARNING/ERROR: One or more runs failed strict sample checks!", file=sys.stderr)

    # 3. Optional C4 Blind Scaling-Law Fitter & Sealed Evaluation
    c4_preds: dict[str, Any] | None = None
    if args.fit_c4:
        c4_preds = fit_c4_scaling_laws(
            models,
            include_base=args.include_base_in_c4,
            allow_synthetic=args.allow_synthetic_c4,
        )
        if c4_preds.get("refused_sealed_models"):
            print(
                f"[C4 BLIND GUARD] Hard-blocked sealed Gemma 4 model(s) from fit: "
                f"{c4_preds['refused_sealed_models']}",
                file=sys.stderr,
            )
        c4_path = out_dir / "c4_predictions.json"
        write_json(c4_path, c4_preds)
        print(f"[C4] Wrote blind Gemma 4 predictions to {c4_path}")
        print("")
        print(format_c4_spec_markdown(c4_preds))
        print("")
    elif args.c4_predictions:
        c4_preds = read_json(Path(args.c4_predictions))

    sealed_eval: dict[str, Any] | None = None
    if args.eval_sealed:
        if c4_preds is None:
            raise ValueError("--eval-sealed requires either --fit-c4 or --c4-predictions <path>")
        sealed_eval = evaluate_sealed_gemma4(models, c4_preds)
        eval_path = out_dir / "c4_sealed_eval.json"
        write_json(eval_path, sealed_eval)
        print(f"[C4 SEALED EVAL] Wrote sealed evaluation to {eval_path}")

    # 4. Optional Publication Figures
    fig_report: dict[str, Any] | None = None
    if args.make_figures:
        fig_report = generate_figures(models, verification, sealed_eval, out_dir)
        print(
            f"[FIGURES] Generated: {sorted(fig_report['generated'].keys())} | "
            f"Skipped: {sorted(fig_report['skipped'].keys())}"
        )

    # 5. Summary JSON, Prediction Grid Markdown, & Terminal Table
    summary_payload = {
        "git_sha": get_git_sha(),
        "verification": verification,
        "models": models,
        "c6_summary": c6_summary,
        "sample_audit": (
            {k: v for k, v in sample_audit.items() if k != "printable_lines"}
            if sample_audit is not None
            else None
        ),
        "c4_predictions": c4_preds,
        "sealed_eval": sealed_eval,
        "figures": fig_report,
    }
    summary_path = out_dir / "summary.json"
    grid_path = out_dir / "prediction_grid.md"
    write_json(summary_path, summary_payload)
    grid_md = build_prediction_grid_md(
        models,
        verification,
        c4_preds=c4_preds,
        sealed_eval=sealed_eval,
        c6_summary=c6_summary,
    )
    with open(grid_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(grid_md)

    print_terminal_summary(
        models,
        verification,
        c4_preds=c4_preds,
        sealed_eval=sealed_eval,
        c6_summary=c6_summary,
    )
    print(f"[DONE] summary={summary_path} grid={grid_path}")

    if sample_audit is not None and not sample_audit["all_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
