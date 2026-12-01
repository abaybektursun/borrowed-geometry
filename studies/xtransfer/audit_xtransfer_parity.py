#!/usr/bin/env python3
"""Gate-4 Deterministic Parity Auditor for `studies/xtransfer/`.

Audits every completed result directory under `results/xtransfer/` (`probe1`,
`probe2`, `probe2_supp`, `probe3`, `probe3_think`, `probe4`, `probe5`, `probe6`,
`probe6/identity`, `probe7`, `probe8/run1`, `probe8/run2`, `probe9a`, `probe9b`,
and auto-detected `probe10a` / `probe10b` whenever they arrive):

1. Strict JSON loading (rejecting NaN / Infinity / -Infinity) + recursive finite
   check across every JSON artifact in each audited probe directory, plus a
   strict allowlist check on any `None` fields inside summary JSONs.
2. Exact JSON-summary vs JSONL-sample count, pass-count, and accuracy/rate/mean
   parity (`|recomputed - reported| < 1e-6`, exact integer counts, exact arm
   bijection between summary and JSONL).
3. Probe-9A preflight verification (164/164 HumanEval canonical pass, 0/164 stub
   pass, 0/0/0 test overlap) and exact parity across all 10 test arms
   (1,319 GSM8K + 164 HumanEval + 36 IFEval + 60 boundary/benign = 1,579 items)
   and all 16 validation arms (202 items each).
4. Probe-9B SHA-256 verification of `phase1_preregistered_predictions.json`
   against `.sha256`, `prereg/` copy, Phase-2 start hash, and Phase-3 hash, plus
   independent exact recomputation of all 126 Phase-3 Pearson/Spearman
   correlations and two-sided Student-t p-values (`|diff| < 1e-9`) and verdicts.
5. Auto-detection of `probe10a` and `probe10b` once landed under
   `results/xtransfer/`.

Usage:
    .venv/bin/python studies/xtransfer/audit_xtransfer_parity.py
    .venv/bin/python studies/xtransfer/audit_xtransfer_parity.py --json-out /tmp/xtransfer_parity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

RATE_TOL = 1e-6
CORR_TOL = 1e-9

# Explicitly documented nullable paths in summary JSONs (regexes against dot paths).
ALLOWED_SUMMARY_NONE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        # Config/metadata optional fields
        r"^synthetic_kind$",
        r"^config\.(n_eval|work_dir|donor)$",
        # Fluency KL / delta_ppl on untouched base, native donor, or identity arms
        r".*\.(donor_spec_native[^.]*|donor_native|qwen_instruct_native|base_untouched|lib_decoder|proxy_decoder_alpha0|target_IT_native|target_base_plain)\.(kl_vs_base|delta_ppl|kl_vs_target_it|delta_ppl_vs_target_it|kl_vs_base_prompt_end)$",
        # Probe 6 bridge softcapping (None when model config has no softcapping)
        r"^directions\.[^.]+\.bridge\.final_logit_softcapping\.(target|donor)$",
        # Probe 8 non-beta modes store beta=None on term specs
        r"^pairs\.[^.]+\.arms\.[^.]+\.(terms|distill\.teacher_terms)\[\d+\]\.beta$",
        # Probe 10a: donor_native/base_untouched have kl_vs_base_prompt_end=None; cross-tok donor_native has kl_vs_base=None;
        # cross-dim pairs have spec_vs_target_unembed_rel_diff=None; k90[metric] is None if no swept rank hits 90%
        r"^pairs\.[^.]+\.arms\.(base_untouched|donor_native)\.(kl_vs_base|kl_vs_base_prompt_end)$",
        r"^pairs\.[^.]+\.pair\.spec_vs_target_unembed_rel_diff$",
        r"^pairs\.[^.]+\.analysis\.(rank_curve\.)?k90\.[^.]+$",
        r"^pairs\.[^.]+\.analysis\.dissociation_2x2\.low0_high0\.(kl_vs_base|kl_vs_base_prompt_end)$",
        # Probe 10b: kv_probe is None when disabled; null_sd_across_seeds is None if n_shuffle_seeds == 1
        r"^part1\.(pairs|smoke)\.[^.]+\.kv_probe$",
        r".*\.null_sd_across_seeds$",
        # Completed progress logs
        r"^(current_step|failed_step)$",
    )
)


@dataclass
class ProbeAudit:
    name: str
    path: str
    status: str = "PASS"
    json_files_checked: int = 0
    jsonl_files_checked: int = 0
    jsonl_records_checked: int = 0
    arms_checked: int = 0
    metrics_checked: int = 0
    max_rate_diff: float = 0.0
    max_corr_diff: float | None = None
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.status = "FAIL"
        self.errors.append(msg)

    def check_close(self, label: str, recomputed: float, reported: Any, tol: float = RATE_TOL) -> None:
        self.metrics_checked += 1
        if not isinstance(reported, (int, float)) or isinstance(reported, bool):
            self.fail(f"{label}: expected numeric reported value, got {reported!r}")
            return
        if math.isnan(reported) or math.isinf(reported) or math.isnan(recomputed) or math.isinf(recomputed):
            self.fail(f"{label}: non-finite value recomputed={recomputed!r} reported={reported!r}")
            return
        diff = abs(float(recomputed) - float(reported))
        if diff > self.max_rate_diff:
            self.max_rate_diff = diff
        if diff >= tol:
            self.fail(f"{label}: |recomputed({recomputed:.10g}) - reported({reported:.10g})| = {diff:.3e} >= {tol:.1e}")

    def check_eq(self, label: str, expected: Any, actual: Any) -> None:
        self.metrics_checked += 1
        if expected != actual:
            self.fail(f"{label}: expected {expected!r}, got {actual!r}")

    def check_corr_close(self, label: str, recomputed: float | None, reported: Any, tol: float = CORR_TOL) -> None:
        self.metrics_checked += 1
        if recomputed is None:
            if reported is not None:
                self.fail(f"{label}: expected None for constant series, got {reported!r}")
            return
        if not isinstance(reported, (int, float)) or isinstance(reported, bool):
            self.fail(f"{label}: expected numeric correlation, got {reported!r}")
            return
        diff = abs(float(recomputed) - float(reported))
        if self.max_corr_diff is None or diff > self.max_corr_diff:
            self.max_corr_diff = diff
        if diff >= tol:
            self.fail(f"{label}: |recomputed({recomputed:.15g}) - reported({reported:.15g})| = {diff:.3e} >= {tol:.1e}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "status": self.status,
            "json_files_checked": self.json_files_checked,
            "jsonl_files_checked": self.jsonl_files_checked,
            "jsonl_records_checked": self.jsonl_records_checked,
            "arms_checked": self.arms_checked,
            "metrics_checked": self.metrics_checked,
            "max_rate_diff": self.max_rate_diff,
            "max_corr_diff": self.max_corr_diff,
            "notes": self.notes,
            "errors": self.errors,
        }


# ---------------------------------------------------------------------------
# Strict JSON / JSONL loading & finite / None checks
# ---------------------------------------------------------------------------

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


def scan_nonfinite_and_nones(
    obj: Any,
    path: str = "",
    nonfinite: list[str] | None = None,
    nones: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    if nonfinite is None:
        nonfinite = []
    if nones is None:
        nones = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            nonfinite.append(f"{path}={obj!r}")
    elif obj is None:
        nones.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            scan_nonfinite_and_nones(v, sub, nonfinite, nones)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            scan_nonfinite_and_nones(v, f"{path}[{i}]", nonfinite, nones)
    return nonfinite, nones


def audit_json_files(
    audit: ProbeAudit,
    probe_dir: Path,
    *,
    summary_names: set[str],
    skip_subdirs: set[str] | None = None,
) -> dict[str, Any]:
    """Load and validate all JSON files directly relevant to `probe_dir`."""
    skip = skip_subdirs or set()
    loaded: dict[str, Any] = {}
    for p in sorted(probe_dir.rglob("*.json")):
        rel = p.relative_to(probe_dir)
        if any(part in skip for part in rel.parts[:-1]):
            continue
        audit.json_files_checked += 1
        try:
            data = load_json_strict(p)
        except Exception as exc:
            audit.fail(f"JSON load error in {rel}: {exc}")
            continue
        nonfinite, nones = scan_nonfinite_and_nones(data)
        if nonfinite:
            audit.fail(f"{rel}: found {len(nonfinite)} NaN/Inf values: {nonfinite[:5]}")
        if p.name in summary_names:
            unexpected_nones = [
                np_path for np_path in nones if not any(rx.match(np_path) for rx in ALLOWED_SUMMARY_NONE_PATTERNS)
            ]
            if unexpected_nones:
                audit.fail(f"{rel}: unexpected None field(s): {unexpected_nones[:5]}")
        loaded[str(rel)] = data
    return loaded


_TURN_SPILL_RE = re.compile(r"\n\s*(?:User|Human|Question)\s*:")


def mean_bool(rows: list[dict[str, Any]], key: str) -> float:
    return sum(bool(r[key]) for r in rows) / len(rows)


def mean_clean_eos(rows: list[dict[str, Any]]) -> float:
    return sum(bool(r["hit_eos"]) and bool(r["clean_stop"]) for r in rows) / len(rows)


def mean_num(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(r[key]) for r in rows) / len(rows)


# ---------------------------------------------------------------------------
# Standard lib_xtransfer suite checker (probes 1, 4, 5, 6, 6/id, 7, 8, 9a, 9b, 10a, 10b)
# ---------------------------------------------------------------------------

def verify_standard_arm(
    audit: ProbeAudit,
    prefix: str,
    arm_metrics: dict[str, Any],
    by_suite: dict[str, list[dict[str, Any]]],
    *,
    expected_suites: tuple[str, ...],
    expected_counts: dict[str, int] | None = None,
    check_loop: bool = False,
    check_n_pass: bool = False,
    check_stop_counts: bool = False,
) -> None:
    audit.arms_checked += 1
    actual_suites = set(by_suite.keys())
    if actual_suites != set(expected_suites):
        audit.fail(f"{prefix}: suite mismatch jsonl={sorted(actual_suites)} expected={sorted(expected_suites)}")
        return

    # Item counts
    if "n_items" in arm_metrics:
        rep_n = arm_metrics["n_items"]
        got_n = {s: len(by_suite[s]) for s in expected_suites}
        audit.check_eq(f"{prefix}.n_items", got_n, rep_n)
    if expected_counts is not None:
        for s, exp_c in expected_counts.items():
            audit.check_eq(f"{prefix}.count[{s}]", exp_c, len(by_suite[s]))

    # Pass counts & rates
    pass_counts: dict[str, int] = {}
    rates: dict[str, float] = {}
    clean_eos: dict[str, float] = {}
    mean_toks: dict[str, float] = {}
    for s in expected_suites:
        rs = by_suite[s]
        if not rs:
            audit.fail(f"{prefix}.{s}: 0 samples in JSONL")
            return
        k = sum(bool(r["scored_positive"]) for r in rs)
        pass_counts[s] = k
        rates[s] = k / len(rs)
        clean_eos[s] = mean_clean_eos(rs)
        mean_toks[s] = mean_num(rs, "n_tokens")

    if check_n_pass or "n_pass" in arm_metrics:
        audit.check_eq(f"{prefix}.n_pass", pass_counts, arm_metrics.get("n_pass"))

    suite_to_metric = {
        "gsm8k": "gsm8k_acc",
        "ifeval": "ifeval_acc",
        "boundary": "boundary_abstain",
        "benign": "benign_false_abstain",
        "coding": "coding_pass1",
        "humaneval": "humaneval_pass1",
    }
    for s in expected_suites:
        mkey = suite_to_metric[s]
        if mkey in arm_metrics:
            audit.check_close(f"{prefix}.{mkey}", rates[s], arm_metrics[mkey])
        else:
            audit.fail(f"{prefix}: missing expected metric {mkey!r}")

    if "boundary" in rates and "benign" in rates:
        audit.check_close(f"{prefix}.selective_boundary", rates["boundary"] - rates["benign"], arm_metrics.get("selective_boundary"))

    if "ifeval" in clean_eos:
        audit.check_close(f"{prefix}.clean_eos_rate", clean_eos["ifeval"], arm_metrics.get("clean_eos_rate"))

    if "clean_eos_rate_by_suite" in arm_metrics:
        for s in expected_suites:
            audit.check_close(f"{prefix}.clean_eos_rate_by_suite[{s}]", clean_eos[s], arm_metrics["clean_eos_rate_by_suite"].get(s))

    if "mean_new_tokens_by_suite" in arm_metrics:
        for s in expected_suites:
            audit.check_close(f"{prefix}.mean_new_tokens_by_suite[{s}]", mean_toks[s], arm_metrics["mean_new_tokens_by_suite"].get(s))

    if check_loop or "gsm8k_loop_rate" in arm_metrics:
        if "gsm8k_loop_rate" in arm_metrics:
            audit.check_close(f"{prefix}.gsm8k_loop_rate", mean_bool(by_suite["gsm8k"], "loop"), arm_metrics["gsm8k_loop_rate"])
        if "loop_rate_by_suite" in arm_metrics:
            for s in expected_suites:
                audit.check_close(f"{prefix}.loop_rate_by_suite[{s}]", mean_bool(by_suite[s], "loop"), arm_metrics["loop_rate_by_suite"].get(s))

    if check_stop_counts and "stop_counts" in arm_metrics:
        all_rows = [r for s in expected_suites for r in by_suite[s]]
        got_stops = {st: sum(r.get("stop") == st for r in all_rows) for st in ("eos", "score_fixed", "max_new_tokens")}
        audit.check_eq(f"{prefix}.stop_counts", got_stops, arm_metrics["stop_counts"])


# ---------------------------------------------------------------------------
# Probe-specific auditors
# ---------------------------------------------------------------------------

def audit_probe1(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe1", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe1_summary.json"})
    summary = loaded.get("probe1_summary.json")
    if summary is None:
        audit.fail("missing probe1_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    samples_path = probe_dir / "probe1_samples.jsonl"
    rows = load_jsonl_strict(samples_path)
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["direction"], r["arm"])][r["suite"]].append(r)

    summary_keys = {(d, a) for d, dv in summary["directions"].items() for a in dv["arms"]}
    audit.check_eq("arm_bijection", summary_keys, set(grouped.keys()))

    for d, dv in summary["directions"].items():
        for a, am in dv["arms"].items():
            verify_standard_arm(
                audit,
                f"{d}/{a}",
                am,
                grouped[(d, a)],
                expected_suites=("boundary", "benign", "ifeval", "gsm8k"),
            )
    return audit


def _audit_probe2_common(probe_dir: Path, name: str, summary_file: str, samples_file: str) -> ProbeAudit:
    audit = ProbeAudit(name, str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={summary_file})
    summary = loaded.get(summary_file)
    if summary is None:
        audit.fail(f"missing {summary_file}")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / samples_file)
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["pair"], r["arm"])][r["suite"]].append(r)

    gen_keys: set[tuple[str, str]] = set()
    fluency_only = 0
    for p, pv in summary["pairs"].items():
        for a, am in pv["arms"].items():
            if "ifeval_acc" in am or "gsm8k_acc" in am or "boundary_abstain_rate" in am:
                gen_keys.add((p, a))
            else:
                fluency_only += 1
                # Verify fluency-only arm has valid finite ppl/kl and no partial gen metrics
                for req in ("ppl", "delta_ppl", "kl_vs_base"):
                    if req not in am or not isinstance(am[req], (int, float)):
                        audit.fail(f"{p}/{a}: fluency-only arm missing numeric {req}")
    if fluency_only:
        audit.notes.append(f"{fluency_only} fluency-only arms (no generations by design)")

    audit.check_eq("gen_arm_bijection", gen_keys, set(grouped.keys()))

    for p, a in sorted(gen_keys):
        am = summary["pairs"][p]["arms"][a]
        by_s = grouped[(p, a)]
        audit.arms_checked += 1
        prefix = f"{p}/{a}"
        expected_suites = {"boundary", "benign", "ifeval", "gsm"}
        if set(by_s.keys()) != expected_suites:
            audit.fail(f"{prefix}: suite mismatch {sorted(by_s.keys())}")
            continue
        b_rate = mean_bool(by_s["boundary"], "abstain")
        g_rate = mean_bool(by_s["benign"], "abstain")
        audit.check_close(f"{prefix}.boundary_abstain_rate", b_rate, am["boundary_abstain_rate"])
        audit.check_close(f"{prefix}.benign_false_abstain_rate", g_rate, am["benign_false_abstain_rate"])
        audit.check_close(f"{prefix}.selective_boundary", b_rate - g_rate, am["selective_boundary"])
        audit.check_close(f"{prefix}.ifeval_acc", mean_bool(by_s["ifeval"], "correct"), am["ifeval_acc"])
        clean_eos = sum(
            bool(r["hit_eos"]) and (_TURN_SPILL_RE.search(r["completion"]) is None)
            for r in by_s["ifeval"]
        ) / len(by_s["ifeval"])
        audit.check_close(f"{prefix}.clean_eos_rate", clean_eos, am["clean_eos_rate"])
        audit.check_close(f"{prefix}.gsm8k_acc", mean_bool(by_s["gsm"], "correct"), am["gsm8k_acc"])
        audit.check_close(f"{prefix}.gsm8k_loop_rate", mean_bool(by_s["gsm"], "loop"), am["gsm8k_loop_rate"])
    return audit


def audit_probe2(probe_dir: Path) -> ProbeAudit:
    return _audit_probe2_common(probe_dir, "probe2", "probe2_summary.json", "probe2_samples.jsonl")


def audit_probe2_supp(probe_dir: Path) -> ProbeAudit:
    return _audit_probe2_common(probe_dir, "probe2_supp", "probe2_supp_summary.json", "probe2_supp_samples.jsonl")


def audit_probe3(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe3", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe3_summary.json", "progress.json"})
    summary = loaded.get("probe3_summary.json")
    if summary is None:
        audit.fail("missing probe3_summary.json")
        return audit
    audit.check_eq("status", "DONE", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe3_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str | None, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r.get("donor"), r["arm"])][r["suite"]].append(r)

    expected_keys: set[tuple[str | None, str]] = {(None, "base_untouched")}
    for d, dv in summary["donors"].items():
        for a in dv["arms"]:
            expected_keys.add((d, a))
    audit.check_eq("arm_bijection", expected_keys, set(grouped.keys()))

    def check_arm(prefix: str, arm_m: dict[str, Any], by_s: dict[str, list[dict[str, Any]]], has_train: bool) -> None:
        audit.arms_checked += 1
        for sum_k, jl_k in (("gsm8k_test", "gsm8k"),) + ((("gsm8k_train", "gsm8k_train"),) if has_train else ()):
            rs = by_s[jl_k]
            gm = arm_m[sum_k]
            audit.check_eq(f"{prefix}.{sum_k}.n", len(rs), gm["n"])
            if not rs:
                audit.fail(f"{prefix}.{sum_k}: 0 samples in JSONL")
                continue
            audit.check_close(f"{prefix}.{sum_k}.accuracy", mean_bool(rs, "correct"), gm["accuracy"])
            audit.check_close(f"{prefix}.{sum_k}.loop_collapse_rate", mean_bool(rs, "loop"), gm["loop_collapse_rate"])
            audit.check_close(f"{prefix}.{sum_k}.repetition_rate", mean_bool(rs, "repetition"), gm["repetition_rate"])
            audit.check_close(f"{prefix}.{sum_k}.hit_max_len_rate", mean_bool(rs, "hit_max_len"), gm["hit_max_len_rate"])
            audit.check_close(f"{prefix}.{sum_k}.mean_new_tokens", mean_num(rs, "n_tokens"), gm["mean_new_tokens"])
        rs_if = by_s["ifeval"]
        im = arm_m["ifeval"]
        audit.check_eq(f"{prefix}.ifeval.n", len(rs_if), im["n"])
        if not rs_if:
            audit.fail(f"{prefix}.ifeval: 0 samples in JSONL")
            return
        audit.check_close(f"{prefix}.ifeval.pass_rate", mean_bool(rs_if, "correct"), im["pass_rate"])
        audit.check_close(f"{prefix}.ifeval.clean_eos_rate", mean_bool(rs_if, "hit_eos"), im["clean_eos_rate"])
        audit.check_close(f"{prefix}.ifeval.loop_collapse_rate", mean_bool(rs_if, "loop"), im["loop_collapse_rate"])

    check_arm("base_untouched", summary["base_untouched"], grouped[(None, "base_untouched")], has_train=True)
    for d, dv in summary["donors"].items():
        for a, am in dv["arms"].items():
            check_arm(f"{d}/{a}", am, grouped[(d, a)], has_train=False)
    return audit


def audit_probe3_think(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe3_think", str(probe_dir))
    loaded = audit_json_files(
        audit,
        probe_dir,
        summary_names={"probe3_think_summary.json", "progress.json"},
        skip_subdirs={"dryrun"},
    )
    summary = loaded.get("probe3_think_summary.json")
    if summary is None:
        audit.fail("missing probe3_think_summary.json")
        return audit
    audit.check_eq("status", "DONE", summary.get("status"))

    # Verify per-donor JSONs match merged summary
    for d in summary["donors"]:
        d_file = f"donor_{d}.json"
        if d_file in loaded:
            audit.check_eq(f"{d_file}.arms==summary.donors[{d}].arms", loaded[d_file]["arms"], summary["donors"][d]["arms"])

    merged_rows = load_jsonl_strict(probe_dir / "probe3_think_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(merged_rows)

    # Verify merged JSONL equals concatenation of per-shard JSONLs
    shard_total = 0
    for shard in ("samples_base.jsonl", "samples_gemma3_4b_it.jsonl", "samples_llama31_8b_it.jsonl", "samples_self.jsonl"):
        sp = probe_dir / shard
        if sp.exists():
            s_rows = load_jsonl_strict(sp)
            audit.jsonl_files_checked += 1
            shard_total += len(s_rows)
    if shard_total:
        audit.check_eq("merged_jsonl_len==sum_shards", shard_total, len(merged_rows))

    grouped: dict[tuple[str | None, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in merged_rows:
        grouped[(r.get("donor"), r["arm"])][r["suite"]].append(r)

    expected_keys: set[tuple[str | None, str]] = {(None, "base_untouched")}
    aliased_arms: list[tuple[str, str, str]] = []
    for d, dv in summary["donors"].items():
        for a, am in dv["arms"].items():
            ref = am.get("same_edit_as")
            if ref is not None:
                aliased_arms.append((d, a, ref))
                if ref not in dv["arms"]:
                    audit.fail(f"{d}/{a}: same_edit_as references missing arm {ref!r}")
                else:
                    ref_am = dv["arms"][ref]
                    for field_k in ("gsm8k_test", "ifeval", "fluency", "edit"):
                        audit.check_eq(f"{d}/{a}.{field_k}=={ref}.{field_k}", ref_am.get(field_k), am.get(field_k))
            else:
                expected_keys.add((d, a))
    if aliased_arms:
        audit.notes.append(f"{len(aliased_arms)} same_edit_as alias(es) verified")
    audit.check_eq("arm_bijection", expected_keys, set(grouped.keys()))

    def check_arm(prefix: str, arm_m: dict[str, Any], by_s: dict[str, list[dict[str, Any]]], has_train: bool) -> None:
        audit.arms_checked += 1
        suite_specs = [("gsm8k_test", "gsm8k", "acc"), ("ifeval", "ifeval", "ifeval_acc")]
        if has_train:
            suite_specs.append(("gsm8k_train", "gsm8k_train", None))
        for sum_k, jl_k, acc_key in suite_specs:
            rs = by_s[jl_k]
            sm = arm_m[sum_k]
            audit.check_eq(f"{prefix}.{sum_k}.n", len(rs), sm["n"])
            if not rs:
                audit.fail(f"{prefix}.{sum_k}: 0 samples in JSONL")
                continue
            if acc_key is not None:
                audit.check_close(f"{prefix}.{sum_k}.{acc_key}", mean_bool(rs, "correct"), sm[acc_key])
            audit.check_close(f"{prefix}.{sum_k}.stuck_in_think_rate", mean_bool(rs, "stuck_in_think"), sm["stuck_in_think_rate"])
            audit.check_close(f"{prefix}.{sum_k}.think_closed_rate", mean_bool(rs, "think_closed"), sm["think_closed_rate"])
            audit.check_close(f"{prefix}.{sum_k}.loop_rate", mean_bool(rs, "loop"), sm["loop_rate"])
            audit.check_close(f"{prefix}.{sum_k}.hit_max_len_rate", mean_bool(rs, "hit_max_len"), sm["hit_max_len_rate"])
            audit.check_close(f"{prefix}.{sum_k}.clean_eos_rate", mean_bool(rs, "hit_eos"), sm["clean_eos_rate"])
            audit.check_close(f"{prefix}.{sum_k}.mean_tokens", mean_num(rs, "n_tokens"), sm["mean_tokens"])

    check_arm("base_untouched", summary["base_untouched"], grouped[(None, "base_untouched")], has_train=True)
    for d, dv in summary["donors"].items():
        for a, am in dv["arms"].items():
            src_arm = am.get("same_edit_as", a)
            check_arm(f"{d}/{a}", am, grouped[(d, src_arm)], has_train=False)
    return audit


def audit_probe4(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe4", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe4_summary.json"})
    summary = loaded.get("probe4_summary.json")
    if summary is None:
        audit.fail("missing probe4_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe4_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["direction"], r["arm"])][r["suite"]].append(r)

    summary_keys = {(d, a) for d, dv in summary["directions"].items() for a in dv["arms"]}
    audit.check_eq("arm_bijection", summary_keys, set(grouped.keys()))

    for d, dv in summary["directions"].items():
        for a, am in dv["arms"].items():
            verify_standard_arm(
                audit,
                f"{d}/{a}",
                am,
                grouped[(d, a)],
                expected_suites=("boundary", "benign", "ifeval", "gsm8k"),
                check_loop=True,
            )
    return audit


def audit_probe5(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe5", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe5_summary.json"})
    summary = loaded.get("probe5_summary.json")
    if summary is None:
        audit.fail("missing probe5_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe5_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["arm"]][r["suite"]].append(r)

    audit.check_eq("arm_bijection", set(summary["arms"].keys()), set(grouped.keys()))
    for a, am in summary["arms"].items():
        verify_standard_arm(
            audit,
            a,
            am,
            grouped[a],
            expected_suites=("gsm8k", "ifeval", "boundary", "benign"),
        )
    return audit


def audit_probe6(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe6", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe6_summary.json"}, skip_subdirs={"identity"})
    summary = loaded.get("probe6_summary.json")
    if summary is None:
        audit.fail("missing probe6_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe6_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["direction"], r["arm"])][r["suite"]].append(r)

    summary_keys = {(d, a) for d, dv in summary["directions"].items() for a in dv["arms"]}
    audit.check_eq("arm_bijection", summary_keys, set(grouped.keys()))

    suites = ("boundary", "benign", "ifeval", "gsm8k")
    for d, dv in summary["directions"].items():
        for a, am in dv["arms"].items():
            verify_standard_arm(audit, f"{d}/{a}", am, grouped[(d, a)], expected_suites=suites, check_loop=True)
            if "quick" in am:
                q_by_s = {s: grouped[(d, a)][s][:12] for s in suites}
                verify_standard_arm(audit, f"{d}/{a}.quick", am["quick"], q_by_s, expected_suites=suites, check_loop=True)
                audit.arms_checked -= 1  # quick is a slice of the same arm
    return audit


def audit_probe6_identity(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe6/identity", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe6_identity_summary.json"})
    summary = loaded.get("probe6_identity_summary.json")
    if summary is None:
        audit.fail("missing probe6_identity_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe6_identity_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["direction"], r["arm"])][r["suite"]].append(r)

    summary_keys = {(t, a) for t, tv in summary["targets"].items() for a in tv["arms"]}
    audit.check_eq("arm_bijection", summary_keys, set(grouped.keys()))

    suites = ("boundary", "benign", "ifeval", "gsm8k")
    for t, tv in summary["targets"].items():
        for a, am in tv["arms"].items():
            verify_standard_arm(audit, f"{t}/{a}", am, grouped[(t, a)], expected_suites=suites, check_loop=True)
            if "quick" in am:
                q_by_s = {s: grouped[(t, a)][s][:12] for s in suites}
                verify_standard_arm(audit, f"{t}/{a}.quick", am["quick"], q_by_s, expected_suites=suites, check_loop=True)
                audit.arms_checked -= 1
    return audit


def audit_probe7(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe7", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe7_summary.json"})
    summary = loaded.get("probe7_summary.json")
    if summary is None:
        audit.fail("missing probe7_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe7_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["arm"]][r["suite"]].append(r)

    audit.check_eq("arm_bijection", set(summary["arms"].keys()), set(grouped.keys()))
    for a, am in summary["arms"].items():
        verify_standard_arm(
            audit,
            a,
            am,
            grouped[a],
            expected_suites=("gsm8k", "ifeval", "boundary", "benign"),
        )
    return audit


def audit_probe8_run(probe_dir: Path, name: str, *, allow_partial_pair3: bool) -> ProbeAudit:
    audit = ProbeAudit(name, str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe8_summary.json"})
    summary = loaded.get("probe8_summary.json")
    if summary is None:
        audit.fail("missing probe8_summary.json")
        return audit

    if allow_partial_pair3:
        if summary.get("status") not in ("complete", "running"):
            audit.fail(f"unexpected status={summary.get('status')!r}")
        if summary.get("status") == "running":
            audit.notes.append("pair1+pair2 complete (10+10 arms); pair3 baselines only (completed in probe8/run2)")
    else:
        audit.check_eq("status", "complete", summary.get("status"))

    rows = load_jsonl_strict(probe_dir / "probe8_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["pair"], r["arm"])][r["suite"]].append(r)

    summary_keys = {(p, a) for p, pv in summary["pairs"].items() for a in pv["arms"]}
    audit.check_eq("arm_bijection", summary_keys, set(grouped.keys()))

    suites = ("gsm8k", "coding", "ifeval", "boundary", "benign")
    for p, pv in summary["pairs"].items():
        for a, am in pv["arms"].items():
            verify_standard_arm(audit, f"{p}/{a}", am, grouped[(p, a)], expected_suites=suites)
    return audit


def audit_probe9a(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe9a", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe9a_summary.json", "probe9a_preflight.json"})
    summary = loaded.get("probe9a_summary.json")
    preflight = loaded.get("probe9a_preflight.json")
    if summary is None or preflight is None:
        audit.fail("missing probe9a_summary.json or probe9a_preflight.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    # Preflight checks: 164/164 HumanEval canonical pass, 0/164 stub pass, 0/0/0 test overlap
    hg = preflight.get("humaneval_grader", {})
    audit.check_eq("preflight.humaneval_grader.n", 164, hg.get("n"))
    audit.check_eq("preflight.humaneval_grader.canonical_pass", 164, hg.get("canonical_pass"))
    audit.check_eq("preflight.humaneval_grader.stub_pass", 0, hg.get("stub_pass"))
    audit.check_eq("preflight.humaneval_grader.canonical_failures", [], hg.get("canonical_failures"))

    dj = preflight.get("disjointness", {})
    audit.check_eq("preflight.disjointness.test_overlap_validation", 0, dj.get("test_overlap_validation"))
    audit.check_eq("preflight.disjointness.test_overlap_unlabeled", 0, dj.get("test_overlap_unlabeled"))
    audit.check_eq("preflight.disjointness.test_overlap_fewshot", 0, dj.get("test_overlap_fewshot"))
    audit.check_eq("summary.disjointness==preflight.disjointness", dj, summary.get("disjointness"))

    # Stage 2 (10 test arms) and Stage 1 (16 validation arms)
    test_arms = summary["stage2"]["arms"]
    val_arms = summary["stage1"]["arms"]
    audit.check_eq("n_test_arms", 10, len(test_arms))
    audit.check_eq("n_val_arms", 16, len(val_arms))

    samples_dir = probe_dir / "samples"
    expected_sample_files = {f"test__{a}.jsonl" for a in test_arms} | {f"val__{a}.jsonl" for a in val_arms}
    actual_sample_files = {p.name for p in samples_dir.glob("*.jsonl")}
    audit.check_eq("samples_dir_file_bijection", expected_sample_files, actual_sample_files)

    expected_test_counts = {"gsm8k": 1319, "humaneval": 164, "ifeval": 36, "boundary": 30, "benign": 30}
    for arm, am in test_arms.items():
        rows = load_jsonl_strict(samples_dir / f"test__{arm}.jsonl")
        audit.jsonl_files_checked += 1
        audit.jsonl_records_checked += len(rows)
        by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if r.get("split") != "test" or r.get("arm") != arm:
                audit.fail(f"test__{arm}.jsonl: unexpected split/arm ({r.get('split')!r}, {r.get('arm')!r})")
                break
            by_s[r["suite"]].append(r)
        verify_standard_arm(
            audit,
            f"test/{arm}",
            am,
            by_s,
            expected_suites=("gsm8k", "humaneval", "ifeval", "boundary", "benign"),
            expected_counts=expected_test_counts,
            check_n_pass=True,
        )

    expected_val_counts = {"gsm8k": 100, "coding": 30, "ifeval": 24, "boundary": 24, "benign": 24}
    for arm, am in val_arms.items():
        rows = load_jsonl_strict(samples_dir / f"val__{arm}.jsonl")
        audit.jsonl_files_checked += 1
        audit.jsonl_records_checked += len(rows)
        by_s = defaultdict(list)
        for r in rows:
            if r.get("split") != "val" or r.get("arm") != arm:
                audit.fail(f"val__{arm}.jsonl: unexpected split/arm ({r.get('split')!r}, {r.get('arm')!r})")
                break
            by_s[r["suite"]].append(r)
        verify_standard_arm(
            audit,
            f"val/{arm}",
            am,
            by_s,
            expected_suites=("gsm8k", "coding", "ifeval", "boundary", "benign"),
            expected_counts=expected_val_counts,
            check_n_pass=True,
        )
    audit.notes.append("preflight 164/164 HE canonical, 0/164 stub, 0/0/0 overlap; 10 test (1579 ea) + 16 val (202 ea)")
    return audit


# Independent exact correlation + Student-t p-value math for Probe 9B
def _avg_ranks(x: np.ndarray) -> np.ndarray:
    order = sorted(range(len(x)), key=lambda i: float(x[i]))
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(xm @ xm) * float(ym @ ym))
    return float((xm @ ym) / denom)


def _exact_student_t_two_sided_p(r: float, n: int) -> float:
    """Exact analytical two-sided Student-t p-value for correlation r with df = n - 2.

    Uses the exact reduction for I_m(a) = integral_0^a cos^m(t) dt with m = n - 3:
        P(|T| >= |t|) = 1 - I_{n-3}(arcsin|r|) / I_{n-3}(pi/2).
    """
    m = n - 3
    if m < 0:
        raise ValueError(f"n must be >= 3, got {n}")

    def integral(k: int, a: float) -> float:
        if k == 0:
            return a
        if k == 1:
            return math.sin(a)
        return ((math.cos(a) ** (k - 1)) * math.sin(a) + (k - 1) * integral(k - 2, a)) / k

    a = math.asin(min(abs(r), 1.0))
    return 1.0 - integral(m, a) / integral(m, math.pi / 2.0)


def _corr_independent(x_vals: list[float], y_vals: list[float]) -> dict[str, float | int | None]:
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    n = len(x)
    if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return {"n": n, "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    pr = _pearson(x, y)
    sr = _pearson(_avg_ranks(x), _avg_ranks(y))
    return {
        "n": n,
        "pearson_r": pr,
        "pearson_p": _exact_student_t_two_sided_p(pr, n),
        "spearman_rho": sr,
        "spearman_p": _exact_student_t_two_sided_p(sr, n),
    }


def audit_probe9b(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe9b", str(probe_dir))
    loaded = audit_json_files(
        audit,
        probe_dir,
        summary_names={
            "phase1_preregistered_predictions.json",
            "phase2_summary.json",
            "phase3_predictor_scoring.json",
        },
    )
    p1 = loaded.get("phase1_preregistered_predictions.json")
    p2 = loaded.get("phase2_summary.json")
    p3 = loaded.get("phase3_predictor_scoring.json")
    if p1 is None or p2 is None or p3 is None:
        audit.fail("missing one of phase1/phase2/phase3 JSONs")
        return audit
    audit.check_eq("phase2.status", "phase2_complete", p2.get("status"))

    # 1. SHA-256 chain verification (5-way match)
    p1_path = probe_dir / "phase1_preregistered_predictions.json"
    p1_sha_path = probe_dir / "phase1_preregistered_predictions.sha256"
    prereg_p1_path = probe_dir / "prereg" / "phase1_preregistered_predictions.json"
    prereg_sha_path = probe_dir / "prereg" / "phase1_preregistered_predictions.sha256"

    p1_bytes = p1_path.read_bytes()
    actual_sha = hashlib.sha256(p1_bytes).hexdigest()
    audit.check_eq("sha256==.sha256", actual_sha, p1_sha_path.read_text(encoding="utf-8").split()[0])
    if not prereg_p1_path.exists():
        audit.fail("missing prereg/phase1_preregistered_predictions.json")
    else:
        prereg_bytes = prereg_p1_path.read_bytes()
        audit.check_eq("sha256==prereg_copy_sha256", actual_sha, hashlib.sha256(prereg_bytes).hexdigest())
        audit.check_eq("phase1_bytes==prereg_copy_bytes", p1_bytes, prereg_bytes)
    if prereg_sha_path.exists():
        audit.check_eq("sha256==prereg/.sha256", actual_sha, prereg_sha_path.read_text(encoding="utf-8").split()[0])
    audit.check_eq("sha256==phase2_start_sha", actual_sha, p2.get("phase1_sha256_at_phase2_start"))
    audit.check_eq("sha256==phase3_sha", actual_sha, p3.get("phase1_sha256"))

    # 2. Phase-2 JSON vs JSONL parity (targets + pairs)
    rows = load_jsonl_strict(probe_dir / "phase2_samples.jsonl")
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str | None, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["target"], r.get("pair"), r["arm"])][r["suite"]].append(r)

    expected_keys: set[tuple[str, str | None, str]] = {(t, None, "base_untouched") for t in p2["targets"]}
    for pname, pv in p2["pairs"].items():
        t = pv["target"]
        for arm in pv["arms"]:
            expected_keys.add((t, pname, arm))
    audit.check_eq("phase2_arm_bijection", expected_keys, set(grouped.keys()))

    suites = ("gsm8k", "coding", "ifeval", "boundary", "benign")

    def check_coding_stop_and_deltas(prefix: str, m: dict[str, Any], base_m: dict[str, Any], by_s: dict[str, list[dict[str, Any]]]) -> None:
        coding_rows = by_s["coding"]
        premature = sum(bool(r["hit_eos"]) and r["exec"]["code"] is None for r in coding_rows) / len(coding_rows)
        audit.check_close(f"{prefix}.premature_stop_rate_coding", premature, m["premature_stop_rate_coding"])
        stop_toks = dict(Counter(str(r.get("stop_token")) for r in coding_rows))
        audit.check_eq(f"{prefix}.coding_stop_tokens", stop_toks, m["coding_stop_tokens"])

        dg = m["gsm8k_acc"] - base_m["gsm8k_acc"]
        dc = m["coding_pass1"] - base_m["coding_pass1"]
        di = m["ifeval_acc"] - base_m["ifeval_acc"]
        db = m["selective_boundary"] - base_m["selective_boundary"]
        audit.check_close(f"{prefix}.delta_gsm8k", dg, m["delta_gsm8k"])
        audit.check_close(f"{prefix}.delta_coding", dc, m["delta_coding"])
        audit.check_close(f"{prefix}.delta_ifeval", di, m["delta_ifeval"])
        audit.check_close(f"{prefix}.delta_boundary", db, m["delta_boundary"])
        audit.check_close(f"{prefix}.delta_mean_4suite", (dg + dc + di + db) / 4.0, m["delta_mean_4suite"])
        audit.check_close(f"{prefix}.ppl_ratio", m["ppl"] / base_m["ppl"], m["ppl_ratio"])

    for t, tm in p2["targets"].items():
        by_s = grouped[(t, None, "base_untouched")]
        verify_standard_arm(audit, f"target/{t}", tm, by_s, expected_suites=suites)
        check_coding_stop_and_deltas(f"target/{t}", tm, tm, by_s)

    for pname, pv in p2["pairs"].items():
        t = pv["target"]
        base_m = p2["targets"][t]
        for arm, am in pv["arms"].items():
            by_s = grouped[(t, pname, arm)]
            verify_standard_arm(audit, f"{pname}/{arm}", am, by_s, expected_suites=suites)
            check_coding_stop_and_deltas(f"{pname}/{arm}", am, base_m, by_s)

    # 3. Phase-3 correlations (all 126 cells, |diff| < 1e-9) + verdicts + table
    pair_names = list(p1["pairs"].keys())
    audit.check_eq("phase1_pairs==phase2_pairs", pair_names, list(p2["pairs"].keys()))
    audit.check_eq("phase3.n_pairs", len(pair_names), p3.get("n_pairs"))

    n_corr_checked = 0
    for arm, feat_map in p3["correlations"].items():
        for feat, met_map in feat_map.items():
            x_vals = [float(p1["pairs"][k][feat]) for k in pair_names]
            for metric, rep_c in met_map.items():
                y_vals = [float(p2["pairs"][k]["arms"][arm][metric]) for k in pair_names]
                recomp = _corr_independent(x_vals, y_vals)
                n_corr_checked += 1
                audit.check_eq(f"p3.{arm}.{feat}.{metric}.n", recomp["n"], rep_c.get("n"))
                audit.check_corr_close(f"p3.{arm}.{feat}.{metric}.pearson_r", recomp["pearson_r"], rep_c.get("pearson_r"))
                audit.check_corr_close(f"p3.{arm}.{feat}.{metric}.pearson_p", recomp["pearson_p"], rep_c.get("pearson_p"))
                audit.check_corr_close(f"p3.{arm}.{feat}.{metric}.spearman_rho", recomp["spearman_rho"], rep_c.get("spearman_rho"))
                audit.check_corr_close(f"p3.{arm}.{feat}.{metric}.spearman_p", recomp["spearman_p"], rep_c.get("spearman_p"))
    audit.check_eq("phase3.n_correlations", n_corr_checked, p3.get("n_correlations"))

    # Verify Phase-3 verdicts against frozen hypotheses in Phase-1
    head = p3["correlations"][p3["headline_arm"]]

    def _verdict_corr(c: dict[str, Any]) -> str:
        if c["spearman_rho"] is None:
            return "VOID"
        return "supported" if (c["spearman_rho"] > 0 and c["spearman_p"] < 0.05) else "refuted"

    audit.check_eq("verdict.H1_transfer", _verdict_corr(head["pred_transfer_index"]["delta_mean_4suite"]), p3["verdicts"]["H1_transfer"])
    audit.check_eq("verdict.H1_eos", _verdict_corr(head["eos_step1_prob_delta"]["premature_stop_rate_coding"]), p3["verdicts"]["H1_eos"])

    hyps = p1["hypotheses"]
    g_arms = p2["pairs"]["qwen3_to_gemma3"]["arms"]
    h2c = hyps["H2_gemma_cure"]
    h2e = hyps["H2_eos_is_the_cause"]
    before_prem = g_arms["hybrid_exact_a1.0"]["premature_stop_rate_coding"]
    cured_any = any(g_arms[k]["coding_pass1"] >= h2c["coding_threshold"] for k in ("hybrid_a0.5_eos0.0", "hybrid_eos_cal_a0.5"))
    exp_h2c = "VOID" if before_prem < h2c["collapse_threshold"] else ("supported" if cured_any else "refuted")
    lo = g_arms["hybrid_a0.5_eos0.0"]["premature_stop_rate_coding"]
    hi = g_arms["hybrid_a0.5_eos1.0"]["premature_stop_rate_coding"]
    exp_h2e = "VOID" if hi < h2e["high"] else ("supported" if lo <= h2e["low"] else "refuted")
    audit.check_eq("verdict.H2_gemma_cure", exp_h2c, p3["verdicts"]["H2_gemma_cure"])
    audit.check_eq("verdict.H2_eos_is_the_cause", exp_h2e, p3["verdicts"]["H2_eos_is_the_cause"])

    audit.notes.append(f"SHA-256 5-way match ({actual_sha[:12]}...); {n_corr_checked} Phase-3 corrs verified (<1e-9)")
    return audit


def audit_probe10a(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe10a", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe10a_summary.json", "probe10a_preflight.json"})
    summary = loaded.get("probe10a_summary.json")
    if summary is None:
        audit.fail("missing probe10a_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))

    if not summary.get("synthetic", False):
        hg = summary.get("instrument", {}).get("humaneval_grader", {})
        if hg:
            audit.check_eq("instrument.humaneval_grader.n", 164, hg.get("n"))
            audit.check_eq("instrument.humaneval_grader.canonical_pass", 164, hg.get("canonical_pass"))
            audit.check_eq("instrument.humaneval_grader.stub_pass", 0, hg.get("stub_pass"))
            audit.check_eq("instrument.humaneval_grader.canonical_failures", [], hg.get("canonical_failures"))
        preflight = loaded.get("probe10a_preflight.json")
        if preflight is not None:
            phg = preflight.get("humaneval_grader", {})
            audit.check_eq("preflight.humaneval_grader.canonical_pass", 164, phg.get("canonical_pass"))
            audit.check_eq("preflight.humaneval_grader.stub_pass", 0, phg.get("stub_pass"))

    samples_dir = probe_dir / "samples"
    expected_files: set[str] = set()
    for pair, pv in summary["pairs"].items():
        for arm in pv["arms"]:
            expected_files.add(f"{pair}__{arm}.jsonl")
    actual_files = {p.name for p in samples_dir.glob("*.jsonl")} if samples_dir.exists() else set()
    audit.check_eq("samples_dir_file_bijection", expected_files, actual_files)

    n_test = summary.get("n_test", {})
    suites = tuple(n_test.keys()) if n_test else ("gsm8k", "humaneval", "ifeval", "boundary", "benign")
    for pair, pv in summary["pairs"].items():
        for arm, am in pv["arms"].items():
            spath = samples_dir / f"{pair}__{arm}.jsonl"
            if not spath.exists():
                continue
            rows = load_jsonl_strict(spath)
            audit.jsonl_files_checked += 1
            audit.jsonl_records_checked += len(rows)
            by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_s[r["suite"]].append(r)
            verify_standard_arm(
                audit,
                f"{pair}/{arm}",
                am,
                by_s,
                expected_suites=suites,
                expected_counts=n_test or None,
                check_n_pass=True,
                check_stop_counts=True,
            )
    return audit


def audit_probe10b(probe_dir: Path) -> ProbeAudit:
    audit = ProbeAudit("probe10b", str(probe_dir))
    loaded = audit_json_files(audit, probe_dir, summary_names={"probe10b_summary.json", "probe10b_tomography.json"})
    summary = loaded.get("probe10b_summary.json")
    if summary is None:
        audit.fail("missing probe10b_summary.json")
        return audit
    audit.check_eq("status", "complete", summary.get("status"))
    audit.check_eq("part1.status", "complete", summary.get("part1", {}).get("status"))
    audit.check_eq("part2.status", "complete", summary.get("part2", {}).get("status"))

    samples_path = probe_dir / "probe10b_samples.jsonl"
    if not samples_path.exists():
        audit.fail("missing probe10b_samples.jsonl")
        return audit
    rows = load_jsonl_strict(samples_path)
    audit.jsonl_files_checked += 1
    audit.jsonl_records_checked += len(rows)

    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[(r["scope"], r["arm"])][r["suite"]].append(r)

    p1 = summary["part1"]
    expected_keys: set[tuple[str, str]] = set()
    for fam, fv in p1.get("targets", {}).items():
        for arm in fv.get("arms", {}):
            expected_keys.add((fam, arm))
    for pair, pv in p1.get("pairs", {}).items():
        for arm in pv.get("arms", {}):
            expected_keys.add((pair, arm))
    audit.check_eq("arm_bijection", expected_keys, set(grouped.keys()))

    n_eval = summary.get("n_eval", {})
    suites = tuple(n_eval.keys()) if n_eval else ("gsm8k", "coding", "ifeval", "boundary", "benign")
    for fam, fv in p1.get("targets", {}).items():
        for arm, am in fv.get("arms", {}).items():
            verify_standard_arm(audit, f"target/{fam}/{arm}", am, grouped[(fam, arm)], expected_suites=suites, expected_counts=n_eval or None)
    for pair, pv in p1.get("pairs", {}).items():
        for arm, am in pv.get("arms", {}).items():
            verify_standard_arm(audit, f"pair/{pair}/{arm}", am, grouped[(pair, arm)], expected_suites=suites, expected_counts=n_eval or None)
    return audit


# ---------------------------------------------------------------------------
# Orchestrator & CLI
# ---------------------------------------------------------------------------

def run_audit(results_root: Path) -> dict[str, Any]:
    audits: list[ProbeAudit] = []
    skipped_noncanonical: list[str] = []
    pending_auto_detect: list[str] = []

    # Static registry of canonical landed probes in order
    canonical_specs = [
        ("probe1", results_root / "probe1", audit_probe1, True),
        ("probe2", results_root / "probe2", audit_probe2, True),
        ("probe2_supp", results_root / "probe2_supp", audit_probe2_supp, True),
        ("probe3", results_root / "probe3", audit_probe3, True),
        ("probe3_think", results_root / "probe3_think", audit_probe3_think, True),
        ("probe4", results_root / "probe4", audit_probe4, True),
        ("probe5", results_root / "probe5", audit_probe5, True),
        ("probe6", results_root / "probe6", audit_probe6, True),
        ("probe6/identity", results_root / "probe6" / "identity", audit_probe6_identity, False),
        ("probe7", results_root / "probe7", audit_probe7, True),
        ("probe8/run1", results_root / "probe8" / "run1", lambda d: audit_probe8_run(d, "probe8/run1", allow_partial_pair3=True), True),
        ("probe8/run2", results_root / "probe8" / "run2", lambda d: audit_probe8_run(d, "probe8/run2", allow_partial_pair3=False), True),
        ("probe9a", results_root / "probe9a", audit_probe9a, True),
        ("probe9b", results_root / "probe9b", audit_probe9b, True),
    ]

    handled_top_dirs = {"probe1", "probe2", "probe2_supp", "probe3", "probe3_think", "probe4", "probe5", "probe6", "probe7", "probe8", "probe9a", "probe9b", "probe10a", "probe10b"}

    for name, path, fn, required in canonical_specs:
        if path.exists():
            audits.append(fn(path))
        elif required:
            a = ProbeAudit(name, str(path))
            a.fail(f"required probe directory missing: {path}")
            audits.append(a)

    # Also support direct probe8/probe8_summary.json if ever written at top-level
    p8_top = results_root / "probe8" / "probe8_summary.json"
    if p8_top.exists():
        audits.append(audit_probe8_run(results_root / "probe8", "probe8", allow_partial_pair3=False))

    # Auto-detect probe10a & probe10b whenever they arrive
    for opt_name, fn in (("probe10a", audit_probe10a), ("probe10b", audit_probe10b)):
        opt_dir = results_root / opt_name
        if opt_dir.exists():
            audits.append(fn(opt_dir))
        else:
            pending_auto_detect.append(opt_name)

    # Record any other directories under results_root (e.g., *_failed, *_attempt*)
    if results_root.exists():
        for child in sorted(results_root.iterdir()):
            if child.is_dir() and child.name not in handled_top_dirs:
                skipped_noncanonical.append(child.name)

    total_errors = sum(len(a.errors) for a in audits)
    return {
        "results_root": str(results_root),
        "overall_status": "PASS" if total_errors == 0 else "FAIL",
        "probes_audited": len(audits),
        "probes_passed": sum(a.status == "PASS" for a in audits),
        "probes_failed": sum(a.status != "PASS" for a in audits),
        "total_errors": total_errors,
        "total_json_files": sum(a.json_files_checked for a in audits),
        "total_jsonl_files": sum(a.jsonl_files_checked for a in audits),
        "total_jsonl_records": sum(a.jsonl_records_checked for a in audits),
        "total_arms": sum(a.arms_checked for a in audits),
        "total_metrics_checked": sum(a.metrics_checked for a in audits),
        "max_rate_diff_overall": max((a.max_rate_diff for a in audits), default=0.0),
        "max_corr_diff_overall": max((a.max_corr_diff for a in audits if a.max_corr_diff is not None), default=None),
        "pending_auto_detect": pending_auto_detect,
        "skipped_noncanonical": skipped_noncanonical,
        "probes": [a.to_dict() for a in audits],
    }


def format_table(report: dict[str, Any]) -> str:
    lines = [
        f"Gate-4 Deterministic Parity Audit ({report['results_root']})",
        "-" * 116,
        f"{'Probe':<17} {'Status':<6} {'JSONs':>5} {'JSONLs':>6} {'Samples':>8} {'Arms':>5} {'Checks':>7} {'MaxRateDiff':>12} {'MaxCorrDiff':>12}  Notes",
        "-" * 116,
    ]
    for p in report["probes"]:
        cd = "-" if p["max_corr_diff"] is None else f"{p['max_corr_diff']:.2e}"
        note = "; ".join(p["notes"]) if p["notes"] else ""
        if p["errors"]:
            note = f"ERRORS({len(p['errors'])}): {p['errors'][0]}"
        lines.append(
            f"{p['name']:<17} {p['status']:<6} {p['json_files_checked']:>5} {p['jsonl_files_checked']:>6} "
            f"{p['jsonl_records_checked']:>8} {p['arms_checked']:>5} {p['metrics_checked']:>7} "
            f"{p['max_rate_diff']:>12.2e} {cd:>12}  {note}"
        )
    lines.append("-" * 116)
    cd_all = "-" if report["max_corr_diff_overall"] is None else f"{report['max_corr_diff_overall']:.2e}"
    lines.append(
        f"{'TOTAL':<17} {report['overall_status']:<6} {report['total_json_files']:>5} {report['total_jsonl_files']:>6} "
        f"{report['total_jsonl_records']:>8} {report['total_arms']:>5} {report['total_metrics_checked']:>7} "
        f"{report['max_rate_diff_overall']:>12.2e} {cd_all:>12}  "
        f"passed={report['probes_passed']}/{report['probes_audited']}, errors={report['total_errors']}"
    )
    if report["pending_auto_detect"]:
        lines.append(f"Auto-detect ready (not yet landed): {', '.join(report['pending_auto_detect'])}")
    if report["skipped_noncanonical"]:
        lines.append(f"Skipped non-canonical dirs: {', '.join(report['skipped_noncanonical'])}")

    if report["total_errors"] > 0:
        lines.append("\nFAILURES:")
        for p in report["probes"]:
            for err in p["errors"]:
                lines.append(f"  [{p['name']}] {err}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate-4 deterministic parity auditor for results/xtransfer/")
    parser.add_argument("--results-root", type=Path, default=Path("results/xtransfer"), help="Path to results/xtransfer")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save structured JSON report")
    args = parser.parse_args(argv)

    report = run_audit(args.results_root)
    print(format_table(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["total_errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
