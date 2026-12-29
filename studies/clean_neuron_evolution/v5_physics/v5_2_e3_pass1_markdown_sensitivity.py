"""CPU-only sensitivity rescoring for E3 Phase 3 pass@1 (Audit Gate 2b closure).

Preserves the frozen strict-parser scores inside `v5_2_e3_causal_transplants_clean.json`
untouched, and computes a clean, deterministic side-by-side sensitivity table accepting
Markdown bold/italic `**Answer:**` / `**Answer**:` labels (e.g. `**Answer:** $1248`)
and inline `Answer: <num>` forms on the exact saved raw texts of all 6 test arms + dev pilot.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from studies.clean_neuron_evolution.v5_physics.v5_2_e3_causal_transplants_clean import (
    exact_mcnemar_test,
    is_numeric_equal,
    paired_bootstrap_mean_diff_ci,
    parse_answer_candidate_numeric,
    parse_gsm8k_completion,
)

# Normalize markdown emphasis (*, _, `) around Answer: without altering numerical tokens.
_MD_ANSWER_LINE_RE = re.compile(
    r"(?im)^\s*[*_`#>\-\s]*answer[*_`]*\s*:\s*[*_`]*\s*\$?\s*([^\n]+?)\s*$"
)
_MD_ANSWER_INLINE_RE = re.compile(
    r"(?i)(?:^|[\s(>.!?,;])[*_`]*answer[*_`]*\s*:\s*[*_`]*\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)"
)


def extract_gsm8k_answer_markdown_normalized(
    text: str,
    allow_inline: bool = False,
) -> Dict[str, Any]:
    """Extend `extract_gsm8k_answer_strict` to normalize Markdown bold/italic Answer: labels.

    Priority:
      1. Exact strict parser (`extract_gsm8k_answer_strict`) — if it parses `answer_line`,
         `boxed_fallback`, or `hash_fallback`, keep it unless a markdown-formatted
         `**Answer:**` line appears as the explicit final Answer line when strict failed.
      2. Markdown-normalized `Answer:` line (strips leading/trailing `*`, `_`, `` ` ``, `#`, `>`).
      3. Optional inline `Answer: <num>` (only when `allow_inline=True`, reported separately).
    """
    strict = parse_gsm8k_completion(text)
    if strict["pred"] is not None:
        return {
            **strict,
            "source": strict["parse_source"],
            "normalized_changed": False,
            "strict_source": strict["parse_source"],
        }

    clean_text = re.sub(r"<\|[^|\n]+\|>", "", str(text or ""))
    # Check markdown-normalized standalone Answer: lines (prefer last line)
    md_lines = _MD_ANSWER_LINE_RE.findall(clean_text)
    md_nums = [parse_answer_candidate_numeric(m) for m in md_lines]
    md_nums = [x for x in md_nums if x is not None]
    if md_nums:
        return {
            "pred": float(md_nums[-1]),
            "source": "markdown_answer_line",
            "first_pred": float(md_nums[0]),
            "last_pred": float(md_nums[-1]),
            "first_vs_last_agree": bool(is_numeric_equal(md_nums[0], md_nums[-1])),
            "n_answer_lines": len(md_nums),
            "normalized_changed": True,
            "strict_source": strict["parse_source"],
        }

    if allow_inline:
        inl = _MD_ANSWER_INLINE_RE.findall(clean_text)
        inl_nums = [parse_answer_candidate_numeric(m) for m in inl]
        inl_nums = [x for x in inl_nums if x is not None]
        if inl_nums:
            return {
                "pred": float(inl_nums[-1]),
                "source": "inline_answer",
                "first_pred": float(inl_nums[0]),
                "last_pred": float(inl_nums[-1]),
                "first_vs_last_agree": bool(is_numeric_equal(inl_nums[0], inl_nums[-1])),
                "n_answer_lines": len(inl_nums),
                "normalized_changed": True,
                "strict_source": strict["parse_source"],
            }

    return {
        **strict,
        "source": strict["parse_source"],
        "normalized_changed": False,
        "strict_source": strict["parse_source"],
    }


def _paired_pass1_stats(va: Sequence[int], vb: Sequence[int], n_boot: int, seed: int) -> Dict[str, Any]:
    mc = exact_mcnemar_test([bool(x) for x in va], [bool(x) for x in vb])
    ci = paired_bootstrap_mean_diff_ci(va, vb, n_boot=n_boot, seed=seed)
    mc["diff_paired_bootstrap_95ci"] = [float(ci[0]), float(ci[1])]
    return mc


def rescore_records(
    records: Sequence[Dict[str, Any]],
    allow_inline: bool = False,
) -> Dict[str, Any]:
    """Rescore a list of saved Phase 3 / dev generation records cleanly."""
    strict_correct: List[int] = []
    rescored_correct: List[int] = []
    rescored_parsed = 0
    eos_total = 0
    eos_strict_ok = 0
    eos_rescored_ok = 0
    recovered_examples: List[Dict[str, Any]] = []

    for rec in records:
        gold = float(rec["gold"])
        raw_text = str(rec["raw_text"])
        orig_ok = bool(rec["correct"])
        strict_correct.append(1 if orig_ok else 0)

        parsed = extract_gsm8k_answer_markdown_normalized(raw_text, allow_inline=allow_inline)
        new_pred = parsed["pred"]
        new_ok = bool(new_pred is not None and is_numeric_equal(new_pred, gold))
        rescored_correct.append(1 if new_ok else 0)
        if new_pred is not None:
            rescored_parsed += 1

        if rec.get("finish_reason") == "eos":
            eos_total += 1
            if orig_ok:
                eos_strict_ok += 1
            if new_ok:
                eos_rescored_ok += 1

        if new_ok != orig_ok:
            recovered_examples.append({
                "problem_id": rec["problem_id"],
                "gold": gold,
                "strict_pred": rec.get("pred"),
                "strict_source": rec.get("parse_source"),
                "rescored_pred": new_pred,
                "rescored_source": parsed["source"],
                "finish_reason": rec.get("finish_reason"),
                "tail_snippet": raw_text[-220:],
            })

    n = len(records)
    return {
        "n_total": n,
        "strict_n_correct": sum(strict_correct),
        "strict_pass_at_1": float(sum(strict_correct) / max(n, 1)),
        "rescored_n_correct": sum(rescored_correct),
        "rescored_pass_at_1": float(sum(rescored_correct) / max(n, 1)),
        "delta_n_correct": int(sum(rescored_correct) - sum(strict_correct)),
        "rescored_parse_rate": float(rescored_parsed / max(n, 1)),
        "n_eos": eos_total,
        "strict_eos_accuracy": float(eos_strict_ok / max(eos_total, 1)),
        "rescored_eos_accuracy": float(eos_rescored_ok / max(eos_total, 1)),
        "rescored_correct_vec": rescored_correct,
        "strict_correct_vec": strict_correct,
        "recovered_examples": recovered_examples,
    }


def run_rescore_report(
    e3_json_path: Path,
    out_json_path: Path,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    e3_bytes = e3_json_path.read_bytes()
    e3_sha256 = hashlib.sha256(e3_bytes).hexdigest()
    e3 = json.loads(e3_bytes.decode("utf-8"))

    pair_list = [
        ("rl_zero_math", "base"),
        ("full_mlp_weight_swap", "base"),
        ("non_mlp_only", "base"),
        ("full_mlp_weight_swap", "non_mlp_only"),
        ("zone1_top7.8", "base"),
        ("zone2_all92.2", "base"),
        ("zone1_top7.8", "zone2_all92.2"),
        ("zone1_top7.8", "full_mlp_weight_swap"),
    ]

    modes_out: Dict[str, Any] = {}
    for mode_name, allow_inline in (("markdown_line_only", False), ("markdown_line_and_inline", True)):
        arms_res: Dict[str, Any] = {}
        for arm_name, arm_data in e3["pass1_eval"]["arms"].items():
            arms_res[arm_name] = rescore_records(arm_data["records"], allow_inline=allow_inline)

        # Dev pilot check (supports both `rl_records`/`base_records` and nested dict layouts)
        dev_res: Dict[str, Any] = {}
        dev_pilot = e3.get("dev_pilot", {})
        for dk, rec_key in (("rl_zero_math", "rl_records"), ("base", "base_records")):
            if rec_key in dev_pilot and isinstance(dev_pilot[rec_key], list):
                dev_res[dk] = rescore_records(dev_pilot[rec_key], allow_inline=allow_inline)
            elif dk in dev_pilot and isinstance(dev_pilot[dk], dict) and "records" in dev_pilot[dk]:
                dev_res[dk] = rescore_records(dev_pilot[dk]["records"], allow_inline=allow_inline)

        paired_out: Dict[str, Any] = {}
        for a, b in pair_list:
            va = arms_res[a]["rescored_correct_vec"]
            vb = arms_res[b]["rescored_correct_vec"]
            paired_out[f"{a}__vs__{b}"] = _paired_pass1_stats(
                va, vb, n_boot=n_boot, seed=seed
            )

        # Strip per-item binary vectors from JSON summary after computing paired stats
        arms_clean = {
            k: {kk: vv for kk, vv in v.items() if not kk.endswith("_vec")}
            for k, v in arms_res.items()
        }
        dev_clean = {
            k: {kk: vv for kk, vv in v.items() if not kk.endswith("_vec")}
            for k, v in dev_res.items()
        }
        modes_out[mode_name] = {
            "allow_inline": allow_inline,
            "test_arms": arms_clean,
            "dev_pilot": dev_clean,
            "paired_comparisons": paired_out,
        }

    # Also compute matched-EOS subset comparison (problems where BOTH rl_zero_math and base hit EOS)
    rl_recs = e3["pass1_eval"]["arms"]["rl_zero_math"]["records"]
    base_recs = e3["pass1_eval"]["arms"]["base"]["records"]
    both_eos_rl, both_eos_base = [], []
    rl_censored_base_ok = 0
    rl_censored_n = 0
    for rr, br in zip(rl_recs, base_recs):
        assert rr["problem_id"] == br["problem_id"]
        if rr["finish_reason"] == "eos" and br["finish_reason"] == "eos":
            both_eos_rl.append(1 if rr["correct"] else 0)
            both_eos_base.append(1 if br["correct"] else 0)
        if rr["finish_reason"] != "eos":
            rl_censored_n += 1
            if br["correct"]:
                rl_censored_base_ok += 1

    payload = {
        "experiment": "v5_2_e3_pass1_markdown_sensitivity",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "deviation_note": (
            "Dated 2026-12-29 post-Audit Gate 2b CPU sensitivity rescoring on immutable saved Phase 3 "
            "raw_text records. Original strict-parser scores in v5_2_e3_causal_transplants_clean.json "
            "are preserved unchanged alongside markdown-normalized (`**Answer:**`) sensitivity scores."
        ),
        "source_e3_json": str(e3_json_path),
        "source_e3_sha256": e3_sha256,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rl_vs_base_both_eos_selection_diagnostic": {
            "n_both_eos": len(both_eos_rl),
            "rl_n_correct": sum(both_eos_rl),
            "base_n_correct": sum(both_eos_base),
            "paired_mcnemar": _paired_pass1_stats(both_eos_rl, both_eos_base, n_boot=n_boot, seed=seed),
            "rl_censored_n": rl_censored_n,
            "base_correct_on_rl_censored": rl_censored_base_ok,
        },
        "modes": modes_out,
    }
    out_json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    base = Path("studies/clean_neuron_evolution/results/v5_2")
    res = run_rescore_report(
        base / "v5_2_e3_causal_transplants_clean.json",
        base / "v5_2_e3_pass1_markdown_sensitivity.json",
    )
    print("Saved v5_2_e3_pass1_markdown_sensitivity.json")
    for mname, md in res["modes"].items():
        print(f"\n=== {mname} ===")
        for arm, a in md["test_arms"].items():
            print(
                f"  {arm:22s}: strict={a['strict_n_correct']:3d}/128 ({a['strict_pass_at_1']:.4f}, EOS={a['strict_eos_accuracy']:.3f}) "
                f"-> rescored={a['rescored_n_correct']:3d}/128 ({a['rescored_pass_at_1']:.4f}, EOS={a['rescored_eos_accuracy']:.3f}, +{a['delta_n_correct']})"
            )
        for pk, pv in md["paired_comparisons"].items():
            print(f"    {pk:38s}: diff={pv['diff_a_minus_b']:+.4f} p={pv['exact_mcnemar_p']:.4f} CI=[{pv['diff_paired_bootstrap_95ci'][0]:+.4f},{pv['diff_paired_bootstrap_95ci'][1]:+.4f}]")
