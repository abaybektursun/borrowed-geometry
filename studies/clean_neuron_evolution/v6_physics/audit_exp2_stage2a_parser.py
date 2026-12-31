"""Exploratory format-tolerance audit of V6-Exp2 Stage 2A GSM8K generations (n = 1,287).

Reads the 7 persisted Stage 2A arm shards referenced by
`studies/clean_neuron_evolution/results/v6/v6_exp2_olmo2_replication_and_capability.json`
and evaluates:
  1. Pre-registered strict line-start `Answer:` pass@1 (exact parity with Stage 2A).
  2. Exploratory inline `Answer:` rescoring on strict-unparsed completions (accepting
     e.g. `Final Answer: Answer: <num>` which fails the line-start regex `^Answer:`).
  3. Exact counts of `Final Answer: Answer:` unparsed generations per arm.
  4. Paired 95% bootstrap CIs (B = 10,000, seed = 42), exact two-sided McNemar p-values,
     and on-both-parsed subgroup comparisons for every key arm pair.

Writes `studies/clean_neuron_evolution/results/v6/v6_exp2_stage2a_format_audit.json`.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP2_JSON = ROOT / "results" / "v6" / "v6_exp2_olmo2_replication_and_capability.json"
OUT_JSON = ROOT / "results" / "v6" / "v6_exp2_stage2a_format_audit.json"

_INLINE_ANSWER_RE = re.compile(r"(?i)Answer:\s*\$?(-?[\d,]+(?:\.\d+)?)")


def _extract_inline_answer(text: str) -> Optional[float]:
    matches = _INLINE_ANSWER_RE.findall(text or "")
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except Exception:
        return None


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)))


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    diff = a.astype(np.float64) - b.astype(np.float64)
    n = len(diff)
    pt = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo95, hi95 = np.percentile(boots, [2.5, 97.5])
    lo90, hi90 = np.percentile(boots, [5.0, 95.0])
    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    return {
        "n": int(n),
        "point_diff": pt,
        "point_diff_pp": pt * 100.0,
        "boot_se_pp": float(boots.std(ddof=1) * 100.0),
        "ci95_pp": [float(lo95 * 100.0), float(hi95 * 100.0)],
        "ci90_pp": [float(lo90 * 100.0), float(hi90 * 100.0)],
        "a_only": a_only,
        "b_only": b_only,
        "exact_mcnemar_p": _exact_mcnemar_p(a_only, b_only),
    }


def _wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def run_audit(exp2_path: Path = EXP2_JSON, out_path: Path = OUT_JSON) -> Dict[str, Any]:
    e2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    shard_paths: Dict[str, str] = e2["stages"]["stage2a"]["arm_shard_paths"]

    arms_strict: Dict[str, np.ndarray] = {}
    arms_rescored: Dict[str, np.ndarray] = {}
    arms_strict_parsed: Dict[str, np.ndarray] = {}
    arms_summary: Dict[str, Any] = {}

    for arm, rel_path in shard_paths.items():
        sp = Path(rel_path)
        if not sp.is_absolute():
            sp = Path(__file__).resolve().parents[3] / rel_path
        payload = json.loads(sp.read_text(encoding="utf-8"))
        recs = payload["result"]["records"]
        n = len(recs)

        strict_arr = np.zeros(n, dtype=np.int8)
        rescored_arr = np.zeros(n, dtype=np.int8)
        parsed_arr = np.zeros(n, dtype=np.int8)
        inline_fa_cnt = 0
        rescored_parsed_cnt = 0

        for i, r in enumerate(recs):
            s_ok = bool(r.get("correct", False))
            strict_arr[i] = 1 if s_ok else 0
            s_parsed = r.get("pred") is not None
            parsed_arr[i] = 1 if s_parsed else 0
            if s_parsed:
                rescored_arr[i] = strict_arr[i]
                rescored_parsed_cnt += 1
            else:
                raw_txt = r.get("raw_text", "") or ""
                if "Final Answer: Answer:" in raw_txt:
                    inline_fa_cnt += 1
                pred_val = _extract_inline_answer(raw_txt)
                if pred_val is not None:
                    rescored_parsed_cnt += 1
                gold_val = r.get("gold")
                try:
                    r_ok = (
                        pred_val is not None
                        and gold_val is not None
                        and abs(float(pred_val) - float(str(gold_val).replace(",", ""))) < 1e-6
                    )
                except Exception:
                    r_ok = False
                rescored_arr[i] = 1 if r_ok else 0

        arms_strict[arm] = strict_arr
        arms_rescored[arm] = rescored_arr
        arms_strict_parsed[arm] = parsed_arr

        k_s = int(strict_arr.sum())
        k_r = int(rescored_arr.sum())
        n_unparsed = int(n - parsed_arr.sum())
        arms_summary[arm] = {
            "n": int(n),
            "strict_correct": k_s,
            "strict_pass_at_1": k_s / n,
            "strict_wilson_ci95": _wilson_ci95(k_s, n),
            "strict_unparsed": n_unparsed,
            "final_answer_double_prefix_unparsed": int(inline_fa_cnt),
            "rescored_correct": k_r,
            "rescored_pass_at_1": k_r / n,
            "rescored_wilson_ci95": _wilson_ci95(k_r, n),
            "rescored_unparsed": int(n - rescored_parsed_cnt),
            "gain_from_rescoring_pp": (k_r - k_s) / n * 100.0,
        }

    # Key pairwise comparisons under both strict and rescored
    key_pairs = [
        ("instruct_donor", "sft_parent"),
        ("full_mlp_weight_swap", "sft_parent"),
        ("zone1_top7.8", "sft_parent"),
        ("zone2_postnorm_matched", "sft_parent"),
        ("full_mlp_wtinterp_global_z1match", "sft_parent"),
        ("rotated_zone1_global_z1match", "sft_parent"),
        ("zone1_top7.8", "zone2_postnorm_matched"),
        ("zone1_top7.8", "full_mlp_wtinterp_global_z1match"),
        ("zone1_top7.8", "rotated_zone1_global_z1match"),
        ("zone1_top7.8", "full_mlp_weight_swap"),
        ("zone1_top7.8", "instruct_donor"),
        ("full_mlp_weight_swap", "instruct_donor"),
    ]
    pairwise: Dict[str, Any] = {}
    for a_name, b_name in key_pairs:
        both_mask = (arms_strict_parsed[a_name] == 1) & (arms_strict_parsed[b_name] == 1)
        pairwise[f"{a_name}__minus__{b_name}"] = {
            "strict": _paired_bootstrap_diff(arms_strict[a_name], arms_strict[b_name]),
            "rescored": _paired_bootstrap_diff(arms_rescored[a_name], arms_rescored[b_name]),
            "both_strict_parsed_subgroup": _paired_bootstrap_diff(
                arms_strict[a_name][both_mask], arms_strict[b_name][both_mask]
            ),
        }

    sft_r = arms_summary["sft_parent"]["rescored_pass_at_1"]
    ins_r = arms_summary["instruct_donor"]["rescored_pass_at_1"]
    margin_r = ins_r - sft_r
    for arm, info in arms_summary.items():
        info["rescored_normalized_recovery"] = float((info["rescored_pass_at_1"] - sft_r) / margin_r)

    out = {
        "audit_label": "exploratory_post_hoc_format_tolerance_deviation",
        "audit_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_exp2_json": str(exp2_path),
        "description": (
            "Post-hoc exploratory audit of all 9,009 V6-Exp2 Stage 2A GSM8K generations "
            "(7 arms x 1,287 held-out items). Strict pre-registered parser requires line-start "
            "`^Answer:`; exploratory rescoring accepts inline `Answer: <num>` (e.g., "
            "`Final Answer: Answer: <num>`) on strict-unparsed outputs only."
        ),
        "donor_margin_strict_pp": (
            arms_summary["instruct_donor"]["strict_pass_at_1"]
            - arms_summary["sft_parent"]["strict_pass_at_1"]
        ) * 100.0,
        "donor_margin_rescored_pp": margin_r * 100.0,
        "arms": arms_summary,
        "pairwise": pairwise,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return out


if __name__ == "__main__":
    res = run_audit()
    print(f"Wrote {OUT_JSON}")
    for arm, info in res["arms"].items():
        print(
            f"  {arm:34s}: strict={info['strict_pass_at_1']*100:6.2f}% ({info['strict_correct']:4d}) "
            f"| rescored={info['rescored_pass_at_1']*100:6.2f}% ({info['rescored_correct']:4d}, "
            f"rec={info['rescored_normalized_recovery']*100:5.1f}%) "
            f"| FA:Ans={info['final_answer_double_prefix_unparsed']:3d}"
        )
