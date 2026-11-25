"""Validity gates, strict newline JSONL sample validation, and verdict computation.

Implements all 7 SCALEREGIME gates with explicit two-sided (lower + upper) bounds
and VOID failure branches:
  1. G_IDENT     - Identity hook parity (< 1e-5 nats)
  2. G_POS_I1    - Positive control for I1 (finite NLL_0 in (0, 15) and dNLL(0.99) in (0.50, 50.0))
  3. G_ORTHO     - Orthogonal transform error < 1e-5 AND |dNLL_rot(p=0)| < 1e-5
  4. G_PREFLIGHT - Goodfire Qwen3.6-35B-A3B top-320 RelDeltaNLL in [0.015, 0.060]
  5. G_POS_I2    - Full probe AUROC >= 0.85 on >= 3/4 domains AND shuffled AUROC in [0.45, 0.55]
  6. G_MATCH_I3  - Random matched control within +-10% on >= 85% of pairs, F_own >= 0.20, identity < 1e-5
  7. G_SAMPLES   - Strict '\n'-only JSONL sample verification (immune to U+2028/U+2029)

Every gate has a registered failing input verified by run_failing_input_suite().
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


ALL_GATE_IDS = (
    "G_IDENT",
    "G_POS_I1",
    "G_ORTHO",
    "G_PREFLIGHT",
    "G_POS_I2",
    "G_MATCH_I3",
    "G_SAMPLES",
)


@dataclass
class GateResult:
    gate_id: str
    status: str  # "PASS" or "VOID"
    passed: bool
    lower_bound: dict[str, Any]
    upper_bound: dict[str, Any]
    observed: dict[str, Any]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def write_jsonl_strict(path: str | Path, records: Sequence[dict[str, Any]]) -> Path:
    """Write JSONL records separated strictly by '\\n' (UTF-8, ensure_ascii=False)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for rec in records:
        encoded = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        if "\n" in encoded or "\r" in encoded:
            raise ValueError("Serialized JSON record unexpectedly contained raw CR/LF")
        lines.append(encoded)
    content = "\n".join(lines) + ("\n" if lines else "")
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    return target


def read_jsonl_strict(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL strictly split on '\\n' (NEVER .splitlines(), which breaks on U+2028/U+2029)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"JSONL sample file not found: {target}")
    with open(target, "r", encoding="utf-8", newline="") as f:
        raw = f.read()
    if raw == "":
        return []
    # Strip a single trailing LF without touching Unicode line separators U+2028/U+2029.
    if raw.endswith("\n"):
        raw = raw[:-1]
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.split("\n"), start=1):
        if line == "":
            raise ValueError(f"Empty line inside JSONL at line {line_no} of {target}")
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no} of {target} is not a JSON object")
        records.append(obj)
    return records


def gate_ident(
    nll_base: float,
    nll_ident: float,
    max_abs_diff: float = 1e-5,
    max_nll: float = 50.0,
) -> GateResult:
    """G_IDENT: Verify identity hook matches unhooked forward pass within < 1e-5 nats."""
    lower = {"abs_diff_min": 0.0, "nll_min": 0.0}
    upper = {"abs_diff_max": float(max_abs_diff), "nll_max": float(max_nll)}
    if not (_is_finite_number(nll_base) and _is_finite_number(nll_ident)):
        return GateResult(
            gate_id="G_IDENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"nll_base": nll_base, "nll_ident": nll_ident, "abs_diff": None},
            reason="VOID: non-finite NLL in identity check",
        )
    abs_diff = abs(float(nll_ident) - float(nll_base))
    obs = {"nll_base": float(nll_base), "nll_ident": float(nll_ident), "abs_diff": abs_diff}
    if not (0.0 <= float(nll_base) < max_nll and 0.0 <= float(nll_ident) < max_nll):
        return GateResult(
            gate_id="G_IDENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: NLL out of finite range [0, {max_nll})",
        )
    if abs_diff >= max_abs_diff:
        return GateResult(
            gate_id="G_IDENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: hook alters unmasked forward pass (|dNLL|={abs_diff:.3e} >= {max_abs_diff:.1e})",
        )
    return GateResult(
        gate_id="G_IDENT",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: identity hook matches raw forward pass",
    )


def gate_pos_i1(
    nll_base: float,
    dnll_p99: float,
    nll_base_low: float = 0.0,
    nll_base_high: float = 15.0,
    dnll_p99_low: float = 0.50,
    dnll_p99_high: float = 50.0,
) -> GateResult:
    """G_POS_I1: Verify baseline NLL_0 in (0, 15) AND extreme ablation dNLL(0.99) in (0.50, 50.0)."""
    lower = {"nll_base_gt": float(nll_base_low), "dnll_p99_gt": float(dnll_p99_low)}
    upper = {"nll_base_lt": float(nll_base_high), "dnll_p99_lt": float(dnll_p99_high)}
    obs = {"nll_base": nll_base, "dnll_p99": dnll_p99}

    if not (_is_finite_number(nll_base) and _is_finite_number(dnll_p99)):
        return GateResult(
            gate_id="G_POS_I1",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason="VOID: non-finite NLL_0 or dNLL(0.99)",
        )

    nb = float(nll_base)
    dp = float(dnll_p99)
    obs = {"nll_base": nb, "dnll_p99": dp}
    if not (nll_base_low < nb < nll_base_high):
        return GateResult(
            gate_id="G_POS_I1",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: baseline NLL_0={nb:.4f} outside ({nll_base_low}, {nll_base_high})",
        )
    if not (dnll_p99_low < dp < dnll_p99_high):
        return GateResult(
            gate_id="G_POS_I1",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"VOID: extreme ablation dNLL(0.99)={dp:.4f} outside "
                f"({dnll_p99_low}, {dnll_p99_high}); hook may be detached or exploded"
            ),
        )
    return GateResult(
        gate_id="G_POS_I1",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: baseline NLL_0 and extreme ablation positive control within bounds",
    )


def gate_ortho(
    ortho_err: float,
    dnll_rot_p0: float,
    tol: float = 1e-5,
    dnll_tol: float | None = None,
) -> GateResult:
    """G_ORTHO: Verify transform orthogonality error < tol AND |dNLL_rot(p=0)| < dnll_tol."""
    eff_dnll_tol = float(tol if dnll_tol is None else dnll_tol)
    lower = {"ortho_err_min": 0.0, "abs_dnll_rot_p0_min": 0.0}
    upper = {"ortho_err_max": float(tol), "abs_dnll_rot_p0_max": eff_dnll_tol}
    if not (_is_finite_number(ortho_err) and _is_finite_number(dnll_rot_p0)):
        return GateResult(
            gate_id="G_ORTHO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"ortho_err": ortho_err, "dnll_rot_p0": dnll_rot_p0},
            reason="VOID: non-finite orthogonality error or dNLL_rot(p=0)",
        )
    oe = float(ortho_err)
    dp0 = abs(float(dnll_rot_p0))
    obs = {"ortho_err": oe, "abs_dnll_rot_p0": dp0}
    if not (0.0 <= oe < tol):
        return GateResult(
            gate_id="G_ORTHO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: rotation transform not orthogonal (err={oe:.3e} >= {tol:.1e})",
        )
    if not (0.0 <= dp0 < eff_dnll_tol):
        return GateResult(
            gate_id="G_ORTHO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: p=0 rotation alters forward pass (|dNLL|={dp0:.3e} >= {eff_dnll_tol:.1e})",
        )
    return GateResult(
        gate_id="G_ORTHO",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: orthogonal transform exact and p=0 rotation invariant",
    )


def gate_preflight(
    rel_dnll_nat: float,
    lower_bound: float = 0.015,
    upper_bound: float = 0.060,
) -> GateResult:
    """G_PREFLIGHT: Verify Goodfire Qwen3.6-35B-A3B top-320 RelDeltaNLL in [0.015, 0.060]."""
    lower = {"rel_dnll_nat_min": float(lower_bound)}
    upper = {"rel_dnll_nat_max": float(upper_bound)}
    if not _is_finite_number(rel_dnll_nat):
        return GateResult(
            gate_id="G_PREFLIGHT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"rel_dnll_nat": rel_dnll_nat},
            reason="VOID: non-finite RelDeltaNLL in preflight",
        )
    val = float(rel_dnll_nat)
    obs = {"rel_dnll_nat": val}
    if not (lower_bound <= val <= upper_bound):
        return GateResult(
            gate_id="G_PREFLIGHT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"VOID: preflight RelDeltaNLL={val:.4f} outside "
                f"[{lower_bound}, {upper_bound}]; halt ladder and debug MoE hook"
            ),
        )
    return GateResult(
        gate_id="G_PREFLIGHT",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: preflight reproduction within [0.015, 0.060]",
    )


def gate_pos_i2(
    full_aurocs: Sequence[float],
    shuffled_aurocs: Sequence[float],
    min_full_auroc: float = 0.85,
    min_domains_passing: int = 3,
    shuf_low: float = 0.45,
    shuf_high: float = 0.55,
) -> GateResult:
    """G_POS_I2: Verify >= 3/4 domains reach full AUROC >= 0.85 AND shuffled AUROC in [0.45, 0.55]."""
    lower = {
        "min_full_auroc": float(min_full_auroc),
        "min_domains_passing": int(min_domains_passing),
        "shuffled_auroc_min": float(shuf_low),
    }
    upper = {
        "max_full_auroc": 1.0,
        "shuffled_auroc_max": float(shuf_high),
    }
    if len(full_aurocs) == 0 or len(full_aurocs) != len(shuffled_aurocs):
        return GateResult(
            gate_id="G_POS_I2",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"full_aurocs": list(full_aurocs), "shuffled_aurocs": list(shuffled_aurocs)},
            reason="VOID: empty or mismatched full/shuffled AUROC lists",
        )
    if not (all(_is_finite_number(a) for a in full_aurocs) and all(_is_finite_number(a) for a in shuffled_aurocs)):
        return GateResult(
            gate_id="G_POS_I2",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"full_aurocs": list(full_aurocs), "shuffled_aurocs": list(shuffled_aurocs)},
            reason="VOID: non-finite AUROC value",
        )

    full_f = [float(a) for a in full_aurocs]
    shuf_f = [float(a) for a in shuffled_aurocs]
    n_pass = sum(1 for a in full_f if min_full_auroc <= a <= 1.0)
    shuf_ok = all(shuf_low <= a <= shuf_high for a in shuf_f)
    full_valid_range = all(0.0 <= a <= 1.0 for a in full_f)
    obs = {
        "full_aurocs": full_f,
        "shuffled_aurocs": shuf_f,
        "n_domains_passing": n_pass,
        "n_domains_total": len(full_f),
    }

    if not full_valid_range:
        return GateResult(
            gate_id="G_POS_I2",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason="VOID: full_auroc outside [0, 1]",
        )
    if n_pass < min_domains_passing:
        return GateResult(
            gate_id="G_POS_I2",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: only {n_pass}/{len(full_f)} domains reached full AUROC >= {min_full_auroc}",
        )
    if not shuf_ok:
        return GateResult(
            gate_id="G_POS_I2",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: shuffled-label AUROC outside [{shuf_low}, {shuf_high}] (possible label leakage)",
        )
    return GateResult(
        gate_id="G_POS_I2",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: I2 positive and shuffled-null probe controls within bounds",
    )


def gate_match_i3(
    act_ratios: Sequence[float],
    wnorm_ratios: Sequence[float],
    f_own_median: float,
    f_ident_abs: float,
    ratio_low: float = 0.90,
    ratio_high: float = 1.10,
    min_match_frac: float = 0.85,
    f_own_low: float = 0.20,
    f_own_high: float = 2.00,
    f_ident_max: float = 1e-5,
) -> GateResult:
    """G_MATCH_I3: Verify +-10% energy & write-norm matching on >= 85% of pairs, F_own, and identity."""
    lower = {
        "ratio_min": float(ratio_low),
        "match_frac_min": float(min_match_frac),
        "f_own_median_min": float(f_own_low),
        "f_ident_abs_min": 0.0,
    }
    upper = {
        "ratio_max": float(ratio_high),
        "match_frac_max": 1.0,
        "f_own_median_max": float(f_own_high),
        "f_ident_abs_max": float(f_ident_max),
    }

    if len(act_ratios) == 0 or len(act_ratios) != len(wnorm_ratios):
        return GateResult(
            gate_id="G_MATCH_I3",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"n_pairs": len(act_ratios)},
            reason="VOID: empty or mismatched act_ratios / wnorm_ratios",
        )
    if not (
        all(_is_finite_number(r) for r in act_ratios)
        and all(_is_finite_number(r) for r in wnorm_ratios)
        and _is_finite_number(f_own_median)
        and _is_finite_number(f_ident_abs)
    ):
        return GateResult(
            gate_id="G_MATCH_I3",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"f_own_median": f_own_median, "f_ident_abs": f_ident_abs},
            reason="VOID: non-finite values in I3 matching gate",
        )

    matched = sum(
        1
        for a, w in zip(act_ratios, wnorm_ratios)
        if (ratio_low <= float(a) <= ratio_high) and (ratio_low <= float(w) <= ratio_high)
    )
    match_frac = matched / len(act_ratios)
    fo = float(f_own_median)
    fi = abs(float(f_ident_abs))
    obs = {
        "n_pairs": len(act_ratios),
        "n_matched": matched,
        "match_frac": match_frac,
        "f_own_median": fo,
        "f_ident_abs": fi,
    }

    if not (min_match_frac <= match_frac <= 1.0):
        return GateResult(
            gate_id="G_MATCH_I3",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: matched random control fraction {match_frac:.3f} < {min_match_frac}",
        )
    if not (f_own_low <= fo <= f_own_high):
        return GateResult(
            gate_id="G_MATCH_I3",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: own-driver ablation F_own={fo:.4f} outside [{f_own_low}, {f_own_high}]",
        )
    if not (0.0 <= fi < f_ident_max):
        return GateResult(
            gate_id="G_MATCH_I3",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: I3 zero-neuron identity drift {fi:.3e} >= {f_ident_max:.1e}",
        )
    return GateResult(
        gate_id="G_MATCH_I3",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: I3 matched control, positive control, and identity check passed",
    )


def gate_samples(
    sample_paths: Sequence[str | Path],
    required_arms: Sequence[str] | None = None,
    min_per_arm: int = 2,
    max_per_arm: int = 100000,
    max_nll: float = 50.0,
) -> GateResult:
    """G_SAMPLES: Strictly validate saved real sample JSONL files split only on '\\n'."""
    lower = {"min_files": 1, "min_per_arm": int(min_per_arm), "nll_min": 0.0}
    upper = {"max_per_arm": int(max_per_arm), "nll_max": float(max_nll)}

    if not sample_paths:
        return GateResult(
            gate_id="G_SAMPLES",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"n_files": 0},
            reason="VOID: no sample JSONL paths provided",
        )

    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    parse_errors: list[str] = []
    required_fields = ("arm", "prompt", "gold_token", "top_token", "gold_prob", "top_prob", "nll", "is_correct")

    for p in sample_paths:
        path = Path(p)
        if not path.is_file():
            parse_errors.append(f"missing:{path}")
            continue
        try:
            recs = read_jsonl_strict(path)
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            parse_errors.append(f"parse_error:{path}:{exc}")
            continue
        for idx, rec in enumerate(recs):
            missing = [f for f in required_fields if f not in rec]
            if missing:
                parse_errors.append(f"missing_fields:{path}[{idx}]:{missing}")
                continue
            if not isinstance(rec["prompt"], str) or len(rec["prompt"]) == 0:
                parse_errors.append(f"empty_prompt:{path}[{idx}]")
                continue
            if not isinstance(rec["gold_token"], str) or not isinstance(rec["top_token"], str):
                parse_errors.append(f"bad_tokens:{path}[{idx}]")
                continue
            if not isinstance(rec["is_correct"], bool):
                parse_errors.append(f"bad_is_correct:{path}[{idx}]")
                continue
            gp, tp, nll = rec["gold_prob"], rec["top_prob"], rec["nll"]
            if not (_is_finite_number(gp) and 0.0 <= float(gp) <= 1.0):
                parse_errors.append(f"bad_gold_prob:{path}[{idx}]")
                continue
            if not (_is_finite_number(tp) and 0.0 <= float(tp) <= 1.0):
                parse_errors.append(f"bad_top_prob:{path}[{idx}]")
                continue
            if not (_is_finite_number(nll) and 0.0 <= float(nll) <= max_nll):
                parse_errors.append(f"bad_nll:{path}[{idx}]")
                continue
            arm = str(rec["arm"])
            records_by_arm.setdefault(arm, []).append(rec)

    arm_counts = {arm: len(recs) for arm, recs in records_by_arm.items()}
    obs: dict[str, Any] = {
        "n_files": len(sample_paths),
        "arm_counts": arm_counts,
        "parse_errors": parse_errors,
    }
    if parse_errors:
        return GateResult(
            gate_id="G_SAMPLES",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: sample validation errors: {parse_errors[:3]}",
        )

    arms_to_check = list(required_arms) if required_arms is not None else sorted(records_by_arm.keys())
    if not arms_to_check:
        return GateResult(
            gate_id="G_SAMPLES",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason="VOID: sample files contain zero arms",
        )

    for arm in arms_to_check:
        recs = records_by_arm.get(arm, [])
        if not (min_per_arm <= len(recs) <= max_per_arm):
            return GateResult(
                gate_id="G_SAMPLES",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed=obs,
                reason=f"VOID: arm '{arm}' has {len(recs)} samples, expected [{min_per_arm}, {max_per_arm}]",
            )
        has_low = any(r.get("bucket") == "low_loss" or r["is_correct"] for r in recs)
        has_high = any(r.get("bucket") == "high_loss" or (not r["is_correct"]) for r in recs)
        if not (has_low and has_high):
            return GateResult(
                gate_id="G_SAMPLES",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed=obs,
                reason=(
                    f"VOID: arm '{arm}' must include at least 1 low-loss/correct "
                    "and 1 high-loss/wrong sample"
                ),
            )

    return GateResult(
        gate_id="G_SAMPLES",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: all sample JSONLs strictly validated",
    )


def compute_verdict(
    gate_results: Sequence[GateResult] | dict[str, GateResult],
    required_gates: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute overall verdict strictly from gate results. Stamps VOID if any required gate fails or is missing."""
    if isinstance(gate_results, dict):
        by_id = dict(gate_results)
    else:
        by_id = {g.gate_id: g for g in gate_results}

    req = list(required_gates) if required_gates is not None else list(by_id.keys())
    if not req:
        return {
            "verdict": "VOID",
            "passed_gates": [],
            "failed_gates": [],
            "missing_gates": [],
            "reason": "VOID: zero gates evaluated",
            "gates": {},
        }

    missing = [gid for gid in req if gid not in by_id]
    passed = [gid for gid in req if gid in by_id and by_id[gid].passed and by_id[gid].status == "PASS"]
    failed = [gid for gid in req if gid in by_id and not (by_id[gid].passed and by_id[gid].status == "PASS")]

    verdict = "PASS" if (not missing and not failed) else "VOID"
    return {
        "verdict": verdict,
        "passed_gates": passed,
        "failed_gates": failed,
        "missing_gates": missing,
        "gates": {gid: g.to_dict() for gid, g in by_id.items()},
    }


def run_failing_input_suite() -> dict[str, Any]:
    """Test ALL 7 registered failing inputs and assert every single gate trips VOID.

    Also verifies that read_jsonl_strict preserves literal U+2028/U+2029 inside JSON strings
    (unlike str.splitlines(), which shatters the line).
    """
    results: dict[str, dict[str, Any]] = {}

    # 1. G_IDENT failing input: 1e-3 additive perturbation
    r_ident = gate_ident(nll_base=2.1000, nll_ident=2.1012)
    assert r_ident.status == "VOID" and not r_ident.passed, f"G_IDENT failed to trip VOID: {r_ident}"
    assert compute_verdict([r_ident])["verdict"] == "VOID"
    results["G_IDENT"] = r_ident.to_dict()

    # 2. G_POS_I1 failing inputs: detached hook (dNLL=0) AND exploded upper bound (dNLL=60)
    r_pos1_low = gate_pos_i1(nll_base=2.10, dnll_p99=0.0)
    r_pos1_high = gate_pos_i1(nll_base=2.10, dnll_p99=60.0)
    assert r_pos1_low.status == "VOID" and r_pos1_high.status == "VOID"
    assert compute_verdict([r_pos1_low])["verdict"] == "VOID"
    results["G_POS_I1"] = r_pos1_low.to_dict()

    # 3. G_ORTHO failing input: Q + 0.05 I produces large orthogonality error
    r_ortho = gate_ortho(ortho_err=0.072, dnll_rot_p0=0.002)
    assert r_ortho.status == "VOID" and not r_ortho.passed
    assert compute_verdict([r_ortho])["verdict"] == "VOID"
    results["G_ORTHO"] = r_ortho.to_dict()

    # 4. G_PREFLIGHT failing inputs: inverted mask (>> 0.060) AND too-small (< 0.015)
    r_pre_high = gate_preflight(rel_dnll_nat=0.450)
    r_pre_low = gate_preflight(rel_dnll_nat=0.002)
    assert r_pre_high.status == "VOID" and r_pre_low.status == "VOID"
    assert compute_verdict([r_pre_high])["verdict"] == "VOID"
    results["G_PREFLIGHT"] = r_pre_high.to_dict()

    # 5. G_POS_I2 failing input: true labels leaked into shuffled branch
    r_pos2 = gate_pos_i2(
        full_aurocs=[0.95, 0.93, 0.91, 0.89],
        shuffled_aurocs=[0.94, 0.50, 0.51, 0.49],
    )
    assert r_pos2.status == "VOID" and not r_pos2.passed
    assert compute_verdict([r_pos2])["verdict"] == "VOID"
    results["G_POS_I2"] = r_pos2.to_dict()

    # 6. G_MATCH_I3 failing input: unstratified random neurons outside +-10% match
    r_match3 = gate_match_i3(
        act_ratios=[0.62, 0.71, 1.35, 0.98, 0.55, 1.41, 0.80, 1.02],
        wnorm_ratios=[0.58, 0.65, 1.40, 0.97, 0.50, 1.50, 0.78, 1.01],
        f_own_median=0.42,
        f_ident_abs=0.0,
    )
    assert r_match3.status == "VOID" and not r_match3.passed
    assert compute_verdict([r_match3])["verdict"] == "VOID"
    results["G_MATCH_I3"] = r_match3.to_dict()

    # 7. G_SAMPLES failing input + strict '\n'-only U+2028/U+2029 check
    with tempfile.TemporaryDirectory() as tmpdir:
        missing_path = Path(tmpdir) / "does_not_exist.jsonl"
        r_samp_missing = gate_samples([missing_path])
        assert r_samp_missing.status == "VOID" and not r_samp_missing.passed
        assert compute_verdict([r_samp_missing])["verdict"] == "VOID"

        # Verify literal U+2028 and U+2029 do NOT break read_jsonl_strict (unlike .splitlines())
        unicode_path = Path(tmpdir) / "unicode_sep.jsonl"
        rec_low = {
            "arm": "native_global",
            "bucket": "low_loss",
            "prompt": "Line A\u2028Line B\u2029Line C",
            "gold_token": "foo",
            "top_token": "foo",
            "gold_prob": 0.85,
            "top_prob": 0.85,
            "nll": 0.1625,
            "is_correct": True,
        }
        rec_high = {
            "arm": "native_global",
            "bucket": "high_loss",
            "prompt": "Hard\u2028prompt\u2029text",
            "gold_token": "bar",
            "top_token": "baz",
            "gold_prob": 0.05,
            "top_prob": 0.60,
            "nll": 2.9957,
            "is_correct": False,
        }
        write_jsonl_strict(unicode_path, [rec_low, rec_high])
        raw_text = unicode_path.read_text(encoding="utf-8")
        # Confirm .splitlines() WOULD have shattered the 2 lines into 6 broken fragments!
        assert len(raw_text.splitlines()) > 2
        parsed = read_jsonl_strict(unicode_path)
        assert len(parsed) == 2
        assert parsed[0]["prompt"] == rec_low["prompt"]
        assert parsed[1]["prompt"] == rec_high["prompt"]
        r_samp_unicode_pass = gate_samples([unicode_path], required_arms=["native_global"])
        assert r_samp_unicode_pass.status == "PASS"

        results["G_SAMPLES"] = r_samp_missing.to_dict()

    # Verify missing required gate also forces VOID verdict
    partial_verdict = compute_verdict({}, required_gates=ALL_GATE_IDS)
    assert partial_verdict["verdict"] == "VOID" and len(partial_verdict["missing_gates"]) == 7

    return {
        "all_7_tripped_void": all(v["status"] == "VOID" for v in results.values())
        and len(results) == 7,
        "unicode_u2028_u2029_strict_split_verified": True,
        "n_gates_tested": len(results),
        "gates": results,
    }
