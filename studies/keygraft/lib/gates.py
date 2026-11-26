"""Strict JSONL I/O, scale-normalized parity gates, and KEYGRAFT Phase 0/1/2 gate evaluators.

Implements:
  - write_jsonl_strict / read_jsonl_strict: strict '\n'-only JSONL (NEVER .splitlines(),
    which breaks on Unicode line separators U+2028 / U+2029).
  - GateResult & compute_verdict: uniform 3-state ("PASS", "FAIL", "VOID") gating structure
    that never silently overwrites duplicate gate_ids across directions/scopes.
  - gate_parity_rel: scale-normalized parity gate |diff| <= max(abs_floor, rel_tol * |base_val|).
  - KEYGRAFT pre-registered hard gates (SPEC.md §4):
      * G0_REPRO      (gate_g0_repro): Plato's Key anchor reproduction + controls <= 3%.
      * G0_IDENT      (gate_g0_ident): Identity parity < 1e-5 for swap & full-MLP hooks.
      * G0_PLANTED    (gate_g0_planted): Gauge-rotated twin positive control (>= 90% recovery,
                        both square d_A == d_B and semi-orthogonal d_A != d_B).
      * G2_N_ABSENT   (gate_g2_n_absent): >= 300 verified truly absent facts & swap ceiling <= 3%.
      * G2_VIABILITY  (gate_viability_floor): Ret_known >= 0.90, Ret_same_rel >= 0.85, KL_wiki <= 0.15.
"""

from __future__ import annotations

import json
import math
import numbers
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


KEYGRAFT_PHASE0_GATES = (
    "G0_REPRO",
    "G0_IDENT",
    "G0_PLANTED",
)

KEYGRAFT_PHASE2_GATES = (
    "G2_N_ABSENT",
    "G2_VIABILITY",
)


@dataclass
class GateResult:
    gate_id: str
    status: str  # "PASS", "FAIL", or "VOID"
    passed: bool
    lower_bound: dict[str, Any]
    upper_bound: dict[str, Any]
    observed: dict[str, Any]
    reason: str
    scope: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _is_finite_number(x: Any) -> bool:
    if _is_bool(x):
        return False
    if isinstance(x, numbers.Real):
        return math.isfinite(float(x))
    return False


def _is_integral_number(x: Any) -> bool:
    if _is_bool(x):
        return False
    return isinstance(x, numbers.Integral)


def _in_unit_interval(val: float) -> bool:
    return 0.0 <= val <= 1.0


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
        raise FileNotFoundError(f"JSONL file not found: {target}")
    with open(target, "r", encoding="utf-8", newline="") as f:
        raw = f.read()
    if raw == "":
        return []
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


def gate_parity_rel(
    abs_diff: float,
    base_val: float,
    abs_floor: float = 1e-5,
    rel_tol: float = 1e-4,
    gate_id: str = "G_PARITY_REL",
    *,
    scope: str | None = None,
) -> GateResult:
    """Scale-normalized parity gate: pass iff 0 <= abs_diff <= max(abs_floor, rel_tol * |base_val|)."""
    lower = {"abs_diff_min": 0.0}
    upper = {"abs_floor": float(abs_floor), "rel_tol": float(rel_tol)}

    if not (
        _is_finite_number(abs_diff)
        and _is_finite_number(base_val)
        and _is_finite_number(abs_floor)
        and _is_finite_number(rel_tol)
    ):
        return GateResult(
            gate_id=gate_id,
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"abs_diff": abs_diff, "base_val": base_val},
            reason="VOID: non-finite input to gate_parity_rel",
            scope=scope,
        )

    ad = float(abs_diff)
    bv = float(base_val)
    af = float(abs_floor)
    rt = float(rel_tol)
    if af < 0.0 or rt < 0.0:
        raise ValueError(f"abs_floor ({af}) and rel_tol ({rt}) must be non-negative")

    eff_tol = max(af, rt * abs(bv))
    rel_diff = ad / max(abs(bv), 1e-30)
    upper["effective_tol"] = eff_tol
    obs = {
        "abs_diff": ad,
        "base_val": bv,
        "rel_diff": rel_diff,
        "effective_tol": eff_tol,
    }

    if ad < 0.0:
        return GateResult(
            gate_id=gate_id,
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: negative abs_diff={ad:.3e} is invalid",
            scope=scope,
        )
    if ad > eff_tol:
        return GateResult(
            gate_id=gate_id,
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"FAIL: parity discrepancy {ad:.3e} exceeds effective_tol={eff_tol:.3e} "
                f"(abs_floor={af:.1e}, rel_tol={rt:.1e}, |base|={abs(bv):.3e})"
            ),
            scope=scope,
        )
    return GateResult(
        gate_id=gate_id,
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: scale-normalized parity within tolerance",
        scope=scope,
    )


def gate_g0_repro(
    rot_acc_multi: float,
    self_acc_multi: float,
    control_accs: Mapping[str, float],
    n_eval: int,
    *,
    rot_low: float = 0.28,
    rot_high: float = 0.45,
    self_low: float = 0.45,
    self_high: float = 0.68,
    min_retention_ratio: float = 0.55,
    max_control_acc: float = 0.03,
    min_n_eval: int = 1000,
    required_controls: Sequence[str] = ("random_orth_R", "shuffled_R", "wrong_subject_same_rel"),
    scope: str | None = None,
) -> GateResult:
    """G0_REPRO (SPEC.md §4 Phase 0.1): Exact Plato's Key anchor reproduction gate."""
    lower = {
        "rot_acc_multi_min": float(rot_low),
        "self_acc_multi_min": float(self_low),
        "retention_ratio_min": float(min_retention_ratio),
        "n_eval_min": int(min_n_eval),
        "control_acc_min": 0.0,
    }
    upper = {
        "rot_acc_multi_max": float(rot_high),
        "self_acc_multi_max": float(self_high),
        "control_acc_max": float(max_control_acc),
    }

    if not (_is_finite_number(rot_acc_multi) and _is_finite_number(self_acc_multi)):
        return GateResult(
            gate_id="G0_REPRO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"rot_acc_multi": rot_acc_multi, "self_acc_multi": self_acc_multi, "n_eval": n_eval},
            reason="VOID: non-finite rot_acc_multi or self_acc_multi",
            scope=scope,
        )
    if not _is_integral_number(n_eval):
        return GateResult(
            gate_id="G0_REPRO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"n_eval": n_eval},
            reason="VOID: n_eval must be an integer",
            scope=scope,
        )

    missing_ctrls = [c for c in required_controls if c not in control_accs]
    if missing_ctrls:
        return GateResult(
            gate_id="G0_REPRO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"missing_controls": missing_ctrls, "control_accs": dict(control_accs)},
            reason=f"VOID: missing required controls {missing_ctrls}",
            scope=scope,
        )

    for cname, cval in control_accs.items():
        if not _is_finite_number(cval):
            return GateResult(
                gate_id="G0_REPRO",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed={"control_accs": dict(control_accs)},
                reason=f"VOID: non-finite control accuracy for '{cname}'",
                scope=scope,
            )

    rot_f = float(rot_acc_multi)
    self_f = float(self_acc_multi)
    ctrl_f = {str(k): float(v) for k, v in control_accs.items()}
    ret_ratio = rot_f / self_f if self_f > 0.0 else float("nan")
    max_ctrl_obs = max(ctrl_f.values()) if ctrl_f else 0.0
    min_ctrl_obs = min(ctrl_f.values()) if ctrl_f else 0.0
    obs = {
        "rot_acc_multi": rot_f,
        "self_acc_multi": self_f,
        "retention_ratio": ret_ratio,
        "control_accs": ctrl_f,
        "max_control_acc": max_ctrl_obs,
        "n_eval": int(n_eval),
    }

    # Domain validity checks -> VOID
    if not (_in_unit_interval(rot_f) and _in_unit_interval(self_f)):
        return GateResult(
            gate_id="G0_REPRO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: accuracy outside [0, 1] (rot={rot_f}, self={self_f})",
            scope=scope,
        )
    out_of_domain_ctrls = {k: v for k, v in ctrl_f.items() if not _in_unit_interval(v)}
    if out_of_domain_ctrls:
        return GateResult(
            gate_id="G0_REPRO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: control accuracy outside [0, 1]: {out_of_domain_ctrls}",
            scope=scope,
        )
    if int(n_eval) < int(min_n_eval):
        return GateResult(
            gate_id="G0_REPRO",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: underpowered n_eval={int(n_eval)} < min_n_eval={min_n_eval}",
            scope=scope,
        )

    # Empirical threshold checks -> FAIL
    if not (rot_low <= rot_f <= rot_high):
        return GateResult(
            gate_id="G0_REPRO",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: rot_acc_multi={rot_f:.4f} outside [{rot_low}, {rot_high}]",
            scope=scope,
        )
    if not (self_low <= self_f <= self_high):
        return GateResult(
            gate_id="G0_REPRO",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: self_acc_multi={self_f:.4f} outside [{self_low}, {self_high}]",
            scope=scope,
        )
    if not (math.isfinite(ret_ratio) and ret_ratio >= min_retention_ratio):
        return GateResult(
            gate_id="G0_REPRO",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: retention_ratio={ret_ratio:.4f} < {min_retention_ratio}",
            scope=scope,
        )
    if min_ctrl_obs < 0.0 or max_ctrl_obs > max_control_acc:
        bad = {k: v for k, v in ctrl_f.items() if v < 0.0 or v > max_control_acc}
        return GateResult(
            gate_id="G0_REPRO",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: controls exceeded max_control_acc={max_control_acc}: {bad}",
            scope=scope,
        )

    return GateResult(
        gate_id="G0_REPRO",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: Plato's Key anchor reproduction and all controls within pre-registered bounds",
        scope=scope,
    )


def gate_g0_ident(
    max_abs_logit_diff_swap: float,
    max_abs_logit_diff_mlp: float,
    *,
    max_logit_tol: float = 1e-5,
    moe_unhooked_nll_diff: float | None = None,
    moe_unhooked_nll_tol: float = 2e-3,
    scope: str | None = None,
) -> GateResult:
    """G0_IDENT (SPEC.md §4 Phase 0.2): Exact donor->donor identity parity for swap & MLP hooks."""
    lower = {"max_abs_logit_diff_min": 0.0}
    upper: dict[str, Any] = {"max_logit_tol": float(max_logit_tol)}
    if moe_unhooked_nll_diff is not None:
        upper["moe_unhooked_nll_tol"] = float(moe_unhooked_nll_tol)

    if not (_is_finite_number(max_abs_logit_diff_swap) and _is_finite_number(max_abs_logit_diff_mlp)):
        return GateResult(
            gate_id="G0_IDENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={
                "max_abs_logit_diff_swap": max_abs_logit_diff_swap,
                "max_abs_logit_diff_mlp": max_abs_logit_diff_mlp,
            },
            reason="VOID: non-finite identity logit discrepancy",
            scope=scope,
        )
    if moe_unhooked_nll_diff is not None and not _is_finite_number(moe_unhooked_nll_diff):
        return GateResult(
            gate_id="G0_IDENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"moe_unhooked_nll_diff": moe_unhooked_nll_diff},
            reason="VOID: non-finite MoE unhooked NLL discrepancy",
            scope=scope,
        )

    d_swap = float(max_abs_logit_diff_swap)
    d_mlp = float(max_abs_logit_diff_mlp)
    obs: dict[str, Any] = {
        "max_abs_logit_diff_swap": d_swap,
        "max_abs_logit_diff_mlp": d_mlp,
    }
    if moe_unhooked_nll_diff is not None:
        obs["moe_unhooked_nll_diff"] = float(moe_unhooked_nll_diff)

    if d_swap < 0.0 or d_mlp < 0.0 or (moe_unhooked_nll_diff is not None and float(moe_unhooked_nll_diff) < 0.0):
        return GateResult(
            gate_id="G0_IDENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason="VOID: negative discrepancy value is invalid",
            scope=scope,
        )

    if d_swap >= max_logit_tol:
        return GateResult(
            gate_id="G0_IDENT",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: activation swap identity drift {d_swap:.3e} >= {max_logit_tol:.1e}",
            scope=scope,
        )
    if d_mlp >= max_logit_tol:
        return GateResult(
            gate_id="G0_IDENT",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: full-MLP graft identity drift {d_mlp:.3e} >= {max_logit_tol:.1e}",
            scope=scope,
        )
    if moe_unhooked_nll_diff is not None and float(moe_unhooked_nll_diff) >= moe_unhooked_nll_tol:
        return GateResult(
            gate_id="G0_IDENT",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"FAIL: MoE unhooked grouped_mm NLL drift {float(moe_unhooked_nll_diff):.3e} "
                f">= {moe_unhooked_nll_tol:.1e}"
            ),
            scope=scope,
        )

    return GateResult(
        gate_id="G0_IDENT",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason="PASS: exact identity parity verified for both swap and full-MLP graft hooks",
        scope=scope,
    )


def gate_g0_planted(
    twin_max_logit_diff: float,
    subspace_recovery_err: float,
    scale_err: float,
    ablated_base_acc: float,
    graft_recovery_acc_sq: float,
    wrong_orth_acc_sq: float,
    *,
    graft_recovery_acc_semi: float | None = None,
    wrong_orth_acc_semi: float | None = None,
    max_twin_logit_diff: float = 1e-4,
    max_subspace_err: float = 1e-3,
    max_scale_err: float = 1e-3,
    max_ablated_base_acc: float = 0.02,
    min_graft_recovery_acc: float = 0.90,
    max_wrong_orth_acc: float = 0.03,
    require_optional: bool = True,
    scope: str | None = None,
) -> GateResult:
    """G0_PLANTED (SPEC.md §4 Phase 0.3): Exact planted-rotation positive control (square + semi-orth)."""
    lower = {
        "graft_recovery_acc_min": float(min_graft_recovery_acc),
    }
    upper = {
        "twin_max_logit_diff_max": float(max_twin_logit_diff),
        "subspace_recovery_err_max": float(max_subspace_err),
        "scale_err_max": float(max_scale_err),
        "ablated_base_acc_max": float(max_ablated_base_acc),
        "wrong_orth_acc_max": float(max_wrong_orth_acc),
    }

    if require_optional and (graft_recovery_acc_semi is None or wrong_orth_acc_semi is None):
        return GateResult(
            gate_id="G0_PLANTED",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={
                "graft_recovery_acc_semi": graft_recovery_acc_semi,
                "wrong_orth_acc_semi": wrong_orth_acc_semi,
            },
            reason=(
                "VOID: semi-orthogonal (d_A != d_B) sub-test 0.3c inputs are required "
                "(pass require_optional=False to evaluate square-only)"
            ),
            scope=scope,
        )

    vals_to_check: dict[str, Any] = {
        "twin_max_logit_diff": twin_max_logit_diff,
        "subspace_recovery_err": subspace_recovery_err,
        "scale_err": scale_err,
        "ablated_base_acc": ablated_base_acc,
        "graft_recovery_acc_sq": graft_recovery_acc_sq,
        "wrong_orth_acc_sq": wrong_orth_acc_sq,
    }
    if graft_recovery_acc_semi is not None:
        vals_to_check["graft_recovery_acc_semi"] = graft_recovery_acc_semi
    if wrong_orth_acc_semi is not None:
        vals_to_check["wrong_orth_acc_semi"] = wrong_orth_acc_semi

    for k, v in vals_to_check.items():
        if not _is_finite_number(v):
            return GateResult(
                gate_id="G0_PLANTED",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed=vals_to_check,
                reason=f"VOID: non-finite value for '{k}' in G0_PLANTED",
                scope=scope,
            )

    obs = {k: float(v) for k, v in vals_to_check.items()}
    # Domain checks -> VOID
    for err_key in ("twin_max_logit_diff", "subspace_recovery_err", "scale_err"):
        if obs[err_key] < 0.0:
            return GateResult(
                gate_id="G0_PLANTED",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed=obs,
                reason=f"VOID: negative error metric {err_key}={obs[err_key]}",
                scope=scope,
            )
    acc_keys = [
        k
        for k in (
            "ablated_base_acc",
            "graft_recovery_acc_sq",
            "wrong_orth_acc_sq",
            "graft_recovery_acc_semi",
            "wrong_orth_acc_semi",
        )
        if k in obs
    ]
    for acc_k in acc_keys:
        if not _in_unit_interval(obs[acc_k]):
            return GateResult(
                gate_id="G0_PLANTED",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed=obs,
                reason=f"VOID: accuracy {acc_k}={obs[acc_k]} outside [0, 1]",
                scope=scope,
            )

    # Threshold checks -> FAIL
    if obs["twin_max_logit_diff"] >= max_twin_logit_diff:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: gauge-rotated twin logit diff {obs['twin_max_logit_diff']:.3e} >= {max_twin_logit_diff:.1e}",
            scope=scope,
        )
    if obs["subspace_recovery_err"] >= max_subspace_err:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: Procrustes subspace recovery err {obs['subspace_recovery_err']:.3e} >= {max_subspace_err:.1e}",
            scope=scope,
        )
    if obs["scale_err"] >= max_scale_err:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: Procrustes scale error |s-1|={obs['scale_err']:.3e} >= {max_scale_err:.1e}",
            scope=scope,
        )
    if obs["ablated_base_acc"] > max_ablated_base_acc:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: ablated twin retained acc {obs['ablated_base_acc']:.4f} > {max_ablated_base_acc}",
            scope=scope,
        )
    if obs["graft_recovery_acc_sq"] < min_graft_recovery_acc:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"FAIL: square planted graft recovery {obs['graft_recovery_acc_sq']:.4f} "
                f"< {min_graft_recovery_acc}"
            ),
            scope=scope,
        )
    if obs["wrong_orth_acc_sq"] > max_wrong_orth_acc:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: square wrong-orth control acc {obs['wrong_orth_acc_sq']:.4f} > {max_wrong_orth_acc}",
            scope=scope,
        )
    if graft_recovery_acc_semi is not None and obs["graft_recovery_acc_semi"] < min_graft_recovery_acc:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"FAIL: semi-orthogonal (d_A != d_B) planted graft recovery "
                f"{obs['graft_recovery_acc_semi']:.4f} < {min_graft_recovery_acc}"
            ),
            scope=scope,
        )
    if wrong_orth_acc_semi is not None and obs["wrong_orth_acc_semi"] > max_wrong_orth_acc:
        return GateResult(
            gate_id="G0_PLANTED",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"FAIL: semi-orthogonal wrong-orth control acc "
                f"{obs['wrong_orth_acc_semi']:.4f} > {max_wrong_orth_acc}"
            ),
            scope=scope,
        )

    semi_evaluated = (graft_recovery_acc_semi is not None) and (wrong_orth_acc_semi is not None)
    reason = (
        f"PASS: square + semi-orthogonal planted controls recovered >= {min_graft_recovery_acc:.0%} "
        f"(ablated_base_acc={obs['ablated_base_acc']:.4f}, wrong_orth <= {max_wrong_orth_acc:.2%})"
        if semi_evaluated
        else (
            f"PASS (square only; semi-orthogonal sub-test 0.3c omitted): "
            f"recovered={obs['graft_recovery_acc_sq']:.4f}, ablated_base_acc={obs['ablated_base_acc']:.4f}"
        )
    )
    return GateResult(
        gate_id="G0_PLANTED",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason=reason,
        scope=scope,
    )


def gate_g2_n_absent(
    n_absent: int,
    platos_key_swap_acc: float | None = None,
    *,
    min_n_absent: int = 300,
    max_swap_acc: float = 0.03,
    require_optional: bool = True,
    scope: str | None = None,
) -> GateResult:
    """G2_N_ABSENT (SPEC.md §2.2 & §4.2): Minimum truly-absent sample power & Plato's Key ceiling."""
    lower = {"n_absent_min": int(min_n_absent)}
    upper: dict[str, Any] = {"platos_key_swap_acc_max": float(max_swap_acc)}

    if not _is_integral_number(n_absent):
        return GateResult(
            gate_id="G2_N_ABSENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"n_absent": n_absent},
            reason="VOID: n_absent must be an integer",
            scope=scope,
        )
    if require_optional and platos_key_swap_acc is None:
        return GateResult(
            gate_id="G2_N_ABSENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"n_absent": int(n_absent), "platos_key_swap_acc": None},
            reason=(
                "VOID: platos_key_swap_acc ceiling check is required "
                "(pass require_optional=False for pre-eval sample count screening only)"
            ),
            scope=scope,
        )
    if platos_key_swap_acc is not None and not _is_finite_number(platos_key_swap_acc):
        return GateResult(
            gate_id="G2_N_ABSENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"n_absent": int(n_absent), "platos_key_swap_acc": platos_key_swap_acc},
            reason="VOID: non-finite platos_key_swap_acc",
            scope=scope,
        )

    n_abs_int = int(n_absent)
    obs: dict[str, Any] = {"n_absent": n_abs_int}
    if platos_key_swap_acc is not None:
        swap_f = float(platos_key_swap_acc)
        obs["platos_key_swap_acc"] = swap_f
        if not _in_unit_interval(swap_f):
            return GateResult(
                gate_id="G2_N_ABSENT",
                status="VOID",
                passed=False,
                lower_bound=lower,
                upper_bound=upper,
                observed=obs,
                reason=f"VOID: platos_key_swap_acc={swap_f} outside [0, 1]",
                scope=scope,
            )

    if n_abs_int < min_n_absent:
        return GateResult(
            gate_id="G2_N_ABSENT",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: underpowered n_absent={n_abs_int} < mandatory floor {min_n_absent}",
            scope=scope,
        )
    if platos_key_swap_acc is not None and float(platos_key_swap_acc) > max_swap_acc:
        return GateResult(
            gate_id="G2_N_ABSENT",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=(
                f"FAIL: platos_key_act_swap={float(platos_key_swap_acc):.4f} > {max_swap_acc} "
                "(facts may contain dark memories rather than truly absent knowledge)"
            ),
            scope=scope,
        )

    reason = (
        "PASS: TEST_TRULY_ABSENT clears power floor and Plato's Key ceiling"
        if platos_key_swap_acc is not None
        else "PASS (sample power only; platos_key_swap_acc not evaluated)"
    )
    return GateResult(
        gate_id="G2_N_ABSENT",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason=reason,
        scope=scope,
    )


def gate_viability_floor(
    ret_known: float,
    kl_wiki: float,
    *,
    ret_same_rel: float | None = None,
    min_ret_known: float = 0.90,
    min_ret_same_rel: float = 0.85,
    max_kl_wiki: float = 0.15,
    kl_neg_tol: float = 1e-6,
    require_optional: bool = True,
    scope: str | None = None,
) -> GateResult:
    """G2_VIABILITY (SPEC.md §4.3): Clean-transplant viability floor (Ret_known >= 0.90, KL_wiki <= 0.15)."""
    lower: dict[str, Any] = {
        "ret_known_min": float(min_ret_known),
        "ret_same_rel_min": float(min_ret_same_rel),
        "kl_wiki_min": -float(kl_neg_tol),
    }
    upper = {"ret_known_max": 1.0, "ret_same_rel_max": 1.0, "kl_wiki_max": float(max_kl_wiki)}

    if require_optional and ret_same_rel is None:
        return GateResult(
            gate_id="G2_VIABILITY",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"ret_known": ret_known, "kl_wiki": kl_wiki, "ret_same_rel": None},
            reason=(
                "VOID: ret_same_rel is required by SPEC.md §4.3 viability floor "
                "(pass require_optional=False to waive)"
            ),
            scope=scope,
        )

    if not (_is_finite_number(ret_known) and _is_finite_number(kl_wiki)):
        return GateResult(
            gate_id="G2_VIABILITY",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"ret_known": ret_known, "kl_wiki": kl_wiki, "ret_same_rel": ret_same_rel},
            reason="VOID: non-finite ret_known or kl_wiki",
            scope=scope,
        )
    if ret_same_rel is not None and not _is_finite_number(ret_same_rel):
        return GateResult(
            gate_id="G2_VIABILITY",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed={"ret_known": ret_known, "kl_wiki": kl_wiki, "ret_same_rel": ret_same_rel},
            reason="VOID: non-finite ret_same_rel",
            scope=scope,
        )

    rk = float(ret_known)
    kw_raw = float(kl_wiki)
    obs: dict[str, Any] = {"ret_known": rk, "kl_wiki_raw": kw_raw}
    if ret_same_rel is not None:
        rsr = float(ret_same_rel)
        obs["ret_same_rel"] = rsr
    else:
        rsr = None

    # Domain checks -> VOID
    if not _in_unit_interval(rk):
        return GateResult(
            gate_id="G2_VIABILITY",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: Ret_known={rk} outside [0, 1]",
            scope=scope,
        )
    if rsr is not None and not _in_unit_interval(rsr):
        return GateResult(
            gate_id="G2_VIABILITY",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: Ret_same_rel={rsr} outside [0, 1]",
            scope=scope,
        )
    if kw_raw < -float(kl_neg_tol):
        return GateResult(
            gate_id="G2_VIABILITY",
            status="VOID",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"VOID: KL_wiki={kw_raw:.6e} < -{kl_neg_tol:.1e} (invalid negative KL)",
            scope=scope,
        )

    # Clamp tiny fp32 rounding artifact in [-kl_neg_tol, 0) to 0.0 for reporting.
    kw = 0.0 if kw_raw < 0.0 else kw_raw
    obs["kl_wiki"] = kw

    # Empirical viability threshold checks -> FAIL
    if rk < min_ret_known:
        return GateResult(
            gate_id="G2_VIABILITY",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: Ret_known={rk:.4f} < viability floor {min_ret_known}",
            scope=scope,
        )
    if rsr is not None and rsr < min_ret_same_rel:
        return GateResult(
            gate_id="G2_VIABILITY",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: Ret_same_rel={rsr:.4f} < viability floor {min_ret_same_rel}",
            scope=scope,
        )
    if kw > max_kl_wiki:
        return GateResult(
            gate_id="G2_VIABILITY",
            status="FAIL",
            passed=False,
            lower_bound=lower,
            upper_bound=upper,
            observed=obs,
            reason=f"FAIL: KL_wiki={kw:.4f} nats > viability ceiling {max_kl_wiki}",
            scope=scope,
        )

    reason = (
        "PASS: clean-transplant viability floor satisfied (Ret_known, Ret_same_rel, KL_wiki)"
        if rsr is not None
        else "PASS (Ret_known & KL_wiki only; ret_same_rel not evaluated)"
    )
    return GateResult(
        gate_id="G2_VIABILITY",
        status="PASS",
        passed=True,
        lower_bound=lower,
        upper_bound=upper,
        observed=obs,
        reason=reason,
        scope=scope,
    )


def compute_verdict(
    gate_results: Sequence[GateResult] | Mapping[str, GateResult],
    required_gates: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute overall verdict strictly across ALL gate instances without dropping duplicates.

    - Duplicate gate_ids (e.g. G2_N_ABSENT evaluated for two transfer directions) are grouped
      and NEVER overwritten: a gate_id passes iff ALL of its instances pass.
    - Status precedence: any missing or VOID required gate -> "VOID"; else any FAIL -> "FAIL";
      else "PASS".
    """
    if isinstance(gate_results, Mapping):
        instances: list[GateResult] = list(gate_results.values())
    else:
        instances = list(gate_results)

    grouped: dict[str, list[GateResult]] = {}
    for g in instances:
        grouped.setdefault(g.gate_id, []).append(g)

    req = list(dict.fromkeys(required_gates)) if required_gates is not None else list(grouped.keys())
    if not req:
        return {
            "verdict": "VOID",
            "passed_gates": [],
            "failed_gates": [],
            "void_gates": [],
            "missing_gates": [],
            "reason": "VOID: zero gates evaluated",
            "gates": {},
            "gate_instances": [],
        }

    missing = [gid for gid in req if gid not in grouped]
    passed: list[str] = []
    failed: list[str] = []
    voided: list[str] = []

    for gid in req:
        if gid not in grouped:
            continue
        grp = grouped[gid]
        if any(g.status == "VOID" for g in grp):
            voided.append(gid)
        elif all(g.passed and g.status == "PASS" for g in grp):
            passed.append(gid)
        else:
            failed.append(gid)

    if missing or voided:
        verdict = "VOID"
    elif failed:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    # Build non-overwriting keyed map of all instances (unique key per duplicate instance).
    gates_dict: dict[str, dict[str, Any]] = {}
    for gid, grp in grouped.items():
        if len(grp) == 1:
            key = f"{gid}:{grp[0].scope}" if grp[0].scope else gid
            gates_dict[key] = grp[0].to_dict()
        else:
            for idx, g in enumerate(grp):
                suffix = g.scope if g.scope else str(idx)
                key = f"{gid}:{suffix}"
                if key in gates_dict:
                    key = f"{gid}:{suffix}#{idx}"
                gates_dict[key] = g.to_dict()

    return {
        "verdict": verdict,
        "passed_gates": passed,
        "failed_gates": failed,
        "void_gates": voided,
        "missing_gates": missing,
        "gates": gates_dict,
        "gate_instances": [g.to_dict() for g in instances],
    }


# Convenience aliases matching pre-registered gate IDs
G0_REPRO = gate_g0_repro
G0_IDENT = gate_g0_ident
G0_PLANTED = gate_g0_planted
G2_N_ABSENT = gate_g2_n_absent
G2_VIABILITY = gate_viability_floor


def run_gate_self_tests() -> dict[str, bool]:
    """Verify every KEYGRAFT gate passes, distinguishes FAIL vs VOID, handles duplicates & U+2028/U+2029."""
    # Scale-normalized parity + numpy float32 acceptance
    assert gate_parity_rel(np.float32(1e-6), np.float32(10.0), abs_floor=1e-5, rel_tol=1e-4).passed
    r_par_fail = gate_parity_rel(5e-3, 10.0, abs_floor=1e-5, rel_tol=1e-4)
    assert not r_par_fail.passed and r_par_fail.status == "FAIL"

    ctrls_ok = {
        "random_orth_R": np.float32(0.01),
        "shuffled_R": np.float64(0.012),
        "wrong_subject_same_rel": 0.02,
    }
    assert gate_g0_repro(np.float32(0.35), np.float32(0.57), ctrls_ok, n_eval=np.int64(1000)).passed
    assert gate_g0_repro(0.10, 0.57, ctrls_ok, n_eval=1000).status == "FAIL"
    assert gate_g0_repro(0.35, 0.57, ctrls_ok, n_eval=500).status == "VOID"
    assert gate_g0_repro(1.20, 0.57, ctrls_ok, n_eval=1000).status == "VOID"
    assert gate_g0_repro(0.35, 0.57, {**ctrls_ok, "shuffled_R": 0.05}, n_eval=1000).status == "FAIL"

    assert gate_g0_ident(np.float32(1e-6), np.float32(2e-6)).passed
    assert gate_g0_ident(2e-5, 1e-6).status == "FAIL"
    assert gate_g0_ident(-1e-6, 1e-6).status == "VOID"

    assert gate_g0_planted(
        1e-5, 1e-5, 1e-5, 0.0, 0.95, 0.01, graft_recovery_acc_semi=0.92, wrong_orth_acc_semi=0.01
    ).passed
    assert gate_g0_planted(1e-5, 1e-5, 1e-5, 0.0, 0.95, 0.01).status == "VOID"  # missing required semi
    r_sq_only = gate_g0_planted(1e-5, 1e-5, 1e-5, 0.0, 0.95, 0.01, require_optional=False)
    assert r_sq_only.passed and "omitted" in r_sq_only.reason
    assert gate_g0_planted(1e-5, 1e-5, 1e-5, 0.03, 0.95, 0.01, require_optional=False).status == "FAIL"
    assert gate_g0_planted(
        1e-5, 1e-5, 1e-5, 0.0, 0.95, 0.01, graft_recovery_acc_semi=0.70, wrong_orth_acc_semi=0.01
    ).status == "FAIL"

    assert gate_g2_n_absent(350, platos_key_swap_acc=0.02).passed
    assert gate_g2_n_absent(350).status == "VOID"
    r_n_only = gate_g2_n_absent(350, require_optional=False)
    assert r_n_only.passed and "not evaluated" in r_n_only.reason
    assert gate_g2_n_absent(250, platos_key_swap_acc=0.02).status == "VOID"
    assert gate_g2_n_absent(350, platos_key_swap_acc=0.08).status == "FAIL"

    assert gate_viability_floor(0.95, 0.08, ret_same_rel=0.90).passed
    r_kl_eps = gate_viability_floor(0.95, -5e-7, ret_same_rel=0.90)
    assert r_kl_eps.passed and r_kl_eps.observed["kl_wiki"] == 0.0
    assert gate_viability_floor(0.95, -1e-4, ret_same_rel=0.90).status == "VOID"
    assert gate_viability_floor(1.05, 0.08, ret_same_rel=0.90).status == "VOID"
    assert gate_viability_floor(0.95, 0.08).status == "VOID"
    assert gate_viability_floor(0.85, 0.08, ret_same_rel=0.90).status == "FAIL"
    assert gate_viability_floor(0.95, 0.25, ret_same_rel=0.90).status == "FAIL"

    # Duplicate gate_id protection (G1): failing dir A must NEVER be overwritten by passing dir B!
    v_dup = compute_verdict(
        [
            gate_g2_n_absent(350, platos_key_swap_acc=0.09, scope="llama_to_qwen"),
            gate_g2_n_absent(350, platos_key_swap_acc=0.01, scope="qwen_to_llama"),
        ],
        required_gates=["G2_N_ABSENT"],
    )
    assert v_dup["verdict"] == "FAIL"
    assert "G2_N_ABSENT" in v_dup["failed_gates"]
    assert len(v_dup["gate_instances"]) == 2
    assert len(v_dup["gates"]) == 2

    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir) / "u2028.jsonl"
        recs = [{"text": "a\u2028b\u2029c", "ok": True}, {"text": "d\u2028e", "ok": False}]
        write_jsonl_strict(p, recs)
        assert len(p.read_text(encoding="utf-8").splitlines()) > 2
        assert read_jsonl_strict(p) == recs

    return {"all_passed": True}
