"""Frozen canonical output schema contract for KEYGRAFT v4 (and future parallel builders).

Locks canonical field names and validation across `exp12`, `exp34`, `exp5_moe`,
`exp6_cascade`, `exp7_swiglu`, and `exp8_micro_router` so downstream inspectors
(`report_v4.py`), plotters, and theory verification scripts never waste turns guessing
keys across independently built runner scripts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, TypedDict

SCHEMA_VERSION_V4_ENVELOPE = "keygraft_v4_envelope_v1"

RunnerType = Literal[
    "exp12",
    "exp34",
    "exp5_moe",
    "exp6_cascade",
    "exp7_swiglu",
    "exp8_micro_router",
    "exp9a_swiglu",
    "exp9b_pareto",
]
CleanMode = Literal["raw", "clean_no_cd", "clean_no_bcd", "obj_only"]

CANONICAL_CLEAN_MODES: tuple[CleanMode, ...] = (
    "raw",
    "clean_no_cd",
    "clean_no_bcd",
    "obj_only",
)


class ArmMetrics(TypedDict, total=False):
    """Canonical per-arm evaluation metrics across all KEYGRAFT v4 runners."""

    arm: str
    n: int
    acc_raw: float
    acc_clean_no_cd: float
    acc_clean_no_bcd: float
    acc_obj_only: float
    acc_top1: float | None
    dlogp_mean: float | None
    dlogp_median: float | None
    n_hits_clean_no_bcd: int | None
    ci_low: float | None
    ci_high: float | None
    se: float | None
    stratum: str


class ContrastMetrics(TypedDict, total=False):
    """Canonical paired contrast metrics (arm_a - arm_b) with cluster CI & McNemar p."""

    name: str
    arm_a: str
    arm_b: str
    metric: str
    stratum: str
    n: int
    val_a: float | None
    val_b: float | None
    diff: float
    ci_low: float | None
    ci_high: float | None
    se: float | None
    p_value: float | None
    mcnemar_p: float | None
    mcnemar_n10: int | None
    mcnemar_n01: int | None


class ExperimentSummaryEnvelope(TypedDict, total=False):
    """Frozen top-level envelope contract emitted or normalized from every v4 runner."""

    schema_version: str
    runner_type: RunnerType
    donor: str
    recipient: str
    l_A: int
    l_B: int
    device: str
    dryrun_synthetic: bool
    elapsed_sec: float
    elapsed_by_stage: dict[str, float]
    arms: dict[str, ArmMetrics]
    contrasts: dict[str, ContrastMetrics]
    sections: dict[str, Any]


@dataclass
class ArmMetricsRecord:
    """Dataclass builder producing a validated `ArmMetrics` dict."""

    arm: str
    n: int
    acc_raw: float
    acc_clean_no_cd: float
    acc_clean_no_bcd: float
    acc_obj_only: float
    acc_top1: float | None = None
    dlogp_mean: float | None = None
    dlogp_median: float | None = None
    n_hits_clean_no_bcd: int | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    se: float | None = None
    stratum: str = "overall"

    def to_dict(self) -> ArmMetrics:
        return ArmMetrics(**asdict(self))


@dataclass
class ContrastMetricsRecord:
    """Dataclass builder producing a validated `ContrastMetrics` dict."""

    name: str
    arm_a: str
    arm_b: str
    metric: str
    n: int
    diff: float
    stratum: str = "overall"
    val_a: float | None = None
    val_b: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    se: float | None = None
    p_value: float | None = None
    mcnemar_p: float | None = None
    mcnemar_n10: int | None = None
    mcnemar_n01: int | None = None

    def to_dict(self) -> ContrastMetrics:
        return ContrastMetrics(**asdict(self))


@dataclass
class SummaryEnvelopeRecord:
    """Dataclass builder producing a validated `ExperimentSummaryEnvelope` dict."""

    runner_type: RunnerType
    donor: str
    recipient: str
    l_A: int
    l_B: int
    device: str
    dryrun_synthetic: bool
    elapsed_sec: float
    elapsed_by_stage: dict[str, float] = field(default_factory=dict)
    arms: dict[str, ArmMetrics] = field(default_factory=dict)
    contrasts: dict[str, ContrastMetrics] = field(default_factory=dict)
    sections: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION_V4_ENVELOPE

    def to_dict(self) -> ExperimentSummaryEnvelope:
        return ExperimentSummaryEnvelope(**asdict(self))


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def detect_runner_type(payload: Mapping[str, Any]) -> RunnerType | None:
    """Auto-detect KEYGRAFT v4–v8 runner type."""
    if not isinstance(payload, Mapping):
        return None
    rt = payload.get("runner_type")
    if rt in (
        "exp12",
        "exp34",
        "exp5_moe",
        "exp6_cascade",
        "exp7_swiglu",
        "exp8_micro_router",
        "exp9a_swiglu",
        "exp9b_pareto",
    ):
        return rt  # type: ignore[return-value]
    sv = str(payload.get("schema_version", ""))
    if (
        "exp9a" in sv
        or "G_EXP9A_PARITY" in payload
        or "exp9a_swiglu_causal" in payload
    ):
        return "exp9a_swiglu"
    if (
        "exp9b" in sv
        or "G_EXP9B_PARITY" in payload
        or "exp9b_causal_absent" in payload
        or "exp9b_holonomy" in payload
    ):
        return "exp9b_pareto"
    if (
        "exp8_micro_router" in sv
        or "G_EXP8_PARITY" in payload
        or "exp8_holonomy" in payload
        or "exp8_micro_router_geometry" in payload
    ):
        return "exp8_micro_router"
    if (
        "exp7_swiglu" in sv
        or "exp7_swiglu_causal" in payload
        or "G_SWIGLU_PARITY" in payload
        or "offline_gaussian_null_audit" in payload
    ):
        return "exp7_swiglu"
    if (
        "exp6_cascade" in sv
        or "exp6_causal_cascade" in payload
        or "G_PLANTED_CASCADE" in payload
        or "exp6_multilayer_geometry" in payload
    ):
        return "exp6_cascade"
    if "exp5_moe" in sv or "exp5_causal_moe_2x2" in payload or "G_MOE_PARITY" in payload:
        return "exp5_moe"
    if "exp34" in sv or "exp3_nfit_scaling" in payload or "exp4a_write_space_rescue" in payload:
        return "exp34"
    if "exp1a" in payload or "exp1b" in payload or "exp2_geometry" in payload or "exp2_causal" in payload:
        return "exp12"
    return None


def _validate_arm_metrics(arm_key: str, arm_obj: Any, errors: list[str]) -> None:
    if not isinstance(arm_obj, Mapping):
        errors.append(f"arms[{arm_key!r}] must be a mapping, got {type(arm_obj).__name__}")
        return
    if "n" in arm_obj and (isinstance(arm_obj["n"], bool) or not isinstance(arm_obj["n"], int) or arm_obj["n"] < 0):
        errors.append(f"arms[{arm_key!r}].n must be a non-negative int, got {arm_obj['n']!r}")
    for req_rate in ("acc_raw", "acc_clean_no_cd", "acc_clean_no_bcd", "acc_obj_only"):
        if req_rate not in arm_obj:
            errors.append(f"arms[{arm_key!r}] missing required key {req_rate!r}")
        elif not _is_finite_number(arm_obj[req_rate]):
            errors.append(f"arms[{arm_key!r}].{req_rate} must be a finite number, got {arm_obj[req_rate]!r}")
        else:
            v = float(arm_obj[req_rate])
            if not (0.0 <= v <= 1.0):
                errors.append(f"arms[{arm_key!r}].{req_rate}={v} outside [0, 1]")
    for opt_num in ("acc_top1", "dlogp_mean", "dlogp_median", "ci_low", "ci_high", "se"):
        v = arm_obj.get(opt_num)
        if v is not None and not _is_finite_number(v):
            errors.append(f"arms[{arm_key!r}].{opt_num} must be finite float or None, got {v!r}")


def _validate_contrast_metrics(ckey: str, c_obj: Any, errors: list[str]) -> None:
    if not isinstance(c_obj, Mapping):
        errors.append(f"contrasts[{ckey!r}] must be a mapping, got {type(c_obj).__name__}")
        return
    for req_str in ("arm_a", "arm_b", "metric"):
        if not isinstance(c_obj.get(req_str), str) or not c_obj[req_str]:
            errors.append(f"contrasts[{ckey!r}].{req_str} must be a non-empty string")
    if "diff" not in c_obj or not _is_finite_number(c_obj["diff"]):
        errors.append(f"contrasts[{ckey!r}].diff must be a finite number")
    for opt_num in ("val_a", "val_b", "ci_low", "ci_high", "se", "p_value", "mcnemar_p"):
        v = c_obj.get(opt_num)
        if v is not None and not _is_finite_number(v):
            errors.append(f"contrasts[{ckey!r}].{opt_num} must be finite float or None, got {v!r}")


def validate_envelope(
    payload: Mapping[str, Any],
    *,
    strict: bool = False,
) -> tuple[bool, list[str]]:
    """Validate a canonical `ExperimentSummaryEnvelope` OR a native KEYGRAFT v4 runner summary.

    Returns ``(is_valid, errors)``. When ``strict=True``, raises ``ValueError`` on failure.
    """
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        errors.append(f"Envelope payload must be a mapping, got {type(payload).__name__}")
        if strict:
            raise ValueError("; ".join(errors))
        return False, errors

    is_canonical = payload.get("schema_version") == SCHEMA_VERSION_V4_ENVELOPE or (
        "runner_type" in payload and "sections" in payload
    )

    if is_canonical:
        rt = payload.get("runner_type")
        if rt not in (
            "exp12",
            "exp34",
            "exp5_moe",
            "exp6_cascade",
            "exp7_swiglu",
            "exp8_micro_router",
            "exp9a_swiglu",
            "exp9b_pareto",
        ):
            errors.append(
                f"Invalid runner_type: {rt!r} "
                "(expected 'exp12', 'exp34', 'exp5_moe', 'exp6_cascade', 'exp7_swiglu', "
                "'exp8_micro_router', 'exp9a_swiglu', or 'exp9b_pareto')"
            )
        for s_key in ("donor", "recipient", "device"):
            if not isinstance(payload.get(s_key), str) or not payload[s_key]:
                errors.append(f"Missing or invalid string field {s_key!r}")
        for i_key in ("l_A", "l_B"):
            val = payload.get(i_key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                errors.append(f"Field {i_key!r} must be a non-negative int, got {val!r}")
        if not isinstance(payload.get("dryrun_synthetic"), bool):
            errors.append(f"Field 'dryrun_synthetic' must be bool, got {payload.get('dryrun_synthetic')!r}")
        if not _is_finite_number(payload.get("elapsed_sec")) or float(payload["elapsed_sec"]) < 0.0:
            errors.append(f"Field 'elapsed_sec' must be a finite non-negative number, got {payload.get('elapsed_sec')!r}")
        ebs = payload.get("elapsed_by_stage")
        if ebs is not None:
            if not isinstance(ebs, Mapping):
                errors.append("Field 'elapsed_by_stage' must be a mapping")
            else:
                for sk, sv in ebs.items():
                    if not _is_finite_number(sv) or float(sv) < 0.0:
                        errors.append(f"elapsed_by_stage[{sk!r}] must be non-negative finite float, got {sv!r}")
        arms = payload.get("arms")
        if arms is not None:
            if not isinstance(arms, Mapping):
                errors.append("Field 'arms' must be a mapping")
            else:
                for ak, av in arms.items():
                    _validate_arm_metrics(str(ak), av, errors)
        contrasts = payload.get("contrasts")
        if contrasts is not None:
            if not isinstance(contrasts, Mapping):
                errors.append("Field 'contrasts' must be a mapping")
            else:
                for ck, cv in contrasts.items():
                    _validate_contrast_metrics(str(ck), cv, errors)
    else:
        rt = detect_runner_type(payload)
        if rt is None:
            errors.append("Unable to detect KEYGRAFT v4 runner_type from summary keys")
        elif rt == "exp12":
            for k in ("config", "exp1a", "exp1b", "exp2_geometry", "exp2_causal"):
                if k not in payload:
                    errors.append(f"exp12 summary missing required section {k!r}")
            cfg = payload.get("config", {})
            if isinstance(cfg, Mapping):
                for ck in ("donor", "recipient", "l_a", "l_b", "device"):
                    if ck not in cfg:
                        errors.append(f"exp12.config missing required key {ck!r}")
        elif rt == "exp34":
            for k in ("donor", "recipient", "l_A", "l_B", "exp3_nfit_scaling"):
                if k not in payload:
                    errors.append(f"exp34 summary missing required key {k!r}")
        elif rt == "exp5_moe":
            for k in ("config", "G_MOE_PARITY", "exp5_causal_moe_2x2", "moe_barrier3_frame_geometry"):
                if k not in payload:
                    errors.append(f"exp5_moe summary missing required key {k!r}")
        elif rt == "exp6_cascade":
            for k in (
                "config",
                "G_PLANTED_CASCADE",
                "exp6_multilayer_geometry",
                "exp6_causal_cascade",
                "viability_h_kg7",
            ):
                if k not in payload:
                    errors.append(f"exp6_cascade summary missing required key {k!r}")
            cfg = payload.get("config", {})
            if isinstance(cfg, Mapping):
                for ck in ("donor", "recipient", "l_end", "device"):
                    if ck not in cfg:
                        errors.append(f"exp6_cascade.config missing required key {ck!r}")
        elif rt == "exp7_swiglu":
            for k in (
                "config",
                "G_SWIGLU_PARITY",
                "offline_gaussian_null_audit",
                "exp7_swiglu_causal",
            ):
                if k not in payload:
                    errors.append(f"exp7_swiglu summary missing required key {k!r}")
            cfg = payload.get("config", {})
            if isinstance(cfg, Mapping):
                for ck in ("donor", "recipient", "l_A", "l_B"):
                    if ck not in cfg:
                        errors.append(f"exp7_swiglu.config missing required key {ck!r}")
        elif rt == "exp8_micro_router":
            for k in (
                "config",
                "G_EXP8_PARITY",
                "exp8_holonomy",
                "exp8_micro_router_geometry",
                "exp8_causal_cascade",
                "viability_h_kg7",
            ):
                if k not in payload:
                    errors.append(f"exp8_micro_router summary missing required key {k!r}")
            cfg = payload.get("config", {})
            if isinstance(cfg, Mapping):
                for ck in ("donor", "recipient", "l_end", "device"):
                    if ck not in cfg:
                        errors.append(f"exp8_micro_router.config missing required key {ck!r}")
        elif rt == "exp9a_swiglu":
            for k in (
                "config",
                "G_EXP9A_PARITY",
                "offline_gaussian_null_audit",
                "jlens_band_extraction",
                "exp9a_swiglu_causal",
                "hypothesis_checks",
            ):
                if k not in payload:
                    errors.append(f"exp9a_swiglu summary missing required key {k!r}")
            cfg = payload.get("config", {})
            if isinstance(cfg, Mapping):
                for ck in ("donor", "recipient", "l_A", "l_B"):
                    if ck not in cfg:
                        errors.append(f"exp9a_swiglu.config missing required key {ck!r}")
        elif rt == "exp9b_pareto":
            for k in (
                "config",
                "G_EXP9B_PARITY",
                "exp9b_holonomy",
                "exp9b_geometry_calibration",
                "exp9b_causal_absent",
                "viability_h_kg7",
                "pareto_frontier",
                "hypothesis_checks",
            ):
                if k not in payload:
                    errors.append(f"exp9b_pareto summary missing required key {k!r}")
            cfg = payload.get("config", {})
            if isinstance(cfg, Mapping):
                for ck in ("donor", "recipient", "l_end", "device"):
                    if ck not in cfg:
                        errors.append(f"exp9b_pareto.config missing required key {ck!r}")

    ok = len(errors) == 0
    if strict and not ok:
        raise ValueError(f"KEYGRAFT v4 schema validation failed ({len(errors)} error(s)): " + "; ".join(errors))
    return ok, errors


def normalize_v4_summary_to_envelope(payload: Mapping[str, Any]) -> ExperimentSummaryEnvelope:
    """Normalize any native KEYGRAFT v4 runner JSON into a validated `ExperimentSummaryEnvelope`."""
    rt = detect_runner_type(payload)
    if rt is None:
        raise ValueError("Cannot normalize unrecognized summary payload (unknown runner_type)")
    if payload.get("schema_version") == SCHEMA_VERSION_V4_ENVELOPE:
        validate_envelope(payload, strict=True)
        return dict(payload)  # type: ignore[return-value]

    arms: dict[str, ArmMetrics] = {}
    contrasts: dict[str, ContrastMetrics] = {}
    elapsed_by_stage: dict[str, float] = {}

    if rt == "exp12":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_a = int(cfg.get("l_a", 0))
        l_b = int(cfg.get("l_b", 0))
        device = str(cfg.get("device", "unknown"))
        is_syn = bool(cfg.get("dryrun_synthetic", False))
        elapsed = float(cfg.get("total_elapsed_sec", 0.0) or 0.0)
        for stage_k, sec_k in (
            ("exp1a", "exp1a"),
            ("exp1b", "exp1b"),
            ("exp2_geometry", "exp2_geometry"),
            ("exp2_causal", "exp2_causal"),
        ):
            sec = payload.get(sec_k)
            if isinstance(sec, Mapping) and _is_finite_number(sec.get("elapsed_sec")):
                elapsed_by_stage[stage_k] = float(sec["elapsed_sec"])

        causal = payload.get("exp2_causal", {})
        by_t = causal.get("by_template", {}) if isinstance(causal, Mapping) else {}
        t0_arms = by_t.get("T0", {}).get("arms", {}) if isinstance(by_t.get("T0"), Mapping) else {}
        for aname, adata in t0_arms.items():
            ov = adata.get("overall") if isinstance(adata, Mapping) else None
            if isinstance(ov, Mapping) and int(ov.get("n", 0)) > 0:
                arms[f"T0::{aname}"] = ArmMetricsRecord(
                    arm=str(aname),
                    stratum="T0_overall",
                    n=int(ov.get("n", 0)),
                    acc_raw=float(ov.get("raw", 0.0)),
                    acc_clean_no_cd=float(ov.get("clean_no_cd", 0.0)),
                    acc_clean_no_bcd=float(ov.get("clean_no_bcd", 0.0)),
                    acc_obj_only=float(ov.get("obj_only", 0.0)),
                    acc_top1=float(ov["acc_top1"]) if _is_finite_number(ov.get("acc_top1")) else None,
                    dlogp_mean=float(ov["mean_dlogp"]) if _is_finite_number(ov.get("mean_dlogp")) else None,
                ).to_dict()
        sections = {
            k: payload[k]
            for k in ("verification", "exp1a", "exp1b", "exp2_geometry", "exp2_causal")
            if k in payload
        }
    elif rt == "exp34":
        donor = str(payload.get("donor", "unknown"))
        recipient = str(payload.get("recipient", "unknown"))
        l_a = int(payload.get("l_A", 0))
        l_b = int(payload.get("l_B", 0))
        device = str(payload.get("device", "unknown"))
        is_syn = bool(payload.get("dryrun_synthetic", False))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        exp3 = payload.get("exp3_nfit_scaling", {})
        if isinstance(exp3, Mapping) and exp3.get("applicable"):
            for fixed_arm in ("self_swap", "shuffled_R"):
                aobj = exp3.get(fixed_arm)
                if isinstance(aobj, Mapping) and int(aobj.get("n", 0)) > 0:
                    arms[f"exp3::{fixed_arm}"] = ArmMetricsRecord(
                        arm=fixed_arm,
                        stratum="overall",
                        n=int(aobj["n"]),
                        acc_raw=float(aobj.get("acc_raw", 0.0)),
                        acc_clean_no_cd=float(aobj.get("acc_clean_no_cd", 0.0)),
                        acc_clean_no_bcd=float(aobj.get("acc_clean_no_bcd", 0.0)),
                        acc_obj_only=float(aobj.get("acc_obj_only", 0.0)),
                        acc_top1=float(aobj["acc_top1"]) if _is_finite_number(aobj.get("acc_top1")) else None,
                        dlogp_mean=float(aobj["dlogp_norm_mean"]) if _is_finite_number(aobj.get("dlogp_norm_mean")) else None,
                        dlogp_median=float(aobj["dlogp_norm_median"]) if _is_finite_number(aobj.get("dlogp_norm_median")) else None,
                    ).to_dict()
        sections = {
            k: payload[k]
            for k in (
                "exp3_nfit_scaling",
                "exp4a_write_space_rescue",
                "exp4b_unconfounded_e13_mid",
                "exp4d_copy_scissors",
            )
            if k in payload
        }
    elif rt == "exp5_moe":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_a = int(cfg.get("l_A", 0))
        l_b = int(cfg.get("l_B", 0))
        device = str(payload.get("device", "unknown"))
        is_syn = bool(payload.get("dryrun_synthetic", False))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        e5 = payload.get("exp5_causal_moe_2x2", {})
        stats = e5.get("statistics", {}) if isinstance(e5, Mapping) else {}
        n_pairs = int(e5.get("n_pairs", 0)) if isinstance(e5, Mapping) else 0
        raw_arms = stats.get("all_pairs__raw", {}).get("arms", {}) if isinstance(stats.get("all_pairs__raw"), Mapping) else {}
        cd_arms = stats.get("all_pairs__clean_no_cd", {}).get("arms", {}) if isinstance(stats.get("all_pairs__clean_no_cd"), Mapping) else {}
        bcd_arms = stats.get("all_pairs__clean_no_bcd", {}).get("arms", {}) if isinstance(stats.get("all_pairs__clean_no_bcd"), Mapping) else {}
        obj_arms = stats.get("all_pairs__obj_only", {}).get("arms", {}) if isinstance(stats.get("all_pairs__obj_only"), Mapping) else {}
        lp_arms = (
            stats.get("continuous_all__delta_logp_step0", {}).get("arms", {})
            if isinstance(stats.get("continuous_all__delta_logp_step0"), Mapping)
            else {}
        )
        for aname in bcd_arms:
            a_bcd = bcd_arms[aname]
            arms[aname] = ArmMetricsRecord(
                arm=str(aname),
                stratum="all_pairs",
                n=n_pairs,
                acc_raw=float(raw_arms.get(aname, {}).get("mean", 0.0)),
                acc_clean_no_cd=float(cd_arms.get(aname, {}).get("mean", 0.0)),
                acc_clean_no_bcd=float(a_bcd.get("mean", 0.0)),
                acc_obj_only=float(obj_arms.get(aname, {}).get("mean", 0.0)),
                dlogp_mean=(
                    float(lp_arms[aname]["mean"])
                    if aname in lp_arms and _is_finite_number(lp_arms[aname].get("mean"))
                    else None
                ),
                n_hits_clean_no_bcd=int(a_bcd["n_hits"]) if isinstance(a_bcd.get("n_hits"), int) else None,
                ci_low=float(a_bcd["ci_low"]) if _is_finite_number(a_bcd.get("ci_low")) else None,
                ci_high=float(a_bcd["ci_high"]) if _is_finite_number(a_bcd.get("ci_high")) else None,
                se=float(a_bcd["se"]) if _is_finite_number(a_bcd.get("se")) else None,
            ).to_dict()
        # Preserve optional dual-pos arms in normalized envelope (`exp5_dual_pos_2x2`)
        dual_e5 = payload.get("exp5_dual_pos_2x2")
        if isinstance(dual_e5, Mapping) and isinstance(dual_e5.get("statistics"), Mapping):
            d_stats = dual_e5["statistics"]
            def _dual_arms(key: str) -> Mapping[str, Any]:
                blk = d_stats.get(key)
                if not isinstance(blk, Mapping):
                    return {}
                return blk.get("arms_all") if isinstance(blk.get("arms_all"), Mapping) else (blk.get("arms") if isinstance(blk.get("arms"), Mapping) else {})
            d_raw = _dual_arms("all_pairs__raw")
            d_cd = _dual_arms("all_pairs__clean_no_cd")
            d_bcd = _dual_arms("all_pairs__clean_no_bcd")
            d_obj = _dual_arms("all_pairs__obj_only")
            d_lp = _dual_arms("continuous_all__delta_logp_step0")
            for aname, a_bcd in d_bcd.items():
                if str(aname) in arms or not isinstance(a_bcd, Mapping):
                    continue
                arms[str(aname)] = ArmMetricsRecord(
                    arm=str(aname),
                    stratum="all_pairs_dual",
                    n=n_pairs,
                    acc_raw=float(d_raw.get(aname, {}).get("mean", 0.0)),
                    acc_clean_no_cd=float(d_cd.get(aname, {}).get("mean", 0.0)),
                    acc_clean_no_bcd=float(a_bcd.get("mean", 0.0)),
                    acc_obj_only=float(d_obj.get(aname, {}).get("mean", 0.0)),
                    dlogp_mean=(
                        float(d_lp[aname]["mean"])
                        if aname in d_lp and _is_finite_number(d_lp[aname].get("mean"))
                        else None
                    ),
                    n_hits_clean_no_bcd=int(a_bcd["n_hits"]) if isinstance(a_bcd.get("n_hits"), int) else None,
                    ci_low=float(a_bcd["ci_low"]) if _is_finite_number(a_bcd.get("ci_low")) else None,
                    ci_high=float(a_bcd["ci_high"]) if _is_finite_number(a_bcd.get("ci_high")) else None,
                    se=float(a_bcd["se"]) if _is_finite_number(a_bcd.get("se")) else None,
                ).to_dict()
        sections = {
            k: payload[k]
            for k in (
                "G_MOE_PARITY",
                "exp5_causal_moe_2x2",
                "exp5_dual_pos_2x2",
                "moe_barrier3_frame_geometry",
                "e15_active_expert_wdown",
            )
            if k in payload
        }
    elif rt == "exp6_cascade":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_end = int(cfg.get("l_end", 0))
        l_a = l_end
        l_b = l_end
        device = str(cfg.get("device", "unknown"))
        is_syn = bool(cfg.get("dryrun_synthetic", False))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        ebs_raw = payload.get("elapsed_by_stage")
        if isinstance(ebs_raw, Mapping):
            for sk, sv in ebs_raw.items():
                if _is_finite_number(sv) and float(sv) >= 0.0:
                    elapsed_by_stage[str(sk)] = float(sv)

        causal = payload.get("exp6_causal_cascade", {})
        by_t = causal.get("by_template", {}) if isinstance(causal, Mapping) else {}
        for tmpl in ("T0", "T1"):
            tblock = by_t.get(tmpl)
            if not isinstance(tblock, Mapping):
                continue
            t_arms = tblock.get("arms", {})
            if isinstance(t_arms, Mapping):
                for aname, adata in t_arms.items():
                    ov = adata.get("overall") if isinstance(adata, Mapping) else None
                    if isinstance(ov, Mapping) and int(ov.get("n", 0)) > 0:
                        arms[f"{tmpl}::{aname}"] = ArmMetricsRecord(
                            arm=str(aname),
                            stratum=f"{tmpl}_overall",
                            n=int(ov.get("n", 0)),
                            acc_raw=float(ov.get("raw", 0.0)),
                            acc_clean_no_cd=float(ov.get("clean_no_cd", 0.0)),
                            acc_clean_no_bcd=float(ov.get("clean_no_bcd", 0.0)),
                            acc_obj_only=float(ov.get("obj_only", 0.0)),
                            acc_top1=float(ov["acc_top1"]) if _is_finite_number(ov.get("acc_top1")) else None,
                            dlogp_mean=float(ov["mean_dlogp"]) if _is_finite_number(ov.get("mean_dlogp")) else None,
                            dlogp_median=float(ov["median_dlogp"]) if _is_finite_number(ov.get("median_dlogp")) else None,
                            n_hits_clean_no_bcd=(
                                int(ov["n_hits_clean_no_bcd"])
                                if isinstance(ov.get("n_hits_clean_no_bcd"), int)
                                else None
                            ),
                            ci_low=float(ov["ci_low_clean_no_bcd"]) if _is_finite_number(ov.get("ci_low_clean_no_bcd")) else None,
                            ci_high=float(ov["ci_high_clean_no_bcd"]) if _is_finite_number(ov.get("ci_high_clean_no_bcd")) else None,
                            se=float(ov["se_clean_no_bcd"]) if _is_finite_number(ov.get("se_clean_no_bcd")) else None,
                        ).to_dict()

            t_cons = tblock.get("contrasts", {})
            if isinstance(t_cons, Mapping):
                for cname, cdata in t_cons.items():
                    ov_c = cdata.get("overall") if isinstance(cdata, Mapping) else None
                    if not isinstance(ov_c, Mapping) or not ov_c.get("available"):
                        continue
                    bcd = ov_c.get("clean_no_bcd", {})
                    if not isinstance(bcd, Mapping) or not _is_finite_number(bcd.get("diff")):
                        continue
                    _exp6_arm_aliases = {
                        "base": "base",
                        "M1": "M1_single_last_Rjoint",
                        "M2a": "M2a_live_mlp_cascade_tsubj",
                        "M2b": "M2b_live_mlp_cascade_subj_span",
                        "M2c": "M2c_oracle_mlp_cascade_tsubj",
                        "M2d": "M2d_wrong_subj_same_rel_mlp_cascade",
                        "M3a": "M3a_sublayer_sum_Rfull3",
                        "M3b": "M3b_attn_only_cascade_tsubj",
                        "K4": "K4_hout_swap",
                    }
                    parts = str(cname).split("_minus_")
                    raw_a = parts[0] if len(parts) == 2 else str(cname)
                    raw_b = parts[1] if len(parts) == 2 else "ref"
                    arm_a = f"{tmpl}::{_exp6_arm_aliases.get(raw_a, raw_a)}"
                    arm_b = f"{tmpl}::{_exp6_arm_aliases.get(raw_b, raw_b)}"
                    contrasts[f"{tmpl}::{cname}"] = ContrastMetricsRecord(
                        name=str(cname),
                        arm_a=arm_a,
                        arm_b=arm_b,
                        metric="clean_no_bcd",
                        stratum=f"{tmpl}_overall",
                        n=int(ov_c.get("n", 0)),
                        val_a=float(bcd["acc_a"]) if _is_finite_number(bcd.get("acc_a")) else None,
                        val_b=float(bcd["acc_b"]) if _is_finite_number(bcd.get("acc_b")) else None,
                        diff=float(bcd["diff"]),
                        ci_low=float(bcd["ci_low"]) if _is_finite_number(bcd.get("ci_low")) else None,
                        ci_high=float(bcd["ci_high"]) if _is_finite_number(bcd.get("ci_high")) else None,
                        se=float(bcd["se"]) if _is_finite_number(bcd.get("se")) else None,
                        p_value=float(bcd["boot_p"]) if _is_finite_number(bcd.get("boot_p")) else None,
                        mcnemar_p=float(bcd["mcnemar_p"]) if _is_finite_number(bcd.get("mcnemar_p")) else None,
                        mcnemar_n10=int(bcd["mcnemar_n10"]) if isinstance(bcd.get("mcnemar_n10"), int) else None,
                        mcnemar_n01=int(bcd["mcnemar_n01"]) if isinstance(bcd.get("mcnemar_n01"), int) else None,
                    ).to_dict()

        sections = {
            k: payload[k]
            for k in (
                "G_PLANTED_CASCADE",
                "runtime_hook_parity",
                "exp6_multilayer_geometry",
                "exp6_causal_cascade",
                "viability_h_kg7",
            )
            if k in payload
        }
    elif rt == "exp7_swiglu":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_a = int(cfg.get("l_A", 0))
        l_b = int(cfg.get("l_B", 0))
        device = str(payload.get("device", cfg.get("device", "unknown")))
        is_syn = bool(payload.get("dryrun_synthetic", False))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        ebs_raw = payload.get("elapsed_by_stage")
        if isinstance(ebs_raw, Mapping):
            for sk, sv in ebs_raw.items():
                if _is_finite_number(sv) and float(sv) >= 0.0:
                    elapsed_by_stage[str(sk)] = float(sv)

        e7 = payload.get("exp7_swiglu_causal", {})
        stats = e7.get("statistics", {}) if isinstance(e7, Mapping) else {}
        n_pairs = int(e7.get("n_pairs", 0)) if isinstance(e7, Mapping) else 0
        raw_arms = stats.get("all_pairs__raw", {}).get("arms", {}) if isinstance(stats.get("all_pairs__raw"), Mapping) else {}
        cd_arms = stats.get("all_pairs__clean_no_cd", {}).get("arms", {}) if isinstance(stats.get("all_pairs__clean_no_cd"), Mapping) else {}
        bcd_arms = stats.get("all_pairs__clean_no_bcd", {}).get("arms", {}) if isinstance(stats.get("all_pairs__clean_no_bcd"), Mapping) else {}
        obj_arms = stats.get("all_pairs__obj_only", {}).get("arms", {}) if isinstance(stats.get("all_pairs__obj_only"), Mapping) else {}
        lp_arms = (
            stats.get("continuous_all__delta_logp_step0", {}).get("arms", {})
            if isinstance(stats.get("continuous_all__delta_logp_step0"), Mapping)
            else {}
        )
        for aname, a_bcd in bcd_arms.items():
            if not isinstance(a_bcd, Mapping):
                continue
            arms[str(aname)] = ArmMetricsRecord(
                arm=str(aname),
                stratum="all_pairs",
                n=n_pairs,
                acc_raw=float(raw_arms.get(aname, {}).get("mean", 0.0)),
                acc_clean_no_cd=float(cd_arms.get(aname, {}).get("mean", 0.0)),
                acc_clean_no_bcd=float(a_bcd.get("mean", 0.0)),
                acc_obj_only=float(obj_arms.get(aname, {}).get("mean", 0.0)),
                dlogp_mean=(
                    float(lp_arms[aname]["mean"])
                    if aname in lp_arms and _is_finite_number(lp_arms[aname].get("mean"))
                    else None
                ),
                n_hits_clean_no_bcd=int(a_bcd["n_hits"]) if isinstance(a_bcd.get("n_hits"), int) else None,
                ci_low=float(a_bcd["ci_low"]) if _is_finite_number(a_bcd.get("ci_low")) else None,
                ci_high=float(a_bcd["ci_high"]) if _is_finite_number(a_bcd.get("ci_high")) else None,
                se=float(a_bcd["se"]) if _is_finite_number(a_bcd.get("se")) else None,
            ).to_dict()
        # Preserve optional dual-pos arms in normalized envelope (`exp7_dual_pos_2x2`)
        dual_e7 = payload.get("exp7_dual_pos_2x2")
        if isinstance(dual_e7, Mapping) and dual_e7.get("applicable"):
            d_stats = dual_e7.get("statistics", {}) if isinstance(dual_e7.get("statistics"), Mapping) else {}
            d_raw = d_stats.get("all_pairs__raw", {}).get("arms", {}) if isinstance(d_stats.get("all_pairs__raw"), Mapping) else {}
            d_cd = d_stats.get("all_pairs__clean_no_cd", {}).get("arms", {}) if isinstance(d_stats.get("all_pairs__clean_no_cd"), Mapping) else {}
            d_bcd = d_stats.get("all_pairs__clean_no_bcd", {}).get("arms", {}) if isinstance(d_stats.get("all_pairs__clean_no_bcd"), Mapping) else {}
            d_obj = d_stats.get("all_pairs__obj_only", {}).get("arms", {}) if isinstance(d_stats.get("all_pairs__obj_only"), Mapping) else {}
            d_lp = (
                d_stats.get("continuous_all__delta_logp_step0", {}).get("arms", {})
                if isinstance(d_stats.get("continuous_all__delta_logp_step0"), Mapping)
                else {}
            )
            for aname, a_bcd in d_bcd.items():
                if str(aname) in arms or not isinstance(a_bcd, Mapping):
                    continue
                arms[str(aname)] = ArmMetricsRecord(
                    arm=str(aname),
                    stratum="all_pairs_dual",
                    n=n_pairs,
                    acc_raw=float(d_raw.get(aname, {}).get("mean", 0.0)),
                    acc_clean_no_cd=float(d_cd.get(aname, {}).get("mean", 0.0)),
                    acc_clean_no_bcd=float(a_bcd.get("mean", 0.0)),
                    acc_obj_only=float(d_obj.get(aname, {}).get("mean", 0.0)),
                    dlogp_mean=(
                        float(d_lp[aname]["mean"])
                        if aname in d_lp and _is_finite_number(d_lp[aname].get("mean"))
                        else None
                    ),
                    n_hits_clean_no_bcd=int(a_bcd["n_hits"]) if isinstance(a_bcd.get("n_hits"), int) else None,
                    ci_low=float(a_bcd["ci_low"]) if _is_finite_number(a_bcd.get("ci_low")) else None,
                    ci_high=float(a_bcd["ci_high"]) if _is_finite_number(a_bcd.get("ci_high")) else None,
                    se=float(a_bcd["se"]) if _is_finite_number(a_bcd.get("se")) else None,
                ).to_dict()

        bcd_cons = (
            stats.get("all_pairs__clean_no_bcd", {}).get("contrasts", {})
            if isinstance(stats.get("all_pairs__clean_no_bcd"), Mapping)
            else {}
        )
        if isinstance(bcd_cons, Mapping):
            for cname, cdata in bcd_cons.items():
                if not isinstance(cdata, Mapping) or not _is_finite_number(cdata.get("diff")):
                    continue
                parts = str(cname).split("_minus_")
                arm_a = str(cdata.get("arm_a") or (parts[0] if len(parts) == 2 else cname))
                arm_b = str(cdata.get("arm_b") or (parts[1] if len(parts) == 2 else "ref"))
                mc = cdata.get("mcnemar", {}) if isinstance(cdata.get("mcnemar"), Mapping) else {}
                contrasts[str(cname)] = ContrastMetricsRecord(
                    name=str(cname),
                    arm_a=arm_a,
                    arm_b=arm_b,
                    metric="clean_no_bcd",
                    stratum="all_pairs",
                    n=n_pairs,
                    val_a=float(mc["acc_a"]) if _is_finite_number(mc.get("acc_a")) else None,
                    val_b=float(mc["acc_b"]) if _is_finite_number(mc.get("acc_b")) else None,
                    diff=float(cdata["diff"]),
                    ci_low=float(cdata["ci_low"]) if _is_finite_number(cdata.get("ci_low")) else None,
                    ci_high=float(cdata["ci_high"]) if _is_finite_number(cdata.get("ci_high")) else None,
                    se=float(cdata["se"]) if _is_finite_number(cdata.get("se")) else None,
                    p_value=float(cdata["cluster_boot_p"]) if _is_finite_number(cdata.get("cluster_boot_p")) else None,
                    mcnemar_p=float(cdata["mcnemar_p"]) if _is_finite_number(cdata.get("mcnemar_p")) else None,
                    mcnemar_n10=int(mc["n10"]) if isinstance(mc.get("n10"), int) else None,
                    mcnemar_n01=int(mc["n01"]) if isinstance(mc.get("n01"), int) else None,
                ).to_dict()

        sections = {
            k: payload[k]
            for k in (
                "G_SWIGLU_PARITY",
                "offline_gaussian_null_audit",
                "exp7_swiglu_causal",
                "exp7_dual_pos_2x2",
                "jlens_diagnostic_lemma3b",
                "hypothesis_checks",
            )
            if k in payload
        }
    elif rt == "exp8_micro_router":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_end = int(cfg.get("l_end", 0))
        l_a = l_end
        l_b = l_end
        device = str(cfg.get("device", "unknown"))
        is_syn = bool(cfg.get("dryrun_synthetic", False))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        ebs_raw = payload.get("elapsed_by_stage")
        if isinstance(ebs_raw, Mapping):
            for sk, sv in ebs_raw.items():
                if _is_finite_number(sv) and float(sv) >= 0.0:
                    elapsed_by_stage[str(sk)] = float(sv)

        causal = payload.get("exp8_causal_cascade", {})
        by_t = causal.get("by_template", {}) if isinstance(causal, Mapping) else {}
        _exp8_arm_aliases = {
            "base": "base",
            "M1": "M1_single_hop",
            "K4": "K4_hout_swap",
            "A0": "A0_M2a_live",
            "A0b": "A0b_M2a_live_shrink",
            "A1": "A1_M2a_1bit_sign",
            "A1b": "A1b_M2a_1bit_sign_shrink",
            "A2": "A2_M2a_rank64_gate_adapter",
            "A2b": "A2b_M2a_rank64_shrink",
            "A3": "A3_M2c_oracle_mlp",
            "A4": "A4_attn_plus_1bit_gate",
            "A5": "A5_attn_plus_rank64_gate",
        }
        for tmpl in ("T0", "T1"):
            tblock = by_t.get(tmpl)
            if not isinstance(tblock, Mapping):
                continue
            t_arms = tblock.get("arms", {})
            if isinstance(t_arms, Mapping):
                for aname, adata in t_arms.items():
                    ov = adata.get("overall") if isinstance(adata, Mapping) else None
                    if isinstance(ov, Mapping) and int(ov.get("n", 0)) > 0:
                        arms[f"{tmpl}::{aname}"] = ArmMetricsRecord(
                            arm=str(aname),
                            stratum=f"{tmpl}_overall",
                            n=int(ov.get("n", 0)),
                            acc_raw=float(ov.get("raw", 0.0)),
                            acc_clean_no_cd=float(ov.get("clean_no_cd", 0.0)),
                            acc_clean_no_bcd=float(ov.get("clean_no_bcd", 0.0)),
                            acc_obj_only=float(ov.get("obj_only", 0.0)),
                            acc_top1=float(ov["acc_top1"]) if _is_finite_number(ov.get("acc_top1")) else None,
                            dlogp_mean=float(ov["mean_dlogp"]) if _is_finite_number(ov.get("mean_dlogp")) else None,
                            dlogp_median=float(ov["median_dlogp"]) if _is_finite_number(ov.get("median_dlogp")) else None,
                            n_hits_clean_no_bcd=(
                                int(ov["n_hits_clean_no_bcd"])
                                if isinstance(ov.get("n_hits_clean_no_bcd"), int)
                                else None
                            ),
                            ci_low=float(ov["ci_low_clean_no_bcd"]) if _is_finite_number(ov.get("ci_low_clean_no_bcd")) else None,
                            ci_high=float(ov["ci_high_clean_no_bcd"]) if _is_finite_number(ov.get("ci_high_clean_no_bcd")) else None,
                            se=float(ov["se_clean_no_bcd"]) if _is_finite_number(ov.get("se_clean_no_bcd")) else None,
                        ).to_dict()

            t_cons = tblock.get("contrasts", {})
            if isinstance(t_cons, Mapping):
                for cname, cdata in t_cons.items():
                    ov_c = cdata.get("overall") if isinstance(cdata, Mapping) else None
                    if not isinstance(ov_c, Mapping) or not ov_c.get("available"):
                        continue
                    bcd = ov_c.get("clean_no_bcd", {})
                    if not isinstance(bcd, Mapping) or not _is_finite_number(bcd.get("diff")):
                        continue
                    parts = str(cname).split("_minus_")
                    raw_a = parts[0] if len(parts) == 2 else str(cname)
                    raw_b = parts[1] if len(parts) == 2 else "ref"
                    arm_a = f"{tmpl}::{_exp8_arm_aliases.get(raw_a, raw_a)}"
                    arm_b = f"{tmpl}::{_exp8_arm_aliases.get(raw_b, raw_b)}"
                    contrasts[f"{tmpl}::{cname}"] = ContrastMetricsRecord(
                        name=str(cname),
                        arm_a=arm_a,
                        arm_b=arm_b,
                        metric="clean_no_bcd",
                        stratum=f"{tmpl}_overall",
                        n=int(ov_c.get("n", 0)),
                        val_a=float(bcd["acc_a"]) if _is_finite_number(bcd.get("acc_a")) else None,
                        val_b=float(bcd["acc_b"]) if _is_finite_number(bcd.get("acc_b")) else None,
                        diff=float(bcd["diff"]),
                        ci_low=float(bcd["ci_low"]) if _is_finite_number(bcd.get("ci_low")) else None,
                        ci_high=float(bcd["ci_high"]) if _is_finite_number(bcd.get("ci_high")) else None,
                        se=float(bcd["se"]) if _is_finite_number(bcd.get("se")) else None,
                        p_value=float(bcd["boot_p"]) if _is_finite_number(bcd.get("boot_p")) else None,
                        mcnemar_p=float(bcd["mcnemar_p"]) if _is_finite_number(bcd.get("mcnemar_p")) else None,
                        mcnemar_n10=int(bcd["mcnemar_n10"]) if isinstance(bcd.get("mcnemar_n10"), int) else None,
                        mcnemar_n01=int(bcd["mcnemar_n01"]) if isinstance(bcd.get("mcnemar_n01"), int) else None,
                    ).to_dict()

        sections = {
            k: payload[k]
            for k in (
                "G_EXP8_PARITY",
                "exp8_holonomy",
                "exp8_micro_router_geometry",
                "exp8_causal_cascade",
                "viability_h_kg7",
            )
            if k in payload
        }
    elif rt == "exp9a_swiglu":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_a = int(cfg.get("l_A", 0))
        l_b = int(cfg.get("l_B", 0))
        device = str(payload.get("device", cfg.get("device", "unknown")))
        is_syn = bool(payload.get("dryrun_synthetic", cfg.get("dryrun_synthetic", False)))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        ebs_raw = payload.get("elapsed_by_stage")
        if isinstance(ebs_raw, Mapping):
            for sk, sv in ebs_raw.items():
                if _is_finite_number(sv) and float(sv) >= 0.0:
                    elapsed_by_stage[str(sk)] = float(sv)

        e9a = payload.get("exp9a_swiglu_causal", {})
        stats = e9a.get("statistics", {}) if isinstance(e9a, Mapping) else {}
        n_pairs = int(e9a.get("n_pairs", 0)) if isinstance(e9a, Mapping) else 0
        raw_arms = stats.get("all_pairs__raw", {}).get("arms", {}) if isinstance(stats.get("all_pairs__raw"), Mapping) else {}
        cd_arms = stats.get("all_pairs__clean_no_cd", {}).get("arms", {}) if isinstance(stats.get("all_pairs__clean_no_cd"), Mapping) else {}
        bcd_arms = stats.get("all_pairs__clean_no_bcd", {}).get("arms", {}) if isinstance(stats.get("all_pairs__clean_no_bcd"), Mapping) else {}
        obj_arms = stats.get("all_pairs__obj_only", {}).get("arms", {}) if isinstance(stats.get("all_pairs__obj_only"), Mapping) else {}
        lp_arms = (
            stats.get("continuous_all__delta_logp_step0", {}).get("arms", {})
            if isinstance(stats.get("continuous_all__delta_logp_step0"), Mapping)
            else {}
        )
        for aname, a_bcd in bcd_arms.items():
            if not isinstance(a_bcd, Mapping):
                continue
            arms[str(aname)] = ArmMetricsRecord(
                arm=str(aname),
                stratum="all_pairs",
                n=n_pairs,
                acc_raw=float(raw_arms.get(aname, {}).get("mean", 0.0)),
                acc_clean_no_cd=float(cd_arms.get(aname, {}).get("mean", 0.0)),
                acc_clean_no_bcd=float(a_bcd.get("mean", 0.0)),
                acc_obj_only=float(obj_arms.get(aname, {}).get("mean", 0.0)),
                dlogp_mean=(
                    float(lp_arms[aname]["mean"])
                    if aname in lp_arms and _is_finite_number(lp_arms[aname].get("mean"))
                    else None
                ),
                n_hits_clean_no_bcd=int(a_bcd["n_hits"]) if isinstance(a_bcd.get("n_hits"), int) else None,
                ci_low=float(a_bcd["ci_low"]) if _is_finite_number(a_bcd.get("ci_low")) else None,
                ci_high=float(a_bcd["ci_high"]) if _is_finite_number(a_bcd.get("ci_high")) else None,
                se=float(a_bcd["se"]) if _is_finite_number(a_bcd.get("se")) else None,
            ).to_dict()

        bcd_cons = (
            stats.get("all_pairs__clean_no_bcd", {}).get("contrasts", {})
            if isinstance(stats.get("all_pairs__clean_no_bcd"), Mapping)
            else {}
        )
        if isinstance(bcd_cons, Mapping):
            for cname, cdata in bcd_cons.items():
                if not isinstance(cdata, Mapping) or not _is_finite_number(cdata.get("diff")):
                    continue
                parts = str(cname).split("_minus_")
                arm_a = str(cdata.get("arm_a") or (parts[0] if len(parts) == 2 else cname))
                arm_b = str(cdata.get("arm_b") or (parts[1] if len(parts) == 2 else "ref"))
                mc = cdata.get("mcnemar", {}) if isinstance(cdata.get("mcnemar"), Mapping) else {}
                contrasts[str(cname)] = ContrastMetricsRecord(
                    name=str(cname),
                    arm_a=arm_a,
                    arm_b=arm_b,
                    metric="clean_no_bcd",
                    stratum="all_pairs",
                    n=n_pairs,
                    val_a=float(cdata["val_a"]) if _is_finite_number(cdata.get("val_a")) else (
                        float(mc["acc_a"]) if _is_finite_number(mc.get("acc_a")) else None
                    ),
                    val_b=float(cdata["val_b"]) if _is_finite_number(cdata.get("val_b")) else (
                        float(mc["acc_b"]) if _is_finite_number(mc.get("acc_b")) else None
                    ),
                    diff=float(cdata["diff"]),
                    ci_low=float(cdata["ci_low"]) if _is_finite_number(cdata.get("ci_low")) else None,
                    ci_high=float(cdata["ci_high"]) if _is_finite_number(cdata.get("ci_high")) else None,
                    se=float(cdata["se"]) if _is_finite_number(cdata.get("se")) else None,
                    p_value=(
                        float(cdata["durkalski_p"])
                        if _is_finite_number(cdata.get("durkalski_p"))
                        else (float(cdata["cluster_boot_p"]) if _is_finite_number(cdata.get("cluster_boot_p")) else None)
                    ),
                    mcnemar_p=float(cdata["mcnemar_p"]) if _is_finite_number(cdata.get("mcnemar_p")) else None,
                    mcnemar_n10=int(mc["n10"]) if isinstance(mc.get("n10"), int) else None,
                    mcnemar_n01=int(mc["n01"]) if isinstance(mc.get("n01"), int) else None,
                ).to_dict()

        sections = {
            k: payload[k]
            for k in (
                "G_EXP9A_PARITY",
                "G_EXP9A_PARITY_synthetic_fused3d",
                "offline_gaussian_null_audit",
                "jlens_band_extraction",
                "exp9a_swiglu_causal",
                "hypothesis_checks",
            )
            if k in payload
        }
    elif rt == "exp9b_pareto":
        cfg = payload.get("config", {})
        donor = str(cfg.get("donor", "unknown"))
        recipient = str(cfg.get("recipient", "unknown"))
        l_end = int(cfg.get("l_end", 0))
        l_a = l_end
        l_b = l_end
        device = str(cfg.get("device", "unknown"))
        is_syn = bool(cfg.get("dryrun_synthetic", False))
        elapsed = float(payload.get("elapsed_sec", 0.0) or 0.0)
        ebs_raw = payload.get("elapsed_by_stage")
        if isinstance(ebs_raw, Mapping):
            for sk, sv in ebs_raw.items():
                if _is_finite_number(sv) and float(sv) >= 0.0:
                    elapsed_by_stage[str(sk)] = float(sv)

        causal = payload.get("exp9b_causal_absent", {})
        by_t = causal.get("by_template", {}) if isinstance(causal, Mapping) else {}
        for tmpl in ("T0", "T1"):
            tblock = by_t.get(tmpl)
            if not isinstance(tblock, Mapping):
                continue
            t_arms = tblock.get("arms", {})
            if isinstance(t_arms, Mapping):
                for aname, adata in t_arms.items():
                    ov = adata.get("overall") if isinstance(adata, Mapping) else None
                    if isinstance(ov, Mapping) and int(ov.get("n", 0)) > 0:
                        arms[f"{tmpl}::{aname}"] = ArmMetricsRecord(
                            arm=str(aname),
                            stratum=f"{tmpl}_overall",
                            n=int(ov.get("n", 0)),
                            acc_raw=float(ov.get("raw", 0.0)),
                            acc_clean_no_cd=float(ov.get("clean_no_cd", 0.0)),
                            acc_clean_no_bcd=float(ov.get("clean_no_bcd", 0.0)),
                            acc_obj_only=float(ov.get("obj_only", 0.0)),
                            acc_top1=float(ov["acc_top1"]) if _is_finite_number(ov.get("acc_top1")) else None,
                            dlogp_mean=float(ov["mean_dlogp"]) if _is_finite_number(ov.get("mean_dlogp")) else None,
                            dlogp_median=float(ov["median_dlogp"]) if _is_finite_number(ov.get("median_dlogp")) else None,
                            n_hits_clean_no_bcd=(
                                int(ov["n_hits_clean_no_bcd"])
                                if isinstance(ov.get("n_hits_clean_no_bcd"), int)
                                else None
                            ),
                            ci_low=float(ov["ci_low_clean_no_bcd"]) if _is_finite_number(ov.get("ci_low_clean_no_bcd")) else None,
                            ci_high=float(ov["ci_high_clean_no_bcd"]) if _is_finite_number(ov.get("ci_high_clean_no_bcd")) else None,
                            se=float(ov["se_clean_no_bcd"]) if _is_finite_number(ov.get("se_clean_no_bcd")) else None,
                        ).to_dict()

            t_cons = tblock.get("contrasts", {})
            if isinstance(t_cons, Mapping):
                for cname, cdata in t_cons.items():
                    ov_c = cdata.get("overall") if isinstance(cdata, Mapping) else None
                    if not isinstance(ov_c, Mapping) or not ov_c.get("available"):
                        continue
                    bcd = ov_c.get("clean_no_bcd", {})
                    if not isinstance(bcd, Mapping) or not _is_finite_number(bcd.get("diff")):
                        continue
                    parts = str(cname).split("_minus_")
                    raw_a = parts[0] if len(parts) == 2 else str(cname)
                    raw_b = parts[1] if len(parts) == 2 else "ref"
                    contrasts[f"{tmpl}::{cname}"] = ContrastMetricsRecord(
                        name=str(cname),
                        arm_a=f"{tmpl}::{raw_a}",
                        arm_b=f"{tmpl}::{raw_b}",
                        metric="clean_no_bcd",
                        stratum=f"{tmpl}_overall",
                        n=int(ov_c.get("n", 0)),
                        val_a=float(bcd["acc_a"]) if _is_finite_number(bcd.get("acc_a")) else None,
                        val_b=float(bcd["acc_b"]) if _is_finite_number(bcd.get("acc_b")) else None,
                        diff=float(bcd["diff"]),
                        ci_low=float(bcd["ci_low"]) if _is_finite_number(bcd.get("ci_low")) else None,
                        ci_high=float(bcd["ci_high"]) if _is_finite_number(bcd.get("ci_high")) else None,
                        se=float(bcd["se"]) if _is_finite_number(bcd.get("se")) else None,
                        p_value=(
                            float(bcd["durkalski_p"])
                            if _is_finite_number(bcd.get("durkalski_p"))
                            else (float(bcd["boot_p"]) if _is_finite_number(bcd.get("boot_p")) else None)
                        ),
                        mcnemar_p=float(bcd["mcnemar_p"]) if _is_finite_number(bcd.get("mcnemar_p")) else None,
                        mcnemar_n10=int(bcd["mcnemar_n10"]) if isinstance(bcd.get("mcnemar_n10"), int) else None,
                        mcnemar_n01=int(bcd["mcnemar_n01"]) if isinstance(bcd.get("mcnemar_n01"), int) else None,
                    ).to_dict()

        viab = payload.get("viability_h_kg7", {})
        if isinstance(viab, Mapping) and viab.get("applicable"):
            v_arms = viab.get("arms", {})
            if isinstance(v_arms, Mapping):
                for aname, adata in v_arms.items():
                    ov = adata.get("overall") if isinstance(adata, Mapping) else None
                    if isinstance(ov, Mapping) and int(ov.get("n", 0)) > 0:
                        arms[f"viab::{aname}"] = ArmMetricsRecord(
                            arm=str(aname),
                            stratum="viability_T0_overall",
                            n=int(ov.get("n", 0)),
                            acc_raw=float(ov.get("raw", 0.0)),
                            acc_clean_no_cd=float(ov.get("clean_no_cd", 0.0)),
                            acc_clean_no_bcd=float(ov.get("clean_no_bcd", 0.0)),
                            acc_obj_only=float(ov.get("obj_only", 0.0)),
                            acc_top1=float(ov["acc_top1"]) if _is_finite_number(ov.get("acc_top1")) else None,
                            dlogp_mean=float(ov["mean_dlogp"]) if _is_finite_number(ov.get("mean_dlogp")) else None,
                            n_hits_clean_no_bcd=(
                                int(ov["n_hits_clean_no_bcd"])
                                if isinstance(ov.get("n_hits_clean_no_bcd"), int)
                                else None
                            ),
                            ci_low=float(ov["ci_low_clean_no_bcd"]) if _is_finite_number(ov.get("ci_low_clean_no_bcd")) else None,
                            ci_high=float(ov["ci_high_clean_no_bcd"]) if _is_finite_number(ov.get("ci_high_clean_no_bcd")) else None,
                            se=float(ov["se_clean_no_bcd"]) if _is_finite_number(ov.get("se_clean_no_bcd")) else None,
                        ).to_dict()

        sections = {
            k: payload[k]
            for k in (
                "G_EXP9B_PARITY",
                "exp9b_holonomy",
                "exp9b_geometry_calibration",
                "exp9b_causal_absent",
                "viability_h_kg7",
                "pareto_frontier",
                "hypothesis_checks",
            )
            if k in payload
        }
    else:
        raise ValueError(f"Unsupported runner_type: {rt!r}")

    env = SummaryEnvelopeRecord(
        runner_type=rt,
        donor=donor,
        recipient=recipient,
        l_A=l_a,
        l_B=l_b,
        device=device,
        dryrun_synthetic=is_syn,
        elapsed_sec=elapsed,
        elapsed_by_stage=elapsed_by_stage,
        arms=arms,
        contrasts=contrasts,
        sections=sections,
    ).to_dict()
    validate_envelope(env, strict=True)
    return env


__all__ = [
    "SCHEMA_VERSION_V4_ENVELOPE",
    "RunnerType",
    "CleanMode",
    "CANONICAL_CLEAN_MODES",
    "ArmMetrics",
    "ContrastMetrics",
    "ExperimentSummaryEnvelope",
    "ArmMetricsRecord",
    "ContrastMetricsRecord",
    "SummaryEnvelopeRecord",
    "detect_runner_type",
    "validate_envelope",
    "normalize_v4_summary_to_envelope",
]
