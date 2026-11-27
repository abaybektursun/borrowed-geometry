"""Unified, zero-KeyError metal-inspection CLI for KEYGRAFT v4 result directories.

Auto-detects `exp12` (`v4_exp12_summary.json`), `exp34` (`v4_exp34_summary.json`),
`exp5_moe` (`exp5_moe_summary.json`), `exp6_cascade` (`v4_exp6_cascade_summary.json`),
`exp7_swiglu` (`v4_exp7_swiglu_summary.json`), and `exp8_micro_router`
(`v4_exp8_micro_router_summary.json`) and renders crisp GitHub-flavored Markdown tables
+ raw decoded sample hits directly from disk artifacts.

Usage:
  python3 -m studies.keygraft.report_v4 results/keygraft/v4_exp12_qwen25 results/keygraft/v4_exp8_qwen25
  python3 -m studies.keygraft.report_v4 results/keygraft/v4_* --top-samples 8 --validate
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from studies.keygraft.lib.schema_v4 import (
    detect_runner_type,
    normalize_v4_summary_to_envelope,
    validate_envelope,
)

SUMMARY_FILENAMES: tuple[str, ...] = (
    "v4_exp12_summary.json",
    "v4_exp34_summary.json",
    "exp5_moe_summary.json",
    "v4_exp6_cascade_summary.json",
    "v4_exp7_swiglu_summary.json",
    "v4_exp8_micro_router_summary.json",
    "v8_exp9a_swiglu_summary.json",
    "v8_exp9b_pareto_summary.json",
)


# ---------------------------------------------------------------------------
# Zero-KeyError Accessors & Formatting Helpers
# ---------------------------------------------------------------------------


def _g(obj: Any, *keys: str, default: Any = None) -> Any:
    """Safely traverse nested dicts without ever raising KeyError/TypeError."""
    cur = obj
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _f(v: Any, digits: int = 4, signed: bool = False) -> str:
    if not _is_num(v):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(float(v))


def _pct(v: Any, digits: int = 2, signed: bool = False) -> str:
    if not _is_num(v):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return fmt.format(100.0 * float(v))


def _pp(v: Any, digits: int = 2) -> str:
    if not _is_num(v):
        return "—"
    return f"{100.0 * float(v):+.{digits}f} pp"


def _p(v: Any) -> str:
    if not _is_num(v):
        return "—"
    fv = float(v)
    if fv < 1e-4:
        return f"{fv:.2e}"
    return f"{fv:.4f}"


def _sci(v: Any) -> str:
    if not _is_num(v):
        return "—"
    return f"{float(v):.2e}"


def _clean_text(s: Any, max_len: int = 72) -> str:
    txt = str(s if s is not None else "").replace("\r", " ").replace("\n", "\\n").replace("|", "\\|").strip()
    if len(txt) > max_len:
        return txt[: max_len - 3] + "..."
    return txt


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_(no rows available)_"
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    """Read strict `\\n`-only JSONL safely (never `.splitlines()`)."""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def resolve_summary_path(target: str | Path) -> tuple[Path, Path]:
    """Resolve either a result directory or summary JSON path to `(summary_path, run_dir)`."""
    p = Path(target)
    if p.is_file():
        return p, p.parent
    if p.is_dir():
        for name in SUMMARY_FILENAMES:
            cand = p / name
            if cand.is_file():
                return cand, p
        jsons = sorted(p.glob("*summary*.json"))
        if jsons:
            return jsons[0], p
    raise FileNotFoundError(f"No KEYGRAFT v4 summary JSON found at {p}")


# ---------------------------------------------------------------------------
# EXP-1/2 Report Renderer
# ---------------------------------------------------------------------------


def render_exp12_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    la = _g(cfg, "l_a", default="?")
    lb = _g(cfg, "l_b", default="?")
    dev = _g(cfg, "device", default="?")
    is_syn = _g(cfg, "dryrun_synthetic", default=False)
    tot_s = _g(cfg, "total_elapsed_sec")
    lines.append(f"## KEYGRAFT v4 Report (`exp12`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` (L{la}) -> `{recip}` (L{lb}) | **Device:** `{dev}` "
        f"| **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(tot_s, 1)}s`"
    )
    lines.append(
        f"- **Sizes:** `N_fit={_g(cfg, 'n_fit_actual', default='?')}`, "
        f"`N_test={_g(cfg, 'n_test_actual', default='?')}`, "
        f"`N_absent={_g(cfg, 'n_absent_actual', default='?')}` (`{_g(cfg, 'absent_screening_mode', default='?')}`)"
    )

    # Verification gates
    ver = _g(data, "verification", default={})
    pt_ok = _g(ver, "planted_twin_positive_controls", "all_passed")
    sq_tr = _g(ver, "planted_twin_positive_controls", "square_dA", "min_pairwise_trace")
    md_tr = _g(ver, "planted_twin_positive_controls", "matched_dims", "min_pairwise_trace")
    hk = _g(ver, "causal_hooks_runtime_parity", default={})
    lines.append(
        f"- **Gates:** Planted-Twin=`{pt_ok}` (sq `{_f(sq_tr, 6)}`, rect `{_f(md_tr, 6)}`) | "
        f"Hooks K3_ident=`{_sci(_g(hk, 'k3_bypass_identity_max_logit_diff'))}`, "
        f"K2_ident=`{_sci(_g(hk, 'k2_pos_gated_identity_max_logit_diff'))}`, "
        f"off_pos=`{_sci(_g(hk, 'k2_pos_gated_off_pos_max_drift'))}`"
    )

    # 1. EXP-1a: W_down E1.5 + ActMatch
    lines.append("\n### EXP-1a: `W_down` E1.5 (`R_delta` / `R_mid` / `R_out`) & Activation Matching")
    wdown = _g(data, "exp1a", "wdown_e15", default={})
    e15_rows: list[list[str]] = []
    for crit in ("raw_active_energy", "rel_centered_active_energy"):
        modes = _g(wdown, crit, "modes", default={})
        for mode in ("column_demeaned", "raw_columns"):
            mblock = _g(modes, mode, default={})
            for rname in ("R_delta", "R_mid", "R_out"):
                rb = _g(mblock, rname)
                if not isinstance(rb, Mapping):
                    continue
                obs_h = _g(rb, "true", "hungarian_mean_cos")
                qnb_h = _g(rb, "Q_sub_nb", "hungarian_mean_cos")
                ci_h = _g(rb, "ci_hung_vs_Q_nb", default={})
                dh = _g(ci_h, "point", default=_g(rb, "excess_vs_Q_nb", "delta_hungarian"))
                p_h = _g(ci_h, "p_value")
                q999_obs = _g(rb, "true", "q999_colmax")
                q999_null = _g(rb, "Q_sub_nb", "q999_colmax_null")
                n_gt_q999 = _g(rb, "excess_vs_Q_nb", "n_colmax_gt_q999_null")
                mbm_obs = _g(rb, "true", "mbm_count")
                mbm_null = _g(rb, "Q_sub_nb", "mbm_count_mean")
                e15_rows.append(
                    [
                        "raw_E" if crit == "raw_active_energy" else "rel_E",
                        "demean" if mode == "column_demeaned" else "raw_col",
                        rname,
                        _f(obs_h, 5),
                        _f(qnb_h, 5),
                        f"{_f(dh, 5, signed=True)} (p={_p(p_h)})",
                        f"{_f(q999_obs, 4)} vs {_f(q999_null, 4)}" + (f" (>{n_gt_q999})" if n_gt_q999 is not None else ""),
                        f"{mbm_obs if mbm_obs is not None else '—'} vs {_f(mbm_null, 1)}",
                    ]
                )
    lines.append(
        _md_table(
            ["Select", "Cols", "Map", "Hung(obs)", "Q_nb", "ΔHung vs Q_nb (p)", "q999 (obs vs null)", "MBM (obs vs Q)"],
            e15_rows,
        )
    )

    am = _g(data, "exp1a", "activation_correlation_matching", default={})
    am_rows: list[list[str]] = []
    for crit in ("raw_active_energy", "rel_centered_active_energy"):
        for act_mode in ("raw_activations", "rel_centered_activations"):
            ab = _g(am, crit, act_mode)
            if not isinstance(ab, Mapping):
                continue
            obs_h = _g(ab, "true", "hungarian_mean_abs_r")
            qstd_h = _g(ab, "Q_on_standardized", "hungarian_mean_abs_r")
            qraw_h = _g(ab, "Q_on_raw", "hungarian_mean_abs_r")
            shuf_h = _g(ab, "fact_shuffled_null", "hungarian_mean_abs_r", default=_g(ab, "fact_shuffled", "hungarian_mean_abs_r"))
            ci_std = _g(ab, "ci_hung_vs_Q_std", default={})
            ci_raw = _g(ab, "ci_hung_vs_Q_raw", default={})
            q999_o = _g(ab, "true", "q999_colmax")
            q999_n = _g(ab, "Q_on_standardized", "q999_colmax_null")
            am_rows.append(
                [
                    "raw_E" if crit == "raw_active_energy" else "rel_E",
                    "raw_act" if act_mode == "raw_activations" else "rel_cent",
                    _f(obs_h, 5),
                    _f(qstd_h, 5),
                    f"{_f(_g(ci_std, 'point'), 5, signed=True)} (p={_p(_g(ci_std, 'p_value'))})",
                    f"{_f(_g(ci_raw, 'point'), 5, signed=True)} (p={_p(_g(ci_raw, 'p_value'))})",
                    _f(shuf_h, 5),
                    f"{_f(q999_o, 4)} vs {_f(q999_n, 4)}",
                ]
            )
    if am_rows:
        lines.append("\n**Gauge-Free Activation-Correlation Matching (`ActMatch`):**")
        lines.append(
            _md_table(
                ["Select", "Acts", "Hung(obs)", "Q_std", "ΔHung vs Q_std (p)", "ΔHung vs Q_raw (p)", "Shuf", "q999 (obs vs Q_std)"],
                am_rows,
            )
        )

    # 2. EXP-1b: Matched 2-BPE-Token Human Spectral Test
    lines.append("\n### EXP-1b: Matched 2-BPE-Token Human-Subject Spectral Test (`H_KG4`)")
    splits_1b = _g(data, "exp1b", "splits", default={})
    e1b_rows: list[list[str]] = []
    for split_mode in ("POOL_TEST", "ALL_SPLITS"):
        for cohort in ("intersection_2tok", "in_prompt_span_intersection_2tok", "donor_A_2tok", "recipient_B_2tok"):
            cb = _g(splits_1b, split_mode, cohort)
            if not isinstance(cb, Mapping) or not cb.get("available"):
                continue
            # Keep primary intersection always, and other cohorts only on POOL_TEST/ALL_SPLITS if intersection exists
            if cohort != "intersection_2tok":
                continue
            n_sub = _g(cb, "n_sub_matched", default="?")
            for mk in ("r_eff_avg", "e8_avg"):
                rp = _g(cb, "exact_permutation_relation_level", mk, default={})
                fp = _g(cb, "pooled_fact_level_permutation", mk, default={})
                pb = _g(cb, "pooled_rel_demeaned_subject_bootstrap", mk, default={})
                wb = _g(cb, "within_relation_subject_bootstrap", mk, default={})
                e1b_rows.append(
                    [
                        split_mode,
                        cohort,
                        mk,
                        str(n_sub),
                        f"{_f(_g(rp, 'diff'), 4, signed=True)} (p={_p(_g(rp, 'p_value'))})",
                        f"{_f(_g(fp, 'obs_diff_s1_minus_s2'), 4, signed=True)} (p={_p(_g(fp, 'p_value'))})",
                        f"{_f(_g(pb, 'point_diff_unbiased_no_replace'), 4, signed=True)} / "
                        f"[{_f(_g(pb, 'ci_low'), 3)}, {_f(_g(pb, 'ci_high'), 3)}] (p={_p(_g(pb, 'p_two_sided'))})",
                        f"{_f(_g(wb, 'mean_diff_s1_minus_s2'), 4, signed=True)} (p={_p(_g(wb, 'p_two_sided'))})",
                    ]
                )
    lines.append(
        _md_table(
            ["Split", "Cohort", "Metric", "n_sub", "rel_perm (diff, p)", "fact_perm (diff, p)", "pool_boot (pt / CI, p)", "within_boot (diff, p)"],
            e1b_rows,
        )
    )

    # 3. EXP-2 Geometry
    lines.append("\n### EXP-2 Geometry: Global `R_joint` vs Sublayer Maps, Top-PC, Principal Angles & Split-Half")
    geom = _g(data, "exp2_geometry", default={})
    hc = _g(geom, "heldout_test_cosines", default={})
    tr = _g(geom, "pairwise_normalized_traces", default={})
    g_rows: list[list[str]] = []
    for mname in ("R_mid", "R_delta", "R_joint", "R_out", "R_rand", "const_mu_B_d"):
        mb = _g(hc, mname)
        if not isinstance(mb, Mapping):
            continue
        g_rows.append(
            [
                mname,
                _f(_g(mb, "kappa_mid_centered", "mean"), 4),
                _f(_g(mb, "rho_cent_delta", "mean"), 4),
                _f(_g(mb, "centered_cos_hout", "mean"), 4),
                _f(_g(mb, "raw_cos_delta", "mean"), 4),
                _f(_g(tr, mname, "R_mid"), 4),
                _f(_g(tr, mname, "R_delta"), 4),
                _f(_g(tr, mname, "R_joint"), 4),
            ]
        )
    lines.append(
        _md_table(
            ["Map", "κ_mid (cent)", "ρ_cent (ΔMLP)", "cent(h_out)", "raw(ΔMLP)", "tr(·, R_mid)", "tr(·, R_delta)", "tr(·, R_joint)"],
            g_rows,
        )
    )

    # Top-128 overlaps, Principal Angles & Split-Half compact block
    top_pc = _g(geom, "top_pc_restricted_traces", default={})
    k_pick = "128" if "128" in top_pc else (sorted(top_pc.keys(), key=lambda x: int(x) if str(x).isdigit() else 9999)[0] if top_pc else None)
    if k_pick is not None:
        tblock = top_pc[k_pick]
        t_rows = []
        for sub_name, sk in (("h_mid top-k", "on_h_mid_A_top_k"), ("d_mlp top-k", "on_d_mlp_A_top_k")):
            sb = _g(tblock, sk, default={})
            t_rows.append(
                [
                    f"{sub_name} (k={k_pick})",
                    _f(_g(sb, "R_mid_vs_R_delta", "norm_trace_overlap"), 4),
                    _f(_g(sb, "R_mid_vs_R_joint", "norm_trace_overlap"), 4),
                    _f(_g(sb, "R_delta_vs_R_joint", "norm_trace_overlap"), 4),
                    _f(_g(sb, "R_mid_vs_R_out", "norm_trace_overlap", default=_g(sb, "R_delta_vs_R_out", "norm_trace_overlap")), 4),
                ]
            )
        lines.append("\n**Top-PC Restricted Overlaps (`norm_trace_overlap`):**")
        lines.append(_md_table(["Subspace", "R_mid vs R_delta", "R_mid vs R_joint", "R_delta vs R_joint", "vs R_out"], t_rows))

    pa = _g(geom, "principal_angles", default={})
    if isinstance(pa, Mapping) and pa:
        k_pa = _g(pa, "k_subspace", default="?")
        pa_rows = []
        for pname in (
            "h_mid_B_vs_d_mlp_B",
            "h_mid_A_vs_d_mlp_A",
            "R_mid_midA_vs_midB",
            "R_joint_midA_vs_midB",
            "R_delta_delA_vs_delB",
            "R_joint_delA_vs_delB",
            "R_mid_delA_vs_delB",
        ):
            pb = _g(pa, pname)
            if isinstance(pb, Mapping):
                pa_rows.append(
                    [
                        pname,
                        _f(_g(pb, "mean_cos"), 4),
                        _f(_g(pb, "mean_cos2_overlap"), 4),
                        _f(_g(pb, "median_cos"), 4),
                        _pct(_g(pb, "frac_gt_0p5"), 1),
                    ]
                )
        lines.append(f"\n**Principal Angles (`k={k_pa}`):**")
        lines.append(_md_table(["Subspace Pair", "mean cos", "mean cos²", "median cos", "frac > 0.5"], pa_rows))

    sh = _g(geom, "split_half_reliability", default={})
    if isinstance(sh, Mapping) and sh:
        sq = _g(sh, "same_quantity", default={})
        lines.append(
            f"\n- **Split-Half Reliability (`n_half={_g(sh, 'n_half', default='?')}`):** "
            f"`R_mid={_f(_g(sq, 'R_mid'), 4)}`, `R_delta={_f(_g(sq, 'R_delta'), 4)}`, "
            f"`R_out={_f(_g(sq, 'R_out'), 4)}`, `R_joint={_f(_g(sq, 'R_joint'), 4)}`, "
            f"`R_joint_rm={_f(_g(sq, 'R_joint_rank_matched'), 4)}` | "
            f"`mid×delta cross={_f(_g(sh, 'mid_vs_delta_mean_cross_trace'), 4)}`, "
            f"`disattenuated r={_f(_g(sh, 'mid_vs_delta_disattenuated_corr'), 4)}`"
        )

    # 4. EXP-2 Causal 9-Arm Table (T0 & T1) + Contrasts + Raw Samples
    causal = _g(data, "exp2_causal", default={})
    if isinstance(causal, Mapping) and not causal.get("skipped"):
        lines.append("\n### EXP-2 Causal 9-Arm Evaluation (`TEST_TRULY_ABSENT`, `T0` & `T1`)")
        by_t = _g(causal, "by_template", default={})
        for tmpl in ("T0", "T1"):
            tblock = _g(by_t, tmpl)
            if not isinstance(tblock, Mapping):
                continue
            arms = _g(tblock, "arms", default={})
            arm_order = list(arms.keys())
            preferred = [
                "base",
                "K3_live_mlpB",
                "K3_bypass_frozen_mlpB",
                "K3_wrong_subject_same_rel",
                "K3_bypass_wrong_subject_same_rel",
                "K3_shuffled_R",
                "K4_hout_swap",
                "K2_pos_gated_Rdelta_centered",
                "K2_pos_gated_Rjoint_centered",
            ]
            ordered = [a for a in preferred if a in arms] + [a for a in arm_order if a not in preferred]
            c_rows: list[list[str]] = []
            for aname in ordered:
                ov = _g(arms, aname, "overall", default={})
                s1 = _g(arms, aname, "S1", default={})
                c_rows.append(
                    [
                        aname,
                        str(_g(ov, "n", default="—")),
                        _pct(_g(ov, "raw"), 2),
                        _pct(_g(ov, "clean_no_cd"), 2),
                        _pct(_g(ov, "clean_no_bcd"), 2),
                        _pct(_g(ov, "obj_only"), 2),
                        _f(_g(ov, "mean_dlogp"), 4, signed=True),
                        f"{_pct(_g(s1, 'clean_no_bcd'), 2)} (n={_g(s1, 'n', default=0)})",
                        _f(_g(s1, "mean_dlogp"), 4, signed=True),
                    ]
                )
            lines.append(f"\n**Template `{tmpl}`:**")
            lines.append(
                _md_table(
                    ["Arm", "n", "Raw", "Clean -[C+D]", "Clean -[B+C+D]", "Obj-Only", "ΔLogP (All)", "S1 Clean -[B+C+D]", "S1 ΔLogP"],
                    c_rows,
                )
            )

            contrasts = _g(tblock, "contrasts", default={})
            key_contrasts = (
                "K3_bypass_minus_K3_bypass_wrong_subj",
                "K3_live_minus_K3_bypass",
                "K4_minus_K3_bypass",
                "K4_minus_K3_live",
                "K3_live_minus_K3_shuffled_R",
                "K2_Rdelta_minus_base",
                "K2_Rjoint_minus_base",
                "K2_Rdelta_minus_K2_Rjoint",
            )
            k_rows: list[list[str]] = []
            for ck in key_contrasts:
                cb = _g(contrasts, ck)
                if not isinstance(cb, Mapping):
                    continue
                for strat in ("overall", "S1"):
                    sb = _g(cb, strat)
                    if not isinstance(sb, Mapping) or not sb.get("available", True):
                        continue
                    bcd = _g(sb, "clean_no_bcd", default={})
                    dlp = _g(sb, "dlogp", default={})
                    k_rows.append(
                        [
                            ck,
                            strat,
                            f"{_pp(_g(bcd, 'diff'))} (McN p={_p(_g(bcd, 'mcnemar_p'))})",
                            f"{_f(_g(dlp, 'diff'), 4, signed=True)} [{_f(_g(dlp, 'ci_low'), 3)}, {_f(_g(dlp, 'ci_high'), 3)}] (p={_p(_g(dlp, 'boot_p'))})",
                        ]
                    )
            if k_rows:
                lines.append(f"\n**Key Contrasts (`{tmpl}`):**")
                lines.append(_md_table(["Contrast", "Stratum", "Clean -[B+C+D] Δ (McNemar p)", "ΔLogP Δ [95% CI] (boot p)"], k_rows))

        # Top raw decoded Clean -[B+C+D] hits from samples/exp2_causal_samples.jsonl
        samp_path = run_dir / "samples" / "exp2_causal_samples.jsonl"
        samples = _read_jsonl_strict(samp_path)
        if samples and top_samples > 0:
            priority_arms = {
                "K3_bypass_frozen_mlpB",
                "K4_hout_swap",
                "K2_pos_gated_Rdelta_centered",
                "K2_pos_gated_Rjoint_centered",
                "K3_live_mlpB",
            }
            hits = [
                s for s in samples
                if bool(s.get("clean_no_bcd")) and str(s.get("arm")) in priority_arms
            ]
            if not hits:
                hits = [s for s in samples if bool(s.get("clean_no_bcd"))]
            hits.sort(key=lambda s: float(s.get("dlogp", 0.0) or 0.0), reverse=True)
            s_rows = [
                [
                    str(s.get("template", "?")),
                    str(s.get("arm", "?")),
                    str(s.get("spectral_class", "?")),
                    _clean_text(f"{s.get('subject', '')} [{s.get('relation', '')}] -> {s.get('gold_obj', '')}", 54),
                    _f(s.get("dlogp"), 3, signed=True),
                    f"`{_clean_text(s.get('generated_text', ''), 48)}`",
                ]
                for s in hits[:top_samples]
            ]
            lines.append(f"\n**Top Raw Decoded `Clean -[B+C+D]` Hits (`{samp_path.name}`, {len(hits)} priority hits):**")
            lines.append(_md_table(["Tmpl", "Arm", "Class", "Subject [rel] -> Gold", "ΔLogP", "Generated Text"], s_rows))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-3/4 Report Renderer
# ---------------------------------------------------------------------------


def render_exp34_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    donor = _g(data, "donor", default="?")
    recip = _g(data, "recipient", default="?")
    la = _g(data, "l_A", default="?")
    lb = _g(data, "l_B", default="?")
    dev = _g(data, "device", default="?")
    is_syn = _g(data, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")
    lines.append(f"## KEYGRAFT v4 Report (`exp34`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` (L{la}) -> `{recip}` (L{lb}) | **MoE Recip:** `{_g(data, 'recipient_is_moe', default=False)}` "
        f"| **Device:** `{dev}` | **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )

    # 1. EXP-3: N_fit scaling + Lemma 1 + EXP-4c dark_mem
    exp3 = _g(data, "exp3_nfit_scaling", default={})
    if isinstance(exp3, Mapping) and exp3.get("applicable"):
        lines.append("\n### EXP-3: Within-Pair `N_fit` Scaling & Lemma 1 Nullspace Leak")
        self_s = _g(exp3, "self_swap", default={})
        shuf_s = _g(exp3, "shuffled_R", default={})
        lines.append(
            f"- **Fixed Anchors (`n_pairs={_g(exp3, 'n_eval_pairs', default='?')}`):** "
            f"`self_swap` Raw={_pct(_g(self_s, 'acc_raw'))} / Clean-[B+C+D]={_pct(_g(self_s, 'acc_clean_no_bcd'))} / ΔLogP={_f(_g(self_s, 'dlogp_norm_mean'), 3, signed=True)} | "
            f"`shuffled_R(N_max)` Raw={_pct(_g(shuf_s, 'acc_raw'))} / Clean-[B+C+D]={_pct(_g(shuf_s, 'acc_clean_no_bcd'))} / ΔLogP={_f(_g(shuf_s, 'dlogp_norm_mean'), 3, signed=True)}"
        )

        by_n = _g(exp3, "by_n_fit", default={})
        n_keys = sorted(by_n.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
        e3_rows: list[list[str]] = []
        for nk in n_keys:
            nb = by_n[nk]
            gm = _g(nb, "geometry_lemma1", default={})
            arms = _g(nb, "arms", default={})
            r_full = _g(arms, "rot_full", default={})
            r_tr = _g(arms, "rot_trunc", default={})
            r_pca = _g(arms, "pca256", default={})
            r_sh = _g(arms, "shuffled_R_matched_N", default={})
            e3_rows.append(
                [
                    str(nk),
                    _f(_g(gm, "rho_span"), 4),
                    _f(_g(gm, "omega_A"), 4),
                    _f(_g(gm, "emp_nullspace_leak"), 4),
                    _f(_g(gm, "lemma1_pred_leak"), 4),
                    f"{_pct(_g(r_full, 'acc_clean_no_bcd'), 1)} ({_pct(_g(r_full, 'acc_raw'), 1)})",
                    f"{_pct(_g(r_tr, 'acc_clean_no_bcd'), 1)} ({_pct(_g(r_tr, 'acc_raw'), 1)})",
                    f"{_pct(_g(r_pca, 'acc_clean_no_bcd'), 1)} ({_pct(_g(r_pca, 'acc_raw'), 1)})",
                    f"{_pct(_g(r_sh, 'acc_clean_no_bcd'), 1)} ({_pct(_g(r_sh, 'acc_raw'), 1)})",
                    _pct(_g(self_s, "acc_clean_no_bcd"), 1),
                ]
            )
        bk = _g(exp3, "both_known_only_comparison", default={})
        if isinstance(bk, Mapping) and "rot_full" in bk:
            gm = _g(bk, "geometry_lemma1", default={})
            e3_rows.append(
                [
                    f"bk_only ({_g(bk, 'n_fit_both_known_total', default='?')})",
                    _f(_g(gm, "rho_span"), 4),
                    _f(_g(gm, "omega_A"), 4),
                    _f(_g(gm, "emp_nullspace_leak"), 4),
                    _f(_g(gm, "lemma1_pred_leak"), 4),
                    f"{_pct(_g(bk, 'rot_full', 'acc_clean_no_bcd'), 1)} ({_pct(_g(bk, 'rot_full', 'acc_raw'), 1)})",
                    f"{_pct(_g(bk, 'rot_trunc', 'acc_clean_no_bcd'), 1)} ({_pct(_g(bk, 'rot_trunc', 'acc_raw'), 1)})",
                    "—",
                    "—",
                    _pct(_g(self_s, "acc_clean_no_bcd"), 1),
                ]
            )
        lines.append(
            _md_table(
                ["N_fit", "rho_span", "omega_A", "emp_leak", "lemma1", "full clean(raw)", "trunc clean(raw)", "pca256 clean(raw)", "shuf_N clean(raw)", "self clean"],
                e3_rows,
            )
        )

        # EXP-4c Net Dark-Mem
        dm = _g(exp3, "exp4c_dark_mem", "by_n_fit", default={})
        if isinstance(dm, Mapping) and dm:
            lines.append("\n### EXP-4c: Net Dark-Memory (`rot - shuffled_R`, `Clean -[B+C+D]` & `ΔLogP`)")
            dm_rows: list[list[str]] = []
            for nk in sorted(dm.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
                dmb = dm[nk]
                if not isinstance(dmb, Mapping) or not dmb.get("applicable"):
                    continue
                for rkey, label in (("net_rot_full_minus_shuffled", "rot_full"), ("net_rot_trunc_minus_shuffled", "rot_trunc")):
                    nb = _g(dmb, rkey, default={})
                    for strat in ("overall", "S1", "S2"):
                        sb = _g(nb, strat, default={})
                        bcd = _g(sb, "by_clean_mode", "clean_no_bcd", default={})
                        dm_rows.append(
                            [
                                str(nk),
                                label,
                                strat,
                                str(_g(sb, "n", default=0)),
                                _pct(_g(bcd, "rot_acc"), 2),
                                _pct(_g(bcd, "shuffled_acc"), 2),
                                f"{_pp(_g(bcd, 'net_acc'))} (McN p={_p(_g(bcd, 'mcnemar', 'p_value'))})",
                                _f(_g(sb, "dlogp_norm_net"), 4, signed=True),
                            ]
                        )
            lines.append(
                _md_table(
                    ["N_fit", "Arm", "Stratum", "n", "rot Clean", "shuf Clean", "Net Clean (McN p)", "Net ΔLogP"],
                    dm_rows,
                )
            )

    # 2. EXP-4a: E1.4 Write-Space vs Hidden-Space Rescue
    e4a = _g(data, "exp4a_write_space_rescue", default={})
    if isinstance(e4a, Mapping) and e4a.get("applicable"):
        lines.append("\n### EXP-4a: `E1.4` Write-Space vs Hidden-Space Causal Restoration")
        by_k = _g(e4a, "by_k", default={})
        gate_rows: list[list[str]] = []
        mode_rows: list[list[str]] = []
        for kk in sorted(by_k.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
            kb = by_k[kk]
            gate_rows.append(
                [
                    str(kk),
                    str(_g(kb, "n_failed_swaps", default="?")),
                    str(_g(kb, "model_dtype", default="?")),
                    _sci(_g(kb, "max_write_energy_rel_err_fp32")),
                    f"{_sci(_g(kb, 'max_realized_write_energy_rel_err'))} (<{_sci(_g(kb, 'realized_write_energy_tol'))})",
                    _sci(_g(kb, "max_hidden_energy_rel_err")),
                    _f(_g(kb, "write_norm_ratio_nat_over_rot_hidden", "live_mean"), 3),
                    _f(_g(kb, "no_key_write_energy_audit", "no_key_over_native_realized_write_norm_ratio_mean"), 3),
                ]
            )
            modes = _g(kb, "modes", default={})
            for mn in (
                "restore_native_k",
                "restore_rot_q2pi_write_matched",
                "restore_rot_q2pi_hidden_matched",
                "restore_random_write_matched",
                "restore_no_key_k",
            ):
                mb = _g(modes, mn)
                if not isinstance(mb, Mapping):
                    continue
                mode_rows.append(
                    [
                        str(kk),
                        mn,
                        _pct(_g(mb, "acc_raw"), 2),
                        _pct(_g(mb, "acc_clean_no_cd"), 2),
                        _pct(_g(mb, "acc_clean_no_bcd"), 2),
                        _pct(_g(mb, "acc_obj_only"), 2),
                        _f(_g(mb, "dlogp_norm_mean"), 4, signed=True),
                    ]
                )
        lines.append("**Realized Post-Cast Energy Gates & Norm Ratios:**")
        lines.append(
            _md_table(
                ["k", "n_fail", "dtype", "fp32 write err", "realized write err (tol)", "hidden err", "nat/rot_hid ratio", "no_key/nat ratio"],
                gate_rows,
            )
        )
        lines.append("\n**Restoration Modes:**")
        lines.append(_md_table(["k", "Mode", "Raw", "Clean -[C+D]", "Clean -[B+C+D]", "Obj-Only", "ΔLogP"], mode_rows))
    elif isinstance(e4a, Mapping):
        lines.append(f"\n### EXP-4a: _(not applicable: `{_g(e4a, 'reason', default='skipped')}`)_")

    # 3. EXP-4b: Unconfounded Mid-Window E1.3
    e4b = _g(data, "exp4b_unconfounded_e13_mid", default={})
    if isinstance(e4b, Mapping) and e4b.get("applicable"):
        lines.append(
            f"\n### EXP-4b: Unconfounded Mid-Window `E1.3` "
            f"(mid=`{_g(e4b, 'mid_window')}`, full=`{_g(e4b, 'full_window')}`)"
        )
        cv_rows: list[list[str]] = []
        for cv_key, label in (
            ("cv_200seed_raw", "raw"),
            ("cv_200seed_clean_no_bcd", "clean_no_bcd"),
            ("synthetic_label_smoke_cv", "syn_smoke"),
        ):
            cvb = _g(e4b, cv_key)
            if not isinstance(cvb, Mapping) or cvb.get("status") != "ok":
                continue
            contrasts = _g(cvb, "contrasts", default={})
            for cname in (
                "M0_res_ans_mid_vs_M0",
                "M1_neuron_ans_mid_vs_M0_res_ans_mid",
                "M1_neuron_ans_mid_vs_M0",
                "M1_neuron_ans_full_vs_M0",
                "M1_neuron_over_res_full_vs_M0_res_ans_full",
            ):
                cb = _g(contrasts, cname)
                if not isinstance(cb, Mapping):
                    continue
                ma = _g(cb, "model_a", default="")
                mb = _g(cb, "model_b", default="")
                au_a = _g(cvb, "models", ma, "auroc_mean")
                au_b = _g(cvb, "models", mb, "auroc_mean")
                cv_rows.append(
                    [
                        label,
                        cname,
                        f"{_f(au_a, 4)} vs {_f(au_b, 4)}",
                        f"{_f(_g(cb, 'delta_auroc_mean'), 4, signed=True)} ± {_f(_g(cb, 'delta_auroc_sd'), 4)}",
                        f"{_g(cb, 'n_le_0', default='?')}/{_g(cb, 'n_seeds', default='?')}",
                        _p(_g(cb, "delong_pooled_oof", "p_value")),
                        _p(_g(cb, "lr_p_value")),
                    ]
                )
        lines.append(
            _md_table(
                ["Target", "Contrast", "AUROC (A vs B)", "ΔAUROC mean ± sd", "n<=0 / seeds", "DeLong p", "LR p"],
                cv_rows,
            )
        )
    elif isinstance(e4b, Mapping):
        lines.append(f"\n### EXP-4b: _(not applicable: `{_g(e4b, 'reason', default='skipped')}`)_")

    # 4. EXP-4d: Copy-Scissors Layer Curve
    e4d = _g(data, "exp4d_copy_scissors", default={})
    if isinstance(e4d, Mapping) and e4d.get("applicable"):
        lines.append(f"\n### EXP-4d: Copy-Scissors Late-Layer Curve (`n_pairs={_g(e4d, 'n_pairs', default='?')}`)")
        by_l = _g(e4d, "by_layer", default={})
        l_rows: list[list[str]] = []
        for lk in sorted(by_l.keys(), key=lambda x: int(str(x).lstrip("L")) if str(x).lstrip("L").isdigit() else 0):
            lb_d = by_l[lk]
            pos = _g(lb_d, "positions", default={})
            ls = _g(pos, "last_subj", default={})
            ap = _g(pos, "ans_pos", default={})
            l_rows.append(
                [
                    f"L{_g(lb_d, 'l_A', default='?')}->L{_g(lb_d, 'l_B', default='?')}",
                    f"{_pct(_g(ls, 'self_swap', 'acc_clean_no_bcd'), 1)} / {_pct(_g(ap, 'self_swap', 'acc_clean_no_bcd'), 1)}",
                    f"{_pct(_g(ls, 'rot_donor_key', 'acc_clean_no_bcd'), 1)} / {_pct(_g(ap, 'rot_donor_key', 'acc_clean_no_bcd'), 1)}",
                    f"{_f(_g(ls, 'rot_donor_key', 'dlogp_norm_mean'), 3, signed=True)} / {_f(_g(ap, 'rot_donor_key', 'dlogp_norm_mean'), 3, signed=True)}",
                    f"{_pct(_g(ls, 'shuffled_R', 'acc_clean_no_bcd'), 1)} / {_pct(_g(ap, 'shuffled_R', 'acc_clean_no_bcd'), 1)}",
                ]
            )
        lines.append(
            _md_table(
                ["Layer (A->B)", "self Clean (subj / ans)", "rot Clean (subj / ans)", "rot ΔLogP (subj / ans)", "shuf Clean (subj / ans)"],
                l_rows,
            )
        )
        cr = _g(e4d, "copy_scissors_crossings", default={})
        cr_rows: list[list[str]] = []
        for arm in ("self_swap", "rot_donor_key"):
            for met in ("clean_no_bcd", "raw", "dlogp_norm"):
                for grp in ("overall", "Type-I", "Type-II"):
                    cb = _g(cr, arm, met, grp)
                    if not isinstance(cb, Mapping):
                        continue
                    cr_rows.append(
                        [
                            arm,
                            met,
                            grp,
                            _f(_g(cb, "crossing_layer"), 2),
                            f"[{_f(_g(cb, 'ci_low'), 2)}, {_f(_g(cb, 'ci_high'), 2)}]",
                            _pct(_g(cb, "frac_boot_crossed"), 1),
                        ]
                    )
        if cr_rows:
            lines.append("\n**Interpolated Crossing Layer `l_copy`:**")
            lines.append(_md_table(["Arm", "Metric", "Group", "l_copy", "95% CI", "Boot Crossed"], cr_rows))
    elif isinstance(e4d, Mapping):
        lines.append(f"\n### EXP-4d: _(not applicable: `{_g(e4d, 'reason', default='skipped')}`)_")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-5 MoE Report Renderer
# ---------------------------------------------------------------------------


def _compute_exp5_discordant_rescues(
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> dict[str, Any]:
    """Compute exact C01-only vs C10-only rescue counts + raw samples from JSONL (or NPZ fallback)."""
    samp_path = run_dir / "samples" / "exp5_moe_samples.jsonl"
    samples = _read_jsonl_strict(samp_path)
    out: dict[str, Any] = {"source": None, "counts": {}, "c01_only_examples": [], "c10_only_examples": []}

    if samples:
        by_pair: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in samples:
            pidx = row.get("pair_idx")
            arm = row.get("arm")
            if isinstance(pidx, int) and isinstance(arm, str):
                by_pair[pidx][arm] = row
        out["source"] = samp_path.name
        for mkey, acc_field in (("clean_no_bcd", "acc_clean_no_bcd"), ("raw", "acc_raw")):
            c01_only: list[dict[str, Any]] = []
            c10_only: list[dict[str, Any]] = []
            both_rescued = 0
            c00_hits = 0
            c00_lost_c01 = 0
            c00_lost_c10 = 0
            n_pairs = 0
            for pidx in sorted(by_pair.keys()):
                pmap = by_pair[pidx]
                if not all(a in pmap for a in ("C00", "C10", "C01")):
                    continue
                n_pairs += 1
                y00 = bool(pmap["C00"].get(acc_field))
                y10 = bool(pmap["C10"].get(acc_field))
                y01 = bool(pmap["C01"].get(acc_field))
                if y00:
                    c00_hits += 1
                    if not y01:
                        c00_lost_c01 += 1
                    if not y10:
                        c00_lost_c10 += 1
                else:
                    if y01 and not y10:
                        c01_only.append(pmap)
                    elif y10 and not y01:
                        c10_only.append(pmap)
                    elif y01 and y10:
                        both_rescued += 1
            out["counts"][mkey] = {
                "n_pairs": n_pairs,
                "c00_hits": c00_hits,
                "c01_only_rescued": len(c01_only),
                "c10_only_rescued": len(c10_only),
                "both_rescued": both_rescued,
                "c00_lost_in_c01": c00_lost_c01,
                "c00_lost_in_c10": c00_lost_c10,
            }
            if mkey == "clean_no_bcd":
                c01_only.sort(
                    key=lambda pm: float(pm["C01"].get("delta_logp_step0", 0.0) or 0.0)
                    - float(pm["C00"].get("delta_logp_step0", 0.0) or 0.0),
                    reverse=True,
                )
                c10_only.sort(
                    key=lambda pm: float(pm["C10"].get("delta_logp_step0", 0.0) or 0.0)
                    - float(pm["C00"].get("delta_logp_step0", 0.0) or 0.0),
                    reverse=True,
                )
                out["c01_only_examples"] = c01_only[:top_samples]
                out["c10_only_examples"] = c10_only[:top_samples]
        return out

    npz_path = run_dir / "exp5_moe_per_fact.npz"
    if npz_path.is_file():
        z = np.load(npz_path, allow_pickle=False)
        out["source"] = npz_path.name
        for mkey in ("clean_no_bcd", "raw"):
            k00, k10, k01 = f"C00_acc_{mkey}", f"C10_acc_{mkey}", f"C01_acc_{mkey}"
            if k00 in z and k10 in z and k01 in z:
                y00 = z[k00].astype(bool)
                y10 = z[k10].astype(bool)
                y01 = z[k01].astype(bool)
                out["counts"][mkey] = {
                    "n_pairs": int(y00.size),
                    "c00_hits": int(y00.sum()),
                    "c01_only_rescued": int((~y00 & y01 & ~y10).sum()),
                    "c10_only_rescued": int((~y00 & y10 & ~y01).sum()),
                    "both_rescued": int((~y00 & y01 & y10).sum()),
                    "c00_lost_in_c01": int((y00 & ~y01).sum()),
                    "c00_lost_in_c10": int((y00 & ~y10).sum()),
                }
    return out


def render_exp5_moe_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    la = _g(cfg, "l_A", default="?")
    lb = _g(cfg, "l_B", default="?")
    dev = _g(data, "device", default="?")
    is_syn = _g(data, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")
    lines.append(f"## KEYGRAFT v4 Report (`exp5_moe`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` (L{la}) -> `{recip}` (L{lb}) | **Device:** `{dev}` "
        f"| **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )

    # 1. G_MOE_PARITY
    gp = _g(data, "G_MOE_PARITY", default={})
    lines.append("\n### `G_MOE_PARITY` Gate")
    lines.append(
        _md_table(
            ["Passed", "Format", "norm_topk", "Post Layers", "Delta Max Logit", "B=2 Max Logit", "Raw Mean Logit (Tol)", "Max Layer Rel L2", "Raw Top1"],
            [
                [
                    str(_g(gp, "passed", default="?")),
                    str(_g(gp, "experts_format", default="?")),
                    str(_g(gp, "effective_norm_topk_prob", default="?")),
                    str(_g(gp, "n_moe_post_layers", default="?")),
                    _sci(_g(gp, "max_abs_logit_diff")),
                    _sci(_g(gp, "batched_b2_max_abs_logit_diff")),
                    f"{_f(_g(gp, 'raw_recomp_mean_abs_logit_diff'), 5)} (<{_f(_g(gp, 'raw_mean_logit_tol'), 4)})",
                    _f(_g(gp, "max_layer_raw_recomp_rel_l2_err"), 5),
                    _pct(_g(gp, "raw_recomp_top1_match_rate"), 1),
                ]
            ],
        )
    )

    # 2. EXP-5 7-Arm 2x2 Causal MoE Clamp Table
    e5 = _g(data, "exp5_causal_moe_2x2", default={})
    stats = _g(e5, "statistics", default={})
    arm_order = ("base", "C_shuf", "C00", "C10", "C01", "C11_clamp_both", "C11_self_swap")
    lines.append(
        f"\n### EXP-5: 7-Arm `2×2` Causal MoE Clamp "
        f"(`n_pairs={_g(e5, 'n_pairs', default='?')}`, Type-I=`{_g(e5, 'n_type_I', default='?')}`, Type-II=`{_g(e5, 'n_type_II', default='?')}`)"
    )

    arm_rows: list[list[str]] = []
    for aname in arm_order:
        a_all_bcd = _g(stats, "all_pairs__clean_no_bcd", "arms", aname, default={})
        a_all_raw = _g(stats, "all_pairs__raw", "arms", aname, default={})
        a_all_obj = _g(stats, "all_pairs__obj_only", "arms", aname, default={})
        a_t1_bcd = _g(stats, "type_I__clean_no_bcd", "arms", aname, default={})
        a_t2_bcd = _g(stats, "type_II__clean_no_bcd", "arms", aname, default={})
        a_lp0 = _g(stats, "continuous_all__delta_logp_step0", "arms", aname, default={})
        a_lpm = _g(stats, "continuous_all__delta_logp_obj_mean", "arms", aname, default={})
        hits_str = f" ({a_all_bcd['n_hits']})" if isinstance(a_all_bcd.get("n_hits"), int) else ""
        arm_rows.append(
            [
                aname,
                f"{_pct(_g(a_all_bcd, 'mean'), 2)}{hits_str}",
                _pct(_g(a_all_raw, "mean"), 2),
                _pct(_g(a_all_obj, "mean"), 2),
                _pct(_g(a_t1_bcd, "mean"), 2),
                _pct(_g(a_t2_bcd, "mean"), 2),
                _f(_g(a_lp0, "mean"), 3, signed=True),
                _f(_g(a_lpm, "mean"), 3, signed=True),
            ]
        )
    lines.append(
        _md_table(
            ["Arm", "All Clean -[B+C+D] (hits)", "All Raw", "All Obj-Only", "Type-I Clean", "Type-II Clean", "ΔLogP step0", "ΔLogP obj_mean"],
            arm_rows,
        )
    )

    # Lifts & MoE Gap Attribution across slices
    lift_rows: list[list[str]] = []
    for skey, slabel in (
        ("all_pairs__clean_no_bcd", "All (Clean -[B+C+D])"),
        ("all_pairs__raw", "All (Raw)"),
        ("type_I__clean_no_bcd", "Type-I (Clean)"),
        ("type_II__clean_no_bcd", "Type-II (Clean)"),
        ("continuous_all__delta_logp_step0", "All (ΔLogP step0)"),
    ):
        sb = _g(stats, skey)
        if not isinstance(sb, Mapping):
            continue
        is_cont = skey.startswith("continuous_")
        fmt_d = (lambda v: _f(v, 3, signed=True)) if is_cont else (lambda v: _pp(v, 2))
        rl = _g(sb, "router_lift_C10_minus_C00", default={})
        wl = _g(sb, "within_shared_lift_C01_minus_C00", default={})
        syn_m = _g(
            sb,
            "synergy_delta_moe",
            default=_g(sb, "synergy_vs_clamp_both", default=_g(sb, "synergy_delta_vs_self_swap", default={})),
        )
        gd = _g(sb, "gap_decomposition_moe", default={})
        rl_val = _g(rl, "diff", default=_g(rl, "point"))
        rl_p = _g(rl, "cluster_boot_p", default=_g(rl, "p_value"))
        wl_val = _g(wl, "diff", default=_g(wl, "point"))
        wl_p = _g(wl, "cluster_boot_p", default=_g(wl, "p_value"))
        syn_val = _g(syn_m, "point", default=_g(syn_m, "diff"))
        syn_p = _g(syn_m, "p_value", default=_g(syn_m, "cluster_boot_p"))
        lift_rows.append(
            [
                slabel,
                f"{fmt_d(rl_val)} (p={_p(rl_p)})",
                f"{fmt_d(wl_val)} (p={_p(wl_p)})",
                f"{fmt_d(syn_val)} (p={_p(syn_p)})",
                _pct(_g(gd, "frac_moe_gap_router"), 1),
                _pct(_g(gd, "frac_moe_gap_within_shared"), 1),
                _pct(_g(gd, "frac_moe_gap_synergy"), 1),
            ]
        )
    if lift_rows:
        lines.append("\n**Causal `2×2` Lifts & MoE Gap Attribution (`C11_clamp_both - C00`):**")
        lines.append(
            _md_table(
                ["Slice", "Router Lift (C10-C00)", "Within-Shared Lift (C01-C00)", "Synergy", "% Router", "% Within-Shared", "% Synergy"],
                lift_rows,
            )
        )

    # 2b. Optional Dual-Position (`[p_subj, t_ans]`) MoE Clamp Table (EXP-5b)
    all_bcd_arms_map = _g(stats, "all_pairs__clean_no_bcd", "arms", default={})
    inline_dual_arms = (
        [
            aname
            for aname in all_bcd_arms_map.keys()
            if aname not in arm_order
            and any(tok in str(aname).lower() for tok in ("dual", "ans_pos", "t_ans", "two_pos"))
        ]
        if isinstance(all_bcd_arms_map, Mapping)
        else []
    )
    if inline_dual_arms:
        dp_inline_rows: list[list[str]] = []
        for aname in inline_dual_arms:
            a_all_bcd = _g(stats, "all_pairs__clean_no_bcd", "arms", aname, default={})
            a_all_raw = _g(stats, "all_pairs__raw", "arms", aname, default={})
            a_all_obj = _g(stats, "all_pairs__obj_only", "arms", aname, default={})
            a_t1_bcd = _g(stats, "type_I__clean_no_bcd", "arms", aname, default={})
            a_t2_bcd = _g(stats, "type_II__clean_no_bcd", "arms", aname, default={})
            a_lp0 = _g(stats, "continuous_all__delta_logp_step0", "arms", aname, default={})
            a_lpm = _g(stats, "continuous_all__delta_logp_obj_mean", "arms", aname, default={})
            hits_str = f" ({a_all_bcd['n_hits']})" if isinstance(a_all_bcd.get("n_hits"), int) else ""
            dp_inline_rows.append(
                [
                    str(aname),
                    f"{_pct(_g(a_all_bcd, 'mean'), 2)}{hits_str}",
                    _pct(_g(a_all_raw, "mean"), 2),
                    _pct(_g(a_all_obj, "mean"), 2),
                    _pct(_g(a_t1_bcd, "mean"), 2),
                    _pct(_g(a_t2_bcd, "mean"), 2),
                    _f(_g(a_lp0, "mean"), 3, signed=True),
                    _f(_g(a_lpm, "mean"), 3, signed=True),
                ]
            )
        lines.append("\n**Dual-Position `[p_subj, t_ans]` MoE Clamp Arms (`dual_pos`):**")
        lines.append(
            _md_table(
                ["Arm", "All Clean -[B+C+D] (hits)", "All Raw", "All Obj-Only", "Type-I Clean", "Type-II Clean", "ΔLogP step0", "ΔLogP obj_mean"],
                dp_inline_rows,
            )
        )

    dp_block: Any = None
    for cand_dp in (
        _g(data, "exp5_dual_pos_2x2"),
        _g(data, "dual_pos"),
        _g(data, "exp5_dual_pos"),
        _g(data, "exp5_dual_pos_moe_2x2"),
        _g(data, "exp5_causal_moe_dual_pos"),
        _g(e5, "dual_pos"),
        _g(e5, "dual_pos_clamp"),
    ):
        if isinstance(cand_dp, Mapping) and cand_dp and not cand_dp.get("skipped"):
            dp_block = cand_dp
            break

    if isinstance(dp_block, Mapping):
        dp_n = _g(dp_block, "n_pairs", default=_g(e5, "n_pairs", default="?"))
        dp_pos = _g(dp_block, "positions", default="[p_subj, t_ans]")
        lines.append(f"\n### EXP-5b: Dual-Position MoE Clamp (`dual_pos`, positions=`{dp_pos}`, `n_pairs={dp_n}`)")

        dp_parity = _g(dp_block, "parity", default=_g(dp_block, "G_MOE_PARITY_dual_pos", default=_g(data, "G_MOE_PARITY_dual_pos")))
        if isinstance(dp_parity, Mapping) and dp_parity:
            lines.append(
                f"- **Dual-Pos Parity:** passed=`{_g(dp_parity, 'passed', default='?')}` | "
                f"delta_max_logit=`{_sci(_g(dp_parity, 'max_abs_logit_diff'))}` | "
                f"raw_mean_logit=`{_f(_g(dp_parity, 'raw_recomp_mean_abs_logit_diff'), 5)}`"
            )

        dp_stats = _g(dp_block, "statistics")
        dp_arms_key = (
            "arms_all"
            if isinstance(dp_stats, Mapping) and isinstance(_g(dp_stats, "all_pairs__clean_no_bcd", "arms_all"), Mapping)
            else "arms"
        )
        if isinstance(dp_stats, Mapping) and isinstance(_g(dp_stats, "all_pairs__clean_no_bcd", dp_arms_key), Mapping):
            dp_arm_names = list(_g(dp_stats, "all_pairs__clean_no_bcd", dp_arms_key).keys())
            dp_rows: list[list[str]] = []
            for aname in dp_arm_names:
                a_all_bcd = _g(dp_stats, "all_pairs__clean_no_bcd", dp_arms_key, aname, default={})
                a_all_raw = _g(dp_stats, "all_pairs__raw", dp_arms_key, aname, default={})
                a_all_obj = _g(dp_stats, "all_pairs__obj_only", dp_arms_key, aname, default={})
                a_t1_bcd = _g(dp_stats, "type_I__clean_no_bcd", dp_arms_key, aname, default={})
                a_t2_bcd = _g(dp_stats, "type_II__clean_no_bcd", dp_arms_key, aname, default={})
                a_lp0 = _g(dp_stats, "continuous_all__delta_logp_step0", dp_arms_key, aname, default={})
                a_lpm = _g(dp_stats, "continuous_all__delta_logp_obj_mean", dp_arms_key, aname, default={})
                hits_str = f" ({a_all_bcd['n_hits']})" if isinstance(a_all_bcd.get("n_hits"), int) else ""
                dp_rows.append(
                    [
                        str(aname),
                        f"{_pct(_g(a_all_bcd, 'mean'), 2)}{hits_str}",
                        _pct(_g(a_all_raw, "mean"), 2),
                        _pct(_g(a_all_obj, "mean"), 2),
                        _pct(_g(a_t1_bcd, "mean"), 2),
                        _pct(_g(a_t2_bcd, "mean"), 2),
                        _f(_g(a_lp0, "mean"), 3, signed=True),
                        _f(_g(a_lpm, "mean"), 3, signed=True),
                    ]
                )
            lines.append(
                _md_table(
                    ["Arm", "All Clean -[B+C+D] (hits)", "All Raw", "All Obj-Only", "Type-I Clean", "Type-II Clean", "ΔLogP step0", "ΔLogP obj_mean"],
                    dp_rows,
                )
            )
            dp_lift_rows: list[list[str]] = []
            for skey, slabel in (
                ("all_pairs__clean_no_bcd", "All (Clean -[B+C+D])"),
                ("type_I__clean_no_bcd", "Type-I (Clean)"),
                ("type_II__clean_no_bcd", "Type-II (Clean)"),
                ("continuous_all__delta_logp_step0", "All (ΔLogP step0)"),
            ):
                sb = _g(dp_stats, skey)
                if not isinstance(sb, Mapping):
                    continue
                is_cont = skey.startswith("continuous_")
                fmt_d = (lambda v: _f(v, 3, signed=True)) if is_cont else (lambda v: _pp(v, 2))
                rl = _g(sb, "router_lift_C10_minus_C00", default={})
                wl = _g(sb, "within_shared_lift_C01_minus_C00", default={})
                gd = _g(sb, "gap_decomposition_moe", default={})
                if rl or wl or gd:
                    dp_lift_rows.append(
                        [
                            slabel,
                            f"{fmt_d(_g(rl, 'diff', default=_g(rl, 'point')))} (p={_p(_g(rl, 'cluster_boot_p', default=_g(rl, 'p_value')))})",
                            f"{fmt_d(_g(wl, 'diff', default=_g(wl, 'point')))} (p={_p(_g(wl, 'cluster_boot_p', default=_g(wl, 'p_value')))})",
                            _pct(_g(gd, "frac_moe_gap_router"), 1),
                            _pct(_g(gd, "frac_moe_gap_within_shared"), 1),
                        ]
                    )
            if dp_lift_rows:
                lines.append("\n**Dual-Pos Lifts & Gap Attribution:**")
                lines.append(
                    _md_table(["Slice", "Router Lift", "Within-Shared Lift", "% Router", "% Within-Shared"], dp_lift_rows)
                )
        elif isinstance(_g(dp_block, "arms"), Mapping):
            dp_rows = []
            for aname, ab in _g(dp_block, "arms").items():
                if not isinstance(ab, Mapping):
                    continue
                dp_rows.append(
                    [
                        str(aname),
                        _pct(_g(ab, "acc_clean_no_bcd", default=_g(ab, "clean_no_bcd", default=_g(ab, "mean"))), 2),
                        _pct(_g(ab, "acc_raw", default=_g(ab, "raw")), 2),
                        _pct(_g(ab, "acc_obj_only", default=_g(ab, "obj_only")), 2),
                        _f(_g(ab, "delta_logp_step0", default=_g(ab, "dlogp_mean", default=_g(ab, "mean_dlogp"))), 3, signed=True),
                        _pct(_g(ab, "ceiling_closure_clean_no_bcd", default=_g(ab, "ceiling_closure")), 1),
                    ]
                )
            if dp_rows:
                lines.append(
                    _md_table(["Arm", "Clean -[B+C+D]", "Raw", "Obj-Only", "ΔLogP", "Ceiling Closure"], dp_rows)
                )

        # Optional dual-pos vs single-pos lift summary block
        dp_cmp = _g(dp_block, "dual_vs_subj_only", default=_g(dp_block, "contrasts"))
        if isinstance(dp_cmp, Mapping) and dp_cmp:
            cmp_rows: list[list[str]] = []
            for cname, cb in dp_cmp.items():
                if not isinstance(cb, Mapping):
                    continue
                diff_v = _g(cb, "diff", default=_g(cb, "point", default=_g(cb, "clean_no_bcd", "diff")))
                pval = _g(cb, "mcnemar_p", default=_g(cb, "p_value", default=_g(cb, "cluster_boot_p", default=_g(cb, "clean_no_bcd", "mcnemar_p"))))
                cmp_rows.append([str(cname), _pp(diff_v, 2), _p(pval)])
            if cmp_rows:
                lines.append("\n**Dual-Pos vs Single-Pos Contrasts:**")
                lines.append(_md_table(["Contrast", "Δ Clean -[B+C+D]", "p-value"], cmp_rows))

    # 3. C00 Routing Overlap
    ov = _g(e5, "c00_routing_overlap", default={})
    if isinstance(ov, Mapping) and ov:
        lines.append(
            f"\n- **`C00` Routing Overlap (all post-layers):** "
            f"`shared_expert_frac={_pct(_g(ov, 'mean_shared_expert_frac_all_post_layers'), 2)}`, "
            f"`router_jaccard={_f(_g(ov, 'mean_router_jaccard_all_post_layers'), 4)}`, "
            f"`top1_match={_pct(_g(ov, 'mean_top1_match_rate_all_post_layers'), 2)}`"
        )

    # 4. Discordant C01-only vs C10-only rescues + raw examples
    disc = _compute_exp5_discordant_rescues(run_dir, top_samples=top_samples)
    if disc["counts"]:
        lines.append(f"\n### Discordant Rescue Audit (`C01`-only vs `C10`-only, source=`{disc['source']}`)")
        d_rows = []
        for mkey in ("clean_no_bcd", "raw"):
            c = disc["counts"].get(mkey)
            if not c:
                continue
            d_rows.append(
                [
                    mkey,
                    str(c["n_pairs"]),
                    str(c["c00_hits"]),
                    str(c["c01_only_rescued"]),
                    str(c["c10_only_rescued"]),
                    str(c["both_rescued"]),
                    f"C01:-{c['c00_lost_in_c01']} / C10:-{c['c00_lost_in_c10']}",
                ]
            )
        lines.append(
            _md_table(
                ["Mode", "n_pairs", "C00 hits", "C01-only rescued", "C10-only rescued", "Both rescued", "C00->lost"],
                d_rows,
            )
        )

        for label, ex_list in (
            ("Top `C01`-only Raw Rescues (`C00=0, C10=0, C01=1`)", disc["c01_only_examples"]),
            ("Top `C10`-only Raw Rescues (`C00=0, C01=0, C10=1`)", disc["c10_only_examples"]),
        ):
            if not ex_list:
                continue
            s_rows = []
            for pmap in ex_list:
                r00, r10, r01 = pmap["C00"], pmap["C10"], pmap["C01"]
                s_rows.append(
                    [
                        str(r00.get("relation_type", "?")),
                        _clean_text(f"{r00.get('host_subj', '')} -> {r00.get('target_subj', '')} ({r00.get('target_obj', '')})", 46),
                        f"`{_clean_text(r00.get('generated_text', ''), 28)}`",
                        f"`{_clean_text(r10.get('generated_text', ''), 28)}`",
                        f"`{_clean_text(r01.get('generated_text', ''), 28)}`",
                    ]
                )
            lines.append(f"\n**{label}:**")
            lines.append(_md_table(["Type", "Host -> Target (Gold)", "C00 Gen", "C10 Gen", "C01 Gen"], s_rows))

    # 5. MoE Barrier-3 Geometry
    fg = _g(data, "moe_barrier3_frame_geometry", default={})
    if isinstance(fg, Mapping) and fg:
        lines.append("\n### MoE Barrier-3 Frame Geometry")
        mt = _g(fg, "matrix_traces", default={})
        sh = _g(fg, "split_half_reliability", default={})
        lines.append(
            f"- **Traces:** `<R_mid, R_delta>={_f(_g(mt, 'cos_R_mid_vs_R_delta'), 4)}`, "
            f"`<R_mid, R_out>={_f(_g(mt, 'cos_R_mid_vs_R_out'), 4)}`, "
            f"`<R_joint, R_mid>={_f(_g(mt, 'cos_R_joint_vs_R_mid'), 4)}`, "
            f"`<R_joint, R_delta>={_f(_g(mt, 'cos_R_joint_vs_R_delta'), 4)}`"
        )
        if isinstance(sh, Mapping) and sh.get("available"):
            lines.append(
                f"- **Split-Half (`n_half={_g(sh, 'n_half')}`):** "
                f"`self_mid={_f(_g(sh, 'self_mid_h1_h2'), 4)}`, `self_delta={_f(_g(sh, 'self_delta_h1_h2'), 4)}`, "
                f"`self_out={_f(_g(sh, 'self_out_h1_h2'), 4)}`, "
                f"`cross_mid_delta={_f(_g(sh, 'cross_mid_h1_vs_delta_h2'), 4)}`"
            )
        ho = _g(fg, "heldout_centered_pool_test", default={})
        ho_rows = []
        for mname in ("R_mid", "R_delta", "R_joint", "R_out", "R_shuf"):
            ho_rows.append(
                [
                    mname,
                    _f(_g(ho, "h_mid", mname, "mean_centered_cos"), 4),
                    _f(_g(ho, "d_mlp", mname, "mean_centered_cos"), 4),
                    _f(_g(ho, "h_out", mname, "mean_centered_cos"), 4),
                ]
            )
        lines.append(_md_table(["Map", "h_mid cent cos", "d_mlp cent cos", "h_out cent cos"], ho_rows))

    # 6. Active-Expert E1.5
    e15 = _g(data, "e15_active_expert_wdown", default={})
    if isinstance(e15, Mapping) and not e15.get("skipped"):
        lines.append("\n### Active-Expert `E1.5` Dictionary Alignment")
        e15_rows = []
        for mname in ("R_delta", "R_mid", "R_out"):
            mb = _g(e15, mname)
            if not isinstance(mb, Mapping):
                continue
            for vname in ("col_demeaned", "raw"):
                vb = _g(mb, vname)
                if not isinstance(vb, Mapping):
                    continue
                dh_q = _g(vb, "delta_hungarian_vs_q_norm_before", default={})
                dh_r = _g(vb, "delta_hungarian_vs_rand", default={})
                e15_rows.append(
                    [
                        mname,
                        vname,
                        _f(_g(vb, "R_Wdown_A", "hungarian_mean_cos_topN"), 5),
                        _f(_g(vb, "R_Wdown_A_Q_topN_norm_before_5draws", "hungarian_mean_cos_topN"), 5),
                        f"{_f(_g(dh_q, 'point'), 5, signed=True)} (p={_p(_g(dh_q, 'p_value'))})",
                        f"{_f(_g(dh_r, 'point'), 5, signed=True)} (p={_p(_g(dh_r, 'p_value'))})",
                    ]
                )
        lines.append(
            _md_table(
                ["Map", "Variant", "Hung(obs)", "Q_nb (5-draw)", "ΔHung vs Q_nb (p)", "ΔHung vs R_rand (p)"],
                e15_rows,
            )
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-6 Multi-Layer `R_joint` Prefix Cascade Report Renderer
# ---------------------------------------------------------------------------


def render_exp6_cascade_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    l_end = _g(cfg, "l_end", default="?")
    n_cas = _g(cfg, "n_cascade_layers", default="?")
    dev = _g(cfg, "device", default="?")
    is_syn = _g(cfg, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")

    lines.append(f"## KEYGRAFT v4 Report (`exp6_cascade`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` -> `{recip}` | **Cascade Layers:** `L0..L{l_end}` (`{n_cas}` layers) "
        f"| **Device:** `{dev}` | **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )
    lines.append(
        f"- **Sizes:** `N_fit={_g(cfg, 'n_fit_actual', default='?')}`, "
        f"`N_test={_g(cfg, 'n_test_actual', default='?')}`, "
        f"`N_absent={_g(cfg, 'n_absent_actual', default='?')}` (`{_g(cfg, 'absent_screening_mode', default='?')}`), "
        f"`N_known_viab={_g(cfg, 'n_known_viability_actual', default='?')}`"
    )

    # 1. `G_PLANTED_CASCADE` & Runtime Hook Parity Gates
    gp = _g(data, "G_PLANTED_CASCADE", default={})
    rt = _g(data, "runtime_hook_parity", default={})
    lines.append("\n### `G_PLANTED_CASCADE` & Runtime Hook Parity Gates")
    gate_rows: list[list[str]] = []
    for k_case, label in (("square_twin", "Planted Square (dA=dB)"), ("rectangular_padded_twin", "Planted Rect (dB>dA)")):
        cb = _g(gp, k_case)
        if isinstance(cb, Mapping):
            gate_rows.append(
                [
                    label,
                    str(_g(cb, "passed", default="?")),
                    _f(_g(cb, "min_trace"), 6),
                    _sci(_g(cb, "M2a_live_mlp_cascade_tsubj_max_logit_diff")),
                    _sci(_g(cb, "M2b_live_mlp_cascade_subj_span_max_logit_diff")),
                    _sci(_g(cb, "M3a_sublayer_sum_Rjoint_max_logit_diff")),
                    _sci(_g(cb, "M3a_sublayer_sum_Rfull3_max_logit_diff")),
                    _sci(_g(cb, "single_layer_off_pos_max_drift")),
                ]
            )
    if gate_rows:
        lines.append(
            _md_table(
                ["Control", "Pass", "Min Trace", "M2a Logit Diff", "M2b Logit Diff", "M3a(R_joint)", "M3a(R_full3)", "Off-Pos Drift"],
                gate_rows,
            )
        )
    rd = _g(gp, "rectangular_down_geometry", default={})
    lines.append(
        f"- **Rect Down-Geom (`dB<dA`):** pass=`{_g(rd, 'passed', default='?')}` (`min_trace={_f(_g(rd, 'min_trace'), 6)}`) | "
        f"**Real Runtime Parity (`{_g(rt, 'model_dtype', default='?')}`):** pass=`{_g(rt, 'passed', default='?')}`, "
        f"exact_oracle=`{_sci(_g(rt, 'exact_oracle_mlp_ident_max_logit_diff'))}`, "
        f"exact_M3a=`{_sci(_g(rt, 'exact_sublayer_sum_ident_max_logit_diff'))}`, "
        f"live_self=`{_sci(_g(rt, 'live_self_weight_tsubj_max_logit_diff'))}`, "
        f"1tok_M2a==M2b=`{_sci(_g(rt, 'm2a_eq_m2b_1tok_max_logit_diff'))}`, "
        f"off_pos=`{_sci(_g(rt, 'single_layer_off_pos_max_drift'))}`, "
        f"pre_subj=`{_sci(_g(rt, 'cascade_pre_subj_off_pos_max_drift'))}`, "
        f"kv_cache=`{_g(rt, 'kv_cache_decode_verified', default='?')}`"
    )

    # 2. Multi-Layer Geometry (`L0..l_end`)
    geom = _g(data, "exp6_multilayer_geometry", default={})
    by_l = _g(geom, "by_layer", default={})
    adj_j_list = _g(geom, "adjacent_layer_gauge_similarity", "R_joint", default=[])
    adj_by_prev = {
        int(x["l_prev"]): x.get("norm_trace")
        for x in adj_j_list
        if isinstance(x, Mapping) and "l_prev" in x
    }
    if isinstance(by_l, Mapping) and by_l:
        lines.append(
            f"\n### Multi-Layer Frame Geometry (`L0..L{_g(geom, 'l_end', default=l_end)}`, "
            f"`N_fit={_g(geom, 'n_fit', default='?')}`, `N_test={_g(geom, 'n_test', default='?')}`)"
        )
        g_rows: list[list[str]] = []
        for lk in sorted(by_l.keys(), key=lambda x: int(x) if str(x).isdigit() else 9999):
            lb_d = by_l[lk]
            li = int(_g(lb_d, "layer", default=int(lk) if str(lk).isdigit() else 0))
            hc_j = _g(lb_d, "heldout_centered_cos", "R_joint", default={})
            hc_f = _g(lb_d, "heldout_centered_cos", "R_full3", default={})
            hc_d = _g(lb_d, "heldout_centered_cos", "dedicated", default={})
            hc_g = _g(lb_d, "heldout_centered_cos", "R_global", default={})
            adj_val = adj_by_prev.get(li)
            g_rows.append(
                [
                    f"L{li}",
                    f"{_f(_g(hc_j, 'kappa_mid'), 3)} / {_f(_g(hc_j, 'rho_dmlp'), 3)} / {_f(_g(hc_j, 'kappa_out'), 3)}",
                    f"{_f(_g(hc_f, 'kappa_in'), 3)} / {_f(_g(hc_f, 'rho_dattn'), 3)} / {_f(_g(hc_f, 'rho_dmlp'), 3)}",
                    f"{_f(_g(hc_d, 'kappa_mid'), 3)} / {_f(_g(hc_d, 'rho_dmlp'), 3)} / {_f(_g(hc_d, 'kappa_out'), 3)}",
                    f"{_f(_g(hc_g, 'kappa_mid'), 3)} / {_f(_g(hc_g, 'rho_dmlp'), 3)} / {_f(_g(hc_g, 'kappa_out'), 3)}",
                    _f(_g(lb_d, "trace_vs_R_global", "R_joint"), 4),
                    _f(adj_val, 4) if adj_val is not None else "—",
                ]
            )
        lines.append(
            _md_table(
                [
                    "Layer",
                    "R_joint (κ_mid/ρ_mlp/κ_out)",
                    "R_full3 (κ_in/ρ_attn/ρ_mlp)",
                    "Dedicated (κ_mid/ρ_mlp/κ_out)",
                    "R_global (κ_mid/ρ_mlp/κ_out)",
                    "tr(R_j, R_glob)",
                    "Adj tr(L,L+1)",
                ],
                g_rows,
            )
        )
        gms = _g(geom, "global_map_summary", default={})
        adjs = _g(geom, "adjacent_layer_gauge_similarity", "summary", default={})
        lines.append(
            f"- **Depth Summary:** mean `κ_mid` ded=`{_f(_g(gms, 'mean_kappa_mid_dedicated'), 4)}` vs "
            f"`R_joint={_f(_g(gms, 'mean_kappa_mid_R_joint'), 4)}` vs `R_global={_f(_g(gms, 'mean_kappa_mid_R_global'), 4)}` | "
            f"mean `ρ_dmlp` ded=`{_f(_g(gms, 'mean_rho_dmlp_dedicated'), 4)}` vs "
            f"`R_joint={_f(_g(gms, 'mean_rho_dmlp_R_joint'), 4)}` vs `R_global={_f(_g(gms, 'mean_rho_dmlp_R_global'), 4)}` | "
            f"adj `tr(R_joint)` mean=`{_f(_g(adjs, 'R_joint_mean'), 4)}`, min=`{_f(_g(adjs, 'R_joint_min'), 4)}`"
        )

    # 3. 9-Arm Multi-Layer Causal Table (`T0` & `T1`) + Contrasts
    causal = _g(data, "exp6_causal_cascade", default={})
    if isinstance(causal, Mapping) and not causal.get("skipped"):
        lines.append(
            f"\n### EXP-6: 9-Arm Multi-Layer Causal Cascade (`TEST_TRULY_ABSENT`, "
            f"`n={_g(causal, 'n_absent', default='?')}`, `S1={_g(causal, 'n_S1', default='?')}`, "
            f"`S2={_g(causal, 'n_S2', default='?')}`, "
            f"T0 1tok/multi/both1=`{_g(causal, 'n_subj_1tok_T0', default='?')}/"
            f"{_g(causal, 'n_subj_multitok_T0', default='?')}/{_g(causal, 'n_exact_1tok_both_T0', default='?')}`)"
        )
        bzh = _g(causal, "base_zero_hits_verified", default={})
        aud = _g(causal, "m2a_eq_m2b_on_1tok_audit", default={})
        lines.append(
            f"- **Sanity Audits:** base hits `T0(raw/clean)={_g(bzh, 'T0_raw_hits', default='?')}/{_g(bzh, 'T0_clean_no_bcd_hits', default='?')}`, "
            f"`T1={_g(bzh, 'T1_raw_hits', default='?')}/{_g(bzh, 'T1_clean_no_bcd_hits', default='?')}` | "
            f"1-tok `M2a==M2b` T0=`{_g(aud, 'T0', 'passed', default='?')}` (max Δlogp `{_sci(_g(aud, 'T0', 'max_abs_logp_diff'))}`), "
            f"T1=`{_g(aud, 'T1', 'passed', default='?')}` (max Δlogp `{_sci(_g(aud, 'T1', 'max_abs_logp_diff'))}`)"
        )

        preferred = (
            "base",
            "M1_single_last_Rjoint",
            "M2a_live_mlp_cascade_tsubj",
            "M2b_live_mlp_cascade_subj_span",
            "M2c_oracle_mlp_cascade_tsubj",
            "M2d_wrong_subj_same_rel_mlp_cascade",
            "M3a_sublayer_sum_Rfull3",
            "M3b_attn_only_cascade_tsubj",
            "K4_hout_swap",
        )
        by_t = _g(causal, "by_template", default={})
        for tmpl in ("T0", "T1"):
            tblock = _g(by_t, tmpl)
            if not isinstance(tblock, Mapping):
                continue
            arms = _g(tblock, "arms", default={})
            ordered = [a for a in preferred if a in arms] + [a for a in arms.keys() if a not in preferred]
            c_rows: list[list[str]] = []
            for aname in ordered:
                ov = _g(arms, aname, "overall", default={})
                s1 = _g(arms, aname, "S1", default={})
                s2 = _g(arms, aname, "S2", default={})
                t1k = _g(arms, aname, "subj_1tok", default={})
                tmk = _g(arms, aname, "subj_multitok", default={})
                e1k = _g(arms, aname, "exact_1tok_both", default={})
                c_rows.append(
                    [
                        aname,
                        str(_g(ov, "n", default="—")),
                        _pct(_g(ov, "raw"), 2),
                        _pct(_g(ov, "clean_no_bcd"), 2),
                        _pct(_g(ov, "obj_only"), 2),
                        _f(_g(ov, "mean_dlogp"), 3, signed=True),
                        _pct(_g(s1, "clean_no_bcd"), 2),
                        _pct(_g(s2, "clean_no_bcd"), 2),
                        f"{_pct(_g(t1k, 'clean_no_bcd'), 1)} ({_g(t1k, 'n', default=0)})",
                        f"{_pct(_g(tmk, 'clean_no_bcd'), 1)} ({_g(tmk, 'n', default=0)})",
                        f"{_pct(_g(e1k, 'clean_no_bcd'), 1)} ({_g(e1k, 'n', default=0)})",
                    ]
                )
            lines.append(f"\n**Template `{tmpl}`:**")
            lines.append(
                _md_table(
                    ["Arm", "n", "Raw", "Clean -[B+C+D]", "Obj-Only", "ΔLogP", "S1 Clean", "S2 Clean", "1-tok Clean (n)", "Multi-tok (n)", "Exact-1tok-Both (n)"],
                    c_rows,
                )
            )

            contrasts = _g(tblock, "contrasts", default={})
            key_contrasts = (
                "M2a_minus_base",
                "M2b_minus_base",
                "M2a_minus_M1",
                "M2b_minus_M2a",
                "M2c_minus_M2d",
                "M2c_minus_M2a",
                "M3a_minus_M2c",
                "M3a_minus_M3b",
                "M3b_minus_base",
                "K4_minus_M3a",
                "K4_minus_M2b",
            )
            k_rows: list[list[str]] = []
            for ck in key_contrasts:
                cb = _g(contrasts, ck)
                if not isinstance(cb, Mapping):
                    continue
                for strat in ("overall", "S1", "subj_1tok", "subj_multitok"):
                    sb = _g(cb, strat)
                    if not isinstance(sb, Mapping) or not sb.get("available"):
                        continue
                    bcd = _g(sb, "clean_no_bcd", default={})
                    dlp = _g(sb, "dlogp", default={})
                    n10 = _g(bcd, "mcnemar_n10", default="?")
                    n01 = _g(bcd, "mcnemar_n01", default="?")
                    k_rows.append(
                        [
                            ck,
                            strat,
                            f"{_pp(_g(bcd, 'diff'))} ({n10}/{n01}, McN p={_p(_g(bcd, 'mcnemar_p'))})",
                            f"{_f(_g(dlp, 'diff'), 3, signed=True)} [{_f(_g(dlp, 'ci_low'), 3)}, {_f(_g(dlp, 'ci_high'), 3)}] (p={_p(_g(dlp, 'boot_p'))})",
                        ]
                    )
            if k_rows:
                lines.append(f"\n**Key Contrasts (`{tmpl}`):**")
                lines.append(
                    _md_table(["Contrast", "Stratum", "Clean -[B+C+D] Δ (n10/n01, McN p)", "ΔLogP Δ [95% CI] (boot p)"], k_rows)
                )

    # 4. Viability Check (`H_KG7`)
    viab = _g(data, "viability_h_kg7", default={})
    if isinstance(viab, Mapping) and viab.get("applicable"):
        lines.append(
            f"\n### Viability Check (`H_KG7`, `TEST_BOTH_KNOWN` on `T0`, "
            f"`n={_g(viab, 'n_known', default='?')}`, 1-tok=`{_g(viab, 'n_subj_1tok', default='?')}`, "
            f"multi-tok=`{_g(viab, 'n_subj_multitok', default='?')}`, "
            f"syn_fallback=`{_g(viab, 'synthetic_fallback', default=False)}`)"
        )
        v_arms = _g(viab, "arms", default={})
        v_rows: list[list[str]] = []
        for aname in ("base", "M2a_live_mlp_cascade_tsubj", "M2b_live_mlp_cascade_subj_span"):
            ab = _g(v_arms, aname)
            if not isinstance(ab, Mapping):
                continue
            ov = _g(ab, "overall", default={})
            v1 = _g(ab, "subj_1tok", default={})
            vm = _g(ab, "subj_multitok", default={})
            v_rows.append(
                [
                    aname,
                    str(_g(ov, "n", default="—")),
                    _pct(_g(ov, "clean_no_bcd"), 2),
                    _pct(_g(ov, "ret_known_cond_clean_no_bcd"), 1),
                    f"{_f(_g(ov, 'kl_known_mean'), 4)} / {_f(_g(ov, 'kl_known_median'), 4)} / {_f(_g(ov, 'kl_known_p90'), 4)}",
                    _f(_g(ov, "mean_dlogp"), 3, signed=True),
                    _pct(_g(ov, "top1_agree_with_base"), 1),
                    f"{_f(_g(v1, 'kl_known_mean'), 4)} / {_f(_g(vm, 'kl_known_mean'), 4)}",
                ]
            )
        lines.append(
            _md_table(
                ["Arm", "n", "Clean -[B+C+D]", "Ret_known (cond)", "KL_known (mean/med/p90)", "ΔLogP", "Top-1 Agree", "KL (1tok / multi)"],
                v_rows,
            )
        )

    # 5. Top Raw Decoded Clean -[B+C+D] Hits
    samp_path = run_dir / "samples" / "exp6_cascade_samples.jsonl"
    samples = _read_jsonl_strict(samp_path)
    if samples and top_samples > 0:
        priority_arms = {
            "M2b_live_mlp_cascade_subj_span",
            "M2a_live_mlp_cascade_tsubj",
            "M2c_oracle_mlp_cascade_tsubj",
            "M3a_sublayer_sum_Rfull3",
            "M3b_attn_only_cascade_tsubj",
            "K4_hout_swap",
            "M1_single_last_Rjoint",
        }
        hits = [s for s in samples if bool(s.get("clean_no_bcd")) and str(s.get("arm")) in priority_arms]
        if not hits:
            hits = [s for s in samples if bool(s.get("clean_no_bcd"))]
        hits.sort(key=lambda s: float(s.get("dlogp", 0.0) or 0.0), reverse=True)
        if hits:
            s_rows = [
                [
                    str(s.get("template", "?")),
                    str(s.get("arm", "?")),
                    str(s.get("spectral_class", "?")),
                    f"{s.get('subj_len_A', '?')}/{s.get('subj_len_B', '?')}",
                    _clean_text(f"{s.get('subject', '')} [{s.get('relation', '')}] -> {s.get('gold_obj', '')}", 48),
                    _f(s.get("dlogp"), 3, signed=True),
                    f"`{_clean_text(s.get('generated_text', ''), 44)}`",
                ]
                for s in hits[:top_samples]
            ]
            lines.append(f"\n**Top Raw Decoded `Clean -[B+C+D]` Hits (`{samp_path.name}`, {len(hits)} hits):**")
            lines.append(_md_table(["Tmpl", "Arm", "Class", "BPE(A/B)", "Subject [rel] -> Gold", "ΔLogP", "Generated Text"], s_rows))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-7 SwiGLU Gate vs. Up "Micro-Router" 2x2 & Finite-D Sparse Q_{2Pi} Report
# ---------------------------------------------------------------------------


def _compute_exp7_discordant_samples(
    run_dir: Path,
    *,
    arm_a: str,
    arm_b: str,
    baseline_arm: str = "G00",
    top_samples: int = 8,
) -> dict[str, Any]:
    """Compute exact discordant rescues (`arm_a`-only vs `arm_b`-only over `baseline_arm`) from JSONL."""
    samp_path = run_dir / "samples" / "exp7_swiglu_samples.jsonl"
    samples = _read_jsonl_strict(samp_path)
    out: dict[str, Any] = {
        "source": samp_path.name if samples else None,
        "counts": {},
        "a_only_examples": [],
        "b_only_examples": [],
    }
    if not samples:
        return out

    by_pair: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in samples:
        pidx = row.get("pair_idx")
        arm = row.get("arm")
        if isinstance(pidx, int) and isinstance(arm, str):
            by_pair[pidx][arm] = row

    for mkey, acc_field in (("clean_no_bcd", "acc_clean_no_bcd"), ("raw", "acc_raw")):
        a_only: list[dict[str, Any]] = []
        b_only: list[dict[str, Any]] = []
        both_rescued = 0
        base_hits = 0
        n_pairs = 0
        for pidx in sorted(by_pair.keys()):
            pmap = by_pair[pidx]
            if not all(a in pmap for a in (baseline_arm, arm_a, arm_b)):
                continue
            n_pairs += 1
            y0 = bool(pmap[baseline_arm].get(acc_field))
            ya = bool(pmap[arm_a].get(acc_field))
            yb = bool(pmap[arm_b].get(acc_field))
            if y0:
                base_hits += 1
            else:
                if ya and not yb:
                    a_only.append(pmap)
                elif yb and not ya:
                    b_only.append(pmap)
                elif ya and yb:
                    both_rescued += 1
        if n_pairs > 0:
            out["counts"][mkey] = {
                "n_pairs": n_pairs,
                "base_hits": base_hits,
                "a_only": len(a_only),
                "b_only": len(b_only),
                "both": both_rescued,
            }
            if mkey == "clean_no_bcd":
                a_only.sort(
                    key=lambda pm: float(pm[arm_a].get("delta_logp_step0", 0.0) or 0.0)
                    - float(pm[baseline_arm].get("delta_logp_step0", 0.0) or 0.0),
                    reverse=True,
                )
                b_only.sort(
                    key=lambda pm: float(pm[arm_b].get("delta_logp_step0", 0.0) or 0.0)
                    - float(pm[baseline_arm].get("delta_logp_step0", 0.0) or 0.0),
                    reverse=True,
                )
                out["a_only_examples"] = a_only[:top_samples]
                out["b_only_examples"] = b_only[:top_samples]
    return out


def render_exp7_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    la = _g(cfg, "l_A", default="?")
    lb = _g(cfg, "l_B", default="?")
    is_moe = _g(cfg, "recipient_is_moe", default=_g(data, "recipient_meta", "is_moe", default=False))
    dev = _g(data, "device", default="?")
    is_syn = _g(data, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")
    lines.append(f"## KEYGRAFT v4 Report (`exp7_swiglu`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` (L{la}) -> `{recip}` (L{lb}, `is_moe={is_moe}`) "
        f"| **Device:** `{dev}` | **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )
    lines.append(
        f"- **Setup:** `N_fit={_g(cfg, 'n_fit_actual', default='?')}`, "
        f"`n_pairs={_g(cfg, 'n_pairs_evaluated', default='?')}`, "
        f"`post_layers={len(_g(cfg, 'post_layers', default=[]))}`, "
        f"`sparsity_grid={_g(cfg, 'sparsity_grid', default=[])}`, "
        f"`primary_k={_g(cfg, 'primary_k', default='?')}`, "
        f"`union_k={_g(cfg, 'union_k', default='—')}`, "
        f"`donor_cache_hit={_g(cfg, 'donor_cache_hit', default=False)}`"
    )

    # 1. G_SWIGLU_PARITY Gate
    gp = _g(data, "G_SWIGLU_PARITY", default={})
    we_p = _g(gp, "write_energy_parity", default={})
    tel_p = _g(gp, "telescoping_checks", default={})
    lines.append("\n### `G_SWIGLU_PARITY` Gate")
    lines.append(
        _md_table(
            [
                "Passed",
                "Observe Diff",
                "Delta Self-Clamp",
                "B=2 Diff",
                "Raw Mean Logit (Tol)",
                "Max Layer Rel L2",
                "Off-Pos Drift",
                "Write-Norm Err",
                "Bin-Mono Inv",
                "Dual-Pos",
            ],
            [
                [
                    str(_g(gp, "passed", default="?")),
                    _sci(_g(gp, "observe_only_max_abs_logit_diff")),
                    _sci(_g(gp, "max_abs_logit_diff")),
                    _sci(_g(gp, "batched_b2_max_abs_logit_diff")),
                    f"{_f(_g(gp, 'raw_recomp_mean_abs_logit_diff'), 5)} (<{_f(_g(gp, 'raw_mean_logit_tol'), 4)})",
                    _f(_g(gp, "max_layer_raw_recomp_rel_l2_err"), 5),
                    _sci(_g(gp, "external_off_pos_max_drift")),
                    _sci(
                        max(
                            float(_g(we_p, "exp_write_max_rel_err", default=0.0) or 0.0),
                            float(_g(we_p, "union_write_max_rel_err", default=0.0) or 0.0),
                        )
                    ),
                    _sci(_g(tel_p, "topk_bin_monotone_invariance_max_diff")),
                    str(_g(gp, "dual_pos_passed", default="?")),
                ]
            ],
        )
    )

    # 2. Offline Layerwise Gaussian-Null vs Empirical SwiGLU & Lemma 3a Chi-Tail
    off = _g(data, "offline_gaussian_null_audit", default={})
    off_sum = _g(off, "summary_across_layers", default={})
    if isinstance(off_sum, Mapping) and off_sum:
        lines.append(
            f"\n### Offline Layerwise Gaussian-Null vs. Empirical SwiGLU Audit "
            f"(`D={_g(off, 'd_fiber', default='?')}`, `layers={_g(off, 'n_post_layers', default='?')}`)"
        )
        lines.append(
            f"- **State Geometry (mean across post-layers):** "
            f"`rho_hat={_f(_g(off_sum, 'rho_hat_mean'), 4)}`, "
            f"`c_gu_weight={_f(_g(off_sum, 'c_gu_weight_mean'), 4)}`, "
            f"`c_gu_act={_f(_g(off_sum, 'c_gu_act_mean'), 4)}`, "
            f"`sigma_g_hat={_f(_g(off_sum, 'sigma_g_hat_mean'), 4)}`"
        )
        emp_s = _g(off_sum, "empirical", default={})
        nul_s = _g(off_sum, "gaussian_null", default={})
        lines.append(
            _md_table(
                ["Source", "cos(G00)", "cos(G10)", "cos(G01)", "R²(G10)", "R²(G01)", "S_gate(MSE)", "S_up(MSE)", "S_syn(MSE)", "Gate/Up"],
                [
                    [
                        "Empirical (Bulk)",
                        _f(_g(emp_s, "cos_G00"), 4),
                        _f(_g(emp_s, "cos_G10"), 4),
                        _f(_g(emp_s, "cos_G01"), 4),
                        _f(_g(emp_s, "R2_MSE_G10"), 4),
                        _f(_g(emp_s, "R2_MSE_G01"), 4),
                        _pct(_g(emp_s, "S_gate_mse"), 2),
                        _pct(_g(emp_s, "S_up_mse"), 2),
                        _pct(_g(emp_s, "S_syn_mse"), 2),
                        _f(_g(emp_s, "gate_over_up_ratio_mse"), 3),
                    ],
                    [
                        "Exact 2D Gauss-Hermite Null",
                        _f(_g(nul_s, "cos_G00"), 4),
                        _f(_g(nul_s, "cos_G10"), 4),
                        _f(_g(nul_s, "cos_G01"), 4),
                        _f(_g(nul_s, "R2_MSE_G10"), 4),
                        _f(_g(nul_s, "R2_MSE_G01"), 4),
                        _pct(_g(nul_s, "S_gate_mse"), 2),
                        _pct(_g(nul_s, "S_up_mse"), 2),
                        _pct(_g(nul_s, "S_syn_mse"), 2),
                        _f(_g(nul_s, "gate_over_up_ratio_mse"), 3),
                    ],
                ],
            )
        )

        l3a = _g(off_sum, "lemma3a_chi_tail", default={})
        if isinstance(l3a, Mapping) and l3a:
            l3_rows = []
            for kk in sorted(l3a.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999):
                kb = l3a[kk]
                if not isinstance(kb, Mapping):
                    continue
                l3_rows.append(
                    [
                        str(_g(kb, "k", default=kk)),
                        _pct(_g(kb, "frac_k_over_d"), 2),
                        _pct(_g(kb, "f_E_theory"), 2),
                        _pct(_g(kb, "f_E_emp_mean"), 2),
                        f"{_f(_g(kb, 'abs_err_pp'), 3)} pp",
                        _pct(_g(kb, "eta_nat_mean"), 2),
                        _f(_g(kb, "rec_mse_rot_raw_emp"), 4),
                        f"{_f(_g(kb, 'rec_mse_rot_iso_emp'), 4)} (th {_f(_g(kb, 'rec_mse_rot_iso_theory'), 4)})",
                    ]
                )
            lines.append(
                f"\n**Lemma 3a Exact Chi-Tail Verification (`H7_4`, mean |err|=`{_f(_g(off_sum, 'lemma3a_mean_abs_err_pp'), 3)} pp`, "
                f"max |err|=`{_f(_g(off_sum, 'lemma3a_max_abs_err_pp'), 3)} pp`):**"
            )
            lines.append(
                _md_table(
                    ["k", "f = k/D", "f_E Theory", "f_E Emp", "|Err|", "η_nat(k)", "Rec_MSE rot(raw)", "Rec_MSE rot(iso)"],
                    l3_rows,
                )
            )

    # 3. Primary Causal Arms Table (2x2 + 4-Step Telescoping + Ceiling)
    e7 = _g(data, "exp7_swiglu_causal", default={})
    stats = _g(e7, "statistics", default={})
    arms_eval = list(_g(e7, "arms_evaluated", default=[]))
    core_pref = [
        "base",
        "C_shuf",
        "G00",
        "C10_router",
        "G10",
        "G01",
        "G10_sign_only",
        "G10_topk_bin",
        "G10_topk_amp",
        "G11",
        "C11_self_swap",
    ]
    all_bcd_arms = _g(stats, "all_pairs__clean_no_bcd", "arms", default={})
    core_arms = [a for a in core_pref if a in all_bcd_arms]
    sparse_arms = [a for a in arms_eval if a in all_bcd_arms and a not in core_pref] + [
        a for a in all_bcd_arms if a not in core_pref and a not in arms_eval
    ]

    def _arm_table_rows(arm_names: Sequence[str]) -> list[list[str]]:
        rows: list[list[str]] = []
        for aname in arm_names:
            a_bcd = _g(stats, "all_pairs__clean_no_bcd", "arms", aname, default={})
            a_raw = _g(stats, "all_pairs__raw", "arms", aname, default={})
            a_obj = _g(stats, "all_pairs__obj_only", "arms", aname, default={})
            a_t1 = _g(stats, "type_I__clean_no_bcd", "arms", aname, default={})
            a_t2 = _g(stats, "type_II__clean_no_bcd", "arms", aname, default={})
            a_lp0 = _g(stats, "continuous_all__delta_logp_step0", "arms", aname, default={})
            a_lpm = _g(stats, "continuous_all__delta_logp_obj_mean", "arms", aname, default={})
            hits_str = f" ({a_bcd['n_hits']})" if isinstance(a_bcd.get("n_hits"), int) else ""
            rows.append(
                [
                    aname,
                    f"{_pct(_g(a_bcd, 'mean'), 2)}{hits_str}",
                    _pct(_g(a_raw, "mean"), 2),
                    _pct(_g(a_obj, "mean"), 2),
                    _pct(_g(a_t1, "mean"), 2),
                    _pct(_g(a_t2, "mean"), 2),
                    _f(_g(a_lp0, "mean"), 3, signed=True),
                    _f(_g(a_lpm, "mean"), 3, signed=True),
                ]
            )
        return rows

    lines.append(
        f"\n### EXP-7 Causal SwiGLU `2×2` & 4-Step Gate Telescoping "
        f"(`n_pairs={_g(e7, 'n_pairs', default='?')}`, Type-I=`{_g(e7, 'n_type_I', default='?')}`, Type-II=`{_g(e7, 'n_type_II', default='?')}`)"
    )
    lines.append(
        _md_table(
            ["Arm", "Clean -[B+C+D] (hits)", "Raw", "Obj-Only", "Type-I Clean", "Type-II Clean", "ΔLogP step0", "ΔLogP obj_mean"],
            _arm_table_rows(core_arms),
        )
    )

    # 4. Simplex & 4-Step Gate Telescoping Summary across Primary Slices
    sx_rows: list[list[str]] = []
    tel_rows: list[list[str]] = []
    for skey, slabel in (
        ("all_pairs__clean_no_bcd", "All (Clean -[B+C+D])"),
        ("all_pairs__raw", "All (Raw)"),
        ("type_I__clean_no_bcd", "Type-I (Clean)"),
        ("type_II__clean_no_bcd", "Type-II (Clean)"),
        ("continuous_all__delta_logp_step0", "All (ΔLogP step0)"),
        ("continuous_all__delta_logp_obj_mean", "All (ΔLogP obj_mean)"),
    ):
        sb = _g(stats, skey)
        if not isinstance(sb, Mapping) or sb.get("status") != "ok":
            continue
        sx = _g(sb, "swiglu_2x2_simplex", default={})
        gt = _g(sb, "gate_telescoping", default={})
        is_cont = skey.startswith("continuous_")
        fmt_d = (lambda v: _f(v, 3, signed=True)) if is_cont else (lambda v: _pp(v, 2))
        sx_rows.append(
            [
                slabel,
                fmt_d(_g(sx, "gap_G11_minus_G00")),
                _pct(_g(sx, "S_gate"), 1),
                _pct(_g(sx, "S_up"), 1),
                _pct(_g(sx, "S_syn"), 1),
                _f(_g(sx, "gate_over_up_ratio"), 2),
                _pct(_g(sx, "G11_ceiling_closure"), 1),
                str(_g(sx, "regime_classification", default="—")),
            ]
        )
        tel_rows.append(
            [
                slabel,
                fmt_d(_g(gt, "lift_G10_minus_G00")),
                _pct(_g(gt, "sign_only_share_of_G10"), 1),
                _pct(_g(gt, "topk_bin_share_of_G10"), 1),
                _pct(_g(gt, "topk_amp_share_of_G10"), 1),
                _pct(_g(gt, "pure_amp_within_topk_share"), 1),
                _pct(_g(gt, "bulk_tail_share"), 1),
            ]
        )
    if sx_rows:
        lines.append("\n**SwiGLU `2×2` Simplex (`S_gate`, `S_up`, `S_syn`) & Ceiling Closure (`H7_1`, `H7_5`):**")
        lines.append(
            _md_table(
                ["Slice", "G11-G00 Gap", "S_gate", "S_up", "S_syn", "Gate/Up", "G11/Self Closure", "Regime"],
                sx_rows,
            )
        )
    if tel_rows:
        lines.append("\n**4-Step Gate Telescoping (`G00 -> sign_only -> topk_bin -> topk_amp -> G10`, `H7_2`):**")
        lines.append(
            _md_table(
                ["Slice", "G10-G00", "Sign-Only %", "TopK-Bin %", "TopK-Amp %", "Pure Amp (Amp-Bin) %", "Bulk Tail %"],
                tel_rows,
            )
        )

    # Primary Holm-Bonferroni Family Contrasts
    bcd_blk = _g(stats, "all_pairs__clean_no_bcd", default={})
    holm_blk = _g(bcd_blk, "holm_bonferroni_primary_family", default={})
    bcd_cons = _g(bcd_blk, "contrasts", default={})
    dlp_cons = _g(stats, "continuous_all__delta_logp_step0", "contrasts", default={})
    if isinstance(bcd_cons, Mapping) and bcd_cons:
        c_rows: list[list[str]] = []
        holm_adj_map = _g(holm_blk, "by_contrast", default={})
        for cname, cb in bcd_cons.items():
            if not isinstance(cb, Mapping):
                continue
            mc = _g(cb, "mcnemar", default={})
            dc = _g(dlp_cons, cname, default={})
            hb = _g(holm_adj_map, cname, default={})
            c_rows.append(
                [
                    str(cname),
                    f"{_pp(_g(cb, 'diff'))} [{_pp(_g(cb, 'ci_low'))}, {_pp(_g(cb, 'ci_high'))}]",
                    f"{_g(mc, 'n10', default='?')}/{_g(mc, 'n01', default='?')} (p={_p(_g(cb, 'mcnemar_p'))})",
                    _p(_g(hb, "holm_adj_p")) if hb else "—",
                    f"{_f(_g(dc, 'diff'), 3, signed=True)} (p={_p(_g(dc, 'cluster_boot_p'))})",
                ]
            )
        lines.append("\n**Paired Contrasts & Holm-Bonferroni Primary Family (`Clean -[B+C+D]` & `ΔLogP_step0`):**")
        lines.append(
            _md_table(
                ["Contrast", "Clean -[B+C+D] Δ [95% CI]", "McNemar n10/n01 (p)", "Holm p_adj", "ΔLogP_step0 Δ (boot p)"],
                c_rows,
            )
        )

    # 5. Sparse Q_{2Pi} Basis-Privilege Table & Write-Norm Audit
    if sparse_arms:
        lines.append("\n### Finite-$D$ Sparse $Q_{2\\Pi}$ Basis Privilege (`H7_3`)")
        lines.append(
            _md_table(
                ["Arm", "Clean -[B+C+D] (hits)", "Raw", "Obj-Only", "Type-I Clean", "Type-II Clean", "ΔLogP step0", "ΔLogP obj_mean"],
                _arm_table_rows(sparse_arms),
            )
        )
    we_aud = _g(e7, "write_energy_audit", default={})
    if isinstance(we_aud, Mapping) and we_aud:
        we_rows = [
            [
                str(aname),
                str(_g(ab, "n_checked", default="?")),
                _sci(_g(ab, "max_rel_err_fp32")),
                _sci(_g(ab, "mean_rel_err_fp32")),
                str(_g(ab, "passed", default="?")),
            ]
            for aname, ab in we_aud.items()
            if isinstance(ab, Mapping)
        ]
        if we_rows:
            lines.append("\n**Runtime `fp32` Write-Norm Matching Audit:**")
            lines.append(_md_table(["Arm", "Checked", "Max Rel Err", "Mean Rel Err", "Pass (<1e-5)"], we_rows))

    # 6. Optional Dual-Position `[p_subj, t_ans]` 2x2 Block
    dp = _g(data, "exp7_dual_pos_2x2", default=None)
    if isinstance(dp, Mapping) and dp and not dp.get("skipped"):
        dp_stats = _g(dp, "statistics", default={})
        lines.append(f"\n### Dual-Position `[p_subj, t_ans]` SwiGLU `2×2` (`n_pairs={_g(dp, 'n_pairs', default='?')}`)")
        dp_arms = list(_g(dp, "arms_evaluated", default=["G00_dual", "G10_dual", "G01_dual", "G11_dual"]))
        dp_rows = []
        for aname in dp_arms:
            a_bcd = _g(dp_stats, "all_pairs__clean_no_bcd", "arms", aname, default={})
            a_raw = _g(dp_stats, "all_pairs__raw", "arms", aname, default={})
            a_obj = _g(dp_stats, "all_pairs__obj_only", "arms", aname, default={})
            a_lp0 = _g(dp_stats, "continuous_all__delta_logp_step0", "arms", aname, default={})
            a_lpm = _g(dp_stats, "continuous_all__delta_logp_obj_mean", "arms", aname, default={})
            hits_str = f" ({a_bcd['n_hits']})" if isinstance(a_bcd.get("n_hits"), int) else ""
            dp_rows.append(
                [
                    str(aname),
                    f"{_pct(_g(a_bcd, 'mean'), 2)}{hits_str}",
                    _pct(_g(a_raw, "mean"), 2),
                    _pct(_g(a_obj, "mean"), 2),
                    _f(_g(a_lp0, "mean"), 3, signed=True),
                    _f(_g(a_lpm, "mean"), 3, signed=True),
                ]
            )
        lines.append(_md_table(["Arm", "Clean -[B+C+D] (hits)", "Raw", "Obj-Only", "ΔLogP step0", "ΔLogP obj_mean"], dp_rows))
        dp_sx = _g(dp_stats, "all_pairs__clean_no_bcd", "swiglu_2x2_simplex", default={})
        if isinstance(dp_sx, Mapping) and dp_sx:
            lines.append(
                f"- **Dual-Pos Simplex (`Clean -[B+C+D]`):** "
                f"`S_gate={_pct(_g(dp_sx, 'S_gate'), 1)}`, `S_up={_pct(_g(dp_sx, 'S_up'), 1)}`, "
                f"`S_syn={_pct(_g(dp_sx, 'S_syn'), 1)}`, `Gate/Up={_f(_g(dp_sx, 'gate_over_up_ratio'), 2)}`, "
                f"`G11_dual/Self Closure={_pct(_g(dp_sx, 'G11_ceiling_closure'), 1)}`"
            )

    # 7. Optional Lemma 3b J-Lens Diagnostic
    jl = _g(data, "jlens_diagnostic_lemma3b", default={})
    if isinstance(jl, Mapping) and jl.get("applicable"):
        lines.append(
            f"\n### Lemma 3b 1-Backward J-Lens vs. Forward-Deficit Diagnostic "
            f"(L{_g(jl, 'layer_idx', default='?')}, `n={_g(jl, 'n_pairs', default='?')}`, "
            f"`mean ρ_dv={_f(_g(jl, 'mean_rho_dv'), 4)}`, Craig-Bessel E[(Z1Z2)_+]={_f(_g(jl, 'craig_bessel_E_pos_theory'), 4)})"
        )
        jl_by_k = _g(jl, "by_k", default={})
        jl_rows = []
        for kk in sorted(jl_by_k.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999):
            kb = jl_by_k[kk]
            if not isinstance(kb, Mapping):
                continue
            jl_rows.append(
                [
                    str(_g(kb, "k", default=kk)),
                    _pct(_g(kb, "nat_jlens_pos_share_mean"), 2),
                    _pct(_g(kb, "nat_fwd_def_jlens_share_mean"), 2),
                    _pct(_g(kb, "rot_jlens_pos_share_mean"), 2),
                    _pct(_g(kb, "rot_fwd_def_jlens_share_mean"), 2),
                    _f(_g(kb, "idx_jaccard_jlens_vs_fwd_def_mean"), 4),
                ]
            )
        lines.append(
            _md_table(
                ["k", "Nat J-Lens +Share", "Nat FwdDef Share", "Q2Pi J-Lens +Share", "Q2Pi FwdDef Share", "Idx Jaccard(J vs Fwd)"],
                jl_rows,
            )
        )

    # 8. Discordant Raw Decoded Sample Hits (`G10` vs `G01`, `S_nat_k` vs `S_q2pi_exp_write_k`)
    if top_samples > 0:
        primary_k = _g(cfg, "primary_k", default=None)
        disc_pairs: list[tuple[str, str, str]] = [("G10 vs G01", "G10", "G01")]
        if primary_k is not None:
            nat_k = f"S_nat_k{primary_k}"
            rot_k = f"S_q2pi_exp_write_k{primary_k}"
            if nat_k in all_bcd_arms and rot_k in all_bcd_arms:
                disc_pairs.append((f"{nat_k} vs {rot_k}", nat_k, rot_k))

        for title, arm_a, arm_b in disc_pairs:
            disc = _compute_exp7_discordant_samples(run_dir, arm_a=arm_a, arm_b=arm_b, top_samples=top_samples)
            if not disc["counts"]:
                continue
            lines.append(f"\n### Discordant Sample Audit (`{title}`, source=`{disc['source']}`)")
            d_rows = [
                [
                    mkey,
                    str(c["n_pairs"]),
                    str(c["base_hits"]),
                    str(c["a_only"]),
                    str(c["b_only"]),
                    str(c["both"]),
                ]
                for mkey, c in disc["counts"].items()
            ]
            lines.append(
                _md_table(["Mode", "n_pairs", "G00 hits", f"{arm_a}-only", f"{arm_b}-only", "Both"], d_rows)
            )
            for label, ex_list in (
                (f"Top `{arm_a}`-only Raw Rescues", disc["a_only_examples"]),
                (f"Top `{arm_b}`-only Raw Rescues", disc["b_only_examples"]),
            ):
                if not ex_list:
                    continue
                s_rows = []
                for pmap in ex_list:
                    r0, ra, rb = pmap["G00"], pmap[arm_a], pmap[arm_b]
                    s_rows.append(
                        [
                            str(r0.get("relation_type", "?")),
                            _clean_text(
                                f"{r0.get('host_subj', '')} -> {r0.get('target_subj', '')} ({r0.get('target_obj', '')})",
                                46,
                            ),
                            f"`{_clean_text(r0.get('generated_text', ''), 28)}`",
                            f"`{_clean_text(ra.get('generated_text', ''), 28)}`",
                            f"`{_clean_text(rb.get('generated_text', ''), 28)}`",
                        ]
                    )
                lines.append(f"\n**{label}:**")
                lines.append(_md_table(["Type", "Host -> Target (Gold)", "G00 Gen", f"{arm_a} Gen", f"{arm_b} Gen"], s_rows))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-8 1-Bit & Rank-64 Micro-Router Cascade + Energy-Weighted Holonomy Report
# ---------------------------------------------------------------------------


def render_exp8_micro_router_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    l_end = _g(cfg, "l_end", default="?")
    n_cas = _g(cfg, "n_cascade_layers", default="?")
    arank = _g(cfg, "adapter_rank", default="?")
    dev = _g(cfg, "device", default="?")
    is_syn = _g(cfg, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")

    lines.append(f"## KEYGRAFT v4 Report (`exp8_micro_router`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` -> `{recip}` | **Cascade:** `L0..L{l_end}` (`{n_cas}` layers) "
        f"| **Adapter Rank:** `{arank}` | **Device:** `{dev}` | **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )
    lines.append(
        f"- **Sizes:** `N_fit={_g(cfg, 'n_fit_actual', default='?')}`, "
        f"`N_test={_g(cfg, 'n_test_actual', default='?')}`, "
        f"`N_absent={_g(cfg, 'n_absent_actual', default='?')}` (`{_g(cfg, 'absent_screening_mode', default='?')}`), "
        f"`N_known_viab={_g(cfg, 'n_known_viability_actual', default='?')}` | "
        f"**Cache Hits:** donor=`{_g(cfg, 'donor_cache_hit', default=False)}`, geom=`{_g(cfg, 'geom_cache_hit', default=False)}`"
    )

    # 1. `G_EXP8_PARITY` Gate
    gp = _g(data, "G_EXP8_PARITY", default={})
    silu = _g(gp, "odd_even_silu_check", default={})
    pt = _g(gp, "planted_haar_twin", default={})
    lines.append("\n### `G_EXP8_PARITY` Gate")
    lines.append(
        _md_table(
            [
                "Passed",
                "Dtype",
                "Observe",
                "SiLU Odd/Even",
                "1-Bit κ=0 Cos",
                "A1==A0",
                "A3 Ident",
                "A0 Self",
                "A4 Self",
                "Off-Pos / Pre-Subj",
                "KV-Cache",
                "Planted Twin",
            ],
            [
                [
                    str(_g(gp, "passed", default="?")),
                    str(_g(gp, "model_dtype", default="?")),
                    _sci(_g(gp, "observe_only_max_abs_logit_diff")),
                    f"{_sci(_g(silu, 'odd_part_max_abs_err_fp32'))} / {_sci(_g(silu, 'even_part_max_abs_err_fp32'))}",
                    _f(_g(silu, "cos_1bit_silu_kappa0_emp"), 4),
                    _sci(_g(gp, "a1_eq_a0_matching_signs_max_logit_diff")),
                    _sci(_g(gp, "a3_oracle_mlp_ident_max_logit_diff")),
                    _sci(_g(gp, "a0_live_self_max_logit_diff")),
                    _sci(_g(gp, "a4_attn_1bit_self_max_logit_diff")),
                    f"{_sci(_g(gp, 'single_layer_off_pos_max_drift'))} / {_sci(_g(gp, 'cascade_pre_subj_off_pos_max_drift'))}",
                    str(_g(gp, "kv_cache_decode_verified", default="?")),
                    str(_g(pt, "passed", default="—")),
                ]
            ],
        )
    )

    # 2. Part A: Cross-Layer Energy-Weighted Holonomy (`L0..l_end`)
    hol = _g(data, "exp8_holonomy", default={})
    if isinstance(hol, Mapping) and hol:
        lines.append(
            f"\n### Part A: Cross-Layer Energy-Weighted Holonomy (`L0..L{l_end}`, "
            f"`d_A={_g(hol, 'd_A', default='?')}`, `d_B={_g(hol, 'd_B', default='?')}`, "
            f"`d_min={_g(hol, 'd_min', default='?')}`)"
        )
        h_rows: list[list[str]] = []
        unw = _g(hol, "unweighted", default={})
        h_rows.append(
            [
                "Full Space (Unweighted)",
                "both",
                "—",
                _f(_g(unw, "diag_mean"), 4),
                _f(_g(unw, "mean_adjacent"), 4),
                _f(_g(unw, "min_adjacent"), 4),
                _f(_g(unw, "l0_to_lend"), 4),
                _f(_g(unw, "mean_off_diag"), 4),
            ]
        )
        streams = _g(hol, "streams", default={})
        for sname in ("h_mid", "d_mlp"):
            sb = _g(streams, sname, default={})
            for side_k, side_lbl in (("donor_side", "donor (Σ_A)"), ("recipient_side", "recip (Σ_B)")):
                sd = _g(sb, side_k, default={})
                if not isinstance(sd, Mapping) or not sd:
                    continue
                ew = _g(sd, "energy_weighted", default={})
                h_rows.append(
                    [
                        f"{sname} Energy-Weighted",
                        side_lbl,
                        "100.0%",
                        _f(_g(ew, "diag_mean"), 4),
                        _f(_g(ew, "mean_adjacent"), 4),
                        _f(_g(ew, "min_adjacent"), 4),
                        _f(_g(ew, "l0_to_lend"), 4),
                        _f(_g(ew, "mean_off_diag"), 4),
                    ]
                )
                tp = _g(sd, "top_pca", default={})
                for r_str in sorted(tp.keys(), key=lambda x: int(x) if str(x).isdigit() else 99999):
                    rb = tp[r_str]
                    h_rows.append(
                        [
                            f"{sname} Top-{_g(rb, 'r_actual', default=r_str)} PCA",
                            side_lbl,
                            _pct(_g(rb, "mean_var_explained"), 1),
                            _f(_g(rb, "diag_mean"), 4),
                            _f(_g(rb, "mean_adjacent"), 4),
                            _f(_g(rb, "min_adjacent"), 4),
                            _f(_g(rb, "l0_to_lend"), 4),
                            _f(_g(rb, "mean_off_diag"), 4),
                        ]
                    )
                gt256 = _g(sd, "rank_gt_256_tail_and_nullspace", default=_g(sd, "mp_nullspace", default={}))
                if isinstance(gt256, Mapping) and gt256.get("available", True) and gt256:
                    h_rows.append(
                        [
                            f"{sname} Rank>{_g(gt256, 'rank_cutoff_actual', default='256')} Tail+Null",
                            side_lbl,
                            _pct(_g(gt256, "mean_tail_var_frac"), 1),
                            _f(_g(gt256, "diag_mean"), 4),
                            _f(_g(gt256, "mean_adjacent"), 4),
                            _f(_g(gt256, "min_adjacent"), 4),
                            _f(_g(gt256, "l0_to_lend"), 4),
                            _f(_g(gt256, "mean_off_diag"), 4),
                        ]
                    )
                stail = _g(sd, "rank_257_to_Nfit_sampled_tail", default={})
                if isinstance(stail, Mapping) and stail.get("available") and isinstance(_g(stail, "unweighted"), Mapping):
                    su = _g(stail, "unweighted", default={})
                    h_rows.append(
                        [
                            f"{sname} Sampled Tail ({_g(stail, 'rank_range', default='?')})",
                            side_lbl,
                            _pct(_g(stail, "mean_tail_var_frac"), 1),
                            _f(_g(su, "diag_mean"), 4),
                            _f(_g(su, "mean_adjacent"), 4),
                            _f(_g(su, "min_adjacent"), 4),
                            _f(_g(su, "l0_to_lend"), 4),
                            _f(_g(su, "mean_off_diag"), 4),
                        ]
                    )
                znull = _g(sd, "exact_zero_variance_nullspace", default={})
                if isinstance(znull, Mapping) and znull.get("available"):
                    h_rows.append(
                        [
                            f"{sname} Exact 0-Var Null (dim={_g(znull, 'zero_variance_dim', default='?')})",
                            side_lbl,
                            "0.0%",
                            _f(_g(znull, "diag_mean"), 4),
                            _f(_g(znull, "mean_adjacent"), 4),
                            _f(_g(znull, "min_adjacent"), 4),
                            _f(_g(znull, "l0_to_lend"), 4),
                            _f(_g(znull, "mean_off_diag"), 4),
                        ]
                    )
        lines.append(
            _md_table(
                ["Metric / Subspace", "Side", "Var Share", "Diag", "Mean Adj", "Min Adj", "L0 -> L_end", "Mean Off-Diag"],
                h_rows,
            )
        )

    # 3. Part B Geometry: 4-Fold OOF Rank-r Adapter Fit, MMSE Shrinkage & POOL_TEST Telemetry
    geom = _g(data, "exp8_micro_router_geometry", default={})
    by_l = _g(geom, "by_layer", default={})
    if isinstance(by_l, Mapping) and by_l:
        lines.append(
            f"\n### Part B Geometry: {_g(geom, 'n_oof_folds', default=4)}-Fold OOF Rank-{_g(geom, 'adapter_rank_requested', default=arank)} "
            f"RRR Gate Adapter & MMSE Shrinkage (`mean adapter param frac={_pct(_g(geom, 'mean_adapter_param_frac'), 2)}`)"
        )
        g_rows: list[list[str]] = []
        for lk in sorted(by_l.keys(), key=lambda x: int(x) if str(x).isdigit() else 9999):
            lb_d = by_l[lk]
            hc = _g(lb_d, "heldout_centered_cos_R_joint", default={})
            sh0 = _g(lb_d, "shrinkage_live", default={})
            sh1 = _g(lb_d, "shrinkage_1bit", default={})
            sha = _g(lb_d, "shrinkage_adapter", default={})
            rf = _g(lb_d, "rank_adapter_fit", default={})
            tel = _g(lb_d, "pool_test_micro_router_telemetry", default={})
            g_rows.append(
                [
                    f"L{_g(lb_d, 'layer', default=lk)}",
                    f"{_f(_g(hc, 'kappa_mid'), 3)} / {_f(_g(hc, 'rho_dmlp'), 3)}",
                    f"{_f(_g(sh0, 's_shrink'), 3)} / {_f(_g(sh1, 's_shrink'), 3)} / {_f(_g(sha, 's_shrink'), 3)}",
                    f"{_f(_g(sh1, 's_mmse_to_oracle_dA'), 3)} / {_f(_g(sha, 's_mmse_to_oracle_dA'), 3)}",
                    f"r={_g(rf, 'rank_effective', default='?')} (R²={_f(_g(rf, 'val_r2'), 3)})",
                    f"{_f(_g(tel, 'cos_g_hat_vs_g_A'), 3)} -> {_f(_g(tel, 'cos_g_cal_vs_g_A'), 3)}",
                    f"{_pct(_g(tel, 'sign_agree_g_hat_vs_g_A'), 1)} -> {_pct(_g(tel, 'sign_agree_g_cal_vs_g_A'), 1)}",
                    f"{_f(_g(tel, 'cos_m_hat_vs_m_A'), 3)} / {_f(_g(tel, 'cos_m_1bit_vs_m_A'), 3)} / {_f(_g(tel, 'cos_m_cal_vs_m_A'), 3)}",
                    f"{_f(_g(tel, 'cos_dmlp_hat_vs_dmlp_A'), 3)} / {_f(_g(tel, 'cos_dmlp_1bit_vs_dmlp_A'), 3)} / {_f(_g(tel, 'cos_dmlp_cal_vs_dmlp_A'), 3)}",
                ]
            )
        lines.append(
            _md_table(
                [
                    "Layer",
                    "R_j (κ_mid/ρ_mlp)",
                    "OOF s_sh (A0b/A1b/A2b)",
                    "s_mmse->dA (1bit/r64)",
                    "OOF RRR Val Fit",
                    "Test cos(g): A0->A2",
                    "Test sign(g): A0->A2",
                    "Test cos(m): A0/A1/A2",
                    "Test cos(d_mlp): A0/A1/A2",
                ],
                g_rows,
            )
        )

        # Compact R_full3 vs R_joint Held-Out Stream Alignment & Retention Table (used by A4/A5)
        f3_rows: list[list[str]] = []
        for lk in sorted(by_l.keys(), key=lambda x: int(x) if str(x).isdigit() else 9999):
            lb_d = by_l[lk]
            hc_j = _g(lb_d, "heldout_centered_cos_R_joint", default={})
            hc_f3 = _g(lb_d, "heldout_centered_cos_R_full3", default={})
            ret_f3 = _g(lb_d, "retention_vs_dedicated", "R_full3", default={})
            rf3 = _g(lb_d, "rank_adapter_full3_fit", default={})
            if not hc_f3:
                continue
            f3_rows.append(
                [
                    f"L{_g(lb_d, 'layer', default=lk)}",
                    f"{_f(_g(hc_j, 'rho_dattn'), 3)} -> {_f(_g(hc_f3, 'rho_dattn'), 3)} ({_pct(_g(ret_f3, 'rho_dattn'), 1)})",
                    f"{_f(_g(hc_f3, 'kappa_in'), 3)} ({_pct(_g(ret_f3, 'kappa_in'), 1)})",
                    f"{_f(_g(hc_f3, 'kappa_mid'), 3)} ({_pct(_g(ret_f3, 'kappa_mid'), 1)})",
                    f"{_f(_g(hc_f3, 'rho_dmlp'), 3)} ({_pct(_g(ret_f3, 'rho_dmlp'), 1)})",
                    f"r={_g(rf3, 'rank_effective', default='?')} (R²={_f(_g(rf3, 'val_r2'), 3)})",
                ]
            )
        if f3_rows:
            lines.append("\n**`R_full3^(ℓ)` (`[h_in; d_attn; d_mlp]` for `A4`/`A5`) vs `R_joint^(ℓ)` Held-Out Alignment & Retention:**")
            lines.append(
                _md_table(
                    [
                        "Layer",
                        "ρ_dattn: R_joint -> R_full3 (Ret%)",
                        "R_full3 κ_in (Ret%)",
                        "R_full3 κ_mid (Ret%)",
                        "R_full3 ρ_dmlp (Ret%)",
                        "R_full3 OOF RRR Val Fit",
                    ],
                    f3_rows,
                )
            )

    # 4. 12-Arm Unconfounded Causal Cascade Tables (`T0` & `T1`) + Live Contraction + Contrasts
    causal = _g(data, "exp8_causal_cascade", default={})
    if isinstance(causal, Mapping) and not causal.get("skipped"):
        lines.append(
            f"\n### Part B Causal Dissection: 12-Arm Unconfounded Micro-Router Cascade (`TEST_TRULY_ABSENT`, "
            f"`n={_g(causal, 'n_absent', default='?')}`, `S1_1tok(T0)={_g(causal, 'n_S1_1tok_T0', default='?')}`, "
            f"`M2+(T0)={_g(causal, 'n_M2plus_T0', default='?')}`, "
            f"`exact_1tok_both(T0)={_g(causal, 'n_exact_1tok_both_T0', default='?')}`)"
        )
        preferred = (
            "base",
            "M1_single_hop",
            "K4_hout_swap",
            "A0_M2a_live",
            "A1_M2a_1bit_sign",
            "A2_M2a_rank64_gate_adapter",
            "A3_M2c_oracle_mlp",
            "A4_attn_plus_1bit_gate",
            "A5_attn_plus_rank64_gate",
            "A0b_M2a_live_shrink",
            "A1b_M2a_1bit_sign_shrink",
            "A2b_M2a_rank64_shrink",
        )
        by_t = _g(causal, "by_template", default={})
        for tmpl in ("T0", "T1"):
            tblock = _g(by_t, tmpl)
            if not isinstance(tblock, Mapping):
                continue
            arms = _g(tblock, "arms", default={})
            ordered = [a for a in preferred if a in arms] + [a for a in arms.keys() if a not in preferred]
            c_rows: list[list[str]] = []
            for aname in ordered:
                ov = _g(arms, aname, "overall", default={})
                s1 = _g(arms, aname, "S1_1tok", default={})
                m2 = _g(arms, aname, "M2plus", default={})
                e1 = _g(arms, aname, "exact_1tok_both", default={})
                ss1 = _g(arms, aname, "spectral_S1", default={})
                c_rows.append(
                    [
                        aname,
                        str(_g(ov, "n", default="—")),
                        _pct(_g(ov, "raw"), 2),
                        _pct(_g(ov, "clean_no_bcd"), 2),
                        _pct(_g(ov, "obj_only"), 2),
                        _f(_g(ov, "mean_dlogp"), 3, signed=True),
                        f"{_pct(_g(s1, 'clean_no_bcd'), 1)} ({_g(s1, 'n', default=0)})",
                        f"{_pct(_g(m2, 'clean_no_bcd'), 1)} ({_g(m2, 'n', default=0)})",
                        f"{_pct(_g(e1, 'clean_no_bcd'), 1)} ({_g(e1, 'n', default=0)})",
                        _pct(_g(ss1, "clean_no_bcd"), 1),
                    ]
                )
            lines.append(f"\n**Template `{tmpl}`:**")
            lines.append(
                _md_table(
                    ["Arm", "n", "Raw", "Clean -[B+C+D]", "Obj-Only", "ΔLogP", "S1 1-tok (n)", "M2+ Multi (n)", "Exact-1tok-Both (n)", "Spectral S1"],
                    c_rows,
                )
            )

            if tmpl == "T0":
                ct = _g(tblock, "live_contraction_telemetry", default={})
                if isinstance(ct, Mapping) and ct:
                    ct_rows = []
                    for aname in ordered:
                        ab = _g(ct, aname, "overall_mean_across_layers")
                        if not isinstance(ab, Mapping):
                            continue
                        ct_rows.append(
                            [
                                aname,
                                _f(_g(ab, "cos_g"), 4),
                                _pct(_g(ab, "sign_agree_g"), 1),
                                _f(_g(ab, "cos_m"), 4),
                                _f(_g(ab, "cos_dmlp_centered"), 4),
                                _f(_g(ab, "norm_ratio_dmlp"), 3),
                            ]
                        )
                    if ct_rows:
                        lines.append("\n**Live Cascade Contraction Telemetry (`T0`, mean across `L0..l_end`):**")
                        lines.append(
                            _md_table(
                                ["Arm", "cos(g, g_A)", "Sign Agree(g)", "cos(m, m_A)", "cos(d_mlp_c, d_A_c)", "Norm Ratio ||d||/||d_A||"],
                                ct_rows,
                            )
                        )

            contrasts = _g(tblock, "contrasts", default={})
            holm_all = _g(tblock, "holm_bonferroni_primary_family", default={})
            key_contrasts = (
                "A1_minus_A0",
                "A2_minus_A0",
                "A2_minus_A1",
                "A1b_minus_A0b",
                "A2b_minus_A0b",
                "A0b_minus_A0",
                "A1b_minus_A1",
                "A2b_minus_A2",
                "A4_minus_A1",
                "A4_minus_A3",
                "A5_minus_A4",
                "K4_minus_A4",
                "K4_minus_A5",
            )
            k_rows: list[list[str]] = []
            for ck in key_contrasts:
                cb = _g(contrasts, ck)
                if not isinstance(cb, Mapping):
                    continue
                for strat in ("overall", "S1_1tok", "M2plus"):
                    sb = _g(cb, strat)
                    if not isinstance(sb, Mapping) or not sb.get("available"):
                        continue
                    bcd = _g(sb, "clean_no_bcd", default={})
                    dlp = _g(sb, "dlogp", default={})
                    hb = _g(holm_all, strat, "by_contrast", ck, default={})
                    n10 = _g(bcd, "mcnemar_n10", default="?")
                    n01 = _g(bcd, "mcnemar_n01", default="?")
                    k_rows.append(
                        [
                            ck,
                            strat,
                            f"{_pp(_g(bcd, 'diff'))} ({n10}/{n01}, McN p={_p(_g(bcd, 'mcnemar_p'))})",
                            _p(_g(hb, "clean_no_bcd_holm_adj_p")) if hb else "—",
                            f"{_f(_g(dlp, 'diff'), 3, signed=True)} [{_f(_g(dlp, 'ci_low'), 3)}, {_f(_g(dlp, 'ci_high'), 3)}] (p={_p(_g(dlp, 'boot_p'))})",
                        ]
                    )
            if k_rows:
                lines.append(f"\n**Key Unconfounded Contrasts & Holm-Bonferroni Family (`{tmpl}`):**")
                lines.append(
                    _md_table(
                        ["Contrast", "Stratum", "Clean -[B+C+D] Δ (n10/n01, McN p)", "Holm p_adj", "ΔLogP Δ [95% CI] (boot p)"],
                        k_rows,
                    )
                )

    # 5. `H_KG7` Collateral Viability (8 Arms)
    viab = _g(data, "viability_h_kg7", default={})
    if isinstance(viab, Mapping) and viab.get("applicable"):
        lines.append(
            f"\n### Viability Check (`H_KG7`, `T0`, `n={_g(viab, 'n_known', default='?')}`, "
            f"`S1_1tok={_g(viab, 'n_S1_1tok', default='?')}`, `M2+={_g(viab, 'n_M2plus', default='?')}`, "
            f"syn_fallback=`{_g(viab, 'synthetic_fallback', default=False)}`)"
        )
        v_arms = _g(viab, "arms", default={})
        v_rows: list[list[str]] = []
        for aname in (
            "base",
            "A0_M2a_live",
            "A0b_M2a_live_shrink",
            "A1_M2a_1bit_sign",
            "A1b_M2a_1bit_sign_shrink",
            "A2_M2a_rank64_gate_adapter",
            "A2b_M2a_rank64_shrink",
            "A3_M2c_oracle_mlp",
        ):
            ab = _g(v_arms, aname)
            if not isinstance(ab, Mapping):
                continue
            ov = _g(ab, "overall", default={})
            v1 = _g(ab, "S1_1tok", default={})
            vm = _g(ab, "M2plus", default={})
            v_rows.append(
                [
                    aname,
                    str(_g(ov, "n", default="—")),
                    _pct(_g(ov, "clean_no_bcd"), 2),
                    _pct(_g(ov, "ret_known_cond_clean_no_bcd"), 1),
                    f"{_f(_g(ov, 'kl_known_mean'), 4)} / {_f(_g(ov, 'kl_known_median'), 4)} / {_f(_g(ov, 'kl_known_p90'), 4)}",
                    _f(_g(ov, "mean_dlogp"), 3, signed=True),
                    _pct(_g(ov, "top1_agree_with_base"), 1),
                    f"{_f(_g(v1, 'kl_known_mean'), 4)} / {_f(_g(vm, 'kl_known_mean'), 4)}",
                ]
            )
        lines.append(
            _md_table(
                ["Arm", "n", "Clean -[B+C+D]", "Ret_known (cond)", "KL_known (mean/med/p90)", "ΔLogP", "Top-1 Agree", "KL (1tok / M2+)"],
                v_rows,
            )
        )

    # 6. Top Raw Decoded Clean -[B+C+D] Hits
    samp_path = run_dir / "samples" / "exp8_micro_router_samples.jsonl"
    samples = _read_jsonl_strict(samp_path)
    if samples and top_samples > 0:
        priority_arms = {
            "A1_M2a_1bit_sign",
            "A1b_M2a_1bit_sign_shrink",
            "A2_M2a_rank64_gate_adapter",
            "A4_attn_plus_1bit_gate",
            "A5_attn_plus_rank64_gate",
            "A3_M2c_oracle_mlp",
            "K4_hout_swap",
        }
        hits = [s for s in samples if bool(s.get("clean_no_bcd")) and str(s.get("arm")) in priority_arms]
        if not hits:
            hits = [s for s in samples if bool(s.get("clean_no_bcd"))]
        hits.sort(key=lambda s: float(s.get("dlogp", 0.0) or 0.0), reverse=True)
        if hits:
            s_rows = [
                [
                    str(s.get("template", "?")),
                    str(s.get("arm", "?")),
                    f"{s.get('subj_len_A', '?')}/{s.get('subj_len_B', '?')}",
                    _clean_text(f"{s.get('subject', '')} [{s.get('relation', '')}] -> {s.get('gold_obj', '')}", 48),
                    _f(s.get("dlogp"), 3, signed=True),
                    f"`{_clean_text(s.get('generated_text', ''), 44)}`",
                ]
                for s in hits[:top_samples]
            ]
            lines.append(f"\n**Top Raw Decoded `Clean -[B+C+D]` Hits (`{samp_path.name}`, {len(hits)} hits):**")
            lines.append(_md_table(["Tmpl", "Arm", "BPE(A/B)", "Subject [rel] -> Gold", "ΔLogP", "Generated Text"], s_rows))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-9A Complete SwiGLU Isolation Report Renderer
# ---------------------------------------------------------------------------


def render_exp9a_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    la = _g(cfg, "l_A", default="?")
    lb = _g(cfg, "l_B", default="?")
    dev = _g(data, "device", default=_g(cfg, "device", default="?"))
    is_syn = _g(data, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")
    causal = _g(data, "exp9a_swiglu_causal", default={})
    is_moe = _g(causal, "is_moe", default=False)
    n_pairs = _g(causal, "n_pairs", default="?")
    lines.append(f"## KEYGRAFT v8 Report (`exp9a_swiglu`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` (L{la}) -> `{recip}` (L{lb}, MoE=`{is_moe}`) | **Device:** `{dev}` "
        f"| **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )
    lines.append(
        f"- **Cohort:** `n_pairs={n_pairs}` (`Type-I={_g(causal, 'n_type_I', default='?')}`, "
        f"`Type-II={_g(causal, 'n_type_II', default='?')}`, `uniq_T={_g(causal, 'n_unique_targets', default='?')}`, "
        f"`uniq_O={_g(causal, 'n_unique_objects', default='?')}`) | `k={_g(causal, 'primary_k', default='?')}` "
        f"| `post_layers={len(_g(causal, 'post_layers', default=[]) or [])}` | `band_layers={_g(causal, 'band_layers', default=[])}`"
    )
    gate = _g(data, "G_EXP9A_PARITY", default={})
    wea = _g(causal, "write_energy_audit", default={})
    jl = _g(data, "jlens_band_extraction", default={})
    wea_all_ok = (
        all(bool(v.get("passed")) for v in wea.values() if isinstance(v, Mapping) and "passed" in v)
        if isinstance(wea, Mapping) and any(isinstance(v, Mapping) and "passed" in v for v in wea.values())
        else None
    )
    off_pos_val = _g(gate, "external_off_pos_max_drift", default=_g(gate, "off_pos_max_drift"))
    mono_val = _g(gate, "monotone_gate_invariance_ok", default=_g(gate, "monotone_invariance_max_diff"))
    lines.append(
        f"- **Gates:** `G_EXP9A_PARITY={_g(gate, 'passed')}` "
        f"(obs=`{_sci(_g(gate, 'observe_only_max_abs_logit_diff'))}`, "
        f"off_pos=`{_sci(off_pos_val)}`, "
        f"monotone=`{mono_val if isinstance(mono_val, bool) else _sci(mono_val)}`) | "
        f"`J-Lens finite={_g(jl, 'all_finite_nonzero')}` | "
        f"`WriteAudit={_g(wea, 'all_passed', default=_g(wea, 'passed', default=wea_all_ok))}`"
    )

    # 1. Arms Table across Blocks A, B, C
    stats = _g(causal, "statistics", default={})
    raw_a = _g(stats, "all_pairs__raw", "arms", default={})
    cd_a = _g(stats, "all_pairs__clean_no_cd", "arms", default={})
    bcd_a = _g(stats, "all_pairs__clean_no_bcd", "arms", default={})
    obj_a = _g(stats, "all_pairs__obj_only", "arms", default={})
    t1_a = _g(stats, "type_I__clean_no_bcd", "arms", default={})
    t2_a = _g(stats, "type_II__clean_no_bcd", "arms", default={})
    lp0_a = _g(stats, "continuous_all__delta_logp_step0", "arms", default={})
    lpo_a = _g(stats, "continuous_all__delta_logp_obj_mean", "arms", default={})

    preferred = [
        "base", "C_shuf", "G00", "C10_router", "G10", "G01", "G01_norm_matched", "G11", "C11_self_swap",
        "G10_sign_only", "G10_full_flat_rms", "G10_topk_sign_only", "G10_topk_mag_only", "G10_topk_abs_full", "G10_topk_bin",
        "S_nat_k", "S_q2pi_exp_write_k", "S_rand_write_matched_k",
        "S_nat_band_k", "S_q2pi_band_fwd_write_k", "S_jlens_band_k", "S_q2pi_band_jlens_write_k",
        "G00_dual", "C11_self_swap_dual", "C10_router_dual", "G10_dual", "G01_dual", "G11_dual",
        "C10_router_ans_only", "G10_ans_only", "G01_ans_only", "G11_ans_only", "G10_ans_only_no_key",
    ]
    ordered = [a for a in preferred if a in bcd_a] + [a for a in bcd_a.keys() if a not in preferred]
    if ordered:
        lines.append("\n### Blocks A / B / C Arms (`all_pairs`, `Type-I`, `Type-II`, `ΔLogP`)")
        a_rows: list[list[str]] = []
        for aname in ordered:
            a_rows.append(
                [
                    aname,
                    _pct(_g(raw_a, aname, "mean"), 2),
                    _pct(_g(cd_a, aname, "mean"), 2),
                    f"{_pct(_g(bcd_a, aname, 'mean'), 2)} ({_g(bcd_a, aname, 'n_hits', default='?')})",
                    _pct(_g(obj_a, aname, "mean"), 2),
                    _pct(_g(t1_a, aname, "mean"), 1),
                    _pct(_g(t2_a, aname, "mean"), 1),
                    _f(_g(lp0_a, aname, "mean"), 3, signed=True),
                    _f(_g(lpo_a, aname, "mean"), 3, signed=True),
                ]
            )
        lines.append(
            _md_table(
                ["Arm", "Raw", "Clean -[C+D]", "Clean -[B+C+D] (hits)", "Obj-Only", "Type-I", "Type-II", "ΔLogP_0", "ΔLogP_obj"],
                a_rows,
            )
        )

    # 2. Key Contrasts Table (Exact McNemar + Durkalski + Dedup-T/O + Cluster CI)
    cons = _g(stats, "all_pairs__clean_no_bcd", "contrasts", default={})
    key_cons = (
        "G10_full_flat_rms_minus_G00",
        "G10_full_flat_rms_minus_G10_sign_only",
        "G10_sign_only_minus_G10_topk_sign_only",
        "G10_full_flat_rms_minus_G10_topk_mag_only",
        "G10_topk_sign_only_minus_G00",
        "G10_topk_mag_only_minus_G00",
        "G10_topk_abs_full_minus_G00",
        "G10_topk_bin_minus_G10_topk_sign_only",
        "G01_norm_matched_minus_G00",
        "G01_norm_matched_minus_G01",
        "G10_minus_G01_norm_matched",
        "S_nat_k_minus_S_q2pi_exp_write_k",
        "S_nat_k_minus_S_rand_write_matched_k",
        "S_q2pi_exp_write_k_minus_S_rand_write_matched_k",
        "S_nat_band_k_minus_S_q2pi_band_fwd_write_k",
        "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k",
        "S_jlens_band_k_minus_S_nat_band_k",
        "C11_self_swap_dual_minus_G00",
        "C11_self_swap_dual_minus_C11_self_swap",
        "G10_dual_minus_G01_dual",
        "G10_ans_only_minus_G00",
        "G10_ans_only_minus_G01_ans_only",
        "G10_ans_only_minus_G10_ans_only_no_key",
        "G10_ans_only_no_key_minus_base",
    )
    c_rows: list[list[str]] = []
    for ck in key_cons:
        cb = _g(cons, ck)
        if not isinstance(cb, Mapping):
            continue
        mc = _g(cb, "mcnemar", default={})
        c_rows.append(
            [
                ck,
                _pp(_g(cb, "diff")),
                f"[{_pp(_g(cb, 'ci_low'))}, {_pp(_g(cb, 'ci_high'))}]",
                f"{_g(mc, 'n10', default='?')}/{_g(mc, 'n01', default='?')} (p={_p(_g(cb, 'mcnemar_p'))})",
                _p(_g(cb, "durkalski_p")),
                f"{_p(_g(cb, 'dedup_target_mcnemar_p'))} / {_p(_g(cb, 'dedup_object_mcnemar_p'))}",
            ]
        )
    if c_rows:
        lines.append("\n### Key Paired Contrasts (`Clean -[B+C+D]`, McNemar + Durkalski + Dedup-T/O)")
        lines.append(
            _md_table(
                ["Contrast", "Δ (pp)", "95% Cluster CI", "n10/n01 (McN p)", "Durkalski p", "Dedup-T / Dedup-O p"],
                c_rows,
            )
        )

    # 3. Top Raw Decoded Hits
    samp_path = run_dir / "samples" / "exp9a_swiglu_samples.jsonl"
    samples = _read_jsonl_strict(samp_path)
    if samples and top_samples > 0:
        priority = {"G10_full_flat_rms", "G10_dual", "C11_self_swap_dual", "G10_ans_only", "S_jlens_band_k", "S_nat_k"}
        hits = [
            s for s in samples
            if bool(s.get("acc_clean_no_bcd", s.get("clean_no_bcd"))) and str(s.get("arm")) in priority
        ]
        if not hits:
            hits = [s for s in samples if bool(s.get("acc_clean_no_bcd", s.get("clean_no_bcd")))]
        hits.sort(key=lambda s: float(s.get("logp_step0", s.get("delta_logp_step0", -1e9)) or -1e9), reverse=True)
        if hits:
            s_rows = [
                [
                    str(s.get("arm", "?")),
                    str(s.get("relation_type", s.get("pair_type", "?"))),
                    _clean_text(
                        f"{s.get('target_subj', s.get('target_subject', ''))} [{s.get('relation', '')}] -> "
                        f"{s.get('target_obj', s.get('target_object', ''))}",
                        52,
                    ),
                    _f(s.get("logp_step0", s.get("delta_logp_step0")), 3, signed=True),
                    f"`{_clean_text(s.get('generated_text', ''), 46)}`",
                ]
                for s in hits[:top_samples]
            ]
            lines.append(f"\n**Top Raw Decoded `Clean -[B+C+D]` Hits (`{samp_path.name}`, {len(hits)} hits):**")
            lines.append(_md_table(["Arm", "Type", "Target [rel] -> Gold", "LogP_0", "Generated Text"], s_rows))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# EXP-9B Soft-Additive Pareto & Bidirectional Holonomy Report Renderer
# ---------------------------------------------------------------------------


def render_exp9b_pareto_report(
    data: Mapping[str, Any],
    run_dir: Path,
    *,
    top_samples: int = 10,
) -> str:
    lines: list[str] = []
    cfg = _g(data, "config", default={})
    donor = _g(cfg, "donor", default="?")
    recip = _g(cfg, "recipient", default="?")
    lend = _g(cfg, "l_end", default="?")
    dev = _g(cfg, "device", default="?")
    is_syn = _g(cfg, "dryrun_synthetic", default=False)
    elapsed = _g(data, "elapsed_sec")
    gate = _g(data, "G_EXP9B_PARITY", default={})
    lines.append(f"## KEYGRAFT v8 Report (`exp9b_pareto`): `{run_dir.name}`")
    lines.append(
        f"- **Pair:** `{donor}` -> `{recip}` (`L0..L{lend}`, MoE=`{_g(gate, 'recipient_is_moe', default=False)}`) "
        f"| **Device:** `{dev}` | **Synthetic:** `{is_syn}` | **Elapsed:** `{_f(elapsed, 1)}s`"
    )
    lines.append(
        f"- **Sizes:** `N_fit={_g(cfg, 'n_fit_actual', default='?')}`, `N_test={_g(cfg, 'n_test_actual', default='?')}`, "
        f"`N_absent={_g(cfg, 'n_absent_actual', default='?')}`, `N_known={_g(cfg, 'n_known_viability_actual', default='?')}` "
        f"| `alphas={_g(cfg, 'alphas', default=[])}`"
    )
    lines.append(
        f"- **Gates:** `G_EXP9B_PARITY={_g(gate, 'passed')}` "
        f"(obs=`{_sci(_g(gate, 'observe_only_max_abs_logit_diff'))}`, "
        f"a0_blend=`{_sci(_g(gate, 'alpha0_blend_max_abs_logit_diff'))}`, "
        f"a0_add=`{_sci(_g(gate, 'alpha0_add_max_abs_logit_diff'))}`, "
        f"a3_id=`{_sci(_g(gate, 'a3_dm_self_ident_max_logit_diff'))}`, "
        f"off_pos=`{_sci(_g(gate, 'cascade_pre_subj_off_pos_max_drift'))}`, "
        f"KV=`{_g(gate, 'kv_cache_decode_verified')}`)"
    )

    # 1. Part A: Bidirectional Holonomy Time-Arrow
    hol = _g(data, "exp9b_holonomy", default={})
    if isinstance(hol, Mapping) and hol:
        lines.append(
            f"\n### Part A: Bidirectional Cross-Layer Holonomy Time-Arrow "
            f"(`d_A={_g(hol, 'd_A')}`, `d_B={_g(hol, 'd_B')}`, `L={_g(hol, 'n_layers')}`)"
        )
        h_rows: list[list[str]] = []
        uw = _g(hol, "unweighted", default={})
        if uw:
            h_rows.append(
                [
                    "Unweighted",
                    "both",
                    _f(_g(uw, "diag_mean"), 4),
                    _f(_g(uw, "mean_adjacent_forward"), 4),
                    _f(_g(uw, "mean_adjacent_backward"), 4),
                    _f(_g(uw, "fwd_minus_bwd_adjacent"), 4, signed=True),
                    _f(_g(uw, "fwd_over_bwd_adjacent_ratio"), 2),
                    f"{_f(_g(uw, 'l0_to_lend'), 4)} / {_f(_g(uw, 'lend_to_l0'), 4)}",
                ]
            )
        streams = _g(hol, "streams", default={})
        for sname in ("h_mid", "d_mlp"):
            for side in ("donor_side", "recipient_side"):
                sd = _g(streams, sname, side, default={})
                if not isinstance(sd, Mapping) or not sd:
                    continue
                slbl = "donor" if side == "donor_side" else "recip"
                for mlabel, obj in (
                    (f"{sname} Energy", _g(sd, "energy_weighted")),
                    (f"{sname} Top-64", _g(sd, "top_pca", "64")),
                    (f"{sname} Top-256", _g(sd, "top_pca", "256")),
                    (f"{sname} 0-Var Null (d={_g(sd, 'zero_var_dim', default=0)})", _g(sd, "exact_zero_variance_nullspace")),
                ):
                    if not isinstance(obj, Mapping) or obj.get("available") is False or not _is_num(_g(obj, "mean_adjacent_forward")):
                        continue
                    h_rows.append(
                        [
                            mlabel,
                            slbl,
                            _f(_g(obj, "diag_mean"), 4),
                            _f(_g(obj, "mean_adjacent_forward"), 4),
                            _f(_g(obj, "mean_adjacent_backward"), 4),
                            _f(_g(obj, "fwd_minus_bwd_adjacent"), 4, signed=True),
                            _f(_g(obj, "fwd_over_bwd_adjacent_ratio"), 2),
                            f"{_f(_g(obj, 'l0_to_lend'), 4)} / {_f(_g(obj, 'lend_to_l0'), 4)}",
                        ]
                    )
        lines.append(
            _md_table(
                ["Subspace", "Side", "Diag", "Fwd Adj", "Bwd Adj", "Fwd - Bwd", "Fwd/Bwd", "L0->Lend / Lend->L0"],
                h_rows,
            )
        )

    # 2. Part B: Pareto Frontier Table (Absent T0 + Viability H_KG7 side-by-side)
    causal = _g(data, "exp9b_causal_absent", default={})
    viab = _g(data, "viability_h_kg7", default={})
    t0_arms = _g(causal, "by_template", "T0", "arms", default={})
    t1_arms = _g(causal, "by_template", "T1", "arms", default={})
    v_arms = _g(viab, "arms", default={})
    if isinstance(t0_arms, Mapping) and t0_arms:
        lines.append(
            f"\n### Part B: Soft-Additive vs. Blend α-Pareto & `H_KG7` Viability "
            f"(`n_absent={_g(causal, 'n_absent')}`, `n_known={_g(viab, 'n_known')}`)"
        )
        p_rows: list[list[str]] = []
        for aname in sorted(t0_arms.keys()):
            ov0 = _g(t0_arms, aname, "overall", default={})
            ov1 = _g(t1_arms, aname, "overall", default={})
            vv = _g(v_arms, aname, "overall", default={})
            passes = _g(vv, "passes_h_kg7")
            p_rows.append(
                [
                    aname,
                    f"{_pct(_g(ov0, 'clean_no_bcd'), 2)} ({_f(_g(ov0, 'mean_dlogp'), 2, signed=True)})",
                    f"{_pct(_g(ov1, 'clean_no_bcd'), 2)} ({_f(_g(ov1, 'mean_dlogp'), 2, signed=True)})",
                    _f(_g(vv, "kl_known_mean"), 4),
                    _pct(_g(vv, "ret_known_cond_clean_no_bcd"), 1),
                    "PASS" if passes is True else ("FAIL" if passes is False else "—"),
                ]
            )
        lines.append(
            _md_table(
                ["Arm", "T0 Absent Clean (ΔLogP)", "T1 Absent Clean (ΔLogP)", "KL_known", "Ret_known", "H_KG7"],
                p_rows,
            )
        )

    # 3. Top Raw Decoded Absent Hits
    samp_path = run_dir / "samples" / "exp9b_pareto_samples.jsonl"
    samples = _read_jsonl_strict(samp_path)
    if samples and top_samples > 0:
        hits = [s for s in samples if str(s.get("cohort", "absent")) == "absent" and bool(s.get("clean_no_bcd"))]
        hits.sort(key=lambda s: float(s.get("dlogp", 0.0) or 0.0), reverse=True)
        if hits:
            s_rows = [
                [
                    str(s.get("template", "?")),
                    str(s.get("arm", "?")),
                    _clean_text(f"{s.get('subject', '')} [{s.get('relation', '')}] -> {s.get('gold_obj', '')}", 48),
                    _f(s.get("dlogp"), 3, signed=True),
                    f"`{_clean_text(s.get('generated_text', ''), 44)}`",
                ]
                for s in hits[:top_samples]
            ]
            lines.append(f"\n**Top Raw Decoded Absent `Clean -[B+C+D]` Hits (`{samp_path.name}`, {len(hits)} hits):**")
            lines.append(_md_table(["Tmpl", "Arm", "Subject [rel] -> Gold", "ΔLogP", "Generated Text"], s_rows))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dispatcher & CLI Entry Point
# ---------------------------------------------------------------------------


def render_report_for_target(
    target: str | Path,
    *,
    top_samples: int = 10,
    validate: bool = False,
) -> str:
    summary_path, run_dir = resolve_summary_path(target)
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    rtype = detect_runner_type(data)
    if rtype is None:
        raise ValueError(f"Unrecognized KEYGRAFT v4 summary schema in {summary_path}")

    banner = ""
    if validate:
        ok, errs = validate_envelope(data, strict=False)
        env = normalize_v4_summary_to_envelope(data)
        env_ok, env_errs = validate_envelope(env, strict=False)
        banner = (
            f"> Schema validation (`{summary_path.name}`): native=`{'PASS' if ok else 'FAIL'}` "
            f"| envelope=`{'PASS' if env_ok else 'FAIL'}` (`{len(env.get('arms', {}))}` normalized arms)\n\n"
        )
        if not ok:
            banner += f"> Native errors: {errs}\n\n"
        if not env_ok:
            banner += f"> Envelope errors: {env_errs}\n\n"

    if rtype == "exp12":
        body = render_exp12_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp34":
        body = render_exp34_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp5_moe":
        body = render_exp5_moe_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp6_cascade":
        body = render_exp6_cascade_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp7_swiglu":
        body = render_exp7_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp8_micro_router":
        body = render_exp8_micro_router_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp9a_swiglu":
        body = render_exp9a_report(data, run_dir, top_samples=top_samples)
    elif rtype == "exp9b_pareto":
        body = render_exp9b_pareto_report(data, run_dir, top_samples=top_samples)
    else:
        raise ValueError(f"Unsupported runner_type={rtype!r}")
    return banner + body


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="report_v4",
        description="Unified zero-KeyError metal-inspection CLI for KEYGRAFT v4 runs (exp12, exp34, exp5_moe, exp6_cascade, exp7_swiglu, exp8_micro_router).",
    )
    p.add_argument(
        "targets",
        nargs="+",
        help="Result directories (e.g. results/keygraft/v4_exp12_qwen25) or paths to summary JSON files",
    )
    p.add_argument(
        "--top-samples",
        type=int,
        default=8,
        help="Max raw decoded sample hits / discordant rescues to print per section (default 8; 0 disables)",
    )
    p.add_argument(
        "--validate",
        action="store_true",
        help="Also validate native summary + normalized ExperimentSummaryEnvelope via schema_v4",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reports: list[str] = []
    for target in args.targets:
        reports.append(
            render_report_for_target(
                target,
                top_samples=max(0, int(args.top_samples)),
                validate=bool(args.validate),
            )
        )
    print("\n\n---\n\n".join(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
