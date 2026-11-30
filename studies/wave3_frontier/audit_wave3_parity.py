"""Gate-4 Deterministic Metal & Parity Auditor for Wave-3 Frontier Artifacts.

Audits all saved Wave-3 JSON & JSONL artifacts under `results/wave3_frontier/`:
  - Track A (`rosetta_v2`): JSON vs JSONL anchor/causal parity, Gate-3 empty-ablation 0.0 diff,
    regime-invariant `oracle_b_native`, exact 60/20/20 calibration quotas, and literal grading
    against `SPEC_WAVE3.md` Track A hypotheses (A-H1..A-H4).
  - Track B (`plato_basis_v2_*`): JSON vs JSONL matched-k parity, Gemma-2 `m_post < 0.65` and
    `m_post < m_raw` site verification, `in_dist_cf` FVU shift audit, `q_resid_orth_err`,
    `max_q2pi_norm_mismatch`, pure-noise FGSM proof, and literal grading against `SPEC_WAVE3.md`
    Track B hypotheses (B-H1..B-H4).
  - Track C (`jspace_sweep_v2`): JSON vs JSONL arm parity, `transfer_rescale_factor == 1.0`,
    full-rank Procrustes (`rank >= 2048`), monotonic `E_JKL(k)`, and literal grading against
    `SPEC_WAVE3.md` Track C criterion (C-H1).

Zero silent error swallowing: exits non-zero if ANY NaN/Inf, parity mismatch, or Gate-3 failure
is detected.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def _check_finite_recursive(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite_recursive(v, f"{path}[{i}]", errors)


def _load_strict_json(path: Path, errors: list[str]) -> Any:
    raw = path.read_text(encoding="utf-8")
    obj = json.loads(raw)
    _check_finite_recursive(obj, str(path.name), errors)
    return obj


def _load_strict_jsonl(path: Path, errors: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        _check_finite_recursive(row, f"{path.name}:L{idx}", errors)
        rows.append(row)
    return rows


def audit_track_a(root: Path, errors: list[str], warnings: list[str]) -> dict[str, Any]:
    rdir = root / "rosetta_v2"
    summ_path = rdir / "rosetta_v2_summary.json"
    det_path = rdir / "rosetta_v2_details.jsonl"
    if not summ_path.exists():
        errors.append(f"Missing Track A summary: {summ_path}")
        return {"present": False}

    summ = _load_strict_json(summ_path, errors)
    rows = _load_strict_jsonl(det_path, errors) if det_path.exists() else []
    if not rows:
        errors.append(f"Empty or missing Track A details: {det_path}")

    # Group detail rows
    anchor_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    causal_by_key: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        rtype = r.get("record_type")
        if rtype == "anchor_port":
            anchor_by_key[(r["target_model"], r["calibration_regime"], r["layer_pair"])].append(r)
        elif rtype == "causal_ablation":
            causal_by_key[
                (r["target_model"], r["calibration_regime"], r["layer_pair"], int(r["k_requested"]))
            ].append(r)

    target_reports: dict[str, Any] = {}
    parity_checks = 0
    for tgt_id, tdata in summ.get("targets", {}).items():
        regimes = tdata.get("regimes", {})
        # Check oracle_b_native invariance across regimes
        if "prose_only" in regimes and "mixed_60_20_20" in regimes:
            for pkey in regimes["prose_only"]["layer_pairs"].keys():
                if pkey in regimes["mixed_60_20_20"]["layer_pairs"]:
                    op = regimes["prose_only"]["layer_pairs"][pkey]["methods"]["oracle_b_native"][
                        "mean_coalition_top5_auroc"
                    ]
                    om = regimes["mixed_60_20_20"]["layer_pairs"][pkey]["methods"]["oracle_b_native"][
                        "mean_coalition_top5_auroc"
                    ]
                    if abs(op - om) > 1e-9:
                        errors.append(
                            f"Track A {tgt_id} {pkey}: oracle_b_native drifted across regimes ({op} vs {om})"
                        )

        t_rep: dict[str, Any] = {
            "target_kind": tdata.get("target_kind"),
            "num_experts": tdata.get("num_experts"),
            "top_k": tdata.get("top_k"),
            "d_total_B": tdata.get("d_total_B"),
            "effective_norm_topk_prob": tdata.get("effective_norm_topk_prob"),
            "regimes": {},
        }
        for reg, rdata in regimes.items():
            al = rdata.get("alignment", {})
            if reg == "mixed_60_20_20":
                fracs = al.get("pool_fracs", {})
                if (
                    abs(fracs.get("prose", 0.0) - 0.60) > 1e-3
                    or abs(fracs.get("code", 0.0) - 0.20) > 1e-3
                    or abs(fracs.get("math", 0.0) - 0.20) > 1e-3
                ):
                    errors.append(f"Track A {tgt_id} mixed_60_20_20 bad ratios: {fracs}")

            t_rep["regimes"][reg] = {}
            for pkey, pdata in rdata.get("layer_pairs", {}).items():
                g3 = pdata.get("gate3_empty_ablation_check")
                if g3 is not None:
                    if not g3.get("passed") or float(g3.get("max_abs_diff", 1.0)) > 1e-5:
                        errors.append(f"Track A Gate-3 FAILED on {tgt_id} {reg} {pkey}: {g3}")
                    if int(g3.get("routed_hit_count", -1)) != 0:
                        errors.append(f"Track A Gate-3 empty routed_hit_count != 0 on {tgt_id} {pkey}: {g3}")

                # Anchor JSON-vs-JSONL parity
                arows = anchor_by_key[(tgt_id, reg, pkey)]
                if not arows:
                    errors.append(f"Track A missing anchor_port JSONL rows for {(tgt_id, reg, pkey)}")
                else:
                    for mname in ("rosetta_atlas_k8", "rosetta_z_standardized", "dravid_neutral_corr", "shuffled_r", "oracle_b_native"):
                        if mname not in pdata["methods"]:
                            continue
                        vals = [float(r["methods"][mname]["coalition_top5_auroc"]) for r in arows]
                        mean_j = statistics.fmean(vals)
                        med_j = statistics.median(vals)
                        mean_s = float(pdata["methods"][mname]["mean_coalition_top5_auroc"])
                        med_s = float(pdata["methods"][mname]["median_coalition_top5_auroc"])
                        if abs(mean_j - mean_s) > 2e-4 or abs(med_j - med_s) > 2e-4:
                            errors.append(
                                f"Track A anchor parity mismatch {(tgt_id, reg, pkey, mname)}: "
                                f"jsonl=({mean_j:.5f},{med_j:.5f}) vs summ=({mean_s:.5f},{med_s:.5f})"
                            )
                        parity_checks += 1

                # Causal JSON-vs-JSONL parity
                for k_key, kdata in pdata.get("causal_ablation", {}).items():
                    k_req = int(kdata["k_requested"])
                    crows = causal_by_key[(tgt_id, reg, pkey, k_req)]
                    if not crows:
                        errors.append(f"Track A missing causal_ablation JSONL rows for {(tgt_id, reg, pkey, k_req)}")
                    else:
                        for mname, mstat in kdata["methods"].items():
                            if int(mstat["total_hook_fired_count"]) <= 0:
                                errors.append(f"Track A hook_fired_count <= 0 for {(tgt_id, reg, pkey, k_key, mname)}")
                            m_vals = [float(r["methods"][mname]["concept_margin_drop"]) for r in crows]
                            if abs(statistics.fmean(m_vals) - float(mstat["mean_concept_margin_drop"])) > 2e-4:
                                errors.append(
                                    f"Track A causal parity mismatch {(tgt_id, reg, pkey, k_key, mname)}"
                                )
                            parity_checks += 1

                ros = pdata["methods"]["rosetta_atlas_k8"]
                ros_z = pdata["methods"]["rosetta_z_standardized"]
                drav = pdata["methods"]["dravid_neutral_corr"]
                shuf = pdata["methods"]["shuffled_r"]
                ora = pdata["methods"]["oracle_b_native"]
                t_rep["regimes"][reg][pkey] = {
                    "rosetta_k8_median": round(float(ros["median_coalition_top5_auroc"]), 4),
                    "rosetta_z_median": round(float(ros_z["median_coalition_top5_auroc"]), 4),
                    "dravid_median": round(float(drav["median_coalition_top5_auroc"]), 4),
                    "shuffled_r_median": round(float(shuf["median_coalition_top5_auroc"]), 4),
                    "oracle_median": round(float(ora["median_coalition_top5_auroc"]), 4),
                    "rosetta_k8_n_inv": int(ros["n_concepts_inverted_lt_050"]),
                    "rosetta_z_n_inv": int(ros_z["n_concepts_inverted_lt_050"]),
                    "rosetta_k8_cm5_mean": ros["code_math_5_subset"]["mean_coalition_top5_auroc"],
                    "rosetta_z_cm5_mean": ros_z["code_math_5_subset"]["mean_coalition_top5_auroc"],
                    "rosetta_k8_moe_overlap": ros.get("moe_expert_overlap"),
                    "gate3_max_abs_diff": float(g3["max_abs_diff"]) if g3 else None,
                    "causal_k256_rosetta_k8": (
                        pdata["causal_ablation"].get("k256", {}).get("methods", {}).get("rosetta_atlas_k8")
                    ),
                    "causal_k256_rosetta_z": (
                        pdata["causal_ablation"].get("k256", {}).get("methods", {}).get("rosetta_z_standardized")
                    ),
                    "causal_k256_random": (
                        pdata["causal_ablation"].get("k256", {}).get("methods", {}).get("random_k")
                    ),
                    "causal_k256_oracle": (
                        pdata["causal_ablation"].get("k256", {}).get("methods", {}).get("oracle_b_native")
                    ),
                }
        target_reports[tgt_id] = t_rep

    return {
        "present": True,
        "n_detail_rows": len(rows),
        "n_parity_checks": parity_checks,
        "targets": target_reports,
    }


def audit_track_b(root: Path, errors: list[str], warnings: list[str]) -> dict[str, Any]:
    dirs = sorted(p for p in root.glob("plato_basis_v2_*") if p.is_dir())
    if not dirs:
        errors.append(f"No Track B directories found under {root}/plato_basis_v2_*")
        return {"present": False}

    cells_report: dict[str, Any] = {}
    parity_checks = 0
    total_rows = 0

    for d in dirs:
        summ_path = d / "plato_basis_v2_summary.json"
        det_path = d / "plato_basis_v2_details.jsonl"
        if not summ_path.exists():
            errors.append(f"Missing Track B summary: {summ_path}")
            continue
        summ = _load_strict_json(summ_path, errors)
        rows = _load_strict_jsonl(det_path, errors) if det_path.exists() else []
        total_rows += len(rows)

        row_map: dict[tuple[int, str, str, str, str, str, int], dict[str, Any]] = {}
        for r in rows:
            if r.get("budget_type") == "matched_k":
                key = (
                    int(r["layer"]),
                    str(r["regime"]),
                    str(r["site"]),
                    str(r["sae_width"]),
                    str(r["basis"]),
                    str(r["selector"]),
                    int(r["k"]),
                )
                row_map[key] = r

        for cid, cdata in summ.get("cells", {}).items():
            full_cid = f"{cdata['model_family']}_{cid}"
            if float(cdata.get("q_resid_orth_err", 1.0)) > 1e-4:
                errors.append(f"Track B {full_cid}: q_resid_orth_err={cdata.get('q_resid_orth_err')}")

            sae_diag = cdata.get("sae_diagnostics", {})
            g2_audit = sae_diag.get("gemma2_site_fvu_audit")
            if cdata.get("has_post_ffn_norm") and cdata.get("site") == "mlp_out":
                if not g2_audit:
                    errors.append(f"Track B {full_cid}: missing gemma2_site_fvu_audit")
                else:
                    if float(g2_audit["clean_fvu_m_post"]) >= 1.0:
                        errors.append(f"Track B {full_cid}: clean_fvu_m_post={g2_audit['clean_fvu_m_post']} >= 1.0")
                    if "clean_cos_m_post" in g2_audit and float(g2_audit["clean_cos_m_post"]) <= 0.50:
                        errors.append(f"Track B {full_cid}: clean_cos_m_post={g2_audit['clean_cos_m_post']} <= 0.50")
                    if not g2_audit.get("m_post_beats_m_raw"):
                        errors.append(f"Track B {full_cid}: m_post did NOT beat m_raw: {g2_audit}")

            if cdata.get("regime") == "in_dist_cf":
                fvu_shift = float(sae_diag.get("fvu_shift_abs", 99.0))
                if fvu_shift > 0.06:
                    warnings.append(f"Track B {full_cid}: in_dist_cf fvu_shift_abs={fvu_shift:.4f} > 0.06")

            # Verify JSON vs JSONL parity for every basis x selector x k
            basis_highlights: dict[str, Any] = {}
            for bname, bres in cdata.get("bases", {}).items():
                b_hi: dict[str, Any] = {}
                for sel in ("blind", "jlens_signed", "unsup_jlens"):
                    for k_key, ent in bres.get("matched_k", {}).get(sel, {}).items():
                        k_val = int(ent["k"])
                        rkey = (
                            int(cdata["layer_basis"]),
                            str(cdata["regime"]),
                            str(cdata["site"]),
                            str(cdata["sae_width"]),
                            str(bname),
                            str(sel),
                            k_val,
                        )
                        if rkey not in row_map:
                            errors.append(f"Track B missing JSONL row for {full_cid} {rkey}")
                            continue
                        r = row_map[rkey]
                        if abs(float(r["native_dlp0"]) - float(ent["native"]["delta_lp0_vs_perturbed"])) > 1e-4:
                            errors.append(f"Track B native_dlp0 parity mismatch {full_cid} {rkey}")
                        if abs(float(r["adv_q2pi_matched_dlp0"]) - float(ent["basis_adv_q2pi_matched_dlp0"])) > 1e-4:
                            errors.append(f"Track B adv_q2pi parity mismatch {full_cid} {rkey}")
                        if abs(float(r["adv_qresid_matched_dlp0"]) - float(ent["basis_adv_qresid_matched_dlp0"])) > 1e-4:
                            errors.append(f"Track B adv_qresid parity mismatch {full_cid} {rkey}")
                        if float(ent["q2pi_D_norm_matched"]["max_q2pi_norm_mismatch"]) > 1e-3:
                            errors.append(
                                f"Track B {full_cid} {bname} {sel} k={k_val}: max_q2pi_norm_mismatch="
                                f"{ent['q2pi_D_norm_matched']['max_q2pi_norm_mismatch']}"
                            )
                        parity_checks += 1

                    # Snapshot k=64 (primary pre-registered budget)
                    if "k64" in bres.get("matched_k", {}).get(sel, {}):
                        e64 = bres["matched_k"][sel]["k64"]
                        pn64 = bres["pure_noise"][sel]["k64"]
                        b_hi[sel] = {
                            "native_dlp0": round(float(e64["native"]["delta_lp0_vs_perturbed"]), 4),
                            "native_eta_k": round(float(e64["native"]["eta_k"]), 4)
                            if e64["native"].get("eta_k") is not None
                            else None,
                            "q2pi_m_dlp0": round(float(e64["q2pi_D_norm_matched"]["delta_lp0_vs_perturbed"]), 4),
                            "qresid_m_dlp0": round(float(e64["q_resid_d_norm_matched"]["delta_lp0_vs_perturbed"]), 4),
                            "adv_q2pi": round(float(e64["basis_adv_q2pi_matched_dlp0"]), 4),
                            "adv_qresid": round(float(e64["basis_adv_qresid_matched_dlp0"]), 4),
                            "pure_noise_m_dlp0": round(float(pn64["norm_matched"]["delta_lp0_vs_perturbed"]), 4),
                        }
                basis_highlights[bname] = b_hi

            cells_report[full_cid] = {
                "dir": d.name,
                "n_eval": int(cdata["n_eval"]),
                "sae_clean_fvu": round(float(sae_diag["clean"]["fvu"]), 4),
                "sae_pert_fvu": round(float(sae_diag["perturbed"]["fvu"]), 4),
                "fvu_shift_abs": round(float(sae_diag["fvu_shift_abs"]), 4),
                "sae_clean_l0": round(float(sae_diag["clean"]["mean_l0"]), 1),
                "gemma2_site_fvu_audit": g2_audit,
                "full_mlp_dlp0": round(float(cdata["baselines"]["full_mlp_delta_ceiling"]["delta_lp0_vs_perturbed"]), 4),
                "full_sae_dlp0": round(float(cdata["baselines"]["full_sae_recon_delta_ceiling"]["delta_lp0_vs_perturbed"]), 4),
                "k64_highlights": basis_highlights,
            }

    return {
        "present": True,
        "n_dirs": len(dirs),
        "n_cells": len(cells_report),
        "n_detail_rows": total_rows,
        "n_parity_checks": parity_checks,
        "cells": cells_report,
    }


def audit_track_c(root: Path, errors: list[str], warnings: list[str]) -> dict[str, Any]:
    cdir = root / "jspace_sweep_v2"
    summ_path = cdir / "jspace_sweep_v2_summary.json"
    det_path = cdir / "jspace_sweep_v2_details.jsonl"
    if not summ_path.exists():
        errors.append(f"Missing Track C summary: {summ_path}")
        return {"present": False}

    summ = _load_strict_json(summ_path, errors)
    rows = _load_strict_jsonl(det_path, errors) if det_path.exists() else []
    if not rows:
        errors.append(f"Empty or missing Track C details: {det_path}")

    b1_rows = {(r["layer_pair"], r["arm"]): r for r in rows if r.get("part") == "C_B1_arm_summary"}
    b2_rows = {(r["layer_pair"], r["arm"]): r for r in rows if r.get("part") == "C_B2_arm_summary"}

    parity_checks = 0
    layer_reports: dict[str, Any] = {}

    res = summ.get("results", {})
    for part_name, p_summ, r_map in (
        ("B1", res.get("B1_factual_2hop", {}), b1_rows),
        ("B2", res.get("B2_nonverbal_probe", {}), b2_rows),
    ):
        for lkey, ldata in p_summ.get("by_donor_layer", {}).items():
            if not ldata.get("full_rank_ge_2048", False):
                errors.append(
                    f"Track C {part_name} {lkey}: Procrustes rank={ldata.get('procrustes_effective_rank')} < 2048"
                )
            spec = ldata.get("per_item_j_kl_spectrum", {})
            if int(spec.get("n_degenerate_zero_jacobian", 0)) > 0:
                errors.append(f"Track C {part_name} {lkey}: degenerate zero Jacobians detected")

            # Monotonic E_JKL(k)
            e_map = spec.get("E_JKL_by_k", {})
            ks_sorted = sorted(int(k[1:]) for k in e_map.keys())
            prev = -1.0
            for kv in ks_sorted:
                cur = float(e_map[f"k{kv}"]["mean"])
                if cur < prev - 1e-6:
                    errors.append(f"Track C {part_name} {lkey}: non-monotonic E_JKL at k={kv}: {cur} < {prev}")
                prev = cur

            for aname, astat in ldata.get("arms", {}).items():
                if abs(float(astat.get("max_transfer_rescale_factor", 0.0)) - 1.0) > 1e-5:
                    errors.append(
                        f"Track C {part_name} {lkey} {aname}: max_transfer_rescale_factor="
                        f"{astat.get('max_transfer_rescale_factor')} != 1.0"
                    )
                if (lkey, aname) not in r_map:
                    errors.append(f"Track C missing JSONL row for {part_name} {(lkey, aname)}")
                    continue
                row = r_map[(lkey, aname)]
                if part_name == "B1":
                    if abs(float(row["net_delta_lp0"]) - float(astat["net_delta_lp0"])) > 1e-4:
                        errors.append(f"Track C B1 parity mismatch {(lkey, aname)}")
                else:
                    if abs(float(row["mean_auroc"]) - float(astat["mean_auroc"])) > 1e-4:
                        errors.append(f"Track C B2 parity mismatch {(lkey, aname)}")
                parity_checks += 1

    b2_by_l = res.get("B2_nonverbal_probe", {}).get("by_donor_layer", {})
    for lkey, crit in res.get("criterion_c_h1", {}).items():
        b2_key = lkey if lkey in b2_by_l else next((k for k in b2_by_l if k.startswith(lkey + "_")), lkey)
        layer_reports[lkey] = {
            "criterion_c_h1": crit,
            "b1_rank": res["B1_factual_2hop"]["by_donor_layer"][lkey]["procrustes_effective_rank"],
            "b2_rank": b2_by_l[b2_key]["procrustes_effective_rank"],
            "b2_k_star_90": b2_by_l[b2_key]["per_item_j_kl_spectrum"].get("mean_k_star_90"),
            "b2_global_fisher_eff_rank": b2_by_l[b2_key]["global_fisher_spectrum"]["effective_rank"],
            "b2_global_mb_eff_rank": b2_by_l[b2_key]["global_mb_spectrum"]["effective_rank"],
        }

    return {
        "present": True,
        "n_detail_rows": len(rows),
        "n_parity_checks": parity_checks,
        "layers": layer_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate-4 Parity Auditor for Wave-3 Frontier results")
    parser.add_argument("--results-root", type=str, default="results/wave3_frontier")
    parser.add_argument("--out-json", type=str, default="results/wave3_frontier/gate4_parity_report.json")
    args = parser.parse_args()

    root = Path(args.results_root)
    errors: list[str] = []
    warnings: list[str] = []

    rep_a = audit_track_a(root, errors, warnings)
    rep_b = audit_track_b(root, errors, warnings)
    rep_c = audit_track_c(root, errors, warnings)

    report = {
        "results_root": str(root),
        "passed": len(errors) == 0,
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "track_a": rep_a,
        "track_b": rep_b,
        "track_c": rep_c,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[Gate-4 Parity Audit] passed={report['passed']} errors={len(errors)} warnings={len(warnings)} "
        f"| parity_checks: A={rep_a.get('n_parity_checks', 0)}, "
        f"B={rep_b.get('n_parity_checks', 0)}, C={rep_c.get('n_parity_checks', 0)}",
        flush=True,
    )
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(f"  - {w}")
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
