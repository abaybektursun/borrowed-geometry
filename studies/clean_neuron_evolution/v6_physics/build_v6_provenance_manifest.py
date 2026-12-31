"""Build the V6 execution provenance manifest dynamically from git, scripts, and result artifacts.

Writes `studies/clean_neuron_evolution/results/v6/v6_execution_provenance_manifest.json`
containing:
  1. Repository git HEAD commit, branch, and dirty state.
  2. SHA-256, byte size, and git blob SHA of all V6 Python scripts under `v6_physics/`.
  3. SHA-256, byte size, and recursive NaN/Inf audit of all 4 final unified V6 JSONs + Exp3 `.npz`:
       - `v6_exp1_e3_dose_and_controls.json` (also checks `exp1/` subdir)
       - `v6_exp2_olmo2_replication_and_capability.json`
       - `v6_exp3_directional_curvature_and_fisher.json`
       - `v6_exp3_neuron_fisher_arrays.npz`
       - `v6_exp4_e1_intervention_identification.json`
     Explicitly documents and white-lists the 14 mathematically expected `df=0` NaNs on
     `K=1` `unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match.one_draw_t_test`
     in `Exp2` (`stage1a` and `stage1b`), while flagging any unexpected NaN/Inf loudly.
  4. Extracted GPU hardware metadata (including per-lineage GPU shards for Exp3) and
     dependency/run fingerprints from every present V6 artifact.

Usage:
  PYTHONPATH=. .venv/bin/python studies/clean_neuron_evolution/v6_physics/build_v6_provenance_manifest.py --allow-missing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_ROOT = Path(__file__).resolve().parents[1]
V6_SCRIPTS_DIR = STUDY_ROOT / "v6_physics"
V6_RESULTS_DIR = STUDY_ROOT / "results" / "v6"
DEFAULT_OUT_PATH = V6_RESULTS_DIR / "v6_execution_provenance_manifest.json"


# Expected K=1 df=0 NaN paths in Exp2 (`unfiltered__rotated_zone1_global_z1match` uses K=1 rotation,
# so `df = K - 1 = 0` in the 1-draw Student-t exchangeability test).
EXPECTED_EXP2_DF0_NAN_SUBSTR = (
    "paired_comparisons.unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match.one_draw_t_test."
)
EXPECTED_EXP2_DF0_NAN_FIELDS = {
    "t_stat_raw",
    "t_crit_raw_05",
    "t_stat_studentized",
    "t_crit_studentized_05",
    "p_val_two_sided",
    "one_draw_ci95_pp[0]",
    "one_draw_ci95_pp[1]",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_git(args: Sequence[str]) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def get_git_state() -> dict[str, Any]:
    head = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status_raw = _run_git(["status", "--porcelain"])
    dirty_files = [line for line in (status_raw or "").splitlines() if line.strip()]
    return {
        "git_head_commit": head,
        "git_branch": branch,
        "git_dirty": bool(len(dirty_files) > 0),
        "n_dirty_paths": len(dirty_files),
    }


def git_blob_sha(rel_path: str) -> str | None:
    return _run_git(["hash-object", rel_path])


def find_nonfinite_json(obj: Any, path: str = "") -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            out.append({"path": path, "value": repr(obj)})
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            out.extend(find_nonfinite_json(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(find_nonfinite_json(v, f"{path}[{i}]"))
    return out


def is_expected_exp2_df0_nan(artifact_key: str, item: dict[str, str]) -> bool:
    if artifact_key != "v6_exp2_olmo2_replication_and_capability.json":
        return False
    p = item["path"]
    if item["value"].lower() != "nan":
        return False
    if EXPECTED_EXP2_DF0_NAN_SUBSTR not in p:
        return False
    suffix = p.split(EXPECTED_EXP2_DF0_NAN_SUBSTR, 1)[1]
    return suffix in EXPECTED_EXP2_DF0_NAN_FIELDS


def audit_npz(path: Path) -> dict[str, Any]:
    nonfinite_arrays: list[dict[str, Any]] = []
    total_elements = 0
    with np.load(path) as data:
        keys = list(data.files)
        for k in keys:
            arr = data[k]
            total_elements += int(arr.size)
            if np.issubdtype(arr.dtype, np.floating):
                n_nan = int(np.isnan(arr).sum())
                n_inf = int(np.isinf(arr).sum())
                if n_nan > 0 or n_inf > 0:
                    nonfinite_arrays.append({
                        "array_key": k,
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                        "n_nan": n_nan,
                        "n_inf": n_inf,
                    })
    return {
        "n_arrays": len(keys),
        "total_elements": total_elements,
        "unexpected_nonfinite_count": len(nonfinite_arrays),
        "expected_nonfinite_count": 0,
        "nonfinite_arrays": nonfinite_arrays,
        "audit_passed": len(nonfinite_arrays) == 0,
    }


def extract_fingerprints_and_hardware(artifact_key: str, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fingerprints: dict[str, Any] = {}
    hardware: dict[str, Any] = {}

    # Top-level fingerprints
    for k in ("run_fingerprint", "run_fingerprint_full", "fingerprint_details"):
        if k in payload:
            fingerprints[k] = payload[k]

    # Top-level provenance
    if isinstance(payload.get("provenance"), dict):
        hardware["top_level_provenance"] = payload["provenance"]

    # Exp2 stage-level fingerprints
    if isinstance(payload.get("stages"), dict):
        stage_fps = {}
        for sk, sv in payload["stages"].items():
            if isinstance(sv, dict) and ("run_fingerprint" in sv or "run_fingerprint_full" in sv):
                stage_fps[sk] = {
                    "run_fingerprint": sv.get("run_fingerprint"),
                    "run_fingerprint_full": sv.get("run_fingerprint_full"),
                }
        if stage_fps:
            fingerprints["stages"] = stage_fps

    # Exp3 stage-level fingerprints + per-lineage GPU shard provenance
    if artifact_key == "v6_exp3_directional_curvature_and_fisher.json":
        exp3_fps = {}
        for sk in (
            "stage0_summary",
            "stage1_directional_curvature",
            "stage2_diagonal_fisher",
            "stage3_spectral_and_subspace",
        ):
            sv = payload.get(sk)
            if isinstance(sv, dict) and "run_fingerprints_by_lineage" in sv:
                exp3_fps[sk] = sv["run_fingerprints_by_lineage"]
        if exp3_fps:
            fingerprints["stages_by_lineage"] = exp3_fps

        lineage_hw = {}
        for lin in ("olmo2", "olmo3"):
            lp = V6_RESULTS_DIR / f"v6_exp3_directional_curvature_and_fisher_{lin}.json"
            if lp.exists():
                ld = json.loads(lp.read_text(encoding="utf-8"))
                lineage_hw[lin] = {
                    "source_file": str(lp.relative_to(REPO_ROOT)),
                    "sha256": sha256_file(lp),
                    "provenance": ld.get("provenance"),
                }
        if lineage_hw:
            hardware["lineage_gpu_provenance"] = lineage_hw

    # Exp4 per-module / per-checkpoint fingerprints, GPU hardware, and script hashes
    if artifact_key == "v6_exp4_e1_intervention_identification.json":
        exp4_fps: dict[str, Any] = {}
        exp4_hw: dict[str, Any] = {}
        for mod_name, md in (payload.get("modules") or {}).items():
            mod_fps: dict[str, Any] = {}
            mod_hw: dict[str, Any] = {}
            for ck, cd in (md.get("by_checkpoint") or {}).items():
                dep = cd.get("dependency_hashes") or {}
                entry_sha = next(
                    (v for k, v in dep.items() if k.startswith("v6_exp4_e1_intervention_identification.py::")),
                    dep.get("entry_script_sha256"),
                )
                mod_fps[ck] = {
                    "run_fingerprint": cd.get("run_fingerprint"),
                    "run_fingerprint_full": cd.get("run_fingerprint_full"),
                    "entry_script_sha256": entry_sha,
                }
                pb = cd.get("precision_backend") or {}
                hfp = cd.get("hf_provenance") or {}
                mod_hw[ck] = {
                    "device_name": pb.get("device_name"),
                    "torch_version": pb.get("torch_version"),
                    "allow_tf32_matmul": pb.get("allow_tf32_matmul"),
                    "hf_commit": hfp.get("resolved_commit_sha") or hfp.get("resolved_commit_hash"),
                }
            if mod_fps:
                exp4_fps[mod_name] = mod_fps
            if mod_hw:
                exp4_hw[mod_name] = mod_hw
        if exp4_fps:
            fingerprints["exp4_modules_by_checkpoint"] = exp4_fps
        if exp4_hw:
            hardware["exp4_gpu_by_checkpoint"] = exp4_hw

    return fingerprints, hardware


def resolve_artifact_path(candidates: Sequence[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def build_manifest(allow_missing: bool = False, fail_on_unexpected_nonfinite: bool = True) -> dict[str, Any]:
    git_state = get_git_state()

    # 1. Hash all V6 Python scripts
    script_names = [
        "v6_common.py",
        "v6_exp1_e3_dose_and_controls.py",
        "v6_exp2_olmo2_replication_and_capability.py",
        "v6_exp3_directional_curvature_and_fisher.py",
        "v6_exp4_e1_intervention_identification.py",
        "audit_exp2_stage2a_parser.py",
        "plot_paper_a.py",
        "plot_paper_b.py",
        "build_v6_provenance_manifest.py",
    ]
    scripts_manifest: dict[str, Any] = {}
    for name in script_names:
        sp = V6_SCRIPTS_DIR / name
        rel = str(sp.relative_to(REPO_ROOT))
        if sp.exists():
            scripts_manifest[rel] = {
                "exists": True,
                "bytes": int(sp.stat().st_size),
                "sha256": sha256_file(sp),
                "git_blob_sha": git_blob_sha(rel),
            }
        else:
            scripts_manifest[rel] = {"exists": False}

    # 2. Audit all 4 final unified V6 JSONs + Exp3 .npz
    artifact_specs = [
        (
            "v6_exp1_e3_dose_and_controls.json",
            "json",
            [
                V6_RESULTS_DIR / "v6_exp1_e3_dose_and_controls.json",
                V6_RESULTS_DIR / "exp1" / "v6_exp1_e3_dose_and_controls.json",
            ],
        ),
        (
            "v6_exp2_olmo2_replication_and_capability.json",
            "json",
            [V6_RESULTS_DIR / "v6_exp2_olmo2_replication_and_capability.json"],
        ),
        (
            "v6_exp2_stage2a_format_audit.json",
            "json",
            [V6_RESULTS_DIR / "v6_exp2_stage2a_format_audit.json"],
        ),
        (
            "v6_exp3_directional_curvature_and_fisher.json",
            "json",
            [V6_RESULTS_DIR / "v6_exp3_directional_curvature_and_fisher.json"],
        ),
        (
            "v6_exp3_neuron_fisher_arrays.npz",
            "npz",
            [V6_RESULTS_DIR / "v6_exp3_neuron_fisher_arrays.npz"],
        ),
        (
            "v6_exp4_e1_intervention_identification.json",
            "json",
            [V6_RESULTS_DIR / "v6_exp4_e1_intervention_identification.json"],
        ),
    ]

    artifacts_manifest: dict[str, Any] = {}
    gpu_hardware_summary: dict[str, Any] = {}
    dependency_fingerprints: dict[str, Any] = {}
    missing_artifacts: list[str] = []
    unexpected_nonfinite_artifacts: list[str] = []

    for key, kind, candidates in artifact_specs:
        path = resolve_artifact_path(candidates)
        if path is None:
            missing_artifacts.append(key)
            artifacts_manifest[key] = {
                "status": "missing_pending_completion",
                "expected_paths": [str(c.relative_to(REPO_ROOT)) for c in candidates],
            }
            continue

        rel = str(path.relative_to(REPO_ROOT))
        entry: dict[str, Any] = {
            "status": "present",
            "path": rel,
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }

        if kind == "json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            all_nf = find_nonfinite_json(payload)
            expected_nf = [it for it in all_nf if is_expected_exp2_df0_nan(key, it)]
            unexpected_nf = [it for it in all_nf if not is_expected_exp2_df0_nan(key, it)]
            entry["nonfinite_audit"] = {
                "total_nonfinite_count": len(all_nf),
                "expected_nonfinite_count": len(expected_nf),
                "unexpected_nonfinite_count": len(unexpected_nf),
                "audit_passed": len(unexpected_nf) == 0,
                "expected_nonfinite_rationale": (
                    "K=1 unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match.one_draw_t_test "
                    "has df = K - 1 = 0 in stage1a and stage1b, producing 14 mathematically expected NaNs."
                    if expected_nf
                    else None
                ),
                "expected_nonfinite_paths": [it["path"] for it in expected_nf],
                "unexpected_nonfinite_items": unexpected_nf[:50],
            }
            if unexpected_nf:
                unexpected_nonfinite_artifacts.append(key)

            fps, hw = extract_fingerprints_and_hardware(key, payload)
            if fps:
                dependency_fingerprints[key] = fps
            if hw:
                gpu_hardware_summary[key] = hw
        elif kind == "npz":
            npz_audit = audit_npz(path)
            entry["nonfinite_audit"] = npz_audit
            if not npz_audit["audit_passed"]:
                unexpected_nonfinite_artifacts.append(key)

        artifacts_manifest[key] = entry

    if missing_artifacts and not allow_missing:
        raise FileNotFoundError(
            f"Missing required V6 final artifacts (rerun with --allow-missing if still running): "
            f"{missing_artifacts}"
        )
    if unexpected_nonfinite_artifacts and fail_on_unexpected_nonfinite:
        raise ValueError(
            f"Unexpected NaN/Inf detected in V6 artifacts: {unexpected_nonfinite_artifacts}"
        )

    # 3. Hash manuscripts & all 8 publication figures (PNG + PDF)
    deliverable_paths = [
        STUDY_ROOT / "PAPER_A_POSTTRAINING_GEOMETRY_AND_TRANSPLANTS.md",
        STUDY_ROOT / "PAPER_B_NEURON_ABLATION_MEASUREMENT_VALIDITY.md",
        STUDY_ROOT / "V5_LAWS_OF_NEURON_EVOLUTION.md",
        STUDY_ROOT / "tests" / "test_v6_papers_parity.py",
    ]
    for stem in ("paper_a_fig1", "paper_a_fig2", "paper_a_fig3", "paper_a_fig4",
                 "paper_b_fig1", "paper_b_fig2", "paper_b_fig3", "paper_b_fig4"):
        deliverable_paths.append(STUDY_ROOT / "figures" / f"{stem}.png")
        deliverable_paths.append(STUDY_ROOT / "figures" / f"{stem}.pdf")

    deliverables_manifest: dict[str, Any] = {}
    for dp in deliverable_paths:
        rel = str(dp.relative_to(REPO_ROOT))
        if dp.exists():
            deliverables_manifest[rel] = {
                "exists": True,
                "bytes": int(dp.stat().st_size),
                "sha256": sha256_file(dp),
            }
        else:
            deliverables_manifest[rel] = {"exists": False}

    return {
        "manifest_version": "v6_execution_provenance_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "complete": len(missing_artifacts) == 0,
        "missing_artifacts": missing_artifacts,
        "unexpected_nonfinite_artifacts": unexpected_nonfinite_artifacts,
        "repository_git_state": git_state,
        "nonfinite_policy_note": (
            "All V6 JSONs and Exp3 .npz arrays are audited recursively for NaN/Inf. "
            "In v6_exp2_olmo2_replication_and_capability.json, the 14 NaNs on K=1 "
            "unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match.one_draw_t_test "
            "(stage1a & stage1b) are mathematically expected (df = K - 1 = 0) and explicitly documented."
        ),
        "v6_scripts": scripts_manifest,
        "v6_manuscripts_and_figures": deliverables_manifest,
        "v6_result_artifacts": artifacts_manifest,
        "gpu_hardware_metadata": gpu_hardware_summary,
        "dependency_fingerprints": dependency_fingerprints,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build V6 execution provenance manifest (git HEAD, script/artifact SHA-256, NaN/Inf audit, GPU metadata, dependency fingerprints)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help=f"Output manifest JSON path (default: {DEFAULT_OUT_PATH}).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow missing V6 artifacts that are still running on GPU, recording them as pending.",
    )
    args = parser.parse_args(argv)

    manifest = build_manifest(allow_missing=args.allow_missing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)

    present = [k for k, v in manifest["v6_result_artifacts"].items() if v.get("status") == "present"]
    pending = manifest["missing_artifacts"]
    print(f"Wrote V6 provenance manifest -> {args.out}")
    print(f"  git HEAD: {manifest['repository_git_state']['git_head_commit']} (dirty={manifest['repository_git_state']['git_dirty']})")
    print(f"  scripts hashed: {sum(1 for v in manifest['v6_scripts'].values() if v.get('exists'))}/{len(manifest['v6_scripts'])}")
    print(f"  artifacts present ({len(present)}): {present}")
    if pending:
        print(f"  artifacts pending ({len(pending)}): {pending}")
    for k in present:
        nf = manifest["v6_result_artifacts"][k]["nonfinite_audit"]
        print(
            f"  audit {k}: expected_nf={nf['expected_nonfinite_count']}, "
            f"unexpected_nf={nf['unexpected_nonfinite_count']}, passed={nf['audit_passed']}"
        )


if __name__ == "__main__":
    main()
