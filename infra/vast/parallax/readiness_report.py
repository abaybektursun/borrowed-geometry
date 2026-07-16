"""Recompute the local PARALLAX H100 GO/NO_GO readiness state."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .artifacts import atomic_json, sha256_file
from .image_smoke import expected_versions
from .launch_packet import LaunchPacketError, validate_launch_packet


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _json_or_none(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def build_report(root: Path) -> dict[str, Any]:
    cross = root / "studies/lineage/cross-lineage"
    spec = cross / "research/2026-07-15_parallax_spec.md"
    matrix_path = cross / "config/parallax_matrix.yaml"
    packet_template = cross / "config/parallax_launch_packet.template.yaml"
    dockerfile = root / "infra/vast/parallax/Dockerfile"
    lock = root / "infra/vast/parallax/requirements.lock"
    market_path = cross / "results/readiness/vast_market_2026-07-15.json"
    genealogy_path = cross / "results/readiness/genealogy_config_2026-07-15.json"
    storage_path = cross / "results/readiness/storage_rehearsal_2026-07-15.json"
    image_gpu_path = cross / "results/readiness/image_h100_smoke_2026-07-15.json"
    freeze_path = cross / "config/parallax_design_freeze_v1.json"

    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    matrix_text = matrix_path.read_text(encoding="utf-8")
    market = _json_or_none(market_path)
    genealogy = _json_or_none(genealogy_path)
    storage = _json_or_none(storage_path)
    image_gpu = _json_or_none(image_gpu_path)
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, green: bool, evidence: Any, detail: str) -> None:
        checks[name] = {
            "status": "GREEN" if green else "RED",
            "evidence": evidence,
            "detail": detail,
        }

    branch = _git(root, "branch", "--show-current")
    worktree_list = _git(root, "worktree", "list", "--porcelain")
    check(
        "isolated_worktree",
        branch == "science/parallax" and str(root.resolve()) in worktree_list,
        {"branch": branch, "root": str(root.resolve())},
        "PARALLAX must remain isolated from all active lineage worktrees.",
    )
    check(
        "design_files_present",
        all(path.is_file() for path in (spec, matrix_path, packet_template)),
        {
            "spec_sha256": sha256_file(spec),
            "matrix_sha256": sha256_file(matrix_path),
            "launch_template_sha256": sha256_file(packet_template),
        },
        "All design and refusal artifacts exist and are content-addressed.",
    )
    check(
        "checkpoint_revisions_pinned",
        "RESOLVE_AT" not in matrix_text,
        str(genealogy_path.relative_to(root)),
        "Every referenced checkpoint must be a full commit SHA before weights download.",
    )
    genealogy_green = bool(
        genealogy and genealogy.get("verdict") == "GREEN_CONFIG_ONLY_WEIGHTS_UNPROVEN"
    )
    check(
        "weight_free_genealogy",
        genealogy_green,
        str(genealogy_path.relative_to(root)),
        "Both SigLIP+Gemma fusion shells and the declared pi backbone pass config-only checks; ancestry remains scoped as unproven.",
    )

    try:
        validate_launch_packet(packet_template, repo_root=root, verify_evidence=False)
        template_refuses = False
    except LaunchPacketError:
        template_refuses = True
    check(
        "launch_template_refuses",
        template_refuses,
        str(packet_template.relative_to(root)),
        "The distributed template must never authorize compute.",
    )

    docker_text = dockerfile.read_text(encoding="utf-8")
    digest_match = re.search(r"FROM\s+\S+@sha256:[0-9a-f]{64}", docker_text)
    versions = expected_versions(lock)
    check(
        "immutable_image_recipe",
        digest_match is not None and all(versions.values()),
        {
            "dockerfile_sha256": sha256_file(dockerfile),
            "requirements_sha256": sha256_file(lock),
            "top_level_pin_count": len(versions),
        },
        "The PARALLAX-only base is digest-pinned and all top-level dependencies are exact.",
    )
    check(
        "h100_image_smoke",
        bool(image_gpu and image_gpu.get("status") == "GREEN"),
        str(image_gpu_path.relative_to(root)),
        "Requires the built image on the actual selected H100; CPU resolution is not enough.",
    )

    market_green = bool(
        market
        and market.get("selected_h100")
        and market.get("selected_volume_bundle")
        and market.get("mutation") == "none_read_only"
    )
    check(
        "live_vast_market",
        market_green,
        str(market_path.relative_to(root)),
        "A current all-region H100 and an accessible persistent-volume bundle are visible; both must be re-queried at creation.",
    )
    check(
        "durable_store_rehearsal",
        bool(
            storage
            and storage.get("status") == "GREEN"
            and storage.get("cleanup_status") == "GREEN"
            and storage.get("attach_cycles") == 2
        ),
        str(storage_path.relative_to(root)),
        "A disposable volume must survive destroy/re-attach with exact bytes and leave no paid resources.",
    )

    tasks_dir = cross / "config/tasks"
    data_dir = cross / "config/data"
    materialized_content = _json_or_none(cross / "data/parallax_tasks_v1/manifests/content.json")
    task_bank_audit = _json_or_none(cross / "data/parallax_tasks_v1/manifests/audit.json")
    check(
        "task_and_data_manifests",
        tasks_dir.is_dir()
        and data_dir.is_dir()
        and any(tasks_dir.glob("*.yaml"))
        and any(data_dir.glob("*.yaml"))
        and bool(materialized_content and materialized_content.get("status") == "GREEN_MATERIALIZED")
        and bool(task_bank_audit and task_bank_audit.get("status") == "GREEN"),
        {
            "tasks": str(tasks_dir.relative_to(root)),
            "data": str(data_dir.relative_to(root)),
            "content_manifest": "studies/lineage/cross-lineage/data/parallax_tasks_v1/manifests/content.json",
            "confound_audit": "studies/lineage/cross-lineage/data/parallax_tasks_v1/manifests/audit.json",
        },
        "Frozen task/data manifests must be materialized and pass split, balance, target, and contamination audits.",
    )
    check(
        "design_frozen",
        matrix.get("status") == "frozen",
        {"matrix_status": matrix.get("status"), "required_tag": "parallax-design-v1"},
        "Freeze only after all offline confound and mechanics gates are green.",
    )
    freeze = _json_or_none(freeze_path)
    freeze_errors: list[str] = []
    if freeze is None:
        freeze_errors.append("freeze manifest missing")
    else:
        for name, row in freeze.get("artifacts", {}).items():
            path = root / row["path"]
            if not path.is_file():
                freeze_errors.append(f"{name}: missing {row['path']}")
            elif sha256_file(path) != row["sha256"]:
                freeze_errors.append(f"{name}: SHA mismatch")
    check(
        "design_freeze_hashes",
        not freeze_errors,
        {"manifest": str(freeze_path.relative_to(root)), "errors": freeze_errors},
        "Every frozen scientific and execution artifact must still match its registered bytes.",
    )

    red = [name for name, row in checks.items() if row["status"] != "GREEN"]
    if not red:
        decision = "GO_TRUTH_SPRINT_FIRST_6H"
    elif red == ["h100_image_smoke"]:
        decision = "GO_H100_PREFLIGHT_ONLY"
    else:
        decision = "NO_GO_H100"
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "program": "parallax",
        "decision": decision,
        "red_checks": red,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.root.resolve())
    atomic_json(args.output, report)
    print(json.dumps({"output": str(args.output), "decision": report["decision"], "red_checks": report["red_checks"]}))
    return 0 if report["decision"].startswith("GO") else 2


if __name__ == "__main__":
    raise SystemExit(main())
