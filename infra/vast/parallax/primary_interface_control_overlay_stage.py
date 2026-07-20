"""Stage the exact small PG1 primary-interface source delta to versioned S3."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import atomic_json
from .pilot_overlay_stage import AWS_PROFILE, BUCKET, REGION, _object, _stage_one
from .primary_interface_control_job import SOURCE_RUN_ID
from .primary_interface_control_source_gate import (
    expected_overlay_identities,
    validate_local,
)


RECEIPT = Path(
    "studies/lineage/cross-lineage/results/readiness/"
    "parallax_pg1_primary_interface_control_overlays_s3_v1.json"
)


class PrimaryInterfaceOverlayError(RuntimeError):
    pass


def capsule_preflight(
    capsule: dict[str, Any],
    staged_root: Path,
    materialization_receipt: dict[str, Any],
    *,
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    """Validate the exact deployed overlay boundary without staging anything."""

    from .artifacts import sha256_file
    from .pg1_execution_capsule import (
        CapsuleError,
        consumer_receipt,
        runtime_sha256,
        validate_consumer,
        validate_staged_root,
    )

    validate_consumer(capsule, "overlay_stage", Path(__file__))
    staged_root = validate_staged_root(
        staged_root, allow_parameterized_fixture=allow_parameterized_fixture
    )
    contract = capsule["contract"]
    expected_status = (
        "GREEN_PARAMETERIZED_SOURCE_FIXTURE_V3"
        if allow_parameterized_fixture
        else "GREEN_EXACT_REMOTE_MATERIALIZATION_V3"
    )
    expected_truth = "NOT_CLAIMED" if allow_parameterized_fixture else "EXACT_REMOTE_REHEARSAL"
    overlay_paths = {
        row["path"]
        for row in contract["artifacts"].values()
        if row["origin"] == "exact_overlay"
    }
    mechanical_override_paths = sorted(contract["mechanical_overrides"])
    if materialization_receipt != {
        "status": expected_status,
        "scope": (
            "PARAMETERIZED_TRACKED_SOURCE_ONLY"
            if allow_parameterized_fixture
            else "EXACT_DEPLOYMENT_BUNDLE_PLUS_OVERLAYS_AND_NATIVE_V3_WIRING"
        ),
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_root": str(staged_root),
        "bundle_receipt_sha256": contract["materialization"]["bundle_receipt_sha256"],
        "overlay_receipt_sha256": contract["materialization"]["overlay_receipt_sha256"],
        "overlay_paths": sorted(overlay_paths),
        "mechanical_override_paths": mechanical_override_paths,
        "native_runtime_sha256": contract["runtime_wiring"],
        "archive_truth": expected_truth,
        "confirmation_items_read": 0,
        "claims_written": 0,
        "h100_authority": False,
    }:
        raise CapsuleError("overlay stage rejected wrong materialization receipt")
    verified = 0
    for label, row in contract["artifacts"].items():
        relative = Path(row["path"])
        if "data" in relative.parts:
            continue
        target = staged_root / relative
        expected_sha = runtime_sha256(contract, row["path"], row["sha256"])
        if not target.is_file() or sha256_file(target) != expected_sha:
            raise CapsuleError(f"overlay stage rejected wrong staged artifact: {label}")
        verified += 1
    for path, row in contract["mechanical_overrides"].items():
        target = staged_root / path
        if not target.is_file() or sha256_file(target) != row["runtime_sha256"]:
            raise CapsuleError(f"overlay stage rejected wrong mechanical override: {path}")
    for path, expected_sha in contract["runtime_wiring"].items():
        target = staged_root / path
        if not target.is_file() or sha256_file(target) != expected_sha:
            raise CapsuleError(f"overlay stage rejected wrong native runtime source: {path}")
    return consumer_receipt(
        capsule,
        "overlay_stage",
        {
            "materialization_status": expected_status,
            "archive_truth": expected_truth,
            "non_data_artifacts_verified": verified,
            "overlay_paths_verified": len(overlay_paths),
            "mechanical_overrides_verified": len(mechanical_override_paths),
            "native_runtime_sources_verified": len(contract["runtime_wiring"]),
        },
    )


def run(root: Path) -> dict[str, Any]:
    root = root.resolve()
    source = validate_local(root)
    contract_path = root / (
        "studies/lineage/cross-lineage/config/"
        "parallax_training_interface_control_source_contract_pg1_primary_v1.json"
    )
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    identities = expected_overlay_identities(root, contract)
    rows = [_object(root, Path(path)) for path in sorted(identities)]
    observed = {str(row["path"]): str(row["sha256"]) for row in rows}
    if observed != identities or len({str(row["key"]) for row in rows}) != len(rows):
        raise PrimaryInterfaceOverlayError("primary overlay identity set is not exact and unique")
    staged = [_stage_one(root, row) for row in rows]
    receipt = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_PG1_PRIMARY_INTERFACE_OVERLAYS_S3",
        "scope": "EXACT_SMALL_TEXT_OVERLAYS_NO_VAST_GPU_MODEL_OR_DATA",
        "run_id": SOURCE_RUN_ID,
        "lineage": "pg1_pi",
        "role": "primary_within_lineage_discovery_independent_of_supporting_pg2",
        "source_gate": source,
        "aws_profile": AWS_PROFILE,
        "region": REGION,
        "bucket": BUCKET,
        "objects": staged,
        "total_bytes": sum(int(row["bytes"]) for row in staged),
        "object_count": len(staged),
        "credentials_or_signed_urls_persisted": False,
        "vast_resources_created": 0,
        "vast_persistent_volumes_created": 0,
        "gpu_seconds": 0,
        "paid_compute_authorization": False,
    }
    output = root / RECEIPT
    if output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))

        def normalized(value: dict[str, Any]) -> dict[str, Any]:
            clean = {key: row for key, row in value.items() if key != "created_utc"}
            clean["objects"] = [
                {key: item for key, item in row.items() if key != "reused_exact_existing_version"}
                for row in value["objects"]
            ]
            return clean

        if normalized(prior) != normalized(receipt):
            raise PrimaryInterfaceOverlayError("existing primary overlay receipt disagrees with S3")
        return prior
    atomic_json(output, receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule-preflight", action="store_true")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--staged-root", type=Path)
    parser.add_argument("--materialization-receipt", type=Path)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.capsule_preflight:
        if args.capsule is None or args.staged_root is None or args.materialization_receipt is None:
            raise PrimaryInterfaceOverlayError("capsule preflight arguments are incomplete")
        from .pg1_execution_capsule import load_capsule

        receipt = capsule_preflight(
            load_capsule(args.capsule),
            args.staged_root,
            json.loads(args.materialization_receipt.read_text(encoding="utf-8")),
        )
        print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
        return 0
    if args.root is None:
        raise PrimaryInterfaceOverlayError("root is required outside capsule preflight")
    result = run(args.root)
    print(json.dumps({"status": result["status"], "objects": result["object_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
