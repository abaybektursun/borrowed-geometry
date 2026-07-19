"""Independently audit the pi0 P2 image-stage receipt and exact S3 metadata."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROFILE = "fuelos"
REGION = "us-east-1"
BUCKET = "pg-lineage-769063704696"
RUN_ID = "parallax-pi0-p2-text-image-s3-stage-v1"
PREFIX = f"parallax/cloud-builder/{RUN_ID}"
SEMANTIC_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pi0_p2_text_discovery_manifest_v1.json"
)
SPEC_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pi0_p2_text_image_s3_stage_v1.json"
)
FREEZE_PATH = Path("studies/lineage/cross-lineage/config/parallax_execution_freeze_v133.json")
STATUS_PATH = Path(
    "studies/lineage/cross-lineage/results/parallax_pi0_p2_text_image_s3_stage_v1/STATUS.json"
)
WORKER_PATH = Path(
    "studies/lineage/cross-lineage/results/parallax_pi0_p2_text_image_s3_stage_v1/worker-receipt.json"
)
EXPECTED_HASHES = {
    SEMANTIC_PATH: "ec7125ca69fdb3e478ee198a74d5690099fdfec0d0d5f6c8993cb3f3053e6287",
    SPEC_PATH: "13b3210ebe80467e17e0271b7c157073c2d1947b1decaeb81e9f148569b95d62",
    FREEZE_PATH: "a6b6bd2808532fc07f79b3b94c885cebd3c39b9ccb42dbee07bbba5c526dee46",
    STATUS_PATH: "85ce2d3ea0336a0e4b270e336fe7b0aff660280cef44859fdb25fcc1c0583cc5",
    WORKER_PATH: "fa1f83bbbbe10682af13857d49dde2e4a1ae5b8cb59baa6dc08ae6165ef8ca0c",
}


class AuditError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_bound(root: Path, relative: Path) -> dict[str, Any]:
    path = root / relative
    if not path.is_file() or _sha256(path) != EXPECTED_HASHES[relative]:
        raise AuditError(f"bound input mismatch: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def _aws_json(*arguments: str) -> Any:
    result = subprocess.run(
        ["aws", *arguments, "--profile", PROFILE, "--region", REGION, "--output", "json"],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise AuditError(f"AWS metadata call failed: {(result.stderr or result.stdout)[-1000:]}")
    return json.loads(result.stdout or "null")


def _valid_hex(value: Any, length: int = 64) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def _head_exact(row: dict[str, Any], expected_metadata: dict[str, str]) -> dict[str, Any]:
    head = _aws_json(
        "s3api",
        "head-object",
        "--bucket",
        BUCKET,
        "--key",
        row["key"],
        "--version-id",
        row["version_id"],
        "--checksum-mode",
        "ENABLED",
    )
    expected_checksum = base64.b64encode(bytes.fromhex(row["sha256"])).decode("ascii")
    metadata = head.get("Metadata", {}) if isinstance(head, dict) else {}
    if (
        head.get("ContentLength") != row["bytes"]
        or head.get("ChecksumSHA256") != expected_checksum
        or head.get("ServerSideEncryption") != "AES256"
        or any(metadata.get(key) != value for key, value in expected_metadata.items())
    ):
        raise AuditError(f"exact S3 metadata mismatch: {row['key']}")
    return {
        "key": row["key"],
        "version_id": row["version_id"],
        "bytes": row["bytes"],
        "sha256": row["sha256"],
        "checksum_sha256_base64": expected_checksum,
        "server_side_encryption": "AES256",
        "metadata_exact": True,
        "body_read_by_independent_auditor": False,
    }


def _account_zero() -> dict[str, Any]:
    instances = _aws_json(
        "ec2",
        "describe-instances",
        "--filters",
        "Name=tag:Project,Values=parallax",
        "Name=instance-state-name,Values=pending,running,stopping,stopped",
        "--query",
        "Reservations[].Instances[].{id:InstanceId,state:State.Name}",
    )
    schedules = _aws_json(
        "scheduler",
        "list-schedules",
        "--name-prefix",
        "parallax",
        "--query",
        "Schedules[].{name:Name,state:State}",
    )
    if instances or schedules:
        raise AuditError("PARALLAX AWS account is not zero")
    return {"PARALLAX_AWS_instances": instances, "PARALLAX_AWS_schedules": schedules}


def audit(root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise AuditError(f"refusing to overwrite audit output: {output}")
    semantic = _read_bound(root, SEMANTIC_PATH)
    spec = _read_bound(root, SPEC_PATH)
    freeze = _read_bound(root, FREEZE_PATH)
    status = _read_bound(root, STATUS_PATH)
    worker = _read_bound(root, WORKER_PATH)
    if (
        semantic.get("status")
        != "GREEN_P2_TEXT_SELECTION_FROZEN_EXACT_CLOUD_IMAGE_VERSIONS_PENDING"
        or spec.get("run_id") != RUN_ID
        or freeze.get("status")
        != "FROZEN_POST_PI0_P2_TEXT_IMAGE_STAGE_PACKAGING_MISMATCH_ALL_PAID_ACTION_OFF"
        or status.get("status") != "GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3"
        or status.get("exit_code") != 0
        or worker.get("status") != "GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3"
    ):
        raise AuditError("bound state identities are inconsistent")

    expected_dependencies = {row["dependency_id"]: row for row in spec["dependencies"]}
    dependency_rows = worker.get("dependencies", [])
    observed_dependencies = {row.get("dependency_id"): row for row in dependency_rows}
    if len(observed_dependencies) != 3 or set(observed_dependencies) != set(expected_dependencies):
        raise AuditError("dependency receipt set mismatch")
    durable_dependencies = []
    for identity, expected in expected_dependencies.items():
        row = observed_dependencies[identity]
        if (
            row.get("url") != expected["url"]
            or row.get("path") != expected["path"]
            or row.get("bytes") != expected["bytes"]
            or row.get("integrity_kind") != expected["integrity_kind"]
            or row.get("source_integrity") != expected["integrity"]
            or not _valid_hex(row.get("sha256"))
            or row.get("readback_sha256") != row.get("sha256")
            or row.get("exact_version_full_body_readback") is not True
        ):
            raise AuditError(f"dependency receipt integrity mismatch: {identity}")
        if expected["integrity_kind"] == "sha256" and row["sha256"] != expected["integrity"]:
            raise AuditError(f"dependency source SHA mismatch: {identity}")
        durable_dependencies.append(
            _head_exact(
                row,
                {
                    "sha256": row["sha256"],
                    "integrity-kind": row["integrity_kind"],
                    "source-integrity": row["source_integrity"],
                },
            )
        )

    expected_images = {row["item_id"]: row for row in spec["selected_items"]}
    semantic_images = {row["item_id"]: row for row in semantic["items"]}
    image_rows = worker.get("images", [])
    observed_images = {row.get("item_id"): row for row in image_rows}
    if (
        len(observed_images) != 10
        or set(observed_images) != set(expected_images)
        or set(observed_images) != set(semantic_images)
    ):
        raise AuditError("image receipt set mismatch")
    comparisons = []
    durable_images = []
    for identity, expected in expected_images.items():
        row = observed_images[identity]
        semantic_row = semantic_images[identity]
        source = semantic_row["source_identity"]
        if (
            row.get("target") != expected["target"]
            or row.get("target") != semantic_row["target"]
            or row.get("source_index") != expected["source_index"]
            or row.get("source_index") != source["source_index"]
            or not _valid_hex(row.get("sha256"))
            or not _valid_hex(row.get("raw_28x28_sha256"))
            or not _valid_hex(row.get("decoded_RGB_sha256"))
            or row.get("readback_sha256") != row.get("sha256")
            or row.get("readback_decoded_RGB_sha256") != row.get("decoded_RGB_sha256")
            or row.get("pillow_version") != "12.1.1"
            or row.get("exact_version_full_body_readback") is not True
        ):
            raise AuditError(f"image receipt identity/readback mismatch: {identity}")
        byte_exact = row["bytes"] == expected["manifest_image_bytes"]
        sha_exact = row["sha256"] == expected["manifest_image_sha256"]
        comparisons.append(
            {
                "item_id": identity,
                "target": row["target"],
                "source_index": row["source_index"],
                "historical_manifest_bytes": expected["manifest_image_bytes"],
                "Linux_candidate_bytes": row["bytes"],
                "byte_difference": row["bytes"] - expected["manifest_image_bytes"],
                "historical_manifest_sha256": expected["manifest_image_sha256"],
                "Linux_candidate_sha256": row["sha256"],
                "PNG_bytes_exact": byte_exact,
                "PNG_sha256_exact": sha_exact,
                "raw_28x28_sha256": row["raw_28x28_sha256"],
                "decoded_RGB_sha256": row["decoded_RGB_sha256"],
                "decoded_RGB_self_readback_exact": True,
                "decoded_RGB_independent_equivalence_to_historical_manifest_proven": False,
            }
        )
        durable_images.append(
            _head_exact(
                row,
                {
                    "sha256": row["sha256"],
                    "item-id": row["item_id"],
                    "source-index": str(row["source_index"]),
                    "decoded-rgb-sha256": row["decoded_RGB_sha256"],
                },
            )
        )

    if any(row["PNG_bytes_exact"] or row["PNG_sha256_exact"] for row in comparisons):
        raise AuditError("observed mismatch pattern differs from frozen post-run boundary")
    if (
        worker.get("dependency_count") != 3
        or worker.get("dependency_bytes") != 33_492_935
        or worker.get("dependency_exact_version_readback_bytes") != 33_492_935
        or worker.get("image_count") != 10
        or worker.get("image_bytes") != sum(row["Linux_candidate_bytes"] for row in comparisons)
        or worker.get("image_exact_version_readback_bytes") != worker.get("image_bytes")
        or worker.get("confirmation_items_read") != 0
        or worker.get("model_body_bytes") != 0
        or worker.get("model_loads") != 0
        or worker.get("simulator_starts") != 0
        or worker.get("gpu_work") != 0
        or worker.get("laptop_dependency_or_image_bytes") != 0
        or worker.get("automatic_retry") is not False
    ):
        raise AuditError("worker aggregate or firewall counters mismatch")

    versions = _aws_json(
        "s3api", "list-object-versions", "--bucket", BUCKET, "--prefix", f"{PREFIX}/"
    )
    delete_markers = versions.get("DeleteMarkers", []) if isinstance(versions, dict) else []
    multipart = _aws_json(
        "s3api", "list-multipart-uploads", "--bucket", BUCKET, "--prefix", f"{PREFIX}/"
    )
    if delete_markers or multipart.get("Uploads"):
        raise AuditError("delete markers or incomplete multipart uploads remain")
    account = _account_zero()
    packet = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RED_REGISTERED_PNG_BYTES_GREEN_DURABLE_LINUX_CANDIDATE_PIXEL_EQUIVALENCE_UNPROVEN",
        "run_id": RUN_ID,
        "inputs": {
            str(path): {"sha256": expected}
            for path, expected in EXPECTED_HASHES.items()
        },
        "registered_gate": {
            "PNG_byte_exact_matches": sum(row["PNG_bytes_exact"] for row in comparisons),
            "PNG_sha256_exact_matches": sum(row["PNG_sha256_exact"] for row in comparisons),
            "historical_manifest_total_bytes": sum(
                row["historical_manifest_bytes"] for row in comparisons
            ),
            "Linux_candidate_total_bytes": sum(row["Linux_candidate_bytes"] for row in comparisons),
            "difference_bytes": sum(row["byte_difference"] for row in comparisons),
            "verdict": "RED_PRE_REGISTERED_PNG_BYTE_IDENTITY_GATE",
        },
        "comparisons": comparisons,
        "durable_dependencies": durable_dependencies,
        "durable_images": durable_images,
        "controller_exact_version_HEAD_count": len(durable_dependencies) + len(durable_images),
        "delete_markers": len(delete_markers),
        "incomplete_multipart_uploads": len(multipart.get("Uploads", [])),
        "account_after": account,
        "firewall": {
            "independent_body_bytes_read": 0,
            "laptop_dependency_or_image_body_bytes": 0,
            "confirmation_items_read": 0,
            "model_body_bytes": 0,
            "model_loads": 0,
            "simulator_starts": 0,
            "GPU_operations": 0,
            "paid_action": False,
            "automatic_retry": False,
        },
        "claim_boundary": (
            "ORIGINAL_EXACT_PNG_CLAIM_RED_DURABLE_LINUX_CANDIDATE_METADATA_GREEN_"
            "DECODED_PIXEL_EQUIVALENCE_REQUIRES_SEPARATELY_FROZEN_CLOUD_BODY_AUDIT"
        ),
        "next_required": (
            "freeze_an_independent_nonproducing_cloud_audit_of_the_exact_dependency_and_image_"
            "versions_before_any_packaging_amendment_or_endpoint_use"
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return packet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    packet = audit(args.root.resolve(), args.output.resolve())
    print(json.dumps({"status": packet["status"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
