"""Run the one-shot, non-producing pi0 text-image pixel audit on bounded AWS CPU."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from infra.aws_parallax import pg2_model_stage_launch as lifecycle


PROFILE = "fuelos"
REGION = "us-east-1"
BUCKET = "pg-lineage-769063704696"
RUN_ID = "parallax-pi0-p2-text-image-pixel-audit-v1"
SOURCE_RUN_ID = "parallax-pi0-p2-text-image-s3-stage-v1"
SOURCE_PREFIX = f"parallax/cloud-builder/{SOURCE_RUN_ID}"
STAGE_PREFIX = f"parallax/cloud-builder/{RUN_ID}"
SPEC_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pi0_p2_text_image_pixel_audit_v1.json"
)
USER_DATA_PATH = Path("infra/aws_parallax/pi0_text_image_pixel_audit_user_data.sh")
LAUNCHER_PATH = Path("infra/aws_parallax/pi0_text_image_pixel_audit_launch.py")
SEMANTIC_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pi0_p2_text_discovery_manifest_v1.json"
)
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
INSTANCE_ROLE = "parallax-cloud-builder-role"
INSTANCE_POLICY = "parallax-cloud-builder"

StageError = lifecycle.StageError
_sha256 = lifecycle._sha256
_atomic_json = lifecycle._atomic_json
_bound = lifecycle._bound


@contextmanager
def _lifecycle_profile() -> Iterator[None]:
    replacements = {
        "RUN_ID": RUN_ID,
        "SPEC_PATH": SPEC_PATH,
        "USER_DATA_PATH": USER_DATA_PATH,
        "SCHEDULE_NAME": SCHEDULE_NAME,
        "STAGE_PREFIX": STAGE_PREFIX,
    }
    previous = {name: getattr(lifecycle, name) for name in replacements}
    for name, value in replacements.items():
        setattr(lifecycle, name, value)
    try:
        yield
    finally:
        for name, value in previous.items():
            setattr(lifecycle, name, value)


def _valid_hex(value: Any, length: int = 64) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_inputs(root: Path, spec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    receipt_path = _bound(root, spec["bound_artifacts"]["first_worker_receipt"], "first_worker_receipt")
    semantic_path = _bound(root, spec["bound_artifacts"]["semantic_manifest"], "semantic_manifest")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    if (
        receipt.get("status") != "GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3"
        or receipt.get("dependency_count") != 3
        or receipt.get("dependency_bytes") != 33_492_935
        or receipt.get("dependency_exact_version_readback_bytes") != 33_492_935
        or receipt.get("image_count") != 10
        or receipt.get("image_bytes") != 128_190
        or receipt.get("image_exact_version_readback_bytes") != 128_190
        or semantic.get("status")
        != "GREEN_P2_TEXT_SELECTION_FROZEN_EXACT_CLOUD_IMAGE_VERSIONS_PENDING"
    ):
        raise StageError("pixel-audit source receipts are not the frozen 3+10 input set")

    expected_dependencies = {
        "fashion_train_images_idx_gz": {
            "path": "train-images-idx3-ubyte.gz",
            "bytes": 26_421_880,
            "sha256": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
            "integrity_kind": "md5",
            "source_integrity": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        },
        "fashion_train_labels_idx_gz": {
            "path": "train-labels-idx1-ubyte.gz",
            "bytes": 29_515,
            "sha256": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
            "integrity_kind": "md5",
            "source_integrity": "25c81989df183df01b3e8a0aad5dffbe",
        },
        "pillow_12_1_1_cp312_linux_x86_64": {
            "path": "pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "bytes": 7_041_540,
            "sha256": "7aac39bcf8d4770d089588a2e1dd111cbaa42df5a94be3114222057d68336bd0",
            "integrity_kind": "sha256",
            "source_integrity": "7aac39bcf8d4770d089588a2e1dd111cbaa42df5a94be3114222057d68336bd0",
        },
    }
    dependency_rows = receipt.get("dependencies")
    if not isinstance(dependency_rows, list):
        raise StageError("pixel-audit source dependency rows are absent")
    observed_dependencies = {row.get("dependency_id"): row for row in dependency_rows}
    if len(observed_dependencies) != 3 or set(observed_dependencies) != set(expected_dependencies):
        raise StageError("pixel-audit source dependency identities changed or duplicate")
    dependencies = []
    for identity in sorted(expected_dependencies):
        expected = expected_dependencies[identity]
        row = observed_dependencies[identity]
        key = f"{SOURCE_PREFIX}/dependencies/{identity}/{expected['path']}"
        if (
            row.get("path") != expected["path"]
            or row.get("key") != key
            or row.get("bytes") != expected["bytes"]
            or row.get("sha256") != expected["sha256"]
            or row.get("integrity_kind") != expected["integrity_kind"]
            or row.get("source_integrity") != expected["source_integrity"]
            or not isinstance(row.get("version_id"), str)
            or not row["version_id"]
            or row.get("server_side_encryption") != "AES256"
            or row.get("exact_version_full_body_readback") is not True
            or row.get("readback_sha256") != expected["sha256"]
        ):
            raise StageError(f"pixel-audit exact dependency input changed: {identity}")
        dependencies.append(dict(row))

    semantic_rows = {row["item_id"]: row for row in semantic.get("items", [])}
    image_rows = receipt.get("images")
    if not isinstance(image_rows, list):
        raise StageError("pixel-audit source candidate rows are absent")
    observed_images = {row.get("item_id"): row for row in image_rows}
    if (
        len(observed_images) != 10
        or len(semantic_rows) != 10
        or set(observed_images) != set(semantic_rows)
    ):
        raise StageError("pixel-audit candidate and semantic identities changed or duplicate")
    images = []
    for identity in sorted(semantic_rows):
        row = observed_images[identity]
        semantic_row = semantic_rows[identity]
        source = semantic_row.get("source_identity", {})
        if (
            row.get("target") != semantic_row.get("target")
            or row.get("source_index") != source.get("source_index")
            or row.get("key") != f"{SOURCE_PREFIX}/images/{identity}.png"
            or not isinstance(row.get("version_id"), str)
            or not row["version_id"]
            or not isinstance(row.get("bytes"), int)
            or row["bytes"] <= 0
            or not _valid_hex(row.get("sha256"))
            or not _valid_hex(row.get("raw_28x28_sha256"))
            or not _valid_hex(row.get("decoded_RGB_sha256"))
            or row.get("pillow_version") != "12.1.1"
            or row.get("server_side_encryption") != "AES256"
            or row.get("exact_version_full_body_readback") is not True
            or row.get("readback_sha256") != row.get("sha256")
            or row.get("readback_decoded_RGB_sha256") != row.get("decoded_RGB_sha256")
            or row.get("sha256") == semantic_row.get("manifest_image_sha256")
            or row.get("bytes") == semantic_row.get("manifest_image_bytes")
        ):
            raise StageError(f"pixel-audit exact candidate input changed: {identity}")
        images.append(dict(row))
    if sum(row["bytes"] for row in images) != 128_190:
        raise StageError("pixel-audit candidate byte aggregate changed")
    for field in (
        "confirmation_items_read",
        "model_body_bytes",
        "model_loads",
        "simulator_starts",
        "gpu_work",
        "laptop_dependency_or_image_bytes",
    ):
        if receipt.get(field) != 0:
            raise StageError(f"source receipt firewall failed: {field}")
    if receipt.get("automatic_retry") is not False:
        raise StageError("source receipt permitted automatic retry")
    return dependencies, images


def validate_spec(root: Path, spec_path: Path) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if (
        spec.get("status") != "FROZEN_BEFORE_AWS_CPU_REHEARSAL"
        or spec.get("run_id") != RUN_ID
        or spec.get("scope")
        != "independent_nonproducing_pixel_audit_of_exact_durable_Linux_candidate_versions"
        or spec.get("claim_boundary")
        != "RUNTIME_IMAGE_PACKAGING_ADJUDICATION_ONLY_NO_MODEL_ENDPOINT_SIMULATOR_GPU_TRAINING_CONFIRMATION_OR_SCIENCE_RESULT"
    ):
        raise StageError("pixel-audit identity changed")
    if spec.get("input_envelope") != {
        "provider": "amazon_s3",
        "region": REGION,
        "bucket": BUCKET,
        "source_run_id": SOURCE_RUN_ID,
        "exact_dependency_versions": 3,
        "exact_candidate_image_versions": 10,
        "exact_total_versions": 13,
        "dependency_bytes": 33_492_935,
        "candidate_image_bytes": 128_190,
        "total_body_bytes": 33_621_125,
        "Fashion_MNIST_source_split": "train",
        "maximum_decompressed_source_index": 488,
        "Fashion_MNIST_test_or_confirmation_source_versions": 0,
        "public_network_dataset_wheel_or_candidate_body_requests": 0,
    }:
        raise StageError("pixel-audit exact input envelope changed")
    if spec.get("audit_contract") != {
        "implementation_independent_of_producer_and_first_controller": True,
        "exact_version_size_SHA256_encryption_check_before_use": True,
        "Pillow_install": "exact_recovered_12.1.1_cp312_wheel_no_index_no_dependencies",
        "semantic_item_ID_recomputation": True,
        "source_label_and_index_recomputation": True,
        "raw_28x28_SHA256_recomputation": True,
        "transform": "L_to_RGB_then_224x224_Pillow_Image_Resampling_BICUBIC",
        "reconstructed_decoded_RGB_SHA256_recomputation": True,
        "candidate_PNG_decoded_RGB_SHA256_recomputation": True,
        "first_worker_hash_comparison": True,
        "new_or_rewritten_image_object_count": 0,
        "green_requires_all_ten_exact": True,
    }:
        raise StageError("pixel-audit reconstruction contract changed")
    if spec.get("destination") != {
        "provider": "amazon_s3",
        "aws_profile_control_plane": PROFILE,
        "region": REGION,
        "bucket": BUCKET,
        "private": True,
        "versioning_required": True,
        "server_side_encryption": "AES256",
        "full_object_SHA256_service_checksum_required": True,
        "durable_run_prefix": f"{STAGE_PREFIX}/",
        "result_key": f"{STAGE_PREFIX}/pixel-audit-receipt.json",
        "exact_result_version_readback_required": True,
    }:
        raise StageError("pixel-audit destination changed")
    if spec.get("compute") != {
        "provider": "aws_ec2",
        "gpu": False,
        "instance_type": "t3a.small",
        "market": "spot",
        "availability_zone": "us-east-1f",
        "subnet_id": "subnet-0f8f8a2f0d08df4b5",
        "ami": "ami-0fd6240f599091088",
        "root_disk_gb": 8,
        "root_disk_type": "gp3",
        "root_disk_encrypted": True,
        "root_disk_delete_on_termination": True,
        "instance_initiated_shutdown_behavior": "terminate",
        "os_shutdown_minutes": 10,
        "independent_reaper_minutes": 15,
        "automatic_retry": False,
    }:
        raise StageError("pixel-audit compute contract changed")
    if spec.get("cost_gate") != {
        "maximum_spot_USD_per_hour": 0.012,
        "maximum_reaper_lifetime_minutes": 15,
        "maximum_compute_USD": 0.003,
        "maximum_root_EBS_USD": 0.001,
        "maximum_one_shot_infrastructure_USD": 0.01,
        "automatic_paid_retry": False,
    }:
        raise StageError("pixel-audit cost gate changed")
    if spec.get("identity_and_access") != {
        "instance_profile": "parallax-cloud-builder-profile",
        "instance_role": INSTANCE_ROLE,
        "existing_inline_policy": INSTANCE_POLICY,
        "exact_object_resource": f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*",
        "temporary_credential": False,
        "policy_mutation": False,
    }:
        raise StageError("pixel-audit identity/access contract changed")
    if spec.get("authorizations") != {
        "paid_action": False,
        "AWS_CPU_create": False,
        "Vast_create": False,
        "H100": False,
        "exact_thirteen_S3_body_reads": False,
        "new_image_write": False,
        "confirmation_items_read": False,
        "model_body_read": False,
        "model_load": False,
        "simulator_start": False,
        "training": False,
        "automatic_retry": False,
    }:
        raise StageError("pixel-audit spec must not authorize paid or scientific work")
    if spec.get("stop_on") != [
        "any_input_version_size_SHA256_encryption_or_metadata_mismatch",
        "any_semantic_item_ID_target_label_or_source_index_mismatch",
        "any_raw_28x28_SHA256_mismatch",
        "any_reconstructed_candidate_or_first_worker_decoded_RGB_SHA256_mismatch",
        "any_Fashion_MNIST_test_or_confirmation_source_request",
        "any_new_or_rewritten_image_object",
        "any_model_simulator_GPU_training_or_endpoint_operation",
        "any_result_durability_or_exact_version_readback_failure",
        "reaper_not_armed_before_release",
        "any_nonzero_cloud_account_after_cleanup",
        "any_request_for_retry",
    ]:
        raise StageError("pixel-audit stop rules changed")
    if spec.get("forbidden") != [
        "laptop_dependency_dataset_or_image_body_bytes",
        "public_network_dataset_wheel_or_candidate_body_request",
        "Fashion_MNIST_test_or_confirmation_source",
        "new_image_materialization_or_upload",
        "model_or_checkpoint_read",
        "model_load_simulator_start_rollout_training_or_endpoint_evaluation",
        "Vast_instance_volume_or_H100_creation",
        "Docker_or_local_VM",
        "automatic_paid_retry",
    ]:
        raise StageError("pixel-audit firewall changed")
    for label, row in spec.get("bound_artifacts", {}).items():
        _bound(root, row, label)
    _load_inputs(root, spec)
    return spec


def _role_compatibility() -> dict[str, Any]:
    response = lifecycle._aws_json(
        "iam", "get-role-policy", "--role-name", INSTANCE_ROLE, "--policy-name", INSTANCE_POLICY
    )
    document = response.get("PolicyDocument") if isinstance(response, dict) else None
    statements = document.get("Statement") if isinstance(document, dict) else None
    if not isinstance(statements, list):
        raise StageError("pixel-audit worker inline policy is absent")
    object_arn = f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*"
    bucket_arn = f"arn:aws:s3:::{BUCKET}"
    object_green = False
    list_green = False
    for statement in statements:
        if not isinstance(statement, dict) or statement.get("Effect") != "Allow":
            continue
        actions = statement.get("Action", [])
        actions = [actions] if isinstance(actions, str) else actions
        if statement.get("Resource") == object_arn and {
            "s3:GetObject",
            "s3:GetObjectVersion",
            "s3:PutObject",
        }.issubset(set(actions)):
            object_green = True
        prefixes = statement.get("Condition", {}).get("StringLike", {}).get("s3:prefix")
        prefixes = [prefixes] if isinstance(prefixes, str) else prefixes
        if (
            statement.get("Resource") == bucket_arn
            and "s3:ListBucket" in actions
            and isinstance(prefixes, list)
            and "parallax/cloud-builder/*" in prefixes
        ):
            list_green = True
    if not object_green or not list_green:
        raise StageError("worker role cannot use the exact pixel-audit S3 resources")
    return {
        "role": INSTANCE_ROLE,
        "inline_policy": INSTANCE_POLICY,
        "exact_object_resource": object_arn,
        "exact_list_prefix": "parallax/cloud-builder/*",
        "compatible": True,
        "policy_mutation": False,
    }


def _spot_price(spec: dict[str, Any]) -> float:
    response = lifecycle._aws_json(
        "ec2",
        "describe-spot-price-history",
        "--instance-types",
        spec["compute"]["instance_type"],
        "--availability-zone",
        spec["compute"]["availability_zone"],
        "--product-descriptions",
        "Linux/UNIX",
        "--max-results",
        "1",
    )
    rows = response.get("SpotPriceHistory", []) if isinstance(response, dict) else []
    if len(rows) != 1:
        raise StageError("live pixel-audit CPU spot price is unavailable")
    price = float(rows[0]["SpotPrice"])
    if price > spec["cost_gate"]["maximum_spot_USD_per_hour"]:
        raise StageError("live CPU spot price exceeds the frozen pixel-audit ceiling")
    return price


def _metadata(row: dict[str, Any]) -> dict[str, str]:
    if "dependency_id" in row:
        return {
            "sha256": row["sha256"],
            "integrity-kind": row["integrity_kind"],
            "source-integrity": row["source_integrity"],
        }
    return {
        "sha256": row["sha256"],
        "item-id": row["item_id"],
        "source-index": str(row["source_index"]),
        "decoded-rgb-sha256": row["decoded_RGB_sha256"],
    }


def _head_exact_input(row: dict[str, Any]) -> dict[str, Any]:
    head = lifecycle._aws_json(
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
        or any(metadata.get(key) != value for key, value in _metadata(row).items())
    ):
        raise StageError(f"pixel-audit exact input HEAD failed: {row['key']}")
    return {
        "key": row["key"],
        "version_id": row["version_id"],
        "bytes": row["bytes"],
        "sha256": row["sha256"],
        "checksum_sha256_base64": expected_checksum,
        "server_side_encryption": "AES256",
        "metadata_exact": True,
        "body_read": False,
    }


def _head_all_inputs(
    dependencies: list[dict[str, Any]], images: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = [_head_exact_input(row) for row in [*dependencies, *images]]
    if len(rows) != 13 or sum(row["bytes"] for row in rows) != 33_621_125:
        raise StageError("pixel-audit exact input HEAD aggregate changed")
    return rows


def _require_prefix_never_used() -> None:
    with _lifecycle_profile():
        lifecycle._require_stage_prefix_never_used()


def _control_payload(
    dependencies: list[dict[str, Any]], images: list[dict[str, Any]]
) -> bytes:
    dependency_rows = [
        {
            "n": row["dependency_id"],
            "v": row["version_id"],
            "b": row["bytes"],
            "s": row["sha256"],
            "p": row["path"],
        }
        for row in dependencies
    ]
    image_rows = [
        {
            "j": row["item_id"],
            "t": row["target"],
            "x": row["source_index"],
            "v": row["version_id"],
            "b": row["bytes"],
            "s": row["sha256"],
            "r": row["raw_28x28_sha256"],
            "q": row["decoded_RGB_sha256"],
        }
        for row in images
    ]
    return json.dumps(
        {"run_id": RUN_ID, "d": dependency_rows, "i": image_rows}, separators=(",", ":")
    ).encode("utf-8")


def _render_user_data(
    root: Path, dependencies: list[dict[str, Any]], images: list[dict[str, Any]]
) -> str:
    payload = base64.b64encode(
        gzip.compress(_control_payload(dependencies, images), compresslevel=9, mtime=0)
    ).decode("ascii")
    text = (root / USER_DATA_PATH).read_text(encoding="utf-8")
    text = text.replace("__RUN_ID__", RUN_ID).replace("__CONTROL_B64__", payload)
    lowered = text.lower()
    if (
        "__RUN_ID__" in text
        or "__CONTROL_B64__" in text
        or "authorization:" in lowered
        or "bearer " in lowered
        or "hf_token" in lowered
    ):
        raise StageError("rendered pixel-audit user data is unresolved or credential-bearing")
    if len(text.encode("utf-8")) >= 16_000:
        raise StageError("rendered pixel-audit user data lacks safe EC2 size margin")
    return text


def no_create(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise StageError(f"refusing to overwrite no-create receipt: {output}")
    spec = validate_spec(root, spec_path)
    dependencies, images = _load_inputs(root, spec)
    state = lifecycle._account_state()
    lifecycle._require_zero(state)
    s3 = lifecycle._require_s3_safety()
    role = _role_compatibility()
    price = _spot_price(spec)
    _require_prefix_never_used()
    heads = _head_all_inputs(dependencies, images)
    rendered = _render_user_data(root, dependencies, images)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        handle.write(rendered)
        user_data = Path(handle.name)
    try:
        syntax = lifecycle._run(["bash", "-n", str(user_data)]).returncode == 0
        with _lifecycle_profile():
            lifecycle._dry_run_instance(spec, user_data)
    finally:
        user_data.unlink(missing_ok=True)
    packet = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_PI0_TEXT_IMAGE_PIXEL_AUDIT_NO_CREATE",
        "run_id": RUN_ID,
        "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
        "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(root / LAUNCHER_PATH)},
        "user_data": {
            "path": str(USER_DATA_PATH),
            "sha256": _sha256(root / USER_DATA_PATH),
            "rendered_bytes": len(rendered.encode("utf-8")),
            "EC2_raw_user_data_limit_bytes": 16_384,
            "safe_margin_bytes": 16_384 - len(rendered.encode("utf-8")),
            "control_payload_sha256": hashlib.sha256(
                _control_payload(dependencies, images)
            ).hexdigest(),
            "bash_syntax_green": syntax,
        },
        "exact_input_HEADs": heads,
        "exact_input_HEAD_count": len(heads),
        "exact_input_HEAD_bytes": sum(row["bytes"] for row in heads),
        "input_body_bytes_read": 0,
        "destination_prefix_history": 0,
        "s3_safety": s3,
        "worker_role": role,
        "live_spot_USD_per_hour": price,
        "spot_ceiling_USD_per_hour": spec["cost_gate"]["maximum_spot_USD_per_hour"],
        "AWS_EC2_dry_run": "GREEN_DRY_RUN_OPERATION",
        "account_before": state,
        "mutation": {
            "AWS_instances_created": 0,
            "AWS_schedules_created": 0,
            "IAM_or_SSM_mutations": 0,
            "S3_objects_written": 0,
            "dependency_or_image_bytes_downloaded_to_laptop": 0,
            "dependency_or_image_body_bytes_read": 0,
            "Vast_instances_created": 0,
            "Vast_volumes_created": 0,
            "GPU_operations": 0,
        },
        "paid_authorization": False,
        "claim_boundary": spec["claim_boundary"],
    }
    _atomic_json(output, packet)
    return packet


def _validate_freeze(root: Path, spec_path: Path, freeze_path: Path) -> dict[str, Any]:
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    expected_authorization = {
        "paid_action": True,
        "AWS_CPU_create": True,
        "Vast_create": False,
        "H100": False,
        "exact_thirteen_S3_body_reads": True,
        "new_image_write": False,
        "confirmation_items_read": False,
        "model_body_read": False,
        "model_load": False,
        "simulator_start": False,
        "training": False,
        "automatic_retry": False,
    }
    if (
        freeze.get("status") != "FROZEN_ONE_SHOT_PI0_TEXT_IMAGE_PIXEL_AUDIT_AWS_CPU"
        or freeze.get("run_id") != RUN_ID
        or freeze.get("authorization") != expected_authorization
        or freeze.get("spec", {}).get("sha256") != _sha256(spec_path)
        or freeze.get("launcher", {}).get("sha256") != _sha256(root / LAUNCHER_PATH)
        or freeze.get("user_data", {}).get("sha256") != _sha256(root / USER_DATA_PATH)
    ):
        raise StageError("exact one-shot pixel-audit freeze is absent")
    for label, expected_status in (
        ("no_create", "GREEN_PI0_TEXT_IMAGE_PIXEL_AUDIT_NO_CREATE"),
        ("planted_tests", "GREEN_PI0_TEXT_IMAGE_PIXEL_AUDIT_PLANTED_TESTS"),
    ):
        path = _bound(root, freeze[label], label)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("status") != expected_status or packet.get("paid_authorization") not in {
            False,
            None,
        }:
            raise StageError(f"bound {label} is not an inert green receipt")
    predecessor = _bound(root, freeze["predecessor_freeze"], "predecessor_freeze")
    predecessor_packet = json.loads(predecessor.read_text(encoding="utf-8"))
    if (
        predecessor_packet.get("status")
        != "FROZEN_POST_PI0_P2_TEXT_IMAGE_STAGE_PACKAGING_MISMATCH_ALL_PAID_ACTION_OFF"
        or predecessor_packet.get("authorization", {}).get("paid_action") is not False
    ):
        raise StageError("pixel-audit predecessor is not the frozen paid-off boundary")
    return freeze


def _validate_worker(worker: dict[str, Any], images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expected = {row["item_id"]: row for row in images}
    observed_rows = worker.get("items")
    if not isinstance(observed_rows, list):
        raise StageError("pixel-audit worker lacks item rows")
    observed = {row.get("item_id"): row for row in observed_rows}
    if len(observed) != 10 or set(observed) != set(expected):
        raise StageError("pixel-audit worker item set changed or duplicate")
    for identity, source in expected.items():
        row = observed[identity]
        if (
            row.get("target") != source["target"]
            or row.get("source_index") != source["source_index"]
            or row.get("key") != source["key"]
            or row.get("version_id") != source["version_id"]
            or row.get("PNG_bytes") != source["bytes"]
            or row.get("PNG_sha256") != source["sha256"]
            or row.get("semantic_item_ID_exact") is not True
            or row.get("raw_28x28_SHA256") != source["raw_28x28_sha256"]
            or row.get("raw_matches_first_worker") is not True
            or row.get("reconstructed_decoded_RGB_SHA256")
            != source["decoded_RGB_sha256"]
            or row.get("candidate_decoded_RGB_SHA256") != source["decoded_RGB_sha256"]
            or row.get("first_worker_decoded_RGB_SHA256") != source["decoded_RGB_sha256"]
            or row.get("reconstructed_candidate_first_worker_decoded_RGB_exact") is not True
        ):
            raise StageError(f"pixel-audit worker comparison failed: {identity}")
    if (
        worker.get("status") != "GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT"
        or worker.get("run_id") != RUN_ID
        or worker.get("pillow_version") != "12.1.1"
        or worker.get("exact_input_versions_read") != 13
        or worker.get("exact_input_body_bytes") != 33_621_125
        or worker.get("semantic_item_IDs_exact") != 10
        or worker.get("raw_28x28_hashes_exact") != 10
        or worker.get("decoded_RGB_hashes_exact") != 10
        or worker.get("new_or_rewritten_image_objects") != 0
        or worker.get("public_network_dataset_wheel_or_candidate_body_requests") != 0
        or worker.get("Fashion_MNIST_test_or_confirmation_source_reads") != 0
        or worker.get("confirmation_items_read") != 0
        or worker.get("model_body_bytes") != 0
        or worker.get("model_loads") != 0
        or worker.get("simulator_starts") != 0
        or worker.get("gpu_work") != 0
        or worker.get("laptop_body_bytes") != 0
        or worker.get("automatic_retry") is not False
    ):
        raise StageError("pixel-audit worker aggregate or firewall failed")
    return observed_rows


def _head_result(key: str, version_id: str, nbytes: int, sha256: str) -> dict[str, Any]:
    head = lifecycle._aws_json(
        "s3api",
        "head-object",
        "--bucket",
        BUCKET,
        "--key",
        key,
        "--version-id",
        version_id,
        "--checksum-mode",
        "ENABLED",
    )
    expected_checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
    metadata = head.get("Metadata", {}) if isinstance(head, dict) else {}
    if (
        head.get("ContentLength") != nbytes
        or head.get("ChecksumSHA256") != expected_checksum
        or head.get("ServerSideEncryption") != "AES256"
        or metadata.get("sha256") != sha256
        or metadata.get("run-id") != RUN_ID
    ):
        raise StageError("pixel-audit immutable result HEAD failed")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": nbytes,
        "sha256": sha256,
        "checksum_sha256_base64": expected_checksum,
        "server_side_encryption": "AES256",
        "metadata_exact": True,
    }


def _download_exact_small(key: str, version_id: str, output: Path, maximum_bytes: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lifecycle._aws(
        "s3api",
        "get-object",
        "--bucket",
        BUCKET,
        "--key",
        key,
        "--version-id",
        version_id,
        "--checksum-mode",
        "ENABLED",
        str(output),
    )
    if output.stat().st_size > maximum_bytes:
        output.unlink(missing_ok=True)
        raise StageError("pixel-audit small-result download exceeded its bound")


def _cleanup_control() -> None:
    lifecycle._aws("scheduler", "delete-schedule", "--name", SCHEDULE_NAME, check=False)


def launch(root: Path, spec_path: Path, freeze_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise StageError(f"refusing to overwrite pixel-audit output: {output_dir}")
    spec = validate_spec(root, spec_path)
    dependencies, images = _load_inputs(root, spec)
    _validate_freeze(root, spec_path, freeze_path)
    lifecycle._require_zero(lifecycle._account_state())
    lifecycle._require_s3_safety()
    _role_compatibility()
    price = _spot_price(spec)
    _require_prefix_never_used()
    _head_all_inputs(dependencies, images)

    instance_id: str | None = None
    worker_instance_id: str | None = None
    reaper_deadline: str | None = None
    durable_status_seen_utc: str | None = None
    started = time.monotonic()
    output_dir.mkdir(parents=True)
    try:
        rendered = _render_user_data(root, dependencies, images)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(rendered)
            user_data = Path(handle.name)
        try:
            with _lifecycle_profile():
                instance_id = lifecycle._create_instance(spec, user_data)
        finally:
            user_data.unlink(missing_ok=True)
        worker_instance_id = instance_id
        with _lifecycle_profile():
            reaper_deadline = lifecycle._arm_reaper(
                instance_id, spec["compute"]["independent_reaper_minutes"]
            )
        lifecycle._put_json_object(
            f"{STAGE_PREFIX}/RELEASE.json",
            {
                "schema_version": 1,
                "run_id": RUN_ID,
                "instance_id": instance_id,
                "reaper_armed": True,
                "reaper_deadline_utc": reaper_deadline,
                "automatic_retry": False,
            },
        )
        with _lifecycle_profile():
            status = lifecycle._wait_status(instance_id, timeout_seconds=900)
        durable_status_seen_utc = datetime.now(timezone.utc).isoformat()

        lifecycle._terminate(instance_id)
        instance_id = None

        with _lifecycle_profile():
            lifecycle._download_small(f"{STAGE_PREFIX}/STATUS.json", output_dir / "STATUS.json")
        result_key = status.get("result_key")
        result_version = status.get("result_version_id")
        result_bytes = status.get("result_bytes")
        result_sha = status.get("result_sha256")
        if (
            status.get("status") != "GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT"
            or status.get("exit_code") != 0
            or result_key != f"{STAGE_PREFIX}/pixel-audit-receipt.json"
            or not isinstance(result_version, str)
            or not result_version
            or not isinstance(result_bytes, int)
            or not 0 < result_bytes <= 100_000
            or not _valid_hex(result_sha)
            or status.get("exact_input_versions_read") != 13
            or status.get("exact_input_body_bytes") != 33_621_125
            or status.get("result_exact_version_readback") is not True
            or status.get("new_or_rewritten_image_objects") != 0
            or status.get("confirmation_items_read") != 0
            or status.get("model_loads") != 0
            or status.get("simulator_starts") != 0
            or status.get("gpu_work") != 0
            or status.get("laptop_body_bytes") != 0
        ):
            raise StageError("AWS pixel-audit worker terminal status is not green")
        durable_result = _head_result(result_key, result_version, result_bytes, result_sha)
        _download_exact_small(
            result_key, result_version, output_dir / "worker-receipt.json", maximum_bytes=100_000
        )
        if _sha256(output_dir / "worker-receipt.json") != result_sha:
            raise StageError("downloaded exact pixel-audit result SHA changed")
        with _lifecycle_profile():
            lifecycle._download_small(f"{STAGE_PREFIX}/job.log", output_dir / "job.log")
        worker = json.loads((output_dir / "worker-receipt.json").read_text(encoding="utf-8"))
        items = _validate_worker(worker, images)
        packet = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "GREEN_LINUX_RUNTIME_PACKAGE_PIXEL_EXACT",
            "run_id": RUN_ID,
            "instance_id": worker_instance_id,
            "provider": "aws_ec2_spot_CPU",
            "instance_type": spec["compute"]["instance_type"],
            "live_spot_USD_per_hour": price,
            "reaper_armed_before_release": True,
            "reaper_deadline_utc": reaper_deadline,
            "durable_status_seen_utc": durable_status_seen_utc,
            "controller_termination_completed_before_receipt_download": True,
            "wall_seconds": time.monotonic() - started,
            "durable_result": durable_result,
            "worker_result_exact_version_downloaded": True,
            "exact_input_versions_read": 13,
            "exact_input_body_bytes": 33_621_125,
            "semantic_item_IDs_exact": 10,
            "raw_28x28_hashes_exact": 10,
            "decoded_RGB_hashes_exact": 10,
            "items": items,
            "new_or_rewritten_image_objects": 0,
            "laptop_dependency_or_image_bytes": 0,
            "Vast_instances_created": 0,
            "Vast_volumes_created": 0,
            "GPU_operations": 0,
            "model_loads": 0,
            "simulator_starts": 0,
            "confirmation_items_read": 0,
            "automatic_retry": False,
            "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
            "freeze": {"path": str(freeze_path.relative_to(root)), "sha256": _sha256(freeze_path)},
            "claim_boundary": spec["claim_boundary"],
        }
        _atomic_json(output_dir / "controller-receipt.json", packet)
        return packet
    finally:
        with _lifecycle_profile():
            lifecycle._terminate(instance_id)
        _cleanup_control()
        lifecycle._require_zero(lifecycle._account_state())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    no_create_parser = subparsers.add_parser("no-create")
    no_create_parser.add_argument("--root", type=Path, required=True)
    no_create_parser.add_argument("--spec", type=Path, required=True)
    no_create_parser.add_argument("--output", type=Path, required=True)
    launch_parser = subparsers.add_parser("launch")
    launch_parser.add_argument("--root", type=Path, required=True)
    launch_parser.add_argument("--spec", type=Path, required=True)
    launch_parser.add_argument("--freeze", type=Path, required=True)
    launch_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    spec_path = args.spec.resolve()
    if args.command == "no-create":
        packet = no_create(root, spec_path, args.output.resolve())
    else:
        packet = launch(root, spec_path, args.freeze.resolve(), args.output_dir.resolve())
    print(json.dumps({"status": packet["status"], "run_id": RUN_ID}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
