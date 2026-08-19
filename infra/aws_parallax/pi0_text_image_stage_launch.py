"""Stage the ten frozen pi0 P2 text-panel images on bounded AWS CPU only."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import tempfile
import time
import urllib.parse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from infra.aws_parallax import pg2_model_stage_launch as lifecycle


PROFILE = "fuelos"
REGION = "us-east-1"
BUCKET = "pg-lineage-769063704696"
RUN_ID = "parallax-pi0-p2-text-image-s3-stage-v1"
SPEC_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pi0_p2_text_image_s3_stage_v1.json"
)
SEMANTIC_MANIFEST_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pi0_p2_text_discovery_manifest_v1.json"
)
USER_DATA_PATH = Path("infra/aws_parallax/pi0_text_image_stage_user_data.sh")
LAUNCHER_PATH = Path("infra/aws_parallax/pi0_text_image_stage_launch.py")
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
STAGE_PREFIX = f"parallax/cloud-builder/{RUN_ID}"
INSTANCE_ROLE = "parallax-cloud-builder-role"
INSTANCE_POLICY = "parallax-cloud-builder"

StageError = lifecycle.StageError
_sha256 = lifecycle._sha256
_atomic_json = lifecycle._atomic_json
_bound = lifecycle._bound


DEPENDENCIES = [
    {
        "dependency_id": "fashion_train_images_idx_gz",
        "kind": "official_dataset_source",
        "url": "https://fashion-mnist.s3.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz",
        "path": "train-images-idx3-ubyte.gz",
        "bytes": 26_421_880,
        "head_etag": "2fc3c69ba0b7e6d31d25d031c1f04e6f-4",
        "integrity_kind": "md5",
        "integrity": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "expected_IDX": {"magic": 2051, "items": 60_000, "rows": 28, "columns": 28},
    },
    {
        "dependency_id": "fashion_train_labels_idx_gz",
        "kind": "official_dataset_source",
        "url": "https://fashion-mnist.s3.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz",
        "path": "train-labels-idx1-ubyte.gz",
        "bytes": 29_515,
        "head_etag": "25c81989df183df01b3e8a0aad5dffbe",
        "integrity_kind": "md5",
        "integrity": "25c81989df183df01b3e8a0aad5dffbe",
        "expected_IDX": {"magic": 2049, "items": 60_000},
    },
    {
        "dependency_id": "pillow_12_1_1_cp312_linux_x86_64",
        "kind": "exact_runtime_wheel",
        "url": (
            "https://files.pythonhosted.org/packages/ff/79/"
            "6df7b2ee763d619cda2fb4fea498e5f79d984dae304d45a8999b80d6cf5c/"
            "pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
        ),
        "path": "pillow-12.1.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "bytes": 7_041_540,
        "head_etag": "e61122df7345170f1cba282e2b93e3df",
        "integrity_kind": "sha256",
        "integrity": "7aac39bcf8d4770d089588a2e1dd111cbaa42df5a94be3114222057d68336bd0",
        "python_implementation": "CPython",
        "python_major_minor": "3.12",
        "pillow_version": "12.1.1",
    },
]

LABELS = [
    "t_shirt",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle_boot",
]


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


def _expected_items(root: Path) -> list[dict[str, Any]]:
    manifest = json.loads((root / SEMANTIC_MANIFEST_PATH).read_text(encoding="utf-8"))
    if (
        manifest.get("status")
        != "GREEN_P2_TEXT_SELECTION_FROZEN_EXACT_CLOUD_IMAGE_VERSIONS_PENDING"
        or manifest.get("stage") != "pi0_endpoint_p2_text_vqa_discovery_manifest"
        or manifest.get("selection", {}).get("items") != 10
    ):
        raise StageError("semantic selection manifest is not the expected pending ten-item panel")
    result = []
    for row in manifest.get("items", []):
        source = row.get("source_identity", {})
        result.append(
            {
                "item_id": row.get("item_id"),
                "target": row.get("target"),
                "source_index": source.get("source_index"),
                "manifest_image_bytes": row.get("manifest_image_bytes"),
                "manifest_image_sha256": row.get("manifest_image_sha256"),
            }
        )
    return result


def validate_spec(root: Path, spec_path: Path) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if (
        spec.get("status") != "FROZEN_BEFORE_AWS_CPU_REHEARSAL"
        or spec.get("run_id") != RUN_ID
        or spec.get("scope") != "exact_selected_P2_text_image_reproduction_and_S3_staging_only"
        or spec.get("claim_boundary")
        != "SELECTED_DISCOVERY_IMAGE_INPUT_DURABILITY_ONLY_NO_MODEL_ENDPOINT_OR_SCIENCE_RESULT"
    ):
        raise StageError("P2 text image staging identity changed")
    if spec.get("task_source") != {
        "provider": "huggingface_dataset_contract_plus_official_raw_artifacts",
        "repo": "zalando-datasets/fashion_mnist",
        "revision": "531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2",
        "source_split": "train",
        "task_id": "vr_b_fashion_category",
        "selected_split": "discovery_eval",
        "confirmation_source_or_split_read": False,
    }:
        raise StageError("P2 text task source changed")
    if (
        spec.get("dependencies") != DEPENDENCIES
        or spec.get("expected_dependency_count") != 3
        or spec.get("expected_dependency_bytes") != 33_492_935
    ):
        raise StageError("exact image dependency set changed")
    if spec.get("labels") != LABELS:
        raise StageError("Fashion label order changed")
    if spec.get("image_transform") != {
        "source_mode": "L",
        "source_size": [28, 28],
        "target_mode": "RGB",
        "target_size": [224, 224],
        "resampling": "Pillow.Image.Resampling.BICUBIC",
        "serialization": "PNG",
        "optimize": True,
        "exact_Pillow_version": "12.1.1",
        "decoded_RGB_SHA256_required": True,
        "raw_28x28_pixel_SHA256_required": True,
        "semantic_item_id_recomputation_required": True,
    }:
        raise StageError("exact image transform changed")
    items = spec.get("selected_items")
    expected_items = _expected_items(root)
    if (
        items != expected_items
        or spec.get("expected_selected_image_count") != 10
        or spec.get("expected_selected_image_bytes") != 126_855
        or len(items) != 10
        or sum(row["manifest_image_bytes"] for row in items) != 126_855
        or {row["target"] for row in items} != set(LABELS)
        or len({row["item_id"] for row in items}) != 10
        or len({row["source_index"] for row in items}) != 10
    ):
        raise StageError("selected image set differs from the frozen semantic manifest")
    if spec.get("destination") != {
        "provider": "amazon_s3",
        "aws_profile_control_plane": PROFILE,
        "region": REGION,
        "bucket": BUCKET,
        "private": True,
        "versioning_required": True,
        "server_side_encryption": "AES256",
        "full_object_SHA256_service_checksum_required": True,
        "exact_version_full_body_readback_required": True,
        "dependency_key_rule": f"{STAGE_PREFIX}/dependencies/{{dependency_id}}/{{path}}",
        "image_key_rule": f"{STAGE_PREFIX}/images/{{item_id}}.png",
        "durable_run_prefix": f"{STAGE_PREFIX}/",
        "exact_version_id_required": True,
    }:
        raise StageError("image staging destination changed")
    if spec.get("compute") != {
        "provider": "aws_ec2",
        "gpu": False,
        "instance_type": "t3a.small",
        "market": "spot",
        "availability_zone": "us-east-1f",
        "subnet_id": "subnet-0f8f8a2f0d08df4b5",
        "ami": "ami-0fd6240f599091088",
        "ami_description": "Amazon Linux 2023 AMI 2023.12.20260710.0 x86_64 HVM kernel-6.1",
        "root_disk_gb": 8,
        "root_disk_type": "gp3",
        "root_disk_encrypted": True,
        "root_disk_delete_on_termination": True,
        "instance_initiated_shutdown_behavior": "terminate",
        "python_package_install": "dnf_install_python3.12_and_python3.12-pip_from_AMI_release_snapshot",
        "Python_major_minor": "3.12",
        "Pillow_install": "exact_prehashed_wheel_no_index_no_dependencies",
        "os_shutdown_minutes": 15,
        "independent_reaper_minutes": 20,
        "automatic_retry": False,
    }:
        raise StageError("image staging compute contract changed")
    if spec.get("cost_gate") != {
        "maximum_spot_USD_per_hour": 0.012,
        "maximum_reaper_lifetime_minutes": 20,
        "maximum_compute_USD": 0.004,
        "maximum_root_EBS_USD": 0.001,
        "maximum_one_shot_infrastructure_USD": 0.01,
        "durable_dependency_bytes_after_success": 33_492_935,
        "durable_selected_image_bytes_upper_bound": 1_000_000,
        "automatic_paid_retry": False,
    }:
        raise StageError("image staging cost gate changed")
    if spec.get("identity_and_access") != {
        "instance_profile": "parallax-cloud-builder-profile",
        "instance_role": INSTANCE_ROLE,
        "existing_inline_policy": INSTANCE_POLICY,
        "exact_object_resource": f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*",
        "temporary_credential": False,
        "policy_mutation": False,
    }:
        raise StageError("image staging identity/access contract changed")
    if spec.get("authorizations") != {
        "paid_action": False,
        "AWS_CPU_create": False,
        "Vast_create": False,
        "H100": False,
        "selected_discovery_image_body_read": False,
        "confirmation_items_read": False,
        "model_body_read": False,
        "model_load": False,
        "simulator_start": False,
        "training": False,
        "automatic_retry": False,
    }:
        raise StageError("image staging spec must not authorize paid or scientific work")
    expected_invariants = [
        "only_the_ten_preoutput_frozen_discovery_source_indices_are_decoded",
        "decompression_is_bounded_to_the_prefix_ending_at_the_highest_selected_source_index_488",
        "no_test_or_confirmation_source_file_is_requested",
        "official_raw_source_sizes_and_MD5s_pass_before_use",
        "all_three_exact_dependencies_are_durable_and_exact_version_read_back_before_image_generation",
        "semantic_item_ID_label_source_index_prompt_and_candidate_set_recompute_exactly",
        "raw_28x28_and_decoded_224x224_RGB_SHA256s_are_recorded",
        "Pillow_12_1_1_wheel_size_and_SHA256_pass_before_no_index_install",
        "each_PNG_is_uploaded_with_full_object_SHA256_then_deleted_and_exact_version_read_back",
        "controller_never_downloads_dependency_or_image_bodies",
        "durable_terminal_status_triggers_immediate_shutdown",
        "independent_reaper_is_armed_before_payload_release",
        "AWS_and_Vast_return_to_zero",
        "no_automatic_paid_retry",
    ]
    expected_forbidden = [
        "laptop_image_or_dependency_body_read",
        "Fashion_MNIST_test_file_or_confirmation_item_read",
        "full_task_bank_rematerialization",
        "model_or_checkpoint_read",
        "model_load_or_simulator_start",
        "Docker_or_Vast_persistent_volume",
        "GPU_or_H100",
        "endpoint_output_or_science_claim",
        "automatic_paid_retry",
    ]
    if spec.get("invariants") != expected_invariants or spec.get("forbidden") != expected_forbidden:
        raise StageError("image staging safety invariants changed")
    for label, row in spec.get("bound_artifacts", {}).items():
        _bound(root, row, label)
    return spec


def _role_compatibility() -> dict[str, Any]:
    response = lifecycle._aws_json(
        "iam", "get-role-policy", "--role-name", INSTANCE_ROLE, "--policy-name", INSTANCE_POLICY
    )
    document = response.get("PolicyDocument") if isinstance(response, dict) else None
    statements = document.get("Statement") if isinstance(document, dict) else None
    if not isinstance(statements, list):
        raise StageError("instance-role inline policy is absent")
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
        raise StageError("worker role cannot use the exact image-staging S3 prefix")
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
        raise StageError("live t3a.small spot price is unavailable")
    price = float(rows[0]["SpotPrice"])
    if price > spec["cost_gate"]["maximum_spot_USD_per_hour"]:
        raise StageError("live CPU spot price exceeds the frozen image-staging ceiling")
    return price


def _https_head(url: str) -> tuple[int, dict[str, str]]:
    parsed = urllib.parse.urlparse(url)
    target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    connection = http.client.HTTPSConnection(parsed.hostname, timeout=20)
    try:
        connection.request("HEAD", target, headers={"User-Agent": "parallax-image-stage/1"})
        response = connection.getresponse()
        return response.status, {key.lower(): value for key, value in response.getheaders()}
    finally:
        connection.close()


def _head_source(row: dict[str, Any]) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(row["url"])
    if (
        parsed.scheme != "https"
        or parsed.hostname
        not in {"fashion-mnist.s3.eu-central-1.amazonaws.com", "files.pythonhosted.org"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 443}
        or parsed.fragment
    ):
        raise StageError("dependency HEAD escaped its frozen HTTPS authority")
    status, headers = _https_head(row["url"])
    if status != 200 or int(headers.get("content-length", "-1")) != row["bytes"]:
        raise StageError(f"dependency HEAD size/status drift: {row['dependency_id']}")
    etag = headers.get("etag", "").strip('"')
    if etag != row["head_etag"]:
        raise StageError(f"dependency HEAD transport ETag drift: {row['dependency_id']}")
    return {
        "dependency_id": row["dependency_id"],
        "url": row["url"],
        "http_status": status,
        "bytes": row["bytes"],
        "bytes_exact": True,
        "transport_etag": etag,
        "transport_etag_exact": True,
        "head_etag_is_source_integrity": etag == row["integrity"],
        "redirects_followed": 0,
        "body_downloaded": False,
    }


def _head_all_sources(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [_head_source(row) for row in spec["dependencies"]]


def _dependency_key(row: dict[str, Any]) -> str:
    return f"{STAGE_PREFIX}/dependencies/{row['dependency_id']}/{row['path']}"


def _image_key(row: dict[str, Any]) -> str:
    return f"{STAGE_PREFIX}/images/{row['item_id']}.png"


def _selected_payload(spec: dict[str, Any]) -> bytes:
    rows = [
        [row["item_id"], row["target"], row["source_index"]]
        for row in spec["selected_items"]
    ]
    return json.dumps(rows, separators=(",", ":")).encode("utf-8")


def _render_user_data(root: Path, spec: dict[str, Any]) -> str:
    payload = base64.b64encode(_selected_payload(spec)).decode("ascii")
    text = (root / USER_DATA_PATH).read_text(encoding="utf-8")
    text = text.replace("__RUN_ID__", RUN_ID).replace("__ROWS_B64__", payload)
    lowered = text.lower()
    if (
        "__RUN_ID__" in text
        or "__ROWS_B64__" in text
        or "authorization:" in lowered
        or "bearer " in lowered
        or "hf_token" in lowered
    ):
        raise StageError("rendered image-staging user data is unresolved or credential-bearing")
    if len(text.encode("utf-8")) >= 16_000:
        raise StageError("rendered image-staging user data lacks safe EC2 size margin")
    return text


def _require_absence(spec: dict[str, Any]) -> list[str]:
    absent: list[str] = []
    with _lifecycle_profile():
        lifecycle._require_stage_prefix_never_used()
        keys = [_dependency_key(row) for row in spec["dependencies"]]
        keys.extend(_image_key(row) for row in spec["selected_items"])
        for key in keys:
            if lifecycle._head_optional(key) is not None:
                raise StageError(f"durable one-shot key already exists: {key}")
            absent.append(key)
    return absent


def no_create(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise StageError(f"refusing to overwrite no-create receipt: {output}")
    spec = validate_spec(root, spec_path)
    state = lifecycle._account_state()
    lifecycle._require_zero(state)
    s3 = lifecycle._require_s3_safety()
    role = _role_compatibility()
    price = _spot_price(spec)
    absent = _require_absence(spec)
    source_heads = _head_all_sources(spec)
    rendered = _render_user_data(root, spec)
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
        "status": "GREEN_PI0_P2_TEXT_IMAGE_STAGE_NO_CREATE",
        "run_id": RUN_ID,
        "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
        "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(root / LAUNCHER_PATH)},
        "user_data": {
            "path": str(USER_DATA_PATH),
            "sha256": _sha256(root / USER_DATA_PATH),
            "rendered_bytes": len(rendered.encode("utf-8")),
            "EC2_raw_user_data_limit_bytes": 16_384,
            "safe_margin_bytes": 16_384 - len(rendered.encode("utf-8")),
            "selected_payload_sha256": hashlib.sha256(_selected_payload(spec)).hexdigest(),
            "bash_syntax_green": syntax,
        },
        "source_HEAD": source_heads,
        "source_HEAD_count": len(source_heads),
        "source_body_bytes_read": 0,
        "s3_safety": s3,
        "worker_role": role,
        "live_spot_USD_per_hour": price,
        "spot_ceiling_USD_per_hour": spec["cost_gate"]["maximum_spot_USD_per_hour"],
        "AWS_EC2_dry_run": "GREEN_DRY_RUN_OPERATION",
        "absent_key_count": len(absent),
        "absent_keys": absent,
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
        "exact_dependency_body_read": True,
        "selected_discovery_image_body_generation": True,
        "exact_S3_version_full_body_readback": True,
        "confirmation_items_read": False,
        "model_body_read": False,
        "model_load": False,
        "simulator_start": False,
        "training": False,
        "automatic_retry": False,
    }
    if (
        freeze.get("status") != "FROZEN_ONE_SHOT_PI0_P2_TEXT_IMAGE_STAGE_AWS_CPU"
        or freeze.get("run_id") != RUN_ID
        or freeze.get("authorization") != expected_authorization
        or freeze.get("spec", {}).get("sha256") != _sha256(spec_path)
        or freeze.get("launcher", {}).get("sha256") != _sha256(root / LAUNCHER_PATH)
        or freeze.get("user_data", {}).get("sha256") != _sha256(root / USER_DATA_PATH)
    ):
        raise StageError("exact one-shot P2 text image staging freeze is absent")
    for label, expected_status in (
        ("no_create", "GREEN_PI0_P2_TEXT_IMAGE_STAGE_NO_CREATE"),
        ("planted_tests", "GREEN_PI0_P2_TEXT_IMAGE_STAGE_PLANTED_TESTS"),
    ):
        path = _bound(root, freeze[label], label)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("status") != expected_status or packet.get("paid_authorization") not in {
            False,
            None,
        }:
            raise StageError(f"bound {label} is not an inert green receipt")
    _bound(root, freeze["predecessor_freeze"], "predecessor_freeze")
    return freeze


def _valid_hex(value: Any, length: int = 64) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_worker(
    spec: dict[str, Any], worker: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_dependencies = {row["dependency_id"]: row for row in spec["dependencies"]}
    dependency_rows = worker.get("dependencies")
    if not isinstance(dependency_rows, list):
        raise StageError("worker receipt lacks dependency rows")
    observed_dependencies = {row.get("dependency_id"): row for row in dependency_rows}
    if len(observed_dependencies) != 3 or set(observed_dependencies) != set(expected_dependencies):
        raise StageError("worker dependency set changed or contains duplicates")
    for identity, expected in expected_dependencies.items():
        row = observed_dependencies[identity]
        if (
            row.get("url") != expected["url"]
            or row.get("path") != expected["path"]
            or row.get("key") != _dependency_key(expected)
            or row.get("bytes") != expected["bytes"]
            or row.get("integrity_kind") != expected["integrity_kind"]
            or row.get("source_integrity") != expected["integrity"]
            or not _valid_hex(row.get("sha256"))
            or row.get("checksum_sha256_base64")
            != base64.b64encode(bytes.fromhex(row.get("sha256", ""))).decode("ascii")
            or not isinstance(row.get("version_id"), str)
            or not row["version_id"]
            or row.get("server_side_encryption") != "AES256"
            or row.get("exact_version_full_body_readback") is not True
            or row.get("readback_sha256") != row.get("sha256")
        ):
            raise StageError(f"worker dependency integrity/readback failed: {identity}")
        if expected["integrity_kind"] == "sha256" and row["sha256"] != expected["integrity"]:
            raise StageError(f"worker dependency SHA differs from frozen source: {identity}")

    expected_images = {row["item_id"]: row for row in spec["selected_items"]}
    image_rows = worker.get("images")
    if not isinstance(image_rows, list):
        raise StageError("worker receipt lacks image rows")
    observed_images = {row.get("item_id"): row for row in image_rows}
    if len(observed_images) != 10 or set(observed_images) != set(expected_images):
        raise StageError("worker image set changed or contains duplicates")
    for identity, expected in expected_images.items():
        row = observed_images[identity]
        if (
            row.get("target") != expected["target"]
            or row.get("source_index") != expected["source_index"]
            or row.get("key") != _image_key(expected)
            or row.get("bytes") != expected["manifest_image_bytes"]
            or row.get("sha256") != expected["manifest_image_sha256"]
            or not _valid_hex(row.get("raw_28x28_sha256"))
            or not _valid_hex(row.get("decoded_RGB_sha256"))
            or row.get("checksum_sha256_base64")
            != base64.b64encode(bytes.fromhex(row.get("sha256", ""))).decode("ascii")
            or not isinstance(row.get("version_id"), str)
            or not row["version_id"]
            or row.get("pillow_version") != "12.1.1"
            or row.get("server_side_encryption") != "AES256"
            or row.get("exact_version_full_body_readback") is not True
            or row.get("readback_sha256") != row.get("sha256")
            or row.get("readback_decoded_RGB_sha256") != row.get("decoded_RGB_sha256")
        ):
            raise StageError(f"worker exact image reproduction/readback failed: {identity}")

    if (
        worker.get("status") != "GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3"
        or worker.get("dependency_count") != 3
        or worker.get("dependency_bytes") != 33_492_935
        or worker.get("dependency_exact_version_readback_bytes") != 33_492_935
        or worker.get("image_count") != 10
        or worker.get("image_bytes") != 126_855
        or worker.get("image_exact_version_readback_bytes") != 126_855
        or worker.get("confirmation_items_read") != 0
        or worker.get("model_body_bytes") != 0
        or worker.get("model_loads") != 0
        or worker.get("simulator_starts") != 0
        or worker.get("gpu_work") != 0
        or worker.get("laptop_dependency_or_image_bytes") != 0
        or worker.get("automatic_retry") is not False
    ):
        raise StageError("worker aggregate image-staging contract failed")
    return dependency_rows, image_rows


def _head_exact(
    key: str, version_id: str, row: dict[str, Any], expected_metadata: dict[str, str]
) -> dict[str, Any]:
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
    expected_b64 = base64.b64encode(bytes.fromhex(row["sha256"])).decode("ascii")
    metadata = head.get("Metadata", {}) if isinstance(head, dict) else {}
    if (
        head.get("ContentLength") != row["bytes"]
        or head.get("ChecksumSHA256") != expected_b64
        or head.get("ServerSideEncryption") != "AES256"
        or any(metadata.get(name) != value for name, value in expected_metadata.items())
    ):
        raise StageError(f"immutable S3 image-staging verification failed: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": row["bytes"],
        "sha256": row["sha256"],
        "checksum_sha256_base64": expected_b64,
        "server_side_encryption": "AES256",
        "metadata_exact": True,
    }


def _verify_durable(
    dependency_rows: list[dict[str, Any]], image_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dependencies = []
    for row in dependency_rows:
        metadata = {
            "sha256": row["sha256"],
            "integrity-kind": row["integrity_kind"],
            "source-integrity": row["source_integrity"],
        }
        dependencies.append(
            {
                **row,
                "controller_exact_version_HEAD": _head_exact(
                    row["key"], row["version_id"], row, metadata
                ),
            }
        )
    images = []
    for row in image_rows:
        metadata = {
            "sha256": row["sha256"],
            "item-id": row["item_id"],
            "source-index": str(row["source_index"]),
            "decoded-rgb-sha256": row["decoded_RGB_sha256"],
        }
        images.append(
            {
                **row,
                "controller_exact_version_HEAD": _head_exact(
                    row["key"], row["version_id"], row, metadata
                ),
                "byte_exact_to_frozen_cloud_task_cache": True,
            }
        )
    return dependencies, images


def _cleanup_control() -> None:
    lifecycle._aws("scheduler", "delete-schedule", "--name", SCHEDULE_NAME, check=False)


def launch(root: Path, spec_path: Path, freeze_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise StageError(f"refusing to overwrite staging output: {output_dir}")
    spec = validate_spec(root, spec_path)
    _validate_freeze(root, spec_path, freeze_path)
    lifecycle._require_zero(lifecycle._account_state())
    lifecycle._require_s3_safety()
    _role_compatibility()
    price = _spot_price(spec)
    _require_absence(spec)
    _head_all_sources(spec)

    instance_id: str | None = None
    worker_instance_id: str | None = None
    reaper_deadline: str | None = None
    durable_status_seen_utc: str | None = None
    started = time.monotonic()
    output_dir.mkdir(parents=True)
    try:
        rendered = _render_user_data(root, spec)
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
            status = lifecycle._wait_status(instance_id, timeout_seconds=1_200)
        durable_status_seen_utc = datetime.now(timezone.utc).isoformat()

        # The worker also shuts itself down in its EXIT trap. The controller makes an
        # independent termination request immediately when durable terminal status appears,
        # before spending any time downloading receipts or verifying S3 metadata.
        lifecycle._terminate(instance_id)
        instance_id = None

        with _lifecycle_profile():
            lifecycle._download_small(f"{STAGE_PREFIX}/STATUS.json", output_dir / "STATUS.json")
            lifecycle._download_small(
                f"{STAGE_PREFIX}/image-stage-receipt.json", output_dir / "worker-receipt.json"
            )
            lifecycle._download_small(f"{STAGE_PREFIX}/job.log", output_dir / "job.log")
        worker = json.loads((output_dir / "worker-receipt.json").read_text(encoding="utf-8"))
        if (
            status.get("status") != "GREEN_PI0_P2_TEXT_IMAGES_STAGED_TO_DURABLE_S3"
            or status.get("exit_code") != 0
            or status.get("dependency_count") != 3
            or status.get("image_count") != 10
        ):
            raise StageError("AWS image-staging worker terminal status is not green")
        dependency_rows, image_rows = _validate_worker(spec, worker)
        dependencies, images = _verify_durable(dependency_rows, image_rows)
        packet = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "GREEN_PI0_P2_TEXT_IMAGES_EXACT_DURABLE_VERSIONED_S3",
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
            "dependencies": dependencies,
            "dependency_count": len(dependencies),
            "dependency_bytes": sum(row["bytes"] for row in dependencies),
            "dependency_exact_version_readback_bytes": worker[
                "dependency_exact_version_readback_bytes"
            ],
            "images": images,
            "image_count": len(images),
            "image_bytes": sum(row["bytes"] for row in images),
            "image_exact_version_readback_bytes": worker["image_exact_version_readback_bytes"],
            "images_byte_exact_to_frozen_cloud_task_cache": 10,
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
