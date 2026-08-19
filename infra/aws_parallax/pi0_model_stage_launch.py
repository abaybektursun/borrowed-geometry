"""Stage exact pi0 endpoint weights on bounded AWS CPU, never through the laptop."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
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
RUN_ID = "parallax-pi0-p2-model-s3-stage-v1"
SPEC_PATH = Path("studies/lineage/cross-lineage/config/parallax_pi0_p2_model_s3_stage_v1.json")
USER_DATA_PATH = Path("infra/aws_parallax/pi0_model_stage_user_data.sh")
LAUNCHER_PATH = Path("infra/aws_parallax/pi0_model_stage_launch.py")
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
STAGE_PREFIX = f"parallax/cloud-builder/{RUN_ID}"
INSTANCE_ROLE = "parallax-cloud-builder-role"
INSTANCE_POLICY = "parallax-cloud-builder"
INVENTORY_PATH = Path(
    "studies/lineage/cross-lineage/results/readiness/"
    "parallax_pi0_p2_dependency_inventory_audit_v1.json"
)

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


def _source_map(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["source_id"]: row for row in spec["sources"]}


def _expected_files_from_inventory(root: Path) -> list[dict[str, Any]]:
    inventory = json.loads((root / INVENTORY_PATH).read_text(encoding="utf-8"))
    result: list[dict[str, Any]] = []
    for row in inventory["model_inventory"]["pi0_base"]["files"]:
        result.append(
            {
                "source_id": "pi0_base",
                "path": row["path"],
                "bytes": row["bytes"],
                "integrity_kind": "sha256",
                "integrity": row["sha256"],
            }
        )
    for row in inventory["model_inventory"]["robot_positive_control"]["files"]:
        result.append(
            {
                "source_id": "robot_positive_control",
                "path": row["path"],
                "bytes": row["bytes"],
                "integrity_kind": row["integrity_kind"],
                "integrity": row["integrity"],
            }
        )
    return result


def validate_spec(root: Path, spec_path: Path) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    expected_sources = [
        {
            "source_id": "pi0_base",
            "provider": "huggingface",
            "repo": "lerobot/pi0_base",
            "revision": "25c379b52ba2ff8788cab921758a3cc3fe3f77f2",
            "public_exact_revision_only": True,
            "role": "primary_lineage_endpoint",
        },
        {
            "source_id": "robot_positive_control",
            "provider": "huggingface",
            "repo": "lerobot/pi0_libero_finetuned_v044",
            "revision": "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f",
            "public_exact_revision_only": True,
            "role": "mechanical_positive_control_only_not_a_primary_lineage_edge",
        },
    ]
    if (
        spec.get("status") != "FROZEN_BEFORE_AWS_CPU_REHEARSAL"
        or spec.get("run_id") != RUN_ID
        or spec.get("scope")
        != "exact_pi0_base_and_robot_positive_control_checkpoint_staging_only"
        or spec.get("sources") != expected_sources
    ):
        raise StageError("pi0 staging identity changed")
    files = spec.get("files")
    if files != _expected_files_from_inventory(root):
        raise StageError("pi0 staging files differ from the audited exact inventory")
    if (
        spec.get("expected_file_count") != 13
        or len(files) != 13
        or spec.get("expected_total_bytes") != 21_017_202_151
        or sum(int(row["bytes"]) for row in files) != 21_017_202_151
        or len({(row["source_id"], row["path"]) for row in files}) != 13
    ):
        raise StageError("pi0 staging file count, size, or identity changed")
    for row in files:
        length = 40 if row["integrity_kind"] == "git_blob_sha1" else 64
        if (
            row["source_id"] not in {source["source_id"] for source in expected_sources}
            or row["integrity_kind"] not in {"sha256", "lfs_sha256", "git_blob_sha1"}
            or len(str(row["integrity"])) != length
            or any(character not in "0123456789abcdef" for character in row["integrity"])
            or int(row["bytes"]) <= 0
            or Path(row["path"]).is_absolute()
            or ".." in Path(row["path"]).parts
        ):
            raise StageError("invalid pi0 staging file identity")
    if spec.get("destination") != {
        "provider": "amazon_s3",
        "aws_profile_control_plane": PROFILE,
        "region": REGION,
        "bucket": BUCKET,
        "private": True,
        "versioning_required": True,
        "server_side_encryption": "AES256",
        "full_object_sha256_from_exact_version_readback_required": True,
        "S3_service_checksum_required": True,
        "durable_key_rule": f"{STAGE_PREFIX}/files/{{source_id}}/{{path}}",
        "durable_run_prefix": f"{STAGE_PREFIX}/",
        "exact_version_id_required": True,
        "content_addressed_identity_recorded_in_metadata_and_receipt": True,
    }:
        raise StageError("pi0 staging destination changed")
    if spec.get("compute") != {
        "provider": "aws_ec2",
        "gpu": False,
        "instance_type": "t3a.small",
        "market": "spot",
        "availability_zone": "us-east-1f",
        "subnet_id": "subnet-0f8f8a2f0d08df4b5",
        "ami": "ami-0fd6240f599091088",
        "root_disk_gb": 30,
        "root_disk_type": "gp3",
        "root_disk_encrypted": True,
        "root_disk_delete_on_termination": True,
        "instance_initiated_shutdown_behavior": "terminate",
        "sequential_single_file_scratch": True,
        "largest_single_file_bytes": 14_005_618_584,
        "source_minimum_sustained_bytes_per_second": 8_388_608,
        "source_stall_seconds": 180,
        "os_shutdown_minutes": 90,
        "independent_reaper_minutes": 100,
        "automatic_retry": False,
    }:
        raise StageError("pi0 staging compute contract changed")
    if spec.get("cost_gate") != {
        "maximum_spot_USD_per_hour": 0.012,
        "maximum_reaper_lifetime_minutes": 100,
        "maximum_compute_USD": 0.02,
        "maximum_root_EBS_USD": 0.006,
        "maximum_one_shot_infrastructure_USD": 0.03,
        "durable_S3_bytes_after_success": 21_017_202_151,
        "automatic_paid_retry": False,
    }:
        raise StageError("pi0 staging cost gate changed")
    if spec.get("identity_and_access") != {
        "instance_profile": "parallax-cloud-builder-profile",
        "instance_role": INSTANCE_ROLE,
        "existing_inline_policy": INSTANCE_POLICY,
        "exact_object_resource": f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*",
        "temporary_credential": False,
        "huggingface_authentication": False,
        "policy_mutation": False,
    }:
        raise StageError("pi0 staging identity/access contract changed")
    if spec.get("authorizations") != {
        "paid_action": False,
        "AWS_CPU_create": False,
        "Vast_create": False,
        "H100": False,
        "model_body_read": False,
        "model_load": False,
        "simulator_start": False,
        "training": False,
        "science_items_read": False,
        "confirmation_items_read": False,
        "automatic_retry": False,
    }:
        raise StageError("staging spec must not authorize paid or scientific work")
    for label, row in spec.get("bound_artifacts", {}).items():
        _bound(root, row, label)
    return spec


def _initial_url(source: dict[str, Any], path: str) -> str:
    quoted = "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))
    return f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{quoted}"


def _safe_head_url(url: str, source: dict[str, Any], *, initial: bool) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "huggingface.co"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 443}
        or parsed.fragment
    ):
        raise StageError(f"source HEAD escaped exact Hugging Face authority: {url}")
    if initial:
        prefix = f"/{source['repo']}/resolve/{source['revision']}/"
        if not parsed.path.startswith(prefix):
            raise StageError("initial source HEAD path drifted")
    else:
        prefix = f"/api/resolve-cache/models/{source['repo']}/{source['revision']}/"
        if not parsed.path.startswith(prefix):
            raise StageError("regular-file source HEAD redirect drifted")
    return parsed


def _https_head(url: str) -> tuple[int, dict[str, str]]:
    parsed = urllib.parse.urlparse(url)
    target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    connection = http.client.HTTPSConnection(parsed.hostname, timeout=20)
    try:
        connection.request("HEAD", target, headers={"User-Agent": "parallax-pi0-stage/1"})
        response = connection.getresponse()
        return response.status, {key.lower(): value for key, value in response.getheaders()}
    finally:
        connection.close()


def _head_source(source: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    url = _initial_url(source, row["path"])
    initial_url = url
    redirects: list[str] = []
    linked_integrity_exact: bool | None = None
    for index in range(3):
        _safe_head_url(url, source, initial=index == 0)
        status, headers = _https_head(url)
        if index == 0:
            if headers.get("x-repo-commit") != source["revision"]:
                raise StageError(f"source revision drift: {row['source_id']}:{row['path']}")
            linked = headers.get("x-linked-etag", "").strip('"')
            if row["integrity_kind"] in {"git_blob_sha1", "lfs_sha256"} or (
                row["integrity_kind"] == "sha256" and len(linked) == 64
            ):
                if linked != row["integrity"]:
                    raise StageError(f"source integrity header drift: {row['source_id']}:{row['path']}")
                linked_integrity_exact = True
            linked_size = headers.get("x-linked-size")
            if linked_size is not None and int(linked_size) != row["bytes"]:
                raise StageError(f"source size header drift: {row['source_id']}:{row['path']}")
            if linked_size is not None and linked_integrity_exact is True:
                return {
                    "source_id": row["source_id"],
                    "path": row["path"],
                    "initial_url": initial_url,
                    "http_status": status,
                    "revision_exact": True,
                    "bytes_exact": True,
                    "linked_integrity_exact": True,
                    "redirects_followed": 0,
                    "body_downloaded": False,
                }
        if status in {301, 302, 303, 307, 308}:
            location = headers.get("location")
            if not location:
                raise StageError("source HEAD redirect lacked Location")
            url = urllib.parse.urljoin(url, location)
            redirects.append(url)
            continue
        if status != 200 or int(headers.get("content-length", "-1")) != row["bytes"]:
            raise StageError(f"source HEAD size/status drift: {row['source_id']}:{row['path']}")
        etag = headers.get("etag", "").strip('"')
        if row["integrity_kind"] == "git_blob_sha1" and etag != row["integrity"]:
            raise StageError(f"regular-file ETag drift: {row['source_id']}:{row['path']}")
        return {
            "source_id": row["source_id"],
            "path": row["path"],
            "initial_url": initial_url,
            "http_status": status,
            "revision_exact": True,
            "bytes_exact": True,
            "linked_integrity_exact": linked_integrity_exact,
            "redirects_followed": len(redirects),
            "body_downloaded": False,
        }
    raise StageError(f"source HEAD exceeded redirect bound: {row['source_id']}:{row['path']}")


def _head_all_sources(spec: dict[str, Any]) -> list[dict[str, Any]]:
    sources = _source_map(spec)
    return [_head_source(sources[row["source_id"]], row) for row in spec["files"]]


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
        if isinstance(actions, str):
            actions = [actions]
        if statement.get("Resource") == object_arn and {
            "s3:GetObject",
            "s3:GetObjectVersion",
            "s3:PutObject",
        }.issubset(set(actions)):
            object_green = True
        prefixes = statement.get("Condition", {}).get("StringLike", {}).get("s3:prefix")
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        if (
            statement.get("Resource") == bucket_arn
            and "s3:ListBucket" in actions
            and isinstance(prefixes, list)
            and "parallax/cloud-builder/*" in prefixes
        ):
            list_green = True
    if not object_green or not list_green:
        raise StageError("worker role cannot use the exact temporary S3 prefix")
    return {
        "role": INSTANCE_ROLE,
        "inline_policy": INSTANCE_POLICY,
        "exact_object_resource": object_arn,
        "exact_list_prefix": "parallax/cloud-builder/*",
        "compatible": True,
        "policy_mutation": False,
    }


def _spot_price(spec: dict[str, Any]) -> float:
    result = lifecycle._aws_json(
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
    rows = result.get("SpotPriceHistory", []) if isinstance(result, dict) else []
    if len(rows) != 1:
        raise StageError("live t3a.small spot price is unavailable")
    price = float(rows[0]["SpotPrice"])
    if price > spec["cost_gate"]["maximum_spot_USD_per_hour"]:
        raise StageError("live CPU spot price exceeds the frozen staging ceiling")
    return price


def _temporary_key(row: dict[str, Any]) -> str:
    return f"{STAGE_PREFIX}/files/{row['source_id']}/{row['path']}"


def _render_user_data(root: Path) -> str:
    text = (root / USER_DATA_PATH).read_text(encoding="utf-8").replace("__RUN_ID__", RUN_ID)
    if "__RUN_ID__" in text or "hf_" in text.lower() or "authorization:" in text.lower():
        raise StageError("rendered user data contains an unresolved token or credential marker")
    return text


def _require_absence(spec: dict[str, Any]) -> list[str]:
    absent: list[str] = []
    with _lifecycle_profile():
        lifecycle._require_stage_prefix_never_used()
        for row in spec["files"]:
            temporary = _temporary_key(row)
            if lifecycle._head_optional(temporary) is not None:
                raise StageError(f"durable one-shot key already exists: {temporary}")
            absent.append(temporary)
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
    rendered = _render_user_data(root)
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
        "status": "GREEN_PI0_P2_MODEL_STAGE_NO_CREATE",
        "run_id": RUN_ID,
        "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
        "launcher": {"path": str(LAUNCHER_PATH), "sha256": _sha256(root / LAUNCHER_PATH)},
        "user_data": {
            "path": str(USER_DATA_PATH),
            "sha256": _sha256(root / USER_DATA_PATH),
            "rendered_bytes": len(rendered.encode("utf-8")),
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
            "model_bytes_downloaded_to_laptop": 0,
            "model_body_bytes_read": 0,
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
        "exact_model_body_read": True,
        "exact_S3_version_full_body_readback": True,
        "model_load": False,
        "simulator_start": False,
        "training": False,
        "science_items_read": False,
        "confirmation_items_read": False,
        "automatic_retry": False,
    }
    if (
        freeze.get("status") != "FROZEN_ONE_SHOT_PI0_P2_MODEL_STAGE_AWS_CPU"
        or freeze.get("run_id") != RUN_ID
        or freeze.get("authorization") != expected_authorization
        or freeze.get("spec", {}).get("sha256") != _sha256(spec_path)
        or freeze.get("launcher", {}).get("sha256") != _sha256(root / LAUNCHER_PATH)
        or freeze.get("user_data", {}).get("sha256") != _sha256(root / USER_DATA_PATH)
    ):
        raise StageError("exact one-shot pi0 model staging freeze is absent")
    for label, expected_status in (
        ("no_create", "GREEN_PI0_P2_MODEL_STAGE_NO_CREATE"),
        ("planted_tests", "GREEN_PI0_P2_MODEL_STAGE_PLANTED_TESTS"),
    ):
        path = _bound(root, freeze[label], label)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("status") != expected_status or packet.get("paid_authorization") not in {False, None}:
            raise StageError(f"bound {label} is not an inert green receipt")
    _bound(root, freeze["predecessor_freeze"], "predecessor_freeze")
    return freeze


def _head_exact(key: str, version_id: str, row: dict[str, Any]) -> dict[str, Any]:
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
    service_checksum = head.get("ChecksumSHA256")
    checksum_type = head.get("ChecksumType")
    full_service_checksum = service_checksum == expected_b64
    composite_service_checksum = (
        row["bytes"] > 5_000_000_000
        and isinstance(service_checksum, str)
        and service_checksum.rpartition("-")[2].isdigit()
        and checksum_type in {None, "COMPOSITE"}
    )
    if (
        head.get("ContentLength") != row["bytes"]
        or not (full_service_checksum or composite_service_checksum)
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != row["sha256"]
    ):
        raise StageError(f"immutable S3 verification failed: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": row["bytes"],
        "sha256": row["sha256"],
        "full_sha256_base64_from_exact_version_readback": expected_b64,
        "s3_service_checksum_sha256": service_checksum,
        "s3_checksum_type": checksum_type or ("FULL_OBJECT" if full_service_checksum else "COMPOSITE"),
        "server_side_encryption": "AES256",
    }


def _validate_worker(spec: dict[str, Any], worker: dict[str, Any]) -> list[dict[str, Any]]:
    expected = {(row["source_id"], row["path"]): row for row in spec["files"]}
    observed_rows = worker.get("files")
    if not isinstance(observed_rows, list):
        raise StageError("worker receipt lacks a file list")
    observed = {(row.get("source_id"), row.get("path")): row for row in observed_rows}
    if len(observed) != 13 or set(observed) != set(expected):
        raise StageError("worker receipt file set changed or contains duplicates")
    for identity, expected_row in expected.items():
        row = observed[identity]
        if (
            row.get("bytes") != expected_row["bytes"]
            or row.get("integrity_kind") != expected_row["integrity_kind"]
            or row.get("source_integrity") != expected_row["integrity"]
            or row.get("repo") != _source_map(spec)[identity[0]]["repo"]
            or row.get("revision") != _source_map(spec)[identity[0]]["revision"]
            or row.get("key") != _temporary_key(expected_row)
            or not isinstance(row.get("version_id"), str)
            or not row["version_id"]
            or not isinstance(row.get("sha256"), str)
            or len(row["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in row["sha256"])
            or row.get("readback_sha256") != row.get("sha256")
            or row.get("exact_version_full_body_readback") is not True
            or row.get("full_sha256_base64")
            != base64.b64encode(bytes.fromhex(row.get("sha256", ""))).decode("ascii")
            or not isinstance(row.get("s3_checksum_sha256"), str)
            or not row["s3_checksum_sha256"]
            or row.get("server_side_encryption") != "AES256"
        ):
            raise StageError(f"worker integrity/readback contract failed: {identity}")
        if expected_row["integrity_kind"] in {"sha256", "lfs_sha256"} and row["sha256"] != expected_row["integrity"]:
            raise StageError(f"worker SHA-256 differs from frozen source: {identity}")
    if (
        worker.get("status") != "GREEN_PI0_P2_MODELS_STAGED_TO_DURABLE_S3"
        or worker.get("file_count") != 13
        or worker.get("total_bytes") != 21_017_202_151
        or worker.get("source_body_bytes") != 21_017_202_151
        or worker.get("s3_exact_version_readback_bytes") != 21_017_202_151
        or worker.get("scratch_peak_model_bytes") != 14_005_618_584
        or worker.get("model_loads") != 0
        or worker.get("simulator_starts") != 0
        or worker.get("gpu_work") != 0
        or worker.get("laptop_model_bytes") != 0
        or worker.get("automatic_retry") is not False
    ):
        raise StageError("worker aggregate contract failed")
    return observed_rows


def _verify_durable_files(
    spec: dict[str, Any], worker_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    expected = {(row["source_id"], row["path"]): row for row in spec["files"]}
    durable: list[dict[str, Any]] = []
    for stage in worker_rows:
        identity = (stage["source_id"], stage["path"])
        source_row = expected[identity]
        verified = _head_exact(stage["key"], stage["version_id"], stage)
        durable.append(
            {
                "source_id": stage["source_id"],
                "repo": stage["repo"],
                "revision": stage["revision"],
                "path": stage["path"],
                "source_integrity_kind": source_row["integrity_kind"],
                "source_integrity": source_row["integrity"],
                "exact_version_full_body_readback": True,
                "exact_version_readback_sha256": stage["readback_sha256"],
                "content_addressed_identity": stage["sha256"],
                **verified,
            }
        )
    return durable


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
    reaper_deadline: str | None = None
    started = time.monotonic()
    output_dir.mkdir(parents=True)
    try:
        rendered = _render_user_data(root)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(rendered)
            user_data = Path(handle.name)
        try:
            with _lifecycle_profile():
                instance_id = lifecycle._create_instance(spec, user_data)
        finally:
            user_data.unlink(missing_ok=True)
        with _lifecycle_profile():
            reaper_deadline = lifecycle._arm_reaper(
                instance_id, spec["compute"]["independent_reaper_minutes"]
            )
        release = {
            "schema_version": 1,
            "run_id": RUN_ID,
            "instance_id": instance_id,
            "reaper_armed": True,
            "reaper_deadline_utc": reaper_deadline,
            "automatic_retry": False,
        }
        lifecycle._put_json_object(f"{STAGE_PREFIX}/RELEASE.json", release)
        with _lifecycle_profile():
            status = lifecycle._wait_status(instance_id, timeout_seconds=6000)
            lifecycle._download_small(f"{STAGE_PREFIX}/STATUS.json", output_dir / "STATUS.json")
            lifecycle._download_small(
                f"{STAGE_PREFIX}/model-stage-receipt.json", output_dir / "worker-receipt.json"
            )
            lifecycle._download_small(f"{STAGE_PREFIX}/job.log", output_dir / "job.log")
        worker = json.loads((output_dir / "worker-receipt.json").read_text(encoding="utf-8"))
        if status.get("status") != "GREEN_PI0_P2_MODELS_STAGED_TO_DURABLE_S3" or status.get("exit_code") != 0:
            raise StageError("AWS worker terminal status is not green")
        worker_rows = _validate_worker(spec, worker)
        durable = _verify_durable_files(spec, worker_rows)
        packet = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "GREEN_PI0_P2_MODELS_DURABLE_VERSIONED_S3",
            "run_id": RUN_ID,
            "instance_id": instance_id,
            "provider": "aws_ec2_spot_CPU",
            "instance_type": spec["compute"]["instance_type"],
            "live_spot_USD_per_hour": price,
            "reaper_armed_before_release": True,
            "reaper_deadline_utc": reaper_deadline,
            "wall_seconds": time.monotonic() - started,
            "files": durable,
            "file_count": len(durable),
            "total_bytes": sum(row["bytes"] for row in durable),
            "source_body_bytes": worker["source_body_bytes"],
            "exact_version_full_body_readback_bytes": worker["s3_exact_version_readback_bytes"],
            "durable_model_versions_retained": len(durable),
            "laptop_model_bytes": 0,
            "Vast_instances_created": 0,
            "Vast_volumes_created": 0,
            "GPU_operations": 0,
            "model_loads": 0,
            "simulator_starts": 0,
            "science_items_read": 0,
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
