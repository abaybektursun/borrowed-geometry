"""Launch the one-shot PARALLAX pi0/LIBERO metadata probe on bounded AWS CPU."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from infra.aws_parallax import pi0_endpoint_metadata_probe as probe


PROFILE = "fuelos"
REGION = "us-east-1"
BUCKET = "pg-lineage-769063704696"
RUN_ID = probe.RUN_ID
SPEC_PATH = Path("studies/lineage/cross-lineage/config/parallax_pi0_endpoint_metadata_p1_v2.json")
PROBE_PATH = Path("infra/aws_parallax/pi0_endpoint_metadata_probe.py")
USER_DATA_PATH = Path("infra/aws_parallax/pi0_endpoint_metadata_user_data.sh")
SCHEDULER_ROLE = "arn:aws:iam::769063704696:role/pg-scheduler-role"
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
PREFIX = f"parallax/cloud-builder/{RUN_ID}"
INSTANCE_ROLE = "parallax-cloud-builder-role"
INSTANCE_POLICY = "parallax-cloud-builder"


class LaunchError(RuntimeError):
    pass


def _run(
    arguments: list[str], *, input_text: str | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(arguments, input=input_text, text=True, capture_output=True)
    if check and result.returncode != 0:
        tail = (result.stderr or result.stdout)[-3000:]
        raise LaunchError(f"command failed ({result.returncode}): {arguments[:4]}: {tail}")
    return result


def _aws(
    *arguments: str, input_text: str | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return _run(
        ["aws", *arguments, "--profile", PROFILE, "--region", REGION],
        input_text=input_text,
        check=check,
    )


def _aws_json(*arguments: str, check: bool = True) -> Any:
    result = _aws(*arguments, "--output", "json", check=check)
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout or "null")
    except json.JSONDecodeError as exc:
        raise LaunchError("AWS CLI returned malformed JSON") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, packet: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _bound(root: Path, row: dict[str, Any], label: str) -> Path:
    relative = Path(str(row.get("path", "")))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise LaunchError(f"unsafe bound path: {label}")
    path = (root / relative).resolve()
    if not path.is_file() or _sha256(path) != row.get("sha256"):
        raise LaunchError(f"bound artifact mismatch: {label}")
    return path


def _candidate_key(row: dict[str, Any]) -> str:
    return f"parallax/input-staging/sha256/{row['sha256']}/{Path(row['path']).name}"


def _s3_candidates(root: Path, spec: dict[str, Any]) -> list[dict[str, Any]]:
    inventory = spec["s3_inventory"]
    pg1_path = _bound(root, inventory["pg1_manifest"], "PG1 S3 manifest")
    pg1 = json.loads(pg1_path.read_text(encoding="utf-8"))
    if (
        pg1.get("status") != "FROZEN"
        or pg1.get("repo", inventory["pg1_manifest"]["repo"]) != inventory["pg1_manifest"]["repo"]
        or pg1.get("worker_snapshot_root", "").split("/snapshots/")[-1]
        != inventory["pg1_manifest"]["revision"]
        or len(pg1.get("files", [])) != 12
    ):
        raise LaunchError("PG1 S3 input manifest changed")
    pi_path = _bound(root, inventory["pi0_inventory"], "pi0 cache inventory")
    cache = json.loads(pi_path.read_text(encoding="utf-8"))
    rows = [
        row
        for row in cache.get("repositories", [])
        if row.get("repo") == inventory["pi0_inventory"]["repo"]
        and row.get("revision") == inventory["pi0_inventory"]["revision"]
    ]
    if len(rows) != 1 or len(rows[0].get("files", [])) != 4:
        raise LaunchError("pi0 inventory identity changed")
    candidates = []
    for row in pg1["files"]:
        candidates.append(
            {
                "lineage": "PG1",
                "repo": inventory["pg1_manifest"]["repo"],
                "revision": inventory["pg1_manifest"]["revision"],
                "path": row["path"],
                "bytes": row["bytes"],
                "sha256": row["sha256"],
                "key": row["key"],
                "version_id": row["version_id"],
                "historical_state": "durable_S3_exact_version",
            }
        )
    for row in rows[0]["files"]:
        candidates.append(
            {
                "lineage": "pi0",
                "repo": rows[0]["repo"],
                "revision": rows[0]["revision"],
                "path": row["path"],
                "bytes": row["bytes"],
                "sha256": row["sha256"],
                "key": _candidate_key(row),
                "version_id": None,
                "historical_state": "former_Vast_cache_inventory_not_durable_S3_claim",
            }
        )
    if len(candidates) != 16 or len({(row["lineage"], row["path"]) for row in candidates}) != 16:
        raise LaunchError("S3 candidate set changed")
    for row in candidates:
        if row["key"] != _candidate_key(row) or len(row["sha256"]) != 64 or row["bytes"] <= 0:
            raise LaunchError("malformed S3 candidate")
    return candidates


def validate_spec(root: Path, spec_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    try:
        probe.validate_spec(spec)
    except probe.ProbeError as exc:
        raise LaunchError(str(exc)) from exc
    expected_compute = {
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
        "os_shutdown_minutes": 8,
        "independent_reaper_minutes": 12,
        "automatic_retry": False,
    }
    if spec.get("compute") != expected_compute:
        raise LaunchError("P1 compute contract changed")
    if spec.get("durability") != {
        "bucket": BUCKET,
        "prefix": PREFIX,
        "versioning_required": True,
        "server_side_encryption": "AES256",
        "result_checksum_required": True,
        "status_uploaded_last": True,
        "immediate_shutdown_after_upload": True,
    }:
        raise LaunchError("P1 durability contract changed")
    if spec.get("instance_role_contract") != {
        "role": INSTANCE_ROLE,
        "inline_policy": INSTANCE_POLICY,
        "exact_object_resource": f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*",
        "required_object_actions": ["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"],
        "exact_list_prefix": "parallax/cloud-builder/*",
        "policy_mutation": False,
    }:
        raise LaunchError("P1 instance-role contract changed")
    if spec.get("s3_inventory", {}).get("operation") != "HEAD_only_no_get_object":
        raise LaunchError("P1 S3 inspection is not HEAD-only")
    for label, row in spec.get("bound_artifacts", {}).items():
        _bound(root, row, label)
    return spec, _s3_candidates(root, spec)


def _account_state() -> dict[str, Any]:
    instances = _aws_json(
        "ec2",
        "describe-instances",
        "--filters",
        "Name=instance-state-name,Values=pending,running,stopping,stopped",
        "Name=tag:Project,Values=parallax",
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
    vast_instances = json.loads(_run(["vastai", "show", "instances", "--raw"]).stdout)
    vast_volumes = json.loads(_run(["vastai", "show", "volumes", "--raw"]).stdout)
    return {
        "PARALLAX_AWS_instances": instances,
        "PARALLAX_AWS_schedules": schedules,
        "Vast_instances": vast_instances,
        "Vast_volumes": vast_volumes,
    }


def _require_zero(state: dict[str, Any]) -> None:
    if any(state.values()):
        raise LaunchError(f"cloud account is not zero: {state}")


def _require_s3_safety() -> dict[str, Any]:
    versioning = _aws_json("s3api", "get-bucket-versioning", "--bucket", BUCKET)
    public = _aws_json("s3api", "get-public-access-block", "--bucket", BUCKET)
    encryption = _aws_json("s3api", "get-bucket-encryption", "--bucket", BUCKET)
    if versioning.get("Status") != "Enabled":
        raise LaunchError("S3 versioning is not enabled")
    if not all(public["PublicAccessBlockConfiguration"].values()):
        raise LaunchError("S3 public access block is incomplete")
    algorithm = encryption["ServerSideEncryptionConfiguration"]["Rules"][0][
        "ApplyServerSideEncryptionByDefault"
    ]["SSEAlgorithm"]
    if algorithm != "AES256":
        raise LaunchError("S3 default encryption changed")
    return {"versioning": "Enabled", "public_access_blocked": True, "encryption": algorithm}


def _require_instance_role_prefix() -> dict[str, Any]:
    """Prove the attached worker role can read/write the exact frozen S3 namespace."""

    response = _aws_json(
        "iam",
        "get-role-policy",
        "--role-name",
        INSTANCE_ROLE,
        "--policy-name",
        INSTANCE_POLICY,
    )
    document = response.get("PolicyDocument") if isinstance(response, dict) else None
    statements = document.get("Statement") if isinstance(document, dict) else None
    if not isinstance(statements, list):
        raise LaunchError("instance-role inline policy is absent")
    object_arn = f"arn:aws:s3:::{BUCKET}/parallax/cloud-builder/*"
    bucket_arn = f"arn:aws:s3:::{BUCKET}"
    object_green = False
    list_green = False
    for row in statements:
        if not isinstance(row, dict) or row.get("Effect") != "Allow":
            continue
        actions = row.get("Action", [])
        if isinstance(actions, str):
            actions = [actions]
        if row.get("Resource") == object_arn and {
            "s3:GetObject",
            "s3:GetObjectVersion",
            "s3:PutObject",
        }.issubset(set(actions)):
            object_green = True
        prefixes = (
            row.get("Condition", {})
            .get("StringLike", {})
            .get("s3:prefix")
        )
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        if (
            row.get("Resource") == bucket_arn
            and "s3:ListBucket" in actions
            and isinstance(prefixes, list)
            and "parallax/cloud-builder/*" in prefixes
        ):
            list_green = True
    if not object_green or not list_green or not PREFIX.startswith("parallax/cloud-builder/"):
        raise LaunchError("instance role cannot access the exact P1 S3 prefix")
    return {
        "role": INSTANCE_ROLE,
        "inline_policy": INSTANCE_POLICY,
        "exact_object_resource": object_arn,
        "required_object_actions": ["s3:GetObject", "s3:GetObjectVersion", "s3:PutObject"],
        "exact_list_prefix": "parallax/cloud-builder/*",
        "probe_prefix": PREFIX,
        "compatible": True,
        "policy_mutation": False,
    }


def _prefix_versions() -> dict[str, Any]:
    return _aws_json(
        "s3api", "list-object-versions", "--bucket", BUCKET, "--prefix", f"{PREFIX}/"
    )


def _require_prefix_never_used() -> None:
    listing = _prefix_versions()
    if listing.get("Versions") or listing.get("DeleteMarkers"):
        raise LaunchError("one-shot P1 prefix already has object history")


def _head_candidate(row: dict[str, Any]) -> dict[str, Any]:
    arguments = [
        "s3api",
        "head-object",
        "--bucket",
        BUCKET,
        "--key",
        row["key"],
        "--checksum-mode",
        "ENABLED",
    ]
    if row.get("version_id"):
        arguments.extend(["--version-id", row["version_id"]])
    result = _aws(*arguments, "--output", "json", check=False)
    if result.returncode != 0:
        error = result.stderr + result.stdout
        if any(token in error for token in ("Not Found", "404", "NoSuchKey", "NoSuchVersion")):
            return {**row, "present": False, "exact": None, "body_read": False}
        raise LaunchError(f"S3 HEAD failed unexpectedly for {row['key']}: {error[-1000:]}")
    head = json.loads(result.stdout)
    metadata_sha = head.get("Metadata", {}).get("sha256")
    exact = (
        head.get("ContentLength") == row["bytes"]
        and head.get("ServerSideEncryption") == "AES256"
        and metadata_sha in {None, row["sha256"]}
    )
    if not exact:
        raise LaunchError(f"S3 candidate exists with mismatched identity: {row['key']}")
    return {
        **row,
        "present": True,
        "exact": True,
        "observed_version_id": head.get("VersionId"),
        "observed_bytes": head.get("ContentLength"),
        "observed_checksum_sha256_base64": head.get("ChecksumSHA256"),
        "observed_metadata_sha256": metadata_sha,
        "server_side_encryption": head.get("ServerSideEncryption"),
        "body_read": False,
    }


def _head_inputs(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [_head_candidate(row) for row in candidates]
    return {
        "operation": "HEAD_only_no_get_object",
        "rows": rows,
        "candidate_count": len(rows),
        "present_count": sum(row["present"] for row in rows),
        "PG1_present_count": sum(row["present"] for row in rows if row["lineage"] == "PG1"),
        "pi0_present_count": sum(row["present"] for row in rows if row["lineage"] == "pi0"),
        "body_bytes_read": 0,
    }


def _render_user_data(root: Path, spec_path: Path) -> str:
    text = (root / USER_DATA_PATH).read_text(encoding="utf-8")
    values = {
        "__RUN_ID__": RUN_ID,
        "__SPEC_SHA256__": _sha256(spec_path),
        "__PROBE_SHA256__": _sha256(root / PROBE_PATH),
    }
    for placeholder, value in values.items():
        text = text.replace(placeholder, value)
    if any(placeholder in text for placeholder in values):
        raise LaunchError("unresolved P1 user-data placeholder")
    if len(text.encode("utf-8")) > 15_500:
        raise LaunchError("P1 user data exceeds the EC2 safety limit")
    return text


def _instance_arguments(spec: dict[str, Any], user_data_path: Path) -> list[str]:
    compute = spec["compute"]
    tags = (
        "ResourceType=instance,Tags=[{Key=app,Value=pg-lineage},{Key=Project,Value=parallax},"
        f"{{Key=RunId,Value={RUN_ID}}},{{Key=Name,Value={RUN_ID}}}]"
    )
    mapping = json.dumps(
        [
            {
                "DeviceName": "/dev/xvda",
                "Ebs": {
                    "VolumeSize": compute["root_disk_gb"],
                    "VolumeType": compute["root_disk_type"],
                    "Encrypted": True,
                    "DeleteOnTermination": True,
                },
            }
        ],
        separators=(",", ":"),
    )
    return [
        "ec2",
        "run-instances",
        "--image-id",
        compute["ami"],
        "--instance-type",
        compute["instance_type"],
        "--subnet-id",
        compute["subnet_id"],
        "--iam-instance-profile",
        "Name=parallax-cloud-builder-profile",
        "--instance-market-options",
        "MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}",
        "--instance-initiated-shutdown-behavior",
        "terminate",
        "--metadata-options",
        "HttpTokens=required,HttpEndpoint=enabled",
        "--block-device-mappings",
        mapping,
        "--tag-specifications",
        tags,
        "--user-data",
        f"file://{user_data_path}",
        "--count",
        "1",
        "--query",
        "Instances[0].InstanceId",
    ]


def _with_rendered_user_data(root: Path, spec_path: Path):
    rendered = _render_user_data(root, spec_path)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
    try:
        handle.write(rendered)
        handle.close()
        return Path(handle.name)
    except Exception:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)
        raise


def _dry_run_instance(spec: dict[str, Any], user_data_path: Path) -> None:
    result = _aws(*_instance_arguments(spec, user_data_path), "--dry-run", check=False)
    if "DryRunOperation" not in (result.stderr + result.stdout):
        raise LaunchError(f"exact EC2 construction dry-run failed: {(result.stderr or result.stdout)[-1000:]}")


def _create_instance(spec: dict[str, Any], user_data_path: Path) -> str:
    result = _aws_json(*_instance_arguments(spec, user_data_path))
    if not isinstance(result, str) or not result.startswith("i-"):
        raise LaunchError("EC2 did not return an instance ID")
    return result


def no_create(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise LaunchError(f"refusing to overwrite no-create receipt: {output}")
    spec, candidates = validate_spec(root, spec_path)
    state = _account_state()
    _require_zero(state)
    s3_safety = _require_s3_safety()
    role_compatibility = _require_instance_role_prefix()
    _require_prefix_never_used()
    s3_inputs = _head_inputs(candidates)
    user_data = _with_rendered_user_data(root, spec_path)
    try:
        syntax = _run(["bash", "-n", str(user_data)]).returncode == 0
        _dry_run_instance(spec, user_data)
    finally:
        user_data.unlink(missing_ok=True)
    packet = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_PI0_ENDPOINT_METADATA_P1_NO_CREATE",
        "run_id": RUN_ID,
        "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
        "probe": {"path": str(PROBE_PATH), "sha256": _sha256(root / PROBE_PATH)},
        "user_data": {
            "path": str(USER_DATA_PATH),
            "sha256": _sha256(root / USER_DATA_PATH),
            "rendered_bytes": len(_render_user_data(root, spec_path).encode("utf-8")),
            "bash_syntax_green": syntax,
        },
        "s3_safety": s3_safety,
        "instance_role_prefix_compatibility": role_compatibility,
        "s3_input_inventory": s3_inputs,
        "AWS_EC2_dry_run": "GREEN_DRY_RUN_OPERATION",
        "account_before": state,
        "mutation": {
            "AWS_instances_created": 0,
            "AWS_schedules_created": 0,
            "S3_objects_written": 0,
            "external_body_bytes_read": 0,
            "model_checkpoint_package_dataset_simulator_container_bodies_read": 0,
            "laptop_heavy_bytes": 0,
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
    if (
        freeze.get("status") != "FROZEN_ONE_SHOT_PI0_METADATA_P1_AWS_CPU"
        or freeze.get("run_id") != RUN_ID
        or freeze.get("authorization")
        != {
            "paid_action": True,
            "AWS_CPU_create": True,
            "Vast_create": False,
            "H100": False,
            "model_or_checkpoint_body_read": False,
            "package_or_simulator_body_read": False,
            "dataset_read": False,
            "model_load": False,
            "training": False,
            "rollout": False,
            "confirmation_items_read": False,
            "automatic_retry": False,
        }
        or freeze.get("spec", {}).get("sha256") != _sha256(spec_path)
    ):
        raise LaunchError("exact one-shot P1 AWS CPU freeze is absent")
    for label, expected_status in (
        ("no_create", "GREEN_PI0_ENDPOINT_METADATA_P1_NO_CREATE"),
        ("planted_tests", "GREEN"),
    ):
        path = _bound(root, freeze[label], label)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("status") != expected_status or packet.get("paid_authorization") not in {False, None}:
            raise LaunchError(f"bound {label} is not green and inert")
    for label, relative in (
        ("probe", PROBE_PATH),
        ("launcher", Path("infra/aws_parallax/pi0_endpoint_metadata_launch.py")),
        ("user_data", USER_DATA_PATH),
    ):
        if freeze.get("source", {}).get(label, {}).get("sha256") != _sha256(root / relative):
            raise LaunchError(f"freeze source binding changed: {label}")
    return freeze


def _put_exact(path: Path, key: str) -> dict[str, Any]:
    sha = _sha256(path)
    checksum = base64.b64encode(bytes.fromhex(sha)).decode("ascii")
    result = _aws_json(
        "s3api",
        "put-object",
        "--bucket",
        BUCKET,
        "--key",
        key,
        "--body",
        str(path),
        "--checksum-algorithm",
        "SHA256",
        "--checksum-sha256",
        checksum,
        "--server-side-encryption",
        "AES256",
        "--metadata",
        f"sha256={sha},run-id={RUN_ID}",
    )
    if not result.get("VersionId") or result.get("ChecksumSHA256") != checksum:
        raise LaunchError(f"S3 did not durably version/checksum input: {key}")
    return {
        "key": key,
        "version_id": result["VersionId"],
        "bytes": path.stat().st_size,
        "sha256": sha,
        "checksum_sha256_base64": checksum,
        "server_side_encryption": "AES256",
    }


def _stage_inputs(root: Path, spec_path: Path) -> list[dict[str, Any]]:
    _require_prefix_never_used()
    return [
        _put_exact(spec_path, f"{PREFIX}/input/spec.json"),
        _put_exact(root / PROBE_PATH, f"{PREFIX}/input/probe.py"),
    ]


def _arm_reaper(instance_id: str, minutes: int) -> str:
    deadline = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    target = {
        "Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
        "RoleArn": SCHEDULER_ROLE,
        "Input": json.dumps({"InstanceIds": [instance_id]}, separators=(",", ":")),
        "RetryPolicy": {"MaximumEventAgeInSeconds": 60, "MaximumRetryAttempts": 0},
    }
    _aws(
        "scheduler",
        "create-schedule",
        "--name",
        SCHEDULE_NAME,
        "--schedule-expression",
        f"at({deadline.strftime('%Y-%m-%dT%H:%M:%S')})",
        "--schedule-expression-timezone",
        "UTC",
        "--flexible-time-window",
        "Mode=OFF",
        "--action-after-completion",
        "DELETE",
        "--target",
        json.dumps(target, separators=(",", ":")),
    )
    return deadline.isoformat()


def _put_release(instance_id: str, reaper_deadline: str) -> dict[str, Any]:
    packet = {
        "automatic_retry": False,
        "instance_id": instance_id,
        "reaper_armed": True,
        "reaper_deadline_utc": reaper_deadline,
        "run_id": RUN_ID,
        "schema_version": 1,
    }
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        json.dump(packet, handle, sort_keys=True, separators=(",", ":"))
        path = Path(handle.name)
    try:
        return _put_exact(path, f"{PREFIX}/RELEASE.json")
    finally:
        path.unlink(missing_ok=True)


def _head_optional(key: str) -> dict[str, Any] | None:
    result = _aws(
        "s3api", "head-object", "--bucket", BUCKET, "--key", key, "--output", "json", check=False
    )
    if result.returncode != 0:
        error = result.stderr + result.stdout
        if any(token in error for token in ("Not Found", "404", "NoSuchKey")):
            return None
        raise LaunchError(f"S3 HEAD failed unexpectedly: {error[-1000:]}")
    return json.loads(result.stdout)


def _download_small(key: str, output: Path, *, max_bytes: int) -> dict[str, Any]:
    head = _head_optional(key)
    if head is None:
        raise LaunchError(f"durable output is absent: {key}")
    if not 0 < head.get("ContentLength", 0) <= max_bytes or head.get("ServerSideEncryption") != "AES256":
        raise LaunchError(f"durable output exceeds bounds or lacks encryption: {key}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _aws("s3api", "get-object", "--bucket", BUCKET, "--key", key, str(output))
    return head


def _wait_status(instance_id: str, timeout_seconds: int = 660) -> dict[str, Any]:
    key = f"{PREFIX}/STATUS.json"
    deadline = time.monotonic() + timeout_seconds
    last_notice = 0.0
    while time.monotonic() < deadline:
        head = _head_optional(key)
        if head is not None:
            with tempfile.NamedTemporaryFile(delete=False) as handle:
                path = Path(handle.name)
            try:
                _aws("s3api", "get-object", "--bucket", BUCKET, "--key", key, str(path))
                return json.loads(path.read_text(encoding="utf-8"))
            finally:
                path.unlink(missing_ok=True)
        state = _aws_json(
            "ec2",
            "describe-instances",
            "--instance-ids",
            instance_id,
            "--query",
            "Reservations[0].Instances[0].State.Name",
        )
        if state in {"terminated", "shutting-down"}:
            raise LaunchError("AWS P1 worker terminated before durable status")
        if time.monotonic() - last_notice >= 15:
            print(f"WAITING_P1_STATUS instance={instance_id} state={state}", flush=True)
            last_notice = time.monotonic()
        time.sleep(5)
    raise LaunchError("AWS P1 worker status deadline expired")


def _verify_outputs(output_dir: Path, spec_path: Path, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    heads = {
        "result": _download_small(f"{PREFIX}/result.json", output_dir / "result.json", max_bytes=6_000_000),
        "checksums": _download_small(
            f"{PREFIX}/checksums.json", output_dir / "checksums.json", max_bytes=20_000
        ),
        "status": _download_small(f"{PREFIX}/STATUS.json", output_dir / "STATUS.json", max_bytes=20_000),
        "log": _download_small(f"{PREFIX}/job.log", output_dir / "job.log", max_bytes=2_000_000),
    }
    checksums = json.loads((output_dir / "checksums.json").read_text(encoding="utf-8"))
    result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    status = json.loads((output_dir / "STATUS.json").read_text(encoding="utf-8"))
    expected = {
        "result": {
            "bytes": (output_dir / "result.json").stat().st_size,
            "sha256": _sha256(output_dir / "result.json"),
        },
        "spec": {"bytes": spec_path.stat().st_size, "sha256": _sha256(spec_path)},
        "probe": {
            "bytes": (root / PROBE_PATH).stat().st_size,
            "sha256": _sha256(root / PROBE_PATH),
        },
    }
    if checksums != {"schema_version": 1, **expected}:
        raise LaunchError("worker checksum manifest does not bind exact result/spec/probe")
    if (
        status.get("status") != "GREEN_P1_METADATA_PROBE_COMPLETE"
        or status.get("exit_code") != 0
        or result.get("status") != "GREEN_P1_METADATA_PROBE_COMPLETE"
        or result.get("run_id") != RUN_ID
        or result.get("network", {}).get("total_bytes", 6_000_000) > 5_000_000
        or result.get("network", {}).get(
            "model_checkpoint_package_dataset_simulator_container_bodies_read", 1
        )
        != 0
        or result.get("p2_licensed") is not False
        or result.get("science_claim") is not None
    ):
        raise LaunchError("AWS P1 worker did not return an exact green bounded result")
    return result, {key: {"version_id": head.get("VersionId"), "bytes": head["ContentLength"]} for key, head in heads.items()}


def _terminate(instance_id: str | None) -> None:
    if not instance_id:
        return
    _aws("ec2", "terminate-instances", "--instance-ids", instance_id, check=False)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        state = _aws_json(
            "ec2",
            "describe-instances",
            "--instance-ids",
            instance_id,
            "--query",
            "Reservations[0].Instances[0].State.Name",
            check=False,
        )
        if state in {"terminated", None}:
            return
        time.sleep(3)
    raise LaunchError("AWS P1 instance did not terminate")


def _cleanup_schedule() -> None:
    _aws("scheduler", "delete-schedule", "--name", SCHEDULE_NAME, check=False)


def launch(
    root: Path, spec_path: Path, freeze_path: Path, output_dir: Path
) -> dict[str, Any]:
    if output_dir.exists():
        raise LaunchError(f"refusing to overwrite P1 output: {output_dir}")
    spec, candidates = validate_spec(root, spec_path)
    _validate_freeze(root, spec_path, freeze_path)
    _require_zero(_account_state())
    s3_safety = _require_s3_safety()
    role_compatibility = _require_instance_role_prefix()
    _require_prefix_never_used()
    s3_inputs = _head_inputs(candidates)
    output_dir.mkdir(parents=True)
    instance_id: str | None = None
    reaper_deadline: str | None = None
    started = time.monotonic()
    try:
        staged = _stage_inputs(root, spec_path)
        user_data = _with_rendered_user_data(root, spec_path)
        try:
            instance_id = _create_instance(spec, user_data)
        finally:
            user_data.unlink(missing_ok=True)
        reaper_deadline = _arm_reaper(instance_id, spec["compute"]["independent_reaper_minutes"])
        release = _put_release(instance_id, reaper_deadline)
        status = _wait_status(instance_id)
        if status.get("status") != "GREEN_P1_METADATA_PROBE_COMPLETE":
            try:
                _download_small(f"{PREFIX}/STATUS.json", output_dir / "STATUS.json", max_bytes=20_000)
                _download_small(f"{PREFIX}/job.log", output_dir / "job.log", max_bytes=2_000_000)
            finally:
                raise LaunchError(f"P1 worker returned terminal red status: {status}")
        result, durable = _verify_outputs(output_dir, spec_path, root)
        packet = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "GREEN_PI0_ENDPOINT_METADATA_P1_DURABLE",
            "run_id": RUN_ID,
            "instance_id": instance_id,
            "provider": "aws_ec2_spot_CPU",
            "instance_type": spec["compute"]["instance_type"],
            "wall_seconds": time.monotonic() - started,
            "reaper_armed_before_release": True,
            "reaper_deadline_utc": reaper_deadline,
            "staged_inputs": staged,
            "release": release,
            "durable_outputs": durable,
            "s3_safety": s3_safety,
            "instance_role_prefix_compatibility": role_compatibility,
            "s3_input_inventory": s3_inputs,
            "metadata_result_summary": {
                "control_repo": result["robot_positive_control"]["canonical_repo"],
                "control_revision": result["robot_positive_control"]["revision"],
                "hf_libero_version": result["hf_libero_distribution"]["selected_version"],
                "hf_libero_source_commit": (
                    result["hf_libero_source_tag"]["commit"]
                    if result["hf_libero_source_tag"] is not None
                    else None
                ),
                "unresolved_fields": result["unresolved_fields"],
                "network_request_count": result["network"]["request_count"],
                "network_total_bytes": result["network"]["total_bytes"],
            },
            "model_checkpoint_package_dataset_simulator_container_bodies_read": 0,
            "laptop_heavy_bytes": 0,
            "Vast_instances_created": 0,
            "Vast_volumes_created": 0,
            "GPU_operations": 0,
            "P2_licensed": False,
            "science_claim": None,
            "automatic_retry": False,
            "claim_boundary": spec["claim_boundary"],
        }
        _atomic_json(output_dir / "receipt.json", packet)
        return packet
    finally:
        _terminate(instance_id)
        _cleanup_schedule()
        terminal = _account_state()
        _require_zero(terminal)
        if output_dir.exists():
            _atomic_json(output_dir / "terminal-account.json", terminal)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    no = sub.add_parser("no-create")
    no.add_argument("--output", type=Path, required=True)
    go = sub.add_parser("launch")
    go.add_argument("--freeze", type=Path, required=True)
    go.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    spec_path = args.spec if args.spec.is_absolute() else root / args.spec
    if args.command == "no-create":
        output = args.output if args.output.is_absolute() else root / args.output
        packet = no_create(root, spec_path, output)
    else:
        freeze = args.freeze if args.freeze.is_absolute() else root / args.freeze
        output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
        packet = launch(root, spec_path, freeze, output)
    print(json.dumps(packet, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
