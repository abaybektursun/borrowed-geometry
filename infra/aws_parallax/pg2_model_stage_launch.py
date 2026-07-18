"""Stage the exact PG2 checkpoint on bounded AWS CPU, never through the laptop."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import subprocess
import tempfile
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PROFILE = "fuelos"
REGION = "us-east-1"
BUCKET = "pg-lineage-769063704696"
RUN_ID = "parallax-pg2-model-s3-stage-v2"
SPEC_PATH = Path("studies/lineage/cross-lineage/config/parallax_pg2_model_s3_stage_v2.json")
USER_DATA_PATH = Path("infra/aws_parallax/pg2_model_stage_user_data.sh")
TOKEN_PATH = Path.home() / ".cache/huggingface/token"
SCHEDULER_ROLE = "arn:aws:iam::769063704696:role/pg-scheduler-role"
INSTANCE_ROLE = "parallax-cloud-builder-role"
SCHEDULE_NAME = f"parallax-reap-{RUN_ID}"
STAGE_PREFIX = f"parallax/cloud-builder/{RUN_ID}"


class StageError(RuntimeError):
    pass


def _run(arguments: list[str], *, input_text: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(arguments, input=input_text, text=True, capture_output=True)
    if check and result.returncode != 0:
        tail = (result.stderr or result.stdout)[-2000:]
        raise StageError(f"command failed ({result.returncode}): {arguments[:4]}: {tail}")
    return result


def _aws(*arguments: str, input_text: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(
        ["aws", *arguments, "--profile", PROFILE, "--region", REGION],
        input_text=input_text,
        check=check,
    )


def _aws_json(*arguments: str, input_text: str | None = None, check: bool = True) -> Any:
    result = _aws(*arguments, "--output", "json", input_text=input_text, check=check)
    if result.returncode != 0:
        return None
    return json.loads(result.stdout or "null")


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
        raise StageError(f"unsafe bound path: {label}")
    path = (root / relative).resolve()
    if not path.is_file() or _sha256(path) != row.get("sha256"):
        raise StageError(f"bound artifact mismatch: {label}")
    return path


def _final_key(row: dict[str, Any]) -> str:
    return f"parallax/input-staging/sha256/{row['sha256']}/{Path(row['path']).name}"


def validate_spec(root: Path, path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if (
        spec.get("status") != "FROZEN_BEFORE_AWS_CPU"
        or spec.get("run_id") != RUN_ID
        or spec.get("scope") != "exact_PG2_checkpoint_staging_only"
        or spec.get("source")
        != {
            "provider": "huggingface",
            "repo": "google/paligemma2-3b-pt-224",
            "revision": "96eeb174da13ca1a2b247e4d0867436296c36420",
            "authenticated_exact_revision_only": True,
        }
    ):
        raise StageError("PG2 staging identity changed")
    files = spec.get("files")
    if not isinstance(files, list) or len(files) != 9:
        raise StageError("PG2 staging file set changed")
    if sum(int(row["bytes"]) for row in files) != 6_099_504_596:
        raise StageError("PG2 staging byte total changed")
    if len({row["path"] for row in files}) != 9 or len({row["sha256"] for row in files}) != 9:
        raise StageError("PG2 staging identities are not unique")
    for row in files:
        if len(str(row["sha256"])) != 64 or int(row["bytes"]) <= 0:
            raise StageError("invalid PG2 file identity")
    if spec.get("destination") != {
        "provider": "amazon_s3",
        "aws_profile_control_plane": PROFILE,
        "region": REGION,
        "bucket": BUCKET,
        "private": True,
        "versioning_required": True,
        "server_side_encryption": "AES256",
        "full_object_SHA256_required": True,
        "final_prefix_rule": "parallax/input-staging/sha256/{sha256}/{basename}",
        "temporary_prefix": f"{STAGE_PREFIX}/files/",
    }:
        raise StageError("PG2 staging destination changed")
    compute = spec.get("compute", {})
    if compute != {
        "provider": "aws_ec2",
        "gpu": False,
        "instance_type": "t3a.small",
        "market": "spot",
        "availability_zone": "us-east-1f",
        "subnet_id": "subnet-0f8f8a2f0d08df4b5",
        "ami": "ami-0fd6240f599091088",
        "root_disk_gb": 16,
        "root_disk_type": "gp3",
        "root_disk_encrypted": True,
        "root_disk_delete_on_termination": True,
        "instance_initiated_shutdown_behavior": "terminate",
        "os_shutdown_minutes": 35,
        "independent_reaper_minutes": 45,
        "automatic_retry": False,
    }:
        raise StageError("PG2 staging compute contract changed")
    if spec.get("authorizations") != {
        "paid_action": False,
        "AWS_CPU_create": False,
        "Vast_create": False,
        "H100": False,
        "model_load": False,
        "training": False,
        "science_items_read": False,
        "confirmation_items_read": False,
    }:
        raise StageError("staging spec must not authorize paid action")
    for label, row in spec.get("bound_artifacts", {}).items():
        _bound(root, row, label)
    manifest = json.loads(
        (root / "studies/lineage/cross-lineage/results/readiness/model_cache_2026-07-15.json").read_text(
            encoding="utf-8"
        )
    )
    historical = next(
        row for row in manifest["repositories"] if row["repo"] == spec["source"]["repo"]
    )
    expected = [{key: row[key] for key in ("path", "bytes", "sha256")} for row in historical["files"]]
    if historical["revision"] != spec["source"]["revision"] or expected != files:
        raise StageError("staging file set differs from the historical exact manifest")
    return spec


def _head_huggingface(spec: dict[str, Any]) -> list[dict[str, Any]]:
    if not TOKEN_PATH.is_file() or TOKEN_PATH.stat().st_size < 8:
        raise StageError("local control plane lacks the existing Hugging Face token")
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    rows = []
    for row in spec["files"]:
        connection = http.client.HTTPSConnection("huggingface.co", timeout=20)
        path = (
            f"/google/paligemma2-3b-pt-224/resolve/{spec['source']['revision']}/"
            f"{urllib.parse.quote(row['path'])}"
        )
        connection.request("HEAD", path, headers={"Authorization": f"Bearer {token}"})
        response = connection.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        connection.close()
        observed_bytes = int(headers.get("x-linked-size", headers.get("content-length", "-1")))
        if response.status not in {200, 302}:
            raise StageError(f"Hugging Face access failed for {row['path']}: {response.status}")
        if headers.get("x-repo-commit") != spec["source"]["revision"]:
            raise StageError(f"Hugging Face revision drift: {row['path']}")
        if observed_bytes != row["bytes"]:
            raise StageError(f"Hugging Face size drift: {row['path']}")
        linked_etag = headers.get("x-linked-etag", "").strip('"')
        if linked_etag and linked_etag != row["sha256"]:
            raise StageError(f"Hugging Face linked SHA drift: {row['path']}")
        rows.append(
            {
                "path": row["path"],
                "http_status": response.status,
                "revision_exact": True,
                "bytes_exact": True,
                "linked_sha_exact": linked_etag == row["sha256"] if linked_etag else None,
                "body_downloaded": False,
            }
        )
    return rows


def _head_optional(key: str) -> dict[str, Any] | None:
    result = _aws_json("s3api", "head-object", "--bucket", BUCKET, "--key", key, check=False)
    return result


def _require_stage_prefix_never_used() -> None:
    listing = _aws_json(
        "s3api", "list-object-versions", "--bucket", BUCKET, "--prefix", f"{STAGE_PREFIX}/"
    )
    if listing.get("Versions") or listing.get("DeleteMarkers"):
        raise StageError("one-shot AWS staging prefix already has object history")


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
        raise StageError(f"cloud account is not zero: {state}")


def _require_s3_safety() -> dict[str, Any]:
    versioning = _aws_json("s3api", "get-bucket-versioning", "--bucket", BUCKET)
    public = _aws_json("s3api", "get-public-access-block", "--bucket", BUCKET)
    encryption = _aws_json("s3api", "get-bucket-encryption", "--bucket", BUCKET)
    if versioning.get("Status") != "Enabled":
        raise StageError("S3 versioning is not enabled")
    if not all(public["PublicAccessBlockConfiguration"].values()):
        raise StageError("S3 public access block is incomplete")
    algorithm = encryption["ServerSideEncryptionConfiguration"]["Rules"][0][
        "ApplyServerSideEncryptionByDefault"
    ]["SSEAlgorithm"]
    if algorithm != "AES256":
        raise StageError("S3 default encryption changed")
    return {"versioning": "Enabled", "public_access_blocked": True, "encryption": algorithm}


def no_create(root: Path, spec_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise StageError(f"refusing to overwrite no-create receipt: {output}")
    spec = validate_spec(root, spec_path)
    state = _account_state()
    _require_zero(state)
    s3 = _require_s3_safety()
    if _aws_json("ssm", "get-parameter", "--name", spec["identity_and_access"]["temporary_ssm_parameter"], check=False):
        raise StageError("temporary staging credential already exists")
    policy_names = _aws_json("iam", "list-role-policies", "--role-name", INSTANCE_ROLE)["PolicyNames"]
    if spec["identity_and_access"]["temporary_inline_policy"] in policy_names:
        raise StageError("temporary staging IAM policy already exists")
    absent = []
    _require_stage_prefix_never_used()
    for row in spec["files"]:
        final_key = _final_key(row)
        temporary_key = f"{STAGE_PREFIX}/files/{row['path']}"
        if _head_optional(final_key) is not None or _head_optional(temporary_key) is not None:
            raise StageError(f"one-shot staging key already exists: {row['path']}")
        absent.extend([final_key, temporary_key])
    hf = _head_huggingface(spec)
    rendered = _render_user_data(root, spec)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        handle.write(rendered)
        user_data = Path(handle.name)
    try:
        _dry_run_instance(spec, user_data)
    finally:
        user_data.unlink(missing_ok=True)
    packet = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_PG2_MODEL_STAGE_NO_CREATE",
        "run_id": RUN_ID,
        "spec": {"path": str(spec_path.relative_to(root)), "sha256": _sha256(spec_path)},
        "user_data": {
            "path": str((root / USER_DATA_PATH).relative_to(root)),
            "sha256": _sha256(root / USER_DATA_PATH),
            "bash_syntax_green": _run(["bash", "-n", str(root / USER_DATA_PATH)]).returncode == 0,
        },
        "huggingface_HEAD": hf,
        "s3_safety": s3,
        "AWS_EC2_dry_run": "GREEN_DRY_RUN_OPERATION",
        "absent_key_count": len(absent),
        "absent_keys": absent,
        "account_before": state,
        "mutation": {
            "AWS_instances_created": 0,
            "AWS_schedules_created": 0,
            "SSM_parameters_created": 0,
            "IAM_policies_created": 0,
            "S3_objects_written": 0,
            "model_bytes_downloaded_to_laptop": 0,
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
        freeze.get("status") != "FROZEN_ONE_SHOT_BEFORE_AWS_CPU"
        or freeze.get("run_id") != RUN_ID
        or freeze.get("authorization")
        != {
            "paid_action": True,
            "AWS_CPU_create": True,
            "Vast_create": False,
            "H100": False,
            "model_load": False,
            "training": False,
            "science_items_read": False,
            "confirmation_items_read": False,
            "automatic_retry": False,
        }
        or freeze.get("spec", {}).get("sha256") != _sha256(spec_path)
    ):
        raise StageError("exact one-shot AWS CPU freeze is absent")
    for label in ("no_create", "planted_tests"):
        path = _bound(root, freeze[label], label)
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("status") not in {"GREEN_PG2_MODEL_STAGE_NO_CREATE", "GREEN"}:
            raise StageError(f"bound {label} is not green")
        if packet.get("paid_authorization") not in {False, None}:
            raise StageError(f"bound {label} authorized paid work")
    return freeze


def _put_parameter(spec: dict[str, Any]) -> None:
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    document = {
        "Name": spec["identity_and_access"]["temporary_ssm_parameter"],
        "Description": f"Ephemeral credential for {RUN_ID}; delete after one terminal stage",
        "Value": token,
        "Type": "SecureString",
        "Tier": "Standard",
        "DataType": "text",
    }
    # AWS CLI does not accept file:///dev/stdin for this shape. Use a mode-0600
    # control-plane file, never a process argument, and remove it immediately.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        os.chmod(handle.name, 0o600)
        json.dump(document, handle, separators=(",", ":"))
        temporary = Path(handle.name)
    try:
        _aws("ssm", "put-parameter", "--cli-input-json", f"file://{temporary}")
    finally:
        temporary.unlink(missing_ok=True)


def _put_temporary_policy(spec: dict[str, Any]) -> None:
    parameter = spec["identity_and_access"]["temporary_ssm_parameter"]
    arn = f"arn:aws:ssm:{REGION}:769063704696:parameter{parameter}"
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "OneShotExactHFToken",
                "Effect": "Allow",
                "Action": "ssm:GetParameter",
                "Resource": arn,
            }
        ],
    }
    _aws(
        "iam",
        "put-role-policy",
        "--role-name",
        INSTANCE_ROLE,
        "--policy-name",
        spec["identity_and_access"]["temporary_inline_policy"],
        "--policy-document",
        json.dumps(policy, separators=(",", ":")),
    )


def _render_user_data(root: Path, spec: dict[str, Any]) -> str:
    text = (root / USER_DATA_PATH).read_text(encoding="utf-8")
    text = text.replace("__RUN_ID__", RUN_ID).replace(
        "__SSM_PARAMETER__", spec["identity_and_access"]["temporary_ssm_parameter"]
    )
    if "__RUN_ID__" in text or "__SSM_PARAMETER__" in text or "hf_" in text:
        raise StageError("unsafe or unresolved staging user data")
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


def _dry_run_instance(spec: dict[str, Any], user_data_path: Path) -> None:
    result = _aws(*_instance_arguments(spec, user_data_path), "--dry-run", check=False)
    if "DryRunOperation" not in (result.stderr + result.stdout):
        raise StageError(f"exact EC2 construction dry-run failed: {(result.stderr or result.stdout)[-1000:]}")


def _create_instance(spec: dict[str, Any], user_data_path: Path) -> str:
    result = _aws_json(*_instance_arguments(spec, user_data_path))
    if not isinstance(result, str) or not result.startswith("i-"):
        raise StageError("EC2 did not return an instance ID")
    return result


def _arm_reaper(instance_id: str, minutes: int) -> str:
    deadline = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    expression = f"at({deadline.strftime('%Y-%m-%dT%H:%M:%S')})"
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
        expression,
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


def _put_json_object(key: str, packet: dict[str, Any]) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        json.dump(packet, handle, sort_keys=True, separators=(",", ":"))
        temporary = Path(handle.name)
    try:
        return _aws_json(
            "s3api",
            "put-object",
            "--bucket",
            BUCKET,
            "--key",
            key,
            "--body",
            str(temporary),
            "--server-side-encryption",
            "AES256",
        )
    finally:
        temporary.unlink(missing_ok=True)


def _wait_status(instance_id: str, timeout_seconds: int = 2400) -> dict[str, Any]:
    key = f"{STAGE_PREFIX}/STATUS.json"
    deadline = time.monotonic() + timeout_seconds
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
            raise StageError("AWS worker terminated before durable status")
        time.sleep(5)
    raise StageError("AWS worker status deadline expired")


def _head_exact(key: str, version_id: str, row: dict[str, Any]) -> dict[str, Any]:
    head = _aws_json(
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
    if (
        head.get("ContentLength") != row["bytes"]
        or head.get("ChecksumSHA256") != expected_b64
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != row["sha256"]
    ):
        raise StageError(f"S3 object verification failed: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": row["bytes"],
        "sha256": row["sha256"],
        "checksum_sha256_base64": expected_b64,
        "server_side_encryption": "AES256",
    }


def _download_small(key: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    _aws("s3api", "get-object", "--bucket", BUCKET, "--key", key, str(output))


def _promote_files(spec: dict[str, Any], worker: dict[str, Any]) -> list[dict[str, Any]]:
    observed = {row["path"]: row for row in worker["files"]}
    if set(observed) != {row["path"] for row in spec["files"]}:
        raise StageError("worker receipt file set changed")
    finals = []
    for row in spec["files"]:
        stage = observed[row["path"]]
        _head_exact(stage["key"], stage["version_id"], row)
        final_key = _final_key(row)
        if _head_optional(final_key) is not None:
            raise StageError(f"final key appeared after one-shot release: {final_key}")
        source = urllib.parse.quote(
            f"{BUCKET}/{stage['key']}?versionId={stage['version_id']}", safe="/?=&"
        )
        copy = _aws_json(
            "s3api",
            "copy-object",
            "--bucket",
            BUCKET,
            "--key",
            final_key,
            "--copy-source",
            source,
            "--metadata-directive",
            "REPLACE",
            "--metadata",
            f"sha256={row['sha256']},source-revision={spec['source']['revision']}",
            "--checksum-algorithm",
            "SHA256",
            "--server-side-encryption",
            "AES256",
        )
        version_id = str(copy.get("VersionId", ""))
        if not version_id:
            raise StageError(f"S3 copy returned no immutable version: {row['path']}")
        finals.append({"path": row["path"], **_head_exact(final_key, version_id, row)})
    return finals


def _delete_temporary_file_versions() -> int:
    prefix = f"{STAGE_PREFIX}/files/"
    listing = _aws_json("s3api", "list-object-versions", "--bucket", BUCKET, "--prefix", prefix)
    rows = [
        {"Key": row["Key"], "VersionId": row["VersionId"]}
        for group in (listing.get("Versions", []), listing.get("DeleteMarkers", []))
        for row in group
    ]
    if rows:
        _aws_json(
            "s3api",
            "delete-objects",
            "--bucket",
            BUCKET,
            "--delete",
            json.dumps({"Objects": rows, "Quiet": True}, separators=(",", ":")),
        )
    remaining = _aws_json("s3api", "list-object-versions", "--bucket", BUCKET, "--prefix", prefix)
    if remaining.get("Versions") or remaining.get("DeleteMarkers"):
        raise StageError("temporary model object versions remain after exact final promotion")
    return len(rows)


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
        if state == "terminated" or state is None:
            return
        time.sleep(3)
    raise StageError("AWS staging instance did not terminate")


def _cleanup_control(spec: dict[str, Any]) -> None:
    _aws("scheduler", "delete-schedule", "--name", SCHEDULE_NAME, check=False)
    _aws(
        "ssm",
        "delete-parameter",
        "--name",
        spec["identity_and_access"]["temporary_ssm_parameter"],
        check=False,
    )
    _aws(
        "iam",
        "delete-role-policy",
        "--role-name",
        INSTANCE_ROLE,
        "--policy-name",
        spec["identity_and_access"]["temporary_inline_policy"],
        check=False,
    )


def launch(root: Path, spec_path: Path, freeze_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise StageError(f"refusing to overwrite staging output: {output_dir}")
    spec = validate_spec(root, spec_path)
    _validate_freeze(root, spec_path, freeze_path)
    _require_zero(_account_state())
    _require_s3_safety()
    _head_huggingface(spec)
    _require_stage_prefix_never_used()
    for row in spec["files"]:
        if _head_optional(_final_key(row)) is not None or _head_optional(
            f"{STAGE_PREFIX}/files/{row['path']}"
        ) is not None:
            raise StageError("one-shot object key is no longer absent")

    instance_id: str | None = None
    reaper_deadline: str | None = None
    started = time.monotonic()
    output_dir.mkdir(parents=True)
    try:
        _put_parameter(spec)
        _put_temporary_policy(spec)
        # Do not bill an instance while a newly attached exact-resource policy is still propagating.
        time.sleep(8)
        rendered = _render_user_data(root, spec)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(rendered)
            user_data = Path(handle.name)
        try:
            instance_id = _create_instance(spec, user_data)
        finally:
            user_data.unlink(missing_ok=True)
        reaper_deadline = _arm_reaper(instance_id, spec["compute"]["independent_reaper_minutes"])
        release = {
            "schema_version": 1,
            "run_id": RUN_ID,
            "instance_id": instance_id,
            "reaper_armed": True,
            "reaper_deadline_utc": reaper_deadline,
            "automatic_retry": False,
        }
        _put_json_object(f"{STAGE_PREFIX}/RELEASE.json", release)
        status = _wait_status(instance_id)
        _download_small(f"{STAGE_PREFIX}/STATUS.json", output_dir / "STATUS.json")
        _download_small(f"{STAGE_PREFIX}/model-stage-receipt.json", output_dir / "worker-receipt.json")
        _download_small(f"{STAGE_PREFIX}/job.log", output_dir / "job.log")
        worker = json.loads((output_dir / "worker-receipt.json").read_text(encoding="utf-8"))
        if (
            status.get("status") != "GREEN_PG2_MODEL_STAGED_TO_S3"
            or status.get("exit_code") != 0
            or worker.get("status") != "GREEN_PG2_MODEL_STAGED_TO_S3"
            or worker.get("file_count") != 9
            or worker.get("total_bytes") != 6_099_504_596
            or worker.get("laptop_model_bytes") != 0
            or worker.get("gpu_work") != 0
        ):
            raise StageError("AWS staging worker did not return an exact green result")
        finals = _promote_files(spec, worker)
        deleted = _delete_temporary_file_versions()
        packet = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "GREEN_PG2_MODEL_CONTENT_ADDRESSED_S3",
            "run_id": RUN_ID,
            "instance_id": instance_id,
            "provider": "aws_ec2_spot_CPU",
            "instance_type": spec["compute"]["instance_type"],
            "reaper_armed_before_release": True,
            "reaper_deadline_utc": reaper_deadline,
            "wall_seconds": time.monotonic() - started,
            "repo": spec["source"]["repo"],
            "revision": spec["source"]["revision"],
            "files": finals,
            "file_count": len(finals),
            "total_bytes": sum(row["bytes"] for row in finals),
            "temporary_file_versions_deleted_after_final_verification": deleted,
            "laptop_model_bytes": 0,
            "Vast_instances_created": 0,
            "Vast_volumes_created": 0,
            "GPU_operations": 0,
            "model_loads": 0,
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
        _terminate(instance_id)
        _cleanup_control(spec)
        final_state = _account_state()
        _require_zero(final_state)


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
    spec = args.spec.resolve()
    if args.command == "no-create":
        packet = no_create(root, spec, args.output.resolve())
    else:
        packet = launch(root, spec, args.freeze.resolve(), args.output_dir.resolve())
    print(json.dumps({"status": packet["status"], "run_id": RUN_ID}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
