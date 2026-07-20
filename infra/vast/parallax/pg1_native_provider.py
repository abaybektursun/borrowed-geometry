"""Fixed production provider identity and fail-closed subprocess semantics.

This module never consults caller PATH, HOME, AWS profile variables, or a
caller-selected executable.  Secrets are read only from their fixed files and
are never included in returned evidence or exception text.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .artifacts import sha256_file
from .pg1_execution_capsule import (
    AWS_CLI_VERSION,
    AUTHORIZATION_BUCKET,
    AWS_CONFIG_PATH,
    AWS_CREDENTIALS_PATH,
    AWS_EXECUTABLE,
    AWS_PROFILE,
    AWS_REGION,
    EXPECTED_BUCKET_OWNER,
    PROVIDER_TIMEOUT_SECONDS,
    PYTHON_EXECUTABLE,
    RUNTIME_IMAGE,
    RUNTIME_IMAGE_RECEIPT_PATH,
    STOP_CONTEXT_RUNTIME_PATH,
    VAST_API_KEY_PATH,
    VAST_CLI_VERSION,
    VAST_EXECUTABLE,
    CapsuleError,
    canonical_bytes,
    content_sha256,
)


CONTEXT_SCHEMA = "pg1-native-production-stop-context/v1"
CONTEXT_STATUS = "ISSUED_FOR_ONE_FUTURE_PRODUCTION_INSTANCE"
CONTEXT_ISSUER = "PG1_PRODUCTION_DEPLOYMENT_CONTEXT_ISSUER_V1"
FIXED_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/nonexistent",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "AWS_PROFILE": AWS_PROFILE,
    "AWS_REGION": AWS_REGION,
    "AWS_DEFAULT_REGION": AWS_REGION,
    "AWS_CONFIG_FILE": str(AWS_CONFIG_PATH),
    "AWS_SHARED_CREDENTIALS_FILE": str(AWS_CREDENTIALS_PATH),
    "AWS_EC2_METADATA_DISABLED": "true",
}


def _digest(value: Any, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise CapsuleError(f"invalid stop-context {label} digest")
    return text


def stop_context_key(capsule_sha256: str, attempt_run_id: str) -> str:
    return (
        "parallax/authorizations/pg1-native-v3/deployment-context/"
        f"{capsule_sha256}/{attempt_run_id}.json"
    )


def validate_stop_context(
    context: dict[str, Any], *, capsule: dict[str, Any] | None = None
) -> dict[str, Any]:
    if not isinstance(context, dict) or set(context) != {
        "schema_version", "status", "content_address", "contract", "issuance"
    }:
        raise CapsuleError("production stop context envelope changed")
    contract = context.get("contract")
    if (
        context.get("schema_version") != 1
        or context.get("status") != CONTEXT_STATUS
        or not isinstance(contract, dict)
        or context.get("content_address")
        != {"algorithm": "sha256", "digest": content_sha256(contract)}
        or set(contract) != {
            "schema", "issuer", "issuer_account", "capsule_sha256",
            "attempt_run_id", "instance_id", "offer_id", "machine_id",
            "container_id", "runtime_image", "runtime_receipts", "context_key",
        }
        or contract.get("schema") != CONTEXT_SCHEMA
        or contract.get("issuer") != CONTEXT_ISSUER
        or contract.get("issuer_account") != EXPECTED_BUCKET_OWNER
        or not isinstance(contract.get("instance_id"), int)
        or contract["instance_id"] <= 0
        or not isinstance(contract.get("offer_id"), int)
        or contract["offer_id"] <= 0
        or not isinstance(contract.get("machine_id"), int)
        or contract["machine_id"] <= 0
        or not isinstance(contract.get("container_id"), str)
        or not contract["container_id"]
        or contract.get("runtime_image") != RUNTIME_IMAGE
        or contract.get("context_key")
        != stop_context_key(
            str(contract.get("capsule_sha256")), str(contract.get("attempt_run_id"))
        )
    ):
        raise CapsuleError("production stop context identity changed")
    issuance = context.get("issuance")
    if (
        not isinstance(issuance, dict)
        or set(issuance) != {
            "schema", "key", "version_id", "etag", "checksum_sha256",
            "server_side_encryption",
        }
        or issuance.get("schema") != "pg1-native-stop-context-issuance/v1"
        or issuance.get("key") != contract["context_key"]
        or issuance.get("server_side_encryption") != "AES256"
        or not all(
            isinstance(issuance.get(field), str) and issuance[field]
            for field in ("version_id", "etag", "checksum_sha256")
        )
    ):
        raise CapsuleError("production stop context issuance evidence changed")
    expected_receipts = {
        "python": (str(PYTHON_EXECUTABLE), "0755"),
        "aws": (str(AWS_EXECUTABLE), "0755"),
        "vast": (str(VAST_EXECUTABLE), "0755"),
        "aws_config": (str(AWS_CONFIG_PATH), "0400"),
        "aws_credentials": (str(AWS_CREDENTIALS_PATH), "0400"),
        "vast_api_key": (str(VAST_API_KEY_PATH), "0400"),
        "runtime_image": (str(RUNTIME_IMAGE_RECEIPT_PATH), "0400"),
    }
    receipts = contract.get("runtime_receipts")
    if not isinstance(receipts, dict) or set(receipts) != set(expected_receipts):
        raise CapsuleError("production runtime receipt set changed")
    for label, (expected_path, expected_mode) in expected_receipts.items():
        row = receipts[label]
        if (
            not isinstance(row, dict)
            or set(row) != {"path", "sha256", "mode"}
            or row.get("path") != expected_path
            or row.get("mode") != expected_mode
        ):
            raise CapsuleError(f"production {label} provenance changed")
        _digest(row.get("sha256"), label)
    if capsule is not None:
        attempt = capsule["contract"]["attempt_identity"]
        if (
            contract.get("capsule_sha256") != capsule["content_address"]["digest"]
            or contract.get("attempt_run_id") != attempt["attempt_run_id"]
        ):
            raise CapsuleError("stop context is not bound to this capsule attempt")
    return context


def load_stop_context(
    path: Path = STOP_CONTEXT_RUNTIME_PATH, *, capsule: dict[str, Any] | None = None
) -> dict[str, Any]:
    if (
        path != STOP_CONTEXT_RUNTIME_PATH
        or path.is_symlink()
        or not path.is_file()
        or stat.S_IMODE(path.stat().st_mode) != 0o400
    ):
        raise CapsuleError("fixed production stop context is absent")
    value = json.loads(path.read_text(encoding="utf-8"))
    return validate_stop_context(value, capsule=capsule)


def _secure_file(path: Path, receipt: dict[str, Any], *, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise CapsuleError(f"fixed production {label} file is absent")
    mode = stat.S_IMODE(path.stat().st_mode)
    expected_mode = int(str(receipt.get("mode", "")), 8)
    if mode != expected_mode:
        raise CapsuleError(f"fixed production {label} permissions changed")
    if sha256_file(path) != receipt.get("sha256"):
        raise CapsuleError(f"fixed production {label} provenance changed")


def aws_prefix() -> list[str]:
    return [
        str(AWS_EXECUTABLE), "--profile", "fuelos", "--region", "us-east-1"
    ]


def sts_command() -> list[str]:
    return [*aws_prefix(), "sts", "get-caller-identity"]


def stop_context_command(context: dict[str, Any], target: Path) -> list[str]:
    contract = context["contract"]
    return [
        *aws_prefix(), "s3api", "get-object",
        "--bucket", AUTHORIZATION_BUCKET,
        "--key", contract["context_key"],
        "--version-id", context["issuance"]["version_id"],
        "--checksum-mode", "ENABLED",
        "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        str(target),
    ]


def vast_version_command(api_key: str) -> list[str]:
    return [str(VAST_EXECUTABLE), "--api-key", api_key, "--version"]


def vast_show_command(instance_id: int, api_key: str) -> list[str]:
    return [
        str(VAST_EXECUTABLE), "show", "instance", str(instance_id),
        "--api-key", api_key, "--raw",
    ]


def vast_stop_command(instance_id: int, api_key: str) -> list[str]:
    return [
        str(VAST_EXECUTABLE), "stop", "instance", str(instance_id),
        "--api-key", api_key, "--raw",
    ]


def vast_destroy_command(instance_id: int, api_key: str) -> list[str]:
    return [
        str(VAST_EXECUTABLE), "destroy", "instance", str(instance_id),
        "--api-key", api_key, "--raw",
    ]


def run_text(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=PROVIDER_TIMEOUT_SECONDS,
            env=FIXED_ENV,
        )
    except subprocess.TimeoutExpired as error:
        raise CapsuleError("fixed provider command timed out") from error
    if completed.returncode != 0:
        raise CapsuleError("fixed provider command failed")
    return (completed.stdout + completed.stderr).strip()


def run_json(command: list[str]) -> dict[str, Any]:
    text = run_text(command)
    try:
        value = json.loads(text or "")
    except json.JSONDecodeError as error:
        raise CapsuleError("fixed provider returned invalid JSON") from error
    if not isinstance(value, dict):
        raise CapsuleError("fixed provider returned non-object JSON")
    return value


def _vast_semantics(
    response: dict[str, Any],
    context: dict[str, Any],
    *,
    allowed_states: set[str],
    require_full_identity: bool,
) -> dict[str, Any]:
    contract = context["contract"]
    if (
        response.get("success") is not True
        or response.get("instance_id") != contract["instance_id"]
        or response.get("state") not in allowed_states
    ):
        raise CapsuleError("Vast lifecycle success, instance, or state changed")
    if require_full_identity and (
        response.get("offer_id") != contract["offer_id"]
        or response.get("machine_id") != contract["machine_id"]
        or response.get("container_id") != contract["container_id"]
    ):
        raise CapsuleError("Vast current-instance identity changed")
    return response


def validate_vast_show(
    response: dict[str, Any], context: dict[str, Any], *, allowed_states: set[str]
) -> dict[str, Any]:
    return _vast_semantics(
        response, context, allowed_states=allowed_states, require_full_identity=True
    )


def validate_vast_mutation(
    response: dict[str, Any], context: dict[str, Any], *, allowed_states: set[str]
) -> dict[str, Any]:
    return _vast_semantics(
        response, context, allowed_states=allowed_states, require_full_identity=False
    )


def wait_vast_terminal(
    context: dict[str, Any], api_key: str, *, terminal_state: str
) -> dict[str, Any]:
    if terminal_state not in {"stopped", "destroyed"}:
        raise CapsuleError("unsupported Vast terminal state")
    last_error: Exception | None = None
    for attempt in range(1, 7):
        try:
            return validate_vast_show(
                run_json(
                    vast_show_command(context["contract"]["instance_id"], api_key)
                ),
                context,
                allowed_states={terminal_state},
            )
        except Exception as error:
            last_error = error
            if attempt < 6:
                time.sleep(2)
    raise CapsuleError("Vast instance did not reach the bound terminal state") from last_error


def load_vast_key(context: dict[str, Any]) -> str:
    receipt = context["contract"]["runtime_receipts"]["vast_api_key"]
    _secure_file(VAST_API_KEY_PATH, receipt, label="Vast API key")
    value = VAST_API_KEY_PATH.read_text(encoding="utf-8").strip()
    if not value:
        raise CapsuleError("fixed scoped Vast API key is empty")
    return value


def provider_identity_proof(
    *, capsule: dict[str, Any], context: dict[str, Any]
) -> dict[str, Any]:
    validate_stop_context(context, capsule=capsule)
    receipts = context["contract"]["runtime_receipts"]
    for label, path in (
        ("python", PYTHON_EXECUTABLE), ("aws", AWS_EXECUTABLE),
        ("vast", VAST_EXECUTABLE), ("aws_config", AWS_CONFIG_PATH),
        ("aws_credentials", AWS_CREDENTIALS_PATH),
        ("runtime_image", RUNTIME_IMAGE_RECEIPT_PATH),
    ):
        _secure_file(path, receipts[label], label=label)
    hostname = Path("/etc/hostname").read_text(encoding="utf-8").strip()
    if hostname != context["contract"]["container_id"]:
        raise CapsuleError("current container identity changed")
    if RUNTIME_IMAGE_RECEIPT_PATH.read_text(encoding="utf-8").strip() != RUNTIME_IMAGE:
        raise CapsuleError("current runtime image digest receipt changed")
    api_key = load_vast_key(context)
    with tempfile.TemporaryDirectory(prefix="pg1-stop-context-") as directory:
        context_target = Path(directory) / "context.json"
        context_response = run_json(stop_context_command(context, context_target))
        context_data = context_target.read_bytes()
    issued_context = {key: value for key, value in context.items() if key != "issuance"}
    expected_context_data = canonical_bytes(issued_context)
    if (
        context_data != expected_context_data
        or context_response.get("VersionId")
        != context["issuance"]["version_id"]
        or context_response.get("ETag") != context["issuance"]["etag"]
        or context_response.get("ChecksumSHA256")
        != base64.b64encode(hashlib.sha256(expected_context_data).digest()).decode("ascii")
        or context_response.get("ChecksumSHA256")
        != context["issuance"]["checksum_sha256"]
        or context_response.get("ServerSideEncryption") != "AES256"
        or context_response.get("ContentLength") != len(expected_context_data)
    ):
        raise CapsuleError("canonical deployment context S3 identity changed")
    aws_version = run_text([*aws_prefix(), "--version"])
    vast_version = run_text(vast_version_command(api_key))
    caller = run_json(sts_command())
    if (
        AWS_CLI_VERSION not in aws_version
        or VAST_CLI_VERSION not in vast_version
        or caller.get("Account") != EXPECTED_BUCKET_OWNER
        or not str(caller.get("Arn", "")).startswith(
            f"arn:aws:sts::{EXPECTED_BUCKET_OWNER}:assumed-role/"
            "parallax-pg1-native-executor/"
        )
    ):
        raise CapsuleError("production provider caller identity changed")
    instance = validate_vast_show(
        run_json(vast_show_command(context["contract"]["instance_id"], api_key)),
        context,
        allowed_states={"running"},
    )
    return {
        "schema": "pg1-native-production-provider-proof/v1",
        "status": "GREEN_FIXED_PROVIDER_AND_CURRENT_INSTANCE_IDENTITY",
        "capsule_sha256": capsule["content_address"]["digest"],
        "stop_context_sha256": context["content_address"]["digest"],
        "account": caller["Account"],
        "arn": caller["Arn"],
        "instance_id": instance["instance_id"],
        "offer_id": instance["offer_id"],
        "machine_id": instance["machine_id"],
        "container_id": instance["container_id"],
        "aws_version": AWS_CLI_VERSION,
        "vast_version": VAST_CLI_VERSION,
        "runtime_image": RUNTIME_IMAGE,
        "secret_logged": False,
    }
