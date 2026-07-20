#!/usr/local/bin/python3
"""Tracked fixed-layout provisioner and actual PG1 future entrypoint.

The future instance image invokes this module.  It creates the fixed directory
layout, verifies mounted secrets/context/receipts, stages the capsule-bound
source inventory from the immutable image root, writes an exact layout receipt,
and starts only the capsule's fixed bootstrap argv.  It has no provider API,
market, price, rehearsal, or caller-selected path interface.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


PYTHON_EXECUTABLE = Path("/usr/local/bin/python3")
AWS_EXECUTABLE = Path("/usr/local/bin/aws")
CAPSULE_RUNTIME_PATH = Path("/run/parallax/pg1-execution-capsule.json")
STOP_CONTEXT_RUNTIME_PATH = Path("/run/parallax/pg1-native-stop-context.json")
IMMUTABLE_IMAGE_SOURCE_ROOT = Path("/opt/parallax/image/source")
BOOTSTRAP_SOURCE_ROOT = Path("/opt/parallax/future-freeze/source")
LAYOUT_RECEIPT_PATH = Path("/run/parallax/pg1-native-deployment-layout.json")
LIFECYCLE_PATH = Path("/workspace/parallax/failure-stop-pointer.json")
DEADMAN_HEARTBEAT_PATH = Path("/workspace/parallax/pg1-native-deadman-heartbeat.json")
DEADMAN_RESULT_PATH = Path("/workspace/parallax/pg1-native-deadman-result.json")
GUARDIAN_RESULT_PATH = Path("/workspace/parallax/pg1-native-guardian-result.json")
DEADMAN_IMAGE_PATH = (
    IMMUTABLE_IMAGE_SOURCE_ROOT / "infra/vast/parallax/pg1_native_deadman.py"
)
GUARDIAN_IMAGE_PATH = (
    IMMUTABLE_IMAGE_SOURCE_ROOT / "infra/vast/parallax/pg1_native_guardian.py"
)
AUTHORIZATION_BUCKET = "pg-lineage-769063704696"
AUTHORIZATION_PREFIX = "parallax/authorizations/pg1-native-v3"
EXPECTED_BUCKET_OWNER = "769063704696"
PROVIDER_TIMEOUT_SECONDS = 30
DEADMAN_READY_SECONDS = 30
GUARDIAN_TIMEOUT_SECONDS = 10_800
BOOTSTRAP_TIMEOUT_SECONDS = 10_800 + 600
FIXED_DIRECTORIES = {
    Path("/opt/parallax/future-freeze"): 0o700,
    Path("/run/parallax"): 0o700,
    Path("/run/parallax/aws"): 0o700,
    Path("/run/secrets"): 0o700,
    Path("/workspace/parallax"): 0o700,
}
FIXED_MOUNTS = {
    CAPSULE_RUNTIME_PATH: 0o400,
    STOP_CONTEXT_RUNTIME_PATH: 0o400,
    Path("/run/parallax/aws/config"): 0o400,
    Path("/run/parallax/aws/credentials"): 0o400,
    Path("/run/secrets/pg1-native-vast-api-key"): 0o400,
    Path("/run/parallax/runtime-image-digest"): 0o400,
}


class DeploymentError(RuntimeError):
    pass


def _fixed_env(*, source_root: Path = IMMUTABLE_IMAGE_SOURCE_ROOT) -> dict[str, str]:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/nonexistent",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "AWS_PROFILE": "fuelos",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_CONFIG_FILE": "/run/parallax/aws/config",
        "AWS_SHARED_CREDENTIALS_FILE": "/run/parallax/aws/credentials",
        "AWS_EC2_METADATA_DISABLED": "true",
        "PYTHONPATH": str(source_root),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _safe_relative(value: Any) -> Path:
    path = Path(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise DeploymentError("deployment inventory contains an unsafe path")
    return path


def load_capsule_minimal() -> dict[str, Any]:
    if (
        CAPSULE_RUNTIME_PATH.is_symlink()
        or not CAPSULE_RUNTIME_PATH.is_file()
        or stat.S_IMODE(CAPSULE_RUNTIME_PATH.stat().st_mode) != 0o400
    ):
        raise DeploymentError("fixed deployment capsule mount is absent")
    try:
        capsule = json.loads(CAPSULE_RUNTIME_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DeploymentError("fixed deployment capsule is unreadable") from error
    contract = capsule.get("contract") if isinstance(capsule, dict) else None
    if (
        not isinstance(contract, dict)
        or capsule.get("content_address")
        != {
            "algorithm": "sha256",
            "digest": hashlib.sha256(_canonical_bytes(contract)).hexdigest(),
        }
    ):
        raise DeploymentError("deployment capsule content address changed")
    return capsule


def load_context_minimal() -> dict[str, Any]:
    path = STOP_CONTEXT_RUNTIME_PATH
    if (
        path.is_symlink()
        or not path.is_file()
        or stat.S_IMODE(path.stat().st_mode) != 0o400
    ):
        raise DeploymentError("fixed deployment stop context is absent")
    try:
        context = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DeploymentError("fixed deployment stop context is unreadable") from error
    contract = context.get("contract") if isinstance(context, dict) else None
    if (
        not isinstance(contract, dict)
        or context.get("content_address")
        != {
            "algorithm": "sha256",
            "digest": hashlib.sha256(_canonical_bytes(contract)).hexdigest(),
        }
        or contract.get("issuer_account") != EXPECTED_BUCKET_OWNER
        or isinstance(contract.get("instance_id"), bool)
        or not isinstance(contract.get("instance_id"), int)
        or contract["instance_id"] <= 0
        or not isinstance(contract.get("capsule_sha256"), str)
        or len(contract["capsule_sha256"]) != 64
        or not isinstance(contract.get("attempt_run_id"), str)
        or not contract["attempt_run_id"]
    ):
        raise DeploymentError("fixed deployment stop context identity changed")
    return context


def _read_lifecycle(context: dict[str, Any]) -> dict[str, Any] | None:
    if not LIFECYCLE_PATH.is_file():
        return None
    try:
        value = json.loads(LIFECYCLE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DeploymentError("local lifecycle state is unreadable") from error
    contract = context["contract"]
    if (
        not isinstance(value, dict)
        or value.get("schema") != "pg1-native-local-lifecycle/v1"
        or value.get("version") != 1
        or value.get("capsule_sha256") != contract["capsule_sha256"]
        or value.get("attempt_run_id") != contract["attempt_run_id"]
        or value.get("instance_id") != contract["instance_id"]
        or value.get("state")
        not in {
            "ARMED", "RUNNING_HEARTBEAT", "FAILURE_STOP_REQUIRED",
            "TERMINAL_STOPPED_PRESERVED", "TERMINAL_DESTROYED_DURABLE",
        }
        or isinstance(value.get("sequence"), bool)
        or not isinstance(value.get("sequence"), int)
        or value["sequence"] < 1
    ):
        raise DeploymentError("local lifecycle state identity changed")
    return value


def _transition_lifecycle(
    context: dict[str, Any],
    state: str,
    *,
    reason: str,
    terminal_receipt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically advance the attempt-bound monotonic lifecycle state."""

    prior = _read_lifecycle(context)
    prior_state = prior.get("state") if prior is not None else None
    allowed = {
        None: {"ARMED"},
        "ARMED": {"RUNNING_HEARTBEAT", "FAILURE_STOP_REQUIRED"},
        "RUNNING_HEARTBEAT": {
            "RUNNING_HEARTBEAT", "FAILURE_STOP_REQUIRED",
            "TERMINAL_STOPPED_PRESERVED", "TERMINAL_DESTROYED_DURABLE",
        },
        "FAILURE_STOP_REQUIRED": {
            "FAILURE_STOP_REQUIRED", "TERMINAL_STOPPED_PRESERVED",
            "TERMINAL_DESTROYED_DURABLE",
        },
        "TERMINAL_STOPPED_PRESERVED": {
            "TERMINAL_STOPPED_PRESERVED", "TERMINAL_DESTROYED_DURABLE"
        },
        "TERMINAL_DESTROYED_DURABLE": {"TERMINAL_DESTROYED_DURABLE"},
    }
    if state not in allowed.get(prior_state, set()):
        raise DeploymentError(f"forbidden lifecycle transition {prior_state!r}->{state}")
    if state == "TERMINAL_STOPPED_PRESERVED":
        if (
            not isinstance(terminal_receipt, dict)
            or terminal_receipt.get("receipt_durable") is not True
            or terminal_receipt.get("terminal_state") != "stopped"
        ):
            raise DeploymentError(
                "TERMINAL_STOPPED_PRESERVED requires a durable verified STOP receipt"
            )
    if state == "TERMINAL_DESTROYED_DURABLE":
        if (
            not isinstance(terminal_receipt, dict)
            or terminal_receipt.get("receipt_durable") is not True
            or terminal_receipt.get("terminal_state") != "destroyed"
            or terminal_receipt.get("destroy_gate")
            not in {
                "COMPLETE_ARTIFACT_DURABILITY",
                "PRE_SCIENCE_ZERO_BODY_DURABILITY",
            }
        ):
            raise DeploymentError(
                "TERMINAL_DESTROYED_DURABLE requires a durable backend destroy gate"
            )
    value = {
        "schema": "pg1-native-local-lifecycle/v1",
        "version": 1,
        "state": state,
        "sequence": 1 if prior is None else prior["sequence"] + 1,
        "capsule_sha256": context["contract"]["capsule_sha256"],
        "attempt_run_id": context["contract"]["attempt_run_id"],
        "instance_id": context["contract"]["instance_id"],
        "stop_context_sha256": context["content_address"]["digest"],
        "previous_sha256": (
            None if prior is None else hashlib.sha256(_canonical_bytes(prior)).hexdigest()
        ),
        "reason": reason,
        "wall_time_unix": time.time(),
        "terminal_receipt_sha256": (
            None
            if terminal_receipt is None
            else hashlib.sha256(_canonical_bytes(terminal_receipt)).hexdigest()
        ),
    }
    LIFECYCLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{LIFECYCLE_PATH.name}.", dir=LIFECYCLE_PATH.parent
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o400)
        os.replace(temporary, LIFECYCLE_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    return value


def bootstrap_command(capsule: dict[str, Any]) -> list[str]:
    expected = [
        str(PYTHON_EXECUTABLE), "-m", "infra.vast.parallax.pg1_native_bootstrap",
        "--deploy", "--capsule", str(CAPSULE_RUNTIME_PATH),
        "--stop-context", str(STOP_CONTEXT_RUNTIME_PATH),
    ]
    if capsule["contract"]["entrypoints"].get("bootstrap_argv") != expected:
        raise DeploymentError("capsule bootstrap argv changed")
    return expected


def deadman_command(capsule: dict[str, Any]) -> list[str]:
    expected = [
        str(DEADMAN_IMAGE_PATH),
        "--deadman",
        "--stop-context",
        str(STOP_CONTEXT_RUNTIME_PATH),
    ]
    if capsule["contract"]["entrypoints"].get("deadman_argv") != expected:
        raise DeploymentError("capsule external deadman argv changed")
    return expected


def _start_deadman(capsule: dict[str, Any]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        deadman_command(capsule),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(IMMUTABLE_IMAGE_SOURCE_ROOT),
        env=_fixed_env(),
        start_new_session=True,
        close_fds=True,
        text=True,
    )


def _wait_deadman_armed(
    context: dict[str, Any], process: subprocess.Popen[str]
) -> dict[str, Any]:
    deadline = time.monotonic() + DEADMAN_READY_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise DeploymentError("external deadman exited before arming")
        if DEADMAN_HEARTBEAT_PATH.is_file():
            try:
                value = json.loads(DEADMAN_HEARTBEAT_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                value = None
            contract = context["contract"]
            if (
                isinstance(value, dict)
                and value.get("capsule_sha256") == contract["capsule_sha256"]
                and value.get("attempt_run_id") == contract["attempt_run_id"]
                and value.get("instance_id") == contract["instance_id"]
                and value.get("destroy_authority") is False
            ):
                return value
        time.sleep(0.25)
    raise DeploymentError("external deadman did not arm before bootstrap")


def _lease_key(context: dict[str, Any]) -> str:
    contract = context["contract"]
    return (
        f"{AUTHORIZATION_PREFIX}/deadman-leases/{contract['capsule_sha256']}/"
        f"{contract['attempt_run_id']}.json"
    )


def _publish_lease(
    context: dict[str, Any], lifecycle: dict[str, Any]
) -> dict[str, Any]:
    contract = context["contract"]
    now = time.time()
    payload = {
        "schema": "pg1-native-external-deadman-lease/v1",
        "status": lifecycle["state"],
        "version": lifecycle["version"],
        "sequence": lifecycle["sequence"],
        "capsule_sha256": contract["capsule_sha256"],
        "attempt_run_id": contract["attempt_run_id"],
        "instance_id": contract["instance_id"],
        "stop_context_sha256": context["content_address"]["digest"],
        "local_lifecycle_sha256": hashlib.sha256(
            _canonical_bytes(lifecycle)
        ).hexdigest(),
        "issued_unix": now,
        "hard_stop_unix": now + GUARDIAN_TIMEOUT_SECONDS,
        "heartbeat_stale_seconds": 30,
        "destroy_authority": False,
    }
    data = _canonical_bytes(payload)
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    with tempfile.TemporaryDirectory(prefix="pg1-deadman-lease-") as directory:
        body = Path(directory) / "lease.json"
        body.write_bytes(data)
        command = [
            str(AWS_EXECUTABLE), "--profile", "fuelos", "--region", "us-east-1",
            "s3api", "put-object", "--bucket", AUTHORIZATION_BUCKET,
            "--key", _lease_key(context), "--body", str(body),
            "--checksum-algorithm", "SHA256", "--checksum-sha256", checksum,
            "--content-length", str(len(data)), "--content-type", "application/json",
            "--server-side-encryption", "AES256", "--metadata", json.dumps(
                {
                    "capsule-sha256": contract["capsule_sha256"],
                    "attempt-run-id": contract["attempt_run_id"],
                    "instance-id": str(contract["instance_id"]),
                    "object-kind": "external-deadman-lease",
                }, sort_keys=True, separators=(",", ":")
            ), "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        ]
        try:
            completed = subprocess.run(
                command, check=False, capture_output=True, text=True,
                timeout=PROVIDER_TIMEOUT_SECONDS, cwd=str(IMMUTABLE_IMAGE_SOURCE_ROOT),
                env=_fixed_env(),
            )
        except subprocess.TimeoutExpired as error:
            raise DeploymentError("external deadman lease upload timed out") from error
    if completed.returncode != 0:
        raise DeploymentError("external deadman lease upload failed")
    try:
        response = json.loads(completed.stdout or "")
    except json.JSONDecodeError as error:
        raise DeploymentError("external deadman lease response malformed") from error
    if (
        not isinstance(response, dict)
        or response.get("ChecksumSHA256") != checksum
        or response.get("ServerSideEncryption") != "AES256"
        or not response.get("VersionId")
        or not response.get("ETag")
    ):
        raise DeploymentError("external deadman lease upload unverified")
    return {**payload, "s3_version_id": str(response["VersionId"])}


def _fallback_bootstrap_command() -> list[str]:
    """Still enter pointer-first bootstrap when source layout validation fails."""

    return [
        str(PYTHON_EXECUTABLE), "-m", "infra.vast.parallax.pg1_native_bootstrap",
        "--deploy", "--capsule", str(CAPSULE_RUNTIME_PATH),
        "--stop-context", str(STOP_CONTEXT_RUNTIME_PATH),
    ]


def _ensure_layout() -> None:
    for path, mode in FIXED_DIRECTORIES.items():
        path.mkdir(parents=True, exist_ok=True, mode=mode)
        os.chmod(path, mode)
        if path.is_symlink() or not path.is_dir() or stat.S_IMODE(path.stat().st_mode) != mode:
            raise DeploymentError(f"fixed deployment directory changed: {path}")
    for path, mode in FIXED_MOUNTS.items():
        if (
            path.is_symlink()
            or not path.is_file()
            or stat.S_IMODE(path.stat().st_mode) != mode
        ):
            raise DeploymentError(f"fixed deployment mount changed: {path}")


def _verify_context_receipts(context: dict[str, Any]) -> None:
    contract = context.get("contract") if isinstance(context, dict) else None
    receipts = contract.get("runtime_receipts") if isinstance(contract, dict) else None
    expected = {
        "python": Path("/usr/local/bin/python3"),
        "aws": Path("/usr/local/bin/aws"),
        "vast": Path("/usr/local/bin/vastai"),
        "aws_config": Path("/run/parallax/aws/config"),
        "aws_credentials": Path("/run/parallax/aws/credentials"),
        "vast_api_key": Path("/run/secrets/pg1-native-vast-api-key"),
        "runtime_image": Path("/run/parallax/runtime-image-digest"),
    }
    if not isinstance(receipts, dict) or set(receipts) != set(expected):
        raise DeploymentError("deployment receipt inventory changed")
    for label, path in expected.items():
        receipt = receipts[label]
        if (
            not isinstance(receipt, dict)
            or receipt.get("path") != str(path)
            or receipt.get("mode") not in {"0755", "0400"}
            or path.is_symlink()
            or not path.is_file()
            or stat.S_IMODE(path.stat().st_mode) != int(receipt["mode"], 8)
            or _sha256(path) != receipt.get("sha256")
        ):
            raise DeploymentError(f"deployment {label} provenance changed")


def _inventory(capsule: dict[str, Any]) -> dict[Path, str]:
    values: dict[Path, str] = {}
    for row in capsule["contract"]["artifacts"].values():
        values[_safe_relative(row["path"])] = str(row["sha256"])
    for path, digest in capsule["contract"]["runtime_wiring"].items():
        values[_safe_relative(path)] = str(digest)
    return values


def stage_exact_runtime(capsule: dict[str, Any]) -> dict[str, Any]:
    if BOOTSTRAP_SOURCE_ROOT.exists():
        raise DeploymentError("refusing to merge fixed bootstrap source root")
    if IMMUTABLE_IMAGE_SOURCE_ROOT.is_symlink() or not IMMUTABLE_IMAGE_SOURCE_ROOT.is_dir():
        raise DeploymentError("immutable image source root is absent")
    rows: list[dict[str, Any]] = []
    try:
        for relative, expected_sha256 in sorted(
            _inventory(capsule).items(), key=lambda item: str(item[0])
        ):
            source = IMMUTABLE_IMAGE_SOURCE_ROOT / relative
            target = BOOTSTRAP_SOURCE_ROOT / relative
            if source.is_symlink() or not source.is_file() or _sha256(source) != expected_sha256:
                raise DeploymentError(f"immutable deployment source changed: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
            os.chmod(target, 0o400)
            if _sha256(target) != expected_sha256:
                raise DeploymentError(f"staged deployment source changed: {relative}")
            rows.append(
                {
                    "path": str(relative),
                    "sha256": expected_sha256,
                    "bytes": target.stat().st_size,
                    "mode": "0400",
                }
            )
    except Exception:
        shutil.rmtree(BOOTSTRAP_SOURCE_ROOT, ignore_errors=True)
        raise
    return {
        "schema": "pg1-native-deployment-layout-receipt/v1",
        "status": "FIXED_LAYOUT_AND_EXACT_RUNTIME_STAGED",
        "capsule_sha256": capsule["content_address"]["digest"],
        "immutable_source_root": str(IMMUTABLE_IMAGE_SOURCE_ROOT),
        "bootstrap_source_root": str(BOOTSTRAP_SOURCE_ROOT),
        "directories": {str(path): f"{mode:04o}" for path, mode in FIXED_DIRECTORIES.items()},
        "mounts": {str(path): f"{mode:04o}" for path, mode in FIXED_MOUNTS.items()},
        "files": rows,
        "file_count": len(rows),
        "bootstrap_argv": bootstrap_command(capsule),
        "provider_calls": 0,
    }


def _write_receipt(receipt: dict[str, Any]) -> None:
    if LAYOUT_RECEIPT_PATH.exists():
        raise DeploymentError("refusing to overwrite deployment layout receipt")
    data = _canonical_bytes(receipt)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{LAYOUT_RECEIPT_PATH.name}.", dir=LAYOUT_RECEIPT_PATH.parent
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o400)
        os.replace(temporary, LAYOUT_RECEIPT_PATH)
    finally:
        temporary.unlink(missing_ok=True)


def validate_layout_receipt(capsule: dict[str, Any]) -> dict[str, Any]:
    """Recheck the exact provisioned layout before bootstrap imports runtime owners."""

    if (
        LAYOUT_RECEIPT_PATH.is_symlink()
        or not LAYOUT_RECEIPT_PATH.is_file()
        or stat.S_IMODE(LAYOUT_RECEIPT_PATH.stat().st_mode) != 0o400
    ):
        raise DeploymentError("fixed deployment layout receipt is absent")
    try:
        receipt = json.loads(LAYOUT_RECEIPT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DeploymentError("fixed deployment layout receipt is unreadable") from error
    expected_paths = {
        str(path): digest for path, digest in _inventory(capsule).items()
    }
    rows = receipt.get("files") if isinstance(receipt, dict) else None
    observed = {
        str(row.get("path")): str(row.get("sha256"))
        for row in rows
        if isinstance(row, dict)
    } if isinstance(rows, list) else {}
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {
            "schema", "status", "capsule_sha256", "immutable_source_root",
            "bootstrap_source_root", "directories", "mounts", "files",
            "file_count", "bootstrap_argv", "provider_calls",
        }
        or receipt.get("schema") != "pg1-native-deployment-layout-receipt/v1"
        or receipt.get("status") != "FIXED_LAYOUT_AND_EXACT_RUNTIME_STAGED"
        or receipt.get("capsule_sha256") != capsule["content_address"]["digest"]
        or receipt.get("immutable_source_root") != str(IMMUTABLE_IMAGE_SOURCE_ROOT)
        or receipt.get("bootstrap_source_root") != str(BOOTSTRAP_SOURCE_ROOT)
        or receipt.get("directories")
        != {str(path): f"{mode:04o}" for path, mode in FIXED_DIRECTORIES.items()}
        or receipt.get("mounts")
        != {str(path): f"{mode:04o}" for path, mode in FIXED_MOUNTS.items()}
        or receipt.get("file_count") != len(expected_paths)
        or observed != expected_paths
        or receipt.get("bootstrap_argv") != bootstrap_command(capsule)
        or receipt.get("provider_calls") != 0
    ):
        raise DeploymentError("deployment layout receipt identity changed")
    for row in rows:
        if (
            set(row) != {"path", "sha256", "bytes", "mode"}
            or row.get("mode") != "0400"
            or not isinstance(row.get("bytes"), int)
            or row["bytes"] < 0
        ):
            raise DeploymentError("deployment staged file receipt changed")
        target = BOOTSTRAP_SOURCE_ROOT / _safe_relative(row["path"])
        if (
            target.is_symlink()
            or not target.is_file()
            or stat.S_IMODE(target.stat().st_mode) != 0o400
            or target.stat().st_size != row["bytes"]
            or _sha256(target) != row["sha256"]
        ):
            raise DeploymentError("deployment staged runtime verification changed")
    return receipt


def _verify_absolute_entries(capsule: dict[str, Any]) -> None:
    wiring = capsule["contract"]["runtime_wiring"]
    expected = {
        IMMUTABLE_IMAGE_SOURCE_ROOT / "infra/vast/parallax/pg1_native_deployment.py":
            wiring["infra/vast/parallax/pg1_native_deployment.py"],
        DEADMAN_IMAGE_PATH: wiring["infra/vast/parallax/pg1_native_deadman.py"],
    }
    for path, digest in expected.items():
        if (
            path.is_symlink()
            or not path.is_file()
            or stat.S_IMODE(path.stat().st_mode) != 0o755
            or _sha256(path) != digest
        ):
            raise DeploymentError(f"absolute executable identity changed: {path}")


def _read_terminal_result(context: dict[str, Any]) -> dict[str, Any] | None:
    contract = context["contract"]
    for path in (DEADMAN_RESULT_PATH, GUARDIAN_RESULT_PATH):
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DeploymentError("supervised terminal result is unreadable") from error
        if (
            not isinstance(value, dict)
            or value.get("capsule_sha256") != contract["capsule_sha256"]
            or value.get("attempt_run_id") != contract["attempt_run_id"]
            or value.get("instance_id") != contract["instance_id"]
            or value.get("receipt_durable") is not True
            or value.get("terminal_state") != "stopped"
        ):
            raise DeploymentError("supervised terminal result identity changed")
        return value
    return None


def _start_failure_bootstrap() -> subprocess.Popen[str]:
    return subprocess.Popen(
        _fallback_bootstrap_command(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(IMMUTABLE_IMAGE_SOURCE_ROOT),
        env=_fixed_env(
            source_root=(
                BOOTSTRAP_SOURCE_ROOT
                if (
                    BOOTSTRAP_SOURCE_ROOT
                    / "infra/vast/parallax/pg1_native_bootstrap.py"
                ).is_file()
                else IMMUTABLE_IMAGE_SOURCE_ROOT
            )
        ),
        start_new_session=True,
        close_fds=True,
        text=True,
    )


def _supervise_deadman_terminal(
    context: dict[str, Any], process: subprocess.Popen[str] | None
) -> dict[str, Any]:
    """Never expire unverified; restart the absolute deadman if necessary."""

    current = process
    failure_bootstrap: subprocess.Popen[str] | None = None
    while True:
        result = _read_terminal_result(context)
        if result is not None:
            return result
        if current is None or current.poll() is not None:
            try:
                capsule = load_capsule_minimal()
                current = _start_deadman(capsule)
            except BaseException:
                current = None
                if failure_bootstrap is None or failure_bootstrap.poll() is not None:
                    try:
                        failure_bootstrap = _start_failure_bootstrap()
                    except BaseException:
                        failure_bootstrap = None
        time.sleep(1)


def provision_and_launch(
    *,
    capsule: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
    deadman: subprocess.Popen[str] | None = None,
) -> int:
    capsule = load_capsule_minimal() if capsule is None else capsule
    context = load_context_minimal() if context is None else context
    _ensure_layout()
    _verify_absolute_entries(capsule)
    if deadman is None:
        lifecycle = _read_lifecycle(context)
        if lifecycle is None:
            lifecycle = _transition_lifecycle(
                context, "ARMED", reason="PROVISIONER_ARMED_BEFORE_BOOTSTRAP"
            )
        deadman = _start_deadman(capsule)
        _wait_deadman_armed(context, deadman)
        _publish_lease(context, lifecycle)
    _verify_context_receipts(context)
    receipt = stage_exact_runtime(capsule)
    _write_receipt(receipt)
    running = _transition_lifecycle(
        context, "RUNNING_HEARTBEAT", reason="FIXED_LAYOUT_VERIFIED_BOOTSTRAP_STARTING"
    )
    _publish_lease(context, running)
    process = subprocess.Popen(
        bootstrap_command(capsule),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(IMMUTABLE_IMAGE_SOURCE_ROOT),
        env=_fixed_env(source_root=BOOTSTRAP_SOURCE_ROOT),
        close_fds=True,
        text=True,
    )
    while process.poll() is None:
        if deadman.poll() is not None and _read_terminal_result(context) is None:
            raise DeploymentError("external deadman exited while bootstrap was live")
        time.sleep(1)
    if process.returncode != 0:
        raise DeploymentError("supervised bootstrap exited nonzero")
    terminal = _supervise_deadman_terminal(context, deadman)
    stopped = _transition_lifecycle(
        context,
        "TERMINAL_STOPPED_PRESERVED",
        reason="PROVIDER_CONFIRMED_NONBILLABLE_STOP_SCRATCH_PRESERVED",
        terminal_receipt=terminal,
    )
    _publish_lease(context, stopped)
    return 0


def main(argv: list[str] | None = None) -> int:
    context = load_context_minimal()
    capsule = load_capsule_minimal()
    lifecycle = _transition_lifecycle(
        context, "ARMED", reason="OUTER_ABSOLUTE_ENTRY_ARMED_BEFORE_CLI"
    )
    deadman: subprocess.Popen[str] | None = None
    try:
        _verify_absolute_entries(capsule)
        deadman = _start_deadman(capsule)
        _wait_deadman_armed(context, deadman)
        _publish_lease(context, lifecycle)
        parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
        parser.add_argument("--launch", action="store_true")
        parser.add_argument("--capsule", type=Path)
        parser.add_argument("--stop-context", type=Path)
        args = parser.parse_args(argv)
        if (
            not args.launch
            or args.capsule != CAPSULE_RUNTIME_PATH
            or args.stop_context != STOP_CONTEXT_RUNTIME_PATH
        ):
            raise DeploymentError("production deployment argv changed")
        return provision_and_launch(capsule=capsule, context=context, deadman=deadman)
    except BaseException as error:
        failed = _transition_lifecycle(
            context, "FAILURE_STOP_REQUIRED", reason=type(error).__name__
        )
        try:
            _publish_lease(context, failed)
        except BaseException:
            pass
        try:
            _start_failure_bootstrap()
        except BaseException:
            pass
        # The local lifecycle state makes STOP immediate even during S3 loss.
        # Keep the independent deadman alive until a durable terminal receipt.
        terminal = _supervise_deadman_terminal(context, deadman)
        stopped = _transition_lifecycle(
            context,
            "TERMINAL_STOPPED_PRESERVED",
            reason="PROVIDER_CONFIRMED_NONBILLABLE_STOP_SCRATCH_PRESERVED",
            terminal_receipt=terminal,
        )
        _publish_lease(context, stopped)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
