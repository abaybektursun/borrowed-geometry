#!/usr/local/bin/python3
"""Outside-worker PG1 control-plane STOP deadman.

The gateway starts this executable and verifies its conditional S3 arm receipt
before any worker create command.  It uses control-plane-only AWS/Vast paths,
never imports worker modules, and requires three consecutive canonical STOP
terminal observations before persisting completion.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import stat
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


AWS = Path("/opt/parallax/control/bin/aws")
VAST = Path("/opt/parallax/control/bin/vastai")
AWS_CONFIG = Path("/run/parallax/control-plane/aws/config")
AWS_CREDENTIALS = Path("/run/parallax/control-plane/aws/credentials")
VAST_KEY = Path("/run/secrets/pg1-native-control-plane-vast-api-key")
ARM_ACK = Path("/run/parallax/control-plane/pg1-deadman-arm-ack.json")
BUCKET = "pg-lineage-769063704696"
PREFIX = "parallax/authorizations/pg1-native-v3"
OWNER = "769063704696"
POLL_SECONDS = 5
TIMEOUT_SECONDS = 30
TERMINAL_OBSERVATIONS = 3


class ControlDeadmanError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_bytes(value)); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, 0o400)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def fixed_env() -> dict[str, str]:
    return {
        "PATH": "/opt/parallax/control/bin:/usr/bin:/bin",
        "HOME": "/nonexistent",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "AWS_PROFILE": "pg1-control-deadman",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_CONFIG_FILE": str(AWS_CONFIG),
        "AWS_SHARED_CREDENTIALS_FILE": str(AWS_CREDENTIALS),
        "AWS_EC2_METADATA_DISABLED": "true",
        "PYTHONPATH": "/opt/parallax/control/source",
    }


def _load_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != 0o400:
        raise ControlDeadmanError(f"fixed control-plane file changed: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ControlDeadmanError(f"control-plane JSON unreadable: {path}") from error
    if not isinstance(value, dict):
        raise ControlDeadmanError("control-plane JSON must be an object")
    return value


def _identity(capsule: dict[str, Any]) -> tuple[str, str]:
    contract = capsule.get("contract") if isinstance(capsule, dict) else None
    if (
        not isinstance(contract, dict)
        or capsule.get("content_address")
        != {
            "algorithm": "sha256",
            "digest": hashlib.sha256(canonical_bytes(contract)).hexdigest(),
        }
    ):
        raise ControlDeadmanError("control deadman capsule address changed")
    return (
        str(capsule["content_address"]["digest"]),
        str(contract["attempt_identity"]["attempt_run_id"]),
    )


def aws_prefix() -> list[str]:
    return [str(AWS), "--profile", "pg1-control-deadman", "--region", "us-east-1"]


def lease_key(capsule: dict[str, Any]) -> str:
    digest, attempt = _identity(capsule)
    return f"{PREFIX}/external-deadman-leases/{digest}/{attempt}.json"


def heartbeat_key(capsule: dict[str, Any]) -> str:
    digest, attempt = _identity(capsule)
    return f"{PREFIX}/deadman-heartbeats/{digest}/{attempt}.json"


def stop_attempt_key(capsule: dict[str, Any]) -> str:
    digest, attempt = _identity(capsule)
    return f"{PREFIX}/external-deadman-stop-attempts/{digest}/{attempt}.json"


def arm_command(capsule: dict[str, Any], body: Path, *, prior_etag: str | None) -> list[str]:
    data = body.read_bytes()
    digest, attempt = _identity(capsule)
    condition = ["--if-none-match", "*"] if prior_etag is None else ["--if-match", prior_etag]
    return [
        *aws_prefix(), "s3api", "put-object", "--bucket", BUCKET,
        "--key", lease_key(capsule), "--body", str(body), *condition,
        "--checksum-algorithm", "SHA256",
        "--checksum-sha256", base64.b64encode(hashlib.sha256(data).digest()).decode("ascii"),
        "--content-length", str(len(data)), "--content-type", "application/json",
        "--server-side-encryption", "AES256",
        "--metadata", json.dumps(
            {"capsule-sha256": digest, "attempt-run-id": attempt,
             "object-kind": "external-control-deadman-lease"},
            sort_keys=True, separators=(",", ":")
        ), "--expected-bucket-owner", OWNER,
    ]


def vast_show_command(instance_id: int, api_key: str) -> list[str]:
    return [str(VAST), "show", "instance", str(instance_id), "--api-key", api_key, "--raw"]


def vast_stop_command(instance_id: int, api_key: str) -> list[str]:
    return [str(VAST), "stop", "instance", str(instance_id), "--api-key", api_key, "--raw"]


def s3_get_command(key: str, target: Path) -> list[str]:
    return [
        *aws_prefix(), "s3api", "get-object", "--bucket", BUCKET, "--key", key,
        "--checksum-mode", "ENABLED", "--expected-bucket-owner", OWNER, str(target),
    ]


def _probe_s3(key: str) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix="pg1-control-deadman-watch-") as directory:
        target = Path(directory) / "value.json"
        result = _run(s3_get_command(key, target))
        if result.returncode != 0:
            return None
        try:
            response = json.loads(result.stdout or "{}")
            data = target.read_bytes()
            value = json.loads(data)
        except (OSError, json.JSONDecodeError) as error:
            raise ControlDeadmanError("control deadman S3 watch malformed") from error
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    if response.get("ChecksumSHA256") != checksum or not response.get("ETag"):
        raise ControlDeadmanError("control deadman S3 watch checksum changed")
    return value if isinstance(value, dict) else None


def _api_key() -> str:
    if VAST_KEY.is_symlink() or not VAST_KEY.is_file() or stat.S_IMODE(VAST_KEY.stat().st_mode) != 0o400:
        raise ControlDeadmanError("control-plane Vast key changed")
    value = VAST_KEY.read_text(encoding="utf-8").strip()
    if not value:
        raise ControlDeadmanError("control-plane Vast key is empty")
    return value


def parse_show(stdout: str, instance_id: int) -> str | None:
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as error:
        raise ControlDeadmanError("control-plane Vast show malformed") from error
    rows = value if isinstance(value, list) else [value]
    matches = [row for row in rows if isinstance(row, dict) and row.get("id") == instance_id]
    if not matches:
        return None
    if len(matches) != 1:
        raise ControlDeadmanError("control-plane Vast show identity ambiguous")
    state = matches[0].get("actual_status", matches[0].get("cur_state"))
    if not isinstance(state, str):
        raise ControlDeadmanError("control-plane Vast state absent")
    return state.lower()


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, env=fixed_env(), cwd="/opt/parallax/control/source",
        )
    except subprocess.TimeoutExpired as error:
        raise ControlDeadmanError("control-plane command timed out") from error


def persist_stop_intent(
    capsule: dict[str, Any], instance_id: int, sequence: int,
    *, prior_etag: str | None,
) -> dict[str, Any]:
    digest, attempt = _identity(capsule)
    payload = {
        "schema": "pg1-native-external-control-stop-attempt/v1",
        "status": "STOP_INTENT_DURABLE_BEFORE_MUTATION",
        "sequence": sequence,
        "capsule_sha256": digest,
        "attempt_run_id": attempt,
        "instance_id": instance_id,
        "destroy_authority": False,
        "wall_time_unix": time.time(),
    }
    data = canonical_bytes(payload)
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    condition = (
        ["--if-none-match", "*"] if prior_etag is None
        else ["--if-match", prior_etag]
    )
    with tempfile.TemporaryDirectory(prefix="pg1-control-stop-intent-") as directory:
        body = Path(directory) / "intent.json"
        body.write_bytes(data)
        command = [
            *aws_prefix(), "s3api", "put-object", "--bucket", BUCKET,
            "--key", stop_attempt_key(capsule), "--body", str(body), *condition,
            "--checksum-algorithm", "SHA256", "--checksum-sha256", checksum,
            "--content-length", str(len(data)), "--content-type", "application/json",
            "--server-side-encryption", "AES256", "--metadata", json.dumps(
                {"capsule-sha256": digest, "attempt-run-id": attempt,
                 "instance-id": str(instance_id),
                 "object-kind": "external-control-stop-attempt"},
                sort_keys=True, separators=(",", ":")
            ), "--expected-bucket-owner", OWNER,
        ]
        result = _run(command)
    if result.returncode != 0:
        raise ControlDeadmanError("control-plane STOP intent persistence failed")
    try:
        response = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as error:
        raise ControlDeadmanError("control-plane STOP intent response malformed") from error
    if (
        response.get("ChecksumSHA256") != checksum
        or response.get("ServerSideEncryption") != "AES256"
        or not response.get("ETag")
        or not response.get("VersionId")
    ):
        raise ControlDeadmanError("control-plane STOP intent durability unverified")
    return {
        **payload, "etag": str(response["ETag"]),
        "version_id": str(response["VersionId"]),
    }


def arm(capsule: dict[str, Any], transaction: Path) -> dict[str, Any]:
    digest, attempt = _identity(capsule)
    payload = {
        "schema": "pg1-native-external-control-deadman-lease/v1",
        "status": "ARMED_BEFORE_WORKER_CREATE",
        "sequence": 1,
        "capsule_sha256": digest,
        "attempt_run_id": attempt,
        "transaction_path": str(transaction),
        "instance_id": None,
        "destroy_authority": False,
        "wall_time_unix": time.time(),
    }
    with tempfile.TemporaryDirectory(prefix="pg1-control-deadman-arm-") as directory:
        body = Path(directory) / "lease.json"
        body.write_bytes(canonical_bytes(payload))
        result = _run(arm_command(capsule, body, prior_etag=None))
    if result.returncode != 0:
        raise ControlDeadmanError("external deadman durable arm failed")
    response = json.loads(result.stdout or "{}")
    if not response.get("ETag") or not response.get("VersionId"):
        raise ControlDeadmanError("external deadman arm acknowledgment incomplete")
    ack = {**payload, "etag": str(response["ETag"]), "version_id": str(response["VersionId"])}
    _atomic(ARM_ACK, ack)
    return ack


def run(capsule: dict[str, Any], transaction_path: Path) -> dict[str, Any]:
    arm(capsule, transaction_path)
    terminal = 0
    attempts = 0
    attempt_etag: str | None = None
    stop_required = False
    while True:
        transaction = _load_json(transaction_path)
        instance_id = transaction.get("instance_id")
        if not isinstance(instance_id, int) or isinstance(instance_id, bool):
            time.sleep(POLL_SECONDS); continue
        if not stop_required:
            lease = _probe_s3(lease_key(capsule))
            heartbeat = _probe_s3(heartbeat_key(capsule))
            now = time.time()
            worker_age = now - float(transaction.get("wall_time_unix", 0))
            if (
                lease is not None
                and lease.get("status") == "ARMED_BEFORE_WORKER_CREATE"
                and worker_age <= 30
            ):
                time.sleep(POLL_SECONDS); continue
            stop_required = bool(
                lease is None
                or lease.get("status") == "FAILURE_STOP_REQUIRED"
                or not isinstance(lease.get("hard_stop_unix"), (int, float))
                or now >= float(lease["hard_stop_unix"])
                or heartbeat is None
                or not isinstance(heartbeat.get("wall_time_unix"), (int, float))
                or now - float(heartbeat["wall_time_unix"]) > 30
            )
            if not stop_required:
                time.sleep(POLL_SECONDS); continue
        key = _api_key()
        shown = _run(vast_show_command(instance_id, key))
        state = parse_show(shown.stdout, instance_id) if shown.returncode == 0 else None
        if state in {"stopped", "exited", "offline"}:
            terminal += 1
            if terminal >= TERMINAL_OBSERVATIONS:
                return {
                    "schema": "pg1-native-external-control-deadman-terminal/v1",
                    "status": "TERMINAL_STOPPED_PRESERVED",
                    "instance_id": instance_id,
                    "terminal_state": "stopped",
                    "consecutive_terminal_observations": terminal,
                    "stop_attempts": attempts,
                    "destroy_authority": False,
                }
        else:
            terminal = 0
            attempts += 1
            intent = persist_stop_intent(
                capsule, instance_id, attempts, prior_etag=attempt_etag
            )
            attempt_etag = intent["etag"]
            _run(vast_stop_command(instance_id, key))
        time.sleep(POLL_SECONDS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--control-deadman", action="store_true")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--launch-transaction", type=Path)
    args = parser.parse_args(argv)
    if not args.control_deadman or args.capsule is None or args.launch_transaction is None:
        raise ControlDeadmanError("control-plane deadman argv changed")
    print(json.dumps(run(_load_json(args.capsule), args.launch_transaction), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
