#!/usr/local/bin/python3
"""Tracked PG1 control-plane gateway that invokes the production entry contract."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shlex
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


CONTROL_ROOT = Path("/opt/parallax/control/source")
CONTROL_PYTHON = Path("/opt/parallax/control/bin/python3")
CONTROL_VAST = Path("/opt/parallax/control/bin/vastai")
CONTROL_DEADMAN = CONTROL_ROOT / "infra/vast/parallax/pg1_native_control_deadman.py"
CONTROL_VAST_KEY = Path("/run/secrets/pg1-native-control-plane-vast-api-key")
CONTROL_AWS_CONFIG = Path("/run/parallax/control-plane/aws/config")
CONTROL_AWS_CREDENTIALS = Path("/run/parallax/control-plane/aws/credentials")
ARM_ACK = Path("/run/parallax/control-plane/pg1-deadman-arm-ack.json")
TRANSACTION = Path("/run/parallax/control-plane/pg1-worker-launch-transaction.json")
CAPSULE_PATH = Path("/run/parallax/control-plane/pg1-execution-capsule.json")
PACKET_PATH = Path("/run/parallax/control-plane/pg1-future-launch-packet.json")
WORKER_CWD = Path("/opt/parallax/image/source")
ARM_TIMEOUT_SECONDS = 60
COMMAND_TIMEOUT_SECONDS = 30
ONSTART_AFTER_ARM_CONTRACT = "GATEWAY_CONSTRUCTS_EXACT_ONSTART_AFTER_DURABLE_ARM_ACK"


class LaunchGatewayError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _load_fixed(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != 0o400:
        raise LaunchGatewayError(f"fixed gateway input changed: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LaunchGatewayError(f"gateway JSON unreadable: {path}") from error
    if not isinstance(value, dict):
        raise LaunchGatewayError("gateway input must be an object")
    return value


def _capsule_identity(capsule: dict[str, Any]) -> tuple[str, str]:
    contract = capsule.get("contract") if isinstance(capsule, dict) else None
    if (
        not isinstance(contract, dict)
        or capsule.get("content_address")
        != {"algorithm": "sha256", "digest": hashlib.sha256(canonical_bytes(contract)).hexdigest()}
    ):
        raise LaunchGatewayError("gateway capsule address changed")
    return (
        str(capsule["content_address"]["digest"]),
        str(contract["attempt_identity"]["attempt_run_id"]),
    )


def fixed_env() -> dict[str, str]:
    return {
        "PATH": "/opt/parallax/control/bin:/usr/bin:/bin",
        "HOME": "/nonexistent",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONPATH": str(CONTROL_ROOT),
        "AWS_PROFILE": "pg1-control-deadman",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_CONFIG_FILE": str(CONTROL_AWS_CONFIG),
        "AWS_SHARED_CREDENTIALS_FILE": str(CONTROL_AWS_CREDENTIALS),
        "AWS_EC2_METADATA_DISABLED": "true",
    }


def control_deadman_argv() -> list[str]:
    return [
        str(CONTROL_DEADMAN), "--control-deadman", "--capsule", str(CAPSULE_PATH),
        "--launch-transaction", str(TRANSACTION),
    ]


def _validated_arm_receipt(
    capsule: dict[str, Any], arm_receipt: dict[str, Any]
) -> dict[str, Any]:
    capsule_sha, attempt = _capsule_identity(capsule)
    if (
        not isinstance(arm_receipt, dict)
        or arm_receipt.get("schema")
        != "pg1-native-external-control-deadman-lease/v1"
        or arm_receipt.get("status") != "ARMED_BEFORE_WORKER_CREATE"
        or arm_receipt.get("capsule_sha256") != capsule_sha
        or arm_receipt.get("attempt_run_id") != attempt
        or arm_receipt.get("instance_id") is not None
        or not arm_receipt.get("etag")
        or not arm_receipt.get("version_id")
        or arm_receipt.get("destroy_authority") is not False
    ):
        raise LaunchGatewayError("external deadman arm acknowledgment changed")
    return arm_receipt


def production_onstart(
    capsule: dict[str, Any], arm_receipt: dict[str, Any]
) -> str:
    production_argv = capsule["contract"]["entrypoints"].get("production_argv")
    if not isinstance(production_argv, list) or not production_argv:
        raise LaunchGatewayError("capsule production argv is absent")
    expected_entry = "/opt/parallax/image/source/infra/vast/parallax/pg1_native_deployment.py"
    if production_argv[0] != expected_entry:
        raise LaunchGatewayError("gateway production entry is not the absolute image script")
    environment = [
        "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/nonexistent",
        "LANG=C.UTF-8", "LC_ALL=C.UTF-8",
        "PYTHONPATH=/opt/parallax/image/source",
    ]
    command = ["/usr/bin/env", "-i", *environment, *production_argv]
    entry = production_entry_contract(capsule)
    arm = _validated_arm_receipt(capsule, arm_receipt)
    encoded = base64.b64encode(canonical_bytes(entry)).decode("ascii")
    encoded_arm = base64.b64encode(canonical_bytes(arm)).decode("ascii")
    contract_path = "/run/parallax/pg1-native-entry-contract.json"
    arm_path = "/run/parallax/pg1-external-deadman-arm.json"
    return (
        f"umask 077 && printf %s {shlex.quote(encoded)} | /usr/bin/base64 -d > "
        f"{shlex.quote(contract_path)} && chmod 0400 {shlex.quote(contract_path)} && "
        f"printf %s {shlex.quote(encoded_arm)} | /usr/bin/base64 -d > "
        f"{shlex.quote(arm_path)} && chmod 0400 {shlex.quote(arm_path)} && "
        f"cd {shlex.quote(str(WORKER_CWD))} && exec {shlex.join(command)}"
    )


def production_entry_contract(capsule: dict[str, Any]) -> dict[str, Any]:
    digest, attempt = _capsule_identity(capsule)
    argv = capsule["contract"]["entrypoints"]["production_argv"]
    return {
        "schema": "pg1-native-entry-dispatch-contract/v1",
        "kind": "PRODUCTION_AUTHORITY_BOUND",
        "capsule_sha256": digest,
        "attempt_run_id": attempt,
        "argv_sha256": hashlib.sha256(canonical_bytes(argv)).hexdigest(),
        "bootstrap_argv_sha256": hashlib.sha256(
            canonical_bytes(capsule["contract"]["entrypoints"]["bootstrap_argv"])
        ).hexdigest(),
        "rebase_root": None,
        "dispatch_scope": "PRODUCTION_ENTRY_ONLY",
        "may_mint_authorization": False,
    }


def validate_packet(packet: dict[str, Any], capsule: dict[str, Any]) -> dict[str, Any]:
    capsule_sha, attempt = _capsule_identity(capsule)
    if (
        set(packet)
        != {
            "schema", "kind", "status", "capsule_sha256", "attempt_run_id",
            "gateway_argv", "offer_selector", "worker_image", "worker_disk_gb",
            "worker_onstart_contract",
        }
        or packet.get("schema") != "pg1-native-future-launch-packet/v1"
        or packet.get("kind") != "PRODUCTION_CONTROL_PLANE_LAUNCH"
        or packet.get("status") != "FUTURE_FRESH_NOT_AUTHORITY"
        or packet.get("capsule_sha256") != capsule_sha
        or packet.get("attempt_run_id") != attempt
        or packet.get("gateway_argv")
        != [str(CONTROL_ROOT / "infra/vast/parallax/pg1_native_launch_gateway.py"),
            "--launch", "--capsule", str(CAPSULE_PATH), "--packet", str(PACKET_PATH)]
        or packet.get("offer_selector") != "${PG1_VAST_OFFER_ID}"
        or not isinstance(packet.get("worker_image"), str)
        or "@sha256:" not in packet["worker_image"]
        or not isinstance(packet.get("worker_disk_gb"), int)
        or packet["worker_disk_gb"] <= 0
        or packet.get("worker_onstart_contract") != ONSTART_AFTER_ARM_CONTRACT
    ):
        raise LaunchGatewayError("future launch packet identity changed")
    return packet


def worker_create_command(
    packet: dict[str, Any], capsule: dict[str, Any], arm_receipt: dict[str, Any]
) -> list[str]:
    packet = validate_packet(packet, capsule)
    return [
        str(CONTROL_VAST), "create", "instance", str(packet["offer_selector"]),
        "--image", str(packet["worker_image"]),
        "--disk", str(packet["worker_disk_gb"]),
        "--ssh", "--direct", "--onstart-cmd", production_onstart(capsule, arm_receipt),
        "--api-key-file", str(CONTROL_VAST_KEY), "--raw",
    ]


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_bytes(value)); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, 0o400); os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _wait_arm(capsule: dict[str, Any], process: subprocess.Popen[str]) -> dict[str, Any]:
    capsule_sha, attempt = _capsule_identity(capsule)
    deadline = time.monotonic() + ARM_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise LaunchGatewayError("control deadman exited before durable arm")
        if ARM_ACK.is_file():
            value = _load_fixed(ARM_ACK)
            if (
                value.get("status") == "ARMED_BEFORE_WORKER_CREATE"
                and value.get("capsule_sha256") == capsule_sha
                and value.get("attempt_run_id") == attempt
                and value.get("etag") and value.get("version_id")
                and value.get("destroy_authority") is False
            ):
                return value
        time.sleep(0.25)
    raise LaunchGatewayError("control deadman arm deadline expired")


def launch(capsule: dict[str, Any], packet: dict[str, Any]) -> dict[str, Any]:
    validate_packet(packet, capsule)
    capsule_sha, attempt = _capsule_identity(capsule)
    _atomic(
        TRANSACTION,
        {"schema": "pg1-native-worker-launch-transaction/v1", "sequence": 1,
         "capsule_sha256": capsule_sha, "attempt_run_id": attempt,
         "instance_id": None, "status": "DEADMAN_ARMING_BEFORE_WORKER_CREATE",
         "wall_time_unix": time.time()},
    )
    deadman = subprocess.Popen(
        control_deadman_argv(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, cwd=str(CONTROL_ROOT), env=fixed_env(),
        start_new_session=True, close_fds=True, text=True,
    )
    arm_receipt = _wait_arm(capsule, deadman)
    completed = subprocess.run(
        worker_create_command(packet, capsule, arm_receipt),
        check=False, capture_output=True, text=True,
        timeout=COMMAND_TIMEOUT_SECONDS, cwd=str(CONTROL_ROOT), env=fixed_env(),
    )
    if completed.returncode != 0:
        raise LaunchGatewayError("worker create command failed after deadman arm")
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise LaunchGatewayError("worker create response malformed") from error
    instance_id = response.get("new_contract") if isinstance(response, dict) else None
    if isinstance(instance_id, bool) or not isinstance(instance_id, int) or instance_id <= 0:
        raise LaunchGatewayError("worker create response lacks one instance identity")
    _atomic(
        TRANSACTION,
        {"schema": "pg1-native-worker-launch-transaction/v1", "sequence": 2,
         "capsule_sha256": capsule_sha, "attempt_run_id": attempt,
         "instance_id": instance_id, "status": "WORKER_CREATED_DEADMAN_BOUND",
         "wall_time_unix": time.time()},
    )
    return {"status": "WORKER_CREATED_AFTER_EXTERNAL_DEADMAN_ARM", "instance_id": instance_id,
            "deadman_arm_etag": arm_receipt["etag"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--packet", type=Path)
    args = parser.parse_args(argv)
    if not args.launch or args.capsule != CAPSULE_PATH or args.packet != PACKET_PATH:
        raise LaunchGatewayError("control-plane gateway argv changed")
    print(json.dumps(launch(_load_fixed(args.capsule), _load_fixed(args.packet)), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
