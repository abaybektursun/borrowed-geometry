#!/usr/local/bin/python3
"""Orphan-safe PG1 control-plane create, bind, deadman, and start gateway."""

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
from pathlib import Path
from typing import Any

try:
    from . import pg1_native_launch_packet as packet_module
    from .pg1_native_vast_adapter import (
        VastAdapterError,
        discover_created_by_label,
        parse_create_response,
        select_instance,
        validate_created_binding,
    )
except ImportError:  # direct fixed-path executable
    from infra.vast.parallax import pg1_native_launch_packet as packet_module
    from infra.vast.parallax.pg1_native_vast_adapter import (
        VastAdapterError,
        discover_created_by_label,
        parse_create_response,
        select_instance,
        validate_created_binding,
    )


CONTROL_ROOT = Path("/opt/parallax/control/source")
CONTROL_VAST = Path("/opt/parallax/control/bin/vastai")
CONTROL_AWS = Path("/opt/parallax/control/bin/aws")
CONTROL_DEADMAN = CONTROL_ROOT / "infra/vast/parallax/pg1_native_control_deadman.py"
CONTROL_VAST_KEY = Path("/run/secrets/pg1-native-control-plane-vast-api-key")
CONTROL_AWS_CONFIG = Path("/run/parallax/control-plane/aws/config")
CONTROL_AWS_CREDENTIALS = Path("/run/parallax/control-plane/aws/credentials")
CONTROL_RUNTIME_RECEIPT = Path("/run/parallax/control-plane/runtime-image-digest")
ARM_ACK = Path("/run/parallax/control-plane/pg1-deadman-arm-ack.json")
BOUND_ACK = Path("/run/parallax/control-plane/pg1-deadman-bound-ack.json")
TRANSACTION = packet_module.TRANSACTION_PATH
CAPSULE_PATH = packet_module.CAPSULE_PATH
PACKET_PATH = packet_module.PACKET_PATH
AUTHORIZATION_PATH = packet_module.AUTHORIZATION_PATH
START_LEASE_REMOTE = packet_module.START_LEASE_PATH
AUTHORIZATION_BUCKET = "pg-lineage-769063704696"
AUTHORIZATION_PREFIX = "parallax/authorizations/pg1-native-v3"
EXPECTED_BUCKET_OWNER = "769063704696"
WORKER_CWD = Path("/opt/parallax/image/source")
COMMAND_TIMEOUT_SECONDS = 60
ARM_TIMEOUT_SECONDS = 60
BIND_TIMEOUT_SECONDS = 120
TERMINAL_OBSERVATIONS = 3


class LaunchGatewayError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        != {"algorithm": "sha256",
            "digest": hashlib.sha256(canonical_bytes(contract)).hexdigest()}
    ):
        raise LaunchGatewayError("gateway capsule address changed")
    return (str(capsule["content_address"]["digest"]),
            str(contract["attempt_identity"]["attempt_run_id"]))


def _secure(path: Path, *, mode: int, sha256: str | None = None) -> bytes:
    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != mode:
        raise LaunchGatewayError(f"fixed control-plane material changed: {path}")
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise LaunchGatewayError(f"fixed control-plane provenance changed: {path}")
    return data


def fixed_env(packet: dict[str, Any] | None = None) -> dict[str, str]:
    value = {
        "PATH": "/opt/parallax/control/bin:/usr/bin:/bin", "HOME": "/nonexistent",
        "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONPATH": str(CONTROL_ROOT),
        "AWS_PROFILE": "pg1-control-deadman", "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-east-1", "AWS_CONFIG_FILE": str(CONTROL_AWS_CONFIG),
        "AWS_SHARED_CREDENTIALS_FILE": str(CONTROL_AWS_CREDENTIALS),
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    if packet is not None:
        expected = packet["contract"]["frozen_inputs"]["control_mounts"][
            "control_vast_key_sha256"
        ]
        value["VAST_API_KEY"] = _secure(
            CONTROL_VAST_KEY, mode=0o400, sha256=expected
        ).decode("utf-8").strip()
    return value


def _run(command: list[str], *, packet: dict[str, Any] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=COMMAND_TIMEOUT_SECONDS, cwd=str(CONTROL_ROOT), env=fixed_env(packet),
            close_fds=True,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise LaunchGatewayError("fixed control-plane command failed or timed out") from error


def _atomic(path: Path, value: dict[str, Any], *, mode: int = 0o400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_bytes(value)); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, mode); os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _transaction(
    packet: dict[str, Any], *, sequence: int, status: str,
    instance_id: int | None, science_released: bool, **fields: Any,
) -> dict[str, Any]:
    capsule_sha = str(packet["contract"]["capsule_sha256"])
    attempt = str(packet["contract"]["attempt_run_id"])
    value = {
        "schema": "pg1-native-worker-launch-transaction/v2",
        "sequence": sequence, "status": status,
        "packet_sha256": packet["content_address"]["digest"],
        "capsule_sha256": capsule_sha, "attempt_run_id": attempt,
        "offer_id": packet["contract"]["offer_id"],
        "launch_label": packet["contract"]["launch_label"],
        "instance_id": instance_id, "science_released": science_released,
        "wall_time_unix": time.time(), **fields,
    }
    _atomic(TRANSACTION, value)
    return value


def validate_launch_authorization(
    authorization: dict[str, Any], packet: dict[str, Any], capsule: dict[str, Any]
) -> dict[str, Any]:
    capsule_sha, attempt = _capsule_identity(capsule)
    contract = authorization.get("contract") if isinstance(authorization, dict) else None
    if (
        not isinstance(authorization, dict)
        or set(authorization) != {"schema", "status", "content_address", "contract", "issuance"}
        or authorization.get("schema") != "pg1-native-one-shot-launch-authorization/v1"
        or authorization.get("status") != "ISSUED_BY_CANONICAL_PRODUCTION_AUTHORITY"
        or not isinstance(contract, dict)
        or authorization.get("content_address")
        != {"algorithm": "sha256",
            "digest": hashlib.sha256(canonical_bytes(contract)).hexdigest()}
        or set(contract)
        != {"scope", "issuer", "one_shot", "packet_sha256", "capsule_sha256",
            "attempt_run_id", "offer_id", "launch_label", "issued_key"}
        or contract.get("scope") != "PG1_NATIVE_ONE_SHOT_LAUNCH"
        or contract.get("issuer") != packet_module.ISSUER
        or contract.get("one_shot") is not True
        or contract.get("packet_sha256") != packet["content_address"]["digest"]
        or contract.get("capsule_sha256") != capsule_sha
        or contract.get("attempt_run_id") != attempt
        or contract.get("offer_id") != packet["contract"]["offer_id"]
        or contract.get("launch_label") != packet["contract"]["launch_label"]
        or contract.get("issued_key")
        != f"{AUTHORIZATION_PREFIX}/launch-authorizations/{packet['content_address']['digest']}.json"
        or not isinstance(authorization.get("issuance"), dict)
        or not all(authorization["issuance"].get(field)
                   for field in ("version_id", "etag", "checksum_sha256"))
        or authorization["issuance"].get("server_side_encryption") != "AES256"
    ):
        raise LaunchGatewayError("one-shot launch authorization changed")
    return authorization


def _aws_put(
    *, key: str, value: dict[str, Any], metadata: dict[str, str],
    packet: dict[str, Any], prior_etag: str | None = None,
) -> dict[str, Any]:
    data = canonical_bytes(value)
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    condition = ["--if-none-match", "*"] if prior_etag is None else ["--if-match", prior_etag]
    with tempfile.TemporaryDirectory(prefix="pg1-gateway-put-") as directory:
        body = Path(directory) / "value.json"; body.write_bytes(data)
        command = [
            str(CONTROL_AWS), "--profile", "pg1-control-deadman", "--region", "us-east-1",
            "s3api", "put-object", "--bucket", AUTHORIZATION_BUCKET, "--key", key,
            "--body", str(body), *condition, "--checksum-algorithm", "SHA256",
            "--checksum-sha256", checksum, "--content-length", str(len(data)),
            "--content-type", "application/json", "--server-side-encryption", "AES256",
            "--metadata", json.dumps(metadata, sort_keys=True, separators=(",", ":")),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        ]
        completed = _run(command, packet=packet)
    if completed.returncode != 0:
        raise LaunchGatewayError("canonical conditional publication failed")
    try:
        response = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as error:
        raise LaunchGatewayError("canonical publication response malformed") from error
    if (
        response.get("ChecksumSHA256") != checksum
        or response.get("ServerSideEncryption") != "AES256"
        or not response.get("ETag") or not response.get("VersionId")
    ):
        raise LaunchGatewayError("canonical publication durability unverified")
    return {"etag": str(response["ETag"]), "version_id": str(response["VersionId"]),
            "checksum_sha256": checksum, "server_side_encryption": "AES256"}


def consume_launch_authorization(
    authorization: dict[str, Any], packet: dict[str, Any]
) -> dict[str, Any]:
    contract = authorization["contract"]
    marker = {
        "schema": "pg1-native-launch-authorization-consumption/v1",
        "status": "CONSUMED_EXACTLY_ONCE_BEFORE_CREATE",
        "authorization_sha256": authorization["content_address"]["digest"],
        "packet_sha256": packet["content_address"]["digest"],
        "capsule_sha256": contract["capsule_sha256"],
        "attempt_run_id": contract["attempt_run_id"], "offer_id": contract["offer_id"],
        "one_shot_consumed": True, "science_released": False,
    }
    return _aws_put(
        key=f"{contract['issued_key']}.consumed", value=marker,
        metadata={"packet-sha256": marker["packet_sha256"],
                  "capsule-sha256": marker["capsule_sha256"],
                  "attempt-run-id": marker["attempt_run_id"],
                  "object-kind": "launch-authorization-consumption"}, packet=packet,
    )


def control_deadman_argv() -> list[str]:
    return [str(CONTROL_DEADMAN), "--control-deadman", "--capsule", str(CAPSULE_PATH),
            "--launch-transaction", str(TRANSACTION)]


def _wait_ack(path: Path, packet: dict[str, Any], *, status: str) -> dict[str, Any]:
    deadline = time.monotonic() + ARM_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if path.is_file():
            value = _load_fixed(path)
            transaction = _load_fixed(TRANSACTION)
            if (
                value.get("status") == status
                and value.get("packet_sha256") == packet["content_address"]["digest"]
                and value.get("transaction_sha256")
                == hashlib.sha256(canonical_bytes(transaction)).hexdigest()
                and value.get("destroy_authority") is False
                and value.get("etag") and value.get("version_id")
            ):
                return value
        time.sleep(0.25)
    raise LaunchGatewayError(f"external deadman {status} deadline expired")


def idle_onstart(packet: dict[str, Any]) -> str:
    idle = packet["contract"]["idle_onstart"]
    argv = [
        packet["content_address"]["digest"] if value == "${PACKET_SHA256}" else value
        for value in idle["argv"]
    ]
    argv.extend(("--maximum-seconds", str(idle["maximum_prestart_seconds"])))
    environment = [f"{key}={value}" for key, value in idle["environment"].items()]
    import shlex
    command = ["/usr/bin/env", "-i", *environment, *argv]
    return f"cd {shlex.quote(idle['cwd'])} && exec {shlex.join(command)}"


def worker_create_command(packet: dict[str, Any], capsule: dict[str, Any]) -> list[str]:
    packet_module.validate_packet(packet, capsule)
    inputs = packet["contract"]["frozen_inputs"]
    return [
        str(CONTROL_VAST), "create", "instance", str(packet["contract"]["offer_id"]),
        "--image", inputs["worker_image"], "--disk", str(inputs["worker_disk_gb"]),
        "--label", packet["contract"]["launch_label"], "--ssh", "--direct",
        "--onstart-cmd", idle_onstart(packet), "--raw",
    ]


def _show_command(instance_id: int | None = None) -> list[str]:
    return [str(CONTROL_VAST), "show", "instances" if instance_id is None else "instance",
            *( [] if instance_id is None else [str(instance_id)]), "--raw"]


def _stop_command(instance_id: int) -> list[str]:
    return [str(CONTROL_VAST), "stop", "instance", str(instance_id), "--raw"]


def _copy_command(instance_id: int, source: Path, target: Path) -> list[str]:
    return [str(CONTROL_VAST), "copy", str(source), f"{instance_id}:{target}", "--raw"]


def production_entry_contract(capsule: dict[str, Any]) -> dict[str, Any]:
    digest, attempt = _capsule_identity(capsule)
    argv = capsule["contract"]["entrypoints"]["production_argv"]
    return {
        "schema": "pg1-native-entry-dispatch-contract/v1",
        "kind": "PRODUCTION_AUTHORITY_BOUND", "capsule_sha256": digest,
        "attempt_run_id": attempt,
        "argv_sha256": hashlib.sha256(canonical_bytes(argv)).hexdigest(),
        "bootstrap_argv_sha256": hashlib.sha256(
            canonical_bytes(capsule["contract"]["entrypoints"]["bootstrap_argv"])
        ).hexdigest(),
        "rebase_root": None, "dispatch_scope": "PRODUCTION_ENTRY_ONLY",
        "may_mint_authorization": False,
    }


def _publish_stop_context(
    capsule: dict[str, Any], packet: dict[str, Any], binding: dict[str, Any],
    instance_key_sha256: str,
) -> dict[str, Any]:
    capsule_sha, attempt = _capsule_identity(capsule)
    inputs = packet["contract"]["frozen_inputs"]
    receipts = inputs["worker_runtime_receipts"]
    context_key = f"{AUTHORIZATION_PREFIX}/deployment-context/{capsule_sha}/{attempt}.json"
    runtime_receipts = {
        "python": {"path": "/usr/local/bin/python3", "sha256": receipts["python_sha256"], "mode": "0755"},
        "aws": {"path": "/usr/local/bin/aws", "sha256": receipts["aws_sha256"], "mode": "0755"},
        "vast": {"path": "/usr/local/bin/vastai", "sha256": receipts["vast_sha256"], "mode": "0755"},
        "aws_config": {"path": "/run/parallax/aws/config",
                       "sha256": inputs["control_mounts"]["aws_config_sha256"], "mode": "0400"},
        "aws_credentials": {"path": "/run/parallax/aws/credentials",
                            "sha256": inputs["control_mounts"]["aws_credentials_sha256"], "mode": "0400"},
        "vast_api_key": {"path": "/run/secrets/pg1-native-vast-api-key",
                         "sha256": instance_key_sha256, "mode": "0400"},
        "runtime_image": {"path": "/run/parallax/runtime-image-digest",
                          "sha256": inputs["runtime_image"]["receipt_sha256"], "mode": "0400"},
    }
    contract = {
        "schema": "pg1-native-production-stop-context/v1",
        "issuer": "PG1_PRODUCTION_DEPLOYMENT_CONTEXT_ISSUER_V1",
        "issuer_account": EXPECTED_BUCKET_OWNER, "capsule_sha256": capsule_sha,
        "attempt_run_id": attempt, "instance_id": binding["id"],
        "offer_id": packet["contract"]["offer_id"], "machine_id": binding["machine_id"],
        "container_id": binding["container_id"],
        "runtime_image": inputs["runtime_image"]["image"],
        "runtime_receipts": runtime_receipts, "context_key": context_key,
    }
    bare = {"schema_version": 1,
            "status": "ISSUED_FOR_ONE_FUTURE_PRODUCTION_INSTANCE",
            "content_address": {"algorithm": "sha256",
                                "digest": hashlib.sha256(canonical_bytes(contract)).hexdigest()},
            "contract": contract}
    issuance = _aws_put(
        key=context_key, value=bare,
        metadata={"capsule-sha256": capsule_sha, "attempt-run-id": attempt,
                  "instance-id": str(binding["id"]), "object-kind": "deployment-context"},
        packet=packet,
    )
    return {**bare, "issuance": {
        "schema": "pg1-native-stop-context-issuance/v1", "key": context_key,
        **issuance,
    }}


def _write_bytes(path: Path, data: bytes, *, mode: int = 0o400) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, mode); os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _materialize_handoff(
    directory: Path, capsule: dict[str, Any], packet: dict[str, Any],
    context: dict[str, Any], instance_key: str, bound_ack: dict[str, Any],
) -> tuple[dict[Path, Path], dict[str, Any]]:
    inputs = packet["contract"]["frozen_inputs"]
    sources: dict[Path, tuple[bytes, str]] = {
        Path("/run/parallax/pg1-execution-capsule.json"): (canonical_bytes(capsule), "0400"),
        Path("/run/parallax/pg1-native-stop-context.json"): (canonical_bytes(context), "0400"),
        Path("/run/parallax/aws/config"): (_secure(CONTROL_AWS_CONFIG, mode=0o400,
            sha256=inputs["control_mounts"]["aws_config_sha256"]), "0400"),
        Path("/run/parallax/aws/credentials"): (_secure(CONTROL_AWS_CREDENTIALS, mode=0o400,
            sha256=inputs["control_mounts"]["aws_credentials_sha256"]), "0400"),
        Path("/run/secrets/pg1-native-vast-api-key"): ((instance_key + "\n").encode(), "0400"),
        Path("/run/parallax/runtime-image-digest"): (_secure(CONTROL_RUNTIME_RECEIPT, mode=0o400,
            sha256=inputs["runtime_image"]["receipt_sha256"]), "0400"),
        Path("/run/parallax/pg1-native-entry-contract.json"): (
            canonical_bytes(production_entry_contract(capsule)), "0400"),
        Path("/run/parallax/pg1-external-deadman-arm.json"): (
            canonical_bytes(bound_ack), "0400"),
    }
    copies: dict[Path, Path] = {}
    mounts: dict[str, Any] = {}
    for index, (target, (data, mode)) in enumerate(sources.items()):
        source = directory / f"handoff-{index}.bin"
        _write_bytes(source, data, mode=int(mode, 8))
        copies[target] = source
        mounts[str(target)] = {"mode": mode, "sha256": hashlib.sha256(data).hexdigest(),
                               "bytes": len(data)}
    layout = {
        "schema": "pg1-native-bound-handoff-layout/v1",
        "packet_sha256": packet["content_address"]["digest"],
        "capsule_sha256": capsule["content_address"]["digest"],
        "instance_id": context["contract"]["instance_id"],
        "source_bundle": inputs["source_bundle"],
        "source_runtime_sha256": packet["contract"]["source_runtime_sha256"],
        "mounts": mounts, "science_released": False,
    }
    layout_source = directory / "handoff-layout.json"; _atomic(layout_source, layout)
    copies[Path("/run/parallax/pg1-native-handoff-layout.json")] = layout_source
    return copies, layout


def _copy_all(instance_id: int, copies: dict[Path, Path], packet: dict[str, Any]) -> None:
    for target, source in copies.items():
        completed = _run(_copy_command(instance_id, source, target), packet=packet)
        if completed.returncode != 0:
            raise LaunchGatewayError("bound handoff copy failed")


def _discover(packet: dict[str, Any]) -> int | None:
    completed = _run(_show_command(), packet=packet)
    if completed.returncode != 0:
        return None
    try:
        found = discover_created_by_label(
            json.loads(completed.stdout), launch_label=packet["contract"]["launch_label"]
        )
    except (json.JSONDecodeError, VastAdapterError) as error:
        raise LaunchGatewayError("orphan label discovery ambiguous or malformed") from error
    return None if found is None else int(found["instance_id"])


def _cleanup(
    instance_id: int, packet: dict[str, Any], *, failure: str,
    science_released: bool = False,
) -> dict[str, Any]:
    observations = 0
    attempts = 0
    errors = 0
    while attempts < 6 and observations < TERMINAL_OBSERVATIONS:
        attempts += 1
        try:
            _run(_stop_command(instance_id), packet=packet)
            shown = _run(_show_command(instance_id), packet=packet)
            row = select_instance(json.loads(shown.stdout), instance_id)
            state = None if row is None else str(row.get("actual_status") or row.get("cur_state", "")).lower()
            observations = observations + 1 if state in {"stopped", "exited", "offline"} else 0
        except Exception:
            errors += 1; observations = 0
        time.sleep(min(5, attempts))
    if observations == TERMINAL_OBSERVATIONS:
        status = (
            "RELEASED_WORKER_STOPPED_SCRATCH_PRESERVED"
            if science_released else "ORPHAN_STOPPED_SCIENCE_NEVER_RELEASED"
        )
    else:
        status = (
            "RELEASED_WORKER_STOP_UNCONFIRMED_SCRATCH_PRESERVED"
            if science_released else "NO_SCIENCE_DESTROY_REQUEST_REQUIRED_STOP_UNCONFIRMED"
        )
    receipt = {
        "schema": "pg1-native-gateway-orphan-cleanup/v1", "status": status,
        "packet_sha256": packet["content_address"]["digest"],
        "instance_id": instance_id, "failure": failure,
        "stop_attempts": attempts, "errors": errors,
        "consecutive_terminal_observations": observations,
        "science_released": science_released,
        "destroy_gate": (
            None if science_released else "PRE_SCIENCE_ZERO_BODY_DURABILITY"
        ),
    }
    _aws_put(
        key=f"{AUTHORIZATION_PREFIX}/gateway-cleanup/{packet['content_address']['digest']}.json",
        value=receipt,
        metadata={"packet-sha256": receipt["packet_sha256"],
                  "instance-id": str(instance_id), "object-kind": "gateway-orphan-cleanup"},
        packet=packet,
    )
    if observations != TERMINAL_OBSERVATIONS and not science_released:
        request = {**receipt, "schema": "pg1-native-external-destroy-request/v1",
                   "status": "DURABLE_EXTERNAL_DESTROY_REQUEST",
                   "capsule_sha256": packet["contract"]["capsule_sha256"],
                   "attempt_run_id": packet["contract"]["attempt_run_id"],
                   "teardown_authorized": True,
                   "evidence_sha256": hashlib.sha256(canonical_bytes(receipt)).hexdigest(),
                   "terminal_state": None, "consecutive_absences": 0}
        _aws_put(
            key=f"{AUTHORIZATION_PREFIX}/destroy-requests/{packet['contract']['capsule_sha256']}/"
                f"{packet['contract']['attempt_run_id']}.json",
            value=request,
            metadata={"packet-sha256": receipt["packet_sha256"],
                      "instance-id": str(instance_id), "object-kind": "external-destroy-request"},
            packet=packet,
        )
    return receipt


def launch(
    capsule: dict[str, Any], packet: dict[str, Any], authorization: dict[str, Any]
) -> dict[str, Any]:
    packet = packet_module.validate_packet(packet, capsule)
    validate_launch_authorization(authorization, packet, capsule)
    consume_launch_authorization(authorization, packet)
    created_instance: int | None = None
    science_released = False
    sequence = 1
    _transaction(packet, sequence=sequence, status="PRELAUNCH_CLEANUP_INTENT",
                 instance_id=None, science_released=False,
                 authorization_sha256=authorization["content_address"]["digest"])
    deadman = subprocess.Popen(
        control_deadman_argv(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, cwd=str(CONTROL_ROOT), env=fixed_env(packet),
        start_new_session=True, close_fds=True, text=True,
    )
    try:
        _wait_ack(ARM_ACK, packet, status="PRELAUNCH_CLEANUP_ARMED")
        sequence += 1
        _transaction(packet, sequence=sequence, status="CREATE_INTENT_ARMED",
                     instance_id=None, science_released=False)
        completed = _run(worker_create_command(packet, capsule), packet=packet)
        if completed.returncode != 0:
            raise LaunchGatewayError("worker create returned nonzero")
        try:
            create = parse_create_response(
                json.loads(completed.stdout), offer_id=packet["contract"]["offer_id"]
            )
        except (json.JSONDecodeError, VastAdapterError) as error:
            raise LaunchGatewayError("worker create response malformed or unbound") from error
        created_instance = int(create["instance_id"])
        instance_key = str(create["instance_api_key"])
        instance_key_sha = hashlib.sha256((instance_key + "\n").encode()).hexdigest()
        sequence += 1
        _transaction(packet, sequence=sequence, status="WORKER_ID_BOUND_SCIENCE_DISABLED",
                     instance_id=created_instance, science_released=False,
                     instance_api_key_sha256=instance_key_sha)
        shown = _run(_show_command(created_instance), packet=packet)
        try:
            binding = validate_created_binding(
                json.loads(shown.stdout), instance_id=created_instance,
                launch_label=packet["contract"]["launch_label"],
            )
        except (json.JSONDecodeError, VastAdapterError) as error:
            raise LaunchGatewayError("created worker binding row changed") from error
        context = _publish_stop_context(
            capsule, packet, binding, instance_key_sha
        )
        sequence += 1
        transaction = _transaction(
            packet, sequence=sequence, status="INSTANCE_CONTEXT_BOUND",
            instance_id=created_instance, science_released=False,
            machine_id=binding["machine_id"], container_id=binding["container_id"],
            stop_context_sha256=context["content_address"]["digest"],
        )
        bound_ack = _wait_ack(
            BOUND_ACK, packet, status="INSTANCE_BOUND_DEADMAN_ARMED"
        )
        with tempfile.TemporaryDirectory(prefix="pg1-bound-handoff-") as directory:
            copies, layout = _materialize_handoff(
                Path(directory), capsule, packet, context, instance_key, bound_ack
            )
            _copy_all(created_instance, copies, packet)
            sequence += 1
            _transaction(packet, sequence=sequence, status="HANDOFF_BOUND_DEADMAN_ACKED",
                         instance_id=created_instance, science_released=False,
                         machine_id=binding["machine_id"],
                         stop_context_sha256=context["content_address"]["digest"],
                         handoff_layout_sha256=hashlib.sha256(canonical_bytes(layout)).hexdigest())
            start_lease = {
                "schema": "pg1-native-bound-start-lease/v1",
                "status": "BOUND_LAYOUT_DEADMAN_ACKED_START_RELEASED",
                "packet_sha256": packet["content_address"]["digest"],
                "capsule_sha256": capsule["content_address"]["digest"],
                "attempt_run_id": packet["contract"]["attempt_run_id"],
                "instance_id": created_instance,
                "stop_context_sha256": context["content_address"]["digest"],
                "deadman_ack_sha256": hashlib.sha256(canonical_bytes(bound_ack)).hexdigest(),
                "handoff_layout_sha256": hashlib.sha256(canonical_bytes(layout)).hexdigest(),
                "not_after_unix": time.time() + 30,
                "science_released": True,
            }
            start_source = Path(directory) / "start-lease.json"; _atomic(start_source, start_lease)
            copied = _run(_copy_command(created_instance, start_source, START_LEASE_REMOTE),
                          packet=packet)
            if copied.returncode != 0:
                raise LaunchGatewayError("atomic start lease handoff failed")
            # From this exact boundary onward the worker may execute science.
            # No subsequent gateway failure may claim the pre-science destroy gate.
            science_released = True
        sequence += 1
        _transaction(packet, sequence=sequence, status="SCIENCE_START_LEASE_PUBLISHED",
                     instance_id=created_instance, science_released=True,
                     start_lease_sha256=hashlib.sha256(canonical_bytes(start_lease)).hexdigest())
        return {"status": "WORKER_BOUND_DEADMAN_ACKED_START_RELEASED",
                "instance_id": created_instance,
                "packet_sha256": packet["content_address"]["digest"],
                "science_released": True}
    except BaseException as error:
        if created_instance is None:
            created_instance = _discover(packet)
        if created_instance is not None:
            cleanup = _cleanup(
                created_instance, packet, failure=type(error).__name__,
                science_released=science_released,
            )
            sequence += 1
            _transaction(packet, sequence=sequence, status=cleanup["status"],
                         instance_id=created_instance,
                         science_released=science_released,
                         cleanup_receipt_sha256=hashlib.sha256(canonical_bytes(cleanup)).hexdigest())
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--launch-authorization", type=Path)
    args = parser.parse_args(argv)
    if (
        not args.launch or args.capsule != CAPSULE_PATH or args.packet != PACKET_PATH
        or args.launch_authorization != AUTHORIZATION_PATH
    ):
        raise LaunchGatewayError("control-plane gateway argv changed")
    result = launch(_load_fixed(args.capsule), _load_fixed(args.packet),
                    _load_fixed(args.launch_authorization))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
