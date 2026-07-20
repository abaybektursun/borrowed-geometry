#!/usr/local/bin/python3
"""Persistent outside-worker PG1 prelaunch cleanup and lifecycle deadman."""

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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from .pg1_native_vast_adapter import (
        VastAdapterError, discover_created_by_label, select_instance, instance_state,
    )
except ImportError:
    from infra.vast.parallax.pg1_native_vast_adapter import (
        VastAdapterError, discover_created_by_label, select_instance, instance_state,
    )


AWS = Path("/opt/parallax/control/bin/aws")
VAST = Path("/opt/parallax/control/bin/vastai")
AWS_CONFIG = Path("/run/parallax/control-plane/aws/config")
AWS_CREDENTIALS = Path("/run/parallax/control-plane/aws/credentials")
VAST_KEY = Path("/run/secrets/pg1-native-control-plane-vast-api-key")
ARM_ACK = Path("/run/parallax/control-plane/pg1-deadman-arm-ack.json")
BOUND_ACK = Path("/run/parallax/control-plane/pg1-deadman-bound-ack.json")
BUCKET = "pg-lineage-769063704696"
PREFIX = "parallax/authorizations/pg1-native-v3"
OWNER = "769063704696"
API_BASE = "https://console.vast.ai/api/v0"
POLL_SECONDS = 2
MAX_BACKOFF_SECONDS = 30
TIMEOUT_SECONDS = 30
TERMINAL_OBSERVATIONS = 3
MAX_MUTATIONS_PER_CYCLE = 2


class ControlDeadmanError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_text = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_bytes(value)); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, 0o400); os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def fixed_env(*, api_key: str | None = None) -> dict[str, str]:
    value = {
        "PATH": "/opt/parallax/control/bin:/usr/bin:/bin", "HOME": "/nonexistent",
        "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        "AWS_PROFILE": "pg1-control-deadman", "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-east-1", "AWS_CONFIG_FILE": str(AWS_CONFIG),
        "AWS_SHARED_CREDENTIALS_FILE": str(AWS_CREDENTIALS),
        "AWS_EC2_METADATA_DISABLED": "true", "PYTHONPATH": "/opt/parallax/control/source",
    }
    if api_key is not None:
        value["VAST_API_KEY"] = api_key
    return value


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
        != {"algorithm": "sha256", "digest": digest(contract)}
    ):
        raise ControlDeadmanError("control deadman capsule address changed")
    return (str(capsule["content_address"]["digest"]),
            str(contract["attempt_identity"]["attempt_run_id"]))


def _api_key() -> str:
    if VAST_KEY.is_symlink() or not VAST_KEY.is_file() or stat.S_IMODE(VAST_KEY.stat().st_mode) != 0o400:
        raise ControlDeadmanError("control-plane Vast key changed")
    value = VAST_KEY.read_text(encoding="utf-8").strip()
    if not value:
        raise ControlDeadmanError("control-plane Vast key is empty")
    return value


def _run(command: list[str], *, api_key: str | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS, env=fixed_env(api_key=api_key),
            cwd="/opt/parallax/control/source", close_fds=True,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ControlDeadmanError("control-plane command failed or timed out") from error


def aws_prefix() -> list[str]:
    return [str(AWS), "--profile", "pg1-control-deadman", "--region", "us-east-1"]


def _key(packet_sha: str, kind: str, suffix: str = "latest.json") -> str:
    return f"{PREFIX}/control-deadman/{packet_sha}/{kind}/{suffix}"


def destroy_request_key(capsule: dict[str, Any]) -> str:
    capsule_sha, attempt = _identity(capsule)
    return f"{PREFIX}/destroy-requests/{capsule_sha}/{attempt}.json"


def heartbeat_key(capsule: dict[str, Any]) -> str:
    capsule_sha, attempt = _identity(capsule)
    return f"{PREFIX}/deadman-heartbeats/{capsule_sha}/{attempt}.json"


def s3_get_command(key: str, target: Path) -> list[str]:
    return [*aws_prefix(), "s3api", "get-object", "--bucket", BUCKET, "--key", key,
            "--checksum-mode", "ENABLED", "--expected-bucket-owner", OWNER, str(target)]


def _probe_record(key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    with tempfile.TemporaryDirectory(prefix="pg1-control-watch-") as directory:
        target = Path(directory) / "value.json"
        result = _run(s3_get_command(key, target))
        if result.returncode != 0:
            return None
        try:
            response = json.loads(result.stdout or "{}")
            data = target.read_bytes(); value = json.loads(data)
        except (OSError, json.JSONDecodeError) as error:
            raise ControlDeadmanError("control deadman durable read malformed") from error
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    if (
        not isinstance(value, dict) or response.get("ChecksumSHA256") != checksum
        or not response.get("ETag") or not response.get("VersionId")
    ):
        raise ControlDeadmanError("control deadman durable read identity changed")
    return value, response


def _put(
    *, key: str, payload: dict[str, Any], metadata: dict[str, str],
    prior_etag: str | None = None,
) -> dict[str, Any]:
    data = canonical_bytes(payload)
    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
    condition = ["--if-none-match", "*"] if prior_etag is None else ["--if-match", prior_etag]
    with tempfile.TemporaryDirectory(prefix="pg1-control-put-") as directory:
        body = Path(directory) / "value.json"; body.write_bytes(data)
        command = [
            *aws_prefix(), "s3api", "put-object", "--bucket", BUCKET, "--key", key,
            "--body", str(body), *condition, "--checksum-algorithm", "SHA256",
            "--checksum-sha256", checksum, "--content-length", str(len(data)),
            "--content-type", "application/json", "--server-side-encryption", "AES256",
            "--metadata", json.dumps(metadata, sort_keys=True, separators=(",", ":")),
            "--expected-bucket-owner", OWNER,
        ]
        result = _run(command)
    if result.returncode != 0:
        existing = _probe_record(key)
        if existing is not None and existing[0] == payload:
            return {"etag": str(existing[1]["ETag"]),
                    "version_id": str(existing[1]["VersionId"]), "replayed_exact": True}
        raise ControlDeadmanError("control deadman CAS conflict is not exact replay")
    try:
        response = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as error:
        raise ControlDeadmanError("control deadman durable write malformed") from error
    if (
        response.get("ChecksumSHA256") != checksum
        or response.get("ServerSideEncryption") != "AES256"
        or not response.get("ETag") or not response.get("VersionId")
    ):
        raise ControlDeadmanError("control deadman durable write unverified")
    return {"etag": str(response["ETag"]), "version_id": str(response["VersionId"]),
            "replayed_exact": False}


def _transaction_identity(
    transaction: dict[str, Any], capsule: dict[str, Any]
) -> tuple[str, str, str]:
    capsule_sha, attempt = _identity(capsule)
    if (
        transaction.get("schema") != "pg1-native-worker-launch-transaction/v2"
        or transaction.get("capsule_sha256") != capsule_sha
        or transaction.get("attempt_run_id") != attempt
        or not isinstance(transaction.get("packet_sha256"), str)
        or len(transaction["packet_sha256"]) != 64
        or not isinstance(transaction.get("launch_label"), str)
        or not transaction["launch_label"]
        or isinstance(transaction.get("offer_id"), bool)
        or not isinstance(transaction.get("offer_id"), int)
        or transaction["offer_id"] <= 0
        or transaction.get("science_released") not in {True, False}
    ):
        raise ControlDeadmanError("launch transaction identity changed")
    return capsule_sha, attempt, str(transaction["packet_sha256"])


def arm(capsule: dict[str, Any], transaction_path: Path) -> dict[str, Any]:
    transaction = _load_json(transaction_path)
    capsule_sha, attempt, packet_sha = _transaction_identity(transaction, capsule)
    if transaction.get("status") != "PRELAUNCH_CLEANUP_INTENT" or transaction.get("instance_id") is not None:
        raise ControlDeadmanError("prelaunch cleanup transaction changed")
    transaction_sha = digest(transaction)
    payload = {
        "schema": "pg1-native-prelaunch-cleanup-lease/v2",
        "status": "PRELAUNCH_CLEANUP_ARMED", "packet_sha256": packet_sha,
        "capsule_sha256": capsule_sha, "attempt_run_id": attempt,
        "offer_id": transaction["offer_id"], "launch_label": transaction["launch_label"],
        "transaction_sha256": transaction_sha, "instance_id": None,
        "science_released": False, "destroy_authority": False,
    }
    receipt = _put(
        key=_key(packet_sha, "prelaunch-arm"), payload=payload,
        metadata={"packet-sha256": packet_sha, "capsule-sha256": capsule_sha,
                  "attempt-run-id": attempt, "object-kind": "prelaunch-cleanup-arm"},
    )
    ack = {**payload, **receipt}; _atomic(ARM_ACK, ack)
    return ack


def _bind_ack(capsule: dict[str, Any], transaction: dict[str, Any]) -> dict[str, Any]:
    capsule_sha, attempt, packet_sha = _transaction_identity(transaction, capsule)
    if (
        transaction.get("status") != "INSTANCE_CONTEXT_BOUND"
        or not isinstance(transaction.get("instance_id"), int)
        or not isinstance(transaction.get("machine_id"), int)
        or not transaction.get("container_id")
        or not transaction.get("stop_context_sha256")
        or transaction.get("science_released") is not False
    ):
        raise ControlDeadmanError("instance-bound transaction changed")
    payload = {
        "schema": "pg1-native-instance-bound-deadman-ack/v1",
        "status": "INSTANCE_BOUND_DEADMAN_ARMED", "packet_sha256": packet_sha,
        "capsule_sha256": capsule_sha, "attempt_run_id": attempt,
        "instance_id": transaction["instance_id"], "offer_id": transaction["offer_id"],
        "machine_id": transaction["machine_id"], "container_id": transaction["container_id"],
        "stop_context_sha256": transaction["stop_context_sha256"],
        "transaction_sha256": digest(transaction), "science_released": False,
        "destroy_authority": False,
    }
    receipt = _put(
        key=_key(packet_sha, "bound-arm"), payload=payload,
        metadata={"packet-sha256": packet_sha, "capsule-sha256": capsule_sha,
                  "attempt-run-id": attempt, "instance-id": str(transaction["instance_id"]),
                  "object-kind": "instance-bound-deadman-arm"},
    )
    ack = {**payload, **receipt}; _atomic(BOUND_ACK, ack)
    return ack


def vast_show_command(instance_id: int | None = None) -> list[str]:
    return [str(VAST), "show", "instances" if instance_id is None else "instance",
            *( [] if instance_id is None else [str(instance_id)]), "--raw"]


def vast_stop_command(instance_id: int) -> list[str]:
    return [str(VAST), "stop", "instance", str(instance_id), "--raw"]


def vast_destroy_command(instance_id: int) -> list[str]:
    return [str(VAST), "destroy", "instance", str(instance_id), "--raw"]


def _rest_mutation(instance_id: int, api_key: str, *, action: str) -> dict[str, Any]:
    if action not in {"stop", "destroy"}:
        raise ControlDeadmanError("unsupported external REST mutation")
    data = json.dumps({"state": "stopped"}).encode() if action == "stop" else None
    request = urllib.request.Request(
        f"{API_BASE}/instances/{instance_id}/", data=data,
        method="PUT" if action == "stop" else "DELETE",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            status = int(response.status)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as error:
        raise ControlDeadmanError(f"external REST {action} failed") from error
    if not 200 <= status < 300:
        raise ControlDeadmanError(f"external REST {action} returned non-2xx")
    return {"channel": "REST", "action": action, "http_status": status}


def _persist_event(
    transaction: dict[str, Any], *, kind: str, sequence: int, payload: dict[str, Any]
) -> dict[str, Any]:
    packet_sha = str(transaction["packet_sha256"])
    value = {
        "schema": "pg1-native-control-deadman-event/v1", "kind": kind,
        "sequence": sequence, "packet_sha256": packet_sha,
        "capsule_sha256": transaction["capsule_sha256"],
        "attempt_run_id": transaction["attempt_run_id"],
        "instance_id": transaction.get("instance_id"),
        "science_released": transaction["science_released"],
        "payload": payload, "wall_time_unix": time.time(),
    }
    receipt = _put(
        key=_key(packet_sha, kind, f"{sequence:08d}.json"), payload=value,
        metadata={"packet-sha256": packet_sha, "attempt-run-id": transaction["attempt_run_id"],
                  "object-kind": f"control-deadman-{kind}"},
    )
    return {**value, **receipt}


def _observe(instance_id: int, api_key: str) -> tuple[str | None, dict[str, Any] | None]:
    shown = _run(vast_show_command(instance_id), api_key=api_key)
    if shown.returncode != 0:
        raise ControlDeadmanError("external canonical show returned nonzero")
    try:
        payload = json.loads(shown.stdout)
        row = select_instance(payload, instance_id)
    except (json.JSONDecodeError, VastAdapterError) as error:
        raise ControlDeadmanError("external canonical show malformed") from error
    return (None, None) if row is None else (instance_state(row), row)


def _discover(transaction: dict[str, Any], api_key: str) -> int | None:
    shown = _run(vast_show_command(), api_key=api_key)
    if shown.returncode != 0:
        raise ControlDeadmanError("prelaunch orphan discovery returned nonzero")
    try:
        found = discover_created_by_label(
            json.loads(shown.stdout), launch_label=transaction["launch_label"]
        )
    except (json.JSONDecodeError, VastAdapterError) as error:
        raise ControlDeadmanError("prelaunch orphan discovery malformed or ambiguous") from error
    return None if found is None else int(found["instance_id"])


def _validate_destroy_request(
    request: dict[str, Any], transaction: dict[str, Any]
) -> str:
    gate = request.get("destroy_gate")
    if (
        request.get("schema") != "pg1-native-external-destroy-request/v1"
        or request.get("status") != "DURABLE_EXTERNAL_DESTROY_REQUEST"
        or request.get("capsule_sha256") != transaction["capsule_sha256"]
        or request.get("attempt_run_id") != transaction["attempt_run_id"]
        or request.get("instance_id") != transaction.get("instance_id")
        or gate not in {"COMPLETE_ARTIFACT_DURABILITY", "PRE_SCIENCE_ZERO_BODY_DURABILITY"}
        or request.get("teardown_authorized") is not True
        or (gate == "PRE_SCIENCE_ZERO_BODY_DURABILITY"
            and request.get("science_released") is not False)
        or not isinstance(request.get("evidence_sha256"), str)
        or len(request["evidence_sha256"]) != 64
    ):
        raise ControlDeadmanError("external destroy request gate changed")
    return str(gate)


def _action_required(
    capsule: dict[str, Any], transaction: dict[str, Any]
) -> tuple[str | None, str | None]:
    destroy = _probe_record(destroy_request_key(capsule))
    if destroy is not None:
        return "destroy", _validate_destroy_request(destroy[0], transaction)
    if (
        transaction.get("science_released") is False
        and time.time() - float(transaction.get("wall_time_unix", 0)) > 30
        and transaction.get("status")
        not in {"PRELAUNCH_CLEANUP_INTENT", "CREATE_INTENT_ARMED"}
    ):
        return "stop", None
    lease = _probe_record(heartbeat_key(capsule))
    if transaction.get("science_released") is True and (
        lease is None or not isinstance(lease[0].get("wall_time_unix"), (int, float))
        or time.time() - float(lease[0]["wall_time_unix"]) > 30
    ):
        return "stop", None
    return None, None


def _terminal_receipt(
    transaction: dict[str, Any], *, action: str, attempts: int, errors: int,
    observations: int, destroy_gate: str | None,
) -> dict[str, Any]:
    state = "TERMINAL_DESTROYED_DURABLE" if action == "destroy" else "TERMINAL_STOPPED_PRESERVED"
    payload = {
        "schema": "pg1-native-external-control-terminal/v2", "status": state,
        "packet_sha256": transaction["packet_sha256"],
        "capsule_sha256": transaction["capsule_sha256"],
        "attempt_run_id": transaction["attempt_run_id"],
        "instance_id": transaction["instance_id"],
        "terminal_state": "destroyed" if action == "destroy" else "stopped",
        "consecutive_absences": observations if action == "destroy" else 0,
        "consecutive_terminal_observations": observations if action == "stop" else 0,
        "attempts": attempts, "errors": errors, "destroy_gate": destroy_gate,
        "science_released": transaction["science_released"],
        "external_control_plane": True,
    }
    receipt = _put(
        key=_key(transaction["packet_sha256"], "terminal"), payload=payload,
        metadata={"packet-sha256": transaction["packet_sha256"],
                  "instance-id": str(transaction["instance_id"]),
                  "object-kind": "external-control-terminal"},
    )
    if action == "destroy":
        lifecycle = {
            "schema": "pg1-native-durable-lifecycle-event/v1",
            "state": "TERMINAL_DESTROYED_DURABLE", "sequence": 1,
            "packet_sha256": transaction["packet_sha256"],
            "capsule_sha256": transaction["capsule_sha256"],
            "attempt_run_id": transaction["attempt_run_id"],
            "instance_id": transaction["instance_id"],
            "terminal_receipt_sha256": digest(payload),
            "previous_event_sha256": None, "destroy_gate": destroy_gate,
        }
        lifecycle_receipt = _put(
            key=_key(transaction["packet_sha256"], "lifecycle", "00000001.json"),
            payload=lifecycle,
            metadata={"packet-sha256": transaction["packet_sha256"],
                      "instance-id": str(transaction["instance_id"]),
                      "object-kind": "append-only-destroyed-lifecycle"},
        )
        payload["lifecycle_event_sha256"] = digest(lifecycle)
        payload["lifecycle_version_id"] = lifecycle_receipt["version_id"]
    return {**payload, **receipt, "receipt_durable": True}


def supervise_action(
    capsule: dict[str, Any], transaction: dict[str, Any], *, action: str,
    destroy_gate: str | None,
) -> dict[str, Any]:
    instance_id = int(transaction["instance_id"])
    attempts = 0; errors = 0; observations = 0
    while True:
        try:
            key = _api_key()
            state, _row = _observe(instance_id, key)
            if action == "destroy":
                observations = observations + 1 if state is None else 0
            else:
                observations = observations + 1 if state in {"stopped", "exited", "offline"} else 0
            _persist_event(
                transaction, kind="heartbeat", sequence=attempts + observations + errors + 1,
                payload={"action": action, "state": state, "observations": observations,
                         "attempts": attempts, "errors": errors},
            )
            if observations >= TERMINAL_OBSERVATIONS:
                return _terminal_receipt(
                    transaction, action=action, attempts=attempts, errors=errors,
                    observations=observations, destroy_gate=destroy_gate,
                )
            for channel in range(MAX_MUTATIONS_PER_CYCLE):
                attempts += 1
                _persist_event(
                    transaction, kind="attempt", sequence=attempts,
                    payload={"action": action, "channel": "CLI" if channel == 0 else "REST",
                             "intent_durable_before_mutation": True},
                )
                try:
                    if channel == 0:
                        command = vast_destroy_command(instance_id) if action == "destroy" else vast_stop_command(instance_id)
                        result = _run(command, api_key=key)
                        if result.returncode != 0:
                            raise ControlDeadmanError(
                                f"external CLI {action} returned nonzero"
                            )
                    else:
                        _rest_mutation(instance_id, key, action=action)
                except Exception as error:
                    # A channel failure must not suppress the independently
                    # armed fallback channel or end the persistent monitor.
                    errors += 1
                    try:
                        _persist_event(
                            transaction, kind="error", sequence=errors,
                            payload={"action": action, "channel": (
                                "CLI" if channel == 0 else "REST"
                            ), "error": type(error).__name__,
                                     "process_continues": True},
                        )
                    except Exception:
                        pass
        except Exception as error:
            errors += 1
            try:
                _persist_event(
                    transaction, kind="error", sequence=errors,
                    payload={"action": action, "error": type(error).__name__,
                             "process_continues": True},
                )
            except Exception:
                pass
        time.sleep(min(MAX_BACKOFF_SECONDS, POLL_SECONDS * (2 ** min(errors, 4))))


def run(capsule: dict[str, Any], transaction_path: Path) -> dict[str, Any]:
    errors = 0
    while True:
        try:
            arm(capsule, transaction_path)
            break
        except Exception:
            errors += 1
            time.sleep(min(MAX_BACKOFF_SECONDS, POLL_SECONDS * (2 ** min(errors, 4))))
    bound_for: str | None = None
    orphan_instance: int | None = None
    while True:
        try:
            transaction = _load_json(transaction_path)
            _transaction_identity(transaction, capsule)
            api_key = _api_key()
            instance_id = transaction.get("instance_id")
            if not isinstance(instance_id, int):
                orphan_instance = _discover(transaction, api_key)
                if orphan_instance is not None:
                    orphan_transaction = {**transaction, "instance_id": orphan_instance,
                                          "status": "ORPHAN_DISCOVERED_BY_EXACT_LABEL",
                                          "science_released": False}
                    return supervise_action(
                        capsule, orphan_transaction, action="stop", destroy_gate=None
                    )
                time.sleep(POLL_SECONDS); continue
            if transaction.get("status") == "INSTANCE_CONTEXT_BOUND" and bound_for != digest(transaction):
                _bind_ack(capsule, transaction); bound_for = digest(transaction)
            action, gate = _action_required(capsule, transaction)
            if action is not None:
                return supervise_action(
                    capsule, transaction, action=action, destroy_gate=gate
                )
            _persist_event(
                transaction, kind="heartbeat", sequence=int(time.time()),
                payload={"status": "WATCHING", "errors": errors,
                         "bound_ack": bound_for is not None},
            )
            errors = 0
        except Exception as error:
            errors += 1
            try:
                transaction = _load_json(transaction_path)
                _persist_event(
                    transaction, kind="error", sequence=errors,
                    payload={"error": type(error).__name__, "process_continues": True},
                )
            except Exception:
                pass
        time.sleep(min(MAX_BACKOFF_SECONDS, POLL_SECONDS * (2 ** min(errors, 4))))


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
