"""Tracked timeout-bounded consumer for the canonical PG1 stop marker.

Only Python's standard library and the fixed native contract modules are used.
There is no backend selector, callback, or rehearsal mode in this executable.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file
from .pg1_execution_capsule import (
    AUTHORIZATION_BUCKET,
    AUTHORIZATION_PREFIX,
    CAPSULE_RUNTIME_PATH,
    EXPECTED_BUCKET_OWNER,
    GUARDIAN_POLL_SECONDS,
    GUARDIAN_TIMEOUT_SECONDS,
    PROVIDER_TIMEOUT_SECONDS,
    STOP_CONTEXT_RUNTIME_PATH,
    CapsuleError,
    load_capsule,
)
from .pg1_native_provider import (
    FIXED_ENV,
    aws_prefix,
    load_stop_context,
    load_vast_key,
    run_json,
    validate_vast_mutation,
    validate_vast_show,
    vast_destroy_command,
    vast_show_command,
    vast_stop_command,
    wait_vast_terminal,
)


def marker_key(capsule_sha256: str, attempt_run_id: str) -> str:
    return (
        f"{AUTHORIZATION_PREFIX}/stop-guardian/{capsule_sha256}/"
        f"{attempt_run_id}.json"
    )


def marker_command(context: dict[str, Any], target: Path) -> list[str]:
    contract = context["contract"]
    return [
        *aws_prefix(), "s3api", "get-object",
        "--bucket", AUTHORIZATION_BUCKET,
        "--key", marker_key(contract["capsule_sha256"], contract["attempt_run_id"]),
        "--checksum-mode", "ENABLED",
        "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        str(target),
    ]


def _probe_marker(context: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    with tempfile.TemporaryDirectory(prefix="pg1-guardian-poll-") as directory:
        target = Path(directory) / "marker.json"
        try:
            completed = subprocess.run(
                marker_command(context, target),
                check=False,
                capture_output=True,
                text=True,
                timeout=PROVIDER_TIMEOUT_SECONDS,
                env=FIXED_ENV,
            )
        except subprocess.TimeoutExpired as error:
            raise CapsuleError("guardian marker poll timed out") from error
        if completed.returncode != 0:
            return None
        try:
            response = json.loads(completed.stdout or "")
            marker = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            raise CapsuleError("guardian marker response is invalid") from error
        data = target.read_bytes()
    if (
        not isinstance(response, dict)
        or not isinstance(marker, dict)
        or response.get("ChecksumSHA256")
        != base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
        or response.get("ServerSideEncryption") != "AES256"
        or not response.get("VersionId")
        or not response.get("ETag")
        or response.get("ContentLength") != len(data)
        or response.get("ContentType") != "application/json"
        or response.get("Metadata")
        != {
            "capsule-sha256": context["contract"]["capsule_sha256"],
            "attempt-run-id": context["contract"]["attempt_run_id"],
            "instance-id": str(context["contract"]["instance_id"]),
            "object-kind": "stop-guardian-request",
        }
    ):
        raise CapsuleError("guardian marker S3 identity changed")
    return marker, response


def validate_marker(marker: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    contract = context["contract"]
    if (
        set(marker) != {
            "schema", "capsule_sha256", "attempt_run_id", "stop_context_sha256",
            "instance_id", "offer_id", "machine_id", "container_id", "failure",
            "failure_pointer", "failure_pointer_sha256", "artifact_manifest",
            "scratch_preserved",
        }
        or marker.get("schema") != "pg1-native-stop-guardian-request/v3"
        or marker.get("capsule_sha256") != contract["capsule_sha256"]
        or marker.get("attempt_run_id") != contract["attempt_run_id"]
        or marker.get("stop_context_sha256") != context["content_address"]["digest"]
        or marker.get("instance_id") != contract["instance_id"]
        or marker.get("offer_id") != contract["offer_id"]
        or marker.get("machine_id") != contract["machine_id"]
        or marker.get("container_id") != contract["container_id"]
        or marker.get("failure_pointer")
        != "/workspace/parallax/failure-stop-pointer.json"
        or marker.get("artifact_manifest")
        != "/workspace/parallax/artifacts.manifest.json"
        or marker.get("scratch_preserved") is not True
    ):
        raise CapsuleError("guardian marker attempt or instance identity changed")
    pointer_digest = marker.get("failure_pointer_sha256")
    if pointer_digest is not None and (
        not isinstance(pointer_digest, str) or len(pointer_digest) != 64
    ):
        raise CapsuleError("guardian failure pointer digest changed")
    return marker


def _preserve_pointer(marker: dict[str, Any], context: dict[str, Any]) -> Path:
    path = Path("/workspace/parallax/failure-stop-pointer.json")
    if path.is_file():
        digest = marker.get("failure_pointer_sha256")
        if digest is not None and sha256_file(path) != digest:
            raise CapsuleError("guardian failure pointer body changed")
        return path
    atomic_json(
        path,
        {
            "schema": "pg1-native-guardian-failure-pointer/v1",
            "status": "SCRATCH_AND_ARTIFACTS_PRESERVED_BEFORE_GUARDIAN_ACTION",
            "capsule_sha256": context["contract"]["capsule_sha256"],
            "attempt_run_id": context["contract"]["attempt_run_id"],
            "instance_id": context["contract"]["instance_id"],
            "artifact_manifest": marker["artifact_manifest"],
            "failure": marker["failure"],
        },
    )
    return path


def _claim(context: dict[str, Any]) -> bool:
    path = Path("/workspace/parallax/pg1-native-guardian.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(context["content_address"]["digest"] + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True


def _completion(context: dict[str, Any]) -> dict[str, Any] | None:
    path = Path("/workspace/parallax/pg1-native-guardian-result.json")
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("capsule_sha256") != context["contract"]["capsule_sha256"]
        or value.get("attempt_run_id") != context["contract"]["attempt_run_id"]
        or value.get("instance_id") != context["contract"]["instance_id"]
        or value.get("terminal_state") not in {"stopped", "destroyed"}
    ):
        raise CapsuleError("guardian completion identity changed")
    return value


def _act(marker: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    _preserve_pointer(marker, context)
    prior = _completion(context)
    if prior is not None:
        return prior
    if not _claim(context):
        deadline = time.monotonic() + PROVIDER_TIMEOUT_SECONDS * 5
        while time.monotonic() < deadline:
            prior = _completion(context)
            if prior is not None:
                return prior
            time.sleep(0.1)
        Path("/workspace/parallax/pg1-native-guardian.lock").unlink(
            missing_ok=True
        )
        if not _claim(context):
            raise CapsuleError("guardian race takeover failed closed")
    api_key = load_vast_key(context)
    instance_id = context["contract"]["instance_id"]
    events: list[dict[str, Any]] = []
    for attempt in range(1, 3):
        try:
            mutation = validate_vast_mutation(
                run_json(vast_stop_command(instance_id, api_key)),
                context,
                allowed_states={"stopping", "stopped"},
            )
            terminal = wait_vast_terminal(
                context, api_key, terminal_state="stopped"
            )
            events.append({"action": "stop", "attempt": attempt, "status": "verified"})
            result = {
                "schema": "pg1-native-guardian-result/v1",
                "status": "GUARDIAN_STOP_VERIFIED_TERMINAL",
                "capsule_sha256": context["contract"]["capsule_sha256"],
                "attempt_run_id": context["contract"]["attempt_run_id"],
                "instance_id": instance_id,
                "marker_sha256": hashlib.sha256(
                    (json.dumps(marker, sort_keys=True, separators=(",", ":")) + "\n").encode()
                ).hexdigest(),
                "mutation_state": mutation["state"],
                "terminal_state": terminal["state"],
                "events": events,
            }
            atomic_json(Path("/workspace/parallax/pg1-native-guardian-result.json"), result)
            return result
        except Exception as error:
            events.append(
                {"action": "stop", "attempt": attempt, "status": "failed", "error": type(error).__name__}
            )
    for attempt in range(1, 3):
        try:
            mutation = validate_vast_mutation(
                run_json(vast_destroy_command(instance_id, api_key)),
                context,
                allowed_states={"destroying", "destroyed"},
            )
            terminal = wait_vast_terminal(
                context, api_key, terminal_state="destroyed"
            )
            events.append({"action": "destroy", "attempt": attempt, "status": "verified"})
            result = {
                "schema": "pg1-native-guardian-result/v1",
                "status": "GUARDIAN_DESTROY_VERIFIED_TERMINAL",
                "capsule_sha256": context["contract"]["capsule_sha256"],
                "attempt_run_id": context["contract"]["attempt_run_id"],
                "instance_id": instance_id,
                "marker_sha256": hashlib.sha256(
                    (json.dumps(marker, sort_keys=True, separators=(",", ":")) + "\n").encode()
                ).hexdigest(),
                "mutation_state": mutation["state"],
                "terminal_state": terminal["state"],
                "events": events,
            }
            atomic_json(Path("/workspace/parallax/pg1-native-guardian-result.json"), result)
            return result
        except Exception as error:
            events.append(
                {"action": "destroy", "attempt": attempt, "status": "failed", "error": type(error).__name__}
            )
    raise CapsuleError("guardian stop and destroy attempts exhausted without terminal state")


def guard(*, capsule: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if context["contract"]["capsule_sha256"] != capsule["content_address"]["digest"]:
        raise CapsuleError("guardian capsule/context identity changed")
    deadline = time.monotonic() + GUARDIAN_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        current = _completion(context)
        if current is not None:
            return current
        probe = _probe_marker(context)
        if probe is not None:
            marker, _response = probe
            return _act(validate_marker(marker, context), context)
        api_key = load_vast_key(context)
        observed = validate_vast_show(
            run_json(vast_show_command(context["contract"]["instance_id"], api_key)),
            context,
            allowed_states={"running", "stopped", "destroyed"},
        )
        if observed["state"] in {"stopped", "destroyed"}:
            marker = {
                "schema": "pg1-native-stop-guardian-request/v3",
                "capsule_sha256": context["contract"]["capsule_sha256"],
                "attempt_run_id": context["contract"]["attempt_run_id"],
                "stop_context_sha256": context["content_address"]["digest"],
                "instance_id": context["contract"]["instance_id"],
                "offer_id": context["contract"]["offer_id"],
                "machine_id": context["contract"]["machine_id"],
                "container_id": context["contract"]["container_id"],
                "failure": "INSTANCE_ALREADY_TERMINAL",
                "failure_pointer": "/workspace/parallax/failure-stop-pointer.json",
                "failure_pointer_sha256": None,
                "artifact_manifest": "/workspace/parallax/artifacts.manifest.json",
                "scratch_preserved": True,
            }
            _preserve_pointer(marker, context)
            result = {
                "schema": "pg1-native-guardian-result/v1",
                "status": "GUARDIAN_OBSERVED_TERMINAL_INSTANCE",
                "capsule_sha256": context["contract"]["capsule_sha256"],
                "attempt_run_id": context["contract"]["attempt_run_id"],
                "instance_id": context["contract"]["instance_id"],
                "marker_sha256": None,
                "mutation_state": None,
                "terminal_state": observed["state"],
                "events": [],
            }
            atomic_json(Path("/workspace/parallax/pg1-native-guardian-result.json"), result)
            return result
        time.sleep(GUARDIAN_POLL_SECONDS)
    timeout_marker = {
        "schema": "pg1-native-stop-guardian-request/v3",
        "capsule_sha256": context["contract"]["capsule_sha256"],
        "attempt_run_id": context["contract"]["attempt_run_id"],
        "stop_context_sha256": context["content_address"]["digest"],
        "instance_id": context["contract"]["instance_id"],
        "offer_id": context["contract"]["offer_id"],
        "machine_id": context["contract"]["machine_id"],
        "container_id": context["contract"]["container_id"],
        "failure": "GUARDIAN_TIMEOUT_FAIL_CLOSED",
        "failure_pointer": "/workspace/parallax/failure-stop-pointer.json",
        "failure_pointer_sha256": None,
        "artifact_manifest": "/workspace/parallax/artifacts.manifest.json",
        "scratch_preserved": True,
    }
    return _act(timeout_marker, context)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--stop-context", type=Path)
    args = parser.parse_args()
    if (
        not args.guard
        or args.capsule != CAPSULE_RUNTIME_PATH
        or args.stop_context != STOP_CONTEXT_RUNTIME_PATH
    ):
        raise CapsuleError("guardian production argv changed")
    capsule = load_capsule(args.capsule)
    context = load_stop_context(args.stop_context, capsule=capsule)
    print(json.dumps(guard(capsule=capsule, context=context), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
