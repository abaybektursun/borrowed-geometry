#!/usr/local/bin/python3
"""Science-disabled PG1 worker prestart gate and fixed-layout handoff verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


POINTER = Path("/run/parallax/pg1-idle-bootstrap-pointer.json")
START_LEASE = Path("/run/parallax/pg1-native-start-lease.json")
CAPSULE = Path("/run/parallax/pg1-execution-capsule.json")
STOP_CONTEXT = Path("/run/parallax/pg1-native-stop-context.json")
ENTRY_CONTRACT = Path("/run/parallax/pg1-native-entry-contract.json")
EXTERNAL_ARM = Path("/run/parallax/pg1-external-deadman-arm.json")
AWS_CONFIG = Path("/run/parallax/aws/config")
AWS_CREDENTIALS = Path("/run/parallax/aws/credentials")
VAST_KEY = Path("/run/secrets/pg1-native-vast-api-key")
RUNTIME_RECEIPT = Path("/run/parallax/runtime-image-digest")
LAYOUT_RECEIPT = Path("/run/parallax/pg1-native-handoff-layout.json")
SOURCE_ROOT = Path("/opt/parallax/image/source")
PRODUCTION_ENTRY = SOURCE_ROOT / "infra/vast/parallax/pg1_native_deployment.py"
POLL_SECONDS = 1


class IdleBootstrapError(RuntimeError):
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
        os.chmod(temporary, 0o400); os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def pointer_first(raw_argv: list[str]) -> None:
    _atomic(
        POINTER,
        {"schema": "pg1-native-idle-prestart-pointer/v1",
         "status": "SCIENCE_DISABLED_WAITING_FOR_BOUND_START_LEASE",
         "argv_sha256": hashlib.sha256(canonical_bytes(raw_argv)).hexdigest(),
         "science_released": False, "wall_time_unix": time.time()},
    )


def _fixed(path: Path, mode: int) -> bytes:
    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != mode:
        raise IdleBootstrapError(f"bound handoff file changed: {path}")
    return path.read_bytes()


def _json(path: Path, mode: int = 0o400) -> dict[str, Any]:
    try:
        value = json.loads(_fixed(path, mode))
    except json.JSONDecodeError as error:
        raise IdleBootstrapError(f"bound handoff JSON unreadable: {path}") from error
    if not isinstance(value, dict):
        raise IdleBootstrapError("bound handoff JSON must be an object")
    return value


def validate_and_command(*, packet_sha256: str, attempt_run_id: str) -> list[str]:
    lease = _json(START_LEASE)
    capsule = _json(CAPSULE)
    context = _json(STOP_CONTEXT)
    layout = _json(LAYOUT_RECEIPT)
    arm = _json(EXTERNAL_ARM)
    entry = _json(ENTRY_CONTRACT)
    capsule_contract = capsule.get("contract") if isinstance(capsule, dict) else None
    capsule_digest = hashlib.sha256(canonical_bytes(capsule_contract)).hexdigest()
    if (
        not isinstance(capsule_contract, dict)
        or capsule.get("content_address")
        != {"algorithm": "sha256", "digest": capsule_digest}
        or capsule_contract.get("attempt_identity", {}).get("attempt_run_id")
        != attempt_run_id
        or lease.get("schema") != "pg1-native-bound-start-lease/v1"
        or lease.get("status") != "BOUND_LAYOUT_DEADMAN_ACKED_START_RELEASED"
        or lease.get("packet_sha256") != packet_sha256
        or lease.get("capsule_sha256") != capsule_digest
        or lease.get("attempt_run_id") != attempt_run_id
        or lease.get("science_released") is not True
        or not isinstance(lease.get("not_after_unix"), (int, float))
        or time.time() >= float(lease["not_after_unix"])
        or lease.get("deadman_ack_sha256") != hashlib.sha256(canonical_bytes(arm)).hexdigest()
        or context.get("content_address", {}).get("digest")
        != lease.get("stop_context_sha256")
        or layout.get("schema") != "pg1-native-bound-handoff-layout/v1"
        or layout.get("packet_sha256") != packet_sha256
        or layout.get("instance_id") != context.get("contract", {}).get("instance_id")
        or entry.get("kind") != "PRODUCTION_AUTHORITY_BOUND"
    ):
        raise IdleBootstrapError("bound start lease or handoff identity changed")
    expected = {
        CAPSULE: (0o400, hashlib.sha256(canonical_bytes(capsule)).hexdigest()),
        STOP_CONTEXT: (0o400, hashlib.sha256(canonical_bytes(context)).hexdigest()),
        AWS_CONFIG: (0o400, context["contract"]["runtime_receipts"]["aws_config"]["sha256"]),
        AWS_CREDENTIALS: (0o400, context["contract"]["runtime_receipts"]["aws_credentials"]["sha256"]),
        VAST_KEY: (0o400, context["contract"]["runtime_receipts"]["vast_api_key"]["sha256"]),
        RUNTIME_RECEIPT: (0o400, context["contract"]["runtime_receipts"]["runtime_image"]["sha256"]),
        ENTRY_CONTRACT: (0o400, hashlib.sha256(canonical_bytes(entry)).hexdigest()),
        EXTERNAL_ARM: (0o400, hashlib.sha256(canonical_bytes(arm)).hexdigest()),
    }
    inventory = layout.get("mounts")
    if not isinstance(inventory, dict):
        raise IdleBootstrapError("bound mount inventory absent")
    for path, (mode, digest) in expected.items():
        data = _fixed(path, mode)
        if hashlib.sha256(data).hexdigest() != digest or inventory.get(str(path)) != {
            "mode": f"{mode:04o}", "sha256": digest, "bytes": len(data)
        }:
            raise IdleBootstrapError(f"bound mount provenance changed: {path}")
    source_hashes = layout.get("source_runtime_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise IdleBootstrapError("bound source runtime inventory absent")
    for relative_text, expected_sha256 in source_hashes.items():
        relative = Path(str(relative_text))
        if relative.is_absolute() or ".." in relative.parts:
            raise IdleBootstrapError("bound source runtime path escaped root")
        source = SOURCE_ROOT / relative
        if (
            source.is_symlink() or not source.is_file()
            or hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha256
        ):
            raise IdleBootstrapError(f"bound source runtime changed: {relative}")
    production_argv = capsule_contract.get("entrypoints", {}).get("production_argv")
    if not isinstance(production_argv, list) or production_argv[0] != str(PRODUCTION_ENTRY):
        raise IdleBootstrapError("production entry argv changed")
    return [
        "/usr/bin/env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/nonexistent",
        "LANG=C.UTF-8", "LC_ALL=C.UTF-8", f"PYTHONPATH={SOURCE_ROOT}", *production_argv,
    ]


def run(*, packet_sha256: str, attempt_run_id: str, maximum_seconds: int) -> int:
    deadline = time.monotonic() + maximum_seconds
    while time.monotonic() < deadline:
        if START_LEASE.is_file():
            command = validate_and_command(
                packet_sha256=packet_sha256, attempt_run_id=attempt_run_id
            )
            completed = subprocess.run(
                command, check=False, cwd=str(SOURCE_ROOT), env={}, close_fds=True
            )
            if completed.returncode != 0:
                raise IdleBootstrapError("production entry returned nonzero")
            return 0
        time.sleep(POLL_SECONDS)
    raise IdleBootstrapError("bound start lease deadline expired with science disabled")


def main(argv: list[str] | None = None) -> int:
    raw = list(argv if argv is not None else __import__("sys").argv[1:])
    pointer_first(raw)
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--idle-prestart", action="store_true")
    parser.add_argument("--packet-sha256")
    parser.add_argument("--attempt-run-id")
    parser.add_argument("--maximum-seconds", type=int, default=300)
    args = parser.parse_args(raw)
    if (
        not args.idle_prestart or not args.packet_sha256 or len(args.packet_sha256) != 64
        or not args.attempt_run_id or not 30 <= args.maximum_seconds <= 900
    ):
        raise IdleBootstrapError("idle bootstrap argv changed after pointer")
    return run(packet_sha256=args.packet_sha256,
               attempt_run_id=args.attempt_run_id,
               maximum_seconds=args.maximum_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
