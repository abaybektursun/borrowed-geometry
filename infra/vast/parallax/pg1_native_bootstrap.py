"""Stdlib-only fixed PG1 production bootstrap for a future fresh freeze.

The bootstrap validates the separately issued stop context, starts the tracked
guardian before any worker path, materializes exact source/runtime bytes from a
fixed image root, and replaces itself with the capsule's exact production argv.
It has no rehearsal or backend-selection mode.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .artifacts import sha256_file
from .pg1_execution_capsule import (
    BOOTSTRAP_SOURCE_ROOT,
    CAPSULE_RUNTIME_PATH,
    PYTHON_EXECUTABLE,
    RUNTIME_PATHS,
    STAGED_ROOT,
    STOP_CONTEXT_RUNTIME_PATH,
    CapsuleError,
    load_capsule,
    production_argv,
    safe_relative,
)
from .pg1_native_backend import ProductionStopper
from .pg1_native_provider import FIXED_ENV, load_stop_context, provider_identity_proof


def guardian_command(capsule: dict[str, Any]) -> list[str]:
    expected = [
        str(PYTHON_EXECUTABLE), "-m", "infra.vast.parallax.pg1_native_guardian",
        "--guard", "--capsule", str(CAPSULE_RUNTIME_PATH),
        "--stop-context", str(STOP_CONTEXT_RUNTIME_PATH),
    ]
    if capsule["contract"]["entrypoints"]["production_guardian"] != (
        "infra.vast.parallax.pg1_native_guardian:guard"
    ):
        raise CapsuleError("production guardian binding changed")
    return expected


def materialize_staged_runtime(*, capsule: dict[str, Any]) -> dict[str, Any]:
    if STAGED_ROOT.exists():
        raise CapsuleError("refusing to merge or overwrite staged production root")
    if BOOTSTRAP_SOURCE_ROOT.is_symlink() or not BOOTSTRAP_SOURCE_ROOT.is_dir():
        raise CapsuleError("fixed future-freeze source root is absent")
    identities: dict[str, str] = {}
    for row in capsule["contract"]["artifacts"].values():
        identities[str(safe_relative(row["path"], label="bootstrap artifact"))] = row[
            "sha256"
        ]
    identities.update(capsule["contract"]["runtime_wiring"])
    copied: list[dict[str, Any]] = []
    try:
        for relative_text, expected_sha256 in sorted(identities.items()):
            relative = safe_relative(relative_text, label="bootstrap source")
            source = BOOTSTRAP_SOURCE_ROOT / relative
            target = STAGED_ROOT / relative
            if (
                source.is_symlink()
                or not source.is_file()
                or sha256_file(source) != expected_sha256
            ):
                raise CapsuleError(f"fixed bootstrap source body changed: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
            if sha256_file(target) != expected_sha256:
                raise CapsuleError(f"materialized bootstrap body changed: {relative}")
            copied.append(
                {
                    "path": str(relative),
                    "sha256": expected_sha256,
                    "bytes": target.stat().st_size,
                }
            )
    except Exception:
        shutil.rmtree(STAGED_ROOT, ignore_errors=True)
        raise
    return {
        "schema": "pg1-native-production-bootstrap-materialization/v1",
        "status": "GREEN_EXACT_FUTURE_FREEZE_RUNTIME_MATERIALIZED",
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_root": str(BOOTSTRAP_SOURCE_ROOT),
        "staged_root": str(STAGED_ROOT),
        "files": copied,
        "file_count": len(copied),
        "data_image_bodies_read": 0,
        "confirmation_items_read": 0,
    }


def deploy(*, capsule: dict[str, Any], context: dict[str, Any]) -> None:
    stopper = ProductionStopper(capsule=capsule, context=context)
    try:
        provider_identity_proof(capsule=capsule, context=context)
        command = guardian_command(capsule)
        guardian = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=FIXED_ENV,
            start_new_session=True,
            close_fds=True,
        )
        materialize_staged_runtime(capsule=capsule)
        if guardian.poll() is not None:
            raise CapsuleError("production guardian exited before native deployment")
        exact = capsule["contract"]["entrypoints"]["production_argv"]
        if exact != production_argv(capsule["contract"]):
            raise CapsuleError("production argv changed before exec")
        environment = dict(FIXED_ENV)
        environment["PYTHONPATH"] = str(STAGED_ROOT)
        os.execve(str(PYTHON_EXECUTABLE), exact, environment)
    except BaseException as error:
        stopper.stop_preserve_scratch(failure=type(error).__name__)
        raise


def _untrusted_context_failure_pointer(error: BaseException) -> None:
    """Preserve a pointer without ever acting on a null/untrusted instance id."""

    path = Path("/workspace/parallax/failure-stop-pointer.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "schema": "pg1-native-bootstrap-untrusted-context-failure/v1",
                "status": "POINTER_PRESERVED_NO_UNTRUSTED_PROVIDER_ACTION",
                "failure": type(error).__name__,
                "instance_id": "FORBIDDEN_UNTRUSTED",
            },
            handle,
            sort_keys=True,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main(argv: list[str] | None = None) -> int:
    try:
        context = load_stop_context(STOP_CONTEXT_RUNTIME_PATH)
    except BaseException as error:
        _untrusted_context_failure_pointer(error)
        raise
    stopper = ProductionStopper(capsule=None, context=context)
    try:
        parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
        parser.add_argument("--deploy", action="store_true")
        parser.add_argument("--capsule", type=Path)
        parser.add_argument("--stop-context", type=Path)
        args = parser.parse_args(argv)
        if (
            not args.deploy
            or args.capsule != CAPSULE_RUNTIME_PATH
            or args.stop_context != STOP_CONTEXT_RUNTIME_PATH
        ):
            raise CapsuleError("production bootstrap argv changed")
        capsule = load_capsule(args.capsule)
        context = load_stop_context(args.stop_context, capsule=capsule)
        if capsule["contract"]["entrypoints"]["bootstrap_argv"] != [
            str(PYTHON_EXECUTABLE), "-m",
            "infra.vast.parallax.pg1_native_bootstrap", "--deploy", "--capsule",
            str(CAPSULE_RUNTIME_PATH), "--stop-context", str(STOP_CONTEXT_RUNTIME_PATH),
        ]:
            raise CapsuleError("capsule deployment entrypoint changed")
        deploy(capsule=capsule, context=context)
    except BaseException as error:
        stopper.stop_preserve_scratch(failure=type(error).__name__)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
