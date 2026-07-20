"""Fresh PG1-native production materializer and fixed controller dispatcher.

This is the capsule-declared production entrypoint for a future fresh freeze.
It validates the staged native runtime and required CLI identities, writes the
canonical materialization receipt, and executes exactly ``normal_controller_argv``.
It does not expose a mechanical or backend-selection mode.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .artifacts import atomic_json
from .pg1_execution_capsule import (
    AWS_CLI_VERSION,
    AWS_PROFILE,
    AWS_REGION,
    CAPSULE_RUNTIME_PATH,
    STAGED_ROOT,
    VAST_API_KEY_PATH,
    VAST_CLI_VERSION,
    CapsuleError,
    load_capsule,
    production_argv,
    validate_capsule,
)


def aws_version_command() -> list[str]:
    return ["aws", "--profile", AWS_PROFILE, "--region", AWS_REGION, "--version"]


def aws_profile_region_command() -> list[str]:
    return [
        "aws", "--profile", AWS_PROFILE, "--region", AWS_REGION,
        "configure", "get", "region",
    ]


def vast_version_command(api_key: str) -> list[str]:
    return ["vastai", "--api-key", api_key, "--version"]


def _run_text(command: list[str]) -> str:
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    return (completed.stdout + completed.stderr).strip()


def runtime_availability_proof(capsule: dict[str, Any]) -> dict[str, Any]:
    """Fail closed unless the bound production command runtime is present."""

    validate_capsule(capsule)
    runtime = capsule["contract"]["production_runtime"]
    if shutil.which("aws") is None or shutil.which("vastai") is None:
        raise CapsuleError("bound AWS/Vast CLI is unavailable")
    if not VAST_API_KEY_PATH.is_file():
        raise CapsuleError("bound scoped Vast API key is unavailable")
    api_key = VAST_API_KEY_PATH.read_text(encoding="utf-8").strip()
    if not api_key:
        raise CapsuleError("bound scoped Vast API key is empty")
    aws_version = _run_text(aws_version_command())
    profile_region = _run_text(aws_profile_region_command())
    vast_version = _run_text(vast_version_command(api_key))
    if (
        AWS_CLI_VERSION not in aws_version
        or profile_region != AWS_REGION
        or VAST_CLI_VERSION not in vast_version
        or runtime["aws"]["profile"] != AWS_PROFILE
        or runtime["aws"]["region"] != AWS_REGION
        or runtime["vast"]["api_key_path"] != str(VAST_API_KEY_PATH)
    ):
        raise CapsuleError("bound AWS/Vast runtime identity proof failed")
    return {
        "schema": "pg1-native-production-runtime-proof/v1",
        "status": "GREEN_BOUND_RUNTIME_AVAILABLE",
        "aws_version": AWS_CLI_VERSION,
        "aws_profile": AWS_PROFILE,
        "aws_region": AWS_REGION,
        "vast_version": VAST_CLI_VERSION,
        "vast_command_schema": runtime["vast"]["command_schema"],
        "api_key_path": str(VAST_API_KEY_PATH),
    }


def materialize(capsule: dict[str, Any]) -> dict[str, Any]:
    from .pg1_native_overlay_stage import capsule_preflight, expected_receipt

    receipt_path = Path(capsule["contract"]["materialization"]["remote_receipt_path"])
    if receipt_path.exists():
        raise CapsuleError("refusing to overwrite native materialization receipt")
    receipt = expected_receipt(capsule, STAGED_ROOT, allow_parameterized_fixture=False)
    capsule_preflight(capsule, STAGED_ROOT, receipt)
    atomic_json(receipt_path, receipt)
    return receipt


def dispatch_command(capsule: dict[str, Any]) -> list[str]:
    command = capsule["contract"]["entrypoints"]["normal_controller_argv"]
    expected = [
        "python3", "-m", "infra.vast.parallax.pg1_native_controller",
        "--execute", "--capsule", str(CAPSULE_RUNTIME_PATH),
    ]
    if command != expected:
        raise CapsuleError("normal controller argv is not the fixed native dispatcher")
    return list(command)


def execute(*, capsule: dict[str, Any]) -> dict[str, Any]:
    from .pg1_native_backend import ProductionStopper

    stopper = ProductionStopper(capsule=capsule)
    try:
        validate_capsule(capsule)
        runtime = runtime_availability_proof(capsule)
        receipt = materialize(capsule)
        completed = subprocess.run(
            dispatch_command(capsule),
            check=True,
            capture_output=True,
            text=True,
        )
        controller = json.loads(completed.stdout)
        if not isinstance(controller, dict):
            raise CapsuleError("native controller returned non-object output")
    except Exception as error:
        stopper.stop_preserve_scratch(failure=type(error).__name__)
        raise
    return {
        "status": "GREEN_PG1_NATIVE_PRODUCTION_DISPATCH_COMPLETE",
        "capsule_sha256": capsule["content_address"]["digest"],
        "production_argv": production_argv(capsule["contract"]),
        "normal_controller_argv": dispatch_command(capsule),
        "runtime": runtime,
        "materialization": receipt,
        "controller": controller,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    args = parser.parse_args()
    if args.capsule != CAPSULE_RUNTIME_PATH:
        raise CapsuleError("production launcher capsule path drift")
    capsule = load_capsule(args.capsule)
    if capsule["contract"]["entrypoints"]["production_argv"] != production_argv(
        capsule["contract"]
    ):
        raise CapsuleError("production launcher argv drift")
    print(json.dumps(execute(capsule=capsule), sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
