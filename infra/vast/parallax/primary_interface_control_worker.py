"""Phase-aware terminal worker for the primary PG1 interface cell."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

try:  # Staged beside the hash-frozen PG2 worker.
    import ephemeral_interface_control_worker as legacy
except ModuleNotFoundError:
    from . import ephemeral_interface_control_worker as legacy


RUN_ID = "parallax-pg1-primary-interface-s3-v2"
EXPECTED_COMMAND = [
    "python3",
    "/opt/parallax/primary_interface_control_job.py",
    "--input-contract",
    "/run/parallax/interface-input-contract.json",
    "--artifact-post",
    "/run/parallax/interface-artifact-post.json",
]


class PrimaryInterfaceWorkerError(RuntimeError):
    pass


def capsule_preflight(
    capsule: dict[str, Any],
    staged_root: Path,
    *,
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    """Own attempt/result identity and the post-terminal critic command."""

    from .pg1_execution_capsule import (
        CapsuleError,
        consumer_execution_argv,
        consumer_receipt,
        critic_execution_argv,
        validate_consumer,
        validate_staged_root,
    )

    validate_consumer(capsule, "worker", Path(__file__))
    staged_root = validate_staged_root(
        staged_root, allow_parameterized_fixture=allow_parameterized_fixture
    )
    contract = capsule["contract"]
    source_id = contract["source_identity"]["source_run_id"]
    attempt = contract["attempt_identity"]
    attempt_id = attempt["attempt_run_id"]
    if source_id == attempt_id:
        raise CapsuleError("worker rejected conflated source/attempt identity")
    if (
        attempt["artifact_key"] != f"parallax/results/{attempt_id}/artifacts.tar"
        or attempt["terminal_key"] != f"parallax/results/{attempt_id}/terminal.json"
    ):
        raise CapsuleError("worker rejected wrong attempt result keys")
    if contract["consumers"]["job"]["execution_argv"] != consumer_execution_argv(
        "job", contract
    ) or contract["consumers"]["worker"]["execution_argv"] != consumer_execution_argv(
        "worker", contract
    ):
        raise CapsuleError("worker rejected job/worker execution command drift")
    critic_argv = critic_execution_argv(contract)
    if contract["consumers"]["critic"]["execution_argv"] != critic_argv:
        raise CapsuleError("worker rejected critic execution command drift")
    return consumer_receipt(
        capsule,
        "worker",
        {
            "attempt_run_id": attempt_id,
            "artifact_key": attempt["artifact_key"],
            "terminal_key": attempt["terminal_key"],
            "critic_argv": critic_argv,
            "staged_root": str(staged_root),
            "automatic_retry": False,
        },
    )


def invoke_bound_critic(capsule: dict[str, Any]) -> dict[str, Any]:
    """Run the exact capsule-bound critic only after the terminal exists."""

    from .pg1_execution_capsule import CapsuleError, critic_execution_argv

    command = critic_execution_argv(capsule["contract"])
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise CapsuleError(
            "bound independent critic failed: " + (completed.stderr or completed.stdout)[-4096:]
        )
    return {
        "status": "GREEN_BOUND_INDEPENDENT_CRITIC_INVOKED",
        "argv": command,
        "returncode": 0,
    }


def _patch(
    *, run_id: str = RUN_ID, expected_command: list[str] = EXPECTED_COMMAND
) -> dict[str, Any]:
    original = {"RUN_ID": legacy.RUN_ID, "EXPECTED_COMMAND": legacy.EXPECTED_COMMAND}
    legacy.RUN_ID = run_id
    legacy.EXPECTED_COMMAND = expected_command
    return original


def _restore(original: dict[str, Any]) -> None:
    legacy.RUN_ID = original["RUN_ID"]
    legacy.EXPECTED_COMMAND = original["EXPECTED_COMMAND"]


def validate_contract(
    contract: dict[str, Any], *, capsule: dict[str, Any] | None = None
) -> dict[str, Any]:
    run_id = (
        capsule["contract"]["attempt_identity"]["attempt_run_id"]
        if capsule is not None
        else RUN_ID
    )
    command = (
        capsule["contract"]["consumers"]["job"]["execution_argv"]
        if capsule is not None
        else EXPECTED_COMMAND
    )
    original = _patch(run_id=run_id, expected_command=command)
    try:
        return legacy.validate_contract(contract)
    finally:
        _restore(original)


def run(contract_path: Path, *, capsule: dict[str, Any] | None = None) -> dict[str, Any]:
    if capsule is None:
        raise PrimaryInterfaceWorkerError("native PG1 worker refuses execution without capsule")
    from .pg1_execution_capsule import STAGED_ROOT

    capsule_preflight(capsule, STAGED_ROOT)
    if capsule["contract"]["authority"]["h100_authority"] is not True:
        raise PrimaryInterfaceWorkerError("v3 preflight capsule has no science authority")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    validate_contract(contract, capsule=capsule)
    original = _patch(
        run_id=capsule["contract"]["attempt_identity"]["attempt_run_id"],
        expected_command=capsule["contract"]["consumers"]["job"]["execution_argv"],
    )
    try:
        packet = legacy.run(contract_path)
    finally:
        _restore(original)
    packet["independent_critic_invocation"] = invoke_bound_critic(capsule)
    return packet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule-preflight", action="store_true")
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path)
    parser.add_argument("--contract", type=Path)
    args = parser.parse_args()
    from .pg1_execution_capsule import load_capsule

    capsule = load_capsule(args.capsule)
    if args.capsule_preflight:
        if args.staged_root is None:
            raise PrimaryInterfaceWorkerError("capsule preflight requires staged root")
        receipt = capsule_preflight(capsule, args.staged_root)
        print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
        return 0
    if args.contract is None:
        raise PrimaryInterfaceWorkerError("worker execution requires contract")
    packet = run(args.contract.resolve(), capsule=capsule)
    print(json.dumps({"run_id": packet["run_id"], "status": packet["status"]}, sort_keys=True))
    return 0 if packet["status"].startswith("GREEN") else 1


if __name__ == "__main__":
    raise SystemExit(main())
