"""PG1-native terminal/critic durability state machine.

The destroy callback is structurally last.  Any terminal upload, critic,
critic-upload, or durability-verification exception returns control without a
destroy request and without deleting scratch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .pg1_execution_capsule import (
    CapsuleError,
    canonical_bytes,
    consumer_receipt,
    content_sha256,
    critic_execution_argv,
    load_capsule,
    validate_authorization_receipt,
    validate_consumer,
    validate_execution_authorization,
    validate_staged_root,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capsule_preflight(
    capsule: dict[str, Any],
    staged_root: Path,
    *,
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    validate_consumer(capsule, "worker", Path(__file__).resolve())
    root = validate_staged_root(
        staged_root, allow_parameterized_fixture=allow_parameterized_fixture
    )
    attempt = capsule["contract"]["attempt_identity"]
    attempt_id = attempt["attempt_run_id"]
    if (
        attempt["terminal_key"] != f"parallax/results/{attempt_id}/terminal.json"
        or attempt["critic_key"]
        != f"parallax/results/{attempt_id}/independent-critic.json"
        or capsule["contract"]["consumers"]["critic"]["execution_argv"]
        != critic_execution_argv(capsule["contract"])
    ):
        raise CapsuleError("native worker attempt or critic binding changed")
    return consumer_receipt(
        capsule,
        "worker",
        {
            "staged_root": str(root),
            "attempt_run_id": attempt_id,
            "terminal_key": attempt["terminal_key"],
            "critic_key": attempt["critic_key"],
            "critic_argv": critic_execution_argv(capsule["contract"]),
            "destroy_after": "RAW_TERMINAL_AND_CRITIC_DURABLE_AND_VERIFIED",
            "automatic_retry": False,
        },
    )


def validate_durability_receipt(
    receipt: dict[str, Any],
    *,
    capsule: dict[str, Any],
    kind: str,
    source_path: Path,
    object_key: str,
) -> dict[str, Any]:
    expected = {
        "schema": "pg1-native-durability-receipt/v1",
        "status": "DURABLE_RECEIPT_RETURNED",
        "kind": kind,
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "object_key": object_key,
        "source_sha256": _sha256(source_path),
        "version_id": receipt.get("version_id"),
    }
    if (
        receipt != expected
        or not isinstance(receipt.get("version_id"), str)
        or not receipt["version_id"]
    ):
        raise CapsuleError(f"{kind} durability receipt is absent or wrong")
    return receipt


def validate_durability_verification(
    verification: dict[str, Any], receipt: dict[str, Any], *, kind: str
) -> dict[str, Any]:
    expected = {
        "schema": "pg1-native-durability-verification/v1",
        "status": "VERIFIED_DURABLE",
        "kind": kind,
        "receipt_sha256": content_sha256(receipt),
    }
    if verification != expected:
        raise CapsuleError(f"{kind} durability verification failed")
    return verification


def finalize_attempt(
    *,
    capsule: dict[str, Any],
    authorization: dict[str, Any],
    authorization_receipt: dict[str, Any],
    raw_terminal_path: Path,
    critic_output_path: Path,
    durable_sink: Callable[..., dict[str, Any]],
    verify_durability: Callable[..., dict[str, Any]],
    run_critic: Callable[..., dict[str, Any]],
    request_destroy: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    validate_consumer(capsule, "worker", Path(__file__).resolve())
    validate_execution_authorization(authorization, capsule)
    validate_authorization_receipt(authorization_receipt, authorization, capsule)
    attempt = capsule["contract"]["attempt_identity"]
    attempt_id = attempt["attempt_run_id"]
    if not raw_terminal_path.is_file() or critic_output_path.exists():
        raise CapsuleError("native worker terminal/critic scratch state changed")
    terminal = json.loads(raw_terminal_path.read_text(encoding="utf-8"))
    if terminal.get("run_id") != attempt_id:
        raise CapsuleError("native worker raw terminal attempt identity changed")

    trace: tuple[str, ...] = ("RAW_TERMINAL_READY",)
    terminal_receipt = durable_sink(
        kind="raw_terminal",
        source_path=raw_terminal_path,
        object_key=attempt["terminal_key"],
        expected_sha256=_sha256(raw_terminal_path),
        capsule_sha256=capsule["content_address"]["digest"],
        attempt_run_id=attempt_id,
    )
    validate_durability_receipt(
        terminal_receipt,
        capsule=capsule,
        kind="raw_terminal",
        source_path=raw_terminal_path,
        object_key=attempt["terminal_key"],
    )
    trace += ("RAW_TERMINAL_DURABLE",)
    terminal_verification = verify_durability(
        kind="raw_terminal", receipt=terminal_receipt
    )
    validate_durability_verification(
        terminal_verification, terminal_receipt, kind="raw_terminal"
    )
    trace += ("RAW_TERMINAL_DURABILITY_VERIFIED",)

    critic_result = run_critic(
        capsule=capsule,
        authorization=authorization,
        authorization_receipt=authorization_receipt,
        terminal_path=raw_terminal_path,
        expected_run_id=attempt_id,
        output_path=critic_output_path,
    )
    if (
        not critic_output_path.is_file()
        or critic_result.get("status") != "GREEN_INDEPENDENT_EXACT"
        or critic_result.get("run_id") != attempt_id
    ):
        raise CapsuleError("native independent critic did not complete exactly")
    trace += ("INDEPENDENT_CRITIC_COMPLETE",)

    critic_receipt = durable_sink(
        kind="critic_audit",
        source_path=critic_output_path,
        object_key=attempt["critic_key"],
        expected_sha256=_sha256(critic_output_path),
        capsule_sha256=capsule["content_address"]["digest"],
        attempt_run_id=attempt_id,
    )
    validate_durability_receipt(
        critic_receipt,
        capsule=capsule,
        kind="critic_audit",
        source_path=critic_output_path,
        object_key=attempt["critic_key"],
    )
    trace += ("CRITIC_AUDIT_DURABLE",)
    critic_verification = verify_durability(
        kind="critic_audit", receipt=critic_receipt
    )
    validate_durability_verification(
        critic_verification, critic_receipt, kind="critic_audit"
    )
    trace += ("CRITIC_AUDIT_DURABILITY_VERIFIED", "DURABILITY_VERIFIED")

    destroy_evidence = {
        "schema": "pg1-native-destroy-evidence/v1",
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": attempt_id,
        "terminal_receipt_sha256": content_sha256(terminal_receipt),
        "critic_receipt_sha256": content_sha256(critic_receipt),
        "terminal_verification_sha256": hashlib.sha256(
            canonical_bytes(terminal_verification)
        ).hexdigest(),
        "critic_verification_sha256": hashlib.sha256(
            canonical_bytes(critic_verification)
        ).hexdigest(),
    }
    destroy = request_destroy(evidence=destroy_evidence)
    if destroy != {
        "status": "DESTROY_REQUEST_ACCEPTED_AFTER_DURABILITY",
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": attempt_id,
    }:
        raise CapsuleError("native destroy receipt changed")
    trace += ("DESTROY_REQUESTED",)
    return {
        "status": "GREEN_NATIVE_TERMINAL_CRITIC_DURABLE_DESTROY_REQUESTED",
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": attempt_id,
        "trace": list(trace),
        "terminal_receipt": terminal_receipt,
        "critic_receipt": critic_receipt,
        "terminal_verification": terminal_verification,
        "critic_verification": critic_verification,
        "destroy": destroy,
        "scratch_preserved_until_destroy_request": True,
        "automatic_retry": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule-preflight", action="store_true", required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            capsule_preflight(load_capsule(args.capsule), args.staged_root),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
