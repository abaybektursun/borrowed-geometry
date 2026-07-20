"""Deterministic local transport for the declared PG1 mechanical-rehearsal argv.

This module is reachable only through ``--mechanical-rehearsal``.  It does not
import or select the production S3/Vast transports and never reads model,
archive, discovery-data, or confirmation bodies.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file
from .pg1_execution_capsule import (
    AUTHORIZATION_RECEIPT_SCHEMA,
    AUTHORIZATION_STATUS,
    CONSUMER_ORDER,
    REHEARSAL_AUTHORIZATION_ISSUER,
    CapsuleError,
    content_sha256,
    validate_authorization_receipt,
    validate_execution_authorization,
)


class DeterministicAuthorizationStore:
    """Filesystem O_EXCL authority used only by source tests and rehearsal."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _exclusive_json(self, path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

    def issue(self, capsule: dict[str, Any]) -> dict[str, Any]:
        digest = capsule["content_address"]["digest"]
        instance_id = 100000 + int(digest[:8], 16) % 800000
        contract = {
            "authorization_id": f"rehearsal-{digest[:24]}",
            "capsule_sha256": digest,
            "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
            "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "scope": "PG1_NATIVE_ONE_SHOT_EXECUTION",
            "one_shot": True,
            "h100_authority": True,
            "issuer": REHEARSAL_AUTHORIZATION_ISSUER,
            "store_uri": "file://PG1_DETERMINISTIC_REHEARSAL_STORE",
            "instance_id": instance_id,
        }
        authorization = {
            "schema_version": 1,
            "status": AUTHORIZATION_STATUS,
            "content_address": {
                "algorithm": "sha256",
                "digest": content_sha256(contract),
            },
            "contract": contract,
        }
        validate_execution_authorization(authorization, capsule)
        self._exclusive_json(self.root / "issued" / f"{digest}.json", authorization)
        return authorization

    def consume(
        self, capsule: dict[str, Any], authorization: dict[str, Any]
    ) -> dict[str, Any]:
        validate_execution_authorization(authorization, capsule)
        auth_digest = authorization["content_address"]["digest"]
        relative = Path("consumed") / capsule["content_address"]["digest"] / f"{auth_digest}.json"
        marker = {
            "schema": "pg1-native-rehearsal-consumption-marker/v1",
            "authorization_sha256": auth_digest,
            "capsule_sha256": capsule["content_address"]["digest"],
        }
        self._exclusive_json(self.root / relative, marker)
        marker_digest = content_sha256(marker)
        contract = authorization["contract"]
        receipt = {
            "schema": AUTHORIZATION_RECEIPT_SCHEMA,
            "status": "CONSUMED_EXACTLY_ONCE",
            "authorization_sha256": auth_digest,
            "capsule_sha256": capsule["content_address"]["digest"],
            "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
            "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "one_shot_consumed": True,
            "h100_authority": True,
            "issuer": contract["issuer"],
            "store_uri": contract["store_uri"],
            "consume_key": str(relative),
            "consume_version_id": f"rehearsal-{marker_digest[:24]}",
            "consume_etag": marker_digest,
        }
        return validate_authorization_receipt(receipt, authorization, capsule)


class DeterministicLifecycleTransport:
    """Explicit local rehearsal transport; never selectable by ``--execute``."""

    def __init__(self, root: Path, failure: str) -> None:
        self.root = root
        self.failure = failure
        self.events_path = root / "events.jsonl"

    def event(self, name: str, **evidence: Any) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": name, **evidence}, sort_keys=True) + "\n")

    def durable_sink(
        self,
        *,
        capsule: dict[str, Any],
        kind: str,
        source_path: Path,
        object_key: str,
    ) -> dict[str, Any]:
        self.event(f"{kind}_upload_started")
        if (
            self.failure == "terminal_upload" and kind == "raw_terminal"
        ) or (self.failure == "audit_upload" and kind == "critic_audit"):
            raise CapsuleError(f"planted {self.failure} failure")
        destination = self.root / "durable" / object_key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        digest = sha256_file(source_path)
        receipt = {
            "kind": kind,
            "object_key": object_key,
            "source_sha256": digest,
            "version_id": f"local-{digest[:24]}",
            "etag": digest,
        }
        self.event(f"{kind}_durable", version_id=receipt["version_id"])
        return receipt

    def verify(self, *, kind: str, receipt: dict[str, Any]) -> None:
        if self.failure == "verification" and kind == "critic_audit":
            raise CapsuleError("planted verification failure")
        destination = self.root / "durable" / receipt["object_key"]
        if not destination.is_file() or sha256_file(destination) != receipt["source_sha256"]:
            raise CapsuleError(f"local {kind} durability verification failed")
        self.event(f"{kind}_verified")

    def stop_preserve_scratch(self, *, failure: str) -> None:
        self.event("stop_instance_preserve_scratch", failure=failure, destroy=False)

    def destroy(self) -> None:
        self.event("destroy_instance_after_verified_durability")


def _synthetic_cell(capsule: dict[str, Any], root: Path) -> dict[str, Any]:
    output = root / "scratch" / "output" / "interface-control.json"
    result = {
        "status": "GREEN_MECHANICAL_PRIMARY_INTERFACE_EXECUTION",
        "lineage": capsule["contract"]["science_inputs"]["lineage"],
        "lineage_role": capsule["contract"]["science_inputs"]["lineage_role"],
        "entity_role": capsule["contract"]["science_inputs"]["entity_role"],
        "model": capsule["contract"]["science_inputs"]["model"],
        "confirmation_items_read": 0,
        "promotion_eligible": False,
        "ml_imports": 0,
        "h100_operations": 0,
    }
    atomic_json(output, result)
    return result


def run(
    *, capsule: dict[str, Any], rehearsal_root: Path, failure: str
) -> dict[str, Any]:
    """Traverse all seven owners and rehearse lifecycle without external I/O."""

    from .pg1_native_controller import capsule_preflight_graph
    from .pg1_native_overlay_stage import expected_receipt

    root = rehearsal_root.resolve()
    if root.exists():
        raise CapsuleError("refusing to overwrite mechanical rehearsal root")
    root.mkdir(parents=True)
    repository = Path(__file__).resolve().parents[3]
    materialization = expected_receipt(
        capsule, repository, allow_parameterized_fixture=True
    )
    preflight = capsule_preflight_graph(
        capsule,
        repository,
        materialization,
        allow_parameterized_fixture=True,
    )
    if preflight["call_trace"] != list(CONSUMER_ORDER):
        raise CapsuleError("mechanical rehearsal did not traverse seven owners")
    authority = DeterministicAuthorizationStore(root / "authority")
    authorization = authority.issue(capsule)
    authorization_receipt = authority.consume(capsule, authorization)
    transport = DeterministicLifecycleTransport(root, failure)
    attempt = capsule["contract"]["attempt_identity"]
    terminal_path = root / "scratch" / "terminal.json"
    scratch_path = root / "scratch" / "scratch-pointer.json"
    critic_path = root / "scratch" / "independent-critic.json"
    cell = _synthetic_cell(capsule, root)
    terminal = {
        "status": "GREEN_JOB_TERMINAL",
        "run_id": attempt["attempt_run_id"],
        "job": {"result": {"payload": {"status": "GREEN_NATIVE_RAW_TERMINAL_READY", "control": cell}}},
        "confirmation_items_read": 0,
    }
    atomic_json(terminal_path, terminal)
    atomic_json(
        scratch_path,
        {
            "status": "SCRATCH_PRESERVED_UNTIL_VERIFIED_DESTROY",
            "attempt_run_id": attempt["attempt_run_id"],
            "terminal": str(terminal_path),
        },
    )
    transport.event("controller_execution_started")
    try:
        for kind, source_path, object_key in (
            ("raw_terminal", terminal_path, attempt["terminal_key"]),
            ("scratch_pointer", scratch_path, attempt["scratch_key"]),
        ):
            receipt = transport.durable_sink(
                capsule=capsule,
                kind=kind,
                source_path=source_path,
                object_key=object_key,
            )
            transport.verify(kind=kind, receipt=receipt)
        transport.event("critic_execution_started")
        if failure == "critic_execution":
            raise CapsuleError("planted critic execution failure")
        audit = {
            "status": "GREEN_INDEPENDENT_EXACT",
            "run_id": attempt["attempt_run_id"],
            "capsule_sha256": capsule["content_address"]["digest"],
            "mechanical_rehearsal": True,
        }
        atomic_json(critic_path, audit)
        transport.event("independent_critic_complete")
        audit_receipt = transport.durable_sink(
            capsule=capsule,
            kind="critic_audit",
            source_path=critic_path,
            object_key=attempt["critic_key"],
        )
        transport.verify(kind="critic_audit", receipt=audit_receipt)
        transport.destroy()
    except Exception as error:
        transport.stop_preserve_scratch(failure=type(error).__name__)
        atomic_json(
            root / "rehearsal-result.json",
            {
                "status": "FAILED_STOPPED_SCRATCH_PRESERVED",
                "failure": failure,
                "attempt_run_id": attempt["attempt_run_id"],
                "stop_invoked": True,
                "destroy_invoked": False,
                "scratch_preserved": terminal_path.is_file() and scratch_path.is_file(),
                "external_commands": 0,
                "h100_instances_created": 0,
            },
        )
        raise
    result = {
        "status": "GREEN_MECHANICAL_REHEARSAL_DESTROY_ORDER_PROVED",
        "attempt_run_id": attempt["attempt_run_id"],
        "owner_trace": list(CONSUMER_ORDER),
        "authorization_consumed_once": True,
        "scratch_preserved_until_destroy": True,
        "external_commands": 0,
        "archive_body_reads": 0,
        "model_body_reads": 0,
        "data_body_reads": 0,
        "confirmation_items_read": 0,
        "ml_imports": 0,
        "h100_instances_created": 0,
    }
    atomic_json(root / "rehearsal-result.json", result)
    return result
