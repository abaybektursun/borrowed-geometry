"""Separate deterministic PG1 mechanical executable and schema.

Mechanical contracts, authority objects, receipts, hydration layouts, and
durability evidence use rehearsal-only schemas that production validators do
not accept.  No production transport or provider command is imported.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file
from .pg1_execution_capsule import (
    CONSUMER_ORDER,
    CapsuleError,
    canonical_bytes,
    content_sha256,
    load_capsule,
    validate_capsule,
)


MECHANICAL_SCHEMA = "pg1-native-mechanical-rehearsal-contract/v2"
MECHANICAL_AUTH_SCHEMA = "pg1-native-mechanical-authorization/v2"
MECHANICAL_RECEIPT_SCHEMA = "pg1-native-mechanical-consumption-receipt/v2"
FAILURES = (
    "none",
    "pre_setup",
    "model_body_mismatch",
    "tokenizer_asset_mismatch",
    "task_manifest_mismatch",
    "task_image_mismatch",
    "terminal_upload",
    "critic_execution",
    "audit_upload",
    "verification",
    "primary_stop_failure",
    "fallback_stop_failure",
)


def _fixture_bytes(attempt_id: str) -> dict[str, bytes]:
    image = f"tiny-image:{attempt_id}\n".encode()
    model = f"tiny-model:{attempt_id}\n".encode()
    tokenizer_json = f'{{"attempt":"{attempt_id}","kind":"tokenizer"}}\n'.encode()
    tokenizer_model = f"tiny-tokenizer-model:{attempt_id}\n".encode()
    preprocessor = b'{"size":224}\n'
    row = {
        "item_id": f"item-{attempt_id}",
        "image": "images/item.bin",
        "image_bytes": len(image),
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "split": "train",
        "target": "healthy",
        "task_id": "tiny-task",
    }
    task_manifest = canonical_bytes(row)
    return {
        "model.bin": model,
        "tokenizer.json": tokenizer_json,
        "tokenizer.model": tokenizer_model,
        "preprocessor_config.json": preprocessor,
        "image.bin": image,
        "task-manifest.jsonl": task_manifest,
    }


def compile_mechanical_contract(capsule: dict[str, Any]) -> dict[str, Any]:
    validate_capsule(capsule)
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    fixtures = _fixture_bytes(attempt_id)
    contract = {
        "schema": MECHANICAL_SCHEMA,
        "production_capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": attempt_id,
        "owner_order": list(CONSUMER_ORDER),
        "fixture_sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in sorted(fixtures.items())
        },
        "external_commands": 0,
        "h100_instances_created": 0,
    }
    return {
        "schema_version": 2,
        "status": "COMPILED_MECHANICAL_ONLY_NO_PRODUCTION_AUTHORITY",
        "content_address": {"algorithm": "sha256", "digest": content_sha256(contract)},
        "contract": contract,
    }


def validate_mechanical_contract(
    mechanical: dict[str, Any], capsule: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(mechanical, dict) or set(mechanical) != {
        "schema_version", "status", "content_address", "contract"
    }:
        raise CapsuleError("mechanical contract envelope changed")
    expected = compile_mechanical_contract(capsule)
    if mechanical != expected:
        raise CapsuleError("mechanical contract identity or fixtures changed")
    return mechanical


def load_mechanical_contract(path: Path, capsule: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return validate_mechanical_contract(value, capsule)


class DeterministicAuthorizationStore:
    """O_EXCL rehearsal authority with schemas rejected by production."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    @staticmethod
    def _exclusive(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            data = canonical_bytes(value)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())

    def issue(
        self, capsule: dict[str, Any], mechanical: dict[str, Any]
    ) -> dict[str, Any]:
        contract = {
            "schema": MECHANICAL_AUTH_SCHEMA,
            "mechanical_contract_sha256": mechanical["content_address"]["digest"],
            "production_capsule_sha256": capsule["content_address"]["digest"],
            "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "instance_id": 100000 + int(capsule["content_address"]["digest"][:8], 16) % 800000,
            "store_type": "LOCAL_O_EXCL_REHEARSAL_ONLY",
        }
        authorization = {
            "schema_version": 2,
            "status": "MECHANICAL_AUTHORIZED_NO_PRODUCTION_AUTHORITY",
            "content_address": {"algorithm": "sha256", "digest": content_sha256(contract)},
            "contract": contract,
        }
        self._exclusive(self.root / "issued" / f"{contract['attempt_run_id']}.json", authorization)
        return authorization

    def consume(
        self,
        capsule: dict[str, Any],
        mechanical: dict[str, Any],
        authorization: dict[str, Any],
    ) -> dict[str, Any]:
        if authorization["contract"].get("schema") != MECHANICAL_AUTH_SCHEMA:
            raise CapsuleError("mechanical authorization schema changed")
        marker = {
            "schema": "pg1-native-mechanical-consumption-marker/v2",
            "mechanical_contract_sha256": mechanical["content_address"]["digest"],
            "authorization_sha256": authorization["content_address"]["digest"],
        }
        relative = Path("consumed") / f"{capsule['content_address']['digest']}.json"
        self._exclusive(self.root / relative, marker)
        return {
            "schema": MECHANICAL_RECEIPT_SCHEMA,
            "status": "MECHANICAL_CONSUMED_EXACTLY_ONCE",
            "authorization_sha256": authorization["content_address"]["digest"],
            "mechanical_contract_sha256": mechanical["content_address"]["digest"],
            "marker_sha256": content_sha256(marker),
            "local_key": str(relative),
        }


def _write_fixtures(
    root: Path, contract: dict[str, Any], *, failure: str
) -> dict[str, Path]:
    attempt_id = contract["attempt_run_id"]
    values = _fixture_bytes(attempt_id)
    paths: dict[str, Path] = {}
    for name, data in values.items():
        if name == "image.bin":
            target = root / "fixture" / "tasks" / "images" / "item.bin"
        elif name == "task-manifest.jsonl":
            target = root / "fixture" / "tasks" / "manifest.jsonl"
        else:
            target = root / "fixture" / "snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        paths[name] = target
    corrupt = {
        "model_body_mismatch": "model.bin",
        "tokenizer_asset_mismatch": "tokenizer.json",
        "task_manifest_mismatch": "task-manifest.jsonl",
        "task_image_mismatch": "image.bin",
    }.get(failure)
    if corrupt is not None:
        paths[corrupt].write_bytes(paths[corrupt].read_bytes() + b"PLANTED_DRIFT")
    return paths


def _verify_fixture_hydration(
    mechanical: dict[str, Any], paths: dict[str, Path]
) -> dict[str, Any]:
    expected = mechanical["contract"]["fixture_sha256"]
    for name, digest in expected.items():
        if not paths[name].is_file() or sha256_file(paths[name]) != digest:
            raise CapsuleError(f"mechanical hydration mismatch: {name}")
    row = json.loads(paths["task-manifest.jsonl"].read_text(encoding="utf-8"))
    if (
        row.get("image_bytes") != paths["image.bin"].stat().st_size
        or row.get("image_sha256") != sha256_file(paths["image.bin"])
    ):
        raise CapsuleError("mechanical selected image binding changed")
    return {
        "schema": "pg1-native-mechanical-hydration-evidence/v2",
        "status": "GREEN_TINY_EXACT_BODIES_BEFORE_SCIENCE",
        "model_files": 4,
        "task_items": 1,
        "selected_images": 1,
        "science_started": False,
    }


class DeterministicLifecycleTransport:
    def __init__(self, root: Path, failure: str) -> None:
        self.root = root
        self.failure = failure
        self.events_path = root / "events.jsonl"

    def event(self, name: str, **evidence: Any) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": name, **evidence}, sort_keys=True) + "\n")

    def durable_sink(self, *, kind: str, source_path: Path, object_key: str) -> dict[str, Any]:
        self.event(f"{kind}_upload_started")
        if (self.failure == "terminal_upload" and kind == "raw_terminal") or (
            self.failure == "audit_upload" and kind == "critic_audit"
        ):
            raise CapsuleError(f"planted {self.failure} failure")
        destination = self.root / "durable" / object_key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        digest = sha256_file(source_path)
        checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
        receipt = {
            "schema": "pg1-native-mechanical-durability-receipt/v2",
            "kind": kind,
            "object_key": object_key,
            "source_sha256": digest,
            "checksum_sha256": checksum,
            "content_length": source_path.stat().st_size,
            "content_type": "application/json",
            "server_side_encryption": "AES256",
            "metadata": {"object-kind": kind, "source-sha256": digest},
            "version_id": f"local-{digest[:24]}",
            "etag": digest,
            "conditional_create": True,
        }
        self.event(f"{kind}_durable")
        return receipt

    def verify(self, *, kind: str, receipt: dict[str, Any]) -> None:
        if self.failure == "verification" and kind == "critic_audit":
            raise CapsuleError("planted downloaded verification failure")
        target = self.root / "durable" / receipt["object_key"]
        if (
            not target.is_file()
            or target.stat().st_size != receipt["content_length"]
            or sha256_file(target) != receipt["source_sha256"]
            or receipt["server_side_encryption"] != "AES256"
            or receipt["conditional_create"] is not True
        ):
            raise CapsuleError(f"mechanical {kind} exact durability changed")
        self.event(f"{kind}_downloaded_verified")

    def stop(self, *, failure: str) -> dict[str, Any]:
        pointer = self.root / "scratch" / "failure-stop-pointer.json"
        atomic_json(
            pointer,
            {"status": "SCRATCH_AND_RESULTS_PRESERVED_BEFORE_STOP", "failure": failure},
        )
        self.event("failure_pointer_preserved")
        events: list[str] = []
        if self.failure in {"primary_stop_failure", "fallback_stop_failure"}:
            events.append("PRIMARY_STOP_FAILED")
            self.event("primary_stop_failed")
        else:
            events.append("PRIMARY_STOP_ACCEPTED")
            self.event("primary_stop_accepted")
            return {"status": "PRIMARY_STOP_ACCEPTED", "events": events}
        if self.failure == "fallback_stop_failure":
            events.append("FALLBACK_STOP_FAILED")
            self.event("fallback_stop_failed")
            raise CapsuleError("mechanical primary and fallback stop failed")
        events.append("FALLBACK_STOP_ACCEPTED")
        self.event("fallback_stop_accepted")
        return {"status": "FALLBACK_STOP_REQUEST_ACCEPTED", "events": events}

    def destroy(self) -> None:
        self.event("destroy_after_exact_downloaded_durability")


def run(
    *,
    capsule: dict[str, Any],
    mechanical: dict[str, Any],
    rehearsal_root: Path,
    failure: str,
) -> dict[str, Any]:
    from .pg1_native_controller import capsule_preflight_graph
    from .pg1_native_overlay_stage import expected_receipt

    validate_mechanical_contract(mechanical, capsule)
    if failure not in FAILURES:
        raise CapsuleError("unknown mechanical failure plant")
    root = rehearsal_root.resolve()
    if root.exists():
        raise CapsuleError("refusing to overwrite mechanical rehearsal root")
    root.mkdir(parents=True)
    transport = DeterministicLifecycleTransport(root, failure)
    attempt = capsule["contract"]["attempt_identity"]
    try:
        if failure in {"pre_setup", "primary_stop_failure", "fallback_stop_failure"}:
            raise CapsuleError("planted pre-setup failure")
        repository = Path(__file__).resolve().parents[3]
        preflight = capsule_preflight_graph(
            capsule,
            repository,
            expected_receipt(capsule, repository, allow_parameterized_fixture=True),
            allow_parameterized_fixture=True,
        )
        if preflight["call_trace"] != list(CONSUMER_ORDER):
            raise CapsuleError("mechanical command did not traverse seven owners")
        store = DeterministicAuthorizationStore(root / "authority")
        authorization = store.issue(capsule, mechanical)
        receipt = store.consume(capsule, mechanical, authorization)
        fixtures = _write_fixtures(root, mechanical["contract"], failure=failure)
        hydration = _verify_fixture_hydration(mechanical, fixtures)
        transport.event("runtime_hydration_verified_before_science")
        terminal_path = root / "scratch" / "terminal.json"
        scratch_path = root / "scratch" / "scratch-pointer.json"
        critic_path = root / "scratch" / "independent-critic.json"
        atomic_json(
            terminal_path,
            {"status": "GREEN_JOB_TERMINAL", "run_id": attempt["attempt_run_id"]},
        )
        atomic_json(scratch_path, {"status": "SCRATCH_PRESERVED", "run_id": attempt["attempt_run_id"]})
        for kind, path, key in (
            ("raw_terminal", terminal_path, attempt["terminal_key"]),
            ("scratch_pointer", scratch_path, attempt["scratch_key"]),
        ):
            durable = transport.durable_sink(kind=kind, source_path=path, object_key=key)
            transport.verify(kind=kind, receipt=durable)
        transport.event("critic_execution_started")
        if failure == "critic_execution":
            raise CapsuleError("planted critic execution failure")
        atomic_json(
            critic_path,
            {"status": "GREEN_INDEPENDENT_EXACT", "run_id": attempt["attempt_run_id"]},
        )
        transport.event("independent_critic_complete")
        audit = transport.durable_sink(
            kind="critic_audit", source_path=critic_path, object_key=attempt["critic_key"]
        )
        transport.verify(kind="critic_audit", receipt=audit)
        transport.destroy()
    except Exception as error:
        stop: dict[str, Any] | None = None
        stop_error: Exception | None = None
        try:
            stop = transport.stop(failure=type(error).__name__)
        except Exception as candidate:
            stop_error = candidate
        result = {
            "schema": "pg1-native-mechanical-result/v2",
            "status": "FAILED_STOPPED_OR_EXHAUSTED_SCRATCH_PRESERVED",
            "failure": failure,
            "attempt_run_id": attempt["attempt_run_id"],
            "stop": stop,
            "stop_error": type(stop_error).__name__ if stop_error else None,
            "destroy_invoked": False,
            "failure_pointer_preserved": (root / "scratch" / "failure-stop-pointer.json").is_file(),
            "external_commands": 0,
            "h100_instances_created": 0,
        }
        atomic_json(root / "rehearsal-result.json", result)
        raise CapsuleError("mechanical failure plant completed") from (stop_error or error)
    result = {
        "schema": "pg1-native-mechanical-result/v2",
        "status": "GREEN_MECHANICAL_EXACT_LIFECYCLE_PROVED",
        "attempt_run_id": attempt["attempt_run_id"],
        "owner_trace": list(CONSUMER_ORDER),
        "authorization_schema": authorization["contract"]["schema"],
        "receipt_schema": receipt["schema"],
        "hydration": hydration,
        "external_commands": 0,
        "archive_body_reads": 0,
        "confirmation_items_read": 0,
        "ml_imports": 0,
        "h100_instances_created": 0,
    }
    atomic_json(root / "rehearsal-result.json", result)
    return result


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanical-rehearsal", action="store_true", required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--rehearsal-root", type=Path, required=True)
    parser.add_argument("--failure", choices=FAILURES, required=True)
    args = parser.parse_args()
    capsule = load_capsule(args.capsule)
    mechanical = load_mechanical_contract(args.contract, capsule)
    print(
        json.dumps(
            run(
                capsule=capsule,
                mechanical=mechanical,
                rehearsal_root=args.rehearsal_root,
                failure=args.failure,
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
