"""Pinned production durability and resilient lifecycle backend for PG1."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .artifacts import atomic_json
from .pg1_execution_capsule import (
    AUTHORIZATION_BUCKET,
    AUTHORIZATION_PREFIX,
    AWS_PROFILE,
    AWS_REGION,
    EXPECTED_BUCKET_OWNER,
    VAST_API_KEY_PATH,
    CapsuleError,
    canonical_bytes,
    content_sha256,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode("ascii")


def _aws_prefix() -> list[str]:
    return ["aws", "--profile", AWS_PROFILE, "--region", AWS_REGION]


def _load_vast_key() -> str:
    if not VAST_API_KEY_PATH.is_file():
        raise CapsuleError("bound scoped Vast API key is unavailable")
    value = VAST_API_KEY_PATH.read_text(encoding="utf-8").strip()
    if not value:
        raise CapsuleError("bound scoped Vast API key is empty")
    return value


class ProductionStopper:
    """Idempotent one-primary/one-fallback stop state machine per attempt."""

    def __init__(self, *, capsule: dict[str, Any]) -> None:
        self.capsule = capsule
        contract = capsule.get("contract") if isinstance(capsule, dict) else None
        attempt = contract.get("attempt_identity") if isinstance(contract, dict) else None
        paths = contract.get("canonical_paths") if isinstance(contract, dict) else None
        digest = capsule.get("content_address", {}).get("digest") if isinstance(capsule, dict) else None
        self.capsule_sha256 = str(digest or content_sha256(capsule))
        self.attempt_run_id = str(
            attempt.get("attempt_run_id", "UNRESOLVED_ATTEMPT")
            if isinstance(attempt, dict)
            else "UNRESOLVED_ATTEMPT"
        )
        self.failure_pointer = Path(
            paths.get("failure_pointer", "/workspace/parallax/failure-stop-pointer.json")
            if isinstance(paths, dict)
            else "/workspace/parallax/failure-stop-pointer.json"
        )
        self.state_path = self.failure_pointer.with_name("pg1-native-stop-state.json")
        self.instance_id: int | None = None

    def bind_instance(self, instance_id: int) -> None:
        if not isinstance(instance_id, int) or instance_id <= 0:
            raise CapsuleError("cannot bind invalid production instance identity")
        self.instance_id = instance_id

    def primary_command(self, api_key: str) -> list[str]:
        if self.instance_id is None:
            raise CapsuleError("primary stop has no bound instance")
        return [
            "vastai", "stop", "instance", str(self.instance_id),
            "--api-key", api_key, "--raw",
        ]

    def guardian_key(self) -> str:
        return (
            f"{AUTHORIZATION_PREFIX}/stop-guardian/{self.capsule_sha256}/"
            f"{self.attempt_run_id}.json"
        )

    def fallback_command(self, body: Path, data: bytes) -> list[str]:
        checksum = base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
        return [
            *_aws_prefix(), "s3api", "put-object",
            "--bucket", AUTHORIZATION_BUCKET,
            "--key", self.guardian_key(),
            "--body", str(body),
            "--if-none-match", "*",
            "--checksum-algorithm", "SHA256",
            "--checksum-sha256", checksum,
            "--content-length", str(len(data)),
            "--content-type", "application/json",
            "--server-side-encryption", "AES256",
            "--metadata", json.dumps(
                {
                    "capsule-sha256": self.capsule_sha256,
                    "attempt-run-id": self.attempt_run_id,
                    "object-kind": "stop-guardian-request",
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        ]

    @staticmethod
    def _run_json(command: list[str]) -> dict[str, Any]:
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True
        )
        value = json.loads(completed.stdout or "{}")
        if not isinstance(value, dict):
            raise CapsuleError("lifecycle command returned non-object evidence")
        return value

    def _prior(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        value = json.loads(self.state_path.read_text(encoding="utf-8"))
        if (
            not isinstance(value, dict)
            or value.get("capsule_sha256") != self.capsule_sha256
            or value.get("attempt_run_id") != self.attempt_run_id
        ):
            raise CapsuleError("stop state identity changed")
        return value

    def _persist_pointer(self, failure: str) -> None:
        contract = self.capsule.get("contract", {}) if isinstance(self.capsule, dict) else {}
        paths = contract.get("canonical_paths", {}) if isinstance(contract, dict) else {}
        if self.failure_pointer.is_file():
            prior = json.loads(self.failure_pointer.read_text(encoding="utf-8"))
            if (
                not isinstance(prior, dict)
                or prior.get("schema") != "pg1-native-failure-pointer/v2"
                or prior.get("capsule_sha256") != self.capsule_sha256
                or prior.get("attempt_run_id") != self.attempt_run_id
            ):
                raise CapsuleError("failure pointer identity changed")
            return
        self.failure_pointer.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(
            self.failure_pointer,
            {
                "schema": "pg1-native-failure-pointer/v2",
                "status": "SCRATCH_AND_RESULTS_PRESERVED_BEFORE_STOP",
                "capsule_sha256": self.capsule_sha256,
                "attempt_run_id": self.attempt_run_id,
                "instance_id": self.instance_id,
                "failure": failure,
                "scratch_pointer": paths.get("scratch_pointer"),
                "raw_terminal": paths.get("raw_terminal"),
                "output_dir": paths.get("output_dir"),
            },
        )

    def stop_preserve_scratch(self, *, failure: str) -> dict[str, Any]:
        self._persist_pointer(failure)
        prior = self._prior()
        if prior is not None and prior.get("status") in {
            "PRIMARY_STOP_ACCEPTED", "FALLBACK_STOP_REQUEST_ACCEPTED"
        }:
            return prior
        if prior is not None:
            raise CapsuleError("stop channels were already exhausted for this attempt")
        events: list[dict[str, Any]] = []
        if self.instance_id is not None:
            try:
                primary = self._run_json(self.primary_command(_load_vast_key()))
                events.append({"action": "PRIMARY_VAST_STOP", "status": "ACCEPTED"})
                state = {
                    "schema": "pg1-native-stop-state/v2",
                    "status": "PRIMARY_STOP_ACCEPTED",
                    "capsule_sha256": self.capsule_sha256,
                    "attempt_run_id": self.attempt_run_id,
                    "instance_id": self.instance_id,
                    "failure": failure,
                    "events": events,
                    "primary_response": primary,
                    "destroy_requested": False,
                }
                atomic_json(self.state_path, state)
                return state
            except Exception as error:
                events.append(
                    {"action": "PRIMARY_VAST_STOP", "status": "FAILED", "error": type(error).__name__}
                )
        else:
            events.append({"action": "PRIMARY_VAST_STOP", "status": "SKIPPED_UNBOUND"})
        marker = {
            "schema": "pg1-native-stop-guardian-request/v2",
            "capsule_sha256": self.capsule_sha256,
            "attempt_run_id": self.attempt_run_id,
            "instance_id": self.instance_id,
            "failure": failure,
            "scratch_preserved": True,
        }
        data = canonical_bytes(marker)
        try:
            with tempfile.NamedTemporaryFile("wb") as handle:
                handle.write(data)
                handle.flush()
                fallback = self._run_json(
                    self.fallback_command(Path(handle.name), data)
                )
            if (
                not fallback.get("VersionId")
                or not fallback.get("ETag")
                or str(fallback.get("ChecksumSHA256", ""))
                != base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")
                or fallback.get("ServerSideEncryption") != "AES256"
            ):
                raise CapsuleError("fallback guardian response lacks exact evidence")
            events.append({"action": "S3_STOP_GUARDIAN", "status": "ACCEPTED"})
            state = {
                "schema": "pg1-native-stop-state/v2",
                "status": "FALLBACK_STOP_REQUEST_ACCEPTED",
                "capsule_sha256": self.capsule_sha256,
                "attempt_run_id": self.attempt_run_id,
                "instance_id": self.instance_id,
                "failure": failure,
                "events": events,
                "fallback_key": self.guardian_key(),
                "fallback_response": fallback,
                "destroy_requested": False,
            }
            atomic_json(self.state_path, state)
            return state
        except Exception as error:
            events.append(
                {"action": "S3_STOP_GUARDIAN", "status": "FAILED", "error": type(error).__name__}
            )
            state = {
                "schema": "pg1-native-stop-state/v2",
                "status": "STOP_CHANNELS_EXHAUSTED",
                "capsule_sha256": self.capsule_sha256,
                "attempt_run_id": self.attempt_run_id,
                "instance_id": self.instance_id,
                "failure": failure,
                "events": events,
                "destroy_requested": False,
            }
            atomic_json(self.state_path, state)
            raise CapsuleError("primary and fallback stop channels failed") from error


class ProductionBackend:
    """Collision-safe exact-byte production S3/Vast backend."""

    def __init__(self, *, capsule: dict[str, Any], instance_id: int) -> None:
        if instance_id <= 0:
            raise CapsuleError("production backend requires bound positive instance id")
        self.capsule = capsule
        self.instance_id = instance_id

    def metadata(self, *, kind: str, source_sha256: str) -> dict[str, str]:
        return {
            "attempt-run-id": self.capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "capsule-sha256": self.capsule["content_address"]["digest"],
            "object-kind": kind,
            "source-sha256": source_sha256,
        }

    def upload_command(
        self, *, kind: str, source_path: Path, object_key: str
    ) -> list[str]:
        digest = _sha256(source_path)
        return [
            *_aws_prefix(), "s3api", "put-object",
            "--bucket", AUTHORIZATION_BUCKET,
            "--key", object_key,
            "--body", str(source_path),
            "--if-none-match", "*",
            "--checksum-algorithm", "SHA256",
            "--checksum-sha256", _checksum(source_path),
            "--content-length", str(source_path.stat().st_size),
            "--content-type", "application/json",
            "--server-side-encryption", "AES256",
            "--metadata", json.dumps(
                self.metadata(kind=kind, source_sha256=digest),
                sort_keys=True,
                separators=(",", ":"),
            ),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        ]

    @staticmethod
    def download_command(object_key: str, version_id: str, target: Path) -> list[str]:
        return [
            *_aws_prefix(), "s3api", "get-object",
            "--bucket", AUTHORIZATION_BUCKET,
            "--key", object_key,
            "--version-id", version_id,
            "--checksum-mode", "ENABLED",
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
            str(target),
        ]

    def stop_command(self, api_key: str) -> list[str]:
        return [
            "vastai", "stop", "instance", str(self.instance_id),
            "--api-key", api_key, "--raw",
        ]

    def destroy_command(self, api_key: str) -> list[str]:
        return [
            "vastai", "destroy", "instance", str(self.instance_id),
            "--api-key", api_key, "--raw",
        ]

    @staticmethod
    def _run_json(command: list[str]) -> dict[str, Any]:
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True
        )
        value = json.loads(completed.stdout or "{}")
        if not isinstance(value, dict):
            raise CapsuleError("production backend returned non-object evidence")
        return value

    def durable_sink(
        self, *, kind: str, source_path: Path, object_key: str
    ) -> dict[str, Any]:
        source_sha256 = _sha256(source_path)
        checksum = _checksum(source_path)
        metadata = self.metadata(kind=kind, source_sha256=source_sha256)
        result = self._run_json(
            self.upload_command(kind=kind, source_path=source_path, object_key=object_key)
        )
        receipt = {
            "schema": "pg1-native-durability-receipt/v2",
            "status": "DURABLE_CONDITIONAL_CREATE_RETURNED",
            "kind": kind,
            "capsule_sha256": self.capsule["content_address"]["digest"],
            "attempt_run_id": self.capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "object_key": object_key,
            "source_sha256": source_sha256,
            "checksum_sha256": checksum,
            "content_length": source_path.stat().st_size,
            "content_type": "application/json",
            "server_side_encryption": "AES256",
            "metadata": metadata,
            "version_id": str(result.get("VersionId", "")),
            "etag": str(result.get("ETag", "")),
        }
        if (
            not receipt["version_id"]
            or not receipt["etag"]
            or str(result.get("ChecksumSHA256", "")) != checksum
            or str(result.get("ServerSideEncryption", "")) != "AES256"
        ):
            raise CapsuleError(f"{kind} upload lacks exact durability evidence")
        return receipt

    def verify_durability(
        self, *, kind: str, receipt: dict[str, Any]
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="pg1-durable-") as directory:
            target = Path(directory) / f"{kind}.json"
            result = self._run_json(
                self.download_command(
                    receipt["object_key"], receipt["version_id"], target
                )
            )
            downloaded_sha256 = _sha256(target)
            downloaded_bytes = target.stat().st_size
        if (
            str(result.get("VersionId", "")) != receipt["version_id"]
            or str(result.get("ETag", "")) != receipt["etag"]
            or str(result.get("ChecksumSHA256", "")) != receipt["checksum_sha256"]
            or str(result.get("ServerSideEncryption", ""))
            != receipt["server_side_encryption"]
            or int(result.get("ContentLength", -1)) != receipt["content_length"]
            or str(result.get("ContentType", "")) != receipt["content_type"]
            or result.get("Metadata") != receipt["metadata"]
            or downloaded_bytes != receipt["content_length"]
            or downloaded_sha256 != receipt["source_sha256"]
        ):
            raise CapsuleError(f"{kind} downloaded durability proof changed")
        return {
            "schema": "pg1-native-durability-verification/v2",
            "status": "VERIFIED_EXACT_DOWNLOADED_DURABLE_OBJECT",
            "kind": kind,
            "receipt_sha256": content_sha256(receipt),
            "downloaded_sha256": downloaded_sha256,
            "downloaded_bytes": downloaded_bytes,
        }

    def stop_preserve_scratch(self, *, failure: str) -> dict[str, Any]:
        stopper = ProductionStopper(capsule=self.capsule)
        stopper.bind_instance(self.instance_id)
        return stopper.stop_preserve_scratch(failure=failure)

    def request_destroy(self, *, evidence: dict[str, Any]) -> dict[str, Any]:
        if not evidence.get("durability_verified"):
            raise CapsuleError("destroy requires verified terminal, scratch, and audit")
        self._run_json(self.destroy_command(_load_vast_key()))
        return {
            "status": "DESTROY_REQUEST_ACCEPTED_AFTER_DURABILITY",
            "capsule_sha256": self.capsule["content_address"]["digest"],
            "attempt_run_id": self.capsule["contract"]["attempt_identity"]["attempt_run_id"],
        }
