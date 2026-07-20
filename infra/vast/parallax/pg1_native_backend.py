"""Fixed production durability and Vast lifecycle backend for PG1 native v3."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .pg1_execution_capsule import (
    AUTHORIZATION_BUCKET,
    EXPECTED_BUCKET_OWNER,
    CapsuleError,
    content_sha256,
)


class ProductionBackend:
    """Production transport with fixed S3/Vast commands and no caller hooks."""

    def __init__(self, *, capsule: dict[str, Any], instance_id: int) -> None:
        if instance_id <= 0:
            raise CapsuleError("production backend requires bound positive instance id")
        self.capsule = capsule
        self.instance_id = instance_id

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def upload_command(source_path: Path, object_key: str) -> list[str]:
        return [
            "aws",
            "s3api",
            "put-object",
            "--bucket",
            AUTHORIZATION_BUCKET,
            "--key",
            object_key,
            "--body",
            str(source_path),
            "--expected-bucket-owner",
            EXPECTED_BUCKET_OWNER,
        ]

    @staticmethod
    def verify_command(object_key: str, version_id: str) -> list[str]:
        return [
            "aws",
            "s3api",
            "head-object",
            "--bucket",
            AUTHORIZATION_BUCKET,
            "--key",
            object_key,
            "--version-id",
            version_id,
            "--expected-bucket-owner",
            EXPECTED_BUCKET_OWNER,
        ]

    def stop_command(self) -> list[str]:
        return ["vastai", "stop", "instance", str(self.instance_id), "--raw"]

    def destroy_command(self) -> list[str]:
        return ["vastai", "destroy", "instance", str(self.instance_id), "--raw"]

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
        source_sha256 = self._sha256(source_path)
        result = self._run_json(self.upload_command(source_path, object_key))
        version_id = str(result.get("VersionId", ""))
        etag = str(result.get("ETag", ""))
        if not version_id or not etag:
            raise CapsuleError(f"{kind} upload lacks version evidence")
        return {
            "schema": "pg1-native-durability-receipt/v1",
            "status": "DURABLE_RECEIPT_RETURNED",
            "kind": kind,
            "capsule_sha256": self.capsule["content_address"]["digest"],
            "attempt_run_id": self.capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "object_key": object_key,
            "source_sha256": source_sha256,
            "version_id": version_id,
            "etag": etag,
        }

    def verify_durability(
        self, *, kind: str, receipt: dict[str, Any]
    ) -> dict[str, Any]:
        head = self._run_json(
            self.verify_command(receipt["object_key"], receipt["version_id"])
        )
        if (
            str(head.get("VersionId", "")) != receipt["version_id"]
            or str(head.get("ETag", "")) != receipt["etag"]
        ):
            raise CapsuleError(f"{kind} durable object identity changed")
        return {
            "schema": "pg1-native-durability-verification/v1",
            "status": "VERIFIED_DURABLE",
            "kind": kind,
            "receipt_sha256": content_sha256(receipt),
        }

    def stop_preserve_scratch(self, *, failure: str) -> dict[str, Any]:
        self._run_json(self.stop_command())
        return {
            "status": "STOP_REQUEST_ACCEPTED_SCRATCH_PRESERVED",
            "instance_id": self.instance_id,
            "failure": failure,
            "destroy_requested": False,
        }

    def request_destroy(self, *, evidence: dict[str, Any]) -> dict[str, Any]:
        if not evidence.get("durability_verified"):
            raise CapsuleError("destroy requires verified terminal, scratch, and audit")
        self._run_json(self.destroy_command())
        return {
            "status": "DESTROY_REQUEST_ACCEPTED_AFTER_DURABILITY",
            "capsule_sha256": self.capsule["content_address"]["digest"],
            "attempt_run_id": self.capsule["contract"]["attempt_identity"]["attempt_run_id"],
        }
