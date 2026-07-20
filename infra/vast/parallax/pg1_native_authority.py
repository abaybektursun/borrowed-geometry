"""Fixed production issuer and atomic PG1 one-shot authorization consumer.

The production trust root is a single versioned S3 namespace.  Issuance and
consumption both use conditional object creation; callers cannot substitute a
store, issuer, bucket, key prefix, or command runner.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .pg1_execution_capsule import (
    AUTHORIZATION_BUCKET,
    AUTHORIZATION_PREFIX,
    AUTHORIZATION_RECEIPT_SCHEMA,
    AUTHORIZATION_STATUS,
    EXPECTED_BUCKET_OWNER,
    PRODUCTION_AUTHORIZATION_ISSUER,
    CapsuleError,
    addressed,
    content_sha256,
    validate_execution_authorization,
)


class ProductionAuthorizationStore:
    """S3-backed production authority; intentionally has no injectable seams."""

    @staticmethod
    def issued_key(capsule: dict[str, Any]) -> str:
        return f"{AUTHORIZATION_PREFIX}/issued/{capsule['content_address']['digest']}.json"

    @staticmethod
    def consumed_key(
        capsule: dict[str, Any], authorization: dict[str, Any]
    ) -> str:
        return (
            f"{AUTHORIZATION_PREFIX}/consumed/"
            f"{capsule['content_address']['digest']}/"
            f"{authorization['content_address']['digest']}.json"
        )

    @classmethod
    def owner_key(
        cls, capsule: dict[str, Any], authorization: dict[str, Any], owner: str
    ) -> str:
        if owner not in {"job", "cell", "worker", "critic"}:
            raise CapsuleError("unknown production execution owner")
        return f"{cls.consumed_key(capsule, authorization)}/owners/{owner}.json"

    @classmethod
    def issue_command(cls, capsule: dict[str, Any], body: Path) -> list[str]:
        return [
            "s3api", "put-object", "--bucket", AUTHORIZATION_BUCKET,
            "--key", cls.issued_key(capsule),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER, "--body", str(body),
            "--content-type", "application/json", "--if-none-match", "*",
        ]

    @classmethod
    def load_command(cls, capsule: dict[str, Any], target: Path) -> list[str]:
        return [
            "s3api", "get-object", "--bucket", AUTHORIZATION_BUCKET,
            "--key", cls.issued_key(capsule),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER, str(target),
        ]

    @classmethod
    def consume_command(
        cls, capsule: dict[str, Any], authorization: dict[str, Any], body: Path
    ) -> list[str]:
        return [
            "s3api", "put-object", "--bucket", AUTHORIZATION_BUCKET,
            "--key", cls.consumed_key(capsule, authorization),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER, "--body", str(body),
            "--content-type", "application/json", "--if-none-match", "*",
        ]

    @staticmethod
    def verify_consume_command(consume_key: str, version_id: str) -> list[str]:
        return [
            "s3api", "head-object", "--bucket", AUTHORIZATION_BUCKET,
            "--key", consume_key, "--version-id", version_id,
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
        ]

    @classmethod
    def owner_consume_command(
        cls,
        capsule: dict[str, Any],
        authorization: dict[str, Any],
        owner: str,
        body: Path,
    ) -> list[str]:
        return [
            "s3api", "put-object", "--bucket", AUTHORIZATION_BUCKET,
            "--key", cls.owner_key(capsule, authorization, owner),
            "--expected-bucket-owner", EXPECTED_BUCKET_OWNER,
            "--body", str(body), "--content-type", "application/json",
            "--if-none-match", "*",
        ]

    @staticmethod
    def _aws(*arguments: str) -> dict[str, Any]:
        completed = subprocess.run(
            ["aws", *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
        value = json.loads(completed.stdout or "{}")
        if not isinstance(value, dict):
            raise CapsuleError("production authority returned non-object evidence")
        return value

    @staticmethod
    def build_authorization(
        capsule: dict[str, Any], *, authorization_id: str, instance_id: int
    ) -> dict[str, Any]:
        if not authorization_id or instance_id <= 0:
            raise CapsuleError("production issuer requires explicit authority and instance")
        capsule_contract = capsule["contract"]
        contract = {
            "authorization_id": authorization_id,
            "capsule_sha256": capsule["content_address"]["digest"],
            "source_run_id": capsule_contract["source_identity"]["source_run_id"],
            "attempt_run_id": capsule_contract["attempt_identity"]["attempt_run_id"],
            "scope": "PG1_NATIVE_ONE_SHOT_EXECUTION",
            "one_shot": True,
            "h100_authority": True,
            "issuer": PRODUCTION_AUTHORIZATION_ISSUER,
            "store_uri": f"s3://{AUTHORIZATION_BUCKET}/{AUTHORIZATION_PREFIX}",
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
        return authorization

    def issue(
        self, capsule: dict[str, Any], *, authorization_id: str, instance_id: int
    ) -> dict[str, Any]:
        """Atomically issue once. This is an operator path, never a capsule path."""

        authorization = self.build_authorization(
            capsule, authorization_id=authorization_id, instance_id=instance_id
        )
        with tempfile.NamedTemporaryFile("w", encoding="utf-8") as handle:
            json.dump(authorization, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            response = self._aws(*self.issue_command(capsule, Path(handle.name)))
        if not response.get("VersionId") or not response.get("ETag"):
            raise CapsuleError("production authorization issuance lacks version evidence")
        return authorization

    def load_issued(self, capsule: dict[str, Any]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="pg1-authority-") as directory:
            target = Path(directory) / "authorization.json"
            response = self._aws(*self.load_command(capsule, target))
            if not response.get("VersionId") or not response.get("ETag"):
                raise CapsuleError("trusted authorization read lacks object identity")
            authorization = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(authorization, dict):
            raise CapsuleError("trusted authorization object is not an object")
        return validate_execution_authorization(authorization, capsule)

    def consume(
        self, capsule: dict[str, Any], authorization: dict[str, Any]
    ) -> dict[str, Any]:
        validate_execution_authorization(authorization, capsule)
        consume_key = self.consumed_key(capsule, authorization)
        marker = {
            "schema": "pg1-native-authorization-consumption-marker/v1",
            "authorization_sha256": authorization["content_address"]["digest"],
            "capsule_sha256": capsule["content_address"]["digest"],
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8") as handle:
            json.dump(marker, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            response = self._aws(
                *self.consume_command(capsule, authorization, Path(handle.name))
            )
        version_id = str(response.get("VersionId", ""))
        etag = str(response.get("ETag", ""))
        if not version_id or not etag:
            raise CapsuleError("atomic authorization consumption lacks version evidence")
        contract = authorization["contract"]
        return {
            "schema": AUTHORIZATION_RECEIPT_SCHEMA,
            "status": "CONSUMED_EXACTLY_ONCE",
            "authorization_sha256": authorization["content_address"]["digest"],
            "capsule_sha256": capsule["content_address"]["digest"],
            "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
            "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
            "one_shot_consumed": True,
            "h100_authority": True,
            "issuer": contract["issuer"],
            "store_uri": contract["store_uri"],
            "consume_key": consume_key,
            "consume_version_id": version_id,
            "consume_etag": etag,
        }

    def consume_owner(
        self,
        capsule: dict[str, Any],
        authorization: dict[str, Any],
        receipt: dict[str, Any],
        *,
        owner: str,
    ) -> dict[str, Any]:
        """Atomically admit each downstream owner once after trusted consumption."""

        from .pg1_execution_capsule import validate_authorization_receipt

        validate_authorization_receipt(receipt, authorization, capsule)
        head = self._aws(
            *self.verify_consume_command(
                receipt["consume_key"], receipt["consume_version_id"]
            )
        )
        if (
            str(head.get("VersionId", "")) != receipt["consume_version_id"]
            or str(head.get("ETag", "")) != receipt["consume_etag"]
        ):
            raise CapsuleError("trusted base consumption receipt is absent or changed")
        marker = {
            "schema": "pg1-native-owner-consumption-marker/v1",
            "owner": owner,
            "authorization_sha256": authorization["content_address"]["digest"],
            "base_receipt_sha256": content_sha256(receipt),
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8") as handle:
            json.dump(marker, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            response = self._aws(
                *self.owner_consume_command(
                    capsule, authorization, owner, Path(handle.name)
                )
            )
        if not response.get("VersionId") or not response.get("ETag"):
            raise CapsuleError(f"{owner} atomic admission lacks version evidence")
        return {
            "status": "OWNER_CONSUMED_EXACTLY_ONCE",
            "owner": owner,
            "key": self.owner_key(capsule, authorization, owner),
            "version_id": str(response["VersionId"]),
            "etag": str(response["ETag"]),
        }
