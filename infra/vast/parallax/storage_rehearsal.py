"""Paid, disposable Vast local-volume persistence rehearsal.

This is the only command in the PARALLAX control package that mutates Vast
before H100 provisioning. It requires an explicit phrase, writes an event log,
and cleans up both gateway instances and the 15 GB test volume in ``finally``.
No research data is involved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file


GO_PHRASE = "REHEARSE_15GB"
BASE_IMAGE = (
    "pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime@"
    "sha256:3f84073b96298532482772073d00a19f94c9cde20bb5321a8452cdb0ab05e020"
)


class VastMutation:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def call(self, arguments: list[str], *, timeout: int = 120) -> Any:
        # Never add --explain/--curl: those surfaces can echo the credential URL.
        command = ["vastai", *arguments, "--raw"]
        started = time.monotonic()
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        payload = json.loads(completed.stdout) if completed.stdout.strip() else None
        self.events.append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "operation": " ".join(arguments[:2]),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "success": True,
            }
        )
        return payload

    def best_gateway(self, machine_id: int) -> dict[str, Any]:
        rows = self.call(
            [
                "search",
                "offers",
                f"machine_id={machine_id} num_gpus=1 rentable=true rented=false",
                "--limit",
                "20",
                "--storage",
                "20",
                "--order",
                "dph_total",
            ]
        )
        if not rows:
            raise RuntimeError(f"no rentable gateway on volume machine {machine_id}")
        rows.sort(key=lambda row: float(row.get("dph_total", float("inf"))))
        return rows[0]

    def wait_instance(self, instance_id: int, timeout_seconds: int = 360) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            last = self.call(["show", "instance", str(instance_id)], timeout=30)
            status = str(last.get("actual_status", last.get("status", ""))).lower()
            if status == "running" and last.get("ssh_host"):
                return last
            if status in {"error", "failed", "exited"}:
                raise RuntimeError(f"gateway entered terminal status: {status}")
            time.sleep(5)
        raise TimeoutError(f"gateway did not become SSH-ready: {last}")


def _contract_id(payload: Any, key: str) -> int:
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise RuntimeError(f"Vast create failed: {payload}")
    for candidate in (key, "new_contract", "id"):
        if candidate in payload:
            return int(payload[candidate])
    raise RuntimeError(f"Vast response has no contract ID: {payload}")


def rehearse(audit_path: Path, output_path: Path) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    bundle = audit.get("selected_volume_bundle")
    if not isinstance(bundle, dict):
        raise ValueError("market audit contains no accessible volume bundle")
    volume_offer = bundle["volume"]
    machine_id = int(volume_offer["machine_id"])
    vast = VastMutation()
    volume_id: int | None = None
    instance_ids: list[int] = []
    cleanup_errors: list[str] = []
    started = time.monotonic()
    failure: dict[str, str] | None = None
    result: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RED_INCOMPLETE",
        "provider": "vast.ai",
        "volume_offer_id": volume_offer["id"],
        "machine_id": machine_id,
        "volume_size_gb": 15,
    }

    with tempfile.TemporaryDirectory(prefix="parallax-volume-rehearsal-") as temporary:
        root = Path(temporary)
        fixture = root / "fixture.bin"
        # Deterministic, non-sensitive payload large enough to detect truncation.
        block = hashlib.sha256(b"parallax-volume-rehearsal-v1").digest()
        fixture.write_bytes(block * (1024 * 1024 // len(block)))
        expected_sha = sha256_file(fixture)
        try:
            created_volume = vast.call(
                [
                    "create",
                    "volume",
                    str(volume_offer["id"]),
                    "--size",
                    "15",
                    "--name",
                    "parallax-rehearsal-delete-me",
                ]
            )
            volume_id = _contract_id(created_volume, "new_contract")

            for attempt in (1, 2):
                gateway = vast.best_gateway(machine_id)
                created_instance = vast.call(
                    [
                        "create",
                        "instance",
                        str(gateway["id"]),
                        "--image",
                        BASE_IMAGE,
                        "--disk",
                        "20",
                        "--ssh",
                        "--direct",
                        "--link-volume",
                        str(volume_id),
                        "--mount-path",
                        "/volume",
                        "--label",
                        f"parallax-volume-rehearsal-{attempt}",
                        "--cancel-unavail",
                    ]
                )
                instance_id = _contract_id(created_instance, "new_contract")
                instance_ids.append(instance_id)
                vast.wait_instance(instance_id)

                if attempt == 1:
                    vast.call(
                        ["copy", f"local:{fixture}", f"C.{instance_id}:/volume/parallax-fixture.bin"],
                        timeout=300,
                    )
                restored = root / f"restored-{attempt}.bin"
                vast.call(
                    ["copy", f"C.{instance_id}:/volume/parallax-fixture.bin", f"local:{restored}"],
                    timeout=300,
                )
                if sha256_file(restored) != expected_sha:
                    raise AssertionError(f"restore checksum mismatch on attach {attempt}")

                vast.call(["destroy", "instance", str(instance_id)])
                instance_ids.remove(instance_id)
                # Give Vast time to release the volume before re-attachment.
                time.sleep(5)

            result.update(
                {
                    "status": "GREEN",
                    "fixture_bytes": fixture.stat().st_size,
                    "fixture_sha256": expected_sha,
                    "attach_cycles": 2,
                }
            )
        except Exception as error:
            failure = {"type": type(error).__name__, "message": str(error)}
            result["status"] = "RED_REHEARSAL"
        finally:
            for instance_id in list(instance_ids):
                try:
                    vast.call(["destroy", "instance", str(instance_id)])
                except Exception as error:  # cleanup must continue for all resources
                    cleanup_errors.append(f"instance {instance_id}: {error}")
            if volume_id is not None:
                last_error: Exception | None = None
                for _ in range(6):
                    try:
                        vast.call(["delete", "volume", str(volume_id)])
                        last_error = None
                        break
                    except Exception as error:
                        last_error = error
                        time.sleep(5)
                if last_error is not None:
                    cleanup_errors.append(f"volume {volume_id}: {last_error}")

        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if failure is not None:
            result["failure"] = failure
        result["cleanup_errors"] = cleanup_errors
        result["cleanup_status"] = "GREEN" if not cleanup_errors else "RED"
        result["events"] = vast.events
        if cleanup_errors:
            result["status"] = "RED_CLEANUP"
        atomic_json(output_path, result)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", default="NO_GO")
    parser.add_argument("--market-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.go != GO_PHRASE:
        print(f"NO_GO: pass --go {GO_PHRASE} to authorize the disposable paid rehearsal")
        return 2
    result = rehearse(args.market_audit, args.output)
    print(json.dumps({"output": str(args.output), "status": result["status"]}))
    return 0 if result["status"] == "GREEN" else 3


if __name__ == "__main__":
    raise SystemExit(main())
