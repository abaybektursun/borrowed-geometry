"""Paid, disposable Vast local-volume persistence rehearsal.

This is the only command in the PARALLAX control package that mutates Vast
before H100 provisioning. It requires an explicit phrase, writes an event log,
and cleans up both gateway instances and the 15 GB test volume in ``finally``.
No research data is involved.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file


GO_PHRASE = "REHEARSE_15GB"
GATEWAY_TEMPLATE_HASH = "a49dfc59f765f8c5b9c1e0c3a318a486"  # Vast recommended NVIDIA CUDA, SSH-direct.


class VastMutation:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.identity = resolve_vast_identity()

    def call(self, arguments: list[str], *, timeout: int = 120) -> Any:
        # Never add --explain/--curl: those surfaces can echo the credential URL.
        read_only = arguments[0] in {"search", "show"}
        command = ["vastai", *arguments, *(["--raw"] if read_only else [])]
        started = time.monotonic()
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        payload = parse_vast_output(
            read_only=read_only,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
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
                "32",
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
            if status == "running":
                endpoint = self._ssh_endpoint(instance_id)
                if endpoint and self._ssh_ready(endpoint):
                    return {**last, **endpoint}
            if status in {"error", "failed", "exited"}:
                raise RuntimeError(f"gateway entered terminal status: {status}")
            time.sleep(5)
        raise TimeoutError(f"gateway did not become SSH-ready: {last}")

    def _ssh_endpoint(self, instance_id: int) -> dict[str, Any] | None:
        completed = subprocess.run(
            ["vastai", "ssh-url", str(instance_id)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if completed.returncode != 0:
            return None
        return parse_ssh_url(completed.stdout)

    def _ssh_ready(self, instance: dict[str, Any]) -> bool:
        completed = subprocess.run(
            [
                "ssh",
                "-q",
                "-i",
                str(self.identity),
                "-p",
                str(instance["ssh_port"]),
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ConnectTimeout=5",
                f"{instance['ssh_user']}@{instance['ssh_host']}",
                "true",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return completed.returncode == 0

    def scp_to(self, instance: dict[str, Any], source: Path, remote_path: str) -> None:
        self._scp(instance, str(source), f"{instance['ssh_user']}@{instance['ssh_host']}:{remote_path}")

    def scp_from(self, instance: dict[str, Any], remote_path: str, destination: Path) -> None:
        self._scp(instance, f"{instance['ssh_user']}@{instance['ssh_host']}:{remote_path}", str(destination))

    def _scp(self, instance: dict[str, Any], source: str, destination: str) -> None:
        started = time.monotonic()
        completed = subprocess.run(
            [
                "scp",
                "-q",
                "-i",
                str(self.identity),
                "-P",
                str(instance["ssh_port"]),
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ConnectTimeout=30",
                source,
                destination,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"SCP failed: {completed.stderr.strip()[:500]}")
        self.events.append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "operation": "scp",
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "success": True,
            }
        )


def parse_vast_output(*, read_only: bool, stdout: str, stderr: str) -> Any:
    stdout = stdout.strip()
    stderr = stderr.strip()
    combined = (stdout + "\n" + stderr).lower()
    if any(marker in combined for marker in ("failed with error", "failed to", "error occurred")):
        raise RuntimeError(f"Vast command failed: {(stdout or stderr)[:500]}")
    if read_only:
        if not stdout:
            raise RuntimeError("Vast read command returned an empty response")
        return json.loads(stdout)
    # Vast CLI 0.5.0's mutation --raw path can emit an empty body. Its stable
    # human form contains the API dict after Created/Started.
    match = re.search(r"(?:Created|Started)\.\s*(\{.*?\})(?:\n|$)", stdout)
    return ast.literal_eval(match.group(1)) if match else stdout


def parse_ssh_url(stdout: str) -> dict[str, Any] | None:
    match = re.search(r"ssh://([^@\s]+)@([^:\s]+):(\d+)", stdout)
    if not match:
        return None
    return {
        "ssh_user": match.group(1),
        "ssh_host": match.group(2),
        "ssh_port": int(match.group(3)),
    }


def canonical_public_key(value: str) -> str:
    fields = value.strip().split()
    if len(fields) < 2:
        raise ValueError("invalid SSH public key")
    return " ".join(fields[:2])


def resolve_vast_identity(ssh_dir: Path | None = None) -> Path:
    ssh_dir = ssh_dir or (Path.home() / ".ssh")
    completed = subprocess.run(
        ["vastai", "show", "ssh-keys", "--raw"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    rows = json.loads(completed.stdout)
    registered = {
        canonical_public_key(str(row[field]))
        for row in rows
        for field in ("public_key", "ssh_key", "key")
        if row.get(field)
    }
    for public_path in sorted(ssh_dir.glob("*.pub")):
        try:
            public = canonical_public_key(public_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        private_path = public_path.with_suffix("")
        if public in registered and private_path.is_file():
            return private_path
    raise FileNotFoundError("no local private key matches a Vast-registered public key")


def _contract_id(payload: Any, key: str) -> int:
    if not isinstance(payload, dict) or payload.get("success") is not True:
        raise RuntimeError(f"Vast create failed: {payload}")
    for candidate in (key, "new_contract", "volume_name", "id"):
        if candidate in payload:
            value = str(payload[candidate])
            if value.startswith("V."):
                value = value[2:]
            return int(value)
    raise RuntimeError(f"Vast response has no contract ID: {payload}")


def rehearse(audit_path: Path, output_path: Path) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    bundle = audit.get("selected_volume_bundle")
    if not isinstance(bundle, dict):
        raise ValueError("market audit contains no accessible volume bundle")
    volume_offer = bundle["volume"]
    machine_id = int(volume_offer["machine_id"])
    vast = VastMutation()
    baseline_volumes = {
        int(row["id"]) for row in vast.call(["show", "volumes"])
    }
    baseline_instances = {
        int(row["id"]) for row in vast.call(["show", "instances"])
    }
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
                    "parallax_rehearsal_delete_me",
                ]
            )
            volume_id = _contract_id(created_volume, "volume_name")

            for attempt in (1, 2):
                gateway = vast.best_gateway(machine_id)
                created_instance = vast.call(
                    [
                        "create",
                        "instance",
                        str(gateway["id"]),
                        "--template_hash",
                        GATEWAY_TEMPLATE_HASH,
                        "--disk",
                        "32",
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
                instance = vast.wait_instance(instance_id)

                if attempt == 1:
                    vast.scp_to(instance, fixture, "/volume/parallax-fixture.bin")
                restored = root / f"restored-{attempt}.bin"
                vast.scp_from(instance, "/volume/parallax-fixture.bin", restored)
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
        except BaseException as error:
            failure = {"type": type(error).__name__, "message": str(error)}
            result["status"] = "RED_REHEARSAL"
        finally:
            for instance_id in list(instance_ids):
                try:
                    vast.call(["destroy", "instance", str(instance_id)])
                except Exception as error:  # cleanup must continue for all resources
                    cleanup_errors.append(f"instance {instance_id}: {error}")
            try:
                current_instances = vast.call(["show", "instances"])
                orphan_instances = [
                    int(row["id"])
                    for row in current_instances
                    if int(row["id"]) not in baseline_instances
                    and str(row.get("label", "")).startswith("parallax-volume-rehearsal-")
                ]
                for orphan_id in orphan_instances:
                    vast.call(["destroy", "instance", str(orphan_id)])
                remaining_instances = vast.call(["show", "instances"])
                remaining_orphans = [
                    int(row["id"])
                    for row in remaining_instances
                    if int(row["id"]) not in baseline_instances
                    and str(row.get("label", "")).startswith("parallax-volume-rehearsal-")
                ]
                if remaining_orphans:
                    cleanup_errors.append(f"orphan rehearsal instances remain: {remaining_orphans}")
            except Exception as error:
                cleanup_errors.append(f"account-level instance cleanup verification: {error}")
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

            # Recovery net: a provider response-format change must never hide a
            # newly created rehearsal volume from cleanup.
            try:
                current_volumes = vast.call(["show", "volumes"])
                orphan_ids = [
                    int(row["id"])
                    for row in current_volumes
                    if int(row["id"]) not in baseline_volumes
                    and row.get("label") == "parallax_rehearsal_delete_me"
                ]
                for orphan_id in orphan_ids:
                    vast.call(["delete", "volume", str(orphan_id)])
                remaining = vast.call(["show", "volumes"])
                remaining_orphans = [
                    int(row["id"])
                    for row in remaining
                    if int(row["id"]) not in baseline_volumes
                    and row.get("label") == "parallax_rehearsal_delete_me"
                ]
                if remaining_orphans:
                    cleanup_errors.append(f"orphan rehearsal volumes remain: {remaining_orphans}")
            except Exception as error:
                cleanup_errors.append(f"account-level volume cleanup verification: {error}")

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
