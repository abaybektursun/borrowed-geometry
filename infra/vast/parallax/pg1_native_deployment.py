"""Tracked fixed-layout provisioner and actual PG1 future entrypoint.

The future instance image invokes this module.  It creates the fixed directory
layout, verifies mounted secrets/context/receipts, stages the capsule-bound
source inventory from the immutable image root, writes an exact layout receipt,
and starts only the capsule's fixed bootstrap argv.  It has no provider API,
market, price, rehearsal, or caller-selected path interface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any


PYTHON_EXECUTABLE = Path("/usr/local/bin/python3")
CAPSULE_RUNTIME_PATH = Path("/run/parallax/pg1-execution-capsule.json")
STOP_CONTEXT_RUNTIME_PATH = Path("/run/parallax/pg1-native-stop-context.json")
IMMUTABLE_IMAGE_SOURCE_ROOT = Path("/opt/parallax/image/source")
BOOTSTRAP_SOURCE_ROOT = Path("/opt/parallax/future-freeze/source")
LAYOUT_RECEIPT_PATH = Path("/run/parallax/pg1-native-deployment-layout.json")
BOOTSTRAP_TIMEOUT_SECONDS = 10_800 + 600
FIXED_DIRECTORIES = {
    Path("/opt/parallax/future-freeze"): 0o700,
    Path("/run/parallax"): 0o700,
    Path("/run/parallax/aws"): 0o700,
    Path("/run/secrets"): 0o700,
    Path("/workspace/parallax"): 0o700,
}
FIXED_MOUNTS = {
    CAPSULE_RUNTIME_PATH: 0o400,
    STOP_CONTEXT_RUNTIME_PATH: 0o400,
    Path("/run/parallax/aws/config"): 0o400,
    Path("/run/parallax/aws/credentials"): 0o400,
    Path("/run/secrets/pg1-native-vast-api-key"): 0o400,
    Path("/run/parallax/runtime-image-digest"): 0o400,
}


class DeploymentError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _safe_relative(value: Any) -> Path:
    path = Path(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise DeploymentError("deployment inventory contains an unsafe path")
    return path


def load_capsule_minimal() -> dict[str, Any]:
    if (
        CAPSULE_RUNTIME_PATH.is_symlink()
        or not CAPSULE_RUNTIME_PATH.is_file()
        or stat.S_IMODE(CAPSULE_RUNTIME_PATH.stat().st_mode) != 0o400
    ):
        raise DeploymentError("fixed deployment capsule mount is absent")
    try:
        capsule = json.loads(CAPSULE_RUNTIME_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DeploymentError("fixed deployment capsule is unreadable") from error
    contract = capsule.get("contract") if isinstance(capsule, dict) else None
    if (
        not isinstance(contract, dict)
        or capsule.get("content_address")
        != {
            "algorithm": "sha256",
            "digest": hashlib.sha256(_canonical_bytes(contract)).hexdigest(),
        }
    ):
        raise DeploymentError("deployment capsule content address changed")
    return capsule


def bootstrap_command(capsule: dict[str, Any]) -> list[str]:
    expected = [
        str(PYTHON_EXECUTABLE), "-m", "infra.vast.parallax.pg1_native_bootstrap",
        "--deploy", "--capsule", str(CAPSULE_RUNTIME_PATH),
        "--stop-context", str(STOP_CONTEXT_RUNTIME_PATH),
    ]
    if capsule["contract"]["entrypoints"].get("bootstrap_argv") != expected:
        raise DeploymentError("capsule bootstrap argv changed")
    return expected


def _fallback_bootstrap_command() -> list[str]:
    """Still enter pointer-first bootstrap when source layout validation fails."""

    return [
        str(PYTHON_EXECUTABLE), "-m", "infra.vast.parallax.pg1_native_bootstrap",
        "--deploy", "--capsule", str(CAPSULE_RUNTIME_PATH),
        "--stop-context", str(STOP_CONTEXT_RUNTIME_PATH),
    ]


def _ensure_layout() -> None:
    for path, mode in FIXED_DIRECTORIES.items():
        path.mkdir(parents=True, exist_ok=True, mode=mode)
        os.chmod(path, mode)
        if path.is_symlink() or not path.is_dir() or stat.S_IMODE(path.stat().st_mode) != mode:
            raise DeploymentError(f"fixed deployment directory changed: {path}")
    for path, mode in FIXED_MOUNTS.items():
        if (
            path.is_symlink()
            or not path.is_file()
            or stat.S_IMODE(path.stat().st_mode) != mode
        ):
            raise DeploymentError(f"fixed deployment mount changed: {path}")


def _verify_context_receipts(context: dict[str, Any]) -> None:
    contract = context.get("contract") if isinstance(context, dict) else None
    receipts = contract.get("runtime_receipts") if isinstance(contract, dict) else None
    expected = {
        "python": Path("/usr/local/bin/python3"),
        "aws": Path("/usr/local/bin/aws"),
        "vast": Path("/usr/local/bin/vastai"),
        "aws_config": Path("/run/parallax/aws/config"),
        "aws_credentials": Path("/run/parallax/aws/credentials"),
        "vast_api_key": Path("/run/secrets/pg1-native-vast-api-key"),
        "runtime_image": Path("/run/parallax/runtime-image-digest"),
    }
    if not isinstance(receipts, dict) or set(receipts) != set(expected):
        raise DeploymentError("deployment receipt inventory changed")
    for label, path in expected.items():
        receipt = receipts[label]
        if (
            not isinstance(receipt, dict)
            or receipt.get("path") != str(path)
            or receipt.get("mode") not in {"0755", "0400"}
            or path.is_symlink()
            or not path.is_file()
            or stat.S_IMODE(path.stat().st_mode) != int(receipt["mode"], 8)
            or _sha256(path) != receipt.get("sha256")
        ):
            raise DeploymentError(f"deployment {label} provenance changed")


def _inventory(capsule: dict[str, Any]) -> dict[Path, str]:
    values: dict[Path, str] = {}
    for row in capsule["contract"]["artifacts"].values():
        values[_safe_relative(row["path"])] = str(row["sha256"])
    for path, digest in capsule["contract"]["runtime_wiring"].items():
        values[_safe_relative(path)] = str(digest)
    return values


def stage_exact_runtime(capsule: dict[str, Any]) -> dict[str, Any]:
    if BOOTSTRAP_SOURCE_ROOT.exists():
        raise DeploymentError("refusing to merge fixed bootstrap source root")
    if IMMUTABLE_IMAGE_SOURCE_ROOT.is_symlink() or not IMMUTABLE_IMAGE_SOURCE_ROOT.is_dir():
        raise DeploymentError("immutable image source root is absent")
    rows: list[dict[str, Any]] = []
    try:
        for relative, expected_sha256 in sorted(
            _inventory(capsule).items(), key=lambda item: str(item[0])
        ):
            source = IMMUTABLE_IMAGE_SOURCE_ROOT / relative
            target = BOOTSTRAP_SOURCE_ROOT / relative
            if source.is_symlink() or not source.is_file() or _sha256(source) != expected_sha256:
                raise DeploymentError(f"immutable deployment source changed: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
            os.chmod(target, 0o400)
            if _sha256(target) != expected_sha256:
                raise DeploymentError(f"staged deployment source changed: {relative}")
            rows.append(
                {
                    "path": str(relative),
                    "sha256": expected_sha256,
                    "bytes": target.stat().st_size,
                    "mode": "0400",
                }
            )
    except Exception:
        shutil.rmtree(BOOTSTRAP_SOURCE_ROOT, ignore_errors=True)
        raise
    return {
        "schema": "pg1-native-deployment-layout-receipt/v1",
        "status": "FIXED_LAYOUT_AND_EXACT_RUNTIME_STAGED",
        "capsule_sha256": capsule["content_address"]["digest"],
        "immutable_source_root": str(IMMUTABLE_IMAGE_SOURCE_ROOT),
        "bootstrap_source_root": str(BOOTSTRAP_SOURCE_ROOT),
        "directories": {str(path): f"{mode:04o}" for path, mode in FIXED_DIRECTORIES.items()},
        "mounts": {str(path): f"{mode:04o}" for path, mode in FIXED_MOUNTS.items()},
        "files": rows,
        "file_count": len(rows),
        "bootstrap_argv": bootstrap_command(capsule),
        "provider_calls": 0,
    }


def _write_receipt(receipt: dict[str, Any]) -> None:
    if LAYOUT_RECEIPT_PATH.exists():
        raise DeploymentError("refusing to overwrite deployment layout receipt")
    data = _canonical_bytes(receipt)
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{LAYOUT_RECEIPT_PATH.name}.", dir=LAYOUT_RECEIPT_PATH.parent
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o400)
        os.replace(temporary, LAYOUT_RECEIPT_PATH)
    finally:
        temporary.unlink(missing_ok=True)


def validate_layout_receipt(capsule: dict[str, Any]) -> dict[str, Any]:
    """Recheck the exact provisioned layout before bootstrap imports runtime owners."""

    if (
        LAYOUT_RECEIPT_PATH.is_symlink()
        or not LAYOUT_RECEIPT_PATH.is_file()
        or stat.S_IMODE(LAYOUT_RECEIPT_PATH.stat().st_mode) != 0o400
    ):
        raise DeploymentError("fixed deployment layout receipt is absent")
    try:
        receipt = json.loads(LAYOUT_RECEIPT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DeploymentError("fixed deployment layout receipt is unreadable") from error
    expected_paths = {
        str(path): digest for path, digest in _inventory(capsule).items()
    }
    rows = receipt.get("files") if isinstance(receipt, dict) else None
    observed = {
        str(row.get("path")): str(row.get("sha256"))
        for row in rows
        if isinstance(row, dict)
    } if isinstance(rows, list) else {}
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {
            "schema", "status", "capsule_sha256", "immutable_source_root",
            "bootstrap_source_root", "directories", "mounts", "files",
            "file_count", "bootstrap_argv", "provider_calls",
        }
        or receipt.get("schema") != "pg1-native-deployment-layout-receipt/v1"
        or receipt.get("status") != "FIXED_LAYOUT_AND_EXACT_RUNTIME_STAGED"
        or receipt.get("capsule_sha256") != capsule["content_address"]["digest"]
        or receipt.get("immutable_source_root") != str(IMMUTABLE_IMAGE_SOURCE_ROOT)
        or receipt.get("bootstrap_source_root") != str(BOOTSTRAP_SOURCE_ROOT)
        or receipt.get("directories")
        != {str(path): f"{mode:04o}" for path, mode in FIXED_DIRECTORIES.items()}
        or receipt.get("mounts")
        != {str(path): f"{mode:04o}" for path, mode in FIXED_MOUNTS.items()}
        or receipt.get("file_count") != len(expected_paths)
        or observed != expected_paths
        or receipt.get("bootstrap_argv") != bootstrap_command(capsule)
        or receipt.get("provider_calls") != 0
    ):
        raise DeploymentError("deployment layout receipt identity changed")
    for row in rows:
        if (
            set(row) != {"path", "sha256", "bytes", "mode"}
            or row.get("mode") != "0400"
            or not isinstance(row.get("bytes"), int)
            or row["bytes"] < 0
        ):
            raise DeploymentError("deployment staged file receipt changed")
        target = BOOTSTRAP_SOURCE_ROOT / _safe_relative(row["path"])
        if (
            target.is_symlink()
            or not target.is_file()
            or stat.S_IMODE(target.stat().st_mode) != 0o400
            or target.stat().st_size != row["bytes"]
            or _sha256(target) != row["sha256"]
        ):
            raise DeploymentError("deployment staged runtime verification changed")
    return receipt


def provision_and_launch() -> int:
    capsule: dict[str, Any] | None = None
    try:
        _ensure_layout()
        capsule = load_capsule_minimal()
        context = json.loads(STOP_CONTEXT_RUNTIME_PATH.read_text(encoding="utf-8"))
        _verify_context_receipts(context)
        receipt = stage_exact_runtime(capsule)
        _write_receipt(receipt)
        command = bootstrap_command(capsule)
    except BaseException:
        # The stdlib-first bootstrap owns pointer publication and lifecycle
        # fallback even when provisioning itself was incomplete.
        command = _fallback_bootstrap_command()
    completed = subprocess.run(
        command,
        check=False,
        timeout=BOOTSTRAP_TIMEOUT_SECONDS,
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": "/nonexistent",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONPATH": str(
                BOOTSTRAP_SOURCE_ROOT
                if (
                    BOOTSTRAP_SOURCE_ROOT
                    / "infra/vast/parallax/pg1_native_bootstrap.py"
                ).is_file()
                else IMMUTABLE_IMAGE_SOURCE_ROOT
            ),
        },
    )
    if completed.returncode != 0:
        raise DeploymentError("supervised bootstrap exited nonzero")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--capsule", type=Path)
    parser.add_argument("--stop-context", type=Path)
    args = parser.parse_args(argv)
    if (
        not args.launch
        or args.capsule != CAPSULE_RUNTIME_PATH
        or args.stop_context != STOP_CONTEXT_RUNTIME_PATH
    ):
        raise DeploymentError("production deployment argv changed")
    return provision_and_launch()


if __name__ == "__main__":
    raise SystemExit(main())
