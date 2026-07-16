"""One-command, no-science PARALLAX H100 preflight."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import atomic_json
from .image_smoke import run as image_smoke
from .parallax_entities import cache_inventory


MAX_PREFLIGHT_MINUTES = 30


def run(
    *, matrix: Path, lock: Path, cache_root: Path, durable_root: Path, require_h100: bool
) -> dict[str, Any]:
    started = time.monotonic()
    if not durable_root.is_dir():
        raise FileNotFoundError(f"durable store is not mounted: {durable_root}")
    probe = durable_root / ".parallax_preflight_probe"
    probe.write_bytes(b"parallax-preflight-v1\n")
    if probe.read_bytes() != b"parallax-preflight-v1\n":
        raise IOError("durable store round-trip changed bytes")
    probe.unlink()

    environment = image_smoke(lock, require_h100=require_h100)
    inventory = cache_inventory(matrix, cache_root)
    if not inventory["all_present"]:
        missing = [row["repo"] for row in inventory["entities"] if not row["present"] or not row["has_config"]]
        raise FileNotFoundError(f"frozen model cache is incomplete; downloads are forbidden: {missing}")
    elapsed = time.monotonic() - started
    if elapsed > MAX_PREFLIGHT_MINUTES * 60:
        raise TimeoutError(f"preflight exceeded {MAX_PREFLIGHT_MINUTES} minutes")
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN",
        "mode": "NO_SCIENCE_PREFLIGHT",
        "elapsed_seconds": elapsed,
        "max_minutes": MAX_PREFLIGHT_MINUTES,
        "environment": environment,
        "cache": inventory,
        "durable_roundtrip": "GREEN",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--durable-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-h100", action="store_true")
    args = parser.parse_args()
    report = run(
        matrix=args.matrix,
        lock=args.lock,
        cache_root=args.cache_root,
        durable_root=args.durable_root,
        require_h100=args.require_h100,
    )
    atomic_json(args.output, report)
    print(json.dumps({"output": str(args.output), "status": report["status"], "mode": report["mode"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
