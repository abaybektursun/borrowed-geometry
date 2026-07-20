"""Dispatch the native PG1 v3 graph through its real controller owner.

This module does not validate individual consumers and does not materialize a
checkout projection.  Exact bundle-plus-overlay materialization is a separate
remote receipt gate.  The controller owns graph order and each deployed module
owns its own receipt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import atomic_json
from .pg1_execution_capsule import (
    DISPATCHER_PATH,
    CapsuleError,
    load_capsule,
    validate_runtime_source,
)
from .primary_interface_control_launch import capsule_preflight_graph


def run(
    *,
    capsule_path: Path,
    staged_root: Path,
    materialization_receipt_path: Path,
) -> dict:
    capsule = load_capsule(capsule_path)
    validate_runtime_source(capsule, DISPATCHER_PATH, Path(__file__))
    materialization = json.loads(materialization_receipt_path.read_text(encoding="utf-8"))
    if not isinstance(materialization, dict):
        raise CapsuleError("materialization receipt is not an object")
    return capsule_preflight_graph(capsule, staged_root, materialization)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--materialization-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = run(
        capsule_path=args.capsule,
        staged_root=args.staged_root,
        materialization_receipt_path=args.materialization_receipt,
    )
    if args.output is not None:
        if args.output.exists():
            raise CapsuleError("refusing to overwrite native graph receipt")
        atomic_json(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
