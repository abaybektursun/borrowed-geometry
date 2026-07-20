"""PG1-native job owner with immutable explicit cell inputs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file
from .pg1_execution_capsule import (
    PRIMARY_CONFIG_PATH,
    CapsuleError,
    consumer_receipt,
    load_capsule,
    validate_authorization_receipt,
    validate_consumer,
    validate_execution_authorization,
    validate_staged_root,
)
from .pg1_native_source_gate import capsule_preflight as source_preflight


def capsule_preflight(
    capsule: dict[str, Any],
    staged_root: Path,
    *,
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    validate_consumer(capsule, "job", Path(__file__).resolve())
    root = validate_staged_root(
        staged_root, allow_parameterized_fixture=allow_parameterized_fixture
    )
    source_preflight(
        capsule,
        root,
        allow_parameterized_fixture=allow_parameterized_fixture,
    )
    config = capsule["contract"]["artifacts"]["primary_config"]
    target = root / PRIMARY_CONFIG_PATH
    if (
        config["path"] != str(PRIMARY_CONFIG_PATH)
        or not target.is_file()
        or sha256_file(target) != config["sha256"]
    ):
        raise CapsuleError("native job primary_config binding changed")
    return consumer_receipt(
        capsule,
        "job",
        {
            "config_label": "primary_config",
            "config_path": str(PRIMARY_CONFIG_PATH),
            "preflight_before_processor_hydration": True,
            "preflight_before_weight_hydration": True,
        },
    )


def execute(
    *,
    capsule: dict[str, Any],
    authorization: dict[str, Any],
    authorization_receipt: dict[str, Any],
    root: Path,
    source_contract: Path,
    matrix: Path,
    config_path: Path,
    tokenizer_preflight: Path,
    cache_root: Path,
    task_root: Path,
    lineage: str,
    lineage_policy: Mapping[str, str],
    instance_id: int,
    output_dir: Path,
    raw_terminal_path: Path,
    run_cell: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    validate_consumer(capsule, "job", Path(__file__).resolve())
    validate_execution_authorization(authorization, capsule)
    validate_authorization_receipt(authorization_receipt, authorization, capsule)
    if raw_terminal_path.exists():
        raise CapsuleError("native job refuses to overwrite raw terminal")
    control = run_cell(
        capsule=capsule,
        authorization=authorization,
        authorization_receipt=authorization_receipt,
        root=root,
        source_contract=source_contract,
        matrix=matrix,
        config_path=config_path,
        tokenizer_preflight=tokenizer_preflight,
        cache_root=cache_root,
        task_root=task_root,
        lineage=lineage,
        lineage_policy=lineage_policy,
        instance_id=instance_id,
        output_dir=output_dir,
    )
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    if (
        control.get("status") != "GREEN_MECHANICAL_PRIMARY_INTERFACE_EXECUTION"
        or control.get("lineage") != lineage
        or control.get("confirmation_items_read") != 0
        or control.get("promotion_eligible") is not False
    ):
        raise CapsuleError("native cell result escaped primary discovery boundary")
    payload = {
        "schema_version": 1,
        "status": "GREEN_NATIVE_RAW_TERMINAL_READY",
        "run_id": attempt_id,
        "control": control,
        "artifact_manifest": {
            "run_id": attempt_id,
            "control_path": str(output_dir / "interface-control.json"),
            "control_sha256": sha256_file(output_dir / "interface-control.json"),
            "confirmation_items_read": 0,
            "promotion_eligible": False,
        },
        "confirmation_items_read": 0,
        "automatic_retry": False,
    }
    terminal = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "GREEN_JOB_TERMINAL",
        "run_id": attempt_id,
        "stage": "training_interface_control",
        "job": {"result": {"payload": payload}},
        "durability_state": "RAW_NOT_YET_UPLOADED",
        "confirmation_items_read": 0,
        "automatic_retry": False,
    }
    atomic_json(raw_terminal_path, terminal)
    return terminal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule-preflight", action="store_true")
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--authorization-receipt", type=Path)
    parser.add_argument("--staged-root", type=Path)
    parser.add_argument("--source-contract", type=Path)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tokenizer-preflight", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--task-root", type=Path)
    parser.add_argument("--lineage", default="pg1_pi")
    parser.add_argument("--lineage-role")
    parser.add_argument("--entity-role")
    parser.add_argument("--instance-id", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--raw-terminal", type=Path)
    args = parser.parse_args()
    capsule = load_capsule(args.capsule)
    if args.capsule_preflight:
        if args.staged_root is None:
            raise CapsuleError("native job preflight requires staged root")
        result = capsule_preflight(capsule, args.staged_root)
    else:
        required = (
            args.authorization,
            args.authorization_receipt,
            args.staged_root,
            args.source_contract,
            args.matrix,
            args.config,
            args.tokenizer_preflight,
            args.cache_root,
            args.task_root,
            args.lineage_role,
            args.entity_role,
            args.instance_id,
            args.output_dir,
            args.raw_terminal,
        )
        if any(value is None for value in required):
            raise CapsuleError("native job execution arguments are incomplete")
        from .pg1_native_cell import run as run_cell

        result = execute(
            capsule=capsule,
            authorization=json.loads(args.authorization.read_text(encoding="utf-8")),
            authorization_receipt=json.loads(
                args.authorization_receipt.read_text(encoding="utf-8")
            ),
            root=args.staged_root.resolve(),
            source_contract=args.source_contract.resolve(),
            matrix=args.matrix.resolve(),
            config_path=args.config.resolve(),
            tokenizer_preflight=args.tokenizer_preflight.resolve(),
            cache_root=args.cache_root.resolve(),
            task_root=args.task_root.resolve(),
            lineage=args.lineage,
            lineage_policy={"role": args.lineage_role, "entity_role": args.entity_role},
            instance_id=args.instance_id,
            output_dir=args.output_dir.resolve(),
            raw_terminal_path=args.raw_terminal.resolve(),
            run_cell=run_cell,
        )
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
