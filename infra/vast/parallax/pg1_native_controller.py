"""PG1-native controller with separate one-shot authority and explicit owners."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .pg1_execution_capsule import (
    CONSUMER_ORDER,
    PRIMARY_CONFIG_PATH,
    SOURCE_CONTRACT_PATH,
    CapsuleError,
    consumer_receipt,
    load_capsule,
    validate_authorization_receipt,
    validate_consumer,
    validate_execution_authorization,
    validate_staged_root,
)


def capsule_preflight(capsule: dict[str, Any]) -> dict[str, Any]:
    validate_consumer(capsule, "controller", Path(__file__).resolve())
    if capsule["contract"]["authorization_boundary"] != {
        "embedded_execution_authority": False,
        "preflight_can_grant_authority": False,
        "separate_authorization_required": True,
        "one_shot_consumption_receipt_required": True,
        "h100_authority": False,
    }:
        raise CapsuleError("native controller preflight acquired authority")
    return consumer_receipt(
        capsule,
        "controller",
        {
            "native_modules_distinct": True,
            "separate_one_shot_authorization_required": True,
            "preflight_can_grant_authority": False,
            "h100_authority": False,
        },
    )


def capsule_preflight_graph(
    capsule: dict[str, Any],
    staged_root: Path,
    materialization_receipt: dict[str, Any],
    *,
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    from . import pg1_native_cell as cell
    from . import pg1_native_critic as critic
    from . import pg1_native_job as job
    from . import pg1_native_overlay_stage as overlay
    from . import pg1_native_source_gate as source
    from . import pg1_native_worker as worker

    root = validate_staged_root(
        staged_root, allow_parameterized_fixture=allow_parameterized_fixture
    )
    receipts = [capsule_preflight(capsule)]
    receipts.append(
        source.capsule_preflight(
            capsule,
            root,
            allow_parameterized_fixture=allow_parameterized_fixture,
        )
    )
    receipts.append(
        overlay.capsule_preflight(
            capsule,
            root,
            materialization_receipt,
            allow_parameterized_fixture=allow_parameterized_fixture,
        )
    )
    receipts.append(
        job.capsule_preflight(
            capsule,
            root,
            allow_parameterized_fixture=allow_parameterized_fixture,
        )
    )
    receipts.append(
        cell.capsule_preflight(
            capsule,
            root=root,
            source_contract=root / SOURCE_CONTRACT_PATH,
            config_path=root / PRIMARY_CONFIG_PATH,
            allow_parameterized_fixture=allow_parameterized_fixture,
        )
    )
    receipts.append(
        worker.capsule_preflight(
            capsule,
            root,
            allow_parameterized_fixture=allow_parameterized_fixture,
        )
    )
    receipts.append(
        critic.capsule_preflight(
            capsule,
            expected_run_id=capsule["contract"]["attempt_identity"]["attempt_run_id"],
            terminal_path=Path("/workspace/parallax/terminal.json"),
            output_path=Path("/workspace/parallax/independent-critic.json"),
        )
    )
    trace = [row["consumer"] for row in receipts]
    if trace != list(CONSUMER_ORDER) or {
        row["capsule_sha256"] for row in receipts
    } != {capsule["content_address"]["digest"]}:
        raise CapsuleError("native preflight call trace or capsule digest changed")
    return {
        "status": "GREEN_NATIVE_V3_ALL_CONSUMERS_PREFLIGHT",
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "call_trace": trace,
        "receipts": receipts,
        "remote_archive_truth": (
            "NOT_CLAIMED_PARAMETERIZED_FIXTURE"
            if allow_parameterized_fixture
            else "BOUND_TO_SEPARATE_REMOTE_RECEIPT"
        ),
        "archive_body_reads": 0,
        "model_body_reads": 0,
        "data_body_reads": 0,
        "confirmation_items_read": 0,
        "torch_imports": 0,
        "transformers_imports": 0,
        "cuda_operations": 0,
        "hydration_operations": 0,
        "science_operations": 0,
        "claims_written": 0,
        "automatic_retry": False,
        "h100_authority": False,
    }


def execute(
    *,
    capsule: dict[str, Any],
    authorization: dict[str, Any],
    staged_root: Path,
    materialization_receipt: dict[str, Any],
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
    critic_output_path: Path,
    consume_authorization: Callable[..., dict[str, Any]],
    run_job: Callable[..., dict[str, Any]],
    run_cell: Callable[..., dict[str, Any]],
    durable_sink: Callable[..., dict[str, Any]],
    verify_durability: Callable[..., dict[str, Any]],
    run_critic: Callable[..., dict[str, Any]],
    request_destroy: Callable[..., dict[str, Any]],
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    from .pg1_native_overlay_stage import capsule_preflight as overlay_preflight
    from .pg1_native_worker import finalize_attempt

    validate_consumer(capsule, "controller", Path(__file__).resolve())
    validate_execution_authorization(authorization, capsule)
    trace: tuple[str, ...] = ("AUTHORIZATION_VALIDATED",)
    authorization_receipt = consume_authorization(
        authorization=authorization,
        authorization_sha256=authorization["content_address"]["digest"],
        capsule_sha256=capsule["content_address"]["digest"],
        attempt_run_id=capsule["contract"]["attempt_identity"]["attempt_run_id"],
    )
    validate_authorization_receipt(authorization_receipt, authorization, capsule)
    trace += ("ONE_SHOT_EXECUTION_AUTHORIZATION_CONSUMED",)
    root = validate_staged_root(
        staged_root, allow_parameterized_fixture=allow_parameterized_fixture
    )
    overlay_preflight(
        capsule,
        root,
        materialization_receipt,
        allow_parameterized_fixture=allow_parameterized_fixture,
    )
    trace += ("EXACT_REMOTE_MATERIALIZATION_GREEN",)
    run_job(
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
        raw_terminal_path=raw_terminal_path,
        run_cell=run_cell,
    )
    if not raw_terminal_path.is_file():
        raise CapsuleError("native job did not produce raw terminal")
    trace += ("NATIVE_JOB_COMPLETE",)
    final = finalize_attempt(
        capsule=capsule,
        authorization=authorization,
        authorization_receipt=authorization_receipt,
        raw_terminal_path=raw_terminal_path,
        critic_output_path=critic_output_path,
        durable_sink=durable_sink,
        verify_durability=verify_durability,
        run_critic=run_critic,
        request_destroy=request_destroy,
    )
    return {
        "status": final["status"],
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "trace": [*trace, *final["trace"]],
        "authorization_receipt": authorization_receipt,
        "finalization": final,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule-preflight", action="store_true", required=True)
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--materialization-receipt", type=Path, required=True)
    args = parser.parse_args()
    materialization = json.loads(
        args.materialization_receipt.read_text(encoding="utf-8")
    )
    print(
        json.dumps(
            capsule_preflight_graph(
                load_capsule(args.capsule), args.staged_root, materialization
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
