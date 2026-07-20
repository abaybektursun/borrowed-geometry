"""Primary-only PG1 interface discovery with the frozen interaction adjudicator.

The completed PG2 controller remains hash-frozen.  This adapter reuses its exact
training mechanics without retaining the old paired-branch dependency, then makes
the token-prior-invariant interaction metric the primary within-lineage verdict.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from . import training_interface_control_cell as legacy_cell
from .artifacts import atomic_json
from .training_common import TrainingGateError
from .training_interface_interaction import METRIC_ID, adjudicate_codebooks


LINEAGE = "pg1_pi"
ROLE = "primary_within_lineage_discovery_independent_of_supporting_pg2"
DESIGN_ID = "parallax-pg1-primary-interface-control-v1"


def _validate_primary_config(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rows = {str(row.get("id", "")): row for row in config.get("lineage_order", [])}
    primary = config.get("primary_within_lineage", {})
    metric = config.get("primary_adjudication", {})
    if (
        config.get("status") != "frozen_design_before_tokenizer_preflight"
        or config.get("design_id") != DESIGN_ID
        or config.get("paid_authorization") is not False
        or set(rows) != {LINEAGE}
        or rows[LINEAGE].get("role") != ROLE
        or primary.get("supporting_pg2_dependency") != "none_within_lineage"
        or primary.get("paired_or_shared_range_claim") != "forbidden"
        or primary.get("confirmation_or_promotion") != "forbidden"
        or metric.get("metric_id") != METRIC_ID
        or metric.get("existing_pg1_outcome_status") != "unseen_equal_token_training_outcome"
        or metric.get("use") != "primary_discovery_nonpromotion"
    ):
        raise TrainingGateError("primary PG1 interface design escaped its frozen boundary")
    return config


def _metric_inputs(packet: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = []
    for codebook in packet.get("codebooks", []):
        snapshots = codebook.get("snapshots", [])
        if not snapshots or int(snapshots[0].get("step", -1)) != 0 or int(
            snapshots[-1].get("step", -1)
        ) != 16:
            raise TrainingGateError("primary interface snapshot endpoints changed")
        inputs.append(
            {
                "codebook_id": codebook["codebook_id"],
                "mapping": codebook["mapping"],
                "base_rows": snapshots[0]["evaluation"]["candidate_rows"],
                "final_rows": snapshots[-1]["evaluation"]["candidate_rows"],
            }
        )
    return inputs


def adjudicate_primary_packet(
    packet: dict[str, Any],
    *,
    bootstrap_replicates: int = 10_000,
    permutation_replicates: int = 9_999,
) -> dict[str, Any]:
    if packet.get("lineage") != LINEAGE or packet.get("confirmation_items_read") != 0:
        raise TrainingGateError("primary packet lineage or confirmation firewall changed")
    probability_diagnostic = packet.get("adjudication")
    if not isinstance(probability_diagnostic, dict):
        raise TrainingGateError("legacy probability diagnostic is absent")
    interaction = adjudicate_codebooks(
        _metric_inputs(packet),
        bootstrap_replicates=bootstrap_replicates,
        permutation_replicates=permutation_replicates,
    )
    if interaction.get("verdict", "").startswith("VOID"):
        packet_status = "VOID_PRIMARY_INTERFACE_METRIC_INPUT"
    else:
        packet_status = "GREEN_MECHANICAL_PRIMARY_INTERFACE_EXECUTION"
    result = dict(packet)
    result.update(
        {
            "status": packet_status,
            "label": "PRIMARY_PG1_INTERFACE_DISCOVERY_NOT_PROMOTION_ELIGIBLE",
            "role": ROLE,
            "diagnostic_probability_adjudication": probability_diagnostic,
            "adjudication": interaction,
            "registered_primary_metric": METRIC_ID,
            "supporting_pg2_dependency": "none_within_lineage",
            "paired_or_shared_range_claim": False,
            "promotion_eligible": False,
        }
    )
    return result


def _primary_config_capsule_preflight(
    *,
    capsule: dict[str, Any],
    root: Path,
    source_contract: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Own the one unambiguous primary_config binding before ML imports."""

    from .pg1_execution_capsule import (
        PRIMARY_CONFIG_PATH,
        SOURCE_CONTRACT_PATH,
        CapsuleError,
        validate_consumer,
    )

    if source_contract.resolve() != (root / SOURCE_CONTRACT_PATH).resolve():
        raise CapsuleError("primary cell source-contract path drift")
    contract = capsule.get("contract")
    if not isinstance(contract, dict):
        raise CapsuleError("primary cell capsule contract is absent")
    runtime_artifacts = contract.get("artifacts")
    frozen = json.loads(source_contract.read_text(encoding="utf-8"))
    frozen_artifacts = frozen.get("artifacts")
    expected_path = str(PRIMARY_CONFIG_PATH)

    def exact_one(mapping: Any, *, owner: str) -> dict[str, Any]:
        if not isinstance(mapping, dict):
            raise CapsuleError(f"{owner} artifact mapping is absent")
        candidates = [
            (label, row)
            for label, row in mapping.items()
            if label in {"primary_config", "interface_config"}
            or (isinstance(row, dict) and row.get("path") == expected_path)
        ]
        if (
            len(candidates) != 1
            or candidates[0][0] != "primary_config"
            or not isinstance(candidates[0][1], dict)
            or candidates[0][1].get("path") != expected_path
        ):
            raise CapsuleError(
                f"{owner} requires exactly one unambiguous primary_config"
            )
        return candidates[0][1]

    frozen_config = exact_one(frozen_artifacts, owner="source contract")
    runtime_config = exact_one(runtime_artifacts, owner="capsule")
    if runtime_config != {**frozen_config, "origin": runtime_config.get("origin")}:
        raise CapsuleError("primary cell capsule/source config binding disagrees")
    if config_path.resolve() != (root / expected_path).resolve():
        raise CapsuleError("primary cell config path escaped primary_config")
    validate_consumer(capsule, "cell", Path(__file__))
    _validate_primary_config(config_path)
    return {
        "config_label": "primary_config",
        "config_path": expected_path,
        "unique_config_candidates": 1,
        "primary_config_validated_before_ml_imports": True,
    }


def run(
    *,
    root: Path,
    source_contract: Path,
    matrix: Path,
    config_path: Path,
    tokenizer_preflight: Path,
    cache_root: Path,
    task_root: Path,
    instance_id: int,
    output_dir: Path,
    capsule: dict[str, Any] | None = None,
    preflight_only: bool = False,
    allow_parameterized_fixture: bool = False,
) -> dict[str, Any]:
    if capsule is None:
        raise TrainingGateError("primary PG1 cell refuses execution without a capsule")
    primary_preflight = _primary_config_capsule_preflight(
        capsule=capsule,
        root=root,
        source_contract=source_contract,
        config_path=config_path,
    )
    policy = {"role": ROLE, "entity_role": "fused"}
    cell_preflight = legacy_cell.run(
        root=root,
        source_contract=source_contract,
        matrix=matrix,
        config_path=config_path,
        tokenizer_preflight=tokenizer_preflight,
        cache_root=cache_root,
        task_root=task_root,
        lineage=LINEAGE,
        instance_id=instance_id,
        output_dir=output_dir,
        capsule=capsule,
        preflight_only=True,
        lineage_policy=policy,
        allow_parameterized_fixture=allow_parameterized_fixture,
    )
    from .pg1_execution_capsule import consumer_receipt

    receipt = consumer_receipt(
        capsule,
        "cell",
        {**cell_preflight, **primary_preflight},
    )
    if preflight_only:
        return receipt
    if capsule["contract"]["authority"]["h100_authority"] is not True:
        raise TrainingGateError("v3 preflight capsule has no science authority")
    packet = legacy_cell.run(
        root=root,
        source_contract=source_contract,
        matrix=matrix,
        config_path=config_path,
        tokenizer_preflight=tokenizer_preflight,
        cache_root=cache_root,
        task_root=task_root,
        lineage=LINEAGE,
        instance_id=instance_id,
        output_dir=output_dir,
        capsule=capsule,
        lineage_policy=policy,
        allow_parameterized_fixture=allow_parameterized_fixture,
    )
    result = adjudicate_primary_packet(packet)
    atomic_json(output_dir / "interface-control.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capsule-preflight", action="store_true")
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--source-contract", type=Path)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tokenizer-preflight", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--task-root", type=Path)
    parser.add_argument("--instance-id", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    from .pg1_execution_capsule import (
        PRIMARY_CONFIG_PATH,
        SOURCE_CONTRACT_PATH,
        load_capsule,
    )

    capsule = load_capsule(args.capsule)
    if args.capsule_preflight:
        if args.staged_root is None:
            raise TrainingGateError("capsule preflight requires staged root")
        root = args.staged_root.resolve()
        result = run(
            root=root,
            source_contract=root / SOURCE_CONTRACT_PATH,
            matrix=root / "unused-preflight-matrix",
            config_path=root / PRIMARY_CONFIG_PATH,
            tokenizer_preflight=root / "unused-tokenizer-preflight",
            cache_root=root / "unused-cache",
            task_root=root / "unused-task-root",
            instance_id=0,
            output_dir=root / "unused-preflight-output",
            capsule=capsule,
            preflight_only=True,
        )
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        return 0
    required = (
        args.root,
        args.source_contract,
        args.matrix,
        args.config,
        args.tokenizer_preflight,
        args.cache_root,
        args.task_root,
        args.instance_id,
        args.output_dir,
    )
    if any(value is None for value in required):
        raise TrainingGateError("primary execution arguments are incomplete")
    result = run(
        root=args.root.resolve(),
        source_contract=args.source_contract.resolve(),
        matrix=args.matrix.resolve(),
        config_path=args.config.resolve(),
        tokenizer_preflight=args.tokenizer_preflight.resolve(),
        cache_root=args.cache_root.resolve(),
        task_root=args.task_root.resolve(),
        instance_id=args.instance_id,
        output_dir=args.output_dir.resolve(),
        capsule=capsule,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "verdict": result["adjudication"]["verdict"],
                "lineage": result["lineage"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
