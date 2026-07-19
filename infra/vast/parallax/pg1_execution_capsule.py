"""Compile and validate the native PG1 equal-token execution capsule.

This module has no launch or paid-compute capability.  It owns the one
canonical contract consumed by every replacement-path pre-science consumer.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Callable

import yaml

from .artifacts import atomic_json, sha256_file


CAPSULE_SCHEMA = "pg1-equal-token-execution-capsule/v1"
CAPSULE_STATUS = "COMPILED_PRE_H100_NO_PAID_AUTHORITY"
SOURCE_RUN_ID = "parallax-pg1-primary-interface-s3-v1"
ATTEMPT_RUN_ID = "parallax-pg1-equal-token-capsule-attempt-v1"
SOURCE_CONTRACT_PATH = Path(
    "studies/lineage/cross-lineage/config/"
    "parallax_training_interface_control_source_contract_pg1_primary_v1.json"
)
SOURCE_CONTRACT_SHA256 = "a95f65a78d5dc6b7f4b80416d40c6b9dcc45cc1c91fde74154da90dd117e5544"
PRIMARY_CONFIG_PATH = Path(
    "studies/lineage/cross-lineage/config/"
    "parallax_training_interface_control_pg1_primary_v1.yaml"
)
PRIMARY_CONFIG_SHA256 = "fa5d8ccefeacfbb57fcd223b3b4486d4adef80388ae06d48452221d738e53078"
METRIC_CONFIG_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_interface_interaction_metric_v1.yaml"
)
METRIC_CONFIG_SHA256 = "5bffe282c29def40828add88b7d2158fd8a41f3e16b166e02e641bbae3bcf608"
BUNDLE_RECEIPT_PATH = Path(
    "studies/lineage/cross-lineage/results/readiness/"
    "parallax_training_optimizer_scale_transfer_v1/receipt.json"
)
BUNDLE_RECEIPT_SHA256 = "3924d5b01dde6f5e6f2a4991c8ae03bdbfb2ed343e764be4a25ec7613e4ccedd"
BUNDLE_ARCHIVE_NAME = "parallax-training-optimizer-scale-v1.tar.gz"
BUNDLE_ARCHIVE_SHA256 = "8b2f16138376e992816f669fb63ab9ff18d6085da3d009aa9931f6e0a834c517"
BUNDLE_ARCHIVE_BYTES = 12_626_256
OVERLAY_RECEIPT_PATH = Path(
    "studies/lineage/cross-lineage/results/readiness/"
    "parallax_pg1_primary_interface_control_overlays_s3_v1.json"
)
OVERLAY_RECEIPT_SHA256 = "29725b294fdffd088b77317e331beaa1eb8384cdbdda9ee0746d06e014cd4133"
MODEL_MANIFEST_PATH = Path(
    "studies/lineage/cross-lineage/config/parallax_pg1_h100_s3_hydration_job_v1.json"
)
MODEL_MANIFEST_SHA256 = "fc186748f7a19ca922aac1a25f09745b366d1b4efb62353dc2254a5bc303fbab"
CRITIC_COMMIT = "b1ad4f86b1926c7d0fda6020267672b57adf1c8f"
CRITIC_PATH = Path("infra/vast/parallax/audit_primary_interface_independent.py")
CRITIC_SHA256 = "d6b03945ed389a48b764fdeef509aa22818c0051654534f789559c4ba05ee8c4"
CRITIC_FREEZE_PATH = Path(
    "studies/lineage/cross-lineage/research/2026-07-19_parallax_primary_critic_freeze.md"
)
CRITIC_FREEZE_SHA256 = "ff016face127f54a35a82170893d52872474c675b2978874cd6e247137cdf4af"
CORE_PATH = Path("infra/vast/parallax/pg1_execution_capsule.py")
PREFLIGHT_PATH = Path("infra/vast/parallax/pg1_execution_capsule_preflight.py")
DAG_PATH = Path("infra/vast/parallax/dag.py")
LAUNCH_PACKET_PATH = Path("infra/vast/parallax/launch_packet.py")
CONSUMER_MODULE = "infra.vast.parallax.pg1_execution_capsule_preflight"
CONSUMERS = (
    "source_gate",
    "overlay_stage",
    "job",
    "worker",
    "controller",
    "critic",
)
PHASE_ORDER = (
    "SOURCE_STAGING",
    "ALL_CONSUMER_PREFLIGHTS_GREEN",
    "PROCESSOR_HYDRATION",
    "WEIGHT_HYDRATION",
    "SCIENCE_STARTED",
)
ARTIFACT_LABELS = frozenset(
    {
        "infra_init",
        "vast_init",
        "parallax_init",
        "artifacts_module",
        "g1_common",
        "entities",
        "parallax_tasks",
        "training_common",
        "training_model",
        "interface_mechanics",
        "interface_cell",
        "primary_cell",
        "interaction_metric",
        "primary_config",
        "primary_spec",
        "metric_spec",
        "metric_config",
        "matrix",
        "discovery_manifest",
        "discovery_seal",
        "model_cache_manifest",
        "external_processor_terminal",
        "external_processor_adjudication",
        "post_processor_freeze",
        "next_cell_audit",
        "requirements",
        "source_contract",
    }
)
SENTINEL_ARTIFACTS = frozenset({"discovery_manifest"})
SOURCE_IDENTITY_FIELDS = frozenset(
    {
        "source_run_id",
        "source_contract",
        "source_bundle",
        "bundle_receipt",
        "overlay_receipt",
    }
)
ATTEMPT_IDENTITY_FIELDS = frozenset(
    {"attempt_run_id", "claim_path", "artifact_key", "terminal_key"}
)


class CapsuleError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def content_sha256(contract: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(contract)).hexdigest()


def addressed(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": CAPSULE_STATUS,
        "content_address": {"algorithm": "sha256", "digest": content_sha256(contract)},
        "contract": copy.deepcopy(contract),
    }


def _safe_relative(value: Any, *, label: str) -> Path:
    path = Path(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise CapsuleError(f"unsafe {label} path")
    return path


def _exact_digest(value: Any, *, label: str) -> str:
    digest = str(value)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise CapsuleError(f"invalid {label} sha256")
    return digest


def _exact_file(root: Path, path: Path, digest: str, *, label: str) -> Path:
    target = root / path
    if not target.is_file() or sha256_file(target) != digest:
        raise CapsuleError(f"{label} hash mismatch")
    return target


def _load_exact_json(root: Path, path: Path, digest: str, *, label: str) -> dict[str, Any]:
    target = _exact_file(root, path, digest, label=label)
    value = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CapsuleError(f"{label} is not an object")
    return value


def _science_identity(root: Path) -> dict[str, Any]:
    primary_path = _exact_file(
        root, PRIMARY_CONFIG_PATH, PRIMARY_CONFIG_SHA256, label="primary config"
    )
    metric_path = _exact_file(
        root, METRIC_CONFIG_PATH, METRIC_CONFIG_SHA256, label="metric config"
    )
    primary = yaml.safe_load(primary_path.read_text(encoding="utf-8"))
    metric = yaml.safe_load(metric_path.read_text(encoding="utf-8"))
    exact = {
        "seed": 17,
        "train_items": 96,
        "discovery_items": 24,
        "selection": "exact_same_lexicographic_item_ids_as_registered_seed17",
        "codebooks": ["cycle_0", "cycle_1", "cycle_2"],
        "learning_rate": 1.0e-5,
        "batch_size": 6,
        "steps_per_codebook": 16,
        "snapshots": [0, 1, 2, 4, 8, 16],
        "schedule_sha256": "1ddf37c7dc24bcdeffcef216676a5406aa87c379ff9da2ea3b9232ae1dab10a0",
        "metric_id": "token_prior_invariant_association_v1",
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 20260718,
        "permutation_replicates": 9999,
        "permutation_seed": 20260719,
        "maximum_one_sided_permutation_p": 0.05,
    }
    observed = {
        "seed": primary["optimizer"]["seed"],
        "train_items": primary["population"]["train_items"],
        "discovery_items": primary["population"]["discovery_items"],
        "selection": primary["population"]["selection"],
        "codebooks": list(primary["codebooks"]["order"]),
        "learning_rate": primary["lineage_order"][0]["optimizer_learning_rate"],
        "batch_size": primary["optimizer"]["batch_size"],
        "steps_per_codebook": primary["optimizer"]["steps_per_codebook"],
        "snapshots": list(primary["optimizer"]["snapshots"]),
        "schedule_sha256": primary["optimizer"][
            "exact_same_schedule_sha256_as_registered_seed17"
        ],
        "metric_id": primary["primary_adjudication"]["metric_id"],
        "bootstrap_replicates": metric["uncertainty"]["bootstrap"]["replicates"],
        "bootstrap_seed": metric["uncertainty"]["bootstrap"]["seed"],
        "permutation_replicates": metric["uncertainty"]["permutation"]["replicates"],
        "permutation_seed": metric["uncertainty"]["permutation"]["seed"],
        "maximum_one_sided_permutation_p": primary["primary_adjudication"][
            "maximum_one_sided_permutation_p"
        ],
    }
    if observed != exact or primary.get("paid_authorization") is not False:
        raise CapsuleError("frozen scientific recipe changed")
    return {
        "primary_config": {"path": str(PRIMARY_CONFIG_PATH), "sha256": PRIMARY_CONFIG_SHA256},
        "metric_config": {"path": str(METRIC_CONFIG_PATH), "sha256": METRIC_CONFIG_SHA256},
        "exact_recipe": exact,
    }


def compile_contract(root: Path) -> dict[str, Any]:
    root = root.resolve()
    source = _load_exact_json(
        root, SOURCE_CONTRACT_PATH, SOURCE_CONTRACT_SHA256, label="source contract"
    )
    if (
        source.get("status") != "FROZEN"
        or source.get("run_id") != SOURCE_RUN_ID
        or source.get("confirmation_items_read") != 0
        or source.get("paid_authorization") is not False
        or set(source.get("artifacts", {})) != ARTIFACT_LABELS - {"source_contract"}
        or "interface_config" in source.get("artifacts", {})
    ):
        raise CapsuleError("frozen source identity changed")
    bundle = _load_exact_json(
        root, BUNDLE_RECEIPT_PATH, BUNDLE_RECEIPT_SHA256, label="bundle receipt"
    )
    overlays = _load_exact_json(
        root, OVERLAY_RECEIPT_PATH, OVERLAY_RECEIPT_SHA256, label="overlay receipt"
    )
    if (
        bundle.get("status") != "GREEN"
        or bundle.get("confirmation_image_included") is not False
        or bundle.get("confirmation_manifest_included") is not False
        or len(bundle.get("entries", [])) != 155
        or overlays.get("status") != "GREEN_PG1_PRIMARY_INTERFACE_OVERLAYS_S3"
        or len(overlays.get("objects", [])) != 14
        or bundle.get("bundle") != BUNDLE_ARCHIVE_NAME
        or bundle.get("bundle_bytes") != BUNDLE_ARCHIVE_BYTES
        or bundle.get("bundle_sha256") != BUNDLE_ARCHIVE_SHA256
    ):
        raise CapsuleError("source staging receipts changed")
    bundled = {row["path"]: row["sha256"] for row in bundle["entries"]}
    overlay_rows = {row["path"]: row["sha256"] for row in overlays["objects"]}
    rows = copy.deepcopy(source["artifacts"])
    rows["source_contract"] = {
        "path": str(SOURCE_CONTRACT_PATH),
        "sha256": SOURCE_CONTRACT_SHA256,
    }
    artifacts: dict[str, Any] = {}
    for label in sorted(rows):
        row = rows[label]
        path = _safe_relative(row["path"], label=f"artifact {label}")
        digest = _exact_digest(row["sha256"], label=f"artifact {label}")
        if overlay_rows.get(str(path)) == digest:
            origin = "exact_overlay"
        elif bundled.get(str(path)) == digest:
            origin = "base_bundle"
        else:
            raise CapsuleError(f"artifact {label} has no exact staged origin")
        if label not in SENTINEL_ARTIFACTS:
            _exact_file(root, path, digest, label=f"artifact {label}")
        artifacts[label] = {
            "path": str(path),
            "sha256": digest,
            "origin": origin,
            "materialization": (
                "inventory_sentinel" if label in SENTINEL_ARTIFACTS else "exact_file"
            ),
        }
    model = _load_exact_json(
        root, MODEL_MANIFEST_PATH, MODEL_MANIFEST_SHA256, label="model inventory"
    )
    model_rows = [
        {
            key: row[key]
            for key in ("path", "bytes", "sha256", "bucket", "region", "key", "version_id")
        }
        for row in model.get("files", [])
    ]
    if (
        model.get("status") != "FROZEN"
        or len(model_rows) != 12
        or sum(int(row["bytes"]) for row in model_rows) != 11_715_866_017
    ):
        raise CapsuleError("model inventory changed")
    science = _science_identity(root)
    core_sha = sha256_file(root / CORE_PATH)
    preflight_sha = sha256_file(root / PREFLIGHT_PATH)
    dag_sha = sha256_file(root / DAG_PATH)
    launch_packet_sha = sha256_file(root / LAUNCH_PACKET_PATH)
    critic_path = _exact_file(root, CRITIC_PATH, CRITIC_SHA256, label="critic")
    critic_freeze = _exact_file(
        root, CRITIC_FREEZE_PATH, CRITIC_FREEZE_SHA256, label="critic freeze"
    )
    del critic_path, critic_freeze
    consumers = {
        name: {
            "schema_version": f"pg1-equal-token-{name}-consumer/v1",
            "module": CONSUMER_MODULE,
            "argv": [
                "python3",
                "-m",
                CONSUMER_MODULE,
                "--pre-science-only",
                "--consumer",
                name,
                "--capsule",
                "/run/parallax/pg1-execution-capsule.json",
                "--staged-root",
                "/workspace/parallax/source",
            ],
            "implementation_sha256": preflight_sha,
        }
        for name in CONSUMERS
    }
    contract = {
        "capsule_schema": CAPSULE_SCHEMA,
        "source_identity": {
            "source_run_id": SOURCE_RUN_ID,
            "source_contract": {
                "path": str(SOURCE_CONTRACT_PATH),
                "sha256": SOURCE_CONTRACT_SHA256,
            },
            "source_bundle": {
                "name": BUNDLE_ARCHIVE_NAME,
                "sha256": BUNDLE_ARCHIVE_SHA256,
                "bytes": BUNDLE_ARCHIVE_BYTES,
                "body_access_during_preflight": "FORBIDDEN",
            },
            "bundle_receipt": {
                "path": str(BUNDLE_RECEIPT_PATH),
                "sha256": BUNDLE_RECEIPT_SHA256,
            },
            "overlay_receipt": {
                "path": str(OVERLAY_RECEIPT_PATH),
                "sha256": OVERLAY_RECEIPT_SHA256,
            },
        },
        "attempt_identity": {
            "attempt_run_id": ATTEMPT_RUN_ID,
            "claim_path": (
                "infra/vast/parallax/operations/readiness/claims/"
                "pg1_equal_token_capsule_attempt_v1.json"
            ),
            "artifact_key": f"parallax/results/{ATTEMPT_RUN_ID}/artifacts.tar",
            "terminal_key": f"parallax/results/{ATTEMPT_RUN_ID}/terminal.json",
        },
        "science": science,
        "artifacts": artifacts,
        "staged_layout": {
            "source_root": "/workspace/parallax/source",
            "capsule_path": "/run/parallax/pg1-execution-capsule.json",
            "sentinel_root": "/workspace/parallax/.capsule-sentinels",
            "source_bundle_non_data_projection_required": True,
            "exact_overlays_apply_required": True,
            "model_data_bodies_replaced_by_sentinels": True,
        },
        "model_inventory": {
            "manifest": {"path": str(MODEL_MANIFEST_PATH), "sha256": MODEL_MANIFEST_SHA256},
            "objects": model_rows,
            "body_access_during_preflight": "FORBIDDEN",
        },
        "data_inventory": {
            "discovery_manifest": artifacts["discovery_manifest"],
            "body_access_during_preflight": "FORBIDDEN",
            "confirmation_manifest_present": False,
            "confirmation_images_present": False,
        },
        "consumers": consumers,
        "phase_order": list(PHASE_ORDER),
        "firewall": {
            "confirmation_items_read": 0,
            "model_body_reads_preflight": 0,
            "data_body_reads_preflight": 0,
            "model_loads_preflight": 0,
            "gpu_operations_preflight": 0,
            "automatic_retry": False,
            "seed29": False,
            "broad_run": False,
        },
        "critic": {
            "commit": CRITIC_COMMIT,
            "path": str(CRITIC_PATH),
            "sha256": CRITIC_SHA256,
            "freeze_path": str(CRITIC_FREEZE_PATH),
            "freeze_sha256": CRITIC_FREEZE_SHA256,
            "imports_producer_metric": False,
        },
        "implementation": {
            "capsule_core": {"path": str(CORE_PATH), "sha256": core_sha},
            "consumer_preflight": {"path": str(PREFLIGHT_PATH), "sha256": preflight_sha},
            "package_runtime_dag": {"path": str(DAG_PATH), "sha256": dag_sha},
            "package_runtime_launch_packet": {
                "path": str(LAUNCH_PACKET_PATH),
                "sha256": launch_packet_sha,
            },
            "independent_critic": {
                "path": str(CRITIC_PATH),
                "sha256": CRITIC_SHA256,
            },
            "critic_freeze": {
                "path": str(CRITIC_FREEZE_PATH),
                "sha256": CRITIC_FREEZE_SHA256,
            },
        },
        "authority": {
            "paid_authority": False,
            "execution_freeze_present": False,
            "h100_create_allowed": False,
            "required_before_future_h100_authority": [
                "content_addressed_capsule",
                "exact_staged_layout_replay",
                "all_consumer_preflights_green",
                "receipt_hash_frozen_verbatim",
            ],
        },
    }
    validate_contract(contract)
    return contract


def validate_capsule(capsule: dict[str, Any]) -> dict[str, Any]:
    if set(capsule) != {"schema_version", "status", "content_address", "contract"}:
        raise CapsuleError("capsule envelope field set changed")
    contract = capsule.get("contract")
    if (
        capsule.get("schema_version") != 1
        or capsule.get("status") != CAPSULE_STATUS
        or not isinstance(contract, dict)
        or capsule.get("content_address")
        != {"algorithm": "sha256", "digest": content_sha256(contract)}
    ):
        raise CapsuleError("capsule content address disagrees")
    validate_contract(contract)
    return capsule


def validate_contract(contract: dict[str, Any]) -> dict[str, Any]:
    expected_top = {
        "capsule_schema",
        "source_identity",
        "attempt_identity",
        "science",
        "artifacts",
        "staged_layout",
        "model_inventory",
        "data_inventory",
        "consumers",
        "phase_order",
        "firewall",
        "critic",
        "implementation",
        "authority",
    }
    if set(contract) != expected_top or contract.get("capsule_schema") != CAPSULE_SCHEMA:
        raise CapsuleError("canonical contract field set changed")
    source_id = contract.get("source_identity", {}).get("source_run_id")
    attempt_id = contract.get("attempt_identity", {}).get("attempt_run_id")
    if source_id != SOURCE_RUN_ID or attempt_id != ATTEMPT_RUN_ID or source_id == attempt_id:
        raise CapsuleError("source_run_id and attempt_run_id are not exact and separate")
    if set(contract["source_identity"]) != SOURCE_IDENTITY_FIELDS or contract[
        "source_identity"
    ] != {
        "source_run_id": SOURCE_RUN_ID,
        "source_contract": {
            "path": str(SOURCE_CONTRACT_PATH),
            "sha256": SOURCE_CONTRACT_SHA256,
        },
        "source_bundle": {
            "name": BUNDLE_ARCHIVE_NAME,
            "sha256": BUNDLE_ARCHIVE_SHA256,
            "bytes": BUNDLE_ARCHIVE_BYTES,
            "body_access_during_preflight": "FORBIDDEN",
        },
        "bundle_receipt": {
            "path": str(BUNDLE_RECEIPT_PATH),
            "sha256": BUNDLE_RECEIPT_SHA256,
        },
        "overlay_receipt": {
            "path": str(OVERLAY_RECEIPT_PATH),
            "sha256": OVERLAY_RECEIPT_SHA256,
        },
    }:
        raise CapsuleError("capsule source identity schema changed")
    expected_attempt = {
        "attempt_run_id": ATTEMPT_RUN_ID,
        "claim_path": (
            "infra/vast/parallax/operations/readiness/claims/"
            "pg1_equal_token_capsule_attempt_v1.json"
        ),
        "artifact_key": f"parallax/results/{ATTEMPT_RUN_ID}/artifacts.tar",
        "terminal_key": f"parallax/results/{ATTEMPT_RUN_ID}/terminal.json",
    }
    if (
        set(contract["attempt_identity"]) != ATTEMPT_IDENTITY_FIELDS
        or contract["attempt_identity"] != expected_attempt
    ):
        raise CapsuleError("capsule attempt identity schema changed")
    if contract.get("staged_layout") != {
        "source_root": "/workspace/parallax/source",
        "capsule_path": "/run/parallax/pg1-execution-capsule.json",
        "sentinel_root": "/workspace/parallax/.capsule-sentinels",
        "source_bundle_non_data_projection_required": True,
        "exact_overlays_apply_required": True,
        "model_data_bodies_replaced_by_sentinels": True,
    }:
        raise CapsuleError("capsule staged layout changed")
    artifacts = contract.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != ARTIFACT_LABELS:
        raise CapsuleError("capsule artifact label set changed")
    if "interface_config" in artifacts or artifacts["primary_config"] != {
        "path": str(PRIMARY_CONFIG_PATH),
        "sha256": PRIMARY_CONFIG_SHA256,
        "origin": "exact_overlay",
        "materialization": "exact_file",
    }:
        raise CapsuleError("capsule primary config label is not unique and exact")
    paths: list[str] = []
    for label, row in artifacts.items():
        if set(row) != {"path", "sha256", "origin", "materialization"}:
            raise CapsuleError(f"artifact {label} schema changed")
        _exact_digest(row["sha256"], label=f"artifact {label}")
        paths.append(str(_safe_relative(row["path"], label=f"artifact {label}")))
        if row["origin"] not in {"base_bundle", "exact_overlay"}:
            raise CapsuleError(f"artifact {label} origin changed")
        expected_materialization = (
            "inventory_sentinel" if label in SENTINEL_ARTIFACTS else "exact_file"
        )
        if row["materialization"] != expected_materialization:
            raise CapsuleError(f"artifact {label} materialization changed")
    if len(paths) != len(set(paths)):
        raise CapsuleError("capsule staged artifact paths are duplicated")
    if contract.get("phase_order") != list(PHASE_ORDER):
        raise CapsuleError("paid-path phase order changed")
    if set(contract.get("consumers", {})) != set(CONSUMERS):
        raise CapsuleError("capsule consumer inventory changed")
    for name in CONSUMERS:
        row = contract["consumers"][name]
        if (
            set(row) != {"schema_version", "module", "argv", "implementation_sha256"}
            or
            row.get("schema_version") != f"pg1-equal-token-{name}-consumer/v1"
            or row.get("module") != CONSUMER_MODULE
            or row.get("argv")
            != [
                "python3",
                "-m",
                CONSUMER_MODULE,
                "--pre-science-only",
                "--consumer",
                name,
                "--capsule",
                "/run/parallax/pg1-execution-capsule.json",
                "--staged-root",
                "/workspace/parallax/source",
            ]
            or row.get("implementation_sha256")
            != contract["implementation"]["consumer_preflight"]["sha256"]
        ):
            raise CapsuleError(f"consumer {name} binding changed")
    science = contract.get("science")
    if not isinstance(science, dict) or set(science) != {
        "primary_config",
        "metric_config",
        "exact_recipe",
    }:
        raise CapsuleError("capsule science identity schema changed")
    if science["primary_config"] != {
        "path": str(PRIMARY_CONFIG_PATH),
        "sha256": PRIMARY_CONFIG_SHA256,
    } or science["metric_config"] != {
        "path": str(METRIC_CONFIG_PATH),
        "sha256": METRIC_CONFIG_SHA256,
    }:
        raise CapsuleError("capsule science config identity changed")
    if science["exact_recipe"] != {
        "seed": 17,
        "train_items": 96,
        "discovery_items": 24,
        "selection": "exact_same_lexicographic_item_ids_as_registered_seed17",
        "codebooks": ["cycle_0", "cycle_1", "cycle_2"],
        "learning_rate": 1.0e-5,
        "batch_size": 6,
        "steps_per_codebook": 16,
        "snapshots": [0, 1, 2, 4, 8, 16],
        "schedule_sha256": "1ddf37c7dc24bcdeffcef216676a5406aa87c379ff9da2ea3b9232ae1dab10a0",
        "metric_id": "token_prior_invariant_association_v1",
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 20260718,
        "permutation_replicates": 9999,
        "permutation_seed": 20260719,
        "maximum_one_sided_permutation_p": 0.05,
    }:
        raise CapsuleError("capsule exact science recipe changed")
    implementation = contract.get("implementation")
    expected_implementation_paths = {
        "capsule_core": CORE_PATH,
        "consumer_preflight": PREFLIGHT_PATH,
        "package_runtime_dag": DAG_PATH,
        "package_runtime_launch_packet": LAUNCH_PACKET_PATH,
        "independent_critic": CRITIC_PATH,
        "critic_freeze": CRITIC_FREEZE_PATH,
    }
    if not isinstance(implementation, dict) or set(implementation) != set(
        expected_implementation_paths
    ):
        raise CapsuleError("capsule implementation inventory changed")
    for label, expected_path in expected_implementation_paths.items():
        row = implementation[label]
        if set(row) != {"path", "sha256"} or row["path"] != str(expected_path):
            raise CapsuleError(f"implementation {label} schema changed")
        _exact_digest(row["sha256"], label=f"implementation {label}")
    if implementation["independent_critic"]["sha256"] != CRITIC_SHA256 or implementation[
        "critic_freeze"
    ]["sha256"] != CRITIC_FREEZE_SHA256:
        raise CapsuleError("capsule critic implementation identity changed")
    model_inventory = contract.get("model_inventory")
    if (
        not isinstance(model_inventory, dict)
        or set(model_inventory) != {"manifest", "objects", "body_access_during_preflight"}
        or model_inventory["manifest"]
        != {"path": str(MODEL_MANIFEST_PATH), "sha256": MODEL_MANIFEST_SHA256}
        or model_inventory["body_access_during_preflight"] != "FORBIDDEN"
        or not isinstance(model_inventory["objects"], list)
        or len(model_inventory["objects"]) != 12
        or sum(int(row.get("bytes", -1)) for row in model_inventory["objects"])
        != 11_715_866_017
    ):
        raise CapsuleError("capsule model inventory changed")
    model_fields = {"path", "bytes", "sha256", "bucket", "region", "key", "version_id"}
    for row in model_inventory["objects"]:
        if set(row) != model_fields:
            raise CapsuleError("capsule model object schema changed")
        _safe_relative(row["path"], label="model object")
        _exact_digest(row["sha256"], label="model object")
    if contract.get("data_inventory") != {
        "discovery_manifest": artifacts["discovery_manifest"],
        "body_access_during_preflight": "FORBIDDEN",
        "confirmation_manifest_present": False,
        "confirmation_images_present": False,
    }:
        raise CapsuleError("capsule data inventory or confirmation firewall changed")
    if contract.get("firewall") != {
        "confirmation_items_read": 0,
        "model_body_reads_preflight": 0,
        "data_body_reads_preflight": 0,
        "model_loads_preflight": 0,
        "gpu_operations_preflight": 0,
        "automatic_retry": False,
        "seed29": False,
        "broad_run": False,
    }:
        raise CapsuleError("capsule pre-science firewall changed")
    if contract.get("critic") != {
        "commit": CRITIC_COMMIT,
        "path": str(CRITIC_PATH),
        "sha256": CRITIC_SHA256,
        "freeze_path": str(CRITIC_FREEZE_PATH),
        "freeze_sha256": CRITIC_FREEZE_SHA256,
        "imports_producer_metric": False,
    }:
        raise CapsuleError("capsule independent critic binding drifted")
    if contract.get("authority") != {
        "paid_authority": False,
        "execution_freeze_present": False,
        "h100_create_allowed": False,
        "required_before_future_h100_authority": [
            "content_addressed_capsule",
            "exact_staged_layout_replay",
            "all_consumer_preflights_green",
            "receipt_hash_frozen_verbatim",
        ],
    }:
        raise CapsuleError("capsule authority boundary changed")
    return contract


def validate_capsule_for_root(capsule: dict[str, Any], root: Path) -> dict[str, Any]:
    validate_capsule(capsule)
    root = root.resolve()
    contract = capsule["contract"]
    for label, row in contract["implementation"].items():
        path = _safe_relative(row["path"], label=f"implementation {label}")
        _exact_file(root, path, row["sha256"], label=f"implementation {label}")
    for label in ("bundle_receipt", "overlay_receipt"):
        row = contract["source_identity"][label]
        path = _safe_relative(row["path"], label=label)
        _exact_file(root, path, row["sha256"], label=label)
    return capsule


def render_staged_layout(capsule: dict[str, Any], root: Path, layout_root: Path) -> dict[str, Any]:
    validate_capsule_for_root(capsule, root)
    root = root.resolve()
    layout_root = layout_root.resolve()
    if layout_root.exists() and any(layout_root.iterdir()):
        raise CapsuleError("staged layout root is not empty")
    layout_root.mkdir(parents=True, exist_ok=True)
    contract = capsule["contract"]
    staged_root = layout_root / contract["staged_layout"]["source_root"].lstrip("/")
    sentinel_root = layout_root / contract["staged_layout"]["sentinel_root"].lstrip("/")
    capsule_path = layout_root / contract["staged_layout"]["capsule_path"].lstrip("/")
    staged_root.mkdir(parents=True)
    sentinel_root.mkdir(parents=True)
    exact_files = 0
    sentinels = 0
    for label, row in contract["artifacts"].items():
        target = staged_root / row["path"]
        if row["materialization"] == "inventory_sentinel":
            sentinel = sentinel_root / f"{label}.json"
            atomic_json(
                sentinel,
                {"label": label, "path": row["path"], "sha256": row["sha256"]},
            )
            if target.exists():
                raise CapsuleError("data body entered preflight layout")
            sentinels += 1
            continue
        source = root / row["path"]
        if not source.is_file() or sha256_file(source) != row["sha256"]:
            raise CapsuleError(f"render source mismatch: {label}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(target) != row["sha256"]:
            raise CapsuleError(f"rendered file mismatch: {label}")
        exact_files += 1
    for label, row in contract["implementation"].items():
        source = root / row["path"]
        target = staged_root / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(target) != row["sha256"]:
            raise CapsuleError(f"rendered implementation mismatch: {label}")
        exact_files += 1
    for label in ("bundle_receipt", "overlay_receipt"):
        row = contract["source_identity"][label]
        source = root / row["path"]
        target = staged_root / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(target) != row["sha256"]:
            raise CapsuleError(f"rendered source receipt mismatch: {label}")
        exact_files += 1
    model_sentinel = sentinel_root / "model_inventory.json"
    atomic_json(model_sentinel, contract["model_inventory"])
    capsule_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(capsule_path, capsule)
    return {
        "layout_root": str(layout_root),
        "staged_root": str(staged_root),
        "capsule_path": str(capsule_path),
        "exact_files": exact_files,
        "source_bundle_non_data_members_projected": sum(
            row["origin"] == "base_bundle" and row["materialization"] == "exact_file"
            for row in contract["artifacts"].values()
        ),
        "exact_overlays_applied": sum(
            row["origin"] == "exact_overlay" for row in contract["artifacts"].values()
        ),
        "inventory_sentinels": sentinels + 1,
        "model_body_reads": 0,
        "data_body_reads": 0,
        "source_bundle_body_reads": 0,
        "gpu_operations": 0,
    }


def _validate_staged_common(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    validate_capsule(capsule)
    contract = capsule["contract"]
    staged_root = staged_root.resolve()
    sentinel_root = staged_root.parent / ".capsule-sentinels"
    for label, row in contract["artifacts"].items():
        target = staged_root / row["path"]
        if row["materialization"] == "inventory_sentinel":
            if target.exists():
                raise CapsuleError(f"forbidden body materialized: {label}")
            sentinel = sentinel_root / f"{label}.json"
            expected = {"label": label, "path": row["path"], "sha256": row["sha256"]}
            if not sentinel.is_file() or json.loads(sentinel.read_text()) != expected:
                raise CapsuleError(f"inventory sentinel mismatch: {label}")
        elif not target.is_file() or sha256_file(target) != row["sha256"]:
            raise CapsuleError(f"staged artifact mismatch: {label}")
    for label, row in contract["implementation"].items():
        target = staged_root / row["path"]
        if not target.is_file() or sha256_file(target) != row["sha256"]:
            raise CapsuleError(f"staged implementation mismatch: {label}")
    for label in ("bundle_receipt", "overlay_receipt"):
        row = contract["source_identity"][label]
        target = staged_root / row["path"]
        if not target.is_file() or sha256_file(target) != row["sha256"]:
            raise CapsuleError(f"staged source receipt mismatch: {label}")
    model_sentinel = sentinel_root / "model_inventory.json"
    if (
        not model_sentinel.is_file()
        or json.loads(model_sentinel.read_text(encoding="utf-8"))
        != contract["model_inventory"]
    ):
        raise CapsuleError("model inventory sentinel mismatch")
    expected_files = {
        str(Path(row["path"]))
        for row in contract["artifacts"].values()
        if row["materialization"] == "exact_file"
    } | {str(Path(row["path"])) for row in contract["implementation"].values()} | {
        str(Path(contract["source_identity"][label]["path"]))
        for label in ("bundle_receipt", "overlay_receipt")
    }
    actual_files = {
        str(path.relative_to(staged_root))
        for path in staged_root.rglob("*")
        if path.is_file()
    }
    if actual_files != expected_files:
        raise CapsuleError("staged exact file inventory drifted")
    expected_sentinels = {"discovery_manifest.json", "model_inventory.json"}
    actual_sentinels = {
        str(path.relative_to(sentinel_root))
        for path in sentinel_root.rglob("*")
        if path.is_file()
    }
    if actual_sentinels != expected_sentinels:
        raise CapsuleError("staged sentinel inventory drifted")
    return contract


def preflight_source_gate(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    contract = _validate_staged_common(capsule, staged_root)
    source_path = staged_root / contract["source_identity"]["source_contract"]["path"]
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        source.get("run_id") != contract["source_identity"]["source_run_id"]
        or set(source.get("artifacts", {})) != ARTIFACT_LABELS - {"source_contract"}
        or "interface_config" in source.get("artifacts", {})
        or source["artifacts"].get("primary_config")
        != {
            "path": str(PRIMARY_CONFIG_PATH),
            "sha256": PRIMARY_CONFIG_SHA256,
        }
    ):
        raise CapsuleError("source consumer contract mismatch")
    expected_rows = copy.deepcopy(source["artifacts"])
    expected_rows["source_contract"] = {
        "path": str(SOURCE_CONTRACT_PATH),
        "sha256": SOURCE_CONTRACT_SHA256,
    }
    for label, source_row in expected_rows.items():
        capsule_row = contract["artifacts"][label]
        if {
            "path": capsule_row["path"],
            "sha256": capsule_row["sha256"],
        } != source_row:
            raise CapsuleError(f"capsule/source artifact drift: {label}")
    return {"source_run_id": source["run_id"], "artifact_labels": len(ARTIFACT_LABELS)}


def preflight_overlay_stage(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    contract = _validate_staged_common(capsule, staged_root)
    bundle_path = staged_root / contract["source_identity"]["bundle_receipt"]["path"]
    overlay_path = staged_root / contract["source_identity"]["overlay_receipt"]["path"]
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    overlays = json.loads(overlay_path.read_text(encoding="utf-8"))
    bundled = {row["path"]: row["sha256"] for row in bundle["entries"]}
    overlay_rows = {row["path"]: row["sha256"] for row in overlays["objects"]}
    for label, row in contract["artifacts"].items():
        expected_origin = (
            "exact_overlay"
            if overlay_rows.get(row["path"]) == row["sha256"]
            else "base_bundle"
            if bundled.get(row["path"]) == row["sha256"]
            else None
        )
        if expected_origin != row["origin"]:
            raise CapsuleError(f"overlay consumer origin drifted: {label}")
    counts = {
        origin: sum(row["origin"] == origin for row in contract["artifacts"].values())
        for origin in ("base_bundle", "exact_overlay")
    }
    if counts != {"base_bundle": 13, "exact_overlay": 14}:
        raise CapsuleError("overlay consumer origin closure changed")
    return counts


def preflight_job(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    contract = _validate_staged_common(capsule, staged_root)
    source_id = contract["source_identity"]["source_run_id"]
    attempt_id = contract["attempt_identity"]["attempt_run_id"]
    if source_id == attempt_id or contract["phase_order"] != list(PHASE_ORDER):
        raise CapsuleError("job consumer conflated source and attempt identity")
    if contract["science"]["exact_recipe"]["seed"] != 17:
        raise CapsuleError("job consumer seed changed")
    manifest_path = staged_root / contract["model_inventory"]["manifest"]["path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_rows = [
        {
            key: row[key]
            for key in ("path", "bytes", "sha256", "bucket", "region", "key", "version_id")
        }
        for row in manifest.get("files", [])
    ]
    if model_rows != contract["model_inventory"]["objects"]:
        raise CapsuleError("job consumer model inventory drifted")
    return {"source_run_id": source_id, "attempt_run_id": attempt_id, "seed": 17}


def preflight_worker(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    contract = _validate_staged_common(capsule, staged_root)
    attempt = contract["attempt_identity"]
    run_id = attempt["attempt_run_id"]
    if (
        attempt["artifact_key"] != f"parallax/results/{run_id}/artifacts.tar"
        or attempt["terminal_key"] != f"parallax/results/{run_id}/terminal.json"
        or contract["firewall"]["automatic_retry"] is not False
    ):
        raise CapsuleError("worker consumer attempt identity changed")
    return {"attempt_run_id": run_id, "automatic_retry": False}


def preflight_controller(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    contract = _validate_staged_common(capsule, staged_root)
    authority = contract["authority"]
    if authority["paid_authority"] or authority["h100_create_allowed"]:
        raise CapsuleError("controller consumer acquired paid authority")
    if contract["phase_order"].index("ALL_CONSUMER_PREFLIGHTS_GREEN") > contract[
        "phase_order"
    ].index("WEIGHT_HYDRATION"):
        raise CapsuleError("controller consumer phase order changed")
    return {"paid_authority": False, "h100_create_allowed": False}


def preflight_critic(capsule: dict[str, Any], staged_root: Path) -> dict[str, Any]:
    contract = _validate_staged_common(capsule, staged_root)
    critic = contract["critic"]
    path = staged_root / critic["path"]
    if not path.is_file() or sha256_file(path) != critic["sha256"]:
        raise CapsuleError("critic consumer bytes changed")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        str(node.module)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    if any("training_interface_interaction" in name for name in imports):
        raise CapsuleError("critic consumer imports producer metric")
    return {"critic_commit": critic["commit"], "imports_producer_metric": False}


PREFLIGHTS: dict[str, Callable[[dict[str, Any], Path], dict[str, Any]]] = {
    "source_gate": preflight_source_gate,
    "overlay_stage": preflight_overlay_stage,
    "job": preflight_job,
    "worker": preflight_worker,
    "controller": preflight_controller,
    "critic": preflight_critic,
}


def run_consumer_preflight(
    capsule: dict[str, Any], staged_root: Path, consumer: str
) -> dict[str, Any]:
    if consumer not in PREFLIGHTS:
        raise CapsuleError("unknown capsule consumer")
    payload = PREFLIGHTS[consumer](capsule, staged_root)
    return {
        "status": "GREEN_EXACT_CAPSULE_CONSUMER_PREFLIGHT",
        "consumer": consumer,
        "consumer_schema": capsule["contract"]["consumers"][consumer]["schema_version"],
        "capsule_sha256": capsule["content_address"]["digest"],
        "payload": payload,
        "model_body_reads": 0,
        "data_body_reads": 0,
        "gpu_operations": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise CapsuleError("refusing to overwrite compiled capsule")
    capsule = addressed(compile_contract(args.root))
    validate_capsule_for_root(capsule, args.root)
    atomic_json(args.output, capsule)
    print(json.dumps({"status": capsule["status"], "sha256": capsule["content_address"]["digest"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
