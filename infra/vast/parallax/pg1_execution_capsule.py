"""Canonical, authority-free contract for the native PG1 v3 preflight graph.

This module contains schema and receipt primitives only.  Consumer validation
is deliberately owned by the deployed source, overlay, job, cell, worker,
controller, and independent-critic modules.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from .artifacts import atomic_json, sha256_file


CAPSULE_SCHEMA = "pg1-equal-token-native-execution-capsule/v3"
CAPSULE_STATUS = "COMPILED_V3_PREFLIGHT_ONLY_NO_AUTHORITY"
SOURCE_RUN_ID = "parallax-pg1-primary-interface-s3-v1"
BASELINE_COMMIT = "8bba643"
SOURCE_CONTRACT_PATH = Path(
    "studies/lineage/cross-lineage/config/"
    "parallax_training_interface_control_source_contract_pg1_primary_v1.json"
)
SOURCE_CONTRACT_SHA256 = "a95f65a78d5dc6b7f4b80416d40c6b9dcc45cc1c91fde74154da90dd117e5544"
BUNDLE_RECEIPT_PATH = Path(
    "studies/lineage/cross-lineage/results/readiness/"
    "parallax_training_optimizer_scale_transfer_v1/receipt.json"
)
BUNDLE_RECEIPT_SHA256 = "3924d5b01dde6f5e6f2a4991c8ae03bdbfb2ed343e764be4a25ec7613e4ccedd"
OVERLAY_RECEIPT_PATH = Path(
    "studies/lineage/cross-lineage/results/readiness/"
    "parallax_pg1_primary_interface_control_overlays_s3_v1.json"
)
OVERLAY_RECEIPT_SHA256 = "29725b294fdffd088b77317e331beaa1eb8384cdbdda9ee0746d06e014cd4133"
PRIMARY_CONFIG_PATH = Path(
    "studies/lineage/cross-lineage/config/"
    "parallax_training_interface_control_pg1_primary_v1.yaml"
)
PRIMARY_CONFIG_SHA256 = "fa5d8ccefeacfbb57fcd223b3b4486d4adef80388ae06d48452221d738e53078"
CRITIC_PATH = Path("infra/vast/parallax/audit_primary_interface_independent.py")
CRITIC_BASELINE_SHA256 = "d6b03945ed389a48b764fdeef509aa22818c0051654534f789559c4ba05ee8c4"
CORE_PATH = Path("infra/vast/parallax/pg1_execution_capsule.py")
DISPATCHER_PATH = Path("infra/vast/parallax/pg1_execution_capsule_preflight.py")
STAGED_ROOT = Path("/workspace/parallax/source")

CONSUMER_BINDINGS = {
    "controller": (
        "infra.vast.parallax.primary_interface_control_launch",
        Path("infra/vast/parallax/primary_interface_control_launch.py"),
    ),
    "source_gate": (
        "infra.vast.parallax.primary_interface_control_source_gate",
        Path("infra/vast/parallax/primary_interface_control_source_gate.py"),
    ),
    "overlay_stage": (
        "infra.vast.parallax.primary_interface_control_overlay_stage",
        Path("infra/vast/parallax/primary_interface_control_overlay_stage.py"),
    ),
    "job": (
        "infra.vast.parallax.primary_interface_control_job",
        Path("infra/vast/parallax/primary_interface_control_job.py"),
    ),
    "cell": (
        "infra.vast.parallax.training_interface_control_primary_cell",
        Path("infra/vast/parallax/training_interface_control_primary_cell.py"),
    ),
    "worker": (
        "infra.vast.parallax.primary_interface_control_worker",
        Path("infra/vast/parallax/primary_interface_control_worker.py"),
    ),
    "critic": (
        "infra.vast.parallax.audit_primary_interface_independent",
        CRITIC_PATH,
    ),
}
CONSUMER_ORDER = (
    "controller",
    "source_gate",
    "overlay_stage",
    "job",
    "cell",
    "worker",
    "critic",
)
PHASE_ORDER = (
    "SOURCE_STAGING",
    "EXACT_REMOTE_MATERIALIZATION_GREEN",
    "ALL_NATIVE_CONSUMER_PREFLIGHTS_GREEN",
    "PROCESSOR_HYDRATION",
    "WEIGHT_HYDRATION",
    "SCIENCE_STARTED",
    "TERMINAL_DURABLE",
    "INDEPENDENT_CRITIC",
)
MECHANICAL_OVERRIDE_PATHS = (
    Path("infra/vast/parallax/training_interface_control_cell.py"),
    Path("infra/vast/parallax/training_interface_control_primary_cell.py"),
    CRITIC_PATH,
)
RUNTIME_WIRING_PATHS = (
    CORE_PATH,
    DISPATCHER_PATH,
    *(path for _, path in CONSUMER_BINDINGS.values()),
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


class CapsuleError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def content_sha256(contract: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(contract)).hexdigest()


def addressed(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 3,
        "status": CAPSULE_STATUS,
        "content_address": {"algorithm": "sha256", "digest": content_sha256(contract)},
        "contract": copy.deepcopy(contract),
    }


def _digest(value: Any, *, label: str) -> str:
    digest = str(value)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise CapsuleError(f"invalid {label} sha256")
    return digest


def safe_relative(value: Any, *, label: str) -> Path:
    path = Path(str(value))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise CapsuleError(f"unsafe {label} path")
    return path


def runtime_sha256(contract: dict[str, Any], path: str, baseline_sha256: str) -> str:
    override = contract["mechanical_overrides"].get(path)
    if override is None:
        return baseline_sha256
    if override["baseline_sha256"] != baseline_sha256:
        raise CapsuleError(f"mechanical override baseline disagrees: {path}")
    return str(override["runtime_sha256"])


def validate_staged_root(
    staged_root: Path, *, allow_parameterized_fixture: bool = False
) -> Path:
    resolved = staged_root.resolve()
    if not allow_parameterized_fixture and resolved != STAGED_ROOT:
        raise CapsuleError("native consumer staged-root path drift")
    return resolved


def load_capsule(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CapsuleError("capsule is not an object")
    return validate_capsule(value)


def validate_capsule(capsule: dict[str, Any]) -> dict[str, Any]:
    if set(capsule) != {"schema_version", "status", "content_address", "contract"}:
        raise CapsuleError("capsule envelope field set changed")
    contract = capsule.get("contract")
    if (
        capsule.get("schema_version") != 3
        or capsule.get("status") != CAPSULE_STATUS
        or not isinstance(contract, dict)
        or capsule.get("content_address")
        != {"algorithm": "sha256", "digest": content_sha256(contract)}
    ):
        raise CapsuleError("capsule content address disagrees")
    validate_contract_schema(contract)
    validate_runtime_source(capsule, CORE_PATH, Path(__file__))
    return capsule


def validate_contract_schema(contract: dict[str, Any]) -> dict[str, Any]:
    required = {
        "capsule_schema",
        "source_identity",
        "attempt_identity",
        "artifacts",
        "materialization",
        "consumers",
        "phase_order",
        "mechanical_overrides",
        "runtime_wiring",
        "firewall",
        "authority",
    }
    if set(contract) != required or contract.get("capsule_schema") != CAPSULE_SCHEMA:
        raise CapsuleError("canonical v3 contract field set changed")
    source = contract.get("source_identity")
    attempt = contract.get("attempt_identity")
    if not isinstance(source, dict) or not isinstance(attempt, dict):
        raise CapsuleError("capsule identities are absent")
    if source != {
        "source_run_id": SOURCE_RUN_ID,
        "source_contract_path": str(SOURCE_CONTRACT_PATH),
        "source_contract_sha256": SOURCE_CONTRACT_SHA256,
    }:
        raise CapsuleError("canonical source identity changed")
    if set(attempt) != {"attempt_run_id", "artifact_key", "terminal_key"}:
        raise CapsuleError("attempt identity field set changed")
    attempt_run_id = attempt.get("attempt_run_id")
    if (
        not isinstance(attempt_run_id, str)
        or not attempt_run_id
        or attempt_run_id == SOURCE_RUN_ID
        or attempt.get("artifact_key")
        != f"parallax/results/{attempt_run_id}/artifacts.tar"
        or attempt.get("terminal_key")
        != f"parallax/results/{attempt_run_id}/terminal.json"
    ):
        raise CapsuleError("attempt identity is wrong or conflated with source")
    artifacts = contract.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != ARTIFACT_LABELS:
        raise CapsuleError("canonical artifact label set changed")
    for label, row in artifacts.items():
        if not isinstance(label, str) or not isinstance(row, dict):
            raise CapsuleError("capsule artifact schema changed")
        if set(row) != {"path", "sha256", "origin"}:
            raise CapsuleError(f"artifact {label} schema changed")
        safe_relative(row["path"], label=f"artifact {label}")
        _digest(row["sha256"], label=f"artifact {label}")
        if row["origin"] not in {"base_bundle", "exact_overlay"}:
            raise CapsuleError(f"artifact {label} origin changed")
    if artifacts["primary_config"]["path"] != str(PRIMARY_CONFIG_PATH) or artifacts[
        "primary_config"
    ]["sha256"] != PRIMARY_CONFIG_SHA256:
        raise CapsuleError("canonical primary_config identity changed")
    if artifacts["source_contract"]["path"] != str(SOURCE_CONTRACT_PATH) or artifacts[
        "source_contract"
    ]["sha256"] != SOURCE_CONTRACT_SHA256:
        raise CapsuleError("canonical source-contract artifact changed")
    materialization = contract.get("materialization")
    if materialization != {
        "bundle_receipt_path": str(BUNDLE_RECEIPT_PATH),
        "bundle_receipt_sha256": BUNDLE_RECEIPT_SHA256,
        "overlay_receipt_path": str(OVERLAY_RECEIPT_PATH),
        "overlay_receipt_sha256": OVERLAY_RECEIPT_SHA256,
        "remote_receipt_path": "/run/parallax/pg1-materialization-receipt.json",
        "exact_archive_rehearsal": "PENDING_REMOTE_AUTHORIZATION",
    }:
        raise CapsuleError("materialization identity changed")
    consumers = contract.get("consumers")
    if not isinstance(consumers, dict) or set(consumers) != set(CONSUMER_ORDER):
        raise CapsuleError("native consumer set changed")
    for name, (module, path) in CONSUMER_BINDINGS.items():
        row = consumers[name]
        if (
            not isinstance(row, dict)
            or set(row)
            != {
                "schema",
                "module",
                "path",
                "sha256",
                "preflight_argv",
                "execution_argv",
                "receipt_path",
            }
            or row["schema"] != f"pg1-native-{name}-preflight/v3"
            or row["module"] != module
            or row["path"] != str(path)
        ):
            raise CapsuleError(f"consumer {name} binding changed")
        _digest(row["sha256"], label=f"consumer {name}")
        safe_relative(row["receipt_path"], label=f"consumer {name} receipt")
        if row["preflight_argv"] != consumer_preflight_argv(name, contract):
            raise CapsuleError(f"consumer {name} argv changed")
        if row["execution_argv"] != consumer_execution_argv(name, contract):
            raise CapsuleError(f"consumer {name} execution argv changed")
    wiring = contract.get("runtime_wiring")
    if not isinstance(wiring, dict) or set(wiring) != {
        str(path) for path in RUNTIME_WIRING_PATHS
    }:
        raise CapsuleError("native runtime wiring path set changed")
    for path, digest in wiring.items():
        safe_relative(path, label="native runtime wiring")
        _digest(digest, label=f"native runtime wiring {path}")
    for name, (_, path) in CONSUMER_BINDINGS.items():
        if consumers[name]["sha256"] != wiring[str(path)]:
            raise CapsuleError(f"consumer {name} disagrees with runtime wiring")
    if contract.get("phase_order") != list(PHASE_ORDER):
        raise CapsuleError("v3 phase order changed")
    overrides = contract.get("mechanical_overrides")
    if not isinstance(overrides, dict) or set(overrides) != {
        str(path) for path in MECHANICAL_OVERRIDE_PATHS
    }:
        raise CapsuleError("mechanical override set changed")
    for path, row in overrides.items():
        if set(row) != {"baseline_commit", "baseline_sha256", "runtime_sha256", "scope"}:
            raise CapsuleError(f"mechanical override schema changed: {path}")
        if row["baseline_commit"] != BASELINE_COMMIT or row["scope"] != "ADDITIVE_PREFLIGHT_ONLY":
            raise CapsuleError(f"mechanical override scope changed: {path}")
        _digest(row["baseline_sha256"], label=f"baseline {path}")
        _digest(row["runtime_sha256"], label=f"runtime {path}")
    if contract.get("firewall") != {
        "confirmation_items_read": 0,
        "archive_body_reads_local": 0,
        "model_body_reads_preflight": 0,
        "data_body_reads_preflight": 0,
        "torch_imports_preflight": 0,
        "transformers_imports_preflight": 0,
        "cuda_operations_preflight": 0,
        "hydration_operations_preflight": 0,
        "science_operations_preflight": 0,
        "claims_written": 0,
        "automatic_retry": False,
    }:
        raise CapsuleError("v3 preflight firewall changed")
    if contract.get("authority") != {
        "paid_authority": False,
        "h100_authority": False,
        "execution_freeze_present": False,
        "remote_materialization_receipt_required": True,
        "remote_materialization_certified": False,
    }:
        raise CapsuleError("v3 authority boundary changed")
    return contract


def validate_consumer(
    capsule: dict[str, Any], name: str, runtime_path: Path
) -> dict[str, Any]:
    """Bind one deployed owner to its capsule-declared source bytes."""

    validate_capsule(capsule)
    if name not in CONSUMER_BINDINGS:
        raise CapsuleError("unknown native consumer")
    if sha256_file(runtime_path.resolve()) != capsule["contract"]["consumers"][name][
        "sha256"
    ]:
        raise CapsuleError(f"consumer {name} runtime bytes disagree with capsule")
    return capsule["contract"]["consumers"][name]


def validate_runtime_source(
    capsule: dict[str, Any], declared_path: Path, runtime_path: Path
) -> None:
    expected = capsule["contract"]["runtime_wiring"].get(str(declared_path))
    if expected is None or sha256_file(runtime_path.resolve()) != expected:
        raise CapsuleError(f"native runtime source disagrees: {declared_path}")


def consumer_preflight_argv(name: str, contract: dict[str, Any]) -> list[str]:
    module = CONSUMER_BINDINGS[name][0]
    attempt_run_id = str(contract["attempt_identity"]["attempt_run_id"])
    argv = [
        "python3",
        "-m",
        module,
        "--capsule-preflight",
        "--capsule",
        "/run/parallax/pg1-execution-capsule.json",
        "--staged-root",
        "/workspace/parallax/source",
    ]
    if name == "critic":
        argv.extend(
            [
                "--terminal",
                "/workspace/parallax/terminal.json",
                "--expected-run-id",
                attempt_run_id,
                "--output",
                "/workspace/parallax/independent-critic.json",
            ]
        )
    elif name in {"controller", "overlay_stage"}:
        argv.extend(
            [
                "--materialization-receipt",
                "/run/parallax/pg1-materialization-receipt.json",
            ]
        )
    return argv


def critic_execution_argv(contract: dict[str, Any]) -> list[str]:
    return [
        "python3",
        "-m",
        CONSUMER_BINDINGS["critic"][0],
        "--capsule",
        "/run/parallax/pg1-execution-capsule.json",
        "--terminal",
        "/workspace/parallax/terminal.json",
        "--expected-run-id",
        str(contract["attempt_identity"]["attempt_run_id"]),
        "--output",
        "/workspace/parallax/independent-critic.json",
    ]


def consumer_execution_argv(name: str, contract: dict[str, Any]) -> list[str]:
    module = CONSUMER_BINDINGS[name][0]
    common = [
        "python3",
        "-m",
        module,
        "--capsule",
        "/run/parallax/pg1-execution-capsule.json",
    ]
    if name == "job":
        return [
            *common,
            "--input-contract",
            "/run/parallax/interface-input-contract.json",
            "--artifact-post",
            "/run/parallax/interface-artifact-post.json",
        ]
    if name == "cell":
        return [
            *common,
            "--root",
            "/workspace/parallax/source",
            "--source-contract",
            "/workspace/parallax/source/" + str(SOURCE_CONTRACT_PATH),
            "--matrix",
            "/workspace/parallax/source/studies/lineage/cross-lineage/config/parallax_matrix.yaml",
            "--config",
            "/workspace/parallax/source/" + str(PRIMARY_CONFIG_PATH),
            "--tokenizer-preflight",
            "/workspace/parallax/tokenizer-preflight.json",
            "--cache-root",
            "/root/.cache/huggingface/hub",
            "--task-root",
            "/workspace/parallax/source/studies/lineage/cross-lineage/data/parallax_tasks_v1",
            "--instance-id",
            "${INSTANCE_ID}",
            "--output-dir",
            "/workspace/parallax/source/studies/lineage/cross-lineage/results/"
            "parallax_training_interface_control_pg1_primary_v1",
        ]
    if name == "worker":
        return [
            *common,
            "--contract",
            "/run/parallax/worker-contract.json",
        ]
    if name == "critic":
        return critic_execution_argv(contract)
    return consumer_preflight_argv(name, contract)


def consumer_receipt(
    capsule: dict[str, Any], name: str, payload: dict[str, Any]
) -> dict[str, Any]:
    validate_capsule(capsule)
    if name not in CONSUMER_BINDINGS:
        raise CapsuleError("unknown native consumer")
    return {
        "status": "GREEN_NATIVE_CONSUMER_PREFLIGHT_V3",
        "consumer": name,
        "consumer_schema": capsule["contract"]["consumers"][name]["schema"],
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "payload": payload,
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


def compile_contract(root: Path, *, attempt_run_id: str) -> dict[str, Any]:
    """Compile metadata only; never open the bundle, model, or dataset bodies."""

    if not attempt_run_id or attempt_run_id == SOURCE_RUN_ID:
        raise CapsuleError("attempt_run_id must be explicit and distinct from source_run_id")
    root = root.resolve()
    source_path = root / SOURCE_CONTRACT_PATH
    if not source_path.is_file() or sha256_file(source_path) != SOURCE_CONTRACT_SHA256:
        raise CapsuleError("frozen source contract changed")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    bundle_path = root / BUNDLE_RECEIPT_PATH
    overlay_path = root / OVERLAY_RECEIPT_PATH
    if sha256_file(bundle_path) != BUNDLE_RECEIPT_SHA256:
        raise CapsuleError("bundle receipt changed")
    if sha256_file(overlay_path) != OVERLAY_RECEIPT_SHA256:
        raise CapsuleError("overlay receipt changed")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    overlays = json.loads(overlay_path.read_text(encoding="utf-8"))
    bundled = {str(row["path"]): str(row["sha256"]) for row in bundle["entries"]}
    overlay_rows = {str(row["path"]): str(row["sha256"]) for row in overlays["objects"]}
    rows = copy.deepcopy(source["artifacts"])
    rows["source_contract"] = {
        "path": str(SOURCE_CONTRACT_PATH),
        "sha256": SOURCE_CONTRACT_SHA256,
    }
    artifacts = {}
    for label, row in sorted(rows.items()):
        path = str(safe_relative(row["path"], label=f"artifact {label}"))
        digest = _digest(row["sha256"], label=f"artifact {label}")
        origin = (
            "exact_overlay"
            if overlay_rows.get(path) == digest
            else "base_bundle"
            if bundled.get(path) == digest
            else None
        )
        if origin is None:
            raise CapsuleError(f"artifact {label} has no receipt-bound origin")
        artifacts[label] = {"path": path, "sha256": digest, "origin": origin}
    baseline_hashes = {
        str(MECHANICAL_OVERRIDE_PATHS[0]): artifacts["interface_cell"]["sha256"],
        str(MECHANICAL_OVERRIDE_PATHS[1]): artifacts["primary_cell"]["sha256"],
        str(CRITIC_PATH): CRITIC_BASELINE_SHA256,
    }
    overrides = {
        str(path): {
            "baseline_commit": BASELINE_COMMIT,
            "baseline_sha256": baseline_hashes[str(path)],
            "runtime_sha256": sha256_file(root / path),
            "scope": "ADDITIVE_PREFLIGHT_ONLY",
        }
        for path in MECHANICAL_OVERRIDE_PATHS
    }
    runtime_wiring = {
        str(path): sha256_file(root / path) for path in RUNTIME_WIRING_PATHS
    }
    contract: dict[str, Any] = {
        "capsule_schema": CAPSULE_SCHEMA,
        "source_identity": {
            "source_run_id": SOURCE_RUN_ID,
            "source_contract_path": str(SOURCE_CONTRACT_PATH),
            "source_contract_sha256": SOURCE_CONTRACT_SHA256,
        },
        "attempt_identity": {
            "attempt_run_id": attempt_run_id,
            "artifact_key": f"parallax/results/{attempt_run_id}/artifacts.tar",
            "terminal_key": f"parallax/results/{attempt_run_id}/terminal.json",
        },
        "artifacts": artifacts,
        "materialization": {
            "bundle_receipt_path": str(BUNDLE_RECEIPT_PATH),
            "bundle_receipt_sha256": BUNDLE_RECEIPT_SHA256,
            "overlay_receipt_path": str(OVERLAY_RECEIPT_PATH),
            "overlay_receipt_sha256": OVERLAY_RECEIPT_SHA256,
            "remote_receipt_path": "/run/parallax/pg1-materialization-receipt.json",
            "exact_archive_rehearsal": "PENDING_REMOTE_AUTHORIZATION",
        },
        "consumers": {},
        "phase_order": list(PHASE_ORDER),
        "mechanical_overrides": overrides,
        "runtime_wiring": runtime_wiring,
        "firewall": {
            "confirmation_items_read": 0,
            "archive_body_reads_local": 0,
            "model_body_reads_preflight": 0,
            "data_body_reads_preflight": 0,
            "torch_imports_preflight": 0,
            "transformers_imports_preflight": 0,
            "cuda_operations_preflight": 0,
            "hydration_operations_preflight": 0,
            "science_operations_preflight": 0,
            "claims_written": 0,
            "automatic_retry": False,
        },
        "authority": {
            "paid_authority": False,
            "h100_authority": False,
            "execution_freeze_present": False,
            "remote_materialization_receipt_required": True,
            "remote_materialization_certified": False,
        },
    }
    for name, (module, path) in CONSUMER_BINDINGS.items():
        contract["consumers"][name] = {
            "schema": f"pg1-native-{name}-preflight/v3",
            "module": module,
            "path": str(path),
            "sha256": runtime_wiring[str(path)],
            "preflight_argv": [],
            "execution_argv": [],
            "receipt_path": f"infra/vast/parallax/operations/readiness/pg1_v3/{name}.json",
        }
    for name in CONSUMER_ORDER:
        contract["consumers"][name]["preflight_argv"] = consumer_preflight_argv(name, contract)
        contract["consumers"][name]["execution_argv"] = consumer_execution_argv(name, contract)
    validate_contract_schema(contract)
    return contract


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt-run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise CapsuleError("refusing to overwrite capsule")
    capsule = addressed(compile_contract(args.root, attempt_run_id=args.attempt_run_id))
    atomic_json(args.output, capsule)
    print(json.dumps({"status": capsule["status"], "sha256": capsule["content_address"]["digest"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
