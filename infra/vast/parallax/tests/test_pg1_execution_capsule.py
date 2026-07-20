from __future__ import annotations

import ast
import copy
import inspect
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from infra.vast.parallax import pg1_execution_capsule as capsule_module
from infra.vast.parallax import pg1_native_backend as backend_module
from infra.vast.parallax import pg1_native_bootstrap as bootstrap
from infra.vast.parallax import pg1_native_cell as cell
from infra.vast.parallax import pg1_native_controller as controller
from infra.vast.parallax import pg1_native_critic as critic
from infra.vast.parallax import pg1_native_job as job
from infra.vast.parallax import pg1_native_launcher as launcher
from infra.vast.parallax import pg1_native_guardian as guardian
from infra.vast.parallax import pg1_native_provider as provider
from infra.vast.parallax import pg1_native_overlay_stage as overlay
from infra.vast.parallax import pg1_native_source_gate as source_gate
from infra.vast.parallax import pg1_native_worker as worker
from infra.vast.parallax import pg1_science_ast_guard as science_guard
from infra.vast.parallax.pg1_execution_capsule import CapsuleError
from infra.vast.parallax.pg1_native_authority import ProductionAuthorizationStore
from infra.vast.parallax.pg1_native_rehearsal import (
    DeterministicAuthorizationStore,
    compile_mechanical_contract,
)


ROOT = Path(__file__).resolve().parents[4]
ATTEMPT_IDS = (
    "pg1-native-future-source-test-a",
    "pg1-native-future-2041-01",
    "arbitrary-later-attempt-7f3c",
)
LEGACY_RESTORED = (
    "infra/vast/parallax/audit_primary_interface_independent.py",
    "infra/vast/parallax/primary_interface_control_job.py",
    "infra/vast/parallax/primary_interface_control_launch.py",
    "infra/vast/parallax/primary_interface_control_overlay_stage.py",
    "infra/vast/parallax/primary_interface_control_source_gate.py",
    "infra/vast/parallax/primary_interface_control_worker.py",
    "infra/vast/parallax/training_interface_control_cell.py",
    "infra/vast/parallax/training_interface_control_primary_cell.py",
)


def _capsule(attempt_run_id: str = ATTEMPT_IDS[0]) -> dict[str, Any]:
    return capsule_module.addressed(
        capsule_module.compile_contract(ROOT, attempt_run_id=attempt_run_id)
    )


def _readdress(value: dict[str, Any]) -> dict[str, Any]:
    return capsule_module.addressed(copy.deepcopy(value["contract"]))


def _fixture_receipt(
    capsule: dict[str, Any], staged_root: Path = ROOT
) -> dict[str, Any]:
    return overlay.expected_receipt(
        capsule, staged_root.resolve(), allow_parameterized_fixture=True
    )


def _graph(capsule: dict[str, Any]) -> dict[str, Any]:
    return controller.capsule_preflight_graph(
        capsule,
        ROOT,
        _fixture_receipt(capsule),
        allow_parameterized_fixture=True,
    )


def _write_capsule(capsule: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(capsule, sort_keys=True), encoding="utf-8")


def _stop_context(
    capsule: dict[str, Any], *, instance_id: int = 778899
) -> dict[str, Any]:
    attempt = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    receipts = {
        label: {"path": str(path), "sha256": character * 64, "mode": mode}
        for (label, path, mode), character in zip(
            (
                ("python", capsule_module.PYTHON_EXECUTABLE, "0755"),
                ("aws", capsule_module.AWS_EXECUTABLE, "0755"),
                ("vast", capsule_module.VAST_EXECUTABLE, "0755"),
                ("aws_config", capsule_module.AWS_CONFIG_PATH, "0400"),
                ("aws_credentials", capsule_module.AWS_CREDENTIALS_PATH, "0400"),
                ("vast_api_key", capsule_module.VAST_API_KEY_PATH, "0400"),
                ("runtime_image", capsule_module.RUNTIME_IMAGE_RECEIPT_PATH, "0400"),
            ),
            "1234567",
        )
    }
    contract = {
        "schema": provider.CONTEXT_SCHEMA,
        "issuer": provider.CONTEXT_ISSUER,
        "issuer_account": capsule_module.EXPECTED_BUCKET_OWNER,
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": attempt,
        "instance_id": instance_id,
        "offer_id": 661122,
        "machine_id": 771133,
        "container_id": "future-container-abc",
        "runtime_image": capsule_module.RUNTIME_IMAGE,
        "runtime_receipts": receipts,
        "context_key": provider.stop_context_key(
            capsule["content_address"]["digest"], attempt
        ),
    }
    context = {
        "schema_version": 1,
        "status": provider.CONTEXT_STATUS,
        "content_address": {
            "algorithm": "sha256",
            "digest": capsule_module.content_sha256(contract),
        },
        "contract": contract,
    }
    import base64
    import hashlib

    data = capsule_module.canonical_bytes(context)
    context["issuance"] = {
        "schema": "pg1-native-stop-context-issuance/v1",
        "key": contract["context_key"],
        "version_id": "context-version-1",
        "etag": "context-etag-1",
        "checksum_sha256": base64.b64encode(hashlib.sha256(data).digest()).decode(
            "ascii"
        ),
        "server_side_encryption": "AES256",
    }
    return context


def _mechanical_command(
    capsule: dict[str, Any],
    capsule_path: Path,
    contract_path: Path,
    root: Path,
    failure: str,
) -> list[str]:
    argv = capsule["contract"]["entrypoints"]["mechanical_bootstrap_argv"]
    replacements = {
        str(capsule_module.CAPSULE_RUNTIME_PATH): str(capsule_path),
        str(capsule_module.MECHANICAL_CONTRACT_RUNTIME_PATH): str(contract_path),
        "${REHEARSAL_ROOT}": str(root),
        "${FAILURE}": failure,
    }
    return [sys.executable if item == "python3" else replacements.get(item, item) for item in argv]


def _run_mechanical(
    tmp_path: Path, *, attempt_id: str, failure: str = "none"
) -> tuple[subprocess.CompletedProcess[str], Path, dict[str, Any]]:
    capsule = _capsule(attempt_id)
    capsule_path = tmp_path / f"{attempt_id}.capsule.json"
    rehearsal_root = tmp_path / f"{attempt_id}.{failure}"
    contract_path = tmp_path / f"{attempt_id}.mechanical.json"
    _write_capsule(capsule, capsule_path)
    contract_path.write_text(
        json.dumps(compile_mechanical_contract(capsule), sort_keys=True),
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        _mechanical_command(
            capsule, capsule_path, contract_path, rehearsal_root, failure
        ),
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed, rehearsal_root, capsule


@pytest.mark.parametrize("attempt_run_id", ATTEMPT_IDS)
def test_arbitrary_attempts_traverse_exactly_seven_native_owners(
    attempt_run_id: str,
) -> None:
    capsule = _capsule(attempt_run_id)
    result = _graph(capsule)
    assert result["call_trace"] == list(capsule_module.CONSUMER_ORDER)
    assert capsule["contract"]["source_identity"]["source_run_id"] != attempt_run_id
    assert {row["attempt_run_id"] for row in result["receipts"]} == {attempt_run_id}
    for field in (
        "archive_body_reads",
        "model_body_reads",
        "data_body_reads",
        "confirmation_items_read",
        "torch_imports",
        "transformers_imports",
        "cuda_operations",
        "hydration_operations",
        "science_operations",
        "claims_written",
    ):
        assert result[field] == 0
    assert result["h100_authority"] is False


def test_preflight_graph_opens_no_protected_model_data_or_archive_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capsule = _capsule("preflight-zero-body-reads")
    original = Path.open

    def guarded(path: Path, *args: Any, **kwargs: Any):
        resolved = path.resolve()
        text = str(resolved)
        if (
            "/data/" in text
            or "/models--" in text
            or resolved.suffix in {".safetensors", ".bin", ".jpg", ".jpeg", ".png"}
        ):
            raise AssertionError(f"preflight attempted protected body read: {resolved}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    assert _graph(capsule)["call_trace"] == list(capsule_module.CONSUMER_ORDER)


def test_legacy_hash_bound_modules_remain_exact_8bba643_bytes() -> None:
    for relative in LEGACY_RESTORED:
        baseline = subprocess.run(
            ["git", "show", f"8bba643:{relative}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        assert (ROOT / relative).read_bytes() == baseline


def test_declared_normal_argv_is_complete_and_controller_traverses_execution() -> None:
    capsule = _capsule()
    consumers = capsule["contract"]["consumers"]
    for name, module, _ in capsule_module.NATIVE_BINDINGS:
        argv = consumers[name]["execution_argv"]
        assert argv[:3] == [str(capsule_module.PYTHON_EXECUTABLE), "-m", module]
        assert "--capsule" in argv
        assert consumers[name]["execution_callable"].startswith(f"{module}:")
    assert "--execute" in consumers["controller"]["execution_argv"]
    assert "--execute" in consumers["job"]["execution_argv"]
    assert "--execute" in consumers["cell"]["execution_argv"]
    assert "--execute" in consumers["worker"]["execution_argv"]
    assert "--execute" in consumers["critic"]["execution_argv"]
    assert consumers["source_gate"]["execution_argv"] == consumers["source_gate"]["preflight_argv"]
    assert consumers["overlay_stage"]["execution_argv"] == consumers["overlay_stage"]["preflight_argv"]
    assert capsule["contract"]["entrypoints"]["production_argv"] == [
        str(capsule_module.PYTHON_EXECUTABLE), "-m",
        "infra.vast.parallax.pg1_native_launcher",
        "--execute", "--capsule", str(capsule_module.CAPSULE_RUNTIME_PATH),
    ]
    assert capsule["contract"]["entrypoints"]["bootstrap_argv"] == (
        capsule_module.bootstrap_argv(capsule["contract"])
    )
    assert bootstrap.guardian_command(capsule)[0] == str(
        capsule_module.PYTHON_EXECUTABLE
    )
    assert launcher.dispatch_command(capsule) == capsule["contract"]["entrypoints"][
        "normal_controller_argv"
    ]
    controller_source = inspect.getsource(controller.execute)
    for fixed_call in (
        "ProductionAuthorizationStore",
        "ProductionStopper",
        "capsule_preflight_graph",
        "execute_job",
        "finalize_attempt",
    ):
        assert fixed_call in controller_source


def test_production_functions_offer_no_substitutable_callbacks_or_science_inputs() -> None:
    expected = {
        controller.execute: {"capsule"},
        job.execute: {"capsule", "authorization", "authorization_receipt"},
        cell.run: {"capsule", "authorization", "authorization_receipt"},
        worker.finalize_attempt: {"capsule", "authorization", "authorization_receipt"},
        critic.run: {"capsule", "authorization", "authorization_receipt"},
    }
    for function, names in expected.items():
        assert set(inspect.signature(function).parameters) == names
        source = inspect.getsource(function)
        for forbidden in (
            "Callable", "run_cell", "durable_sink:", "verify_durability:",
            "request_destroy:", "lineage_policy:", "matrix:", "task_root:",
        ):
            assert forbidden not in source


@pytest.mark.parametrize(
    "forbidden",
    (
        "--matrix", "--config", "--task-root", "--tokenizer-preflight",
        "--cache-root", "--lineage", "--lineage-role", "--entity-role",
        "--instance-id", "--output-dir", "--raw-terminal", "--terminal",
        "--expected-run-id", "--output",
    ),
)
def test_normal_execution_argv_has_no_bound_input_override(forbidden: str) -> None:
    capsule = _capsule()
    for name in ("controller", "job", "cell", "worker", "critic"):
        assert forbidden not in capsule["contract"]["consumers"][name]["execution_argv"]


TAMPER_PLANTS = (
    ("science_inputs.matrix.path", "studies/wrong-matrix.yaml"),
    ("science_inputs.matrix.sha256", "0" * 64),
    ("science_inputs.primary_config.path", "studies/wrong-config.yaml"),
    ("science_inputs.primary_config.sha256", "5" * 64),
    ("science_inputs.task_root", "studies/wrong-tasks"),
    ("science_inputs.discovery_manifest.path", "studies/wrong-manifest.jsonl"),
    ("science_inputs.discovery_manifest.sha256", "1" * 64),
    ("science_inputs.tokenizer_terminal.path", "studies/wrong-tokenizer.json"),
    ("science_inputs.tokenizer_terminal.sha256", "2" * 64),
    ("science_inputs.lineage", "pg2_sigma"),
    ("science_inputs.lineage_role", "supporting"),
    ("science_inputs.entity_role", "base"),
    ("science_inputs.model.repo", "wrong/model"),
    ("science_inputs.model.revision", "3" * 40),
    ("science_inputs.model.manifest_path", "studies/wrong-model.json"),
    ("science_inputs.model.manifest_sha256", "4" * 64),
    ("canonical_paths.staged_root", "/tmp/override-root"),
    ("canonical_paths.source_contract", "/tmp/override-source-contract"),
    ("canonical_paths.matrix", "/tmp/override-matrix"),
    ("canonical_paths.primary_config", "/tmp/override-config"),
    ("canonical_paths.task_root", "/tmp/override-tasks"),
    ("canonical_paths.discovery_manifest", "/tmp/override-manifest"),
    ("canonical_paths.tokenizer_terminal", "/tmp/override-tokenizer-terminal"),
    ("canonical_paths.cache_root", "/tmp/override-cache"),
    ("canonical_paths.tokenizer_evidence", "/tmp/override-tokenizer"),
    ("canonical_paths.model_manifest", "/tmp/override-model"),
    ("canonical_paths.output_dir", "/tmp/override-output"),
    ("canonical_paths.raw_terminal", "/tmp/override-terminal"),
    ("canonical_paths.critic_output", "/tmp/override-critic"),
    ("canonical_paths.scratch_pointer", "/tmp/override-scratch"),
)


@pytest.mark.parametrize(("field", "value"), TAMPER_PLANTS)
def test_every_bound_science_input_and_path_tamper_fails(field: str, value: str) -> None:
    capsule = _capsule()
    target: Any = capsule["contract"]
    parts = field.split(".")
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value
    with pytest.raises(CapsuleError):
        controller.capsule_preflight(_readdress(capsule))


def test_production_authority_commands_are_fixed_conditional_s3_operations(tmp_path: Path) -> None:
    capsule = _capsule()
    context = _stop_context(capsule, instance_id=730001)
    authorization = ProductionAuthorizationStore.build_authorization(
        capsule, stop_context=context
    )
    data = capsule_module.canonical_bytes(authorization)
    issue = ProductionAuthorizationStore.issue_command(
        capsule, tmp_path / "body", data
    )
    consume = ProductionAuthorizationStore.consume_command(
        capsule, authorization, tmp_path / "marker", b"marker"
    )
    load = ProductionAuthorizationStore.load_command(capsule, tmp_path / "target")
    owner = ProductionAuthorizationStore.owner_consume_command(
        capsule, authorization, "critic", tmp_path / "owner-marker", b"owner"
    )
    verify = ProductionAuthorizationStore.verify_consume_command(
        ProductionAuthorizationStore.consumed_key(capsule, authorization),
        "version-7",
        tmp_path / "verified-marker",
    )
    for command in (issue, consume, load, owner, verify):
        assert command[:5] == [
            str(capsule_module.AWS_EXECUTABLE),
            "--profile", "fuelos", "--region", "us-east-1"
        ]
        assert command[5] == "s3api"
        assert command[command.index("--bucket") + 1] == capsule_module.AUTHORIZATION_BUCKET
        assert capsule_module.AUTHORIZATION_PREFIX in command[command.index("--key") + 1]
        assert command[command.index("--expected-bucket-owner") + 1] == capsule_module.EXPECTED_BUCKET_OWNER
    assert issue[issue.index("--if-none-match") + 1] == "*"
    assert consume[consume.index("--if-none-match") + 1] == "*"
    assert "--if-none-match" not in load
    assert owner[owner.index("--if-none-match") + 1] == "*"
    assert "--if-none-match" not in verify
    for command in (issue, consume, owner):
        for flag in (
            "--checksum-algorithm", "--checksum-sha256", "--content-length",
            "--content-type", "--server-side-encryption", "--metadata",
        ):
            assert flag in command
    assert authorization["contract"]["issuer"] == capsule_module.PRODUCTION_AUTHORIZATION_ISSUER
    assert authorization["contract"]["authorization_id"] == capsule_module.production_authorization_id(capsule)
    assert authorization["contract"]["issued_key"] == capsule_module.production_issued_key(capsule)


def test_production_backend_commands_are_fixed_s3_stop_and_destroy(tmp_path: Path) -> None:
    capsule = _capsule()
    context = _stop_context(capsule, instance_id=771991)
    backend = backend_module.ProductionBackend(
        capsule=capsule, instance_id=771991, context=context
    )
    source = tmp_path / "terminal.json"
    source.write_text('{"status":"tiny"}\n', encoding="utf-8")
    key = capsule["contract"]["attempt_identity"]["terminal_key"]
    upload = backend.upload_command(
        kind="raw_terminal", source_path=source, object_key=key
    )
    verify = backend.download_command(key, "version-7", tmp_path / "download")
    for command in (upload, verify):
        assert command[:5] == [
            str(capsule_module.AWS_EXECUTABLE),
            "--profile", "fuelos", "--region", "us-east-1"
        ]
        assert command[5] == "s3api"
        assert command[command.index("--bucket") + 1] == capsule_module.AUTHORIZATION_BUCKET
    for flag in (
        "--if-none-match", "--checksum-sha256", "--content-length",
        "--content-type", "--server-side-encryption", "--metadata",
    ):
        assert flag in upload
    assert "--version-id" in verify and "--checksum-mode" in verify
    assert backend.stop_command("scoped-key") == [
        str(capsule_module.VAST_EXECUTABLE), "stop", "instance", "771991",
        "--api-key", "scoped-key", "--raw"
    ]
    assert backend.destroy_command("scoped-key") == [
        str(capsule_module.VAST_EXECUTABLE), "destroy", "instance", "771991",
        "--api-key", "scoped-key", "--raw"
    ]


def test_production_runtime_and_stopper_commands_are_fully_pinned(tmp_path: Path) -> None:
    capsule = _capsule()
    runtime = capsule["contract"]["production_runtime"]
    assert runtime["aws"]["executable"] == str(capsule_module.AWS_EXECUTABLE)
    assert runtime["aws"]["profile"] == "fuelos"
    assert runtime["aws"]["region"] == "us-east-1"
    assert runtime["aws"]["config_path"] == str(capsule_module.AWS_CONFIG_PATH)
    assert runtime["aws"]["credentials_path"] == str(
        capsule_module.AWS_CREDENTIALS_PATH
    )
    assert runtime["vast"]["version"] == "0.5.0"
    assert runtime["vast"]["api_key_path"] == str(capsule_module.VAST_API_KEY_PATH)
    assert launcher.aws_version_command() == [
        str(capsule_module.AWS_EXECUTABLE), "--profile", "fuelos",
        "--region", "us-east-1", "--version"
    ]
    context = _stop_context(capsule, instance_id=441122)
    stopper = backend_module.ProductionStopper(capsule=capsule, context=context)
    stopper.bind_instance(441122)
    assert stopper.primary_command("scoped-key") == [
        str(capsule_module.VAST_EXECUTABLE), "stop", "instance", "441122",
        "--api-key", "scoped-key", "--raw"
    ]
    marker = b'{"tiny":"guardian"}'
    fallback = stopper.fallback_command(tmp_path / "guardian.json", marker)
    assert fallback[:5] == [
        str(capsule_module.AWS_EXECUTABLE),
        "--profile", "fuelos", "--region", "us-east-1"
    ]
    assert fallback[fallback.index("--key") + 1] == stopper.guardian_key()
    assert "--if-none-match" in fallback and "--checksum-sha256" in fallback


@pytest.mark.parametrize(
    "response",
    (
        {"success": False, "instance_id": 778899, "state": "stopped"},
        {"instance_id": 778899, "state": "stopped"},
        {"success": True, "instance_id": 1, "state": "stopped"},
        {"success": True, "instance_id": 778899, "state": "running"},
    ),
)
def test_vast_lifecycle_false_missing_wrong_identity_or_state_is_rejected(
    response: dict[str, Any],
) -> None:
    capsule = _capsule()
    with pytest.raises(CapsuleError):
        provider.validate_vast_mutation(
            response, _stop_context(capsule), allowed_states={"stopped"}
        )


def test_show_instance_and_guardian_marker_bind_full_current_instance() -> None:
    capsule = _capsule()
    context = _stop_context(capsule)
    identity = context["contract"]
    response = {
        "success": True,
        "instance_id": identity["instance_id"],
        "offer_id": identity["offer_id"],
        "machine_id": identity["machine_id"],
        "container_id": identity["container_id"],
        "state": "running",
    }
    assert provider.validate_vast_show(
        response, context, allowed_states={"running"}
    ) == response
    marker = {
        "schema": "pg1-native-stop-guardian-request/v3",
        "capsule_sha256": identity["capsule_sha256"],
        "attempt_run_id": identity["attempt_run_id"],
        "stop_context_sha256": context["content_address"]["digest"],
        "instance_id": identity["instance_id"],
        "offer_id": identity["offer_id"],
        "machine_id": identity["machine_id"],
        "container_id": identity["container_id"],
        "failure": "CapsuleError",
        "failure_pointer": "/workspace/parallax/failure-stop-pointer.json",
        "failure_pointer_sha256": None,
        "artifact_manifest": "/workspace/parallax/artifacts.manifest.json",
        "scratch_preserved": True,
    }
    assert guardian.validate_marker(marker, context) == marker
    marker["instance_id"] = 0
    with pytest.raises(CapsuleError):
        guardian.validate_marker(marker, context)


def test_artifact_inventory_and_bootstrap_are_authoritative_production_contracts() -> None:
    capsule = _capsule()
    attempt = capsule["contract"]["attempt_identity"]
    inventory = capsule["contract"]["artifact_contract"]
    assert inventory["bundle_key"] == attempt["artifact_key"]
    assert inventory["manifest_key"] == attempt["artifact_manifest_key"]
    assert inventory["receipts_key"] == attempt["artifact_receipts_key"]
    assert inventory["teardown_requires_all_inventory_verified"] is True
    for label in (
        "authorization", "authorization_receipt", "materialization_receipt",
        "hydration_evidence", "interface_control", "raw_terminal",
        "critic_audit", "scratch_pointer",
    ):
        assert label in inventory["required_singletons"]
    for function in (bootstrap.deploy, launcher.execute, controller.main, worker.main):
        source = inspect.getsource(function)
        assert "stop_preserve_scratch" in source
    production = "\n".join(
        inspect.getsource(function)
        for function in (bootstrap.deploy, launcher.execute, controller.execute, worker.finalize_attempt)
    )
    assert "pg1_native_rehearsal" not in production
    assert "mechanical_bootstrap" not in production


def test_deterministic_authorization_rejects_second_consume(tmp_path: Path) -> None:
    capsule = _capsule()
    mechanical = compile_mechanical_contract(capsule)
    store = DeterministicAuthorizationStore(tmp_path / "authority")
    authorization = store.issue(capsule, mechanical)
    receipt = store.consume(capsule, mechanical, authorization)
    assert receipt["status"] == "MECHANICAL_CONSUMED_EXACTLY_ONCE"
    with pytest.raises(FileExistsError):
        store.consume(capsule, mechanical, authorization)


def test_deterministic_authorization_atomic_race_has_exactly_one_winner(tmp_path: Path) -> None:
    capsule = _capsule(ATTEMPT_IDS[1])
    mechanical = compile_mechanical_contract(capsule)
    store = DeterministicAuthorizationStore(tmp_path / "authority")
    authorization = store.issue(capsule, mechanical)

    def consume() -> str:
        try:
            store.consume(capsule, mechanical, authorization)
            return "consumed"
        except FileExistsError:
            return "replay-rejected"

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(lambda _index: consume(), range(8)))
    assert outcomes.count("consumed") == 1
    assert outcomes.count("replay-rejected") == 7


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("issuer", "SELF_ASSERTED"),
        ("store_uri", "file://caller-controlled"),
        ("capsule_sha256", "0" * 64),
        ("attempt_run_id", "wrong-attempt"),
        ("instance_id", 0),
        ("h100_authority", False),
    ),
)
def test_forged_or_unbound_authorization_is_rejected(
    field: str, value: Any, tmp_path: Path
) -> None:
    capsule = _capsule()
    authorization = ProductionAuthorizationStore.build_authorization(
        capsule, stop_context=_stop_context(capsule)
    )
    authorization["contract"][field] = value
    authorization["content_address"]["digest"] = capsule_module.content_sha256(
        authorization["contract"]
    )
    with pytest.raises(CapsuleError):
        capsule_module.validate_execution_authorization(authorization, capsule)


def test_production_validator_rejects_mechanical_authority_and_arbitrary_keys(
    tmp_path: Path,
) -> None:
    capsule = _capsule()
    mechanical = compile_mechanical_contract(capsule)
    rehearsal = DeterministicAuthorizationStore(tmp_path / "authority").issue(
        capsule, mechanical
    )
    with pytest.raises(CapsuleError):
        capsule_module.validate_execution_authorization(rehearsal, capsule)
    authorization = ProductionAuthorizationStore.build_authorization(
        capsule, stop_context=_stop_context(capsule)
    )
    authorization["contract"]["issued_key"] = "caller/chosen.json"
    authorization["content_address"]["digest"] = capsule_module.content_sha256(
        authorization["contract"]
    )
    with pytest.raises(CapsuleError):
        capsule_module.validate_execution_authorization(authorization, capsule)

    authorization = ProductionAuthorizationStore.build_authorization(
        capsule, stop_context=_stop_context(capsule)
    )
    marker = capsule_module.production_consumption_marker(capsule, authorization)
    receipt = {
        "schema": capsule_module.AUTHORIZATION_RECEIPT_SCHEMA,
        "status": "CONSUMED_EXACTLY_ONCE",
        "authorization_sha256": authorization["content_address"]["digest"],
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "one_shot_consumed": True,
        "h100_authority": True,
        "issuer": authorization["contract"]["issuer"],
        "issuer_backend": authorization["contract"]["issuer_backend"],
        "issuer_account": authorization["contract"]["issuer_account"],
        "store_uri": authorization["contract"]["store_uri"],
        "consume_key": "unrelated/caller-selected-object.json",
        "consume_version_id": "version-1",
        "consume_etag": "etag-1",
        "consume_checksum_sha256": "checksum-1",
        "consume_marker_sha256": capsule_module.content_sha256(marker),
    }
    with pytest.raises(CapsuleError):
        capsule_module.validate_authorization_receipt(
            receipt, authorization, capsule
        )


@pytest.mark.parametrize("attempt_id", ATTEMPT_IDS)
def test_declared_mechanical_argv_runs_end_to_end_without_cloud_or_ml(
    attempt_id: str, tmp_path: Path
) -> None:
    completed, root, _capsule_value = _run_mechanical(tmp_path, attempt_id=attempt_id)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["owner_trace"] == list(capsule_module.CONSUMER_ORDER)
    assert result["attempt_run_id"] == attempt_id
    assert result["bootstrap_trace"] == [
        "MECHANICAL_STOP_CONTEXT_VALIDATED", "MECHANICAL_GUARDIAN_STARTED",
        "MECHANICAL_RUNTIME_MATERIALIZED", "MECHANICAL_PRODUCTION_ARGV_EXECUTED",
    ]
    assert result["hydration"]["selected_visual_bodies"] == 2
    assert result["hydration"]["selected_imageless_items"] == 2
    assert result["hydration"]["unselected_imageless_items"] == 1
    assert result["durable_kinds"] == [
        "artifact_bundle", "artifact_manifest", "artifact_receipts",
        "critic_audit", "raw_terminal", "scratch_pointer",
    ]
    for field in (
        "external_commands", "archive_body_reads",
        "confirmation_items_read", "ml_imports",
        "h100_instances_created",
    ):
        assert result[field] == 0
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    assert events[-1] == "destroy_verified_terminal_after_complete_artifacts"


@pytest.mark.parametrize(
    "failure",
    (
        "pre_setup", "model_body_mismatch", "tokenizer_asset_mismatch",
        "task_manifest_mismatch", "missing_image_body", "extra_image_body",
        "wrong_image_body", "artifact_missing_body", "artifact_extra_body",
        "artifact_wrong_body", "terminal_upload", "critic_execution",
        "audit_upload", "verification", "primary_stop_failure",
        "fallback_stop_failure", "guardian_marker_failure", "guardian_race",
        "guardian_replay", "guardian_timeout", "vast_success_false",
        "provider_timeout",
    ),
)
def test_each_lifecycle_failure_stops_and_preserves_without_destroy(
    failure: str, tmp_path: Path
) -> None:
    completed, root, _capsule_value = _run_mechanical(
        tmp_path, attempt_id=f"failure-{failure}-91", failure=failure
    )
    assert completed.returncode != 0
    result = json.loads((root / "rehearsal-result.json").read_text())
    assert result["status"] == "FAILED_STOPPED_OR_EXHAUSTED_ARTIFACTS_PRESERVED"
    assert result["destroy_invoked"] is False
    assert result["failure_pointer_preserved"] is True
    assert result["external_commands"] == result["h100_instances_created"] == 0
    assert (root / "scratch" / "failure-stop-pointer.json").is_file()
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    if failure in {"fallback_stop_failure", "guardian_marker_failure"}:
        assert result["stop_error"] == "CapsuleError"
        assert events[-1] == "guardian_marker_failed"
    elif failure in {
        "primary_stop_failure", "guardian_race", "guardian_replay",
        "guardian_timeout", "vast_success_false", "provider_timeout",
    }:
        assert result["stop"]["status"] == "GUARDIAN_STOP_VERIFIED_TERMINAL"
        assert events[-1] == "guardian_stop_verified_terminal"
    else:
        assert result["stop"]["status"] == "PRIMARY_STOP_VERIFIED_TERMINAL"
        assert events[-1] == "primary_stop_semantics_verified"
    assert "destroy_verified_terminal_after_complete_artifacts" not in events


def test_success_order_is_terminal_and_scratch_then_critic_audit_then_destroy(tmp_path: Path) -> None:
    completed, root, _capsule_value = _run_mechanical(
        tmp_path, attempt_id="ordering-proof-009"
    )
    assert completed.returncode == 0, completed.stderr
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    required = (
        "runtime_hydration_verified_before_science",
        "raw_terminal_durable", "raw_terminal_downloaded_verified",
        "scratch_pointer_durable", "scratch_pointer_downloaded_verified",
        "critic_execution_started", "independent_critic_complete",
        "critic_audit_durable", "critic_audit_downloaded_verified",
        "artifact_bundle_durable", "artifact_bundle_downloaded_verified",
        "artifact_manifest_durable", "artifact_manifest_downloaded_verified",
        "artifact_receipts_durable", "artifact_receipts_downloaded_verified",
        "destroy_verified_terminal_after_complete_artifacts",
    )
    assert [events.index(event) for event in required] == sorted(events.index(event) for event in required)
    assert "failure_pointer_preserved" not in events


def test_production_owners_validate_authority_before_science_and_worker_is_stop_wrapped() -> None:
    for function in (job.execute, cell.run, worker.finalize_attempt, critic.run):
        source = inspect.getsource(function)
        assert "validate_execution_authorization" in source
        assert "validate_authorization_receipt" in source
    worker_source = inspect.getsource(worker.finalize_attempt)
    assert "ProductionStopper" in worker_source
    assert "stopper.stop_preserve_scratch" in worker_source
    assert worker_source.index("ProductionStopper") < worker_source.index("validate_consumer")
    assert worker_source.index("failure=type(error).__name__") > worker_source.index("except Exception")


def test_wrong_capsule_and_wrong_runtime_bytes_fail() -> None:
    capsule = _capsule()
    capsule["content_address"]["digest"] = "0" * 64
    with pytest.raises(CapsuleError, match="content address"):
        controller.capsule_preflight(capsule)
    capsule = _capsule()
    native_path = str(capsule_module.NATIVE_BINDINGS[1][2])
    capsule["contract"]["runtime_wiring"][native_path] = "0" * 64
    capsule["contract"]["consumers"]["source_gate"]["sha256"] = "0" * 64
    with pytest.raises(CapsuleError, match="runtime source"):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


def test_scientific_ast_and_fixed_native_call_trace_match_8bba643() -> None:
    baseline = json.loads((ROOT / science_guard.BASELINE_PATH).read_text(encoding="utf-8"))
    proof = science_guard.verify(ROOT, ROOT / science_guard.BASELINE_PATH)
    native = proof["native_equivalence"]
    assert proof["status"] == "GREEN_SCIENTIFIC_AST_IDENTICAL_TO_8BBA643"
    assert native["scientific_slice_sha256"] == baseline["files"][str(science_guard.CELL_PATH)]["protected_slices"]["run_from_lineage_rows"]
    assert native["controller_call_trace"] == [
        "load_issued", "consume", "capsule_preflight_graph", "execute_job",
        "finalize_attempt", "stop_preserve_scratch",
    ]
    assert native["worker_call_trace"][-2:] == ["request_destroy", "stop_preserve_scratch"]


def test_native_modules_have_no_callback_or_legacy_patch_architecture() -> None:
    paths = [ROOT / path for path in capsule_module.RUNTIME_PATHS]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths if path.name.startswith("pg1_native"))
    for forbidden in (
        "_patched_legacy", "legacy_compatible_source_contract", "monkeypatch",
        "import boto3", "import vastai", "Callable[...,", "os.environ",
    ):
        assert forbidden not in combined
    assert not (ROOT / "infra/vast/parallax/pg1_execution_capsule_preflight.py").exists()


def test_phase_order_requires_scratch_and_verified_audit_before_destroy() -> None:
    phases = _capsule()["contract"]["phase_order"]
    assert phases.index("RAW_TERMINAL_DURABLE") < phases.index("SCRATCH_POINTER_DURABLE")
    assert phases.index("SCRATCH_POINTER_DURABLE") < phases.index("INDEPENDENT_CRITIC_COMPLETE")
    assert phases.index("CRITIC_AUDIT_DURABLE") < phases.index("DURABILITY_VERIFIED")
    assert phases[-1] == "DESTROY_REQUESTED"


def test_python_sources_parse_and_production_execute_never_imports_rehearsal() -> None:
    for path in capsule_module.RUNTIME_PATHS:
        ast.parse((ROOT / path).read_text(encoding="utf-8"))
    assert "pg1_native_rehearsal" not in inspect.getsource(controller.execute)
