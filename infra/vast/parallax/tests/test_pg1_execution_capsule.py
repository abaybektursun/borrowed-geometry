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
from infra.vast.parallax import pg1_native_cell as cell
from infra.vast.parallax import pg1_native_controller as controller
from infra.vast.parallax import pg1_native_critic as critic
from infra.vast.parallax import pg1_native_job as job
from infra.vast.parallax import pg1_native_overlay_stage as overlay
from infra.vast.parallax import pg1_native_source_gate as source_gate
from infra.vast.parallax import pg1_native_worker as worker
from infra.vast.parallax import pg1_science_ast_guard as science_guard
from infra.vast.parallax.pg1_execution_capsule import CapsuleError
from infra.vast.parallax.pg1_native_authority import ProductionAuthorizationStore
from infra.vast.parallax.pg1_native_rehearsal import DeterministicAuthorizationStore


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


def _mechanical_command(capsule: dict[str, Any], capsule_path: Path, root: Path, failure: str) -> list[str]:
    argv = capsule["contract"]["entrypoints"]["mechanical_rehearsal_argv"]
    replacements = {
        str(capsule_module.CAPSULE_RUNTIME_PATH): str(capsule_path),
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
    _write_capsule(capsule, capsule_path)
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        _mechanical_command(capsule, capsule_path, rehearsal_root, failure),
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
        assert argv[:3] == ["python3", "-m", module]
        assert "--capsule" in argv
        assert consumers[name]["execution_callable"].startswith(f"{module}:")
    assert "--execute" in consumers["controller"]["execution_argv"]
    assert "--execute" in consumers["job"]["execution_argv"]
    assert "--execute" in consumers["cell"]["execution_argv"]
    assert "--execute" in consumers["worker"]["execution_argv"]
    assert "--execute" in consumers["critic"]["execution_argv"]
    assert consumers["source_gate"]["execution_argv"] == consumers["source_gate"]["preflight_argv"]
    assert consumers["overlay_stage"]["execution_argv"] == consumers["overlay_stage"]["preflight_argv"]
    controller_source = inspect.getsource(controller.execute)
    for fixed_call in (
        "ProductionAuthorizationStore",
        "ProductionBackend",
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
    authorization = ProductionAuthorizationStore.build_authorization(
        capsule, authorization_id="operator-issued-73", instance_id=730001
    )
    issue = ProductionAuthorizationStore.issue_command(capsule, tmp_path / "body")
    consume = ProductionAuthorizationStore.consume_command(
        capsule, authorization, tmp_path / "marker"
    )
    load = ProductionAuthorizationStore.load_command(capsule, tmp_path / "target")
    owner = ProductionAuthorizationStore.owner_consume_command(
        capsule, authorization, "critic", tmp_path / "owner-marker"
    )
    verify = ProductionAuthorizationStore.verify_consume_command(
        ProductionAuthorizationStore.consumed_key(capsule, authorization), "version-7"
    )
    for command in (issue, consume, load, owner, verify):
        assert command[:4] == ["s3api", command[1], "--bucket", capsule_module.AUTHORIZATION_BUCKET]
        assert capsule_module.AUTHORIZATION_PREFIX in command[command.index("--key") + 1]
        assert command[command.index("--expected-bucket-owner") + 1] == capsule_module.EXPECTED_BUCKET_OWNER
    assert issue[-2:] == ["--if-none-match", "*"]
    assert consume[-2:] == ["--if-none-match", "*"]
    assert "--if-none-match" not in load
    assert owner[-2:] == ["--if-none-match", "*"]
    assert "--if-none-match" not in verify
    assert authorization["contract"]["issuer"] == capsule_module.PRODUCTION_AUTHORIZATION_ISSUER
    assert authorization["contract"]["store_uri"].startswith("s3://")


def test_production_backend_commands_are_fixed_s3_stop_and_destroy() -> None:
    capsule = _capsule()
    backend = backend_module.ProductionBackend(capsule=capsule, instance_id=771991)
    upload = backend.upload_command(Path("/workspace/parallax/terminal.json"), capsule["contract"]["attempt_identity"]["terminal_key"])
    verify = backend.verify_command(capsule["contract"]["attempt_identity"]["terminal_key"], "version-7")
    assert upload[:5] == ["aws", "s3api", "put-object", "--bucket", capsule_module.AUTHORIZATION_BUCKET]
    assert verify[:5] == ["aws", "s3api", "head-object", "--bucket", capsule_module.AUTHORIZATION_BUCKET]
    assert backend.stop_command() == ["vastai", "stop", "instance", "771991", "--raw"]
    assert backend.destroy_command() == ["vastai", "destroy", "instance", "771991", "--raw"]


def test_deterministic_authorization_rejects_second_consume(tmp_path: Path) -> None:
    capsule = _capsule()
    store = DeterministicAuthorizationStore(tmp_path / "authority")
    authorization = store.issue(capsule)
    receipt = store.consume(capsule, authorization)
    assert receipt["status"] == "CONSUMED_EXACTLY_ONCE"
    with pytest.raises(FileExistsError):
        store.consume(capsule, authorization)


def test_deterministic_authorization_atomic_race_has_exactly_one_winner(tmp_path: Path) -> None:
    capsule = _capsule(ATTEMPT_IDS[1])
    store = DeterministicAuthorizationStore(tmp_path / "authority")
    authorization = store.issue(capsule)

    def consume() -> str:
        try:
            store.consume(capsule, authorization)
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
    store = DeterministicAuthorizationStore(tmp_path / field)
    authorization = store.issue(capsule)
    authorization["contract"][field] = value
    authorization["content_address"]["digest"] = capsule_module.content_sha256(
        authorization["contract"]
    )
    with pytest.raises(CapsuleError):
        capsule_module.validate_execution_authorization(authorization, capsule)


@pytest.mark.parametrize("attempt_id", ATTEMPT_IDS)
def test_declared_mechanical_argv_runs_end_to_end_without_cloud_or_ml(
    attempt_id: str, tmp_path: Path
) -> None:
    completed, root, _capsule_value = _run_mechanical(tmp_path, attempt_id=attempt_id)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["owner_trace"] == list(capsule_module.CONSUMER_ORDER)
    assert result["attempt_run_id"] == attempt_id
    for field in (
        "external_commands", "archive_body_reads", "model_body_reads",
        "data_body_reads", "confirmation_items_read", "ml_imports",
        "h100_instances_created",
    ):
        assert result[field] == 0
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    assert events[-1] == "destroy_instance_after_verified_durability"


@pytest.mark.parametrize(
    "failure", ("terminal_upload", "critic_execution", "audit_upload", "verification")
)
def test_each_lifecycle_failure_stops_and_preserves_without_destroy(
    failure: str, tmp_path: Path
) -> None:
    completed, root, _capsule_value = _run_mechanical(
        tmp_path, attempt_id=f"failure-{failure}-91", failure=failure
    )
    assert completed.returncode != 0
    result = json.loads((root / "rehearsal-result.json").read_text())
    assert result["status"] == "FAILED_STOPPED_SCRATCH_PRESERVED"
    assert result["stop_invoked"] is True
    assert result["destroy_invoked"] is False
    assert result["scratch_preserved"] is True
    assert result["external_commands"] == result["h100_instances_created"] == 0
    assert (root / "scratch" / "terminal.json").is_file()
    assert (root / "scratch" / "scratch-pointer.json").is_file()
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    assert events[-1] == "stop_instance_preserve_scratch"
    assert "destroy_instance_after_verified_durability" not in events


def test_success_order_is_terminal_and_scratch_then_critic_audit_then_destroy(tmp_path: Path) -> None:
    completed, root, _capsule_value = _run_mechanical(
        tmp_path, attempt_id="ordering-proof-009"
    )
    assert completed.returncode == 0, completed.stderr
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    required = (
        "raw_terminal_durable", "raw_terminal_verified",
        "scratch_pointer_durable", "scratch_pointer_verified",
        "critic_execution_started", "independent_critic_complete",
        "critic_audit_durable", "critic_audit_verified",
        "destroy_instance_after_verified_durability",
    )
    assert [events.index(event) for event in required] == sorted(events.index(event) for event in required)
    assert "stop_instance_preserve_scratch" not in events


def test_capsule_alone_cannot_reach_native_job_cell_worker_or_critic() -> None:
    capsule = _capsule()
    for function in (job.execute, cell.run, worker.finalize_attempt, critic.run):
        with pytest.raises((CapsuleError, TypeError, AttributeError)):
            function(capsule=capsule, authorization=None, authorization_receipt=None)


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
        "stop_preserve_scratch", "finalize_attempt",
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
