from __future__ import annotations

import builtins
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from infra.vast.parallax import audit_primary_interface_independent as critic
from infra.vast.parallax import pg1_execution_capsule as capsule_module
from infra.vast.parallax import pg1_science_ast_guard as science_guard
from infra.vast.parallax import primary_interface_control_job as job
from infra.vast.parallax import primary_interface_control_launch as controller
from infra.vast.parallax import primary_interface_control_overlay_stage as overlay
from infra.vast.parallax import primary_interface_control_source_gate as source_gate
from infra.vast.parallax import primary_interface_control_worker as worker
from infra.vast.parallax import training_interface_control_cell as shared_cell
from infra.vast.parallax import training_interface_control_primary_cell as primary_cell
from infra.vast.parallax.training_common import TrainingGateError


ROOT = Path(__file__).resolve().parents[4]
ATTEMPT_IDS = (
    "parallax-pg1-equal-token-v3-fresh-a",
    "parallax-pg1-equal-token-v3-future-2041-01",
    "arbitrary-later-attempt-7f3c",
)


def _capsule(attempt_run_id: str = ATTEMPT_IDS[0]) -> dict[str, Any]:
    return capsule_module.addressed(
        capsule_module.compile_contract(ROOT, attempt_run_id=attempt_run_id)
    )


def _readdress(capsule: dict[str, Any]) -> dict[str, Any]:
    return capsule_module.addressed(copy.deepcopy(capsule["contract"]))


def _fixture_receipt(
    capsule: dict[str, Any], staged_root: Path = ROOT
) -> dict[str, Any]:
    contract = capsule["contract"]
    return {
        "status": "GREEN_PARAMETERIZED_SOURCE_FIXTURE_V3",
        "scope": "PARAMETERIZED_TRACKED_SOURCE_ONLY",
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_root": str(staged_root.resolve()),
        "bundle_receipt_sha256": contract["materialization"][
            "bundle_receipt_sha256"
        ],
        "overlay_receipt_sha256": contract["materialization"][
            "overlay_receipt_sha256"
        ],
        "overlay_paths": sorted(
            row["path"]
            for row in contract["artifacts"].values()
            if row["origin"] == "exact_overlay"
        ),
        "mechanical_override_paths": sorted(contract["mechanical_overrides"]),
        "native_runtime_sha256": contract["runtime_wiring"],
        "archive_truth": "NOT_CLAIMED",
        "confirmation_items_read": 0,
        "claims_written": 0,
        "h100_authority": False,
    }


def _graph(capsule: dict[str, Any], staged_root: Path = ROOT) -> dict[str, Any]:
    return controller.capsule_preflight_graph(
        capsule,
        staged_root,
        _fixture_receipt(capsule, staged_root),
        allow_parameterized_fixture=True,
    )


def _primary_preflight(capsule: dict[str, Any]) -> dict[str, Any]:
    return primary_cell.run(
        root=ROOT,
        source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
        matrix=ROOT / "unused-preflight-matrix",
        config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
        tokenizer_preflight=ROOT / "unused-tokenizer-preflight",
        cache_root=ROOT / "unused-cache",
        task_root=ROOT / "unused-task-root",
        instance_id=0,
        output_dir=ROOT / "unused-preflight-output",
        capsule=capsule,
        preflight_only=True,
        allow_parameterized_fixture=True,
    )


@pytest.mark.parametrize("attempt_run_id", ATTEMPT_IDS)
def test_parameterized_distinct_attempts_traverse_all_real_consumers(
    attempt_run_id: str,
) -> None:
    capsule = _capsule(attempt_run_id)
    receipt = _graph(capsule)
    assert capsule["contract"]["source_identity"]["source_run_id"] == (
        capsule_module.SOURCE_RUN_ID
    )
    assert capsule["contract"]["attempt_identity"]["attempt_run_id"] == attempt_run_id
    assert attempt_run_id != capsule_module.SOURCE_RUN_ID
    assert receipt["call_trace"] == list(capsule_module.CONSUMER_ORDER)
    assert {row["consumer"] for row in receipt["receipts"]} == set(
        capsule_module.CONSUMER_ORDER
    )
    assert {row["capsule_sha256"] for row in receipt["receipts"]} == {
        capsule["content_address"]["digest"]
    }
    assert {row["source_run_id"] for row in receipt["receipts"]} == {
        capsule_module.SOURCE_RUN_ID
    }
    assert {row["attempt_run_id"] for row in receipt["receipts"]} == {
        attempt_run_id
    }
    assert receipt["remote_archive_truth"] == "NOT_CLAIMED_PARAMETERIZED_FIXTURE"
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
        assert receipt[field] == 0
    assert receipt["automatic_retry"] is False
    assert receipt["h100_authority"] is False


@pytest.mark.parametrize("plant", ("conflated", "swapped", "wrong_source"))
def test_identity_plants_fail_at_the_real_source_gate(plant: str) -> None:
    capsule = _capsule()
    contract = capsule["contract"]
    attempt_id = contract["attempt_identity"]["attempt_run_id"]
    if plant == "conflated":
        contract["source_identity"]["source_run_id"] = attempt_id
    elif plant == "swapped":
        contract["source_identity"]["source_run_id"] = attempt_id
        contract["attempt_identity"] = {
            "attempt_run_id": capsule_module.SOURCE_RUN_ID,
            "artifact_key": (
                f"parallax/results/{capsule_module.SOURCE_RUN_ID}/artifacts.tar"
            ),
            "terminal_key": (
                f"parallax/results/{capsule_module.SOURCE_RUN_ID}/terminal.json"
            ),
        }
    else:
        contract["source_identity"]["source_run_id"] = "wrong-source-run"
    with pytest.raises(capsule_module.CapsuleError):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


@pytest.mark.parametrize("plant", ("missing", "renamed", "duplicate", "ambiguous"))
def test_primary_cell_owns_exactly_one_primary_config(plant: str) -> None:
    capsule = _capsule()
    artifacts = capsule["contract"]["artifacts"]
    primary = copy.deepcopy(artifacts["primary_config"])
    if plant == "missing":
        artifacts.pop("primary_config")
    elif plant == "renamed":
        artifacts.pop("primary_config")
        artifacts["renamed_primary_config"] = primary
    elif plant == "duplicate":
        artifacts["duplicate_primary_config"] = primary
    else:
        artifacts["interface_config"] = primary
    with pytest.raises(
        capsule_module.CapsuleError, match="exactly one unambiguous primary_config"
    ):
        _primary_preflight(_readdress(capsule))


def test_primary_cell_validates_config_at_its_real_pre_import_site() -> None:
    receipt = _primary_preflight(_capsule())
    assert receipt["consumer"] == "cell"
    assert receipt["payload"]["config_label"] == "primary_config"
    assert receipt["payload"]["unique_config_candidates"] == 1
    assert receipt["payload"]["primary_config_validated_before_ml_imports"] is True


@pytest.mark.parametrize("plant", ("firewall_count", "confirmation_artifact"))
def test_confirmation_leakage_fails_at_the_real_source_gate(plant: str) -> None:
    capsule = _capsule()
    if plant == "firewall_count":
        capsule["contract"]["firewall"]["confirmation_items_read"] = 1
    else:
        capsule["contract"]["artifacts"]["confirmation_manifest"] = {
            "path": (
                "studies/lineage/cross-lineage/data/parallax_tasks_v1/"
                "manifests/items.confirmation.jsonl"
            ),
            "sha256": "0" * 64,
            "origin": "exact_overlay",
        }
    with pytest.raises(capsule_module.CapsuleError):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


def test_wrong_capsule_address_and_real_consumer_bytes_fail() -> None:
    capsule = _capsule()
    capsule["content_address"]["digest"] = "0" * 64
    with pytest.raises(capsule_module.CapsuleError, match="content address"):
        controller.capsule_preflight(capsule)

    capsule = _capsule()
    source_gate_path = str(capsule_module.CONSUMER_BINDINGS["source_gate"][1])
    capsule["contract"]["consumers"]["source_gate"]["sha256"] = "0" * 64
    capsule["contract"]["runtime_wiring"][source_gate_path] = "0" * 64
    with pytest.raises(capsule_module.CapsuleError, match="runtime bytes"):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


def test_production_staged_root_cannot_be_parameterized_locally() -> None:
    capsule = _capsule()
    with pytest.raises(capsule_module.CapsuleError, match="staged-root path drift"):
        controller.capsule_preflight_graph(
            capsule,
            ROOT,
            _fixture_receipt(capsule),
        )
    with pytest.raises(capsule_module.CapsuleError, match="staged-root path drift"):
        source_gate.capsule_preflight(capsule, ROOT)


def _projection(capsule: dict[str, Any], destination: Path) -> Path:
    paths = {
        row["path"]
        for row in capsule["contract"]["artifacts"].values()
        if "data" not in Path(row["path"]).parts
    }
    paths.update(capsule["contract"]["mechanical_overrides"])
    paths.update(capsule["contract"]["runtime_wiring"])
    for relative in sorted(paths):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((ROOT / relative).resolve())
    return destination


def test_wrong_staged_overlay_bytes_fail_at_overlay_owner(tmp_path: Path) -> None:
    capsule = _capsule()
    staged_root = _projection(capsule, tmp_path / "source")
    config = staged_root / capsule_module.PRIMARY_CONFIG_PATH
    config.unlink()
    config.write_bytes((ROOT / capsule_module.PRIMARY_CONFIG_PATH).read_bytes() + b"\n# drift\n")
    with pytest.raises(capsule_module.CapsuleError, match="wrong staged artifact"):
        overlay.capsule_preflight(
            capsule,
            staged_root,
            _fixture_receipt(capsule, staged_root),
            allow_parameterized_fixture=True,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("capsule_sha256", "0" * 64),
        ("scope", "WRONG_SCOPE"),
        ("overlay_paths", []),
        ("claims_written", 1),
    ),
)
def test_wrong_materialization_receipt_fails_at_overlay_owner(
    field: str, value: Any
) -> None:
    capsule = _capsule()
    receipt = _fixture_receipt(capsule)
    receipt[field] = value
    with pytest.raises(capsule_module.CapsuleError, match="materialization receipt"):
        overlay.capsule_preflight(
            capsule,
            ROOT,
            receipt,
            allow_parameterized_fixture=True,
        )


@pytest.mark.parametrize("wrong_id", (capsule_module.SOURCE_RUN_ID, "wrong-attempt"))
def test_critic_binds_parameterized_attempt_id_and_rejects_wrong_id(
    wrong_id: str,
) -> None:
    capsule = _capsule(ATTEMPT_IDS[1])
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    receipt = critic.capsule_preflight(
        capsule,
        expected_run_id=attempt_id,
        terminal_path=Path("/workspace/parallax/terminal.json"),
        output_path=Path("/workspace/parallax/independent-critic.json"),
    )
    assert receipt["payload"]["expected_run_id"] == attempt_id
    execution_argv = capsule["contract"]["consumers"]["critic"]["execution_argv"]
    assert "--capsule-preflight" not in execution_argv
    assert execution_argv[execution_argv.index("--expected-run-id") + 1] == attempt_id
    with pytest.raises(capsule_module.CapsuleError, match="wrong or conflated"):
        critic.capsule_preflight(
            capsule,
            expected_run_id=wrong_id,
            terminal_path=Path("/workspace/parallax/terminal.json"),
            output_path=Path("/workspace/parallax/independent-critic.json"),
        )


def test_actual_critic_cli_routes_parameterized_id_and_rejects_wrong_id(
    tmp_path: Path,
) -> None:
    capsule = _capsule(ATTEMPT_IDS[2])
    capsule_path = tmp_path / "capsule.json"
    capsule_path.write_text(json.dumps(capsule), encoding="utf-8")
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    base = [
        sys.executable,
        "-m",
        "infra.vast.parallax.audit_primary_interface_independent",
        "--capsule-preflight",
        "--capsule",
        str(capsule_path),
        "--staged-root",
        str(capsule_module.STAGED_ROOT),
        "--terminal",
        "/workspace/parallax/terminal.json",
        "--expected-run-id",
        attempt_id,
        "--output",
        "/workspace/parallax/independent-critic.json",
    ]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    good = subprocess.run(
        base,
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert good.returncode == 0, good.stderr
    assert json.loads(good.stdout)["payload"]["expected_run_id"] == attempt_id
    wrong = list(base)
    wrong[wrong.index("--expected-run-id") + 1] = "wrong-attempt"
    bad = subprocess.run(
        wrong,
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "wrong or conflated expected-run-id" in bad.stderr


def test_preflight_only_capsule_cannot_reach_normal_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capsule = _capsule()
    before_ml_modules = {
        name for name in sys.modules if name.split(".", 1)[0] in {"torch", "transformers"}
    }
    with pytest.raises(TrainingGateError, match="no science authority"):
        primary_cell.run(
            root=ROOT,
            source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
            matrix=ROOT / "unused-matrix",
            config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
            tokenizer_preflight=ROOT / "unused-tokenizer",
            cache_root=ROOT / "unused-cache",
            task_root=ROOT / "unused-task-root",
            instance_id=0,
            output_dir=ROOT / "unused-output",
            capsule=capsule,
            allow_parameterized_fixture=True,
        )
    with pytest.raises(TrainingGateError, match="no science authority"):
        shared_cell.run(
            root=ROOT,
            source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
            matrix=ROOT / "unused-matrix",
            config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
            tokenizer_preflight=ROOT / "unused-tokenizer",
            cache_root=ROOT / "unused-cache",
            task_root=ROOT / "unused-task-root",
            lineage="pg1_pi",
            instance_id=0,
            output_dir=ROOT / "unused-output",
            capsule=capsule,
            allow_parameterized_fixture=True,
        )
    with pytest.raises(worker.PrimaryInterfaceWorkerError, match="no science authority"):
        worker.run(tmp_path / "unread-worker-contract.json", capsule=capsule)

    input_contract = tmp_path / "input.json"
    input_contract.write_text(
        json.dumps({"paths": {"source_root": str(capsule_module.STAGED_ROOT)}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(job, "validate_contract", lambda *args, **kwargs: args[0])
    monkeypatch.setattr(job, "capsule_preflight", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        job.legacy,
        "run",
        lambda *args, **kwargs: pytest.fail("legacy hydration/science path was reached"),
    )
    with pytest.raises(job.PrimaryInterfaceJobError, match="no science authority"):
        job.run(
            input_contract,
            tmp_path / "unused-post.json",
            capsule=capsule,
            capsule_path=tmp_path / "capsule.json",
        )
    after_ml_modules = {
        name for name in sys.modules if name.split(".", 1)[0] in {"torch", "transformers"}
    }
    assert after_ml_modules == before_ml_modules


def test_preflight_opens_no_archive_model_data_or_confirmation_bodies_and_imports_no_ml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_open = Path.open
    original_import = builtins.__import__

    def guarded_open(path: Path, *args: Any, **kwargs: Any):
        rendered = str(path).lower()
        if (
            "/data/" in rendered
            or "confirmation" in rendered
            or rendered.endswith((".tar", ".tar.gz", ".safetensors"))
        ):
            raise AssertionError(f"forbidden preflight body read: {path}")
        return original_open(path, *args, **kwargs)

    def guarded_import(name: str, *args: Any, **kwargs: Any):
        if name.split(".", 1)[0] in {"torch", "transformers"}:
            raise AssertionError(f"forbidden preflight import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    receipt = _graph(_capsule())
    assert receipt["status"] == "GREEN_NATIVE_V3_ALL_CONSUMERS_PREFLIGHT"


def test_phase_and_execution_argv_have_no_normal_preflight_bypass() -> None:
    contract = _capsule()["contract"]
    phases = contract["phase_order"]
    preflight_phase = phases.index("ALL_NATIVE_CONSUMER_PREFLIGHTS_GREEN")
    assert preflight_phase < phases.index("PROCESSOR_HYDRATION")
    assert preflight_phase < phases.index("WEIGHT_HYDRATION")
    assert preflight_phase < phases.index("SCIENCE_STARTED")
    assert phases.index("TERMINAL_DURABLE") < phases.index("INDEPENDENT_CRITIC")
    for name in ("job", "cell", "worker", "critic"):
        argv = contract["consumers"][name]["execution_argv"]
        assert argv[argv.index("--capsule") + 1] == (
            "/run/parallax/pg1-execution-capsule.json"
        )
    for name in ("controller", "source_gate", "overlay_stage"):
        assert "--capsule-preflight" in contract["consumers"][name]["execution_argv"]


def test_scientific_ast_fixture_is_true_to_8bba643_and_current_source() -> None:
    baseline = json.loads((ROOT / science_guard.BASELINE_PATH).read_text(encoding="utf-8"))
    sources = {
        str(path): subprocess.run(
            ["git", "show", f"{science_guard.BASELINE_COMMIT}:{path}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for path in (
            science_guard.CELL_PATH,
            science_guard.PRIMARY_PATH,
            science_guard.CRITIC_PATH,
        )
    }
    assert science_guard.fingerprint_sources(sources) == baseline
    proof = science_guard.verify(ROOT, ROOT / science_guard.BASELINE_PATH)
    assert proof["status"] == "GREEN_SCIENTIFIC_AST_IDENTICAL_TO_8BBA643"
    assert proof["protected_functions"] == 19
    assert proof["protected_run_slices"] == 2
