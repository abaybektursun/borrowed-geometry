from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from infra.vast.parallax import pg1_execution_capsule as capsule_module
from infra.vast.parallax import pg1_native_cell as cell
from infra.vast.parallax import pg1_native_controller as controller
from infra.vast.parallax import pg1_native_critic as critic
from infra.vast.parallax import pg1_native_job as job
from infra.vast.parallax import pg1_native_overlay_stage as overlay
from infra.vast.parallax import pg1_native_source_gate as source_gate
from infra.vast.parallax import pg1_native_worker as worker
from infra.vast.parallax import pg1_science_ast_guard as science_guard
from infra.vast.parallax.pg1_execution_capsule import CapsuleError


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


def _readdress(capsule: dict[str, Any]) -> dict[str, Any]:
    return capsule_module.addressed(copy.deepcopy(capsule["contract"]))


def _authorization(capsule: dict[str, Any]) -> dict[str, Any]:
    contract = {
        "authorization_id": "SOURCE_TEST_FAKE_AUTHORITY_ONLY",
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "scope": "PG1_NATIVE_ONE_SHOT_EXECUTION",
        "one_shot": True,
        "h100_authority": True,
    }
    return {
        "schema_version": 1,
        "status": capsule_module.AUTHORIZATION_STATUS,
        "content_address": {
            "algorithm": "sha256",
            "digest": capsule_module.content_sha256(contract),
        },
        "contract": contract,
    }


def _authorization_receipt(
    capsule: dict[str, Any], authorization: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema": capsule_module.AUTHORIZATION_RECEIPT_SCHEMA,
        "status": "CONSUMED_EXACTLY_ONCE",
        "authorization_sha256": authorization["content_address"]["digest"],
        "capsule_sha256": capsule["content_address"]["digest"],
        "source_run_id": capsule["contract"]["source_identity"]["source_run_id"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "one_shot_consumed": True,
        "h100_authority": True,
    }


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


def _cell_preflight(capsule: dict[str, Any]) -> dict[str, Any]:
    return cell.capsule_preflight(
        capsule,
        root=ROOT,
        source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
        config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
        allow_parameterized_fixture=True,
    )


@pytest.mark.parametrize("attempt_run_id", ATTEMPT_IDS)
def test_distinct_parameterized_attempts_traverse_seven_native_owners(
    attempt_run_id: str,
) -> None:
    capsule = _capsule(attempt_run_id)
    result = _graph(capsule)
    assert result["call_trace"] == list(capsule_module.CONSUMER_ORDER)
    assert capsule["contract"]["source_identity"]["source_run_id"] != attempt_run_id
    assert {row["capsule_sha256"] for row in result["receipts"]} == {
        capsule["content_address"]["digest"]
    }
    assert {row["attempt_run_id"] for row in result["receipts"]} == {attempt_run_id}
    assert result["remote_archive_truth"] == "NOT_CLAIMED_PARAMETERIZED_FIXTURE"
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
    assert result["automatic_retry"] is False
    assert result["h100_authority"] is False


def test_every_legacy_hash_bound_module_is_exactly_restored_to_8bba643() -> None:
    for relative in LEGACY_RESTORED:
        baseline = subprocess.run(
            ["git", "show", f"8bba643:{relative}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        assert (ROOT / relative).read_bytes() == baseline


@pytest.mark.parametrize("plant", ("conflated", "swapped", "wrong_source"))
def test_identity_plants_fail_at_native_source_owner(plant: str) -> None:
    capsule = _capsule()
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    if plant == "conflated":
        capsule["contract"]["source_identity"]["source_run_id"] = attempt_id
    elif plant == "swapped":
        capsule["contract"]["source_identity"]["source_run_id"] = attempt_id
        capsule["contract"]["attempt_identity"]["attempt_run_id"] = (
            capsule_module.SOURCE_RUN_ID
        )
    else:
        capsule["contract"]["source_identity"]["source_run_id"] = "wrong-source"
    with pytest.raises(CapsuleError):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


@pytest.mark.parametrize("plant", ("missing", "renamed", "duplicate", "ambiguous"))
def test_native_cell_owns_exactly_one_primary_config(plant: str) -> None:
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
    with pytest.raises(CapsuleError, match="exactly one unambiguous primary_config"):
        _cell_preflight(_readdress(capsule))


def test_native_cell_validates_primary_config_before_ml_imports() -> None:
    receipt = _cell_preflight(_capsule())
    assert receipt["consumer"] == "cell"
    assert receipt["payload"]["unique_config_candidates"] == 1
    assert receipt["payload"]["primary_config_validated_before_ml_imports"] is True


@pytest.mark.parametrize("plant", ("firewall", "confirmation_artifact"))
def test_confirmation_leakage_fails_at_native_source_owner(plant: str) -> None:
    capsule = _capsule()
    if plant == "firewall":
        capsule["contract"]["firewall"]["confirmation_items_read"] = 1
    else:
        capsule["contract"]["artifacts"]["confirmation_manifest"] = {
            "path": "studies/lineage/cross-lineage/data/items.confirmation.jsonl",
            "sha256": "0" * 64,
            "origin": "exact_overlay",
        }
    with pytest.raises(CapsuleError):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


def test_wrong_capsule_and_native_consumer_bytes_fail() -> None:
    capsule = _capsule()
    capsule["content_address"]["digest"] = "0" * 64
    with pytest.raises(CapsuleError, match="content address"):
        controller.capsule_preflight(capsule)
    capsule = _capsule()
    path = str(capsule_module.NATIVE_BINDINGS[1][2])
    capsule["contract"]["runtime_wiring"][path] = "0" * 64
    capsule["contract"]["consumers"]["source_gate"]["sha256"] = "0" * 64
    with pytest.raises(CapsuleError, match="runtime source"):
        source_gate.capsule_preflight(
            _readdress(capsule), ROOT, allow_parameterized_fixture=True
        )


def test_production_staged_root_rejects_local_parameterization() -> None:
    capsule = _capsule()
    with pytest.raises(CapsuleError, match="staged-root path drift"):
        controller.capsule_preflight_graph(capsule, ROOT, _fixture_receipt(capsule))
    with pytest.raises(CapsuleError, match="staged-root path drift"):
        source_gate.capsule_preflight(capsule, ROOT)


def _projection(capsule: dict[str, Any], destination: Path) -> Path:
    paths = {
        row["path"]
        for row in capsule["contract"]["artifacts"].values()
        if "data" not in Path(row["path"]).parts
    }
    paths.update(capsule["contract"]["runtime_wiring"])
    for relative in sorted(paths):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((ROOT / relative).resolve())
    return destination


def test_wrong_staged_bytes_fail_at_native_overlay_owner(tmp_path: Path) -> None:
    capsule = _capsule()
    staged = _projection(capsule, tmp_path / "source")
    config = staged / capsule_module.PRIMARY_CONFIG_PATH
    config.unlink()
    config.write_bytes((ROOT / capsule_module.PRIMARY_CONFIG_PATH).read_bytes() + b"\n# drift\n")
    with pytest.raises(CapsuleError, match="staged artifact"):
        overlay.capsule_preflight(
            capsule,
            staged,
            _fixture_receipt(capsule, staged),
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
def test_wrong_materialization_receipt_fails_at_native_overlay_owner(
    field: str, value: Any
) -> None:
    capsule = _capsule()
    receipt = _fixture_receipt(capsule)
    receipt[field] = value
    with pytest.raises(CapsuleError, match="materialization receipt"):
        overlay.capsule_preflight(
            capsule, ROOT, receipt, allow_parameterized_fixture=True
        )


@pytest.mark.parametrize("wrong_id", (capsule_module.SOURCE_RUN_ID, "wrong-attempt"))
def test_native_critic_binds_attempt_id_and_rejects_wrong_id(wrong_id: str) -> None:
    capsule = _capsule(ATTEMPT_IDS[1])
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    receipt = critic.capsule_preflight(
        capsule,
        expected_run_id=attempt_id,
        terminal_path=Path("/workspace/parallax/terminal.json"),
        output_path=Path("/workspace/parallax/independent-critic.json"),
    )
    assert receipt["payload"]["expected_run_id"] == attempt_id
    argv = capsule["contract"]["consumers"]["critic"]["execution_argv"]
    assert argv[argv.index("--expected-run-id") + 1] == attempt_id
    assert "--authorization" in argv and "--authorization-receipt" in argv
    with pytest.raises(CapsuleError, match="wrong or conflated"):
        critic.capsule_preflight(
            capsule,
            expected_run_id=wrong_id,
            terminal_path=Path("/workspace/parallax/terminal.json"),
            output_path=Path("/workspace/parallax/independent-critic.json"),
        )


def test_actual_native_critic_cli_routes_attempt_id(tmp_path: Path) -> None:
    capsule = _capsule(ATTEMPT_IDS[2])
    capsule_path = tmp_path / "capsule.json"
    capsule_path.write_text(json.dumps(capsule), encoding="utf-8")
    attempt_id = capsule["contract"]["attempt_identity"]["attempt_run_id"]
    command = [
        sys.executable,
        "-m",
        "infra.vast.parallax.pg1_native_critic",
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
        command, cwd=ROOT, env=environment, check=False, capture_output=True, text=True
    )
    assert good.returncode == 0, good.stderr
    assert json.loads(good.stdout)["payload"]["expected_run_id"] == attempt_id
    command[command.index("--expected-run-id") + 1] = "wrong-attempt"
    bad = subprocess.run(
        command, cwd=ROOT, env=environment, check=False, capture_output=True, text=True
    )
    assert bad.returncode != 0
    assert "wrong or conflated expected-run-id" in bad.stderr


@pytest.mark.parametrize(
    "plant", ("missing", "false", "wrong_capsule", "wrong_attempt", "wrong_address")
)
def test_invalid_authority_stops_controller_before_any_execution(
    plant: str, tmp_path: Path
) -> None:
    capsule = _capsule()
    authorization: Any = _authorization(capsule)
    if plant == "missing":
        authorization = None
    elif plant == "false":
        authorization["contract"]["h100_authority"] = False
        authorization["content_address"]["digest"] = capsule_module.content_sha256(
            authorization["contract"]
        )
    elif plant == "wrong_capsule":
        authorization["contract"]["capsule_sha256"] = "0" * 64
        authorization["content_address"]["digest"] = capsule_module.content_sha256(
            authorization["contract"]
        )
    elif plant == "wrong_attempt":
        authorization["contract"]["attempt_run_id"] = "wrong-attempt"
        authorization["content_address"]["digest"] = capsule_module.content_sha256(
            authorization["contract"]
        )
    else:
        authorization["content_address"]["digest"] = "0" * 64
    calls: list[str] = []

    def forbidden(**_kwargs: Any) -> dict[str, Any]:
        calls.append("FORBIDDEN")
        raise AssertionError("execution callback reached with invalid authority")

    with pytest.raises(CapsuleError):
        controller.execute(
            capsule=capsule,
            authorization=authorization,
            staged_root=ROOT,
            materialization_receipt=_fixture_receipt(capsule),
            source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
            matrix=ROOT / "unused-matrix",
            config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
            tokenizer_preflight=ROOT / "unused-tokenizer",
            cache_root=ROOT / "unused-cache",
            task_root=ROOT / "unused-tasks",
            lineage="pg1_pi",
            lineage_policy={"role": "unused", "entity_role": "fused"},
            instance_id=0,
            output_dir=tmp_path / "output",
            raw_terminal_path=tmp_path / "terminal.json",
            critic_output_path=tmp_path / "critic.json",
            consume_authorization=forbidden,
            run_job=forbidden,
            run_cell=forbidden,
            durable_sink=forbidden,
            verify_durability=forbidden,
            run_critic=forbidden,
            request_destroy=forbidden,
            allow_parameterized_fixture=True,
        )
    assert calls == []


def _durability_receipt(
    *,
    capsule: dict[str, Any],
    kind: str,
    object_key: str,
    expected_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": "pg1-native-durability-receipt/v1",
        "status": "DURABLE_RECEIPT_RETURNED",
        "kind": kind,
        "capsule_sha256": capsule["content_address"]["digest"],
        "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        "object_key": object_key,
        "source_sha256": expected_sha256,
        "version_id": f"source-test-{kind}-version",
    }


def test_planted_valid_authority_reaches_native_path_and_destroy_is_last(
    tmp_path: Path,
) -> None:
    capsule = _capsule()
    authorization = _authorization(capsule)
    auth_receipt = _authorization_receipt(capsule, authorization)
    calls: list[str] = []

    def consume_authorization(**_kwargs: Any) -> dict[str, Any]:
        calls.append("consume_authorization")
        return auth_receipt

    def fake_cell(**kwargs: Any) -> dict[str, Any]:
        calls.append("cell")
        assert kwargs["lineage_policy"] == {
            "role": "primary_within_lineage_discovery_independent_of_supporting_pg2",
            "entity_role": "fused",
        }
        control = {
            "status": "GREEN_MECHANICAL_PRIMARY_INTERFACE_EXECUTION",
            "label": "PRIMARY_PG1_INTERFACE_DISCOVERY_NOT_PROMOTION_ELIGIBLE",
            "lineage": "pg1_pi",
            "supporting_pg2_dependency": "none_within_lineage",
            "paired_or_shared_range_claim": False,
            "promotion_eligible": False,
            "confirmation_items_read": 0,
        }
        kwargs["output_dir"].mkdir(parents=True)
        (kwargs["output_dir"] / "interface-control.json").write_text(
            json.dumps(control), encoding="utf-8"
        )
        return control

    def durable_sink(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"{kwargs['kind']}_upload")
        return _durability_receipt(
            capsule=capsule,
            kind=kwargs["kind"],
            object_key=kwargs["object_key"],
            expected_sha256=kwargs["expected_sha256"],
        )

    def verify_durability(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"{kwargs['kind']}_verify")
        return {
            "schema": "pg1-native-durability-verification/v1",
            "status": "VERIFIED_DURABLE",
            "kind": kwargs["kind"],
            "receipt_sha256": capsule_module.content_sha256(kwargs["receipt"]),
        }

    def run_critic(**kwargs: Any) -> dict[str, Any]:
        calls.append("critic")
        result = {
            "status": "GREEN_INDEPENDENT_EXACT",
            "run_id": kwargs["expected_run_id"],
        }
        kwargs["output_path"].write_text(json.dumps(result), encoding="utf-8")
        return result

    def request_destroy(**_kwargs: Any) -> dict[str, Any]:
        calls.append("destroy")
        return {
            "status": "DESTROY_REQUEST_ACCEPTED_AFTER_DURABILITY",
            "capsule_sha256": capsule["content_address"]["digest"],
            "attempt_run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"],
        }

    result = controller.execute(
        capsule=capsule,
        authorization=authorization,
        staged_root=ROOT,
        materialization_receipt=_fixture_receipt(capsule),
        source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
        matrix=ROOT / "unused-matrix",
        config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
        tokenizer_preflight=ROOT / "unused-tokenizer",
        cache_root=ROOT / "unused-cache",
        task_root=ROOT / "unused-tasks",
        lineage="pg1_pi",
        lineage_policy={
            "role": "primary_within_lineage_discovery_independent_of_supporting_pg2",
            "entity_role": "fused",
        },
        instance_id=0,
        output_dir=tmp_path / "output",
        raw_terminal_path=tmp_path / "terminal.json",
        critic_output_path=tmp_path / "critic.json",
        consume_authorization=consume_authorization,
        run_job=job.execute,
        run_cell=fake_cell,
        durable_sink=durable_sink,
        verify_durability=verify_durability,
        run_critic=run_critic,
        request_destroy=request_destroy,
        allow_parameterized_fixture=True,
    )
    assert calls == [
        "consume_authorization",
        "cell",
        "raw_terminal_upload",
        "raw_terminal_verify",
        "critic",
        "critic_audit_upload",
        "critic_audit_verify",
        "destroy",
    ]
    assert result["trace"][-7:] == [
        "RAW_TERMINAL_DURABLE",
        "RAW_TERMINAL_DURABILITY_VERIFIED",
        "INDEPENDENT_CRITIC_COMPLETE",
        "CRITIC_AUDIT_DURABLE",
        "CRITIC_AUDIT_DURABILITY_VERIFIED",
        "DURABILITY_VERIFIED",
        "DESTROY_REQUESTED",
    ]


@pytest.mark.parametrize(
    "failure", ("terminal_upload", "critic_execution", "audit_upload", "verification")
)
def test_destroy_unreachable_on_each_durability_failure(
    failure: str, tmp_path: Path
) -> None:
    capsule = _capsule()
    authorization = _authorization(capsule)
    receipt = _authorization_receipt(capsule, authorization)
    terminal = tmp_path / "terminal.json"
    terminal.write_text(
        json.dumps(
            {"run_id": capsule["contract"]["attempt_identity"]["attempt_run_id"]}
        ),
        encoding="utf-8",
    )
    critic_path = tmp_path / "critic.json"
    calls: list[str] = []

    def durable_sink(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"{kwargs['kind']}_upload")
        if failure == "terminal_upload" and kwargs["kind"] == "raw_terminal":
            raise RuntimeError("planted terminal upload failure")
        if failure == "audit_upload" and kwargs["kind"] == "critic_audit":
            raise RuntimeError("planted audit upload failure")
        return _durability_receipt(
            capsule=capsule,
            kind=kwargs["kind"],
            object_key=kwargs["object_key"],
            expected_sha256=kwargs["expected_sha256"],
        )

    def verify_durability(**kwargs: Any) -> dict[str, Any]:
        calls.append(f"{kwargs['kind']}_verify")
        if failure == "verification" and kwargs["kind"] == "critic_audit":
            return {"status": "PLANTED_NOT_DURABLE"}
        return {
            "schema": "pg1-native-durability-verification/v1",
            "status": "VERIFIED_DURABLE",
            "kind": kwargs["kind"],
            "receipt_sha256": capsule_module.content_sha256(kwargs["receipt"]),
        }

    def run_critic(**kwargs: Any) -> dict[str, Any]:
        calls.append("critic")
        if failure == "critic_execution":
            raise RuntimeError("planted critic failure")
        result = {
            "status": "GREEN_INDEPENDENT_EXACT",
            "run_id": kwargs["expected_run_id"],
        }
        kwargs["output_path"].write_text(json.dumps(result), encoding="utf-8")
        return result

    def destroy(**_kwargs: Any) -> dict[str, Any]:
        calls.append("DESTROY_FORBIDDEN")
        raise AssertionError("destroy reached after failure")

    with pytest.raises((RuntimeError, CapsuleError)):
        worker.finalize_attempt(
            capsule=capsule,
            authorization=authorization,
            authorization_receipt=receipt,
            raw_terminal_path=terminal,
            critic_output_path=critic_path,
            durable_sink=durable_sink,
            verify_durability=verify_durability,
            run_critic=run_critic,
            request_destroy=destroy,
        )
    assert "DESTROY_FORBIDDEN" not in calls
    assert terminal.is_file()
    if failure in {"audit_upload", "verification"}:
        assert critic_path.is_file()


def test_wrong_consumption_receipt_stops_before_job(tmp_path: Path) -> None:
    capsule = _capsule()
    authorization = _authorization(capsule)
    calls: list[str] = []

    def wrong_receipt(**_kwargs: Any) -> dict[str, Any]:
        calls.append("consume")
        return {"status": "REUSED_OR_WRONG"}

    def forbidden(**_kwargs: Any) -> dict[str, Any]:
        calls.append("FORBIDDEN")
        raise AssertionError

    with pytest.raises(CapsuleError, match="one-shot authorization receipt"):
        controller.execute(
            capsule=capsule,
            authorization=authorization,
            staged_root=ROOT,
            materialization_receipt=_fixture_receipt(capsule),
            source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
            matrix=ROOT / "unused",
            config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
            tokenizer_preflight=ROOT / "unused",
            cache_root=ROOT / "unused",
            task_root=ROOT / "unused",
            lineage="pg1_pi",
            lineage_policy={"role": "unused", "entity_role": "fused"},
            instance_id=0,
            output_dir=tmp_path / "output",
            raw_terminal_path=tmp_path / "terminal.json",
            critic_output_path=tmp_path / "critic.json",
            consume_authorization=wrong_receipt,
            run_job=forbidden,
            run_cell=forbidden,
            durable_sink=forbidden,
            verify_durability=forbidden,
            run_critic=forbidden,
            request_destroy=forbidden,
            allow_parameterized_fixture=True,
        )
    assert calls == ["consume"]


def test_capsule_alone_cannot_bypass_native_job_cell_or_worker(tmp_path: Path) -> None:
    capsule = _capsule()
    before = {
        name for name in sys.modules if name.split(".", 1)[0] in {"torch", "transformers"}
    }
    with pytest.raises(CapsuleError, match="separate one-shot authorization"):
        cell.run(
            capsule=capsule,
            authorization=None,
            authorization_receipt=None,
            root=ROOT,
            source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
            matrix=ROOT / "unused",
            config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
            tokenizer_preflight=ROOT / "unused",
            cache_root=ROOT / "unused",
            task_root=ROOT / "unused",
            lineage="pg1_pi",
            lineage_policy={"role": "unused", "entity_role": "fused"},
            instance_id=0,
            output_dir=tmp_path / "output",
            allow_parameterized_fixture=True,
        )
    with pytest.raises(CapsuleError):
        job.execute(
            capsule=capsule,
            authorization=None,
            authorization_receipt=None,
            root=ROOT,
            source_contract=ROOT / capsule_module.SOURCE_CONTRACT_PATH,
            matrix=ROOT / "unused",
            config_path=ROOT / capsule_module.PRIMARY_CONFIG_PATH,
            tokenizer_preflight=ROOT / "unused",
            cache_root=ROOT / "unused",
            task_root=ROOT / "unused",
            lineage="pg1_pi",
            lineage_policy={"role": "unused", "entity_role": "fused"},
            instance_id=0,
            output_dir=tmp_path / "output",
            raw_terminal_path=tmp_path / "terminal.json",
            run_cell=lambda **_kwargs: pytest.fail("cell reached"),
        )
    with pytest.raises(CapsuleError):
        worker.finalize_attempt(
            capsule=capsule,
            authorization=None,
            authorization_receipt=None,
            raw_terminal_path=tmp_path / "absent.json",
            critic_output_path=tmp_path / "critic.json",
            durable_sink=lambda **_kwargs: pytest.fail("sink reached"),
            verify_durability=lambda **_kwargs: pytest.fail("verify reached"),
            run_critic=lambda **_kwargs: pytest.fail("critic reached"),
            request_destroy=lambda **_kwargs: pytest.fail("destroy reached"),
        )
    after = {
        name for name in sys.modules if name.split(".", 1)[0] in {"torch", "transformers"}
    }
    assert after == before


def test_native_modules_have_immutable_explicit_architecture() -> None:
    paths = [ROOT / path for path in capsule_module.RUNTIME_PATHS]
    native_paths = [path for path in paths if "pg1_native" in path.name]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in native_paths)
    forbidden = (
        "_patched_legacy",
        "legacy_compatible_source_contract",
        "monkeypatch",
        "setattr(",
        "global ",
        ".ALLOWED",
        "import boto3",
        "import vastai",
    )
    assert all(token not in combined for token in forbidden)
    for path in native_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mutable_assignments = [
            node
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(getattr(node, "value", None), (ast.Dict, ast.List, ast.Set))
        ]
        assert mutable_assignments == [], path
    assert not (ROOT / "infra/vast/parallax/pg1_execution_capsule_preflight.py").exists()
    capsule = _capsule()
    for name, module, _ in capsule_module.NATIVE_BINDINGS:
        callable_name = dict(capsule_module.EXECUTION_CALLABLES)[name]
        assert capsule["contract"]["consumers"][name]["execution_callable"] == (
            f"{module}:{callable_name}"
        )


def test_preflight_reads_no_archive_model_data_confirmation_or_ml(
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
    assert _graph(_capsule())["status"] == "GREEN_NATIVE_V3_ALL_CONSUMERS_PREFLIGHT"


def test_phase_order_separates_authority_and_places_destroy_last() -> None:
    phases = _capsule()["contract"]["phase_order"]
    assert phases.index("ALL_NATIVE_CONSUMER_PREFLIGHTS_GREEN") < phases.index(
        "ONE_SHOT_EXECUTION_AUTHORIZATION_CONSUMED"
    )
    assert phases.index("ONE_SHOT_EXECUTION_AUTHORIZATION_CONSUMED") < phases.index(
        "PROCESSOR_HYDRATION"
    )
    assert phases.index("RAW_TERMINAL_DURABLE") < phases.index(
        "INDEPENDENT_CRITIC_COMPLETE"
    )
    assert phases.index("CRITIC_AUDIT_DURABLE") < phases.index("DURABILITY_VERIFIED")
    assert phases[-1] == "DESTROY_REQUESTED"


def test_scientific_ast_and_native_call_trace_match_8bba643() -> None:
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
    native = proof["native_equivalence"]
    assert proof["status"] == "GREEN_SCIENTIFIC_AST_IDENTICAL_TO_8BBA643"
    assert native["scientific_slice_sha256"] == baseline["files"][
        str(science_guard.CELL_PATH)
    ]["protected_slices"]["run_from_lineage_rows"]
    assert native["worker_call_trace"][-1] == "request_destroy"
