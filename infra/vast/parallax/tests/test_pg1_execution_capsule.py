from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from infra.vast.parallax import pg1_execution_capsule as capsule_module
from infra.vast.parallax import pg1_execution_capsule_preflight as preflight_module


ROOT = Path(__file__).resolve().parents[4]


def _capsule() -> dict:
    return capsule_module.addressed(capsule_module.compile_contract(ROOT))


def _readdress(capsule: dict) -> dict:
    return capsule_module.addressed(copy.deepcopy(capsule["contract"]))


def _must_reject_exact_rehearsal(capsule: dict, tmp_path: Path) -> None:
    with pytest.raises(capsule_module.CapsuleError):
        preflight_module.rehearse_exact_staged_layout(capsule, ROOT, tmp_path / "layout")


def test_exact_capsule_replays_all_consumers_before_any_authority(tmp_path: Path) -> None:
    capsule = _capsule()
    receipt = preflight_module.rehearse_exact_staged_layout(
        capsule, ROOT, tmp_path / "layout"
    )
    contract = capsule["contract"]
    assert contract["source_identity"]["source_run_id"] == capsule_module.SOURCE_RUN_ID
    assert contract["attempt_identity"]["attempt_run_id"] == capsule_module.ATTEMPT_RUN_ID
    assert contract["source_identity"]["source_run_id"] != contract["attempt_identity"][
        "attempt_run_id"
    ]
    assert receipt["status"] == "GREEN_EXACT_STAGED_LAYOUT_ALL_CONSUMERS"
    payload = receipt["receipt"]
    assert receipt["content_address"]["algorithm"] == "sha256"
    assert receipt["content_address"]["digest"] == capsule_module.content_sha256(payload)
    assert payload["consumer_order"] == list(capsule_module.CONSUMERS)
    assert [row["consumer"] for row in payload["consumers"]] == list(
        capsule_module.CONSUMERS
    )
    assert {row["capsule_sha256"] for row in payload["consumers"]} == {
        capsule["content_address"]["digest"]
    }
    assert payload["body_access"] == {
        "model_body_reads": 0,
        "data_body_reads": 0,
        "source_bundle_body_reads": 0,
        "confirmation_items_read": 0,
        "model_loads": 0,
    }
    assert payload["execution"] == {
        "gpu_operations": 0,
        "science_operations": 0,
        "cloud_calls": 0,
        "market_queries": 0,
        "instances_created": 0,
        "volumes_created": 0,
        "claims_written": 0,
        "paid_authority": False,
        "h100_authority": False,
    }
    assert contract["phase_order"].index("ALL_CONSUMER_PREFLIGHTS_GREEN") < contract[
        "phase_order"
    ].index("PROCESSOR_HYDRATION")
    assert contract["phase_order"].index("ALL_CONSUMER_PREFLIGHTS_GREEN") < contract[
        "phase_order"
    ].index("WEIGHT_HYDRATION")


def test_historical_primary_config_interface_config_failure_is_pre_h100(
    tmp_path: Path,
) -> None:
    planted = _capsule()
    artifacts = planted["contract"]["artifacts"]
    artifacts["interface_config"] = artifacts.pop("primary_config")
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


def test_historical_source_attempt_global_identity_failure_is_pre_h100(
    tmp_path: Path,
) -> None:
    planted = _capsule()
    planted["contract"]["source_identity"]["source_run_id"] = capsule_module.ATTEMPT_RUN_ID
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


def test_fresh_source_attempt_mismatch_is_pre_h100(tmp_path: Path) -> None:
    planted = _capsule()
    planted["contract"]["attempt_identity"]["attempt_run_id"] = "fresh-unbound-attempt"
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


@pytest.mark.parametrize("operation", ["missing", "extra"])
def test_missing_or_extra_artifact_label_is_pre_h100(
    operation: str, tmp_path: Path
) -> None:
    planted = _capsule()
    if operation == "missing":
        planted["contract"]["artifacts"].pop("primary_config")
    else:
        planted["contract"]["artifacts"]["undeclared_config"] = copy.deepcopy(
            planted["contract"]["artifacts"]["primary_config"]
        )
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


def test_staged_file_path_drift_is_rejected_by_actual_consumer_cli(tmp_path: Path) -> None:
    capsule = _capsule()
    rendered = capsule_module.render_staged_layout(capsule, ROOT, tmp_path / "layout")
    staged_root = Path(rendered["staged_root"])
    source = staged_root / capsule["contract"]["artifacts"]["primary_config"]["path"]
    source.rename(source.with_suffix(source.suffix + ".drifted"))
    with pytest.raises(capsule_module.CapsuleError, match="staged consumer source_gate"):
        preflight_module.run_staged_consumers(capsule, rendered)


def test_staged_cli_path_drift_is_rejected_by_actual_child_cli(tmp_path: Path) -> None:
    capsule = _capsule()
    rendered = capsule_module.render_staged_layout(capsule, ROOT, tmp_path / "layout")
    staged_root = Path(rendered["staged_root"])
    declared = capsule["contract"]["consumers"]["source_gate"]["argv"]
    command = [sys.executable, *declared[1:-1], "/workspace/parallax/wrong-source"]
    environment = os.environ.copy()
    environment[preflight_module.LAYOUT_ROOT_ENV] = rendered["layout_root"]
    environment["PYTHONPATH"] = str(staged_root)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        command,
        cwd=staged_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "consumer CLI staged path drift" in completed.stderr


def test_confirmation_leakage_is_pre_h100(tmp_path: Path) -> None:
    planted = _capsule()
    planted["contract"]["firewall"]["confirmation_items_read"] = 1
    planted["contract"]["data_inventory"]["confirmation_manifest_present"] = True
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


@pytest.mark.parametrize("body_kind", ["discovery", "confirmation", "model"])
def test_forbidden_body_materialization_is_rejected_by_actual_consumer_cli(
    body_kind: str, tmp_path: Path
) -> None:
    capsule = _capsule()
    rendered = capsule_module.render_staged_layout(capsule, ROOT, tmp_path / "layout")
    staged_root = Path(rendered["staged_root"])
    if body_kind == "discovery":
        relative = capsule["contract"]["artifacts"]["discovery_manifest"]["path"]
    elif body_kind == "confirmation":
        relative = (
            "studies/lineage/cross-lineage/data/parallax_tasks_v1/"
            "manifests/items.confirmation.jsonl"
        )
    else:
        relative = capsule["contract"]["model_inventory"]["objects"][0]["path"]
    body = staged_root / relative
    body.parent.mkdir(parents=True, exist_ok=True)
    body.write_bytes(b"planted forbidden body\n")
    with pytest.raises(capsule_module.CapsuleError, match="staged consumer source_gate"):
        preflight_module.run_staged_consumer(capsule, rendered, "source_gate")


def test_critic_byte_drift_is_rejected_by_actual_consumer_cli(tmp_path: Path) -> None:
    capsule = _capsule()
    rendered = capsule_module.render_staged_layout(capsule, ROOT, tmp_path / "layout")
    staged_root = Path(rendered["staged_root"])
    critic_path = staged_root / capsule["contract"]["critic"]["path"]
    critic_path.write_bytes(critic_path.read_bytes() + b"\n# planted drift\n")
    with pytest.raises(capsule_module.CapsuleError, match="staged consumer critic"):
        preflight_module.run_staged_consumer(capsule, rendered, "critic")


def test_child_cli_schema_drift_is_pre_h100(tmp_path: Path) -> None:
    planted = _capsule()
    planted["contract"]["consumers"]["worker"]["argv"].extend(
        ["--undeclared", "field"]
    )
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


def test_undeclared_contract_field_is_pre_h100(tmp_path: Path) -> None:
    planted = _capsule()
    planted["contract"]["legacy_adapter_escape_hatch"] = True
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


def test_consumer_required_field_missing_is_pre_h100(tmp_path: Path) -> None:
    planted = _capsule()
    planted["contract"]["attempt_identity"].pop("terminal_key")
    _must_reject_exact_rehearsal(_readdress(planted), tmp_path)


def test_capsule_path_has_no_mutable_adapter_or_paid_cloud_capability() -> None:
    paths = [
        ROOT / capsule_module.CORE_PATH,
        ROOT / capsule_module.PREFLIGHT_PATH,
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    forbidden = (
        "setattr(",
        "monkeypatch",
        "primary_interface_control_job",
        "ephemeral_interface_control_job",
        "import boto3",
        "import torch",
        "import transformers",
        "import vastai",
        "requests.",
    )
    assert all(token not in combined for token in forbidden)


def test_science_spec_metric_items_seed_schedule_and_threshold_are_unchanged() -> None:
    capsule = _capsule()
    recipe = capsule["contract"]["science"]["exact_recipe"]
    assert recipe == capsule_module._science_identity(ROOT)["exact_recipe"]
    assert recipe["seed"] == 17
    assert recipe["train_items"] == 96
    assert recipe["discovery_items"] == 24
    assert recipe["snapshots"] == [0, 1, 2, 4, 8, 16]
    assert recipe["schedule_sha256"] == (
        "1ddf37c7dc24bcdeffcef216676a5406aa87c379ff9da2ea3b9232ae1dab10a0"
    )
    assert recipe["maximum_one_sided_permutation_p"] == 0.05
