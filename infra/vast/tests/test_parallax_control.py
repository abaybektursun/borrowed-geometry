from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from infra.vast.parallax.artifacts import ArtifactManifest
from infra.vast.parallax.dag import SprintDAG
from infra.vast.parallax.launch_packet import (
    LaunchPacketError,
    canonical_sha256,
    validate_launch_packet,
)
from infra.vast.parallax.offers import H100Policy, rank_h100_offers, rank_volume_bundles
from infra.vast.parallax.genealogy_audit import _same_except
from infra.vast.parallax.image_smoke import expected_versions
from infra.vast.parallax.storage_rehearsal import (
    GO_PHRASE,
    _contract_id,
    canonical_public_key,
    parse_ssh_url,
    parse_vast_output,
)
from infra.vast.parallax.runtime_bundle import activate


ROOT = Path(__file__).resolve().parents[3]
MATRIX = ROOT / "studies/lineage/cross-lineage/config/parallax_matrix.yaml"
TEMPLATE = ROOT / "studies/lineage/cross-lineage/config/parallax_launch_packet.template.yaml"


def test_template_refuses_launch() -> None:
    with pytest.raises(LaunchPacketError, match="launch refused"):
        validate_launch_packet(TEMPLATE, repo_root=ROOT, verify_evidence=False)


def test_manifest_detects_corruption(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    artifact = source / "result.json"
    artifact.write_text('{"answer": 42}\n', encoding="utf-8")
    manifest = ArtifactManifest(source, "fixture")
    manifest.add(artifact)
    manifest_path = tmp_path / "manifest.json"
    manifest.write(manifest_path)
    assert ArtifactManifest.verify(manifest_path, source) == []
    artifact.write_text('{"answer": 43}\n', encoding="utf-8")
    assert ArtifactManifest.verify(manifest_path, source) == ["sha256 mismatch: result.json"]


def test_truth_sprint_is_contiguous_and_refuses_hour_six_without_packet(tmp_path: Path) -> None:
    dag = SprintDAG(MATRIX, tmp_path / "state.json")
    assert sum(stage.budget_hours for stage in dag.stages) == 72
    state = dag.load()
    for stage in dag.stages[:2]:
        state["stages"][stage.stage_id]["status"] = "succeeded"
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="launch packet required"):
        dag.start(dag.stages[2].stage_id)


def test_cheapest_suitable_offer_uses_measured_scratch_not_fixed_three_tb() -> None:
    offers = [
        {
            "id": 1,
            "gpu_name": "H100 NVL",
            "num_gpus": 1,
            "gpu_ram": 95.8,
            "reliability": 0.99,
            "disk_space": 2802.5,
            "duration": 10,
            "verified": True,
            "rentable": True,
            "rented": False,
            "dph_base": 2.0,
            "storage_cost": 0.1,
        },
        {
            "id": 2,
            "gpu_name": "H100 PCIE",
            "num_gpus": 1,
            "gpu_ram": 81.6,
            "reliability": 0.997,
            "disk_space": 23_000,
            "duration": 10,
            "verified": True,
            "rentable": True,
            "rented": False,
            "dph_base": 2.2,
            "storage_cost": 0.2,
        },
    ]
    ranked = rank_h100_offers(offers, H100Policy())
    assert [offer["id"] for offer in ranked] == [1, 2]


def test_valid_packet_hash_round_trip(tmp_path: Path) -> None:
    payload = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    # This test exercises canonicalization without pretending the template is GO.
    payload["review"]["packet_sha256"] = canonical_sha256(payload)
    assert payload["review"]["packet_sha256"] == canonical_sha256(payload)


def test_parallax_stack_does_not_import_old_mlops() -> None:
    package = ROOT / "infra/vast/parallax"
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in package.glob("*.py")
    )
    assert "infra.image_base" not in text
    assert "infra.aws_pg" not in text
    assert "modal." not in text


def test_shell_comparison_ignores_only_registered_vocab_expansion() -> None:
    green, differences = _same_except(
        {"hidden_size": 2048, "vocab_size": 256000},
        {"hidden_size": 2048, "vocab_size": 257216},
        {"vocab_size"},
    )
    assert green and differences == {}
    red, differences = _same_except(
        {"hidden_size": 2048, "vocab_size": 256000},
        {"hidden_size": 2304, "vocab_size": 257216},
        {"vocab_size"},
    )
    assert not red and differences == {"hidden_size": [2048, 2304]}


def test_inaccessible_volume_can_never_win() -> None:
    bundles = [
        {"volume": {"id": 1, "storage_cost": 0.01, "reliability": 0.999}},
        {
            "volume": {"id": 2, "storage_cost": 0.10, "reliability": 0.99},
            "gateway": {"id": 20, "dph_total": 0.20},
        },
    ]
    ranked = rank_volume_bundles(bundles, volume_gb=4000)
    assert [bundle["volume"]["id"] for bundle in ranked] == [2]


def test_environment_lock_is_exact_and_parallax_only() -> None:
    lock = ROOT / "infra/vast/parallax/requirements.lock"
    versions = expected_versions(lock)
    assert versions["torch"] == "2.13.0"
    assert versions["transformers"] == "5.5.4"
    assert "nnsight" not in versions
    assert "wandb" not in versions
    assert "dictionary_learning" not in versions


def test_storage_rehearsal_requires_exact_go_phrase() -> None:
    assert GO_PHRASE == "REHEARSE_15GB"


def test_vast_mutation_parser_handles_documented_cli_forms() -> None:
    assert parse_vast_output(
        read_only=False,
        stdout="Created. {'success': True, 'new_contract': 123}\n",
        stderr="",
    ) == {"success": True, "new_contract": 123}
    assert parse_vast_output(
        read_only=False,
        stdout="Started. {'success': True, 'new_contract': 456}\nInstance launched successfully: 456\n",
        stderr="",
    ) == {"success": True, "new_contract": 456}
    with pytest.raises(RuntimeError, match="failed"):
        parse_vast_output(read_only=False, stdout="failed with error 404", stderr="")


def test_volume_contract_id_parses_vast_volume_name() -> None:
    assert _contract_id({"success": True, "volume_name": "V.45040105"}, "volume_name") == 45040105


def test_ssh_endpoint_uses_vast_ssh_url_not_show_instance_proxy() -> None:
    assert parse_ssh_url("ssh://root@141.195.21.72:41652\n") == {
        "ssh_user": "root",
        "ssh_host": "141.195.21.72",
        "ssh_port": 41652,
    }


def test_public_key_matching_ignores_comment_only() -> None:
    first = "ssh-ed25519 AAAATEST researcher@host"
    second = "ssh-ed25519 AAAATEST another-comment"
    assert canonical_public_key(first) == canonical_public_key(second)


def test_runtime_activation_refuses_wrong_hash(tmp_path: Path) -> None:
    bundle = tmp_path / "runtime.tar.gz"
    bundle.write_bytes(b"not a runtime")
    with pytest.raises(ValueError, match="SHA mismatch"):
        activate(bundle, "0" * 64, tmp_path / "target")
