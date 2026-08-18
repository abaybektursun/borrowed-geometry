"""§14.2 dry-run gate for the CO-X2 delta-cloud preflight — weight-free, no network."""
import json
import pathlib

import pytest

from infra.aws_pg.jobs import copernicus_x2_manifest as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_x2_manifest.py").read_text()


def test_it_is_a_charter_artifact_not_a_verdict():
    assert "CHARTER" in J.REGISTER
    for lit in ("REFUTER-FIRED", "MONOTONE", "SAME_OBJECT", "VOID-INSTRUMENT"):
        assert lit not in SRC
    assert '"verdict"' not in SRC


def test_hash_matches_the_loader_the_consuming_arm_uses():
    """The frozen manifest is verified downstream by copernicus_a1_banks.load_manifest, which
    hashes a specific body with specific separators. A hash computed over anything else would fail
    at run time on a live instance instead of here."""
    import hashlib
    repos, shas, base_sha = ["b/x", "a/y"], {"b/x": "s1", "a/y": "s2"}, "base"
    body = json.dumps({"repos": repos, "shas": shas, "base_sha": base_sha},
                      sort_keys=True, separators=(",", ":")).encode()
    assert J.manifest_hash(repos, shas, base_sha) == hashlib.sha256(body).hexdigest()

    loader = pathlib.Path("infra/aws_pg/jobs/copernicus_a1_banks.py").read_text()
    assert 'sort_keys=True, separators=(",", ":")' in loader


def test_frozen_manifest_round_trips_through_the_real_loader(tmp_path):
    from infra.aws_pg.jobs.copernicus_a1_banks import load_manifest
    repos = [f"o/r{i:02d}" for i in range(24)]
    shas = {r: f"{i:040d}" for i, r in enumerate(repos)}
    h = J.manifest_hash(repos, shas, "basesha")
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"base_repo": J.BASE, "base_sha": "basesha", "repos": repos,
                             "shas": shas, "n_ft": 24, "sha256": h}))
    got = load_manifest(p, h)
    assert got["n_ft"] == 24 and got["base_repo"] == J.BASE
    with pytest.raises(AssertionError, match="delta cloud moved"):
        load_manifest(p, "0" * 64)


def test_selection_rule_is_deterministic_and_declared_up_front():
    """A rule chosen after seeing the candidates is not a rule, and a popularity ordering would
    confound the cloud with whatever makes a repo popular."""
    assert "sorted by repo id" in SRC
    assert "downloads" not in SRC and "likes" not in SRC
    assert "selection_rule" in SRC


def test_enumeration_is_lineage_scoped_not_a_name_search():
    assert "base_model:finetune:" in SRC and "limit=None" in SRC
    assert "list_models(search=" not in SRC and "search=term" not in SRC
    # matched on the CALL, not the bare kwarg: the docstring names `search=` precisely to record
    # why it is not used. Fourth time a bare-name source assertion has fired on its own
    # explanation this session (F9, X1a, F5, here) — assert on code shapes, never on names.


def test_shape_validation_rejects_before_acceptance():
    """X1a's lesson: a key set can align while shapes do not, and a delta against such a repo is
    undefined. The shape branch must be able to reject."""
    assert "shapes[k] != base_shapes[k]" in SRC
    assert "shape mismatch on" in SRC
    assert SRC.index("shape mismatch on") < SRC.index("survivors.append(row)")
    assert SRC.index("adapter/LoRA repo") < SRC.index("shape mismatch on")


def test_short_roster_fails_loudly_rather_than_freezing_a_thin_cloud():
    assert "cannot be frozen at this size" in SRC
    assert "assert len(survivors) == a.n_ft" in SRC


def test_index_file_is_not_consulted():
    assert 'filename="model.safetensors.index.json"' not in SRC
    assert "get_safetensors_metadata" in SRC


def test_owner_cap_exists_and_is_enforced_after_selection():
    """The first build gave 9/24 from one owner's KTO sweep, 3 from another's subject*-test1, and
    2 from a third's V1/V2 -- 14/24 within-sweep siblings. Sweep members share init, data and
    hyperparameters, so a consensus Gram over them measures one recipe rather than what independent
    fine-tunes agree on."""
    assert J.MAX_PER_OWNER == 1
    assert "owner quota" in SRC
    assert "assert max(owners.values()) <= a.max_per_owner" in SRC, (
        "the cap must be re-checked on the final roster, not only while filling it")
    assert "why_owner_cap" in SRC


def test_owner_cap_precedes_the_expensive_checks():
    """A repo excluded by quota must not cost an adapter probe and a header fetch first."""
    assert SRC.index("owner quota") < SRC.index("if is_adapter(api, repo)")
