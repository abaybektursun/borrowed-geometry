"""§14.2 dry-run gate for CO-F9 — weight-free, no network."""
import pathlib

from infra.aws_pg.jobs import copernicus_f9 as F

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_f9.py").read_text()


def test_specific_markers_beat_generic_ones():
    """'orpo' is a preference method; if 'instruct'/'sft' matched first, every preference-tuned
    repo would be mislabelled sft and the minority class would vanish into the majority."""
    assert F.declared_class("kaist-ai/mistral-orpo-beta", ["text-generation"]) == "dpo"
    assert F.declared_class("org/zephyr-7b-dpo-full", []) == "dpo"
    assert F.declared_class("org/model-ppo-rlhf", []) == "rlhf"
    assert F.declared_class("alignment-handbook/zephyr-7b-sft-full", []) == "sft"


def test_undeclared_is_its_own_class():
    """Item 40 records only 11 of 192 derivatives declaring a recipe. A repo that declares nothing
    must NOT be silently counted as sft — that would manufacture a majority."""
    assert F.declared_class("org/my-model", []) == "undeclared"
    assert F.declared_class("org/checkpoint-20000", ["safetensors"]) == "undeclared"


def test_tags_are_read_not_just_names():
    assert F.declared_class("org/anon", ["dpo", "trl"]) == "dpo"


def test_bases_are_item_39s_five():
    assert len(F.BASES) == 5
    for b in ("google/gemma-2b", "meta-llama/Llama-3.2-3B", "Qwen/Qwen2.5-3B",
              "mistralai/Mistral-7B-v0.3", "google/gemma-7b"):
        assert b in F.BASES


def test_thresholds_come_from_w010s_manifest_not_from_here():
    """No threshold may be invented in this arm; the comparison is like-for-like with W0-10."""
    assert 'man["min_per_class"]' in SRC and 'man["min_minority_held"]' in SRC
    assert "MIN_PER_CLASS = 4" not in SRC, "thresholds must be READ, not hardcoded"


def test_charter_row_emits_no_verdict_literal():
    for lit in ("REFUTER-FIRED", "MECHANISM-CLEAN", "SINK-SPECIFIC", "COVERAGE-IMPOSSIBLE"):
        assert lit not in SRC
    assert "CHARTER" in SRC
