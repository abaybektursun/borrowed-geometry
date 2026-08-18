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


def test_census_is_lineage_scoped_and_exhaustive():
    """The first cut enumerated by NAME SEARCH under a limit that bound (search="gemma-2b" returns
    exactly 1000 at limit=1000 and exactly 5000 at limit=5000), so its counts were truncation
    artifacts of a sample that was never lineage-verified. A roster census must ask the Hub what
    was trained FROM the base, and must not stop early."""
    assert "base_model:finetune:" in SRC, "the roster must be lineage-scoped"
    assert "limit=None" in SRC, "an exhaustive census cannot run under a cap"
    assert "--limit" not in SRC, "a leftover cap flag is how the truncation creeps back in"
    assert "search=term" not in SRC and "for term in" not in SRC, (
        "name-search enumeration must not come back")


def test_non_finetune_relations_are_excluded_but_recorded():
    """adapter/quantized/merge repos have no full-weight delta against the base. Excluding them
    silently would hide that they are the BULK of the declared derivatives (369 adapters vs 371
    finetunes for Mistral-7B-v0.3), which is itself the forensic finding."""
    assert "excluded_by_relation" in SRC
    for rel in ("adapter", "quantized", "merge"):
        assert rel in SRC


def test_lineage_tags_do_not_classify_as_a_recipe():
    """`base_model:finetune:<base>` is on EVERY repo the lineage filter returns and contains an sft
    marker. Left in, it makes `undeclared` unreachable and redefines sft as the complement of
    dpo+rlhf. The second run returned undeclared=0 at all five bases -- the tell -- with
    OrcaGemma-2B and gemma-2b-tamil, neither of which declares a recipe, counted as sft."""
    lineage = ["base_model:google/gemma-2b", "base_model:finetune:google/gemma-2b"]
    assert F.declared_class("mlabonne/OrcaGemma-2B", lineage) == "undeclared"
    assert F.declared_class("x/foo", lineage + ["sft"]) == "sft"      # a real declaration still counts
    assert F.declared_class("x/foo-dpo", lineage) == "dpo"


def test_modern_rl_markers_are_a_disclosed_sensitivity_not_the_statistic():
    """rlhf binds at every base, so a stale marker vocabulary would manufacture the finding. The
    post-PPO markers are counted separately; folding them into CLASS_MARKERS after seeing rlhf come
    back near zero would be the post-unblind rule change the program forbids."""
    assert "grpo" in F.RL_MODERN_MARKERS
    for m in F.RL_MODERN_MARKERS:
        assert m not in F.CLASS_MARKERS["rlhf"], "a sensitivity marker must not enter the gate"
    assert F.declared_class("x/foo-grpo", []) == "undeclared", (
        "the frozen classifier must be unchanged by the sensitivity probe")
