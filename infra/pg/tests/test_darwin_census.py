"""Weight-free tests for the DARWIN census selection rule (§4 W0-3/W0-4).

Run: PYTHONPATH=. python3 infra/pg/tests/test_darwin_census.py

The selection rule decides which third-party checkpoints enter a census, so its failure mode is
not a crash but a WRONG ROSTER — either silently dropping valid derivatives or admitting repos
that cannot be loaded. Both are tested.
"""
import types

import numpy as np

from infra.pg import darwin_census as CEN
from infra.pg import humboldt_core as H


def _cfg(**kw):
    """A stand-in for a transformers config: attribute access, optional nested text_config."""
    return types.SimpleNamespace(**kw)


def test_base_geometry_unwraps_text_config():
    flat = CEN.base_geometry(_cfg(hidden_size=2048, num_hidden_layers=18, intermediate_size=16384,
                                  head_dim=256, num_attention_heads=8, num_key_value_heads=1,
                                  model_type="gemma"))
    assert flat["hidden_size"] == 2048 and flat["num_hidden_layers"] == 18
    nested = CEN.base_geometry(_cfg(model_type="paligemma", text_config=_cfg(
        hidden_size=2048, num_hidden_layers=18, model_type="gemma")))
    assert nested["hidden_size"] == 2048 and nested["model_type"] == "gemma"


def test_base_geometry_fails_loud_on_an_unreadable_config():
    try:
        CEN.base_geometry(_cfg(vocab_size=1000))
        raise SystemExit("a config with no hidden_size must fail loud")
    except AssertionError as ex:
        assert "hidden_size" in str(ex)


def test_prefilter_accepts_a_matching_derivative_and_rejects_a_foreign_one():
    geom = {"hidden_size": 3072, "num_hidden_layers": 28, "model_type": "llama"}
    ok, why = CEN.cfg_prefilter(_cfg(hidden_size=3072, num_hidden_layers=28, model_type="llama"),
                                geom)
    assert ok, why
    bad, why2 = CEN.cfg_prefilter(_cfg(hidden_size=2048, num_hidden_layers=28,
                                       model_type="llama"), geom)
    assert not bad and "hidden_size" in why2
    # A model of the right size but the wrong family is still foreign.
    bad2, why3 = CEN.cfg_prefilter(_cfg(hidden_size=3072, num_hidden_layers=28,
                                        model_type="qwen2"), geom)
    assert not bad2 and "model_type" in why3


def test_prefilter_rejects_quantised_checkpoints():
    geom = {"hidden_size": 2048, "num_hidden_layers": 18}
    ok, why = CEN.cfg_prefilter(_cfg(hidden_size=2048, num_hidden_layers=18,
                                     quantization_config={"quant_method": "gptq"}), geom)
    assert not ok and "quantised" in why


def test_loadable_entrypoint_rejects_compiled_exports():
    """journal D8: a Neuron/TensorRT export ships .safetensors that transformers cannot open."""
    assert CEN.loadable_entrypoint({"model.safetensors", "config.json"})
    assert CEN.loadable_entrypoint({"model.safetensors.index.json", "model-00001-of-2.safetensors"})
    assert CEN.loadable_entrypoint({"pytorch_model.bin"})
    assert CEN.loadable_entrypoint({"pytorch_model.bin.index.json"})
    # The exact shape that burned a launch: sharded compiled graphs, no loadable entrypoint.
    neuron = {"config.json", "compiled/graph_0.safetensors", "compiled/graph_1.safetensors"}
    assert not CEN.loadable_entrypoint(neuron)
    assert any(f.endswith(".safetensors") for f in neuron)     # ...which a suffix test would pass
    assert not CEN.loadable_entrypoint({"config.json", "model.onnx"})
    assert not CEN.loadable_entrypoint(set())


def test_matrix_key_routes_attention_and_mlp():
    assert CEN.matrix_key("q_proj", 3) == "layers.3.self_attn.q_proj.weight"
    assert CEN.matrix_key("gate_proj", 7) == "layers.7.mlp.gate_proj.weight"
    assert CEN.matrix_key("down_proj", 0) == "layers.0.mlp.down_proj.weight"


def test_spikiness_separates_a_spiky_bank_from_a_haar_one():
    n, k = 512, 16
    flat = H.haar_subspace(n, k, 0)
    rng = np.random.default_rng(1)
    Z = np.zeros((n, k))
    hot = rng.choice(n, 32, replace=False)
    Z[hot] = rng.standard_normal((32, k))
    spiky = np.linalg.qr(Z)[0][:, :k]
    sf, ss = CEN.spikiness(flat), CEN.spikiness(spiky)
    assert ss["participation_ratio"] < sf["participation_ratio"] / 4
    assert ss["max_leverage"] > sf["max_leverage"]
    assert sf["haar_expected_leverage"] == k / n
    assert "matched-rotation" in sf["null"]


def test_min_for_census_is_the_spec_threshold():
    assert CEN.MIN_FTS_FOR_CENSUS == 12          # §4/W0-3


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
