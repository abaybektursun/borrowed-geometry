"""Fixed-prefix readout: the candidate probability is the model probability."""
import pytest
import torch
from infra.aws_pg.jobs.neuron_off_dryrun import BOS, tiny_model, tiny_tokenizer
from infra.pg.probe_session import Session


@pytest.mark.parametrize("key,arch", [("Q4B", "qwen3"), ("G4", "gemma3"), ("O7", "olmo3")])
def test_inspect(key, arch):
    model, tok = tiny_model(arch), tiny_tokenizer(BOS[arch])
    srv = Session({key: (model, tok, [1.0, 1.0])}, identity_poles={key: "L01N9+"})
    req = {"op": "inspect", "model": key, "prompt": "import numpy as np\n", "candidates": ["import"]}
    z = srv.handle({**req, "pushes": [{"pole": "L01N9+", "dose": 0}]})
    assert z["max_abs_logit_delta"] == z["total_variation"] == 0
    x = torch.tensor([z["prompt_ids"]])
    with torch.no_grad():
        p = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1].float().softmax(-1)
    for c in z["candidates"]:
        if len(c["ids"]) == 1:
            assert c["p_clean"] == c["p_pushed"] == float(p[c["ids"][0]])
    one = srv.handle({**req, "pushes": [{"pole": "L01N9+", "dose": 10}]})
    assert one["max_abs_logit_delta"] > 0 and one["total_variation"] > 0
    assert one["positions_pushed"] == [len(x[0]) - 1]
    assert one["realized"][0]["cos_min"] > 0.99
    assert 0.98 < one["realized"][0]["ratio_min"] <= one["realized"][0]["ratio_max"] < 1.02
    assert one["realized"][0]["wrong_sign_cos_max"] < 0
