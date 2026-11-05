#!/usr/bin/env python3
"""Read one OLMo 3 neuron on your own text, at any public training checkpoint.

    python scripts/check_neuron.py --step 60000 --pole L03N6372+ \
        --text "Battery maker 24M received funding for its SemiSolid lithium-ion battery"

The checkpoints are branches of allenai/Olmo-3-1025-7B named stage1-step<N>. Each download is
about 14 GB. The script needs torch and transformers 5.9 or later, and runs on a GPU or on a CPU.

A pole is one sign of one neuron. L03N6372+ is layer 3, neuron 6372, positive sign. The activation
is a = act(gate_proj(x)) * up_proj(x) at that neuron of the layer's MLP, read at the input of
down_proj. The printed score is a for a + pole and -a for a - pole, so a higher score means the
pole fires harder.
"""
import argparse
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "allenai/Olmo-3-1025-7B"


def parse_pole(pole):
    m = re.fullmatch(r"L(\d+)N(\d+)([+-])", pole)
    assert m, f"pole must look like L03N6372+, got {pole}"
    return int(m[1]), int(m[2]), 1.0 if m[3] == "+" else -1.0


def load(step):
    revision = f"stage1-step{step}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=revision, dtype=torch.bfloat16,
                                                 device_map=device).eval()
    return model, AutoTokenizer.from_pretrained(REPO, revision=revision)


def read(model, ids, layer, neuron):
    """Signed activation of one neuron at every position of ids, as a list of floats."""
    kept = {}
    hook = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(
        lambda module, args: kept.update(a=args[0][0, :, neuron].float().cpu()))
    with torch.no_grad():
        model(torch.tensor([ids], device=model.device))
    hook.remove()
    return kept["a"].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--step", type=int, required=True, help="training step of a stage1-step<N> branch")
    ap.add_argument("--pole", required=True, help="for example L03N6372+")
    ap.add_argument("--text", required=True)
    a = ap.parse_args()
    layer, neuron, sign = parse_pole(a.pole)
    model, tok = load(a.step)
    ids = [tok.bos_token_id] + tok.encode(a.text, add_special_tokens=False)
    scores = [sign * v for v in read(model, ids, layer, neuron)]
    print(f"{a.pole} at step {a.step}")
    for i, s in sorted(zip(ids[1:], scores[1:]), key=lambda p: -p[1])[:8]:
        print(f"{s:10.4f}  {tok.decode([i])!r}")


if __name__ == "__main__":
    main()
