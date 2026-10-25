"""Weight-free dry run of the NEURONOFF job (SCHEMA v2): a tiny random model of one architecture (built from its
transformers config class; nothing downloaded), a byte-level tokenizer trained on a few lines, a fake corpus and
a fake plan (3 Arm A poles, 1 Arm B pole with 2 controls), and `neuron_off.Job.run`, writing every output file to
a local directory.

    python -m infra.aws_pg.jobs.neuron_off_dryrun --arch gemma3 --out <dir>

Independent references built here, not by the job: the known number (a plain cross-entropy loop over whole
windows) and every held-out row's a_banked (MLPTap's act(g) * u on whole windows, as the harvest computes it).
A random model has learned nothing, so zeroing a layer need not raise NLL: the fake plan's positive-control floor
is -1 nats, and the known-number tolerance is 1e-4 nats (one window shift moves a random model's mean NLL by more).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch

ARCHS = ("qwen3", "gemma3", "olmo3")
BOS = {"qwen3": False, "gemma3": True, "olmo3": True}        # as Q4B, G4 and O7's tokenizers
VOCAB = 384
WINDOW = 64
DRY_KNOWN_TOL = 1e-4
LINES = ["import numpy as np", "import pandas as pd", "from torch import nn", "def f(x):\n    return x + 1",
         "SELECT * FROM t WHERE id = 1;", "<a title=\"home\" href=\"/\">", "The cat sat on the mat."]


def tiny_model(arch: str, seed: int = 0, dtype=torch.bfloat16, n_layers: int = 2):
    import transformers as T
    assert arch in ARCHS, arch
    torch.manual_seed(seed)
    common = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if arch == "qwen3":
        model = T.Qwen3ForCausalLM(T.Qwen3Config(**common))
    elif arch == "olmo3":
        model = T.Olmo3ForCausalLM(T.Olmo3Config(**common))
    else:
        vision = T.SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                                      image_size=32, patch_size=8)
        cfg = T.Gemma3Config(text_config=T.Gemma3TextConfig(**common, sliding_window=16), vision_config=vision,
                             mm_tokens_per_image=4, boi_token_index=VOCAB - 3, eoi_token_index=VOCAB - 2,
                             image_token_index=VOCAB - 1)
        model = T.Gemma3ForConditionalGeneration(cfg)
    return model.to(dtype).eval()


def tiny_tokenizer(bos: bool = True):
    """Byte-level BPE trained on LINES; <pad>=0, <bos>=1, <eos>=2; with bos, a BOS is prepended (as Gemma's)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(LINES * 4, trainers.BpeTrainer(vocab_size=VOCAB - 3, special_tokens=["<pad>", "<bos>", "<eos>"],
                                                         initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    if bos:
        t.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>" if bos else None, eos_token="<eos>",
                                  pad_token="<pad>")
    assert (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id) == (0, 1 if bos else None, 2)
    assert len(tok) <= VOCAB - 3, len(tok)
    return tok


def fake_corpus(tok, n_windows: int = 40) -> np.ndarray:
    ids = tok(" ".join(LINES * 200), add_special_tokens=False).input_ids
    assert len(ids) >= n_windows * WINDOW + 1, len(ids)
    return np.asarray(ids[:n_windows * WINDOW + 1], dtype=np.int64)


def reference_known(model, tok, tokens, n_targets: int) -> float:
    """The harvest's rule: per window, F.cross_entropy(logits[:-1], x[1:]), windows in order, first n targets."""
    import torch.nn.functional as F
    from infra.pg.neurons_harvest import forward
    prefix = [] if tok.bos_token_id is None else [tok.bos_token_id]
    s, n, w = 0.0, 0, 0
    while n < n_targets:
        x = torch.tensor([prefix + tokens[w * WINDOW:(w + 1) * WINDOW].tolist()])
        with torch.no_grad():
            nll = F.cross_entropy(forward(model, x, True).logits[0, :-1].float(), x[0, 1:], reduction="none")
        take = min(n_targets - n, nll.numel())
        s, n, w = s + float(nll[:take].double().sum()), n + take, w + 1
    return s / n


def reference_heldout(model, tok, tokens, layer, neuron, sign, windows, k=8) -> list:
    """The pole's k strongest positions (window position 0 and BOS excluded) over whole windows, a from MLPTap."""
    from infra.pg import neuron_off_core as C
    from infra.pg.neurons_harvest import MLPTap, forward
    layers = C.decoder_layers(model)
    tap, P = MLPTap(layers), (0 if tok.bos_token_id is None else 1)
    cand = []
    for w in windows:
        x = torch.tensor([([tok.bos_token_id] if P else []) + tokens[w * WINDOW:(w + 1) * WINDOW].tolist()])
        got = {}

        def fn(lyr, g, u, a_model):
            if lyr == layer:
                got["a"] = (layers[lyr].mlp.act_fn(g.float()) * u.float())[0, :, neuron]
        with torch.no_grad():
            tap.run(fn, lambda: forward(model, x, False))
        for pos in range(1, WINDOW):
            a = float(got["a"][P + pos])
            cand.append((sign * a, w * WINDOW + pos, a))
    cand.sort(reverse=True)
    assert cand[k - 1][0] > 0, "pole fires fewer than k times"
    return [{"rank": 30 + i, "tok": t, "a_banked": a} for i, (_, t, a) in enumerate(cand[:k])]


def fake_plan(model, tok, tokens, arch: str) -> dict:
    a_poles = [(0, 5, 1), (1, 17, -1), (1, 100, 1)]
    b_pole, b_ctrls = (1, 40, 1), [(1, 41, -1), (0, 9, 1)]

    def pid(l, n, s):
        return f"L{l:02d}N{n}{'+' if s == 1 else '-'}"
    poles = {}
    for l, n, s in [b_pole] + b_ctrls:
        poles[pid(l, n, s)] = {"layer": l, "neuron": n, "sign": s, "arm": "B", "banked_max_abs": None, "heldout": []}
    for l, n, s in a_poles:
        poles[pid(l, n, s)] = {"layer": l, "neuron": n, "sign": s, "arm": "A", "banked_max_abs": None,
                               "heldout": reference_heldout(model, tok, tokens, l, n, s, range(10, 30))}
    n_targets = 300
    return {"schema": "neuronoff/plan/v1", "model_key": f"tiny-{arch}", "repo": f"tiny-random-{arch}",
            "revision_expected": None, "branch": None, "tokname": "tiny", "window": WINDOW, "bos_id": tok.bos_token_id,
            "corpus": "dry run: fake_corpus",
            "corpus_tokens_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
            "known": {"nll_corpus_first_120k": reference_known(model, tok, tokens, n_targets), "n_targets": n_targets,
                      "source": "dry run: reference_known"},
            "collateral": {"n_windows": 3},
            "positive_control": {"n_contexts": 3, "floor_nats": -1.0, "ceiling_nats": 15.0},
            "reproduction": {"median_rel_tol": 0.03, "p95_rel_tol": 0.15},
            "floor_slices": [64, 32, 16, 8, 4],
            "order": list(poles),
            "poles": poles,
            "arm_b": [{"pole": pid(*b_pole), "ctrl1": pid(*b_ctrls[0]), "ctrl2": pid(*b_ctrls[1]),
                       "prompts": [{"i": 0, "prompt": "import numpy", "target": " as", "target_position": "end",
                                    "continuation": " as np"},
                                   {"i": 1, "prompt": "SELECT * FROM", "target": " t", "target_position": "end",
                                    "continuation": " t WHERE"}]}],
            "sampling": {"n_samples": 3, "temperature": 0.7, "top_k": 0, "top_p": 1.0, "max_new_tokens": 16,
                         "seed_rule": "torch.manual_seed(base_seed + 1000 * i)", "base_seed": 20261025}}


def build(arch: str, out: pathlib.Path, edit_plan=None):
    """The Job on the tiny model, its plan written to and read back from out/inputs/plan.json; `edit_plan(plan)`
    may change the plan first (a planted failure)."""
    from infra.aws_pg.jobs import neuron_off as J
    model, tok = tiny_model(arch), tiny_tokenizer(BOS[arch])
    tokens = fake_corpus(tok)
    plan = fake_plan(model, tok, tokens, arch)
    if edit_plan:
        edit_plan(plan)
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    (out / "inputs" / "plan.json").write_text(json.dumps(plan))
    raw = (out / "inputs" / "plan.json").read_bytes()
    plan = json.loads(raw)
    meta = {"model_key": plan["model_key"], "repo": plan["repo"], "branch": None, "revision": None, "dry_run": True}
    return J.Job(out / "job", model=model, tok=tok, tokens=tokens, plan=plan,
                 plan_sha256=hashlib.sha256(raw).hexdigest(), meta=meta, known_tol=DRY_KNOWN_TOL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", required=True, choices=ARCHS)
    a = ap.parse_args()
    job = build(a.arch, pathlib.Path(a.out))
    plan, o = job.plan, job.out
    seen = []                                 # n_poles_done as read back from disk after every write
    save = job.save

    def save_and_read():
        save()
        seen.append(json.loads((o / "metrics.json").read_text())["progress"]["n_poles_done"])
    job.save = save_and_read
    m = job.run()

    disk = json.loads((o / "metrics.json").read_text())
    from infra.aws_pg.jobs.neuron_off import finite, stem
    assert disk["status"] == "complete" and disk == json.loads(json.dumps(finite(m)))
    a_poles = [p for p, v in plan["poles"].items() if v["arm"] == "A"]
    assert seen[-1] == len(plan["order"]) and sorted(set(seen)) == [0, 3, 4, 5, 6], seen
    assert sorted(x.name for x in (o / "poles").iterdir()) == sorted(f"{stem(p)}.json" for p in a_poles)

    def lines(f):
        return sum(1 for _ in open(o / f))
    b, S = plan["arm_b"][0], plan["sampling"]
    assert lines(f"arm_b/{stem(b['pole'])}_teacher.jsonl") == len(b["prompts"]) * 6
    for t in map(json.loads, open(o / f"arm_b/{stem(b['pole'])}_teacher.jsonl")):
        assert ("pole_a_inputs" in t) == (t["condition"] == "clean"), t["condition"]
        assert t["condition"] != "identity" or t["max_abs_dlogit_vs_clean"] == 0.0
    assert lines(f"arm_b/{stem(b['pole'])}_samples.jsonl") == len(b["prompts"]) * 3 * S["n_samples"]
    assert (lines("samples/own_ablation.jsonl"), lines("samples/positive_control.jsonl"),
            lines("samples/collateral.jsonl")) == (2 * len(a_poles), len(a_poles), len(a_poles))
    for p in a_poles:
        g = m["poles"][p]["gates"]
        assert g["reproduction"] and g["identity"] and m["poles"][p]["repro_n_sign_mismatch"] == 0, (p, m["poles"][p])
    print("NEURON_OFF_DRYRUN_OK", json.dumps({"arch": a.arch, "n_poles_done_per_write": seen, "gates": m["gates"]}),
          flush=True)


if __name__ == "__main__":
    main()
