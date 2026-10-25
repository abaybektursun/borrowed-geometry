"""NEURONOFF core: turn off one pole of one MLP neuron and measure what changes.

The object (as in neurons_harvest): a = act(g) * u, the input of `mlp.down_proj`, one coordinate per neuron.
A pole is (layer, neuron, sign); sign "+" means the pole fires where a_i > 0, "-" where a_i < 0.

`PoleAblator` is a forward pre-hook on the layer's `mlp.down_proj`. It copies the input to fp32, edits it, and
casts it back to the model dtype. Modes:
  pole      a_i := 0 where sign(a_i) matches the pole's sign; the other pole and every other coordinate unchanged.
  identity  a := a (the fp32 round trip only). Must reproduce the unhooked logits.
  floor     the pole path with an empty edit set: a_i := a_i everywhere. Must give delta NLL exactly 0.
  mlp_zero  the whole down_proj input := 0, so the layer's MLP output is 0 (down_proj has no bias). Positive control.
After each forward in `pole` and `floor` mode the hook holds `a` (the clean a_i, fp32, [B, T]) and `fire`
(sign(a_i) matches the pole's sign, bool [B, T]) for that forward.

Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import contextlib
import json
import math
import pathlib

import torch
import torch.nn.functional as F

from infra.pg.neurons_harvest import forward, parse_pole, text_tower

MODES = ("pole", "identity", "floor", "mlp_zero")
SIGNS = ("+", "-")
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 128


def pole_id(layer: int, neuron: int, sign: str) -> str:
    """The harvest's pole id, e.g. L07N10202-."""
    assert sign in SIGNS, f"sign must be '+' or '-', got {sign!r}"
    return f"L{layer:02d}N{neuron}{sign}"


def decoder_layers(model):
    return text_tower(model).layers


class PoleAblator:
    def __init__(self, model, mode: str, layer: int, neuron: int | None = None, sign: str | None = None):
        assert mode in MODES, f"mode {mode!r} not in {MODES}"
        layers = decoder_layers(model)
        assert 0 <= layer < len(layers), f"layer {layer} out of range 0..{len(layers) - 1}"
        self.down = layers[layer].mlp.down_proj
        assert self.down.bias is None, "down_proj has a bias: a zero input would not zero the MLP output"
        if mode in ("pole", "floor"):
            assert sign in SIGNS, f"mode {mode} needs sign '+' or '-', got {sign!r}"
            assert 0 <= neuron < self.down.in_features, f"neuron {neuron} out of range 0..{self.down.in_features - 1}"
        self.mode, self.layer, self.neuron, self.sign = mode, layer, neuron, sign
        self.a = self.fire = None
        self.handle = None
        self.calls = 0

    def __enter__(self):
        assert self.handle is None, "hook already registered"
        self.handle = self.down.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        self.handle = None

    def _hook(self, module, args):
        x = args[0]
        xf = x.to(torch.float32, copy=True)
        if self.mode == "mlp_zero":
            xf.zero_()
        elif self.mode in ("pole", "floor"):
            a = xf[..., self.neuron].clone()
            fire = a > 0 if self.sign == "+" else a < 0
            edit = fire if self.mode == "pole" else torch.zeros_like(fire)
            xf[..., self.neuron] = torch.where(edit, torch.zeros_like(a), a)
            self.a, self.fire = a, fire
        self.calls += 1
        return (xf.to(x.dtype),) + tuple(args[1:])


# ------------------------------------------------------------------------------------------ teacher forcing
def pad_right(seqs: list, pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """ids [B, T] right-padded, and real [B, T] (True on real tokens). Right padding needs no attention mask:
    under causal attention a pad token never reaches an earlier position."""
    T = max(len(s) for s in seqs)
    assert min(len(s) for s in seqs) >= 2, "every sequence needs >= 2 tokens"
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    real = torch.zeros((len(seqs), T), dtype=torch.bool)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s, dtype=torch.long)
        real[b, :len(s)] = True
    return ids, real


@torch.no_grad()
def next_token(model, ids: torch.Tensor, ablator: PoleAblator | None = None) -> dict:
    """One teacher-forced forward, with `ablator` active when given. Column t of each [B, T-1] output is the
    prediction made at position t for token t+1: nll = -log p(ids[t+1]) in nats (fp32); top_id, top_p = the
    top-1 token and its probability; logits fp32 on the model's device. With a pole/floor ablator, fire and a are
    the hook's firing mask and clean a_i on the same grid (column t: did the pole fire at position t)."""
    ids = ids.to(model.device)
    if ablator is None:
        logits = forward(model, ids, True).logits
    else:
        calls = ablator.calls
        with ablator:
            logits = forward(model, ids, True).logits
        assert ablator.calls == calls + 1, f"hook fired {ablator.calls - calls} times in one forward"
    logits = logits[:, :-1].float()
    logp = F.log_softmax(logits, -1)
    top_p, top_id = logp.max(-1)
    out = {"nll": -logp.gather(-1, ids[:, 1:, None])[..., 0].cpu(), "top_id": top_id.cpu(), "top_p": top_p.exp().cpu(),
           "logits": logits, "fire": None, "a": None}
    if ablator is not None and ablator.fire is not None:
        assert ablator.fire.shape == ids.shape, f"mask {tuple(ablator.fire.shape)} vs ids {tuple(ids.shape)}"
        out["fire"], out["a"] = ablator.fire[:, :-1].cpu(), ablator.a[:, :-1].cpu()
    return out


def nll_clean_hooked(model, ids: torch.Tensor, ablator: PoleAblator) -> dict:
    """Clean and hooked next-token NLL [B, T-1] on the same batch, the hook's fire mask and clean a_i on that
    grid (None for identity and mlp_zero), and max |hooked - clean| logit per position."""
    clean = next_token(model, ids)
    hooked = next_token(model, ids, ablator)
    return {"clean": clean["nll"], "hooked": hooked["nll"], "fire": hooked["fire"], "a": hooked["a"],
            "max_abs_dlogit": (hooked["logits"] - clean["logits"]).abs().max(-1).values.cpu()}


# ------------------------------------------------------------------------------------------ Arm B
@torch.no_grad()
def target_logprob(model, tok, prompt: str, target: str, ablator: PoleAblator | None) -> dict:
    """Teacher-forced log p(target tokens | prompt), summed over the target's tokens, in nats. The target's
    tokens are tok(prompt + target) minus tok(prompt); the prompt's tokenization must be a prefix of it."""
    p_ids = tok(prompt, add_special_tokens=True).input_ids
    f_ids = tok(prompt + target, add_special_tokens=True).input_ids
    assert f_ids[:len(p_ids)] == p_ids and len(f_ids) > len(p_ids), \
        f"target {target!r} does not tokenize as a suffix of the prompt"
    nll = next_token(model, torch.tensor([f_ids]), ablator)["nll"]
    tgt = nll[0, len(p_ids) - 1:]
    return {"logprob": float(-tgt.sum()), "n_target_tokens": int(tgt.numel()),
            "target_ids": f_ids[len(p_ids):]}


@torch.no_grad()
def sample(model, tok, prompt: str, ablator: PoleAblator | None, n: int, seed: int,
           temperature: float = TEMPERATURE, max_new_tokens: int = MAX_NEW_TOKENS) -> list:
    """n continuations of `prompt` from one fixed seed: plain temperature sampling (top_k 0, top_p 1), the hook
    active for the whole generation. The same seed in two conditions draws the same uniform numbers."""
    from transformers import GenerationConfig
    ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)
    eos = tok.eos_token_id
    cfg = GenerationConfig(do_sample=True, temperature=temperature, top_k=0, top_p=1.0, max_new_tokens=max_new_tokens,
                           eos_token_id=eos, pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos)
    torch.manual_seed(seed)
    with ablator if ablator is not None else contextlib.nullcontext():
        out = model.generate(ids.repeat(n, 1), attention_mask=torch.ones_like(ids).repeat(n, 1), generation_config=cfg)
    return [tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]


# ------------------------------------------------------------------------------------------ control poles
def load_classes(verdict_dir, model_key: str) -> dict:
    """{pole id: {layer, class}} from the verdict's per-pole records, <verdict_dir>/samples/q1_<model>_poles.jsonl.
    (The verdict metrics.json itself holds only aggregates; its per-pole rows live in samples/.)"""
    path = pathlib.Path(verdict_dir) / "samples" / f"q1_{model_key}_poles.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    out = {r["pole"]: {"layer": int(r["layer"]), "class": r["class"]} for r in rows}
    assert len(out) == len(rows), f"{path}: duplicate poles"
    return out


def pole_features(stats_dir, poles: list) -> dict:
    """{pole id: {rate, mean_abs}} from a harvest's stats/layer_LL.npz. rate = the pole's token count over the
    neuron's nonzero-a token count (a == 0 belongs to neither pole); mean_abs = mean |a| over the pole's tokens,
    from the log10|a| histogram at geometric bin centres (bins are 0.025 decades wide)."""
    import numpy as np
    out, cache = {}, {}
    for p in poles:
        lyr, n, s = parse_pole(p)
        if lyr not in cache:
            cache[lyr] = np.load(pathlib.Path(stats_dir) / f"layer_{lyr:02d}.npz")
        st = cache[lyr]
        h, e = st["hist"][n, s].astype(np.float64), st["hist_edges"].astype(np.float64)
        cnt = st["n_pole_tokens"][n]
        assert h.sum() == cnt[s] > 0, f"{p}: no tokens of its sign"
        out[p] = {"rate": float(cnt[s] / cnt.sum()), "mean_abs": float((h * np.sqrt(e[:-1] * e[1:])).sum() / h.sum())}
    return out


def match_rule(target: dict, candidates: list) -> dict:
    """The control-matching rule, a pure function: the candidate nearest to `target` by
    |log(rate ratio)| + |log(mean_abs ratio)|; a tie goes to the smaller pole id. Items carry pole, rate, mean_abs."""
    assert candidates, f"no candidate for {target['pole']}"

    def dist(c):
        return abs(math.log(c["rate"] / target["rate"])) + abs(math.log(c["mean_abs"] / target["mean_abs"]))
    return min(candidates, key=lambda c: (dist(c), c["pole"]))


def match_controls(classes: dict, features: dict, rule=match_rule) -> list:
    """For each ONE pole, the rule's pick among the non-ONE poles of the same layer (with replacement).
    Returns [{test, control, distance inputs}] in pole-id order."""
    out = []
    for p in sorted(q for q, c in classes.items() if c["class"] == "ONE"):
        lyr = classes[p]["layer"]
        cands = [{"pole": q, **features[q]} for q, c in sorted(classes.items())
                 if c["layer"] == lyr and c["class"] != "ONE"]
        c = rule({"pole": p, **features[p]}, cands)
        out.append({"test": {"pole": p, **features[p]}, "control": {**c, "class": classes[c["pole"]]["class"]},
                    "n_candidates": len(cands)})
    return out
