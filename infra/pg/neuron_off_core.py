"""NEURONOFF core: turn off one pole of one MLP neuron and measure what changes (studies/neuronoff/SCHEMA.md).

The object (as in neurons_harvest): a = act(g) * u, the input of `mlp.down_proj`, one coordinate per neuron.
A pole is (layer, neuron, sign); sign "+" means the pole fires where a_i > 0, "-" where a_i < 0.

`PoleAblator` is a forward pre-hook on the layer's `mlp.down_proj`. It copies the input to fp32, edits it, and
casts it back to the model dtype. Modes:
  pole      a_i := 0 where sign(a_i) matches the pole's sign; the other pole and every other coordinate unchanged.
  identity  a := a (the fp32 round trip only). Must reproduce the unhooked logits.
  floor     the pole path with an empty edit set: a_i := a_i everywhere. Must give delta NLL exactly 0. This is
            SCHEMA §6's identity hook ("the same code path with an empty mask"); the job uses it for that.
  mlp_zero  the whole down_proj input := 0, so the layer's MLP output is 0 (down_proj has no bias). Positive control.
Positions below `exclude_first` (sequence positions, counted across the forwards of one `with` block, so a cached
generation step at position 200 is position 200) are never edited: the job passes BOS + window position 0, the
positions the harvest left out. After each forward the hook holds, for pole and floor mode, `a` (the clean a_i,
fp32, [B, T]), `fire` (sign(a_i) matches the pole's sign) and `edit` (positions it changed); `n_edited` counts the
changed positions since the `with` block opened.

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
    def __init__(self, model, mode: str, layer: int, neuron: int | None = None, sign: str | None = None,
                 exclude_first: int = 0):
        assert mode in MODES, f"mode {mode!r} not in {MODES}"
        layers = decoder_layers(model)
        assert 0 <= layer < len(layers), f"layer {layer} out of range 0..{len(layers) - 1}"
        self.down = layers[layer].mlp.down_proj
        assert self.down.bias is None, "down_proj has a bias: a zero input would not zero the MLP output"
        if mode in ("pole", "floor"):
            assert sign in SIGNS, f"mode {mode} needs sign '+' or '-', got {sign!r}"
            assert 0 <= neuron < self.down.in_features, f"neuron {neuron} out of range 0..{self.down.in_features - 1}"
        self.mode, self.layer, self.neuron, self.sign, self.exclude_first = mode, layer, neuron, sign, exclude_first
        self.a = self.fire = self.edit = None
        self.handle = None
        self.calls = self.offset = self.n_edited = 0

    def __enter__(self):
        assert self.handle is None, "hook already registered"
        self.offset = self.n_edited = 0
        self.handle = self.down.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        self.handle = None

    def _hook(self, module, args):
        x = args[0]
        B, T = x.shape[:2]
        xf = x.to(torch.float32, copy=True)
        editable = (self.offset + torch.arange(T, device=x.device) >= self.exclude_first).expand(B, T)
        if self.mode == "mlp_zero":
            xf[editable] = 0.0
            self.n_edited += int(editable.sum())
        elif self.mode in ("pole", "floor"):
            a = xf[..., self.neuron].clone()
            fire = a > 0 if self.sign == "+" else a < 0
            edit = fire & editable if self.mode == "pole" else torch.zeros_like(fire)
            xf[..., self.neuron] = torch.where(edit, torch.zeros_like(a), a)
            self.a, self.fire, self.edit = a, fire, edit
            self.n_edited += int(edit.sum())
        self.offset += T
        self.calls += 1
        return (xf.to(x.dtype),) + tuple(args[1:])


# ------------------------------------------------------------------------------------------ teacher forcing
@torch.no_grad()
def next_token(model, ids: torch.Tensor, ablator: PoleAblator | None = None, keep_logits: bool = False) -> dict:
    """One teacher-forced forward, with `ablator` active when given. Column t of each [B, T-1] output is the
    prediction made at position t for token t+1: nll = -log p(ids[t+1]) in nats (fp32 log-softmax); top5_id,
    top5_p = the five most probable tokens and their probabilities; logits (fp32, on the model's device) only with
    keep_logits. With a pole/floor ablator, fire, edit and a are the hook's [B, T] tensors (indexed by position)."""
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
    top_lp, top_id = logp.topk(5, -1)
    out = {"nll": -logp.gather(-1, ids[:, 1:, None])[..., 0].cpu(), "top5_id": top_id.cpu(),
           "top5_p": top_lp.exp().cpu(), "logits": logits if keep_logits else None, "fire": None, "edit": None, "a": None}
    if ablator is not None and ablator.fire is not None:
        assert ablator.fire.shape == ids.shape, f"mask {tuple(ablator.fire.shape)} vs ids {tuple(ids.shape)}"
        out["fire"], out["edit"], out["a"] = ablator.fire.cpu(), ablator.edit.cpu(), ablator.a.cpu()
    return out


def nll_clean_hooked(model, ids: torch.Tensor, ablator: PoleAblator) -> dict:
    """Clean and hooked next-token NLL [B, T-1] on the same batch, the hook's fire/edit masks and clean a_i
    ([B, T]; None for identity and mlp_zero), and max |hooked - clean| logit per prediction column."""
    clean = next_token(model, ids, keep_logits=True)
    hooked = next_token(model, ids, ablator, keep_logits=True)
    return {"clean": clean["nll"], "hooked": hooked["nll"], "fire": hooked["fire"], "edit": hooked["edit"],
            "a": hooked["a"], "max_abs_dlogit": (hooked["logits"] - clean["logits"]).abs().max(-1).values.cpu()}


# ------------------------------------------------------------------------------------------ Arm B
@torch.no_grad()
def teacher(model, tok, prompt: str, continuation: str, ablator: PoleAblator | None) -> dict:
    """Teacher-forced log-probabilities of `continuation` after `prompt` (SCHEMA §3.4 fields). The scored ids are
    tok(prompt) + tok(continuation, no special tokens); prefix_property records whether tok(prompt + continuation)
    is the same sequence. cont_logits (fp32, CPU) are returned for the caller's max |dlogit| and not written;
    a_inputs = the hook's clean a_i at the scored input positions (last prompt token and every continuation token
    but the last), None without a pole/floor hook."""
    p_ids = tok(prompt, add_special_tokens=True).input_ids
    c_ids = tok(continuation, add_special_tokens=False).input_ids
    assert c_ids, f"continuation {continuation!r} has no tokens"
    ids = p_ids + c_ids
    r = next_token(model, torch.tensor([ids]), ablator, keep_logits=True)
    cols = slice(len(p_ids) - 1, len(ids) - 1)
    lp = (-r["nll"][0, cols]).tolist()
    end = len(p_ids) - 1
    return {"prompt_n_tokens": len(p_ids), "prefix_property": tok(prompt + continuation, add_special_tokens=True).input_ids == ids,
            "cont_token_ids": c_ids, "cont_tokens": [tok.decode([i]) for i in c_ids],
            "first_token_str": tok.decode([c_ids[0]]), "logp_per_token": lp, "logp_sum": sum(lp), "logp_first": lp[0],
            "top5_end": [[tok.decode([int(i)]), float(p)] for i, p in zip(r["top5_id"][0, end], r["top5_p"][0, end])],
            "cont_logits": r["logits"][0, cols].cpu(), "a_inputs": None if r["a"] is None else r["a"][0, cols].tolist()}


@torch.no_grad()
def sample(model, tok, prompt: str, ablator: PoleAblator | None, n: int, seed: int, temperature: float = TEMPERATURE,
           max_new_tokens: int = MAX_NEW_TOKENS, top_k: int = 0, top_p: float = 1.0) -> list:
    """n continuations of `prompt` from one fixed seed, the hook active for the whole generation; top_k 0 and
    top_p 1 are plain temperature sampling. The same seed in two conditions draws the same uniform numbers.
    Each item: completion (new tokens before the first EOS, decoded), completion_token_ids, n_new_tokens,
    stopped_eos."""
    from transformers import GenerationConfig
    ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(model.device)
    eos = tok.eos_token_id
    cfg = GenerationConfig(do_sample=True, temperature=temperature, top_k=top_k, top_p=top_p,
                           max_new_tokens=max_new_tokens, eos_token_id=eos,
                           pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos)
    torch.manual_seed(seed)
    with ablator if ablator is not None else contextlib.nullcontext():
        out = model.generate(ids.repeat(n, 1), attention_mask=torch.ones_like(ids).repeat(n, 1), generation_config=cfg)
    rows = []
    for o in out[:, ids.shape[1]:].tolist():
        stop = eos in o
        new = o[:o.index(eos)] if stop else o
        rows.append({"completion": tok.decode(new, skip_special_tokens=True), "completion_token_ids": new,
                     "n_new_tokens": len(new), "stopped_eos": stop})
    return rows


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
    """{pole id: {rate, meanabs}} from a harvest's stats/layer_LL.npz. rate = the pole's token count over the
    neuron's nonzero-a token count (a == 0 belongs to neither pole); meanabs = mean |a| over the pole's tokens,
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
        out[p] = {"rate": float(cnt[s] / cnt.sum()), "meanabs": float((h * np.sqrt(e[:-1] * e[1:])).sum() / h.sum())}
    return out


def match_rule(target: dict, candidates: list) -> dict:
    """The control-matching rule, a pure function: the candidate nearest to `target` by
    |log(rate ratio)| + |log(meanabs ratio)|; a tie goes to the smaller pole id. Items carry pole, rate, meanabs."""
    assert candidates, f"no candidate for {target['pole']}"

    def dist(c):
        return abs(math.log(c["rate"] / target["rate"])) + abs(math.log(c["meanabs"] / target["meanabs"]))
    return min(candidates, key=lambda c: (dist(c), c["pole"]))


def match_controls(classes: dict, features: dict, rule=match_rule, ctrl_class: str = "UNK") -> list:
    """For each ONE pole, the rule's pick among the `ctrl_class` poles of the same layer (with replacement;
    SCHEMA §1.1 takes controls from class UNK). Returns [{test, control, n_candidates}] in pole-id order."""
    out = []
    for p in sorted(q for q, c in classes.items() if c["class"] == "ONE"):
        lyr = classes[p]["layer"]
        cands = [{"pole": q, **features[q]} for q, c in sorted(classes.items())
                 if c["layer"] == lyr and c["class"] == ctrl_class]
        c = rule({"pole": p, **features[p]}, cands)
        out.append({"test": {"pole": p, **features[p]}, "control": {**c, "class": classes[c["pole"]]["class"]},
                    "n_candidates": len(cands)})
    return out
