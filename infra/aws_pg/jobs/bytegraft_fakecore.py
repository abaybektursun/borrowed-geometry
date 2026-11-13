"""A tiny stand-in for the core modules, for bytegraft_dryrun_harness only. It follows ENGINEERING.md and the names
and refusal codes of the core modules as they stood in the core worktree on 2026-11-05.

`fake()` returns the namespace `bytegraft_kernel.load_core("infra.aws_pg.jobs.bytegraft_fakecore:fake")` hands to
the scorer and the helper library. No weights are read and nothing leaves CPU.

The model is real torch, 2 layers, H = 8, I = 16, so hooks, gradients and patches run for real. Scoring is a
table: an item is correct when one entry of `lm_head.weight` picked by a hash of its id is above 0. That makes
a score that a sparse patch moves by a known amount, and replay equality has something exact to compare.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from torch import nn

H, I, LAYERS, CLASSES = 8, 16, 2, 520
PINS = {"stage1_1b": {"repo": "fake/s", "revision": "0"}, "final_1b": {"repo": "fake/f", "revision": "0"},
        "token_1b": {"repo": "fake/o", "revision": "0"}}
TASKS_CHAR = tuple(f"char{i}" for i in range(7))
TASKS_WORD = tuple(f"word{i}" for i in range(5))
TASKS = TASKS_CHAR + TASKS_WORD
OFFSET = 4
BOUNDARY = CLASSES // 2      # a class and its boundary form, as on Bolmo, so the library's deciding-row parse runs here (`copy_effect`, C61)


class PatchError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


class Patch:
    def __init__(self, ops: list, arrays: dict, tools=None):
        self.ops, self.arrays, self.tools = ops, arrays, tools or []

    def op_tools(self) -> list:
        return (list(self.tools) + ["LLM-written"] * len(self.ops))[:len(self.ops)]

    def size(self) -> int:
        n = 0
        for op in self.ops:
            if op["op"] == "sparse":
                n += len(self.arrays[op["values"]])
            elif op["op"] == "lowrank":
                u, v = self.arrays[op["U"]], self.arrays[op["V"]]
                n += (u.shape[0] + v.shape[0]) * u.shape[1]
            else:
                n += 2
        return n

    def bits(self) -> int:
        return 40 * self.size()

    def write(self, path) -> None:
        path = Path(path)
        (path / "patch.json").write_text(json.dumps(self.ops))
        save_file(self.arrays, str(path / "patch.safetensors"))
        if self.tools:
            (path / "patch_meta.json").write_text(json.dumps({"tools": self.tools}))

    @classmethod
    def read(cls, path):
        path = Path(path)
        tools = json.loads((path / "patch_meta.json").read_text())["tools"] if (path / "patch_meta.json").exists() else []
        return cls(json.loads((path / "patch.json").read_text()), load_file(str(path / "patch.safetensors")), tools)


def validate(patch: Patch, shapes: dict, cap: int, accept_repeat: bool = False) -> int:
    used = set()
    for op in patch.ops:
        if "donor" in json.dumps(op).lower():
            raise PatchError("names_donor", "an op names a donor")
        for name, value in op.items():
            if isinstance(value, (bool, int, float)):
                raise PatchError("number_in_json", f"{name}={value}")
        names = [op[k] for k in ("idx", "values", "U", "V") if k in op]
        for key in names:
            if key in used:
                raise PatchError("shared_key", key)
            used.add(key)
        for key in names:
            if key in ("idx",) or patch.arrays[key].dtype.kind in "iu":
                continue
            if patch.arrays[key].dtype != np.float32:
                raise PatchError("not_f32", key)
        if op["tensor"] not in shapes:
            raise PatchError("unknown_tensor", op["tensor"])
        if op["op"] == "sparse" and len(patch.arrays[op["values"]]) != len(patch.arrays[op["idx"]]):
            raise PatchError("length_mismatch", op["tensor"])
    n = patch.size()
    if n > cap:
        raise PatchError("over_cap", f"{n} > {cap}")
    return n


def keys_shapes(state: dict) -> dict:
    return {k: tuple(v.shape) for k, v in state.items()}


def load_state(model, state: dict) -> None:
    model.load_state_dict(state, strict=True)


def tokenizer_for(key: str, model):
    return Tok()


def realized(s_state: dict, p_state: dict) -> dict:
    changed, norm2, tensors, neurons = 0, 0.0, [], set()
    for k in sorted(s_state):
        moved = p_state[k] != s_state[k]
        n = int(moved.sum())
        if n == 0:
            continue
        changed += n
        tensors.append(k)
        norm2 += float(((p_state[k] - s_state[k]).double() ** 2).sum())
        if k.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")) and k.startswith("model.layers."):
            layer = int(k.split(".")[2])
            neurons |= {(layer, int(i)) for i in moved.any(0 if "down_proj" in k else 1).nonzero().squeeze(1).tolist()}
    return {"changed_entries": changed, "frobenius": norm2 ** 0.5, "tensors_touched": tensors, "neurons_touched": len(neurons)}


def apply(state: dict, patch: Patch) -> dict:
    out = dict(state)
    for op in patch.ops:
        t = out[op["tensor"]].clone()
        if op["op"] == "sparse":
            t.reshape(-1)[torch.as_tensor(patch.arrays[op["idx"]])] = torch.as_tensor(patch.arrays[op["values"]])
        else:
            t += torch.as_tensor(patch.arrays[op["U"]]) @ torch.as_tensor(patch.arrays[op["V"]]).T
        out[op["tensor"]] = t
    return out


def delta(a: dict, b: dict) -> dict:
    return {k: b[k] - a[k] for k in a}


def state_of(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def state_root(state: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(hashlib.sha256(state[name].to(torch.float32).numpy().tobytes()).digest())
    return h.hexdigest()


class RMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(H))

    def forward(self, x):
        return self.weight * x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, I, bias=False)
        self.up_proj = nn.Linear(H, I, bias=False)
        self.down_proj = nn.Linear(I, H, bias=False)

    def forward(self, x):
        return self.down_proj(torch.sigmoid(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = RMS()
        self.mlp = MLP()
        self.post_feedforward_layernorm = RMS()

    def forward(self, x):
        return (x + self.post_feedforward_layernorm(self.mlp(self.post_attention_layernorm(x))),)


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(264, H)
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.norm = RMS()


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Inner()
        self.lm_head = nn.Linear(H, CLASSES, bias=False)

    @property
    def device(self):
        return self.lm_head.weight.device

    def forward(self, input_ids=None, boundary_mask=None, use_cache=False):
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)))


def load(key: str, device: str = "cpu", dtype=torch.float32):
    torch.manual_seed(20261105)
    model = FakeModel()
    if key != "stage1_1b":
        torch.manual_seed(list(PINS).index(key))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lm_head" in name or "layers.0.mlp" in name:
                    p.add_(0.5 * torch.randn_like(p))
    model.eval()
    return model.to(device=device, dtype=dtype)


class Tok:
    bos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list:
        return [b + 4 for b in text.encode("utf-8")]


def table_index(item_id: str) -> int:
    """Flat index into lm_head.weight of the entry that decides this item."""
    return int.from_bytes(hashlib.sha256(item_id.encode()).digest()[:8], "little") % (H * CLASSES)


def prompt_ids(tok, text: str) -> list:
    return [tok.bos_token_id] + tok.encode(text, add_special_tokens=False)


def decode(model, tok, item) -> dict:
    """Row fields and types of core: bytes for prompt, generated and gold."""
    correct = bool(model.lm_head.weight.detach().reshape(-1)[table_index(item["id"])] > 0)
    gold = (item["gold"] or "x").encode()
    return {"id": item["id"], "task": item["task"], "unit": item["word_or_sentence"], "word_rank": item["word_rank"],
            "stratum": item["stratum"], "in_fit": None, "prompt": item["context"].encode(), "boundaries": [],
            "generated": gold if correct else gold[::-1] + b"x", "gold": gold, "stop": "L", "gold_prob": [0.5] * len(gold),
            "gold_rank": [1] * len(gold), "gen_prob": [0.5] * len(gold), "first_error": None if correct else 0, "correct": correct}


def predictor_mask(model, x: torch.Tensor) -> torch.Tensor:
    """No boundary but BOS: this fake reads no mask, so the library's parse settles at once."""
    mask = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
    mask[:, 0] = True
    return mask


def ffold(model, tok, item, mask=None) -> dict:
    return decode(model, tok, item)


def totals(rows: list) -> dict:
    per: dict = {}
    for r in rows:
        per.setdefault(r["task"], []).append(r["correct"])
    tasks = {t: 100.0 * sum(v) / len(v) for t, v in sorted(per.items())}
    return {"tasks": tasks, "C": sum(tasks.values()) / len(tasks), "n": len(rows), "n_tasks": len(tasks), "adjusted": {}, "stops": {"L": len(rows)}}


def score_set(model, tok, items, scorer, on_row=None) -> tuple:
    rows = [scorer(model, tok, item) for item in items]
    return rows, totals(rows)


def item(name: str, task: str, i: int, word: str, rank) -> dict:
    return {"id": f"{name}:{task}:{i:04d}", "task": task, "word_or_sentence": word, "context": f"Spell {word}: ", "gold": word,
            "word_rank": rank, "stratum": "fresh"}


def char_items(name: str, words: list, seed, stratum: str, tasks=TASKS_CHAR) -> list:
    return [item(name, t, i, w, r) for t in tasks for i, (w, r) in enumerate(words)]


def word_items(name: str, sentences: list, seed, stratum: str, vocab: list, mt, md) -> list:
    return [item(name, t, i, s, None) for t in TASKS_WORD for i, s in enumerate(sentences)]


def moses() -> tuple:
    return None, None


def build_set(tag: str, n: int) -> list:
    return char_items(tag, [(f"{tag}{i}", i) for i in range(n)], 0, "fresh") + word_items(tag, [f"{tag} s{i}" for i in range(n)], 0, "fresh", [], None, None)


def write_set(path, items: list) -> None:
    Path(path).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in items))


def load_set(path) -> list:
    from infra.pg.bytegraft_items import read_jsonl
    return read_jsonl(path)


def positions(rows: list) -> tuple:
    b, t = [], []
    for i, r in enumerate(rows):
        start, end = r["answer"]
        b += [i] * (end - start)
        t += list(range(start - 1, end - 1))
    return torch.tensor(b), torch.tensor(t)


def cute_style_row(rid: str, text: str) -> dict:
    ids = [1] + [b + OFFSET for b in text.encode()]
    return {"id": rid, "ids": ids, "answer": (len(ids) - 2, len(ids))}


def ordinary_row(rid: str, text: str) -> dict:
    ids = [1] + [b + OFFSET for b in text.encode()]
    return {"id": rid, "ids": ids, "answer": (1, len(ids))}


def no_gradient(reached, names) -> list:
    """The real core's rule (`bytegraft_fit.no_gradient`, SPEC C63), which the library reads through `core.fit`."""
    from infra.pg import bytegraft_fit
    return bytegraft_fit.no_gradient(reached, names)


def grad_pass(model, batch: dict, loss_fn, names=None) -> dict:
    """As core: rows padded to a multiple of 64, in train(), and the mode restored."""
    was_training = model.training
    rows = batch["rows"]
    total = (max(map(len, rows)) + 64) // 64 * 64
    ids = torch.zeros(len(rows), total, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
    if total % 64:
        raise AssertionError("not a multiple of 64")
    model.zero_grad(set_to_none=True)
    model.train()
    loss_fn(model(ids).logits, ids, torch.zeros_like(ids, dtype=torch.bool)).backward()
    wanted = None if names is None else set(names)
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None and (wanted is None or k in wanted)}
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return grads


def patch_from_support(support: dict, state: dict) -> Patch:
    ops, arrays = [], {}
    for i, name in enumerate(sorted(support)):
        idx = torch.as_tensor(support[name], dtype=torch.long)
        arrays[f"a{i}.idx"] = idx.numpy().astype(np.int64)
        arrays[f"a{i}.values"] = state[name].to(torch.float32).reshape(-1)[idx].numpy().copy()
        ops.append({"op": "sparse", "tensor": name, "idx": f"a{i}.idx", "values": f"a{i}.values"})
    return Patch(ops, arrays)


def fit(model, support: dict, teacher: dict, d_c: list, d_o: list, cfg: dict) -> dict:
    """Plain SGD on the support, on d_c's answer bytes. Enough to show the helper's wiring."""
    from infra.pg import bytegraft_lib as lib
    params = dict(model.named_parameters())
    missing = [k for k in support if k not in params]
    if missing or set(teacher) != {"F", "S"}:
        raise KeyError(missing)
    losses, ids = [], []
    for step in range(cfg.get("steps", 3)):
        row = d_c[step % len(d_c)]
        grads = grad_pass(model, {"rows": [row["ids"]]}, lib._answer_loss([row]))
        ids.append(row["id"])
        with torch.no_grad():
            for name, idx in support.items():
                params[name].reshape(-1)[torch.as_tensor(idx)] -= cfg.get("lr", 0.01) * grads[name].reshape(-1)[torch.as_tensor(idx)]
        losses.append(float(sum(g.norm() for g in grads.values())))
    return {"mask_size": sum(len(i) for i in support.values()), "rows": losses, "data_ids": ids,
            "cfg": {"w_kl": cfg.get("w_kl", 1.0), "w_ce": cfg.get("w_ce", 0.5), "w_anchor": cfg.get("w_anchor", 0.2), "lr": cfg.get("lr", 0.01),
                    "amp": cfg.get("amp", True), "clip": None, "warmup": None, "steps": cfg.get("steps", 3)},
            "optimizer": {"kind": "plain SGD, this fake's"}, "patch": patch_from_support(support, {k: v.detach().cpu() for k, v in params.items()})}


def fake():
    this = __import__(__name__, fromlist=["fake"])
    return SimpleNamespace(models=this, items=this, score=this, fit=this, free_gpu_gb=lambda: float(os.environ.get("FAKE_FREE_GB", "40")), free_gpu=lambda: None)
