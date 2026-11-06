"""A tiny stand-in for the core modules, on the ENGINEERING.md interfaces, for bytegraft_dryrun_harness only.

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
TASKS = [f"task{i:02d}" for i in range(12)]


class PatchError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


class Patch:
    def __init__(self, ops: list, arrays: dict):
        self.ops, self.arrays = ops, arrays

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

    @classmethod
    def read(cls, path):
        path = Path(path)
        return cls(json.loads((path / "patch.json").read_text()), load_file(str(path / "patch.safetensors")))


def validate(patch: Patch, keys_shapes: dict, cap: int) -> None:
    used = set()
    for op in patch.ops:
        if "donor" in op:
            raise PatchError("names_donor", "an op names a donor")
        names = [op[k] for k in ("idx", "values", "U", "V") if k in op]
        for key in names:
            if key in used:
                raise PatchError("shared_key", key)
            used.add(key)
            if patch.arrays[key].dtype == np.float64:
                raise PatchError("f64", key)
        if op["tensor"] not in keys_shapes:
            raise PatchError("unknown_tensor", op["tensor"])
        if op["op"] == "sparse" and len(patch.arrays[op["values"]]) != len(patch.arrays[op["idx"]]):
            raise PatchError("values_length", op["tensor"])
    if patch.size() > cap:
        raise PatchError("over_cap", f"{patch.size():,} stored numbers, cap {cap:,}")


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
    return {k: a[k] - b[k] for k in a}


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

    def forward(self, input_ids=None):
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


def decode(model, tok, item) -> dict:
    correct = bool(model.lm_head.weight.detach().reshape(-1)[table_index(item["id"])] > 0)
    gold = item["gold"]
    return {"id": item["id"], "generated": gold if correct else gold[::-1] + "x", "stop": "L", "correct": correct,
            "gold_prob": [0.5] * len(gold), "gold_rank": [0] * len(gold), "first_error": -1 if correct else 0, "boundaries": []}


def ffold(model, tok, item, mask) -> dict:
    return decode(model, tok, item)


def score_set(model, tok, items, scorer) -> tuple:
    rows = [scorer(model, tok, item) for item in items]
    per: dict = {}
    for item, row in zip(items, rows):
        per.setdefault(item["task"], []).append(row["correct"])
    tasks = {t: 100.0 * sum(v) / len(v) for t, v in sorted(per.items())}
    return rows, {"tasks": tasks, "overall": sum(tasks.values()) / len(tasks)}


def make_items(task: str, words: list) -> list:
    return [{"id": f"{task}:{w}", "task": task, "word_or_sentence": w, "context": f"Spell {w}: ", "gold": w,
             "word_rank": 0, "stratum": "fresh"} for w in words]


def build_set(tag: str, n_words: int) -> list:
    return [x for t in TASKS for x in make_items(t, [f"{tag}{i}" for i in range(n_words)])]


def load_set(path) -> list:
    return json.loads(Path(path).read_text())


def grad_pass(model, batch: dict, loss_fn) -> dict:
    """As core: train(), padded to a multiple of 64, and back to eval()."""
    model.train()
    ids = batch["input_ids"]
    padded = torch.cat([ids, torch.zeros(1, -ids.shape[1] % 64, dtype=ids.dtype)], dim=1)
    if padded.shape[1] % 64:
        raise AssertionError("not a multiple of 64")
    loss = loss_fn(model(input_ids=padded).logits, {**batch, "input_ids": padded})
    model.zero_grad()
    loss.backward()
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    model.eval()
    return grads


def fit(model, support: dict, teacher, d_c, d_o, cfg: dict) -> dict:
    """Plain SGD on the support, on d_c's gold bytes. Enough to show the helper's wiring."""
    from infra.pg import bytegraft_lib as lib
    items = load_set(d_c)
    params = dict(model.named_parameters())
    missing = [k for k in support if k not in params]
    if missing:
        raise KeyError(missing)
    losses = []
    for step in range(cfg.get("steps", 3)):
        batch = lib._answer_batch(items[step % len(items)])
        batch["answer_end"] = batch["input_ids"].shape[1]
        grads = grad_pass(model, batch, lib._answer_loss)
        with torch.no_grad():
            for name, mask in support.items():
                params[name].sub_(cfg.get("lr", 0.01) * grads[name] * (1 if mask is None else mask))
        losses.append(float(sum(g.norm() for g in grads.values())))
    return {"steps": len(losses), "loss": losses, "data_ids": [x["id"] for x in items[:len(losses)]]}


def fake():
    this = __import__(__name__, fromlist=["fake"])
    return SimpleNamespace(models=this, items=this, score=this, fit=this, tokenizer=lambda key: Tok(),
                           free_gpu_gb=lambda: float(os.environ.get("FAKE_FREE_GB", "40")), free_gpu=lambda: None)
