"""BYTEGRAFT `heads_1` dry run (`bytegraft_heads.py`): its known answers, rules and registered failing inputs on fakes. No weights, no GPU,
no network, tiny tensors only.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_heads --out <dir>

Fakes extend `bytegraft_dryrun_core`'s and `bytegraft_dryrun_tails`'s (imported, not edited): Bolmo's patch rows (`PooledSkillBolmo`)
through 16 body layers in the reordered-norm form whose attention has 16 heads of dimension 2 (`HeadsAttention`), so the head count is the
real one, 256. `HeadsBolmo` modes: "two" (F and S differ in exactly two heads, which write a coordinate only the head reads), "spread"
(fifteen heads per layer each write a little of it), "none" (F equals S: the no-skill donor), "cross" (other heads also write, so rows
read rows). `HeadsToken` is O: S's body on byte tokens, a readout that averages the answer coordinate over rows.
Prints BYTEGRAFT_DRYRUN_HEADS_OK.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
import torch.nn as nn
import torch.nn.functional as F

from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_tails as T
from infra.aws_pg.jobs.bytegraft_dryrun_core import (COUNT, H_SIZE, N_BODY_LAYERS, SKILL_BYTE, FakeTokenTok, Gain, PooledSkillBolmo, RMSGain,
                                                     check, item, raises)
from infra.aws_pg.jobs.bytegraft_dryrun_tails import TailMLP, TailRMS, p0_run
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

N_HEADS, DIM, SIDE, KEY, GAIN = 16, 2, 6, 7, 6.0
PLANT_LAYERS, PLANT_HEADS = (4, 10), (5, 11)
MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_heads"
TASKS = ("spell", "del_word", "sub_word")
APART = 1e-3


# ------------------------------------------------------------------------------------------------ fakes
def rot(P: int, device=None) -> tuple:
    """Rotary (cos, sin) [1, P, 2] for head dimension 2 (one pair, frequency 1), as HF builds them."""
    emb = torch.arange(P, device=device).float()[:, None].repeat(1, 2)
    return emb.cos()[None], emb.sin()[None]


class HeadsAttention(nn.Module):
    """Bolmo's attention (`modeling_bolmo.py:230-284`) with 16 heads of dimension 2 on the fake's width 8: q_norm and k_norm over the flat
    projections, rotary, causal softmax at D^-0.5, the heads concatenated in order into o_proj (no bias). `scale` returns 1.1 × o_proj's
    output, so the sublayer's output is not o_proj's (known answer 1's registered failing input)."""
    head_dim = DIM

    def __init__(self, scale: bool):
        super().__init__()
        self.scale = scale
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(H_SIZE, N_HEADS * DIM, bias=False) for _ in range(3))
        self.o_proj = nn.Linear(N_HEADS * DIM, H_SIZE, bias=False)
        self.q_norm, self.k_norm = RMSGain(N_HEADS * DIM), RMSGain(N_HEADS * DIM)

    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        B_, P, _ = hidden_states.shape
        split = lambda t: t.view(B_, P, N_HEADS, DIM).transpose(1, 2)      # noqa: E731
        q, k = split(self.q_norm(self.q_proj(hidden_states))), split(self.k_norm(self.k_proj(hidden_states)))
        v = split(self.v_proj(hidden_states))
        cos, sin = (t.unsqueeze(1) for t in position_embeddings)
        turn = lambda t: torch.cat((-t[..., 1:], t[..., :1]), dim=-1)      # noqa: E731
        q, k = q * cos + turn(q) * sin, k * cos + turn(k) * sin
        w = (q @ k.transpose(2, 3)) * DIM ** -0.5
        w = w.masked_fill(~torch.ones(P, P, dtype=torch.bool, device=w.device).tril(), float("-inf")).softmax(-1)
        out = self.o_proj((w @ v).transpose(1, 2).reshape(B_, P, -1))
        return (1.1 * out if self.scale else out), w


class HeadsBody(nn.Module):
    """Bolmo's body layer, reordered norm (`modeling_bolmo.py:333-355`), with `HeadsAttention`."""
    block_type = "reordered_norm"

    def __init__(self, scale: bool):
        super().__init__()
        self.self_attn, self.mlp = HeadsAttention(scale), TailMLP(False)
        self.post_attention_layernorm, self.post_feedforward_layernorm = TailRMS(H_SIZE), TailRMS(H_SIZE)

    def forward(self, h):
        a, _ = self.self_attn(hidden_states=h, position_embeddings=rot(h.shape[1], h.device), attention_mask=None)
        h = h + self.post_attention_layernorm(a)
        return h + self.post_feedforward_layernorm(self.mlp(h))


def build_layers(skill: bool, mode: str, scale: bool) -> nn.ModuleList:
    """The body, seeded, the same in S, F and O but for the skill heads. No module writes coordinate 0 (every row holds 2 there), no gate
    or up row reads SIDE or KEY, every o projection is zero ("cross": random but for rows 0, SIDE and KEY). At an active layer head 0 reads
    coordinate 0 and writes SIDE (a bias head, the same in every model, so the norm after attention is not in its eps regime) and
    post_attention_layernorm's gain on KEY is GAIN. Skill heads read coordinate 0 and, in F only, write KEY: "two" one head at each of
    PLANT_LAYERS; "spread" heads 1 to 15 of every layer, 0.1 each, beside a bias head of 5. In "cross" the skill heads write KEY in both
    models and read coordinate 0 in F only, so F's head inputs differ from S's (the donor's input taken from the hybrid run must fail)."""
    torch.manual_seed(6)
    layers = nn.ModuleList(HeadsBody(scale) for _ in range(N_BODY_LAYERS))
    with torch.no_grad():
        for L, layer in enumerate(layers):
            att, mlp = layer.self_attn, layer.mlp
            for lin in (mlp.gate_proj, mlp.up_proj, mlp.down_proj, att.o_proj):
                lin.weight.mul_(0.3)
            if mode != "cross":
                att.o_proj.weight.zero_()
            att.o_proj.weight[[0, SIDE, KEY]] = 0.0
            mlp.down_proj.weight[[0, SIDE, KEY]] = 0.0
            mlp.gate_proj.weight[:, [SIDE, KEY]] = 0.0
            mlp.up_proj.weight[:, [SIDE, KEY]] = 0.0
            if mode == "spread" or L in PLANT_LAYERS:
                att.v_proj.weight[0:DIM] = 0.0
                att.v_proj.weight[0, 0] = 1.0
                att.o_proj.weight[:, 0:DIM] = 0.0
                att.o_proj.weight[SIDE, 0] = 5.0 if mode == "spread" else 1.0
                layer.post_attention_layernorm.weight[KEY] = GAIN
            skill_heads = range(1, N_HEADS) if mode == "spread" else [PLANT_HEADS[PLANT_LAYERS.index(L)]] if L in PLANT_LAYERS else []
            for h in skill_heads:
                att.v_proj.weight[h * DIM:(h + 1) * DIM] = 0.0
                att.v_proj.weight[h * DIM, 0] = 1.0 if skill or mode != "cross" else 0.0
                att.o_proj.weight[:, h * DIM:(h + 1) * DIM] = 0.0
                att.o_proj.weight[KEY, h * DIM] = (0.1 if mode == "spread" else 1.0) if skill or mode == "cross" else 0.0
    return layers


class HeadsBolmo(PooledSkillBolmo):
    """Bolmo's patch rows through `build_layers`; every byte holds 1 at coordinate 0 and -3 at KEY; the head reads KEY into SKILL_BYTE's
    two classes alone and SIDE into none. MODE "none" is F equal to S. SCALE: known answer 1's failing input. SHIFT: the train-mode
    forward scales the logits by 1.01 (known answer 6's failing input). SKEW: F's boundary predictor flips every bit after BOS on a
    prompt holding a 'z', so F's and S's parses differ there (part 2's shared row set and its drop rule)."""
    MODE, SCALE, SHIFT, SKEW = "two", False, False, False

    def __init__(self, skill: bool):
        super().__init__(False)
        self.model.layers = build_layers(skill and self.MODE != "none", "two" if self.MODE == "none" else self.MODE, self.SCALE)
        q = ord(SKILL_BYTE) + Z.OFFSET
        with torch.no_grad():
            self.model.local_encoder.byte_embedding.weight[:, SIDE] = 0.0
            self.lm_head.weight[:, [SIDE, KEY]] = 0.0
            self.lm_head.weight[[q, q + Z.BOUNDARY]] = 0.0
            self.lm_head.weight[[q, q + Z.BOUNDARY], KEY] = 3.0
        if self.SKEW and skill:
            base = self.model.prefill_boundary_prediction_forward

            def predictor(ids, expanded_input_ids=None):
                z = base(ids, expanded_input_ids=expanded_input_ids).clone()
                if bool((ids == ord("z") + Z.OFFSET).any()):
                    z[:, 1:-1] = ~z[:, 1:-1]
                return z
            self.model.prefill_boundary_prediction_forward = predictor
        self.eval()

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        out = super().forward(input_ids, boundary_mask=boundary_mask, use_cache=use_cache)
        return SimpleNamespace(logits=out.logits * 1.01) if self.SHIFT and self.training else out


class HeadsToken(nn.Module):
    """O: byte tokens (FakeTokenTok), S's body (`build_layers` without the skill), a readout at each position whose KEY is the mean of KEY
    over the rows so far (a write at any row reaches the answer), softplus, a gain and a head reading KEY into SKILL_BYTE alone; greedy
    `generate` from the same forward, for `token_decode`."""
    MODE = "two"

    def __init__(self):
        super().__init__()
        torch.manual_seed(8)
        self.tok = FakeTokenTok()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(304, H_SIZE)
        self.model.layers = build_layers(False, "two" if self.MODE == "none" else self.MODE, False)
        self.model.norm = Gain()
        self.lm_head = nn.Linear(H_SIZE, 304, bias=False)
        with torch.no_grad():
            emb = self.model.embed_tokens.weight
            emb[:, 0], emb[:, SIDE], emb[:, KEY] = 2.0, 0.0, -6.0
            self.lm_head.weight[:, [SIDE, KEY]] = 0.0
            self.lm_head.weight[ord(SKILL_BYTE)] = 0.0
            self.lm_head.weight[ord(SKILL_BYTE), KEY] = 3.0
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        key = h[..., KEY].cumsum(1) / torch.arange(1, h.shape[1] + 1, device=h.device)
        h = torch.cat([h[..., :KEY], key[..., None], h[..., KEY + 1:]], dim=-1)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(F.softplus(h))))

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        for _ in range(max_new_tokens):
            ids.append(int(self.forward(torch.tensor([ids])).logits[0, -1].argmax()))
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def make_core(mode: str, scale: bool = False, shift: bool = False, skew: bool = False):
    bolmo = type("Fake", (HeadsBolmo,), {"MODE": mode, "SCALE": scale, "SHIFT": shift, "SKEW": skew})
    token = type("FakeO", (HeadsToken,), {"MODE": mode})
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    models.load = lambda key, device="cpu", dtype=torch.float32: (token() if key == "token_1b" else bolmo(key == "final_1b")).to(device=device, dtype=dtype).eval()
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def two_core():
    return make_core("two")


def skew_core():
    return make_core("two", skew=True)


def spread_core():
    return make_core("spread")


def none_core():
    return make_core("none")


def cross_core():
    return make_core("cross")


def scale_core():
    return make_core("two", scale=True)


def shift_core():
    return make_core("two", shift=True)


def dev_items() -> list:
    """Sixteen items whose gold is SKILL_BYTE over three tasks (two of them word-level), each unit ("case c") used by two items of
    different tasks, as a dev word or sentence recurs across tasks; four word-task items with a 'z' (SKEW's prompts); one item whose gold
    no model writes."""
    return [item(f"Say the letter for case {c}", SKILL_BYTE, TASKS[i % 3], c, i) for i, c in enumerate("abcdefgh" * 2)] + \
        [item(f"Say the zany letter for case {c}", SKILL_BYTE, ("del_word", "sub_word")[i % 2], f"z{c}", 20 + i) for i, c in enumerate("qrst")] + \
        [item("Say the letter for case w", "W", "spell", "w", 40)]


def published_items() -> list:
    return [item(f"Name the letter of case {c}", SKILL_BYTE, TASKS[i % 3], c, 100 + i) for i, c in enumerate("abcdefghijklmnopqrstuvwx")]


def p0_patch() -> M.Patch:
    """P0 for the fakes: the first planted head's o_proj entry into KEY, written into S (one head of F's two)."""
    t = f"model.layers.{PLANT_LAYERS[0]}.self_attn.o_proj.weight"
    return M.Patch([{"op": "sparse", "tensor": t, "idx": "i", "values": "v"}],
                   {"i": np.array([KEY * N_HEADS * DIM + PLANT_HEADS[0] * DIM], dtype=np.int64), "v": np.array([1.0], dtype=np.float32)})


def boot(tmp: pathlib.Path, core: str, items: list):
    from infra.pg import bytegraft_lib as lib
    lib = importlib.reload(lib)
    root = tmp / f"lib_{core}"
    (root / "scratch").mkdir(parents=True)
    I.write_set(root / "dev.jsonl", items)
    M.Patch().write(root / "start")
    cfg = {"dev": str(root / "dev.jsonl"), "probe": str(root / "dev.jsonl"), "core": f"{MODULE}:{core}", "seed": 0, "device": "cpu",
           "outbox": str(root / "outbox"), "scratch": str(root / "scratch"), "start_patch": str(root / "start")}
    (root / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(root / "lib.json"))
    return lib


def models_of(lib) -> dict:
    s = lib.model("S")
    lib.tokenizer(s)
    sp = lib.core.models.load("stage1_1b")
    M.load_state(sp, M.apply(lib.state("S"), p0_patch()))
    return {"S": s, "F": lib.model("F"), "S+P0": sp, "O": lib.model("O")}


def parse_of(lib, s, it: dict) -> tuple:
    d = lib._deciding(it)
    x, mask, _ = lib._decide(s, it, d["deciding_offset"])
    return x, mask, d


def head_cap(lib, m, p) -> H.HeadCapture:
    cap = H.HeadCapture(m)
    H.read_with(lambda: T.read(lib, m, p), cap)
    return cap


def carry(lib, host, p, z, w, heads, carried=None) -> float:
    rows = int(p[1][0].sum())
    e = H.events(heads, H.geometry(host), torch.ones(rows, dtype=torch.bool) if carried is None else carried, "cpu")
    return H.read_with(lambda: T.read(lib, host, p), H.HeadHybrid(host, z, w, e))["logodds"]


# ------------------------------------------------------------------------------------------------ registered failing inputs
class Flipped(H.HeadHybrid):
    """The head write difference with its sign flipped."""

    def fix(self, L, a_h, w_h):
        return -super().fix(L, a_h, w_h)


class FromHybrid(H.HeadHybrid):
    """The donor's head input taken from the hybrid run in place of the donor's stored clean run."""

    def fix(self, L, a_h, w_h):
        e = self.events[L].to(a_h.dtype)
        return (a_h * e) @ self.w_d[L].T - (a_h * e) @ w_h.T


class NormFirst(H.HeadHybrid):
    """The correction added after post_attention_layernorm in place of before it."""

    def install(self, L, layer):
        seen = {}

        def grab(mod, args, out):
            self.calls += 1
            seen.update(z=args[0][0], w=mod.weight)
        self.handles.append(layer.self_attn.o_proj.register_forward_hook(grab))
        self.handles.append(layer.post_attention_layernorm.register_forward_hook(lambda mod, args, out: out + self.fix(L, seen["z"], seen["w"])[None]))


class EmptyIsAll(H.HeadHybrid):
    """An empty head set read as every head."""

    def fix(self, L, a_h, w_h):
        e = (self.events[L] if self.events.any() else torch.ones_like(self.events[L])).to(a_h.dtype)
        return (self.a_d[L] * e) @ self.w_d[L].T - (a_h * e) @ w_h.T


# ------------------------------------------------------------------------------------------------ tests
def test_helpers():
    """Spans, row maps, placing a donor's rows, the stratified split, both frozen readings, the hypergeometric tail."""
    mask = torch.tensor([[True, False, True, True, False, False]])
    check("patch_spans: BOS (0, 0), then each patch up to its boundary; bytes after the last boundary are in no row",
          H.patch_spans(mask) == [(0, 0), (0, 2), (2, 3)])
    to_bytes = {1: b"ab", 2: b"c", 3: b"de"}
    spans = H.token_spans([9, 1, 2, 3], to_bytes)
    check("token_spans and row_map: rows matched by equal byte spans only", spans == [(0, 0), (0, 2), (2, 3), (3, 5)]
          and H.row_map(spans, H.patch_spans(mask)) == {0: 0, 1: 1, 2: 2})
    z = {0: torch.arange(6.0).view(3, 2)}
    placed, carried = H.at_rows(z, 4, {0: 0, 2: 2, 3: 1})
    check("at_rows: the donor's rows at the host's matched rows, zeros elsewhere, and the matched mask",
          torch.equal(placed[0], torch.tensor([[0.0, 1.0], [0.0, 0.0], [4.0, 5.0], [2.0, 3.0]])) and carried.tolist() == [True, False, True, True])
    e = H.events([(0, 1)], (2, 2, 2), torch.tensor([True, False]), "cpu")
    check("events: the carried head's columns at the carried rows only", e.shape == (2, 2, 4) and e[0, 0].tolist() == [False, False, True, True]
          and not e[0, 1].any() and not e[1].any())
    ids = [f"t:{TASKS[i % 3]}:{i}" for i in range(16)]
    task_of, unit_of = {i: i.split(":")[1] for i in ids}, {i: "u" + str(int(i.split(":")[2]) % 8) for i in ids}
    fit, test = H.split(ids, task_of, unit_of)
    item_split = [i for n, i in enumerate(sorted(ids)) if n % 2 == 0], [i for n, i in enumerate(sorted(ids)) if n % 2 == 1]
    check("split: disjoint halves covering every item; each unit, which recurs across tasks, on one side only; a split by item puts units "
          "on both sides (registered failing input)", sorted(fit + test) == sorted(ids) and not set(fit) & set(test) and fit and test
          and not H.units_across(fit, test, unit_of) and H.units_across(*item_split, unit_of), (fit, test))
    check("end_map: rows aligned from the deciding row backward over the shorter run", H.end_map(5, 3) == {4: 2, 3: 1, 2: 0} and H.end_map(2, 4) == {1: 3, 0: 2})
    rec = {"all": 1.0, "top": {256: {"logodds": 1.0}}, "bottom": {256: {"logodds": 1.0}}, "random": {0: {256: 1.0}, 1: {256: 1.0}}}
    bad = {**rec, "random": {0: {256: 1.0}, 1: {256: 1.0 + 1e-7}}}
    check("all_heads_gap: 0 when every all-heads set reads the same, above 0 when one differs by 1e-7 (registered failing input)",
          H.all_heads_gap([rec], 256) == 0.0 and H.all_heads_gap([rec, bad], 256) > 0.0)
    idx = T.draws(4)
    r0, ra = np.zeros(4), np.full(4, 10.0)
    top = {16: np.full(4, 9.0), 64: np.full(4, 9.5)}
    check("head_reading: a small set (top 16 at 0.9 of all heads, random 16 below)",
          H.head_reading(r0, ra, top, [np.ones(4)] * 3, idx)["reading"] == "a small set of heads carries it")
    check("head_reading: partly when a random 16 reaches the top 16 (registered failing input of the small-set branch)",
          H.head_reading(r0, ra, top, [np.ones(4), np.full(4, 9.0), np.ones(4)], idx)["reading"] == "partly")
    check("head_reading: spread when the top 64 stay below 0.8", H.head_reading(r0, ra, {16: np.ones(4), 64: np.full(4, 7.0)}, [np.ones(4)] * 3, idx)["reading"] == "spread")
    check("head_reading: not read when the all-heads change has its interval at or below 0",
          H.head_reading(r0, np.array([1.0, -1.0, 1.0, -1.0]), top, [np.ones(4)] * 3, idx)["reading"].startswith("not read"))
    check("o_reading: raise only above 0 and above the no-skill donor's interval",
          H.o_reading({"lo": 1.0}, {"hi": 0.5}) == "F's attention writes raise the token model"
          and H.o_reading({"lo": 1.0}, {"hi": 2.0}) != "F's attention writes raise the token model"
          and H.o_reading({"lo": -0.1}, {"hi": -1.0}) != "F's attention writes raise the token model")
    check("hypergeom_tail: P(overlap >= 0) is 1, the mean overlap of two random 16-sets of 256 is 1",
          abs(H.hypergeom_tail(16, 16, 256, 0) - 1) < 1e-12
          and abs(sum(x * (H.hypergeom_tail(16, 16, 256, x) - H.hypergeom_tail(16, 16, 256, x + 1)) for x in range(17)) - 1.0) < 1e-9)


def test_known(tmp: pathlib.Path):
    """Known answers 1, 2, 3 and 5b and the ranking on fakes, each beside its registered failing input."""
    items = dev_items()
    lib = boot(tmp, "two_core", items)
    ms = models_of(lib)
    S, Fm, O = ms["S"], ms["F"], ms["O"]
    tok = lib.tokenizer()
    q = [x for x in items if x["gold"] == SKILL_BYTE]
    rows = {k: [Z.decode(ms[k], tok, x) for x in q] for k in ("S", "F", "S+P0")}
    check("fakes: F and S + P0 answer every SKILL_BYTE item and S none", all(r["correct"] for r in rows["F"] + rows["S+P0"]) and not any(r["correct"] for r in rows["S"]))
    check("fakes: the head count is the real one", H.geometry(S) == (16, 16, 2) == H.geometry(O))
    p = parse_of(lib, S, q[0])
    capF, capS = head_cap(lib, Fm, p), head_cap(lib, S, p)
    hs = H.head_sum(capF, Fm, H.geometry(Fm))
    check("known answer 1: head writes sum to o_proj's output (relative below 1e-5), which is the norm's input exactly",
          hs["relative"] < H.TOL_SUM and hs["norm_input_gap"] == 0.0 and hs["bias"] is False, hs)
    rS, rF = T.read(lib, S, p)["logodds"], T.read(lib, Fm, p)["logodds"]
    w_f, w_s = H.o_weights(Fm), H.o_weights(S)
    heads = [(L, h) for L in range(16) for h in range(16)]
    check("known answer 2: the empty set and S's own heads leave S exactly", carry(lib, S, p, capF.z, w_f, []) == rS
          and carry(lib, S, p, capS.z, w_s, heads) == rS)
    rows_n = int(p[1][0].sum())
    check("known answer 2: an empty set read as every head fails it (registered failing input)",
          abs(H.read_with(lambda: T.read(lib, S, p), EmptyIsAll(S, capF.z, w_f, H.events([], H.geometry(S), torch.ones(rows_n, dtype=torch.bool), "cpu")))["logodds"] - rS) > APART)
    a_h, g, _, _ = H.grads_attn(lib, S, p)
    sc = H.head_scores(capF.z, a_h, g, w_f, w_s, H.geometry(S))
    top2 = {divmod(int(i), 16) for i in torch.topk(sc.flatten(), 2).indices}
    check("ranking: the two planted heads score first and no other head scores", top2 == set(zip(PLANT_LAYERS, PLANT_HEADS)) and int((sc != 0).sum()) == 2, top2)
    check("carry: the two planted heads give F's readout, as all heads do; one alone gives part of it",
          abs(carry(lib, S, p, capF.z, w_f, list(zip(PLANT_LAYERS, PLANT_HEADS))) - rF) < 1e-5 and abs(carry(lib, S, p, capF.z, w_f, heads) - rF) < 1e-5
          and rS < carry(lib, S, p, capF.z, w_f, [(PLANT_LAYERS[0], PLANT_HEADS[0])]) < rF - 1)

    lib = boot(tmp, "cross_core", items)        # rows read rows here, so a row shift and a wrong order show
    ms = models_of(lib)
    S, Fm, O = ms["S"], ms["F"], ms["O"]
    p = parse_of(lib, S, q[0])
    capF, cap = head_cap(lib, Fm, p), T.Capture(Fm)
    H.read_with(lambda: T.read(lib, Fm, p), cap)
    w_f, w_mlp = H.o_weights(Fm), {L: layer.mlp.down_proj.weight for L, layer in enumerate(T.body(Fm))}
    direct = H.read_with(lambda: T.read(lib, S, p), T.Hybrid(S, cap.a, w_mlp, torch.zeros(16, *cap.a[0].shape, dtype=torch.bool), cap.attn))["logodds"]
    allh = carry(lib, S, p, capF.z, w_f, heads)
    check("known answer 3: all heads equal tails_2's attention outputs written in (below 1e-3)", abs(allh - direct) < H.TOL_PATHS, (allh, direct))
    rows_n = int(p[1][0].sum())
    for cls in (Flipped, FromHybrid, NormFirst):
        r = H.read_with(lambda: T.read(lib, S, p), cls(S, capF.z, w_f, H.events(heads, H.geometry(S), torch.ones(rows_n, dtype=torch.bool), "cpu")))["logodds"]
        check(f"known answer 3: {cls.__doc__.strip()} fails it (registered failing input)", abs(r - direct) > H.TOL_PATHS, abs(r - direct))
    it = q[0]
    q_o = T.token_input(O.tok, Z, it, 0)
    capO = H.HeadCapture(O)
    rO = H.read_with(lambda: T.read_token(O, q_o), capO)["logodds"]
    spans = H.token_spans(q_o[0], Z.token_byte_map(O.tok))
    n = len(spans)
    for name, mapping, want in (("identity", H.row_map(spans, spans), True), ("rows one off", {r: max(r - 1, 0) for r in range(n)}, False)):
        z, carried = H.at_rows(capO.z, n, mapping)
        r = H.read_with(lambda: T.read_token(O, q_o), H.HeadHybrid(O, z, H.o_weights(O), H.events(heads, H.geometry(O), carried, "cpu")))["logodds"]
        if want:
            check("known answer 5b: O's heads into O at matched rows leave O exactly, every row matched", r == rO and bool(carried.all()))
        else:
            check("known answer 5b: O's rows one off fail it (registered failing input)", abs(r - rO) > APART, abs(r - rO))

    lib = boot(tmp / "control", "cross_core", items)        # the another-item control: another item's head inputs, rows aligned from the end
    ms = models_of(lib)
    S, Fm = ms["S"], ms["F"]
    i, j = q[1], next(x for x in q[2:] if x["task"] == q[1]["task"] and x["context"] != q[1]["context"])
    pi, pj = parse_of(lib, S, i), parse_of(lib, S, j)
    zi, zj = head_cap(lib, Fm, pi).z, head_cap(lib, Fm, pj).z
    ri, rj = int(pi[1][0].sum()), int(pj[1][0].sum())
    placed, carried = H.at_rows(zj, ri, H.end_map(ri, rj))
    own, other = carry(lib, S, pi, zi, H.o_weights(Fm), heads), carry(lib, S, pi, placed, H.o_weights(Fm), heads, carried)
    check("another item, rows aligned from the end: where head inputs depend on the item (CrossBolmo, every head carried), the heads "
          "carried from another item's run read differently from this item's own", abs(own - other) > APART and int(carried.sum()) == min(ri, rj), (own, other))

    lib = boot(tmp, "scale_core", items)
    s = lib.model("S")
    lib.tokenizer(s)
    p = parse_of(lib, s, q[0])
    hs = H.head_sum(head_cap(lib, s, p), s, H.geometry(s))
    check("known answer 1: an attention whose output is not o_proj's fails it (registered failing input)", hs["norm_input_gap"] > 0.0, hs)


def prepare(tmp: pathlib.Path, core: str, f_rows_core=None) -> dict:
    """The files a job run reads, from fakes on `core`: dev and published items, S's and F's stored decode rows (F's from `f_rows_core`
    when given: a skilled F's rows beside a no-skill F), O's stored token_decode rows on the published items, a tails_2 file whose per-item
    readouts are this core's own (host, donor and attention outputs alone through tails_2's code), and P0's commit folder."""
    items, pub = dev_items(), published_items()
    root = tmp / core
    root.mkdir()
    I.write_set(root / "dev.jsonl", items)
    I.write_set(root / "published.jsonl", pub)
    lib = boot(root, core, items)
    ms = models_of(lib)
    tok = lib.tokenizer()
    pd.DataFrame([Z.decode(ms["S"], tok, x) for x in items]).to_parquet(root / "rows_S.parquet")
    pd.DataFrame([Z.token_decode(ms["O"], ms["O"].tok, x) for x in pub]).to_parquet(root / "rows_O.parquet")
    q = [x for x in items if x["gold"] == SKILL_BYTE]
    recs = []
    for d in ("F", "S+P0"):
        for x in q:
            p = parse_of(lib, ms["S"], x)
            cap = T.Capture(ms[d])
            rd = H.read_with(lambda: T.read(lib, ms[d], p), cap)["logodds"]
            w_mlp = {L: layer.mlp.down_proj.weight for L, layer in enumerate(T.body(ms[d]))}
            attn = H.read_with(lambda: T.read(lib, ms["S"], p), T.Hybrid(ms["S"], cap.a, w_mlp, torch.zeros(16, *cap.a[0].shape, dtype=torch.bool), cap.attn))
            recs.append({"id": x["id"], "donor": d, "readout_host": T.read(lib, ms["S"], p)["logodds"], "readout_donor": rd, "readout_attn": attn["logodds"]})
    (root / "tails.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    folder = p0_run(root, "p0", p0_patch(), lib)
    if f_rows_core is not None:
        lib = boot(root / "skilled", f_rows_core, items)
        ms = models_of(lib)
        tok = lib.tokenizer()
    pd.DataFrame([Z.decode(ms["F"], tok, x) for x in items]).to_parquet(root / "rows_F.parquet")
    return {"root": root, "p0": folder}


def run_job(files: dict, name: str, core: str, *extra, tails=None, rows_o=None) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_heads", "--core", f"{MODULE}:{core}", "--dev", str(root / "dev.jsonl"),
           "--published", str(root / "published.jsonl"), "--rows-s", str(root / "rows_S.parquet"), "--rows-f", str(root / "rows_F.parquet"),
           "--rows-o", str(rows_o or root / "rows_O.parquet"), "--tails", str(tails or root / "tails.jsonl"), "--p0", str(files["p0"]),
           "--out", str(out / "out"), "--work", str(out / "work"), "--n2", "6", *extra]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def failed(m: dict) -> list:
    return [k for k, v in m["steps"]["part_a"]["gates"].items() if not v] if "part_a" in m["steps"] else []


def test_jobs(tmp: pathlib.Path):
    """The job end to end: the two-head pair, F's parse skewed on 'z' prompts (gates pass, known answer 7 at 0; halves by unit; F's order
    puts the two heads first on the fit half, k = 2 reaches the all-heads change on the test half, random 2 do not; "a small set"; the
    another-item control beside the top 16; part 2 drops the items whose shared row set is under half of O's rows, F raises O at the shared
    rows, S does not, O + P0 does; readings on all items and on those whose deciding token is carried); the spread pair
    ("spread"); the no-skill donor (part 1 not read, part 2 "do not raise"); then one run per stop: an attention whose output is not o_proj's
    (1), a tails_2 readout that differs (4), a stored O row that differs (5a), a train-mode forward that differs (6), a root that differs."""
    heads = [(L, h) for L in range(16) for h in range(16)]
    perms = [random.Random(f"{H.SEED}:heads:random:{s}").sample(heads, len(heads)) for s in range(H.SEEDS)]
    planted = set(zip(PLANT_LAYERS, PLANT_HEADS))
    check("the job's random 16-sets do not hold both planted heads (so the small-set branch can be read on this fake)",
          all(not planted <= set(p[:16]) for p in perms) and all(not planted <= set(p[:2]) for p in perms))
    files = prepare(tmp, "skew_core")
    res, m = run_job(files, "two", "skew_core", "--n2", "20")
    st = m["steps"]
    check("job, two heads: exits 0 with its marker; every gate passes, known answer 7 at exactly 0; roots equal",
          res.returncode == 0 and "BYTEGRAFT_HEADS_OK" in res.stdout and st["part_a"]["pass"] and not failed(m) and st["models"]["roots_equal"]
          and st["all_heads_gate"]["gaps"] == {"F": 0.0, "S+P0": 0.0}, res.stderr[-3000:])
    halves, unit_of = st["items"]["part1"]["F"], {x["id"]: x["word_or_sentence"] for x in dev_items()}
    check("job: part 1's halves are split by unit; units recur across tasks in these items and none sits on both sides",
          st["items"]["part1_units_across_halves"] == {"F": [], "S+P0": []} and not H.units_across(halves["fit"], halves["test"], unit_of)
          and any(sum(unit_of[i] == u for i in halves["fit"]) == 2 for u in set(unit_of.values())), halves)
    p1 = st["part1_F"]
    order = [tuple(x) for x in st["part1_F_fit"]["order"]]
    check("job, two heads: F's fixed order puts the two planted heads first (fit half); k = 2 reaches the all-heads change on the test half "
          "and the random 2 do not; the reading is 'a small set of heads carries it'",
          set(order[:2]) == planted and abs(p1["top"]["2"]["share_of_all_heads"]["share"] - 1) < 1e-4 and p1["smallest_k"]["0.8"] == 2
          and all(p1["random"][str(s)]["2"]["hi"] < p1["top"]["2"]["readout"]["lo"] for s in range(H.SEEDS))
          and p1["reading"]["reading"] == "a small set of heads carries it", (order[:4], p1["reading"]))
    check("job, two heads: the top 16 list carries fit scores and single-head carries; the two planted heads carry, the next do not",
          len(p1["top16"]) == 16 and all(x["single_carry"]["mean"] > 1 for x in p1["top16"][:2]) and all(abs(x["single_carry"]["mean"]) < 1e-6 for x in p1["top16"][2:]))
    ctl = p1["top16_another_item"]
    check("job: the top 16 carried from another item of the same task, rows aligned from the end, is printed beside the top 16; on this fake "
          "the planted heads' inputs do not depend on the item, so it reads as the top 16 do", ctl["label"] == "another item, rows aligned from the end"
          and ctl["items"] + p1["items_without_another"] == p1["test_items"] and abs(ctl["readout"]["mean"] - ctl["top16_same_items"]["mean"]) < 1e-4, ctl)
    check("job, two heads: S + P0's top head is its one changed head", tuple(st["part1_S+P0_fit"]["order"][0]) == (PLANT_LAYERS[0], PLANT_HEADS[0]))
    ov = st["overlap_top16"]
    check("job: the overlap of F's and P0's top 16 is printed against 1 expected, with its hypergeometric tail",
          ov["expected"] == 1.0 and 0.0 <= ov["p_at_least_observed"] <= 1.0 and [PLANT_LAYERS[0], PLANT_HEADS[0]] in ov["shared"])
    items, p2 = st["items"], st["part2"]
    recs2 = [json.loads(x) for x in (files["root"] / "job_two" / "out" / "part2_items.jsonl").read_text().splitlines()]
    zany = sorted(x["id"] for x in dev_items() if "zany" in x["context"])
    check("job, part 2: where F's parse differs from S's (the 'z' prompts) the shared row set holds under half of O's rows and the item is "
          "dropped and counted (registered failing input); kept items carry both donors at one row set, at least half of O's rows",
          items["part2_dropped"] == {"shared rows below half of O's": 4} and sorted(items["part2_dropped_ids"]) == zany and len(recs2) == p2["items"] == 10
          and all(H.SHARED_MIN <= r["shared_share"] <= min(r["matched_F"], r["matched_S"]) for r in recs2), (items["part2_dropped"], p2["items"]))
    a2 = p2["all_items"]
    check("job, two heads, part 2: F's heads at the shared rows raise O, S's (no skill) do not change it, O + P0 raises it; the top 2 of F's "
          "order give the all-heads change; the reading is printed for all items and again for the items whose deciding token is carried",
          p2["reading"] == "F's attention writes raise the token model" and abs(a2["change"]["all_S"]["mean"]) < 1e-5 and a2["change"]["O+P0"]["lo"] > 0
          and abs(a2["top"]["2"]["share_of_all_heads"]["share"] - 1) < 1e-4 and p2["items_deciding_carried"] == sum(r["deciding_carried"] for r in recs2)
          and (p2["reading_deciding_carried"] is None) == (p2["items_deciding_carried"] == 0) and "norm_gains" in p2 and "conditions_on" in p2,
          (p2["reading"], p2["reading_deciding_carried"], p2["items_deciding_carried"]))
    lines = {f: len((files["root"] / "job_two" / "out" / f).read_text().splitlines()) for f in ("part1_items.jsonl", "part2_items.jsonl")}
    want = {"part1_items.jsonl": sum(len(items["part1"][d]["test"]) for d in H.DONORS), "part2_items.jsonl": 10}
    check("job: one line per part 1 test item and donor, one per part 2 item", lines == want, (lines, want))

    res, m = run_job(prepare(tmp, "spread_core"), "spread", "spread_core")
    check("job, spread: exits 0 and part 1's reading for F is 'spread' (the top 64 stay below 0.8 of all heads)",
          res.returncode == 0 and m["steps"]["part1_F"]["reading"]["reading"] == "spread", (res.stderr[-2000:], m["steps"].get("part1_F", {}).get("reading")))
    res, m = run_job(prepare(tmp, "none_core", f_rows_core="two_core"), "none", "none_core")
    check("job, no-skill donor: exits 0; part 1 is not read (no all-heads change); part 2 says F's writes do not raise O",
          res.returncode == 0 and m["steps"]["part1_F"]["reading"]["reading"].startswith("not read")
          and m["steps"]["part2"]["reading"] == "F's attention writes do not raise the token model", res.stderr[-2000:])

    res, m = run_job(prepare(tmp, "scale_core"), "scale", "scale_core")
    check("job: an attention whose output is not o_proj's fails known answer 1 alone and stops non-zero (registered failing input)",
          res.returncode != 0 and failed(m) == ["1 head writes sum to the attention output, which is the norm's input"], res.stderr[-2000:])
    recs = [json.loads(x) for x in (files["root"] / "tails.jsonl").read_text().splitlines()]
    recs[3]["readout_attn"] += 0.01
    (files["root"] / "tails_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    res, m = run_job(files, "tails_bad", "skew_core", tails=files["root"] / "tails_bad.jsonl")
    check("job: a tails_2 readout 0.01 off fails known answer 4 alone and stops non-zero (registered failing input)",
          res.returncode != 0 and failed(m) == ["4 all heads, host and donor reproduce tails_2"], res.stderr[-2000:])
    o = pd.read_parquet(files["root"] / "rows_O.parquet")
    o.loc[0, "generated"] = b"zz"
    o.to_parquet(files["root"] / "rows_O_bad.parquet")
    res, m = run_job(files, "o_bad", "skew_core", rows_o=files["root"] / "rows_O_bad.parquet")
    check("job: a stored O row that differs fails known answer 5a and stops non-zero before part A (registered failing input)",
          res.returncode != 0 and m["steps"]["o_known"]["differ"] and "part_a" not in m["steps"], res.stderr[-2000:])
    res, m = run_job(prepare(tmp, "shift_core"), "shift", "shift_core")
    check("job: a train-mode forward whose log-odds differs fails known answer 6 alone and stops non-zero (registered failing input)",
          res.returncode != 0 and failed(m) == ["6 the gradient pass reads S's clean log-odds within 1e-3"], res.stderr[-2000:])
    wrong = p0_run(files["root"], "p0_wrong", p0_patch(), None, root="0" * 64)
    res, m = run_job({**files, "p0": wrong}, "root", "skew_core")
    check("job: a commit root that differs stops the job before any item is read (registered failing input)",
          res.returncode != 0 and m["steps"]["models"]["roots_equal"] is False and "items" not in m["steps"], res.stderr[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_heads", a.out)
    torch.set_num_threads(4)
    test_helpers()
    print(f"test_helpers: {COUNT['checks']}", flush=True)
    for fn in (test_known, test_jobs):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_HEADS_OK")


if __name__ == "__main__":
    main()
