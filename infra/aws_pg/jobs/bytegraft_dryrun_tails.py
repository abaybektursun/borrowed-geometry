"""BYTEGRAFT `tails_1` dry run (`bytegraft_tails.py`): its known answers and registered failing inputs on fakes. No weights, no GPU, no
network, tiny tensors only.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_tails --out <dir>

The fakes extend `bytegraft_dryrun_core`'s, imported and not edited: Bolmo's patch rows (`PooledSkillBolmo`) through body layers in
Bolmo's reordered-norm form (`TailBody`: the MLP a module, RMSNorms with gains on the attention's and the MLP's outputs,
`modeling_bolmo.py:298-300, 333-355`), and O's stand-in on token rows with the same layers (`TailToken`). `PlantBolmo` is the planted
pair: F and S differ in exactly three neurons. Prints BYTEGRAFT_DRYRUN_TAILS_OK.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from infra.aws_pg.jobs import bytegraft_tails as T
from infra.aws_pg.jobs.bytegraft_dryrun_core import (COUNT, H_SIZE, I_SKILL, N_BODY_LAYERS, SKILL_BYTE, FakeTokenTok, HeadAttention,
                                                     PointerTokenTok, PooledSkillBolmo, RMSGain, check, item, raises, rotary)
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

PLANT_LAYERS, PLANT_NEURONS, BIAS_NEURON, SIDE, KEY = (3, 8, 12), (5, 17, 40), 63, 6, 7
GAIN, EXACT, APART = 6.0, 1e-5, 1e-3
MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_tails"
TASKS = ("spell", "del_word", "sub_word")
FAKE_MS = "1,2,3,4,16,64"


# ------------------------------------------------------------------------------------------------ fakes
class TailRMS(RMSGain):
    """`RMSGain` (Bolmo's RMSNorm with a gain, `modeling_bolmo.py:81-86`) with the attribute the real norms carry, the 1e-6 it adds."""

    def __init__(self, n: int):
        super().__init__(n)
        self.variance_epsilon = 1e-6


class TailMLP(nn.Module):
    """Bolmo's MLP at the fake's size (`modeling_bolmo.py:287-300`): down_proj(SiLU(gate_proj(x)) * up_proj(x)). `bias` gives the down
    projection a bias, check 1's registered failing input."""

    def __init__(self, bias: bool):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(H_SIZE, I_SKILL, bias=False), nn.Linear(H_SIZE, I_SKILL, bias=False)
        self.down_proj = nn.Linear(I_SKILL, H_SIZE, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TailBody(nn.Module):
    """Bolmo's body layer in its reordered-norm form (`modeling_bolmo.py:333-355`): h + post_attention_layernorm(attn(h)), then
    h + post_feedforward_layernorm(mlp(h)), no norm on either input."""

    def __init__(self, bias: bool = False):
        super().__init__()
        self.self_attn, self.mlp = HeadAttention(), TailMLP(bias)
        self.post_attention_layernorm, self.post_feedforward_layernorm = TailRMS(H_SIZE), TailRMS(H_SIZE)

    def forward(self, h):
        a, _ = self.self_attn(hidden_states=h, position_embeddings=rotary(h.shape[1], h.device), attention_mask=None)
        h = h + self.post_attention_layernorm(a)
        return h + self.post_feedforward_layernorm(self.mlp(h))


class PlantBolmo(PooledSkillBolmo):
    """The planted pair, on Bolmo's patch rows. Every byte holds 1 at coordinate 0 and -3 at KEY; no module writes coordinate 0, no gate or
    up row reads SIDE or KEY, and the head reads KEY into SKILL_BYTE's two classes alone and SIDE into none. At each layer of
    PLANT_LAYERS every down column is zero but two: BIAS_NEURON writes SIDE and the layer's planted neuron writes KEY, so that layer's MLP
    output lives in SIDE and KEY (post_feedforward_layernorm's gain on KEY is GAIN). BIAS_NEURON reads coordinate 0 in S and F alike; the
    planted neurons read it in F, and their gate and up rows are zero in S. So F and S differ in exactly those three neurons and nothing
    reads what they write but the head. With every o projection zero no row reads another, so only the deciding row's events reach the
    readout: the three planted events there carry the score, and adding them gives F's readout. CROSS: random o projections (rows read
    earlier rows). SKEW: F's boundary predictor flips S's bit at every 'z'. BIAS: down projections with a bias."""
    CROSS, SKEW, BIAS = False, False, False

    def __init__(self, skill: bool):
        super().__init__(False)
        torch.manual_seed(6)
        self.model.layers = nn.ModuleList(TailBody(self.BIAS) for _ in range(N_BODY_LAYERS))
        q = ord(SKILL_BYTE) + Z.OFFSET
        with torch.no_grad():
            self.model.local_encoder.byte_embedding.weight[:, SIDE] = 0.0
            for layer in self.model.layers:
                for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj, layer.self_attn.o_proj):
                    lin.weight.mul_(0.3)
                if not self.CROSS:
                    layer.self_attn.o_proj.weight.zero_()
                layer.self_attn.o_proj.weight[[0, SIDE, KEY]] = 0.0
                layer.mlp.down_proj.weight[[0, SIDE, KEY]] = 0.0
                layer.mlp.gate_proj.weight[:, [SIDE, KEY]] = 0.0
                layer.mlp.up_proj.weight[:, [SIDE, KEY]] = 0.0
            row = torch.zeros(H_SIZE)
            row[0] = 3.0
            for L, n in zip(PLANT_LAYERS, PLANT_NEURONS):
                layer = self.model.layers[L]
                layer.mlp.down_proj.weight.zero_()
                layer.mlp.down_proj.weight[SIDE, BIAS_NEURON] = 1.0
                layer.mlp.down_proj.weight[KEY, n] = 1.0
                layer.mlp.gate_proj.weight[BIAS_NEURON] = row
                layer.mlp.up_proj.weight[BIAS_NEURON] = row
                layer.mlp.gate_proj.weight[n] = row if skill else 0.0 * row
                layer.mlp.up_proj.weight[n] = row if skill else 0.0 * row
                layer.post_feedforward_layernorm.weight[KEY] = GAIN
            self.lm_head.weight[:, [SIDE, KEY]] = 0.0
            self.lm_head.weight[[q, q + Z.BOUNDARY]] = 0.0
            self.lm_head.weight[[q, q + Z.BOUNDARY], KEY] = 3.0
        if self.SKEW and skill:
            base = self.model.prefill_boundary_prediction_forward

            def predictor(ids, expanded_input_ids=None):
                z = base(ids, expanded_input_ids=expanded_input_ids).clone()
                at = ids == ord("z") + Z.OFFSET
                z[at] = ~z[at]
                return z
            self.model.prefill_boundary_prediction_forward = predictor
        self.eval()


class CrossBolmo(PlantBolmo):
    CROSS = True


class SkewBolmo(PlantBolmo):
    SKEW = True


class BiasBolmo(PlantBolmo):
    BIAS = True


class TailToken(nn.Module):
    """O's stand-in: token rows through 16 `TailBody` layers (OLMo-2's layer has the same reordered norm, `modeling_olmo2.py:228-258`),
    a final RMSNorm and a head over FakeTokenTok's ids."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(8)
        self.tok = FakeTokenTok()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(304, H_SIZE)
        self.model.layers = nn.ModuleList(TailBody() for _ in range(N_BODY_LAYERS))
        self.model.norm = TailRMS(H_SIZE)
        self.lm_head = nn.Linear(H_SIZE, 304, bias=False)
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, use_cache=False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


def make_core(cls):
    """The real core modules with `cls` as S (no skill) and F (the skill) and `TailToken` as O."""
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    models.load = lambda key, device="cpu", dtype=torch.float32: (TailToken() if key == "token_1b" else cls(key == "final_1b")).to(device=device, dtype=dtype).eval()
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def plant_core():
    return make_core(PlantBolmo)


def cross_core():
    return make_core(CrossBolmo)


def skew_core():
    return make_core(SkewBolmo)


def bias_core():
    return make_core(BiasBolmo)


def plant_items() -> list:
    """Twelve items whose gold is SKILL_BYTE, four with a 'z' in the prompt, and one whose gold is 'W', which no model writes."""
    out = [item(f"Say the letter for case {c}", SKILL_BYTE, TASKS[i % 3], c, i) for i, c in enumerate("abcdefghijkl")]
    out += [item(f"Say the zany letter for case {c}", SKILL_BYTE, TASKS[i % 3], c, 20 + i) for i, c in enumerate("mnop")]
    return out + [item("Say the letter for case w", "W", "spell", "w", 40)]


def p0_patch() -> M.Patch:
    """P0 for the fakes: F's gate and up rows of the planted neuron of layer PLANT_LAYERS[0] (coordinate 0, value 3) written into S."""
    idx, val = np.array([PLANT_NEURONS[0] * H_SIZE], dtype=np.int64), np.array([3.0], dtype=np.float32)
    ops = [{"op": "sparse", "tensor": f"model.layers.{PLANT_LAYERS[0]}.mlp.{k}.weight", "idx": f"i{j}", "values": f"v{j}"}
           for j, k in enumerate(("gate_proj", "up_proj"))]
    return M.Patch(ops, {"i0": idx, "v0": val, "i1": idx, "v1": val})


def boot(tmp: pathlib.Path, core: str, items: list):
    """A fresh helper library booted on one of this file's cores, `items` its dev set."""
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


def downs(m) -> dict:
    return {L: layer.mlp.down_proj.weight for L, layer in enumerate(T.body(m))}


def read_with(lib, m, p, hooks) -> float:
    with hooks:
        r = T.read(lib, m, p)
    check(f"{type(hooks).__name__}: one call per body layer", hooks.calls == N_BODY_LAYERS, hooks.calls)
    return r["logodds"]


def full(cap, value: bool):
    return torch.full((N_BODY_LAYERS, *cap.a[0].shape), value, dtype=torch.bool)


# ------------------------------------------------------------------------------------------------ registered failing inputs
class Flipped(T.Hybrid):
    """The write difference with its sign flipped."""

    def fix(self, L, a_h, w_h):
        return -super().fix(L, a_h, w_h)


class FromHybrid(T.Hybrid):
    """The donor's activation taken from the hybrid run in place of the donor's stored clean run."""

    def fix(self, L, a_h, w_h):
        e = self.events[L].to(a_h.dtype)
        return (a_h * e) @ self.w_d[L].T - (a_h * e) @ w_h.T


class NormFirst(T.Hybrid):
    """The norm applied before the correction: the correction added to post_feedforward_layernorm's output."""

    def install(self, L, layer):
        seen = {}

        def grab(mod, args, out):
            self.calls += 1
            seen.update(a=args[0][0], w=mod.weight)
        self.handles.append(layer.mlp.down_proj.register_forward_hook(grab))
        self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(lambda mod, args, out: out + self.fix(L, seen["a"], seen["w"])[None]))


class EmptyIsAll(T.Hybrid):
    """An empty event set read as every event."""

    def fix(self, L, a_h, w_h):
        e = (self.events[L] if self.events.any() else torch.ones_like(self.events[L])).to(a_h.dtype)
        return (self.a_d[L] * e) @ self.w_d[L].T - (a_h * e) @ w_h.T


# ------------------------------------------------------------------------------------------------ tests
def test_planted(tmp: pathlib.Path):
    """The planted pair: the score ranking returns the three planted neurons at the deciding row and nothing else scores; M = 3 gives F's
    readout, as every event does; each registered failing input of the hybrid misses it, and the flipped write difference ranks other
    events first."""
    items = plant_items()
    lib = boot(tmp, "plant_core", items)
    ms = models_of(lib)
    S, Fm = ms["S"], ms["F"]
    tok = lib.tokenizer()
    rows = {k: [Z.decode(ms[k], tok, x) for x in items] for k in ("S", "F", "S+P0")}
    q = [i for i, x in enumerate(items) if x["gold"] == SKILL_BYTE]
    check("planted fake: F and S + P0 answer every SKILL_BYTE item, S none, no model the 'W' item",
          all(rows["F"][i]["correct"] and rows["S+P0"][i]["correct"] and not rows["S"][i]["correct"] for i in q)
          and not any(rows[k][-1]["correct"] for k in rows), {k: [r["generated"] for r in v] for k, v in rows.items()})
    p = parse_of(lib, S, items[0])
    R = int(p[1][0].sum())
    cap = T.Capture(Fm)
    with cap:
        rF = T.read(lib, Fm, p)["logodds"]
    rS = T.read(lib, S, p)["logodds"]
    a_h, g, lo, lo_check = T.host_grads(lib, S, p)
    check("host_grads: the differentiated log-odds is `_gold_logodds` of the same logits and S's clean readout",
          abs(lo - lo_check) < 1e-9 and abs(lo - rS) < EXACT, (lo, lo_check, rS))
    sc, sz = T.scores(cap.a, a_h, g, downs(Fm), downs(S))
    planted = {(L, R - 1, n) for L, n in zip(PLANT_LAYERS, PLANT_NEURONS)}

    def where(idx) -> set:
        return {(i // (R * I_SKILL), i // I_SKILL % R, i % I_SKILL) for i in idx.tolist()}
    top3 = torch.topk(sc.flatten(), 3).indices
    check("planted: the score ranking returns the three planted neurons at the deciding row, and no other event scores",
          where(top3) == planted and int((sc != 0).sum()) == 3 and bool((sc.flatten()[top3] > 0).all()), where(top3))
    nz = (sz != 0).nonzero().tolist()
    check("planted: the write-difference size is nonzero at the planted neurons on every row and nowhere else, |a_D| · ‖W_D[:, n]‖ there",
          {(L, n) for L, _, n in nz} == set(zip(PLANT_LAYERS, PLANT_NEURONS)) and len(nz) == 3 * R
          and all(abs(float(sz[L, r, n].detach()) - abs(float(cap.a[L][r, n]))) < 1e-4 for L, r, n in nz))
    three, every = T.events_of(top3, sc.shape), full(cap, True)
    r3 = read_with(lib, S, p, T.Hybrid(S, cap.a, downs(Fm), three))
    r_all = read_with(lib, S, p, T.Hybrid(S, cap.a, downs(Fm), every))
    check("planted: M = 3 gives F's readout, as every event does, far above S's", abs(r3 - rF) < EXACT and abs(r_all - rF) < EXACT and rF - rS > 5,
          (r3, r_all, rF, rS))
    for cls in (Flipped, FromHybrid, NormFirst):
        check(f"planted: {cls.__doc__.strip()} misses F's readout at M = 3 (registered failing input)",
              abs(read_with(lib, S, p, cls(S, cap.a, downs(Fm), three)) - rF) > APART)
    flip, _ = T.scores(a_h, cap.a, g, downs(S), downs(Fm))
    check("planted: the score with the write difference's sign flipped ranks none of the planted events first (registered failing input)",
          not where(torch.topk(flip.flatten(), 3).indices) & planted)
    sp = ms["S+P0"]
    cap_p = T.Capture(sp)
    with cap_p:
        rP = T.read(lib, sp, p)["logodds"]
    a_h, g, _, _ = T.host_grads(lib, S, p)
    scp, _ = T.scores(cap_p.a, a_h, g, downs(sp), downs(S))
    top1 = torch.topk(scp.flatten(), 1).indices
    check("planted: S + P0's one changed neuron is its top event, and adding it alone gives S + P0's readout",
          where(top1) == {(PLANT_LAYERS[0], R - 1, PLANT_NEURONS[0])}
          and abs(read_with(lib, S, p, T.Hybrid(S, cap_p.a, downs(sp), T.events_of(top1, scp.shape))) - rP) < EXACT)


def test_known_answers(tmp: pathlib.Path):
    """Part A's checks 1, 2, 3, 4 and 6 on the fake whose rows read earlier rows (CrossBolmo), each beside its registered failing input."""
    items = plant_items()[:3]
    lib = boot(tmp, "cross_core", items)
    ms = models_of(lib)
    S, Fm, O = ms["S"], ms["F"], ms["O"]
    p = parse_of(lib, S, items[0])
    caps = {}
    for k in ("S", "F", "S+P0"):
        caps[k] = T.Capture(ms[k])
        with caps[k]:
            T.read(lib, ms[k], p)
    tq = T.token_input(O.tok, Z, items[0], p[2]["deciding_offset"])
    caps["O"] = T.Capture(O)
    with caps["O"]:
        T.read_token(O, tq)
    dec = {k: T.decomposition(caps[k], downs(ms[k])) for k in caps}
    check("check 1: per-neuron writes sum to the MLP output below 1e-5 on S, F, S + P0 and O", all(v < T.TOL_SUM for v in dec.values()), dec)

    rS, rF = T.read(lib, S, p)["logodds"], T.read(lib, Fm, p)["logodds"]
    cap = caps["F"]
    none = read_with(lib, S, p, T.Hybrid(S, cap.a, downs(Fm), full(cap, False)))
    check("check 2: the empty set leaves S's readout", abs(none - rS) < T.TOL, (none, rS))
    check("check 2: an empty set read as every event fails it (registered failing input)",
          abs(read_with(lib, S, p, EmptyIsAll(S, cap.a, downs(Fm), full(cap, False))) - rS) > APART)
    same = read_with(lib, Fm, p, T.Hybrid(Fm, cap.a, downs(Fm), full(cap, True)))
    check("check 3: F's every event into F leaves F's readout", abs(same - rF) < T.TOL, (same, rF))
    shifted = {L: torch.roll(v, 1, 0) for L, v in cap.a.items()}
    check("check 3: the donor's stored rows one off fail it (registered failing input)",
          abs(read_with(lib, Fm, p, T.Hybrid(Fm, shifted, downs(Fm), full(cap, True))) - rF) > APART)
    every = read_with(lib, S, p, T.Hybrid(S, cap.a, downs(Fm), full(cap, True)))
    direct = read_with(lib, S, p, T.Replace(S, cap.out))
    check("check 4: every event equals the donor's MLP outputs written in, and here F's readout (the donors differ only in MLP neurons)",
          abs(every - direct) < T.TOL and abs(every - rF) < T.TOL and abs(rF - rS) > 1.0, (every, direct, rF, rS))
    for cls in (Flipped, FromHybrid, NormFirst):
        check(f"check 4: {cls.__doc__.strip()} fails it (registered failing input)",
              abs(read_with(lib, S, p, cls(S, cap.a, downs(Fm), full(cap, True))) - direct) > APART)

    for k, m, rd in (("S", S, lambda: T.read(lib, S, p)), ("O", O, lambda: T.read_token(O, tq))):
        sc = T.Scales(m)
        with sc:
            clean = rd()
        for held in (None, sc.s):
            sp = T.Sparse(m, "none", 5, {}, held)
            with sp:
                r = rd()
            check(f"check 6: {k}, part B's hooks with nothing zeroed leave the readout, norm {'held' if held else 'free'}",
                  abs(r["logodds"] - clean["logodds"]) < T.TOL and sp.calls == N_BODY_LAYERS)
        wrong = {L: sc.s[(L + 1) % N_BODY_LAYERS] for L in sc.s}
        with T.Sparse(m, "none", 5, {}, wrong):
            r = rd()
        check(f"check 6: {k}, the held scale taken from the next layer fails it (registered failing input)",
              abs(r["logodds"] - clean["logodds"]) > APART)

    lib = boot(tmp, "bias_core", items)          # last: the reload rebinds the library this test used above
    sb = lib.model("S")
    lib.tokenizer(sb)
    p, cap_b = parse_of(lib, sb, items[0]), T.Capture(sb)
    with cap_b:
        T.read(lib, sb, p)
    check("check 1: a down projection with a bias fails it (registered failing input)", T.decomposition(cap_b, downs(sb)) > 1e-3)


def test_part_b(tmp: pathlib.Path):
    """Part B's masks keep exactly what they name; the held norm uses the clean scale on the ablated output and the free one its own; the
    norm matters on the fake; KL of a read with itself is 0."""
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(5, I_SKILL, generator=gen)
    rand = {0: torch.rand(5, I_SKILL, generator=gen).topk(5, dim=-1).indices}
    sp = T.Sparse(None, "top", 5, rand, None)
    top = sp.mask(0, a)
    want = torch.zeros_like(a).scatter_(1, a.abs().sort(dim=-1, descending=True).indices[:, :5], 1.0)
    check("part B: 'top' keeps exactly the 5 strongest by |a| in each row", torch.equal(top, want))
    sp.how = "zero_top"
    check("part B: 'zero_top' keeps exactly the rest", torch.equal(sp.mask(0, a), 1.0 - want))
    sp.how = "random"
    check("part B: 'random' keeps exactly the drawn positions", torch.equal(sp.mask(0, a), torch.zeros_like(a).scatter_(1, rand[0], 1.0)))

    items = plant_items()[:2]
    lib = boot(tmp, "cross_core", items)
    S = models_of(lib)["S"]
    p = parse_of(lib, S, items[0])
    R = int(p[1][0].sum())
    sc = T.Scales(S)
    with sc:
        clean = T.read(lib, S, p)
    rand = {L: torch.rand(R, I_SKILL, generator=gen).topk(5, dim=-1).indices for L in range(N_BODY_LAYERS)}
    seen = {}
    layer = T.body(S)[5]
    for held in (False, True):
        with T.Sparse(S, "top", 5, rand, sc.s if held else None) as hk:
            h1 = layer.mlp.down_proj.register_forward_hook(lambda mod, args, out: seen.update(m=out[0].detach().clone()))
            h2 = layer.post_feedforward_layernorm.register_forward_hook(lambda mod, args, out: seen.update(n=out[0].detach().clone()))
            r = T.read(lib, S, p)
            h1.remove()
            h2.remove()
        w = layer.post_feedforward_layernorm.weight
        want = w * (seen["m"] * sc.s[5]) if held else w * (seen["m"] * torch.rsqrt(seen["m"].pow(2).mean(-1, keepdim=True) + 1e-6))
        check(f"part B: norm {'held' if held else 'free'}, layer 5's norm output is the gain times the kept MLP output times the "
              f"{'clean' if held else 'own'} 1/RMS", torch.allclose(seen["n"], want, atol=1e-6) and hk.calls == N_BODY_LAYERS)
        seen[held] = r["logodds"]
    check("part B: on this fake the norm matters, held and free reads differ", abs(seen[True] - seen[False]) > APART, seen)
    check("part B: KL of a read with itself is 0, of the held 'top' read against clean above 0",
          T.kl(clean, clean) == 0.0 and T.kl(clean, r) > 0.0)


def test_helpers():
    """token_input on a tokenizer with multi-byte tokens; choose's round robin and drops; top_stats and overlap on rows built by hand."""
    tok, to_bytes = PointerTokenTok(), Z.token_byte_map(PointerTokenTok())
    it = item("Delete the word \" sat \" from the sentence.", " the cat sat on the mat", "del_word", "w", 0)
    ok = True
    for j in range(len(it["gold"])):
        ids, t = T.token_input(tok, Z, it, j)
        head = b"".join(to_bytes[i] for i in ids[1:])
        start = len(head) - len(it["context"].encode())
        ok &= ids[0] == tok.bos_token_id and head[:len(it["context"].encode())] == it["context"].encode() \
            and head[len(it["context"].encode()):] == it["gold"].encode()[:start] and start <= j < start + len(to_bytes[t])
    check("token_input: BOS, the prompt's tokens, the gold's tokens before the one holding byte j, and that token", ok)
    check("token_input: some gold token holds several bytes", any(len(to_bytes[i]) > 1 for i in tok.encode(it["gold"])))
    raises("token_input: a byte past the gold raises", StopIteration, lambda: T.token_input(tok, Z, it, len(it["gold"])))

    order = ["a1", "b1", "a2", "c1", "a3", "b2"]
    task_of = {i: i[0] for i in order}
    seen = []
    chosen, dropped = T.choose(order, task_of, set(order) - {"c1"}, lambda i: seen.append(i) or i != "b1", 3)
    check("choose: round robin over tasks in order, an id refused by ok is dropped, an ineligible one never asked",
          chosen == ["a1", "a2", "b2"] and dropped == ["b1"] and seen == ["a1", "b1", "a2", "b2"], (chosen, dropped, seen))

    rows = [{"item": "x", "donor": "F", "L": 0, "r": 1, "n": 2, "score": 3.0}, {"item": "x", "donor": "F", "L": 0, "r": 0, "n": 2, "score": 1.0},
            {"item": "y", "donor": "F", "L": 0, "r": 1, "n": 2, "score": 2.0}, {"item": "y", "donor": "F", "L": 1, "r": 1, "n": 5, "score": 2.0}]
    st = T.top_stats([{"id": "x", "rows": 2}, {"id": "y", "rows": 2}], rows, 2)
    check("top_stats: distinct (L, n), layers, deciding-row shares and recurrence on hand-built rows",
          st["distinct_L_n_per_item"] == {"x": 1, "y": 2} and st["by_layer_count"] == [3, 1] and st["by_layer_score"] == [6.0, 2.0]
          and st["deciding_row_count_share_mean"] == 0.75 and abs(st["deciding_row_score_share_mean"] - 0.875) < 1e-12
          and st["top_recurring"][0] == [0, 2, 2] and st["score_share_on_top_recurring"] == 1.0, st)
    both = rows[:2] + [{**r, "donor": "S+P0"} for r in rows[:1]] + [{"item": "x", "donor": "S+P0", "L": 1, "r": 1, "n": 2, "score": 1.0}]
    ov = T.overlap(both, {"x": 2, "y": 2}, 2, 8)
    check("overlap: shared events and neurons of the two donors on items both hold, against a·b/U",
          ov["items"] == 1 and ov["per_item"]["x"] == {"Lrn": 1, "Lrn_expected": 2 * 2 / 32, "Ln": 1, "Ln_expected": 1 * 2 / 16, "Ln_sizes": [1, 2]}, ov)


def run_job(tmp: pathlib.Path, name: str, core: str, rows: dict, *extra) -> tuple:
    out = tmp / f"job_{name}"
    out.mkdir()
    for k, v in rows.items():
        pd.DataFrame(v).to_parquet(out / f"rows_{k}.parquet")
    root = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_tails", "--core", f"{MODULE}:{core}", "--dev", str(tmp / "dev.jsonl"),
           "--rows-s", str(out / "rows_S.parquet"), "--rows-f", str(out / "rows_F.parquet"), "--rows-p0", str(out / "rows_S+P0.parquet"),
           "--p0", str(tmp / "p0"), "--out", str(out / "out"), "--work", str(out / "work"), "--ms", FAKE_MS, *extra]
    res = subprocess.run(cmd, cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text()), out / "out"


def test_job(tmp: pathlib.Path):
    """The job end to end on the planted fakes with F's predictor skewed at 'z': items whose parse differs are dropped and counted; part A
    passes; F's crossing count is the three planted events and S + P0's its one; the ceiling is the donor's readout; the top 256 file and
    the overlap; part B on S, F and O. Then the stored F rows with the 'W' item marked right: check 5 fails and the job stops non-zero."""
    items = plant_items()
    I.write_set(tmp / "dev.jsonl", items)
    p0_patch().write(tmp / "p0")
    lib = boot(tmp, "skew_core", items)
    ms = models_of(lib)
    tok = lib.tokenizer()
    rows = {k: [Z.decode(ms[k], tok, x) for x in items] for k in ("S", "F", "S+P0")}
    zany = sorted(x["id"] for x in items if "zany" in x["context"])
    res, m, out = run_job(tmp, "skew", "skew_core", rows, "--n-items", "16", "--a-items", "2")
    st = m["steps"]
    check("job on fakes: exits 0 with its marker", res.returncode == 0 and "BYTEGRAFT_TAILS_OK" in res.stdout, res.stderr[-3000:])
    check("job: the items whose parse differs between F and S are dropped and counted, for F alone",
          sorted(st["items"]["dropped_parse_differs"]["F"]) == zany and st["items"]["dropped_parse_differs"]["S+P0"] == []
          and len(st["items"]["chosen"]["F"]) == 12 and len(st["items"]["chosen"]["S+P0"]) == 16, st["items"])
    check("job: part A passes every gate", st["part_a"]["pass"] and all(st["part_a"]["gates"].values()), st["part_a"]["gates"])
    ms_ = [int(x) for x in FAKE_MS.split(",")]
    cf, cp = st["part_c_F"], st["part_c_S+P0"]
    check("job: F's crossing count is three events (share 1 from M = 3, smallest M for 90% is 3) and its ceiling the donor's readout",
          abs(cf["score"]["share"][ms_.index(3)] - 1) < 1e-4 and cf["score"]["smallest_M"]["0.9"] == 3 and cf["score"]["share"][0] < 0.9
          and abs(cf["ceiling_share_of_donor_advantage"] - 1) < 1e-4, cf["score"])
    check("job: S + P0's crossing count is its one changed neuron", all(v == 1 for v in cp["score"]["smallest_M"].values())
          and abs(cp["score"]["share"][0] - 1) < 1e-4 and abs(cp["ceiling_share_of_donor_advantage"] - 1) < 1e-4, cp["score"])
    recur = {(L, n): c for L, n, c in cf["top256"]["top_recurring"]}
    check("job: F's planted neurons recur in all 12 items' top 256, and all its top score sits at the deciding row",
          all(recur.get(x) == 12 for x in zip(PLANT_LAYERS, PLANT_NEURONS)) and abs(cf["top256"]["deciding_row_score_share_mean"] - 1) < 1e-9,
          cf["top256"]["top_recurring"][:4])
    top = pd.read_parquet(out / "top256.parquet")
    check("job: top256.parquet holds 256 events per item and donor with the named columns",
          list(top.columns) == ["item", "donor", "L", "r", "n", "sign_a_d", "a_d", "a_h", "score"] and len(top) == 256 * 28
          and top.groupby(["item", "donor"]).size().eq(256).all())
    ov = st["overlap"]
    check("job: the overlap reads the 12 items both donors hold, and each shares the planted neuron of layer 3",
          ov["items"] == 12 and all(v["Ln"] >= 1 for v in ov["per_item"].values()), ov["mean"])
    lines = {f: (out / f).read_text().splitlines() for f in ("partB_items.jsonl", "partC_items.jsonl")}
    check("job: one line per part B read and per part C item", {k: len(v) for k, v in lines.items()} == {"partB_items.jsonl": 36, "partC_items.jsonl": 28})
    recs, cells = [json.loads(x) for x in lines["partB_items.jsonl"]], st["part_b"]["cells"]
    count = {(m_, f"{h}:{s}"): sum(bool(np.isfinite(r[f"{h}:{s}"]["logodds"]) and np.isfinite(r[f"{h}:{s}"]["kl"])) for r in recs if r["model"] == m_)
             for m_ in ("S", "F", "O") for h in T.CONDITIONS for s in ("free", "held")}
    check("job: part B on S, F and O, every cell read; reads whose logits are not finite are counted and left out of the means; KL at least "
          "0 where finite; the free norm keeps every read finite on these fakes",
          set(cells) == {"S", "F", "O"} and all(cells[m_][c]["finite"] == count[(m_, c)] and cells[m_][c]["of"] == 12 for m_, c in count)
          and all(cells[m_][c]["kl_mean_finite"] is None or cells[m_][c]["kl_mean_finite"] >= 0 for m_, c in count)
          and all(cells[m_][f"{h}:free"]["finite"] == 12 for m_ in cells for h in T.CONDITIONS),
          {m_: {c: cells[m_][c]["finite"] for c in cells[m_] if c != "clean_logodds_mean"} for m_ in cells})

    w = next(i for i, x in enumerate(items) if x["gold"] == "W")
    bad = {**rows, "F": [dict(r) for r in rows["F"]]}
    bad["F"][w].update(correct=True, generated=b"W", first_error=None)
    res, m, _ = run_job(tmp, "bad_rows", "plant_core", bad, "--n-items", "20", "--a-items", "2")
    st = m["steps"]
    check("job: F's stored rows naming an item it gets wrong fail check 5 on that item alone, and the job stops non-zero before part B "
          "(registered failing input)", res.returncode != 0 and st["part_a"]["gates"]["5 clean picks agree with the stored rows"] is False
          and [k for k, v in st["part_a"]["5_agree"].items() if not v] == [f"F:{items[w]['id']}"] and "part_b" not in st
          and m["status"].startswith("stopped"), res.stderr[-2000:])
    res, m, _ = run_job(tmp, "few_items", "plant_core", rows, "--n-items", "1", "--a-items", "2")
    gates = m["steps"]["part_a"]["gates"]
    check("job: one item per donor against two for checks 2 to 4 fails check 0 alone, and the job stops non-zero (registered failing input)",
          res.returncode != 0 and [k for k, v in gates.items() if not v] == ["0 every donor has items for checks 2 to 4"], gates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = pathlib.Path(a.out) / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.set_num_threads(4)
    test_helpers()
    print(f"test_helpers: {COUNT['checks']}", flush=True)
    for fn in (test_planted, test_known_answers, test_part_b, test_job):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print(f"checks: {COUNT['checks']}")
    print("BYTEGRAFT_DRYRUN_TAILS_OK")


if __name__ == "__main__":
    main()
