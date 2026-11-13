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
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
import torch.nn as nn
import torch.nn.functional as F

from infra.aws_pg.jobs import bytegraft_tails as T
from infra.aws_pg.jobs.bytegraft_dryrun_core import (COUNT, H_SIZE, I_SKILL, N_BODY_LAYERS, SKILL_BYTE, FakeTokenTok, HeadAttention,
                                                     PointerTokenTok, PooledSkillBolmo, RMSGain, check, item, raises, rotary)
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

PLANT_LAYERS, PLANT_NEURONS, BIAS_NEURON, SIDE, KEY, ATTN_LAYER = (3, 8, 12), (5, 17, 40), 63, 6, 7, 14
GAIN, EXACT, APART = 6.0, 1e-5, 1e-3
MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_tails"
TASKS = ("spell", "del_word", "sub_word")
FAKE_MS = "1,2,3,4,16,64"
GAPS: dict = {}             # the registered failing inputs' gaps for gates 4 and 7, printed beside TOL_PATHS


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
    block_type = "reordered_norm"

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


class TrainShiftBolmo(PlantBolmo):
    """Its train-mode forward scales the logits by 1.01, so the gradient pass reads another log-odds: gate 8's registered failing input."""

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        out = super().forward(input_ids, boundary_mask=boundary_mask, use_cache=use_cache)
        return SimpleNamespace(logits=out.logits * 1.01) if self.training else out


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


def train_shift_core():
    return make_core(TrainShiftBolmo)


class DriftBolmo(PlantBolmo):
    """A forward that runs again on an input and mask it has already seen swaps each byte's plain and boundary classes: the folded
    log-odds and the pick stay, every boundary bit a read chooses flips. `_decide` never repeats a mask on one input, so the parse filter
    passes, and the later clean reads disagree with their own parse: gate 9's registered failing input (a model whose forward drifts)."""

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        out = super().forward(input_ids, boundary_mask=boundary_mask, use_cache=use_cache)
        key = (tuple(input_ids[0].tolist()), tuple(boundary_mask[0].tolist()))
        seen = self.__dict__.setdefault("seen", set())
        if key in seen:
            return SimpleNamespace(logits=torch.cat([out.logits[..., Z.BOUNDARY:], out.logits[..., :Z.BOUNDARY]], -1))
        seen.add(key)
        return out


def drift_core():
    return make_core(DriftBolmo)


def plant_items() -> list:
    """Twelve items whose gold is SKILL_BYTE, four with a 'z' in the prompt, and one whose gold is 'W', which no model writes."""
    out = [item(f"Say the letter for case {c}", SKILL_BYTE, TASKS[i % 3], c, i) for i, c in enumerate("abcdefghijkl")]
    out += [item(f"Say the zany letter for case {c}", SKILL_BYTE, TASKS[i % 3], c, 20 + i) for i, c in enumerate("mnop")]
    return out + [item("Say the letter for case w", "W", "spell", "w", 40)]


def p0_patch(attn: bool, outside: bool) -> M.Patch:
    """P0 for the fakes: F's gate and up rows of the planted neuron of layer PLANT_LAYERS[0] (coordinate 0, value 3) written into S; with
    `attn` also o_proj[KEY, 0] = 0.5 at layer ATTN_LAYER, so S + P0's attention output differs from S's; with `outside` also the head's
    weight from KEY into SKILL_BYTE's two classes 3.5 in place of 3.0, a change outside the body (check 7's registered failing input)."""
    q = ord(SKILL_BYTE) + Z.OFFSET
    sites = [(f"model.layers.{PLANT_LAYERS[0]}.mlp.{k}.weight", [PLANT_NEURONS[0] * H_SIZE], [3.0]) for k in ("gate_proj", "up_proj")]
    sites += [(f"model.layers.{ATTN_LAYER}.self_attn.o_proj.weight", [KEY * H_SIZE], [0.5])] if attn else []
    sites += [("lm_head.weight", [q * H_SIZE + KEY, (q + Z.BOUNDARY) * H_SIZE + KEY], [3.5, 3.5])] if outside else []
    ops = [{"op": "sparse", "tensor": t, "idx": f"i{j}", "values": f"v{j}"} for j, (t, _, _) in enumerate(sites)]
    arrays = {k: v for j, (_, i, x) in enumerate(sites) for k, v in ((f"i{j}", np.array(i, dtype=np.int64)), (f"v{j}", np.array(x, dtype=np.float32)))}
    return M.Patch(ops, arrays)


def p0_run(tmp: pathlib.Path, name: str, patch: M.Patch, lib, root=None) -> pathlib.Path:
    """A stored commit folder <tmp>/<name>/commits/1/ holding `patch`, and <tmp>/<name>/commits.jsonl recording S + patch's state root
    (or `root`) for commit 1, as the scorer writes them."""
    folder = tmp / name / "commits" / "1"
    patch.write(folder)
    rec = {"event": "result", "kind": "commit", "n": 1, "state_root": root or M.state_root(M.apply(lib.state("S"), patch))}
    (tmp / name / "commits.jsonl").write_text(json.dumps({"event": "intent", "n": 1}) + "\n" + json.dumps(rec) + "\n")
    return folder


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


def sp_of(lib, patch: M.Patch):
    sp = lib.core.models.load("stage1_1b")
    M.load_state(sp, M.apply(lib.state("S"), patch))
    return sp


def models_of(lib, patch: M.Patch) -> dict:
    s = lib.model("S")
    lib.tokenizer(s)
    return {"S": s, "F": lib.model("F"), "S+P0": sp_of(lib, patch), "O": lib.model("O")}


def parse_of(lib, s, it: dict) -> tuple:
    d = lib._deciding(it)
    x, mask, _ = lib._decide(s, it, d["deciding_offset"])
    return x, mask, d


def downs(m) -> dict:
    return {L: layer.mlp.down_proj.weight for L, layer in enumerate(T.body(m))}


def read_with(lib, m, p, hooks) -> float:
    with hooks:
        r = T.read(lib, m, p)
    check(f"{type(hooks).__name__}: its calls per body layer", hooks.calls == N_BODY_LAYERS * hooks.per_layer, hooks.calls)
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


class ZeroedScale(T.Sparse):
    """The held scale taken from the zeroed output, which is what the free norm uses (W3's registered failing input)."""

    def scale(self, L, layer, a, kept):
        return super().scale(L, layer, a * kept, kept)


class NextLayerScale(T.Sparse):
    """The held scale computed with the next layer's down matrix and eps (check 6's registered failing input)."""

    def scale(self, L, layer, a, kept):
        return super().scale(L, T.body(self.m)[(L + 1) % N_BODY_LAYERS], a, kept)


# ------------------------------------------------------------------------------------------------ tests
def test_planted(tmp: pathlib.Path):
    """The planted pair: the score ranking returns the three planted neurons at the deciding row and nothing else scores; M = 3 gives F's
    readout, as every event does; each registered failing input of the hybrid misses it, and the flipped write difference ranks other
    events first."""
    items = plant_items()
    lib = boot(tmp, "plant_core", items)
    ms = models_of(lib, p0_patch(False, False))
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
    clean = T.read(lib, S, p)
    rS = clean["logodds"]
    x, mask, d = p
    moved = mask.clone()
    moved[0, x.shape[1] - 1] = ~moved[0, x.shape[1] - 1]
    check("flips: S's clean read chooses its own parse's bits (0 flips); a read on a mask with the bit at C-1 flipped counts 1 "
          "(registered failing input)", clean["flips"] == 0 and T.read(lib, S, (x, moved, d))["flips"] == 1)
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
    """Part A's checks 1, 2, 3, 4, 6, 7 and 8 on the fake whose rows read earlier rows (CrossBolmo), each beside its registered failing
    input (8's, a train-mode forward that differs, runs in `test_job`)."""
    items = plant_items()[:3]
    lib = boot(tmp, "cross_core", items)
    ms = models_of(lib, p0_patch(False, False))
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
        gap = abs(read_with(lib, S, p, cls(S, cap.a, downs(Fm), full(cap, True))) - direct)
        GAPS[f"check 4, {cls.__name__}"] = gap
        check(f"check 4: {cls.__doc__.strip()} fails it at TOL_PATHS (registered failing input)", gap > T.TOL_PATHS, gap)

    for k, m, rd in (("S", S, lambda: T.read(lib, S, p)), ("O", O, lambda: T.read_token(O, tq))):
        clean = rd()
        for held in (False, True):
            sp = T.Sparse(m, "none", 5, {}, held)
            with sp:
                r = rd()
            check(f"check 6: {k}, part B's hooks with nothing zeroed leave the readout, norm {'held' if held else 'free'}",
                  abs(r["logodds"] - clean["logodds"]) < T.TOL and sp.calls == N_BODY_LAYERS and not sp.s)
        with NextLayerScale(m, "none", 5, {}, True):
            r = rd()
        check(f"check 6: {k}, the held scale computed with the next layer's down matrix fails it (registered failing input)",
              abs(r["logodds"] - clean["logodds"]) > APART)

    sa, so = sp_of(lib, p0_patch(True, False)), sp_of(lib, p0_patch(True, True))
    for name, donor, want in (("attention", sa, True), ("outside", so, False)):
        cap = T.Capture(donor)
        with cap:
            rd = T.read(lib, donor, p)["logodds"]
        both = read_with(lib, S, p, T.Hybrid(S, cap.a, downs(donor), full(cap, True), cap.attn))
        mlp = read_with(lib, S, p, T.Hybrid(S, cap.a, downs(donor), full(cap, True)))
        if want:
            check("check 7: S + P0 changed in its MLP and its attention: every MLP event plus its attention outputs give its readout, the MLP "
                  "events alone do not", abs(both - rd) < T.TOL and abs(mlp - rd) > T.TOL_PATHS, (both, mlp, rd))
            post = read_with(lib, S, p, T.Post(S, cap.post))
            pre = {"attn": cap.attn, "mlp": cap.out}
            check("read (iv): S + P0's post-norm sublayer outputs written into S give S + P0's readout (its encoder and decoder are S's); its "
                  "pre-norm outputs written at the same point do not (registered failing input; a one-layer shift would not fail, since with "
                  "every sublayer written the residual is their sum)", abs(post - rd) < T.TOL and abs(read_with(lib, S, p, T.Post(S, pre)) - rd) > T.TOL_PATHS,
                  (post, rd))
        else:
            GAPS["check 7, head changed"] = abs(both - rd)
            check("check 7: S + P0 changed outside the body too (the head) fails it at TOL_PATHS (registered failing input)",
                  abs(both - rd) > T.TOL_PATHS, abs(both - rd))
    with T.Hybrid(S, cap.a, downs(so), full(cap, False), cap.attn) as hk:
        T.read(lib, S, p)
    check("check 7: the attention replacement is called once per layer beside the MLP hook", hk.calls == 2 * N_BODY_LAYERS and hk.per_layer == 2)
    check("check 8: the gradient pass reads S's clean log-odds within 1e-3 on this fake", abs(T.host_grads(lib, S, p)[2] - rS) < T.TOL_GRAD)

    lib = boot(tmp, "bias_core", items)          # last: the reload rebinds the library this test used above
    sb = lib.model("S")
    lib.tokenizer(sb)
    p, cap_b = parse_of(lib, sb, items[0]), T.Capture(sb)
    with cap_b:
        T.read(lib, sb, p)
    check("check 1: a down projection with a bias fails it (registered failing input)", T.decomposition(cap_b, downs(sb)) > 1e-3)


def test_part_b(tmp: pathlib.Path):
    """Part B's masks keep exactly what they name; the held norm uses this call's unzeroed scale on the zeroed output and the free one
    the zeroed output's own; the norm matters on the fake; KL of a read with itself is 0."""
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(5, I_SKILL, generator=gen)
    rand = {0: torch.rand(5, I_SKILL, generator=gen).topk(5, dim=-1).indices}
    sp = T.Sparse(None, "top", 5, rand, False)
    top = sp.mask(0, a)
    want = torch.zeros_like(a).scatter_(1, a.abs().sort(dim=-1, descending=True).indices[:, :5], 1.0)
    check("part B: 'top' keeps exactly the 5 strongest by |a| in each row", torch.equal(top, want))
    sp.how = "zero_top"
    check("part B: 'zero_top' keeps exactly the rest", torch.equal(sp.mask(0, a), 1.0 - want))
    sp.how = "random"
    check("part B: 'random' keeps exactly the drawn positions", torch.equal(sp.mask(0, a), torch.zeros_like(a).scatter_(1, rand[0], 1.0)))

    items = plant_items()[:2]
    lib = boot(tmp, "cross_core", items)
    S = models_of(lib, p0_patch(False, False))["S"]
    p = parse_of(lib, S, items[0])
    R = int(p[1][0].sum())
    clean = T.read(lib, S, p)
    rand = {L: torch.rand(R, I_SKILL, generator=gen).topk(5, dim=-1).indices for L in range(N_BODY_LAYERS)}
    seen, reads = {}, {}
    layer = T.body(S)[5]
    for name, held, cls in (("free", False, T.Sparse), ("held", True, T.Sparse), ("zeroed scale", True, ZeroedScale)):
        h0 = layer.mlp.down_proj.register_forward_pre_hook(lambda mod, args: seen.update(a=args[0][0].detach().clone()))
        with cls(S, "top", 5, rand, held) as hk:
            h1 = layer.mlp.down_proj.register_forward_hook(lambda mod, args, out: seen.update(m=out[0].detach().clone()))
            h2 = layer.post_feedforward_layernorm.register_forward_hook(lambda mod, args, out: seen.update(n=out[0].detach().clone()))
            reads[name] = T.read(lib, S, p)
            for h in (h0, h1, h2):
                h.remove()
        w, own = layer.post_feedforward_layernorm.weight, layer.mlp.down_proj.weight
        ref = seen["a"] @ own.T if name == "held" else seen["m"]
        want = w * (seen["m"] * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + 1e-6))
        check(f"part B: norm {name}, layer 5's norm output is the gain times the kept MLP output times the 1/RMS of "
              f"{'W a of the same call, before zeroing' if name == 'held' else 'the kept output'}",
              torch.allclose(seen["n"], want, atol=1e-6) and hk.calls == N_BODY_LAYERS and not hk.s)
    check("part B: the held scale and the free one give different reads when something is zeroed; the scale taken from the zeroed output "
          "gives the free read (W3's registered failing input)", abs(reads["held"]["logodds"] - reads["free"]["logodds"]) > APART
          and abs(reads["zeroed scale"]["logodds"] - reads["free"]["logodds"]) < 1e-5, {k: v["logodds"] for k, v in reads.items()})
    check("part B: KL of a read with itself is 0, of the held 'top' read against clean above 0",
          T.kl(clean, clean) == 0.0 and T.kl(clean, reads["held"]) > 0.0)


def test_helpers():
    """token_input on a tokenizer with multi-byte tokens; choose's round robin and drops; top_stats, overlap, intervals, the per-item
    smallest M and its median, part B's rule and part C's frozen count rule on inputs built by hand."""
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
    st = T.top_stats([{"id": "x", "rows": 2}, {"id": "y", "rows": 2}], rows, 2, 8)
    check("top_stats: distinct (L, n), layers, deciding-row shares, recurrence with its support-matched expectation, on hand-built rows",
          st["distinct_L_n_per_item"] == {"x": 1, "y": 2} and st["by_layer_count"] == [3, 1] and st["by_layer_score"] == [6.0, 2.0]
          and st["deciding_row_count_share"]["mean"] == 0.75 and abs(st["deciding_row_score_share"]["mean"] - 0.875) < 1e-12
          and st["distinct_L_n"]["mean"] == 1.5
          and st["top_recurring"][0] == [0, 2, 2, 0.25] and st["expected_recurrence_by_layer"] == [0.25, 0.125]
          and st["score_share_on_top_recurring"] == 1.0, st)
    neg = T.top_stats([{"id": "x", "rows": 2}], [{**rows[0], "score": -1.0}, {**rows[1], "score": 1.0}], 2, 8)
    check("top_stats: an item whose score sum is not above 0 gives no score share (no division by it)",
          neg["deciding_row_score_share"] is None and neg["score_share_on_top_recurring"] is None and neg["items_with_score_sum_above_0"] == 0)
    ev = lambda i, d, L, r, n: {"item": i, "donor": d, "ranking": "score", "L": L, "r": r, "n": n}      # noqa: E731
    hand = [ev("x", "F", 0, 1, 2), ev("x", "F", 0, 1, 3), ev("x", "F", 1, 1, 2), ev("x", "S+P0", 0, 1, 2), ev("x", "S+P0", 1, 0, 5),
            ev("y", "F", 0, 1, 2), ev("y", "S+P0", 0, 1, 2), ev("y", "S+P0", 0, 1, 4), {**ev("y", "F", 1, 1, 7), "ranking": "size"}]
    ov = T.overlap(hand, {"x": 2, "y": 2}, {"x": "t", "y": "t"}, 8)
    check("overlap: shared events and neurons against the support-matched expectations Σ a_{L,r} b_{L,r} / 8 and Σ_L a_L b_L / 8, and the "
          "other item of the same task as control with its own expectations (size-ranking rows ignored)",
          ov["per_item"]["x"] == {"Lrn": 1, "Lrn_expected": 0.25, "Ln": 1, "Ln_expected": 0.375, "control_item": "y", "control_Ln": 1,
                                  "control_Ln_expected": 0.5, "control_Ldn": 1, "control_Ldn_expected": 0.5}
          and ov["per_item"]["y"] == {"Lrn": 1, "Lrn_expected": 0.25, "Ln": 1, "Ln_expected": 0.25, "control_item": "x", "control_Ln": 1,
                                      "control_Ln_expected": 0.125, "control_Ldn": 1, "control_Ldn_expected": 0.125}
          and ov["control_items"] == 2, ov["per_item"])

    idx = T.draws(4)
    check("ci: mean, median and an interval around the mean", T.ci([1.0, 2.0, 3.0, 10.0], idx)["mean"] == 4.0 and T.ci([1.0, 2.0, 3.0, 10.0], idx)["median"] == 2.5
          and T.ci([1.0, 2.0, 3.0, 10.0], idx)["lo"] <= 4.0 <= T.ci([1.0, 2.0, 3.0, 10.0], idx)["hi"])
    check("ratio: read when the denominator's interval lies above 0, None when it reaches 0 or below (registered failing inputs)",
          abs(T.ratio([1, 1, 1, 1], [2, 2, 2, 2], idx)["share"] - 0.5) < 1e-12 and T.ratio([1, 1, 1, 1], [0, 0, 0, 0], idx) is None
          and T.ratio([1, 1, 1, 1], [-1, 1, -1, 1], idx) is None)
    check("smallest: the first M that reaches the level, 'all', 'not reached', None when the base is not above 0",
          T.smallest([1, 4], 0.0, [0.2, 0.9], 1.0, 1.0, 0.8) == 4 and T.smallest([1, 4], 0.0, [0.2, 0.3], 0.9, 1.0, 0.8) == "all"
          and T.smallest([1, 4], 0.0, [0.2, 0.3], 0.5, 1.0, 0.8) == "not reached" and T.smallest([1, 4], 0.0, [0.2, 0.3], 0.5, 0.0, 0.8) is None)
    gm = T.grid_median([1, 4, "all", None], [1, 4, "all", "not reached"])
    check("grid_median: the lower median on the grid, None values counted and left out", gm["median"] == 4 and gm["items"] == 3
          and gm["base_not_above_0"] == 1 and gm["interval"][0] in (1, 4) and gm["interval"][1] in (4, "all"), gm)
    keep, over = {"hi": 0.1, "median": 0.05}, {"hi": 0.6, "median": 0.3}
    check("kl_rule: keep, below random with a high median, do not, not evaluated",
          T.kl_rule(keep, {"lo": 0.5}, 0) == "the strongest 8% keep the distribution"
          and T.kl_rule({"hi": 0.1, "median": 0.7}, {"lo": 0.5}, 0).startswith("below the random control")
          and T.kl_rule(over, {"lo": 0.5}, 0) == "the strongest 8% do not keep the distribution"
          and T.kl_rule(keep, {"lo": 0.5}, 2).startswith("not evaluated"))
    for frac, counts in ((0.9, True), (0.1, False), (-0.3, False)):
        recs, grid = synthetic_recs(frac, 4.0)
        out = T.c_summary(recs, grid)
        check(f"c_summary: the ceiling at {frac} of the donor's advantage {'prints' if counts else 'does not print (registered failing input)'} "
              "the count; shares of the advantage and of the ceiling only where their denominators' intervals lie above 0",
              out["counts"] is counts and (isinstance(out["score"]["smallest_M"], dict) if counts else out["score"]["smallest_M"] == T.TOO_LITTLE)
              and abs(out["score"]["share_of_donor_advantage"][1]["share"] - frac) < 0.05
              and (out["score"]["share_of_ceiling"][1] is None) == (frac < 0) and "post" not in out["background"], (frac, out["counts"], out["ceiling_change"]))
    recs, grid = synthetic_recs(None, 0.0)
    out = T.c_summary(recs, grid)
    check("c_summary: a donor advantage whose interval reaches 0 does not print the count although the ceiling's interval lies above 0 "
          "(N-a's registered failing input); no share of the advantage is read",
          out["counts"] is False and out["ceiling_change"]["lo"] > 0 and out["donor_advantage"]["lo"] <= 0
          and out["score"]["share_of_donor_advantage"][1] is None, (out["donor_advantage"], out["ceiling_change"]))


def synthetic_recs(frac, adv: float) -> tuple:
    """Twenty part C records: host about -3, donor `adv` above it, every event `frac` of 4 above the host (with frac None: 0.5 above it,
    and the donor's advantage spread ±1 around `adv`), M = 1 a third of the way; ms [1, 4]."""
    rng, ms, out = np.random.default_rng(3), [1, 4], []
    for _ in range(20):
        r0 = -3 + 0.1 * rng.standard_normal()
        rd = r0 + adv + (rng.standard_normal() if frac is None else 0.0)
        ra = r0 + (0.5 if frac is None else 4 * frac) + 0.05 * rng.standard_normal()
        rM = [r0 + (ra - r0) / 3, ra]
        out.append({"readout_host": r0, "readout_donor": rd, "readout_all": ra, "readout_mlp_attn": rd, "readout_attn": r0, "readout_post": None,
                    "first_order_all": 0.0, "grad_forward_gap": 0.0, "grad_expression_gap": 0.0, "distinct_Ln": [1, 4],
                    "by_M": {k: {"logodds": rM, "pick_gold": [False, True], "flips": [0, 0]} for k in T.RANKINGS},
                    "smallest": {k: {f"{lvl}:{b}": T.smallest(ms, r0, rM, ra, rd - r0 if b == "donor" else ra - r0, lvl) for lvl in T.LEVELS
                                     for b in ("donor", "ceiling")} for k in T.RANKINGS}})
    return out, ms


def run_job(tmp: pathlib.Path, name: str, core: str, rows: dict, p0: pathlib.Path, *extra) -> tuple:
    out = tmp / f"job_{name}"
    out.mkdir()
    for k, v in rows.items():
        pd.DataFrame(v).to_parquet(out / f"rows_{k}.parquet")
    root = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_tails", "--core", f"{MODULE}:{core}", "--dev", str(tmp / "dev.jsonl"),
           "--rows-s", str(out / "rows_S.parquet"), "--rows-f", str(out / "rows_F.parquet"), "--rows-p0", str(out / "rows_S+P0.parquet"),
           "--p0", str(p0), "--out", str(out / "out"), "--work", str(out / "work"), "--ms", FAKE_MS, *extra]
    res = subprocess.run(cmd, cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text()), out / "out"


def failed(m: dict) -> list:
    return [k for k, v in m["steps"]["part_a"]["gates"].items() if not v]


def test_job(tmp: pathlib.Path):
    """The job end to end on the planted fakes, F's predictor skewed at 'z', P0 changed in an MLP neuron and in attention: the dropped
    items with their reasons; part A; F's count is the three planted events and its ceiling its advantage; P0's MLP events and attention
    outputs give its readout; picks, flips, distinct neurons, overlap and recurrence with their expectations; part B with its rule. Then
    one registered failing input per stop: F's stored rows marking right an item F gets wrong (check 5), too few items (check 0), a
    recorded root that differs (N1), a P0 that changes the head too (check 7), a forward that drifts on repeated inputs (check 9), a
    train-mode forward that differs (check 8)."""
    items = plant_items()
    I.write_set(tmp / "dev.jsonl", items)
    lib = boot(tmp, "skew_core", items)
    s = lib.model("S")
    lib.tokenizer(s)
    tok = lib.tokenizer()
    patches = {"attn": p0_patch(True, False), "outside": p0_patch(True, True)}
    base = {"S": [Z.decode(s, tok, x) for x in items], "F": [Z.decode(lib.model("F"), tok, x) for x in items]}
    rows = {k: {**base, "S+P0": [Z.decode(sp_of(lib, v), tok, x) for x in items]} for k, v in patches.items()}
    q = [i for i, x in enumerate(items) if x["gold"] == SKILL_BYTE]
    check("job fakes: S + P0 with the attention change, and with the head change too, answer every SKILL_BYTE item",
          all(rows[k]["S+P0"][i]["correct"] for k in rows for i in q))
    folders = {k: p0_run(tmp, k, v, lib) for k, v in patches.items()}
    folders["wrong_root"] = p0_run(tmp, "wrong_root", patches["attn"], lib, root="0" * 64)
    zany = sorted(x["id"] for x in items if "zany" in x["context"])
    res, m, out = run_job(tmp, "skew", "skew_core", rows["attn"], folders["attn"], "--n-items", "16")
    st = m["steps"]
    check("job on fakes: exits 0 with its marker; S + P0's root equals the commit's recorded root; memory recorded",
          res.returncode == 0 and "BYTEGRAFT_TAILS_OK" in res.stdout and st["models"]["roots_equal"]
          and st["models"]["memory"]["peak_host_rss_gb"] > 0, res.stderr[-3000:])
    sel = st["items"]["selection"]
    check("job: the items whose parse differs are dropped and counted for F alone, each at a prompt position, with tasks and lengths",
          sorted(st["items"]["dropped_parse_differs"]["F"]) == zany and st["items"]["dropped_parse_differs"]["S+P0"] == []
          and len(st["items"]["chosen"]["F"]) == 12 and len(st["items"]["chosen"]["S+P0"]) == 16 and sel["F"]["dropped_where"] == {"prompt": 4}
          and sel["F"]["kept"] == 12 and sum(sel["F"]["dropped_by_task"].values()) == 4 and sel["F"]["input_bytes_mean"]["dropped"] is not None, sel)
    pa = st["part_a"]
    check("job: part A passes every gate, on three items, the clean reads choose their own bits; gates 4 and 7 read at TOL_PATHS with "
          "their median and largest gaps recorded",
          pa["pass"] and pa["8_pass"] and not failed(m) and pa["5_flips_nonzero"] == 0 and len(pa["8_grad_forward_gap"]) >= 3
          and pa["tolerance_paths"] == T.TOL_PATHS and pa["4_gap"]["n"] == 6 and pa["7_gap"]["n"] == 16
          and pa["4_gap"]["median"] <= pa["4_gap"]["max"] < T.TOL_PATHS and pa["7_gap"]["max"] < T.TOL_PATHS, pa["gates"])
    ms_ = [int(x) for x in FAKE_MS.split(",")]
    cf, cp = st["part_c_F"], st["part_c_S+P0"]
    at3 = ms_.index(3)
    check("job: F's count prints (ceiling at its advantage); at M = 3 the readout is the donor's, the share of its advantage 1, S picks the "
          "gold byte on every item, no bit flips; the median smallest M for 90% of the advantage is 3",
          cf["counts"] and abs(cf["score"]["readout"][at3]["mean"] - cf["donor"]["mean"]) < 1e-4
          and abs(cf["score"]["share_of_donor_advantage"][at3]["share"] - 1) < 1e-4 and cf["score"]["pick_gold"][at3]["mean"] == 1.0
          and not any(v["mean"] for v in cf["score"]["any_flip_share"]) and cf["score"]["smallest_M"]["0.9:donor"]["median"] == 3
          and cf["score"]["smallest_M"]["0.9:ceiling"]["median"] == 3 and cf["score"]["share_of_donor_advantage"][0]["share"] < 0.9
          and abs(cf["ceiling_share_of_donor_advantage"]["share"] - 1) < 1e-4, cf["score"]["smallest_M"])
    bf, bp = cf["background"], cp["background"]
    check("job: background reads: P0's MLP events plus attention outputs give its readout and its MLP events alone do not; F (MLP only) "
          "gains nothing from attention outputs; F's post-norm outputs give its readout (its encoder and decoder are S's here), read for F only",
          abs(bp["share_mlp_attn"]["share"] - 1) < 1e-4 and abs(bp["donor_minus_mlp_attn"]["mean"]) < 1e-4 and abs(bp["share_mlp"]["share"] - 1) > 1e-3
          and abs(bf["share_attn"]["share"]) < 1e-4 and abs(bf["donor_minus_mlp_attn"]["mean"]) < 1e-4
          and abs(bf["share_post"]["share"] - 1) < 1e-4 and abs(bf["donor_minus_post"]["mean"]) < 1e-4 and "post" not in bp, (bf, bp))
    check("job: three distinct (L, n) in F's top 3 on every item", cf["distinct_Ln_score"][at3]["mean"] == 3 and cf["distinct_Ln_score"][at3]["lo"] == 3)
    recur = {(L, n): (c, e) for L, n, c, e in cf["top256"]["score"]["top_recurring"]}
    check("job: F's planted neurons recur in all 12 items' top 256, far above their expectation; the size ranking's recurrence is beside it",
          all(recur[x][0] == 12 and recur[x][1] < 12 for x in zip(PLANT_LAYERS, PLANT_NEURONS)) and cf["top256"]["size"]["items"] == 12
          and abs(cf["top256"]["score"]["deciding_row_score_share"]["mean"] - 1) < 1e-9, cf["top256"]["score"]["top_recurring"][:4])
    top = pd.read_parquet(out / "top256.parquet")
    check("job: top256.parquet holds 256 events per item, donor and ranking (score, size) with the named columns",
          list(top.columns) == ["item", "donor", "ranking", "L", "r", "n", "sign_a_d", "a_d", "a_h", "score", "size"] and len(top) == 2 * 256 * 28
          and top.groupby(["item", "donor", "ranking"]).size().eq(256).all())
    ov = st["overlap"]
    check("job: the overlap reads the 12 items both donors hold against support-matched expectations and a same-task control item with "
          "its own expectations", ov["items"] == 12 and ov["control_items"] == 12 and all(v["Ln"] >= 1 and "Ln_expected" in v for v in ov["per_item"].values())
          and set(ov["control_mean"]) == {"control_Ln", "control_Ln_expected", "control_Ldn", "control_Ldn_expected", "Ln", "Ln_expected"}, ov["control_mean"])
    lines = {f: (out / f).read_text().splitlines() for f in ("partB_items.jsonl", "partC_items.jsonl")}
    check("job: one line per part B read and per part C item", {k: len(v) for k, v in lines.items()} == {"partB_items.jsonl": 36, "partC_items.jsonl": 28})
    recs, cells = [json.loads(x) for x in lines["partB_items.jsonl"]], st["part_b"]["cells"]
    bad = {(m_, f"{h}:{s_}"): sum(not (np.isfinite(r[f"{h}:{s_}"]["logodds"]) and np.isfinite(r[f"{h}:{s_}"]["kl"])) for r in recs if r["model"] == m_)
           for m_ in ("S", "F", "O") for h in T.CONDITIONS for s_ in ("free", "held")}
    check("job: part B on S, F and O, every read reported with intervals and medians, non-finite reads counted (none here, norm free or "
          "held at this run's scale), the frozen rule read per model and norm, the caveats beside it",
          set(cells) == {"S", "F", "O"} and all(cells[m_][c]["non_finite"] == n == 0 for (m_, c), n in bad.items())
          and all(cells[m_][c]["kl"]["lo"] <= cells[m_][c]["kl"]["mean"] <= cells[m_][c]["kl"]["hi"] for m_, c in bad)
          and all(set(cells[m_]["rule"]) == {"free", "held"} for m_ in cells) and len(st["part_b"]["caveats"]) == 4, cells["S"]["rule"])

    w = next(i for i, x in enumerate(items) if x["gold"] == "W")
    wrong = {**rows["attn"], "F": [dict(r) for r in rows["attn"]["F"]]}
    wrong["F"][w].update(correct=True, generated=b"W", first_error=None)
    res, m, _ = run_job(tmp, "bad_rows", "plant_core", wrong, folders["attn"], "--n-items", "20")
    check("job: F's stored rows naming an item it gets wrong fail check 5 on that item alone; the job stops non-zero before part B "
          "(registered failing input)", res.returncode != 0 and failed(m) == ["5 clean picks agree with the stored rows"]
          and [k for k, v in m["steps"]["part_a"]["5_agree"].items() if not v] == [f"F:{items[w]['id']}"] and "part_b" not in m["steps"]
          and m["status"].startswith("stopped"), res.stderr[-2000:])
    res, m, _ = run_job(tmp, "few_items", "plant_core", rows["attn"], folders["attn"], "--n-items", "2")
    check("job: two items per donor against three fail check 0 alone, and the job stops non-zero (registered failing input)",
          res.returncode != 0 and failed(m) == ["0 every donor has items for the checks"], m["steps"]["part_a"])
    res, m, _ = run_job(tmp, "wrong_root", "plant_core", rows["attn"], folders["wrong_root"], "--n-items", "4")
    check("job: a commit root that differs from S + P0's stops the job non-zero before any item is read (registered failing input)",
          res.returncode != 0 and m["steps"]["models"]["roots_equal"] is False and "items" not in m["steps"], m["status"])
    res, m, _ = run_job(tmp, "outside", "plant_core", rows["outside"], folders["outside"], "--n-items", "4")
    check("job: a P0 that also changes the head fails check 7 alone, and the job stops non-zero (registered failing input)",
          res.returncode != 0 and failed(m) == ["7 S + P0's MLP events and attention outputs give S + P0"], res.stderr[-2000:])
    res, m, _ = run_job(tmp, "drift", "drift_core", rows["attn"], folders["attn"], "--n-items", "4")
    check("job: a forward that drifts on a repeated input flips the clean reads' boundary bits and fails gate 9 alone; the job stops "
          "non-zero (registered failing input)", res.returncode != 0 and failed(m) == ["9 clean reads choose their parse's own boundary bits"]
          and m["steps"]["part_a"]["5_flips_nonzero"] > 0, res.stderr[-2000:])
    res, m, _ = run_job(tmp, "train_shift", "train_shift_core", rows["attn"], folders["attn"], "--n-items", "4")
    check("job: a train-mode forward whose log-odds differs fails check 8 alone; part A's gates pass, part B runs, and the job stops non-zero "
          "before part C (registered failing input)", res.returncode != 0 and not failed(m) and m["steps"]["part_a"]["8_pass"] is False
          and "part_b" in m["steps"] and "part_c_F_progress" not in m["steps"] and m["status"].startswith("stopped before part C"), res.stderr[-2000:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_tails", a.out)
    torch.set_num_threads(4)
    test_helpers()
    print(f"test_helpers: {COUNT['checks']}", flush=True)
    for fn in (test_planted, test_known_answers, test_part_b, test_job):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print("registered failing inputs of gates 4 and 7, gap against TOL_PATHS", T.TOL_PATHS, {k: round(v, 4) for k, v in GAPS.items()})
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_TAILS_OK")


if __name__ == "__main__":
    main()
