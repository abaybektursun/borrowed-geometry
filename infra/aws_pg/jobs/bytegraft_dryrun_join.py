"""BYTEGRAFT `join_1` dry run (`bytegraft_join.py`): its known answers, readings and registered failing inputs on fakes. No weights, no GPU,
no network.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_join --out <dir>

Fakes are heads_1's (`bytegraft_dryrun_heads`, imported, not edited): the byte donor F's two planted heads write the coordinate the token
host O's head reads into SKILL_BYTE ('Q'), so a join with F makes O write 'Q' at every step; S (same body, no planted heads) is the
no-skill donor. Items: word-task items whose gold is "QQ" (the join solves them, O alone does not), word-task items whose gold is "QX"
(the join gives the first token right, teacher-forced and free, and departs from the gold at step 2: the registered free-running failure),
and items of two other tasks whose gold is "Q". O's `generate` returns its per-step scores on request (`ScoredToken`), as HF's does.

join_2's pieces (`--sample published --match --q5`): `YesNoToken` is O with "Yes" and "No" tokens that win after a '?' ("No" by 0.5, so
a write at the last prompt row along coordinate 0 decides); `CodedBolmo` calls its local encoder as Bolmo does, each letter's state a
one-hot code, so with an identity read the match is 1 when the letter is in the word and 0 when not. Question 5's stored answers on the
fakes come from bench_1's own code path (`bytegraft_bench.Hooks` on `token_decode`'s generate), not from the job's. Registered failing
inputs: the match write one row early, the condition firing without the surface rule, an excluded word left in the sample, a stored
question 5 answer and a stored F row that differ. Prints BYTEGRAFT_DRYRUN_JOIN_OK.
"""
from __future__ import annotations

import argparse
import contextlib
import random
import collections
import importlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from infra.aws_pg.jobs import bytegraft_dryfolder as DRY
import torch.nn.functional as F
from torch import nn

from infra.aws_pg.jobs import bytegraft_dryrun_heads as HD
from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_jeopardy as JQ
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_tails as T
from infra.aws_pg.jobs.bytegraft_dryrun_core import COUNT, SKILL_BYTE, Encoder, FakeTokenTok, RMSGain, check, item, raises
from infra.aws_pg.jobs.bytegraft_dryrun_tails import TailRMS
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

MODULE = "infra.aws_pg.jobs.bytegraft_dryrun_join"
Q = ord(SKILL_BYTE)


class ScoredToken(HD.HeadsToken):
    """heads_1's fake O whose `generate` also returns each step's scores (`output_scores`, `return_dict_in_generate`), the argmax of each
    step's scores being its token; `pick` is the scores of step k from the forward's last row."""

    def pick(self, k: int, row):
        return row

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None,
                 output_scores=False, return_dict_in_generate=False):
        ids, scores = x[0].tolist(), []
        for k in range(max_new_tokens):
            row = self.pick(k, self.forward(torch.tensor([ids])).logits[0, -1])
            scores.append(row[None])
            ids.append(int(row.argmax()))
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        seq = torch.tensor([ids])
        return SimpleNamespace(sequences=seq, scores=tuple(scores)) if return_dict_in_generate else seq


class MisGenToken(ScoredToken):
    """O whose `generate` swaps its two best scores at its first step, so `token_decode` departs from the step-by-step path at a gap of
    the full top-two margin (known answer 1's registered real divergence: must stop)."""

    def pick(self, k, row):
        if k:
            return row
        i = row.topk(2).indices
        row = row.clone()
        row[i] = row[i.flip(0)]
        return row


class NearTieToken(ScoredToken):
    """O whose logits put the second-best token 1e-4 below the best at every position, and whose `generate` adds 2e-4 to that token at
    its first step: a flip between two computation orders at a near-tie, gap 1e-4 on both paths (known answer 1's registered near-tie:
    must be listed and must not stop)."""

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        logits = super().forward(input_ids, use_cache, attention_mask).logits
        top = logits.topk(2, dim=-1)
        return SimpleNamespace(logits=logits.scatter(-1, top.indices[..., 1:], top.values[..., :1] - 1e-4))

    def pick(self, k, row):
        if k:
            return row
        row = row.clone()
        row[row.topk(2).indices[1]] += 2e-4
        return row


YES, NO = 300, 303


class YesNoTok(FakeTokenTok):
    """FakeTokenTok with "Yes" (300) and "No" (303) as tokens, in place of its multi-byte token and one added token; the two words alone
    encode as those tokens (prompts here hold neither word)."""
    added_tokens_decoder = {301: None, 302: None}

    def __init__(self):
        super().__init__()
        del self.vocab["Ġthe"], self.vocab["<|im_start|>"]
        self.vocab.update({"Yes": YES, "No": NO})

    def encode(self, text, add_special_tokens=False):
        return {"Yes": [YES], "No": [NO]}.get(text) or list(text.encode("utf-8"))


class YesNoToken(ScoredToken):
    """O for the match connection: `YesNoTok`; at a position after a '?' in its input, "Yes" scores 1000 + 3 (h0 − 2) and "No" 1000.5,
    above every other token (the joins' 'Q' included), h0 the last block's output at coordinate 0 at that row (2 at every row: no module writes coordinate 0, the head
    corrections included). So O alone answers "No", a write along coordinate 0 above 0.17 at the last prompt row makes it "Yes", and a
    write at any other row changes nothing there. After a '!' "Yes" scores so only where the KEY mean is above 0 (the F join writes KEY;
    O alone holds -6 there), so the join turns the first token into "Yes"; after a '~' "Yes" and "No" score so only where it is not, so
    the join moves the first token off them (review W1's registered inputs). After a "Yes" or "No" token the closing quote wins, so an
    answer can be right by the strict rule. Elsewhere it is heads_1's O."""

    def __init__(self):
        super().__init__()
        self.tok = YesNoTok()

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        h0 = h[..., 0]
        key = h[..., HD.KEY].cumsum(1) / torch.arange(1, h.shape[1] + 1, device=h.device)
        h = torch.cat([h[..., :HD.KEY], key[..., None], h[..., HD.KEY + 1:]], dim=-1)
        logits = self.lm_head(self.model.norm(F.softplus(h))).clone()
        seen = lambda c: (input_ids == ord(c)).cumsum(1) > 0      # noqa: E731
        yes, no = seen("?") | (seen("!") & (key > 0)), seen("?") | (seen("~") & (key <= 0))
        low = torch.full_like(h0, -30.0)
        logits[..., YES] = torch.where(yes | no, 1000 + 3 * (h0 - 2), low)
        logits[..., NO] = torch.where(no, torch.full_like(h0, 1000.5), low)
        after = (input_ids == YES) | (input_ids == NO)
        logits[..., ord('"')] = torch.where(after, torch.full_like(h0, 2000.0), logits[..., ord('"')])
        return SimpleNamespace(logits=logits)


class CodedEncoder(Encoder):
    """The fake local encoder called as Bolmo's is (once per forward, through __call__), returning (h, patches, logprobs, mask): h at a
    byte is the one-hot code of its letter in 26 coordinates (zero for any other byte)."""

    def forward(self, input_ids, true_boundary_mask=None, **kw):
        b = input_ids[0] - Z.OFFSET
        h = torch.zeros(1, input_ids.shape[1], 26)
        at = ((b >= 97) & (b <= 122)).nonzero()[:, 0]
        h[0, at, b[at] - 97] = 1.0
        return h, None, None, true_boundary_mask


class CodedBolmo(HD.HeadsBolmo):
    """heads_1's Bolmo whose forward first calls `CodedEncoder` (Bolmo's encoder state, which bench_1's capture and `Match` read)."""

    def __init__(self, skill: bool):
        super().__init__(skill)
        self.model.local_encoder.__class__ = CodedEncoder

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        self.model.local_encoder(input_ids, true_boundary_mask=boundary_mask)
        return super().forward(input_ids, boundary_mask=boundary_mask, use_cache=use_cache)


class EveryByteBolmo(HD.HeadsBolmo):
    """heads_1's Bolmo whose parse puts a boundary after every byte (its predictor, and boundary classes raised by 50), so each of O's
    byte tokens matches a patch and every row of the host, the newest included, is carried (join_4's row sets then hold rows)."""

    def __init__(self, skill: bool):
        super().__init__(skill)
        self.model.prefill_boundary_prediction_forward = lambda ids, expanded_input_ids=None: torch.ones_like(ids, dtype=torch.bool)

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        logits = super().forward(input_ids, boundary_mask=boundary_mask, use_cache=use_cache).logits.clone()
        logits[..., Z.BOUNDARY:] += 50.0
        return SimpleNamespace(logits=logits)


def swap_late(layers) -> None:
    """Move the two planted layers into the last four (4 to 12, 10 to 13), the same in every model, so F's skill heads sit late."""
    for a, b in zip(HD.PLANT_LAYERS, (12, 13)):
        layers[a], layers[b] = layers[b], layers[a]


class LateBolmo(EveryByteBolmo):
    """`EveryByteBolmo` with its planted layers moved to 12 and 13."""

    def __init__(self, skill: bool):
        super().__init__(skill)
        swap_late(self.model.layers)


class QuoteToken(ScoredToken):
    """heads_1's O (its answer reads KEY averaged over every row, so F's writes on the many context rows carry it) whose closing quote
    wins after a 'Q', so the join's 'Q"' is right by the strict rule (join_4's context-row registered input)."""

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        logits = self.read(input_ids)
        logits[..., ord('"')] = torch.where(input_ids == ord("Q"), torch.full_like(logits[..., 0], 2000.0), logits[..., ord('"')])
        return SimpleNamespace(logits=logits)

    def read(self, input_ids):
        return super().forward(input_ids).logits.clone()


class LateQuoteToken(QuoteToken):
    """`QuoteToken` with its planted layers moved as `LateBolmo`'s, whose answer reads KEY averaged over its deciding rows only (from the
    last prompt row, found two places after the last ':', on; over every row, as `QuoteToken`, when the prompt holds no ':'), so only
    F's writes at those rows reach it (join_4's late deciding-row registered input)."""

    def __init__(self):
        super().__init__()
        swap_late(self.model.layers)

    def read(self, input_ids):
        colons = [i for i, t in enumerate(input_ids[0].tolist()) if t == ord(":")]
        if not colons:
            return super().read(input_ids)
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        start = max(colons) + 2
        k, pos = h[..., HD.KEY], torch.arange(h.shape[1], device=h.device)
        cs = k.cumsum(1)
        dec = (cs - cs[:, start - 1:start]) / (pos - start + 1).clamp(min=1)
        key = torch.where(pos >= start, dec, cs / (pos + 1))
        h = torch.cat([h[..., :HD.KEY], key[..., None], h[..., HD.KEY + 1:]], dim=-1)
        return self.lm_head(self.model.norm(F.softplus(h))).clone()


def core(mode: str, token=ScoredToken, base=HD.HeadsBolmo, hosts=None):
    """`hosts` (dist_1): commit -> the class of O at that revision of the token model; the pinned revision (or none) is `token`."""
    bolmo = type("Fake", (base,), {"MODE": mode})
    tok = type("FakeO", (token,), {"MODE": mode})
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    def load(key, device="cpu", dtype=torch.float32, revision=None):
        if key == "token_1b":
            Z._BYTE_MAPS.clear()          # keyed by id(tok): a new fake tokenizer can take the id of a freed one and get its map
        cls = tok if revision in (None, M.PINS["token_1b"]["revision"]) else type("FakeO", (hosts[revision],), {"MODE": mode})
        return (cls() if key == "token_1b" else bolmo(key == "final_1b")).to(device=device, dtype=dtype).eval()
    models.load = load
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    from infra.pg import bytegraft_fit as B
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def join_core():
    return core("two")


def misgen_core():
    return core("two", MisGenToken)


def neartie_core():
    return core("two", NearTieToken)


def match_core():
    return core("two", YesNoToken, CodedBolmo)


def none_core():
    return core("none", YesNoToken, CodedBolmo)


class ScriptToken(ScoredToken):
    """O that answers every question with SCRIPT: after the last 'Answer: "' in its input the next byte of 'the moon"' wins (pair_1's
    registered input: a right answer longer than the gold)."""
    SCRIPT, MARK = b'the moon"', list(b'Answer: "')

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        logits = super().forward(input_ids, use_cache, attention_mask).logits.clone()
        ids, n = input_ids[0].tolist(), len(self.MARK)
        k = len(ids) - max(i + n for i in range(len(ids) - n + 1) if ids[i:i + n] == self.MARK)
        if 0 <= k < len(self.SCRIPT):
            logits[0, -1, self.SCRIPT[k]] = 5000.0
        return SimpleNamespace(logits=logits)


def script_core():
    return core("two", ScriptToken)


def context_core():
    return core("two", QuoteToken, EveryByteBolmo)


def late_core():
    return core("two", LateQuoteToken, LateBolmo)


class FaintLateBolmo(LateBolmo):
    """`LateBolmo` whose no-skill model (S) writes KEY faintly (0.01) at its planted heads (moved to 12 and 13): S's direction at the
    deciding rows carries the answer, so S_rows, scaled to F's size at each row, writes it (srows_1's registered input: "it gives part of
    the gain"). Not for a job run: S's body then differs from O's."""

    def __init__(self, skill: bool):
        super().__init__(skill)
        if not skill:
            with torch.no_grad():
                for L, h in zip((12, 13), HD.PLANT_HEADS):         # swap_late's places
                    self.model.layers[L].self_attn.o_proj.weight[HD.KEY, h * HD.DIM] = 0.01


def faint_core():
    return core("two", LateQuoteToken, FaintLateBolmo)


WRITER, MARK, MARK_BYTE = 3, 5, ord("f")       # map_1's fakes: the head that writes KEY; the marker coordinate and the byte that sets it


def add_writer(layers, coord: int, clean: bool = False) -> None:
    """At the planted layers, head WRITER reads coordinate `coord` and writes 0.3 of it to KEY, the same in main, S and F: main's
    attention outputs then vary along KEY wherever that coordinate varies, so a map fitted on them is fixed there too, while main alone
    still misses (its KEY stays near -6 on average). `clean`: no o_proj or down_proj writes `coord`, so it holds its embedding value."""
    with torch.no_grad():
        for layer in layers if clean else []:
            layer.self_attn.o_proj.weight[coord] = 0.0
            layer.mlp.down_proj.weight[coord] = 0.0
        for L in HD.PLANT_LAYERS:
            att, h = layers[L].self_attn, WRITER * HD.DIM
            att.v_proj.weight[h:h + HD.DIM] = 0.0
            att.v_proj.weight[h, coord] = 1.0
            att.o_proj.weight[:, h:h + HD.DIM] = 0.0
            att.o_proj.weight[HD.KEY, h] = 0.3


class MapToken(QuoteToken):
    """map_1's main: `QuoteToken` with `add_writer` reading coordinate 1 (a different value at each token). MARKED: the writer reads MARK,
    which is 0 at every token but MARK_BYTE ('f'): main then writes along KEY only on text holding an 'f' (the dev prompts, the test
    items), never on the fake question prompts (map_1 review W1's registered input)."""
    MARKED = False

    def __init__(self):
        super().__init__()
        if self.MARKED:
            with torch.no_grad():
                self.model.embed_tokens.weight[:, MARK] = 0.0
                self.model.embed_tokens.weight[MARK_BYTE, MARK] = 0.3
        add_writer(self.model.layers, MARK if self.MARKED else 1, self.MARKED)


class MapBolmo(EveryByteBolmo):
    """map_1's S and F: `EveryByteBolmo` with `add_writer` on the same coordinate as main's, so S's body is still main's."""
    MARKED = False

    def __init__(self, skill: bool):
        super().__init__(skill)
        add_writer(self.model.layers, MARK if self.MARKED else 1, self.MARKED)


class RotRMS(TailRMS):
    """A body norm in a rotated basis: N'(x) = N(x Rᵀ) R (the RMS does not change under a rotation; the gain acts in main's basis)."""

    def __init__(self, weight, R):
        super().__init__(len(weight))
        self.weight.data.copy_(weight)
        self.register_buffer("R", R, persistent=False)

    def forward(self, x):
        return super().forward(x @ self.R.T) @ self.R


class RotatedHost(MapToken):
    """map_1's registered host: main with its residual stream rotated by a fixed random orthogonal R (every weight that reads the stream
    times R, every weight that writes it Rᵀ times, the body norms in the rotated basis, the readout after Rᵀ): main's function, its attention
    outputs main's times R. The no-map join writes main-basis outputs into it; a linear map recovers R. SEED 9 gives R[KEY, KEY] = -0.33 and
    R[KEY, SIDE] = -0.29, so F's KEY write, unmapped, pushes the host's KEY down (with seed 11 it still raised it)."""
    SEED = 9

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(self.SEED)
        R = torch.linalg.qr(torch.randn(HD.H_SIZE, HD.H_SIZE, generator=g))[0]
        self.register_buffer("R", R, persistent=False)
        m = self.model
        with torch.no_grad():
            m.embed_tokens.weight.copy_(m.embed_tokens.weight @ R)
            for layer in m.layers:
                a, f = layer.self_attn, layer.mlp
                for lin in (a.q_proj, a.k_proj, a.v_proj, f.gate_proj, f.up_proj):
                    lin.weight.copy_(lin.weight @ R)
                for lin in (a.o_proj, f.down_proj):
                    lin.weight.copy_(R.T @ lin.weight)
                layer.post_attention_layernorm = RotRMS(layer.post_attention_layernorm.weight.data, R)
                layer.post_feedforward_layernorm = RotRMS(layer.post_feedforward_layernorm.weight.data, R)

    def read(self, input_ids):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        h = h @ self.R.T
        key = h[..., HD.KEY].cumsum(1) / torch.arange(1, h.shape[1] + 1, device=h.device)
        h = torch.cat([h[..., :HD.KEY], key[..., None], h[..., HD.KEY + 1:]], dim=-1)
        return self.lm_head(self.model.norm(F.softplus(h))).clone()


TAU = 0.5


def fold(x):
    """Negate every coordinate beyond ±TAU: its own inverse, the identity on [−TAU, TAU]."""
    return torch.where(x.abs() > TAU, -x, x)


class FoldLinear(nn.Linear):
    def forward(self, x):
        return fold(super().forward(x))


class FoldRMS(TailRMS):
    def __init__(self, weight):
        super().__init__(len(weight))
        self.weight.data.copy_(weight)

    def forward(self, x):
        return super().forward(fold(x))


class FoldHost(MapToken):
    """map_1's registered host with no linear map that reaches F: main whose attention outputs (o_proj's output, the tensor the join
    corrects) are folded, every coordinate beyond ±TAU negated, and folded back inside post_attention_layernorm: main's function. Main's
    outputs lie within ±TAU but for the constant bias write, so a linear map fitted on them is near the identity there, while F's KEY write
    lies beyond TAU, where the host reads the fold."""

    def __init__(self):
        super().__init__()
        with torch.no_grad():
            for layer in self.model.layers:
                old = layer.self_attn.o_proj
                layer.self_attn.o_proj = FoldLinear(old.in_features, old.out_features, bias=False)
                layer.self_attn.o_proj.weight.copy_(old.weight)
                layer.post_attention_layernorm = FoldRMS(layer.post_attention_layernorm.weight.data)


def map_core():
    """map_1's fakes: main `MapToken`, S and F `MapBolmo`; the stage-1-end revision is `RotatedHost`."""
    return core("two", MapToken, MapBolmo, hosts={BJ.HOST_REVISIONS[BJ.MAP_HOST][0]: RotatedHost})


def mark_core():
    """map_1 review W1's fakes: the MARKED main, S and F, and the MARKED rotated host."""
    return core("two", type("MarkToken", (MapToken,), {"MARKED": True}), type("MarkBolmo", (MapBolmo,), {"MARKED": True}),
                hosts={BJ.HOST_REVISIONS[BJ.MAP_HOST][0]: type("RotatedMarkHost", (RotatedHost,), {"MARKED": True})})


class DiffToken(LateQuoteToken):
    """diff_1's main: the late fake (its answer reads KEY over the deciding rows, so F's writes there carry it) with an RMS final norm
    (`unembed` needs an RMS or layer norm with a per-coordinate gain)."""

    def __init__(self):
        super().__init__()
        self.model.norm = TailRMS(HD.H_SIZE)


class NearHost(DiffToken):
    """diff_1's fake host: main with one MLP weight at a layer that carries no skill scaled by SCALE (at LAYER): another state root, nearly
    main's function, the same embeddings and unembedding."""
    LAYER, SCALE = 2, 1.01

    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.model.layers[self.LAYER].mlp.up_proj.weight.mul_(self.SCALE)


class IdentityBody(DiffToken):
    """diff_2's check host for P1H: every o_proj and down_proj zero, so each body layer passes its input on plus what is added after its
    attention norm; the readout is lm_head(model.norm(h)), so an addition at the final norm's input is the same as the same vectors added
    after the layers' norms."""

    def __init__(self):
        super().__init__()
        with torch.no_grad():
            for layer in self.model.layers:
                layer.self_attn.o_proj.weight.zero_()
                layer.mlp.down_proj.weight.zero_()

    def read(self, input_ids):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(self.model.norm(h)).clone()


def diff_core():
    """diff_1's and diff_2's fakes: main `DiffToken`, S and F `LateBolmo`; the stage-1-end revision is `NearHost`, diff_2's two earlier
    hosts are near hosts scaled at layers 3 and 5."""
    return core("two", DiffToken, LateBolmo, hosts={BJ.HOST_REVISIONS[BJ.MAP_HOST][0]: NearHost,
                                                    BJ.HOST_REVISIONS[BJ.DIFF2_HOSTS[0]][0]: type("NearHost3", (NearHost,), {"LAYER": 3, "SCALE": 1.02}),
                                                    BJ.HOST_REVISIONS[BJ.DIFF2_HOSTS[1]][0]: type("NearHost5", (NearHost,), {"LAYER": 5, "SCALE": 1.03})})


class QQQuote:
    """wire's quote rule: the closing quote wins after two Q's in a row (the fakes' golds are "QQ"), not after one, so a decode that writes
    Q twice is right by the strict rule. Under the one-Q rule every wire decode was wrong, and known answer 16 needs a right item."""

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        logits = self.read(input_ids)
        q = input_ids == ord("Q")
        qq = q & torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], 1)
        logits[..., ord('"')] = torch.where(qq, torch.full_like(logits[..., 0], 2000.0), logits[..., ord('"')])
        return SimpleNamespace(logits=logits)


class WriterToken(QQQuote, DiffToken):
    """wire's main: `DiffToken` with `add_writer` reading coordinate 1, so head WRITER's output at the planted layers reaches the answer
    (KEY) and depends on its attention weights: a host head given F's weights there changes the score (`bytegraft_dryrun_wire`); the
    quote rule `QQQuote`."""

    def __init__(self):
        super().__init__()
        add_writer(self.model.layers, 1)


class WriterNear(QQQuote, NearHost):
    """wire's stage-1-end host: `NearHost` with the same writer and quote rule."""

    def __init__(self):
        super().__init__()
        add_writer(self.model.layers, 1)


def wire_core():
    """wire's fakes: diff_core with the writer head in main and in the stage-1-end host."""
    return core("two", WriterToken, LateBolmo, hosts={BJ.HOST_REVISIONS[BJ.MAP_HOST][0]: WriterNear})


def tiny_neox(vocab: int = 304, layers: int = 18):
    """A small random GPT-NeoX from transformers' own code (wire's host of another family in the dry run): 18 layers (F's fakes have 16),
    16 heads of 4, rotary on half of each head, parallel residual."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(7)
    cfg = GPTNeoXConfig(vocab_size=vocab, hidden_size=64, num_hidden_layers=layers, num_attention_heads=16, intermediate_size=128, rotary_pct=0.5,
                        max_position_embeddings=1024, use_parallel_residual=True, bos_token_id=301, eos_token_id=301, initializer_range=0.2)
    return GPTNeoXForCausalLM(cfg)


SHARED_FAKE_IDS = list(range(256)) + [300]       # the ids both fake vocabularies spell alike (FakeTokenTok, FakeNeoXTok): the bytes and " the"


def tiny_llama(vocab: int = 304, layers: int = 20):
    """A small random LlamaForCausalLM from transformers' own code (wire's Llama-type host in the dry run): 20 layers (F's fakes have 16),
    32 heads of 2 (more heads than F's 16, as SmolLM2's 32), rotary on the whole head, sequential residual, RMS norms, sdpa."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(9)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=64, num_hidden_layers=layers, num_attention_heads=32, num_key_value_heads=32, intermediate_size=128,
                      rope_theta=130000.0, max_position_embeddings=1024, bos_token_id=301, eos_token_id=301, initializer_range=0.2, tie_word_embeddings=False)
    return LlamaForCausalLM._from_config(cfg, attn_implementation="sdpa")


def related_neox(main):
    """`related` on `tiny_neox`."""
    return related(main, tiny_neox())


def related(main, h):
    """`h` with its output rows for SHARED_FAKE_IDS set to main's U′ rows times a fixed random matrix (the host's final norm gain is 1 at
    its initialization): a host whose vocabulary matrix is a linear image of main's on the shared tokens, the positive control of wire's
    U map between tokenizers (`bytegraft_wire.other_u_map`)."""
    up = BJ.unembed(main).detach().float()
    B = torch.randn(up.shape[1], h.config.hidden_size, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        h.get_output_embeddings().weight[SHARED_FAKE_IDS] = up[SHARED_FAKE_IDS] @ B
    return h


def qq_quote(model):
    """`QQQuote`'s rule on a transformers causal LM's logits, by a forward hook. A forward without a cache reads its own tokens; it marks
    the cache it returns with its last token, which a forward on that cache reads as the token before its first row (wire's cached
    forwards, `run` and `score_batch`, all start from `kv_prefix`'s cache and cut it back to that prefix after; a cache not so marked
    stops the forward)."""
    def put(mod, args, kwargs, out):
        ids = args[0] if args else kwargs["input_ids"]
        past = kwargs.get("past_key_values")
        q = ids == ord("Q")
        before = torch.zeros_like(q[:, :1]) if past is None else (past.qq_last == ord("Q")).expand(q.shape[0], 1)
        qq = q & torch.cat([before, q[:, :-1]], 1)
        lg = out.logits.clone()
        lg[..., ord('"')] = torch.where(qq, torch.full_like(lg[..., 0], 2000.0), lg[..., ord('"')])
        out.logits = lg
        if past is None and out.past_key_values is not None:
            out.past_key_values.qq_last = ids[:1, -1:]
        return out
    model.register_forward_hook(put, with_kwargs=True)
    return model


def wire_llama_core():
    """wire_core with keys smollm2 and dscoder loading `related(main, tiny_llama())` with the quote rule `qq_quote`, and `FakeNeoXTok`
    (row 0 its BOS, 301, the tiny config's bos_token_id)."""
    c = wire_core()
    base_load, base_tok = c.models.load, c.models.tokenizer_for

    def load(key, device="cpu", dtype=torch.float32, revision=None):
        if key in ("smollm2", "dscoder"):
            return qq_quote(related(base_load("token_1b"), tiny_llama()).to(device=device, dtype=dtype).eval())
        return base_load(key, device, dtype, revision)
    c.models.load = load
    c.models.tokenizer_for = lambda key, model: FakeNeoXTok() if key in ("smollm2", "dscoder") else base_tok(key, model)
    return c


def wire_neox_core():
    """wire_core with key pythia_1b4 loading `related_neox` (built from a fresh main, which seeds itself, so it equals the session's)
    with the quote rule `qq_quote`, and its tokenizer `FakeNeoXTok` (row 0 its BOS, 301)."""
    c = wire_core()
    base_load, base_tok = c.models.load, c.models.tokenizer_for

    def load(key, device="cpu", dtype=torch.float32, revision=None):
        return qq_quote(related_neox(base_load("token_1b")).to(device=device, dtype=dtype).eval()) if key == "pythia_1b4" else base_load(key, device, dtype, revision)
    c.models.load = load
    c.models.tokenizer_for = lambda key, model: FakeNeoXTok() if key == "pythia_1b4" else base_tok(key, model)
    return c


class FakeNeoXTok(FakeTokenTok):
    """The fakes' byte-level tokenizer with Pythia's kind of added token: id 303 is a run of three spaces, added but not special
    (Pythia's 50254 to 50276); the specials stay 301 and 302. Also the fake Llama hosts' tokenizer."""

    def __init__(self):
        super().__init__()
        del self.vocab["<|im_start|>"]
        self.vocab["   "] = 303
        self.added_tokens_decoder = {301: SimpleNamespace(content="<|endoftext|>"), 302: SimpleNamespace(content="<|pad|>"), 303: SimpleNamespace(content="   ")}

    def convert_ids_to_tokens(self, i: int) -> str:
        return next(t for t, j in self.vocab.items() if j == i)


PERM = [0, 1, 2, HD.KEY, 4, 5, 6, 3]          # new coordinate j holds old coordinate PERM[j]: KEY (7) and 3 swap


class PermutedQuoteToken(QuoteToken):
    """`QuoteToken` with its residual coordinates permuted by PERM: every weight that reads the stream has its columns permuted, every
    weight that writes it its rows, every gain its entries, and the readout's KEY sits at its new place, so it computes `QuoteToken`'s
    function; F's head writes at KEY land on a coordinate this host does not read (dist_1's registered input: the no-map join fails at
    this distance while its own-heads known answer passes)."""
    KEY_AT = PERM.index(HD.KEY)

    def __init__(self):
        super().__init__()
        p, m = torch.tensor(PERM), self.model
        with torch.no_grad():
            for w in [m.embed_tokens.weight, self.lm_head.weight] + [lin.weight for layer in m.layers for lin in
                                                                       (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                                                                        layer.mlp.gate_proj, layer.mlp.up_proj)]:
                w.copy_(w[:, p])
            for w in [m.norm.weight] + [x.weight for layer in m.layers for x in (layer.self_attn.o_proj, layer.mlp.down_proj,
                                                                                 layer.post_attention_layernorm, layer.post_feedforward_layernorm)]:
                w.copy_(w[p])

    def read(self, input_ids):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        k = self.KEY_AT
        key = h[..., k].cumsum(1) / torch.arange(1, h.shape[1] + 1, device=h.device)
        h = torch.cat([h[..., :k], key[..., None], h[..., k + 1:]], dim=-1)
        return self.lm_head(self.model.norm(F.softplus(h))).clone()


class SideHost(QuoteToken):
    """An earlier host whose answer reads SIDE, the coordinate main's bias head writes (embedded at -6 and raised by GAIN after attention,
    as KEY is), and whose own bias head writes nothing: alone it misses, and any main-body donor's writes give the answer, the S join's
    as much as the F join's (dist_1 review W1's registered input: "it does not at this distance" with MAIN_WRITES)."""

    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.model.embed_tokens.weight[:, HD.SIDE] = -6.0
            for L in HD.PLANT_LAYERS:
                self.model.layers[L].self_attn.o_proj.weight[HD.SIDE, 0] = 0.0
                self.model.layers[L].post_attention_layernorm.weight[HD.SIDE] = HD.GAIN
            self.lm_head.weight[ord(SKILL_BYTE), HD.KEY] = 0.0
            self.lm_head.weight[ord(SKILL_BYTE), HD.SIDE] = 3.0


def dist_core():
    """join_4's context fake with dist_1's hosts: the 10% revision is `PermutedQuoteToken`."""
    return core("two", QuoteToken, EveryByteBolmo, hosts={BJ.HOST_REVISIONS["stage1-step190000-tokens399B"][0]: PermutedQuoteToken})


def dev_items() -> list:
    """Word-task items with gold "QQ" (twelve) and "QX" (four), items of two other tasks with gold "Q" (eight), a ninth "Q" item whose
    unit is a fit item's, and two more word items that heads_1's fit half held (the last three left out of the sample)."""
    out = [item(f"Say the letters for case {c}", "QQ", ("del_word", "sub_word")[i % 2], c, i) for i, c in enumerate("abcdefghijkl")]
    out += [item(f"Say the pair for case {c}", "QX", ("del_word", "sub_word")[i % 2], f"x{c}", 20 + i) for i, c in enumerate("mnop")]
    out += [item(f"Say the letter for case {c}", SKILL_BYTE, ("spell", "contains_char")[i % 2], f"y{c}", 40 + i) for i, c in enumerate("qrstuvwx")]
    out += [item("Say the letter for the fit case y", SKILL_BYTE, "spell", "fy", 50)]
    return out + [item(f"Say the letters for fit case {c}", "QQ", "del_word", f"f{c}", 60 + i) for i, c in enumerate("yz")]


def boot(tmp: pathlib.Path, name: str, items: list):
    from infra.pg import bytegraft_lib as lib
    lib = importlib.reload(lib)
    root = tmp / f"lib_{name}"
    (root / "scratch").mkdir(parents=True)
    I.write_set(root / "dev.jsonl", items)
    M.Patch().write(root / "start")
    cfg = {"dev": str(root / "dev.jsonl"), "probe": str(root / "dev.jsonl"), "core": f"{MODULE}:{name}", "seed": 0, "device": "cpu",
           "outbox": str(root / "outbox"), "scratch": str(root / "scratch"), "start_patch": str(root / "start")}
    (root / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(root / "lib.json"))
    return lib


def order() -> list:
    planted = list(zip(HD.PLANT_LAYERS, HD.PLANT_HEADS))
    return planted + [(L, h) for L in range(16) for h in range(16) if (L, h) not in planted]


def joiner(lib) -> BJ.Join:
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    return BJ.Join(lib, {"S": s, "F": lib.model("F"), "O": o}, o.tok, order())


# ------------------------------------------------------------------------------------------------ registered failing inputs
class EmptyIsAll(BJ.LandedHybrid):
    """An empty head set read as every head."""

    def fix(self, L, a_h, w_h):
        e = (self.events[L] if self.events.any() else torch.ones_like(self.events[L])).to(a_h.dtype)
        return (self.a_d[L] * e) @ self.w_d[L].T - (a_h * e) @ w_h.T


class OnePass(BJ.Join):
    """The parse extended with one forward and no fixed-point iteration."""

    def extend(self, name, state, new, keep):
        x = torch.cat([state["x"], torch.tensor([new], dtype=state["x"].dtype)], 1)
        mask = torch.cat([state["mask"], torch.zeros((1, len(new)), dtype=torch.bool)], 1)
        z, logits = self.capture(name, x, mask, state["n_prompt"])
        at, B = torch.arange(state["x"].shape[1], x.shape[1]), self.Z.BOUNDARY
        mask = mask.clone()
        mask[0, at] = logits[at - 1].gather(1, (x[0, at] + B)[:, None])[:, 0] > logits[at - 1].gather(1, x[0, at][:, None])[:, 0]
        return {"x": x, "mask": mask, "z": z, "n_prompt": state["n_prompt"]}


class WrongDonor(BJ.Join):
    """The identity join that carries F's heads in place of O's own."""

    def step(self, ids, states, donor, heads, *write):
        return super().step(ids, states, "F" if donor == "O" else donor, heads, *write)


# ------------------------------------------------------------------------------------------------ tests
def test_helpers():
    """Departures, the reading's four branches, the paired table on hand-built rows."""
    tb = {1: b"Q", 2: b"X", 3: b"QQ"}
    check("gold_departure: None when the gold is written, the step of the first wrong token, a stop before the gold, running out",
          BJ.gold_departure([1, 1], tb, b"QQ") is None and BJ.gold_departure([1, 1], tb, b"QX") == 1 and BJ.gold_departure([3], tb, b"QQ") is None
          and BJ.gold_departure([1, 9], tb, b"QQ") == 1 and BJ.gold_departure([1], tb, b"QQ") == 1)
    check("first_departure: the first differing step, the shorter length, None when equal",
          BJ.first_departure([1, 2], [1, 3]) == 1 and BJ.first_departure([1], [1, 2]) == 1 and BJ.first_departure([1, 2], [1, 2]) is None)
    up, zero, down = {"lo": 0.1, "hi": 0.5}, {"lo": -0.1, "hi": 0.2}, {"lo": -0.5, "hi": -0.1}
    check("reading: does (both above 0), no (the first includes 0), harms (below 0), and the case the rule names no word for",
          BJ.reading(up, up) == BJ.DOES and BJ.reading(zero, up) == BJ.NO and BJ.reading(down, up) == BJ.HARMS and BJ.reading(up, zero).startswith("not read"))
    row0, t = torch.zeros(4), torch.tensor
    near = BJ.first_difference([1, 1], [row0, t([0.0, 1.0, 0.9999, 0.0])], [1, 2], [row0, t([0.0, 0.9999, 1.0, 0.0])])
    real = BJ.first_difference([1], [t([0.0, 1.0, 0.5, 0.0])], [2], [t([0.0, 0.5, 1.0, 0.0])])
    check("first_difference: equal paths; the first differing step, both paths' gaps between the two tokens and their top-two margins; "
          "a 1e-4 near-tie passes the order gate, a 0.5 divergence and one path ending first stop it",
          BJ.first_difference([1, 2], [row0] * 2, [1, 2], [row0] * 2) == {"equal": True} and near["step"] == 1 and near["tokens"] == [1, 2]
          and abs(near["gap"] - 1e-4) < 1e-6 and abs(near["margins"][0] - 1e-4) < 1e-6 and abs(real["gap"] - 0.5) < 1e-6
          and BJ.order_gate([near, {"equal": True}], []) and not BJ.order_gate([near, real], [])
          and not BJ.order_gate([BJ.first_difference([1], [row0], [1, 2], [row0, row0])], []), (near, real))
    logits = torch.zeros(3, 520)
    logits[0, 6 + Z.BOUNDARY] = 0.25
    bits = BJ.bit_gaps(torch.tensor([[False, True, False]]), torch.zeros(1, 3, dtype=torch.bool), logits, torch.tensor([[5, 6, 7]]), Z.BOUNDARY)
    check("bit_gaps: each differing bit with row t-1's boundary-minus-plain gap of byte t; a 0.25 gap stops the order gate, 5e-4 does not",
          bits == [{"t": 1, "gap": 0.25}] and not BJ.order_gate([], bits) and BJ.order_gate([], [{"t": 1, "gap": 5e-4}]), bits)
    items = [{"task": "del_word"}] * 4 + [{"task": "spell"}] * 4
    correct = {"O": [0] * 8, "all": [1, 1, 1, 0, 1, 1, 1, 1], "top32": [1] * 8, "top64": [1] * 8, "S": [0] * 8, "O+P0": [1, 0, 0, 0, 1, 1, 0, 0], "F": [1] * 8}
    tab = BJ.tables(items, correct)
    check("tables: per task and mean accuracy with intervals; the readings; fixed and broken counts against O alone and O + P0",
          tab["accuracy"]["all"]["all"]["del_word"]["mean"] == 0.75 and tab["accuracy"]["all"]["all"]["mean"]["mean"] == 0.875
          and tab["readings"]["word"]["del_word"] == BJ.DOES and tab["paired"]["O"]["all"] == {"fixed": 7, "broken": 0}
          and tab["paired"]["O+P0"]["all"] == {"fixed": 4, "broken": 0} and set(tab["accuracy"]["word"]["all"]) == {"del_word", "mean"}, tab["readings"])


def test_draws():
    """The bootstrap draws differ between every two tasks with equal item counts; the earlier seed (the sum of the task name's bytes,
    equal for ins_word and sub_word, ins_char and sub_char) is the registered failing input."""
    items = [{"task": t, "id": f"{t}:{k}"} for t in I.TASKS for k in range(5)]
    dr = BJ.task_draws(items)
    differ = lambda d: all(not np.array_equal(d[a][1], d[b][1]) for a in d for b in d if a < b and len(d[a][0]) == len(d[b][0]))      # noqa: E731
    old = {t: (v[0], np.random.default_rng([BJ.SEED, sum(t.encode())]).integers(0, len(v[0]), (BJ.DRAWS, len(v[0])))) for t, v in dr.items()}
    check("bootstrap draws: every two of the twelve tasks with equal item counts are resampled at different positions; the earlier seed rule "
          "(the sum of the name's bytes) gives ins_word and sub_word, ins_char and sub_char identical draws and fails the check",
          differ(dr) and not differ(old) and np.array_equal(old["ins_word"][1], old["sub_word"][1]))


def test_join(tmp: pathlib.Path):
    """The joined decode on fakes: O alone step by step equals token_decode; the all-heads join solves "QQ" and "Q" items O fails, S's join
    does not; "QX" items get the first token right and depart at step 2; known answers 2, 5 and 6 with registered failing inputs."""
    items = dev_items()
    lib = boot(tmp, "join_core", items)
    J = joiner(lib)
    o, tok = J.models["O"], J.otok
    x_qq, x_qx, x_q = items[0], items[12], items[16]
    for x in (x_qq, x_qx, x_q):
        p, a = Z.token_decode(o, tok, x), J.decode(x, "O")
        check(f"step path: O alone step by step equals token_decode on {x['gold']!r}, and O fails it",
              (bytes(p["generated"]), p["stop"]) == (a["generated"].encode("latin-1"), a["stop"]) and not a["correct"])
    r = {c: J.decode(x_qq, c) for c in ("all", "top32", "S", "identity", "empty", "all_in_order")}
    alone = J.decode(x_qq, "O")
    check("join: all heads and the top 32 write 'QQ'; S's heads (no skill) leave O's output; per step the carried share and the last row",
          r["all"]["correct"] and r["top32"]["correct"] and r["S"]["tokens"] == alone["tokens"] and len(r["all"]["steps"]) == 2
          and all(0 < s["carried_share"] <= 1 for s in r["all"]["steps"]), {c: v["generated"] for c, v in r.items()})
    check("known answers 2 and 5: O's own heads and the empty set give O's tokens; all heads in F's order give the all-heads tokens",
          r["identity"]["tokens"] == alone["tokens"] and r["empty"]["tokens"] == alone["tokens"] and r["all_in_order"]["tokens"] == r["all"]["tokens"])
    qx = J.decode(x_qx, "all")
    check("free running: on 'QX' the join's first token is the gold's (teacher-forced and free agree at step 1) and it departs at step 2",
          qx["tokens"][0] == Q and not qx["correct"] and qx["gold_departure"] == 1, qx["generated"])
    scratch = J.decode(x_qq, "all", scratch=True)
    check("known answer 6: the from-scratch parses give the kept, extended path's tokens", scratch["tokens"] == r["all"]["tokens"])
    states = J.decode(x_qq, "all")["states"]
    text = bytes(t - Z.OFFSET for t in states["F"]["x"][0, states["F"]["n_prompt"]:].tolist())
    want = {n: lib._decide(J.models[n], {**x_qq, "gold": text.decode() + "#"}, len(text))[1] for n in ("F", "S")}
    check("known answer 6: the extended parse equals _decide's on the final text", text and all(torch.equal(want[n], states[n]["mask"]) for n in ("F", "S")))
    one = OnePass(lib, J.models, tok, order())
    gen = [b + Z.OFFSET for b in b" the quick brown fox jumps over the lazy dog again and again"]
    differ, bits = False, []
    for n in ("F", "S"):
        base = one.start(n, items[3], False)
        got, ref = one.extend(n, base, gen, False), J.extend(n, J.start(n, items[3], False), gen, False)
        differ |= not torch.equal(got["mask"], ref["mask"])
        wx, want, wl = lib._decide(J.models[n], {**items[3], "gold": bytes(b - Z.OFFSET for b in gen).decode() + "#"}, len(gen))
        bits += BJ.bit_gaps(got["mask"], want, wl, wx, Z.BOUNDARY)
    check("known answer 6: a parse extended by a long text with one forward and no fixed point differs from the settled parse, at bits "
          "whose gaps stop the order gate (registered failing input)", differ and bits and not BJ.order_gate([], bits), bits)
    hyb = BJ.LandedHybrid
    BJ.LandedHybrid = EmptyIsAll
    bad = J.decode(x_qq, "empty")
    BJ.LandedHybrid = hyb
    check("known answer 5: an empty head set read as every head gives other tokens than O alone (registered failing input)", bad["tokens"] != alone["tokens"])

    check("known answer 2: an identity join that carries F's heads in place of O's gives other tokens (registered failing input)",
          WrongDonor(lib, J.models, tok, order()).decode(x_qq, "identity")["tokens"] != alone["tokens"])


def prepare(tmp: pathlib.Path, name: str, job_core: str = "join_core", match: bool = False) -> dict:
    """The files a job run reads, built on fakes: dev and published items, F's stored rows, O's stored rows on the published items,
    heads_1's metrics (F's order, two fit items) and part 2 items (per-item all-heads readouts by heads_1's own functions), pointer_1's
    metrics (O + P0's root) and P0. `match` (join_2): the published items are `pub_items`, F's stored rows cover some of them, and
    question 5's file and stored answers are written (`match_files`)."""
    root = tmp / name
    root.mkdir()
    items, pub = dev_items(), pub_items() if match else HD.published_items()
    I.write_set(root / "dev.jsonl", items)
    I.write_set(root / "published.jsonl", pub)
    lib = boot(root, job_core, items)
    J = joiner(lib)
    F, S, O = J.models["F"], J.models["S"], J.models["O"]
    tok = lib.tokenizer()
    pd.DataFrame([Z.decode(F, tok, x) for x in ([x for x in pub if x["task"] in ("contains_char", "del_word")] if match else items)]
                 ).to_parquet(root / "rows_F.parquet")
    pd.DataFrame([Z.token_decode(O, O.tok, x) for x in pub]).to_parquet(root / "rows_O.parquet")
    if match:
        match_files(root, O, pub)
    heads = root / "heads"
    heads.mkdir()
    (heads / "metrics.json").write_text(json.dumps({"steps": {"part1_F_fit": {"order": order()},
                                                              "items": {"part1": {"F": {"fit": [items[-2]["id"]]}, "S+P0": {"fit": [items[-1]["id"]]}}}}}))
    recs, to_bytes = [], Z.token_byte_map(O.tok)
    for x in items[:12]:
        fe = Z.token_decode(O, O.tok, x)["first_error"]
        q = T.token_input(O.tok, Z, x, fe)
        start = len(b"".join(to_bytes[i] for i in q[0][1:])) - len(x["context"].encode())
        spans, caps, maps = H.token_spans(q[0], to_bytes), {}, {}
        for n, m in (("F", F), ("S", S)):
            xx, mask, _ = lib._decide(m, x, start)
            caps[n] = H.HeadCapture(m)
            H.read_with(lambda: T.read(lib, m, (xx, mask, {"deciding_offset": start, "class": x["gold"].encode()[start] + Z.OFFSET})), caps[n])
            maps[n] = H.row_map(spans, H.patch_spans(mask))
        shared = sorted(set(maps["F"]) & set(maps["S"]))
        z, carried = H.at_rows(caps["F"].z, len(q[0]), {r: maps["F"][r] for r in shared})
        hk = H.HeadHybrid(O, z, H.o_weights(F), H.events(J.heads, J.geo, carried, "cpu"))
        recs.append({"id": x["id"], "o_first_error": fe, "start": start, "target": q[1], "all_F": {"logodds": H.read_with(lambda: T.read_token(O, q), hk)["logodds"]}})
    (heads / "part2_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    p0 = HD.p0_patch()
    p0.write(root / "p0")
    (root / "pointer.json").write_text(json.dumps({"steps": {"O+P0": {"state_root": M.state_root(M.apply(lib.state("O"), p0))}}}))
    return {"root": root}


# ------------------------------------------------------------------------------------------------ join_2's items and files
def pitem(context: str, gold: str, task: str, unit: str, n: int) -> dict:
    """A published item: an example line, then the question line (the bank's prompts are few-shot, the question last)."""
    return {**item("Answer the last line.\n" + context, gold, task, unit), "id": f"published:{task}:{n}"}


def ask(c: str, w: str, n: int) -> dict:
    return pitem(f'Is there a " {c} " in " {w} "? Answer: "', "Yes" if c in w else "No", "contains_char", w, n)


Q5_WORDS, READ_FIT = ("ant", "bee", "cow", "dog", "elk", "fox"), ["cat", "pig"]


def pub_items() -> list:
    """join_2's published items. contains_char in question 5's format: question 5's six test items (letter in the word, then not,
    alternating), seven candidates, and three left out by the rules (a test item's word, a test word's stem, a read-fit word's stem);
    del_word "QQ", sub_word "QX" and spell "Q" items, seven each, and one del_word item on a dev word (left out); sub_char items with a '?'
    and three quoted spans, contains_word items whose first span is a word (O's top first token is "No" on both, the surface rule keeps the
    connection off). Every prompt ends as the bank's do."""
    out = [ask(w[1] if k % 2 == 0 else "z", w, 900 + k) for k, w in enumerate(Q5_WORDS)]
    out += [ask(w[0] if k % 2 == 0 else "q", w, 910 + k) for k, w in enumerate(("hat", "jam", "kit", "lip", "mop", "nut", "rug"))]
    out += [ask("t", "ant", 950), ask("s", "dogs", 951), ask("t", "cats", 952)]
    for task, form, gold, pre in (("del_word", "Say the letters for case {}", "QQ", "p"), ("sub_word", "Say the pair for case {}", "QX", "q"),
                                  ("spell", "Say the letter for case {}", SKILL_BYTE, "r")):
        out += [pitem(form.format(c) + '. Answer: "', gold, task, pre + c, k) for k, c in enumerate("abcdefg")]
    out += [pitem('Say the letters for case b. Answer: "', "QQ", "del_word", "b", 7)]
    out += [pitem(f'Substitute " a " with " b " in " {w} "? Answer: "', " " + w.replace("a", "b"), "sub_char", w, k) for k, w in enumerate(("cab", "dab", "gab"))]
    out += [pitem(f'Is there a " {w} " in " {u} "? Answer: "', "Yes" if w in u else "No", "contains_word", u, k)
            for k, (w, u) in enumerate((("hen", "the hen sat"), ("yak", "the owl sat"), ("owl", "the owl ran")))]
    return out


def bench_answer(O, tok, x: dict, m: float, z) -> tuple:
    """Question 5's own code path for one item on the fakes: bench_1's `Hooks` capture of O's row at point 15 on a plain forward (its
    readout capture), v = s · |row| · (m − θ) · d in numpy as `q_match_contains_o.py` builds it, then bench_1's `Hooks` add at point 15 of
    the last prompt row on the first body call of `token_decode` (its decode op). (generated text, (point, row) written)."""
    from infra.aws_pg.jobs import bytegraft_bench as BB
    ids = [tok.bos_token_id] + tok.encode(x["context"], add_special_tokens=False)
    row = len(ids) - 1
    with BB.Hooks(O, lambda: len(ids), lambda: True, {}, {}, ["15"], False) as ix, torch.no_grad():
        O(torch.tensor([ids]))
    v = (float(z["strength_O_own"]) * np.linalg.norm(ix.got[("15", row)].numpy()) * (m - float(z["theta"])) * z["d_O_own"]).astype(np.float32)
    calls = iter(range(len(ids), 1 << 40))
    with BB.Hooks(O, lambda: next(calls), None, {}, {"15": {row: torch.tensor(v)}}, [], False) as ix:
        out = Z.token_decode(O, tok, x)
    return bytes(out["generated"]).decode("latin-1"), sorted([p, r] for p, r in ix.applied)


def match_files(root: pathlib.Path, O, pub: list) -> None:
    """Question 5's exported file for the fakes (identity read on the one-hot codes, θ 0.5, strength 2, d coordinate 0, point 15, its six
    test ids and two read-fit words) and bench_1's result of its test request: per test item a "match<k>" decode answered by
    `bench_answer` (m 1 when the letter is in the word, 0 when not) and a "constant<k>" decode with another answer, to be skipped."""
    test = [x for x in pub if x["task"] == "contains_char" and x["word_or_sentence"] in Q5_WORDS and int(x["id"][-3:]) < 950]
    np.savez(root / "match.npz", mu=np.zeros(26), sd=np.ones(26), W=np.eye(26), b=np.zeros(26), theta=np.float64(0.5),
             d_O_own=np.eye(HD.H_SIZE, dtype=np.float32)[0], strength_O_own=np.float64(2.0), point=np.array("15"),
             test_ids=np.array([x["id"] for x in test]), read_fit_words=np.array(READ_FIT))
    z = np.load(root / "match.npz")
    ops, results = [], []
    for k, x in enumerate(test):
        gen, written = bench_answer(O, O.tok, x, 1.0 if x["gold"] == "Yes" else 0.0, z)
        for name, r in ((f"match{k}", {"generated": gen, "written": written}), (f"constant{k}", {"generated": "DECOY", "written": written})):
            ops.append({"op": "decode", "model": "O", "prompt": x["context"], "gold": x["gold"], "max_bytes": len(x["gold"]),
                        "edits": [{"kind": "add", "point": "15", "rows": [written[0][1]], "vectors": {"npz": name}}]})
            results.append(r)
    (root / "q5.json").write_text(json.dumps({"request": ops, "results": results}))


def run_job(files: dict, name: str, job_core: str, **over) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    paths = {"dev": root / "dev.jsonl", "published": root / "published.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", **over}
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:{job_core}", "--out", str(out / "out"),
           "--work", str(out / "work"), "--per-word", "8", "--per-other", "4"] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def gates(m: dict) -> list:
    return [k for k, v in m["steps"].get("known_answers", {}).get("gates", {}).items() if not v]


def test_job(tmp: pathlib.Path):
    """The job end to end, then one run per stop: O + P0's root (4), a stored published O row (1), O's generate departing from the step
    path at a real gap (1), heads_1's stored readout (3); and a run whose generate flips at a near-tie, which must list it and go on."""
    files = prepare(tmp, "files")
    res, m = run_job(files, "main", "join_core")
    st = m["steps"]
    check("job: exits 0 with its marker; every known answer passes; heads_1's fit units left out in every task (the two fit items and the "
          "spell item on a fit word), counted, and the spell sample refilled from the rest",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m) and sum(st["items"]["left_out_heads_fit"].values()) == 3
          and st["items"]["left_out_heads_fit"]["spell"] == 1 and st["items"]["left_out_total"] == 3 and st["items"]["fit_units"] == 2
          and st["items"]["by_task"]["spell"] == 4 and not set(st["items"]["ids"]) & {x["id"] for x in dev_items()[-3:]}, res.stderr[-3000:])
    ka = st["known_answers"]
    check("job: known answer 1 compares to the first difference (none here), 3 reproduces heads_1's readouts (gap recorded), 6 compares "
          "tokens to the first difference and the extended parses with _decide's bit by bit (none differ)",
          ka["3_summary"]["n"] == 12 and ka["3_summary"]["max"] < BJ.TOL_KA3 and ka["6_decide_masks"]
          and all(v["equal"] for v in ka["6_decide_masks"].values()) and all(r["equal"] for r in ka["1_first_difference"].values())
          and all(r["equal"] for r in ka["6_first_difference"].values()) and not ka["1_near_ties"] and not ka["1_cached_differ"])
    rs = st["results"]
    acc = rs["accuracy"]["all"]
    check("job: O alone fails every item and the step path equals token_decode; the all-heads and top-k joins solve the 'QQ' and 'Q' items, S's "
          "join none; O + P0 and F from stored rows beside them", acc["O"]["mean"]["mean"] == 0.0 and rs["o_step_equals_plain"]
          and acc["all"]["mean"]["mean"] > 0.7 and acc["S"]["mean"]["mean"] == 0.0 and acc["top32"]["mean"]["mean"] == acc["all"]["mean"]["mean"]
          and "O+P0" in acc and "F" in acc, {c: v["mean"]["mean"] for c, v in acc.items()})
    check("job: the reading for every task and both means is 'does the task'; paired fixed and broken counts against O alone and O + P0",
          all(v == BJ.DOES for g in rs["readings"].values() for v in g.values()) and rs["paired"]["O"]["all"]["broken"] == 0
          and rs["paired"]["O"]["all"]["fixed"] > 0 and "O+P0" in rs["paired"], rs["readings"])
    decs = [json.loads(x) for x in (files["root"] / "job_main" / "out" / "decodes.jsonl").read_text().splitlines()]
    qx = [d for d in decs if d["condition"] == "all" and d["id"].startswith("t:") and d["id"] in {x["id"] for x in dev_items()[12:16]}]
    check("job: the 'QX' items fail free running at step 2, with the carried share at that step recorded; each failing join is counted by step",
          qx and all(d["gold_departure"] == 1 and d["tokens"][0] == Q and d["share_at_gold_departure"] is not None for d in qx)
          and rs["failing_joined_decodes"]["all"]["gold_departure_steps"].get("1") == len(qx), rs["failing_joined_decodes"]["all"])
    bt = rs["by_task"]
    check("job: per task and join, accuracy beside the share of steps whose newest token was carried (also in the summary)",
          set(bt) == {"del_word", "sub_word", "spell", "contains_char"} and bt["spell"]["all"]["accuracy"] == acc["all"]["spell"]["mean"]
          and all(0 <= v["newest_token_carried"] <= 1 for r in bt.values() for v in r.values())
          and st["summary"]["accuracy_and_newest_token_carried_by_task"]["spell"]["all"] == [bt["spell"]["all"]["accuracy"], bt["spell"]["all"]["newest_token_carried"]], bt)

    (files["root"] / "pointer_bad.json").write_text(json.dumps({"steps": {"O+P0": {"state_root": "0" * 64}}}))
    res, m = run_job(files, "root", "join_core", pointer=files["root"] / "pointer_bad.json")
    check("job: a recorded O + P0 root that differs stops the job before any item (known answer 4, registered failing input)",
          res.returncode != 0 and m["steps"]["models"]["roots"]["O+P0"] != "0" * 64 and "items" not in m["steps"], res.stderr[-2000:])
    o = pd.read_parquet(files["root"] / "rows_O.parquet")
    o.loc[0, "generated"] = b"zz"
    o.to_parquet(files["root"] / "rows_O_bad.parquet")
    res, m = run_job(files, "o_bad", "join_core", **{"rows-o": files["root"] / "rows_O_bad.parquet"})
    check("job: a stored published O row that differs fails known answer 1 and stops before the main decodes (registered failing input)",
          res.returncode != 0 and gates(m) == ["1 the step path and the published rows reproduce O"] and "results" not in m["steps"], res.stderr[-2000:])
    res, m = run_job(files, "misgen", "misgen_core")
    fd = m["steps"]["known_answers"]["1_first_difference"]
    check("job: an O whose generate swaps its two best tokens at step 1 departs from the step path at a gap above 1e-3 and stops known "
          "answer 1 (registered real divergence)", res.returncode != 0 and fd
          and all(not r["equal"] and r["step"] == 0 and r["gap"] > BJ.TOL_ORDER and abs(r["gaps"][0] - r["gaps"][1]) < 1e-6 for r in fd.values())
          and "results" not in m["steps"], (res.stderr[-2000:], fd))
    nt = prepare(tmp, "files_neartie", "neartie_core")
    res, m = run_job(nt, "neartie", "neartie_core")
    ka = m["steps"].get("known_answers", {})
    fd = ka.get("1_first_difference", {})
    check("job: an O whose generate flips at a 1e-4 near-tie lists every known-answer item as a near-tie with both gaps and margins, passes "
          "known answer 1 and finishes (registered near-tie)",
          res.returncode == 0 and not gates(m) and fd and ka["1_near_ties"] == sorted(fd)
          and all(r["step"] == 0 and 0 < r["gap"] <= BJ.TOL_ORDER and len(r["margins"]) == 2 for r in fd.values()), (res.stderr[-3000:], fd))
    recs = [json.loads(x) for x in (files["root"] / "heads" / "part2_items.jsonl").read_text().splitlines()]
    recs[2]["all_F"]["logodds"] += 0.01
    bad = files["root"] / "heads_bad"
    bad.mkdir()
    shutil.copy(files["root"] / "heads" / "metrics.json", bad / "metrics.json")
    (bad / "part2_items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    res, m = run_job(files, "heads_bad", "join_core", heads=bad)
    check("job: a heads_1 readout 0.01 off fails known answer 3 alone and stops (registered failing input)",
          res.returncode != 0 and gates(m) == ["3 the joined log-odds at heads_1's position equals heads_1's"], res.stderr[-2000:])


# ------------------------------------------------------------------------------------------------ join_2's tests
class WrongRow(BJ.Join):
    """The match connection written one row early (registered failing input of known answer 8)."""

    @staticmethod
    def write_row(n_prompt):
        return n_prompt - 2


class DecideAlone(BJ.Join):
    """The assembled condition deciding from O alone's first token instead of the forward it writes into (review W1's registered failing
    input)."""

    def decide(self, wire, top):
        return super().decide(wire, wire["o_top"])


def loose_surface(prompt: str):
    """The surface rule without its conditions: the first two quoted spans of the last line, whatever their count and length (registered
    failing input: the condition firing without the surface rule)."""
    ls = prompt.rindex("\n") + 1
    sp = list(re.finditer(r'"([^"]*)"', prompt[ls:-len(BJ.MARK)]))
    a, b = (ls + m.start(1) + len(m[1]) - len(m[1].lstrip(" ")) for m in sp[:2])
    return a, list(range(b, b + len(sp[1][1].strip(" "))))


def asm_case(stir: bool, solve: bool) -> dict:
    """`assembly` on hand-built records: eight contains_char items (the join right on half) and eight del_word items (the join right on
    all). `solve`: the assembled system right on every contains_char item; `stir`: it changes and breaks four del_word items at step 0."""
    items = [{"id": f"c{k}", "task": "contains_char"} for k in range(8)] + [{"id": f"d{k}", "task": "del_word"} for k in range(8)]
    recs = {"all": {}, "assembled": {}}
    for k, x in enumerate(items):
        cc = x["task"] == "contains_char"
        right = k % 2 == 0 if cc else True
        moved = (cc and solve and not right) or (not cc and stir and k >= 12)
        recs["all"][x["id"]] = {"tokens": [1], "correct": right, "generated": "x"}
        recs["assembled"][x["id"]] = {"tokens": [2] if moved else [1], "correct": (right or moved) if cc else right and not moved, "acts": cc or moved,
                                      "departs_from_all": 0 if moved else None, "match": 1.0, "match_write": {"size": 1.0}, "generated": "y" if moved else "x"}
    return BJ.assembly(items, recs, {c: [recs[c][x["id"]]["correct"] for x in items] for c in recs})


def test_match(tmp: pathlib.Path):
    """join_2's pieces on fakes: the surface rule (against q_assembled_f1's), the match value, the condition, the write and its row, known
    answers 8 and 9 against question 5's code path, the published sample and its check, the assembly readings; a registered failing
    input for each."""
    from studies.bytegraft.bench.q_assembled_f1 import surface as bench_surface
    pub = pub_items()
    real = ['Is there a " l " in " the "? Answer: "', 'Delete every instance of " t " in " the ". Answer: "',
            'Substitute " h " with " c " in " the ". Answer: "', 'Is there a " a " in " The octopus smiled. "? Answer: "',
            'Spell out the word " the ". Answer: "', 'Swap " octopus " and " smiled " in " The octopus smiled. ". Answer: "']
    prompts = [x["context"] for x in pub] + ["Example\n" + q for q in real]
    euro = 'Example\nIs there a " \u20ac " in " Her grandma said hi. "? Answer: "'
    check("surface: the job's copy gives q_assembled_f1's offsets on every fake prompt and the bank's six prompt forms; on a one-character "
          "span of three bytes (a published contains_word item) the job's rule, in bytes, is off where q_assembled_f1's, in characters, is on",
          all(BJ.surface(q) == bench_surface(q) for q in prompts) and BJ.surface(prompts[-6]) is not None and BJ.surface(prompts[-4]) is None
          and BJ.surface(euro) is None and bench_surface(euro) is not None)
    items = dev_items()
    lib = boot(tmp, "match_core", items)
    J = joiner(lib)
    root = tmp / "files"
    root.mkdir()
    match_files(root, J.models["O"], pub)
    z = np.load(root / "match.npz")
    J.match = BJ.Match(z, lib, J.models["S"], J.models["O"], J.otok)
    by = {x["id"]: x for x in pub}
    yes, no = by["published:contains_char:910"], by["published:contains_char:911"]
    sub, word, qq = by["published:sub_char:0"], by["published:contains_word:0"], by["published:del_word:0"]
    w = {k: J.match.wire(x) for k, x in (("yes", yes), ("no", no), ("sub", sub), ("word", word), ("qq", qq))}
    d = {k: J.decode(x, "match", wire=w[k])["decision"] for k, x in (("yes", yes), ("no", no), ("sub", sub), ("word", word), ("qq", qq))}
    check("Match: the letter in the word gives match 1, not in it 0; O's top first token is 'No' on the '?' items, and the match condition "
          "decides from it", w["yes"]["match"] == 1.0 and w["no"]["match"] == 0.0 and all(w[k]["o_top"] == NO for k in ("yes", "no", "sub", "word"))
          and d["yes"] == {"top": NO, "acts": True} and d["no"]["acts"], (w, d))
    check("Match: no act where the surface rule fails (three spans; a first span longer than a byte) or the top is not 'Yes' or 'No'",
          not d["sub"]["acts"] and not w["sub"]["surface"] and not d["word"]["acts"] and not d["qq"]["acts"] and d["qq"]["top"] not in (YES, NO), d)
    keep, BJ.surface = BJ.surface, lambda q: keep(q) or (loose_surface(q) if q.count('"') >= 5 else None)
    loose = J.decode(sub, "match", wire=J.match.wire(sub))["decision"]
    BJ.surface = keep
    check("Match: the condition with the surface rule loosened acts on the three-span item (registered failing input)", loose["acts"], loose)
    bang = pitem('Is there a " a " in " hat "! Answer: "', "Yes", "contains_char", "hat", 990)
    tilde = pitem('Is there a " a " in " hat "~ Answer: "', "Yes", "contains_char", "hat", 991)
    got = {(k, c): (r["decision"], r["match_write"] is not None)
           for k, x in (("bang", bang), ("tilde", tilde)) for c in ("match", "assembled") for r in [J.decode(x, c, wire=J.match.wire(x))]}
    alone_j = DecideAlone(lib, J.models, J.otok, order())
    alone_j.match = J.match
    old = {k: alone_j.decode(x, "assembled", wire=J.match.wire(x))["match_write"] is not None for k, x in (("bang", bang), ("tilde", tilde))}
    check("assembled decides from the joined forward (review W1): where the join turns the first token into 'Yes' it writes and O alone "
          "does not; where the join moves it off 'Yes'/'No' it does not write and O alone does",
          got[("bang", "assembled")] == ({"top": YES, "acts": True}, True) and got[("bang", "match")][1] is False
          and got[("tilde", "assembled")][1] is False and got[("tilde", "assembled")][0]["top"] not in (YES, NO)
          and got[("tilde", "match")] == ({"top": NO, "acts": True}, True), got)
    check("assembled deciding from O alone's first token misses the first and writes on the second (registered failing input)",
          old == {"bang": False, "tilde": True}, old)
    ids = [J.otok.bos_token_id] + J.otok.encode(yes["context"])
    with torch.no_grad():
        cap = {}
        hk = J.models["O"].model.layers[15].register_forward_hook(lambda _, __, out: cap.update(row=out[0, -1].clone()))
        J.models["O"](torch.tensor([ids]))
        hk.remove()
    r, alone = J.decode(yes, "match", wire=w["yes"]), J.decode(yes, "O")
    r0, rn = J.decode(yes, "match", wire=w["yes"], strength=0.0), J.decode(no, "match", wire=w["no"])
    check("MatchWrite: written at O's last prompt row, size |scale| x |row|; 'Yes' for the letter in the word, 'No' for the other; at "
          "strength 0 O's tokens exactly", r["match_write"]["row"] == len(ids) - 1 and abs(r["match_write"]["size"] - float(cap["row"].norm())) < 1e-5
          and r["match_write"]["scale"] == 1.0 and rn["match_write"]["scale"] == -1.0
          and r["generated"] == "Yes" and alone["generated"].startswith("No") and rn["generated"].startswith("No") and r0["tokens"] == alone["tokens"],
          (r["match_write"], r["generated"], alone["generated"]))
    q5 = json.loads((root / "q5.json").read_text())
    stored = BJ.q5_stored(q5, by)
    test = [by[i] for i in sorted(stored)]
    good = BJ.match_known(J, test + [bang], {**stored, bang["id"]: {"generated": "Yes", "written": [["15", 0]]}})
    wr = WrongRow(lib, J.models, J.otok, order())
    wr.match = J.match
    bad = BJ.match_known(wr, test, stored)
    g8 = good["8_match_q5"]
    check("known answers 8 and 9: the job's step path gives bench_1's stored answers and rows on question 5's six test items (decoys "
          "skipped); an item the condition skips (O alone's top not 'Yes'/'No') is listed with its reason and question 5's differing text, "
          "not counted (review C1); strength 0 gives O's tokens", len(stored) == 6 and all(good["gates"].values()) and g8["compared"] == 6
          and not g8["differ"] and [x["id"] for x in g8["skipped"]] == [bang["id"]] and g8["skipped"][0]["surface"] and g8["skipped"][0]["o_top"] not in (YES, NO)
          and g8["skipped"][0]["stored"] == "Yes" and "DECOY" not in str(stored), g8)
    check("known answer 8: the write one row early changes the rows and the answers of the three 'Yes' items, and the gate fails "
          "(registered failing input)", not list(bad["gates"].values())[0] and len(bad["8_match_q5"]["rows_differ"]) == 6
          and len(bad["8_match_q5"]["differ"]) == 3, bad["8_match_q5"]["differ"])
    dev = {x["id"]: x for x in items}
    test_ids = {x["id"] for x in test}
    ids_, counts, sets, stems = BJ.published_sample(by, dev, {items[-2]["id"], items[-1]["id"]}, test_ids, set(READ_FIT), 6)
    out = {"published:contains_char:950", "published:contains_char:951", "published:contains_char:952", "published:del_word:7"} | test_ids
    cc = counts["contains_char"]
    check("published_sample: the test items, a test word, a test word's stem, a read-fit word's stem and a dev word left out and counted; "
          "six drawn per task from the rest", not set(ids_) & out and cc["left_out"] == 9 and cc["sampled"] == 6 and cc["by_rule"]["q5_read_fit_stem"] == 1
          and cc["by_rule"]["q5_test_item"] == 6 and counts["del_word"]["by_rule"] == {"dev_unit": 1, "dev_stem": 1} and counts["sub_char"]["sampled"] == 3
          and cc["word_lengths"]["sampled"] == {"n": 6, "1-3": 6, "4-10": 0, "11+": 0, "other_characters": 0, "mean_length": 3.0}
          and cc["word_lengths"]["excluded"]["4-10"] == 2 and "word_lengths" not in counts["contains_word"], counts)
    BJ.assert_clean([by[i] for i in ids_], sets, stems, test_ids)
    raises("assert_clean: a sample holding a word whose stem is a read-fit word's raises (registered failing input)", AssertionError,
           lambda: BJ.assert_clean([by[i] for i in ids_] + [by["published:contains_char:952"]], sets, stems, test_ids))
    calm, stir = asm_case(False, True), asm_case(True, False)
    check("assembly: no change outside contains_char and every contains_char item right read 'do not interfere' and 'does contains_char'; "
          "four broken del_word items read 'interfere', listed with their step", calm["readings"] == {"interference": BJ.CALM, "contains_char": BJ.CC_DOES}
          and stir["readings"] == {"interference": BJ.STIRS, "contains_char": "no"} and len(stir["changed_outside_contains_char"]) == 4
          and stir["changed_outside_contains_char"][0]["step"] == 0 and stir["per_task"]["del_word"]["broken"] == 4, (calm["readings"], stir["readings"]))


def run_job2(files: dict, name: str, **over) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    paths = {"dev": root / "dev.jsonl", "published": root / "published.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "match": root / "match.npz", "q5": root / "q5.json", **over}
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:match_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "published", "--per-task", "6", "--joins", "all,S"] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def test_job2(tmp: pathlib.Path):
    """join_2 end to end on the fakes, then one run per new stop: a stored question 5 answer that differs on three items (8), a stored F
    row that differs (7)."""
    files = prepare(tmp, "files", "match_core", match=True)
    res, m = run_job2(files, "main")
    st = m["steps"]
    check("job_2: exits 0 with its marker; all nine known answers pass", res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and len(st["known_answers"]["gates"]) == 9, res.stderr[-3000:])
    it, ka = st["items"], st["known_answers"]
    check("job_2: the published sample, left-out counts per task and rule, checked by word and stem",
          it["sample"] == "published" and it["by_task"]["contains_char"] == 6 and it["left_out"]["contains_char"]["left_out"] == 9
          and it["left_out"]["del_word"]["left_out"] == 1 and it["left_out_total"] == 10 and it["heads_fit_units"] == 2, it)
    check("job_2: known answers 7 (F's stored rows, some sampled items), 8 (six test items, every answer and row equal), 9 (strength 0)",
          ka["7_f_stored"]["n"] > 0 and not ka["7_f_stored"]["differ"] and ka["8_match_q5"]["n"] == 6 and ka["8_match_q5"]["compared"] == 6
          and not ka["8_match_q5"]["differ"] and not ka["9_strength_0_differ"], (ka["7_f_stored"], ka["8_match_q5"]["differ"]))
    rs, asm = st["results"], st["results"]["assembly"]
    acc = rs["accuracy"]["all"]
    check("job_2: the match connection acts on every contains_char item and nowhere else; contains_char 1.0 assembled and with the match "
          "alone against 0.5 joined and O alone; the readings 'do not interfere' and 'does contains_char'",
          asm["acted_by_task"]["contains_char"]["assembled"] == 6 and sum(v["assembled"] + v["match"] for v in asm["acted_by_task"].values()) == 12
          and asm["acted_by_task"]["contains_char"]["joined_top_not_o_top"] == 0
          and asm["acted_by_task"]["sub_char"]["surface"] == 0 and asm["contains_char"]["assembled"]["mean"] == 1.0 and asm["contains_char"]["match"]["mean"] == 1.0
          and asm["contains_char"]["all"]["mean"] == 0.5 and asm["contains_char"]["O"]["mean"] == 0.5
          and asm["readings"] == {"interference": BJ.CALM, "contains_char": BJ.CC_DOES} and st["summary"]["assembly_readings"] == asm["readings"], asm["readings"])
    check("job_2: every condition scored (F decoded here, O + P0, O alone two ways); the joins solve the 'QQ' items; paired counts for "
          "the match conditions", set(acc) == {"O_plain", "O", "all", "S", "match", "assembled", "F", "O+P0"} and acc["all"]["del_word"]["mean"] == 1.0
          and acc["O"]["del_word"]["mean"] == 0.0 and {"match", "assembled"} <= set(rs["paired"]["O"]), {c: v["mean"]["mean"] for c, v in acc.items()})
    ch = rs["character_tasks"]
    decs = [json.loads(x) for x in (files["root"] / "job_main" / "out" / "decodes.jsonl").read_text().splitlines()]
    asm_recs = [d for d in decs if d["condition"] == "assembled"]
    check("job_2: the character tasks' accuracies beside their word lengths (sampled, kept, excluded), accuracy by length class, printed and "
          "in the summary (review C2); every assembled record holds the joined top token and O alone's (review W1)",
          ch["per_task"]["contains_char"]["word_lengths"]["sampled"]["n"] == 6 and ch["per_task"]["contains_char"]["word_lengths"]["excluded"]["n"] == 9
          and ch["per_task"]["contains_char"]["accuracy"]["assembled"] == 1.0 and ch["by_length"]["1-3"]["n"] > 0 and "contains_word" not in ch["per_task"]
          and "[character task contains_char] word lengths" in res.stdout and "character_tasks" in st["summary"]
          and len(asm_recs) == 30 and all("joined_top" in d and "o_top" in d and d["decision"]["top"] == d["joined_top"] for d in asm_recs), ch["by_length"])
    q5 = json.loads((files["root"] / "q5.json").read_text())
    for k in (0, 2, 4):
        q5["results"][2 * k]["generated"] = "No\"\n"
    (files["root"] / "q5_bad.json").write_text(json.dumps(q5))
    res, m = run_job2(files, "q5_bad", q5=files["root"] / "q5_bad.json")
    g8 = [k for k in m["steps"]["known_answers"]["gates"] if k.startswith("8")]
    check("job_2: three stored question 5 answers that differ fail known answer 8 alone and stop before the main decodes (registered "
          "failing input)", res.returncode != 0 and gates(m) == g8 and len(m["steps"]["known_answers"]["8_match_q5"]["differ"]) == 3
          and "results" not in m["steps"], res.stderr[-2000:])
    f = pd.read_parquet(files["root"] / "rows_F.parquet")
    f.loc[f.id == "published:del_word:0", "generated"] = b"zz"
    f.to_parquet(files["root"] / "rows_F_bad.parquet")
    res, m = run_job2(files, "f_bad", **{"rows-f": files["root"] / "rows_F_bad.parquet"})
    check("job_2: a stored F row that differs fails known answer 7 alone and stops (registered failing input)",
          res.returncode != 0 and gates(m) == ["7 F's decodes equal its stored published rows"], res.stderr[-2000:])


# ------------------------------------------------------------------------------------------------ join_3's tests
class MisAligned(BJ.Join):
    """The other-item join with its few-shot rows shifted one byte (registered failing input of known answer 12)."""

    @staticmethod
    def align(host, donor, template, n_h, n_d):
        where, out = {s: r for r, s in enumerate(donor)}, {}
        for r, (a, b) in enumerate(host):
            s = (a + 1, b + 1) if a < template else (a - n_h + n_d, b - n_h + n_d)
            if s in where:
                out[r] = where[s]
        return out


class LeakyScaled(BJ.ScaledHybrid):
    """The scaled no-skill donor that writes F's correction in place of S's (registered failing input: it carries F's skill)."""

    def fix(self, L, a_h, w_h):
        super().fix(L, a_h, w_h)
        e = self.events[L].to(a_h.dtype)
        return (self.a_f[L] * e) @ self.w_f[L].T - (a_h * e) @ w_h.T


def test_controls(tmp: pathlib.Path):
    """join_3's pieces on fakes: strict scoring against the old rule, the scaled no-skill join, the other-item alignment and join, known
    answers 11 and 12; a registered failing input for each."""
    pub = {x["id"]: x for x in pub_items()}
    no, qq, q = pub["published:contains_char:911"], pub["published:del_word:0"], pub["published:spell:0"]
    check("strict: a copy that runs past the gold (' jan' for ' ja') is right by the old rule and wrong by the strict one; the strict gold "
          "carries the closing quote", BJ.old_flag(' jan "', {"gold": " ja"}) and BJ.strictify({"gold": " ja"}, Z)["gold"] == ' ja "'
          and BJ.strictify({"gold": "No"}, Z)["gold"] == 'No"' and not ' jan "'.startswith(BJ.strictify({"gold": " ja"}, Z)["gold"]))
    lib = boot(tmp, "match_core", dev_items())
    J = joiner(lib)
    sd = lambda x: BJ.strictify(x, Z)      # noqa: E731
    rq, rn = J.decode(sd(q), "all"), J.decode(sd(no), "O")
    check("strict: the F join's 'QQ' for gold 'Q' is right by the old rule and wrong by the strict rule (registered loose-rule copy); O's "
          "'No\"' for gold 'No' is right by both", BJ.old_flag(rq["generated"], q) and not rq["correct"] and rq["generated"].startswith("QQ")
          and rn["generated"] == 'No"' and rn["correct"] and BJ.old_flag(rn["generated"], no), (rq["generated"], rn["generated"]))
    plain, scaled, alls = J.decode(sd(qq), "S"), J.decode(sd(qq), "S_scaled"), J.decode(sd(qq), "all")
    keep, BJ.ScaledHybrid = BJ.ScaledHybrid, LeakyScaled
    leak = J.decode(sd(qq), "S_scaled")
    BJ.ScaledHybrid = keep
    ks = [k for s_ in scaled["steps"] for k in s_["k"]]
    check("scaled S join: k recorded per layer and step (F's correction norm over S's), and the size-matched no-skill donor does not solve "
          "the item the F join solves; a scaled donor that writes F's correction does (registered failing input)",
          len(scaled["steps"][0]["k"]) == 16 and max(ks) > 0 and not BJ.old_flag(scaled["generated"], qq) and not BJ.old_flag(plain["generated"], qq)
          and BJ.old_flag(alls["generated"], qq) and BJ.old_flag(leak["generated"], qq), (scaled["generated"], leak["generated"], ks[:16]))
    lib0 = boot(tmp / "none", "none_core", dev_items())
    J0 = joiner(lib0)
    s0, p0_ = J0.decode(sd(qq), "S_scaled"), J0.decode(sd(qq), "S")
    check("scaled S join on a fake whose F has no skill (F equals S): the scaled donor gives the plain donor's tokens",
          s0["tokens"] == p0_["tokens"], [s_["k"][:5] for s_ in s0["steps"]])
    torch.manual_seed(3)
    norm, rows = RMSGain(8), torch.ones(4, dtype=torch.bool)
    b, f = torch.randn(4, 8), 0.05 * torch.randn(4, 8)
    orth = torch.randn(4, 8)
    orth = orth - (orth * b).sum(-1, keepdim=True) / (b * b).sum(-1, keepdim=True) * b
    target = BJ.landed(norm, b, f, rows)
    cases = {}
    for name, s_ in (("along", 0.1 * b), ("mostly_along", 0.5 * b + 0.05 * orth)):
        k_old = float(f.norm() / s_.norm())
        new = BJ.match_k(norm, b, s_, target, rows)
        cases[name] = {"old_ratio": BJ.landed(norm, b, k_old * s_, rows) / target, "new_ratio": BJ.landed(norm, b, new["k"] * s_, rows) / target,
                       "saturated": new["saturated"], "k": new["k"]}
    inside = lambda r: BJ.BAND[0] <= r <= BJ.BAND[1]      # noqa: E731
    check("match_k (review W1): a correction along the host's own output lands as zero after the norm, so matching its size before the "
          "norm fails the band and the bisection marks it saturated at k 1e3; one mostly along the output fails the band when matched "
          "before the norm and lands inside it when matched after (registered failing input)",
          cases["along"]["old_ratio"] < 1e-3 and cases["along"]["saturated"] and cases["along"]["k"] == BJ.K_MAX
          and not inside(cases["mostly_along"]["old_ratio"]) and inside(cases["mostly_along"]["new_ratio"]) and not cases["mostly_along"]["saturated"], cases)
    yn = Z.YES_NO
    hat = ask("h", "hat", 990)
    near = [ask("z", "hat", 991), ask("q", "hats", 992), ask("j", "jam", 993), ask("z", "kit", 994)]      # same word, same stem, same gold, passes
    picked = BJ.pick_others([hat] + near[:3], {"contains_char": [near[3]["id"]]}, {x["id"]: x for x in [hat] + near}, yn)
    check("other item (review C2): the same word, the same stem and the same gold are rejected for a Yes/No item, so its other comes from "
          "join_2's remaining items (registered failing input: a choice sharing the word)",
          [BJ.other_ok(hat, y, yn) for y in near] == [False, False, False, True] and picked[hat["id"]] == {"id": near[3]["id"], "gold": "No", "from": "rest"}, picked)
    host, donor = [(0, 0), (0, 4), (4, 9), (9, 12), (12, 15)], [(0, 0), (0, 4), (4, 9), (9, 10), (10, 11), (11, 14)]
    donor2 = [(0, 0), (0, 3), (3, 9), (9, 10), (10, 14)]
    check("align: few-shot rows map to the same span, last-line rows to the span at the same distance from the end (the donor's text one "
          "byte shorter), a row whose shifted span would start in the few-shot lines or that no donor row matches has no partner; with "
          "equal lengths it is row_map", BJ.Join.align(host, donor, 9, 15, 14) == {0: 0, 1: 1, 2: 2, 4: 5}
          and BJ.Join.align(host, donor2, 9, 15, 14) == {0: 0} and BJ.Join.align(host, host, 9, 15, 15) == H.row_map(host, host))
    other = pub["published:del_word:3"]
    ro = J.decode(sd(qq), "other", other=sd(other))
    check("other-item join: the donors read another item's prompt with the host's answer so far, rows carried by the alignment (share "
          "recorded); on this fake F's skill heads read no item content, so another item's writes solve the item too",
          0 < ro["steps"][0]["carried_share"] < 1 and BJ.old_flag(ro["generated"], qq), [s_["carried_share"] for s_ in ro["steps"]])
    ids_ = BJ.identities(J, [sd(qq), sd(no), sd(q)])
    mis = MisAligned(lib, J.models, J.otok, order())
    bad = BJ.identities(mis, [sd(qq)])
    check("known answers 11 and 12: the scaled S join with k forced to 1 is the plain S join, the other-item join with the item itself is "
          "the F join (tokens, logits and carried shares exactly); few-shot rows misaligned by a byte fail 12 (registered failing input)",
          not ids_["11_scaled_k1_differ"] and not ids_["12_other_self_differ"] and ids_["n"] == 3 and bad["12_other_self_differ"] == [qq["id"]], (ids_, bad))
    items = [{"id": f"c{k}", "task": "contains_char"} for k in range(8)] + [{"id": f"d{k}", "task": "del_word"} for k in range(8)]
    cr = {"O": [0] * 16, "all": [1] * 16, "S": [0] * 16, "S_scaled": [1, 0] * 8, "other": [0] * 16}
    c1 = BJ.controls(items, cr)
    c2 = BJ.controls(items, {**cr, "S_scaled": [0] * 16})
    check("controls: the three readings each way on hand-built flags (a matched push giving half the gain prints its sentence and share; "
          "all − S_scaled and all − other above 0 print the skill sentence)", c1["readings"]["all"]["sentences"] == [BJ.SKILL, BJ.PUSH]
          and abs(c1["readings"]["all"]["share_of_gain_S_scaled"] - 0.5) < 1e-9 and c2["readings"]["all"]["sentences"] == [BJ.SKILL]
          and BJ.controls(items, {**cr, "S_scaled": [0] * 16, "other": [1] * 16})["readings"]["all"]["sentences"] == [BJ.OTHER], (c1["readings"], c2["readings"]))


def run_job3(files: dict, name: str, items_from: pathlib.Path, **over) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    paths = {"dev": root / "dev.jsonl", "published": root / "published.jsonl", "rows-f": root / "rows_F_strict.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-from": items_from, **over}
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:match_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "join2", "--per-task", "4", "--strict", "--joins", "all,S,S_scaled,other"] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def test_job3(tmp: pathlib.Path):
    """join_3 end to end on the fakes: join_2 run first (its decodes are join_3's items and stored flags), then join_3; then a stored join_2
    flag that differs (10 stops)."""
    files = prepare(tmp, "files", "match_core", match=True)
    res2, _ = run_job2(files, "j2")
    j2 = files["root"] / "job_j2" / "out" / "decodes.jsonl"
    lib = boot(tmp, "match_core", dev_items())
    F_ = lib.model("F")
    pub = [x for x in pub_items() if x["task"] in ("contains_char", "del_word")]
    pd.DataFrame([Z.decode_both(F_, lib.tokenizer(), x) for x in pub]).to_parquet(files["root"] / "rows_F_strict.parquet")
    res, m = run_job3(files, "main", j2)
    st = m["steps"]
    check("job_3: join_2 ran; join_3 exits 0 with its marker; known answers 1 to 7 and 10 to 12 pass (8 and 9 belong to the match "
          "connection)", res2.returncode == 0 and res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and {k.split()[0] for k in st["known_answers"]["gates"]} == {"1", "2", "3", "4", "5", "6", "7", "10", "11", "12"}
          and m["steps"]["reproduction"]["differ"] == [], res.stderr[-3000:])
    it, pubd = st["items"], {x["id"]: x for x in pub_items()}
    rows2 = [json.loads(x) for x in j2.read_text().splitlines()]
    ids2 = [r["id"] for r in rows2 if r["condition"] == "O"]
    check("job_3: join_2's items, four per task by the seeded subsample in join_2's order, strict, each with another item of its task",
          it["sample"] == "join2" and it["strict"] and it["by_task"]["contains_char"] == 4 and it["by_task"]["sub_char"] == 3
          and it["ids"] == [i for i in ids2 if i in set(it["ids"])] and "others_from_join2_rest" in it
          and all(BJ.other_ok(pubd[i], pubd[v["id"]], Z.YES_NO) and v["gold"] == pubd[v["id"]]["gold"] for i, v in it["others"].items()), it["by_task"])
    sc = st["results"]["scoring"]
    acc_s, acc_o = sc["strict"]["accuracy"]["all"], sc["old"]["accuracy"]["all"]
    check("job_3: both rules scored; the F join solves del_word by the old rule and not by the strict one ('QQQ' runs past the gold); "
          "contains_char's 'No\"' answers are right by both; F decoded with decode_strict",
          acc_o["all"]["del_word"]["mean"] == 1.0 and acc_s["all"]["del_word"]["mean"] == 0.0 and acc_s["O"]["contains_char"]["mean"] == 0.5
          and acc_o["O"]["contains_char"]["mean"] == 0.5 and set(acc_s) == {"O_plain", "O", "all", "S", "S_scaled", "other", "F", "O+P0"},
          {c: (acc_s[c]["mean"]["mean"], acc_o[c]["mean"]["mean"]) for c in acc_s})
    check("job_3: controls under both rules with the readings; tokens that differ from O alone per join; k by layer; the other join's "
          "carried share; the size-matched S join solves no del_word item (the F join solves all by the old rule), the other-item join solves them",
          set(sc["strict"]["controls"]["differences"]["all"]) == set(BJ.CONTRASTS) and "readings" in sc["old"]["controls"]
          and sc["tokens_differ_from_O"]["all"] > 0 and len(sc["landed"]["S_scaled"]["k_by_layer"]["median"]) == 16 and 0 < sc["other_carried_share"] < 1
          and acc_o["S_scaled"]["del_word"]["mean"] == 0.0 and acc_o["other"]["del_word"]["mean"] == 1.0
          and st["summary"]["strict_readings"] == sc["strict"]["controls"]["readings"], (sc["tokens_differ_from_O"], sc["strict"]["controls"]["readings"]))
    land = sc["landed"]
    decs = [json.loads(x) for x in (files["root"] / "job_main" / "out" / "decodes.jsonl").read_text().splitlines()]
    fdec = [d for d in decs if d["condition"] == "F"]
    check("job_3 (review W1, C3): the scaled S join's achieved ratio recorded per layer-step; on this fake its correction lies along the "
          "host's own output at the planted layers, so it saturates, is not matched, and its two readings give way to 'could not be matched' "
          "with the distribution; every join's landed size against F's at the first step; F's stored text runs through the closing quote",
          land["S_scaled"]["layer_steps"] > 0 and not land["S_scaled"]["matched"] and land["S_scaled"]["saturated_share"] > 0
          and set(land["first_step_landed_over_F"]) == {"S", "S_scaled", "other"}
          and all(BJ.UNMATCHED in r["sentences"] and BJ.SKILL not in r["sentences"] and BJ.PUSH not in r["sentences"] and "scaled_ratio_distribution" in r
                  for r in sc["strict"]["controls"]["readings"].values()) and "[readings, strict]" in res.stdout
          and all(len(d["generated"].encode("latin-1")) == len(BJ.strictify(pubd[d["id"]], Z)["gold"].encode("utf-8")) for d in fdec)
          and all(d["correct_old"] == BJ.old_flag(d["generated"], pubd[d["id"]]) for d in fdec),
          (land["S_scaled"], sc["strict"]["controls"]["readings"]))
    bad = [dict(r) for r in rows2]
    k = next(n for n, r in enumerate(bad) if r["condition"] == "all" and r["id"] == it["ids"][2])
    bad[k]["correct"] = not bad[k]["correct"]
    (files["root"] / "j2_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    res, m = run_job3(files, "repro_bad", files["root"] / "j2_bad.jsonl")
    check("job_3: a stored join_2 flag that differs stops the job at that item (known answer 10, registered failing input)",
          res.returncode != 0 and m["steps"]["reproduction"]["differ"][0]["id"] == it["ids"][2] and m["steps"]["reproduction"]["items_done"] == 3
          and "results" not in m["steps"], res.stderr[-2000:])


# ------------------------------------------------------------------------------------------------ join_4's tests
class Leaky(BJ.Join):
    """A row-set bug: the row before the last prompt row also counted as deciding (registered failing input of the set identity)."""

    @staticmethod
    def row_set(name, shared, n_prompt):
        if name == "deciding":
            return {r for r in shared if r >= n_prompt - 2}
        return BJ.Join.row_set(name, shared, n_prompt)


def q_items() -> list:
    """join_4's fake items: a few-shot line, then a question whose gold is "Q", six in a word task and six in spell."""
    return ([pitem(f'Say the letter for case {c}. Answer: "', SKILL_BYTE, "spell", "r" + c, k) for k, c in enumerate("abcdef")]
            + [pitem(f'Name the letter of {c}{c}. Answer: "', SKILL_BYTE, "del_word", f"the {c}{c} one", k) for k, c in enumerate("abcdef")])


ROWSETS = ("O", "all", "context", "deciding", "deciding_late", "deciding_early")


def localize_on(tmp: pathlib.Path, core_name: str) -> tuple:
    """Every join_4 condition decoded strictly on `q_items` under a fake core; (strict flags per condition, the localize record, the decodes)."""
    lib = boot(tmp, core_name, dev_items())
    J = joiner(lib)
    items = q_items()
    recs = {c: [J.decode(BJ.strictify(x, Z), c) for x in items] for c in ROWSETS}
    correct = {c: [r["correct"] for r in v] for c, v in recs.items()}
    return correct, BJ.localize(items, correct), recs


def test_localize(tmp: pathlib.Path):
    """join_4's pieces on fakes: the row sets and their partition (a leak registered), the two registered fake donors and their readings,
    known answers 13 and 14, the readings each way on hand-built flags."""
    c1, l1, r1 = localize_on(tmp / "context", "context_core")
    check("row sets, context fake (O reads KEY over every row): the F join and the context rows alone write 'Q\"', the deciding rows "
          "alone do not; reading 'the context rows suffice' and not the deciding one (registered input)",
          all(c1["all"]) and all(c1["context"]) and not any(c1["deciding"]) and not any(c1["O"])
          and l1["all"]["sentences"] == [BJ.CONTEXT_SUFF] and l1["word"]["sentences"] == [BJ.CONTEXT_SUFF]
          and l1["all"]["shares"]["context"]["share"] == 1.0 and l1["all"]["shares"]["deciding"]["share"] == 0.0, (l1["all"]["sentences"], l1["all"]["shares"]))
    st, n0 = r1["deciding"][0]["steps"], 1 + len(q_items()[0]["context"].encode())
    check("row sets: the deciding rows are O's last prompt row and then each generated row too (one carried row at the first step, two at "
          "the second); the context rows are all the others", abs(st[0]["carried_share"] * n0 - 1) < 1e-9 and abs(st[1]["carried_share"] * (n0 + 1) - 2) < 1e-9
          and abs(r1["context"][0]["steps"][0]["carried_share"] * n0 - (n0 - 1)) < 1e-9 and st[0]["last_carried"]
          and r1["context"][0]["steps"][0]["last_carried"] is False, st)
    c2, l2, _ = localize_on(tmp / "late", "late_core")
    check("row sets, late fake (skill heads at layers 12 and 13, O reads KEY over its deciding rows): the deciding rows and their last four "
          "layers write 'Q\"', the context rows and layers 0 to 11 do not; readings 'the deciding rows suffice' and 'the last four layers "
          "suffice' (registered input)", all(c2["all"]) and all(c2["deciding"]) and all(c2["deciding_late"]) and not any(c2["context"])
          and not any(c2["deciding_early"]) and l2["all"]["sentences"] == [BJ.DECIDING_SUFF, BJ.LATE_SUFF], (l2["all"]["sentences"], l2["all"]["shares"]))
    lib = boot(tmp / "leak", "context_core", dev_items())
    J = joiner(lib)
    x = BJ.strictify(q_items()[0], Z)
    raises("row sets: a context row leaking into the deciding rows breaks the partition the step asserts (registered failing input)",
           AssertionError, lambda: Leaky(lib, J.models, J.otok, order()).decode(x, "deciding"))
    ri = BJ.row_identities(J, [BJ.strictify(y, Z) for y in q_items()[::3]], [x])
    check("known answers 13 and 14: the two layer ranges as two hybrids in one forward give deciding exactly; the empty row set gives O's "
          "tokens", not ri["13_late_plus_early_differ"] and not ri["14_rows_empty_differ"] and ri["n"] == [4, 1], ri)
    items = [{"id": f"c{k}", "task": "contains_char"} for k in range(8)] + [{"id": f"d{k}", "task": "del_word"} for k in range(8)]
    base = {"O": [0] * 16, "all": [1] * 16}
    half = [1, 0] * 8
    cases = {"none": BJ.localize(items, {**base, "all": [0] * 16, "context": half, "deciding": half}),
             "neither": BJ.localize(items, {**base, "context": half, "deciding": half}),
             "both_ranges": BJ.localize(items, {**base, "context": [0] * 16, "deciding": [1] * 16, "deciding_late": half, "deciding_early": half}),
             "early": BJ.localize(items, {**base, "context": [0] * 16, "deciding": [1] * 16, "deciding_late": [0] * 16, "deciding_early": [1] * 16})}
    check("localize: no gain prints 'the gain did not reproduce' alone; half and half print 'neither row set alone carries it' with the "
          "shares' sum 1; deciding with half per range prints 'both layer ranges'; layers 0 to 11 alone print theirs",
          cases["none"]["all"]["sentences"] == [BJ.NO_GAIN] and cases["neither"]["all"]["sentences"] == [BJ.NEITHER]
          and abs(cases["neither"]["all"]["share_sum_context_deciding"] - 1.0) < 1e-9
          and cases["both_ranges"]["all"]["sentences"] == [BJ.DECIDING_SUFF, BJ.BOTH_RANGES]
          and cases["early"]["all"]["sentences"] == [BJ.DECIDING_SUFF, BJ.EARLY_SUFF]
          and cases["neither"]["all"]["shares"]["context"]["lo"] < 0.5 < cases["neither"]["all"]["shares"]["context"]["hi"], {k: v["all"]["sentences"] for k, v in cases.items()})


def run_job4(files: dict, name: str, items_from: pathlib.Path, ids_from: pathlib.Path, **over) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    paths = {"dev": root / "dev.jsonl", "published": root / "published4.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-from": items_from, "ids-from": ids_from, **over}
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:context_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "join2", "--per-task", "40", "--strict", "--localize", "--earlier-strict", "--joins", "all,context,deciding,deciding_late,deciding_early"] + \
          [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def test_job4(tmp: pathlib.Path):
    """join_4 end to end on the context fake: an earlier strict run's records (O_plain, O, all and F, written here with the job's own
    decodes) are its items; then a stored `all` text that differs (10 stops)."""
    files = prepare(tmp, "files", "context_core")
    root, items = files["root"], q_items()
    I.write_set(root / "published4.jsonl", HD.published_items() + items)
    lib = boot(tmp, "context_core", dev_items())
    J = joiner(lib)
    F_, tok = lib.model("F"), lib.tokenizer()
    rows = []
    for x in items:
        sx = BJ.strictify(x, Z)
        p = Z.token_decode(J.models["O"], J.otok, sx)
        fr = Z.decode_strict(F_, tok, x)
        recs = {"O_plain": bytes(p["generated"]).decode("latin-1"), "O": J.decode(sx, "O")["generated"], "all": J.decode(sx, "all")["generated"],
                "F": bytes(fr["generated"]).decode("latin-1")}
        J.memo.clear()
        rows += [{"id": x["id"], "task": x["task"], "condition": c, "generated": g, "correct": g.encode("latin-1")[:len(sx["gold"])] == sx["gold"].encode(),
                  "correct_old": BJ.old_flag(g, x)} for c, g in recs.items()]
    (root / "j3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in items]}}}))
    res, m = run_job4(files, "main", root / "j3.jsonl", root / "j3_metrics.json")
    st = m["steps"]
    check("job_4: exits 0 with its marker; known answers 1 to 6, 10, 13 and 14 pass (7 needs F decoded); the items are the earlier run's",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m) and st["items"]["ids_equal"]
          and {k.split()[0] for k in st["known_answers"]["gates"]} == {"1", "2", "3", "4", "5", "6", "10", "13", "14"}
          and st["reproduction"]["differ"] == [] and st["reproduction"]["conditions"] == ["O_plain", "O", "all"], res.stderr[-3000:])
    sc = st["results"]["scoring"]
    loc = sc["strict"]["localize"]
    acc = sc["strict"]["accuracy"]["all"]
    check("job_4: both rules scored for O, the five row-set joins and F (from the earlier run); the readings print 'the context rows "
          "suffice' with every share's interval; differences with O and with all; tokens differing from O; texts equal to all's; carried "
          "shares", set(acc) == {"O_plain", "O", "all", "context", "deciding", "deciding_late", "deciding_early", "F"}
          and loc["all"]["sentences"] == [BJ.CONTEXT_SUFF] and loc["word"]["sentences"] == [BJ.CONTEXT_SUFF]
          and all({"share", "lo", "hi"} <= set(v) for v in loc["all"]["shares"].values()) and set(loc["all"]["differences"]["deciding"]) == {"minus_O", "minus_all"}
          and sc["equals_all"]["context"] == 12 and sc["equals_all"]["deciding"] == 0 and sc["tokens_differ_from_O"]["deciding"] == 0
          and st["results"]["carried_share_mean"]["deciding"] < st["results"]["carried_share_mean"]["context"] and "[readings, strict]" in res.stdout
          and "O+P0" not in acc and "context" in st["results"]["paired"]["O"], (loc["all"], sc["equals_all"]))
    bad = [dict(r) for r in rows]
    k = next(n for n, r in enumerate(bad) if r["condition"] == "all" and r["id"] == items[3]["id"])
    bad[k]["generated"] = 'QQ'
    (root / "j3_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    res, m = run_job4(files, "repro_bad", root / "j3_bad.jsonl", root / "j3_metrics.json")
    check("job_4: an earlier run's stored strict text that differs stops the job at that item (known answer 10, registered failing input)",
          res.returncode != 0 and m["steps"]["reproduction"]["differ"][0]["id"] == items[3]["id"] and "results" not in m["steps"], res.stderr[-2000:])


# ------------------------------------------------------------------------------------------------ pair_1's tests
JEOPARDY_COLUMNS = ("category", "air_date", "question", "value", "answer", "round", "show_number", "context", "ee-question",
                    "ee-continuation", "ee-category", "continuation", "id", "og-category", "mosaicml_gauntlet")   # the dataset card's columns


CURLY_ROW = 3


def fake_jeopardy(path: pathlib.Path) -> list:
    """A parquet of the real schema (`soldni/jeopardy`'s columns; OLMES reads context, continuation, category): 18 rows with distinct
    answers, 9 whose answers all normalize to "moon" (a duplicate answer among shots), one with a double quote in the answer, one longer
    than 40 bytes, one with a newline, one with spaces around the answer; row 3 (the second item in the seeded order) has curly quotes in
    its question (multi-byte characters, as 22 of the real prompts)."""
    answers = [f"Element {k}" for k in range(18)] + ["The Moon", "the moon.", "Moon", "moon", "MOON", "the Moon", "Moon!", "a moon", "moon "]
    answers += ['The "Boss"', "A very long answer that runs past forty bytes", "two\nlines", " Paris "]
    rows = []
    for k, ans in enumerate(answers):
        cat = ("SCIENCE", "WORLD HISTORY", "LITERATURE")[k % 3]
        q = f"Clue number {k}: this is what the clue asks about" if k != CURLY_ROW else f"Clue number {k}: this “quoted” clue asks about"
        rows.append({**{c: "" for c in JEOPARDY_COLUMNS}, "category": cat.lower(), "question": q, "answer": ans, "context": f"{cat}: {q}",
                     "continuation": ans, "id": str(k), "og-category": cat, "mosaicml_gauntlet": True})
    pd.DataFrame(rows).to_parquet(path)
    return rows


def test_pair(tmp: pathlib.Path):
    """pair_1's pieces: the question set's builder on a fake parquet of the real schema, normalized exact match, the readings on hand-built
    flags with the registered failing inputs (F leads; O − F above 0.25)."""
    rows = fake_jeopardy(tmp / "jeopardy.parquet")
    variants, rep = JQ.build(rows, 12)
    items, three = variants[5], variants[3]
    shot_answers = lambda x: [m for m in re.findall(r'Answer: "([^"\n]*)"', x["context"])]      # noqa: E731
    check("question set: the quote, the long gold and the newline dropped and counted; 12 items with five shots each, none the item's own "
          "answer or one normalizing to it; the item's block last, ending 'Answer: \"'; edge spaces removed from the gold, the raw kept",
          rep["dropped"] == {"double_quote": 1, "longer_than_40_bytes": 1, "newline": 1} and rep["items"] == 12 and len(items) == 12
          and all(len(shot_answers(x)) == 5 and all(JQ.normalize(y) != JQ.normalize(x["gold"]) for y in shot_answers(x)) for x in items)
          and any(JQ.normalize(x["gold"]) == "moon" for x in items) and all(x["context"].endswith('Answer: "') and set(x) == I.ITEM_FIELDS for x in items)
          and all(x["gold"] == x["word_or_sentence"].strip() for x in items) and len(rep["variants"]["5shot"]["samples"]) == 3, (rep["dropped"], [x["gold"] for x in items]))
    check("question set: the 3-shot variant holds the same items in the same order, each prompt with the first three of its five shots",
          [x["id"] for x in three] == [x["id"] for x in items] and all(shot_answers(y) == shot_answers(x)[:3] and y["gold"] == x["gold"] for x, y in zip(items, three))
          and set(rep["variants"]) == {"5shot", "3shot"} and set(rep["variants"]["3shot"]["prompt_bytes"]) == {"5", "50", "95", "100"})
    fl = JQ.flags('the Moon."', "Moon")
    check("question flags: the answer is the text before the first quote; normalized exact match ignores case, punctuation, articles and "
          "spaces; strict is exact; closed says a quote came", fl == {"answer": "the Moon.", "strict": False, "normalized": True, "closed": True}
          and JQ.flags('moon"x', "The moon")["normalized"] and not JQ.flags('Moons"', "Moon")["normalized"] and JQ.flags('Moon"', "Moon")["strict"]
          and not JQ.flags("Element 3 and more", "Element 3")["closed"] and JQ.normalize("The  Moon!") == "moon")
    check("question flags (pair_1 review W2): an answer that equals the gold but ends with no closing quote (end-of-text right after the "
          "gold, registered input) is wrong under both flags; the count of records the closed requirement changes, per flag",
          JQ.flags("Moon", "Moon") == {"answer": "Moon", "strict": False, "normalized": False, "closed": False}
          and JQ.unclosed_changed([JQ.flags("Moon", "Moon"), JQ.flags("the moon", "Moon"), JQ.flags('Moon"', "Moon"), JQ.flags("Mars", "Moon")],
                                  ["Moon"] * 4) == {"strict": 1, "normalized": 2})
    lib = boot(tmp / "script", "script_core", dev_items())
    J = joiner(lib)
    qx = {"id": "jeopardy:00001", "task": "jeopardy", "word_or_sentence": "Moon", "context": 'Category: SPACE\nQuestion: It circles the Earth\nAnswer: "',
          "gold": "Moon", "word_rank": None, "stratum": "SPACE"}
    new, old = J.decode(qx, "O", quote_at=JQ.QUOTE_BYTES), J.decode(BJ.strictify(qx, Z), "O")
    plain = BJ.token_decode_quote(J.models["O"], J.otok, Z, qx, JQ.QUOTE_BYTES)
    check("question decode (pair_1 review): an O that answers 'the moon' for the gold 'Moon' is decoded to its closing quote and scored right "
          "by normalized match, where the old cut at the gold's length plus the quote stopped at 'the m' and scored it wrong (registered "
          "input); the plain generate path stops at the same quote", new["generated"] == 'the moon"' and new["stop"] == "quote"
          and JQ.flags(new["generated"], "Moon")["normalized"] and old["generated"] == "the m" and not JQ.flags(old["generated"], "Moon")["normalized"]
          and plain == b'the moon"', (new["generated"], old["generated"], plain))
    cq = {**qx, "id": "jeopardy:00002", "context": 'Category: SPACE\nQuestion: It circles the Earth, “Luna” to some\nAnswer: "'}
    check("multi-byte prompt: a question with curly quotes (3 bytes each) decodes as the ASCII one does; O's tokens give the prompt's "
          "exact bytes", J.decode(cq, "O", quote_at=JQ.QUOTE_BYTES)["generated"] == 'the moon"')
    J.otok.encode = lambda text, add_special_tokens=False: list(text.replace("“", '"').replace("”", '"').encode("utf-8"))
    raises("multi-byte prompt: a tokenizer that changes the curly quotes' bytes stops the decode (registered input: O's rows would not "
           "match the byte models' spans)", AssertionError, lambda: J.decode(cq, "O", quote_at=JQ.QUOTE_BYTES))
    del J.otok.encode
    sp, quote = BJ.StopAfterQuote(Z), torch.zeros(1, 520)
    quote[0, ord('"') + Z.OFFSET + Z.BOUNDARY] = 1.0
    first = sp(None, quote.clone())
    after = [int(sp(None, q.clone())[0].argmax()) for q in (quote, torch.zeros(1, 520))]
    check("F on a question: StopAfterQuote leaves the last prompt byte's step (call 0) alone, and after an answer step whose argmax is the "
          "closing quote (here its boundary class) keeps only the end-of-text class", torch.equal(first, quote) and after == [ord('"') + Z.OFFSET + Z.BOUNDARY, Z.BOS])
    items_ = [{"id": f"q{k}", "task": "jeopardy"} for k in range(20)]
    cute = [{"id": f"c{k}", "task": "spell"} for k in range(10)]

    def read(q_o, q_f, q_all, q_s, c_o, c_all, c_s):
        cq = {"O": q_o, "F": q_f, "all": q_all, "S": q_s}
        cc = {"O": c_o, "F": [1] * 10, "all": c_all, "S": c_s}
        return BJ.pair_readings(BJ.contrasts(items_, cq, ["all", "S"])["differences"], BJ.contrasts(cute, cc, ["all", "S"])["differences"], ["all", "S"])
    o, f = [1] * 12 + [0] * 8, [1] * 8 + [0] * 12
    keep = read(o, f, o, o, [0] * 10, [1] * 10, [0] * 10)
    give = read(o, f, f, o, [0] * 10, [1] * 10, [0] * 10)
    moved = read(o, f, o, f, [0] * 10, [1] * 10, [0] * 10)
    f_leads = read(f, o, o, f, [0] * 10, [1] * 10, [0] * 10)
    suspect = read([1] * 20, [0] * 20, [1] * 20, [1] * 20, [0] * 10, [1] * 10, [0] * 10)
    check("pair readings: O leads by 0.2 and the join keeps it and carries CUTE; the join at F's level gives the lead away; a moved S "
          "control marks both; F leading prints 'no token-led gap here' and no G2 (registered failing input); O − F of 1.0 prints 'F's decode "
          "on this format is suspect' and no reading (registered failing input)",
          keep["G1"] == BJ.LEAD and keep["joins"]["all"] == [BJ.KEEP, BJ.CARRIES] and keep["control_within"]
          and give["joins"]["all"] == [BJ.GIVE, BJ.CARRIES] and moved["joins"]["all"] == [f"{BJ.KEEP} ({BJ.MOVED})", f"{BJ.CARRIES} ({BJ.MOVED})"]
          and f_leads["G1"] == BJ.NO_GAP and f_leads["joins"]["all"] == [BJ.CARRIES] and suspect["G1"] == BJ.SUSPECT and suspect["joins"] == {},
          (keep, give, moved, f_leads, suspect))
    qs = [{"id": f"q{k}", "task": "jeopardy"} for k in range(400)]
    o4, f4, j4 = [1] * 280 + [0] * 120, [1] * 200 + [0] * 200, [0] * 6 + [1] * 274 + [0] * 120
    dq = BJ.contrasts(qs, {"O": o4, "F": f4, "all": j4, "S": o4}, ["all", "S"])["differences"]
    dc = BJ.contrasts(cute, {"O": [0] * 10, "F": [1] * 10, "all": [1] * 10, "S": [0] * 10}, ["all", "S"])["differences"]
    both = BJ.pair_readings(dq, dc, ["all", "S"])
    check("pair readings (pair_1 review W1): join − F above 0 and join − O below 0 with its lower end above −0.04 (400 questions, the join "
          "6 below O; registered input) print both G2 sentences and 'both hold'", both["joins"]["all"] == [BJ.KEEP, BJ.GIVE, BJ.BOTH, BJ.CARRIES]
          and dq["all_minus_F"]["mean"]["lo"] > 0 and -BJ.NEAR < dq["all_minus_O"]["mean"]["lo"] and dq["all_minus_O"]["mean"]["hi"] < 0,
          (both, dq["all_minus_O"]["mean"]))


def test_job_pair(tmp: pathlib.Path):
    """pair_1 end to end on the fakes: the items-only phase banks the question set from the fake parquet, then the pair run reads it beside
    CUTE items none of which an earlier run held."""
    files = prepare(tmp, "files", "match_core", match=True)
    root = files["root"]
    fake_jeopardy(root / "jeopardy.parquet")
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:match_core", "--out", str(root / "bank" / "out"),
           "--work", str(root / "bank" / "work"), "--items-only", "--parquet", str(root / "jeopardy.parquet"), "--n-questions", "12"]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    bank = root / "bank" / "out"
    rep = json.loads((bank / "items_report.json").read_text())
    check("items-only: exits 0 with its marker, banks 12 items and the report (counts, drops, byte lengths, O's rows, three prompts); no "
          "join or known answer runs", res.returncode == 0 and "BYTEGRAFT_JOIN_ITEMS_OK" in res.stdout and rep["items"] == 12
          and [x["id"] for x in I.load_set(bank / "jeopardy_items_5shot.jsonl")] == [x["id"] for x in I.load_set(bank / "jeopardy_items_3shot.jsonl")]
          and len(I.load_set(bank / "jeopardy_items_3shot.jsonl")) == 12 and {"gold_bytes", "gold_tokens_O", "dropped", "variants"} <= set(rep)
          and all({"prompt_bytes", "prompt_rows_O", "samples"} <= set(v) for v in rep["variants"].values())
          and "known_answers" not in json.loads((bank / "metrics.json").read_text())["steps"], res.stderr[-2000:])
    earlier = [x for x in pub_items() if x["task"] in ("contains_char", "del_word")][:4]
    (root / "earlier.jsonl").write_text("".join(json.dumps({"id": x["id"], "condition": "O"}) + "\n" for x in earlier))
    out = root / "job_pair"
    paths = {"dev": root / "dev.jsonl", "published": root / "published.jsonl", "rows-f": root / "rows_F_strict.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-b": bank / "jeopardy_items_5shot.jsonl", "exclude-from": root / "earlier.jsonl"}
    lib = boot(tmp, "match_core", dev_items())
    pd.DataFrame([Z.decode_both(lib.model("F"), lib.tokenizer(), x) for x in pub_items() if x["task"] == "contains_char"]).to_parquet(root / "rows_F_strict.parquet")
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:match_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "pair", "--per-task", "3", "--strict", "--joins", "all,S", "--max-minutes", "50", "--n-questions", "8"] + \
          [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    m = json.loads((out / "out" / "metrics.json").read_text())
    st = m["steps"]
    check("pair: exits 0; known answers 1 to 7, 15 and 16 pass; CUTE items three per task, none of the earlier run's; the first 8 banked questions",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and {k.split()[0] for k in st["known_answers"]["gates"]} == {"1", "2", "3", "4", "5", "6", "7", "15", "16"}
          and st["items"]["questions"] == 8 and st["items"]["cute_counts"]["contains_char"]["earlier_skipped"] == 4
          and not set(st["items"]["ids"]) & {x["id"] for x in earlier}, res.stderr[-3000:])
    pr = st["results"]["pair"]
    decs = [json.loads(x) for x in (out / "out" / "decodes.jsonl").read_text().splitlines()]
    qd = [d for d in decs if d["id"].startswith("jeopardy:")]
    curly = [d for d in qd if d["id"] == f"jeopardy:{CURLY_ROW:05d}"]
    check("pair: the question with curly quotes is decoded by every condition; F and S parse its prompt in the joined decodes (a step "
          "record per token for all and S); the plan scales question steps by O's prompt rows, measured",
          {d["condition"] for d in curly} == {"O_plain", "O", "all", "S", "F"} and "“" in next(x["context"] for x in I.load_set(bank / "jeopardy_items_5shot.jsonl")
                                                                                       if x["id"] == curly[0]["id"])
          and all(len(d["steps"]) == d["n_steps"] > 0 for d in curly if d["condition"] in ("all", "S"))
          and st["plan"]["question_step_scale"] == st["plan"]["question_prompt_rows_mean"] / st["plan"]["measured_prompt_rows_mean"]
          and st["plan"]["question_step_scale"] > 1, ([d["condition"] for d in curly], st["plan"]))
    check("pair: every question row holds its text, the strict flag, the old flag and normalized exact match; contrasts on both sets "
          "(O − F, join − F, join − O); the readings, the two-set means and the better parent's; the last prompt row's closed share; tokens "
          "differing from O per set; no O + P0; the published rank-choice numbers beside the measured ones, labelled",
          qd and all({"generated", "answer", "strict", "normalized", "closed", "correct", "correct_old"} <= set(d) for d in qd)
          and all(d["correct"] == d["strict"] for d in qd) and set(pr["closed_share"]) == {"O_plain", "O", "all", "S", "F"}
          and all(d["closed"] or not d["normalized"] for d in qd) and set(pr["unclosed_flag_changed"]) == {"O_plain", "O", "all", "S", "F"}
          and pr["published_rank_choice"]["O"] == 0.764 and "[questions, different measures]" in res.stdout
          and "questions_free_generation_vs_published_rank_choice" in st["summary"]
          and {d["condition"] for d in qd} == {"O_plain", "O", "all", "S", "F"} and {"O_minus_F", "all_minus_F", "all_minus_O", "S_minus_O"} <= set(pr["questions"]["differences"])
          and pr["readings"]["G1"] in (BJ.LEAD, BJ.NO_GAP, BJ.SUSPECT) and set(pr["two_set_mean"]) == {"O_plain", "O", "all", "S", "F"}
          and 0 <= pr["last_prompt_row_closed"]["questions"] <= 1 and set(pr["tokens_differ_from_O"]) == {"questions", "cute"}
          and "O+P0" not in pr["cute"]["accuracy"] and "[pair readings]" in res.stdout, (pr["readings"], pr["two_set_mean"]))


# ------------------------------------------------------------------------------------------------ dist_1's tests
def test_dist(tmp: pathlib.Path):
    """dist_1's pieces on the context fake: the readings on hand-built gains; a host identical to main gives main's decodes and numbers
    exactly and fails only the state-root known answer (registered input); a host with permuted residual coordinates gives main's tokens
    alone, passes its own-heads and empty known answers, and the join fails on it (registered input)."""
    g = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}      # noqa: E731
    check("dist readings: works (interval above 0, at least half of main's gain), partly (between a quarter and a half), fails (interval "
          "holding 0, or below a quarter), no reading when main's gain is not above 0",
          BJ.dist_reading(g(0.3, 0.2, 0.4), 0.45) == BJ.WORKS and BJ.dist_reading(g(0.15, 0.05, 0.25), 0.45) == BJ.PARTLY
          and BJ.dist_reading(g(0.3, -0.01, 0.6), 0.45) == BJ.FAILS and BJ.dist_reading(g(0.1, 0.02, 0.18), 0.45) == BJ.FAILS
          and BJ.dist_reading(g(0.0, -0.1, 0.1), 0.0).startswith("no reading"))
    lib = boot(tmp, "dist_core", dev_items())
    J = joiner(lib)
    main = J.models["O"]
    items = [x for x in q_items() if x["task"] in BJ.WORD_TASKS]
    dec = [BJ.strictify(x, Z) for x in items]
    mine, root = BJ.host_decodes(J, dec), M.state_root(M.state_of(main))
    twin, perm, side = (type("FakeO", (c,), {"MODE": "two"})().eval() for c in (QuoteToken, PermutedQuoteToken, SideHost))
    BJ.as_host(J, twin)
    r_twin, f_twin = BJ.host_decodes(J, dec), BJ.host_facts(main, twin, M)
    BJ.as_host(J, perm)
    r_perm, f_perm, k_perm = BJ.host_decodes(J, dec), BJ.host_facts(main, perm, M), BJ.host_known(J, dec)
    BJ.as_host(J, side)
    r_side, k_side = BJ.host_decodes(J, dec), BJ.host_known(J, dec)
    BJ.as_host(J, main)
    rec, rec_twin, rec_perm = (BJ.host_record(items, r) for r in (mine, r_twin, r_perm))
    gm = rec["gain"]["mean"]["mean"]
    rd = BJ.dist_readings(items, {n: BJ.correct_flags(items, r) for n, r in (("main", mine), ("twin", r_twin), ("perm", r_perm), ("side", r_side))})
    check("dist: a host identical to main gives main's texts, tokens and record exactly at distance 0; its state root equals main's, so "
          "the 'state root differs' known answer fails on it (registered input); main's join solves every word item, its S join none",
          all(r_twin[c][i]["generated"] == mine[c][i]["generated"] and r_twin[c][i]["tokens"] == mine[c][i]["tokens"] for c in BJ.DIST for i in mine[c])
          and rec_twin == rec and f_twin["distance"] == 0.0 and f_twin["root"] == root and f_twin["names_shapes_equal"] and f_twin["body_tensors"] > 0
          and gm == 1.0 and rec["accuracy"]["S"]["mean"]["mean"] == 0.0 and rd["main"]["reading"] == rd["twin"]["reading"] == BJ.CARRIES_SKILL
          and rd["main"]["gain_reading"] == {BJ.GAIN_LABEL: BJ.WORKS} and rd["main"]["skill_minus_half_main"]["mean"] == 0.5
          and rd["main"]["skill_minus_quarter_main"]["mean"] == 0.75, (rec["gain"], f_twin, rd["main"]))
    check("dist: a host with permuted residual coordinates gives main's tokens alone, passes its own-heads and empty known answers, has "
          "another state root at a distance above 0, and the join fails on it (registered input)",
          all(r_perm["O"][i]["tokens"] == mine["O"][i]["tokens"] for i in mine["O"]) and k_perm == {"identity_differ": [], "empty_differ": []}
          and f_perm["distance"] > 0 and f_perm["root"] != root and f_perm["names_shapes_equal"]
          and rd["perm"]["reading"] == BJ.NO_SKILL and rd["perm"]["gain_reading"] == {BJ.GAIN_LABEL: BJ.FAILS}
          and rec_perm["landed_relative_to_own"]["all"] > 0, (rec_perm["gain"], k_perm, rd["perm"]))
    check("dist (review W1): a host where the S join gains as much as the F join (its answer on the coordinate main's bias head writes) "
          "reads 'it does not at this distance' with the clause, though its gain over the host alone works; S join − alone printed "
          "(registered input)", rd["side"]["reading"] == f"{BJ.NO_SKILL} {BJ.MAIN_WRITES}" and rd["side"]["gain_reading"] == {BJ.GAIN_LABEL: BJ.WORKS}
          and rd["side"]["S_minus_alone"]["mean"] == 1.0 and k_side == {"identity_differ": [], "empty_differ": []}
          and all(r_side["O"][i]["correct"] is False for i in r_side["O"]), rd["side"])


def test_job_dist(tmp: pathlib.Path):
    """dist_1 end to end on the context fake: an earlier strict run's records (O_plain, O, all, S and F, written here with the job's own
    decodes on main) are its items; hosts main and the 10% revision (the permuted fake)."""
    files = prepare(tmp, "files", "dist_core")
    root, items = files["root"], q_items()
    I.write_set(root / "published4.jsonl", HD.published_items() + items)
    lib = boot(tmp, "dist_core", dev_items())
    J = joiner(lib)
    F_, tok = lib.model("F"), lib.tokenizer()
    rows = []
    for x in items:
        sx = BJ.strictify(x, Z)
        p = Z.token_decode(J.models["O"], J.otok, sx)
        recs = {"O_plain": bytes(p["generated"]).decode("latin-1"), "O": J.decode(sx, "O")["generated"], "all": J.decode(sx, "all")["generated"],
                "S": J.decode(sx, "S")["generated"], "F": bytes(Z.decode_strict(F_, tok, x)["generated"]).decode("latin-1")}
        J.memo.clear()
        rows += [{"id": x["id"], "task": x["task"], "condition": c, "generated": g, "correct": g.encode("latin-1")[:len(sx["gold"])] == sx["gold"].encode(),
                  "correct_old": BJ.old_flag(g, x)} for c, g in recs.items()]
    (root / "j3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in items]}}}))
    variants, _ = JQ.build(fake_jeopardy(root / "jeopardy.parquet"), 12)
    I.write_set(root / "questions.jsonl", variants[5])
    ten = "stage1-step190000-tokens399B"
    paths = {"dev": root / "dev.jsonl", "published": root / "published4.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-from": root / "j3.jsonl",
             "ids-from": root / "j3_metrics.json", "questions": root / "questions.jsonl"}
    repo, out = pathlib.Path(__file__).resolve().parents[3], root / "job_dist"
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:dist_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "join2", "--per-task", "40", "--strict", "--earlier-strict", "--joins", "all,S", "--host-revision", f"main,{ten}"] + \
          [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    m = json.loads((out / "out" / "metrics.json").read_text())
    st = m["steps"]
    kg = {k.split()[0] for k in st.get("known_answers", {}).get("gates", {})}
    check("dist job: exits 0 with its marker; known answers 1 to 6 and 10 pass on main, and on the 10% host its names and shapes, another "
          "state root, its own heads and the empty set (17 to 20); the word-task items only; main reproduces the earlier run's O_plain, O, "
          "all and S texts item by item", res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and kg == {"1", "2", "3", "4", "5", "6", "10", "17", "18", "19", "20"} and st["items"]["word_tasks_only"] == list(BJ.WORD_TASKS)
          and set(st["items"]["by_task"]) == {"del_word"} and st["reproduction"]["differ"] == []
          and st["reproduction"]["conditions"] == ["O_plain", "O", "all", "S"] and st["plan"]["hosts"] == 2, res.stderr[-3000:])
    d = st["results"]["dist"]
    decs = [json.loads(x) for x in (root / "job_dist" / "out" / "decodes.jsonl").read_text().splitlines()]
    check("dist job: per host the three conditions' accuracy, gain and skill part with intervals, tokens differing from the host alone, "
          "landed size relative to its own, distance and steps; main reads 'carries F's skill', the permuted host 'it does not' (its gain "
          "'fails'), with S join − alone and the skill part against a half and a quarter of main's; every decode in the plan; the host alone and the "
          "first-token accuracy printed, not gated; the 10% host's decodes stored with its name",
          set(d) == {"main", ten} and d["main"]["reading"] == BJ.CARRIES_SKILL and d[ten]["reading"] == BJ.NO_SKILL and d["main"]["distance"] == 0.0
          and d[ten]["gain_reading"] == {BJ.GAIN_LABEL: BJ.FAILS} and all({"S_minus_alone", "skill_minus_half_main", "skill_minus_quarter_main"} <= set(v)
                                                                           for v in d.values()) and "minutes_every_decode" in st["plan"]
          and d[ten]["distance"] > 0 and d[ten]["steps"] == 190000 and all({"accuracy", "gain", "skill_part", "tokens_differ_from_alone",
                                                                             "landed_relative_to_own", "first_token_accuracy"} <= set(v) for v in d.values())
          and "[dist reading] main" in res.stdout and "[dist, not gated]" in res.stdout and set(st["summary"]["dist"]) == set(d)
          and sum(r.get("host") == ten for r in decs) == 3 * 6, (d.get("main", {}).get("reading"), d.get(ten, {}).get("reading")))


# ------------------------------------------------------------------------------------------------ srows_1's tests
def test_srows(tmp: pathlib.Path):
    """srows_1's pieces on the late fake (F's writes at the deciding rows carry the answer): the readings on hand-built differences; the
    plain fake, whose no-skill donor writes what the host writes at those rows, so no row reaches F's size ("the control could not be
    matched", registered input); `FaintLateBolmo`, whose no-skill donor's direction there carries the answer ("it gives part of the gain",
    registered input)."""
    d = lambda lo, m, md: {"S_rows_minus_O": {"mean": {"mean": m, "lo": lo, "hi": m + 0.1}}, "deciding_minus_O": {"mean": {"mean": md, "lo": 0.1, "hi": 0.9}}}  # noqa: E731
    check("srows readings: no gain when S_rows − O's interval holds 0 under both reads and the cells are matched; part of the gain, with "
          "the share of deciding's per read, when either read is above 0; unmatched below 0.9 of the cells, printed beside part of the gain",
          BJ.srows_readings({"strict": d(-0.05, 0.0, 0.5), "lenient": d(-0.02, 0.01, 0.5)}, 0.95) == [BJ.NO_SIZE_GAIN]
          and BJ.srows_readings({"strict": d(-0.05, 0.0, 0.5), "lenient": d(0.05, 0.2, 0.5)}, 0.95)
          == [f"{BJ.PART_GAIN} (share of deciding's gain: strict 0.00, lenient 0.40)"]
          and BJ.srows_readings({"strict": d(-0.05, 0.0, 0.5), "lenient": d(-0.02, 0.01, 0.5)}, 0.5) == [BJ.ROWS_UNMATCHED]
          and BJ.srows_readings({"strict": d(0.05, 0.2, 0.5), "lenient": d(0.05, 0.2, 0.5)}, 0.5)[1:] == [BJ.ROWS_UNMATCHED])
    items = [x for x in q_items() if x["task"] in BJ.WORD_TASKS]
    dec, out = [BJ.strictify(x, Z) for x in items], {}
    for name in ("late_core", "faint_core"):
        J = joiner(boot(tmp, name, dev_items()))
        recs = {c: {} for c in BJ.SROWS}
        for x in dec:
            for c in BJ.SROWS:
                recs[c][x["id"]] = J.decode(x, c)
            J.memo.clear()
        out[name] = BJ.srows_summary(items, recs)
    plain, faint = out["late_core"], out["faint_core"]
    check("srows: on the plain late fake the deciding join solves every word item and no S_rows cell reaches F's size (all saturated): "
          "'the control could not be matched' (registered input)", plain["accuracy"]["strict"]["deciding"]["mean"]["mean"] == 1.0
          and plain["cells"]["n"] > 0 and plain["cells"]["saturated_share"] == 1.0 and plain["cells"]["inside_band_share"] == 0.0
          and plain["readings"] == [BJ.ROWS_UNMATCHED], plain["cells"])
    check("srows: where the no-skill donor's direction at the deciding rows carries the answer, S_rows at F's size per row solves every "
          "item under both reads with every cell inside the band: 'it gives part of the gain', share 1.00 (registered input)",
          faint["cells"]["inside_band_share"] == 1.0 and faint["accuracy"]["lenient"]["S_rows"]["mean"]["mean"] == 1.0
          and faint["accuracy"]["strict"]["S_rows"]["mean"]["mean"] == 1.0 and faint["accuracy"]["strict"]["O"]["mean"]["mean"] == 0.0
          and faint["readings"] == [f"{BJ.PART_GAIN} (share of deciding's gain: strict 1.00, lenient 1.00)"], (faint["readings"], faint["cells"]))


def run_srows(files: dict, name: str, j4: pathlib.Path) -> tuple:
    root, out = files["root"], files["root"] / f"job_{name}"
    paths = {"dev": root / "dev.jsonl", "published": root / "published4.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-from": root / "j3.jsonl",
             "ids-from": root / "j3_metrics.json", "deciding-from": j4}
    repo = pathlib.Path(__file__).resolve().parents[3]
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:late_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "join2", "--per-task", "40", "--strict", "--earlier-strict", "--joins", "deciding,S_rows", "--max-minutes", "30"] + \
          [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text())


def test_job_srows(tmp: pathlib.Path):
    """srows_1 end to end on the late fake: an earlier strict run's records (O_plain, O, F) are its items and join_4's stored deciding
    records its reference (both written here with the job's own decodes); then a stored deciding text that differs (21 stops)."""
    files = prepare(tmp, "files", "late_core")
    root, items = files["root"], q_items()
    I.write_set(root / "published4.jsonl", HD.published_items() + items)
    lib = boot(tmp, "late_core", dev_items())
    J = joiner(lib)
    F_, tok = lib.model("F"), lib.tokenizer()
    r3, r4 = [], []
    row = lambda x, sx, c, g: {"id": x["id"], "task": x["task"], "condition": c, "generated": g,      # noqa: E731
                               "correct": g.encode("latin-1")[:len(sx["gold"])] == sx["gold"].encode(), "correct_old": BJ.old_flag(g, x)}
    for x in items:
        sx = BJ.strictify(x, Z)
        p = Z.token_decode(J.models["O"], J.otok, sx)
        r3 += [row(x, sx, "O_plain", bytes(p["generated"]).decode("latin-1")), row(x, sx, "O", J.decode(sx, "O")["generated"]),
               row(x, sx, "F", bytes(Z.decode_strict(F_, tok, x)["generated"]).decode("latin-1"))]
        r4.append(row(x, sx, "deciding", J.decode(sx, "deciding")["generated"]))
        J.memo.clear()
    (root / "j3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r3))
    (root / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in items]}}}))
    (root / "j4.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r4))
    res, m = run_srows(files, "srows", root / "j4.jsonl")
    st = m["steps"]
    sr = st.get("results", {}).get("srows", {})
    check("srows job: exits 0 with its marker; known answers 1 to 6, 10, 13, 14 and 21 pass (deciding reproduces join_4's stored strict "
          "texts item by item); word tasks only; both reads for O, deciding and S_rows, the three differences, the cells; on the plain fake "
          "'the control could not be matched'", res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and {k.split()[0] for k in st["known_answers"]["gates"]} == {"1", "2", "3", "4", "5", "6", "10", "13", "14", "21"}
          and set(st["items"]["by_task"]) == {"del_word"} and st["reproduction"]["differ"] == [] and st["reproduction_deciding"]["differ"] == []
          and set(sr["accuracy"]) == {"strict", "lenient"} and set(sr["accuracy"]["strict"]) == set(BJ.SROWS)
          and set(sr["differences"]["lenient"]) == {"S_rows_minus_O", "deciding_minus_O", "S_rows_minus_deciding"}
          and sr["readings"] == [BJ.ROWS_UNMATCHED] and "[srows readings]" in res.stdout, res.stderr[-3000:])
    bad, k = [dict(r) for r in r4], next(n for n, x in enumerate(items) if x["task"] in BJ.WORD_TASKS)
    bad[k]["generated"] = "QQ"
    (root / "j4_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    res, m = run_srows(files, "srows_bad", root / "j4_bad.jsonl")
    check("srows job: a stored deciding text that differs stops the job at that item (known answer 21, registered failing input)",
          res.returncode != 0 and m["steps"]["reproduction_deciding"]["differ"]["id"] == items[k]["id"] and "results" not in m["steps"], res.stderr[-2000:])


# ------------------------------------------------------------------------------------------------ map_1's tests
def map_rows(J, dec: list, conds) -> dict:
    out = {c: {} for c in conds}
    for x in dec:
        for c in conds:
            out[c][x["id"]] = J.decode(x, c)
        J.memo.clear()
    return out


def test_map(tmp: pathlib.Path):
    """map_1's pieces: the coverage rule on hand-built layer records (review W1); the readings on hand-built records (the shuffled map
    raising the host; the fidelity note); `FoldHost`, whose outputs main's linear map fits and passes on F's skill directions but cannot
    follow to F's KEY write: "it does not", readable (registered input)."""
    lay = lambda bad, zero=(): [{"layer": L, "skill_energy": 0.0 if L in zero else 1.0, "coverage": 0.1 if L in bad else 0.9,      # noqa: E731
                                 "ridge_pass": 0.9} for L in range(16)]
    no, yes = {"mean": 0.0, "lo": -0.1, "hi": 0.1}, {"mean": 0.4, "lo": 0.3, "hi": 0.5}
    check("map coverage rule: 'it does not' stands when at least 12 of 16 layers pass c and r, becomes 'not readable' with the failing "
          "layers when 11 pass, a positive sentence is not affected, and layers where F's difference from S is 0 are not counted",
          BJ.map_sentence(no, 0.445, lay(range(4))) == BJ.MAP_NO and BJ.map_sentence(no, 0.445, lay(range(5))) == BJ.NOT_READABLE.format("0, 1, 2, 3, 4")
          and BJ.map_sentence(yes, 0.445, lay(range(16))) == BJ.MAP_CARRIES and BJ.map_sentence(no, 0.445, lay((), zero=range(14))) == BJ.MAP_NO
          and BJ.map_sentence(no, 0.445, lay((), zero=range(16))) == BJ.NOT_READABLE.format("none counted"))
    items = [x for x in q_items() if x["task"] in BJ.WORD_TASKS]
    one = lambda v: {x["id"]: {"correct": bool(b)} for x, b in zip(items, v)}      # noqa: E731
    n, conds = len(items), ["O", "F_map", "S_map", "main_map", "F_shuffled", "F_mapT", "S_mapT"]
    raised = BJ.map_readings(items, items, {"O": one([0] * n), "F_map": one([1] * n), "S_map": one([0] * n), "main_map": one([0] * n),
                                            "F_shuffled": one([1] * n), "F_mapT": one([1] * n), "S_mapT": one([0] * n)}, conds, 1.0, lay(()), lay(()))
    lost = BJ.map_readings(items, items, {"O": one([1] * n), "F_map": one([1] * n), "S_map": one([0] * n), "main_map": one([1] * n),
                                          "F_shuffled": one([0] * n), "F_mapT": one([1] * n), "S_mapT": one([1] * n)}, conds, 1.0, lay(()), lay(range(16)))
    check("map readings: the skill part at main's level carries; a shuffled map that raises the host prints that the reading does not "
          "count; S_map below the host alone prints the fidelity note; the task-format sentence is printed under its label",
          raised["reading"] == BJ.MAP_CARRIES and raised["shuffled"] == BJ.SHUFFLE_RAISES and raised["notes"] == []
          and raised["reading_task"] == {BJ.TASK_LABEL: BJ.MAP_CARRIES} and lost["reading"] == BJ.MAP_CARRIES and lost["shuffled"] == BJ.SHUFFLE_NOTHING
          and lost["notes"] == [BJ.FIDELITY_LOST] and lost["reading_task"] == {BJ.TASK_LABEL: BJ.NOT_READABLE.format(", ".join(map(str, range(16))))})
    lib = boot(tmp, "map_core", dev_items())
    J = joiner(lib)
    main = J.models["O"]
    dec = [BJ.strictify(x, Z) for x in items]
    r0 = map_rows(J, dec, ("all", "S"))
    ref_skill = float(np.mean([r["correct"] for r in r0["all"].values()]) - np.mean([r["correct"] for r in r0["S"].values()]))
    J.models["main"] = main
    D, _ = BJ.skill_differences(J, dec)
    fold = type("FakeO", (FoldHost,), {"MODE": "two"})().eval()
    BJ.as_host(J, fold)
    moments = BJ.map_moments(main, fold, JQ.build(fake_jeopardy(tmp / "j.parquet"), 12)[0][5], J.otok, 8)
    J.maps, layers = BJ.fit_maps(*moments, BJ.prompt_moments(main, fold, items, J.otok), D)
    rows = map_rows(J, dec, ("O", "F_map", "S_map"))
    BJ.as_host(J, main)
    f = {c: np.asarray([r["correct"] for r in rows[c].values()], dtype=float) for c in rows}
    diff = {"mean": float(np.mean(f["F_map"] - f["S_map"])), "lo": float(np.min(f["F_map"] - f["S_map"])), "hi": float(np.max(f["F_map"] - f["S_map"]))}
    act = [r for r in layers if r["layer"] in HD.PLANT_LAYERS]
    check("map: on a host whose outputs are main's folded beyond ±0.5, the ridge map fits main's outputs and passes F's skill directions "
          "(c and r 1 at the skill layers) but F's KEY write lies beyond the fold: 'it does not', readable (registered input)",
          ref_skill == 1.0 and BJ.map_sentence(diff, ref_skill, layers) == BJ.MAP_NO and f["F_map"].sum() == 0
          and all(r["ridge"] < r["mean_predictor"] < r["identity"] and r["coverage"] > 0.9 and r["ridge_pass"] > 0.9 for r in act), (diff, act))


def map_job(tmp: pathlib.Path, core_name: str) -> tuple:
    """map_1's job inputs on a fake core: the files, join_3's records (O_plain, O, all, S, F) and dist_1's (main's O, all and S; the
    stage-1-end host's all) written with the job's own decodes, the question bank; and a runner."""
    files = prepare(tmp, "files", core_name)
    root, items = files["root"], q_items()
    I.write_set(root / "published4.jsonl", HD.published_items() + items)
    lib = boot(tmp, core_name, dev_items())
    J = joiner(lib)
    F_, tok = lib.model("F"), lib.tokenizer()
    r3, r1 = [], []
    row = lambda x, sx, c, g: {"id": x["id"], "task": x["task"], "condition": c, "generated": g,      # noqa: E731
                               "correct": g.encode("latin-1")[:len(sx["gold"])] == sx["gold"].encode(), "correct_old": BJ.old_flag(g, x)}
    for x in items:
        sx = BJ.strictify(x, Z)
        p = Z.token_decode(J.models["O"], J.otok, sx)
        got = {c: J.decode(sx, c)["generated"] for c in ("O", "all", "S")}
        r3 += [row(x, sx, "O_plain", bytes(p["generated"]).decode("latin-1")), row(x, sx, "F", bytes(Z.decode_strict(F_, tok, x)["generated"]).decode("latin-1"))]
        r3 += [row(x, sx, c, g) for c, g in got.items()]
        r1 += [row(x, sx, c, g) for c, g in got.items()]
        J.memo.clear()
    BJ.as_host(J, lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0]))
    for x in items:
        sx = BJ.strictify(x, Z)
        r1.append({**row(x, sx, "all", J.decode(sx, "all")["generated"]), "host": BJ.MAP_HOST})
        J.memo.clear()
    (root / "j3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r3))
    (root / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in items]}}}))
    (root / "d1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in r1))
    I.write_set(root / "questions.jsonl", JQ.build(fake_jeopardy(root / "jeopardy.parquet"), 12)[0][5])

    def run(name, d1):
        paths = {"dev": root / "dev.jsonl", "published": root / "published4.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
                 "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-from": root / "j3.jsonl",
                 "ids-from": root / "j3_metrics.json", "nomap-from": d1, "questions": root / "questions.jsonl"}
        repo, out = pathlib.Path(__file__).resolve().parents[3], root / f"job_{name}"
        cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:{core_name}", "--out", str(out / "out"), "--work", str(out / "work"),
               "--sample", "join2", "--per-task", "40", "--strict", "--earlier-strict", "--joins",
               "F_map,S_map,main_map,F_shuffled,F_procrustes,F_mapT,S_mapT", "--fit-prompts", "8", "--heldout-prompts", "4", "--dev-per-task", "4",
               "--max-minutes", "55"] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
        res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
        return res, json.loads((out / "out" / "metrics.json").read_text())
    return root, items, r1, run


def test_job_map(tmp: pathlib.Path):
    """map_1 end to end on the map fakes (the stage-1-end revision is `RotatedHost`); then a stored no-map text that differs (22 stops)."""
    root, items, r1, run = map_job(tmp, "map_core")
    res, m = run("map", root / "d1.jsonl")
    st = m["steps"]
    mp = st.get("results", {}).get("map", {})
    acc = {c: v["mean"]["mean"] for c, v in mp.get("accuracy", {}).items()}
    check("map job: exits 0 with its marker; main's known answers 1 to 6 and the host's 17 to 20, 22 (the no-map join reproduces dist_1's "
          "texts for this host, unrelated text here) and 23 (the self maps are the identity and give the host's tokens); word tasks only; "
          "the dev prompts drawn per task", res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and {k.split()[0] for k in st["known_answers"]["gates"]} == {"1", "2", "3", "4", "5", "6", "17", "18", "19", "20", "22", "23"}
          and set(st["items"]["by_task"]) == {"del_word"} and not any(r["correct"] for r in r1 if r.get("host"))
          and st["map_fit"]["self_worst_heldout_error"] <= BJ.SELF_TOL and st["map_fit"]["dev_prompts"] == 4 * st["map_fit"]["dev_tasks"]
          and st["map_fit"]["fit_rows_task_format"] > st["map_fit"]["fit_rows"] > 0, res.stderr[-3000:])
    act = [r for r in st["map_fit"]["layers"] if r["layer"] in HD.PLANT_LAYERS] if "map_fit" in st else []
    check("map job: on the rotated host the ridge map restores the F join's text on every item (equal to join_3's F-join text), the "
          "task-format maps and Procrustes too; S_map, S_mapT, the shuffled map and main_map do not raise the host; both sentences carry, "
          "'the shuffled map gives nothing'; per layer λ (edges flagged), the held-out errors and the word-task prompts' errors, c and r",
          acc == {"O": 0.0, "F_map": 1.0, "S_map": 0.0, "main_map": 0.0, "F_shuffled": 0.0, "F_procrustes": 1.0, "F_mapT": 1.0, "S_mapT": 0.0}
          and mp["reading"] == BJ.MAP_CARRIES and mp["reading_task"] == {BJ.TASK_LABEL: BJ.MAP_CARRIES} and mp["shuffled"] == BJ.SHUFFLE_NOTHING
          and mp["F_map_equals_main_F_join_join_3"] == 6 and mp["main_map_equals_host_alone"] == mp["main_map_equals_main_alone_join_3"] == 6
          and mp["reference_skill_part"] == 1.0 and mp["subset"]["items"] == 6
          and all(r["ridge"] < r["mean_predictor"] < r["identity"] and r["lambda_factor"] in BJ.LAMBDAS and {"lambda_edge", "items_error", "coverage",
                  "ridge_pass", "procrustes_pass"} <= set(r) for r in act)
          and "[map reading]" in res.stdout and f"[map reading, {BJ.TASK_LABEL}]" in res.stdout and "[map passes, question maps]" in res.stdout
          and "[map, F_shuffled, F_procrustes on 6 items" in res.stdout, (acc, mp.get("reading"), act))
    bad = [dict(r) for r in r1]
    k = next(n for n, r in enumerate(bad) if r.get("host") and r["task"] in BJ.WORD_TASKS)
    bad[k]["generated"] = "QQ"
    (root / "d1_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    res, m = run("map_bad", root / "d1_bad.jsonl")
    check("map job: a stored no-map text for this host that differs stops the job (known answer 22, registered failing input)",
          res.returncode != 0 and m["steps"]["map_nomap"]["differ"]["id"] == bad[k]["id"] and "results" not in m["steps"], res.stderr[-2000:])


def test_job_map_mark(tmp: pathlib.Path):
    """map_1 review W1's registered input end to end: main writes along F's skill direction only on text holding an 'f' (the dev prompts,
    not the question prompts): the question maps' "it does not" prints as not readable at the skill layers, and the task-format maps
    carry F's skill."""
    root, items, r1, run = map_job(tmp, "mark_core")
    res, m = run("mark", root / "d1.jsonl")
    st = m["steps"]
    mp = st.get("results", {}).get("map", {})
    q = {r["layer"]: r for r in st.get("map_fit", {}).get("layers", [])}
    t = {r["layer"]: r for r in st.get("map_fit", {}).get("layers_task_format", [])}
    check("map job, main silent along F's skill direction on the question prompts: coverage 0 at the skill layers for the question maps, "
          "'not readable: the map does not pass F's skill directions (layers 4, 10)'; with the direction in the dev prompts, the task-format "
          "maps pass it and carry F's skill", res.returncode == 0 and not gates(m)
          and mp["reading"] == BJ.NOT_READABLE.format("4, 10") and mp["reading_task"] == {BJ.TASK_LABEL: BJ.MAP_CARRIES}
          and all(q[L]["coverage"] == 0.0 and t[L]["coverage"] > 0.9 and t[L]["ridge_pass"] > 0.5 for L in HD.PLANT_LAYERS)
          and mp["accuracy"]["F_mapT"]["mean"]["mean"] == 1.0 and mp["accuracy"]["F_map"]["mean"]["mean"] == 0.0,
          (mp.get("reading"), mp.get("reading_task"), res.stderr[-2000:]))


# ------------------------------------------------------------------------------------------------ diff_1's tests
class PreNormReplace(T.Hooks):
    """The pre-norm replace path for the check: o_proj's output at `rows` replaced by f_out[L] (the attention output the norm then reads)."""

    def __init__(self, m, rows, f_out):
        super().__init__(m)
        self.rows, self.f_out = rows, f_out

    def install(self, L, layer):
        def put(mod, args, out):
            self.calls += 1
            out = out.clone()
            out[0, self.rows] = self.f_out[L]
            return out
        self.handles.append(layer.self_attn.o_proj.register_forward_hook(put))


def test_diff(tmp: pathlib.Path):
    """diff_1's pieces: the post-norm hook adds exactly its rows at its layers and nothing else; a zero addition leaves the forward bit-equal;
    the whole landed change added after the norm equals the pre-norm replace path; the random vector's norm; the token fits recover a known
    change of basis with the right orientation (E and U give M, Upts gives M⁻ᵀ: M when M is orthogonal); the sentence rule's branches."""
    lib = boot(tmp, "diff_core", dev_items())
    J = joiner(lib)
    O = J.models["O"]
    ids = [O.tok.bos_token_id] + O.tok.encode('Name the letter of bb. Answer: "')
    rows, layers = [len(ids) - 3, len(ids) - 1], (12, 14)
    adds = {L: torch.randn(len(rows), HD.H_SIZE, generator=torch.Generator().manual_seed(L)) for L in layers}
    seen = {"before": {}, "after": {}}
    hs = [layer.post_attention_layernorm.register_forward_hook(lambda m, a, o, L=L: seen["before"].__setitem__(L, o.detach().clone()))
          for L, layer in enumerate(T.body(O))]
    x = torch.tensor([ids])
    with torch.no_grad():
        base = O(x).logits
        with BJ.DiffHybrid(O, rows, adds, {}) as hyb:
            hs += [layer.post_attention_layernorm.register_forward_hook(lambda m, a, o, L=L: seen["after"].__setitem__(L, o.detach().clone()))
                   for L, layer in enumerate(T.body(O))]
            O(x)
    for h in hs:
        h.remove()
    with torch.no_grad():
        zero = H.read_with(lambda: O(x).logits, BJ.DiffHybrid(O, rows, {L: torch.zeros(len(rows), HD.H_SIZE) for L in range(16)}, {}))
    other = [r for r in range(len(ids)) if r not in rows]
    check("diff hook: after each norm the output gains exactly adds[L] at the chosen rows of the chosen layers, and nothing at other rows "
          "or at layers before the first chosen one; every layer counts a call; a zero addition leaves the logits bit-equal",
          all(torch.allclose(seen["after"][L][0, rows] - seen["before"][L][0, rows], adds[L], atol=1e-6) and
              torch.equal(seen["after"][L][0, other], seen["before"][L][0, other]) for L in layers)
          and all(torch.equal(seen["after"][L], seen["before"][L]) for L in range(12)) and hyb.calls == 16 and torch.equal(zero, base))
    f_out = {L: torch.randn(len(rows), HD.H_SIZE, generator=torch.Generator().manual_seed(100 + L)) for L in range(16)}
    with torch.no_grad():
        post = H.read_with(lambda: O(x).logits, BJ.DiffHybrid(O, rows, {}, f_out))
        pre = H.read_with(lambda: O(x).logits, PreNormReplace(O, rows, f_out))
    J.diff_item, J.rand_dev = "jeopardy:x", 0.0
    td = torch.randn(HD.H_SIZE, dtype=torch.float64)
    g1, g2 = J.random_row("act", 5, 7, td), J.random_row("act", 5, 7, td)
    check("diff: the whole landed change added after the norm (the output replaced by the norm of F's output) equals the pre-norm replace "
          "path; the random vector has ‖T d‖'s norm and is fixed by (map, item, layer, row)",
          torch.allclose(post, pre, atol=1e-5) and abs(float(g1.norm() / td.norm()) - 1) < 1e-12 and torch.equal(g1, g2) and J.rand_dev < 1e-12)
    xq = BJ.strictify([y for y in q_items() if y["task"] in BJ.WORD_TASKS][0], Z)
    J.diff_maps = {m: {L: torch.eye(HD.H_SIZE, dtype=torch.float64) for L in range(16)} for m in ("act", "E")}
    spied, real = [], BJ.DiffHybrid

    class Spy(real):
        def __init__(self, m, rows, adds, f_out):
            super().__init__(m, rows, adds, f_out)
            spied.append((list(rows), {L: v.clone() for L, v in adds.items()}))
    BJ.DiffHybrid = Spy
    n_act = (J.decode(xq, "dF_act_rand")["n_steps"], J.memo.clear())[0]
    J.decode(xq, "dF_E_rand")
    J.memo.clear()
    BJ.DiffHybrid = real
    (rows0, a0), (rows1, a1), (_, e0) = spied[0], spied[1], spied[n_act]
    r, unit = rows0[0], lambda v: v / v.norm()      # noqa: E731
    check("diff controls (review C1, N3): the control's vector at one (item, layer, row) is the same at two decoding steps, and two maps' "
          "controls draw different directions there (the map's name is in the seed, the step is not)",
          n_act >= 2 and r in rows1 and torch.allclose(a0[3][0], a1[3][rows1.index(r)], rtol=1e-5, atol=1e-7)
          and not torch.allclose(unit(a0[3][0]), unit(e0[3][0]), atol=1e-3), (rows0, rows1, n_act))
    gen = torch.Generator().manual_seed(3)
    n_tok, d = 400, 8
    E_main, U_main = torch.randn(n_tok, d, generator=gen), torch.randn(n_tok, d, generator=gen)
    Mo = torch.linalg.qr(torch.randn(d, d, generator=gen))[0]
    Mn = Mo @ torch.diag(torch.linspace(0.5, 2.0, d))
    fit, hold = torch.arange(0, 360), torch.arange(360, n_tok)
    ok = True
    for M_ in (Mo, Mn):
        A_E, err_E, mean_E, shuf_E = BJ.token_fit(E_main, E_main @ M_.T, fit, hold)
        A_U, err_U, _, _ = BJ.token_fit(U_main @ torch.linalg.inv(M_), U_main, fit, hold)
        A_P, _, _, _ = BJ.token_fit(U_main, U_main @ torch.linalg.inv(M_), fit, hold)
        ok &= (torch.allclose(A_E.T, M_.double(), atol=1e-6) and torch.allclose(A_U, M_.double(), atol=1e-6)
               and torch.allclose(A_P.T, torch.linalg.inv(M_).T.double(), atol=1e-6) and err_E < 1e-6 < shuf_E and err_E < mean_E)
    ok &= torch.allclose(BJ.token_fit(U_main, U_main @ Mo.T, fit, hold)[0].T, Mo.double(), atol=1e-6)        # orthogonal: M⁻ᵀ = M
    ok &= not torch.allclose(torch.linalg.inv(Mn).T, Mn, atol=1e-2)
    check("diff token fits: for x_H = M x_main, E (E_H = E_main Mᵀ) applies M, U (U_H = U_main M⁻¹, readout kept) gives T = M, Upts gives "
          "M⁻ᵀ, which is M only for an orthogonal M; the held-out error is below the mean predictor's and a shuffled fit's", ok)

    class Stub(nn.Module):
        """A model holding only embed_tokens, lm_head and an RMS final norm with one gain on every coordinate."""

        def __init__(self, E, U, gain):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(*E.shape)
            self.model.embed_tokens.weight.data.copy_(E)
            self.model.norm = TailRMS(E.shape[1])
            self.model.norm.weight.data.fill_(gain)
            self.lm_head = nn.Linear(U.shape[1], U.shape[0], bias=False)
            self.lm_head.weight.data.copy_(U)
    # one gain on both models, so U′_H = U_H · g = g · U_main Mn⁻¹ = U′_main Mn⁻¹ holds beside U_H = U_main Mn⁻¹
    stub_m, stub_h = Stub(E_main, U_main, 1.7), Stub(E_main @ Mn.T, U_main @ torch.linalg.inv(Mn), 1.7)
    V, _, _, _ = BJ.vocab_maps(stub_m, stub_h, 0.8)
    Mi = torch.linalg.inv(Mn).double()
    far = lambda a, b: not torch.allclose(a, b, atol=1e-2)      # noqa: E731
    # Which assertion catches which mutant in vocab_maps' (name, X, Y) tuples or its R assembly:
    # E with X and Y swapped gives R = Mn⁻ᵀ: the R["E"] = Mnᵀ assertion fails (far(Mi.T, Mn.T) below says it would).
    # U with X and Y swapped gives T = Mn⁻¹, R = ρ Mn⁻ᵀ: the R["U"] = ρ Mnᵀ assertion fails (far(0.8 Mi.T, 0.8 Mn.T)).
    # U with the transpose dropped gives R = ρ Mn: the R["U"] assertion fails (far(0.8 Mn, 0.8 Mn.T): Mn is not symmetric).
    # Upts with X and Y swapped gives R = Mn: the R["Upts"] = Mn⁻¹ assertion fails (far(Mn, Mi)).
    check("diff vocabulary maps (review C2): `vocab_maps` on stub models with a non-orthogonal Mn (E_H = E_main Mnᵀ, U′_H = U′_main Mn⁻¹ with "
          "the gain, U_H = U_main Mn⁻¹) gives, in the job's row form, R_E = Mnᵀ, R_U = ρ Mnᵀ and R_Upts = Mn⁻¹; a swapped tuple or a dropped "
          "transpose would give a matrix far from each",
          torch.allclose(V["E"], Mn.T.double(), atol=1e-5) and torch.allclose(V["U"], 0.8 * Mn.T.double(), atol=1e-5)
          and torch.allclose(V["Upts"], Mi, atol=1e-5) and far(Mi.T, Mn.T.double()) and far(0.8 * Mi.T, 0.8 * Mn.T.double())
          and far(0.8 * Mn.double(), 0.8 * Mn.T.double()) and far(Mn.double(), Mi), {k: float((V[k] - t).abs().max()) for k, t in
                                                                                  (("E", Mn.T.double()), ("U", 0.8 * Mn.T.double()), ("Upts", Mi))})
    def P(R=(0.5, 0.4, 0.6), alone=(0.3, 0.2, 0.4), idH=(0.1, 0.05, 0.15), other=(0.2, 0.1, 0.3), Rw=(0.4, 0.3, 0.5), w=(0.3, 0.2, 0.4), lenient=None):
        cell = lambda v: {"mean": {"mean": v[0], "lo": v[1], "hi": v[2]}}      # noqa: E731
        rec = lambda v: {"edit": {"strict": cell(v), "lenient": cell((lenient or {}).get("v", v))}}      # noqa: E731
        out = {"R": rec(R), "Rw": rec(Rw), "wdiff_H": rec(w), "dF_idH-O": rec(alone)}
        for m in BJ.DIFF_FULL:
            out.update({f"{m}-O": rec(alone), f"{m}-dF_idH": rec(idH), f"{m}-other": rec(other)})
        return out
    tc_ok, tc_low = {k: 0.9 for k in ("act", "E", "U", "U_late", "Upts")}, {k: 0.2 for k in ("act", "E", "U", "U_late", "Upts")}
    full = BJ.diff_sentences(P(), tc_ok)
    neither = BJ.diff_sentences(P(idH=(0.0, -0.05, 0.05), other=(0.0, -0.05, 0.05)), tc_ok)
    unread_r = BJ.diff_sentences(P(R=(0.2, 0.1, 0.3)), tc_ok)
    no_t = BJ.diff_sentences(P(alone=(0.02, -0.03, 0.07)), tc_low)
    no_ok = BJ.diff_sentences(P(alone=(0.02, -0.03, 0.07)), tc_ok)
    partly = BJ.diff_sentences(P(alone=(0.18, 0.08, 0.28)), tc_ok)
    disagree = BJ.diff_sentences(P(lenient={"v": (0.02, -0.03, 0.07)}), tc_ok)
    check("diff sentences on the edit tasks: carries with 'above no map' and 'follows the item', and with neither; partly; does not; not "
          "readable by R (below 0.25) for every map; a 'does not' with transport below 0.5 turns 'not readable' (dF_idH keeps 'does not', "
          "no qualifier); U_late takes U's other-item control as a note; the lenient rule's other sentence adds 'the scoring rules disagree'; "
          "the weight difference's branches on the edit tasks",
          full["maps"]["dF_E"] == f"dF_E: {BJ.DIFF_CARRIES}; {BJ.ABOVE_NOMAP}; {BJ.FOLLOWS}"
          and neither["maps"]["dF_U"] == f"dF_U: {BJ.DIFF_CARRIES}; {BJ.NOT_ABOVE_NOMAP}; {BJ.NOT_FOLLOWS}"
          and full["maps"]["dF_U_late"].endswith("(U's other-item control, a note)") and full["maps"]["dF_idH"] == f"dF_idH (no map): {BJ.DIFF_CARRIES}"
          and partly["maps"]["dF_act"].startswith(f"dF_act: {BJ.DIFF_PARTLY}; ") and no_ok["maps"]["dF_Upts"] == f"dF_Upts: {BJ.DIFF_NO}"
          and no_t["maps"]["dF_Upts"] == f"dF_Upts: {BJ.TRANSPORT_UNREADABLE}" and no_t["maps"]["dF_idH"] == f"dF_idH (no map): {BJ.DIFF_NO}"
          and all(v.split(": ", 1)[1] == BJ.DIFF_UNREADABLE for v in unread_r["maps"].values())
          and disagree["maps"]["dF_E"] == f"dF_E: {BJ.DIFF_CARRIES}; {BJ.ABOVE_NOMAP}; {BJ.FOLLOWS}; {BJ.RULES_DISAGREE}"
          and full["wdiff"] == BJ.WD_CARRIES and BJ.diff_sentences(P(w=(0.15, 0.05, 0.25)), tc_ok)["wdiff"] == BJ.WD_PARTLY
          and BJ.diff_sentences(P(w=(0.05, 0.01, 0.09)), tc_ok)["wdiff"] == BJ.WD_NO
          and BJ.diff_sentences(P(Rw=(0.08, 0.02, 0.14)), tc_ok)["wdiff"] == BJ.WD_UNREADABLE
          and BJ.diff_sentences(P(Rw=(0.3, -0.01, 0.6)), tc_ok)["wdiff"] == BJ.WD_UNREADABLE, (full["maps"], no_t["maps"], disagree["maps"]))


def unique_rows(path: pathlib.Path) -> bool:
    """No two decoded rows share a (host, condition, set, id) key (diff_2's defect check: diff_1 wrote the weight-difference arm as "O")."""
    keys = [(r.get("host"), r["condition"], r.get("set"), r["id"]) for r in (json.loads(x) for x in path.read_text().splitlines() if x.strip())]
    return len(keys) == len(set(keys)) and len(keys) > 0


def diff_fixture(tmp: pathlib.Path) -> dict:
    """The diff jobs' inputs on the diff fakes: the files, join_3's records (O_plain, O, all, S, F) and metrics with its other-item pairs,
    map_1's (the host's O texts and its F_shuffled subset), srows_1's (main's deciding texts), the question bank; and J at main."""
    files = prepare(tmp, "files", "diff_core")
    root, items = files["root"], q_items()
    fresh = [pitem(f'Name the letter of {c}{c}{c}. Answer: "', SKILL_BYTE, t, f"the {c}{c}{c} three", 100 + k)
             for t in ("del_word", "sub_word") for k, c in enumerate("ghij")]           # diff_2's fresh items, in the published format
    I.write_set(root / "published4.jsonl", HD.published_items() + items + fresh)
    lib = boot(tmp, "diff_core", dev_items())
    J = joiner(lib)
    main = J.models["O"]
    F_, tok = lib.model("F"), lib.tokenizer()
    r3, rs, rm = [], [], []
    row = lambda x, sx, c, g: {"id": x["id"], "task": x["task"], "condition": c, "generated": g,      # noqa: E731
                               "correct": g.encode("latin-1")[:len(sx["gold"])] == sx["gold"].encode(), "correct_old": BJ.old_flag(g, x)}
    for x in items:
        sx = BJ.strictify(x, Z)
        p = Z.token_decode(J.models["O"], J.otok, sx)
        r3 += [row(x, sx, "O_plain", bytes(p["generated"]).decode("latin-1")), row(x, sx, "F", bytes(Z.decode_strict(F_, tok, x)["generated"]).decode("latin-1"))]
        r3 += [row(x, sx, c, J.decode(sx, c)["generated"]) for c in ("O", "all", "S")]
        r = J.decode(sx, "deciding")
        rs.append({**row(x, sx, "deciding", r["generated"]), "tokens": r["tokens"]})
        J.memo.clear()
    BJ.as_host(J, lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0]))
    word = [x for x in items if x["task"] in BJ.WORD_TASKS]
    by_t = collections.defaultdict(list)
    for x in word:
        by_t[x["task"]].append(x["id"])
    sub = {i for t, v in by_t.items() for i in random.Random(f"{BJ.MAP_SEED}:sub:{t}").sample(v, min(BJ.SUBSET_PER_TASK, len(v)))}
    for x in word:
        sx = BJ.strictify(x, Z)
        r = J.decode(sx, "O")
        rm.append({**row(x, sx, "O", r["generated"]), "tokens": r["tokens"], "host": BJ.MAP_HOST})
        if x["id"] in sub:
            rm.append({**row(x, sx, "F_shuffled", "x"), "host": BJ.MAP_HOST})
    for name, rows_ in (("j3", r3), ("srows", rs), ("map1", rm)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_))
    others = {x["id"]: {"id": word[(k + 1) % len(word)]["id"], "gold": word[(k + 1) % len(word)]["gold"], "from": "sample"} for k, x in enumerate(word)}
    (root / "j3_metrics.json").write_text(json.dumps({"steps": {"items": {"ids": [x["id"] for x in items], "others": others}}}))
    I.write_set(root / "questions.jsonl", JQ.build(fake_jeopardy(root / "jeopardy.parquet"), 12)[0][5])
    paths = {"dev": root / "dev.jsonl", "published": root / "published4.jsonl", "rows-f": root / "rows_F.parquet", "rows-o": root / "rows_O.parquet",
             "heads": root / "heads", "pointer": root / "pointer.json", "p0": root / "p0", "items-from": root / "j3.jsonl",
             "ids-from": root / "j3_metrics.json", "alone-from": root / "map1.jsonl", "questions": root / "questions.jsonl"}
    BJ.as_host(J, main)
    return {"root": root, "items": items, "word": word, "paths": paths, "J": J, "lib": lib, "row": row, "main": main, "fresh": [x["id"] for x in fresh]}


def run_diff_job(fx: dict, name: str, args: list, extra: dict, drop: tuple = ()) -> tuple:
    repo, out = pathlib.Path(__file__).resolve().parents[3], fx["root"] / f"job_{name}"
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:diff_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "join2", "--per-task", "40", "--strict", "--earlier-strict", "--fit-prompts", "8", "--heldout-prompts", "4", "--dev-per-task", "4"] + \
          args + [x for k, v in {**fx["paths"], **extra}.items() if k not in drop for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    return res, json.loads((out / "out" / "metrics.json").read_text()), out / "out" / "decodes.jsonl"


def test_job_diff(tmp: pathlib.Path):
    """diff_1 end to end on the diff fakes (the stage-1-end revision is `NearHost`)."""
    fx = diff_fixture(tmp)
    root = fx["root"]
    repo, out = pathlib.Path(__file__).resolve().parents[3], root / "job_diff"
    paths = {**fx["paths"], "srows-from": root / "srows.jsonl"}
    joins = "dF_act,dF_E,dF_U,dF_U_late,dF_Upts,dF_idH,dF_act_other,dF_E_other,dF_U_other,dF_Upts_other,dF_act_rand,dF_E_rand,dF_U_rand,dF_Upts_rand"
    cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_join", "--core", f"{MODULE}:diff_core", "--out", str(out / "out"), "--work", str(out / "work"),
           "--sample", "join2", "--per-task", "40", "--strict", "--earlier-strict", "--joins", joins, "--fit-prompts", "8", "--heldout-prompts", "4",
           "--dev-per-task", "4", "--max-minutes", "75"] + [x for k, v in paths.items() for x in (f"--{k}", str(v))]
    res = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    m = json.loads((out / "out" / "metrics.json").read_text())
    st = m["steps"]
    dr = st.get("results", {}).get("diff", {})
    kg = {k.split()[0] for k in st.get("known_answers", {}).get("gates", {})}
    check("diff job: exits 0 with its marker; main's known answers 1 to 6, the host's 17 to 20, and 24 to 31 pass (main alone and H alone "
          "reproduce the stored texts, the whole landed change gives the stored deciding texts, the self fits are the identity, S as both "
          "donors gives H alone, the random norms, both models restored after the weight difference); word tasks only",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and kg == {"1", "2", "3", "4", "5", "6", "17", "18", "19", "20", "24", "25", "26", "27", "28", "29", "30", "31"}
          and set(st["items"]["by_task"]) == {"del_word"}, res.stderr[-3000:])
    rows = [json.loads(x) for x in (out / "out" / "decodes.jsonl").read_text().splitlines() if x.strip()]
    keys = collections.Counter((r["host"], r["condition"]) for r in rows)
    check("diff job (diff_2's defect fix): no two decoded rows share a (host, condition, id) key; the weight-difference rows carry 'wdiff' "
          "and H alone's rows are written, at main and at H", unique_rows(out / "out" / "decodes.jsonl")
          and keys[("main", "O")] == keys[("main", "wdiff")] == keys[(BJ.MAP_HOST, "O")] == keys[(BJ.MAP_HOST, "wdiff")] == 6, dict(keys))
    P_ = dr.get("differences", {})
    check("diff job: R and every map read on the edit tasks with both rules; R = 1.0; E, U, Upts and U_late carry but are 'not above no map' "
          "(the identity at the near host does as well) and 'do not follow the item' (the fake's skill is the same on the other item); act's "
          "'does not' turns 'not readable' (its transport cosine is below 0.5: main's landed writes differ between items only by round-off along a "
          "direction its map drops); dF_idH carries; the "
          "other-item and random controls on the subset; counts, transport per map and layer, 176 tensor rows and S's first-step landed over "
          "own in the host's facts; the summary holds the sentences",
          P_["R"]["edit"]["strict"]["mean"]["mean"] == 1.0 and P_["R"]["edit"]["items"] == 6 and P_["dF_E-other"]["edit"]["items"] == 6
          and all(dr["sentences"]["maps"][m] == f"{m}: {BJ.DIFF_CARRIES}; {BJ.NOT_ABOVE_NOMAP}; {BJ.NOT_FOLLOWS}" for m in ("dF_E", "dF_U", "dF_Upts"))
          and dr["sentences"]["maps"]["dF_act"] == f"dF_act: {BJ.TRANSPORT_UNREADABLE}" and dr["sentences"]["maps"]["dF_idH"] == f"dF_idH (no map): {BJ.DIFF_CARRIES}"
          and dr["transport_cosine"]["act"] < BJ.TRANSPORT_LINE and set(dr["transport_cosine"]) == {"identity", "act", "E", "U", "Upts", "U_late"}
          and set(dr["subset"]["conditions"]) == {c for c in joins.split(",") if c.endswith(("_other", "_rand"))}
          and len(dr["host_facts"]["tensors"]) == 176 and len(dr["host_facts"]["s_landed_over_own_first_step"]) == 16
          and dr["accuracy_main"]["dF_id"]["edit"]["items"] == 6 and dr["sentences"]["wdiff"] == BJ.WD_CARRIES
          and {"texts_differ", "fixed", "broken", "stopped_at_end_of_text", "contains_word_yes_no"} <= set(dr["counts_host"]["dF_act"])
          and "diff_sentences" in st["summary"] and "transport_cosine" in st["summary"]
          and "[diff reading]" in res.stdout and "[diff transport]" in res.stdout and "[diff contains_word Yes, No]" in res.stdout,
          (dr.get("sentences"), dr.get("transport_cosine"), res.stderr[-2000:]))


# ------------------------------------------------------------------------------------------------ diff_2's tests
def test_diff2(tmp: pathlib.Path):
    """diff_2's pieces: the logits hook and the final-norm hook add exactly their rows' additions and nothing elsewhere (no body layer sees
    the final one), zero additions leave the logits bit-equal; P1H equals dF_U on an identity-body host; the scaled Procrustes map and
    `proc_maps` recover known rotations in the orientation that sends a main vector to the host's; every branch of (i) to (iv)."""
    lib = boot(tmp, "diff_core", dev_items())
    O = joiner(lib).models["O"]
    ids = [O.tok.bos_token_id] + O.tok.encode('Name the letter of bb. Answer: "')
    rows = [len(ids) - 3, len(ids) - 1]
    add = torch.randn(len(rows), O.lm_head.weight.shape[0], generator=torch.Generator().manual_seed(4))
    x = torch.tensor([ids])
    seen = {}
    h = O.lm_head.register_forward_hook(lambda m, a, o: seen.__setitem__("raw", o.detach().clone()))
    with torch.no_grad():
        with BJ.LogitAdd(O, rows, add) as la:
            hooked = O.lm_head(torch.randn(1, len(ids), HD.H_SIZE, generator=torch.Generator().manual_seed(5)))
        raw = seen["raw"]
        with BJ.LogitAdd(O, rows, torch.zeros_like(add)):
            zero = O(x).logits
        base = O(x).logits
    h.remove()
    other = [r for r in range(len(ids)) if r not in rows]
    check("diff2 logits hook: the lm_head output gains exactly its additions at the deciding rows and nothing elsewhere; one call per forward; "
          "a zero addition leaves the logits bit-equal", la.calls == 1 and torch.allclose(hooked[0, rows] - raw[0, rows], add, atol=1e-5)
          and torch.equal(hooked[0, other], raw[0, other]) and torch.equal(zero, base))
    gen = torch.Generator().manual_seed(6)
    n_tok, d = 400, 8
    E_main = torch.randn(n_tok, d, generator=gen)
    rot = torch.linalg.qr(torch.randn(d, d, generator=gen))[0]
    R, err, mean_err = BJ.eproc_fit(E_main, E_main @ (1.7 * rot).T, torch.arange(0, 360), torch.arange(360, n_tok))
    check("diff2 Eproc: for x_H = 1.7 Rot x_main (E_H = E_main (1.7 Rot)ᵀ) the scaled Procrustes map is R = 1.7 Rotᵀ in row form, so its "
          "applied column map Rᵀ = 1.7 Rot sends a main vector to the host's; held-out error near 0, below the mean predictor's",
          torch.allclose(R, 1.7 * rot.T.double(), atol=1e-6) and torch.allclose(R.T @ torch.ones(d, dtype=torch.float64), 1.7 * rot.double() @ torch.ones(d, dtype=torch.float64), atol=1e-6)
          and err < 1e-6 < mean_err, (err, mean_err))
    v = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}      # noqa: E731
    up, zero_, low, neg = v(0.2, 0.1, 0.3), v(0.0, -0.05, 0.05), v(0.08, 0.02, 0.14), v(-0.2, -0.3, -0.1)

    def rot_P(alone=up, idH=up, other=up, lenient=None):
        rec = lambda val: {"edit": {"strict": {"mean": val}, "lenient": {"mean": (lenient or val)}}}      # noqa: E731
        return {f"{m}-{k}": rec(x) for m in ("dF_proc", "dF_Eproc") for k, x in (("O", alone), ("dF_idH", idH), (f"{m}_other", other))}
    lg = BJ.logit_sentences(zero_, up, neg, up), BJ.logit_sentences(up, zero_, up, zero_)
    check("diff2 sentences: (i) holds, does not hold (interval holds 0; mean below 0.052), partly; (ii) a direct write to the final norm "
          "accounts for it (holds 0, lies below) or the body takes part, the early layers used or not, P1 and P2 reach or do not; (iii) reaches, "
          "does not (holds 0, lies below), partly; (iv) diff_1's amended rule with +0.206: carries with above no map and follows the item, and "
          "with neither, does not, a 'does not' with transport below 0.5 turning not readable, partly, and the lenient disagreement",
          BJ.fresh_sentence(up, up) == BJ.HOLDS and BJ.fresh_sentence(zero_, up) == BJ.HOLDS_NOT and BJ.fresh_sentence(v(0.03, 0.01, 0.05), up) == BJ.HOLDS_NOT
          and BJ.fresh_sentence(low, up) == BJ.HOLDS_PARTLY and BJ.fresh_sentence(up, zero_) == BJ.HOLDS_PARTLY
          and lg[0] == {"direct": BJ.DIRECT_ACCOUNTS, "early": BJ.EARLY_USED, "P1": BJ.P1_REACH, "P2": BJ.P2_NOT}
          and lg[1] == {"direct": BJ.BODY_PART, "early": BJ.EARLY_NOT, "P1": BJ.P1_NOT, "P2": BJ.P2_REACH}
          and BJ.logit_sentences(neg, up, up, up)["direct"] == BJ.DIRECT_ACCOUNTS
          and BJ.reach_sentence(up, up) == BJ.REACHES and BJ.reach_sentence(zero_, up) == BJ.REACH_NO and BJ.reach_sentence(neg, up) == BJ.REACH_NO
          and BJ.reach_sentence(low, up) == BJ.REACH_PARTLY and BJ.reach_sentence(up, zero_) == BJ.REACH_PARTLY
          and BJ.rotation_line(rot_P(), "dF_proc", 0.9) == f"{BJ.DIFF_CARRIES}; {BJ.ABOVE_NOMAP}; {BJ.FOLLOWS}"
          and BJ.rotation_line(rot_P(idH=zero_, other=zero_), "dF_Eproc", 0.9) == f"{BJ.DIFF_CARRIES}; {BJ.NOT_ABOVE_NOMAP}; {BJ.NOT_FOLLOWS}"
          and BJ.rotation_line(rot_P(alone=zero_), "dF_proc", 0.9) == BJ.DIFF_NO
          and BJ.rotation_line(rot_P(alone=zero_), "dF_proc", 0.3) == BJ.TRANSPORT_UNREADABLE
          and BJ.rotation_line(rot_P(alone=low), "dF_Eproc", 0.9).startswith(f"{BJ.DIFF_PARTLY}; ")
          and BJ.rotation_line(rot_P(lenient=zero_), "dF_proc", 0.9) == f"{BJ.DIFF_CARRIES}; {BJ.ABOVE_NOMAP}; {BJ.FOLLOWS}; {BJ.RULES_DISAGREE}")
    seen = {}
    hs = [layer.register_forward_hook(lambda m, a_, o, L=L: seen.__setitem__(("body", L), o.detach().clone())) for L, layer in enumerate(T.body(O))]
    hs.append(O.model.norm.register_forward_pre_hook(lambda m, a_: seen.__setitem__("before", a_[0].detach().clone())))
    fadd = torch.randn(len(rows), HD.H_SIZE, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        O(x)
        plain_body = {L: seen[("body", L)] for L in range(16)}
        with BJ.FinalAdd(O, rows, fadd) as fa:
            hs.append(O.model.norm.register_forward_pre_hook(lambda m, a_: seen.__setitem__("after", a_[0].detach().clone())))
            O(x)
        hs.pop().remove()
        with BJ.FinalAdd(O, rows, torch.zeros_like(fadd)):
            zero_final = O(x).logits
        base2 = O(x).logits
    for h_ in hs:
        h_.remove()
    check("diff2 final-norm hook: the final norm's input gains exactly its additions at the deciding rows and nothing elsewhere; no body "
          "layer's output changes; one call per forward; a zero addition leaves the logits bit-equal", fa.calls == 1
          and torch.allclose(seen["after"][0, rows] - seen["before"][0, rows], fadd, atol=1e-5) and torch.equal(seen["after"][0, other], seen["before"][0, other])
          and all(torch.equal(plain_body[L], seen[("body", L)]) for L in range(16)) and torch.equal(zero_final, base2))
    lib2 = boot(tmp / "ident", "diff_core", dev_items())
    J2 = joiner(lib2)
    host2 = type("FakeO", (IdentityBody,), {"MODE": "two"})().eval()
    BJ.as_host(J2, host2)
    J2.diff_maps = {"U": {L: torch.eye(HD.H_SIZE, dtype=torch.float64) for L in range(16)}}
    xi = BJ.strictify([y for y in q_items() if y["task"] in BJ.WORD_TASKS][0], Z)
    ids2 = [J2.otok.bos_token_id] + J2.otok.encode(xi["context"], add_special_tokens=False)
    st2 = {k: J2.start(k, xi, False) for k in ("F", "S")}
    lu = J2.host(ids2, st2, "dF_U", contextlib.nullcontext(), None, len(ids2))[0]
    lp = J2.host(ids2, st2, "P1H", contextlib.nullcontext(), None, len(ids2))[0]
    la0 = J2.host(ids2, st2, "O", contextlib.nullcontext(), None, len(ids2))[0]
    check("diff2 P1H: on a host whose body layers pass the added vectors on unchanged (identity body, plain readout), P1H's logits equal "
          "dF_U's, and both differ from the host alone's", torch.allclose(lu, lp, atol=1e-4) and not torch.allclose(lu, la0, atol=1e-3),
          (float((lu - lp).abs().max()), float((lu - la0).abs().max())))
    Xp = torch.randn(300, HD.H_SIZE, dtype=torch.float64, generator=torch.Generator().manual_seed(8))
    rot2 = torch.linalg.qr(torch.randn(HD.H_SIZE, HD.H_SIZE, generator=torch.Generator().manual_seed(9), dtype=torch.float64))[0]
    Mm = BJ.Moments()
    Mm.add({0: Xp}, {0: Xp @ rot2.T})
    Qp = BJ.proc_maps(Mm)[0]
    check("diff2 dF_proc: `proc_maps` on moments of y = x Rotᵀ (rows) for a non-symmetric rotation gives Q = Rotᵀ in row form (applied Rot)",
          torch.allclose(Qp, rot2.T, atol=1e-8) and not torch.allclose(rot2, rot2.T, atol=1e-2))


def test_job_diff2a(tmp: pathlib.Path):
    """diff_2 run A end to end on the diff fakes: diff_1's stored dF_U rows written with the job's own U map, pair_1's fresh items (4 per
    task in del_word and sub_word, in the published format)."""
    fx = diff_fixture(tmp)
    root, J, lib, main, row = fx["root"], fx["J"], fx["lib"], fx["main"], fx["row"]
    host = lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0])
    BJ.as_host(J, host)
    J.models["main"] = main
    held = I.load_set(root / "questions.jsonl")[8:12]
    BJ.u_map(J, main, host, held, BJ.final_rms(main, held, J.otok))
    rows = []
    for x in fx["word"]:
        sx = BJ.strictify(x, Z)
        r = J.decode(sx, "dF_U")
        rows.append({**row(x, sx, "dF_U", r["generated"]), "tokens": r["tokens"], "stop": r["stop"], "steps": r["steps"], "host": BJ.MAP_HOST})
        J.memo.clear()
    (root / "diff1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "pair1.json").write_text(json.dumps({"steps": {"items": {"ids": fx["fresh"]}}}))
    res, m, dpath = run_diff_job(fx, "diff2a", ["--diff2", "a", "--joins", ",".join(sorted(BJ.DIFF2_A)), "--fresh-per-task", "4", "--fresh-tasks", "2",
                                                "--max-minutes", "80"], {"fresh-from": root / "pair1.json", "diff1-from": root / "diff1.jsonl"})
    st = m["steps"]
    dr = st.get("results", {}).get("diff2", {})
    kg = {k.split()[0] for k in st.get("known_answers", {}).get("gates", {})}
    check("diff2 run A: exits 0 with its marker; main's known answers 1 to 6, the host's 17 and 18, 27 (H alone), 32 (dF_U reproduces "
          "diff_1's stored rows), 33, 34, 36, 37 (P1, P2, P1H, P1H_early with S as both donors add nothing); 8 fresh items with their pairs stored; the "
          "sentences (i) and (ii), the logit account, the per-condition counts; no two decoded rows share a key",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and kg == {"1", "2", "3", "4", "5", "6", "17", "18", "27", "32", "33", "34", "36", "37"} and dr["fresh"]["items"] == 8 and len(dr["fresh"]["pairs"]) == 8
          and dr["sentences"]["fresh"] in (BJ.HOLDS, BJ.HOLDS_NOT, BJ.HOLDS_PARTLY) and dr["sentences"]["logit"]["direct"] in (BJ.DIRECT_ACCOUNTS, BJ.BODY_PART)
          and set(dr["logit_account"]) == {"dF_U", "dF_U_late"} and {"dF_U-P1H", "dF_U_early-P1H_early", "dF_U-P1", "fresh dF_U-other", "P1H-O"} <= set(dr["differences"])
          and dr["dF_U_newest_row_carried_share"] is not None
          and unique_rows(dpath) and "[diff2 logit account]" in res.stdout and "[diff2 per condition]" in res.stdout,
          (dr.get("sentences"), res.stderr[-3000:]))


def test_job_diff2b(tmp: pathlib.Path):
    """diff_2 run B end to end on the diff fakes: dist_1's stored host-alone rows for the two earlier fake hosts written with the job's own
    decodes; the rotation maps at the near host."""
    fx = diff_fixture(tmp)
    root, J, lib, main, row = fx["root"], fx["J"], fx["lib"], fx["main"], fx["row"]
    rows = []
    for name in BJ.DIFF2_HOSTS:
        BJ.as_host(J, lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[name][0]))
        for x in fx["word"]:
            sx = BJ.strictify(x, Z)
            r = J.decode(sx, "O")
            rows.append({**row(x, sx, "O", r["generated"]), "tokens": r["tokens"], "host": name})
    BJ.as_host(J, lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0]))
    idh = []
    for x in fx["word"]:
        sx = BJ.strictify(x, Z)
        r = J.decode(sx, "dF_idH")
        idh.append({**row(x, sx, "dF_idH", r["generated"]), "tokens": r["tokens"], "stop": r["stop"], "host": BJ.MAP_HOST})
        J.memo.clear()
    BJ.as_host(J, main)
    (root / "dist1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "diff1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in idh))
    res, m, dpath = run_diff_job(fx, "diff2b", ["--diff2", "b", "--joins", ",".join(sorted(BJ.DIFF2_B)), "--max-minutes", "80"],
                                 {"dist1-from": root / "dist1.jsonl", "diff1-from": root / "diff1.jsonl"})
    st = m["steps"]
    dr = st.get("results", {}).get("diff2", {})
    kg = {k.split()[0] for k in st.get("known_answers", {}).get("gates", {})}
    check("diff2 run B: exits 0 with its marker; per earlier host 17, 18 and 35 (host alone reproduces dist_1's stored rows), at H 17, 18, "
          "27 and 38 (diff_1's stored dF_idH rows are the items); per host the reach sentence, ρ, token fits and the tensor summary; the two "
          "rotation maps' sentences by diff_1's amended rule with the transport cosine and held-out errors; no two decoded rows share a key",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and kg == {"1", "2", "3", "4", "5", "6", "17", "18", "27", "35", "38"} and len([k for k in st["known_answers"]["gates"] if k.startswith("35 ")]) == 2
          and set(dr["hosts"]) == set(BJ.DIFF2_HOSTS) and all(v["sentence"] in (BJ.REACHES, BJ.REACH_NO, BJ.REACH_PARTLY) for v in dr["hosts"].values())
          and all({"rho", "tokens"} <= set(v["u_map"]) and "by_kind" in v["tensor_summary"] for v in dr["hosts"].values())
          and set(dr["rotation"]["sentences"]) == {"dF_proc", "dF_Eproc"} and {"proc", "Eproc"} <= set(dr["rotation"]["transport_cosine"])
          and len(dr["rotation"]["proc"]) == 16 and unique_rows(dpath) and "[diff2 rotation]" in res.stdout and "[diff2 distance]" in res.stdout,
          (dr.get("rotation", {}).get("sentences"), res.stderr[-3000:]))


# ------------------------------------------------------------------------------------------------ diff_3's tests
def test_diff3(tmp: pathlib.Path):
    """diff_3's pieces: every branch of (m) and (h), the share and its "no share"; on a host whose body passes added vectors on unchanged,
    each replace-form join equals its direct-path control and each dR_l its PR_l; the residual hook adds at layer l's output, at the
    deciding rows only, before layer l + 1 reads it; the residual rotation recovers a known non-symmetric rotation, scale and shift."""
    v = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}      # noqa: E731
    up, zero_, low, neg = v(0.2, 0.1, 0.3), v(0.0, -0.05, 0.05), v(0.08, 0.02, 0.14), v(-0.2, -0.3, -0.1)
    items = [{"id": f"i{k}", "task": "del_word", "gold": "Q"} for k in range(40)]
    mk = lambda flags: {x["id"]: {"correct": bool(f), "generated": "Q" if f else "x"} for x, f in zip(items, flags)}      # noqa: E731
    recs = {"O": mk([0] * 40), "J": mk([1] * 20 + [0] * 20), "C": mk([1] * 10 + [0] * 30), "Z": mk([1] * 2 + [0] * 38)}
    sh, none = BJ.ratio_summary(items, recs, ("C", "O"), ("J", "O")), BJ.ratio_summary(items, {**recs, "J": mk([1] * 1 + [0] * 39)}, ("C", "O"), ("J", "O"))
    below = BJ.ratio_summary(items, recs, ("C", "O"), ("O", "J"))
    check("diff3 sentences: (m) the body takes part above 0, a direct write accounts for it otherwise, the share with its paired interval "
          "and 'no share' when the join's gain holds 0 or lies below 0; (h) carries, partly, does not (mean below 0.052, interval holding 0 or below), the body "
          "or a direct write after a carries or partly and not after a does not, and follows or does not follow the item for a dR arm",
          BJ.m_sentence(up) == BJ.BODY_PART and BJ.m_sentence(zero_) == BJ.DIRECT_ACCOUNTS and BJ.m_sentence(neg) == BJ.DIRECT_ACCOUNTS
          and abs(sh["share"] - 0.5) < 1e-9 and sh["lo"] <= 0.5 <= sh["hi"] and none["share"] is None and below["share"] is None
          and below["denominator"]["hi"] < 0
          and BJ.h_sentence(up, up) == f"carries; {BJ.BODY_PART}" and BJ.h_sentence(up, zero_, up) == f"carries; {BJ.DIRECT_ACCOUNTS}; {BJ.FOLLOWS_PLAIN}"
          and BJ.h_sentence(low, up, zero_) == f"partly; {BJ.BODY_PART}; {BJ.NOT_FOLLOWS_PLAIN}" and BJ.h_sentence(zero_, up) == "does not"
          and BJ.h_sentence(neg, up, up) == f"does not; {BJ.FOLLOWS_PLAIN}" and BJ.h_sentence(v(0.04, 0.01, 0.07), up) == "does not", (sh, none))
    check("diff3 sentence (m), the published comparison on main: proxy tuning on body outputs reaches the join when (deciding − P2) holds 0 "
          "or lies below 0, the join is above it when the interval is above 0",
          BJ.p2_main_sentence(zero_) == BJ.P2M_REACH and BJ.p2_main_sentence(neg) == BJ.P2M_REACH and BJ.p2_main_sentence(up) == BJ.P2M_ABOVE)
    lib = boot(tmp, "diff_core", dev_items())
    J = joiner(lib)
    host = type("FakeO", (IdentityBody,), {"MODE": "two"})().eval()
    BJ.as_host(J, host)
    J.keep_resid = BJ.RESID_LAYERS
    J.diff_maps = {f"rot{l}": {l: torch.eye(HD.H_SIZE, dtype=torch.float64)} for l in BJ.RESID_LAYERS}
    xi = BJ.strictify([y for y in q_items() if y["task"] in BJ.WORD_TASKS][0], Z)
    ids = [J.otok.bos_token_id] + J.otok.encode(xi["context"], add_special_tokens=False)
    st = {k: J.start(k, xi, False) for k in ("F", "S")}
    lg = lambda c: J.host(ids, st, c, contextlib.nullcontext(), None, len(ids))[0]      # noqa: E731
    alone = lg("O")
    pairs = [("deciding", "PD"), ("deciding_early", "PD_early"), ("deciding_late", "PD_late")] + [(f"dR_{l}", f"PR_{l}") for l in BJ.RESID_LAYERS]
    gaps = {a_: float((lg(a_) - lg(b_)).abs().max()) for a_, b_ in pairs}
    check("diff3 direct path: on a host whose body passes added vectors on unchanged (identity body, readout lm_head(norm(h))), each "
          "replace-form join at the deciding rows equals its PD control, and each dR_l its PR_l; the zero variants give the host alone",
          all(g < 1e-4 for g in gaps.values()) and float((lg("deciding") - alone).abs().max()) > 1e-3
          and torch.equal(lg("PD_zero"), alone) and torch.equal(lg("dR_8_zero"), alone), gaps)
    O = lib.model("O")
    rows, add = [len(ids) - 2, len(ids) - 1], torch.randn(2, HD.H_SIZE, generator=torch.Generator().manual_seed(12))
    seen = {}
    hs = [T.body(O)[8].register_forward_hook(lambda m, a_, o: seen.__setitem__("before", o.detach().clone()))]
    with torch.no_grad():
        with BJ.ResidAdd(O, 8, rows, add) as ra:
            hs.append(T.body(O)[8].register_forward_hook(lambda m, a_, o: seen.__setitem__("after", o.detach().clone())))
            hs.append(T.body(O)[9].register_forward_pre_hook(lambda m, a_: seen.__setitem__("next_in", a_[0].detach().clone())))
            O(torch.tensor([ids]))
    for h_ in hs:
        h_.remove()
    other = [r for r in range(len(ids)) if r not in rows]
    check("diff3 residual hook: layer 8's output gains exactly its additions at the deciding rows, other rows unchanged, one call per "
          "forward, and layer 9 reads the changed output", ra.calls == 1 and torch.allclose(seen["after"][0, rows] - seen["before"][0, rows], add, atol=1e-5)
          and torch.equal(seen["after"][0, other], seen["before"][0, other]) and torch.equal(seen["next_in"], seen["after"]))
    gen = torch.Generator().manual_seed(13)
    X = torch.randn(400, HD.H_SIZE, dtype=torch.float64, generator=gen) + 3.0
    rot = torch.linalg.qr(torch.randn(HD.H_SIZE, HD.H_SIZE, dtype=torch.float64, generator=gen))[0]
    mu = torch.randn(HD.H_SIZE, dtype=torch.float64, generator=gen)
    Mr = BJ.Moments()
    Mr.add({5: X}, {5: 1.6 * (X - X.mean(0)) @ rot.T + mu})
    R, A = BJ.resid_rotation(Mr, 5)
    check("diff3 residual rotation: for rows y = 1.6 (x − μ_x) Rotᵀ + μ (non-symmetric Rot, centered), `resid_rotation` gives R = 1.6 Rotᵀ "
          "in row form (applied 1.6 Rot) and an affine map with zero held-in error", torch.allclose(R, 1.6 * rot.T, atol=1e-8)
          and BJ.map_error(A, Mr, 5) < 1e-8 and not torch.allclose(rot, rot.T, atol=1e-2))


def test_job_diff3m(tmp: pathlib.Path):
    """diff_3 run M end to end on the diff fakes: join_4's stored deciding, deciding_early and deciding_late rows written with the job's
    own decodes on main."""
    fx = diff_fixture(tmp)
    root, J, row = fx["root"], fx["J"], fx["row"]
    rows = []
    for x in fx["word"]:
        sx = BJ.strictify(x, Z)
        for c in ("deciding", "deciding_early", "deciding_late"):
            r = J.decode(sx, c)
            rows.append({**row(x, sx, c, r["generated"]), "tokens": r["tokens"], "stop": r["stop"]})
            J.memo.clear()
    (root / "join4.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res, m, dpath = run_diff_job(fx, "diff3m", ["--diff3", "m", "--joins", ",".join(sorted(BJ.DIFF3_M)), "--max-minutes", "80"],
                                 {"join4-from": root / "join4.jsonl"}, drop=("alone-from", "questions"))
    st = m["steps"]
    dr = st.get("results", {}).get("diff3", {})
    kg = collections.Counter(k.split()[0] for k in st.get("known_answers", {}).get("gates", {}))
    check("diff3 run M: exits 0 with its marker; main's known answers 1 to 6, 13 and 14 (the row-set identities), 24 (main alone), 40 for each join (join_4's stored texts) "
          "and 41 for each control (main's own writes add nothing), 44 (P2 with S as both donors); a sentence and a share per layer set, "
          "texts equal counted; the P2 sentence, deciding − P2 and P2's counts; per-condition "
          "counts; no two decoded rows share a key", res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and set(kg) == {"1", "2", "3", "4", "5", "6", "13", "14", "24", "40", "41", "44"} and kg["40"] == 3 and kg["41"] == 3
          and dr["p2"]["sentence"] in (BJ.P2M_REACH, BJ.P2M_ABOVE) and "deciding-P2" in dr["differences"] and "P2" in dr["counts"]
          and "[diff3 M] P2:" in res.stdout
          and all(v["sentence"] in (BJ.BODY_PART, BJ.DIRECT_ACCOUNTS) and "texts_equal_join_control" in v for v in dr["sentences"].values())
          and set(dr["sentences"]) == {"deciding", "deciding_early", "deciding_late"} and unique_rows(dpath) and "[diff3 M]" in res.stdout,
          (dr.get("sentences"), res.stderr[-3000:]))


def test_job_diff3h(tmp: pathlib.Path):
    """diff_3 run H end to end on the diff fakes: diff_2b's stored dF_proc rows at the near host written with the job's own maps; the
    three residual layers."""
    fx = diff_fixture(tmp)
    root, J, lib, main, row = fx["root"], fx["J"], fx["lib"], fx["main"], fx["row"]
    host = lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0])
    BJ.as_host(J, host)
    qs = I.load_set(root / "questions.jsonl")
    fit = qs[:8] + BJ.dev_prompts({x["id"]: x for x in dev_items()}, fx["items"], 4)
    train = BJ.map_moments(main, host, fit + qs[8:12], J.otok, len(fit), BJ.landed_outputs, "main")[0]
    J.diff_maps = {"proc": BJ.proc_maps(train)}
    rows = []
    for x in fx["word"]:
        sx = BJ.strictify(x, Z)
        r = J.decode(sx, "dF_proc")
        rows.append({**row(x, sx, "dF_proc", r["generated"]), "tokens": r["tokens"], "stop": r["stop"], "host": BJ.MAP_HOST})
        J.memo.clear()
    BJ.as_host(J, main)
    (root / "diff2b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    joins = sorted(BJ.DIFF3_H_BASE | {f"{k}_{l}{e}" for l in BJ.RESID_LAYERS for k, e in (("dR", ""), ("PR", ""), ("dR", "_other"))})
    res, m, dpath = run_diff_job(fx, "diff3h", ["--diff3", "h", "--joins", ",".join(joins), "--max-minutes", "80"], {"diff2b-from": root / "diff2b.jsonl"})
    st = m["steps"]
    dr = st.get("results", {}).get("diff3", {})
    kg = collections.Counter(k.split()[0] for k in st.get("known_answers", {}).get("gates", {}))
    check("diff3 run H: exits 0 with its marker; main's known answers 1 to 6, the host's 17 and 18, 27 (H alone), 42 (dF_proc reproduces "
          "diff_2b's stored rows) and 43 for each of the eight controls and dR arms with S as both donors; sentence (h) for dF_proc, "
          "dF_proc_early and the three dR arms; per layer the rotation's held-out errors and transport cosine; no two rows share a key",
          res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and set(kg) == {"1", "2", "3", "4", "5", "6", "17", "18", "27", "42", "43"} and kg["43"] == 8
          and set(dr["sentences"]) == {"dF_proc", "dF_proc_early", "dR_5", "dR_8", "dR_11"} and set(dr["rotations"]) == {"5", "8", "11"}
          and all({"heldout_error", "mean_predictor", "shuffled", "transport_cosine"} <= set(v) for v in dr["rotations"].values())
          and unique_rows(dpath) and "[diff3 H]" in res.stdout, (dr.get("sentences"), res.stderr[-3000:]))


# ------------------------------------------------------------------------------------------------ diff_4's tests
def test_diff4(tmp: pathlib.Path):
    """diff_4's sentences on every branch; the transport statistic's fix: a one-layer map (diff_3 run H's residual rotations) gives its
    layer's cosine, where the old mean over layers 0 to len(MA) − 1 gave 0.0, and a 16-layer map's mean is unchanged."""
    v = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}      # noqa: E731
    up, zero_, low, edge = v(0.2, 0.1, 0.3), v(0.0, -0.05, 0.05), v(0.03, 0.01, 0.05), v(BJ.FRESH_LINE, 0.01, 0.1)
    s1, s2, s3 = BJ.d4_sentences(up, up, up), BJ.d4_sentences(edge, zero_, up), BJ.d4_sentences(low, up, zero_)
    s4 = BJ.d4_sentences(zero_, up, up)
    check("diff4 sentences: holds (interval above 0, mean at least 0.059, 0.059 itself included), partly (interval above 0, mean under "
          "0.059), does not hold (interval holds 0); the body from dR_11 − PR_11, the item from dR_11 − dR_11_other; the joined line only "
          "when all three are positive, else the three sentences", s1["joined"] == BJ.D4_CROSSES and s2["fresh"] == BJ.D4_HOLDS
          and s2["body"] == BJ.D4_BODY_NOT and s2["joined"] == f"{BJ.D4_HOLDS}; {BJ.D4_BODY_NOT}; {BJ.FOLLOWS_PLAIN}"
          and s3["fresh"] == BJ.D4_PARTLY and s3["item"] == BJ.NOT_FOLLOWS_PLAIN and s4["fresh"] == BJ.D4_NOT and s4["joined"] != BJ.D4_CROSSES,
          (s1, s2, s3, s4))
    gen = torch.Generator().manual_seed(21)
    dec = [{"task": t, "id": f"{t}{k}"} for t in ("del_word", "sub_word") for k in range(6)]
    X = torch.randn(len(dec), 8, dtype=torch.float64, generator=gen)
    Y = X @ torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64, generator=gen))[0] + 0.05 * torch.randn(len(dec), 8, dtype=torch.float64, generator=gen)
    Rr = torch.linalg.lstsq(X, Y).solution
    one = BJ.transport(dec, {11: X}, {11: Y}, {"rot11": {11: Rr}}, ("rot11",))
    per11 = one["per_layer"]["rot11"][0]["cosine"]
    many = BJ.transport(dec, {L: X for L in range(16)}, {L: Y for L in range(16)}, {"rot11": {L: Rr for L in range(16)}}, ("rot11",))
    check("diff4 transport fix: a map at layer 11 alone reads its layer-11 cosine (near 1 for a rotation plus noise; it read 0.0 before the "
          "fix) and the identity's beside; a map at all 16 layers reads the mean of its 16 per-layer cosines, as before",
          abs(one["transport_cosine"]["rot11"] - per11) < 1e-12 and per11 > 0.9 and one["transport_cosine"]["identity"] != 0.0
          and abs(many["transport_cosine"]["rot11"] - float(np.mean([r["cosine"] for r in many["per_layer"]["rot11"]]))) < 1e-12, (one["transport_cosine"], per11))


def run_h_outputs(fx: dict) -> tuple:
    """diff_3 run H on the diff fakes (as `test_job_diff3h`), whose decodes and metrics diff_4 reads."""
    root, J, lib, main, row = fx["root"], fx["J"], fx["lib"], fx["main"], fx["row"]
    host = lib.core.models.load("token_1b", revision=BJ.HOST_REVISIONS[BJ.MAP_HOST][0])
    BJ.as_host(J, host)
    qs = I.load_set(root / "questions.jsonl")
    fit = qs[:8] + BJ.dev_prompts({x["id"]: x for x in dev_items()}, fx["items"], 4)
    J.diff_maps = {"proc": BJ.proc_maps(BJ.map_moments(main, host, fit + qs[8:12], J.otok, len(fit), BJ.landed_outputs, "main")[0])}
    rows = []
    for x in fx["word"]:
        sx = BJ.strictify(x, Z)
        r = J.decode(sx, "dF_proc")
        rows.append({**row(x, sx, "dF_proc", r["generated"]), "tokens": r["tokens"], "stop": r["stop"], "host": BJ.MAP_HOST})
        J.memo.clear()
    BJ.as_host(J, main)
    (root / "diff2b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    joins = sorted(BJ.DIFF3_H_BASE | {f"{k}_{l}{e}" for l in BJ.RESID_LAYERS for k, e in (("dR", ""), ("PR", ""), ("dR", "_other"))})
    res, m, dpath = run_diff_job(fx, "diff3h", ["--diff3", "h", "--joins", ",".join(joins), "--max-minutes", "80"], {"diff2b-from": root / "diff2b.jsonl"})
    assert res.returncode == 0, res.stderr[-3000:]
    return dpath, root / "job_diff3h" / "out" / "metrics.json"


def test_job_diff4(tmp: pathlib.Path):
    """diff_4 end to end on the diff fakes: run H's outputs from the job itself, pair_1's fresh items (4 per task in del_word and sub_word),
    diff_2a's pairs drawn by join_3's rule inside the set; then the registered failing input of known answer 45."""
    fx = diff_fixture(tmp)
    root = fx["root"]
    d3, m3path = run_h_outputs(fx)
    (root / "pair1.json").write_text(json.dumps({"steps": {"items": {"ids": fx["fresh"]}}}))
    pub = {x["id"]: x for x in I.load_set(root / "published4.jsonl")}
    pairs = BJ.pick_others([pub[i] for i in fx["fresh"]], {}, pub, Z.YES_NO)
    (root / "diff2a_metrics.json").write_text(json.dumps({"steps": {"diff2_setup": {"fresh_pairs": pairs}}}))
    args = ["--diff4", "--joins", "PR_11,dR_11,dR_11_other", "--fresh-per-task", "4", "--fresh-tasks", "2", "--max-minutes", "80"]
    extra = {"fresh-from": root / "pair1.json", "diff3h-from": d3, "diff3h-metrics": m3path, "diff2a-metrics": root / "diff2a_metrics.json"}
    res, m, dpath = run_diff_job(fx, "diff4", args, extra, drop=("alone-from",))
    st = m["steps"]
    dr = st.get("results", {}).get("diff4", {})
    kg = {k.split()[0] for k in st.get("known_answers", {}).get("gates", {})}
    rows = [json.loads(z) for z in dpath.read_text().splitlines()] if dpath.exists() else []
    n_word = len(fx["word"])
    want = {("200", "dR_11_other"): n_word, **{("fresh", c): 8 for c in ("O", "dR_11", "PR_11", "dR_11_other")},
            **{("200", f"{c}_reproduced"): sum(min(BJ.DIFF_KA_PER_TASK, n) for n in collections.Counter(x["task"] for x in fx["word"]).values())
               for c in ("O", "dR_11", "PR_11")}}
    got = collections.Counter((z.get("set"), z["condition"]) for z in rows)
    check("diff4 job: exits 0 with its marker; main's known answers 1 to 6, the host's 17 and 18, 45 (the layer-11 rotation's held-out error "
          "equals run H's), 46 to 48 (H alone, dR_11, PR_11 reproduce run H's stored rows), 49 (the fresh pairs equal diff_2a's); the four "
          "sentences; the transport cosine read from its layer-11 record (the fakes' last rows are equal across items, so no pair counts and "
          "it reads 0.0 with 0 pairs; test_diff4 checks the statistic itself); rows per item with their set labels: dR_11_other on the 200, the four conditions on "
          "the 8 fresh items; no two rows share a key", res.returncode == 0 and "BYTEGRAFT_JOIN_OK" in res.stdout and not gates(m)
          and kg == {"1", "2", "3", "4", "5", "6", "17", "18", "45", "46", "47", "48", "49"} and dr["sentences"]["strict"]["fresh"] in (BJ.D4_HOLDS, BJ.D4_NOT, BJ.D4_PARTLY)
          and [r["layer"] for r in dr["rotation"]["per_layer"]["rot11"]] == [11]
          and dr["rotation"]["transport_cosine"] == (dr["rotation"]["per_layer"]["rot11"][0]["cosine"] or 0.0) and dict(got) == want and unique_rows(dpath) and "[diff4]" in res.stdout
          and "[diff4 per condition] fresh dR_11" in res.stdout, (dr.get("sentences"), dict(got), want, res.stderr[-3000:]))
    bad = json.loads(m3path.read_text())
    bad["steps"]["results"]["diff3"]["rotations"]["11"]["heldout_error"] *= 1.001
    (root / "diff3h_metrics_bad.json").write_text(json.dumps(bad))
    res2, m2, _ = run_diff_job(fx, "diff4_bad", args, {**extra, "diff3h-metrics": root / "diff3h_metrics_bad.json"}, drop=("alone-from",))
    check("diff4 registered input: a stored held-out error 0.1% off run H's stops the job at known answer 45",
          res2.returncode != 0 and m2["status"] == "stopped: known answer 45", m2["status"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    a = ap.parse_args()
    tmp = DRY.start("bytegraft_dryrun_join", a.out)
    torch.set_num_threads(4)
    test_helpers()
    test_draws()
    print(f"test_helpers: {COUNT['checks']}", flush=True)
    for fn in (test_join, test_job, test_match, test_job2, test_controls, test_job3, test_localize, test_job4, test_pair, test_job_pair,
               test_dist, test_job_dist, test_srows, test_job_srows, test_map, test_job_map, test_job_map_mark, test_diff, test_job_diff,
               test_diff2, test_job_diff2a, test_job_diff2b, test_diff3, test_job_diff3m, test_job_diff3h, test_diff4, test_job_diff4):
        before = COUNT["checks"]
        (tmp / fn.__name__).mkdir()
        fn(tmp / fn.__name__)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    print(f"checks: {COUNT['checks']}")
    DRY.done(tmp)
    print("BYTEGRAFT_DRYRUN_JOIN_OK")


if __name__ == "__main__":
    main()
