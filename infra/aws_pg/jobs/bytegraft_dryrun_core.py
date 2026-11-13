"""BYTEGRAFT core dry run, test ladder T0 (studies/bytegraft/ENGINEERING.md). No weights, no GPU, no network, tiny tensors only.

    PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_core --out <dir> [--sources <dir>]

Every pure-logic test and every registered failing input of SPEC.md §3.2, §3.3, §3.4, §3.6, §4.2, §5.2, §7, §9.2 and §10 that core owns. A
broken instrument must show what it outputs when broken, so each stop has a negative control: the same run with the stop rule removed
hits the assert the rule exists to avoid.

`FakeBolmo` mimics `BolmoForCausalLM.generate` closely enough to exercise the stops. The stopping list gets folded ids, starting from the
second-last prompt id. The first step is forced to the last prompt id. Criteria are deep-copied. MaxLengthCriteria sees the short list.
Id 3 hits the assert of `modeling_bolmo.py:1349` and id 2 the one of `tokenization_bolmo.py:235`. The cache stays prepared after
generate. `train()` asserts S % 64 == 0, the last S mod 16 positions have no gradient through the cell in `eval()`, and unequal patch
counts in a batch move the logits. These are the contract as read from text. What the real model does is J0b's to settle.

`--sources` names a folder of the pinned word lists (unigram_freq.csv, words_alpha.txt, train_words.txt, train_rand_words.txt,
train_sentences.txt, cute_data/*.tsv), and adds the pool counts and the published label rules. Prints BYTEGRAFT_DRYRUN_CORE_OK.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib
import json
import math
import os
import pathlib
import random
import re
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
from safetensors.numpy import save_file

from infra.aws_pg.jobs import bytegraft_env as E
from infra.aws_pg.jobs import bytegraft_ids as J
from infra.pg import bytegraft_board as W
from infra.pg import bytegraft_fit as B
from infra.pg import bytegraft_items as I
from infra.pg import bytegraft_models as M
from infra.pg import bytegraft_score as Z

H_SIZE, I_SIZE = 8, 16
N_BODY_LAYERS, N_DECODER_LAYERS = 16, 4
SPECIAL_CLASSES = [0, 1, 2, 3, 260, 261, 262, 263]
COUNT = {"checks": 0}
STATS: dict = {}            # numbers a check reports beside its outcome
GOLDEN = [  # published rows of `leukas/cute` at offset 300: task, inputs, sha256 prefix of the prompt, answer
    ('spell', ('white',), '3bad2d90a61b0339', 'w h i t e'),
    ('spell_inverse', ('w h i t e',), '96ab0166f38f1855', 'white'),
    ('contains_char', ('v', 'white'), '57d4e426aee8a9e9', 'No'),
    ('ins_char', ('s', 'i', 'white'), '1d538e5b0d438089', 'whiste'),
    ('del_char', ('h', 'white'), '19ec3590db86dc0a', 'wite'),
    ('sub_char', ('h', 'h', 'white'), '17319e2eed0e840a', 'white'),
    ('swap_char', ('h', 'd', 'children'), '8cd3ecf0990e235e', 'cdilhren'),
    ('contains_word', ('first', 'She was very brave and put her toe in first!'), '4e1c444725ba11dc', 'Yes'),
    ('ins_word', ('knowledge', 'and', 'She was very brave and put her toe in first!'), '60d3ea20efd08872',
     'She was very brave and knowledge put her toe in first!'),
    ('del_word', ('very', 'She was very brave and put her toe in first!'), '79892cf8c011a9bc', 'She was brave and put her toe in first!'),
    ('sub_word', ('and', 'dog', 'She was very brave and put her toe in first!'), 'e6c625d3da232282',
     'She was very brave dog put her toe in first!'),
    ('swap_word', ('was', 'first', 'She was very brave and put her toe in first!'), '6139e2e119a0f4ba',
     'She first very brave and put her toe in was!'),
]


def check(name: str, ok, detail=""):
    assert ok, f"FAILED {name} {detail}"
    COUNT["checks"] += 1


def raises(name: str, exc, fn, code: str | None = None):
    try:
        fn()
    except exc as e:
        check(name, code is None or e.code == code, f"code {getattr(e, 'code', None)}, wanted {code}")
        return
    raise AssertionError(f"FAILED {name}: nothing raised")


# ------------------------------------------------------------------------------------------------ the fake Bolmo
class FakeTok:
    """Bolmo's id rule and `expand_byte_ids` contract. `<eos>`, id 2, has no row in the byte trie."""
    bos_token_id, eos_token_id, pad_token_id, bpe_token_end_id, offset = 1, 1, 0, 3, 4

    def encode(self, text, add_special_tokens=False):
        return [b + 4 for b in text.encode("utf-8")]

    def expand_byte_ids(self, byte_ids, n_last=None):
        out = []
        for i, b in enumerate(byte_ids):
            if n_last is not None and i < len(byte_ids) - n_last:
                continue
            if b >= 260:
                b -= 260
            assert b != 2, "tokenization_bolmo.py:235"
            out.append(b)
        return out


class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(H_SIZE))

    def forward(self, x):
        return x * self.weight


class BodyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(H_SIZE, H_SIZE, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(H_SIZE, I_SIZE, bias=False)
        self.mlp.up_proj = nn.Linear(H_SIZE, I_SIZE, bias=False)
        self.mlp.down_proj = nn.Linear(I_SIZE, H_SIZE, bias=False)

    def forward(self, h):
        return h + 0.1 * self.self_attn.o_proj(h) + 0.1 * self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.xlstm = nn.Module()
        self.xlstm.v = nn.Linear(H_SIZE, H_SIZE, bias=False)


class Cached(nn.Module):
    def prepare_inference_cache(self, batch_size):
        self.has_cache = True

    def free_inference_cache(self):
        self.has_cache = False


class Encoder(Cached):
    def __init__(self):
        super().__init__()
        self.has_cache = False
        self.byte_embedding = nn.Embedding(520, H_SIZE)
        self.boundary_predictor_module = nn.Module()
        self.boundary_predictor_module.q_proj_layer = nn.Linear(H_SIZE, H_SIZE, bias=False)
        self.boundary_predictor_module.k_proj_layer = nn.Linear(H_SIZE, H_SIZE, bias=False)


class Decoder(Cached):
    def __init__(self):
        super().__init__()
        self.has_cache = False
        self.in_projection = nn.Linear(H_SIZE, H_SIZE)
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(N_DECODER_LAYERS))


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_encoder, self.local_decoder = Encoder(), Decoder()
        self.layers = nn.ModuleList(BodyLayer() for _ in range(N_BODY_LAYERS))
        self.norm = Gain()
        self.tokenizer = FakeTok()

    def running(self, ids):
        e = self.local_encoder.byte_embedding(ids)
        steps = torch.arange(1, ids.shape[1] + 1, device=ids.device).view(1, -1, 1)
        return e, e.cumsum(1) / steps

    def prefill_boundary_prediction_forward(self, ids, expanded_input_ids=None):
        assert expanded_input_ids is not None and expanded_input_ids.shape == ids.shape, "generate passes expanded ids"
        if self.training:
            assert ids.shape[1] % 64 == 0, "fw.py:43"
        _, run = self.running(ids)
        pred = self.local_encoder.boundary_predictor_module
        z = (pred.q_proj_layer(run[:, :-1]) * pred.k_proj_layer(run[:, 1:])).sum(-1) < 0
        z = torch.cat([z, torch.zeros_like(z[:, :1])], dim=1)
        z[:, 0] = True
        return z


class FakeBolmo(nn.Module):
    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = Inner()
        self.lm_head = nn.Linear(H_SIZE, 520, bias=False)
        with torch.no_grad():
            self.lm_head.weight[SPECIAL_CLASSES] = -1.0  # hidden states are positive, so the default output is bytes, not stops
        self.script = None
        self.shift = 1.0
        self.tok = self.model.tokenizer
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def hidden(self, ids, mask):
        inner, T = self.model, ids.shape[1]
        e, run = inner.running(ids)
        cell = sum(layer.xlstm.v(run) for layer in inner.local_decoder.layers) / N_DECODER_LAYERS
        tail = T % 16
        if not self.training and tail:
            cell = torch.cat([cell[:, :-tail], cell[:, -tail:].detach()], dim=1)
        h = e + cell + 0.1 * mask.float().unsqueeze(-1)
        for layer in inner.layers:
            h = layer(h)
        return inner.norm(F.softplus(inner.local_decoder.in_projection(h)))

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        assert not self.model.local_encoder.has_cache, "a plain forward with the inference cache still prepared"
        if self.training:
            assert input_ids.shape[1] % 64 == 0, "fw.py:43"
        if boundary_mask is None:
            expanded = torch.tensor([self.tok.expand_byte_ids(r) for r in input_ids.tolist()])
            boundary_mask = self.model.prefill_boundary_prediction_forward(input_ids, expanded_input_ids=expanded)
        counts = boundary_mask.sum(1)
        shift = self.shift * (counts.max() - counts).float().view(-1, 1, 1)  # in place of the patches that unequal counts shift (`modeling_bolmo.py:1107-1111`)
        return SimpleNamespace(logits=self.lm_head(self.hidden(input_ids, boundary_mask) + shift))

    def step_logits(self, prompt: list, folded: list, step: int):
        if self.script is not None:
            seq = self.script[tuple(prompt)]
            k = seq[step - 1] if 0 < step <= len(seq) else Z.OFFSET + ord("x")
            s = torch.full((1, 520), -20.0)
            s[0, k] = 20.0
            return s
        ids = torch.tensor([prompt[:-2] + folded])
        return self.lm_head(self.hidden(ids, torch.zeros_like(ids, dtype=torch.bool)))[:, -1]

    def _get_logits_processor(self, logits_processor=None, **kw):
        """As Bolmo's `generate` builds its list (`modeling_bolmo.py:1313-1320`) with do_sample False and a config of bos, eos and pad
        only: the caller's processors, nothing added."""
        return list(logits_processor)

    @torch.no_grad()
    def generate(self, inputs, logits_processor=None, stopping_criteria=None, max_new_tokens=None, do_sample=False):
        assert inputs.shape[0] == 1 and do_sample is False, "the dry run reads batch 1 greedy"
        logits_processor = self._get_logits_processor(logits_processor=logits_processor)
        enc, dec = self.model.local_encoder, self.model.local_decoder
        enc.free_inference_cache()
        dec.free_inference_cache()
        prompt = inputs[0].tolist()
        rolled = prompt[:-1]
        criteria = list(copy.deepcopy(stopping_criteria))
        max_length = len(rolled) + max_new_tokens
        enc.prepare_inference_cache(1)
        dec.prepare_inference_cache(1)
        folded, generated, forced, step = [rolled[-1]], list(rolled), prompt[-1], 0
        self.classes = generated        # raw classes so far, boundary forms kept: `ParseBolmo` builds its parse from them
        while True:
            if step > 0:
                assert folded[-1] != 3 and folded[-1] < 260, "modeling_bolmo.py:1349"
                self.tok.expand_byte_ids(generated, n_last=1)
            logits = self.step_logits(prompt, folded, step).clone()
            if step == 0:
                no_boundary, boundary = float(logits[0, forced]), float(logits[0, forced + 260])
                logits[0, :] = -100_000
                logits[0, forced], logits[0, forced + 260] = no_boundary, boundary
            for processor in logits_processor:
                logits = processor(None, logits)
            k = int(logits.argmax(-1))
            folded.append(k - 260 if k >= 260 else k)
            generated.append(k)
            step += 1
            ids = torch.tensor([folded], dtype=torch.long)
            stop = len(folded) >= max_length or folded[-1] == 1 or k == 261
            if stop or any(bool(c(ids, None).item()) for c in criteria):
                break
        return torch.tensor([prompt[:-2] + folded], dtype=torch.long)


class ParseBolmo(FakeBolmo):
    """A fake whose `generate` and forward agree, so the teacher-forced scorer has a known answer. Row t reads, in place of the body
    output, the byte at the last boundary at or before t (`_depool`: the patch output at cumsum(z)_t − 1), so a wrong boundary moves
    the rows after it, as on the real model. Its `generate` builds the parse as Bolmo's does: the predictor up to C-2, the forced
    step's class for the last prompt byte, the argmax class's bit for each generated byte. The head writes printable ASCII only, so
    its output can be a gold."""

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        with torch.no_grad():
            for k in range(Z.VOCAB):
                if not 32 <= k % Z.BOUNDARY - Z.OFFSET < 127:
                    self.lm_head.weight[k] = -1.0

    def hidden(self, ids, mask):
        inner = self.model
        e, _ = inner.running(ids)
        pos = torch.arange(ids.shape[1]).view(1, -1).expand_as(mask)
        last = torch.cummax(torch.where(mask, pos, torch.zeros_like(pos)), dim=1).values
        h = e + e.gather(1, last.unsqueeze(-1).expand_as(e))
        for layer in inner.layers:
            h = layer(h)
        return inner.norm(F.softplus(inner.local_decoder.in_projection(h)))

    def step_logits(self, prompt: list, folded: list, step: int):
        x = torch.tensor([prompt])
        pre = self.model.prefill_boundary_prediction_forward(x, expanded_input_ids=x)[0, :len(prompt) - 1]
        bits = torch.tensor([k >= Z.BOUNDARY for k in self.classes[len(prompt) - 1:]], dtype=torch.bool)
        ids = torch.tensor([prompt[:-2] + folded])
        return self.lm_head(self.hidden(ids, torch.cat([pre, bits]).view(1, -1)))[:, -1]


class Misparse(ParseBolmo):
    """A registered failing input of the teacher-forced scorer: every teacher-forced forward sees the parse `distort` makes of the
    one the scorer built. `distort(mask, C)` returns the mask."""

    def __init__(self, seed: int, C: int, distort):
        super().__init__(seed)
        self.C, self.distort = C, distort

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        return super().forward(input_ids, boundary_mask=self.distort(boundary_mask.clone(), self.C), use_cache=use_cache)


def last_false(mask, C):
    """The old rule: the last prompt byte never ends a patch."""
    mask[0, C - 1] = False
    return mask


def one_early(mask, C):
    """The old "same" rule: row t's bit lands on z_t, one position early, and row C-1's on its own input."""
    mask[0, C - 1:-1] = mask[0, C:].clone()
    return mask


I_SKILL, SKILL_LAYER, SKILL_NEURONS, SKILL_BYTE = 64, 9, (5, 40), "Q"


class SkillBody(BodyLayer):
    """A body layer with I_SKILL neurons, so a top-20 read has neurons to leave out."""

    def __init__(self):
        super().__init__()
        self.mlp.gate_proj = nn.Linear(H_SIZE, I_SKILL, bias=False)
        self.mlp.up_proj = nn.Linear(H_SIZE, I_SKILL, bias=False)
        self.mlp.down_proj = nn.Linear(I_SKILL, H_SIZE, bias=False)


class SkillBolmo(ParseBolmo):
    """The per-item instruments' known answer: a fake whose skill sits in known neurons. Forward and `generate` agree (ParseBolmo).
    Every byte's embedding holds 1 at coordinate 0 and -3 at coordinate 7; attention writes nothing, the other neurons are small.
    Neurons SKILL_NEURONS of body layer SKILL_LAYER write +1.1 per unit of activation to coordinate 7, in S and in F alike, and
    the head reads coordinate 7 into SKILL_BYTE. F differs from S only in their gate and up rows: in F they read coordinate 0 (an
    activation of about 36 on every row), in S they are zero (activation 0). So F answers SKILL_BYTE on every prompt and S does
    not, the residual streams part at SKILL_LAYER, and patching or copying those two neurons from F into S gives S the answer."""

    def __init__(self, skill: bool):
        super().__init__(3)
        torch.manual_seed(4)
        self.model.layers = nn.ModuleList(SkillBody() for _ in range(N_BODY_LAYERS))
        with torch.no_grad():
            emb = self.model.local_encoder.byte_embedding.weight
            emb[:, 0], emb[:, 7] = 1.0, -3.0
            for layer in self.model.layers:
                layer.self_attn.o_proj.weight.zero_()
                for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                    lin.weight.mul_(0.3)
            self.model.local_decoder.in_projection.weight.copy_(torch.eye(H_SIZE))
            self.model.local_decoder.in_projection.bias.zero_()
            mlp = self.model.layers[SKILL_LAYER].mlp
            for n in SKILL_NEURONS:
                mlp.down_proj.weight[:, n] = 0.0
                mlp.down_proj.weight[7, n] = 1.1
                row = torch.zeros(H_SIZE)
                row[0] = 3.0 if skill else 0.0
                mlp.gate_proj.weight[n], mlp.up_proj.weight[n] = row, row
            q = ord(SKILL_BYTE) + Z.OFFSET
            self.lm_head.weight[q, 7] = self.lm_head.weight[q + Z.BOUNDARY, 7] = 3.0
        self.eval()


class PooledSkillBolmo(SkillBolmo):
    """`SkillBolmo` whose body runs on pooled rows, as Bolmo's does (review of 2026-11-08, U4; `modeling_bolmo.py:680-692, 856`): one
    body row per patch, the encoder state at the patch's boundary byte, in order (taken twice, as `ParseBolmo` reads e + e at a
    boundary byte, so the skill neurons' activations stay those of `SkillBolmo`), and byte t reads patch row cumsum(z)_t − 1. So the
    patch branch of `_row` and of `_row_positions` is the one that runs, and the row that decides is the patch that ends at the last
    boundary at or before C-1. Attention writes nothing here, so a patch row reaches only the bytes that read it."""

    def hidden(self, ids, mask):
        inner = self.model
        e, _ = inner.running(ids)
        h = 2 * e[:, mask[0].nonzero().squeeze(1)]
        for layer in inner.layers:
            h = layer(h)
        h = h[:, mask[0].long().cumsum(0) - 1]
        return inner.norm(F.softplus(inner.local_decoder.in_projection(h)))


class LateSkillBolmo(SkillBolmo):
    """C51's known answer: a fake whose skill acts from the second answer byte on. Prompts hold no space, no 'A' and no 'Q', and end in
    ':'. Byte ':' carries 3 at coordinate 5, which the head reads into FIRST, so at the row of the last prompt byte both models write
    FIRST. FIRST and SKILL_BYTE carry 1 at coordinate 6, which F's skill neurons read (gate and up rows 9.0 there; S's are zero), so in F
    the skill fires at the rows whose input is FIRST or Q and the head writes Q. The gold FIRST + "QQ" is then F's answer, and S writes
    FIRST right and its second byte wrong: S's first error is at 1, with FIRST " " the first byte that is not a space (C49's byte too), with
    FIRST "A" one byte later than C49's."""
    FIRST = " "

    def __init__(self, skill: bool):
        super().__init__(skill)
        with torch.no_grad():
            emb = self.model.local_encoder.byte_embedding.weight
            emb[:, 5], emb[:, 6] = 0.0, 0.0
            emb[ord(":") + Z.OFFSET, 5] = 3.0
            for b in (self.FIRST, SKILL_BYTE):
                emb[ord(b) + Z.OFFSET, 6] = 1.0
            first = ord(self.FIRST) + Z.OFFSET
            self.lm_head.weight[first, 5] = self.lm_head.weight[first + Z.BOUNDARY, 5] = 3.0
            mlp = self.model.layers[SKILL_LAYER].mlp
            for n in SKILL_NEURONS:
                row = torch.zeros(H_SIZE)
                row[6] = 9.0 if skill else 0.0
                mlp.gate_proj.weight[n], mlp.up_proj.weight[n] = row, row
        self.eval()


class LateSkillABolmo(LateSkillBolmo):
    FIRST = "A"


class TableBolmo(ParseBolmo):
    """The forced first divergence read's known answer (O10; adoptions B2, B3): row t's 520 logits depend only on the byte it reads,
    from TABLE (byte to [(class, logit)], every other class at -20; a byte not in TABLE leads to 'x'), so the forward and `generate`
    agree byte for byte and the boundary bits change nothing. With gold "aZc" S writes "abx" (one wrong byte); with gold "aZcYe" it
    errs at bytes 1 and 3. At the row that reads 'c' the gold byte Y's two classes stand at 10 each and d's at 10.5 and -20: the argmax
    over 520 classes is d, the folded argmax Y."""
    TABLE = {":": [("a", 20.0, 19.0)], "a": [("b", 20.0, 19.0)], "Z": [("c", 20.0, 19.0)], "Y": [("e", 20.0, 19.0)],
             "c": [("Y", 10.0, 10.0), ("d", 10.5, -20.0)]}

    def __init__(self, skill: bool):
        super().__init__(5)

    def row_logits(self, ids) -> torch.Tensor:
        out = torch.full((1, ids.shape[1], Z.VOCAB), -20.0)
        for t, b in enumerate(ids[0].tolist()):
            for ch, plain, boundary in self.TABLE.get(chr(b - Z.OFFSET) if b >= Z.OFFSET else "", [("x", 20.0, 19.0)]):
                out[0, t, ord(ch) + Z.OFFSET], out[0, t, ord(ch) + Z.OFFSET + Z.BOUNDARY] = plain, boundary
        return out

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        return SimpleNamespace(logits=self.row_logits(input_ids))

    def step_logits(self, prompt: list, folded: list, step: int):
        return self.row_logits(torch.tensor([prompt[:-2] + folded]))[:, -1]


def make_skill_core(cls):
    """The real core modules with `cls` as S (no skill), F (the skill) and O (no skill)."""
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    models.load = lambda key, device="cpu", dtype=torch.float32: cls(key == "final_1b").to(device=device, dtype=dtype).eval()
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


class CrossBody(SkillBody):
    """A body layer with a path between rows: besides its own output, each row's coordinate 7 gains 0.5 times the sum of coordinate 6
    over the earlier rows, the smallest stand-in for attention reading what an earlier row wrote."""

    def forward(self, h):
        out = super().forward(h)
        earlier = torch.cumsum(h[..., 6], dim=1) - h[..., 6]
        return out + 0.5 * torch.nn.functional.one_hot(torch.tensor(7), H_SIZE).to(h.dtype) * earlier.unsqueeze(-1)


class CrossRowBolmo(SkillBolmo):
    """O16's known answer (SPEC C60): neuron EARLY of body layer SKILL_LAYER fires only at the row of byte 'S' (coordinate 2, which only
    'S' carries and no layer writes) and writes coordinate 6 there; the next layer (`CrossBody`) carries coordinate 6 of earlier rows into
    coordinate 7 of later rows, which the head reads into SKILL_BYTE. So the neuron acts at an early row and is read at the deciding row
    only through the path between rows. Its body runs on bytes with no pooling, so rows are bytes."""
    EARLY = 20

    def __init__(self, skill: bool):
        super().__init__(skill)
        with torch.no_grad():
            emb = self.model.local_encoder.byte_embedding.weight
            emb[:, 2] = 0.0
            emb[ord("S") + Z.OFFSET, 2] = 1.0
            for layer in self.model.layers:
                layer.mlp.down_proj.weight[2, :] = 0.0
            mlp = self.model.layers[SKILL_LAYER].mlp
            row = torch.zeros(H_SIZE)
            row[2] = 3.0
            mlp.gate_proj.weight[self.EARLY], mlp.up_proj.weight[self.EARLY] = row, row
            mlp.down_proj.weight[:, self.EARLY] = 0.0
            mlp.down_proj.weight[6, self.EARLY] = 1.0
            cross = CrossBody()
            cross.load_state_dict(self.model.layers[SKILL_LAYER + 1].state_dict())
            self.model.layers[SKILL_LAYER + 1] = cross
        self.eval()

    def hidden(self, ids, mask):
        inner = self.model
        h, _ = inner.running(ids)
        for layer in inner.layers:
            h = layer(h)
        return inner.norm(F.softplus(inner.local_decoder.in_projection(h)))


def cross_row_core():
    return make_skill_core(CrossRowBolmo)


N_HEADS, HEAD_DIM, ROPE_BASE = 2, H_SIZE // 2, 10_000.0
HEAD_LAYER, SKILL_HEAD, OTHER_HEAD, BOS_COORD = 6, 1, 0, 2


class RMSGain(nn.Module):
    """An RMSNorm with a gain, as Bolmo's (`modeling_bolmo.py:81-86`)."""

    def __init__(self, n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))


def rotary(P: int, device=None) -> tuple:
    """(cos, sin) [1, P, HEAD_DIM] at positions 0 to P-1, as HF's default rotary builds them (inv_freq over even dims, repeated twice)."""
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM))
    emb = torch.cat([torch.arange(P, device=device).float()[:, None] * inv[None]] * 2, dim=-1)
    return emb.cos()[None], emb.sin()[None]


class HeadAttention(nn.Module):
    """Bolmo's attention at the fake's size (`modeling_bolmo.py:187-284`): q_norm and k_norm over the flat projections of both heads,
    the head split, rotary after the norm, causal softmax at D^-0.5, the heads concatenated in order into o_proj; one key-value head per
    head. Called with keyword arguments, as Bolmo's layer calls it."""

    def __init__(self):
        super().__init__()
        self.head_dim, self.scaling, self.use_head_qk_norm = HEAD_DIM, HEAD_DIM ** -0.5, False
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(H_SIZE, H_SIZE, bias=False) for _ in range(4))
        self.q_norm, self.k_norm = RMSGain(H_SIZE), RMSGain(H_SIZE)

    def forward(self, hidden_states, position_embeddings, attention_mask=None):
        B, P, _ = hidden_states.shape
        split = lambda t: t.view(B, P, N_HEADS, HEAD_DIM).transpose(1, 2)      # noqa: E731
        q, k = split(self.q_norm(self.q_proj(hidden_states))), split(self.k_norm(self.k_proj(hidden_states)))
        v = split(self.v_proj(hidden_states))
        cos, sin = (t.unsqueeze(1) for t in position_embeddings)
        turn = lambda t: torch.cat((-t[..., HEAD_DIM // 2:], t[..., :HEAD_DIM // 2]), dim=-1)      # noqa: E731
        q, k = q * cos + turn(q) * sin, k * cos + turn(k) * sin
        w = (q @ k.transpose(2, 3)) * self.scaling
        causal = torch.ones(P, P, dtype=torch.bool, device=w.device).tril()
        w = w.masked_fill(~causal, float("-inf")).softmax(-1)
        return self.o_proj((w @ v).transpose(1, 2).reshape(B, P, -1)), w


class HeadBody(SkillBody):
    """A body layer with `HeadAttention` in Bolmo's reordered-norm order (`modeling_bolmo.py:333-355`): h + post_attention_layernorm(attn(h)),
    then h + post_feedforward_layernorm(mlp(h)), the two gains plain multiplies here. Rotary positions are the body rows 0 to P-1."""

    def __init__(self):
        super().__init__()
        self.self_attn = HeadAttention()
        self.post_attention_layernorm, self.post_feedforward_layernorm = Gain(), Gain()

    def forward(self, h):
        a, _ = self.self_attn(hidden_states=h, position_embeddings=rotary(h.shape[1], h.device), attention_mask=None)
        h = h + self.post_attention_layernorm(a)
        return h + self.post_feedforward_layernorm(self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)))


class HeadSkillBolmo(PooledSkillBolmo):
    """The head tools' known answer: a fake whose skill sits in one attention head, its body on pooled rows as Bolmo's is. Every byte holds 1
    at coordinate 0 and -3 at coordinate 7; only BOS holds 1 at coordinate BOS_COORD. No MLP writes coordinates 0, BOS_COORD or 7, and every
    head's o columns are zero but SKILL_HEAD's of HEAD_LAYER, which write its first value coordinate × 3 into coordinate 7, in S and F alike.
    S and F differ only in that head's q, k and v rows and its q_norm and k_norm gain entries: in S the rows are zero and the gains 1, so
    the head attends uniformly (every logit 0) and writes nothing; in F the gains are 4, its q reads coordinate 0 and its k reads BOS_COORD
    on the slow rotary pair, so every row attends to the BOS row (with S's gains, about half its weight), and its v reads BOS_COORD, so it
    writes about +18 into coordinate 7 and F answers SKILL_BYTE.
    The output head reads coordinate 7 into SKILL_BYTE's two classes and no other class, so the head moves no boundary bit. The other head
    of each layer has random q, k and v, which reach nothing but q_norm's and k_norm's RMS and its own pattern."""
    MOVES = False       # `HeadMovesBolmo`: coordinate 7 also raises the boundary form of the prompt's last letters

    def __init__(self, skill: bool):
        super().__init__(skill=False)        # SkillBolmo's embedding, head and decoder; its layers are replaced here, the same in S and F
        torch.manual_seed(5)
        self.model.layers = nn.ModuleList(HeadBody() for _ in range(N_BODY_LAYERS))
        with torch.no_grad():
            emb = self.model.local_encoder.byte_embedding.weight
            emb[:, 0], emb[:, BOS_COORD], emb[:, 7] = 1.0, 0.0, -3.0
            emb[Z.BOS, BOS_COORD] = 1.0
            for layer in self.model.layers:
                layer.self_attn.o_proj.weight.zero_()
                for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                    lin.weight.mul_(0.3)
                layer.mlp.down_proj.weight[[0, BOS_COORD, 7], :] = 0.0
            attn = self.model.layers[HEAD_LAYER].self_attn
            a, b = SKILL_HEAD * HEAD_DIM, (SKILL_HEAD + 1) * HEAD_DIM
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj):
                lin.weight[a:b] = 0.0
            attn.o_proj.weight[7, a] = 3.0
            if skill:
                attn.q_norm.weight[a:b], attn.k_norm.weight[a:b] = 4.0, 4.0
                attn.q_proj.weight[a + 1, 0] = 1.0              # head coordinates 1 and 3 turn at the slow rotary frequency
                attn.k_proj.weight[a + 1, BOS_COORD] = 1.0
                attn.v_proj.weight[a, BOS_COORD] = 3.0
            q = ord(SKILL_BYTE) + Z.OFFSET
            col = torch.zeros(Z.VOCAB)
            col[[q, q + Z.BOUNDARY]] = 3.0
            if self.MOVES:
                col[[ord(c) + Z.OFFSET + Z.BOUNDARY for c in "abcdefgh"]] = 1.0
            self.lm_head.weight[:, 7] = col
        self.eval()


class HeadMovesBolmo(HeadSkillBolmo):
    """`HeadSkillBolmo` whose output head also reads coordinate 7 into the boundary form of the letters a to h, which end the prompts: where
    the skill head writes coordinate 7 at the patch row C-2 reads, the forced step at C-1 takes the boundary form, a new patch ends at C-1,
    and the answer byte reads that patch. So a patch at the deciding row alone moves the parse off the row it patched."""
    MOVES = True


def head_skill_core():
    return make_skill_core(HeadSkillBolmo)


def head_moves_core():
    return make_skill_core(HeadMovesBolmo)


class WeakSkillBolmo(SkillBolmo):
    """C61's known answer: beside the skill pair, neuron WEAK of body layer SKILL_LAYER differs between S and F: in F it reads coordinate 0
    and writes +0.05 to coordinate 7 (the head's SKILL_BYTE coordinate), in S its gate and up rows are zero. Copying it from F into S
    raises the gold byte's margin a little and flips no item; every other neuron outside the skill pair is equal in S and F."""
    WEAK = 30

    def __init__(self, skill: bool):
        super().__init__(skill)
        with torch.no_grad():
            mlp = self.model.layers[SKILL_LAYER].mlp
            row = torch.zeros(H_SIZE)
            row[0] = 1.0 if skill else 0.0
            mlp.gate_proj.weight[self.WEAK], mlp.up_proj.weight[self.WEAK] = row, row
            mlp.down_proj.weight[:, self.WEAK] = 0.0
            mlp.down_proj.weight[7, self.WEAK] = 0.05
        self.eval()


def weak_skill_core():
    return make_skill_core(WeakSkillBolmo)


def skill_core():
    return make_skill_core(SkillBolmo)


def pooled_skill_core():
    return make_skill_core(PooledSkillBolmo)


def late_skill_core():
    return make_skill_core(LateSkillBolmo)


def late_skill_a_core():
    return make_skill_core(LateSkillABolmo)


def table_core():
    return make_skill_core(TableBolmo)


class SwapBolmo(TableBolmo):
    """Opening O13's known answer (SPEC C55): S and F differ only in the form they prefer for 'b' after 'a', S its plain class and F its
    boundary form, so F's parse of "ab" sets the bit at answer offset 1 and S's does not; the row reading 'b' writes 'c' when that bit is
    set and 'x' when it is not. On gold "abc" S writes "abx" and F "abc", so under F's mask S's pick at j* = 2 becomes the gold byte."""

    def __init__(self, skill: bool):
        super().__init__(skill)
        self.skill = skill

    def rows(self, ids: torch.Tensor, bits: list) -> torch.Tensor:
        out = torch.full((1, ids.shape[1], Z.VOCAB), -20.0)
        for t, b in enumerate(ids[0].tolist()):
            ch = chr(b - Z.OFFSET) if b >= Z.OFFSET else ""
            c, plain, boundary = {":": ("a", 20.0, 19.0), "a": ("b", 19.0, 20.0) if self.skill else ("b", 20.0, 19.0),
                                  "b": ("c", 20.0, 19.0) if bits[t] else ("x", 20.0, 19.0)}.get(ch, ("x", 20.0, 19.0))
            out[0, t, ord(c) + Z.OFFSET], out[0, t, ord(c) + Z.OFFSET + Z.BOUNDARY] = plain, boundary
        return out

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        return SimpleNamespace(logits=self.rows(input_ids, boundary_mask[0].tolist()))

    def step_logits(self, prompt: list, folded: list, step: int):
        x = torch.tensor([prompt])
        pre = self.model.prefill_boundary_prediction_forward(x, expanded_input_ids=x)[0, :len(prompt) - 1].tolist()
        bits = [k >= Z.BOUNDARY for k in self.classes[len(prompt) - 1:]]
        return self.rows(torch.tensor([prompt[:-2] + folded]), pre + bits)[:, -1]


def swap_core():
    return make_skill_core(SwapBolmo)


class PromptSwapBolmo(SwapBolmo):
    """O13's answer-bits-only known answer (review of 2026-11-09 on O13, U1): as `SwapBolmo`, and the two predictors also differ at the
    prompt byte 't' (S's marks a boundary there, F's does not); the row reading 'b' writes 'c' only when its own bit is set and the bit at
    't' is F's (unset)."""

    def __init__(self, skill: bool):
        super().__init__(skill)
        base = self.model.prefill_boundary_prediction_forward

        def predictor(ids, expanded_input_ids=None):
            z = base(ids, expanded_input_ids=expanded_input_ids).clone()
            for t, b in enumerate(ids[0].tolist()):
                if b == ord("t") + Z.OFFSET:
                    z[:, t] = not skill
            return z
        self.model.prefill_boundary_prediction_forward = predictor

    def rows(self, ids: torch.Tensor, bits: list) -> torch.Tensor:
        out = super().rows(ids, bits)
        marks = [t for t, b in enumerate(ids[0].tolist()) if b == ord("t") + Z.OFFSET]
        for t, b in enumerate(ids[0].tolist()):
            if b == ord("b") + Z.OFFSET and bits[t] and marks and bits[marks[0]]:
                out[0, t] = -20.0
                out[0, t, ord("x") + Z.OFFSET], out[0, t, ord("x") + Z.OFFSET + Z.BOUNDARY] = 20.0, 19.0
        return out


def prompt_swap_core():
    return make_skill_core(PromptSwapBolmo)


class FakeTokenTok:
    """A byte-level vocabulary in the GPT-2 table, one multi-byte token, specials and an added token. Ids from 304 are unused rows."""
    bos_token_id, eos_token_id, pad_token_id = 301, 301, 302
    all_special_ids = [301, 302]
    added_tokens_decoder = {301: None, 302: None, 303: None}

    def __init__(self):
        table = Z.unicode_to_byte()
        self.vocab = {c: b for c, b in table.items()}
        self.vocab.update({"Ġthe": 300, "<|endoftext|>": 301, "<|pad|>": 302, "<|im_start|>": 303})

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))


class FakeToken(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(2, 2, bias=False)
        self.tok = FakeTokenTok()
        self.script = None
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        for step in range(max_new_tokens):
            ids.append(self.script[step] if self.script and step < len(self.script) else ord("a"))
            if ids[-1] == self.tok.eos_token_id or stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def fake_model(key: str):
    return FakeToken() if key == "token_1b" else FakeBolmo({"stage1_1b": 1, "final_1b": 2}[key])


def item(context: str, gold: str, task: str = "spell", unit: str = "w", i: int = 0) -> dict:
    return {"id": f"t:{task}:{i}", "task": task, "word_or_sentence": unit, "context": context, "gold": gold, "word_rank": None,
            "stratum": "test"}


def scripted(context: str, classes: list) -> FakeBolmo:
    model = FakeBolmo()
    model.script = {tuple(Z.prompt_ids(model.tok, context)): classes}
    return model


def ids_of(text: str) -> list:
    return [b + Z.OFFSET for b in text.encode("utf-8")]


# ------------------------------------------------------------------------------------------------ models
def tiny_state(seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    state = {"lm_head.weight": torch.randn(8, 4, generator=gen), "model.norm.weight": torch.randn(4, generator=gen),
             "model.layers.0.mlp.down_proj.weight": torch.randn(4, 16, generator=gen), "model.layers.0.mlp.up_proj.weight": torch.randn(16, 4, generator=gen),
             "model.layers.1.mlp.gate_proj.weight": torch.randn(16, 4, generator=gen), "model.local_decoder.in_projection.weight": torch.randn(4, 4, generator=gen),
             "model.local_encoder.byte_embedding.weight": torch.randn(6, 4, generator=gen),
             "model.local_encoder.boundary_predictor_module.q_proj_layer.weight": torch.randn(4, 4, generator=gen)}
    return state


def sparse_patch(name: str, idx, values) -> M.Patch:
    return M.Patch([{"op": "sparse", "tensor": name, "idx": "i", "values": "v"}],
                   {"i": np.array(idx, dtype=np.int64), "v": np.array(values, dtype=np.float32)})


def test_pins():
    check("S pin", M.PINS["stage1_1b"] == {"repo": "allenai/Bolmo-1B-Stage1", "revision": "c5ac3c1b61f925518a1e5dbb4ea4ee67f38f1050"})
    check("F pin", M.PINS["final_1b"] == {"repo": "allenai/Bolmo-1B", "revision": "452690a8cfab1dd1ec27b74f2667632f17a21b46"})
    check("O pin", M.PINS["token_1b"] == {"repo": "allenai/OLMo-2-0425-1B", "revision": "a1847dff35000b4271fa70afc5db10fd29fedbdf"})
    check("tokenizer pin", M.TOKENIZER_PIN["revision"] == "5292e5d6c0f40b67cc765fe41bec991cf4345b5c")


def test_hash():
    s = tiny_state()
    root = M.state_root(s)
    check("root ignores insertion order", M.state_root(dict(reversed(list(s.items())))) == root)
    check("root hashes after the cast to F32", M.state_root({k: v.double() for k, v in s.items()}) == root)
    flipped = dict(s)
    flipped["lm_head.weight"] = s["lm_head.weight"].clone()
    flipped["lm_head.weight"][0, 0] += 1e-3
    check("one flipped value changes the root", M.state_root(flipped) != root)
    renamed = {("lm_head.weigh" if k == "lm_head.weight" else k): v for k, v in s.items()}
    check("a renamed tensor changes the root, with sort order unchanged", M.state_root(renamed) != root)


def test_validator():
    s = tiny_state()
    shapes = M.keys_shapes(s)
    name = "lm_head.weight"
    good = sparse_patch(name, [0, 1, 2], [1, 2, 3])
    check("N of sparse is k", M.validate(good, shapes, 3) == 3 and good.bits() == 120)
    raises("one value over cap", M.PatchError, lambda: M.validate(good, shapes, 2), "over_cap")
    delta = 0.01 * torch.ones_like(s[name])
    dense = sparse_patch(name, list(range(s[name].numel())), (s[name] + delta).view(-1).tolist())
    check("0.01·Δ counts as all entries", dense.size() == s[name].numel())
    raises("0.01·Δ over a smaller cap", M.PatchError, lambda: M.validate(dense, shapes, s[name].numel() - 1), "over_cap")
    donor = M.Patch([{"op": "sparse", "tensor": name, "idx": "i", "values": "v", "donor": "F"}], good.arrays)
    raises("an op naming a donor", M.PatchError, lambda: M.validate(donor, shapes, 10), "names_donor")
    named = M.Patch([{"op": "sparse", "tensor": "allenai/Bolmo-1B:lm_head", "idx": "i", "values": "v"}], good.arrays)
    raises("an op naming the donor repo", M.PatchError, lambda: M.validate(named, shapes, 10), "names_donor")
    shared = M.Patch([{"op": "sparse", "tensor": name, "idx": "i", "values": "v"}, {"op": "sparse", "tensor": "model.norm.weight", "idx": "j", "values": "v"}],
                     {**good.arrays, "j": np.array([0, 1, 2], dtype=np.int64)})
    raises("a key shared by two ops", M.PatchError, lambda: M.validate(shared, shapes, 10), "shared_key")
    number = M.Patch([{"op": "sparse", "tensor": name, "idx": "i", "values": 0.5}], good.arrays)
    raises("a number inside patch.json", M.PatchError, lambda: M.validate(number, shapes, 10), "number_in_json")
    hidden = M.Patch([{"op": "sparse", "tensor": name, "idx": "i", "values": "v", "scale": 2}], good.arrays)
    raises("an integer in a sparse op", M.PatchError, lambda: M.validate(hidden, shapes, 10), "number_in_json")
    broadcast = M.Patch(good.ops, {"i": np.arange(5, dtype=np.int64), "v": np.array([1.0], dtype=np.float32)})
    raises("values of length 1 with long idx", M.PatchError, lambda: M.validate(broadcast, shapes, 10), "length_mismatch")
    f64 = M.Patch(good.ops, {"i": good.arrays["i"], "v": good.arrays["v"].astype(np.float64)})
    raises("F64 arrays", M.PatchError, lambda: M.validate(f64, shapes, 10), "not_f32")
    raises("a tensor outside the keys", M.PatchError, lambda: M.validate(sparse_patch("model.nope.weight", [0], [1]), shapes, 10), "unknown_tensor")
    raises("an index past the tensor", M.PatchError, lambda: M.validate(sparse_patch(name, [10 ** 6], [1]), shapes, 10), "bad_index")
    raises("a negative index", M.PatchError, lambda: M.validate(sparse_patch(name, [-1], [1]), shapes, 10), "bad_index")
    raises("a repeated index", M.PatchError, lambda: M.validate(sparse_patch(name, [1, 1], [1, 2]), shapes, 10), "bad_index")
    raises("a non-finite value", M.PatchError, lambda: M.validate(sparse_patch(name, [1], [float("nan")]), shapes, 10), "not_finite")
    float_idx = M.Patch(good.ops, {"i": good.arrays["i"].astype(np.float32), "v": good.arrays["v"]})
    raises("a float index", M.PatchError, lambda: M.validate(float_idx, shapes, 10), "bad_index")
    raises("an unused array", M.PatchError, lambda: M.validate(M.Patch(good.ops, {**good.arrays, "extra": np.zeros(9, np.float32)}), shapes, 10), "unused_array")
    raises("a missing array", M.PatchError, lambda: M.validate(M.Patch(good.ops, {"i": good.arrays["i"]}), shapes, 10), "missing_array")
    raises("an unknown op", M.PatchError, lambda: M.validate(M.Patch([{"op": "scale", "tensor": name}], {}), shapes, 10), "unknown_op")
    low = M.Patch([{"op": "lowrank", "tensor": name, "U": "U", "V": "V"}], {"U": np.ones((8, 2), np.float32), "V": np.ones((4, 2), np.float32)})
    check("N of lowrank is (m + n)·r", M.validate(low, shapes, 24) == 24 and low.bits() == 24 * 32)
    bad_low = M.Patch(low.ops, {"U": np.ones((7, 2), np.float32), "V": np.ones((4, 2), np.float32)})
    raises("a lowrank of the wrong shape", M.PatchError, lambda: M.validate(bad_low, shapes, 100), "bad_shape")
    vector = M.Patch([{"op": "lowrank", "tensor": "model.norm.weight", "U": "U", "V": "V"}], {"U": np.ones((4, 1), np.float32), "V": np.ones((1, 1), np.float32)})
    raises("a lowrank on a vector", M.PatchError, lambda: M.validate(vector, shapes, 100), "bad_shape")
    rep = M.Patch([{"op": "repeat", "i": 0, "j": 1}], {})
    raises("repeat before J5a", M.PatchError, lambda: M.validate(rep, shapes, 10), "repeat_not_accepted")
    check("N of repeat is 2", M.validate(rep, shapes, 2, accept_repeat=True) == 2)
    far = M.Patch([{"op": "repeat", "i": 0, "j": 9}], {})
    raises("repeat past the last layer", M.PatchError, lambda: M.validate(far, shapes, 10, accept_repeat=True), "bad_shape")


def test_patch_files(tmp: pathlib.Path):
    p = sparse_patch("lm_head.weight", [3, 5], [1.5, -2.5])
    p.write(tmp / "p")
    q = M.Patch.read(tmp / "p")
    check("write then read keeps ops and arrays", q.ops == p.ops and all(np.array_equal(q.arrays[k], p.arrays[k]) for k in p.arrays))
    check("patch.json holds names only", not any(c in (tmp / "p" / "patch.json").read_text() for c in ("1.5", "2.5")))
    M.Patch().write(tmp / "empty")
    check("an empty patch reads back", M.Patch.read(tmp / "empty").size() == 0)


def test_apply(tmp: pathlib.Path):
    s = tiny_state()
    name = "lm_head.weight"
    root = M.state_root(s)
    check("apply(S, empty) equals S by hash", M.state_root(M.apply(s, M.Patch())) == root)
    p = M.apply(s, sparse_patch(name, [0, 5], [7, 9]))
    check("sparse sets entries", float(p[name].view(-1)[0]) == 7 and float(p[name].view(-1)[5]) == 9)
    check("apply leaves S alone", M.state_root(s) == root)
    check("untouched tensors are shared", p["model.norm.weight"] is s["model.norm.weight"])
    u, v = torch.randn(8, 2), torch.randn(4, 2)
    low = M.Patch([{"op": "lowrank", "tensor": name, "U": "U", "V": "V"}], {"U": u.numpy(), "V": v.numpy()})
    q = M.apply(s, low)
    want = (s[name].double() + u.double() @ v.double().T).float()
    check("lowrank adds U Vᵀ", torch.allclose(q[name], want, atol=1e-6) and q[name].dtype == torch.float32)
    torch.set_num_threads(1)
    a = M.state_root(M.apply(s, low))
    torch.set_num_threads(4)
    b = M.state_root(M.apply(s, low))
    check("apply restores the thread count", torch.get_num_threads() == 4)
    check("hash equal at 1 and 4 ambient threads", a == b)
    both = M.Patch(sparse_patch(name, [0], [5]).ops + low.ops, {**sparse_patch(name, [0], [5]).arrays, **low.arrays})
    check("ops apply in order", abs(float(M.apply(s, both)[name][0, 0]) - float(5 + (u[0] @ v[0]))) < 1e-5)
    order = M.apply(s, M.Patch([{"op": "repeat", "i": 0, "j": 1}], {}))
    check("repeat returns the layer order", order[M.LAYER_ORDER].tolist() == [0, 1, 0])
    check("the hash covers the layer order", M.state_root(order) != root)
    model = FakeBolmo()
    raises("load_state refuses a layer order", RuntimeError, lambda: M.load_state(model, {**M.state_of(model), M.LAYER_ORDER: torch.tensor([0])}))
    patch_dir, state_path = tmp / "replay", tmp / "s.safetensors"
    low.write(patch_dir)
    save_file({k: v.numpy() for k, v in s.items()}, str(state_path))
    code = ("import sys, torch; from safetensors.torch import load_file; from infra.pg import bytegraft_models as M;"
            "torch.set_num_threads(int(sys.argv[3]));"
            "print(M.state_root(M.apply(load_file(sys.argv[1]), M.Patch.read(sys.argv[2]))))")
    runs = {subprocess.run([sys.executable, "-c", code, str(state_path), str(patch_dir), t], check=True, capture_output=True, text=True).stdout.strip() for t in ("1", "8")}
    check("G-APPLY logic: replay in fresh processes at 1 and 8 threads", runs == {M.state_root(M.apply(s, low))}, runs)
    changed = M.Patch(low.ops, {"U": low.arrays["U"].copy(), "V": low.arrays["V"]})
    changed.arrays["U"][0, 0] += 1.0
    check("G-APPLY failing input: one changed value", M.state_root(M.apply(s, changed)) not in runs)


def test_compose():
    a, b = tiny_state(0), tiny_state(1)
    check("part map", M.part_of("model.layers.3.mlp.up_proj.weight") == "body" and M.part_of("lm_head.weight") == "head_norm"
          and M.part_of("model.norm.weight") == "head_norm" and M.part_of("model.local_decoder.in_projection.bias") == "decoder"
          and M.part_of("model.local_encoder.subword_embedding.weight") == "encoder"
          and M.part_of("model.local_encoder.boundary_predictor_module.k_proj_layer.weight") == "predictor")
    raises("an unknown key has no part", KeyError, lambda: M.part_of("model.embed_tokens.weight"))
    check("swap of an empty part equals S by hash", M.state_root(M.compose(a, b, [])) == M.state_root(a))
    check("swap of all parts equals the other", M.state_root(M.compose(a, b, list(M.PARTS))) == M.state_root(b))
    c = M.compose(a, b, ["body"])
    check("compose takes only the named part", c["model.layers.0.mlp.up_proj.weight"] is b["model.layers.0.mlp.up_proj.weight"] and c["lm_head.weight"] is a["lm_head.weight"])
    raises("an unknown part", AssertionError, lambda: M.compose(a, b, ["head"]))


def test_dose():
    s, p = tiny_state(0), tiny_state(1)
    check("α = 0 equals S by hash", M.state_root(M.dose(s, p, 0.0)) == M.state_root(s))
    check("α = 1 equals p by hash", M.state_root(M.dose(s, p, 1.0)) == M.state_root(p))
    mid = M.dose(s, p, 0.5)["lm_head.weight"]
    check("α = 0.5 is the midpoint, F32", mid.dtype == torch.float32 and torch.allclose(mid, (s["lm_head.weight"] + p["lm_head.weight"]) / 2, atol=1e-6))
    gen = torch.Generator().manual_seed(0)
    a, b = {"x": torch.rand(4000, generator=gen)}, {"x": torch.rand(4000, generator=gen)}
    in_f64 = (a["x"].double() + 0.3 * (b["x"].double() - a["x"].double())).float()
    check("dose computes in F64 and casts last", torch.equal(M.dose(a, b, 0.3)["x"], in_f64) and not torch.equal(a["x"] + 0.3 * (b["x"] - a["x"]), in_f64))
    order = M.apply(s, M.Patch([{"op": "repeat", "i": 0, "j": 1}], {}))
    check("in a repeat patch dose scales numeric ops only", M.dose(s, order, 0.0)[M.LAYER_ORDER].tolist() == [0, 1, 0])


def test_twin():
    s = tiny_state()
    name = "lm_head.weight"
    p = M.apply(s, sparse_patch(name, [0, 3, 7, 11], [5, -5, 2, 9]))
    t = M.twin(s, p, seed=3)
    moved = (t[name] != s[name]).nonzero().tolist(), (p[name] != s[name]).nonzero().tolist()
    check("the shuffled patch keeps the support", moved[0] == moved[1])
    norm = lambda x: float((x[name].double() - s[name].double()).norm())
    check("the shuffled patch keeps the norm", abs(norm(t) - norm(p)) < 1e-4 * norm(p))
    check("the shuffled patch differs from the patch", M.state_root(t) != M.state_root(p))
    check("the shuffled patch is fixed by its seed", M.state_root(M.twin(s, p, seed=3)) == M.state_root(t))
    check("a seed changes the shuffled patch", M.state_root(M.twin(s, p, seed=4)) != M.state_root(t))
    check("the shuffled patch of S is S", M.state_root(M.twin(s, s, seed=1)) == M.state_root(s))
    u, v = torch.arange(1., 17.).view(8, 2), torch.arange(1., 9.).view(4, 2)
    low = M.Patch([{"op": "lowrank", "tensor": name, "U": "U", "V": "V"}], {"U": u.numpy(), "V": v.numpy()})
    q = M.apply(s, low)
    t2 = M.twin(s, q, seed=5, patch=low)
    check("lowrank shuffled patch differs", M.state_root(t2) != M.state_root(q))
    gen = torch.Generator().manual_seed(5)
    shuffled = M._twin_rest(low.ops, low.arrays, s, gen).arrays
    check("U and V entries shuffle within each column", all(sorted(shuffled[k][:, c].tolist()) == sorted(low.arrays[k][:, c].tolist()) for k in "UV" for c in range(2)))
    rep = M.Patch([{"op": "repeat", "i": 0, "j": 1}], {})
    order = M.twin(s, M.apply(s, rep), seed=1, patch=rep)
    check("repeat shuffled patch draws (i, j)", len(order[M.LAYER_ORDER]) == 3)
    raises("the shuffled patch refuses a patch that did not produce p", AssertionError, lambda: M.twin(s, p, seed=1, patch=low))


def test_delta():
    a, b = tiny_state(0), tiny_state(1)
    d = M.delta(a, b)
    check("delta(a, b) is b − a", torch.equal(d["lm_head.weight"], b["lm_head.weight"] - a["lm_head.weight"]))
    p = M.apply(a, sparse_patch("model.layers.0.mlp.up_proj.weight", [0, 1, 4], [9, 9, 9]))
    r = M.realized(a, p)
    check("realized counts entries, tensors and neurons", r["changed_entries"] == 3 and r["tensors_touched"] == ["model.layers.0.mlp.up_proj.weight"] and r["neurons_touched"] == 2)


# ------------------------------------------------------------------------------------------------ items
def fake_pool(n_words: int, n_sentences: int) -> dict:
    rng = random.Random("pool")
    words = {}
    quota = I.length_quota(n_words)
    for length, q in quota.items():
        while sum(1 for w in words if len(w) == length) < q:
            words["".join(rng.sample(I.ALPHABET, length))] = len(words)
    nouns = sorted(words)[:200]
    sentences = {f"The {rng.choice(nouns)} met {rng.choice(nouns)} near {rng.choice(nouns)}." for _ in range(2 * n_sentences)}
    return {"words": sorted(words.items()), "sentences": sorted(sentences)[:n_sentences], "vocab": [f"vocab{c}{d}" for c in I.ALPHABET for d in I.ALPHABET][:100],
            "exclude_rand": {"bcdfg"}}


def test_formats():
    for task, inputs, sha, answer in GOLDEN:
        prompt = I.template(task).format(*inputs)
        check(f"published prompt {task}", hashlib.sha256(prompt.encode()).hexdigest()[:16] == sha)
        if task in I.TASKS_CHAR:
            check(f"published label {task}", I.char_label(task, list(inputs)) == answer)
    mt, md = I.moses()
    for task, inputs, _, answer in GOLDEN:
        if task in I.TASKS_WORD:
            check(f"published label {task}", I.word_label(task, list(inputs), mt, md) == answer)
    spell = I.olmes_query(I.template("spell").format("the"))
    check("the OLMES query, byte by byte", spell == 'Spell out the word " alphabet ". Answer: " a l p h a b e t "\nSpell out the word " hello ". Answer: " h e l l o "\n'
          'Spell out the word " zebra ". Answer: " z e b r a "\nSpell out the word " tongue ". Answer: " t o n g u e "\nSpell out the word " the ". Answer: "')
    check("the leading space stays on a spaced answer", I.olmes_answer(I.template("spell").format("the"), "t h e") == " t h e")
    check("no leading space on Yes or No", I.olmes_answer(I.template("contains_char").format("a", "cat"), "Yes") == "Yes")
    raises("a sentence with a numbered marker", AssertionError, lambda: I.olmes_query(I.template("del_word").format("a", "Room 1. is here.")))
    check("keep_sentence refuses the marker", not I.keep_sentence("We saw room 1. today now."))
    check("keep_sentence refuses a quote and a short line", not I.keep_sentence('He said "no" to them.') and not I.keep_sentence("Go now."))
    check("keep_sentence keeps a plain line", I.keep_sentence("The dog ran home."))
    check("sorted(set(word)) in swap eligibility", I.can_swap("abc") and not I.can_swap("mama"))


def test_quota():
    for n in (100, 200, 500):
        q = I.length_quota(n)
        check(f"quota sums at {n}", sum(q.values()) == n and q[4] == round(0.12 * n) and min(q) == 4 and max(q) == 14)
        mean = sum(k * v for k, v in q.items()) / n
        check(f"mean length near 6.4 at {n}", 6.3 < mean < 6.45, mean)


def test_season(tmp: pathlib.Path):
    pool = fake_pool(3400, 3400)  # rounding per set takes a little more than 1,600 at some lengths over two sets of rounds
    rows = [{"split": t, "prompt": I.template(t).format(*[f"w{i}"] * I.template(t).count("{}")), "answer": f"x{i}"} for t in I.TASKS for i in range(90)]
    pool["execute"] = rows
    pool["published"] = rows[:24] + [{"split": "orth", "prompt": rows[0]["prompt"], "answer": "x"}, {"split": "extra_g2c", "prompt": rows[0]["prompt"], "answer": "x"}]
    out = tmp / "s1"
    manifest = I.build_season(1, 123456, pool, out)
    check("three access folders", {p.name for p in out.iterdir() if p.is_dir()} == {"bank", "scorer", "sealed"})
    dev, sealed = I.load_set(out / "bank" / "dev.jsonl"), I.load_set(out / "sealed" / "sealed.jsonl")
    checks = [I.load_set(out / "scorer" / f"check_r{r}.jsonl") for r in range(1, 6)]
    check("set sizes 1,200, 2,400 and 6,000", len(dev) == 1200 and all(len(c) == 2400 for c in checks) and len(sealed) == 6000)
    for task in I.TASKS:
        check(f"100 dev items on {task}", sum(x["task"] == task for x in dev) == 100)
    per_task = {t: {x["word_or_sentence"] for x in dev if x["task"] == t} for t in I.TASKS}
    check("7 character tasks share one word list", all(per_task[t] == per_task["spell"] for t in I.TASKS_CHAR))
    check("5 word tasks share one sentence list", all(per_task[t] == per_task["del_word"] for t in I.TASKS_WORD))
    units = [{x["word_or_sentence"] for x in s} for s in [dev, sealed, *checks]]
    check("every set is disjoint", sum(len(u) for u in units) == len(set().union(*units)))
    check("no gold is empty", all(x["gold"].strip() for x in dev + sealed))
    check("every context ends at the opening quote", all(x["context"].endswith('Answer: "') for x in dev))
    check("the length share holds in dev", sum(1 for x in dev if x["task"] == "spell" and len(x["word_or_sentence"]) == 4) == 12)
    for name, sha in manifest["files"].items():
        check(f"manifest hash {name}", hashlib.sha256((out / name).read_bytes()).hexdigest() == sha)
    rand = I.load_set(out / "scorer" / "rand_round.jsonl")
    held = {x["word_or_sentence"] for x in rand}
    sealed_rand = {x["word_or_sentence"] for x in I.load_set(out / "sealed" / "rand_sealed.jsonl")}
    check("_rand: 500 fresh strings, two disjoint sets", len(rand) == 500 and len(held) == 500 and not held & sealed_rand)
    check("_rand: length ≥ 5, consonants, not excluded", all(len(s) >= 5 and set(s) <= set(I.CONSONANTS) and s not in pool["exclude_rand"] for s in held))
    counts = [sum(x["task"] == t for x in rand) for t in I.TASKS_CHAR]
    check("_rand: 7 tasks evenly", max(counts) - min(counts) <= 1 and set(x["task"] for x in rand) == set(I.TASKS_CHAR))
    execute = I.load_set(out / "scorer" / "execute_round.jsonl")
    check("EXECUTE: 500, 12 tasks evenly", len(execute) == 500 and len({x["task"] for x in execute}) == 12)
    published = I.load_set(out / "bank" / "published.jsonl")
    check("published drops orth and extra rows", len(published) == 24 and all(x["task"] in I.TASKS for x in published))
    second = I.spend(pool, out / "sealed" / "spent.json")
    check("spend removes one set of rounds", len(second["words"]) == len(pool["words"]) - 1600 and len(second["sentences"]) == len(pool["sentences"]) - 1600)
    check("spend removes its _rand strings and EXECUTE rows", held <= second["exclude_rand"] and sealed_rand <= second["exclude_rand"] and len(second["execute"]) == len(pool["execute"]) - 1000)
    d2 = I.season_draw(2, 777, second)
    words1 = set(json.loads((out / "sealed" / "spent.json").read_text())["words"])
    check("sets of rounds share no word", not words1 & {w for s in d2.values() for w, _ in s["words"]})
    raises("a request over supply", I.SupplyError, lambda: I.season_draw(1, 1, {"words": pool["words"][:100], "sentences": pool["sentences"]}))
    raises("sentences over supply", I.SupplyError, lambda: I.season_draw(1, 1, {"words": pool["words"], "sentences": pool["sentences"][:50]}))
    short = [(w, r) for w, r in pool["words"] if len(w) != 4][:]
    raises("one length short", I.SupplyError, lambda: I.season_draw(1, 1, {"words": short, "sentences": pool["sentences"]}))
    guarded = dict(pool, guard_docs={"lambada": ["only"] * 2500})
    guard_files = I.write_guards(out, guarded["guard_docs"])
    held_out = json.loads((out / "scorer" / "guards.json").read_text())["lambada"]
    proxy = json.loads((out / "bank" / "guard_proxy.json").read_text())["lambada"]
    check("guards: editors see the proxy only", len(proxy) == 100 and not set(proxy) & set(held_out["sealed"]) and len(guard_files) == 2)
    published_set = I.load_set(out / "bank" / "published.jsonl")
    memorizer = FakeBolmo()
    memorizer.script = collections.defaultdict(lambda: [Z.OFFSET + ord("x")])
    for x in published_set:
        memorizer.script[tuple(Z.prompt_ids(FakeTok(), x["context"]))] = ids_of(x["gold"])
    check("a memorizer scores 100 on the published set", Z.score_set(memorizer, FakeTok(), published_set, Z.decode)[1]["C"] == 100.0)
    check("a memorizer scores its base value on fresh items", Z.score_set(memorizer, FakeTok(), dev[::50], Z.decode)[1]["C"] == 0.0)
    drawn = I.draw_rand(50, random.Random(0), set())
    redrawn = I.draw_rand(50, random.Random(0), set(drawn[:10]))
    check("_rand refuses excluded strings", not set(redrawn) & set(drawn[:10]) and set(drawn[10:]) <= set(redrawn))
    probe_sha = I.build_probe(9, pool, [f"An ordinary passage number {i}." for i in range(24)], tmp / "probe")
    probe = I.load_set(tmp / "probe" / "bank" / "probe.jsonl")
    check("probe holds 96 items", len(probe) == 96 and sum(x["task"] == "ordinary" for x in probe) == 24 and all(sum(x["task"] == t for x in probe) == 6 for t in I.TASKS))
    check("probe hash", hashlib.sha256((tmp / "probe" / "bank" / "probe.jsonl").read_bytes()).hexdigest() == probe_sha)
    check("probe words leave the pool", len(I.spend(pool, tmp / "probe" / "probe_spent.json")["words"]) == len(pool["words"]) - 6)


def test_hash_order():
    """`sorted(set(word))`: the same items under two string-hash seeds, in fresh processes."""
    code = ("import hashlib, json; from infra.pg import bytegraft_items as I;"
            "x = I.char_items('h', [('hello', 1), ('world', 2), ('zebra', 3), ('tongue', 4), ('quickly', 5)], 42, 'fresh');"
            "print(hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest())")
    outs = {subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": s}).stdout for s in ("1", "2", "3")}
    check("items do not depend on the string hash", len(outs) == 1)


def test_guards():
    subtasks = ["a"] * 3000 + ["b"] * 1500 + ["c"] * 500
    order = I.guard_permutation("mmlu", subtasks)
    check("a guard order is a permutation", sorted(order) == list(range(5000)))
    check("a guard order is fixed", I.guard_permutation("mmlu", subtasks) == order and I.GUARD_SEED == 20261105)
    check("one permutation per task", I.guard_permutation("lambada", subtasks) != order)
    head = [subtasks[i] for i in order[:300]]
    check("the first 300 are stratified", abs(head.count("a") - 180) <= 2 and abs(head.count("b") - 90) <= 2 and abs(head.count("c") - 30) <= 2)
    reads = I.guard_reads(order)
    check("round, held-out and proxy reads", len(reads["round"]) == 300 and len(reads["sealed"]) == 2000 and reads["sealed"][:300] == reads["round"]
          and len(reads["guard_proxy"]) == 100 and not set(reads["guard_proxy"]) & set(reads["sealed"]))
    raises("a retained task under 2,100", I.SupplyError, lambda: I.guard_reads(order[:2099]))


def test_smoke_set():
    built, committed = I.smoke_items(25), I.load_set(I.SMOKE_PATH)
    check("the committed smoke set equals its builder", built == committed)
    check("300 items at 25 per task", len(committed) == 300 and len(I.load_smoke(12)) == 144 and all(x["stratum"] == "smoke" for x in committed))
    check("smoke words suit every task", all(I.can_swap(w) for w in I.SMOKE_WORDS))


def test_sources(sources: pathlib.Path):
    paths = {"unigram": sources / "unigram_freq.csv", "alpha": sources / "words_alpha.txt", "train_words": sources / "train_words.txt",
             "train_rand": sources / "train_rand_words.txt", "cute_data": sources / "cute_data", "train_sentences": sources / "train_sentences.txt"}
    stories = ["Tom saw a red kite today. " + I.SMOKE_SENTENCES[0] + " Go now. It flew over the old barn and home again!"]
    pool = I.build_pool(paths, stories)
    check("pool counts reproduce the spec's", pool["counts"] == I.POOL_COUNTS, pool["counts"])
    check("fresh sentences drop training sentences and failed filters", pool["sentences"] == ["It flew over the old barn and home again!", "Tom saw a red kite today."], pool["sentences"])
    check("inserted words stay in CUTE's top 1,000", len(pool["vocab"]) == 1000 and "the" in pool["vocab"])
    words = {w for w, _ in pool["words"]}
    check("no published test word is in the pool", not words & I.test_words(I.read_unigram(paths["unigram"]), paths["cute_data"]))
    check("smoke words sit outside the pool", not words & set(I.SMOKE_WORDS))
    train = set((sources / "train_sentences.txt").read_text().split("\n"))
    check("smoke sentences are training sentences", set(I.SMOKE_SENTENCES) <= train)
    mt, md = I.moses()
    check("smoke sentences suit every task", all(I.keep_sentence(s) and I.can_swap_words(s, mt) for s in I.SMOKE_SENTENCES))
    for path in sorted((sources / "cute_data").glob("*.tsv")):
        task = path.stem.replace("_rand", "")
        if task in I.TASKS_CHAR:
            check(f"label rule on {path.name}", all(I.char_label(task, r[:-1]) == r[-1] for r in I.read_tsv(path)))
        elif task in I.TASKS_WORD:
            check(f"label rule on {path.name}", all(I.word_label(task, r[:-1], mt, md) == r[-1] for r in I.read_tsv(path)))


# ------------------------------------------------------------------------------------------------ scorers
CTX = 'Spell out the word " cat ". Answer: "'


def test_decode_stops():
    gold = " c a t"
    right = ids_of(gold)
    item_ = item(CTX, gold)
    row = Z.decode(scripted(CTX, right), FakeTok(), item_)
    check("a right answer scores right", row["correct"] and row["stop"] == "L" and row["generated"] == gold.encode())
    check("row fields of §6", set(row) == set(Z.ROW_FIELDS) and row["first_error"] is None and row["prompt"] == CTX.encode())
    check("per-byte reads", len(row["gold_prob"]) == 6 and row["gold_rank"] == [1] * 6 and min(row["gold_prob"]) > 0.99)
    boundary = [k + Z.BOUNDARY for k in right]
    row = Z.decode(scripted(CTX, boundary), FakeTok(), item_)
    check("boundary forms fold to the same bytes", row["correct"] and len(row["boundaries"]) >= 6)
    extra = Z.decode(scripted(CTX, right + ids_of("zzz")), FakeTok(), item_)
    check("L bytes and no more", extra["generated"] == gold.encode() and extra["correct"])
    wrong = Z.decode(scripted(CTX, right[:3] + ids_of("q") + right[4:]), FakeTok(), item_)
    check("a wrong byte", not wrong["correct"] and wrong["first_error"] == 3 and wrong["stop"] == "L" and wrong["gold_rank"][3] > 1)
    for classes, stop, n in (([1], "eos", 0), ([261], "eos", 0), ([3], "special:3", 0), ([263], "special:3", 0), ([0], "special:0", 0),
                             ([260], "special:0", 0), ([2], "special:2", 0), ([262], "special:2", 0), (right[:2] + [1], "eos", 2), (right[:2] + [263], "special:3", 2)):
        row = Z.decode(scripted(CTX, classes), FakeTok(), item_)
        check(f"class {classes[-1]} scores wrong with no raise", row["stop"] == stop and not row["correct"] and len(row["generated"]) == n and row["first_error"] == n)
    short = Z.decode(scripted(CTX, right[:-1] + [1]), FakeTok(), item_)
    check("fewer than L is incorrect", not short["correct"] and short["first_error"] == 5)


def no_low_stop(model, item_: dict):
    """The negative control: the same run with a stop that only counts bytes."""
    class CountOnly:
        def __call__(self, input_ids, scores, **kw):
            return torch.tensor([input_ids.shape[1] - 2 >= len(item_["gold"])], dtype=torch.bool)
    x = torch.tensor([Z.prompt_ids(FakeTok(), item_["context"])])
    return model.generate(x, max_new_tokens=len(item_["gold"]) + 8, do_sample=False, stopping_criteria=[CountOnly()], logits_processor=[])


def test_stop_controls():
    gold = " c a t"
    x = item(CTX, gold)
    for k, where in ((3, "modeling_bolmo.py:1349"), (263, "modeling_bolmo.py:1349"), (2, "tokenization_bolmo.py:235"), (262, "tokenization_bolmo.py:235")):
        try:
            no_low_stop(scripted(CTX, [k]), x)
        except AssertionError as e:
            check(f"without the stop, class {k} hits {where}", where in str(e), str(e))
            continue
        raise AssertionError(f"FAILED class {k} ran on with no stop")
    seen = []

    class Spy(Z.ByteStop):
        calls = 0

        def __call__(self, input_ids, scores, **kw):
            self.calls += 1
            seen.append(input_ids.tolist())
            return super().__call__(input_ids, scores, **kw)
    stop = Spy(6)
    model = scripted(CTX, ids_of(gold))
    x_ids = torch.tensor([Z.prompt_ids(FakeTok(), CTX)])
    model.generate(x_ids, max_new_tokens=14, do_sample=False, stopping_criteria=[stop], logits_processor=[])
    check("criteria see folded ids from the second-last prompt id", seen[-1][0][:2] == x_ids[0, -2:].tolist() and len(seen[-1][0]) == 8)
    check("the criterion is copied, so it cannot report the stop back", len(seen) == 7 and stop.calls == 0)
    check("ByteStop fires at len − 2 ≥ L", bool(Z.ByteStop(2)(torch.tensor([[9, 9, 9, 9]]), None)) and not bool(Z.ByteStop(3)(torch.tensor([[9, 9, 9, 9]]), None)))
    check("ByteStop fires below 4", all(bool(Z.ByteStop(9)(torch.tensor([[9, 9, k]]), None)) for k in (0, 1, 2, 3)) and not bool(Z.ByteStop(9)(torch.tensor([[9, 9, 4]]), None)))
    raises("more than L ids are an instrument fault", AssertionError, lambda: Z.split_stop(ids_of(gold) + [Z.OFFSET], len(gold)))
    raises("ids outside the fold are an instrument fault", AssertionError, lambda: Z.split_stop([300], 3))
    raises("short with no stop is an instrument fault", AssertionError, lambda: Z.split_stop(ids_of(" c"), 6))


def test_utf8():
    context = 'Spell out the word " café ". Answer: "'
    gold = " caf é".replace(" é", "é")
    model = scripted(context, ids_of(gold))
    row = Z.decode(model, FakeTok(), item(context, gold))
    check("L is in bytes", len(row["gold"]) == len(gold.encode()) and len(row["gold"]) == len(gold) + 1 and row["correct"])


def test_strict():
    del_item = item('Delete every instance of " t " in " cat ". Answer: "', " ca", task="del_char")
    word = ids_of(" cat ")
    closed = ids_of(' ca "')
    copied = scripted(del_item["context"], word)
    check("copying the word passes decode", Z.decode(copied, FakeTok(), del_item)["correct"])
    check("decode_strict shows the copying shortcut", not Z.decode_strict(copied, FakeTok(), del_item)["correct"])
    check("the published close passes decode_strict", Z.decode_strict(scripted(del_item["context"], closed), FakeTok(), del_item)["correct"])
    yes = item('Is there a " c " in " cat "? Answer: "', "Yes", task="contains_char")
    check("Yes closes with one byte", Z.decode_strict(scripted(yes["context"], ids_of('Yes"')), FakeTok(), yes)["correct"] and Z.closing(yes) == '"')
    check("a spaced answer closes with two bytes", Z.closing(del_item) == ' "')


def test_cache():
    model = FakeBolmo(1)
    x = item(CTX, " c a t")
    fresh = Z.joint(FakeBolmo(1), FakeTok(), CTX)
    Z.decode(model, FakeTok(), x)
    check("decode frees the cache", not model.model.local_encoder.has_cache and not model.model.local_decoder.has_cache)
    check("G-IDENT logic: joint after decode equals a fresh process", Z.joint(model, FakeTok(), CTX) == fresh)
    y = torch.tensor([Z.prompt_ids(FakeTok(), CTX)])
    model.generate(y, max_new_tokens=9, do_sample=False, stopping_criteria=[Z.ByteStop(1)], logits_processor=[])
    raises("a forward with the cache left prepared raises", AssertionError, lambda: Z.joint(model, FakeTok(), CTX))


def test_head_patches(tmp: pathlib.Path):
    x = [item(CTX, " c a t", i=i) for i in range(4)]
    for k, stop in ((3, "special:3"), (1, "eos"), (263, "special:3"), (261, "eos")):
        model = FakeBolmo(2)
        state = M.state_of(model)
        patch = E.force_class_patch(state, k, torch.ones(H_SIZE))
        M.validate(patch, M.keys_shapes(state), 10 ** 6)
        patch.write(tmp / f"force{k}")
        M.load_state(model, M.apply(state, M.Patch.read(tmp / f"force{k}")))
        _, tot = Z.score_set(model, FakeTok(), x, Z.decode)
        check(f"a head patch forcing class {k} scores wrong with no raise", tot["C"] == 0.0 and tot["stops"] == {stop: 4}, tot["stops"])
    echo = Z.EchoProgram(FakeBolmo(2))
    _, tot = Z.score_set(echo, FakeTok(), x, Z.decode)
    check("a program that echoes the prompt scores 0", tot["C"] == 0.0 and tot["stops"] == {"L": 4} and E.echo_read(FakeBolmo(2), FakeTok(), x) == 0.0)
    raises("the echo check fails on an item the echo gets right", AssertionError, lambda: E.echo_read(FakeBolmo(2), FakeTok(), [item(CTX, CTX[:6])]))


def test_token_decode():
    model, tok = FakeToken(), FakeTokenTok()
    gold = " the cat"
    x = item("Word: ", gold)
    model.script = [300] + [ord(c) for c in " cat"] + [ord("!")] * 3
    row = Z.token_decode(model, tok, x)
    check("token_decode compares the first L bytes through the map", row["correct"] and row["stop"] == "L" and row["generated"][:8] == gold.encode())
    model.script = [ord(c) for c in " the"] + [300]
    row = Z.token_decode(model, tok, item("Word: ", " thex"))
    check("a token past L still counts its bytes", row["stop"] == "L" and not row["correct"] and row["first_error"] == 4)
    model.script = [300]
    crossing = Z.token_decode(model, tok, item("Word: ", " th"))
    check("a token that crosses L still scores on the first L bytes", crossing["correct"] and crossing["generated"] == b" the")
    model.script = [ord(" ")] + [301]
    row = Z.token_decode(model, tok, x)
    check("EOS on a token model", row["stop"] == "eos" and not row["correct"])
    model.script = [303]
    check("an added token stops", Z.token_decode(model, tok, x)["stop"] == "special:303")
    model.script = [400]
    check("an unused row stops", Z.token_decode(model, tok, x)["stop"] == "special:400")
    seen = {}
    real = model.generate

    def spy(y, **kw):
        seen["first"] = int(y[0, 0])
        return real(y, **kw)
    model.generate = spy
    Z.token_decode(model, tok, x, bos=True)
    with_bos = seen["first"]
    Z.token_decode(model, tok, x, bos=False)
    check("the BOS switch", with_bos == 301 and seen["first"] == ord("W"))
    table = Z.unicode_to_byte()
    check("the byte table is a bijection", sorted(table.values()) == list(range(256)))
    check("the byte table reads as `tokenization_bolmo.py`", table["Ġ"] == 32 and table["a"] == 97 and table["Ā"] == 0 and table["ġ"] == 127 and table["Ń"] == 173 and table["ÿ"] == 255)


def test_decode_tf():
    """The teacher-forced scorer (SPEC §3.3, v2.5): fields, pass counts, the stop rule and determinism. Its answer against
    `decode` is `test_decode_tf_known`'s, on a fake whose forward and `generate` agree."""
    x = item(CTX, " c a t")
    n_prompt = len(Z.prompt_ids(FakeTok(), CTX))
    row = Z.decode_tf(FakeBolmo(1), FakeTok(), x)
    check("decode_tf: row fields", set(Z.ROW_FIELDS) <= set(row) and {"tf_passes", "tf_stable", "tf_bit_at", "bytes_only_correct"} <= set(row))
    check("decode_tf: passes and convention", 1 <= row["tf_passes"] <= 3 and row["tf_bit_at"] == "next" and isinstance(row["tf_stable"], bool))
    check("decode_tf: reads per byte", len(row["gold_prob"]) == 6 and len(row["gold_rank"]) == 6 and len(row["gen_prob"]) == 6)
    check("decode_tf: correct is the whole answer", row["correct"] == (row["generated"] == row["gold"] and row["stop"] == "L"))
    check("decode_tf: boundaries name positions", all(0 <= b < n_prompt + 7 for b in row["boundaries"]))
    raises('decode_tf: the old convention "same" is refused', AssertionError, lambda: Z.decode_tf(FakeBolmo(1), FakeTok(), x, bit_at="same"))
    stopper = FakeBolmo(1)
    with torch.no_grad():
        stopper.lm_head.weight[1] = 100.0            # <eos> wins at every position
    row = Z.decode_tf(stopper, FakeTok(), x)
    check("decode_tf: a stop class winning first reads as a stop", row["stop"] == "eos" and row["generated"] == b"" and not row["correct"] and row["first_error"] == 0)
    check("decode_tf: the failing input reads bytes only", isinstance(row["bytes_only_correct"], bool))
    check("decode_tf: a fresh model agrees with itself", Z.decode_tf(FakeBolmo(1), FakeTok(), x)["gold_prob"] == Z.decode_tf(FakeBolmo(1), FakeTok(), x)["gold_prob"])
    raises("decode_tf: an unknown convention", AssertionError, lambda: Z.decode_tf(FakeBolmo(1), FakeTok(), x, bit_at="other"))


def test_decode_tf_known():
    """The teacher-forced scorer against a known answer. On `ParseBolmo` the forward and `generate` agree, so on an item whose gold
    is `decode`'s own output, `decode_tf` must give that output on `decode`'s parse. Registered failing inputs: the two old rules,
    under which `results/bytegraft/look2/1/twin` scored 0 on every item, must miss it. An item that needs more forwards than
    `passes` must say so in `tf_stable`."""
    tok, n_prompt = FakeTok(), len(Z.prompt_ids(FakeTok(), CTX))
    model = ParseBolmo(4)
    known = item(CTX, Z.decode(model, tok, item(CTX, " c a t"))["generated"].decode("ascii"))
    L = len(known["gold"])
    d, t = Z.decode(model, tok, known), Z.decode_tf(model, tok, known)
    check("known answer: decode's own output scores right under decode, with a boundary on the last prompt byte",
          d["correct"] and n_prompt - 1 in d["boundaries"], d["boundaries"][-L - 2:])
    check("known answer: decode_tf produces it, the same bytes as decode", t["correct"] and t["tf_stable"] and t["generated"] == d["generated"] == known["gold"].encode(),
          (t["generated"], d["generated"]))
    check("known answer: decode_tf builds decode's parse", [b for b in t["boundaries"] if b < n_prompt + L] == [b for b in d["boundaries"] if b < n_prompt + L])
    check("known answer: the same gold probabilities", max(abs(a - b) for a, b in zip(t["gold_prob"], d["gold_prob"])) < 1e-6)
    for name, distort in (("the last prompt byte without a boundary", last_false), ("each bit one position early", one_early)):
        bad = Z.decode_tf(Misparse(4, n_prompt, distort), tok, known)
        check(f"registered failing input, {name}: decode_tf misses the known answer", not bad["correct"], bad["generated"])
    slow = ParseBolmo(9)
    known = item(CTX, Z.decode(slow, tok, item(CTX, " c a t"))["generated"].decode("ascii"))
    short, enough = Z.decode_tf(slow, tok, known), Z.decode_tf(slow, tok, known, passes=len(known["gold"]) + 1)
    check("an item that needs more than 3 forwards saves tf_stable False", Z.decode(slow, tok, known)["correct"] and not short["tf_stable"] and not short["correct"])
    check("with L + 1 forwards the same item reads decode's answer", enough["tf_stable"] and enough["correct"])


def test_forward_reads():
    model, tok = FakeBolmo(1), FakeTok()
    x = item(CTX, " c a t")
    row = Z.ffold(model, tok, x)
    ids = Z.prompt_ids(tok, CTX) + ids_of(" c a t") + [Z.NEWLINE_ID]
    with torch.no_grad():
        logits = model(torch.tensor([ids]), use_cache=False).logits[0]
    start = len(Z.prompt_ids(tok, CTX)) - 1
    p = Z.fold_probs(logits[start:start + 6])
    check("ffold reads the fold at the continuation", row["gold_prob"][0] == float(p[0, ids_of(" ")[0]]) and len(row["gold_prob"]) == 6)
    check("ffold is true only on all bytes", row["correct"] == (p.argmax(-1).tolist() == ids_of(" c a t")))
    mask = [True] + [False] * (len(ids) - 1)
    forced = Z.ffold(model, tok, x, mask=[True] * len(ids))
    check("a mask changes the read", Z.ffold(model, tok, x, mask=mask)["gold_prob"] != forced["gold_prob"])
    raises("a mask of the wrong length", AssertionError, lambda: Z.ffold(model, tok, x, mask=[True]))
    raises("a mask with position 0 False", AssertionError, lambda: Z.ffold(model, tok, x, mask=[False] * len(ids)))
    single = torch.zeros(520)
    single[10], single[270] = 1.0, 2.0
    plain = torch.softmax(single, -1)
    check("the fold sums both forms of a byte", Z.fold_probs(single).shape[0] == 260 and abs(float(Z.fold_probs(single)[10]) - float(plain[10] + plain[270])) < 1e-6)
    flat = FakeBolmo(1)
    flat.lm_head.weight.data.zero_()
    check("joint on a uniform head is log2 520", abs(Z.joint(flat, tok, "hello there") - math.log2(520)) < 1e-5)
    text = "hello there"
    x_ids = torch.tensor([Z.prompt_ids(tok, text) + [Z.NEWLINE_ID]])
    z = Z.predictor_mask(model, x_ids)
    with torch.no_grad():
        lg = model(x_ids, boundary_mask=z, use_cache=False).logits[0]
    n = len(text)
    logp = torch.log_softmax(lg, -1)
    by_hand = -sum(float(logp[t, x_ids[0, t + 1] + 260 * int(z[0, t + 1])]) for t in range(n)) / math.log(2) / n
    check("joint by hand, 520 classes, no fold", abs(Z.joint(model, tok, text) - by_hand) < 1e-4)
    folded = -sum(float(torch.log(Z.fold_probs(lg[t])[x_ids[0, t + 1]])) for t in range(n)) / math.log(2) / n
    check("the fold is below the joint code length", folded <= by_hand + 1e-6)
    other = [True] * (len(text) + 2)
    check("joint takes a parse", Z.joint(model, tok, text, mask=other) != Z.joint(model, tok, text))
    raises("the tokenizer byte rule", AssertionError, lambda: Z.prompt_ids(SimpleNamespace(bos_token_id=1, encode=lambda t, add_special_tokens: [99]), "a"))


def fake_rows(grid: dict) -> list:
    """{(unit, task): correct}"""
    return [{"id": f"{u}:{t}", "unit": u, "task": t, "correct": bool(c), "gold": b"x", "stop": "L"} for (u, t), c in grid.items()]


def yes_no_rows(yes_right: int, yes_wrong: int, no_right: int, no_wrong: int) -> list:
    rows = []
    for gold, right, wrong in ((b"Yes", yes_right, yes_wrong), (b"No", no_right, no_wrong)):
        rows += [{"correct": True, "gold": gold, "stop": "L", "task": "contains_char"}] * right + [{"correct": False, "gold": gold, "stop": "L", "task": "contains_char"}] * wrong
    return rows


def test_totals():
    check("adjusted, an always-Yes reads 0", Z.adjusted(yes_no_rows(50, 0, 0, 50)) == 0.0)
    check("adjusted, a perfect reader reads 100", Z.adjusted(yes_no_rows(50, 0, 50, 0)) == 100.0)
    check("adjusted, 90 and 70 read 60", abs(Z.adjusted(yes_no_rows(90, 10, 70, 30)) - 60.0) < 1e-9)
    check("adjusted has a floor at 0", Z.adjusted(yes_no_rows(10, 90, 10, 90)) == 0.0)
    check("adjusted with one class absent reads no value", Z.adjusted(yes_no_rows(10, 0, 0, 0)) is None)
    rows = yes_no_rows(50, 0, 0, 50) + [{"correct": True, "gold": b"x", "stop": "L", "task": "spell"}] * 2
    t = Z.totals(rows)
    check("C is the mean over tasks, not over rows", t["C"] == 75.0 and t["tasks"]["spell"] == 100.0 and t["n_tasks"] == 2 and t["adjusted"]["contains_char"] == 0.0)
    always_yes_gain = Z.adjusted(yes_no_rows(50, 0, 0, 50)) - Z.adjusted(yes_no_rows(30, 20, 30, 20))
    check("an always-Yes patch reads adjusted gain at or below 0", always_yes_gain <= 0)
    tf = [{"correct": c, "gold": b"x", "stop": "L", "task": t, "tf_stable": s} for c, t, s in
          ((True, "spell", True), (False, "spell", False), (False, "spell", False), (True, "del_char", True), (False, "del_char", True))]
    t = Z.totals(tf)
    check("decode_tf totals: C over all items, C over the stable ones and the unstable count beside it (review U5)",
          abs(t["C"] - (100 / 3 + 50) / 2) < 1e-9 and t["C_stable"] == 75.0 and t["unstable"] == 2, t)
    check("decode_tf totals: with no stable item C_stable reads no value; decode rows carry neither field",
          Z.totals([{**r, "tf_stable": False} for r in tf])["C_stable"] is None and "unstable" not in Z.totals(rows))
    seen = []
    model = scripted(CTX, ids_of(" c a t"))
    Z.score_set(model, FakeTok(), [item(CTX, " c a t")], Z.decode, on_row=seen.append)
    check("on_row runs inside the loop", len(seen) == 1)


def test_bootstrap():
    tasks = I.TASKS
    units = [f"w{i}" for i in range(40)]
    words = [u for u in units[:20]]
    keys = [(u, t) for u in units for t in tasks if (u in words) == (t in I.TASKS_CHAR)]
    rng = random.Random(0)
    a = {k: rng.random() < 0.5 for k in keys}
    same = Z.bootstrap_pair(fake_rows(a), fake_rows(a), n=200, seed=1)
    check("identical patches give D = 0", same["d"] == 0.0 and same["lo"] == 0.0 and same["hi"] == 0.0 and same["se"] == 0.0)
    check("identical patches read p = 1", same["p"] == 1.0)
    b = {k: False for k in keys}
    win = Z.bootstrap_pair(fake_rows({k: True for k in keys}), fake_rows(b), n=200, seed=1)
    check("a planted gain of 100", win["d"] == 100.0 and win["p"] == 1 / 201)
    gain = {k: int(k[0][1:]) % 2 == 0 for k in keys}
    clustered = Z.bootstrap_pair(fake_rows(gain), fake_rows(b), n=2000, seed=2)
    independent = {k: rng.random() < 0.5 for k in keys}
    plain = Z.bootstrap_pair(fake_rows(independent), fake_rows(b), n=2000, seed=2)
    check("a word's tasks resample together", clustered["se"] > 1.5 * plain["se"], (clustered["se"], plain["se"]))
    check("the seed fixes the draws", Z.bootstrap_pair(fake_rows(gain), fake_rows(b), n=300, seed=3) == Z.bootstrap_pair(fake_rows(gain), fake_rows(b), n=300, seed=3))
    check("the interval holds D", clustered["lo"] <= clustered["d"] <= clustered["hi"])
    lone = {(u, t): rng.random() < 0.5 for u in ("w0", "w1") for t in I.TASKS_CHAR}
    lone.update({(f"s{i}", t): rng.random() < 0.5 for i in range(40) for t in I.TASKS_WORD})
    Z.bootstrap_pair(fake_rows(lone), fake_rows({k: False for k in lone}), n=500, seed=4)
    check("words and sentences resample separately, so a small stratum stays", True)
    raises("pairs need the same items", AssertionError, lambda: Z.bootstrap_pair(fake_rows(a), fake_rows(a)[:-1]))
    check("the OLMES command is pinned", all(s in Z.olmes_command("final_1b", ["cute"], "/x", 1, True, {"revision": Z.CUTE_REVISION}) for s in ("--revision", M.PINS["final_1b"]["revision"], "cute"))
          and Z.CUTE_REVISION.startswith("34e3d23"))


# ------------------------------------------------------------------------------------------------ gradient path and fit
def doc_row(i: int) -> dict:
    word = ["alpha", "bravo", "delta", "tango", "lemur", "mango", "piano", "quart"][i % 8]
    return B.cute_style_row(f"c{i}", f'Question: Spell out the word " {word} ".\nAnswer: " {" ".join(word)} ".')


def test_padding():
    model = FakeBolmo(1)
    row = doc_row(0)
    check("the answer span sits after the opening quote", bytes(i - 4 for i in row["ids"][row["answer"][0]:row["answer"][1]]).startswith(b" a l p h a"))
    b, t = B.positions([row])
    check("logits[t] predicts id t + 1", int(t[0]) + 1 == row["answer"][0] and len(t) == row["answer"][1] - row["answer"][0])
    ids, mask = B.pad_rows(model, [list(range(5, 69))])
    check("a row of 64 still gets a pad byte", ids.shape[1] == 128)
    lengths = [30, 50, 64]
    rows = [[Z.BOS] + [10 + (i * 7 + n) % 200 for i in range(n - 1)] for n in lengths]
    ids, mask = B.pad_rows(model, rows)
    check("rows pad to a multiple of 64", ids.shape[1] % 64 == 0 and all(ids[i, n:].eq(0).all() for i, n in enumerate(lengths)))
    check("equal patch counts after padding", mask.sum(1).min() == mask.sum(1).max())
    raw = Z.predictor_mask(model, ids)
    check("each row keeps its parse on real bytes", all(torch.equal(mask[i, :n], raw[i, :n]) for i, n in enumerate(lengths)))
    unequal = mask.clone()
    unequal[0, -1] = not bool(mask[0, -1])
    check("unequal patch counts move the logits in the fake", not torch.equal(model(ids, boundary_mask=mask).logits[1:], model(ids, boundary_mask=unequal).logits[1:]))
    report = E.batch_check(model, rows)
    check("T10: an equal-patch batch equals batch 1", report["passed"] and report["equal_patches_gap"] < 1e-5, report)
    model.shift = 0.0
    check("T10: a batch check whose failing input moves nothing does not pass", not E.batch_check(model, rows)["passed"])
    check("equal_patches reports no room", B.equal_patches(torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool), [4, 1]) is not None
          and B.equal_patches(torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool), [4, 4]) is None)


def test_grad_pass():
    model = FakeBolmo(1)
    ids = Z.prompt_ids(FakeTok(), CTX) + ids_of(" c a t") + [Z.NEWLINE_ID]
    t = len(ids) - 3
    model.train()
    raises("train() asserts S % 64 == 0", AssertionError, lambda: model(torch.tensor([ids[:65]])))
    model.eval()
    before = {n: p.requires_grad for n, p in model.named_parameters()}
    modes = []

    def noted(logits, x, mask):
        modes.append(model.training)
        return E.answer_loss(t)(logits, x, mask)
    grads = B.grad_pass(model, {"rows": [ids]}, noted, [E.MLSTM_WEIGHT, E.BODY_WEIGHT])
    check("grad_pass runs in train()", modes == [True])
    check("gradient flows through the cell to the body at the last position", float(grads[E.MLSTM_WEIGHT].norm()) > 0 and float(grads[E.BODY_WEIGHT].norm()) > 0)
    check("grad_pass restores mode and flags", not model.training and before == {n: p.requires_grad for n, p in model.named_parameters()})
    check("grad_pass leaves no gradient behind", all(p.grad is None for p in model.parameters()))
    check("grad_pass returns only names asked for", set(grads) == {E.MLSTM_WEIGHT, E.BODY_WEIGHT})
    tail_ids = ids
    while len(tail_ids) % 16 != 5:
        tail_ids = tail_ids[:-1]
    check("failing input: a tail position in eval() reads zero through the cell", E.tail_gradient(model, tail_ids, len(tail_ids) - 2) == 0.0)
    fd = E.finite_difference(model, ids, t)
    check("finite difference agrees with autograd within 10%", fd["passed"], fd)
    bad = E.fd_agrees(fd["fd"] * 1.5, fd["autograd"])
    check("the finite-difference read can fail", not bad and not E.fd_agrees(1.0, 0.0))


def test_losses():
    a, b = torch.randn(5, 520), torch.randn(5, 520)
    check("KL of a model with itself is 0", abs(float(B.kl_top(a, a))) < 1e-5 and abs(float(B.kl_full(a, a))) < 1e-5)
    check("KL is positive on a mismatch", float(B.kl_full(a, b)) > 0)
    a2 = torch.full((1, 520), -50.0)
    a2[0, :32] = 0.0
    b2 = torch.zeros((1, 520))
    check("top-32 KL reads the teacher's top classes", abs(float(B.kl_top(a2, b2)) - math.log(520 / 32)) < 1e-3)
    fused = B.targets(torch.tensor([[9, 10, 11]]), torch.tensor([[True, False, True]]), torch.tensor([0, 0]), torch.tensor([0, 1]))
    check("the fit's target is the fused class on the model's parse", fused.tolist() == [10, 11 + 260])
    steps = 100
    lrs = [B.schedule(i, steps, 1.0, 0.1) for i in range(steps)]
    check("warmup 10%, linear to 0", abs(lrs[9] - 1.0) < 1e-9 and lrs[-1] == 0.0 and lrs[0] == 0.1 and all(x >= y for x, y in zip(lrs[10:], lrs[11:])))
    check("LR grid and betas", B.LR_GRID == (1e-6, 1e-5, 1e-4) and B.DEFAULTS["betas"] == (0.9, 0.95) and B.DEFAULTS["clip"] == 0.5)
    check("loss weights", B.DEFAULTS["w_kl"] == 1.0 and B.DEFAULTS["w_anchor"] == 0.2 and B.DEFAULTS["w_ce"] == 0.5)


def test_fit():
    model = FakeBolmo(1)
    s_state = M.state_of(model)
    d_c = [doc_row(i) for i in range(8)]
    d_o = [B.ordinary_row(f"o{i}", "An ordinary line of text that runs on for a while. " * 2) for i in range(4)]
    teacher = {"F": FakeBolmo(2), "S": FakeBolmo(1)}
    shapes = dict(model.named_parameters())
    support = {"lm_head.weight": torch.randperm(shapes["lm_head.weight"].numel())[:32].sort().values,
               E.MLSTM_WEIGHT: torch.randperm(shapes[E.MLSTM_WEIGHT].numel())[:16].sort().values}
    base = {"steps": 4, "batch_c": 4, "batch_o": 2, "lr": 0.0}
    rec = B.fit(model, support, teacher, d_c, d_o, base)
    check("identity: LR 0 leaves weights equal by hash", M.state_root(M.state_of(model)) == M.state_root(s_state) and rec["changed_entries"] == 0)
    rec = B.fit(model, {}, teacher, d_c, d_o, {**base, "lr": 0.1})
    check("failing input: a zero-size mask changes nothing", M.state_root(M.state_of(model)) == M.state_root(s_state) and rec["changed_entries"] == 0 and rec["patch"].size() == 0)
    ce = {"w_kl": 0.0, "w_anchor": 0.0, "w_ce": 1.0, "lr": 0.05, "steps": 20, "batch_c": 8, "warmup": 0.1}
    rec = B.fit(model, support, {}, d_c, [], ce)
    check("20 steps lower CE on a tiny set", rec["rows"][-1]["ce"] < rec["rows"][0]["ce"], (rec["rows"][0]["ce"], rec["rows"][-1]["ce"]))
    check("realized changed entries equal the mask", rec["changed_entries"] == rec["mask_size"] == 48)
    check("the patch replays to the fitted weights", M.state_root(M.apply(s_state, rec["patch"])) == M.state_root(M.state_of(model)))
    M.validate(rec["patch"], M.keys_shapes(s_state), 48)
    check("the patch size is the mask", rec["patch"].size() == 48)
    check("nothing moved off the support", all(torch.equal(M.state_of(model)[k], s_state[k]) for k in s_state if k not in support))
    M.load_state(model, s_state)
    embedding = "model.local_encoder.byte_embedding.weight"
    idle = torch.tensor([ord("\"") + Z.OFFSET, 519]) * H_SIZE  # the quote's row is read; class 519 is no input id, so its gradient is 0
    check("weight decay is 0: an entry with no gradient holds still", B.fit(model, {embedding: idle}, {}, d_c, [], ce)["changed_entries"] == 1)
    check("rows log the group", {"step", "lr", "ce", "grad_norm", "update_norm", "data_ids", "grad_norm_tensor"} <= set(rec["rows"][0]) and rec["data_ids"])
    M.load_state(model, s_state)
    full = dict(base, lr=1e-2, steps=4)
    rec = B.fit(model, support, teacher, d_c, d_o, full)
    check("the three terms all read", {"kl", "ce", "anchor"} <= set(rec["rows"][0]) and rec["rows"][0]["anchor"] < 1e-3)
    check("budget in padded bytes", rec["bytes"] > 0)
    M.load_state(model, s_state)
    pred = "model.local_encoder.boundary_predictor_module.q_proj_layer.weight"
    rec = B.fit(model, {pred: torch.tensor([0, 1, 2]), "lm_head.weight": support["lm_head.weight"]}, teacher, d_c, d_o, full)
    check("SPEC C63: the boundary predictor's entries get no gradient, so a fit from S leaves them at S's values, drops them from the patch and "
          "from N, and records them", rec["no_gradient_tensors"] == {pred: {"support_entries": 3, "dropped_at_S_value": 3, "kept_untrained": 0}}
          and torch.equal(M.state_of(model)[pred], s_state[pred]) and rec["patch"].size() == 32 and pred not in {op["tensor"] for op in rec["patch"].ops},
          rec["no_gradient_tensors"])
    M.load_state(model, s_state)
    with torch.no_grad():
        dict(model.named_parameters())[pred].view(-1)[:3] += 0.25      # a written patch's values there: the fit starts from S + P
    written = M.state_of(model)[pred].clone()
    rec = B.fit(model, {pred: torch.tensor([0, 1, 2]), "lm_head.weight": support["lm_head.weight"]}, teacher, d_c, d_o, full)
    check("SPEC C63: from S + P, where P holds values in the predictor, the fit cannot train them either; the patch keeps P's values, N counts them, "
          "and the record says they were kept untrained", rec["no_gradient_tensors"][pred] == {"support_entries": 3, "dropped_at_S_value": 0, "kept_untrained": 3}
          and torch.equal(M.state_of(model)[pred], written) and rec["patch"].size() == 35, rec["no_gradient_tensors"])
    M.load_state(model, s_state)
    raises("an index past the tensor", AssertionError, lambda: B.fit(model, {"lm_head.weight": torch.tensor([10 ** 7])}, {}, d_c, [], ce))
    raises("a repeated index", AssertionError, lambda: B.fit(model, {"lm_head.weight": torch.tensor([1, 1])}, {}, d_c, [], ce))
    M.load_state(model, s_state)
    calls = []

    def read(m):
        calls.append(1)
        return 1.0
    rec = B.fit(model, support, {}, d_c, [], {**ce, "steps": 8, "read_dev": read})
    check("dev reads at 25% and 50%, then flat for two reads stops", len(calls) == 2 and rec["stopped"] == "dev_flat" and rec["reads"][-1]["step"] == 4)
    M.load_state(model, s_state)
    climbing = iter([1.0, 2.0, 3.0])
    rec = B.fit(model, support, {}, d_c, [], {**ce, "steps": 8, "read_dev": lambda m: next(climbing)})
    check("a climbing dev runs to 100%", rec["stopped"] is None and [r["step"] for r in rec["reads"]] == [2, 4, 8])
    M.load_state(model, s_state)
    rec = B.fit(model, support, teacher, d_c, d_o, {**full, "steps": 4, "read_dev": lambda m: 0.0, "kl_line": -1.0})
    check("KL above its line stops", rec["stopped"] == "kl_line")
    M.load_state(model, s_state)
    rec = B.fit(model, support, {}, d_c, [], {**ce, "max_tokens": 1})
    check("the token budget stops", rec["stopped"] == "max_tokens" and len(rec["rows"]) == 1)
    M.load_state(model, s_state)
    gen = torch.Generator().manual_seed(0)
    shuffled = {k: torch.randperm(shapes[k].numel(), generator=gen)[:len(v)].sort().values for k, v in support.items()}
    rec = B.fit(model, shuffled, {}, d_c, [], ce)
    check("comparison: same size on a shuffled support runs", rec["mask_size"] == 48)


# ------------------------------------------------------------------------------------------------ results table
def entry(i: str, season: int = 1, round_k: int = 1, parents=(), tools=("gradient",), blob="b0", **kw) -> dict:
    return {"id": i, "season": season, "round": round_k, "parents": list(parents), "chain": ["x"], "tools": list(tools), "family": kw.pop("family", "f"),
            "N": 10, "recipe_blob": blob, **kw}


def board_root(tmp: pathlib.Path, name: str) -> pathlib.Path:
    root = tmp / name
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    return root


def test_classes(tmp: pathlib.Path):
    root = board_root(tmp, "classes")
    check("a script before the tag reads N", W.add_entry(root, entry("a")) == "N")
    raises("a missing parent is refused", W.BoardError, lambda: W.add_entry(root, entry("b", parents=["nope"])))
    raises("a repeated id is refused", W.BoardError, lambda: W.add_entry(root, entry("a")))
    raises("a stored class is refused", W.BoardError, lambda: W.add_entry(root, {**entry("b"), "class": "N"}))
    raises("an unknown tool class is refused", W.BoardError, lambda: W.add_entry(root, entry("b", tools=["vibes"])))
    raises("a script with no recipe hash is refused", W.BoardError, lambda: W.add_entry(root, entry("b", blob=None)))
    (root / "nonllm_1.json").write_text(json.dumps({"tag": "bytegraft-nonllm-1", "blobs": ["b0", "b1"]}))
    check("a fixed recipe reads N", W.add_entry(root, entry("c", parents=["a"], blob="b1")) == "N")
    check("the tag keeps earlier scripts N", {e["id"]: e["class"] for e in W.entries(root)}["a"] == "N")
    check("an LLM step reads L", W.add_entry(root, entry("l", tools=["LLM-written", "gradient"], blob=None)) == "L")
    check("ddmin on an L patch reads L", W.add_entry(root, entry("ddmin", parents=["l"], blob="b0")) == "L")
    check("a replay from an editor's record reads R", W.add_entry(root, entry("replay", blob="b9")) == "R")
    check("a fixed recipe with an R parent reads R", W.add_entry(root, entry("fr", parents=["replay"], blob="b0")) == "R")
    check("an L parent outranks an R parent", W.add_entry(root, entry("mix", parents=["replay", "l"], blob="b0")) == "L")
    check("a descendant of L stays L across generations", W.add_entry(root, entry("deep", parents=["ddmin"], blob="b1")) == "L")
    other = board_root(tmp, "classes2")
    (other / "nonllm_1.json").write_text(json.dumps({"tag": "t", "blobs": []}))
    check("a script not in the tag reads R", W.add_entry(other, entry("x", blob="b0")) == "R")


def test_carry():
    s, f = tiny_state(0), tiny_state(1)
    name = "lm_head.weight"
    mask = torch.zeros_like(s[name], dtype=torch.bool)
    mask.view(-1)[:12] = True
    p = {**s, name: torch.where(mask, f[name], s[name])}
    r = W.carry(s, p, f, n_null=50)
    check("mask ⊙ Δ reads 1", abs(r["carry"] - 1.0) < 1e-6 and r["reads"] == "carries")
    gen = torch.Generator().manual_seed(9)
    big = {k: torch.randn(4000, generator=gen) for k in ("a",)}
    base = {"a": torch.zeros(4000)}
    idx = torch.randperm(4000, generator=gen)[:400]
    fitted = torch.zeros(4000)
    fitted[idx] = torch.randn(400, generator=gen)
    n = W.carry(base, {"a": fitted}, big, n_null=200, seed=1)
    check("a fit with no Δ reads at the comparison level", n["reads"] == "adds" and n["carry"] < max(n["null_q95"] * 3, 0.02), n)
    partial = torch.zeros(4000)
    partial[:1000] = big["a"][:1000] + 1.5 * torch.randn(1000, generator=gen)
    r = W.carry(base, {"a": partial}, big, n_null=100, seed=2)
    check("above the shuffled comparison and under 0.5 reads adds", r["null_q95"] < r["carry"] < 0.5 and r["reads"] == "adds", r)
    one = torch.zeros(4000)
    one[7] = 1.0
    r = W.carry(base, {"a": one}, big, n_null=100, seed=2)
    check("above 0.5 and at the shuffled comparison reads adds", r["carry"] > 0.5 and r["carry"] <= r["null_q95"] and r["reads"] == "adds", r)
    u, v = torch.randn(8, 1), torch.randn(4, 1)
    lifted = {**s, name: (s[name].double() + u.double() @ v.double().T).float()}
    target = {**s, name: lifted[name]}
    check("lowrank reads on the expanded matrix", abs(W.carry(s, lifted, target, n_null=10)["carry"] - 1.0) < 1e-6)
    check("a repeat patch reads n/a", W.carry(s, {**s, M.LAYER_ORDER: torch.tensor([0])}, f)["reads"] == "n/a")
    check("an empty patch reads n/a", W.carry(s, s, f)["reads"] == "n/a")


def read_row(round_k, e, best, n, disc, diff):
    return {"round": round_k, "entry": e, "best": best, "n": n, "discordant": disc, "diff": diff}


def test_promotion(tmp: pathlib.Path):
    root = board_root(tmp, "promote")
    W.add_entry(root, entry("best", round_k=1))
    W.add_entry(root, entry("c", round_k=2))
    W.add_entry(root, entry("d", round_k=2))
    (root / "best.json").write_text(json.dumps({"best": "best"}))
    (root / "freeze2.json").write_text(json.dumps({"k": 1.2}))
    W.append_jsonl(root / "reads.jsonl", read_row(2, "c", "best", 2400, 600, 30.0))
    check("the selection-round read does not count", W.promote(root, 2) is None)
    W.append_jsonl(root / "reads.jsonl", read_row(3, "c", "best", 2400, 600, 2.0))
    check("a fresh read at z 1.6 does not promote", W.promote(root, 3) is None and 1.5 < W.pooled_z([read_row(3, "c", "best", 2400, 600, 2.0)], 1.2) < 1.7)
    W.append_jsonl(root / "reads.jsonl", read_row(4, "c", "best", 2400, 600, 4.0))
    rows = [read_row(3, "c", "best", 2400, 600, 2.0), read_row(4, "c", "best", 2400, 600, 4.0)]
    z = W.pooled_z(rows, 1.2)
    want = 3.0 / (1.2 * 100 * math.sqrt(1200) / 4800)
    check("pooled z by hand", abs(z - want) < 1e-9 and z > 2.6, z)
    check("a challenger passes at pooled z ≥ 2.6", W.promote(root, 4) == "c")
    check("the promotion is logged", json.loads((root / "best.json").read_text())["best"] == "c" and W.read_jsonl(root / "promotions.jsonl")[0]["new"] == "c")
    check("k scales z", W.pooled_z(rows, 2.4) == z / 2)
    check("no discordance reads 0", W.pooled_z([read_row(3, "c", "best", 10, 0, 0.0)], 1.0) == 0.0)
    for e in "wxyz":
        W.add_entry(root, entry(e, round_k=4))
        W.append_jsonl(root / "reads.jsonl", read_row(5, e, "c", 2400, 600, 1.0))
    raises("more than 3 challengers in a read", W.BoardError, lambda: W.promote(root, 5))
    eta = W.ladder_eta(0.25, 2400, 1.2)
    check("η = 2 × SE", abs(eta - 2 * 1.2 * 100 * math.sqrt(0.25 / 2400)) < 1e-12)
    shown = W.ladder([10.0, 10.8, 12.4, 12.5, 11.0, 20.0], 1.0)
    check("the Ladder shows only a gain above η", shown == [10.0, 10.0, 12.0, 12.0, 12.0, 20.0], shown)
    check("E[max] of 1 and 2", abs(W.expected_max(1)) < 1e-6 and abs(W.expected_max(2) - 0.5642) < 1e-3)


def test_rank():
    check("U ≤ 1 at 4 against 4 gives p = 0.029", abs(W.rank_test([9, 8, 7, 5], [6, 4, 3, 2]) - 2 / 70) < 1e-12)
    check("all above reads 1/70", abs(W.rank_test([9, 8, 7, 6], [5, 4, 3, 2]) - 1 / 70) < 1e-12)
    check("all below reads 1", W.rank_test([1, 2, 3, 4], [5, 6, 7, 8]) == 1.0)
    rng = np.random.default_rng(20261105)
    ok, faulty = 0, 0
    for _ in range(2000):
        draws = rng.normal(size=8)
        ok += W.rank_test(draws[:4].tolist(), draws[4:].tolist()) > 0.05
        ranked = np.sort(draws)
        faulty += W.rank_test(ranked[4:].tolist(), ranked[:4].tolist()) > 0.05
    check("G-DRY: 8 draws from one method pass in at least 95% of seeds", ok / 2000 >= 0.95, ok / 2000)
    check("G-DRY: an injected fault, the rule reading the top 4 as L, fails it", faulty / 2000 < 0.95, faulty / 2000)


def write_lesson(root: pathlib.Path, **kw):
    row = {"id": "q1", "round": 1, "entries": ["a"], "cause_tag": "size too small", "evidence": [{"file": "evidence.json", "key": "gain.top"}], "claim": "c",
           "predicted_effect": {"metric": "G_check", "value": 5.0, "interval": [3.0, 7.0], "gpu_s": 100.0}, "test_entry": "t1", "status": None}
    W.append_jsonl(root / "lessons.jsonl", {**row, **kw})


def test_lessons(tmp: pathlib.Path):
    root = board_root(tmp, "lessons")
    W.add_entry(root, entry("a", prediction={"metric": "G_check", "interval": [10.0, 20.0]}, G_check=2.0))
    (root / "evidence.json").write_text(json.dumps({"gain": {"top": 1.5}}))
    raises("a shortfall group with no row", W.BoardError, lambda: W.validate_lessons(root, 1))
    write_lesson(root)
    (root / "rounds" / "R2").mkdir(parents=True)
    raises("no plan", W.BoardError, lambda: W.validate_lessons(root, 1))
    (root / "rounds" / "R2" / "PLAN.md").write_text("# plan\nnothing here\n")
    raises("a plan with no test entry", W.BoardError, lambda: W.validate_lessons(root, 1))
    (root / "rounds" / "R2" / "PLAN.md").write_text("# plan\ntest_entry: t1\n")
    W.validate_lessons(root, 1)
    check("a clean round validates", True)
    write_lesson(root, id="q2", evidence=[{"file": "evidence.json", "key": "gain.nope"}])
    raises("a broken key", W.BoardError, lambda: W.validate_lessons(root, 1))
    (root / "lessons.jsonl").write_text("")
    write_lesson(root, evidence=[{"file": "gone.parquet", "key": "x"}])
    raises("a broken file", W.BoardError, lambda: W.validate_lessons(root, 1))
    (root / "lessons.jsonl").write_text("")
    pd.DataFrame({"x": [1]}).to_parquet(root / "t.parquet")
    np.savez(root / "n.npz", y=np.zeros(1))
    (root / "note.md").write_text("the key phrase")
    write_lesson(root, evidence=[{"file": "t.parquet", "key": "x"}, {"file": "n.npz", "key": "y"}, {"file": "note.md", "key": "key phrase"}])
    W.validate_lessons(root, 1)
    check("pointers resolve into parquet, npz and text", True)
    write_lesson(root, id="big", test_entry="t2", predicted_effect={"metric": "G_check", "value": 50.0, "interval": [40.0, 60.0], "gpu_s": 100.0})
    raises("the leading row is the largest effect per GPU-s", W.BoardError, lambda: W.validate_lessons(root, 1))
    (root / "lessons.jsonl").write_text("")
    write_lesson(root, extra=1)
    raises("a row with an unknown field", W.BoardError, lambda: W.validate_lessons(root, 1))
    (root / "lessons.jsonl").write_text("")
    write_lesson(root)
    write_lesson(root, id="q2", test_entry="t2", predicted_effect={"metric": "G_check", "value": 1.0, "interval": [0.0, 2.0], "gpu_s": 500.0})
    W.add_entry(root, entry("t1", round_k=2, G_check=5.0))
    W.add_entry(root, entry("t2", round_k=2, G_check=9.0))
    report = W.score_lessons(root, 1)
    status = {r["id"]: r["status"] for r in W.read_jsonl(root / "lessons.jsonl")}
    check("status is computed from metric and interval", status == {"q1": "landed", "q2": "missed"})
    check("the hit rate is reported", report["hit_rate"] == 0.5 and not report["too_narrow"])
    calm = board_root(tmp, "calm")
    W.add_entry(calm, entry("t1", G_check=5.0))
    write_lesson(calm, round=0, evidence=[])
    write_lesson(calm, id="q3", round=1, evidence=[])
    check("no miss and no new tag: the plan was too narrow", W.score_lessons(calm, 1)["too_narrow"])


def test_boards(tmp: pathlib.Path):
    root = board_root(tmp, "boards")
    W.add_entry(root, entry("a", G_dev=4.0, G_check=3.14159, per_task={"spell": 22.4, "del_char": 8.0}, retained={"mmlu": 1.0}, parse=0.5, tried="t", happened="h"))
    W.add_entry(root, entry("b", G_dev=5.0, G_check=3.2, per_task={"spell": 26.0}, execute=2.0, lambada_decode=9.0))
    text = W.board_md(root)
    check("BOARD.md shows guards", (root / "BOARD.md").read_text() == text and "retained" in text and '"mmlu"' in text and "3.142" in text)
    raises("an editor view with no η", W.BoardError, lambda: W.board_editor_md(root))
    W.append_jsonl(root / "eta.jsonl", {"round": 1, "eta": 1.0})
    view = W.board_editor_md(root)
    check("the editor view drops every guard", not any(g in view for g in W.GUARD_FIELDS) and "mmlu" not in view)
    check("editor rows hold no guard value", not any(g in e for e in W.editor_rows(root) for g in W.GUARD_FIELDS))
    check("the editor view hides the raw check value", "3.142" not in view and "3.200" not in view and "3.000" in view)
    check("per-task totals round to 5 points", '"spell": 20.0' in view and '"del_char": 10.0' in view and "22.4" not in view, view)
    W.append_jsonl(root / "reads.jsonl", read_row(1, "b", "a", 2400, 600, 0.1))
    (root / "freeze2.json").write_text(json.dumps({"k": 1.2}))
    check("N read and E[max] × SE print", "| 1 | 2 |" in W.board_md(root))


def test_mount(tmp: pathlib.Path):
    root = board_root(tmp, "mount")
    W.add_entry(root, entry("a", G_check=1.0))
    W.append_jsonl(root / "eta.jsonl", {"round": 1, "eta": 1.0})
    (root / "archive" / "a").mkdir(parents=True)
    for name in ("patch.json", "patch.safetensors", "tensors.parquet", "neurons.npz", "items.parquet", "entry.json"):
        (root / "archive" / "a" / name).write_text("{}")
    (root / "deep").mkdir()
    (root / "deep" / "note.txt").write_text("a hash deadfade00 and the word fadeless")
    (root / "secret.jsonl").write_text('{"word": "zoea"}\n')
    write_lesson(root, evidence=[], claim="plain words")
    check_words = ["zoea", "fade", "The quiet zebra sang."]
    mount = W.build_mount(root, 1, check_words)
    names = {p.name for p in mount.rglob("*")}
    check("the mount holds the listed artifacts", {"BOARD_editor.md", "lessons.jsonl", "patch.json", "tensors.parquet", "neurons.npz"} <= names)
    check("item-level rows stay out of the mount", "items.parquet" not in names and "entry.json" not in names and "secret.jsonl" not in names)
    (root / "lessons.jsonl").write_text("")
    write_lesson(root, evidence=[], claim="S spells zoea badly")
    raises("a lessons row that quotes a check word", W.BoardError, lambda: W.build_mount(root, 2, check_words))
    check("a failed mount does not stand", not (root / "mount" / "R2").exists())
    (root / "lessons.jsonl").write_text("")
    write_lesson(root, evidence=[], claim="spelled z o e a in a note")
    raises("a spelled check word", W.BoardError, lambda: W.build_mount(root, 2, check_words))
    (root / "lessons.jsonl").write_text("")
    write_lesson(root, evidence=[], claim="it read: the quiet zebra sang. loudly")
    raises("a check sentence in any case", W.BoardError, lambda: W.build_mount(root, 2, check_words))
    (root / "lessons.jsonl").write_text("")
    write_lesson(root, evidence=[])
    check("a clean retry stands", W.build_mount(root, 2, check_words).is_dir())


# ------------------------------------------------------------------------------------------------ jobs
def tiny_snapshot(path: pathlib.Path, tensors: dict):
    path.mkdir(parents=True)
    save_file({k: v.numpy() for k, v in tensors.items()}, str(path / "model.safetensors"))


def body_tensors(seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for layer in range(2):
        out[f"model.layers.{layer}.mlp.gate_proj.weight"] = torch.randn(16, 8, generator=gen)
        out[f"model.layers.{layer}.mlp.up_proj.weight"] = torch.randn(16, 8, generator=gen)
        out[f"model.layers.{layer}.mlp.down_proj.weight"] = torch.randn(8, 16, generator=gen)
    return out


def test_ids(tmp: pathlib.Path):
    body = body_tensors(0)
    extra = {"lm_head.weight": torch.randn(4, 8), "model.norm.weight": torch.randn(8)}
    f_body = {k: (v + 0.01 * torch.randn_like(v) - 0.001 * v).to(torch.bfloat16).float() for k, v in {**body, **extra}.items()}
    tiny_snapshot(tmp / "ids" / "S", {**body, **extra})
    tiny_snapshot(tmp / "ids" / "F", f_body)
    o_tensors = {**body, "model.embed_tokens.weight": torch.randn(4, 8), "lm_head.weight": torch.randn(4, 8), "model.norm.weight": torch.randn(8)}
    (tmp / "ids" / "O").mkdir()
    names = sorted(o_tensors)
    shards = {"model-1.safetensors": names[:4], "model-2.safetensors": names[4:]}
    for shard, keys in shards.items():
        save_file({k: o_tensors[k].numpy() for k in keys}, str(tmp / "ids" / "O" / shard))
    (tmp / "ids" / "O" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: s for s, ks in shards.items() for k in ks}}))
    paths = {k: tmp / "ids" / k for k in "SFO"}
    m = J.run(paths, tmp / "ids" / "out", n_keys=8, n_body=6, n_layers=2)
    check("G-BODY: the same body reads BODY=O", m["G_BODY"]["label"] == "BODY=O" and m["body"]["identity"] == "BODY=O")
    check("G-BODY failing input: two layers swapped do not match", m["body"]["failing_input_tensors"] == 6)
    check("J0a writes metrics, tensors and neurons", all((tmp / "ids" / "out" / f).exists() for f in ("metrics.json", "tensors.jsonl", "neuron_delta.npz", "body_hashes.json")))
    rows = I.read_jsonl(tmp / "ids" / "out" / "tensors.jsonl")
    check("one row per tensor, with a rank sketch", len(rows) == 8 and "rank" in rows[0] and "decay_c" in rows[0])
    norms = np.load(tmp / "ids" / "out" / "neuron_delta.npz")["norms"]
    d = {k: (f_body[k].double() - body[k].double()) for k in body}
    want = (d["model.layers.0.mlp.gate_proj.weight"][3] ** 2).sum() + (d["model.layers.0.mlp.up_proj.weight"][3] ** 2).sum() + (d["model.layers.0.mlp.down_proj.weight"][:, 3] ** 2).sum()
    check("‖Δ(n)‖ by hand", norms.shape == (2, 16) and abs(float(norms[0, 3]) - float(want) ** 0.5) < 1e-5)
    check("low 16 bits name the master dtype", m["low16"]["F"]["master"] == "BF16" and m["low16"]["S"]["master"] == "F32")
    s = torch.randn(40, 20)
    row = J.tensor_row("lm_head.weight", s, s * 0.99)
    check("weight-decay fit reads c on pure decay", abs(row["decay_c"] - 0.01) < 1e-5 and row["rest_norm"] < 1e-5 and abs(row["cos_neg_s"] - 1) < 1e-6)
    low_rank = torch.randn(40, 3) @ torch.randn(3, 20)
    check("the rank sketch finds low rank", J.rank_sketch(low_rank)["energy_32"] > 0.999)
    near = {**body, "model.embed_tokens.weight": torch.randn(4, 8)}
    near["model.layers.1.mlp.up_proj.weight"] = body["model.layers.1.mlp.up_proj.weight"].clone()
    near["model.layers.1.mlp.up_proj.weight"][0, 0] += 1.0
    tiny_snapshot(tmp / "ids" / "O2", near)
    m2 = J.run({**paths, "O": tmp / "ids" / "O2"}, tmp / "ids" / "out2", n_keys=8, n_body=6, n_layers=2)
    check("one changed value reads BODY=NEAR with the tensor", m2["G_BODY"]["label"] == "BODY=NEAR" and m2["G_BODY"]["tensors"] == ["model.layers.1.mlp.up_proj.weight"])
    raises("a wrong key count stops J0a", AssertionError, lambda: J.run(paths, tmp / "ids" / "out3", n_keys=263, n_body=176))


def test_env_reads():
    check("agree_within passes on a small gap", E.agree_within([1, 0, 1, 1, 0, 0] * 50, [1, 0, 1, 0, 0, 0] * 50)["gap"] > 0)
    check("agree_within fails on a large gap", not E.agree_within([1] * 90 + [0] * 10, [0] * 90 + [1] * 10)["passed"])
    check("agree_within passes on identical reads", E.agree_within([1, 0], [1, 0])["passed"])
    a = {"logits": ["x"], "decode": ["d"]}
    check("G-IDENT reads BITWISE", E.ident_verdict(a, dict(a)) == "BITWISE")
    check("G-IDENT stamps FLOAT-DRIFT", E.ident_verdict(a, {"logits": ["y"], "decode": ["d"]}) == "FLOAT-DRIFT")
    raises("G-IDENT failing input: one flipped value", AssertionError, lambda: E.ident_verdict(a, {"logits": ["y"], "decode": ["e"]}))
    check("replay needs equal outputs", not E.replay_equal(["a"] * 1000, ["a"] * 999 + ["b"], "BITWISE")["passed"])
    check("FLOAT-DRIFT allows 99.9%", E.replay_equal(["a"] * 1000, ["a"] * 999 + ["b"], "FLOAT-DRIFT")["passed"])
    check("FLOAT-DRIFT stops under 99.9%", not E.replay_equal(["a"] * 1000, ["a"] * 998 + ["b", "c"], "FLOAT-DRIFT")["passed"])
    check("G-CUTE within 3 SE", E.cute_gate({"cute": {"greedy_acc": 0.572}})["passed"])
    check("G-CUTE miss", not E.cute_gate({"cute": {"greedy_acc": 0.55}})["passed"])
    assert_at = E.cute_gate({"cute": {"greedy_acc": 0.572}})["se"]
    check("G-CUTE SE on 14,000", abs(assert_at - 0.418) < 0.001, assert_at)
    rows = [{"task": "a", "correct": True, "id": 1}, {"task": "a", "correct": False, "id": 2}, {"task": "b", "correct": True, "id": 3}]
    check("one right and one wrong per task", [r["id"] for r in E.samples(rows)] == [1, 2, 3])


def test_olmes_read(tmp: pathlib.Path):
    d = tmp / "olmes"
    d.mkdir()
    (d / "task-000-cute-metrics.json").write_text(json.dumps({"task_name": "cute", "metrics": {"greedy_acc": 0.5}, "num_instances": 14000}))
    (d / "task-000-cute-verbose-metrics.json").write_text("{}")
    check("OLMES metrics read", Z.read_olmes(d) == {"cute": {"greedy_acc": 0.5, "num_instances": 14000}})
    raises("no OLMES metrics raises", AssertionError, lambda: Z.read_olmes(tmp))


def test_cute_step(tmp: pathlib.Path):
    """`step_cute` runs only in a full J0b, so its branches run here on stub reads, before a GPU run depends on them."""
    sys.modules["infra.pg.diff_harvest"] = SimpleNamespace(hf_online_setup=lambda: None)
    reads = {"F_1": 0.50, "F_32": 0.572, "S_1": 0.262, "O_bos": 0.236, "O_nobos": 0.30}
    real_fold, real_items = Z.fold_published, E.published_read_items

    def fold(key, tasks, out_dir, batch_size=1, add_bos=True):
        return {"cute": {"greedy_acc": reads[pathlib.Path(out_dir).name], "num_instances": 14000}}
    Z.fold_published, E.published_read_items = fold, lambda: I.load_smoke(12)
    ctx = E.Ctx(tmp / "cute", True, E.Source(True))
    ctx.models["final_1b"], ctx.toks["final_1b"] = FakeBolmo(2), FakeTok()
    out = E.step_cute(ctx)
    check("G-CUTE: a miss at batch 1 reruns at batch 32 and saves the gap", out["G_CUTE"]["passed"] and out["G_CUTE"]["batch_gap"] == 50.0)
    check("the BOS choice is the OLMES read nearer 23.6", ctx.m["bos_choice"] == "O_bos")
    check("the failing input read is under 10", out["shuffled_gold"] < E.SHUFFLED_CEILING)
    reads["F_32"] = 0.50
    raises("G-CUTE fails when neither batch reproduces", AssertionError, lambda: E.step_cute(ctx))
    reads["F_1"] = 0.572
    ctx.models["final_1b"] = OracleFold()
    raises("G-CUTE failing input: a read over 10 stops the check", AssertionError, lambda: E.shuffled_gold(ctx, I.load_smoke(12)[:4]))
    Z.fold_published, E.published_read_items = real_fold, real_items
    del sys.modules["infra.pg.diff_harvest"]


class OracleFold(FakeBolmo):
    """A forward that reads its own next input, so every teacher-forced fold is right whatever the gold is."""

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        s = torch.full((1, input_ids.shape[1], 520), -20.0)
        s[0, torch.arange(input_ids.shape[1] - 1), input_ids[0, 1:]] = 20.0
        return SimpleNamespace(logits=s)


def test_env_job(out: pathlib.Path):
    """The whole of J0b --smoke on the fake: every step, every worker, every failing input. The offline run before GPU."""
    env_out = out / "env"
    shutil.rmtree(env_out, ignore_errors=True)
    run = subprocess.run([sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_env", "--out", str(env_out), "--smoke", "--fake"], capture_output=True, text=True)
    check("J0b --smoke runs on the fake", run.returncode == 0 and "BYTEGRAFT_ENV_OK" in run.stdout, run.stderr[-2000:])
    m = json.loads((env_out / "metrics.json").read_text())
    check("every step wrote metrics", m["steps_done"] == ["env", "load", "decode", "ident", "apply", "grad", "bos", "speed"], m["steps_done"])
    check("gates read passed", m["decode"]["G_DECODE"]["passed"] and m["ident"]["G_IDENT"]["passed"] and m["apply"]["G_APPLY"]["passed"] and m["grad"]["G_GRAD"]["passed"])
    check("samples sit at the fixed path", all((env_out / "samples" / f).stat().st_size > 0 for f in ("decode_S.jsonl", "decode_F.jsonl", "token_O.jsonl")))
    check("rows were saved in the loop", len(I.read_jsonl(env_out / "rows" / "decode_S.jsonl")) == 144)
    check("speed reads and f", m["speed"]["f"] > 0 and set(m["speed"]["processes"]) == {"1", "2", "4"})
    check("the BOS read has both arms", {"with", "without"} <= set(m["bos"]))


def write_samples(out: pathlib.Path):
    """One right and one wrong instance, with prompt, prediction and its probability, as CLAUDE.md asks of any score."""
    gold = " c a t"
    rows = [Z.decode(scripted(CTX, ids_of(gold)), FakeTok(), item(CTX, gold, i=0)), Z.decode(scripted(CTX, ids_of(" c a") + [263]), FakeTok(), item(CTX, gold, i=1))]
    I.write_set(out / "samples.jsonl", [E.jsonable(r) for r in rows])


def test_entry_fields(tmp: pathlib.Path):
    """The fields every results-table entry and commit gains (adoptions A8, A10, A11, A15) and the tool-use record, on known inputs."""
    from infra.pg import bytegraft_kernel as bk
    rows_s = [{"id": f"i{k}", "correct": c} for k, c in enumerate([True, True, False, False])]
    rows_t = [{"id": f"i{k}", "correct": c} for k, c in enumerate([True, False, True, False])]
    check("break rate: right under S and wrong under θ, one of four", W.break_rate(rows_s, list(reversed(rows_t))) == 0.25)
    check("break rate: S against S is 0, and no items read None", W.break_rate(rows_s, rows_s) == 0.0 and W.break_rate([], []) is None)
    raises("break rate: two item sets that differ", W.BoardError, lambda: W.break_rate(rows_s, rows_t[:3]))
    s = tiny_state()
    s["model.layers.0.mlp.down_proj.weight"][2, 5] = 50.0
    s["lm_head.weight"][0, 0] = 99.0
    top = W.super_weights(s, 3)
    check("super weights: the largest body entries, the head left out", top[0] == ("model.layers.0.mlp.down_proj.weight", 2 * 16 + 5) and all(n.startswith("model.layers.") for n, _ in top))
    p = dict(s)
    p["model.layers.0.mlp.down_proj.weight"] = s["model.layers.0.mlp.down_proj.weight"].clone()
    p["model.layers.0.mlp.down_proj.weight"][:, 5] += 1.0
    p["model.layers.1.mlp.gate_proj.weight"] = s["model.layers.1.mlp.gate_proj.weight"].clone()
    p["model.layers.1.mlp.gate_proj.weight"][3, 1] += 1.0
    check("super weights: a change on the largest entry counts one, no change counts none", W.super_weight_count(s, p, top) == 1 and W.super_weight_count(s, s, top) == 0)
    check("neurons of a change: a down column and a gate row", W.neurons_of(s, p) == {(0, 5), (1, 3)} and W.neurons_of(s, s) == set())
    sha = lambda st, layer, n, key: M.tensor_sha(M.neuron_slice(st, layer, n, key))     # noqa: E731
    reasons = [{"layer": 0, "neuron": 5, "sha256": {"down_col": sha(p, 0, 5, "down_col")}, "reason": "a"},
               {"layer": 2, "neuron": 5, "sha256": {"gate_row": "0" * 64}, "reason": "b"},
               {"layer": 1, "neuron": 3, "sha256": {"gate_row": sha(s, 1, 3, "gate_row")}, "reason": "written for S's values, which the commit replaced"}]
    check("reasons for a support: only its neurons, and only rows whose written slices the commit keeps (review C6)",
          W.reasons_for(reasons, W.neurons_of(s, p), p) == reasons[:1])
    fields = W.reason_fields(reasons, W.neurons_of(s, p), p)
    check("unexplained: the support neuron whose reason row no longer matches, with the count", fields["unexplained"] == {"count": 1, "neurons": [[1, 3]]})
    # reasons that survive a fit (2026-11-10): a unit whose reason row a later fit, solve, gains or prune outdated keeps it, marked
    at, after = "2026-11-10T00:00:00Z", "2026-11-10T00:00:05Z"
    timed = [dict(r, time=at, slices={k: "F" for k in r["sha256"]}) for r in reasons]
    fitted = [{"fn": "write_neuron", "args_summary": {}, "time": at}, {"fn": "fit", "args_summary": {}, "time": after}]
    kept = W.reasons_for(timed, W.neurons_of(s, p), p, fitted)
    check("a written neuron that a later fit changed keeps its reason, marked written then fitted, with the hash as written and as committed",
          [r.get("kept_as") for r in kept] == [None, "written by the editor, then fitted"] and kept[1]["neuron"] == 3
          and kept[1]["sha256"] == timed[2]["sha256"] and kept[1]["sha256_committed"] == {"gate_row": sha(p, 1, 3, "gate_row")} and kept[1]["fitted_by"]["fn"] == "fit")
    unexplained = lambda rows, tools: W.reason_fields(rows, W.neurons_of(s, p), p, tools)["unexplained"]   # noqa: E731
    check("with that, no support neuron is unexplained", unexplained(timed, fitted) == {"count": 0, "neurons": []})
    check("failing inputs: a reset between the reason and the fit, no fit after the reason, or a fit before it leave the neuron unexplained",
          unexplained(timed, [fitted[0], {"fn": "reset", "args_summary": {}, "time": "2026-11-10T00:00:02Z"}, fitted[1]])["count"] == 1
          and unexplained(timed, fitted[:1])["count"] == 1 and unexplained(timed, [{**fitted[1], "time": "2026-11-09T23:59:59Z"}])["count"] == 1)
    check("a neuron a fit changed with no reason row stays unexplained", unexplained(timed[:1], fitted) == {"count": 1, "neurons": [[1, 3]]})
    check("a write_reasons row (slices marked reason) kept after a fit says reasoned then fitted",
          W.reasons_for([dict(timed[2], slices={"gate_row": "reason"})], W.neurons_of(s, p), p, fitted)[0]["kept_as"] == "reasoned by the editor, then fitted")
    check("R1's scores read the standing commit's reasons, the fitted one among them", W.r1_reasons([{"kind": "commit", "n": 1, "reasons": kept}], timed,
          [[0, 5], [1, 3]])["standing_commit"] == {"named": 2, "planted": 2, "both": 2, "precision": 1.0, "recall": 1.0, "commit": 1})
    whole = W.tool_use([{"fn": "patch", "args_summary": {"layer": 0, "neurons": list(range(8192))}}, {"fn": "patch", "args_summary": {"layer": 1, "neurons": [3]}}],
                       {(0, 5), (1, 3)})
    check("read share: a whole-layer patch reads none of its neurons, a call naming at most READ_MAX reads them; both counts kept",
          whole["read_share"]["patch"] == 0.5 and whole["read_share_any_size"]["patch"] == 1.0 and whole["read_max"] == W.READ_MAX == 16)
    q = dict(p)
    q["lm_head.weight"] = s["lm_head.weight"] + 1.0
    check("changed outside the neurons: a head change by name, none for a neuron-only change", W.changed_outside(s, q) == ["lm_head.weight"] and W.changed_outside(s, p) == [])

    log = tmp / "tool_use.jsonl"
    calls = []

    def top_contexts(layer, neuron, model="S"):
        return inner(layer)

    def inner(layer):
        calls.append(layer)
        return layer

    def copy_effect(layer, neurons, items):
        return len(items)

    space = {"top_contexts": top_contexts, "copy_effect": copy_effect, "inner": inner, "cfg": {"a": 1}}
    bk.record_calls(space, ["top_contexts", "copy_effect", "cfg", "missing"], str(log))
    space["top_contexts"](0, 5)
    space["copy_effect"](1, torch.tensor([3, 4]), [{"id": "x", "context": "secret"}, {"id": "y"}])
    space["top_contexts"](layer=2, neuron=9, model=torch.zeros(4, 4))
    rows = I.read_jsonl(log)
    check("tool-use record: one row per call by the editor, none for a call inside the library", [r["fn"] for r in rows] == ["top_contexts", "copy_effect", "top_contexts"] and calls == [0, 2])
    check("tool-use record: layer and neuron lists kept, items as a count, a float tensor as its shape only",
          rows[1]["args_summary"] == {"layer": 1, "neurons": [3, 4], "items": "2 items"} and rows[2]["args_summary"]["model"] == "Tensor [4, 4]"
          and "secret" not in log.read_text() and set(rows[0]) == {"fn", "args_summary", "time"})
    check("tool-use record: a non-function name stays as it was", space["cfg"] == {"a": 1} and space["inner"] is inner)
    check("summary: a 0-d integer array or tensor is its number (review C5)", bk.summary(np.int64(3)) == 3 and bk.summary(torch.tensor(5)) == 5
          and bk.summary(np.array(2.5)) == 2.5 and bk.summary(torch.tensor([1, 2]).max()) == 2)
    check("summary: a list of numpy and torch integers is a list of ints", bk.summary([np.int64(1), torch.tensor(2), 3]) == [1, 2, 3]
          and bk.summary(torch.topk(torch.tensor([1.0, 3.0, 2.0]), 2).indices) == [1, 2])
    # The editor's kernel holds the library as a module too (`bytegraft_lib.<fn>`); a module whose functions call each other through
    # its own attributes, as the library's do, stands in for it here.
    mod = type(sys)("record_module")
    exec("calls = []\ndef inner(layer):\n    calls.append(layer)\n    return layer\n"
         "def top_contexts(layer, neuron, model='S'):\n    return inner(layer)\n", mod.__dict__)
    space2, log2 = {"top_contexts": mod.top_contexts, "inner": mod.inner}, tmp / "tool_use_module.jsonl"
    bk.record_calls(space2, ["top_contexts", "inner"], str(log2), module=mod)
    mod.top_contexts(4, np.int64(7))
    space2["top_contexts"](5, 8)
    rows2 = I.read_jsonl(log2)
    check("tool-use record: a call through the module attribute is recorded once, the library's call inside it not at all, and a numpy neuron "
          "index is kept as its number", [r["fn"] for r in rows2] == ["top_contexts", "top_contexts"] and rows2[0]["args_summary"]["neuron"] == 7
          and mod.calls == [4, 5] and space2["top_contexts"] is mod.top_contexts, rows2)
    rows.append({"fn": "acts", "args_summary": {"model": "F", "item": {"id": "x"}, "layer": 1}, "time": ""})
    use = W.tool_use(rows, {(0, 5), (1, 3), (2, 9), (3, 1)})
    check("tool use: counts per function", use["counts"] == {"acts": 1, "copy_effect": 1, "top_contexts": 2} and use["support_neurons"] == 4)
    check("tool use: shares of the support named before the commit; any over the naming tools, acts apart",
          use["read_share"] == {"top_contexts": 0.5, "copy_effect": 0.25, "patch": 0.0, "ablate_effect": 0.0, "acts": 0.25, "any": 0.75}, use["read_share"])
    check("tool use: a support with no neuron has no share", W.tool_use(rows, set())["read_share"]["any"] is None)
    layer15 = {(15, n) for n in range(1000)}
    one_acts = W.tool_use([{"fn": "acts", "args_summary": {"model": "F", "item": {"id": "x"}, "layer": 15}, "time": ""}], layer15)
    check("tool use: one acts call on a layer gives a ranked support of that layer acts 1.0 and any 0.0 (review C4)",
          one_acts["read_share"]["acts"] == 1.0 and one_acts["read_share"]["any"] == 0.0)
    ablated = W.tool_use([{"fn": "ablate_effect", "args_summary": {"item": {"id": "x"}, "layer": 15, "neurons": [3, 4], "model": "S"}, "time": ""}], layer15)
    check("tool use: ablate_effect names its neurons", ablated["read_share"]["ablate_effect"] == ablated["read_share"]["any"] == 2 / 1000)
    planted = [[12, 1], [12, 2], [13, 7], [14, 0]]
    named = [{"layer": 12, "neuron": 1}, {"layer": 12, "neuron": 1}, {"layer": 13, "neuron": 7}, {"layer": 3, "neuron": 3}]
    check("R1 reason scores: precision and recall against the planted list", W.reason_scores(named, planted) == {"named": 3, "planted": 4, "both": 2, "precision": 2 / 3, "recall": 0.5})
    check("R1 reason scores: no reason named reads no precision and recall 0", W.reason_scores([], planted)["precision"] is None and W.reason_scores([], planted)["recall"] == 0.0)
    raises("R1 reason scores: an empty planted list", W.BoardError, lambda: W.reason_scores(named, []))
    planted300 = [[12 + i // 100, i % 100] for i in range(300)]
    written = [{"layer": a, "neuron": b, "reason": "planted"} for a, b in planted300]
    manifest = [{"kind": "check", "n": 1}, {"kind": "commit", "n": 1, "reasons": written}, {"kind": "commit", "n": 2, "reasons": written[:30]}]
    r1 = W.r1_reasons(manifest, written, planted300)
    check("R1 reason scores: writes of all 300 planted neurons, a reset, a commit of 30: the standing commit reads recall 0.1, the whole file 1.0 (review C1)",
          r1["standing_commit"]["recall"] == 0.1 and r1["standing_commit"]["commit"] == 2 and r1["whole_file"]["recall"] == 1.0)
    check("R1 reason scores: with no commit the start patch stands, with no reason", W.r1_reasons([], written, planted300)["standing_commit"]["recall"] == 0.0)
    from infra.pg.bytegraft_scorer import Scorer
    scratch = tmp / "scratch_rows"
    scratch.mkdir()
    (scratch / "tool_use.jsonl").write_text(json.dumps({"fn": "acts", "args_summary": {}}) + "\n" + json.dumps({"args_summary": {}}) + "\n")
    (scratch / "patch_reasons.jsonl").write_text(json.dumps(reasons[0]) + "\n" + json.dumps({"layer": 0, "reason": "no neuron"}) + "\n")
    owner = SimpleNamespace(cfg={"scratch": str(scratch)})
    for file, need in (("tool_use.jsonl", W.TOOL_ROW), ("patch_reasons.jsonl", W.REASON_ROW)):
        raises(f"scratch_rows: a {file} row without its fields refuses the commit with bad_row", bk.Refused,
               lambda: Scorer.scratch_rows(owner, file, need), code="bad_row")
    (scratch / "patch_reasons.jsonl").write_text(json.dumps(reasons[0]) + "\n")
    check("scratch_rows: well-formed rows read back", Scorer.scratch_rows(owner, "patch_reasons.jsonl", W.REASON_ROW) == reasons[:1])


def spearman(a, b) -> float:
    """Spearman's rank correlation, ties broken by order (the values here have none)."""
    ra, rb = np.argsort(np.argsort(np.asarray(a))), np.argsort(np.argsort(np.asarray(b)))
    return float(np.corrcoef(ra, rb)[0, 1])


def test_item_instruments(tmp: pathlib.Path, core: str = "skill_core"):
    """The per-item instruments of the helper library (MISSION.md working rule 7) against `SkillBolmo`'s known answer, through the
    real library booted on `skill_core`, and again on `pooled_skill_core`, whose body runs on patches as Bolmo's does (review U4).
    Each instrument's output is compared with what the construction puts there, and each has an input that must not show the
    answer: other neurons, S in place of F, an identity change."""
    import importlib
    from infra.pg import bytegraft_lib as lib
    lib = importlib.reload(lib)          # a fresh library for each fake: its caches hold models and states
    pooled = core == "pooled_skill_core"
    root = tmp / f"items_{core}"
    (root / "scratch").mkdir(parents=True)
    items = [item(f"Say the letter for case {c}", SKILL_BYTE, "spell", c, i) for i, c in enumerate("abcdefgh")]
    I.write_set(root / "dev.jsonl", items + [{**item("An ordinary line.", None, "ordinary", None, 99), "gold": None}])
    M.Patch().write(root / "start")
    cfg = {"dev": str(root / "dev.jsonl"), "probe": str(root / "dev.jsonl"), "core": f"infra.aws_pg.jobs.bytegraft_dryrun_core:{core}", "seed": 0,
           "device": "cpu", "outbox": str(root / "outbox"), "scratch": str(root / "scratch"), "start_patch": str(root / "start")}
    (root / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(root / "lib.json"))
    tok, x, layer, skill = lib.tokenizer(), items[0], SKILL_LAYER, list(SKILL_NEURONS)
    others = [n for n in range(I_SKILL) if n not in skill]
    rows_s = [Z.decode(lib.model("S"), tok, y) for y in items]
    rows_f = [Z.decode(lib.model("F"), tok, y) for y in items]
    check(f"[{core}] the fake: F answers every item and S none", all(r["correct"] for r in rows_f) and not any(r["correct"] for r in rows_s))

    a = lib.acts("F", x, layer)
    mask_f = lib._decide(lib.model("F"), x)[1]
    n_rows, kind = (int(mask_f.sum()), "patch") if pooled else (len(Z.prompt_ids(tok, x["context"])), "byte")
    check(f"[{core}] acts: one row per {kind}, the last {kind} decides", a["rows_are"] == kind and a["acts"].shape == (n_rows, I_SKILL)
          and a["decides"] == n_rows - 1 and (n_rows < mask_f.shape[1]) == pooled, (a["acts"].shape, a["decides"], mask_f.shape))
    check(f"[{core}] acts: the skill neurons read silu(6) × 6 on F and 0 on S", all(abs(float(a["acts"][a["decides"], n]) - 6 * F.silu(torch.tensor(6.0)).item()) < 0.5 for n in skill)
          and float(lib.acts("S", x, layer)["acts"][:, skill].abs().max()) == 0.0)
    if pooled:
        good_row = lib._row
        lib._row = lambda mask, C, rows: (int(mask[0, :C].sum()), "patch")
        raises(f"[{core}] registered failing input: `_row` without the −1 (row P of P rows) stops ablate_effect", IndexError,
               lambda: lib.ablate_effect(x, layer, skill, model="F"))
        check(f"[{core}] registered failing input: under that `_row`, acts names row P, not the known deciding row P − 1", lib.acts("F", x, layer)["decides"] == n_rows)
        lib._row = lambda mask, C, rows: (int(mask[0, :C].sum()) - 2, "patch")
        check(f"[{core}] registered failing input: `_row` one patch early zeroes a row the answer does not read, so the skill pair's drop vanishes",
              abs(lib.ablate_effect(x, layer, skill, model="F")["change"]) < 1e-6)
        lib._row = good_row

    hit, miss = lib.patch(x, layer, skill), lib.patch(x, layer, others[:2])
    check(f"[{core}] patch: F's skill neurons in S flip the item, the donor run under the host's mask", hit["correct"] and not rows_s[0]["correct"] and hit["generated"] == SKILL_BYTE.encode()
          and hit["donor_mask"] == "host" and hit["donor_forwards"] > 0 and not hit["own_masks_differ"])
    check(f"[{core}] patch: the patched gold probability is F's", abs(hit["gold_prob_after"][0] - rows_f[0]["gold_prob"][0]) < 1e-5 and hit["gold_prob_before"] == rows_s[0]["gold_prob"])
    check(f"[{core}] patch (review C3): at j* = 0 the prefix is empty, kept by both runs, so the deciding probabilities are read; the after run's first error is recorded",
          hit["deciding_prefix_kept_before"] and hit["deciding_prefix_kept_after"] and hit["deciding_note"] is None and hit["first_error_after"] is None
          and hit["deciding_prob_after"] == hit["gold_prob_after"][0])
    check(f"[{core}] patch: other neurons leave the item as it was", not miss["correct"] and miss["gold_prob_after"] == miss["gold_prob_before"], miss)
    every = lib.patch(x, layer, range(I_SKILL), donor="S", host=None)
    check(f"[{core}] patch: S into the working S changes nothing", every["gold_prob_after"] == every["gold_prob_before"])
    raises(f"[{core}] patch: one model object as donor and host", ValueError, lambda: lib.patch(x, layer, [5], donor="S", host="S"))

    drop = lib.ablate_effect(x, layer, skill, model="F")
    check(f"[{core}] ablate_effect: the forward it reads is decode's (same gold probability)", abs(drop["before"] - rows_f[0]["gold_prob"][0]) < 1e-5)
    singles = [lib.ablate_effect(x, layer, [n], model="F")["change"] for n in range(I_SKILL)]
    pairs = [lib.ablate_effect(x, layer, others[i:i + 2], model="F")["change"] for i in range(0, 20, 2)]
    check(f"[{core}] ablate_effect: the skill pair is the largest drop, against 10 other pairs", drop["change"] < -0.5 and drop["change"] < min(pairs) and min(pairs) > -0.01, (drop, min(pairs)))
    check(f"[{core}] ablate_effect: each skill neuron alone is one of the two largest drops", sorted(range(I_SKILL), key=lambda n: singles[n])[:2] == sorted(skill, key=lambda n: singles[n]))
    check(f"[{core}] ablate_effect: on S the skill neurons are silent", lib.ablate_effect(x, layer, skill)["change"] == 0.0 and lib.ablate_effect(x, layer, skill)["logit_change"] == 0.0)
    check(f"[{core}] ablate_effect: the skill pair lowers the folded gold logit and log probability (float64)", drop["logit_change"] < -1.0 and drop["logprob_change"] < 0
          and isinstance(drop["logit_change"], float))
    logit_singles = [lib.ablate_effect(x, layer, [n], model="F")["logit_change"] for n in range(I_SKILL)]

    raises(f"[{core}] attribution: refused while the run's config names no recorded check (review C2)", ValueError, lambda: lib.attribution("F", x, layer))
    check(f"[{core}] attribution: the library has no second, unchecked path a kernel cell could call (stage A review N3)",
          not hasattr(lib, "_attribution") and not [n for n in dir(lib) if "attribution" in n.lower() and n not in ("attribution", "ATTRIBUTION_AT")])
    lib.cfg["attribution_check_read"] = True
    check(f"[{core}] attribution: the A18 child's flag lets the check's own read run", lib.attribution("F", x, layer)["effect"].shape == (I_SKILL,))
    del lib.cfg["attribution_check_read"]
    lib.cfg["attribution_check"] = {"attribution_spearman": 0.93, "attribution_offered": False}
    raises(f"[{core}] attribution: refused under a record that did not offer it, whatever its Spearman", ValueError, lambda: lib.attribution("F", x, layer))
    lib.cfg["attribution_check"] = {"attribution_spearman": 0.41, "attribution_offered": False}
    raises(f"[{core}] attribution: refused under a recorded check below 0.7", ValueError, lambda: lib.attribution("F", x, layer))
    lib.cfg["attribution_check"] = {"attribution_spearman": 0.93, "attribution_offered": True, "offered_from_layer": layer + 1}
    raises(f"[{core}] attribution (O14, C57): refused below the lowest layer at which it is offered", ValueError, lambda: lib.attribution("F", x, layer))
    lib.cfg["attribution_check"] = {"attribution_spearman": 0.93, "attribution_offered": True, "offered_from_layer": layer}
    d = lib.attribution("F", x, layer)
    top = [n for n, _ in d["top"]]
    check(f"[{core}] attribution: with a recorded check at 0.93 it runs, in float32, and says so", d["dtype"] == "torch.float32" and d["effect"].shape == (I_SKILL,) and len(top) == 20)
    check(f"[{core}] attribution: both skill neurons lead the top 20 on an item they decide", sorted(top[:2]) == skill, d["top"][:4])
    rho = spearman(d["effect"].numpy(), [-c for c in singles])
    rho_rest = spearman(d["effect"].numpy()[others], [-singles[n] for n in others])
    STATS[f"attribution_ablate_spearman_{core}"], STATS[f"attribution_ablate_spearman_without_skill_{core}"] = rho, rho_rest
    print(f"[{core}] attribution against ablate_effect over the {I_SKILL} neurons of layer {layer} on F: Spearman {rho:.4f}, {rho_rest:.4f} without the two skill neurons")
    check(f"[{core}] attribution agrees in rank with exact ablation (Spearman at least 0.9, all neurons and without the skill pair)", rho >= 0.9 and rho_rest >= 0.9, (rho, rho_rest))
    rho_logit = spearman(d["effect"].numpy(), [-c for c in logit_singles])
    STATS[f"attribution_logit_spearman_{core}"] = rho_logit
    check(f"[{core}] attribution against −logit_change, the A18 definition (review W1): Spearman at least 0.9", rho_logit >= 0.9, rho_logit)
    check(f"[{core}] registered failing input: against the unnegated logit change the Spearman is negative", spearman(d["effect"].numpy(), logit_singles) < -0.9)
    raises(f"[{core}] attribution (C59): the margin target is refused under a record that offered only the gold target", ValueError,
           lambda: lib.attribution("F", x, layer, target="margin"))
    lib.cfg["attribution_check"] = {**lib.cfg["attribution_check"], "attribution_margin_offered": True, "attribution_margin_spearman": 0.93,
                                    "offered_from_layer_margin": layer}
    dm = lib.attribution("F", x, layer, target="margin")
    margin_singles = [lib.ablate_effect(x, layer, [n], model="F", target="margin")["target_change"] for n in range(I_SKILL)]
    rho_margin = spearman(dm["effect"].numpy(), [-c for c in margin_singles])
    STATS[f"attribution_margin_spearman_{core}"] = rho_margin
    check(f"[{core}] attribution (C59): with the margin target it ranks neurons as exact ablation's margin change does (Spearman at least 0.9), "
          "and ablate_effect's target change is its margin change", rho_margin >= 0.9 and dm["target"] == "margin"
          and lib.ablate_effect(x, layer, skill, model="F", target="margin")["target_change"] == lib.ablate_effect(x, layer, skill, model="F")["margin_change"], rho_margin)
    raises(f"[{core}] attribution: registered failing input, a target that is neither gold nor margin", ValueError, lambda: lib.attribution("F", x, layer, target="loss"))
    silent = [n for n, _ in lib.attribution("S", x, layer)["top"]]
    check(f"[{core}] attribution: on S, where the skill neurons are off, neither is in the top 20", not set(skill) & set(silent))

    st = lib.step(x)
    check(f"[{core}] step: S and F agree before the skill layer", all(c > 1 - 1e-5 for c in st["cosine"][:layer]))
    check(f"[{core}] step: the first layer under 0.9 is the skill layer", st["first_below"] == layer and st["cosine"][layer] < 0.9, st["cosine"][layer - 1:layer + 2])
    check(f"[{core}] step: each model's first answer byte is decode's, with its probability", st["F"]["byte"] == SKILL_BYTE and st["S"]["byte"] == rows_s[0]["generated"].decode()
          and abs(st["F"]["prob"] - rows_f[0]["gold_prob"][0]) < 1e-5 and st["donor_mask"] == "host")

    s_root = M.state_root(lib.state("S"))
    gain = lib.copy_effect(layer, skill, "dev")
    check(f"[{core}] copy_effect: F's skill neurons in S gain every item, from the set's name", gain["gained"] == len(items) and gain["lost"] == 0 and gain["before"] == [False] * len(items))
    rng = np.random.default_rng(1)
    rand = lib.copy_effect(layer, rng.choice(others, 4, replace=False).tolist(), items)
    check(f"[{core}] copy_effect: 4 random other neurons gain nothing", rand["gained"] == 0 and rand["after"] == rand["before"])
    check(f"[{core}] copy_effect: S's state stays S, the working model holds the working state again", M.state_root(lib.state("S")) == s_root
          and M.state_root(M.state_of(lib._bare_model())) == M.state_root(lib._start_state()))
    check(f"[{core}] copy_effect: the copy written into S's model is undone, bit for bit", M.state_root(M.state_of(lib.model("S"))) == s_root)
    check(f"[{core}] copy_effect: S's rows are kept by item id and text, so a second map reads S no more", all((y["id"], y["context"], y["gold"]) in lib._S_CORRECT for y in items))

    lib.reset()
    log = root / "scratch" / "patch_reasons.jsonl"
    raises(f"[{core}] write_neuron: no reason, no write", ValueError, lambda: lib.write_neuron(layer, 5, gate_row="F", reason=""))
    raises(f"[{core}] write_neuron: a blank reason is no reason", ValueError, lambda: lib.write_neuron(layer, 5, gate_row="F", reason="  "))
    check(f"[{core}] write_neuron: a refused write leaves no row and no change", not log.exists() and M.state_root(lib._start_state()) == s_root)
    column = torch.arange(H_SIZE, dtype=torch.float32)
    row = lib.write_neuron(layer, 5, gate_row="F", up_row="F", down_col=column, reason="dry run: F reads coordinate 0 here")
    work, f = lib._start_state(), lib.state("F")
    name = f"model.layers.{layer}.mlp.{{}}.weight"
    check(f"[{core}] write_neuron: the rows read back as F's and the column as given", torch.equal(work[name.format("gate_proj")][5], f[name.format("gate_proj")][5])
          and torch.equal(work[name.format("up_proj")][5], f[name.format("up_proj")][5]) and torch.equal(work[name.format("down_proj")][:, 5], column))
    check(f"[{core}] write_neuron: nothing else moved, and S's state is untouched", W.neurons_of(lib.state("S"), work) == {(layer, 5)} and M.state_root(lib.state("S")) == s_root)
    check(f"[{core}] write_neuron: the working model holds the write", torch.equal(lib.work_model().model.layers[layer].mlp.down_proj.weight[:, 5], column))
    logged = I.read_jsonl(log)
    check(f"[{core}] write_neuron: one row with its reason and the hash of each slice as written", logged == [row] and row["slices"] == {"gate_row": "F", "up_row": "F", "down_col": "given"}
          and set(row) == {"layer", "neuron", "slices", "sha256", "reason", "time"} and row["sha256"]["down_col"] == M.tensor_sha(column))
    raises(f"[{core}] write_neuron: a slice of the wrong shape", ValueError, lambda: lib.write_neuron(layer, 5, down_col=torch.zeros(3), reason="x"))
    wp = lib.work_patch()
    check(f"[{core}] work_patch: S plus the working state's patch is the working state, by hash", M.state_root(M.apply(lib.state("S"), wp)) == M.state_root(work)
          and W.neurons_of(lib.state("S"), M.apply(lib.state("S"), wp)) == {(layer, 5)})
    gate, down = name.format("gate_proj"), name.format("down_proj")
    four = lib.sparse_patch({gate: (np.concatenate([np.arange(n * H_SIZE, (n + 1) * H_SIZE) for n in others[:4]]), np.ones(4 * H_SIZE))})
    five = M.Patch(wp.ops + four.ops, {**wp.arrays, **four.arrays})
    committed = M.apply(lib.state("S"), five)
    support = W.neurons_of(lib.state("S"), committed)
    fields = W.reason_fields(logged, support, committed)
    check(f"[{core}] one write_neuron and a five-neuron sparse patch committed: the written neuron keeps its reason, unexplained reads 4 (review C6)",
          len(support) == 5 and [r["neuron"] for r in fields["reasons"]] == [5] and fields["unexplained"]["count"] == 4)
    other_values = lib.sparse_patch({down: (np.arange(H_SIZE) * I_SKILL + 5, np.zeros(H_SIZE))})
    replaced = M.apply(committed, other_values)
    check(f"[{core}] a commit that holds other values on the written neuron keeps no reason for it: unexplained reads 5",
          W.reason_fields(logged, W.neurons_of(lib.state("S"), replaced), replaced)["unexplained"]["count"] == 5)
    lib.reset()
    edited = lib.state("S")[down].clone()
    lib._work[down][:, 0] = 7.0
    check(f"[{core}] an in-place edit of the working state leaves S's cached state as it is, and the working model takes the edit (review C8)",
          torch.equal(lib.state("S")[down], edited) and torch.equal(lib.work_model().model.layers[layer].mlp.down_proj.weight[:, 0], torch.full((H_SIZE,), 7.0)))
    lib.reset()
    st_sample = lib.sparse_sample(1e-3, 0)
    first = lib.realized_change(st_sample, items[:4])
    st_sample[down].mul_(2)
    second = lib.realized_change(st_sample, items[:4])
    check(f"[{core}] a state dict edited in place and passed again is loaded again: realized_change gives two different numbers (review C8)",
          first["kl_bits"] != second["kl_bits"], (first["kl_bits"], second["kl_bits"]))
    s_down = lib.state("S")[down]
    s_down.add_(1.0)
    raises(f"[{core}] save_patch: S's cached state changed in place stops it (state root against the one taken at load)", RuntimeError, lambda: lib.save_patch(M.Patch(), "after_edit"))
    raises(f"[{core}] copy_effect: S's cached state changed in place stops it", RuntimeError, lambda: lib.copy_effect(layer, skill, items[:1]))
    s_down.copy_(edited)
    check(f"[{core}] with S's values back, save_patch writes again", lib.save_patch(M.Patch(), "after_restore") == "after_restore")
    lib.reset()

    copied = lib._with_neurons(lib.state("S"), lib.state("F"), layer, torch.tensor(skill))
    bit = {name: [bool(lib._decide(m, y)[1][0, -1]) for y in items] for name, m in (("S", lib.model("S")), ("copy", lib._use(copied)))}
    agree = [y for y, a_, b_ in zip(items, bit["S"], bit["copy"]) if a_ == b_]
    parted = [y for y, a_, b_ in zip(items, bit["S"], bit["copy"]) if a_ != b_]
    check(f"[{core}] the fake: the copy moves the forced boundary at C-1 on some items and not on others", len(agree) >= 3 and parted, (bit, x["id"] in {y["id"] for y in agree}))
    moved = lib.realized_change(copied, agree)
    still = lib.realized_change(lib.state("S"), items)
    per = list(moved["per_layer"].values())
    check(f"[{core}] realized_change: an identity change moves nothing", still["total"] == 0.0 and still["kl_bits"] == 0.0 and all(v == 0.0 for v in still["per_layer"].values()))
    check(f"[{core}] realized_change: on one parse, zero before the skill layer and the change from it on", all(v == 0.0 for v in per[:layer]) and all(v > 1.0 for v in per[layer:])
          and moved["kl_bits"] > 0.1, per)
    check(f"[{core}] realized_change: the total is the stacked norm, at least the largest layer", moved["total"] >= max(per) - 1e-9 and moved["items"] == len(agree))
    check(f"[{core}] realized_change: on one parse, no item counted as parted", moved["parse_differs"] == 0 and moved["items_same_parse"] == len(agree))
    early = lib.realized_change(copied, parted[:1])
    check(f"[{core}] realized_change: an item whose forced boundary moved is counted and left out of the residual means (review C7)",
          early["parse_differs"] == 1 and early["total"] is None and early["per_layer"] is None and early["kl_bits"] > 0)
    mixed = lib.realized_change(copied, agree + parted[:1])
    check(f"[{core}] realized_change: with one parted item among same-parse items, the means are the same-parse items' alone",
          mixed["parse_differs"] == 1 and abs(mixed["total"] - moved["total"]) < 1e-9)
    st_parted = lib.step(parted[0])
    check(f"[{core}] step: where F's own parse moves the forced boundary, F under S's mask still parts at the skill layer, and says the parse differs",
          st_parted["parse_differs"] and st_parted["first_below"] == layer, st_parted["first_below"])
    names = lib._layers()
    h_own = lib._residuals(lib.model("F"), parted[0], names)[0]
    h_host = lib._residuals(lib.model("S"), parted[0], names)[0]
    own_cos = [float(F.cosine_similarity(a, b, dim=0)) for a, b in zip(h_host, h_own)]
    check(f"[{core}] registered failing input: F on its own parse parts from S before the skill layer", min(own_cos[:layer]) < 0.9, own_cos[:layer])

    whole = lib.sparse_sample(1.0, 0)
    check(f"[{core}] sparse_sample: fraction 1.0 is F by hash", M.state_root(whole) == M.state_root(lib.state("F")))
    held = lib._states["F"]
    lib._states["F"] = {k: (v + 1.0 if lib.BODY.match(k) and k.endswith(lib.NEURON_ROW + (lib.NEURON_COL,)) else v) for k, v in lib.state("S").items()}
    mlp = [k for k in lib.state("S") if lib.BODY.match(k) and k.endswith(lib.NEURON_ROW + (lib.NEURON_COL,))]
    total = sum(lib.state("S")[k].numel() for k in mlp)
    for frac in (0.1, 0.01):
        sample = lib.sparse_sample(frac, 7)
        drawn = sum(int((sample[k] != lib.state("S")[k]).sum()) for k in mlp)
        check(f"[{core}] sparse_sample: {frac} draws within 1% of fraction × all MLP entries", abs(drawn - frac * total) <= 0.01 * frac * total, (drawn, frac * total))
        k0 = mlp[0]
        moved_at = (sample[k0] != lib.state("S")[k0])
        check(f"[{core}] sparse_sample: {frac} scales Δ by 1/fraction, off the MLP nothing moves", torch.allclose((sample[k0] - lib.state("S")[k0])[moved_at], torch.full((int(moved_at.sum()),), 1 / frac), rtol=1e-4)
              and all(torch.equal(sample[k], lib.state("S")[k]) for k in lib.state("S") if k not in mlp))
    check(f"[{core}] sparse_sample: a seed fixes the draw, another seed moves it", M.state_root(lib.sparse_sample(0.1, 7)) == M.state_root(lib.sparse_sample(0.1, 7)) != M.state_root(lib.sparse_sample(0.1, 8)))
    lib._states["F"] = held
    raises(f"[{core}] sparse_sample: a fraction outside (0, 1]", ValueError, lambda: lib.sparse_sample(0.0, 0))

    # The instruments addendum (2026-11-08): the donor runs under the host's boundary mask. A donor that is F with its predictor turned
    # around parses the prompt differently from S; under S's mask it computes F's own rows (S and F share their predictor here), so
    # all neurons of the skill layer patched into S must give F's output, and `step` must part at the skill layer, not before.
    lib.reset()
    turned = copy.deepcopy(lib.model("F"))
    with torch.no_grad():
        turned.model.local_encoder.boundary_predictor_module.q_proj_layer.weight.neg_()
    ids = torch.tensor([Z.prompt_ids(tok, x["context"])])
    C = ids.shape[1]
    check(f"[{core}] the fake: the turned donor's predictor gives another mask on the prompt", not torch.equal(Z.predictor_mask(turned, ids)[0, :C - 1],
                                                                                      Z.predictor_mask(lib.model("S"), ids)[0, :C - 1]))
    held_f = lib._models["F"]
    lib._models["F"] = turned
    under = lib.patch(x, layer, range(I_SKILL))
    st_turned = lib.step(x)
    own_acts = lib.acts("F", x, layer)["acts"]
    lib._models["F"] = held_f
    check(f"[{core}] patch: with two predictor masks it runs, and all neurons equal the donor under the host's mask (F's output)",
          under["generated"] == rows_f[0]["generated"] and np.allclose(under["gold_prob_after"], rows_f[0]["gold_prob"], atol=1e-6)
          and under["own_masks_differ"] and under["donor_mask"] == "host", under)
    host_acts = lib.acts("F", x, layer)["acts"]
    check(f"[{core}] registered failing input: the donor's activations on its own mask differ from those under the host's mask",
          own_acts.shape != host_acts.shape or not torch.allclose(own_acts, host_acts, atol=1e-6))
    check(f"[{core}] step: the turned donor under S's mask parts at the skill layer, and says its own parse differs", st_turned["first_below"] == layer and st_turned["parse_differs"])

    # Adoption A3, `graft_decode`: F's body weights at chosen rows. Every row equals S with F's body by output bytes; no row equals S;
    # the answer span (from the deciding row C-1 on) carries the skill here, since it is written at the row that decides; the instruction
    # span does not, since this fake's attention writes nothing.
    form = [item(f'Say the letter " a ". Answer: "Q"\nSay the letter " {c} ". Answer: "', SKILL_BYTE, "spell", c, 50 + i) for i, c in enumerate("bcd")]
    swap = M.compose(lib.state("S"), lib.state("F"), ["body"])
    swap_rows = [Z.decode(lib._use(swap), tok, y) for y in form]
    s_rows = [Z.decode(lib.model("S"), tok, y) for y in form]
    lib.reset()
    spans = {"every": lambda pr: (0, math.inf), "none": lambda pr: (0, 0), "answer": lambda pr: (len(pr) - 1, math.inf),
             "instruction": lambda pr: tuple(1 + v for v in I.instruction_span(bytes(i - Z.OFFSET for i in pr[1:]).decode()))}
    got = {k: [lib.graft_decode(y, span) for y in form] for k, span in spans.items()}
    same = lambda a, b: [r["generated"] for r in a] == [r["generated"] for r in b]
    check(f"[{core}] graft_decode: every row equals S with F's body by output bytes, and the skill shows", same(got["every"], swap_rows) and all(r["correct"] for r in got["every"]))
    check(f"[{core}] graft_decode: no row equals S", same(got["none"], s_rows) and not any(r["correct"] for r in got["none"]))
    check(f"[{core}] graft_decode: the answer span carries the skill, the instruction span does not", all(r["correct"] for r in got["answer"]) and same(got["instruction"], s_rows))
    hooks = lib.graft_hooks(spans["every"])
    via_hooks = lib.realized_change(lib.state("S"), form)
    for h in hooks:
        h.remove()
    via_state = lib.realized_change(swap, form)
    check(f"[{core}] graft_hooks: the realized change of every row equals that of the swapped state", via_hooks["parse_differs"] == via_state["parse_differs"]
          and (via_state["total"] is None or abs(via_hooks["total"] - via_state["total"]) < 1e-5), (via_hooks["total"], via_state["total"]))
    a, b = I.instruction_span(form[0]["context"])
    check(f"[{core}] instruction_span: the test item's own question, before the answer mark", form[0]["context"].encode()[a:b] == b'Say the letter " b ".')
    raises(f"[{core}] instruction_span: a context without the answer mark", ValueError, lambda: I.instruction_span("no mark"))

    # Adoption A5, `add_at`: a zero vector leaves S as it is; a vector on the coordinate the head reads gives the skill's byte.
    lib.reset()
    handle = lib.add_at(8, torch.zeros(H_SIZE))
    zero = [Z.decode(lib.work_model(), tok, y) for y in items[:3]]
    handle.remove()
    push = torch.zeros(H_SIZE)
    push[7] = 40.0
    handle = lib.add_at(8, push)
    pushed = [Z.decode(lib.work_model(), tok, y) for y in items[:3]]
    handle.remove()
    check(f"[{core}] add_at: a zero direction equals S by output bytes", [r["generated"] for r in zero] == [r["generated"] for r in rows_s[:3]])
    check(f"[{core}] add_at: a direction on the coordinate the head reads gives the skill's byte", all(r["correct"] for r in pushed))
    check(f"[{core}] add_at: the hook is gone after remove", [Z.decode(lib.work_model(), tok, y)["generated"] for y in items[:3]] == [r["generated"] for r in rows_s[:3]])

    # The deciding row (SPEC §3.8, C51): the row that predicts gold byte j*, S's first wrong answer byte under `decode`, or the first
    # gold byte that is not a space when S is right, read on the prompt plus gold[:j*] on the parse `generate` builds. Here S writes no
    # Q, so j* is S's first error. C49's construction is j = 1 on a spaced gold; its body is kept below as a test-only reference.
    lib.reset()
    f_model, s_model = lib.model("F"), lib.model("S")

    def pair(c: str) -> tuple:
        prompt = f"Say the letter for case {c}"
        return item(prompt, " " + SKILL_BYTE, "spell", c, 70), item(prompt + " ", SKILL_BYTE, "spell", c, 71)

    def forced_at_c1(it: dict) -> bool:
        """`generate`'s class at the last prompt byte, from `decode`'s saved boundaries on the fake."""
        return len(Z.prompt_ids(tok, it["context"])) - 1 in Z.decode(f_model, tok, it)["boundaries"]

    def predictor_at_c1(it: dict) -> bool:
        ids = torch.tensor([Z.prompt_ids(tok, it["context"] + " ")])
        return bool(Z.predictor_mask(f_model, ids)[0, ids.shape[1] - 2])
    found = {}
    for c in "abcdefghijklmnop":
        spaced, moved = pair(c)
        found.setdefault(forced_at_c1(spaced) == predictor_at_c1(spaced), (spaced, moved))
    check(f"[{core}] the fake: the predictor's bit at C-1 with the space ahead equals the forced step's on some prompts and not on others", set(found) == {True, False})
    spaced, moved = found[True]
    spaced2, moved2 = found[False]

    def j_here(it: dict) -> int:
        """C51's offset computed here, apart from the library: S's first_error from its own decode, else the first non-space gold byte."""
        fe = Z.decode(s_model, tok, it)["first_error"]
        return (1 if it["gold"].startswith(" ") else 0) if fe is None else fe
    check(f"[{core}] C51: the deciding offset is S's first wrong byte from S's own decode, on every item read here, and the record says so",
          all(lib._deciding(it)["deciding_offset"] == j_here(it) and lib._deciding(it)["deciding_rule"] == lib.RULE_S for it in items + [spaced, moved, spaced2]))

    def c49_decide(m, it: dict) -> tuple:
        """The body of `_decide` under C49 (before 2026-11-09), kept here as the reference: j = 1 on a spaced gold, else 0, each position
        read on the input up to it, first with a boundary at C-1 and none at the space, again with the other bit when the row before
        prefers it."""
        off = 1 if it["gold"].startswith(" ") else 0
        prompt = lib._ids(it)
        C = prompt.shape[1]
        space = torch.tensor([[b + Z.OFFSET for b in it["gold"].encode("utf-8")[:off]]], dtype=prompt.dtype, device=prompt.device)
        xx = torch.cat([prompt, space], dim=1)
        mm = torch.zeros(xx.shape, dtype=torch.bool, device=xx.device)
        mm[:, :C] = Z.predictor_mask(m, prompt)
        for t in range(C - 1, xx.shape[1]):
            mm[0, t] = t == C - 1
            lg = lib._forward(m, xx[:, :t + 1], mm[:, :t + 1], C)
            byte = int(xx[0, t])
            prefer = bool(lg[t - 1, byte + Z.BOUNDARY] > lg[t - 1, byte])
            if prefer != bool(mm[0, t]):
                mm[0, t] = prefer
                lg = lib._forward(m, xx[:, :t + 1], mm[:, :t + 1], C)
        return xx, mm, lg

    def as_c49(m, it: dict, j) -> bool:
        xa, ma, la = lib._decide(m, it, j)
        xb, mb, lb = c49_decide(m, it)
        return xa.shape == xb.shape and torch.equal(xa, xb) and torch.equal(ma, mb) and torch.equal(la, lb)
    unspaced = items[:3]
    check(f"[{core}] C51 against C49: where j* is C49's byte (gold Q, S wrong at 0), the input, parse and logits are C49's, on S and on F",
          all(lib._deciding(it)["deciding_offset"] == 0 and as_c49(mm_, it, None) for it in unspaced for mm_ in (s_model, f_model)))
    check(f"[{core}] C51 against C49: at C49's byte of a spaced gold (j = 1) the input, parse and logits are C49's, on both kinds of prompt, on S and on F",
          all(as_c49(mm_, it, 1) for it in (spaced, spaced2) for mm_ in (s_model, f_model)))
    check(f"[{core}] registered failing input: j off by one from C49's byte (0 on a spaced gold) is not C49's read",
          not any(as_c49(mm_, it, 0) for it in (spaced, spaced2) for mm_ in (s_model, f_model)))

    def same_decide(a: dict, ja: int, b: dict, jb: int) -> bool:
        xa, ma, la = lib._decide(f_model, a, ja)
        xb, mb, lb = lib._decide(f_model, b, jb)
        return xa.shape == xb.shape and torch.equal(xa, xb) and torch.equal(ma, mb) and torch.allclose(la, lb)
    check(f"[{core}] deciding row: gold ' Q' at offset 1 gives the input, parse and logits of gold 'Q' at offset 0 on the prompt plus ' ', where the predictor's bit at C-1 is the forced one",
          same_decide(spaced, 1, moved, 0))
    a_sp, a_mv = lib.acts("F", spaced, layer, offset=1), lib.acts("F", moved, layer, offset=0)
    d_sp, d_mv = lib.ablate_effect(spaced, layer, skill, model="F", offset=1), lib.ablate_effect(moved, layer, skill, model="F", offset=0)
    check(f"[{core}] deciding row: acts and ablate_effect at offset 1 read that same row, and their records say offset 1, byte Q, offset given",
          a_sp["decides"] == a_mv["decides"] and torch.equal(a_sp["acts"], a_mv["acts"]) and abs(d_sp["logit_change"] - d_mv["logit_change"]) < 1e-9
          and d_sp["deciding_offset"] == a_sp["deciding_offset"] == 1 and d_sp["deciding_gold_byte"] == SKILL_BYTE and d_sp["deciding_rule"] == lib.RULE_GIVEN
          and d_sp["logit_change"] < -1.0)
    st_sp = lib.step(spaced, offset=1)
    check(f"[{core}] deciding row: step at offset 1 reads the byte after the space, Q on F", st_sp["F"]["byte"] == SKILL_BYTE and st_sp["deciding_offset"] == 1)
    x2, m2, _ = lib._decide(f_model, spaced2, 1)
    C2 = len(Z.prompt_ids(tok, spaced2["context"]))
    check(f"[{core}] deciding row: where the predictor's bit at C-1 differs from the forced step's, `_decide` keeps `generate`'s class there",
          bool(m2[0, C2 - 1]) == forced_at_c1(spaced2) and x2.shape[1] == C2 + 1)
    check(f"[{core}] registered failing input: the prompt-plus-space item takes the predictor's bit at C-1, which `generate` never builds on this prompt",
          bool(lib._decide(f_model, moved2, 0)[1][0, C2 - 1]) != forced_at_c1(spaced2))
    probe_spaced = lib.realized_change(lib.state("S"), [spaced, spaced2], offset=1)
    check(f"[{core}] realized_change at offset 1 counts the items read there, and keeps each same-parse item's total by id",
          probe_spaced["deciding_offsets"] == {"1": 2} and set(probe_spaced["per_item"]) == {spaced["id"], spaced2["id"]} and probe_spaced["total"] == 0.0)

    # A3's row positions (stage A review C3): in a plain forward a graft span that holds one known position grafts that row alone. The
    # skill sits in layer `layer`, where F's module output differs from S's on every row, and attention writes nothing on this fake,
    # so the rows that move at that layer's output are the grafted rows.
    lib.reset()
    y = items[1]
    _, mask_y, _ = lib._decide(lib.work_model(), y)
    ends = mask_y[0].nonzero().squeeze(1).tolist() if pooled else list(range(mask_y.shape[1]))
    k, held = 1, {}
    p_k = ends[k]

    def moved_rows(span) -> list:
        grab = lib.work_model().get_submodule(f"model.layers.{layer}").register_forward_hook(lambda _, __, out: held.__setitem__("h", out[0].detach().clone()))
        try:
            lib._decide(lib.work_model(), y)
            base, base_mask = held["h"], lib._PARSE["last"][1]
            handles = lib.graft_hooks(span)
            try:
                lib._decide(lib.work_model(), y)
            finally:
                for g in handles:
                    g.remove()
        finally:
            grab.remove()
        assert lib._PARSE["last"][1] == base_mask, "the graft moved the parse, so its rows cannot be compared"
        return (held["h"] - base).abs().sum(-1).nonzero().squeeze(1).tolist()
    one = lambda pr: (p_k, p_k + 1)          # noqa: E731
    check(f"[{core}] graft_hooks: a span holding only position {p_k} grafts row {k} alone (the row whose patch ends there)", moved_rows(one) == [k], moved_rows(one))
    good_positions = lib._row_positions
    lib._row_positions = lambda rows: (lambda pos, prompt, key: ([q + 1 for q in pos], prompt, key))(*good_positions(rows))
    check(f"[{core}] registered failing input: row positions one byte late graft another row, or none", moved_rows(one) != [k])
    lib._row_positions = good_positions
    lib.reset()
    handles = lib.graft_hooks(lambda pr: tuple(1 + v for v in I.instruction_span(bytes(i - Z.OFFSET for i in pr[1:]).decode())))
    try:
        spans_ok = lib.realized_change(lib.state("S"), [item(f'Say " a ". Answer: "Q"\nSay " {c} ". Answer: "', " Q", "spell", c, 80) for c in "bc"], offset=1)
    finally:
        for g in handles:
            g.remove()
    check(f"[{core}] graft_hooks on an input that holds the gold's space read the span in prompt coordinates (the instruction span does not raise)",
          spans_ok["items"] == 2 and spans_ok["deciding_offsets"] == {"1": 2})


def boot_lib(tmp: pathlib.Path, core: str, items: list):
    """A fresh helper library booted on `core` with `items` as its dev and probe set."""
    import importlib
    from infra.pg import bytegraft_lib as lib
    lib = importlib.reload(lib)
    root = tmp / f"items_{core}"
    (root / "scratch").mkdir(parents=True)
    I.write_set(root / "dev.jsonl", items)
    M.Patch().write(root / "start")
    cfg = {"dev": str(root / "dev.jsonl"), "probe": str(root / "dev.jsonl"), "core": f"infra.aws_pg.jobs.bytegraft_dryrun_core:{core}", "seed": 0,
           "device": "cpu", "outbox": str(root / "outbox"), "scratch": str(root / "scratch"), "start_patch": str(root / "start")}
    (root / "lib.json").write_text(json.dumps(cfg))
    lib.boot(str(root / "lib.json"))
    return lib


def forced_generate(model, it: dict, j: int) -> list:
    """The other way to build the parse over the prompt plus gold[:j]: the fake's own `generate`, one step per byte (this fake recomputes
    the whole prefix at each step, so it tests where each bit lands and the fixed-point loop, not Bolmo's cached steps), under a logits
    processor that keeps only gold byte i's two classes at the step that writes byte i (as `generate` forces its first step). Returns the
    boundary bits it builds at positions C-1 to C+j-1."""
    gold = it["gold"].encode("utf-8")
    calls = {"n": 0}

    def force(_, scores):
        k = calls["n"]
        calls["n"] += 1
        if k == 0:
            return scores
        g = gold[k - 1] + Z.OFFSET
        kept = torch.full_like(scores, -100_000.0)
        kept[0, g], kept[0, g + Z.BOUNDARY] = scores[0, g], scores[0, g + Z.BOUNDARY]
        return kept
    ids = Z.prompt_ids(model.tok, it["context"])
    model.generate(torch.tensor([ids]), max_new_tokens=j + 1, do_sample=False, stopping_criteria=[Z.ByteStop(j)], logits_processor=[force])
    Z.free_cache(model)
    return [k >= Z.BOUNDARY for k in model.classes[len(ids) - 1:len(ids) + j]]


def test_late_skill(tmp: pathlib.Path):
    """C51's known answers on `LateSkillBolmo` (FIRST " ") and `LateSkillABolmo` (FIRST "A"): S writes FIRST right and errs at the
    second byte, F writes FIRST + "QQ". The deciding row reads gold byte 1, where the two differ; the forced-prefix parse equals the
    fake `generate`'s own boundaries and a forced `generate`'s; `offset=` reads another row; S's first error is cached by S's state root.
    The C49 rule is registered as failing on the "A" item: it reads the byte both models write right and shows no difference."""
    letters = "bcdefghijklmnop"
    for core in ("late_skill_core", "late_skill_a_core"):
        first = " " if core == "late_skill_core" else "A"
        its = [item(f"Sayitforcase{c}:", first + SKILL_BYTE * 2, "spell", c, i) for i, c in enumerate(letters)]
        lib = boot_lib(tmp, core, its)
        tok, layer, skill = lib.tokenizer(), SKILL_LAYER, list(SKILL_NEURONS)
        s_m, f_m = lib.model("S"), lib.model("F")
        rows_s = {it["id"]: Z.decode(s_m, tok, it) for it in its}
        rows_f = {it["id"]: Z.decode(f_m, tok, it) for it in its}
        check(f"[{core}] the fake: F writes {first!r}QQ on every item, S writes {first!r} right and errs at the second byte",
              all(r["correct"] for r in rows_f.values()) and all(r["first_error"] == 1 for r in rows_s.values()), [r["generated"] for r in rows_s.values()][:3])
        decodes = {"n": 0}
        real_decode = Z.decode

        def counted(*args, **kw):
            decodes["n"] += 1
            return real_decode(*args, **kw)
        Z.decode = counted
        try:
            d0 = [lib._deciding(it) for it in its]
            n_first = decodes["n"]
            again = [lib._deciding(it) for it in its]
            check(f"[{core}] C51: j* = 1 on every item, rule S's first wrong byte, S decoded once per item and kept",
                  all(d["deciding_offset"] == 1 and d["deciding_rule"] == lib.RULE_S for d in d0) and n_first == len(its) and decodes["n"] == n_first and again == d0)
            check(f"[{core}] the cache key holds S's state root", all(k[3] == lib._S_CHECK["root"] for k in lib._S_FIRST))
            lib._S_FIRST.clear()
            check(f"[{core}] known_s_rows: S's rows already read give the offsets with no decode", lib.known_s_rows(list(rows_s.values())) == len(its)
                  and [lib._deciding(it) for it in its] == d0 and decodes["n"] == n_first)
            raises(f"[{core}] known_s_rows: a row that gives a known item another first error raises", ValueError,
                   lambda: lib.known_s_rows([{**rows_s[its[0]["id"]], "first_error": 2}]))
            s_state = lib.state("S")
            down = f"model.layers.{layer}.mlp.down_proj.weight"
            kept_down = s_state[down].clone()
            s_state[down].add_(1.0)
            raises(f"[{core}] registered failing input: S's cached state changed in place stops the lookup (state root against the one at load)",
                   RuntimeError, lambda: lib._deciding(its[0]))
            s_state[down].copy_(kept_down)
            lib._check_s(full=True)
            edited = lib._with_neurons(s_state, lib.state("F"), layer, torch.tensor(skill))
            held_state, held_model, held_check = lib._states["S"], lib._models.pop("S"), dict(lib._S_CHECK)
            lib._states["S"] = edited
            lib._S_CHECK.update(root=M.state_root(edited), fingerprint=lib._fingerprint(edited))
            M.load_state(lib.model("S"), edited)
            raises(f"[{core}] registered failing input (review N6): S's model written on the GPU since it loaded stops the lookup", RuntimeError,
                   lambda: lib._deciding(its[0]))
            lib._S_CHECK["gpu"] = lib._param_fp(lib.model("S"))     # as `model` takes it when an override loads with S
            n_before = decodes["n"]
            d_edit = lib._deciding(its[0])
            check(f"[{core}] an edited S (another state root) does not reuse the first error: it decodes again and, now right, reads C49's byte",
                  decodes["n"] == n_before + 1 and d_edit["deciding_rule"] == lib.RULE_GOLD and d_edit["deciding_offset"] == (1 if first == " " else 0), d_edit)
            a_right = lib.acts("S", its[0], layer)
            check(f"[{core}] B4: with S right there is no wrong byte, so margin and margin_folded are None and say why; top_two_margin is read",
                  a_right["margin"] is None and a_right["margin_folded"] is None and a_right["margin_note"] == lib.NO_WRONG_RIGHT and a_right["wrong_byte"] is None
                  and a_right["top_two_margin"] > 0, a_right["margin_note"])
            lib._states["S"], lib._models["S"] = held_state, held_model
            lib._S_CHECK.clear()
            lib._S_CHECK.update(held_check)
        finally:
            Z.decode = real_decode

        # the forced-prefix parse against the fake generate's own boundaries (S wrote gold[:1], F gold[:2]) and against a forced generate
        def bits(m, it, j) -> list:
            C = len(Z.prompt_ids(tok, it["context"]))
            return lib._decide(m, it, j)[1][0, C - 1:C + j].tolist()

        def own(row, it, j) -> list:
            C = len(Z.prompt_ids(tok, it["context"]))
            return [t in set(row["boundaries"]) for t in range(C - 1, C + j)]

        def pred_c1(m, it) -> bool:
            ids = torch.tensor([Z.prompt_ids(tok, it["context"] + first)])
            return bool(Z.predictor_mask(m, ids)[0, ids.shape[1] - 2])
        differ = [it for it in its if pred_c1(f_m, it) != own(rows_f[it["id"]], it, 1)[0]]
        check(f"[{core}] the fake: on some prompts the predictor's bit at C-1 differs from the forced class, on others not", 0 < len(differ) < len(its), len(differ))
        check(f"[{core}] forced-prefix parse = the fake generate's own boundaries over the prefix: S at j* = 1, F at 2, on every prompt, those where the bits differ among them",
              all(bits(s_m, it, 1) == own(rows_s[it["id"]], it, 1) and bits(f_m, it, 2) == own(rows_f[it["id"]], it, 2) for it in its))
        check(f"[{core}] forced-prefix parse = a forced generate's, step by step (gold's two classes kept), S at 2 where S's own argmax is not gold, F at 2",
              all(bits(s_m, it, 2) == forced_generate(s_m, it, 2) and bits(f_m, it, 2) == forced_generate(f_m, it, 2) for it in its))
        raises(f"[{core}] registered failing input: a parse that does not settle raises", ValueError, lambda: _unsettled(lib, s_m, its[0]))

        # the deciding row where the two differ, and the C49 rule registered as failing on the "A" item
        it = its[0]
        st, st0 = lib.step(it), lib.step(it, offset=0)
        drop, drop0 = lib.ablate_effect(it, layer, skill, model="F"), lib.ablate_effect(it, layer, skill, model="F", offset=0)
        wrong = rows_s[it["id"]]["generated"][1] + Z.OFFSET
        check(f"[{core}] at j*: S picks its own wrong byte, F picks Q, they part at the skill layer, and F's skill neurons hold the gold logit",
              st["S"]["id"] == wrong and st["F"]["byte"] == SKILL_BYTE and st["first_below"] == layer and drop["logit_change"] < -1.0 and st["deciding_offset"] == 1,
              (st["S"], st["F"], st["first_below"], drop["logit_change"]))
        wrong_s = bytes([rows_s[it["id"]]["generated"][1]]).decode()
        check(f"[{core}] B4 at j*: S's margin is negative and F's positive, against the byte S wrote ({wrong_s!r}), and ablating F's skill neurons lowers F's margin",
              st["margins"]["S"]["margin"] < 0 < st["margins"]["F"]["margin"] and st["wrong_byte"] == wrong_s and drop["margin_change"] < 0
              and isinstance(drop["margin_change"], float), (st["margins"], drop["margin_change"]))
        acts_s = [lib.acts("S", y, layer) for y in its]
        check(f"[{core}] B4: S's own decision at j* (its wrong byte) has the sign of its margin on every item", all(a_["margin"] < 0 for a_ in acts_s))
        a_def, a_at, a_0 = lib.acts("F", it, layer), lib.acts("F", it, layer, offset=1), lib.acts("F", it, layer, offset=0)
        check(f"[{core}] offset = j* equals the default; offset 0 reads another row", torch.equal(a_def["acts"], a_at["acts"]) and a_def["decides"] == a_at["decides"]
              and (a_0["decides"] != a_def["decides"] or a_0["acts"].shape != a_def["acts"].shape) and a_at["deciding_rule"] == lib.RULE_GIVEN)
        check(f"[{core}] B4: at another offset there is no wrong byte of S's there, so the margin is None and says why",
              a_0["margin"] is None and a_0["margin_note"] == lib.NO_WRONG_OFFSET and a_at["margin"] == a_def["margin"])
        for bad in (3, -1):
            raises(f"[{core}] offset {bad} outside the answer's 3 bytes raises", ValueError, lambda: lib.acts("F", it, layer, offset=bad))
        if first == "A":
            check(f"[{core}] registered failing input: C49's byte (offset 0) reads the byte both models write right and shows no difference",
                  st0["S"]["byte"] == st0["F"]["byte"] == "A" and st0["first_below"] is None and abs(drop0["change"]) < 1e-6, (st0["S"], st0["F"], st0["first_below"], drop0["change"]))
        else:
            check(f"[{core}] C51 against C49: on this spaced item j* = 1 is C49's byte, and the input, parse and logits are those of C49's offset 1",
                  lib._deciding(it)["deciding_offset"] == 1 and all(torch.equal(u, v) for u, v in zip(lib._decide(f_m, it), lib._decide(f_m, it, 1))))
            check(f"[{core}] registered failing input: j* off by one (2) is another input and another row",
                  lib._decide(f_m, it, 2)[0].shape[1] == lib._decide(f_m, it)[0].shape[1] + 1)


def _unsettled(lib, m, it: dict):
    """`_decide` on a model whose row C-2 reads the bit at C-1 and prefers the other one (as a row that read a later bit could), so its
    parse never settles."""
    real = lib._forward

    def moving(mm, x, mask, n_prompt=None):
        out = real(mm, x, mask, n_prompt).clone()
        C = len(Z.prompt_ids(lib.tokenizer(), it["context"]))
        b = int(x[0, C - 1])
        out[C - 2, b + Z.BOUNDARY] = out[C - 2, b] + (-1.0 if bool(mask[0, C - 1]) else 1.0)
        return out
    lib._forward = moving
    try:
        return lib._decide(m, it, 1)
    finally:
        lib._forward = real


def test_margin_sign(tmp: pathlib.Path):
    """B4's registered failing input: a row built so the folded margin and the outcome disagree. The gold byte's two classes stand at 1.0
    each (folded 1.69), the wrong byte's at 1.5 and -20 (folded 1.5): `generate`'s argmax over 520 classes writes the wrong byte, so the
    outcome's sign is negative; `margin` reads -0.5, `margin_folded` +0.19."""
    from infra.pg import bytegraft_lib as lib
    lib.core = make_skill_core(SkillBolmo)
    g, w = ord("Q") + Z.OFFSET, ord("x") + Z.OFFSET
    row = torch.full((Z.VOCAB,), -20.0)
    row[g], row[g + Z.BOUNDARY], row[w], row[w + Z.BOUNDARY] = 1.0, 1.0, 1.5, -20.0
    d = {"class": g, "wrong_class": w, "wrong_note": None}
    got = lib._margins(row, d)
    decision = int(row.argmax()) % Z.BOUNDARY
    check("B4: the margin's sign is the outcome under the argmax over 520 classes (the wrong byte wins)", decision == w and got["margin"] < 0 and abs(got["margin"] + 0.5) < 1e-12)
    check("B4: registered failing input, the folded margin has the other sign on this row", got["margin_folded"] > 0, got["margin_folded"])
    check("B4: top_two_margin is the wrong byte's lead over the gold byte's larger class", abs(got["top_two_margin"] - 0.5) < 1e-12)


def test_forced_reads(tmp: pathlib.Path):
    """O10's known answers on `TableBolmo` (adoptions B2, B3): no forced byte is `decode`; forcing every byte returns gold; "aZc", one wrong
    byte, completes with one forced byte and reads sdt 1; "aZcYe", wrong at bytes 1 and 3, needs exactly two and reads sdt 2. Registered
    failing inputs: a processor that starts forcing one step late, and sdt counted on the folded argmax, which the row reading 'c' makes
    differ from the argmax over 520 classes."""
    one, two = item("Spellit:", "aZc", "spell", "a", 0), item("Spellit:", "aZcYe", "spell", "b", 1)
    last = item("Spellit:", "abc", "spell", "c", 2)
    lib = boot_lib(tmp, "table_core", [one, two, last])
    m, tok = lib.model("S"), lib.tokenizer()
    plain = {x["id"]: Z.decode(m, tok, x) for x in (one, two)}
    check("[table] the fake: S writes 'abx' and 'abxxx', first errors at 1", plain[one["id"]]["generated"] == b"abx" and plain[two["id"]]["generated"] == b"abxxx"
          and plain[one["id"]]["first_error"] == plain[two["id"]]["first_error"] == 1, {k: v["generated"] for k, v in plain.items()})
    check("[table] no forced byte (through -1) is decode, byte for byte", all(Z.decode_forced(m, tok, x, -1)["generated"] == plain[x["id"]]["generated"] for x in (one, two)))
    check("[table] forcing every answer byte returns gold on every item", all(Z.decode_forced(m, tok, x, len(x["gold"]) - 1)["generated"] == x["gold"].encode() for x in (one, two)))
    r1, r2 = lib._forced_divergence(one), lib._forced_divergence(two)
    check("[table] B2: one wrong byte, completed with one forced byte; B3: sdt 1", r1["forced"] == [1] and r1["forced_needed"] == 1 and r1["completed_after"] == {"1": True, "2": True, "3": True}
          and r1["sdt"] == 1 and r1["outputs"] == ["aZc"], r1)
    check("[table] B2: wrong at bytes 1 and 3, needs exactly two forced bytes, the second at 3; B3: sdt 2", r2["forced"] == [1, 3] and r2["forced_needed"] == 2
          and r2["completed_after"] == {"1": False, "2": True, "3": True} and r2["outputs"] == ["aZcdx", "aZcYe"] and r2["sdt"] == 2, r2)
    check("[table] B3: the picked bytes, the gold's rank 1 where S agrees, the margins' signs", r2["tf_picked"] == [ord(c) for c in "abcde"]
          and [rk == 1 for rk in r2["tf_gold_rank"]] == [True, False, True, True, True] and [mg > 0 for mg in r2["tf_margin"]] == [True, False, True, False, True], r2)
    r3 = lib._forced_divergence(last)
    check("[table] Y37 as amended (review of 2026-11-09, C2): gold 'abc', S writes 'abx', wrong at the last byte only; the one forced byte is the last, "
          "so the item completes by construction and is marked; 'aZc' and 'aZcYe' are not", r3["forced"] == [2] and r3["completed_after"]["1"] and r3["j_star_is_last_byte"]
          and r3["last_forced_is_last_byte"] and not r1["j_star_is_last_byte"] and not r2["j_star_is_last_byte"] and not r2["last_forced_is_last_byte"], r3)
    check("[table] N1: sdt's first counted position is j* on all three, with a positive top-two margin there; N7: the sdt parse's passes are recorded",
          [r["sdt_first"] for r in (r1, r2, r3)] == [1, 1, 2] and all(r["sdt_first_is_j_star"] and r["sdt_first_top_two_margin"] > 0 and r["sdt_passes"] >= 1 for r in (r1, r2, r3)),
          [(r["sdt_first"], r["sdt_first_top_two_margin"], r["sdt_passes"]) for r in (r1, r2, r3)])
    check("[table] the processor list generate builds in a forced decode is [ForceGold, StepLog]", lib.generate_processors(one) == [["ForceGold", "StepLog"]])
    fresh = item("Spellit:", "aZq", "spell", "d", 3)
    known_before = len(lib._S_FIRST)
    at_fresh, at_known = lib._deciding(fresh, 1), lib._deciding(one, 1)
    check("[table] N5 (review of 2026-11-09): an offset given on an item whose S error this process does not hold decodes nothing and says so; at a known j* "
          "it gives S's wrong class", at_fresh["wrong_class"] is None and at_fresh["wrong_note"] == lib.NO_WRONG_UNKNOWN and len(lib._S_FIRST) == known_before
          and at_known["wrong_class"] == ord("b") + Z.OFFSET, (at_fresh, at_known))

    class Added:
        """A processor `generate` might add by itself (a min-length or suppress-tokens processor), here doing nothing."""

        def __call__(self, input_ids, scores):
            return scores
    m._get_logits_processor = lambda logits_processor=None, **kw: [Added(), *logits_processor]
    raises("[table] registered failing input: a processor generate adds by itself stops the forced read", ValueError, lambda: lib.generate_processors(one))
    check("[table] the watch leaves generate's own builder in place", "_get_logits_processor" not in vars(m))
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    fc = r2["forced_parse_checks"]
    check("[table] U2: the forced run still wrong after one forced byte is compared at its first wrong byte (3) with `_decide` there, and on this fake "
          "whose forward and generate agree the C53 rule reads equal; the item completed after one forced byte has nothing to compare",
          len(fc) == 1 and fc[0]["at"] == 3 and fc[0]["forced_through"] == 1 and fc[0]["byte_equal"] and fc[0]["bits_equal"] and fc[0]["dp"] < 1e-6
          and round1.rounding_outcome(fc)["outcome"] == "equal" and r1["forced_parse_checks"] == [], fc)
    good = Z.ForceGold

    class Late(good):
        """Starts one step late: call k forces gold byte k - 2, so each forced byte lands at the step after its own."""

        def __call__(self, input_ids, scores):
            k = self.calls
            self.calls += 1
            if not 2 <= k <= self.through + 2:
                return scores
            g = self.gold[k - 2] + Z.OFFSET
            kept = torch.full_like(scores, -100_000.0)
            kept[:, g], kept[:, g + Z.BOUNDARY] = scores[:, g], scores[:, g + Z.BOUNDARY]
            return kept
    Z.ForceGold = Late
    try:
        late_row = Z.decode_forced(m, tok, one, 1)
        raises("[table] registered failing input: a processor that starts forcing one step late writes a wrong byte where gold was forced, and the read stops",
               ValueError, lambda: lib._forced_divergence(one))
    finally:
        Z.ForceGold = good
    check("[table] under that processor the forced run is wrong at byte 1, the byte it was to force", late_row["first_error"] == 1 and late_row["generated"] != b"aZc", late_row["generated"])
    x_, _, logits = lib._decide(m, two, len(two["gold"]) - 1)
    C = x_.shape[1] - (len(two["gold"]) - 1)
    folded_sdt = sum(int(torch.argmax(lib._fold(logits[C - 1 + i]))) != b + Z.OFFSET for i, b in enumerate(two["gold"].encode()))
    check("[table] registered failing input: sdt on the folded argmax reads 1 where the read's sdt reads 2 (the row reading 'c')", folded_sdt == 1 and r2["sdt"] == 2, folded_sdt)


def stand_in_job(root: pathlib.Path, rows: dict, twin: pathlib.Path) -> SimpleNamespace:
    """The few parts of a round job `deciding_row_check` uses, on a booted library: the results-table root, `work` holding lib.json, the
    job's own bases rows written where `rows_at` reads them, and look2's stored rows at `twin`."""
    def round_file(name: str) -> pathlib.Path:
        (root / "board" / "rounds" / "R1").mkdir(parents=True, exist_ok=True)
        return root / "board" / "rounds" / "R1" / name
    job = SimpleNamespace(root=root / "board", work=root, a=SimpleNamespace(twin=str(twin), core="fake"), round_file=round_file,
                          count=lambda *a: None, push=lambda: None)
    job.write_json = lambda name, value: round_file(name).write_text(json.dumps(value, default=str))
    bases = round_file("stage_a") / "bases"
    bases.mkdir(parents=True, exist_ok=True)
    twin.mkdir(parents=True, exist_ok=True)
    from infra.aws_pg.jobs import bytegraft_bank
    for name, rs in rows.items():
        bytegraft_bank.write_rows(rs, bases / f"items_bases.{name}.parquet")
        bytegraft_bank.write_rows(rs, twin / f"twin_{name}_decode.parquet")
    return job


def test_record_versions(tmp: pathlib.Path):
    """Record versions (2026-11-09, after r1a_3 met r1a_2's A18 record without the margin fields): a saved step file of an older version,
    or of no version, is read again and the old file is kept aside under a name that says its version, and the new file lists what it
    replaced; a saved file of the code's version is reused without running its step; the same for a `Job.once` record, whose version sits
    beside it; a name not in the table is version 1 and its unversioned file is reused. Registered failing input: a set-aside name that is
    already taken raises."""
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    J = importlib.import_module("infra.aws_pg.jobs.bytegraft_bank")
    root = tmp / "table"
    job = SimpleNamespace(root=root, metrics={}, round_file=lambda name: root / "rounds" / "R1" / name, dump=lambda **kw: None, push=lambda *a: None)
    step_file = job.round_file("stage_a_attribution.json")
    step_file.parent.mkdir(parents=True)
    step_file.write_text(json.dumps({"default_0": {"spearman": 0.5}}))
    ran = []
    part = round1.Part(job, "attribution")
    got = part.step("default_0", lambda: ran.append(1) or {"spearman": 0.9, "spearman_margin": 0.8})
    aside = job.round_file("stage_a/replaced/rounds__R1__stage_a_attribution.v1.json")
    saved = json.loads(step_file.read_text())
    check("[versions] an A18 step file with no version (version 1) is read again at version 2; the old file is kept aside by its version, and the new "
          "file carries its version and what it replaced", ran == [1] and got["spearman"] == 0.9 and json.loads(aside.read_text()) == {"default_0": {"spearman": 0.5}}
          and saved["__version__"] == J.record_version("attribution") == 2 and saved["__replaced__"]["moved_to"] == str(aside.relative_to(root))
          and job.metrics["records_replaced"][0]["version"] == 1 and "__version__" not in part.rec, saved)
    again = round1.Part(job, "attribution").step("default_0", lambda: ran.append(2) or {"spearman": 0.0})
    check("[versions] a step file of the code's version is reused, its step not run, and it keeps the record of what it replaced",
          ran == [1] and again["spearman"] == 0.9 and json.loads(step_file.read_text())["__replaced__"]["version"] == 1)
    plain = job.round_file("stage_a_bases.json")
    plain.write_text(json.dumps({"S": {"C": 23.8}}))
    check("[versions] a read not in the table is version 1, so its unversioned file is reused", round1.Part(job, "bases").step("S", lambda: {"C": 0.0}) == {"C": 23.8})
    once_file = job.round_file("neuron_map.json")
    once_file.write_text(json.dumps({"chosen": ["old"]}))
    new = J.Job.once(job, "neuron_map", lambda: {"chosen": ["new"], "chosen_by": "ranking_margin"})
    tag = json.loads(job.round_file("neuron_map.version.json").read_text())
    reused = J.Job.once(job, "neuron_map", lambda: {"chosen": ["third"]})
    check("[versions] a Job.once record of an older version is read again and set aside, its version written beside it; the next call reuses it",
          new["chosen"] == ["new"] and tag["version"] == 2 and tag["replaced"]["version"] == 1 and reused == new
          and json.loads(job.round_file("stage_a/replaced/rounds__R1__neuron_map.v1.json").read_text()) == {"chosen": ["old"]}, tag)
    step_file.write_text(json.dumps({"default_0": {"spearman": 0.4}}))
    raises("[versions] registered failing input: a set-aside name already taken raises, so no set-aside record is overwritten", FileExistsError,
           lambda: round1.Part(job, "attribution"))


def test_recall_and_split(tmp: pathlib.Path):
    """Adoption B9's two scores and O17's tensor split (SPEC C62) on known inputs: attribution that orders the exact top 2 first needs 2
    ablations, one that orders them last needs all 4; the slope of 0.5·x on x is 0.5; the body's 11 tensor kinds per layer split 7 to
    attention (q, k, v, o, q_norm, k_norm, post_attention_layernorm) and 4 to the MLP (gate, up, down, post_feedforward_layernorm), a kind
    in neither is left out and named, and a pre-norm layer raises."""
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    check("[recall] B9: 2 ablations when attribution ranks the exact top 2 first, 4 of 4 when it ranks them last, None with fewer neurons than k",
          round1.verified_recall([4, 3, 2, 1], [4, 3, 2, 1], 2) == 2 and round1.verified_recall([1, 2, 3, 4], [4, 3, 2, 1], 2) == 4
          and round1.verified_recall([1, 2], [1, 2], 10) is None)
    nd, ok, low = ({"outcome": "not decidable at this size", "spearman": 0.99}, {"outcome": "pass", "spearman": 0.9}, {"outcome": "fail", "spearman": 0.5})
    check("[outcome] Y39 and Y41 read their layers' own checks: every layer not decidable gives not decidable at this size (GPU test run 3 read holds "
          "there); a decidable layer below 0.7 gives refuted, even beside an undecidable one; every layer decidable at 0.7 or more gives holds; none gives None",
          round1.prediction_outcome([nd, nd, nd]) == "not decidable at this size" and round1.prediction_outcome([ok, nd]) == "not decidable at this size"
          and round1.prediction_outcome([ok, low, nd]) == "refuted" and round1.prediction_outcome([ok, ok, ok]) == "holds" and round1.prediction_outcome([]) is None)
    check("[recall] B9: the least-squares slope of 0.5·x on x is 0.5; with x constant there is none",
          abs(round1.ls_slope([1.0, 2.0, 3.0], [0.5, 1.0, 1.5]) - 0.5) < 1e-12 and round1.ls_slope([1.0, 1.0], [0.0, 1.0]) is None)
    kinds = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm",
             "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "post_feedforward_layernorm"]
    names = [f"model.layers.{i}.{k}.weight" for i in range(2) for k in kinds] + ["lm_head.weight", "model.norm.weight"]
    split = round1.body_split(names + ["model.layers.1.extra.weight"])
    check("[split] O17: 7 kinds to attention and 4 to the MLP per layer, disjoint, a body tensor in neither named in left, nothing outside the body",
          len(split["attention"]) == 14 and len(split["mlp"]) == 8 and split["left"] == ["model.layers.1.extra.weight"]
          and all(".mlp." in k or "post_feedforward" in k for k in split["mlp"]), split)
    raises("[split] registered failing input: a pre-norm layer (post_attention_layernorm with no post_feedforward_layernorm) raises", ValueError,
           lambda: round1.body_split([k for k in names if "post_feedforward" not in k]))


def test_copy_margin(tmp: pathlib.Path):
    """C61's known answers: copying a neuron that raises the gold byte's margin without flipping an item gives gained − lost 0 and a positive
    mean margin change, and ranks first by margin; a copy of a neuron equal in S and F gives a margin change of exactly 0."""
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    its = [item(f"Sayitforcase{c}:", SKILL_BYTE, "spell", c, i) for i, c in enumerate("bcd")]
    lib = boot_lib(tmp / "weak", "weak_skill_core", its)
    weak, equal = lib.copy_effect(SKILL_LAYER, [WeakSkillBolmo.WEAK], its), lib.copy_effect(SKILL_LAYER, [11], its)
    rows = [{"layer": SKILL_LAYER, "neuron": n, "score": r["gained"] - r["lost"], "margin_change_mean": r["margin_change_mean"]}
            for n, r in ((11, equal), (WeakSkillBolmo.WEAK, weak))]
    check("[copy] C61: the weak neuron flips no item (score 0) and raises the margin on every item; it ranks first by margin", weak["gained"] == weak["lost"] == 0
          and weak["margin_change_mean"] > 0 and weak["margin_rose"] == len(its) and round1.margin_ranking(rows)[0]["neuron"] == WeakSkillBolmo.WEAK,
          (weak["margin_change_mean"], weak["margin_rose"]))
    check("[copy] C61: a neuron equal in S and F changes the margin by exactly 0", equal["margin_change_mean"] == 0.0 and equal["margin_rose"] == 0, equal["margin_change_mean"])


def test_all_rows(tmp: pathlib.Path):
    """O16's known answers (SPEC C60): on `CrossRowBolmo` a neuron that acts only at the early row of 'S' has zero deciding-row
    attribution and nonzero all-row attribution, its exact all-row ablation moves the gold logit and its deciding-row ablation does not,
    and `by_row` names that row, whose text is 'S'; on the skill fake, with no path between rows after the MLP, rows="all" equals
    rows="deciding" for both tools."""
    it = item("Sayitforcase:", SKILL_BYTE, "spell", "z", 0)
    lib = boot_lib(tmp / "cross", "cross_row_core", [it])
    early = CrossRowBolmo.EARLY
    one = lib.ablate_effect(it, SKILL_LAYER, [early], offset=0)
    every = lib.ablate_effect(it, SKILL_LAYER, [early], offset=0, rows="all")
    check("[rows] O16: the early neuron's deciding-row ablation leaves the gold logit as it was; its all-row ablation moves it",
          one["logit_change"] == 0.0 and abs(every["logit_change"]) > 1e-3 and every["rows"] == "all", (one["logit_change"], every["logit_change"]))
    lib.cfg["attribution_check_read"] = True
    a_one, a_all = lib.attribution("S", it, SKILL_LAYER, offset=0), lib.attribution("S", it, SKILL_LAYER, offset=0, rows="all")
    del lib.cfg["attribution_check_read"]
    s_row = a_all["row_text"].index("S")
    check("[rows] O16: its deciding-row attribution is 0 and its all-row attribution is not, with the sign of exact all-row ablation; by_row names the row of "
          "'S', and each row's text is its byte", float(a_one["effect"][early]) == 0.0 and float(a_all["effect"][early]) * every["logit_change"] < 0
          and any(r == s_row and n == early for r, n, _ in a_all["by_row"][:5]) and a_all["deciding_body_row"] == len(a_all["row_text"]) - 1,
          (float(a_one["effect"][early]), float(a_all["effect"][early]), a_all["by_row"][:5]))
    check("[rows] fourth review: row_read_at names the byte each row predicts, the next row's byte, the last row the deciding gold byte; row0 is each "
          "neuron's row-0 term (BOS), summing with the other rows to the effect, and its share is recorded",
          a_all["row_read_at"][s_row] == a_all["row_text"][s_row + 1] == "a" and a_all["row_read_at"][-1] == SKILL_BYTE and a_all["row_text"][0] == ""
          and a_all["row0"].shape == a_all["effect"].shape and 0.0 <= a_all["row0_abs_share"] <= 1.0, (a_all["row_read_at"], a_all["row0_abs_share"]))
    rest = lib.ablate_effect(it, SKILL_LAYER, [early], offset=0, rows="all_but_first")
    bos = lib.ablate_effect(it, SKILL_LAYER, [early], offset=0, rows="first")
    check("[rows] adoption B10: the early neuron acts at the row of 'S', not at row 0 (BOS): zeroed at rows 1 onward it moves the logit as at every row, "
          "zeroed at row 0 alone not at all; its attribution sits at one row, so its cancellation ratio is 1 and its row-0 share 0",
          rest["logit_change"] == every["logit_change"] and bos["logit_change"] == 0.0 and float(a_all["cancellation"][early]) == 1.0
          and float(a_all["row0_share"][early]) == 0.0, (rest["logit_change"], bos["logit_change"], float(a_all["cancellation"][early])))
    good_row = lib._row
    lib._row = lambda mask, C, rows: (0, good_row(mask, C, rows)[1])
    try:
        raises("[rows] fifth review N1: with a single body row, rows='all_but_first' names no row and raises instead of zeroing nothing", ValueError,
               lambda: lib.ablate_effect(it, SKILL_LAYER, [early], offset=0, rows="all_but_first"))
    finally:
        lib._row = good_row
    raises("[rows] registered failing input: attribution takes only deciding or all", ValueError,
           lambda: lib.attribution("S", it, SKILL_LAYER, offset=0, rows="first"))
    plain = boot_lib(tmp / "no_cross", "skill_core", [it])
    plain.cfg["attribution_check_read"] = True
    e_one, e_all = plain.attribution("F", it, SKILL_LAYER, offset=0)["effect"], plain.attribution("F", it, SKILL_LAYER, offset=0, rows="all")["effect"]
    del plain.cfg["attribution_check_read"]
    check("[rows] O16: with no path between rows after the MLP, rows='all' equals rows='deciding' for attribution and for ablation",
          torch.allclose(e_one, e_all, atol=1e-6) and abs(plain.ablate_effect(it, SKILL_LAYER, list(SKILL_NEURONS), model="F", offset=0)["logit_change"]
                                                          - plain.ablate_effect(it, SKILL_LAYER, list(SKILL_NEURONS), model="F", offset=0, rows="all")["logit_change"]) < 1e-9,
          float((e_one - e_all).abs().max()))
    raises("[rows] registered failing input: rows other than deciding or all", ValueError, lambda: lib.ablate_effect(it, SKILL_LAYER, [early], offset=0, rows="some"))


def test_first_error_kinds(tmp: pathlib.Path):
    """Opening O15 (SPEC C58): the first edit row and the kind of S's first error on rows built by hand, one of each kind, a deletion
    whose edit row is the gold's last byte, a spelling row (no edit row) and an editing row S gets right (no kind). Registered failing
    input: an empty S output at j* = 1 is "before the edit row, other", where the first form of the rule matched every operand."""
    from infra.pg import bytegraft_first_errors as FE

    def made(task: str, question: str, gold: str, s_out: str) -> dict:
        g, w = gold.encode(), s_out.encode()
        fe = next((i for i in range(len(g)) if i >= len(w) or w[i] != g[i]), None)
        s = {"id": f"t:{task}:{s_out!r}", "task": task, "prompt": ("An earlier line.\n" + question).encode(), "gold": g, "generated": w,
             "first_error": fe, "correct": fe is None, "gold_prob": [0.5] * len(g), "gold_rank": [1] * len(g), "gen_prob": [0.5] * len(w)}
        return FE.row(s, {"generated": g, "correct": True, "gold_prob": [0.9] * len(g)})
    dele, sub = 'Delete every instance of " r " in " america ". Answer: "', 'Replace " cat " with " dog " in " the cat sat ". Answer: "'
    rows = {"at": made("del_char", dele, " ameica", " americ"), "after": made("del_char", dele, " ameica", " ameixa"),
            "before": made("del_char", dele, " ameica", " amxica"), "operand": made("sub_word", sub, " the dog sat", " cat sat"),
            "case": made("sub_word", sub, " the dog sat", " The dog sat"),
            "last": made("del_char", 'Delete every instance of " s " in " cats. ". Answer: "', " cat.", " cats"),
            "spell": made("spell", 'Spell out the word " cat ". Answer: "', " c a t", " c a x"), "right": made("del_char", dele, " ameica", " ameica"),
            "empty": made("sub_word", sub, " the dog sat", " "),
            "none": made("sub_char", 'Substitute " a " with " a " in " cat ". Answer: "', " cat", " cax")}
    check("[kinds] O15: one row of each kind, the edit row of each; a substitution of a letter with itself has no edit row inside the answer (review N1)",
          [rows[k]["kind"] for k in ("at", "operand", "case", "before", "after", "none")] == list(FE.KINDS)
          and rows["at"]["edit_row"] == 4 and rows["operand"]["edit_row"] == 5 and rows["none"]["edit_row"] == len(" cat"), {k: (r["edit_row"], r["kind"]) for k, r in rows.items()})
    check("[kinds] a deletion whose edit row is the gold's last byte: S copies the deleted byte there, at the first edit row",
          rows["last"]["edit_row"] == 4 == len(" cat.") - 1 and rows["last"]["kind"] == FE.KINDS[0], rows["last"])
    check("[kinds] no edit row on a spelling task, no kind where S is right", rows["spell"]["edit_row"] is None and rows["spell"]["kind"] is None
          and rows["right"]["edit_row"] == 4 and rows["right"]["kind"] is None)
    check("[kinds] registered failing input: an empty S output at j* = 1 is not an operand", rows["empty"]["j_star"] == 1 and rows["empty"]["kind"] == FE.KINDS[3], rows["empty"])


def test_parse_swap(tmp: pathlib.Path):
    """Opening O13's known answers (SPEC C55, Y38): on the table fake, whose S and F are one model, the two masks are equal and each
    swapped read is the model's own forward (the identity); on `SwapBolmo`, S's pick at j* becomes the gold byte under F's mask and F's
    does not stay gold under S's, the masks differing at answer offset 1 alone. Registered failing input: handing S its own mask in place
    of F's reports no change."""
    it = item("Spellit:", "abc", "spell", "s", 0)
    same = boot_lib(tmp / "swap_same", "table_core", [it])._parse_swap(it)
    check("[swap] O13 identity: one model as S and F, equal masks, every swapped value the model's own, the largest logit difference 0",
          not same["masks_differ"] and same["identity_max_abs"] == 0.0 and same["S_under_F"] == same["S_own"] and same["F_under_S"] == same["F_own"], same)
    lib = boot_lib(tmp / "swap", "swap_core", [it])
    rec = lib._parse_swap(it)
    check("[swap] O13: S writes abx and F abc; the masks differ at answer offset 1 alone; S's pick at j* = 2 becomes the gold byte c under F's mask "
          "and F's does not stay gold under S's; the margin against S's wrong byte changes sign each way",
          rec["deciding_offset"] == 2 and rec["masks_differ"] and rec["differ_at"] == {"prompt": [], "C-1": False, "answer": [1]}
          and not rec["S_own"]["pick_is_gold"] and rec["S_under_F"]["pick_is_gold"] and rec["F_own"]["pick_is_gold"] and not rec["F_under_S"]["pick_is_gold"]
          and rec["S_own"]["margin"] < 0 < rec["S_under_F"]["margin"] and rec["F_own"]["margin"] > 0 > rec["F_under_S"]["margin"] and rec["identity_max_abs"] is None, rec)
    real = lib._decide
    lib._decide = lambda m, item_, j=None: real(lib.model("S"), item_, j)
    try:
        own = lib._parse_swap(it)
    finally:
        lib._decide = real
    check("[swap] registered failing input: S's own mask handed over as F's reports no change, S's pick stays wrong", not own["masks_differ"]
          and not own["S_under_F"]["pick_is_gold"], own)
    check("[swap] review U1: where the masks differ only inside the answer, the answer-bits-only swap reads as the whole swap",
          rec["S_under_F_answer"] == rec["S_under_F"] and rec["F_under_S_answer"] == rec["F_under_S"])
    both = boot_lib(tmp / "swap_prompt", "prompt_swap_core", [it])._parse_swap(it)
    check("[swap] review U1: two predictors that also differ at a prompt byte: the whole swap hands S F's prompt bit and S writes gold; the answer-bits-only "
          "swap keeps S's own prompt bit and S does not, so the two swaps give different picks", both["differ_at"]["prompt"] and both["differ_at"]["answer"] == [1]
          and both["S_under_F"]["pick_is_gold"] and not both["S_under_F_answer"]["pick_is_gold"], both)
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    it_p = item("Spellit:", "q", "spell", "q", 1)
    prompt_only = boot_lib(tmp / "swap_prompt_only", "prompt_swap_core", [it_p])._parse_swap(it_p)
    check("[swap] fourth review N2: masks that differ only at the prompt byte 't': the answer-bits-only forward is each model's own, difference 0, counted; "
          "elsewhere it is not read", prompt_only["differ_at"] == {"prompt": [7], "C-1": False, "answer": []} and prompt_only["answer_identity_max_abs"] == 0.0
          and both["answer_identity_max_abs"] is None and round1.answer_identity([prompt_only, both])["items_differ_only_in_prompt"] == 1, prompt_only)
    raises("[swap] registered failing input: a nonzero answer-bits-only difference on such an item stops the job", ValueError,
           lambda: round1.answer_identity([{**prompt_only, "answer_identity_max_abs": 1e-6}]))


def test_deciding_row_late(tmp: pathlib.Path):
    """Review of 2026-11-09, C1, on `LateSkillABolmo`, whose forward and `generate` agree and where S writes A right with a large margin
    and errs at byte 1: the deciding-row check against the job's own `decode` rows reads equal with no invariant violation; j* one byte
    early (here also C49's byte) compares a byte S writes right, which the byte comparison passes, and fails the invariant, so the job
    stops. The arms fake cannot show this, since its forward rarely writes even the leading space."""
    round1 = importlib.import_module("infra.aws_pg.jobs.bytegraft_round1")
    its = [item(f"Sayitforcase{c}:", "AQQ", "spell", c, i) for i, c in enumerate("bcdefgh")]
    root = tmp / "deciding_late"
    lib = boot_lib(root, "late_skill_a_core", its)
    tok = lib.tokenizer()
    rows = {name: [Z.decode(lib.model(name), tok, x) for x in its] for name in ("S", "F")}
    job = stand_in_job(root / f"items_late_skill_a_core", rows, root / "twin")
    rec = round1.deciding_row_check(job, its)
    check("[late] deciding-row check (C1): against the job's own decode rows, equal, no invariant violation, j* = 1 on every item",
          rec["outcome"]["outcome"] == "equal" and rec["invariant"]["violations"] == 0 and rec["S"]["deciding_offsets"] == {"1": len(its)} and not rec["stops_job"],
          (rec["outcome"], rec["invariant"]))
    real = lib._deciding

    def one_early(x, offset=None):
        d = real(x, offset)
        if offset is None and d["deciding_rule"] == lib.RULE_S:
            return {**d, "deciding_offset": 0, "deciding_gold_byte": "A", "class": ord("A") + Z.OFFSET}
        return d
    lib._deciding = one_early
    try:
        raises("[late] deciding-row check (C1): registered failing input, j* one byte early fails the invariant (S's pick there is A, the gold byte, "
               "at a large margin) and the job stops", RuntimeError, lambda: round1.deciding_row_check(job, its))
    finally:
        lib._deciding = real
    written = json.loads(job.round_file("deciding_row_mismatch.json").read_text())
    check("[late] j* one byte early: bytes and probabilities agree (equal), and every item is in the invariant's ids", written["outcome"] == "equal"
          and sorted(written["invariant_ids"]) == sorted(x["id"] for x in its), written)

    def one_late(x, offset=None):
        d = real(x, offset)
        if offset is None and d["deciding_rule"] == lib.RULE_S:
            return {**d, "deciding_offset": 2, "deciding_gold_byte": "Q", "class": ord("Q") + Z.OFFSET}
        return d
    lib._deciding = one_late
    try:
        raises("[late] deciding-row check (review of 2026-11-09, C1): registered failing input, j* one byte late moves every S item to no stored position "
               "(S's byte at the true j* is wrong), and the job stops", RuntimeError, lambda: round1.deciding_row_check(job, its))
    finally:
        lib._deciding = real
    written = json.loads(job.round_file("deciding_row_mismatch.json").read_text())
    check("[late] j* one byte late: every item is in S's no-stored-position ids", sorted(written["S_no_stored_position_ids"]) == sorted(x["id"] for x in its), written)


def test_pooled_late_row(tmp: pathlib.Path):
    """Review of 2026-11-09, N2: `_row`'s patch branch with a boundary inside gold[:j*], on `PooledSkillBolmo` (body rows are patches). The
    gold is S's own first two bytes and then Q, which S never writes, so j* = 2; an item is kept where F's forced-prefix parse ends a patch
    at gold byte 0 or 1. At j* `acts` names the last body row, and F's skill neurons hold the gold logit there; a `_row` that counts only
    the prompt's boundaries names an earlier patch, which the deciding byte does not read, and the drop vanishes."""
    lib0 = boot_lib(tmp / "pooled_late_probe", "pooled_skill_core", [item("Probe line", "Q", "spell", "a", 0)])
    tok = lib0.tokenizer()
    found = []
    for i, c in enumerate("abcdefghijklmnopqrstuvwxyz"):
        ctx = f"Write it for case {c}"
        s_out = Z.decode(lib0.model("S"), tok, item(ctx, "QQQQ", "spell", c, i))["generated"]
        if len(s_out) < 2 or SKILL_BYTE.encode() in s_out[:2]:
            continue
        x = item(ctx, s_out[:2].decode("utf-8", "replace") + SKILL_BYTE, "spell", c, i)
        _, mask, _ = lib0._decide(lib0.model("F"), x, 2)
        C = len(Z.prompt_ids(tok, ctx))
        if bool(mask[0, C:C + 2].any()):
            found.append(x)
        if len(found) == 3:
            break
    check("[pooled late] the fake: items where F's forced-prefix parse ends a patch inside gold[:2]", len(found) >= 1, len(found))
    lib = boot_lib(tmp / "pooled_late", "pooled_skill_core", found)
    x, layer, skill = found[0], SKILL_LAYER, list(SKILL_NEURONS)
    d = lib._deciding(x)
    _, mask, _ = lib._decide(lib.model("F"), x, 2)
    a = lib.acts("F", x, layer)
    drop = lib.ablate_effect(x, layer, skill, model="F")
    check("[pooled late] C51: j* = 2 by S's first wrong byte; acts names the last body row, the patch the deciding byte reads; F's skill neurons hold the gold logit",
          d["deciding_offset"] == 2 and d["deciding_rule"] == lib.RULE_S and a["rows_are"] == "patch" and a["decides"] == int(mask[0].sum()) - 1
          and drop["logit_change"] < -1.0, (d["deciding_offset"], a["decides"], int(mask[0].sum()), drop["logit_change"]))
    good_row, C = lib._row, len(Z.prompt_ids(lib.tokenizer(), x["context"]))
    lib._row = lambda m_, C_, rows: (int(m_[0, :C].sum()) - 1, "patch")
    try:
        wrong = lib.ablate_effect(x, layer, skill, model="F")
        wrong_row = lib.acts("F", x, layer)["decides"]
    finally:
        lib._row = good_row
    check("[pooled late] registered failing input: a `_row` that counts only the prompt's boundaries names an earlier patch, and the drop vanishes",
          wrong_row < a["decides"] and abs(wrong["logit_change"]) < 1e-6, (wrong_row, wrong["logit_change"]))


def test_item_instruments_pooled(tmp: pathlib.Path):
    """The same checks on the fake whose body runs on patches (review U4)."""
    test_item_instruments(tmp, "pooled_skill_core")


def test_head_instruments(tmp: pathlib.Path):
    """The five per-head tools of the helper library against `HeadSkillBolmo`'s known answer, through the real library booted on
    `head_skill_core` (body on patches, Bolmo's attention layout). Each is compared with what the construction puts there, beside an input
    that must not show the answer (the head S and F share, S in place of F, a model into itself), and a registered failing input where a
    plausible fault exists: the rotary turn left out of `head_pattern`, row positions one byte late in `head_patch`, the scorer's row check
    without the head row."""
    from infra.pg import bytegraft_kernel as bk
    from infra.pg.bytegraft_scorer import Scorer
    items = [item(f"Say the letter for case {c}", SKILL_BYTE, "spell", c, i) for i, c in enumerate("abcdefgh")]
    lib = boot_lib(tmp, "head_skill_core", items)
    tok, x, L = lib.tokenizer(), items[0], HEAD_LAYER
    a, b = SKILL_HEAD * HEAD_DIM, (SKILL_HEAD + 1) * HEAD_DIM
    proj = lambda layer: [f"model.layers.{layer}.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]   # noqa: E731
    attn_names = lambda layer: proj(layer) + [f"model.layers.{layer}.self_attn.{p}.weight" for p in ("q_norm", "k_norm")]    # noqa: E731
    s_state, f_state = lib.state("S"), lib.state("F")
    s_root = M.state_root(s_state)
    rows_s = [Z.decode(lib.model("S"), tok, y) for y in items]
    rows_f = [Z.decode(lib.model("F"), tok, y) for y in items]
    check("[heads] the fake: F answers every item and S none", all(r["correct"] for r in rows_f) and not any(r["correct"] for r in rows_s))
    differ = sorted(k for k in s_state if not torch.equal(s_state[k], f_state[k]))
    check("[heads] the fake: S and F differ only in the skill head's q, k and v rows and q_norm and k_norm gain entries of layer HEAD_LAYER",
          differ == sorted(proj(L)[:3] + attn_names(L)[4:])
          and all(torch.equal(s_state[k][:a], f_state[k][:a]) and torch.equal(s_state[k][b:], f_state[k][b:]) for k in differ), differ)

    # head_pattern: what one head reads at the deciding row.
    p_s, p_f = lib.head_pattern("S", x, L, SKILL_HEAD), lib.head_pattern("F", x, L, SKILL_HEAD)
    n = p_s["decides"] + 1
    mask_f = lib._decide(lib.model("F"), x)[1]
    check("[heads] head_pattern: one weight per patch up to the deciding row, the last patch, summing to 1, on S and on F",
          all(r["rows_are"] == "patch" and r["weights"].shape == (r["decides"] + 1,) and abs(float(r["weights"].sum()) - 1) < 1e-6 for r in (p_s, p_f))
          and p_f["decides"] == int(mask_f[0].sum()) - 1)
    check("[heads] head_pattern: S's skill head, whose q and k rows are zero, attends uniformly", torch.allclose(p_s["weights"], torch.full((n,), 1 / n), atol=1e-6), p_s["weights"])
    check("[heads] head_pattern: F's skill head reads the BOS row (row 0, no bytes), and the record says which row and why",
          p_f["top"][0]["row"] == 0 and p_f["top"][0]["weight"] > 0.99 and p_f["top"][0]["row_text"] == "" and p_f["deciding_rule"] == lib.RULE_S
          and p_f["head"] == SKILL_HEAD and p_f["layer"] == L, p_f["top"][:2])
    other = [lib.head_pattern(m, y, L, OTHER_HEAD) for m in ("S", "F") for y in items[:3]]
    check("[heads] head_pattern: weights · v is the forward's own head output within float rounding, on both heads, S and F",
          max(r["check_max_abs"] for r in other + [p_s, p_f]) < 1e-5, [r["check_max_abs"] for r in other])
    check("[heads] head_pattern (review C2): beside each readout, the gap uniform weights would leave: far above the real gap where the head reads one "
          "row (F's skill head, the BOS row's value against the rows' mean), and 0 with the scale where the value rows are zero (S's skill head)",
          p_f["check_null"] > 1.0 and p_f["check_max_abs"] < 1e-6 * p_f["check_null"] and p_f["check_scale"] > 1.0
          and p_s["check_null"] == p_s["check_scale"] == p_s["check_max_abs"] == 0.0, (p_f["check_null"], p_f["check_scale"], p_s["check_null"]))
    good_turn = lib._rotate_half
    lib._rotate_half = lambda t: torch.zeros_like(t)
    try:
        raises("[heads] registered failing input: with the rotary turn left out the recomputed weights miss the forward's head output, and "
               "head_pattern stops", ValueError, lambda: lib.head_pattern("F", x, L, OTHER_HEAD))
    finally:
        lib._rotate_half = good_turn

    # head_ablate_effect: the exact change when heads' outputs are zeroed, parse fixed.
    for rows in ("deciding", "all"):
        z = lib.head_ablate_effect(x, L, [OTHER_HEAD], model="F", rows=rows)
        check(f"[heads] head_ablate_effect ({rows}): a head whose o columns are zero changes nothing", z["change"] == 0.0 and z["logit_change"] == 0.0)
    drop = lib.head_ablate_effect(x, L, [SKILL_HEAD], model="F")
    check("[heads] head_ablate_effect: F's skill head zeroed at the deciding row drops the gold byte, on decode's forward",
          drop["change"] < -0.5 and drop["logit_change"] < -1.0 and drop["heads"] == [SKILL_HEAD] and abs(drop["before"] - rows_f[0]["gold_prob"][0]) < 1e-5, drop)
    check("[heads] head_ablate_effect: on S the skill head writes nothing", lib.head_ablate_effect(x, L, [SKILL_HEAD])["change"] == 0.0)
    check("[heads] head_ablate_effect: the margin target returns the margin's change",
          lib.head_ablate_effect(x, L, [SKILL_HEAD], model="F", target="margin")["target_change"] == drop["margin_change"] < 0)
    every = lib.head_ablate_effect(x, L, [SKILL_HEAD], model="F", rows="all")
    zeroed = dict(f_state)
    zeroed[proj(L)[3]] = f_state[proj(L)[3]].clone()
    zeroed[proj(L)[3]][:, a:b] = 0.0
    xf, mf, _ = lib._decide(lib.model("F"), x)
    p_zero = float(lib._fold(lib._forward(lib._use(zeroed), xf, mf, xf.shape[1])[xf.shape[1] - 1])[ord(SKILL_BYTE) + Z.OFFSET].exp())
    check("[heads] head_ablate_effect (all rows): equals F with that head's o columns zeroed, on the same parse", abs(every["after"] - p_zero) < 1e-6, (every["after"], p_zero))
    raises("[heads] head_ablate_effect: a head outside the layer's heads", ValueError, lambda: lib.head_ablate_effect(x, L, [N_HEADS]))

    # head_patch: the host's decode with the donor's head outputs, the donor under the host's mask.
    hit = lib.head_patch(x, L, [SKILL_HEAD])
    check("[heads] head_patch: F's skill head output in S flips the item, the donor under the host's mask, with F's gold probability",
          hit["correct"] and hit["generated"] == SKILL_BYTE.encode() and hit["donor_mask"] == "host" and hit["donor_forwards"] > 0 and hit["heads"] == [SKILL_HEAD]
          and abs(hit["gold_prob_after"][0] - rows_f[0]["gold_prob"][0]) < 1e-6 and hit["gold_prob_before"] == rows_s[0]["gold_prob"] and hit["margins_after"]["margin"] > 0)
    both = lib.head_patch(x, L, range(N_HEADS))
    check("[heads] head_patch: every head of the layer where S and F differ, from F into S at every row, gives F's decode (F differs from S only in that "
          "layer's attention, so S then computes F's forward)", both["generated"] == rows_f[0]["generated"]
          and np.allclose(both["gold_prob_after"], rows_f[0]["gold_prob"], atol=1e-6, rtol=0))
    miss = lib.head_patch(x, L, [OTHER_HEAD])
    check("[heads] head_patch: the head S and F share leaves the item as it was", not miss["correct"] and miss["gold_prob_after"] == miss["gold_prob_before"])
    same = [lib.head_patch(x, L, range(N_HEADS), donor="S", host=None, rows=r) for r in ("all", "deciding")]
    check("[heads] head_patch: S into the working S changes nothing, at every row and at the deciding row", all(r["gold_prob_after"] == r["gold_prob_before"] for r in same))
    at = lib.head_patch(x, L, [SKILL_HEAD], rows="deciding")
    x0, m0, _ = lib._decide(lib.model("S"), x)
    check("[heads] head_patch (deciding row only): F's skill head output at the row the answer reads flips the item, at the deciding probability of the "
          "every-row patch (no later row reaches the answer on this fake); the record names the row's last byte and says the answer read it",
          at["correct"] and at["rows"] == "deciding" and abs(at["deciding_prob_after"] - hit["deciding_prob_after"]) < 1e-6
          and at["deciding_row"]["position"] == int(m0[0].nonzero()[-1]) and at["deciding_row"]["patched_calls"] > 0 and at["deciding_row"]["read_after"] is True
          and hit["deciding_row"] is None, (at["deciding_prob_after"], hit["deciding_prob_after"], at["deciding_row"]))
    good_positions = lib._row_positions
    lib._row_positions = lambda rows: (lambda pos, prompt, key: ([q + 1 for q in pos], prompt, key))(*good_positions(rows))
    try:
        late = lib.head_patch(x, L, [SKILL_HEAD], rows="deciding")
    finally:
        lib._row_positions = good_positions
    check("[heads] registered failing input: row positions one byte late miss the deciding row, and the item stays wrong",
          not late["correct"] and late["gold_prob_after"] == late["gold_prob_before"])
    raises("[heads] head_patch: no heads", ValueError, lambda: lib.head_patch(x, L, []))
    raises("[heads] head_patch: rows that are neither deciding nor all", ValueError, lambda: lib.head_patch(x, L, [SKILL_HEAD], rows="first"))

    # head_copy_effect: S with F's q, k, v rows and o columns of those heads, by decode.
    gain = lib.head_copy_effect(L, [SKILL_HEAD], "dev")
    check("[heads] head_copy_effect: F's skill head in S gains every item, from the set's name, every margin rises, and it says what it copied",
          gain["gained"] == len(items) and gain["lost"] == 0 and gain["before"] == [False] * len(items) and gain["margin_rose"] == len(items)
          and gain["heads"] == [SKILL_HEAD] and "q_norm" in gain["unit"], gain)
    check("[heads] head_copy_effect (review C1, N4): it copies the head's q, k, v rows, o columns and gain entries, and counts those that differ apart: "
          "one q, one k and one v entry and the 4 entries of each gain", gain["entries_copied"] == 4 * HEAD_DIM * H_SIZE + 2 * HEAD_DIM and gain["entries_differ"] == 11,
          (gain["entries_copied"], gain["entries_differ"]))
    none = lib.head_copy_effect(L, [OTHER_HEAD], items)
    check("[heads] head_copy_effect: the head S and F share gains nothing, moves no margin, and differs in no entry",
          none["gained"] == 0 and none["margin_after"] == none["margin_before"] and none["entries_differ"] == 0)
    check("[heads] head_copy_effect: S's state and S's model are S again, bit for bit", M.state_root(lib.state("S")) == s_root and M.state_root(M.state_of(lib.model("S"))) == s_root)
    with torch.no_grad():
        lib.model("S").get_submodule(f"model.layers.{L}.self_attn.q_proj").weight.mul_(1.0)       # a write in place, values unchanged
    raises("[heads] head_copy_effect (review N5): S's model written in place since it loaded stops it before the copy", RuntimeError,
           lambda: lib.head_copy_effect(L, [SKILL_HEAD], items[:1]))
    raises("[heads] copy_effect (review N5): the same", RuntimeError, lambda: lib.copy_effect(L, [0], items[:1]))
    lib._S_CHECK["gpu"] = lib._param_fp(lib.model("S"))         # the values are S's (times 1), so the test takes the fingerprint again
    gen = torch.Generator().manual_seed(11)
    drawn = {k: (v + 0.01 * torch.randn(v.shape, generator=gen) if ".self_attn." in k else v) for k, v in s_state.items()}
    held_f, good_forward, seen, by_hash = lib._states["F"], lib._forward, [], []

    def spy(m, *args, **kw):
        if m is lib.model("S"):
            seen.append(M.state_root(M.state_of(m)))
        return good_forward(m, *args, **kw)
    lib._states["F"], lib._forward = drawn, spy
    try:
        for layer in range(N_BODY_LAYERS):
            seen.clear()
            lib.head_copy_effect(layer, range(N_HEADS), items[:1])
            by_hash.append(len(seen) == 1 and seen[0] == M.state_root({k: (drawn[k] if k in attn_names(layer) else v) for k, v in s_state.items()}))
    finally:
        lib._states["F"], lib._forward = held_f, good_forward
    check("[heads] head_copy_effect: with every head of a layer, the model it scores is S with F's q, k, v, o, q_norm and k_norm tensors of that layer by "
          "hash, for each of the 16 layers (F's attention tensors drawn apart from S's here), and S is S again after", all(by_hash)
          and M.state_root(M.state_of(lib.model("S"))) == s_root, by_hash)

    # write_head: a head's slices into the working state, with a stated reason.
    lib.reset()
    log = tmp / "items_head_skill_core" / "scratch" / "patch_reasons.jsonl"
    raises("[heads] write_head: no reason, no write", ValueError, lambda: lib.write_head(L, SKILL_HEAD, v_rows="F", reason=""))
    raises("[heads] write_head: a blank reason is no reason", ValueError, lambda: lib.write_head(L, SKILL_HEAD, v_rows="F", reason="  "))
    check("[heads] write_head: a refused write leaves no row and no change", not log.exists() and M.state_root(lib._start_state()) == s_root)
    row = lib.write_head(L, SKILL_HEAD, q_rows="F", k_rows="F", v_rows="F", reason="dry run: F's head reads the BOS row")
    half = lib.head_pattern(None, x, L, SKILL_HEAD)
    check("[heads] write_head (review C1): F's q, k and v rows under S's q_norm and k_norm gain entries are not F's head: its weight on the BOS row "
          "falls below 0.9", float(half["weights"][0]) < 0.9 < float(p_f["weights"][0]), half["weights"][:3])
    gains_row = lib.write_head(L, SKILL_HEAD, q_gain="F", k_gain="F", reason="dry run: F's gains on that head")
    work, whole = lib._start_state(), lib.head_pattern(None, x, L, SKILL_HEAD)
    check("[heads] write_head: with the head's gain entries too it reads F's pattern; the slices read back as F's, nothing else moved, S's state untouched",
          torch.allclose(whole["weights"], p_f["weights"], atol=1e-6) and all(torch.equal(work[k], f_state[k]) for k in differ)
          and sorted(k for k in s_state if not torch.equal(work[k], s_state[k])) == differ and M.state_root(lib.state("S")) == s_root)
    check("[heads] write_head: the working model holds the write and gives F's answer on every item", all(Z.decode(lib.work_model(), tok, y)["correct"] for y in items))
    logged = I.read_jsonl(log)
    check("[heads] write_head: one row per write with its reason, the head's span and the hash of each slice as written", logged == [row, gains_row]
          and set(row) == {"layer", "head", "span", "slices", "sha256", "reason", "time"} and row["span"] == [a, b] and row["slices"] == {k: "F" for k in ("q_rows", "k_rows", "v_rows")}
          and gains_row["slices"] == {"q_gain": "F", "k_gain": "F"} and row["sha256"]["v_rows"] == M.tensor_sha(f_state[proj(L)[2]][a:b])
          and gains_row["sha256"]["q_gain"] == M.tensor_sha(f_state[attn_names(L)[4]][a:b]))
    raises("[heads] write_head: a slice of the wrong shape", ValueError, lambda: lib.write_head(L, SKILL_HEAD, o_cols=torch.zeros(HEAD_DIM, H_SIZE), reason="x"))
    raises("[heads] write_head: a gain slice of the wrong shape", ValueError, lambda: lib.write_head(L, SKILL_HEAD, k_gain=torch.zeros(H_SIZE), reason="x"))
    raises("[heads] write_head: a string other than F", ValueError, lambda: lib.write_head(L, SKILL_HEAD, o_cols="S", reason="x"))
    raises("[heads] write_head: a head outside the layer's heads", ValueError, lambda: lib.write_head(L, N_HEADS, o_cols="F", reason="x"))
    wp = lib.work_patch()
    applied = M.apply(s_state, wp)
    check("[heads] write_head and work_patch: the validator counts each changed entry once, 11 here (one q, one k and one v entry, 4 entries of each gain)",
          M.validate(wp, M.keys_shapes(s_state), 10 ** 6) == 11 and M.state_root(applied) == M.state_root(work))
    check("[heads] the commit's head reasons (review N1, N2): both rows kept and the head explained, since together they name every slice that differs; no "
          "neuron row; the tensors listed outside the neurons", W.head_reason_fields(logged, applied, s_state, HEAD_DIM) == {"head_reasons": [row, gains_row],
          "head_unexplained": {"count": 0, "heads": []}} and W.reasons_for(logged, W.neurons_of(s_state, applied), applied) == []
          and W.changed_outside(s_state, applied) == differ and W.reason_scores(logged + [{"layer": 1, "neuron": 2}], [[1, 2]])["named"] == 1
          and W.heads_of(s_state, applied, HEAD_DIM) == {(L, SKILL_HEAD): {"q_rows", "k_rows", "v_rows", "q_gain", "k_gain"}})
    check("[heads] registered failing inputs (N1, N2): with the gains' row alone the head's q, k and v changes are named by no row, so the head counts as "
          "unexplained though that row is kept; with no row it counts too; S itself has no changed head",
          W.head_reason_fields([gains_row], applied, s_state, HEAD_DIM) == {"head_reasons": [gains_row], "head_unexplained": {"count": 1, "heads": [[L, SKILL_HEAD]]}}
          and W.head_reason_fields([], applied, s_state, HEAD_DIM)["head_unexplained"]["count"] == 1
          and W.head_reason_fields(logged, s_state, s_state, HEAD_DIM) == {"head_reasons": [], "head_unexplained": {"count": 0, "heads": []}})
    outdated = {**row, "time": "2026-11-10T00:00:00Z", "sha256": {k: "0" * 64 for k in row["sha256"]}}   # hashed for values a fit then changed
    refit = W.head_reason_fields([outdated], applied, s_state, HEAD_DIM, [{"fn": "fit", "args_summary": {}, "time": "2026-11-10T00:00:09Z"}])
    check("[heads] a head whose reason row a later fit outdated keeps it, marked written then fitted, and counts as explained; with no fit it does not",
          refit["head_unexplained"]["count"] == 0 and refit["head_reasons"][0]["kept_as"] == "written by the editor, then fitted"
          and W.head_reason_fields([outdated], applied, s_state, HEAD_DIM)["head_unexplained"]["count"] == 1)
    owner = SimpleNamespace(cfg={"scratch": str(log.parent)})
    check("[heads] the scorer reads a reasons file holding a head's row", Scorer.scratch_rows(owner, "patch_reasons.jsonl", (W.REASON_ROW, W.HEAD_REASON_ROW)) == logged)
    raises("[heads] registered failing input: the scorer's neuron row check alone refuses the head's row, so every commit after a write_head would be refused",
           bk.Refused, lambda: Scorer.scratch_rows(owner, "patch_reasons.jsonl", W.REASON_ROW), code="bad_row")
    lib.reset()
    lib._states["F"] = drawn
    try:
        for layer in range(N_BODY_LAYERS):
            for h in range(N_HEADS):
                lib.write_head(layer, h, q_rows="F", k_rows="F", v_rows="F", o_cols="F", q_gain="F", k_gain="F", reason=f"dry run: F's head {h} of layer {layer}")
        everything = lib._start_state()
        wp = lib.work_patch()
    finally:
        lib._states["F"] = held_f
    names = {k for layer in range(N_BODY_LAYERS) for k in attn_names(layer)}
    every_fields = W.head_reason_fields(I.read_jsonl(log), everything, s_state, HEAD_DIM)
    check("[heads] write_head with F's slices for every head of every layer is S with F's attention tensors by hash, its patch counts every entry of those "
          "tensors once, and every head is explained by its own row", M.state_root(everything) == M.state_root({k: (drawn[k] if k in names else v) for k, v in s_state.items()})
          and M.validate(wp, M.keys_shapes(s_state), 10 ** 6) == N_BODY_LAYERS * (4 * H_SIZE * H_SIZE + 2 * H_SIZE) and M.state_root(lib.state("S")) == s_root
          and len(every_fields["head_reasons"]) == N_BODY_LAYERS * N_HEADS and every_fields["head_unexplained"]["count"] == 0)
    lib.reset()

    # A patch at the deciding row alone that moves the forced boundary at C-1 (`HeadMovesBolmo`): the record must say the answer read
    # another patch, and the every-row patch, which also covers the new patch, still flips the item.
    lib = boot_lib(tmp, "head_moves_core", items)
    rows_f = [Z.decode(lib.model("F"), tok, y) for y in items[:2]]
    one, every_row = lib.head_patch(x, L, [SKILL_HEAD], rows="deciding"), lib.head_patch(x, L, [SKILL_HEAD])
    check("[heads] head_patch (deciding row only) where the patch moves the forced boundary at C-1: the row was patched, the answer read another "
          "patch and stays wrong, and the record says so; every row flips it", all(r["correct"] for r in rows_f) and one["deciding_row"]["patched_calls"] > 0
          and one["deciding_row"]["read_after"] is False and not one["correct"] and every_row["correct"], (one["deciding_row"], one["generated"], every_row["generated"]))


def test_lowrank_writes(tmp: pathlib.Path):
    """The rank-1 write (`write_lowrank`, `work_patch`, `fit_terms`; NOTES_lowrank.md) against `HeadSkillBolmo`'s known answer, through the
    real library booted on `head_skill_core`: F's skill head differs from S's in one entry of each of its q, k and v rows, so three rank-1
    terms (q: e_{a+1} e_0ᵀ, k: e_{a+1} e_BOSᵀ, v: 3 e_a e_BOSᵀ) with the head's gain entries are F, by hash. Beside each readout an input
    that must not show it, and registered failing inputs: the same change written into the working state by hand (N = m·n), a loaded
    patch's terms dropped (N = every entry they move), the neuron and head accounting on the whole state, the scorer's two-kind row check."""
    from infra.pg import bytegraft_kernel as bk
    from infra.pg.bytegraft_scorer import Scorer
    items = [item(f"Say the letter for case {c}", SKILL_BYTE, "spell", c, i) for i, c in enumerate("abcdefgh")]
    lib = boot_lib(tmp / "lowrank", "head_skill_core", items)
    root = tmp / "lowrank" / "items_head_skill_core"
    (root / "d_c.jsonl").write_text("".join(json.dumps({"id": f"dc{i}", "text": f"Question: Say the letter for case {c}\nAnswer: \"{SKILL_BYTE}\"."}) + "\n"
                                            for i, c in enumerate("abcdefgh")))
    (root / "d_o.jsonl").write_text("".join(json.dumps({"id": f"do{i}", "text": f"Ordinary text number {i}."}) + "\n" for i in range(4)))
    lib.cfg.update(d_c=str(root / "d_c.jsonl"), d_o=str(root / "d_o.jsonl"))
    tok, x, L = lib.tokenizer(), items[0], HEAD_LAYER
    a = SKILL_HEAD * HEAD_DIM
    name = lambda part: f"model.layers.{L}.self_attn.{part}.weight"     # noqa: E731
    q, k, v = name("q_proj"), name("k_proj"), name("v_proj")
    s_state, f_state = lib.state("S"), lib.state("F")
    s_root, f_root, shapes = M.state_root(s_state), M.state_root(f_state), M.keys_shapes(s_state)
    e = lambda i, n=H_SIZE: torch.nn.functional.one_hot(torch.tensor(i), n).float()      # noqa: E731
    log = root / "scratch" / "patch_reasons.jsonl"
    changed = lambda w: sorted(t for t in s_state if not torch.equal(w[t], s_state[t]))   # noqa: E731

    lib.reset()
    raises("[lowrank] write_lowrank: no reason, no write", ValueError, lambda: lib.write_lowrank(q, e(a + 1), e(0), reason=" "))
    raises("[lowrank] write_lowrank: a 1-D tensor is not a 2-D body weight", ValueError, lambda: lib.write_lowrank(name("q_norm"), e(0), e(0), reason="x"))
    raises("[lowrank] write_lowrank: the output head is not a body weight", ValueError, lambda: lib.write_lowrank("lm_head.weight", e(0, 520), e(0), reason="x"))
    raises("[lowrank] write_lowrank: u of the wrong length", ValueError, lambda: lib.write_lowrank(q, e(0, H_SIZE + 1), e(0), reason="x"))
    raises("[lowrank] write_lowrank: a value that is not finite", ValueError, lambda: lib.write_lowrank(q, e(0) * float("nan"), e(0), reason="x"))
    check("[lowrank] write_lowrank: a refused write leaves no row and no change", not log.exists() and M.state_root(lib._start_state()) == s_root and lib._terms == {})
    row = lib.write_lowrank(q, e(a + 1), e(0), reason="dry run: F's skill head's q reads coordinate 0")
    work = lib._start_state()
    check("[lowrank] one rank-1 term: size(work_patch()) is m + n, the patch is one lowrank op, the state is S + u vᵀ on that tensor (here F's q_proj, "
          "bit for bit) and S elsewhere", lib.size(lib.work_patch())["N"] == 2 * H_SIZE and [op["op"] for op in lib.work_patch().ops] == ["lowrank"]
          and changed(work) == [q] and torch.equal(work[q], f_state[q]) and M.state_root(lib.state("S")) == s_root)
    check("[lowrank] the reason row: tensor, term index, the hash of u and of v as written", I.read_jsonl(log) == [row] and row["term"] == 0 and row["tensor"] == q
          and row["sha256"] == {"u": M.tensor_sha(e(a + 1)), "v": M.tensor_sha(e(0))} and set(row) == {"tensor", "term", "slices", "sha256", "reason", "time"})

    lib.reset()
    gen = torch.Generator().manual_seed(4)
    u1, v1, u2, v2 = (torch.randn(H_SIZE, generator=gen) for _ in range(4))
    t2 = name("o_proj")
    lib.write_lowrank(t2, u1, v1, reason="dry run: a first term")
    lib.write_lowrank(t2, u2, v2, reason="dry run: a second term on the same tensor")
    work, wp = lib._start_state(), lib.work_patch()
    check("[lowrank] two terms on one tensor stack to rank 2 in one op, N 2(m + n), the state S + u1 v1ᵀ + u2 v2ᵀ, and the patch replays it bit for bit",
          [op["op"] for op in wp.ops] == ["lowrank"] and wp.arrays[wp.ops[0]["U"]].shape == (H_SIZE, 2) and M.validate(wp, shapes, 10 ** 6) == 4 * H_SIZE
          and torch.allclose(work[t2], s_state[t2] + torch.outer(u1, v1) + torch.outer(u2, v2), atol=1e-6) and M.state_root(M.apply(s_state, wp)) == M.state_root(work))
    dense = wp
    lib.reset()
    by_hand = lib._start_state()
    by_hand[t2] = s_state[t2] + torch.outer(u1, v1)
    check("[lowrank] registered failing input: the same term written into the working state by hand comes back as every entry it moves, m·n",
          lib.size(lib.work_patch())["N"] == H_SIZE * H_SIZE)
    lib.load_patch(dense)
    check("[lowrank] a loaded patch's lowrank op comes back as one lowrank op of its size, replaying the same state", lib.size(lib.work_patch())["N"] == dense.size()
          and M.state_root(M.apply(s_state, lib.work_patch())) == M.state_root(M.apply(s_state, dense)))
    good_terms = lib._terms_of
    lib._terms_of = lambda patch: {}
    try:
        lib.load_patch(dense)
        lost = lib.size(lib.work_patch())["N"]
    finally:
        lib._terms_of = good_terms
    check("[lowrank] registered failing input: with a loaded patch's terms dropped, work_patch counts every entry they move", lost == H_SIZE * H_SIZE, lost)
    start = root / "start_lowrank"
    dense.write(start)
    held_start, lib.cfg["start_patch"], lib._work = lib.cfg["start_patch"], str(start), None
    check("[lowrank] a start patch's lowrank op comes back as one lowrank op of its size (the fault of NOTES_lowrank.md)", lib.size(lib.work_patch())["N"] == dense.size())
    lib.cfg["start_patch"] = held_start
    lib.reset()

    log.unlink()
    rows = [lib.write_lowrank(q, e(a + 1), e(0), reason="dry run: F's q reads coordinate 0"),
            lib.write_lowrank(k, e(a + 1), e(BOS_COORD), reason="dry run: F's k reads the BOS coordinate"),
            lib.write_lowrank(v, 3 * e(a), e(BOS_COORD), reason="dry run: F's v reads the BOS coordinate, times 3")]
    gains_row = lib.write_head(L, SKILL_HEAD, q_gain="F", k_gain="F", reason="dry run: F's gains on that head")
    work, wp = lib._start_state(), lib.work_patch()
    p_f, p_w = lib.head_pattern("F", x, L, SKILL_HEAD), lib.head_pattern(None, x, L, SKILL_HEAD)
    check("[lowrank] three rank-1 terms and the head's gain entries are F, by hash: F's pattern on the skill head and F's answer on every item",
          M.state_root(work) == f_root and torch.allclose(p_w["weights"], p_f["weights"], atol=1e-6) and all(Z.decode(lib.work_model(), tok, y)["correct"] for y in items))
    check("[lowrank] the patch: three lowrank ops, then the gains' sparse entries; the validator counts 3(m + n) + 2 × 4, and it replays F",
          [op["op"] for op in wp.ops] == ["lowrank"] * 3 + ["sparse"] * 2 and M.validate(wp, shapes, 10 ** 6) == 3 * 2 * H_SIZE + 2 * HEAD_DIM
          and M.state_root(M.apply(s_state, wp)) == f_root)
    logged = I.read_jsonl(log)
    applied = M.apply(s_state, wp)
    sparse_only = M.apply(s_state, M.Patch([op for op in wp.ops if op["op"] == "sparse"], {kk: vv for kk, vv in wp.arrays.items() if not kk.startswith("t")}))
    check("[lowrank] the commit's term reasons: all three kept, none unexplained; the head, read without its terms, changed in its gains alone and is "
          "explained by the gains' row; no neuron changed", sorted(W.lowrank_reason_fields(logged, wp)["lowrank_reasons"], key=lambda r: r["tensor"])
          == sorted(({**r, "term_in_commit": 0} for r in rows), key=lambda r: r["tensor"]) and W.lowrank_reason_fields(logged, wp)["lowrank_unexplained"]
          == {"count": 0, "terms": []} and W.head_reason_fields(logged, applied, s_state, HEAD_DIM, units=sparse_only)
          == {"head_reasons": [gains_row], "head_unexplained": {"count": 0, "heads": []}} and W.neurons_of(s_state, sparse_only) == set())
    check("[lowrank] registered failing inputs: read on the whole state the head's q, k and v rows are named by no row, so it counts as unexplained; "
          "with no reason rows the three terms are unexplained", W.head_reason_fields(logged, applied, s_state, HEAD_DIM)["head_unexplained"]["count"] == 1
          and W.lowrank_reason_fields([gains_row], wp)["lowrank_unexplained"]["count"] == 3)
    owner = SimpleNamespace(cfg={"scratch": str(log.parent)})
    check("[lowrank] the scorer reads a reasons file holding term rows", Scorer.scratch_rows(owner, "patch_reasons.jsonl", (W.REASON_ROW, W.HEAD_REASON_ROW, W.LOWRANK_REASON_ROW)) == logged)
    raises("[lowrank] registered failing input: the scorer's neuron and head row check alone refuses a term's row", bk.Refused,
           lambda: Scorer.scratch_rows(owner, "patch_reasons.jsonl", (W.REASON_ROW, W.HEAD_REASON_ROW)), code="bad_row")

    o_a = OTHER_HEAD * HEAD_DIM
    lib.write_head(L, OTHER_HEAD, q_rows=torch.zeros(HEAD_DIM, H_SIZE), reason="dry run: entries held inside a term's tensor (review N4)")
    wp = lib.work_patch()
    one = {"steps": 1, "batch_c": 2, "batch_o": 2, "max_tokens": 10 ** 6, "lr": 1e-3, "warmup": 0.0}
    first = lib.fit_terms(one)
    second = lib.fit_terms({**one, "lr": 0.0})
    cw = first["cfg"]
    loss = lambda row: cw["w_kl"] * row["kl"] + cw["w_ce"] * row["ce"] + cw["w_anchor"] * row.get("anchor", 0.0)     # noqa: E731
    check("[lowrank] fit_terms lowers the loss on its batch (one step at 1e-3, then read at rate 0 on the same first batch) and holds the entries "
          "written inside the term's tensor bit for bit (review N4)", loss(second["rows"][0]) < loss(first["rows"][0])
          and not lib._start_state()[q][o_a:o_a + HEAD_DIM].any() and first["held_entries"] == {q: HEAD_DIM * H_SIZE}, (loss(first["rows"][0]), loss(second["rows"][0])))
    kept_n4, before_q = (dict(lib._start_state()), {t: list(p) for t, p in lib._terms.items()}), lib._start_state()[q].clone()
    peft = lib.fit_terms(one, alpha=32)
    after_q = lib._start_state()[q]
    check("[lowrank] fit_terms with alpha=32 (LoRA's form, as the scripted comparison trained) holds the entries written inside the term's tensor "
          "bit for bit, trains each tensor at α/r (one term each here, so 32) and moves the terms", not after_q[o_a:o_a + HEAD_DIM].any()
          and peft["held_entries"] == {q: HEAD_DIM * H_SIZE} and peft["scales"] == [32.0] and not torch.equal(after_q, before_q), peft["scales"])
    lib._work, lib._terms, lib._loaded = kept_n4[0], kept_n4[1], None
    seen, good_forward = [], B.forward
    B.forward = lambda model, rows, amp=True: (seen.append(amp), good_forward(model, rows, amp))[1]
    try:
        lib.fit_terms({**one, "lr": 0.0, "amp": False})
        f32 = list(seen)
        seen.clear()
        lib.fit_terms({**one, "lr": 0.0})
    finally:
        B.forward = good_forward
    check("[lowrank] a factor fit's \"amp\": False reaches every forward of the step, model and teachers (review C7); the default reaches them as True",
          f32 and not any(f32) and seen and all(seen), (f32, seen))
    # GPU test 6 (2026-11-10): 270,336 numbers before fit_terms, 270,335 after. A held entry equal to S plus the terms after the fit needs no
    # sparse entry. Here a held entry is written at S's value, the term is nonzero on its row before the fit (so it is emitted) and, by a
    # stand-in for the trainer, zero on that row after (so S plus the terms equals it and it is not)
    kept_state, kept_terms = dict(lib._start_state()), {k: list(v) for k, v in lib._terms.items()}
    lib.reset()
    lib.write_lowrank(q, torch.ones(H_SIZE), 0.1 * torch.ones(H_SIZE), reason="dry run: a term over the held rows")
    rows4 = s_state[q][o_a:o_a + HEAD_DIM].clone() + 1.0
    rows4[0, 0] = s_state[q][o_a, 0]
    lib.write_head(L, OTHER_HEAD, q_rows=rows4, reason="dry run: held rows, one entry at S's value")
    before4 = lib.work_patch()
    good_train = lib._train_factors

    def zero_row(m, low, held, edits, fit_cfg, scales=None):
        out4 = {k: np.array(v, copy=True) for k, v in low.arrays.items()}
        out4[low.ops[0]["U"]][o_a] = 0.0
        return out4, {"rows": []}, {op["tensor"] for op in low.ops}
    lib._train_factors = zero_row
    try:
        lib.fit_terms({"steps": 1})
    finally:
        lib._train_factors = good_train
    after4, work4 = lib.work_patch(), lib._start_state()
    low4 = lambda p: sum(M._op_size(op, p.arrays) for op in p.ops if op["op"] == "lowrank")     # noqa: E731
    check("[lowrank] GPU test 6's off-by-one: a held entry equal to S plus the fitted terms leaves the sparse part (N one less), the lowrank op keeps "
          "its size, the validator counts what the patch holds, and the patch replays the working state; the held value stays", after4.size() == before4.size() - 1
          and low4(after4) == low4(before4) and M.validate(after4, shapes, 10 ** 6) == after4.size() and M.state_root(M.apply(s_state, after4)) == M.state_root(work4)
          and torch.equal(work4[q][o_a:o_a + HEAD_DIM], rows4), (before4.size(), after4.size()))
    lib._work, lib._terms, lib._loaded = kept_state, kept_terms, None
    record = lib.fit_terms({"steps": 3, "batch_c": 2, "batch_o": 2, "max_tokens": 10 ** 6, "lr": 1e-2})
    work, after = lib._start_state(), lib.work_patch()
    moved = [not np.array_equal(after.arrays[op["U"]], wp.arrays[op["U"]]) or not np.array_equal(after.arrays[op["V"]], wp.arrays[op["V"]]) for op in wp.ops[:3]]
    check("[lowrank] fit_terms keeps N and the ops, moves the terms, holds the gain entries at F's values, and the patch replays the working state bit for bit",
          after.size() == wp.size() and [op["op"] for op in after.ops] == [op["op"] for op in wp.ops] and any(moved) and len(record["rows"]) == 3
          and all(torch.equal(work[name(g)], f_state[name(g)]) for g in ("q_norm", "k_norm")) and M.state_root(M.apply(s_state, after)) == M.state_root(work), moved)
    tools = [{"fn": "fit_terms", "args_summary": {}, "time": "2999-01-01T00:00:00Z"}]
    refit = W.lowrank_reason_fields(logged, after, tools)
    check("[lowrank] after fit_terms each moved term keeps its row as written by the editor, then fitted; with no fit call it is unexplained",
          refit["lowrank_unexplained"]["count"] == 0 and sum(r.get("kept_as") == "written by the editor, then fitted" for r in refit["lowrank_reasons"]) == sum(moved)
          and W.lowrank_reason_fields(logged, after)["lowrank_unexplained"]["count"] == sum(moved), refit)
    lib.reset()
    raises("[lowrank] fit_terms with no term raises", ValueError, lambda: lib.fit_terms({"steps": 1}))

    # review of 2026-11-10: C1, C3, C4, C5, each from the reviewer's failing input
    gen = torch.Generator().manual_seed(9)
    U2, V2 = (torch.randn(H_SIZE, 2, generator=gen).numpy() * 0.3 for _ in range(2))
    two = M.Patch([{"op": "lowrank", "tensor": q, "U": "u1", "V": "v1"}, {"op": "lowrank", "tensor": q, "U": "u2", "V": "v2"}],
                  {"u1": U2[:, :1].copy(), "v1": V2[:, :1].copy(), "u2": U2[:, 1:].copy(), "v2": V2[:, 1:].copy()})
    merged = M.Patch([{"op": "lowrank", "tensor": q, "U": "u", "V": "v"}], {"u": U2, "v": V2})
    differ = int((M.apply(s_state, two)[q] != M.apply(s_state, merged)[q]).sum())
    raises("[lowrank] C1: a patch with two lowrank ops on one tensor is refused by load_patch, since apply's cast after each op leaves the state off S "
           "plus its terms", ValueError, lambda: lib.load_patch(two))
    check("[lowrank] C1's reason, the reviewer's input on the fake: two ops and one op of the same columns differ after the cast", differ > 0, differ)
    lib.reset()
    log.unlink()
    head_row = lib.write_head(L, OTHER_HEAD, q_rows=torch.zeros(HEAD_DIM, H_SIZE), reason="dry run: the other head's q rows zeroed")
    u3, v3 = torch.randn(H_SIZE, generator=gen), torch.randn(H_SIZE, generator=gen)
    lib.write_lowrank(q, u3, v3, reason="dry run: a term on the tensor the head write touched")
    work, wp = lib._start_state(), lib.work_patch()
    applied = M.apply(s_state, wp)
    units = M.apply(s_state, M.Patch([op for op in wp.ops if op["op"] == "sparse"], {kk: vv for kk, vv in wp.arrays.items() if not kk.startswith("t")}))
    fields = W.head_reason_fields(I.read_jsonl(log), applied, s_state, HEAD_DIM, units=units)
    old = dict(applied)
    old[q] = applied[q].clone()
    old[q][o_a:o_a + HEAD_DIM] = torch.outer(u3, v3)[o_a:o_a + HEAD_DIM]            # the old rule: the written rows plus u_i v_j
    old_units = dict(units)
    old_units[q] = units[q].clone()
    old_units[q][o_a:o_a + HEAD_DIM] = old[q][o_a:o_a + HEAD_DIM]                    # the sparse entries as the old rule would emit them
    check("[lowrank] C3: write_head then write_lowrank on one tensor keeps the head's written rows, so the head keeps its reason; under the old rule "
          "(written value plus the term) the same head reads unexplained", not work[q][o_a:o_a + HEAD_DIM].any()
          and fields == {"head_reasons": [head_row], "head_unexplained": {"count": 0, "heads": []}}
          and W.head_reason_fields(I.read_jsonl(log), old, s_state, HEAD_DIM, units=old_units)["head_unexplained"] == {"count": 1, "heads": [[L, OTHER_HEAD]]}, fields)
    lone = M.Patch([{"op": "lowrank", "tensor": q, "U": "u", "V": "v"}], {"u": U2[:, :1].copy(), "v": V2[:, :1].copy()})
    stale = {"tensor": q, "term": 0, "slices": {"u": "given", "v": "given"}, "sha256": {"u": "0" * 64, "v": "0" * 64}, "reason": "x", "time": "2026-11-10T00:00:00Z"}
    call = lambda fn, sec: {"fn": fn, "args_summary": {}, "time": f"2026-11-10T00:00:{sec:02d}Z"}      # noqa: E731
    count = lambda tools: W.lowrank_reason_fields([stale], lone, tools)["lowrank_unexplained"]["count"]    # noqa: E731
    check("[lowrank] C4: a term with no row of its own is explained through an older row at its column only when fit_terms came next; after a "
          "sparse fit, or after a load_patch and then fit_terms, it is unexplained", count([call("fit_terms", 5)]) == 0 and count([call("fit", 5)]) == 1
          and count([call("load_patch", 4), call("fit_terms", 5)]) == 1 and count([]) == 1)
    idx = np.array([1, 10, 20], dtype=np.int64)
    c5 = M.Patch([{"op": "lowrank", "tensor": q, "U": "u", "V": "v"}, {"op": "sparse", "tensor": q, "idx": "i", "values": "x"}],
                 {"u": U2[:, :1].copy(), "v": V2[:, :1].copy(), "i": idx, "x": np.array([0.5, -0.5, 0.25], np.float32)})
    gates = {0: torch.tensor([0.3]), 1: torch.tensor([-0.2, 0.7, 1.1])}
    gl, gs = torch.sigmoid(gates[0]), torch.sigmoid(gates[1])
    gated = lib._gated_state(c5, gates, s_state)[q].detach().reshape(-1)
    term = (torch.as_tensor(U2[:, :1]) @ torch.as_tensor(V2[:, :1]).T).reshape(-1)
    base = s_state[q].reshape(-1) + gl * term
    want = base.clone()
    want[idx] = base[idx] + gs * (torch.as_tensor(c5.arrays["x"]) - base[idx])
    old_rule = base.clone()
    old_rule[idx] = s_state[q].reshape(-1)[idx] + gs * (torch.as_tensor(c5.arrays["x"]) - s_state[q].reshape(-1)[idx])
    small, log5 = lib.prune(c5, "gates", items=items[:2], steps=2)
    check("[lowrank] C5: pruning by gates moves a sparse entry written over a term from S plus the term (the old rule, from S, differs there), and "
          "runs on such a patch", torch.allclose(gated, want, atol=1e-6) and float((old_rule - want).abs().max()) > 1e-3 and log5["atoms"] == 4,
          float((gated - want).abs().max()))
    lib.reset()


def test_qk_recipe(tmp: pathlib.Path):
    """Goal text v6's QK recipe followed step by step (`bytegraft_gpu_smoke.qk_recipe`, numpy, no library helper) on `HeadSkillBolmo`'s planted
    key: with F's k rows and gain entries on the skill head and its q rows S's zeros, the head attends uniformly; the recipe's q_proj term
    toward the BOS row (row 0, the key F's head reads) raises the head's weight there above one half, and the deciding row's q_proj output
    moves by exactly u; the transposed write and the same u in the other head's rows (made orthogonal to that head's q, the recipe's step 3)
    move it by under 30% of that. A random d and the turn's sign have no room here: 4-wide heads, the key in the slow rotary pair."""
    from infra.aws_pg.jobs import bytegraft_gpu_smoke as GS
    items = [item(f"Say the letter for case {c}", SKILL_BYTE, "spell", c, i) for i, c in enumerate("abcdefgh")]
    lib = boot_lib(tmp / "qk", "head_skill_core", items)
    L, x, q = HEAD_LAYER, items[0], f"model.layers.{HEAD_LAYER}.self_attn.q_proj.weight"
    lib.reset()
    lib.write_head(L, SKILL_HEAD, k_rows="F", q_gain="F", k_gain="F", reason="dry run: F's keys and gains, S's zero q rows")
    r = GS.qk_reads(lib.work_model(), x, L, SKILL_HEAD)
    n, row = r["row"] + 1, r["row"]
    check("[qk recipe] before: the skill head attends uniformly (its q rows are S's zeros)", np.allclose(r["w"], 1 / n, atol=1e-6), r["w"][:4])
    u, v, gmin = GS.qk_recipe(r, 0, size=3.0)

    def after(u_, v_):
        lib.write_lowrank(q, u_, v_, reason="dry run: the QK recipe")
        a = GS.qk_reads(lib.work_model(), x, L, SKILL_HEAD)
        lib.reset()
        lib.write_head(L, SKILL_HEAD, k_rows="F", q_gain="F", k_gain="F", reason="dry run: F's keys and gains, S's zero q rows")
        return a
    a = after(u, v)
    rise = float(a["w"][0] - r["w"][0])
    other = OTHER_HEAD * HEAD_DIM
    q_o = r["q"][row][other:other + HEAD_DIM]
    moved = u[r["span"]] - (u[r["span"]] @ q_o) / (q_o @ q_o) * q_o
    u_c = np.zeros_like(u)
    u_c[other:other + HEAD_DIM] = moved * np.linalg.norm(u[r["span"]]) / np.linalg.norm(moved)
    controls = {"transposed": float(after(v, u)["w"][0] - r["w"][0]), "other_head": float(after(u_c, v)["w"][0] - r["w"][0])}
    check("[qk recipe] the recipe's term on q_proj raises the skill head's weight on the planted key (the BOS row) above one half, the deciding row's "
          "q_proj output moves by exactly u, the gains it divides by are F's 4", a["w"][0] > 0.5 and a["row"] == row
          and np.abs(a["q"][row] - r["q"][row] - u).max() < 1e-5 * np.abs(u).max() and gmin == 4.0, (a["w"][0], gmin))
    check("[qk recipe] the transposed write and the same u in the other head's rows move that weight by under 30% of the recipe's rise",
          all(c < 0.3 * rise for c in controls.values()), (rise, controls))
    lib.reset()


def test_term_reads(tmp: pathlib.Path):
    """`term_reads` and `term_effect` (goal text v7), through the real library, against planted known answers. On `CrossRowBolmo`, whose body
    runs on bytes, only byte 'S' carries coordinate 2 and no layer writes it, so a term whose v is e_2 on a layer's gate_proj (input: the
    layer's input) reads v·x = 1 at exactly the rows of byte 'S' and 0 at every other row, on S and on the working model; a term on the layer
    before that writes coordinate 2 moves the working model's read, and only it, by 0.1 × its size × the neuron's activation (the fake's
    layer adds 0.1 × the MLP's output); a term on down_proj with v = e_n reads neuron n's activation exactly as `acts` reads it. On
    `HeadSkillBolmo`, whose body runs on patches, only BOS carries coordinate BOS_COORD, so q_proj's term with that v reads 2 at the BOS
    patch row alone. `term_effect`: a term that does nothing gives exactly 0; a term on the skill layer's down_proj that writes coordinate 6
    where neuron EARLY fires gives the change between the working state with and without it, each read on S's parse with the state
    loaded whole, to the last bit; with two terms on one tensor each is removed alone, and the hook is gone after the call."""
    items = [item(f"Spell S then {c} as S", SKILL_BYTE, "spell", c, i) for i, c in enumerate("abcd")]
    lib = boot_lib(tmp / "terms", "cross_row_core", items)
    e = lambda i, n=H_SIZE: torch.nn.functional.one_hot(torch.tensor(i), n).float()      # noqa: E731
    L, n = 4, 3
    g, down_before, down = (f"model.layers.{L}.mlp.gate_proj.weight", f"model.layers.{L - 1}.mlp.down_proj.weight",
                            f"model.layers.{L}.mlp.down_proj.weight")
    lib.reset()
    raises("[terms] term_reads with no term on the tensor raises", ValueError, lambda: lib.term_reads(g, items[:1]))
    lib.write_lowrank(g, 0.01 * torch.ones(I_SKILL), e(2), reason="dry run: a detector of coordinate 2, which byte 'S' alone carries")
    r = lib.term_reads(g, items, top=3)
    planted = []
    for it, rec in zip(items, r["items"]):
        x, _, _ = lib._decide(lib.model("S"), it, rec["deciding_offset"])
        planted.append([1.0 if b == ord("S") + Z.OFFSET else 0.0 for b in x[0].tolist()])
    check("[terms] a planted detector reads back its planted rows: v·x is 1 at every row of byte 'S' and 0 at every other row, on S and on the "
          "working model, rows read as bytes", all(rec["S"] == want == rec["work"] and rec["rows_are"] == "byte" for rec, want in zip(r["items"], planted))
          and r["input"].startswith("the residual stream after the attention sublayer"), [rec["S"] for rec in r["items"]][:1])
    check("[terms] the top rows by |v·x| are the 'S' rows (three a prompt here), with their bytes", all(sum(want) == 3 for want in planted)
          and all(len(rec["top"]) == 3 and all(t["row_text"] == "S" and t["work"] == 1.0 for t in rec["top"]) for rec in r["items"]), r["items"][0]["top"])
    lib.write_lowrank(down_before, 5.0 * e(2), e(n, I_SKILL), reason="dry run: a term on the layer before that writes coordinate 2")
    r2 = lib.term_reads(g, items)
    act = [lib.acts("S", it, L - 1)["acts"][:, n] for it in items]
    check("[terms] the working model's read moves by 0.1 × 5 × the neuron's activation at each row (a term upstream that writes coordinate 2), "
          "S's read does not", all(rec["S"] == want and torch.allclose(torch.tensor(rec["work"]) - torch.tensor(rec["S"]), 0.5 * a, atol=1e-6)
                                   for rec, want, a in zip(r2["items"], planted, act)) and any(float(a.abs().max()) > 1e-3 for a in act))
    lib.write_lowrank(down, 0.01 * torch.ones(H_SIZE), e(n, I_SKILL), reason="dry run: a read of neuron n's activation")
    r3 = lib.term_reads(down, items)
    check("[terms] down_proj's input is the neurons' activations: v = e_n reads what acts reads for neuron n, exactly", all(
        rec["S"] == lib.acts("S", it, L)["acts"][:, n].tolist() for rec, it in zip(r3["items"], items)) and r3["input"].startswith("the neurons' activations"))

    lib.reset()
    zero = lib.write_lowrank(g, torch.zeros(I_SKILL), e(2), reason="dry run: a term that does nothing")
    te = lib.term_effect(g, items[0])
    check("[terms] term_effect of a term that does nothing is exactly 0", te["change"] == 0.0 and te["with"] == te["without"] and zero["term"] == 0, te["change"])
    skill = f"model.layers.{SKILL_LAYER}.mlp.down_proj.weight"
    early = CrossRowBolmo.EARLY                    # fires at the rows of byte 'S'; the next layer carries coordinate 6 to later rows' coordinate 7
    lib.write_lowrank(skill, 2.0 * e(6), e(early, I_SKILL), reason="dry run: a term that writes coordinate 6 where neuron EARLY fires")
    lib.write_lowrank(skill, 0.5 * e(6), e(early, I_SKILL), reason="dry run: a second term on the same tensor")
    terms = {k: list(v) for k, v in lib._terms.items()}
    raises("[terms] with two terms on one tensor the term must be named", ValueError, lambda: lib.term_effect(skill, items[0]))

    def read(work_terms, it):
        """The log-odds of the working state built from `work_terms`, loaded whole, read on S's parse."""
        lib.reset()
        for t, pairs in work_terms.items():
            for u, v in pairs:
                lib.write_lowrank(t, u, v, reason="dry run: rebuilt")
        d = lib._deciding(it)
        x, mask, _ = lib._decide(lib.model("S"), it, d["deciding_offset"])
        return lib._gold_logodds(lib._forward(lib.work_model(), x, mask, x.shape[1] - d["deciding_offset"])[x.shape[1] - 1], d["class"])
    out = []
    for c in (0, 1):
        lib.reset()
        for t, pairs in terms.items():
            for u, v in pairs:
                lib.write_lowrank(t, u, v, reason="dry run: rebuilt")
        got = [lib.term_effect(skill, it, term=c) for it in items]
        after = read(terms, items[0])
        without = {**terms, skill: [p for i, p in enumerate(terms[skill]) if i != c]}
        out.append(all(r_["with"] == read(terms, it) and r_["without"] == read(without, it) for r_, it in zip(got, items)) and got[0]["with"] == after)
        out.append(all(abs(r_["change"]) > 0.01 for r_ in got))
    check("[terms] term_effect of each of two terms on the skill layer's down_proj equals the working state with and without it, loaded whole and "
          "read on S's parse, to the last bit; removing either moves the gold byte's log-odds (the zero term's 0 is no accident); a plain read after the call is the 'with' read",
          all(out), out)

    lib = boot_lib(tmp / "terms_head", "head_skill_core", items)
    q = f"model.layers.3.self_attn.q_proj.weight"
    lib.reset()
    lib.write_lowrank(q, 0.01 * torch.ones(H_SIZE), e(BOS_COORD), reason="dry run: a detector of the BOS coordinate")
    r = lib.term_reads(q, items)
    check("[terms] on a body that runs on patches, q_proj's input is the layer's input: v = e_BOS reads 2 at the BOS patch row alone (pooled rows hold "
          "the encoder state twice), rows read as patches", all(rec["rows_are"] == "patch" and rec["S"] == [2.0] + [0.0] * (len(rec["S"]) - 1)
                                                                and rec["top"][0]["row"] == 0 for rec in r["items"]) and r["input"].startswith("the layer's input h"),
          r["items"][0]["S"])
    lib.reset()


# ------------------------------------------------------------------------------------------------ the letter probe's fakes
PROBE_WIDTH, PROBE_LAYERS = 64, 6         # the probe fakes' width (the pooled row holds two 26-wide one-hots) and body layers (states 0 to 6)
PROBE_OPEN, PROBE_NO_PATCH = "qx", "z"   # first letters of the words whose last byte closes no patch, and of those in no patch at all
PROBE_HOT = {2: 1, 3: 0}              # state index (0 the input of layer 0) to the letter it holds one-hot: state 2 letter 2, state 3 letter 1 only


def probe_word(text: str) -> str:
    """The word in the probe's carrier, by the fakes' own rule: from after the first '" ' to the next ' "'."""
    start = text.index('" ') + 2
    return text[start:text.index(' "', start)]


class NoiseLayer(nn.Module):
    """Writes noise drawn from its own generator, independent of the word; layer i whose output is a state in PROBE_HOT writes that
    state's letter one-hot at the row it is given."""

    def __init__(self, i: int, seed: int):
        super().__init__()
        self.i, self.gen = i, torch.Generator().manual_seed(1000 * seed + i)

    def forward(self, h, word: str, row: int):
        out = torch.randn(h.shape, generator=self.gen)
        if self.i + 1 in PROBE_HOT:
            out[0, row] = 0.0
            out[0, row, ord(word[PROBE_HOT[self.i + 1]]) - 97] = 1.0
        return out


class LetterEncoder(nn.Module):
    """Returns (h_byte, h_patch, logprobs, mask) as `BolmoLocalEncoder.forward` does (`modeling_bolmo.py:772`): h_byte a fixed random
    vector per byte id, so the state at a letter's byte names the letter; a boundary at every byte t with t % 3 == 0 and before every
    space, quote and period; position 0 True and the last position False (:400). A word starting with a letter of PROBE_OPEN has no
    boundary at its last byte (its last patch closes at the space); one starting with PROBE_NO_PATCH has none at its last byte, the
    space or the quote, so its last byte is in no patch."""

    def __init__(self, gen):
        super().__init__()
        self.table = nn.Parameter(torch.randn(520, PROBE_WIDTH, generator=gen), requires_grad=False)

    def forward(self, input_ids, **kw):
        ids = input_ids[0].tolist()
        mask = torch.tensor([[t % 3 == 0 or ids[t + 1] - Z.OFFSET in b' ".' for t in range(len(ids) - 1)] + [False]])
        mask[0, 0] = True
        text = bytes(x - Z.OFFSET for x in ids[1:]).decode()
        word = probe_word(text)
        last = 1 + text.index('" ') + 2 + len(word) - 1
        if word[0] in PROBE_OPEN + PROBE_NO_PATCH:
            mask[0, last] = False
        if word[0] in PROBE_NO_PATCH:
            mask[0, last + 1:last + 3] = False
        h = self.table[input_ids]
        return h, h[:, mask[0]], None, mask


class LetterBolmo(nn.Module):
    """Bolmo's module layout as the probe reads it: model.local_encoder, model.layers on patches, model.norm, model.tokenizer. The row
    for the patch that holds the word's last byte, found by the fake's own rule (the first boundary at or after that byte), is pooled
    into the body's input as the first letter one-hot (entries 0 to 25) and the last letter one-hot (26 to 51) and nothing else, so the
    middle letters are lost in pooling; at each state in PROBE_HOT that row is the state's letter one-hot; every other body state is
    noise. It gives no hidden_states."""

    def __init__(self, seed: int):
        super().__init__()
        self.model = nn.Module()
        self.model.local_encoder = LetterEncoder(torch.Generator().manual_seed(seed))
        self.model.layers = nn.ModuleList(NoiseLayer(i, seed) for i in range(PROBE_LAYERS))
        self.model.norm = nn.Identity()
        self.model.tokenizer = FakeTok()
        self.device = torch.device("cpu")

    def forward(self, input_ids, use_cache=False, output_hidden_states=False):
        _, h, _, mask = self.model.local_encoder(input_ids)
        text = bytes(x - Z.OFFSET for x in input_ids[0, 1:].tolist()).decode()
        word = probe_word(text)
        last = 1 + text.index('" ') + 2 + len(word) - 1
        ends = torch.nonzero(mask[0, last:])
        row = int(mask[0, :last + int(ends[0]) + 1].sum()) - 1 if len(ends) else h.shape[1] - 1
        h = h.clone()
        h[0, row] = 0.0
        h[0, row, ord(word[0]) - 97] = 1.0
        h[0, row, 26 + ord(word[-1]) - 97] = 1.0
        for layer in self.model.layers:
            h = layer(h, word, row)
        return SimpleNamespace(logits=h)


class OffsetTok:
    """A tokenizer with character offsets, as a fast HF tokenizer returns them: a space joins the piece after it (GPT-2's Ġ), letters go
    in pieces of at most three, any other character alone. `shift` moves every offset right (a registered failing input)."""
    bos_token_id = 1

    def __init__(self, shift: int = 0):
        self.shift, self.vocab, self.inv = shift, {"<bos>": 1}, {1: "<bos>"}

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = len(self.vocab) + 1
            self.inv[self.vocab[piece]] = piece
        return self.vocab[piece]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, t = [], [], 0
        while t < len(text):
            s = t + (text[t] == " " and t + 1 < len(text))
            e = s + 1
            while text[s].isalpha() and e < len(text) and text[e].isalpha() and e - s < 3:
                e += 1
            ids.append(self._id(text[t:e]))
            offsets.append((t + self.shift, e + self.shift))
            t = e
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return "".join(self.inv[i] for i in ids)

    def convert_ids_to_tokens(self, ids):
        return [self.inv[i] for i in ids]


class LetterToken(nn.Module):
    """OLMo's module layout as the probe reads it: model.embed_tokens, model.layers, model.norm. Each state in PROBE_HOT at the word's
    last token, found by the fake's own rule (the token before the last ' "'), is that state's letter one-hot; every other body state
    is noise. It gives hidden_states as the field's models record them: the input of layer 0, then each layer's output."""

    def __init__(self, tok: OffsetTok, seed: int):
        super().__init__()
        self.tok = tok
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding.from_pretrained(torch.randn(1 << 16, PROBE_WIDTH, generator=torch.Generator().manual_seed(seed)))
        self.model.layers = nn.ModuleList(NoiseLayer(i, seed) for i in range(PROBE_LAYERS))
        self.model.norm = nn.Identity()
        self.device = torch.device("cpu")

    def forward(self, input_ids, use_cache=False, output_hidden_states=False):
        toks = self.tok.convert_ids_to_tokens(input_ids[0].tolist())
        assert len(self.tok.vocab) < self.model.embed_tokens.num_embeddings
        word, row = probe_word("".join(toks[1:])), max(j for j, t in enumerate(toks) if t == ' "') - 1
        h = self.model.embed_tokens(input_ids)
        hs = [h]
        for layer in self.model.layers:
            h = layer(h, word, row)
            hs.append(h)
        return SimpleNamespace(logits=h, hidden_states=tuple(hs) if output_hidden_states else None)


def probe_core():
    """The letter probe's offline core: O, S and F as the fakes above, O's tokenizer shared with O's fake."""
    tok = OffsetTok()

    def load(key: str, device: str = "cpu", dtype=torch.float32):
        return LetterToken(tok, 3) if key == "token_1b" else LetterBolmo({"stage1_1b": 1, "final_1b": 2}[key])

    return SimpleNamespace(models=SimpleNamespace(load=load, tokenizer_for=lambda key, model: tok if key == "token_1b" else model.model.tokenizer))


def test_letter_probe(tmp: pathlib.Path):
    """The letter probe (`bytegraft_probe`) end to end on the fakes above, whose answers are known: S's and F's pooled last row holds only
    the first and last letters; state 2 holds letter 2 and state 3 only letter 1; the encoder state at a byte names its letter (the
    positive control); every other state is noise. Plus its refusals and its checks on hidden states and the positive control."""
    from infra.aws_pg.jobs import bytegraft_probe as P
    rng = random.Random(7)
    family = ["walk", "walks", "walked", "walking", "walker", "make", "makers", "build", "buildings", "city", "cities"]
    words = sorted({"".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(4, 10))) for _ in range(700)}
                   - {"word", "here", *family})
    bank = tmp / "probe_bank"
    bank.mkdir()
    (bank / "vocab.txt").write_text("\n".join(["word", "here", "ab"] + family + words[:100]))
    (bank / "train_words.txt").write_text("\n".join(words[100:] + ["Upper", "abcdefghijk", "naïve"]))
    (bank / "manifest.json").write_text(json.dumps({f: hashlib.sha256((bank / f).read_bytes()).hexdigest() for f in P.WORD_FILES}))

    raises("[probe] a word list with a repeated word is refused, since the split is by word", ValueError,
           lambda: P.split_words(["abcd", "efgh", "abcd"]))
    raises("[probe] O's word tokens from offsets shifted two characters (they take in the quote) stop the job before a model loads",
           ValueError, lambda: P.o_positions(OffsetTok(shift=2), ["word"]))
    mask = np.array([1, 0, 0, 1, 0, 1, 0, 0, 1, 0], dtype=bool)
    check("[probe] word_rows on a mask written by hand: bytes 4 to 7 are in patches 2 and 3; byte 1 alone in patch 1; a byte after the "
          "last boundary is in no patch (None, counted by the job, not a stop)",
          P.word_rows(mask, 4, 7) == [2, 3] and P.word_rows(mask, 1, 1) == [1] and P.word_rows(mask, 7, 9) is None)
    tok = OffsetTok()
    got = P.o_positions(tok, ["word"])[0]
    check("[probe] O's tokens for the word 'word' are the ones after the quote, not the carrier's own 'word' a text search finds first",
          tok(P.text_of("word"))["offset_mapping"][got["pos"][0] - 1][0] == len(P.PREFIX) - 1 and got["tokens"] == [" wor", "d"], got)
    check("[probe] stems keep inflections together: makers, maker, making, make; buildings, building, build; cities, city; happily, happy; "
          "running, run", {P.stem(w) for w in ("makers", "maker", "making", "make")} == {"mak"} and {P.stem(w) for w in ("buildings", "building",
          "build")} == {"build"} and P.stem("cities") == P.stem("city") == "city" and P.stem("happily") == P.stem("happy")
          and P.stem("running") == P.stem("run"), [P.stem(w) for w in ("makers", "make", "buildings", "build", "cities", "city", "happily")])
    hooked = {i: torch.randn(1, 3, 4) for i in range(4)}
    raises("[probe] the hidden-state check raises on a model whose hidden_states are the hooked states shifted by one layer", AssertionError,
           lambda: P.hidden_check(SimpleNamespace(hidden_states=tuple(hooked[min(i + 1, 3)] for i in range(4))), hooked, nn.Identity()))
    own = {"site": P.OWN, "set": "deciding", "model": "S", "probe": "ridge", "target": "pos+1", "acc": 0.9, "n_words": 100}
    check("[probe] the positive control fails at 0.9 where enough fit words hold the position, and does not hold a position with too few",
          not P.positive_control([own], {"pos+1": 400})["passed"] and P.positive_control([own], {"pos+1": 100})["passed"])

    a = SimpleNamespace(out=str(tmp / "probe_out"), work=str(tmp / "probe_work"), bank=str(bank), bank_s3=None,
                        core="infra.aws_pg.jobs.bytegraft_dryrun_core:probe_core", n_words=600, seed=P.SEED)
    mlp = P.MLP
    P.MLP = {**mlp, "hidden": 64}         # the laptop's CPU: a 550-wide output from 256 hidden units costs 3 s a fit; the job keeps 256
    m = P.run(a)
    P.MLP = mlp
    rec = {(r["model"], r["site"], r["layer"], r["control"], r["probe"], r["target"], r["set"]): r for r in m["results"]}
    n_layers = PROBE_LAYERS + 1
    items = [json.loads(x) for x in (tmp / "probe_out" / "items.jsonl").read_text().splitlines()]
    picked = [x["word"] for x in items]
    side = {x["word"]: x.get("split") for x in items}
    no_patch = [w for w in picked if w[0] in PROBE_NO_PATCH]
    check("[probe] the words: 113 eligible published words then train words, none outside 4 to 10 lower-case letters a to z, none "
          "repeated; words in no patch (first letter z on the fakes) are counted, left out of every split, and the run goes on",
          m["words"]["by_source"] == {"published": 113, "train_words": 487} and "ab" not in picked
          and not {"Upper", "abcdefghijk", "naïve"} & set(picked) and len(set(picked)) == 600 and m["excluded"]["n"] == len(no_patch) > 0
          and m["excluded"]["words"] == no_patch and all(side[w] is None for w in no_patch) and m["steps"]["read_S"]["no_patch"] == len(no_patch),
          m["excluded"])
    check("[probe] split by stem: walk, walks, walked, walking, walker on one side, make and makers, build and buildings, city and cities "
          "likewise; no stem on both sides; groups of more than one word counted", all(len({side[w] for w in g}) == 1 for g in
          (family[:5], family[5:7], family[7:9], family[9:])) and m["split"]["stems_on_both_sides"] == 0
          and m["split"]["stems_with_2_or_more_words"] >= 4 and m["split"]["fit"] + m["split"]["test"] == 600 - len(no_patch), m["split"])
    test_dec = [x for x in items if x.get("split") == "test" and len(x["word"]) >= P.DECIDING]
    closing_dec = [x for x in test_dec if x["word"][0] not in PROBE_OPEN]
    check("[probe] closing words: S's and F's last row and enc_last are scored only on deciding words whose last byte closes a patch, the "
          "count is reported, and the other deciding words go to the open set", m["closing"]["S"]["deciding_test_words"] == len(closing_dec)
          and m["closing"]["S"]["of_deciding_test_words"] == len(test_dec) and rec["S", "enc_last", None, None, "ridge", "pos-1", "deciding"]["n_words"]
          == len(closing_dec) and rec["S", "last", 0, None, "ridge", "pos-1", "open"]["n_words"] == len(test_dec) - len(closing_dec)
          and rec["O", "last", 0, None, "ridge", "pos-1", "deciding"]["n_words"] == len(test_dec), m["closing"])
    check("[probe] the hidden-state check: O's fake gives hidden_states and they equal the hooked states; S's fake gives none, and the run "
          "says so; the md5 of the modeling file S loaded is recorded", m["steps"]["read_O"]["hidden_states_check"] == f"equal at all {n_layers} states"
          and m["steps"]["read_S"]["hidden_states_check"].startswith("not offered") and len(m["steps"]["read_S"]["modeling_md5"]) == 32,
          (m["steps"]["read_O"]["hidden_states_check"], m["steps"]["read_S"]["hidden_states_check"]))

    def r_(x, site, layer, t, probe="ridge", control=None, st="deciding"):
        return rec[x, site, layer, control, probe, t, st]

    def chance(r):
        n = r.get("n_letters", r["n_words"])
        return r["majority"] + 3 * math.sqrt(r["majority"] * (1 - r["majority"]) / n)
    pooled = {p: [r_(x, "last", 0, t, p)["acc"] for x in "SF" for t in ("pos+1", "pos-1")] for p in ("ridge", "mlp")}
    lost = [r_(x, "last", 0, t, p) for x in "SF" for p in ("ridge", "mlp") for t in ("middle", "pos+2", "pos-2")]
    check("[probe] known answer: the pooled last row keeps only the first and last letters; body layer 0 reads them at 1.0 by ridge and at "
          "least 0.99 by the MLP (at the test's 64 hidden units it misses one unseen first-and-last pair of 124; the job's 256 read 1.0 on "
          "these states), and the middle, letter 2 and the second-last letter at most the most frequent class plus 3 binomial standard "
          "errors, S and F", pooled["ridge"] == [1.0] * 4 and min(pooled["mlp"]) >= 0.99 and all(r["acc"] <= chance(r) for r in lost),
          (pooled, max(lost, key=lambda r: r["acc"] - chance(r))))
    hot = [r_(x, "last", 2, "pos+2", p)["acc"] for x in "OSF" for p in ("ridge", "mlp")]
    first = [r_(x, "last", 3, "pos+1", p)["acc"] for x in "OSF" for p in ("ridge", "mlp")]
    mid = [r_(x, "last", 3, t, p) for x in "OSF" for p in ("ridge", "mlp") for t in ("middle", "pos+2", "pos-2")]
    check("[probe] known answer: state 2 reads letter 2 at 1.0; state 3 holds only the first letter, reads position 1 at 1.0 and the middle, "
          "letter 2 and the second-last letter at the control's level; O, S and F, ridge and MLP",
          hot == [1.0] * 6 and first == [1.0] * 6 and all(r["acc"] <= chance(r) for r in mid), (hot, first))
    cold = [r_(x, "last", L, "pos+2", p) for x in "OSF" for p in ("ridge", "mlp") for L in range(1, n_layers) if L != 2]
    check("[probe] at every state that is all noise, letter 2 reads at most the most frequent class plus 3 standard errors, ridge and MLP",
          all(r["acc"] <= chance(r) for r in cold), max(cold, key=lambda r: r["acc"] - chance(r)))
    sh = [r_(x, "last", 2, "pos+2", p) for x in "OSF" for p in ("ridge", "mlp")]
    check("[probe] labels shuffled across the fit words read at most the most frequent class plus 3 standard errors where the true labels "
          "read 1.0 (ridge: the mean of 10 permutations; MLP: one)", all(np.mean(r["shuffled"]) <= chance(r) for r in sh)
          and [len(r["shuffled"]) for r in sh] == [10, 1] * 3, [r["shuffled"] for r in sh])
    pc = m["positive_control"]
    check("[probe] the positive control fires: the encoder state at a letter's own byte reads at least 0.95 at every position held to it "
          "(at least 300 fit words) and in the middle, ridge and MLP, S and F; the table lists it", pc["passed"] and {r["model"] for r in pc["rows"] if r["held"]} == {"S", "F"}
          and sum(r["held"] for r in pc["rows"]) >= 4 * 4, [r for r in pc["rows"] if r["held"] and r["acc"] < 1])
    rnd = [r_(x, "enc_last", None, "pos-1", p, "random")["acc"] for x in "SF" for p in ("ridge", "mlp")]
    fam = {(k[0], k[1], k[3]) for k in rec}
    check("[probe] the random-embedding control: keyed by (byte, subword id) at the encoder sites it reads the last letter at enc_last at "
          "1.0 (the key holds the byte); it runs for O's last and mean, S's and F's last, mean, enc_last and enc_mean, not at the positive "
          "control", rnd == [1.0] * 4 and {(x, s) for x, s, c in fam if c == "random"} == {("O", "last"), ("O", "mean")}
          | {(x, s) for x in "SF" for s in ("last", "mean", "enc_last", "enc_mean")} and all(len(k) == 2 for x in items for k in x["enc_keys"]), rnd)
    r = r_("S", "mean", 5, "pos+2")
    dec = [x["word"] for x in test_dec]
    check("[probe] the most frequent class is counted on the scored test words, each record banks one test word it got right and one wrong, "
          "and scores the two word sources apart", r["majority"] == np.bincount([ord(w[1]) - 97 for w in dec]).max() / len(dec)
          and r["n_words"] == len(dec) and r_("S", "last", 2, "pos+2")["right"]["true"] == r_("S", "last", 2, "pos+2")["right"]["pred"]
          and r["wrong"] is not None and set(r["by_source"]) == {"published", "train_words"}, r)
    table = (tmp / "probe_out" / "table.txt").read_text()
    head = table.split("\n\n")[0].splitlines()
    check("[probe] the table: the headline is the chain for the middle letters (enc, states 0 to 6, random, majority) for S's and F's last "
          "and mean rows and O's, ridge and MLP; the positive control is listed apart; states and predictions are written",
          head[0].startswith("Headline: middle letters") and len(head) == 3 + 12 and "ctrl_own_byte" not in table.split("Positive control")[0]
          and "Positive control" in table and np.load(tmp / "probe_out" / "states" / "S_enc_bytes.npy").shape == (600, 10, PROBE_WIDTH)
          and m["status"] == "finished", head[:4])


# ------------------------------------------------------------------------------------------------ pointer_1's fakes
P_H = 16
P_U, P_V, P_OP, P_LAST = 0, 1, 2, 3     # canonical coordinates: the pointer, a sentence word's code, the operand flag, the last-row flag
P_MOVE = 5                              # the body layer that writes the pointer from the operand's rows into the last prompt row
P_TOL = 1e-3
P_PIECE = re.compile(r" ?[A-Za-z]+| ?[^A-Za-z ]| ")


def p_code(word: str) -> float:
    return 1.0 + int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % 9973 / 997.3


def p_bytes_win(word: str) -> bool:
    """`byte_path`: on prompts whose operand word has an even hash the fake's byte path writes the answer, whatever the body says."""
    return int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % 2 == 0


def p_ends(text: str, split_long: bool) -> list:
    """End offsets of the fakes' pieces of `text`: a word with its leading space, one other byte with its leading space, or a space; with
    `split_long` a word of more than 6 letters ends a piece after its fourth letter too (the patch fake), so its rows and the token
    fake's differ there."""
    ends = []
    for m in P_PIECE.finditer(text):
        letters = m.group().lstrip(" ")
        if split_long and letters.isalpha() and len(letters) > 6:
            ends.append(m.end() - len(letters) + 4)
        ends.append(m.end())
    return ends


def p_layout(text: str) -> dict:
    """The fakes' own reading of a word-task prompt: the task, its quoted inputs, the operand's and the sentence's spans, the sentence's
    words with their spans."""
    line0 = text.rfind("\n") + 1
    task = {"Delete": "del_word", "Substitute": "sub_word", "Add": "ins_word"}[text[line0:].split()[0]]
    quoted = [(m.start(1) + line0, m.end(1) + line0) for m in re.finditer(r'" (.*?) "', text[line0:])]
    t = 1 if task == "ins_word" else 0
    s0, s1 = quoted[-1]
    return {"task": task, "inputs": [text[a:b] for a, b in quoted], "t": t, "operand": quoted[t],
            "words": [(m.start() + s0, m.group()) for m in re.finditer(r"[A-Za-z]+", text[s0:s1])]}


def p_noise(piece: bytes) -> torch.Tensor:
    c = torch.zeros(P_H)
    c[4:] = torch.tensor([x / 255 - 0.5 for x in hashlib.sha256(piece).digest()[:P_H - 4]])
    return c


def p_embed(text: str, a: int, b: int, lay: dict, direct: bool, jitter: float = 0.0) -> torch.Tensor:
    """A prompt row's canonical vector: noise from its bytes; on the operand's rows the operand flag and the pointer, the operand word's
    code plus `jitter` (with `direct`, on the last row and nowhere else); on the row of a sentence word's first byte that word's code; on
    the row of the last prompt byte the last-row flag; on BOS, `jitter` at the word-code coordinate, which the readout subtracts."""
    c = p_noise(text[a:b].encode())
    o0, o1 = lay["operand"]
    if a < o1 and b > o0 and not direct:
        c[P_OP], c[P_U] = 1.0, p_code(text[o0:o1]) + jitter
    for w0, w in lay["words"]:
        if a <= w0 < b:
            c[P_V] = p_code(w)
    if b == len(text):
        c[P_LAST] = 1.0
        if direct:
            c[P_U] = p_code(text[o0:o1]) + jitter
    if a == b == 0:
        c[P_V] = jitter
    return c


def p_answer(text: str, spans: list, final: torch.Tensor, q: torch.Tensor, mt, md, byte_path: bool = False) -> str:
    """The fakes' readout from the prompt rows' last-layer residuals: the pointer at the last prompt row, less BOS's word-code coordinate,
    names the sentence word whose row carries the same code (exactly one, within P_TOL), and the answer is the task's rule on that word;
    else 'xxxxxxxx'. With `byte_path`, a prompt whose operand `p_bytes_win` takes its answer from its own text instead."""
    lay, c = p_layout(text), final @ q
    word = text[slice(*lay["operand"])]
    if not (byte_path and p_bytes_win(word)):
        hits = [w for r, (a, b) in enumerate(spans) for w0, w in lay["words"]
                if a <= w0 < b and abs(float(c[r, P_V]) - float(c[-1, P_U] - c[0, P_V])) < P_TOL]
        if len(hits) != 1:
            return " xxxxxxxx"
        word = hits[0]
    inputs = list(lay["inputs"])
    inputs[lay["t"]] = word
    return " " + I.word_label(lay["task"], inputs, mt, md)


class PointerLayer(nn.Module):
    """A body layer in the model's coordinates q (h = c qᵀ for canonical c): noise mixing in coordinates 4 to 15, row by row; the layer
    P_MOVE also sets the pointer of the last-row-flagged row to the mean pointer of the earlier operand-flagged rows (when there are any)
    and the operand rows' pointers to zero. With a cache (a tensor) it keeps its earlier rows' inputs as a KV cache keeps keys."""

    def __init__(self, gen: torch.Generator, q: torch.Tensor, mover: bool):
        super().__init__()
        self.w = nn.Parameter(torch.randn(P_H - 4, P_H - 4, generator=gen) * 0.3)
        self.register_buffer("q", q, persistent=False)
        self.mover, self.cache = mover, None

    def forward(self, h):
        c = h @ self.q
        c = torch.cat([c[..., :4], c[..., 4:] + 0.05 * torch.tanh(c[..., 4:] @ self.w)], dim=-1)
        if self.mover:
            full = c if self.cache is None else torch.cat([self.cache, c], dim=1)
            if self.cache is not None:
                self.cache = full
            rows = slice(full.shape[1] - c.shape[1], full.shape[1])
            op = (full[0, :, P_OP] > 0.5).float()
            total, count = torch.cumsum(op * full[0, :, P_U], 0) - op * full[0, :, P_U], torch.cumsum(op, 0) - op
            u = c[0, :, P_U]
            u = torch.where((c[0, :, P_LAST] > 0.5) & (count[rows] > 0), total[rows] / count[rows].clamp(min=1), u)
            u = torch.where(c[0, :, P_OP] > 0.5, torch.zeros_like(u), u)
            c = c.clone()
            c[0, :, P_U] = u
        return c @ self.q.T


class PointerInner(nn.Module):
    def __init__(self, q: torch.Tensor, split_long: bool):
        super().__init__()
        gen = torch.Generator().manual_seed(7)
        self.local_encoder, self.local_decoder = Encoder(), Decoder()
        self.layers = nn.ModuleList(PointerLayer(gen, q, i == P_MOVE) for i in range(N_BODY_LAYERS))
        self.tokenizer, self.split_long = FakeTok(), split_long

    def prefill_boundary_prediction_forward(self, ids, expanded_input_ids=None):
        assert expanded_input_ids is not None and expanded_input_ids.shape == ids.shape, "generate passes expanded ids"
        text = bytes(i - Z.OFFSET for i in ids[0, 1:].tolist()).decode("latin-1")
        z = torch.zeros_like(ids, dtype=torch.bool)
        z[0, [0] + p_ends(text, self.split_long)] = True
        z[0, -1] = False
        return z


class PointerBolmo(FakeBolmo):
    """`pointer_1`'s patch fake: Bolmo's `generate` contract (FakeBolmo), patches from `p_ends`, the forced step setting a boundary at the
    last prompt byte, rows `p_embed`, body `PointerLayer`, readout `p_answer`. Cached (as Bolmo): the prefill's body call holds the patches
    ending at or before C-2, the first cached step the last prompt patch, and each later step that ends an answer patch (the byte before a
    space) one row. Not cached: every step runs the body on every row so far and answers end no patch. `byte_path`: see `p_answer`;
    `jitter`: each `generate` draws a new offset for the pointer (`p_embed`), so a write of rows from another run breaks the answer."""

    def __init__(self, q: torch.Tensor, cached: bool = True, split_long: bool = True, direct: bool = False, byte_path: bool = False,
                 jitter: bool = False):
        nn.Module.__init__(self)
        self.model = PointerInner(q, split_long)
        self.register_buffer("q", q, persistent=False)
        self.tok, self.script, self.cached, self.direct, self.moses = self.model.tokenizer, None, cached, direct, I.moses()
        self.byte_path, self.jitter = byte_path, jitter
        self.eval()

    def generate(self, inputs, **kw):
        self.done, self.final, self.answer = 0, {}, None
        self.jit = 0.1 + 0.1 * float(torch.rand(1)) if self.jitter else 0.0
        for layer in self.model.layers:
            layer.cache = torch.zeros(1, 0, P_H) if self.cached else None
        return super().generate(inputs, **kw)

    def step_logits(self, prompt: list, folded: list, step: int):
        x = torch.tensor([prompt])
        z = self.model.prefill_boundary_prediction_forward(x, expanded_input_ids=x)[0, :len(prompt) - 1].tolist()
        ends = [t for t, b in enumerate(z + [k >= Z.BOUNDARY for k in self.classes[len(prompt) - 1:]]) if b]
        text = bytes(i - Z.OFFSET for i in prompt[1:]).decode("latin-1")
        full = bytes(i - Z.OFFSET for i in (prompt[:-2] + folded)[1:])
        spans = [(0, 0)] + list(zip(ends, ends[1:]))
        lo = self.done if self.cached else 0
        if len(spans) > lo:
            lay = p_layout(text)
            rows = [p_embed(text, a, b, lay, self.direct, self.jit) if b <= len(text) else p_noise(full[a:b]) for a, b in spans[lo:]]
            h = (torch.stack(rows) @ self.q.T).unsqueeze(0)
            for layer in self.model.layers:
                h = layer(h)
            self.final.update({lo + i: h[0, i] for i in range(h.shape[1])})
            self.done = len(spans)
        s = torch.full((1, Z.VOCAB), -20.0)
        if step == 0:
            s[0, prompt[-1]], s[0, prompt[-1] + Z.BOUNDARY] = 5.0, 10.0
            return s
        if self.answer is None or not self.cached:
            n = sum(b <= len(text) for _, b in spans)
            self.answer = p_answer(text, spans[:n], torch.stack([self.final[r] for r in range(n)]), self.q, *self.moses, self.byte_path)
        out = (self.answer + ' "').encode() + b"x" * 64
        s[0, out[step - 1] + Z.OFFSET + (Z.BOUNDARY if self.cached and out[step] == ord(" ") else 0)] = 20.0
        return s


class PointerTokenTok:
    """A token tokenizer in the GPT-2 byte table: every byte, and each word of the published prompts, the smoke sentences and the smoke
    vocabulary with and without a leading space, and each other byte after a space; text splits into `P_PIECE` pieces, a piece outside
    the vocabulary into bytes."""
    bos_token_id = eos_token_id = 300
    pad_token_id = 301
    all_special_ids = [300, 301]
    added_tokens_decoder = {300: None, 301: None}

    def __init__(self):
        table = Z.unicode_to_byte()
        self.char = {b: c for c, b in table.items()}
        self.vocab = {c: b for c, b in table.items()}
        self.vocab.update({"<|endoftext|>": 300, "<|pad|>": 301})
        texts = list(I.SMOKE_SENTENCES) + [x for v in I.PUBLISHED.values() for x in v] + list(I.SMOKE_VOCAB)
        pieces = sorted({p for w in {w for t in texts for w in re.findall(r"[A-Za-z]+", t)} for p in (w, " " + w)} | {" " + chr(b) for b in range(33, 127) if not chr(b).isalpha()})
        for p in pieces:
            if self.gpt2(p) not in self.vocab:
                self.vocab[self.gpt2(p)] = 400 + len(self.vocab) - 258
        self.bytes_of = {i: bytes(table[c] for c in s) for s, i in self.vocab.items() if i not in self.all_special_ids}

    def gpt2(self, piece: str) -> str:
        return "".join(self.char[b] for b in piece.encode())

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens=False):
        out = []
        for m in P_PIECE.finditer(text):
            g = self.gpt2(m.group())
            out += [self.vocab[g]] if g in self.vocab else [self.vocab[self.char[b]] for b in m.group().encode()]
        return out


class PointerToken(nn.Module):
    """`pointer_1`'s token fake: the HF `generate` contract `token_decode` reads, rows from `PointerTokenTok`, `p_embed`, `PointerLayer`
    and `p_answer` as the patch fake; cached as HF's: the prefill's body call holds every prompt token, each later step one new token."""

    def __init__(self, q: torch.Tensor, direct: bool = False):
        super().__init__()
        gen = torch.Generator().manual_seed(7)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(PointerLayer(gen, q, i == P_MOVE) for i in range(N_BODY_LAYERS))
        self.register_buffer("q", q, persistent=False)
        self.tok, self.moses, self.direct = PointerTokenTok(), I.moses(), direct
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def body(self, rows: torch.Tensor) -> torch.Tensor:
        h = (rows @ self.q.T).unsqueeze(0)
        for layer in self.model.layers:
            h = layer(h)
        return h[0]

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        assert ids[0] == self.tok.bos_token_id and do_sample is False
        parts = [self.tok.bytes_of[i] for i in ids[1:]]
        text = b"".join(parts).decode("latin-1")
        ends = [sum(len(p) for p in parts[:k + 1]) for k in range(len(parts))]
        spans = [(0, 0)] + list(zip([0] + ends[:-1], ends))
        for layer in self.model.layers:
            layer.cache = torch.zeros(1, 0, P_H)
        lay = p_layout(text)
        final = self.body(torch.stack([p_embed(text, a, b, lay, self.direct) for a, b in spans]))
        new = self.tok.encode(p_answer(text, spans, final, self.q, *self.moses) + ' "' + "x" * 64)
        for step in range(max_new_tokens):
            ids.append(new[step])
            self.body(p_noise(self.tok.bytes_of[new[step]]).unsqueeze(0))
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def p_rotation() -> torch.Tensor:
    return torch.linalg.qr(torch.randn(P_H, P_H, generator=torch.Generator().manual_seed(11), dtype=torch.float64)).Q.float()


def pointer_core(o_rotated: bool = False, bytes_core: bool = False):
    """S, F (patch fakes, cached, answer patches) and O (token rows) with the same coordinates. `o_rotated`: O's residual basis is a random
    rotation of theirs. `bytes_core`: F has a byte path around its body (`p_answer`), S redraws its pointer's offset on every run (the
    identity's registered failing input), O's pointer sits only at the last prompt row (operand at the input's registered failing input)."""
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    eye = torch.eye(P_H)

    def load(key: str, device: str = "cpu", dtype=torch.float32):
        if key == "token_1b":
            return PointerToken(p_rotation() if o_rotated else eye, direct=bytes_core).to(device)
        return PointerBolmo(eye, byte_path=bytes_core and key == "final_1b", jitter=bytes_core and key == "stage1_1b").to(device)
    models.load = load
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def pointer_core_rotated():
    return pointer_core(o_rotated=True)


def pointer_core_bytes():
    return pointer_core(bytes_core=True)


def test_pointer(tmp: pathlib.Path):
    """`bytegraft_pointer` (pointer_1), after the review of 2026-11-10. The pair builder against CUTE's published answers and the pairs' own
    words; row alignment from byte offsets when the two prompts differ in length, with its registered failing input (rows matched by index
    alone); hooks that write only on the prompt's body calls (a put on an answer patch's row is never applied), the call-shape assertion
    and its failing input (a model that recomputes every row); the identity write and its failing input (rows one off); shares with
    intervals and "too few pairs"; then the job end to end on fakes whose pointer body layer P_MOVE writes from the operand's rows into
    the last prompt row: part 1's full table on the fit half, the ceiling, part 2 chosen on the fit half and read on the test half with
    its matched control, part 3 beside the host's own cell on the same pairs, part 4, the alignment check read only on fully matched
    prompts; rotated coordinates at the control's level; and a run where F has a byte path (its ceiling and every cell bounded by it, the
    job going on), S + P0 fails its identity and O + P0 its operand gate, each stopping that model alone and the job exiting non-zero."""
    from infra.aws_pg.jobs import bytegraft_pointer as P
    mt, md = I.moses()
    for task, inputs, _, answer in GOLDEN:
        if task in P.TASKS:
            check(f"pointer: the builder's {task} gold is CUTE's published answer",
                  I.make_item("g", task, 0, list(inputs), I.word_label(task, list(inputs), mt, md), inputs[-1], None, "g")["gold"] == " " + answer)
    dev = I.load_smoke(25)
    prompts, pairs, counts = P.build_pairs(I, dev, P.TASKS, 25, mt, md)
    check("pointer: pairs from every word task", all(counts[t]["sentences"] > 0 for t in P.TASKS) and len(pairs) == 2 * sum(c["sentences"] for c in counts.values()), counts)
    order = all(p["w1_first"] == (P.word_spans(P.inputs_of(prompts[p["base"]])[-1], p["w1"])[0][0] < P.word_spans(P.inputs_of(prompts[p["base"]])[-1], p["w2"])[0][0]) for p in pairs)
    check("pointer: w1_first says where w1 sits in the sentence, and half the pairs have it first", order and 2 * sum(p["w1_first"] for p in pairs) == len(pairs))
    same = True
    for p in pairs:
        b, s = prompts[p["base"]], prompts[p["source"]]
        ib, is_, t = P.inputs_of(b), P.inputs_of(s), P.TARGET[p["task"]]
        same &= ib[t] == p["w1"] and is_[t] == p["w2"] and ib[:t] + ib[t + 1:] == is_[:t] + is_[t + 1:]
        gb_, new = b["gold"][1:], ib[0] if p["task"] == "ins_word" else ib[1] if p["task"] == "sub_word" else None
        if p["task"] == "del_word":
            same &= not P.word_spans(gb_, p["w1"]) and len(P.word_spans(gb_, p["w2"])) == 1
        elif p["task"] == "sub_word":
            same &= not P.word_spans(gb_, p["w1"]) and len(P.word_spans(gb_, p["w2"])) == 1 and len(P.word_spans(gb_, new)) == len(P.word_spans(ib[-1], new)) + 1
        else:
            same &= f"{p['w1']} {new}" in gb_ and f"{p['w2']} {new}" not in gb_
        cb, g = b["context"].encode(), b["geom"]
        same &= cb[slice(*g["operand"])] == p["w1"].encode() and cb[slice(*g["words"][p["w2"]])] == p["w2"].encode() and \
            cb[slice(*g["words"][p["w1"]])] == p["w1"].encode() and all(len(P.word_spans(ib[-1], w)) == 1 for w in (p["w1"], p["w2"]))
    check("pointer: a pair's prompts differ only in the named word; each gold edits that word and not the other; spans hold the words", same)
    check("pointer: some pairs differ in length", any(len(p["w1"]) != len(p["w2"]) for p in pairs))
    dev_of = {p["id"]: p["dev"] for p in pairs}
    few = P.tally([(pairs[0]["id"], "follow", True)], dev_of, 2)
    many = P.tally([(p["id"], "follow" if i % 3 else "stay", True) for i, p in enumerate(pairs)], dev_of, 2)
    check("pointer: a cell below the minimum prints too few pairs; every share has an interval around it",
          P.cell_text(few) == "too few pairs" and P.cell_text(many) != "too few pairs" and all(
              many["interval"][o][0] <= many[o] <= many["interval"][o][1] for o in P.OUTCOMES) and many["interval"]["follow"][0] < many["follow"] < many["interval"]["follow"][1])

    lib = boot_lib(tmp, "pointer_core", dev)
    f = lib.model("F")
    tok = lib.tokenizer(f)
    o = lib.model("O")
    otok = lib.core.models.tokenizer_for("token_1b", o)
    longer = lambda pid: max(prompts[pid]["gold"], prompts[prompts[pid]["partner"]]["gold"], key=len).encode()     # noqa: E731
    pr = next(p for p in pairs if len(p["w1"]) != len(p["w2"]) and max(len(p["w1"]), len(p["w2"])) <= 6 and p["w1_first"])
    got = {}
    for kind, m, tk in (("bolmo", f, tok), ("token", o, otok)):
        for side in ("base", "source"):
            it = prompts[pr[side]]
            row, ix = P.decode(kind, m, tk, it, longer(pr[side]), Z, lib, grab=("input", "15"))
            spans = P.bolmo_spans(row, len(it["context"])) if kind == "bolmo" else P.token_spans(tk, Z, it["context"])
            ends = p_ends(it["context"], True) if kind == "bolmo" else [sum(len(tk.bytes_of[i]) for i in tk.encode(it["context"])[:k + 1]) for k in range(len(tk.encode(it["context"])))]
            check(f"pointer: {kind} rows' byte spans are the fake's own parse ({side})", spans == [[0, 0]] + [list(x) for x in zip([0] + ends[:-1], ends)])
            check(f"pointer: {kind} answers the {side} prompt", row["generated"][:len(it["gold"])] == it["gold"].encode(), row["generated"])
            got[(kind, side)] = (spans, ix)
        (sb, ixb), (ss, ixs) = got[(kind, "base")], got[(kind, "source")]
        gb, gs = prompts[pr["base"]]["geom"], prompts[pr["source"]]["geom"]
        st, why = P.sites(gb, gs, pr["w1"], pr["w2"], sb, ss, pr["id"])
        d = len(pr["w2"]) - len(pr["w1"])
        cb, cs = prompts[pr["base"]]["context"].encode(), prompts[pr["source"]]["context"].encode()
        check(f"pointer: {kind} rows align by byte offsets across prompts of different lengths", st is not None and d != 0 and all(
            cb[slice(*sb[r])] == cs[slice(*ss[r])] and ss[r] == [sb[r][0] + d, sb[r][1] + d] for s in ("w1", "w2", "last", "control") for r in st[s]), why)
        check(f"pointer: {kind} rows matched by index alone, without the shift, are refused (registered failing input)",
              P.sites(gb, gs, pr["w1"], pr["w2"], sb, sb, pr["id"])[1] == "rows differ")
        m, tk = (f, tok) if kind == "bolmo" else (o, otok)
        gold_b, gold_s = prompts[pr["base"]]["gold"].encode(), prompts[pr["source"]]["gold"].encode()
        ident = {"15": {r: (ixb.got[("15", r)], None) for x in P.SITES for r in st[x]}}
        row, ix = P.decode(kind, m, tk, prompts[pr["base"]], longer(pr["base"]), Z, lib, put=ident)
        check(f"pointer: {kind} identity write stays, every row applied", P.outcome(row["generated"], gold_b, gold_s) == "stay"
              and ix.applied == {("15", r) for x in P.SITES for r in st[x]})
        row, _ = P.decode(kind, m, tk, prompts[pr["base"]], longer(pr["base"]), Z, lib, put={"15": {r + 1: (ixb.got[("15", r)], None) for r in st["w1"]}})
        check(f"pointer: {kind} identity write one row off changes the answer (registered failing input)", P.outcome(row["generated"], gold_b, gold_s) != "stay")
        answer_row = len(sb)                 # the first row after the prompt's: an answer patch on the patch fake, a new token on O
        row, ix = P.decode(kind, m, tk, prompts[pr["base"]], longer(pr["base"]), Z, lib, put={"15": {answer_row: (ixb.got[("15", st["last"][0])], None)}})
        check(f"pointer: {kind} a put on a row past the prompt is never written (the prompt-call guard)", not ix.applied and ix.calls > 2
              and P.outcome(row["generated"], gold_b, gold_s) == "stay", (ix.calls, ix.applied))
    it = prompts[pr["base"]]
    trail, seen = lib._Trail(f, it), []
    with P.Interchange(f, lambda: seen.append(sum(trail.now()[1])) or seen[-1], lambda: len(trail.log.steps) <= 1):
        Z.run_decode(f, tok, it, longer(pr["base"]), log=trail.log)
    n0 = sum(trail.pre)
    check("pointer: cached patch fake, body calls see the parse so far (prefill to C-2, the last prompt patch, then one per answer patch)",
          seen == [n0 + i for i in range(len(seen))] and len(seen) > 2, seen)
    redo = PointerBolmo(torch.eye(P_H), cached=False)
    trail, seen = lib._Trail(redo, it), []
    with P.Interchange(redo, lambda: seen.append(sum(trail.now()[1])) or seen[-1], lambda: len(trail.log.steps) <= 1, cached=False):
        Z.run_decode(redo, tok, it, longer(pr["base"]), log=trail.log)
    check("pointer: a patch fake that recomputes every row, body calls hold every row so far", seen == [n0] + [n0 + 1] * (len(trail.log.steps) - 1), seen)
    trail = lib._Trail(redo, it)

    def recomputed():
        with P.Interchange(redo, lambda: sum(trail.now()[1]), lambda: True):
            Z.run_decode(redo, tok, it, longer(pr["base"]), log=trail.log)
    raises("pointer: the call-shape assertion refuses a model that recomputes rows (registered failing input)", ValueError, recomputed)
    Z.free_cache(redo)

    root = pathlib.Path(__file__).resolve().parents[3]
    I.write_set(tmp / "pointer_dev.jsonl", dev)
    M.Patch().write(tmp / "pointer_p0")

    def job(core: str, name: str, *extra) -> tuple:
        out = tmp / f"pointer_{name}"
        cmd = [sys.executable, "-m", "infra.aws_pg.jobs.bytegraft_pointer", "--core", f"infra.aws_pg.jobs.bytegraft_dryrun_core:{core}",
               "--dev", str(tmp / "pointer_dev.jsonl"), "--p0", str(tmp / "pointer_p0"), "--out", str(out), "--work", str(out / "work"),
               "--sentences", "6", "--n2", "2", "--n3", "1", "--n-align", "2", "--ks", "1,2,4", "--k-between", "1,4", "--min-pairs", "2", *extra]
        res = subprocess.run(cmd, cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True)
        runs = [json.loads(x) for x in (out / "runs.jsonl").read_text().splitlines()] if (out / "runs.jsonl").exists() else []
        return res, json.loads((out / "metrics.json").read_text())["steps"], runs

    def want(s: str, p: str) -> float:
        before = p == "input" or int(p) < P_MOVE
        return 1.0 if (s == "operand" and before) or (s == "last" and not before) else 0.0

    def pattern(t: dict, points: list) -> bool:
        """Part 1's known table: the operand's rows carry the pointer from the input to layer P_MOVE - 1, the last row from P_MOVE on."""
        return all(t[s][p]["n"] > 0 and t[s][p]["follow"] == want(s, p) and t[s][p]["not_applied"] == 0
                   and t[s][p]["interval"]["follow"][0] <= t[s][p]["follow"] <= t[s][p]["interval"]["follow"][1] for s in P.SITES for p in points)

    res, st, runs = job("pointer_core", "same", "--points", "all", "--n1", "1")
    check("pointer job on fakes, same coordinates: exits 0", res.returncode == 0 and "BYTEGRAFT_POINTER_OK" in res.stdout, res.stderr[-3000:])
    jp = json.loads((tmp / "pointer_same" / "pairs.json").read_text())
    half, dev_of = P.halves(jp["pairs"]), {p["id"]: p["dev"] for p in jp["pairs"]}
    pts = P.parse_points("all")
    check("pointer job: every model keeps pairs; S's body equals O's and O + P0's state root is recorded",
          all(st[f"filter_{x}"]["kept"] > 0 for x in ("F", "S+P0", "O+P0")) and st["models"]["body_S_equals_O"]
          and len(st["O+P0"]["state_root"]) == 64 and st["O+P0"]["state_root"] == st["O+P0"]["loaded_root"])
    al = st["align"]
    lines = {pid: {tuple(s) for s in [[0, 0]] + [list(x) for x in zip([0] + p_ends(jp["prompts"][pid]["context"], True)[:-1], p_ends(jp["prompts"][pid]["context"], True))]
                   if s[0] >= jp["prompts"][pid]["geom"]["line"]} for pid in jp["prompts"]}
    toks = PointerTokenTok()
    for pid, v in jp["prompts"].items():
        ids = toks.encode(v["context"])
        e = [sum(len(toks.bytes_of[i]) for i in ids[:k + 1]) for k in range(len(ids))]
        lines[pid] = lines[pid] == {(a, b) for a, b in zip([0] + e[:-1], e) if a >= v["geom"]["line"]}
    bases = [pid for t in sorted({p["task"] for p in jp["pairs"]}) for pid in list(dict.fromkeys(p["base"] for p in jp["pairs"] if p["task"] == t))[:2]]
    check("pointer job: the alignment check reads only prompts whose last-line rows all match, and passes on them",
          al["read"] == sum(lines[pid] for pid in bases) and al["last_line_rows_differ"] == len(bases) - al["read"] and al["pass"] in (True, None)
          and (al["read"] == 0 or al["S_equals_O"] == 1.0), al)
    for x in ("O+P0", "F", "S+P0"):
        k = st[f"part1_{x}_known"]
        check(f"pointer job: {x} known answers pass and the ceiling reads 1 on a fake with no byte path",
              k["pass"] and k["identity"]["stay"] == 1.0 and k["operand_input"]["follow"] == 1.0 and k["ceiling"]["follow"] == 1.0)
        check(f"pointer job: {x} part 1 is the fake's table at all 17 points, on the fit half", pattern(st[f"part1_{x}"]["cells"], pts)
              and {half[dev_of[r["pair"]]] for r in runs if r["part"] == "part1" and r["host"] == x} == {"fit"})
    check("pointer job: O + P0's ceiling equals its operand at the input, and its input label check holds",
          st["part1_O+P0_known"]["ceiling_equals_operand_input"] and st["part1_O+P0"]["label_check_input"])
    for x in ("F", "S+P0"):
        t = st[f"part2_{x}"]
        tested = {half[dev_of[r["pair"]]] for r in runs if r["part"] == "part2" and r["host"] == x}
        check(f"pointer job: {x} part 2 chosen on the fit half at the last row of the last layer and read on the test half; one direction "
              "moves every answer, random ones none, the matched control moves the same energy", (t["site"], t["point"]) == ("last", "15")
              and tested == {"test"} and t["k"]["full"]["follow"] == 1.0 and t["k"]["1"]["pca"]["follow"] == 1.0 and t["energy_fit"]["1"] > 0.999
              and all(t["k"]["1"][f"random{j}"]["follow"] == 0.0 for j in range(3)) and abs(t["k"]["1"]["pca"]["moved_share"] - 1.0) < 1e-4
              and all(abs(r["moved"] - next(q["moved"] for q in runs if q["part"] == "part2" and q["host"] == x and q["pair"] == r["pair"]
                                            and q["k"] == r["k"] and q["basis"] == "pca")) < 1e-4
                      for r in runs if r["part"] == "part2" and r["host"] == x and r["basis"] == "matched"), t)
    for d, h in P.DIRECTIONS:
        t = st[f"part3_{d}>{h}"]["table"]
        check(f"pointer job: {d} into {h}, same coordinates, follows as the host's own cell on the same pairs",
              any(t[s][p]["n"] for s in P.SITES for p in pts) and all(
                  sorted(sum(t[s][p]["ids"].values(), [])) == sorted(sum(t[s][p]["host_own"]["ids"].values(), [])) and t[s][p]["follow"] == t[s][p]["host_own"]["follow"]
                  for s in P.SITES for p in pts if t[s][p]["n"]))
        t4 = st[f"part4_{d}>{h}"]["k"]
        check(f"pointer job: {d} into {h}, the donor's one direction moves the host as its own full row does, a random one does not",
              t4["1"]["donor_pca"]["follow"] == 1.0 and t4["1"]["random"]["follow"] == 0.0 and t4["host_full"]["follow"] == 1.0, t4)
    check("pointer job: the patch fake's and the token fake's rows differ at long words", st["part3_F>O+P0"]["same_span_share"]["line"] < 1.0)
    check("pointer job: every run is a row, with its outcome and output", len(runs) == len(json.loads((tmp / "pointer_same" / "pointer.json").read_text())["runs"]) > 0
          and {r["outcome"] for r in runs} >= {"follow", "stay"} and all(r["applied"] for r in runs))

    res, st, _ = job("pointer_core_rotated", "rotated", "--points", "input,4,5,15", "--n1", "1")
    check("pointer job on fakes, O rotated: exits 0", res.returncode == 0, res.stderr[-3000:])
    t = st["part3_F>O+P0"]["table"]
    check("pointer job: F into a rotated O + P0 follows at the control's level (zero) at every site and point, while O + P0's own table holds",
          pattern(st["part1_O+P0"]["cells"], ["input", "4", "5", "15"]) and any(t[s][p]["n"] for s in P.SITES for p in t[s])
          and all(t[s][p]["follow"] in (0.0, None) for s in P.SITES for p in t[s]) and st["part4_F>O+P0"]["k"]["1"]["donor_pca"]["follow"] == 0.0)
    check("pointer job: the row-alignment check fails on a rotated O where it reads prompts (registered failing input)",
          st["align"]["read"] == 0 or st["align"]["pass"] is False, st["align"])

    res, st, runs = job("pointer_core_bytes", "bytes", "--points", "input,4,5,15", "--n1", "4")
    k = st["part1_F_known"]
    ceiling_pairs = [r["pair"] for r in runs if r["part"] == "part1" and r["host"] == "F" and r["site"] == "ceiling"]
    w1 = {p["id"]: p["w1"] for p in json.loads((tmp / "pointer_bytes" / "pairs.json").read_text())["pairs"]}
    expect = sum(not p_bytes_win(w1[q]) for q in ceiling_pairs) / len(ceiling_pairs)
    check("pointer job: F with a byte path keeps going; its ceiling is the share its body decides, below 1, and no cell exceeds it",
          k["pass"] and k["ceiling"]["follow"] == expect and 0.0 < expect < 1.0 and k["stays_read_as_absence"] == (expect >= 0.25)
          and all(c["follow"] <= k["ceiling"]["follow"] for s in P.SITES for c in st["part1_F"]["cells"][s].values()) and "part2_F" in st, (k["ceiling"], expect))
    check("pointer job: S + P0's identity fails and O + P0's operand at the input fails; each stops alone, the job exits non-zero (registered failing inputs)",
          res.returncode != 0 and not st["part1_S+P0_known"]["pass"] and st["part1_S+P0_known"]["identity"]["stay"] < 0.95
          and not st["part1_O+P0_known"]["pass"] and st["part1_O+P0_known"]["operand_input"]["follow"] == 0.0
          and st["part1_O+P0_known"]["identity"]["stay"] == 1.0 and "part1_S+P0" not in st and "part1_O+P0" not in st
          and not any(n.startswith(("part3", "part4")) for n in st) and st["summary"]["stopped"].keys() == {"S+P0", "O+P0"}, res.stderr[-2000:])


# ------------------------------------------------------------------------------------------------ rand_1's fakes
RAND_TASK = {"Spell": "spell", "Write": "spell_inverse", "Is": "contains_char", "Delete": "del_char", "Add": "ins_char",
             "Substitute": "sub_char", "Swap": "swap_char"}


def rand_answer(text: str, table: bool) -> str:
    """rand_1's fakes: the gold of a character-task prompt, by the builder's rule on the prompt's own quoted inputs, when the fake knows the
    item's word: every string (a copier), or, for a table of known words, a word holding a vowel (every real word of the dry run's dev set
    does, no random consonant string does). Otherwise ' #…#' (no letter), or 'No' for contains_char (a fixed answer, right on the No
    items)."""
    line = text[text.rfind("\n") + 1:]
    task, inputs = RAND_TASK[line.split()[0]], re.findall(r'" (.*?) "', line)
    word = inputs[-1].replace(" ", "")
    if table and not set(word) & set("aeiou"):
        return "No" if task == "contains_char" else " " + "#" * len(word)
    label = I.char_label(task, inputs)
    return label if task == "contains_char" else " " + label


class AnswerBolmo(FakeBolmo):
    """Bolmo's `generate` contract (FakeBolmo) writing `rand_answer`; its parse ends a patch at BOS and at every third byte, so some letters
    of a word end a patch and some do not."""

    def __init__(self, table: bool):
        super().__init__(1)
        self.table = table
        self.model.prefill_boundary_prediction_forward = self.thirds

    @staticmethod
    def thirds(ids, expanded_input_ids=None):
        z = torch.arange(ids.shape[1]).unsqueeze(0) % 3 == 0
        z[:, -1] = False
        return z

    def step_logits(self, prompt: list, folded: list, step: int):
        out = rand_answer(bytes(i - Z.OFFSET for i in prompt[1:]).decode(), self.table).encode() + b"#" * 64
        s = torch.full((1, Z.VOCAB), -20.0)
        if step > 0:
            s[0, out[step - 1] + Z.OFFSET] = 20.0
        return s


class AnswerToken(nn.Module):
    """HF's `generate` contract as `token_decode` reads it, over `FakeTokenTok` (an id is a byte), writing `rand_answer`."""

    def __init__(self, table: bool):
        super().__init__()
        self.head, self.tok, self.table = nn.Linear(2, 2, bias=False), FakeTokenTok(), table
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        assert ids[0] == self.tok.bos_token_id
        new = list(rand_answer(bytes(ids[1:]).decode(), self.table).encode() + b"#" * 64)
        for step in range(max_new_tokens):
            ids.append(new[step])
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
        return torch.tensor([ids])


def fake_core(load):
    models = SimpleNamespace(**{k: v for k, v in vars(M).items() if not k.startswith("__")})
    models.load = load
    models.tokenizer_for = lambda key, model: model.tok if key == "token_1b" else model.model.tokenizer
    return SimpleNamespace(models=models, items=I, score=Z, fit=B, free_gpu_gb=lambda: 40.0, free_gpu=lambda: None)


def rand_core_table():
    return fake_core(lambda key, device="cpu", dtype=torch.float32: (AnswerToken(True) if key == "token_1b" else AnswerBolmo(True)).to(device))


def rand_core_copy():
    return fake_core(lambda key, device="cpu", dtype=torch.float32: (AnswerToken(False) if key == "token_1b" else AnswerBolmo(False)).to(device))


def rand_bank(tmp: pathlib.Path, name: str, words: list, extra: dict) -> pathlib.Path:
    """An item-set folder: dev.jsonl (the character tasks on `words`, by the builder), the files in `extra`, manifest.json."""
    bank = tmp / name
    bank.mkdir()
    I.write_set(bank / "dev.jsonl", I.char_items("dev", [(w, None) for w in words], "dry", "fresh", tasks=I.TASKS_CHAR))
    for f, text in extra.items():
        (bank / f).write_text(text)
    (bank / "manifest.json").write_text(json.dumps({f: hashlib.sha256((bank / f).read_bytes()).hexdigest() for f in ["dev.jsonl", *extra]}))
    return bank


def test_rand(tmp: pathlib.Path):
    """`bytegraft_rand` (rand_1): random twins of the dev items by the builder's rule (contains_char keeps the dev answer), then the job end
    to end on two fakes whose answers are known: a fake that answers from a table of known words scores 100 on the real words and nothing
    on random strings (the No items of contains_char, which it answers No); a fake that copies letters scores 100 on both. Spell's letters
    split by whether they end a patch. The known answer as a gate: stored rows of the same items pass, one row flipped passes within the
    line, two flipped stop that model (registered failing input), a mistyped key and a stored file of other items stop the job."""
    import pandas as pd
    from infra.aws_pg.jobs import bytegraft_rand as R
    words = list(I.SMOKE_VOCAB)
    first = R.rand_string(words[0], set(), I)
    published = I.char_items("published", [(w, None) for w in words], "dry", "published", tasks=I.TASKS_CHAR)
    bank = rand_bank(tmp, "rand_bank", words, {"train_rand_words.txt": f"{first}\nqqqq\n",
                                                "published.jsonl": "".join(json.dumps(x, sort_keys=True) + "\n" for x in published)})
    dev = I.load_set(bank / "dev.jsonl")
    items = R.build_items(I, dev, R.TASKS, {first, "qqqq"} | set(words))
    pairs = list(zip(items[::2], items[1::2]))
    check("[rand] each dev item has a random twin of the same task and length: consonants, no letter twice, none in train_rand_words "
          "(the first draw for the first word is there and is drawn again), one string per word across tasks; contains_char's twin has the "
          "dev item's answer", all(w["condition"] == "word" and r["condition"] == "rand" and w["task"] == r["task"] and len(w["word_or_sentence"]) == len(r["word_or_sentence"])
              and set(r["word_or_sentence"]) <= set(I.CONSONANTS) and len(set(r["word_or_sentence"])) == len(r["word_or_sentence"]) for w, r in pairs)
          and first not in {r["word_or_sentence"] for _, r in pairs} and len(items) == 2 * len(R.TASKS) * len(words)
          and len({(w["word_or_sentence"], r["word_or_sentence"]) for w, r in pairs}) == len(words)
          and all(w["gold"] == r["gold"] for w, r in pairs if w["task"] == "contains_char") and {w["gold"] for w, _ in pairs if w["task"] == "contains_char"} == {"Yes", "No"})
    sp = [(w, r) for w, r in pairs if w["task"] == "spell"]
    check("[rand] a spell twin's prompt is the real word's prompt with the string in the word's place, its gold the string spelled",
          all(r["context"] == w["context"][:w["context"].rindex(w["word_or_sentence"])] + r["word_or_sentence"] + ' ". Answer: "'
              and r["gold"] == " " + " ".join(r["word_or_sentence"]) for w, r in sp))
    check("[rand] source_span finds the question's quoted string, spelled out for spell_inverse",
          all(x["context"][slice(*R.source_span(x["context"]))] == (" ".join(x["word_or_sentence"]) if x["task"] == "spell_inverse" else x["word_or_sentence"])
              for x in items))
    M.Patch().write(tmp / "rand_p0")

    def job(core, name, known=()):
        a = SimpleNamespace(out=str(tmp / f"rand_{name}"), work=str(tmp / f"rand_{name}_work"), bank=str(bank), p0=str(tmp / "rand_p0"),
                            core=f"infra.aws_pg.jobs.bytegraft_dryrun_core:{core}", tasks=",".join(R.TASKS), known=list(known))
        return R.run(a)
    m = job("rand_core_table", "table")
    s = m["summary"]
    no = {t: 100.0 * np.mean([r["gold"] == "No" for _, r in pairs if r["task"] == t]) for t in R.TASKS}
    check("[rand] known answer, a table of known words: 100 on every real word for S, S + P0, F and O; 0 on the random strings, except "
          "contains_char's No items; word − rand is the gap; intervals hold the means",
          all(s[x][t]["word"]["mean"] == 100.0 and s[x][t]["rand"]["mean"] == (no[t] if t == "contains_char" else 0.0)
              and s[x][t]["word_minus_rand"]["mean"] == 100.0 - s[x][t]["rand"]["mean"]
              and s[x][t]["word"]["interval"][0] <= 100.0 <= s[x][t]["word"]["interval"][1] for x in R.MODELS for t in R.TASKS)
          and 0 < no["contains_char"] < 100, {x: {t: (s[x][t]["word"]["mean"], s[x][t]["rand"]["mean"]) for t in R.TASKS} for x in R.MODELS})
    sl = s["F"]["spell"]
    rows = [json.loads(x) for x in (tmp / "rand_table" / "rows.jsonl").read_text().splitlines()]
    ctx = {x["id"]: x["context"] for x in items}
    n_letters = sum(len(w["word_or_sentence"]) for w, _ in sp)
    check("[rand] spell's per-letter reads on the table fake: every letter right on real words, none on random strings, the first wrong "
          "byte at letter 0, the letters that end a patch and those inside one each read apart and together all letters; each cell banks a "
          "right and a wrong sample with gold probabilities; Bolmo rows store the patch ends inside the source string, O's do not",
          set(sl["word"]["letter_accuracy"].values()) == {1.0} and set(sl["rand"]["letter_accuracy"].values()) == {0.0}
          and sl["rand"]["first_wrong"] == {"0:letter": len(words)} and sl["rand"]["right"] is None and len(sl["rand"]["wrong"]["gold_prob"]) > 0
          and all(sl[c]["ends_patch"]["letters"] + sl[c]["inside_patch"]["letters"] == n_letters and min(sl[c][k]["letters"] for k in ("ends_patch", "inside_patch")) > 0
                  for c in R.CONDITIONS)
          and all(sl[c][k]["accuracy"] == v for c, v in (("word", 1.0), ("rand", 0.0)) for k in ("ends_patch", "inside_patch"))
          and all(0 <= e < np.diff(R.source_span(ctx[r["id"]]))[0] for r in rows if r["model"] != "O" for e in r["source_ends"])
          and all(r["source_ends"] is None for r in rows if r["model"] == "O") and "ends_patch" not in s["O"]["spell"]["word"], sl["word"].get("ends_patch"))
    check("[rand] every decode is a row: 4 models × both conditions × every item", len(rows) == len(R.MODELS) * len(items))

    def stored(model, flip=0, gold_changed=False):
        out = [{"id": r["id"], "prompt": ctx[r["id"]].encode(), "gold": r["gold"].encode("latin-1"), "generated": r["generated"].encode("latin-1"),
                "correct": r["correct"], "gold_prob": r["gold_prob"]} for r in rows if r["model"] == model and r["condition"] == "word"]
        for k in range(flip):
            out[k]["correct"] = not out[k]["correct"]
        if gold_changed:
            out[0]["gold"] += b"x"
        path = tmp / f"rand_stored_{model}_{flip}_{gold_changed}.parquet"
        pd.DataFrame(out).to_parquet(path)
        return f"{model}={path}"
    o_path = tmp / "rand_stored_O.parquet"
    pd.DataFrame([{"id": x["id"], "prompt": x["context"].encode(), "gold": x["gold"].encode(), "generated": x["gold"].encode(), "correct": True,
                   "gold_prob": []} for x in published]).to_parquet(o_path)
    raises("[rand] a --known key that names no model the job runs stops it before any model loads", AssertionError,
           lambda: job("rand_core_copy", "badkey", ["SP0=" + stored("S+P0").split("=", 1)[1]]))
    check("[rand] ... and leaves no decode behind", not (tmp / "rand_badkey" / "rows.jsonl").exists())
    raises("[rand] stored rows whose gold differs on one item are another item set: the job stops (registered failing input)", ValueError,
           lambda: job("rand_core_copy", "otheritems", [stored("F", gold_changed=True)]))
    check("[rand] ... with the status naming the model", json.loads((tmp / "rand_otheritems" / "metrics.json").read_text())["status"] == "known_items_differ:F")
    raises("[rand] two stored rows flipped for S (more than 2% of its 80 real-word items) stop S: the job exits non-zero (registered failing input)",
           SystemExit, lambda: job("rand_core_copy", "copy", [stored("F"), stored("S", flip=2), stored("S+P0", flip=1), f"O={o_path}"]))
    m = json.loads((tmp / "rand_copy" / "metrics.json").read_text())
    s, k = m["summary"], m["known"]
    rows = [json.loads(x) for x in (tmp / "rand_copy" / "rows.jsonl").read_text().splitlines()]
    check("[rand] the gate: F's stored rows pass with no item differing; S + P0's one flipped row passes within the line and is banked with "
          "both outputs and gold probabilities; S's two fail, S's random strings are not decoded, the status names S; O's known answer "
          "is a 50-item slice of the published items and passes", m["status"] == "known_failed:S" and k["F"]["pass"] and k["F"]["differ"] == 0
          and k["S+P0"]["pass"] and k["S+P0"]["differ"] == 1 == k["S+P0"]["allowed"] and set(k["S+P0"]["differing"][0]) >= {"ours", "stored", "gold_prob_ours", "gold_prob_stored"}
          and not k["S"]["pass"] and k["S"]["differ"] == 2 and not [r for r in rows if r["model"] == "S" and r["condition"] == "rand"]
          and k["O"]["pass"] and k["O"]["n"] == R.O_SLICE, {x: {kk: v for kk, v in k[x].items() if kk != "differing"} for x in k})
    check("[rand] known answer, a copier: 100 on real words and on random strings for every model that passed its gate, word − rand 0",
          all(s[x][t][c]["mean"] == 100.0 for x in ("S+P0", "F", "O") for t in R.TASKS for c in R.CONDITIONS)
          and all(s[x][t]["word_minus_rand"]["mean"] == 0.0 for x in ("S+P0", "F", "O") for t in R.TASKS) and "rand" not in s["S"]["spell"])


# ------------------------------------------------------------------------------------------------ connector_1's fakes
CONN_H, CONN_A, CONN_K = 64, 1.0, 10.0       # width (0 to 25 the letter the head reads, 32 to 63 the byte code); a known letter; the head's scale
CONN_SPACE = ord(" ") + Z.OFFSET


def conn_layout(ids: list) -> tuple:
    """(the question's word, the id index of the first answer byte) in a spell prompt, from its last 'Answer: "'."""
    text = bytes(i - Z.OFFSET for i in ids[1:]).decode("latin-1")
    q = text.rindex('Answer: "') + len('Answer: "')
    return re.findall(r'" (.*?) "', text[text.rfind("\n", 0, q) + 1:q])[-1], 1 + q


class ConnEncoder(Cached):
    """The local encoder's output as Bolmo returns it (h, patches, logprobs, mask; `modeling_bolmo.py:772`): h at byte t is a fixed random
    code of byte t's id in coordinates 32 to 63, so the state at a letter's byte names the letter. `blind`: the code of a key that mixes
    in the position and every earlier byte, so a letter's state is new in every context and a read fitted on other words fails."""

    def __init__(self, blind: bool):
        super().__init__()
        self.has_cache, self.blind = False, blind
        self.register_buffer("table", torch.randn(520, CONN_H - 32, generator=torch.Generator().manual_seed(17)))

    def codes(self, ids: torch.Tensor) -> torch.Tensor:
        k = (ids[0] + 7 * torch.arange(ids.shape[1]) + 13 * ids[0].cumsum(0)) % 520 if self.blind else ids[0]
        h = torch.zeros(1, ids.shape[1], CONN_H)
        h[0, :, 32:] = self.table[k]
        return h

    def forward(self, input_ids, true_boundary_mask=None, **kw):
        return self.codes(input_ids), None, None, true_boundary_mask


class ConnLayer(nn.Module):
    def forward(self, h):
        return h * 1.0


class ConnInner(nn.Module):
    def __init__(self, blind: bool):
        super().__init__()
        self.local_encoder, self.local_decoder = ConnEncoder(blind), Decoder()
        self.layers = nn.ModuleList(ConnLayer() for _ in range(N_BODY_LAYERS))
        self.tokenizer = FakeTok()

    def prefill_boundary_prediction_forward(self, ids, expanded_input_ids=None):
        """A boundary at BOS and at every byte before a space, quote, newline or period; the last position never (`modeling_bolmo.py:400`)."""
        assert expanded_input_ids is not None and expanded_input_ids.shape == ids.shape, "generate passes expanded ids"
        nxt = ids[0, 1:] - Z.OFFSET
        z = torch.zeros_like(ids, dtype=torch.bool)
        z[0, :-1] = (nxt == 32) | (nxt == 34) | (nxt == 10) | (nxt == 46)
        z[0, 0], z[0, -1] = True, False
        return z


class ConnBolmo(FakeBolmo):
    """connector_1's fake: Bolmo's layout (local encoder, body on patches, `generate`'s contract with Bolmo's cached body calls: the prefill
    holds the patches to C-2, then one row per step whose byte closes a patch). The body is 16 identity layers. A patch row is its last
    byte's code; when the question's word holds a vowel (a table of known words: every real word of the dry run, no random consonant
    string), a row from the answer's opening quote on also holds the next letter one-hot at CONN_A: the letter after the answer letters
    written through its byte. The head: at an answer space, each letter's boundary class gets CONN_K times that letter's coordinate of the
    row the space reads (patch cumsum − 1, Bolmo's depool), so the next-byte decision reads one residual direction per letter; a tie goes to
    'a', which no consonant string holds; after a letter or the quote, a space; in the prompt every boundary form 1 and every plain form 0,
    so the forced step closes a patch at C-1. Answer patches end at letters, as Bolmo's do. `reads_row` False: the head takes the known
    letter from the text and ignores the row. `gen_shift`: its `generate` writes the letter after the one its forward picks (the registered
    failing input of the parse agreement). Built from a fixed seed, so two copies have one state root."""

    def __init__(self, reads_row: bool = True, blind: bool = False, gen_shift: bool = False):
        nn.Module.__init__(self)
        torch.manual_seed(5)
        self.model = ConnInner(blind)
        self.lm_head = nn.Linear(2, 2, bias=False)
        self.tok, self.script, self.reads_row, self.gen_shift = self.model.tokenizer, None, reads_row, gen_shift
        self.eval()

    def body_in(self, layout: tuple, ids: list, ends: list) -> torch.Tensor:
        word, a0 = layout
        rows = self.model.local_encoder.codes(torch.tensor([ids]))[0, ends].clone()
        if set(word) & set("aeiou"):
            for r, e in enumerate(ends):
                k = sum(t != CONN_SPACE for t in ids[a0:e + 1])
                if e >= a0 - 1 and k < len(word):
                    rows[r, ord(word[k]) - 97] = CONN_A
        return rows[None]

    def head(self, layout: tuple, ids: list, z: list, final: dict, positions) -> torch.Tensor:
        word, a0 = layout
        cum = np.cumsum(z)
        out = torch.full((len(positions), Z.VOCAB), -20.0)
        letters = torch.arange(97, 123) + Z.OFFSET + Z.BOUNDARY
        for n, t in enumerate(positions):
            if t < a0 - 1:
                out[n, :Z.BOUNDARY], out[n, Z.BOUNDARY:] = 0.0, 1.0
            elif ids[t] != CONN_SPACE:
                out[n, CONN_SPACE] = 20.0
            elif self.reads_row:
                out[n, letters] = CONN_K * final[int(cum[t]) - 1][:26]
            else:
                out[n, letters] = 0.0
                k = sum(x != CONN_SPACE for x in ids[a0:t + 1])
                if set(word) & set("aeiou") and k < len(word):
                    out[n, ord(word[k]) + Z.OFFSET + Z.BOUNDARY] = CONN_K * CONN_A
        return out

    def run_body(self, layout, ids: list, ends: list, lo: int) -> dict:
        h = self.body_in(layout, ids, ends)[:, lo:]
        for layer in self.model.layers:
            h = layer(h)
        return {lo + i: h[0, i] for i in range(h.shape[1])}

    def forward(self, input_ids, boundary_mask=None, use_cache=None):
        assert not self.model.local_encoder.has_cache, "a plain forward with the inference cache still prepared"
        if boundary_mask is None:
            boundary_mask = self.model.prefill_boundary_prediction_forward(input_ids, expanded_input_ids=input_ids)
        _, _, _, mask = self.model.local_encoder(input_ids, true_boundary_mask=boundary_mask)
        ids, z = input_ids[0].tolist(), mask[0].tolist()
        layout = conn_layout(ids)
        final = self.run_body(layout, ids, [t for t, b in enumerate(z) if b], 0)
        return SimpleNamespace(logits=self.head(layout, ids, z, final, range(len(ids)))[None])

    def generate(self, inputs, **kw):
        self.done, self.final = 0, {}
        return super().generate(inputs, **kw)

    def step_logits(self, prompt: list, folded: list, step: int):
        ids = prompt[:-2] + folded
        x = torch.tensor([prompt])
        z = self.model.prefill_boundary_prediction_forward(x, expanded_input_ids=x)[0, :len(prompt) - 1].tolist() + \
            [k >= Z.BOUNDARY for k in self.classes[len(prompt) - 1:]]
        assert len(z) == len(ids), (len(z), len(ids))
        ends, layout = [t for t, b in enumerate(z) if b], conn_layout(prompt)
        if len(ends) > self.done:
            self.final.update(self.run_body(layout, ids, ends, self.done))
            self.done = len(ends)
        out = self.head(layout, ids, z, self.final, [len(ids) - 1])
        a = Z.OFFSET + Z.BOUNDARY + 97
        k = int(out.argmax())
        if self.gen_shift and a <= k < a + 26:
            out[0, a + (k - a + 1) % 26] = out[0, k] + 1.0
        return out


def conn_core():
    return fake_core(lambda key, device="cpu", dtype=torch.float32: ConnBolmo().to(device))


def conn_core_ignore():
    return fake_core(lambda key, device="cpu", dtype=torch.float32: ConnBolmo(reads_row=False).to(device))


def conn_core_blind():
    return fake_core(lambda key, device="cpu", dtype=torch.float32: ConnBolmo(blind=True).to(device))


def conn_core_shift():
    return fake_core(lambda key, device="cpu", dtype=torch.float32: ConnBolmo(gen_shift=True).to(device))


def synth_cell(follow: float, exact: float, exact_top: bool, n: int = 40, random_: float = 0.0, none_top: bool = False,
               n_next: int = 0, wrong: float = 5.0, wrong_random: float = 0.0) -> tuple:
    """A cell of n one-letter words: none at log-odds 0 with top `none_top`; exact and hard at mean log-odds `exact` with top `exact_top`,
    their random directions at mean `random_` (each value jittered by -0.02 to 0.02, mean 0 over every 5 words); swaps, the first `follow`
    share followed; with `n_next`, the shuffled map at -5 over a random direction at 0 and, on the first `n_next` words, the wrong byte
    raising letter i + 1 by `wrong` with its random direction at `wrong_random`."""
    idx, keys = {}, [(f"w{k}", 0) for k in range(n)]
    for k, p in enumerate(keys):
        j = 0.01 * ((k % 5) - 2)
        base = {"logodds": 0.0, "top": none_top, "space_top": True, "logodds_next": 0.0}
        idx[(p, "none", None)] = base
        for c in ("exact", "hard"):
            idx[(p, c, 15)] = {**base, "logodds": exact + j, "top": exact_top}
            idx[(p, "random_" + c, 15)] = {**base, "logodds": random_ + j}
        idx[(p, "swap", 15)] = {**base, "outcome": "follow" if k < follow * n else "stay"}
        if n_next:
            idx[(p, "shuffled", 15)], idx[(p, "random_shuffled", 15)] = {**base, "logodds": -5.0 + j}, base
            if k < n_next:
                idx[(p, "wrong_byte", 15)] = {**base, "logodds_next": wrong + j}
                idx[(p, "random_wrong_byte", 15)] = {**base, "logodds_next": wrong_random + j}
    return idx, keys


def test_connector(tmp: pathlib.Path):
    """`bytegraft_connector` (connector_1) after the review of 2026-11-10, on fakes whose answers are known. The maps; the frozen verdict rules
    on synthetic cells for the branches no fake reaches (site partly, too weak to tell, the row sets the letter but a direction does not, the
    room rule); the generation hook and its registered failing input (directions one letter off). End to end: (a) a fake whose decision reads
    one residual direction per letter and whose encoder state names the byte: known answers pass (parse, identity, S + P0's root), on random
    strings a direction writes the letter and the connector carries it, the site swap has no donors (the fake writes 'a' everywhere), on real
    words the deciding row sets the letter; (b) a head that ignores the row: no direction writes, the row does not set the letter; (c) an
    encoder whose state does not name the byte: the run goes on and the read is the problem; (d) a wrong commit root and (e) a `generate`
    that disagrees with the forward each stop that host and the job exits non-zero."""
    from infra.aws_pg.jobs import bytegraft_connector as K
    from infra.aws_pg.jobs import bytegraft_rand as R
    rng = np.random.default_rng(3)
    Xs = rng.standard_normal((26, 40))
    ys = np.repeat(np.arange(26), 6)
    Xn = Xs[ys] + 0.01 * rng.standard_normal((len(ys), 40))
    r = K.ridge_fit(Xn, ys, np.arange(0, len(ys), 2), np.arange(1, len(ys), 2), (1e-3, 1.0, 1e3))
    check("[connector] the ridge read on 26 separable classes reads every row, and its output is a 26-vector of scores",
          (K.ridge_out(r, Xn).argmax(1) == ys).all() and K.ridge_out(r, Xn).shape == (len(ys), 26))
    Rr, yr = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0]]), np.array([0, 0, 2])
    Dm, cnt = K.class_means(Rr, yr)
    check("[connector] class means: each letter's mean minus the mean of all rows, zero for a letter with no rows",
          np.allclose(Dm[0], [2.0 - 4 / 3, -2 / 3]) and np.allclose(Dm[2], [-4 / 3, 4 / 3]) and not Dm[1].any() and cnt[0] == 2)
    check("[connector] the shuffled map moves every letter", all(i != p for i, p in enumerate(K.derangement(26, 5))))
    v = K.verdict_cell(*synth_cell(0.35, 5.0, True), 15, 2.0)
    check("[connector] rules on a synthetic cell: 35% of 40 swaps followed is 'partly'; exact rising 5 over random with every top right works",
          v["site"] == "partly" and v["direction"] == "a direction at this row writes the letter", v["site"])
    v = K.verdict_cell(*synth_cell(0.0, 0.0, False), 15, 0.5)
    check("[connector] rules: exact moving nothing, largest tested ratio 0.5: 'too weak to tell'", v["direction"] == "too weak to tell", v["direction"])
    v = K.verdict_cell(*synth_cell(0.8, 0.0, False), 15, 2.0)
    check("[connector] rules: exact moving nothing at ratio 2 while 80% of swaps follow: the row sets the letter, a class-mean direction does "
          "not write it", v["direction"] == "the row sets the letter; a class-mean direction does not write it"
          and v["site"] == "the deciding row sets the letter", v["direction"])
    v = K.verdict_cell(*synth_cell(0.8, 5.0, False), 15, 2.0)
    check("[connector] rules: exact raising the log-odds over random but never the top byte, with room (none's top 0), does not work (the "
          "room-scaled rise is 0, below 0.25)", not v["works"]["exact"]["works"] and v["works"]["exact"]["room_scaled_rise"] == 0.0
          and v["works"]["exact"]["over_random"]["interval"][0] > 0, v["works"]["exact"])
    v = K.verdict_cell(*synth_cell(0.8, 5.0, True, n=20), 15, 2.0)
    check("[connector] rules: 20 applied swaps are too few", v["site"] == "too few" and v["swaps"] == 20)
    v = K.verdict_cell(*synth_cell(0.8, -0.02, True, random_=-0.30, none_top=True), 15, 2.0)
    check("[connector] rules, review W5 (registered failing input): with no room (none's top 1.0), exact lowering the gold log-odds by 0.02 "
          "while its random direction lowers it by 0.30 beats random but does not work", not v["works"]["exact"]["works"]
          and v["works"]["exact"]["over_random"]["interval"][0] > 0 and v["works"]["exact"]["over_none"]["mean"] < 0
          and v["direction"] == "the row sets the letter; a class-mean direction does not write it", v["works"]["exact"])
    v = K.verdict_cell(*synth_cell(0.8, 0.1, True, none_top=True), 15, 2.0)
    check("[connector] rules: a rise of 0.1 against none, interval above 0, is below the 0.25 floor and does not work",
          not v["works"]["exact"]["works"] and v["works"]["exact"]["over_none"]["interval"][0] > 0, v["works"]["exact"])
    v = K.verdict_cell(*synth_cell(0.8, 5.0, True, n_next=40), 15, 2.0)
    check("[connector] rules: hard as good as exact, shuffled lowering the letter, the wrong byte raising letter i + 1 on 40 letters, the "
          "space kept: the connector carries the letter", v["connector"] == "the connector carries the letter", v["connector_checks"])
    v = K.verdict_cell(*synth_cell(0.8, 5.0, True, n_next=5), 15, 2.0)
    check("[connector] rules: the same with only 5 letters that have a next letter: carries, with the wrong-byte check not available (5)",
          v["connector"] == "the connector carries the letter; wrong-byte check not available (5 letters, 5 words)", v["connector"])
    v = K.verdict_cell(*synth_cell(0.8, 5.0, True, n_next=40, wrong=-0.02, wrong_random=-0.30), 15, 2.0)
    check("[connector] rules, W5 on the wrong byte: letter i + 1 lowered by 0.02 while random lowers it by 0.30 does not count as raised",
          v["connector"] == "the connector does not carry the letter" and not v["connector_checks"]["wrong_byte_raises_next"], v["connector_checks"])

    vowels = [w for w in I.SMOKE_VOCAB if len(w) <= 7][:12]
    pool = sorted({"".join(rng.choice(list(I.CONSONANTS)) + rng.choice(list("aeiou")) for _ in range(rng.integers(2, 5))) for _ in range(400)})
    bank = rand_bank(tmp, "conn_bank", vowels, {"train_rand_words.txt": "qqqq\n", "vocab.txt": "\n".join(pool[:30]),
                                                "train_words.txt": "\n".join(pool[30:])})
    dev = I.load_set(bank / "dev.jsonl")
    rand_items = [x for x in R.build_items(I, dev, ("spell",), {"qqqq"} | set(vowels)) if x["condition"] == "rand"]
    lib = boot_lib(tmp, "conn_core", dev)
    f = lib.model("F")
    tok = lib.tokenizer(f)
    it = rand_items[0]
    w = it["word_or_sentence"]
    vecs = [torch.eye(CONN_H)[ord(c) - 97] for c in w]
    row, calls = K.free_decode(lib, Z, f, tok, it, 15, vecs)
    plain = Z.decode(f, tok, it)
    C = len(Z.prompt_ids(tok, it["context"]))
    check("[connector] free-running: the fake alone writes 'a' for every letter of a random string; each letter's direction added at its "
          "deciding row during generation (address = letters written so far) spells it, one write per letter, every decision on its own vector",
          not plain["correct"] and plain["generated"] == (" " + " ".join("a" * len(w))).encode() and row["correct"]
          and [k for _, k in calls][:len(w)] == list(range(len(w))) and K.own_share(row, calls, C, len(w)) == 1.0, (plain["generated"], row["generated"], calls))
    row, calls = K.free_decode(lib, Z, f, tok, it, 15, vecs[1:])
    check("[connector] free-running with the directions one letter off writes letter i + 1 at letter i (registered failing input)",
          row["generated"][1::2][:len(w) - 1] == w[1:].encode(), row["generated"])
    run = tmp / "conn_run" / "out"
    M.Patch().write(run / "commits" / "1")
    good_root = M.state_root(M.state_of(ConnBolmo()))

    def job(core, name, root=good_root):
        (run / "commits.jsonl").write_text(json.dumps({"event": "result", "n": 1, "state_root": root}) + "\n")
        a = SimpleNamespace(out=str(tmp / f"conn_{name}"), work=str(tmp / f"conn_{name}_work"), bank=str(bank), p0=str(run / "commits" / "1"),
                            core=f"infra.aws_pg.jobs.bytegraft_dryrun_core:{core}", hosts="F,S+P0", n_words=300, n_real=24, n_rand=len(rand_items),
                            ratios=",".join(str(x) for x in K.RATIOS))
        return K.run(a)
    m = job("conn_core", "reads")
    rows = [json.loads(x) for x in (tmp / "conn_reads" / "rows.jsonl").read_text().splitlines()]
    for x in ("F", "S+P0"):
        h, vd = m["hosts"][x], m["hosts"][x]["verdicts"]
        check(f"[connector] {x}: known answers pass (parse agreement on bytes and on bits and identity at 1.0, the prefix row equal to the full "
              "forward's); the read is exact on every kind", h["known"]["parse"]["bytes"] == 1.0 and h["known"]["parse"]["bits"] == 1.0
              and h["known"]["identity"]["stays"] == 1.0
              and h["known"]["identity"]["prefix_row_diff_max"] < 1e-6 and set(h["maps"]["read"]["by_kind"].values()) == {1.0}, h["known"])
        check(f"[connector] {x}: random strings, letters inside a patch: a direction at this row writes the letter, the connector carries it, the "
              "swap has no donor whose top byte differs (too few); every check of the connector holds",
              vd["rand/inside"]["direction"] == "a direction at this row writes the letter" and vd["rand/inside"]["connector"] == "the connector carries the letter"
              and vd["rand/inside"]["site"] == "too few" and all(vd["rand/inside"]["connector_checks"].values()), vd["rand/inside"])
        check(f"[connector] {x}: real words inside a patch: the deciding row sets the letter (every swap follows the donor), a direction writes "
              "it and the connector carries it, on log-odds alone since none already writes every letter", vd["real/inside"]["site"] == "the deciding row sets the letter"
              and vd["real/inside"]["swap_follow"] == 1.0 and vd["real/inside"]["works"]["exact"]["none_top"] == 1.0
              and vd["real/inside"]["connector"] == "the connector carries the letter", vd["real/inside"])
        check(f"[connector] {x}: free running with the hard read spells every test-half random string, plain decode none, each decision on its "
              "own vector", h["free_running"]["rand"]["connector"]["mean"] == 100.0 and h["free_running"]["rand"]["plain"]["mean"] == 0.0
              and h["free_running"]["rand"]["own_vector_share"]["mean"] == 1.0, h["free_running"])
        hr = [r for r in rows if r["host"] == x]
        ex = {(r["item"], r["i"], r["layer"]): r["added_norm"] for r in hr if r["condition"] == "exact"}
        check(f"[connector] {x}: hard, shuffled and wrong byte are each scaled by their written letter's own norm, so at one ratio each has the "
              "exact vector's norm; the deciding cells are marked", all(abs(r["added_norm"] - ex[(r["item"], r["i"], r["layer"])]) < 1e-3 * ex[(r["item"], r["i"], r["layer"])]
                                                                     for r in hr if r["condition"] in ("hard", "shuffled", "wrong_byte") and not r.get("no_direction"))
              and vd["rand/inside"]["deciding"] and not vd["rand/ends"]["deciding"])
        check(f"[connector] {x}: the sweep runs on the fit half only, the controls and swaps on the test half only; the random direction has its "
              "condition's norm", {r["half"] for r in hr if "@" in r["condition"]} == {"fit"}
              and {r["half"] for r in hr if r["condition"].startswith("random_") or r["condition"] == "swap"} == {"test"}
              and all(abs(r["added_norm"] - next(q["added_norm"] for q in hr if q["item"] == r["item"] and q["i"] == r["i"] and q["layer"] == r["layer"]
                                                 and q["condition"] == r["condition"][7:])) < 1e-4 for r in hr if r["condition"].startswith("random_")))
    m = job("conn_core_ignore", "ignore")
    vd = m["hosts"]["F"]["verdicts"]
    check("[connector] a head that ignores the row: on random strings no direction writes the letter and the connector does not carry it; on "
          "real words the deciding row does not set the letter", vd["rand/inside"]["direction"] == "a direction at this row does not write the letter"
          and vd["rand/inside"]["connector"] == "the connector does not carry the letter"
          and vd["real/inside"]["site"] == "the deciding row does not set the letter", {c: (v["site"], v["direction"], v["connector"]) for c, v in vd.items()})
    m = job("conn_core_blind", "blind")
    vd = m["hosts"]["F"]["verdicts"]
    check("[connector] an encoder whose state does not name the byte: the run goes on (no stop on the read), a direction writes the letter and "
          "the read is the problem", m["status"] == "finished" and vd["rand/inside"]["direction"] == "a direction at this row writes the letter"
          and vd["rand/inside"]["connector"] == "the read is the problem" and m["hosts"]["F"]["maps"]["read"]["by_kind"]["rand"] < 0.5,
          (vd["rand/inside"]["connector"], m["hosts"]["F"]["maps"]["read"]["by_kind"]))
    br = [json.loads(x) for x in (tmp / "conn_blind" / "rows.jsonl").read_text().splitlines()]
    nd = [r for r in br if r.get("no_direction") and r["condition"] == "hard"]
    check("[connector] the blind read names letters with no class direction at index 0 (no fit word starts with a vowel): those hard-read records "
          "write nothing, keep none's readout and are counted", nd and m["hosts"]["F"]["no_direction"]["hard"] > 0 and all(r["added_norm"] == 0.0 for r in nd)
          and all(r["logodds"] == next(q["logodds"] for q in br if q["host"] == r["host"] and q["item"] == r["item"] and q["i"] == r["i"]
                                       and q["condition"] == "none") for r in nd), m["hosts"]["F"]["no_direction"])
    raises("[connector] a commit root that is not S + P0's stops S + P0, the job exits non-zero (registered failing input)", SystemExit,
           lambda: job("conn_core", "root", "0" * 64))
    mr = json.loads((tmp / "conn_root" / "metrics.json").read_text())
    check("[connector] ... F finished, S + P0 stopped on the root, both recorded", "F_test_half" in mr["steps"] and list(mr["steps"]["summary"]["stopped"]) == ["S+P0"]
          and mr["steps"]["S+P0_load"]["state_root"] == good_root, mr["steps"]["summary"])
    raises("[connector] a generate that writes another letter than its forward picks fails the parse agreement; each host stops, the job exits "
           "non-zero (registered failing input)", SystemExit, lambda: job("conn_core_shift", "shift"))
    ms = json.loads((tmp / "conn_shift" / "metrics.json").read_text())
    check("[connector] ... with the agreement below the line recorded before the stop", all(ms["steps"][f"{x}_known"]["parse"]["bytes"] < K.KNOWN_SHARE
                                                                                           for x in ("F", "S+P0")) and "F_fit_half" not in ms["steps"], ms["steps"]["F_known"])


# ------------------------------------------------------------------------------------------------ connector_O's token fakes
CT_SPECIAL = 5000


class ConnTokTok:
    """connector_O's token tokenizer in the GPT-2 byte table: a space followed by lower-case letters takes up to two letters (" a", " lp"),
    other lower-case letters go in pairs, any other byte alone (id = the byte); offsets as a fast HF tokenizer returns them. `split` names
    letters whose " x" is two tokens (the tokenizer check's registered failing input)."""
    bos_token_id = eos_token_id = CT_SPECIAL
    pad_token_id = CT_SPECIAL + 1
    all_special_ids = [CT_SPECIAL, CT_SPECIAL + 1]
    added_tokens_decoder = {CT_SPECIAL: None, CT_SPECIAL + 1: None}

    def __init__(self, split: str = ""):
        table = Z.unicode_to_byte()
        char = {b: c for c, b in table.items()}
        lower = "abcdefghijklmnopqrstuvwxyz"
        pieces = [bytes([b]) for b in range(256)] + [f" {a}".encode() for a in lower] + [f"{a}{b}".encode() for a in lower for b in lower] \
            + [f" {a}{b}".encode() for a in lower for b in lower]
        self.split, self.ids = split, {piece: i for i, piece in enumerate(pieces)}
        self.bytes_of = {i: piece for piece, i in self.ids.items()}
        self.vocab = {"".join(char[b] for b in piece): i for piece, i in self.ids.items()} | {"<|endoftext|>": CT_SPECIAL, "<|pad|>": CT_SPECIAL + 1}

    def get_vocab(self):
        return self.vocab

    def spans(self, text: str) -> list:
        out, t, low = [], 0, lambda j: j < len(text) and "a" <= text[j] <= "z"     # noqa: E731
        while t < len(text):
            if text[t] == " " and low(t + 1) and text[t + 1] not in self.split:
                e = t + 2 + low(t + 2)
            elif low(t):
                e = t + 1 + low(t + 1)
            else:
                e = t + 1
            out.append((t, e))
            t = e
        return out

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        sp = self.spans(text)
        return {"input_ids": [self.ids[text[a:b].encode()] for a, b in sp], "offset_mapping": sp}

    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]


class ConnToken(nn.Module):
    """connector_O's token fake, OLMo's layout as the job reads it: model.embed_tokens, 16 identity model.layers, HF `generate` as
    `token_decode` calls it, cached (the prompt first, then one token per step). A row is its token's code (coordinates 32 to 63); when the
    question's word holds a vowel (the table of known words), a row from the answer's opening quote on also holds the next letter c at
    coordinate perm[c] (CONN_A); the head gives the token " c" CONN_K times coordinate perm[c] of the row (one residual direction per
    letter; a tie goes to " a"). perm is the identity, the coordinates `ConnBolmo` uses, so Bolmo's directions transfer, or with `rot` a
    rotation by 7, so they do not. `gen_shift`: generate writes the next letter's token (teacher forcing disagrees); `leak`: an answer row
    also holds a letter set by the sequence's length, so a row from the full forward is not the prefix forward's row (the identity check
    fails); `body`: layer 0 holds a tensor S's body does not; `merge`: on a known word its first token is the two-letter " xy" (teacher
    forcing and `generate` alike: a check by bytes would stop on it, review C1)."""

    def __init__(self, rot: bool = False, gen_shift: bool = False, leak: bool = False, body: bool = False, merge: bool = False):
        super().__init__()
        torch.manual_seed(9)
        self.tok = ConnTokTok()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(CT_SPECIAL + 2, CONN_H)
        with torch.no_grad():
            self.model.embed_tokens.weight[:, :32] = 0.0
        self.model.layers = nn.ModuleList(ConnLayer() for _ in range(N_BODY_LAYERS))
        if body:
            self.model.layers[0].w = nn.Parameter(torch.zeros(2))
        self.perm = [(c + 7) % 26 if rot else c for c in range(26)]
        self.letter = [self.tok.ids[f" {chr(97 + c)}".encode()] for c in range(26)]
        self.gen_shift, self.leak, self.merge = gen_shift, leak, merge
        self.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    def layout(self, ids: list) -> tuple:
        ends = np.cumsum([len(self.tok.bytes_of[i]) for i in ids[1:]])
        text = b"".join(self.tok.bytes_of[i] for i in ids[1:]).decode("latin-1")
        q = text.rindex('Answer: "') + len('Answer: "')
        word = re.findall(r'" (.*?) "', text[text.rfind("\n", 0, q) + 1:q])[-1]
        return word, 1 + int(np.flatnonzero(ends == q)[0]) + 1

    def rows(self, ids: list, h: torch.Tensor, lo: int) -> torch.Tensor:
        """Rows lo.. of the sequence `ids`, from their codes h [1, n, H]."""
        word, a0 = self.layout(ids)
        h = h.clone()
        for t in range(max(lo, a0 - 1), len(ids)):
            k = sum(b != 32 for i in ids[a0:t + 1] for b in self.tok.bytes_of[i])
            if set(word) & set("aeiou") and k < len(word):
                h[0, t - lo, self.perm[ord(word[k]) - 97]] = CONN_A
            if self.leak:
                h[0, t - lo, self.perm[(len(ids) - 1 - t) % 26]] += CONN_A
        return h

    def head(self, ids: list, h: torch.Tensor, lo: int) -> torch.Tensor:
        word, a0 = self.layout(ids)
        out = torch.full((1, h.shape[1], CT_SPECIAL + 2), -20.0)
        for t in range(max(lo, a0 - 1), len(ids)):
            out[0, t - lo, self.letter] = CONN_K * h[0, t - lo, self.perm]
            if self.merge and t == a0 - 1 and set(word) & set("aeiou"):
                out[0, t - lo, self.tok.ids[f" {word[:2]}".encode()]] = 3 * CONN_K
        return out

    def body(self, ids: list, lo: int) -> torch.Tensor:
        h = self.rows(ids, self.model.embed_tokens(torch.tensor([ids[lo:]])), lo)
        for layer in self.model.layers:
            h = layer(h)
        return h

    def forward(self, input_ids, use_cache=False, attention_mask=None):
        ids = input_ids[0].tolist()
        return SimpleNamespace(logits=self.head(ids, self.body(ids, 0), 0))

    @torch.no_grad()
    def generate(self, x, attention_mask=None, max_new_tokens=None, do_sample=False, pad_token_id=None, stopping_criteria=None):
        ids = x[0].tolist()
        h = self.body(ids, 0)
        for _ in range(max_new_tokens):
            k = int(self.head(ids, h[:, -1:], len(ids) - 1)[0, 0].argmax())
            if self.gen_shift and k in self.letter:
                k = self.letter[(self.letter.index(k) + 1) % 26]
            ids.append(k)
            if stopping_criteria[0](torch.tensor([ids]), None).item():
                break
            h = self.body(ids, len(ids) - 1)
        return torch.tensor([ids])


def conn_o_core(rot: bool = False, split: str = "", **kw):
    """connector_O's fakes: S is `ConnBolmo`, O is `ConnToken`; O's tokenizer loads without the model, as the real one does."""
    core = fake_core(lambda key, device="cpu", dtype=torch.float32: (ConnToken(rot, **kw) if key == "token_1b" else ConnBolmo()).to(device))
    core.models.tokenizer_for = lambda key, model: (ConnTokTok(split) if model is None else model.tok) if key == "token_1b" else model.model.tokenizer
    return core


def conn_o_core_rot():
    return conn_o_core(rot=True)


def conn_o_core_split():
    return conn_o_core(split="q")


def conn_o_core_shift():
    return conn_o_core(gen_shift=True)


def conn_o_core_leak():
    return conn_o_core(leak=True)


def conn_o_core_body():
    return conn_o_core(body=True)


def conn_o_core_merge():
    return conn_o_core(merge=True)


def test_connector_o(tmp: pathlib.Path):
    """`bytegraft_connector_o` (connector_O) on fakes whose answers are known: S is `ConnBolmo`, O a token fake whose decision reads one
    residual direction per letter. The tokenizer check and its failing input; end to end: (a) O in Bolmo's coordinates: every known
    answer passes, own directions write the letter and the connector carries it, Bolmo's directions write it too ("yes"), the deciding row
    sets the letter on real words, free running spells the random strings with either set of directions; (b) O in rotated coordinates:
    own directions still write the letter and Bolmo's print "no"; then one registered failing input per stop: O's stored rows, O + P0's
    root, S's body against O's, teacher forcing against `token_decode`, the own row written back, connector_1's read."""
    import pandas as pd
    from infra.aws_pg.jobs import bytegraft_connector as K
    from infra.aws_pg.jobs import bytegraft_connector_o as KO
    from infra.aws_pg.jobs import bytegraft_rand as R
    tt = ConnTokTok()
    check("[connector_O] the token fake's tokenizer: \" x\" one token for every letter, a gold one token per letter",
          len(KO.letter_tokens(tt)) == 26 and tt.encode(" a b o v e") == [KO.letter_tokens(tt)[c] for c in "above"])
    raises("[connector_O] a tokenizer whose \" q\" is two tokens stops the job before any model loads (registered failing input)", ValueError,
           lambda: KO.letter_tokens(ConnTokTok("q")))
    rng = np.random.default_rng(3)
    vowels = [w for w in I.SMOKE_VOCAB if len(w) <= 7][:12]
    pool = sorted({"".join(rng.choice(list(I.CONSONANTS)) + rng.choice(list("aeiou")) for _ in range(rng.integers(2, 5))) for _ in range(400)})
    published = I.char_items("published", [(w, None) for w in list(I.SMOKE_VOCAB)], "dry", "published", tasks=("spell",))
    bank = rand_bank(tmp, "conn_o_bank", vowels, {"train_rand_words.txt": "qqqq\n", "vocab.txt": "\n".join(pool[:30]), "train_words.txt": "\n".join(pool[30:]),
                                                  "published.jsonl": "".join(json.dumps(x, sort_keys=True) + "\n" for x in published)})
    run = tmp / "conn_o_run" / "out"
    M.Patch().write(run / "commits" / "1")
    (run / "commits.jsonl").write_text(json.dumps({"event": "result", "n": 1, "state_root": M.state_root(M.state_of(ConnBolmo()))}) + "\n")
    sizes = {"n_words": 300, "n_real": 30, "n_rand": 12}
    ratios = ",".join(str(x) for x in K.RATIOS)
    K.run(SimpleNamespace(out=str(tmp / "conn_o_c1"), work=str(tmp / "conn_o_c1_work"), bank=str(bank), p0=str(run / "commits" / "1"),
                          core="infra.aws_pg.jobs.bytegraft_dryrun_core:conn_core", hosts="S+P0", ratios=ratios, **sizes))
    c1 = tmp / "conn_o_c1" / "rows.jsonl"
    c1_rows = [json.loads(x) for x in c1.read_text().splitlines()]
    letters_c1 = sorted({(r["item"], r["i"]) for r in c1_rows})

    def flipped(n, name):
        flip = set(letters_c1[:n])
        path = tmp / f"conn_o_c1_{name}.jsonl"
        path.write_text("".join(json.dumps({**r, "read_correct": not r["read_correct"]} if (r["item"], r["i"]) in flip else r) + "\n" for r in c1_rows))
        return path
    one_c1, bad_c1 = flipped(1, "one"), flipped(int(0.01 * len(letters_c1)) + 1, "bad")
    pointer, bad_pointer = tmp / "conn_o_pointer.json", tmp / "conn_o_pointer_bad.json"
    pointer.write_text(json.dumps({"steps": {"O+P0": {"state_root": M.state_root(M.apply(M.state_of(ConnToken()), M.Patch()))}}}))
    bad_pointer.write_text(json.dumps({"steps": {"O+P0": {"state_root": "0" * 64}}}))
    o, to_bytes = ConnToken(), None
    rows_ = [Z.token_decode(o, o.tok, x) for x in published]
    stored = pd.DataFrame([{"id": x["id"], "prompt": r["prompt"], "gold": r["gold"], "generated": r["generated"], "correct": r["correct"], "gold_prob": []}
                           for x, r in zip(published, rows_)])
    stored.to_parquet(tmp / "conn_o_stored.parquet")
    stored.loc[3, "generated"] = stored.loc[3, "generated"][:-1] + b"#"
    stored.to_parquet(tmp / "conn_o_stored_bad.parquet")

    def job(core, name, hosts="O,O+P0", c1_=c1, pointer_=pointer, stored_="conn_o_stored.parquet"):
        a = SimpleNamespace(out=str(tmp / f"conn_o_{name}"), work=str(tmp / f"conn_o_{name}_work"), bank=str(bank), p0=str(run / "commits" / "1"),
                            stored_o=str(tmp / stored_), pointer_metrics=str(pointer_), c1_rows=str(c1_),
                            core=f"infra.aws_pg.jobs.bytegraft_dryrun_core:{core}", hosts=hosts, ratios=ratios, **sizes)
        return KO.run(a)
    m = job("conn_o_core", "same")
    for x in KO.HOSTS:
        h, vd = m["hosts"][x], m["hosts"][x]["verdicts"]
        check(f"[connector_O] {x}: every known answer passes: S's body equals O's, the read equals connector_1's, teacher forcing equals "
              "token_decode, the own row written back stays on 24 of 24 (and O's stored rows reproduce, host O)",
              m["steps"][f"{x}_load"]["body_equals_S"] and m["steps"]["known_read"]["differ"] == [] and h["known"]["parse"]["agree"] == h["known"]["parse"]["compared"] > 0
              and h["known"]["identity"]["stays"] == 24 and (x != "O" or h["known"]["stored"]["differ"] == []), h["known"])
        check(f"[connector_O] {x}: random strings inside a token: own directions write the letter, the connector carries it (no space check), "
              "and Bolmo's directions write it too: yes; the connector with Bolmo's directions carries it as well",
              vd["rand/inside"]["direction"] == "a direction at this row writes the letter" and vd["rand/inside"]["connector"] == "the connector carries the letter"
              and "space_stays_top" not in vd["rand/inside"]["connector_checks"] and vd["rand/inside"]["bolmo_directions_write"]["text"].endswith(": yes")
              and vd["rand/inside"]["bolmo_connector"] == "the connector carries the letter", vd["rand/inside"])
        check(f"[connector_O] {x}: real words inside a token: the deciding row sets the letter", vd["real/inside"]["site"] == "the deciding row sets the letter",
              (vd["real/inside"]["site"], vd["real/inside"]["swaps"]))
        fr = h["free_running"]["rand"]
        check(f"[connector_O] {x}: free running spells every test-half random string with own directions and with Bolmo's, plain decoding none",
              fr["plain"] == 0 and fr["own"]["correct"] == fr["bolmo"]["correct"] == fr["items"] > 0 and fr["own"]["fixed"] == fr["items"], fr)
    rows = [json.loads(x) for x in (tmp / "conn_o_same" / "rows.jsonl").read_text().splitlines()]
    check("[connector_O] each record carries O's token end and S's patch end, which differ on some letters", {r["o_token_end"] != r["s_source_end"] for r in rows} == {True, False})
    m = job("conn_o_core_rot", "rot")
    vd = m["hosts"]["O"]["verdicts"]["rand/inside"]
    check("[connector_O] O in rotated coordinates: own directions still write the letter, Bolmo's directions print no, and the connector "
          "with Bolmo's directions does not carry it (registered failing input of the transfer line)", vd["direction"] == "a direction at this row writes the letter"
          and vd["bolmo_directions_write"]["text"].endswith(": no") and vd["bolmo_connector"] != "the connector carries the letter", vd["bolmo_directions_write"])
    raises("[connector_O] the tokenizer check stops the job when \" q\" is two tokens", ValueError, lambda: job("conn_o_core_split", "split"))
    for core, name, kw, why in (("conn_o_core", "stored", {"hosts": "O", "stored_": "conn_o_stored_bad.parquet"}, "stored rows"),
                                ("conn_o_core", "root", {"hosts": "O+P0", "pointer_": bad_pointer}, "state root"),
                                ("conn_o_core_body", "body", {"hosts": "O"}, "body differs"),
                                ("conn_o_core_shift", "shift", {"hosts": "O+P0"}, "teacher forcing"),
                                ("conn_o_core_leak", "leak", {"hosts": "O+P0"}, "identity")):
        raises(f"[connector_O] {why}: the host stops and the job exits non-zero (registered failing input)", SystemExit, lambda: job(core, name, **kw))
        mm = json.loads((tmp / f"conn_o_{name}" / "metrics.json").read_text())
        stop = str(mm["steps"]["summary"]["stopped"])
        check(f"[connector_O] ... {why} is named in the stop", {"stored rows": "stored rows", "state root": "state root", "body differs": "body differs",
                                                              "teacher forcing": "teacher forcing", "identity": "identity"}[why] in stop, stop)
    raises(f"[connector_O] a read that differs from connector_1's on {int(0.01 * len(letters_c1)) + 1} of {len(letters_c1)} test letters (more "
           "than 1%) stops the job after the Bolmo side (registered failing input)", SystemExit, lambda: job("conn_o_core", "read", c1_=bad_c1))
    mr = json.loads((tmp / "conn_o_read" / "metrics.json").read_text())
    check("[connector_O] ... recorded as such, the differing letters listed", mr["status"] == "known_failed: read"
          and len(mr["steps"]["known_read"]["differ"]) == int(0.01 * len(letters_c1)) + 1)
    m = job("conn_o_core", "readone", hosts="O+P0", c1_=one_c1)
    check("[connector_O] one test letter whose stored read differs (under 1%) is listed and the job goes on", m["status"] == "finished"
          and m["steps"]["known_read"]["differ"] == [list(letters_c1[0])], m["steps"]["known_read"]["differ"])
    m = job("conn_o_core_merge", "merge", hosts="O+P0")
    check("[connector_O] a host whose first token on known words is a two-letter token: teacher forcing and token_decode agree by token id, "
          "so known answer (d) passes (a check by bytes would stop here, review C1)", m["steps"]["O+P0_known"]["failed"] == []
          and m["steps"]["O+P0_known"]["parse"]["agree"] == m["steps"]["O+P0_known"]["parse"]["compared"] > 0, m["steps"]["O+P0_known"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the folder under which the run's one temporary folder is made (default: the system's)")
    ap.add_argument("--sources", help="folder of the pinned word lists; adds the pool counts and the published label rules")
    a = ap.parse_args()
    out = DRY.start("bytegraft_dryrun_core", a.out)
    tmp = out / "tmp"
    tmp.mkdir()
    torch.set_num_threads(4)
    plain = [test_pins, test_hash, test_validator, test_compose, test_dose, test_twin, test_delta, test_formats, test_quota, test_hash_order, test_guards, test_smoke_set,
             test_decode_stops, test_stop_controls, test_utf8, test_strict, test_cache, test_token_decode, test_decode_tf, test_decode_tf_known, test_forward_reads, test_totals, test_bootstrap, test_padding,
             test_grad_pass, test_losses, test_fit, test_carry, test_rank, test_env_reads]
    with_tmp = [test_patch_files, test_apply, test_season, test_head_patches, test_classes, test_promotion, test_lessons, test_boards, test_mount, test_ids, test_olmes_read,
                test_cute_step, test_entry_fields, test_item_instruments, test_item_instruments_pooled, test_head_instruments, test_lowrank_writes, test_qk_recipe, test_term_reads, test_late_skill, test_margin_sign, test_forced_reads, test_parse_swap, test_first_error_kinds, test_all_rows, test_record_versions, test_recall_and_split, test_copy_margin, test_deciding_row_late, test_pooled_late_row, test_letter_probe,
                test_pointer, test_rand, test_connector, test_connector_o]
    for fn in plain:
        before = COUNT["checks"]
        fn()
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    for fn in with_tmp:
        before = COUNT["checks"]
        fn(tmp)
        print(f"{fn.__name__}: {COUNT['checks'] - before}", flush=True)
    if a.sources:
        test_sources(pathlib.Path(a.sources))
    else:
        print("test_sources: not read, no --sources")
    test_env_job(out)
    write_samples(out)
    print(f"checks: {COUNT['checks']}")
    DRY.done(out)
    print("BYTEGRAFT_DRYRUN_CORE_OK")


if __name__ == "__main__":
    main()
