"""BYTEGRAFT `heads_1` (GRAFT.md first steps item 10; after `tails_2`, JOURNAL.md 2026-11-10): the crossing counted in attention's unit.
A fixed set of attention heads, chosen on a fit half of the items, carried from a donor into the host S on held-out items against the
all-heads reference (part 1, donors F and S + P0); then F's heads carried into the token model O at rows matched by byte spans (part 2).
No training, no LLM. Reviewer notes: studies/bytegraft/NOTES_heads.md.

The step's three lines (MISSION.md).
1. Conventional version: activation patching per head between a fine-tune and its base (CMAP, Prakash et al. 2402.14811).
2. Doing it: yes for part 1, which is that method; what is added is a fixed head set chosen on a fit half of the items and counted on
   held-out items against the all-heads reference, the two donors side by side, and part 2.
3. Intention: the smallest fixed set of attention heads whose writes, carried from F, give a host most of what all of F's attention
   writes give; and whether that set, carried into the token model O, which was never trained on these tasks and has another input
   interface, raises O the same way. Surprise: under ten heads carry most of it, in S and in O. If it takes most of the 256, the
   crossing is spread over attention and a graft into this host is built at rows, not at heads.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_heads --type g6e.2xlarge,g6e.4xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/heads/heads_1 --args " --out /work/out \\
      --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl \\
      --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl \\
      --rows-s s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet \\
      --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet \\
      --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet \\
      --tails s3://pg-lineage-769063704696/results/bytegraft/tails/tails_2/out/partC_items.jsonl \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"

Definitions.
- A head write: for body layer L and head h, W_o[:, slice_h] · z_h, z the input of the attention's output projection at a row. Both models
  build z as the heads' outputs concatenated head after head (`modeling_bolmo.py:282`, `modeling_olmo2.py:196`) and return o_proj's output
  as the attention sublayer's output (`modeling_bolmo.py:283-284`), which the layer passes to post_attention_layernorm (`:346`); o_proj
  has no bias (`attention_bias: false` in both configs). Known answer 1 checks the sum and the hand-over on every model.
- Hybrid for a head set H (`HeadHybrid`, tails_2's `Hybrid.fix` at o_proj): at each body layer the host's o_proj output becomes
  out + (z_D ∘ E_L) W_oDᵀ − (z_H ∘ E_L) W_oHᵀ, E_L true on the columns of the heads of H at the carried rows; z_H is the call's own input,
  z_D the donor's stored clean run; post_attention_layernorm then runs as usual. Part 1 carries every body row of the readout's forward
  (all rows up to and including the deciding row); part 2 carries both donors, F and the no-skill S, at one row set per item: O's rows
  whose byte span equals a row of F's parse and a row of S's (`row_map`, `o_input`); items where that set holds under half of O's rows
  are dropped and counted; whether O's deciding token is in it is recorded, and part 2's reading is printed on all items and again on
  those whose deciding token is carried.
- Part 1's halves split by unit (`word_or_sentence`), not by item, so no word or sentence is on both sides (`split`). Beside the top 16:
  the same 16 heads carried from the donor's run on another item of the same task, rows aligned from the deciding row backward
  ("another item, rows aligned from the end"); no reading depends on it.
- Readout, items, parse, fp32: tails_2's. Part 1's items are tails_2's 48 per donor, read from its partC_items.jsonl in its order;
  S's first wrong byte from S's stored rows; every Bolmo model is read on S's parse (`bytegraft_tails.read`). O's read is tails_2's
  (`token_input`, `read_token`): BOS, the prompt's tokens, the gold's own tokens before the token holding gold byte j (here O's own first
  wrong byte), the log-odds of that token.

Known answers (`part_a`), each a stop that saves and exits non-zero: (1) head writes sum to o_proj's output, relative 1e-5, and o_proj's
output is post_attention_layernorm's input, exactly, on S, F, S + P0 and O; (2) the empty set leaves the host exactly, and S's heads
into S leave it exactly; (3) all heads against direct replacement of the attention output (tails_2's path), 1e-3; (4) all heads, the
host and the donor reproduce tails_2's stored per-item readouts within 1e-3, every item; (5) O's stored `token_decode` rows on 20
published items reproduce byte for byte, and O's heads into O at matched rows leave O exactly; (6) the gradient pass's log-odds within
1e-3 of the clean readout; (7) on part 1's test items every head set that holds all heads (top, bottom and random at 256) equals the
all-heads readout exactly, checked after each donor's part 1. S + P0's state root equals the commit's recorded root (tails_2's N1).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import math
import pathlib
import random
import sys
import time

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_tails as T

SEED = 20261105
KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
WORD_TASKS = ("contains_word", "ins_word", "del_word", "sub_word", "swap_word")     # the word-level tasks by name
DONORS = ("F", "S+P0")
SEEDS, SINGLE, LIST, O_KNOWN = 3, 32, 16, 20
TOL_SUM, TOL_PATHS, TOL_REPRO, TOL_GRAD = 1e-5, 1e-3, 1e-3, 1e-3    # tails_2: same-kind gates 5e-7 to 7e-7; two orders up to 2.2e-4
LEVELS, CARRY, SPREAD_AT, SMALL_AT = (0.5, 0.8), 0.8, 64, 16        # part 1's frozen reading
SHARED_MIN = 0.5                                                      # part 2: items whose shared row set holds fewer of O's rows are dropped


def geometry(m) -> tuple:
    """(body layers, heads per layer, head dim), read from the modules."""
    attn = T.body(m)[0].self_attn
    return len(T.body(m)), attn.o_proj.in_features // attn.head_dim, attn.head_dim


class HeadCapture(T.Hooks):
    """One forward's o_proj input z [rows, heads × dim] and output [rows, H], and post_attention_layernorm's input, at every body layer."""

    def __init__(self, m):
        super().__init__(m)
        self.z, self.out, self.norm_in = {}, {}, {}

    def install(self, L, layer):
        def keep(_, args, out):
            assert L not in self.z, f"body layer {L} ran twice in one forward"
            self.calls += 1
            self.z[L], self.out[L] = args[0][0].detach().clone(), out[0].detach().clone()

        def keep_in(_, args, out):
            self.norm_in[L] = args[0][0].detach().clone()
        self.handles += [layer.self_attn.o_proj.register_forward_hook(keep), layer.post_attention_layernorm.register_forward_hook(keep_in)]


class HeadHybrid(T.Hybrid):
    """tails_2's hybrid at the attention's output projection: out + (z_D ∘ E_L) W_oDᵀ − (z_H ∘ E_L) W_oHᵀ (`Hybrid.fix`), z_H the call's own
    input; `a_d` holds the donor's z at the host's rows, `w_d` the donor's o_proj weights, `events` [layers, rows, heads × dim]."""

    def install(self, L, layer):
        def put(mod, args, out):
            z = args[0][0]
            assert z.shape == self.events[L].shape == self.a_d[L].shape, (L, z.shape, self.events[L].shape, self.a_d[L].shape)
            self.calls += 1
            return out + self.fix(L, z, mod.weight)[None]
        self.handles.append(layer.self_attn.o_proj.register_forward_hook(put))


def read_with(fn, *hooks):
    """fn() under every hook object; each must have been called `per_layer` times per body layer."""
    with contextlib.ExitStack() as stack:
        for h in hooks:
            stack.enter_context(h)
        r = fn()
    for h in hooks:
        assert h.calls == len(T.body(h.m)) * h.per_layer, (type(h).__name__, h.calls)
    return r


def events(heads, geo: tuple, carried, device) -> torch.Tensor:
    """[layers, rows, heads × dim] bool: the columns of the heads in `heads` ((L, h) pairs) at the rows where `carried` [rows] is true."""
    n_layers, n_heads, d = geo
    cols = torch.zeros(n_layers, n_heads, dtype=torch.bool)
    for L, h in heads:
        cols[L, h] = True
    return (cols.repeat_interleave(d, 1)[:, None, :] & carried.cpu()[None, :, None]).to(device)


def o_weights(m) -> dict:
    return {L: layer.self_attn.o_proj.weight for L, layer in enumerate(T.body(m))}


@torch.no_grad()
def head_sum(cap: HeadCapture, m, geo: tuple) -> dict:
    """Known answer 1 on one forward: ‖Σ_h W_o[:, h] z_h (+ bias) − out‖ / ‖out‖ in float64 over every layer stacked (a layer whose output
    is exactly zero gives no ratio of its own), and the largest |out − post_attention_layernorm's input|."""
    _, n_heads, d = geo
    diff, size, gap, bias = 0.0, 0.0, [], False
    for L, layer in enumerate(T.body(m)):
        w, b = layer.self_attn.o_proj.weight.double(), layer.self_attn.o_proj.bias
        bias |= b is not None
        s = sum(cap.z[L][:, h * d:(h + 1) * d].double() @ w[:, h * d:(h + 1) * d].T for h in range(n_heads)) + (0 if b is None else b.double())
        diff, size = diff + float(((s - cap.out[L].double()) ** 2).sum()), size + float((cap.out[L].double() ** 2).sum())
        gap.append(float((cap.out[L] - cap.norm_in[L]).abs().max()))
    assert size > 0, "no layer's attention wrote anything"
    return {"relative": (diff / size) ** 0.5, "norm_input_gap": max(gap), "bias": bias}


def grads_attn(lib, m, p) -> tuple:
    """tails_2's gradient pass (`host_grads`: padded to a multiple of 64, train(), autocast off), here at the attention's output projection:
    its input z_H and the gradient of the gold log-odds with respect to its output, per layer; with the log-odds as differentiated and as
    `_gold_logodds` reads the same logits."""
    x, mask, d = p
    C, g, B = x.shape[1], d["class"], lib.core.score.BOUNDARY
    total = lib.core.fit.next_multiple(C + 1)
    ids = torch.zeros((1, total), dtype=torch.long, device=x.device)
    ids[0, :C] = x[0]
    full = torch.zeros((1, total), dtype=torch.bool, device=x.device)
    full[0, :C] = mask[0]
    z, out = {}, {}

    def keep(L):
        def fn(_, args, o):
            z[L] = args[0][0].detach().clone()
            if o.requires_grad:
                o.retain_grad()
            else:
                o.requires_grad_(True)       # body layer 0: no parameter and nothing before it needs a gradient
            out[L] = o
            return o
        return fn
    flags, was = {n: q.requires_grad for n, q in m.named_parameters()}, m.training
    for q in m.parameters():
        q.requires_grad_(False)
    handles = [layer.self_attn.o_proj.register_forward_hook(keep(L)) for L, layer in enumerate(T.body(m))]
    try:
        m.train()
        with torch.autocast(device_type=x.device.type, enabled=False):
            r = m(ids, boundary_mask=full, use_cache=False).logits[0, C - 1].double()
            rest = torch.ones_like(r, dtype=torch.bool)
            rest[[g, g + B]] = False
            lo = torch.logsumexp(r[[g, g + B]], 0) - torch.logsumexp(r[rest], 0)
            lo.backward()
    finally:
        for h in handles:
            h.remove()
        m.train(was)
        for n, q in m.named_parameters():
            q.requires_grad_(flags[n])
    return z, {L: out[L].grad[0].detach() for L in out}, float(lo.detach()), lib._gold_logodds(r.detach(), g)


@torch.no_grad()
def head_scores(z_d: dict, z_h: dict, g: dict, w_d: dict, w_h: dict, geo: tuple) -> torch.Tensor:
    """[layers, heads]: Σ over rows of g(L, r) · (W_oD[:, h] z_D,h − W_oH[:, h] z_H,h), the first-order score of carrying head (L, h)."""
    _, n_heads, d = geo
    return torch.stack([((g[L] @ w_d[L]) * z_d[L] - (g[L] @ w_h[L]) * z_h[L]).view(-1, n_heads, d).sum((0, 2)) for L in sorted(z_d)])


def patch_spans(mask) -> list:
    """Byte spans [a, b) of a Bolmo parse's body rows: row 0 is BOS (0, 0); a boundary at id position e closes the patch of text bytes up to
    e − 1 (pointer_1's `bolmo_spans`, without requiring the last byte to close a patch: bytes after the last boundary are in no row)."""
    ends = mask[0].nonzero()[:, 0].tolist()
    assert ends[0] == 0, "BOS ends the first patch"
    return [(0, 0)] + list(zip(ends, ends[1:]))


def token_spans(ids: list, to_bytes: dict) -> list:
    """Byte spans of O's rows: BOS (0, 0), then each token's bytes."""
    out, at = [(0, 0)], 0
    for i in ids[1:]:
        out.append((at, at + len(to_bytes[i])))
        at += len(to_bytes[i])
    return out


def row_map(host: list, donor: list) -> dict:
    """Host row -> donor row with the same byte span."""
    where = {s: r for r, s in enumerate(donor)}
    return {r: where[s] for r, s in enumerate(host) if s in where}


def at_rows(z: dict, rows_h: int, mapping: dict) -> tuple:
    """The donor's per-layer z placed at the host's rows (zeros where unmatched) and the matched-row mask."""
    hr, dr = list(mapping), list(mapping.values())
    dev = z[0].device
    carried = torch.zeros(rows_h, dtype=torch.bool, device=dev)
    carried[hr] = True
    out = {}
    for L, v in z.items():
        out[L] = torch.zeros(rows_h, v.shape[1], device=dev, dtype=v.dtype)
        out[L][hr] = v[dr]
    return out, carried


def split(ids: list, task_of: dict, unit_of: dict) -> tuple:
    """Fit and test halves by unit (`word_or_sentence`: one word recurs across the character tasks, one sentence across the word tasks),
    never by item: the units in a seeded order, each with all its items into the half that holds fewer items of those items' tasks so far
    (ties: fewer items overall, then fit). Asserts that no unit sits in both halves."""
    units = sorted({unit_of[i] for i in ids})
    random.Random(f"{SEED}:heads:units").shuffle(units)
    half = {"fit": [], "test": []}
    for u in units:
        mine = sorted(i for i in ids if unit_of[i] == u)
        load = {h: (sum(task_of[j] == task_of[i] for j in v for i in mine), len(v)) for h, v in half.items()}
        half[min(("fit", "test"), key=lambda h: load[h])] += mine
    assert not units_across(half["fit"], half["test"], unit_of)
    return half["fit"], half["test"]


def units_across(a: list, b: list, unit_of: dict) -> set:
    """The units with items on both sides."""
    return {unit_of[i] for i in a} & {unit_of[i] for i in b}


def end_map(rows_host: int, rows_donor: int) -> dict:
    """Host row -> donor row aligned from the deciding (last) row backward, over the shorter run's rows."""
    return {rows_host - 1 - t: rows_donor - 1 - t for t in range(min(rows_host, rows_donor))}


def all_heads_gap(recs: list, total: int) -> float:
    """Known answer 7: the largest |readout − the all-heads readout| over the test items' sets that hold every head (top, bottom and each
    random series at k = total), the same set through the same code path, so exactly 0."""
    return max(max(abs(r["top"][total]["logodds"] - r["all"]), abs(r["bottom"][total]["logodds"] - r["all"]),
                   *(abs(v[total] - r["all"]) for v in r["random"].values())) for r in recs)


def head_reading(r0, ra, top: dict, rand16: list, idx) -> dict:
    """Part 1's frozen reading of a top-k curve (also part 2's): read only when the all-heads change over the host has its interval above 0;
    "a small set of heads carries it" when the top 16 reach at least 0.8 of the all-heads change and every random-16 readout interval lies
    below the top 16's; "spread" when the top 64 stay below 0.8; else "partly". Shares are ratios of means (`ratio`)."""
    change = T.ci(np.asarray(ra) - np.asarray(r0), idx)
    if not change["lo"] > 0:
        return {"reading": "not read: the all-heads change over the host has its interval at or below 0", "all_heads_change": change}
    share = {k: T.ratio(np.asarray(v) - np.asarray(r0), np.asarray(ra) - np.asarray(r0), idx)["share"] for k, v in top.items()}
    t16 = T.ci(top[SMALL_AT], idx)
    below = all(T.ci(v, idx)["hi"] < t16["lo"] for v in rand16)
    if share[SMALL_AT] >= CARRY and below:
        reading = "a small set of heads carries it"
    elif share[SPREAD_AT] < CARRY:
        reading = "spread"
    else:
        reading = "partly"
    return {"reading": reading, "all_heads_change": change, "share_16": share[SMALL_AT], "share_64": share[SPREAD_AT], "random_16_below": below}


def o_reading(f_change: dict, s_change: dict) -> str:
    """Part 2's frozen reading."""
    if f_change["lo"] > 0 and f_change["lo"] > s_change["hi"]:
        return "F's attention writes raise the token model"
    return "F's attention writes do not raise the token model"


def hypergeom_tail(n: int, k: int, total: int, observed: int) -> float:
    """P(overlap ≥ observed) of two random k-sets of `total` (the second drawn without regard to the first)."""
    return sum(math.comb(k, x) * math.comb(total - k, n - x) for x in range(observed, min(k, n) + 1)) / math.comb(total, n)


# ------------------------------------------------------------------------------------------------ the job
class Job:
    def __init__(self, a, out, lib, models: dict, otok, items: dict, rows: dict, tails: list, published: dict, o_stored: dict):
        self.a, self.out, self.lib, self.models, self.otok, self.items = a, out, lib, models, otok, items
        self.rows, self.published, self.o_stored = rows, published, o_stored
        self.tails = {(r["donor"], r["id"]): r for r in tails}
        self.lists = {d: [r["id"] for r in tails if r["donor"] == d] for d in DONORS}
        self.Z = lib.core.score
        self.geo = geometry(models["S"])
        assert geometry(models["O"]) == self.geo, (geometry(models["O"]), self.geo)
        self.heads = [(L, h) for L in range(self.geo[0]) for h in range(self.geo[1])]
        self.ks = [k for k in KS if k < len(self.heads)] + [len(self.heads)]
        self.perms = [random.Random(f"{SEED}:heads:random:{s}").sample(self.heads, len(self.heads)) for s in range(SEEDS)]
        self.parse, self.cap, self.host, self.donor, self.allh, self.gates, self.order = {}, {}, {}, {}, {}, {}, {}
        self.o_items, self.o_rows, self.o_inputs, self.passes, self.decodes = [], {}, {}, 0, 0

    def p(self, iid: str):
        """S's parse of the prompt plus gold[:j*], j* S's first wrong byte from its stored row (tails_2's `Job.p`)."""
        if iid not in self.parse:
            assert self.lib._s_wrong_known(self.items[iid]) is not None, f"{iid}: S's first wrong byte is not among the stored rows"
            d = self.lib._deciding(self.items[iid])
            assert d["deciding_rule"] == self.lib.RULE_S and d["wrong_class"] is not None, (iid, d)
            x, mask, _ = self.lib._decide(self.models["S"], self.items[iid], d["deciding_offset"])
            self.parse[iid] = (x, mask, d)
            self.passes += self.lib._PARSE["passes"]
        return self.parse[iid]

    def bolmo(self, name: str, iid: str, *hooks) -> dict:
        p = self.p(iid)                       # before any hook: S's parse runs S
        return read_with(lambda: T.read(self.lib, self.models[name], p), *hooks)

    def carry(self, host: str, iid: str, z_d: dict, w_d: dict, heads, carried=None) -> dict:
        """The host's read on the item with the donor's heads `heads` carried (part 1: every row)."""
        x = self.p(iid)[0]
        rows = int(self.p(iid)[1][0].sum())
        e = events(heads, self.geo, torch.ones(rows, dtype=torch.bool) if carried is None else carried, x.device)
        return self.bolmo(host, iid, HeadHybrid(self.models[host], z_d, w_d, e))

    # -------------------------------------------------------------------- items
    def o_known(self) -> None:
        """Known answer 5, first half: O's `token_decode` on O_KNOWN published items equals its stored rows byte for byte."""
        t0 = time.time()
        ids = sorted(self.o_stored)
        pick = ids[::max(1, len(ids) // O_KNOWN)][:O_KNOWN]
        differ = []
        for iid in pick:
            r = self.Z.token_decode(self.models["O"], self.otok, self.published[iid])
            s = self.o_stored[iid]
            assert (r["prompt"], r["gold"]) == (s["prompt"], s["gold"]), f"{iid}: the stored O row is of another item"
            if r["generated"] != s["generated"]:
                differ.append({"id": iid, "ours": r["generated"].decode("latin-1"), "stored": s["generated"].decode("latin-1")})
        self.decodes += len(pick)
        self.gates["5a O's stored token_decode rows reproduce"] = len(pick) == O_KNOWN and not differ
        self.out.save("o_known", {"items": len(pick), "differ": differ}, t0)

    def choose(self) -> None:
        t0 = time.time()
        task_of = {i: x["task"] for i, x in self.items.items()}
        unit_of = {i: x["word_or_sentence"] for i, x in self.items.items()}
        self.halves = {d: dict(zip(("fit", "test"), split(v, task_of, unit_of))) for d, v in self.lists.items()}
        order = sorted(i for i in self.items if task_of[i] in WORD_TASKS)
        random.Random(f"{SEED}:heads:O").shuffle(order)
        eligible = {i for i in order if self.rows["F"][i]["correct"]}

        why = {}

        def o_ok(i):
            r = self.Z.token_decode(self.models["O"], self.otok, self.items[i])
            self.decodes += 1
            self.o_rows[i] = {k: r[k] for k in ("id", "task", "generated", "gold", "stop", "first_error", "correct")}
            why[i] = "O right" if r["correct"] else "shared rows below half of O's" if self.o_input(i)["share"] < SHARED_MIN else "kept"
            return why[i] == "kept"
        self.o_items, o_dropped = T.choose(order, task_of, eligible, o_ok, self.a.n2)
        self.out.rows("o_rows", list(self.o_rows.values()))
        for d in DONORS:
            for iid in self.lists[d]:
                self.p(iid)
        self.out.save("items", {"part1": {d: {**self.halves[d], "n": len(self.lists[d])} for d in DONORS},
                                "part1_by_task": {d: {h: dict(collections.Counter(task_of[i] for i in v)) for h, v in self.halves[d].items()} for d in DONORS},
                                "part2": self.o_items, "part2_by_task": dict(collections.Counter(task_of[i] for i in self.o_items)),
                                "part2_eligible": len(eligible), "part2_dropped": dict(collections.Counter(why[i] for i in o_dropped)),
                                "part2_dropped_ids": {i: why[i] for i in o_dropped}, "o_decodes": len(self.o_rows),
                                "part1_units_across_halves": {d: sorted(units_across(v["fit"], v["test"], unit_of)) for d, v in self.halves.items()},
                                "parse_forwards": self.passes}, t0)

    def o_input(self, iid: str) -> dict:
        """Part 2's inputs on one item, kept: O's input (token_input at O's first wrong byte), the gold bytes before the target token
        (`start`), F's and S's own parses of the same text, the row maps from O's rows to theirs, and the one row set both donors are
        carried at: O's rows that match a row of F's parse and a row of S's (`shared`, its share of O's rows, whether O's deciding token
        is in it)."""
        if iid in self.o_inputs:
            return self.o_inputs[iid]
        it, r = self.items[iid], self.o_rows[iid]
        q = T.token_input(self.otok, self.Z, it, int(r["first_error"]))
        to_bytes = self.Z.token_byte_map(self.otok)
        start = len(b"".join(to_bytes[i] for i in q[0][1:])) - len(it["context"].encode())
        spans = token_spans(q[0], to_bytes)
        out = {"q": q, "start": start, "spans": spans}
        for name in ("F", "S"):
            x, mask, _ = self.lib._decide(self.models[name], it, start)
            self.passes += self.lib._PARSE["passes"]
            d = {"deciding_offset": start, "class": it["gold"].encode()[start] + self.Z.OFFSET}
            out[name] = {"p": (x, mask, d), "map": row_map(spans, patch_spans(mask))}
        shared = sorted(set(out["F"]["map"]) & set(out["S"]["map"]))
        out.update(shared=shared, share=len(shared) / len(spans), deciding_carried=len(spans) - 1 in shared)
        self.o_inputs[iid] = out
        return out

    def plan(self) -> None:
        """Forward, backward and decode counts as the code below runs them (part 2's own `_decide` passes taken as 3 per model and item),
        with minutes at the assumed seconds."""
        nf, nt = (sum(len(self.halves[d][h]) for d in DONORS) for h in ("fit", "test"))
        k, n2, nk = self.a.a_items, len(self.o_items), len(self.ks)
        n1 = sum(len(v) for v in self.lists.values())
        count = {"items": {"forwards": self.passes, "backwards": 0, "decodes": self.decodes},
                 "A": {"forwards": 4 * k + 3 * n1 + len(DONORS) * 5 * k + 2 * k, "backwards": 2 * k, "decodes": 0},
                 "part1": {"forwards": nf * SINGLE + nt * (nk * (2 + SEEDS) + 1), "backwards": nf, "decodes": 0},
                 "part2": {"forwards": n2 * (5 + nk * (1 + SEEDS) + 1 + 6), "backwards": 0, "decodes": 0}}
        fw, bw, dc = (sum(c[key] for c in count.values()) for key in ("forwards", "backwards", "decodes"))
        assumed = {"forward_s": 0.1, "backward_s": 0.3, "decode_s": 0.3}
        self.out.save("plan", {"count": count, "forwards": fw, "backwards": bw, "decodes": dc, "assumed": assumed,
                               "minutes_assumed": round((fw * 0.1 + bw * 0.3 + dc * 0.3) / 60, 1)}, time.time())

    # -------------------------------------------------------------------- known answers
    def part_a(self) -> bool:
        t0 = time.time()
        k, S = self.a.a_items, self.models["S"]
        self.gates["0 items for the checks"] = all(len(self.lists[d]) >= k for d in DONORS) and len(self.o_items) >= k
        if not self.gates["0 items for the checks"]:
            self.out.save("part_a", {"gates": self.gates, "pass": False}, t0)
            return False
        a1, a2, a3, a4, a5, a6 = {}, {}, {}, {}, {}, {}
        heads = {d: self.lists[d][:k] for d in DONORS}
        o_heads = self.o_items[:k]
        for name in ("S", "F", "S+P0"):
            for iid in heads["F"]:
                cap = HeadCapture(self.models[name])
                self.bolmo(name, iid, cap)
                a1[f"{name}:{iid}"] = head_sum(cap, self.models[name], self.geo)
        for iid in o_heads:
            cap = HeadCapture(self.models["O"])
            q = self.o_input(iid)["q"]
            read_with(lambda: T.read_token(self.models["O"], q), cap)
            a1[f"O:{iid}"] = head_sum(cap, self.models["O"], self.geo)
        self.gates["1 head writes sum to the attention output, which is the norm's input"] = all(
            v["relative"] < TOL_SUM and v["norm_input_gap"] == 0.0 for v in a1.values())
        for d in DONORS:
            for iid in self.lists[d]:
                cap = HeadCapture(self.models[d])
                rd = self.donor[(d, iid)] = self.bolmo(d, iid, cap)
                self.cap[(d, iid)] = cap.z
                if iid not in self.host:
                    self.host[iid] = self.bolmo("S", iid)
                r0 = self.host[iid]
                ra = self.allh[(d, iid)] = self.carry("S", iid, cap.z, o_weights(self.models[d]), self.heads)
                st = self.tails[(d, iid)]
                a4[f"{d}:{iid}"] = {"all_heads": abs(ra["logodds"] - st["readout_attn"]), "host": abs(r0["logodds"] - st["readout_host"]),
                                    "donor": abs(rd["logodds"] - st["readout_donor"])}
            self.out.save("part_a_progress", {"donor": d, "items": len(self.lists[d])}, t0)
        self.gates["4 all heads, host and donor reproduce tails_2"] = all(max(v.values()) < TOL_REPRO for v in a4.values())
        for d in DONORS:
            for iid in heads[d]:
                r0 = self.host[iid]["logodds"]
                none = self.carry("S", iid, self.cap[(d, iid)], o_weights(self.models[d]), [])
                capS = HeadCapture(S)
                self.bolmo("S", iid, capS)
                same = self.carry("S", iid, capS.z, o_weights(S), self.heads)
                cap = T.Capture(self.models[d])
                self.bolmo(d, iid, cap)
                w_mlp = {L: layer.mlp.down_proj.weight for L, layer in enumerate(T.body(self.models[d]))}
                no_mlp = torch.zeros(self.geo[0], *cap.a[0].shape, dtype=torch.bool, device=cap.a[0].device)
                direct = self.bolmo("S", iid, T.Hybrid(S, cap.a, w_mlp, no_mlp, cap.attn))      # tails_2's "attention outputs alone"
                a2[f"{d}:{iid}"] = {"empty": abs(none["logodds"] - r0), "host_into_host": abs(same["logodds"] - r0)}
                a3[f"{d}:{iid}"] = abs(self.allh[(d, iid)]["logodds"] - direct["logodds"])
        self.gates["2 empty set and the host's own heads leave the host exactly"] = all(v["empty"] == 0.0 and v["host_into_host"] == 0.0 for v in a2.values())
        self.gates["3 all heads equal the attention output written in"] = all(v < TOL_PATHS for v in a3.values())
        O = self.models["O"]
        for iid in o_heads:
            inp = self.o_input(iid)
            cap = HeadCapture(O)
            r0 = read_with(lambda: T.read_token(O, inp["q"]), cap)
            rows = len(inp["q"][0])
            z, carried = at_rows(cap.z, rows, row_map(inp["spans"], inp["spans"]))
            r = read_with(lambda: T.read_token(O, inp["q"]), HeadHybrid(O, z, o_weights(O), events(self.heads, self.geo, carried, z[0].device)))
            a5[iid] = {"gap": abs(r["logodds"] - r0["logodds"]), "matched_share": float(carried.float().mean())}
        self.gates["5b O's heads into O at matched rows leave O exactly"] = all(v["gap"] == 0.0 and v["matched_share"] == 1.0 for v in a5.values())
        for iid in sorted(set(heads["F"]) | set(heads["S+P0"])):
            a6[iid] = abs(grads_attn(self.lib, S, self.p(iid))[2] - self.host[iid]["logodds"])
        self.gates["6 the gradient pass reads S's clean log-odds within 1e-3"] = all(v < TOL_GRAD for v in a6.values())
        summary = lambda v: {"n": len(v), "median": float(np.median(v)), "max": float(max(v))}     # noqa: E731
        self.out.save("part_a", {"gates": self.gates, "tolerances": {"sum": TOL_SUM, "paths": TOL_PATHS, "reproduce": TOL_REPRO, "grad": TOL_GRAD},
                                 "1_head_sum": a1, "2_exact": a2, "3_paths": a3, "3_summary": summary(list(a3.values())), "4_reproduce": a4,
                                 "4_summary": summary([max(v.values()) for v in a4.values()]), "5b_O_into_O": a5, "6_grad_gap": a6,
                                 "memory": T.memory(), "pass": all(self.gates.values())}, t0)
        return all(self.gates.values())

    # -------------------------------------------------------------------- part 1
    def part_1(self, d: str) -> None:
        t0 = time.time()
        S, w_d, w_h = self.models["S"], o_weights(self.models[d]), o_weights(self.models["S"])
        fit, test = self.halves[d]["fit"], self.halves[d]["test"]
        scores = []
        for iid in fit:
            z_h, g, _, _ = grads_attn(self.lib, S, self.p(iid))
            scores.append(head_scores(self.cap[(d, iid)], z_h, g, w_d, w_h, self.geo).cpu())
        mean_score = torch.stack(scores).mean(0)
        order = sorted(self.heads, key=lambda lh: (-float(mean_score[lh]), lh))
        self.order[d] = order
        single = {lh: [] for lh in order[:SINGLE]}
        for iid in fit:
            r0 = self.host[iid]["logodds"]
            for lh in single:
                single[lh].append(self.carry("S", iid, self.cap[(d, iid)], w_d, [lh])["logodds"] - r0)
        self.out.save(f"part1_{d}_fit", {"fit_items": len(fit), "order": order, "mean_score": mean_score.tolist()}, t0)
        recs = []
        for n, iid in enumerate(test):
            z = self.cap[(d, iid)]
            rec = {"id": iid, "task": self.items[iid]["task"], "host": self.host[iid]["logodds"], "donor": self.donor[(d, iid)]["logodds"],
                   "all": self.allh[(d, iid)]["logodds"], "gold": self.p(iid)[2]["class"], "top": {}, "bottom": {}, "random": {}}
            for name, sets in (("top", lambda k: order[:k]), ("bottom", lambda k: order[-k:])):
                for k in self.ks:
                    r = self.carry("S", iid, z, w_d, sets(k))
                    rec[name][k] = {"logodds": r["logodds"], "pick_gold": r["pick"] == rec["gold"], "flips": r["flips"]}
            for s, perm in enumerate(self.perms):
                rec["random"][s] = {k: self.carry("S", iid, z, w_d, perm[:k])["logodds"] for k in self.ks}
            others = sorted(j for j in self.lists[d] if j != iid and self.items[j]["task"] == rec["task"])
            if others:
                j = random.Random(f"{SEED}:heads:other:{d}:{iid}").choice(others)
                rows_h, rows_d = int(self.p(iid)[1][0].sum()), int(self.p(j)[1][0].sum())
                zj, carried = at_rows(self.cap[(d, j)], rows_h, end_map(rows_h, rows_d))
                rec["other_item"] = {"id": j, "rows_carried": int(carried.sum()), "rows": rows_h,
                                     "logodds": self.carry("S", iid, zj, w_d, order[:LIST], carried)["logodds"]}
            recs.append(rec)
            with (self.out.path / "part1_items.jsonl").open("a") as f:
                f.write(json.dumps({"donor": d, **rec}) + "\n")
            self.out.save(f"part1_{d}_progress", {"test_done": n + 1, "of": len(test)}, t0)
        idx = T.draws(len(recs))
        col = lambda key: np.array([r[key] for r in recs])     # noqa: E731
        r0, rd, ra = col("host"), col("donor"), col("all")
        top = {k: np.array([r["top"][k]["logodds"] for r in recs]) for k in self.ks}
        rand = {s: {k: np.array([r["random"][s][k] for r in recs]) for k in self.ks} for s in range(SEEDS)}
        bottom = {k: np.array([r["bottom"][k]["logodds"] for r in recs]) for k in self.ks}
        share_all = {k: T.ratio(v - r0, ra - r0, idx) for k, v in top.items()}
        out = {"test_items": len(recs), "host": T.ci(r0, idx), "donor": T.ci(rd, idx), "all_heads": T.ci(ra, idx),
               "donor_advantage": T.ci(rd - r0, idx), "all_heads_change": T.ci(ra - r0, idx),
               "all_heads_share_of_advantage": T.ratio(ra - r0, rd - r0, idx),
               "top": {k: {"readout": T.ci(top[k], idx), "share_of_all_heads": share_all[k], "share_of_advantage": T.ratio(top[k] - r0, rd - r0, idx),
                           "pick_gold": T.ci([r["top"][k]["pick_gold"] for r in recs], idx),
                           "any_flip": T.ci([r["top"][k]["flips"] > 0 for r in recs], idx)} for k in self.ks},
               "random": {s: {k: T.ci(rand[s][k], idx) for k in self.ks} for s in range(SEEDS)},
               "bottom": {k: {"readout": T.ci(bottom[k], idx), "share_of_all_heads": T.ratio(bottom[k] - r0, ra - r0, idx)} for k in self.ks},
               "smallest_k": {str(lvl): next((k for k in self.ks if share_all[k] is not None and share_all[k]["share"] >= lvl), None) for lvl in LEVELS},
               "top16": [{"layer": L, "head": h, "fit_score": float(mean_score[L, h]), "single_carry": T.ci(single[(L, h)], T.draws(len(fit)))}
                         for L, h in order[:LIST]],
               "single_carry_top32": {f"{L}:{h}": T.ci(v, T.draws(len(fit))) for (L, h), v in single.items()}}
        out["reading"] = head_reading(r0, ra, top, [rand[s][SMALL_AT] for s in range(SEEDS)], idx)
        with_other = [r for r in recs if "other_item" in r]
        if with_other:
            o_idx, oh, oa = T.draws(len(with_other)), np.array([r["host"] for r in with_other]), np.array([r["all"] for r in with_other])
            ov, ot = np.array([r["other_item"]["logodds"] for r in with_other]), np.array([r["top"][LIST]["logodds"] for r in with_other])
            out["top16_another_item"] = {"label": "another item, rows aligned from the end", "items": len(with_other),
                                         "readout": T.ci(ov, o_idx), "top16_same_items": T.ci(ot, o_idx), "host_same_items": T.ci(oh, o_idx),
                                         "share_of_all_heads": T.ratio(ov - oh, oa - oh, o_idx), "top16_share_same_items": T.ratio(ot - oh, oa - oh, o_idx),
                                         "rows_carried_share": T.ci([r["other_item"]["rows_carried"] / r["other_item"]["rows"] for r in with_other], o_idx),
                                         "note": "the fixed top 16 heads carried from the donor's run on another item of the same task; no reading "
                                                 "depends on it"}
        out["items_without_another"] = len(recs) - len(with_other)
        gap = all_heads_gap(recs, len(self.heads))
        self.gates["7 every head set holding all heads equals all heads exactly"] = self.gates.get("7 every head set holding all heads equals all heads exactly", True) and gap == 0.0
        out["7_all_heads_gap"] = gap
        self.out.save(f"part1_{d}", out, t0)

    # -------------------------------------------------------------------- part 2
    def part_2(self) -> None:
        t0 = time.time()
        O, F, S = self.models["O"], self.models["F"], self.models["S"]
        w_f, w_s, w_o = o_weights(F), o_weights(S), o_weights(O)
        order, recs = self.order["F"], []
        for n, iid in enumerate(self.o_items):
            inp = self.o_input(iid)
            q, rows = inp["q"], len(inp["q"][0])
            caps = {}
            for name in ("F", "S"):
                caps[name] = HeadCapture(self.models[name])
                read_with(lambda: T.read(self.lib, self.models[name], inp[name]["p"]), caps[name])
            r0 = T.read_token(O, q)

            def carry(name, heads):
                z, carried = at_rows(caps[name].z, rows, {r: inp[name]["map"][r] for r in inp["shared"]})
                r = read_with(lambda: T.read_token(O, q), HeadHybrid(O, z, w_f if name == "F" else w_s, events(heads, self.geo, carried, z[0].device)))
                return {"logodds": r["logodds"], "pick_gold": r["pick"] == q[1]}
            rec = {"id": iid, "task": self.items[iid]["task"], "o_first_error": int(self.o_rows[iid]["first_error"]), "start": inp["start"],
                   "target": q[1], "rows": rows, "matched_F": len(inp["F"]["map"]) / rows, "matched_S": len(inp["S"]["map"]) / rows,
                   "shared_rows": inp["shared"], "shared_share": inp["share"], "deciding_carried": inp["deciding_carried"],
                   "host": r0["logodds"], "host_pick_gold": r0["pick"] == q[1], "all_F": carry("F", self.heads), "all_S": carry("S", self.heads),
                   "top": {k: carry("F", order[:k]) for k in self.ks},
                   "random": {s: {k: carry("F", perm[:k])["logodds"] for k in self.ks} for s, perm in enumerate(self.perms)}}
            recs.append(rec)
            with (self.out.path / "part2_items.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.out.save("part2_progress", {"done": n + 1, "of": len(self.o_items)}, t0)
        self.part2_recs = recs

    def o_p0(self, o_p0_state) -> None:
        """O + P0 alone on part 2's items: the patch loaded into O's own object after every O read is done."""
        t0 = time.time()
        M = self.lib.core.models
        M.load_state(self.models["O"], o_p0_state)
        for rec in self.part2_recs:
            r = T.read_token(self.models["O"], self.o_input(rec["id"])["q"])
            rec["o_p0"] = {"logodds": r["logodds"], "pick_gold": r["pick"] == rec["target"]}
        recs = self.part2_recs
        carried = [r for r in recs if r["deciding_carried"]]
        out = {"all_items": self.o_summary(recs), "deciding_token_carried": self.o_summary(carried) if carried else {"items": 0},
               "items": len(recs), "items_deciding_carried": len(carried),
               "rows": "both donors are carried at one row set per item: O's rows matching a row of F's parse and a row of S's; items where "
                       f"it holds fewer than {SHARED_MIN} of O's rows were dropped (`items.part2_dropped`)",
               "norm_gains": "the correction is before O's post_attention_layernorm, so the donor's norm gains are not carried",
               "conditions_on": "BOS, the prompt's tokens and the gold's own tokens before the token holding O's first wrong byte; the target "
                                "is that token, so O may condition on fewer gold bytes than Bolmo's read and predicts a multi-byte token"}
        out["reading"], out["reading_deciding_carried"] = out["all_items"]["reading"], out["deciding_token_carried"].get("reading")
        with (self.out.path / "part2_items.jsonl").open("w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        self.out.save("part2", out, t0)

    def o_summary(self, recs: list) -> dict:
        """Part 2's table on a set of items: absolute readouts and changes over O with intervals, picks, shares, both readings."""
        idx = T.draws(len(recs))
        col = lambda f: np.array([f(r) for r in recs], dtype=float)     # noqa: E731
        r0, ra = col(lambda r: r["host"]), col(lambda r: r["all_F"]["logodds"])
        ch = {name: T.ci(col(f) - r0, idx) for name, f in (("all_F", lambda r: r["all_F"]["logodds"]), ("all_S", lambda r: r["all_S"]["logodds"]),
                                                            ("O+P0", lambda r: r["o_p0"]["logodds"]))}
        top = {k: col(lambda r, k=k: r["top"][k]["logodds"]) for k in self.ks}
        rand16 = [col(lambda r, s=s: r["random"][s][SMALL_AT]) for s in range(SEEDS)]
        return {"items": len(recs), "host": T.ci(r0, idx), "change": ch,
                "readout": {"all_F": T.ci(ra, idx), "all_S": T.ci(col(lambda r: r["all_S"]["logodds"]), idx), "O+P0": T.ci(col(lambda r: r["o_p0"]["logodds"]), idx)},
                "pick_gold": {"host": T.ci(col(lambda r: r["host_pick_gold"]), idx), "all_F": T.ci(col(lambda r: r["all_F"]["pick_gold"]), idx),
                              "all_S": T.ci(col(lambda r: r["all_S"]["pick_gold"]), idx), "O+P0": T.ci(col(lambda r: r["o_p0"]["pick_gold"]), idx)},
                "rows": {"shared": T.ci(col(lambda r: r["shared_share"]), idx), "F": T.ci(col(lambda r: r["matched_F"]), idx),
                         "S": T.ci(col(lambda r: r["matched_S"]), idx), "deciding_carried": T.ci(col(lambda r: r["deciding_carried"]), idx)},
                "top": {k: {"readout": T.ci(v, idx), "share_of_all_heads": T.ratio(v - r0, ra - r0, idx),
                            "pick_gold": T.ci(col(lambda r, k=k: r["top"][k]["pick_gold"]), idx)} for k, v in top.items()},
                "random": {s: {k: T.ci(col(lambda r, s=s, k=k: r["random"][s][k]), idx) for k in self.ks} for s in range(SEEDS)},
                "reading": o_reading(ch["all_F"], ch["all_S"]), "top_k_reading": head_reading(r0, ra, top, rand16, idx)}

    def overlap(self) -> None:
        a, b = set(self.order["F"][:LIST]), set(self.order["S+P0"][:LIST])
        n = len(a & b)
        self.out.save("overlap_top16", {"shared": sorted(a & b), "observed": n, "expected": LIST * LIST / len(self.heads),
                                        "p_at_least_observed": hypergeom_tail(LIST, LIST, len(self.heads), n)}, time.time())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/heads")
    ap.add_argument("--dev", required=True, help="the dev items, S3 or local")
    ap.add_argument("--published", required=True, help="the published items (O's known answer), S3 or local")
    ap.add_argument("--rows-s", required=True, help="S's stored decode rows on dev")
    ap.add_argument("--rows-f", required=True, help="F's stored decode rows on dev")
    ap.add_argument("--rows-o", required=True, help="O's stored token_decode rows on the published items")
    ap.add_argument("--tails", required=True, help="tails_2's partC_items.jsonl (its items and per-item readouts)")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, <run out>/commits/<n>/")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--a-items", type=int, default=3, help="items per donor (and part 2) for the known answers; at least 3")
    ap.add_argument("--n2", type=int, default=48, help="part 2's items")
    a = ap.parse_args()
    assert a.a_items >= 3
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    import pandas as pd
    from infra.aws_pg.jobs.bytegraft_look2 import Out, check_body, fetch_patch, read_bytes, run_out
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "heads")
    out.m["job"] = "heads"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    I, M = lib.core.items, lib.core.models
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    (work / "published.jsonl").write_bytes(read_bytes(a.published))
    items = {x["id"]: x for x in I.load_set(work / "dev.jsonl")}
    published = {x["id"]: x for x in I.load_set(work / "published.jsonl")}
    parquet = lambda src: {r["id"]: r for r in pd.read_parquet(io.BytesIO(read_bytes(src))).to_dict("records")}     # noqa: E731
    rows = {"S": parquet(a.rows_s), "F": parquet(a.rows_f)}
    for k, v in rows.items():
        assert set(v) == set(items) and all(bytes(r["prompt"]) == items[i]["context"].encode() and bytes(r["gold"]) == items[i]["gold"].encode()
                                            for i, r in v.items()), f"{k}'s stored rows are not the dev items"
    o_stored = {i: {"prompt": bytes(r["prompt"]), "gold": bytes(r["gold"]), "generated": bytes(r["generated"])} for i, r in parquet(a.rows_o).items()}
    tails = [json.loads(x) for x in read_bytes(a.tails).decode().splitlines() if x.strip()]
    assert all(r["id"] in items for r in tails), "tails_2's items are not dev items"
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"

    t0 = time.time()
    s = lib.model("S")
    lib.tokenizer(s)
    f, o = lib.model("F"), lib.model("O")
    otok = M.tokenizer_for("token_1b", o)
    s_state, o_state = lib.state("S"), lib.state("O")
    body = lambda st: M.state_root({k: v for k, v in st.items() if M.BODY_KEY.match(k)})     # noqa: E731
    assert body(s_state) == body(o_state), "S's body differs from O's, so P0 written for S does not apply to O as it is"
    p0 = fetch_patch(a.p0, work / "p0", M)
    n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
    assert check_body(o_state, p0, M) == n_p0
    applied = M.apply(s_state, p0)
    roots = {"applied": M.state_root(applied), "commit": T.commit_root(a.p0, read_bytes, run_out)}
    sp = M.load("stage1_1b", device=lib.cfg["device"])
    M.load_state(sp, applied)
    del applied
    roots["loaded"] = M.state_root(M.state_of(sp))
    o_p0_state = M.apply(o_state, p0)
    known = lib.known_s_rows(list(rows["S"].values()))
    models = {"S": s, "F": f, "S+P0": sp, "O": o}
    dtypes = {k: sorted({str(q.dtype) for q in m.parameters()}) for k, m in models.items()}
    assert all(v == ["torch.float32"] for v in dtypes.values()), dtypes
    out.save("models", {"p0": a.p0, "p0_N": n_p0, "S+P0_roots": roots, "roots_equal": len(set(roots.values())) == 1, "dtypes": dtypes,
                        "geometry": geometry(s), "S_rows_recorded": known, "body_S_equals_O": True, "memory": T.memory()}, t0)
    if len(set(roots.values())) != 1:
        out.m["status"] = "stopped: S + P0's state root differs from the commit's recorded root"
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    job = Job(a, out, lib, models, otok, items, rows, tails, published, o_stored)
    job.o_known()
    job.choose()
    job.plan()
    if not (job.gates["5a O's stored token_decode rows reproduce"] and job.part_a()):
        out.m["status"] = "stopped: known answers " + ", ".join(k for k, v in job.gates.items() if not v)
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    for d in DONORS:
        job.part_1(d)
    out.save("all_heads_gate", {"gates": job.gates, "gaps": {d: out.m["steps"][f"part1_{d}"]["7_all_heads_gap"] for d in DONORS}}, time.time())
    if not all(job.gates.values()):
        out.m["status"] = "stopped: known answer 7, a head set holding every head differs from all heads"
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    job.overlap()
    job.part_2()
    job.o_p0(o_p0_state)
    out.m["status"] = "ok"
    p2 = out.m["steps"]["part2"]
    out.save("summary", {**{d: out.m["steps"][f"part1_{d}"]["reading"] for d in DONORS}, "part2": p2["reading"],
                         "part2_deciding_carried": p2["reading_deciding_carried"], "part2_top_k": p2["all_items"]["top_k_reading"]["reading"],
                         "memory": T.memory()}, time.time())
    print("BYTEGRAFT_HEADS_OK", flush=True)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
