"""BYTEGRAFT `tails_1` (GRAFT.md ways 7 and 8, first steps item 5; LIT_surgery.md §4a): how many neuron events must cross from a donor
into the host S, at S's first wrong byte, for S to gain the donor's skill, and whether F and the LoRA patch P0 cross at the same
neurons; beside it the paper's sparsity read (part B), once, on S, F and O. No training, no LLM. Reviewer notes: NOTES_tails.md; review
of 16c16fb88: review_2026-11-10_tails.md (every W, C and N item is answered here).

The step's three lines (MISSION.md).
1. Conventional version: repeat the paper's sparsity table on our models.
2. Doing it: part B only, once, because we use the paper's unit (the neuron's strong activations) on dense models with the RMSNorm after
   the MLP, which the paper did not test.
3. Intention: the number of neuron events that must cross from a donor network to a host of the same lineage for the host to gain a
   skill, and whether F and P0 cross at the same neurons. The paper shows one model is sparse; it does not show that the difference
   between two is. Surprise: a few hundred distinct neurons carry most of F's advantage; then agents describe those units and the same
   set is tried from F into the token model. If it takes thousands, the crossing unit is a direction across many neurons and
   connectors stay directions.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_tails --type g6e.2xlarge,g6e.4xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/tails/tails_2 --args " --out /work/out \\
      --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl \\
      --rows-s s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet \\
      --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet \\
      --rows-p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"

Definitions.
- Neuron event (L, r, n): neuron n's write a_n · W_down[:, n] into the MLP's output before its norm, at body layer L and body row r. The
  MLP is down_proj(SiLU(gate_proj(h)) * up_proj(h)) on the raw residual h, and the layer adds post_feedforward_layernorm of its output
  (`modeling_bolmo.py:298-300, 349-353`; OLMo-2 the same, `modeling_olmo2.py:212-214, 254-257`), so the down projection's input is a
  and its output is the MLP's output before the norm. The attention sublayer's output before its norm is `post_attention_layernorm`'s
  input (`modeling_bolmo.py:336-346`, reordered_norm).
- Readout: phase 1's (`bytegraft_reads_script.json`, `components_1`): at S's first wrong answer byte j* (S's stored `decode` rows,
  `known_s_rows`), the folded gold log-odds `bytegraft_lib._gold_logodds` of one `_forward` on the prompt plus gold[:j*] under S's parse
  of it (`_decide` on S). The deciding row is the body row that byte reads, the last row of that forward, so "every row up to and
  including the deciding row" is every body row of it. Every read also counts the boundary bits at C-1 ... C+j*-1 that its own logits
  would choose against the mask (`flips`).
- Items: dev items the donor answers and S does not (stored rows), round robin over tasks in a seeded order, up to --n-items per donor;
  S + P0's order takes F's chosen items first within each task. An item enters only when the donor's own parse (`_decide` on the
  donor) equals S's; dropped items are listed with task, length and the first position where the masks differ.
- Hybrid run of host S with event set E from donor D (`Hybrid`): D's clean run on the item is stored; S runs with each down projection's
  output replaced by out + (a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ, a_H the input of that call in the hybrid run; the norm then runs on the
  result. With `attn_d` the donor's attention outputs also replace S's before post_attention_layernorm.

Parts.
  A  known answers, first; a failure saves and exits non-zero. (0) Every donor has --a-items items (at least 3). (1) Per-neuron writes
     sum to the down projection's output (relative 1e-5, float64), each model, --a-items items. (2) The empty set leaves S. (3) F's every
     event into F leaves F. (4) Every event equals the donor's MLP outputs written in (TOL_PATHS). (5) The clean picks agree with the
     stored rows on every chosen item. (6) Part B's hooks with nothing zeroed leave the readout, norm free and held. (7) For S + P0, whose
     encoder and decoder are S's, every MLP event plus its attention outputs give S + P0's readout, on every chosen item (TOL_PATHS).
     (9) Every clean read chooses its parse's own boundary bits. Tolerance 1e-4 unless stated. (8) The gradient pass reads S's clean
     log-odds within 1e-3 on part A's items; a failure stops the job after part B, before part C.
  B  within one model (S, F, O; F's items): at every layer and row keep the int(0.08 · 8192) = 655 strongest activations by |a|; controls:
     a random 655 kept; the 655 strongest zeroed. Each with post_feedforward_layernorm free and held at this run's own unzeroed scale at
     that layer and row. Reads: KL(clean ‖ ablated) in nats (Bolmo: folded 260 bytes; O: next token) and the gold log-odds, every read
     reported, non-finite ones counted. Frozen rule per model: CAVEATS and `kl_rule`.
  C  host S, donors F and S + P0. Scores from one backward pass of S's clean run: g(L, r) · (a_D,n W_D[:, n] − a_H,n W_H[:, n]). The top
     M by score added, M in --ms and every event; the size of the write difference; M random events. Background: every MLP event plus
     the donor's attention outputs, the attention outputs alone, and for F both sublayers' post-norm outputs (`Post`). Headline: shares of the donor's advantage (rd − r0), printed with
     the count only under the frozen rule (MIN_CEILING); per-item smallest M, median with interval; distinct neurons per M; overlap and
     recurrence against support-matched expectations and a mismatched-item control.
"""
from __future__ import annotations

import argparse
import collections
import io
import itertools
import json
import pathlib
import random
import resource
import sys
import time

import numpy as np
import torch

SEED = 20261105
MS = "1,4,16,64,256,1024,4096,16384,65536"               # events added; then every event ("all")
RANKINGS = ("score", "size", "random")
KEEP_SHARE = 0.08                                        # part B: int(0.08 * 8192) = 655 of 8,192, the paper's 320 of 4,096
CONDITIONS = ("top", "random", "zero_top")
DONORS = ("F", "S+P0")
PART_B = ("S", "F", "O")
TOL, TOL_SUM, TOL_GRAD, TOP, RECUR, DRAWS, LEVELS = 1e-4, 1e-5, 1e-3, 256, 100, 2000, (0.5, 0.8, 0.9)
# Gates 4 and 7 compare two orders of computing the same float32 sum (8,192 writes, 16 layers): the hybrid's out + a_D W_Dᵀ − a_H W_Hᵀ
# against the donor's stored output. tails_1 (7a116b1e7, results/bytegraft/tails/tails_1, steps.part_a) measured gate 4 on 6 reads:
# median 1.4e-5, max 1.5e-4; gate 7 on 48: median 8.8e-6, max 2.2e-4; the same-path gates 2, 3 and 6 read exactly 0. TOL_PATHS is
# about five times the largest gap seen and a hundred times below the smallest effect the job reads.
TOL_PATHS = 1e-3
MIN_CEILING = 0.25          # frozen: the count is printed only when ra − r0 has its interval above 0 and ra − r0 ≥ 0.25 (rd − r0)
KL_KEEPS = 0.5              # frozen: "keep the distribution" needs top's KL interval below random's and its median below 0.5 nats
TOO_LITTLE = "the MLP events carry too little of the donor's advantage to count"
CAVEATS = ("S and F keep their byte path around the body (the decoder adds the encoder's state at every byte, modeling_bolmo.py:864, "
           "890); O has none", "Bolmo's KL is over 260 folded bytes, O's over the full token vocabulary",
           "one position per item, on items S gets wrong and F gets right, not text in general",
           "O's read targets the gold token that holds byte j*; when it starts before j*, O conditions on fewer gold bytes than Bolmo and "
           "predicts a multi-byte token")


def body(m):
    """The body layers: `model.layers` on Bolmo (`modeling_bolmo.py:974-976`) and on OLMo-2 (`modeling_olmo2.py:323`)."""
    return m.model.layers


def mean(xs: list) -> float:
    return sum(xs) / len(xs)


class Hooks:
    """Hooks on body modules for the length of a `with`; `calls` counts them, `per_layer` calls are due per body layer per forward."""
    per_layer = 1

    def __init__(self, m):
        self.m, self.handles, self.calls = m, [], 0

    def __enter__(self):
        for L, layer in enumerate(body(self.m)):
            self.install(L, layer)
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


class Capture(Hooks):
    """One forward's down-projection input a [rows, I] and output [rows, H] (the MLP's output before its norm), the attention output
    before post_attention_layernorm [rows, H], and both norms' outputs (`post`: {"attn", "mlp"}), at every body layer."""

    def __init__(self, m):
        super().__init__(m)
        self.a, self.out, self.attn, self.post = {}, {}, {}, {"attn": {}, "mlp": {}}

    def install(self, L, layer):
        def keep(_, args, out):
            assert L not in self.a, f"body layer {L} ran twice in one forward"
            self.calls += 1
            self.a[L], self.out[L] = args[0][0].detach().clone(), out[0].detach().clone()

        def keep_attn(_, args, out):
            self.attn[L], self.post["attn"][L] = args[0][0].detach().clone(), out[0].detach().clone()

        def keep_mlp(_, args, out):
            self.post["mlp"][L] = out[0].detach().clone()
        self.handles += [layer.mlp.down_proj.register_forward_hook(keep), layer.post_attention_layernorm.register_forward_hook(keep_attn),
                         layer.post_feedforward_layernorm.register_forward_hook(keep_mlp)]


class Hybrid(Hooks):
    """The hybrid run (module docstring): each down projection's output becomes out + (a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ, a_H the input of
    this call, a_D [rows, I] the donor's stored clean run, W_D its down matrix, E_L [rows, I] bool; post_feedforward_layernorm then runs
    on the result as the layer's own code does. With `attn_d`, post_attention_layernorm's input, the attention output (reordered_norm,
    `modeling_bolmo.py:333-346`), is the donor's stored one at every row."""

    def __init__(self, m, a_d: dict, w_d: dict, events, attn_d=None):
        super().__init__(m)
        self.a_d, self.w_d, self.events, self.attn_d = a_d, w_d, events, attn_d
        self.per_layer = 1 if attn_d is None else 2

    def fix(self, L, a_h, w_h):
        e = self.events[L].to(a_h.dtype)
        return (self.a_d[L] * e) @ self.w_d[L].T - (a_h * e) @ w_h.T

    def install(self, L, layer):
        def put(mod, args, out):
            a = args[0][0]
            assert a.shape == self.events[L].shape == self.a_d[L].shape, (L, a.shape, self.events[L].shape, self.a_d[L].shape)
            self.calls += 1
            return out + self.fix(L, a, mod.weight)[None]
        self.handles.append(layer.mlp.down_proj.register_forward_hook(put))
        if self.attn_d is not None:
            assert layer.block_type == "reordered_norm", "post_attention_layernorm takes the attention output only in reordered_norm"

            def attn(_, args):
                assert args[0].shape[1:] == self.attn_d[L].shape, (L, args[0].shape, self.attn_d[L].shape)
                self.calls += 1
                return (self.attn_d[L][None].clone(),) + tuple(args[1:])
            self.handles.append(layer.post_attention_layernorm.register_forward_pre_hook(attn))


class Post(Hooks):
    """Read (iv): both sublayers' outputs after their norms (post_attention_layernorm's and post_feedforward_layernorm's outputs, what the
    residual adds, `modeling_bolmo.py:346, 353`) set to the donor's stored ones at every layer and row; the host keeps its encoder (the
    body's input), decoder, final norm and head."""
    per_layer = 2

    def __init__(self, m, post_d: dict):
        super().__init__(m)
        self.post_d = post_d

    def install(self, L, layer):
        for name, module in (("attn", layer.post_attention_layernorm), ("mlp", layer.post_feedforward_layernorm)):
            def put(_, args, out, stored=self.post_d[name][L]):
                assert out.shape[1:] == stored.shape, (L, out.shape, stored.shape)
                self.calls += 1
                return stored[None].clone()
            self.handles.append(module.register_forward_hook(put))


class Replace(Hooks):
    """Check 4's second path: each down projection's output set to the donor's stored one, every row."""

    def __init__(self, m, out_d: dict):
        super().__init__(m)
        self.out_d = out_d

    def install(self, L, layer):
        def put(_, args, out):
            assert out.shape[1:] == self.out_d[L].shape, (L, out.shape, self.out_d[L].shape)
            self.calls += 1
            return self.out_d[L][None].clone()
        self.handles.append(layer.mlp.down_proj.register_forward_hook(put))


class Sparse(Hooks):
    """Part B on one forward: at every layer and row the activations keep their `keep` strongest by |a| ("top"), a fixed random `keep`
    ("random", rows of `rand[L]`), or all but the strongest `keep` ("zero_top"); "none" keeps all. With `held`, post_feedforward_layernorm
    returns weight · (x · s), s this run's own unzeroed scale at that layer and row (`scale`), set in the down projection's pre-hook of
    the same layer and used once; without, the norm runs as usual (free)."""

    def __init__(self, m, how: str, keep: int, rand: dict, held: bool):
        super().__init__(m)
        self.how, self.keep, self.rand, self.held, self.s = how, keep, rand, held, {}

    def mask(self, L, a):
        if self.how == "none":
            return torch.ones_like(a)
        idx = self.rand[L] if self.how == "random" else a.abs().topk(self.keep, dim=-1).indices
        kept = torch.zeros_like(a, dtype=torch.bool).scatter_(1, idx, True)
        return (~kept if self.how == "zero_top" else kept).to(a.dtype)

    def scale(self, L, layer, a, kept):
        """rsqrt(mean((W a)²) + eps) of the call's full activations a: the down projection has no bias (check 1), eps is the norm's own."""
        return torch.rsqrt((a.float() @ layer.mlp.down_proj.weight.float().T).pow(2).mean(-1, keepdim=True)
                           + layer.post_feedforward_layernorm.variance_epsilon)

    def install(self, L, layer):
        def zero(_, args):
            self.calls += 1
            kept = self.mask(L, args[0][0])
            if self.held:
                self.s[L] = self.scale(L, layer, args[0][0], kept)
            return (args[0] * kept[None],) + tuple(args[1:])
        self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(zero))
        if self.held:
            def norm(mod, args, out):
                assert L in self.s, f"body layer {L}: no held scale set in this forward"
                return mod.weight * (args[0].float() * self.s.pop(L)[None])
            self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(norm))


def read(lib, m, p) -> dict:
    """Phase 1's readout (module docstring): one `_forward` of m on the prompt plus gold[:j*] under S's parse, the folded gold log-odds at
    the last input byte (`_gold_logodds`), the byte `generate` picks there (`_first_byte`; None when the logits are not finite), the
    folded next-byte log-probabilities, and `flips`: at t = C-1 ... C+j*-1 the bit the read's own logits at row t-1 choose for byte x[t]
    (its boundary class above its plain one, as `_decide` sets it) against the mask."""
    x, mask, d = p
    C, j, B = x.shape[1], d["deciding_offset"], lib.core.score.BOUNDARY
    logits = lib._forward(m, x, mask, C - j)
    row, at = logits[C - 1], torch.arange(C - j - 1, C, device=x.device)
    rows, byte = logits[at - 1], x[0, at]
    bits = rows.gather(1, (byte + B)[:, None])[:, 0] > rows.gather(1, byte[:, None])[:, 0]
    return {"logodds": lib._gold_logodds(row, d["class"]), "pick": lib._first_byte(row)["id"] if bool(torch.isfinite(row).all()) else None,
            "logp": lib._fold(row).double(), "flips": int((bits != mask[0, at]).sum())}


def token_input(tok, Z, item: dict, j: int) -> tuple:
    """O's input at the deciding position: BOS and the prompt's tokens, as `token_decode` reads the prompt, then the gold's own tokens
    (a continuation after its context, as OLMES feeds one) before the token holding gold byte j. Returns (ids, that token)."""
    to_bytes = Z.token_byte_map(tok)
    ctx, gold = tok.encode(item["context"], add_special_tokens=False), tok.encode(item["gold"], add_special_tokens=False)
    assert b"".join(to_bytes[i] for i in ctx) == item["context"].encode() and b"".join(to_bytes[i] for i in gold) == item["gold"].encode(), item["id"]
    t = next(k for k, e in enumerate(itertools.accumulate(len(to_bytes[i]) for i in gold)) if e > j)
    return [tok.bos_token_id] + ctx + gold[:t], gold[t]


def read_token(o, q: tuple) -> dict:
    """O's next-token read at the deciding position: the gold token's log-odds (its logit minus logsumexp of all others), the argmax (None
    when the logits are not finite) and the log-probabilities."""
    ids, target = q
    with torch.no_grad():
        row = o(torch.tensor([ids], device=o.device), use_cache=False).logits[0, -1].double()
    rest = row.clone()
    rest[target] = -float("inf")
    return {"logodds": float(row[target] - torch.logsumexp(rest, 0)), "pick": int(row.argmax()) if bool(torch.isfinite(row).all()) else None,
            "logp": torch.log_softmax(row, -1)}


def kl(p: dict, q: dict) -> float:
    """KL(p ‖ q) in nats of two reads' next-byte (next-token) distributions."""
    return float((p["logp"].exp() * (p["logp"] - q["logp"])).sum())


def host_grads(lib, m, p) -> tuple:
    """One forward and backward pass of the host on S's parse, padded to a multiple of 64 and in train() with autocast off, as `attribution`
    runs it (bytegraft_lib.py: an unpadded backward in eval() drops the gradient at the tail): the activations a_H [rows, I] and the
    gradient of the gold log-odds with respect to each layer's MLP output before its norm, g [rows, H]; with the log-odds as the gradient
    was taken and as `_gold_logodds` reads the same logits."""
    x, mask, d = p
    C, g, B = x.shape[1], d["class"], lib.core.score.BOUNDARY
    total = lib.core.fit.next_multiple(C + 1)
    ids = torch.zeros((1, total), dtype=torch.long, device=x.device)
    ids[0, :C] = x[0]
    full = torch.zeros((1, total), dtype=torch.bool, device=x.device)
    full[0, :C] = mask[0]
    a, out = {}, {}

    def keep(L):
        def fn(_, args, o):
            a[L] = args[0][0].detach().clone()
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
    handles = [layer.mlp.down_proj.register_forward_hook(keep(L)) for L, layer in enumerate(body(m))]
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
    return a, {L: out[L].grad[0].detach() for L in out}, float(lo.detach()), lib._gold_logodds(r.detach(), g)


@torch.no_grad()
def scores(a_d: dict, a_h: dict, g: dict, w_d: dict, w_h: dict) -> tuple:
    """Per event (L, r, n), [layers, rows, I]: the score g(L, r) · (a_D,n W_D[:, n] − a_H,n W_H[:, n]), two matrix products per layer; and
    the size of the write difference ‖a_D,n W_D[:, n] − a_H,n W_H[:, n]‖ from the column norms and column dot products."""
    sc, sz = [], []
    for L in sorted(a_d):
        sc.append(a_d[L] * (g[L] @ w_d[L]) - a_h[L] * (g[L] @ w_h[L]))
        nd, nh, dot = (w_d[L] ** 2).sum(0), (w_h[L] ** 2).sum(0), (w_d[L] * w_h[L]).sum(0)
        sz.append((a_d[L] ** 2 * nd - 2 * a_d[L] * a_h[L] * dot + a_h[L] ** 2 * nh).clamp(min=0).sqrt())
    return torch.stack(sc), torch.stack(sz)


def events_of(idx, shape) -> object:
    """The event set [layers, rows, I] holding the flat indices `idx`."""
    e = torch.zeros(shape.numel(), dtype=torch.bool, device=idx.device)
    e[idx] = True
    return e.view(shape)


@torch.no_grad()
def decomposition(cap: Capture, w: dict) -> float:
    """The largest over layers of ‖Σ_n a_n W[:, n] − out‖ / ‖out‖, the sum in float64 (check 1)."""
    return max(float((cap.a[L].double() @ w[L].double().T - cap.out[L].double()).norm() / cap.out[L].double().norm()) for L in cap.a)


def choose(order: list, task_of: dict, eligible: set, ok, n: int) -> tuple:
    """Up to n ids, round robin over tasks in sorted order, each task's ids in `order`; an eligible id enters when `ok(id)` (called once,
    in this order), else it is dropped. Returns (chosen, dropped)."""
    queue = {t: [i for i in order if task_of[i] == t and i in eligible] for t in sorted(set(task_of.values()))}
    chosen, dropped = [], []
    while len(chosen) < n and any(queue.values()):
        for t in queue:
            if queue[t] and len(chosen) < n:
                i = queue[t].pop(0)
                (chosen if ok(i) else dropped).append(i)
    return chosen, dropped


# ------------------------------------------------------------------------------------------------ intervals and summaries
def draws(n: int):
    """DRAWS bootstrap draws of n items, one generator seeded with SEED, shared by every number of one table (so they are paired)."""
    return np.random.default_rng(SEED).integers(0, n, (DRAWS, n))


def ci(v, idx) -> dict:
    """Mean over items with its 95% bootstrap interval, and the median; non-finite values stay in and show."""
    v = np.asarray(v, dtype=float)
    b = v[idx].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "median": float(np.median(v))}


def ratio(num, den, idx):
    """mean(num) / mean(den) with its interval, read only when the denominator's interval lies above 0 (else None); a draw whose
    denominator is not above 0 gives no ratio."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if not (ci(den, idx)["lo"] > 0 and den.mean() > 0):
        return None
    dm = den[idx].mean(1)
    b = np.divide(num[idx].mean(1), dm, out=np.full(len(dm), np.nan), where=dm > 0)
    return {"share": float(num.mean() / den.mean()), "lo": float(np.nanpercentile(b, 2.5)), "hi": float(np.nanpercentile(b, 97.5))}


def smallest(ms: list, r0: float, rM: list, ra: float, base: float, level: float):
    """One item's smallest M whose gain over the host reaches `level` of `base` (the donor's advantage or the ceiling): an M of the grid,
    "all" when only every event does, "not reached", or None when base is not above 0. No division."""
    if not base > 0:
        return None
    hit = [M for M, r in zip(ms, rM) if r - r0 >= level * base]
    return hit[0] if hit else "all" if ra - r0 >= level * base else "not reached"


def grid_median(values: list, grid: list) -> dict:
    """The lower median over items of per-item values on `grid` (ms, "all", "not reached") with its 95% bootstrap interval; None values
    (base not above 0) are counted and left out."""
    k = np.array([grid.index(v) for v in values if v is not None])
    out = {"items": int(len(k)), "base_not_above_0": len(values) - int(len(k))}
    if not len(k):
        return out
    med = np.sort(k[draws(len(k))], axis=1)[:, (len(k) - 1) // 2]
    return {**out, "median": grid[int(np.sort(k)[(len(k) - 1) // 2])],
            "interval": [grid[int(np.percentile(med, 2.5, method="lower"))], grid[int(np.percentile(med, 97.5, method="higher"))]]}


def c_summary(recs: list, ms: list) -> dict:
    """Part C's summary for one donor: absolute readouts with intervals (host r0, every event ra, donor rd, and per M), shares of the
    donor's advantage rd − r0 (headline) and of the ceiling ra − r0, each read only when its denominator's interval lies above 0; the
    background reads; picks and flips per M; distinct neurons per M; per-item smallest M as medians, printed only under the frozen rule
    (MIN_CEILING), else TOO_LITTLE."""
    grid, idx = ms + ["all", "not reached"], draws(len(recs))
    col = lambda key: np.array([r[key] for r in recs], dtype=float)     # noqa: E731
    r0, ra, rd, r2, r3 = (col(k) for k in ("readout_host", "readout_all", "readout_donor", "readout_mlp_attn", "readout_attn"))
    r4 = col("readout_post") if all(r["readout_post"] is not None for r in recs) else None
    adv, ceil = rd - r0, ra - r0
    out = {"items": len(recs), "host": ci(r0, idx), "all_events": ci(ra, idx), "donor": ci(rd, idx), "donor_advantage": ci(adv, idx),
           "ceiling_change": ci(ceil, idx), "ceiling_share_of_donor_advantage": ratio(ceil, adv, idx),
           "rule": f"the count is printed only when the donor's advantage (rd − r0) and the ceiling's change over the host (ra − r0) "
                   f"have their 95% intervals above 0 and ra − r0 ≥ {MIN_CEILING} (rd − r0)",
           "background": {"mlp_attn": ci(r2, idx), "attn": ci(r3, idx), "share_mlp": ratio(ceil, adv, idx),
                          "share_mlp_attn": ratio(r2 - r0, adv, idx), "share_attn": ratio(r3 - r0, adv, idx),
                          "donor_minus_mlp_attn": ci(rd - r2, idx)},
           "first_order_all": ci(col("first_order_all"), idx), "grad_forward_gap_max": float(col("grad_forward_gap").max()),
           "grad_expression_gap_max": float(col("grad_expression_gap").max())}
    if r4 is not None:
        out["background"].update(post=ci(r4, idx), share_post=ratio(r4 - r0, adv, idx), donor_minus_post=ci(rd - r4, idx))
    out["counts"] = bool(out["donor_advantage"]["lo"] > 0 and out["ceiling_change"]["lo"] > 0 and ceil.mean() >= MIN_CEILING * adv.mean())
    for name in RANKINGS:
        rM = np.array([r["by_M"][name]["logodds"] for r in recs], dtype=float)
        gold = np.array([r["by_M"][name]["pick_gold"] for r in recs], dtype=float)
        flip = np.array([r["by_M"][name]["flips"] for r in recs]) > 0
        out[name] = {"M": ms, "readout": [ci(rM[:, i], idx) for i in range(len(ms))],
                     "share_of_donor_advantage": [ratio(rM[:, i] - r0, adv, idx) for i in range(len(ms))],
                     "share_of_ceiling": [ratio(rM[:, i] - r0, ceil, idx) for i in range(len(ms))],
                     "pick_gold": [ci(gold[:, i], idx) for i in range(len(ms))],
                     "any_flip_share": [ci(flip[:, i], idx) for i in range(len(ms))],
                     "smallest_M": {f"{lvl}:{base}": grid_median([r["smallest"][name][f"{lvl}:{base}"] for r in recs], grid)
                                    for lvl in LEVELS for base in ("donor", "ceiling")} if out["counts"] else TOO_LITTLE}
    out["distinct_Ln_score"] = [ci([r["distinct_Ln"][i] for r in recs], idx) for i in range(len(ms))]
    return out


def top_stats(recs: list, rows: list, n_layers: int, width: int) -> dict:
    """Over each item's top 256 events of one ranking: distinct (L, n), the split by layer, the share at the deciding row, recurrence of
    (L, n) over items beside its support-matched expectation (Σ over items of that item's distinct neurons in layer L / width, the count a
    neuron of layer L reaches when each item draws its neurons in that layer at random), and the share of the total score on the 100 most
    recurring; score shares only where the score sum is above 0."""
    by_item = collections.defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    last = {r["id"]: r["rows"] - 1 for r in recs}
    distinct = {i: {(e["L"], e["n"]) for e in ev} for i, ev in by_item.items()}
    recur = collections.Counter(x for s in distinct.values() for x in s)
    expect = [sum(1 for s in distinct.values() for (layer, _) in s if layer == L) / width for L in range(n_layers)]
    top = {x for x, _ in recur.most_common(RECUR)}
    total = sum(e["score"] for ev in by_item.values() for e in ev)
    on_top = sum(e["score"] for ev in by_item.values() for e in ev if (e["L"], e["n"]) in top)
    item_total = {i: sum(e["score"] for e in ev) for i, ev in by_item.items()}
    score_last = [sum(e["score"] for e in ev if e["r"] == last[i]) / item_total[i] for i, ev in by_item.items() if item_total[i] > 0]
    idx = draws(len(by_item))
    return {"items": len(by_item), "distinct_L_n": ci([len(s) for s in distinct.values()], idx),
            "distinct_L_n_per_item": {i: len(s) for i, s in distinct.items()},
            "by_layer_count": [sum(e["L"] == L for ev in by_item.values() for e in ev) for L in range(n_layers)],
            "by_layer_score": [sum(e["score"] for ev in by_item.values() for e in ev if e["L"] == L) for L in range(n_layers)],
            "deciding_row_count_share": ci([sum(e["r"] == last[i] for e in ev) / len(ev) for i, ev in by_item.items()], idx),
            "deciding_row_score_share": ci(score_last, draws(len(score_last))) if score_last else None, "items_with_score_sum_above_0": len(score_last),
            "distinct_L_n_over_items": len(recur), "expected_recurrence_by_layer": expect,
            "top_recurring": [[L, n, c, expect[L]] for (L, n), c in recur.most_common(RECUR)],
            "score_share_on_top_recurring": on_top / total if total > 0 else None, "score_total": total}


def overlap(rows: list, R: dict, task_of: dict, width: int) -> dict:
    """Per item both donors hold, F's and P0's top 256 by score: |A ∩ B| at (L, r, n) beside the support-matched expectation Σ over (L, r)
    cells of a_{L,r} b_{L,r} / width, and at (L, n) beside Σ_L a_L b_L / width, from the two sets' own counts per cell. Control: F's top 256
    on item i against P0's on another item i′ of the same task (seeded), at (L, n) and at (L, rows before the deciding row, n)."""
    sets = collections.defaultdict(dict)
    for r in rows:
        if r["ranking"] == "score":
            sets[r["item"]].setdefault(r["donor"], set()).add((r["L"], r["r"], r["n"]))
    both = sorted(i for i, s in sets.items() if set(s) == set(DONORS))
    per = {}
    for i in both:
        a, b = sets[i]["F"], sets[i]["S+P0"]
        ca, cb = collections.Counter((L, r) for L, r, _ in a), collections.Counter((L, r) for L, r, _ in b)
        a2, b2 = {(L, n) for L, _, n in a}, {(L, n) for L, _, n in b}
        la, lb = collections.Counter(L for L, _ in a2), collections.Counter(L for L, _ in b2)
        others = [j for j in both if j != i and task_of[j] == task_of[i]]
        j = random.Random(f"{SEED}:overlap:{i}").choice(others) if others else None
        per[i] = {"Lrn": len(a & b), "Lrn_expected": sum(ca[c] * cb[c] for c in ca) / width, "Ln": len(a2 & b2),
                  "Ln_expected": sum(la[L] * lb[L] for L in la) / width, "control_item": j}
        if j is not None:
            bj = sets[j]["S+P0"]
            bj2, back_a, back_b = {(L, n) for L, _, n in bj}, {(L, R[i] - 1 - r, n) for L, r, n in a}, {(L, R[j] - 1 - r, n) for L, r, n in bj}
            lj, da, db = (collections.Counter(L for L, _ in bj2), collections.Counter((L, d) for L, d, _ in back_a),
                          collections.Counter((L, d) for L, d, _ in back_b))
            per[i].update(control_Ln=len(a2 & bj2), control_Ln_expected=sum(la[L] * lj[L] for L in la) / width,
                          control_Ldn=len(back_a & back_b), control_Ldn_expected=sum(da[c] * db[c] for c in da) / width)
    out = {"items": len(per), "per_item": per}
    if per:
        out["mean"] = {k: ci([v[k] for v in per.values()], draws(len(per))) for k in ("Lrn", "Lrn_expected", "Ln", "Ln_expected")}
        ctl = [v for v in per.values() if v["control_item"] is not None]
        out["control_items"] = len(ctl)
        if ctl:
            out["control_mean"] = {k: ci([v[k] for v in ctl], draws(len(ctl)))
                                   for k in ("control_Ln", "control_Ln_expected", "control_Ldn", "control_Ldn_expected", "Ln", "Ln_expected")}
    return out


def gap_stats(v: list) -> dict:
    return {"n": len(v), "median": float(np.median(v)), "max": float(max(v)), "above_TOL": sum(x >= TOL for x in v)}


def kl_rule(top: dict, rnd: dict, non_finite: int) -> str:
    """Part B's frozen rule for one model and norm."""
    if non_finite:
        return f"not evaluated: {non_finite} non-finite reads in top or random"
    if top["hi"] < rnd["lo"]:
        return "the strongest 8% keep the distribution" if top["median"] < KL_KEEPS else "below the random control, median KL 0.5 nats or more"
    return "the strongest 8% do not keep the distribution"


def memory() -> dict:
    """Peak host RSS (getrusage: kilobytes on Linux, bytes on macOS) and peak GPU memory allocated."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"peak_host_rss_gb": round(rss / 2 ** 30, 2),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None}


def commit_root(src: str, read_bytes, run_out) -> str:
    """The state root the scorer recorded for the commit folder `src` (<run out>/commits/<n>/), from <run out>/commits.jsonl."""
    n = int(src.rstrip("/").rsplit("/", 1)[1])
    rows = [json.loads(x) for x in read_bytes(run_out(src) + "/commits.jsonl").decode().splitlines() if x.strip()]
    roots = [r["state_root"] for r in rows if r["event"] == "result" and r["n"] == n]
    assert len(roots) == 1, f"{src}: {len(roots)} recorded results for commit {n}"
    return roots[0]


# ------------------------------------------------------------------------------------------------ the job
class Job:
    def __init__(self, a, out, lib, models: dict, otok, items: dict, rows: dict):
        self.a, self.out, self.lib, self.models, self.otok, self.items, self.rows = a, out, lib, models, otok, items, rows
        self.Z = lib.core.score
        self.parse, self.chosen, self.dropped, self.clean, self.tq = {}, {}, {}, {"S": {}, "F": {}, "S+P0": {}}, {}
        self.c_recs, self.top_rows, self.gates, self.rate, self.passes, self.sel = {d: [] for d in DONORS}, [], {}, {}, 0, {}
        s = models["S"]
        self.n_layers, self.width = len(body(s)), body(s)[0].mlp.down_proj.weight.shape[1]
        self.keep = int(KEEP_SHARE * self.width)
        self.ms = [int(x) for x in a.ms.split(",")]
        assert self.ms == sorted(set(self.ms)) and self.ms[0] >= 1, self.ms

    def w(self, name: str) -> dict:
        return {L: layer.mlp.down_proj.weight for L, layer in enumerate(body(self.models[name]))}

    def p(self, iid: str):
        """S's parse of the item's prompt plus gold[:j*] (`_decide` on S), j* S's first wrong byte from its stored row."""
        if iid not in self.parse:
            assert self.lib._s_wrong_known(self.items[iid]) is not None, f"{iid}: S's first wrong byte is not among the stored rows"
            d = self.lib._deciding(self.items[iid])
            assert d["deciding_rule"] == self.lib.RULE_S and d["wrong_class"] is not None, (iid, d)
            x, mask, _ = self.lib._decide(self.models["S"], self.items[iid], d["deciding_offset"])
            self.parse[iid] = (x, mask, d)
            self.passes += self.lib._PARSE["passes"]
        return self.parse[iid]

    def read(self, name: str, iid: str, hooks=None) -> dict:
        """One read of model `name` on the item (Bolmo: `read` on S's parse; O: `read_token`), under `hooks` when given; each hook object
        must have been called `per_layer` times per body layer."""
        m = self.models[name]
        q = self.token(iid) if name == "O" else self.p(iid)          # before any hook: S's parse runs S
        if hooks is None:
            return read_token(m, q) if name == "O" else read(self.lib, m, q)
        with hooks:
            r = read_token(m, q) if name == "O" else read(self.lib, m, q)
        assert hooks.calls == self.n_layers * hooks.per_layer, (type(hooks).__name__, hooks.calls, self.n_layers)
        return r

    def token(self, iid: str) -> tuple:
        if iid not in self.tq:
            self.tq[iid] = token_input(self.otok, self.Z, self.items[iid], self.p(iid)[2]["deciding_offset"])
        return self.tq[iid]

    def every(self, cap: Capture, value: bool):
        return torch.full((self.n_layers, *cap.a[0].shape), value, dtype=torch.bool, device=cap.a[0].device)

    # -------------------------------------------------------------------- items
    def choose(self) -> None:
        t0 = time.time()
        S, F, P = self.rows["S"], self.rows["F"], self.rows["S+P0"]
        order = sorted(self.items)
        random.Random(f"{SEED}:tails").shuffle(order)
        task_of = {i: self.items[i]["task"] for i in order}
        eligible = {"F": {i for i in order if not S[i]["correct"] and F[i]["correct"]},
                    "S+P0": {i for i in order if not S[i]["correct"] and P[i]["correct"]}}

        def same_parse(donor):
            def ok(i):
                x, mask, d = self.p(i)
                t1 = time.time()
                own = self.lib._decide(self.models[donor], self.items[i], d["deciding_offset"])[1]
                self.passes += self.lib._PARSE["passes"]
                self.rate.setdefault(donor, []).append((time.time() - t1) / self.lib._PARSE["passes"])
                differ = (own != mask)[0].nonzero()
                first = int(differ[0]) if len(differ) else None
                self.sel.setdefault(donor, {})[i] = {"task": task_of[i], "input_bytes": x.shape[1] - 1, "first_diff": first,
                                                     "where": None if first is None else "prompt" if first < x.shape[1] - d["deciding_offset"] - 1 else "answer"}
                return first is None
            return ok
        self.chosen["F"], self.dropped["F"] = choose(order, task_of, eligible["F"], same_parse("F"), self.a.n_items)
        first = set(self.chosen["F"])
        order_p = [i for i in order if i in first] + [i for i in order if i not in first]
        self.chosen["S+P0"], self.dropped["S+P0"] = choose(order_p, task_of, eligible["S+P0"], same_parse("S+P0"), self.a.n_items)
        selection = {}
        for donor, seen in self.sel.items():
            kept, gone = [v for v in seen.values() if v["first_diff"] is None], [v for v in seen.values() if v["first_diff"] is not None]
            selection[donor] = {"visited": len(seen), "kept": len(kept), "dropped": len(gone),
                                "kept_by_task": dict(collections.Counter(v["task"] for v in kept)),
                                "dropped_by_task": dict(collections.Counter(v["task"] for v in gone)),
                                "dropped_where": dict(collections.Counter(v["where"] for v in gone)),
                                "input_bytes_mean": {"kept": mean([v["input_bytes"] for v in kept]) if kept else None,
                                                     "dropped": mean([v["input_bytes"] for v in gone]) if gone else None}}
        self.out.save("items", {
            "eligible": {k: len(v) for k, v in eligible.items()}, "chosen": self.chosen, "dropped_parse_differs": self.dropped,
            "chosen_by_task": {k: dict(collections.Counter(task_of[i] for i in v)) for k, v in self.chosen.items()},
            "both_donors": sorted(set(self.chosen["F"]) & set(self.chosen["S+P0"])), "selection": selection, "visited": self.sel,
            "selection_reads": "kept items are those whose donor parse equals S's over the prompt and gold[:j*]: for F, items where F's "
                               "encoder patches the prompt as S's does and F's answer bits up to j* equal S's; for S + P0 (body weights "
                               "only) the prompt parse is S's and only answer bits can differ",
            "j_star": {i: self.p(i)[2]["deciding_offset"] for i in self.parse}, "rows": {i: int(self.p(i)[1][0].sum()) for i in self.parse},
            "selection_forwards": self.passes, "seconds_per_forward": {k: round(mean(v), 4) for k, v in self.rate.items()}}, t0)

    def plan(self) -> None:
        """Forward and backward counts per part (as the code below runs them), with minutes at the assumed seconds and at the seconds per
        forward the selection measured (a backward pass taken as three forwards)."""
        nF, nP, k = len(self.chosen["F"]), len(self.chosen["S+P0"]), self.a.a_items
        union = len(set(self.chosen["F"]) | set(self.chosen["S+P0"]))
        heads = len(set(self.chosen["F"][:k]) | set(self.chosen["S+P0"][:k]))
        count = {"items": {"forwards": self.passes, "backwards": 0},
                 "A": {"forwards": 4 * k + len(DONORS) * k * 5 + k * 2 + union + nF + nP + len(PART_B) * k * 3 + 2 * nP, "backwards": heads},
                 "B": {"forwards": len(PART_B) * nF * (1 + 2 * len(CONDITIONS)), "backwards": 0},
                 "C": {"forwards": (nF + nP) * (4 + len(self.ms) * len(RANKINGS)) + nF, "backwards": nF + nP}}
        assumed = {"forward_s": 0.1, "backward_s": 0.3}
        fw, bw = sum(c["forwards"] for c in count.values()), sum(c["backwards"] for c in count.values())
        measured = max(mean(v) for v in self.rate.values()) if self.rate else None
        self.out.save("plan", {"count": count, "forwards": fw, "backwards": bw, "assumed": assumed,
                               "minutes_assumed": round((fw * assumed["forward_s"] + bw * assumed["backward_s"]) / 60, 1),
                               "minutes_at_measured_forward": None if measured is None else round((fw + 3 * bw) * measured / 60, 1),
                               "measured_forward_s": measured}, time.time())

    # -------------------------------------------------------------------- part A
    def part_a(self) -> bool:
        t0 = time.time()
        k = self.a.a_items
        self.gates["0 every donor has items for the checks"] = all(len(self.chosen[d]) >= k for d in DONORS)
        if not self.gates["0 every donor has items for the checks"]:
            self.out.save("part_a", {"gates": self.gates, "chosen": {d: len(v) for d, v in self.chosen.items()}, "a_items": k, "pass": False}, t0)
            return False
        S, F, sp = self.models["S"], self.models["F"], self.models["S+P0"]
        heads = self.chosen["F"][:k]
        dec, a2, a3, a4, a6, a7, a8, agree, flips = {}, {}, {}, {}, {}, {}, {}, {}, {}
        for name in ("S", "F", "S+P0", "O"):
            for iid in heads:
                cap = Capture(self.models[name])
                self.read(name, iid, cap)
                dec[f"{name}:{iid}"] = decomposition(cap, self.w(name))
        self.gates["1 per-neuron writes sum to the MLP output"] = all(v < TOL_SUM for v in dec.values())
        for donor in DONORS:
            for iid in self.chosen[donor][:k]:
                cap = Capture(self.models[donor])
                rd = self.read(donor, iid, cap)
                r0 = self.read("S", iid)["logodds"]
                none = self.read("S", iid, Hybrid(S, cap.a, self.w(donor), self.every(cap, False)))
                full = self.read("S", iid, Hybrid(S, cap.a, self.w(donor), self.every(cap, True)))
                direct = self.read("S", iid, Replace(S, cap.out))
                a2[f"{donor}:{iid}"] = abs(none["logodds"] - r0)
                a4[f"{donor}:{iid}"] = {"gap": abs(full["logodds"] - direct["logodds"]), "all": full["logodds"], "direct": direct["logodds"],
                                        "host": r0, "donor": rd["logodds"]}
        for iid in heads:
            cap = Capture(F)
            rf = self.read("F", iid, cap)
            a3[iid] = abs(self.read("F", iid, Hybrid(F, cap.a, self.w("F"), self.every(cap, True)))["logodds"] - rf["logodds"])
        self.gates["2 empty set leaves S"] = all(v < TOL for v in a2.values())
        self.gates["3 F's every event into F leaves F"] = all(v < TOL for v in a3.values())
        self.gates["4 every event equals the donor's MLP outputs written in"] = all(v["gap"] < TOL_PATHS for v in a4.values())
        for iid in sorted(set(self.chosen["F"]) | set(self.chosen["S+P0"])):
            r = self.clean["S"][iid] = self.read("S", iid)
            agree[f"S:{iid}"], flips[f"S:{iid}"] = r["pick"] == self.p(iid)[2]["wrong_class"], r["flips"]
        for donor in DONORS:
            for iid in self.chosen[donor]:
                r = self.clean[donor][iid] = self.read(donor, iid)
                agree[f"{donor}:{iid}"], flips[f"{donor}:{iid}"] = r["pick"] == self.p(iid)[2]["class"], r["flips"]
        self.gates["5 clean picks agree with the stored rows"] = all(agree.values())
        for name in PART_B:
            for iid in heads:
                clean = self.read(name, iid)
                for held in (False, True):
                    r = self.read(name, iid, Sparse(self.models[name], "none", self.keep, {}, held))
                    a6[f"{name}:{iid}:{'held' if held else 'free'}"] = abs(r["logodds"] - clean["logodds"])
        self.gates["6 part B hooks with nothing zeroed leave the readout"] = all(v < TOL for v in a6.values())
        for iid in self.chosen["S+P0"]:
            cap = Capture(sp)
            rd = self.read("S+P0", iid, cap)
            a7[iid] = abs(self.read("S", iid, Hybrid(S, cap.a, self.w("S+P0"), self.every(cap, True), cap.attn))["logodds"] - rd["logodds"])
        self.gates["7 S + P0's MLP events and attention outputs give S + P0"] = all(v < TOL_PATHS for v in a7.values())
        self.gates["9 clean reads choose their parse's own boundary bits"] = not any(flips.values())
        for iid in sorted(set(heads) | set(self.chosen["S+P0"][:k])):
            a8[iid] = abs(host_grads(self.lib, S, self.p(iid))[2] - self.clean["S"][iid]["logodds"])
        self.grad_ok = all(v < TOL_GRAD for v in a8.values())
        self.out.save("part_a", {"gates": self.gates, "tolerance": TOL, "tolerance_sum": TOL_SUM, "tolerance_grad": TOL_GRAD, "a_items": k,
                                 "1_decomposition": dec, "2_empty": a2, "3_identity_F": a3, "4_two_paths": a4, "5_agree": agree,
                                 "5_flips_nonzero": sum(v > 0 for v in flips.values()), "6_partB_none": a6, "7_P0_body": a7,
                                 "tolerance_paths": TOL_PATHS, "4_gap": gap_stats([v["gap"] for v in a4.values()]), "7_gap": gap_stats(list(a7.values())),
                                 "8_grad_forward_gap": a8, "8_pass": self.grad_ok, "memory": memory(), "pass": all(self.gates.values())}, t0)
        return all(self.gates.values())

    # -------------------------------------------------------------------- part B
    def random_sets(self, rows: int, seed: int) -> dict:
        gen = torch.Generator().manual_seed(seed)
        dev = body(self.models["S"])[0].mlp.down_proj.weight.device
        return {L: torch.rand(rows, self.width, generator=gen).topk(self.keep, dim=-1).indices.to(dev) for L in range(self.n_layers)}

    def part_b(self) -> None:
        t0 = time.time()
        recs = []
        for k, iid in enumerate(self.chosen["F"]):
            for name in PART_B:
                m = self.models[name]
                clean = self.read(name, iid)
                rows = len(self.token(iid)[0]) if name == "O" else int(self.p(iid)[1][0].sum())
                rand = self.random_sets(rows, SEED + k)
                rec = {"id": iid, "model": name, "rows": rows, "clean": clean["logodds"], "clean_pick": clean["pick"]}
                for how in CONDITIONS:
                    for held in (False, True):
                        r = self.read(name, iid, Sparse(m, how, self.keep, rand, held))
                        rec[f"{how}:{'held' if held else 'free'}"] = {"logodds": r["logodds"], "kl": kl(clean, r), "pick": r["pick"]}
                recs.append(rec)
                with (self.out.path / "partB_items.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            self.out.save("part_b_progress", {"items_done": k + 1, "of": len(self.chosen["F"])}, t0)
        idx, cells = draws(len(self.chosen["F"])), {}
        for name in PART_B:
            mine = [r for r in recs if r["model"] == name]
            cells[name] = {"clean_logodds": ci([r["clean"] for r in mine], idx)}
            for how in CONDITIONS:
                for side in ("free", "held"):
                    v = [r[f"{how}:{side}"] for r in mine]
                    picked = [x["pick"] == r["clean_pick"] for x, r in zip(v, mine) if x["pick"] is not None and r["clean_pick"] is not None]
                    cells[name][f"{how}:{side}"] = {"kl": ci([x["kl"] for x in v], idx), "logodds": ci([x["logodds"] for x in v], idx),
                                                    "non_finite": sum(not (np.isfinite(x["kl"]) and np.isfinite(x["logodds"])) for x in v),
                                                    "pick_unchanged": ci(picked, draws(len(picked))) if picked else None, "picks_read": len(picked)}
            cells[name]["rule"] = {side: kl_rule(cells[name][f"top:{side}"]["kl"], cells[name][f"random:{side}"]["kl"],
                                                 cells[name][f"top:{side}"]["non_finite"] + cells[name][f"random:{side}"]["non_finite"])
                                   for side in ("free", "held")}
        self.out.save("part_b", {"keep": self.keep, "width": self.width, "items": len(self.chosen["F"]), "cells": cells, "caveats": CAVEATS,
                                 "kl_units": "nats; Bolmo: folded 260-id next-byte distribution; O: next-token distribution",
                                 "held": "post_feedforward_layernorm's 1/RMS per layer and row is this run's own, of the down projection's "
                                         "output before any activation is zeroed", "rule": f"keep when top's KL interval lies below the "
                                 f"random control's and its median is below {KL_KEEPS} nats; do not when the intervals overlap or top's is above"}, t0)

    # -------------------------------------------------------------------- part C
    def cross(self, donor: str, k: int, iid: str) -> dict:
        S = self.models["S"]
        p = self.p(iid)
        cap = Capture(self.models[donor])
        rd = self.read(donor, iid, cap)
        a_h, g, lo_grad, lo_check = host_grads(self.lib, S, p)
        w_d, w_h = self.w(donor), self.w("S")
        sc, sz = scores(cap.a, a_h, g, w_d, w_h)
        shape = sc.shape
        R, W = shape[1], shape[2]
        assert R == int(p[1][0].sum()), f"{iid}: the body ran on {R} rows, the parse has {int(p[1][0].sum())} patches"
        keys = {"score": sc.flatten(), "size": sz.flatten(),
                "random": torch.rand(sc.numel(), generator=torch.Generator().manual_seed(SEED + 1000 * DONORS.index(donor) + k)).to(sc.device)}
        k_top = max(self.ms[-1], TOP)
        assert k_top < sc.numel(), (k_top, sc.numel())
        top = {name: torch.topk(v, k_top).indices for name, v in keys.items()}
        cls = p[2]["class"]
        by = {}
        for name in RANKINGS:
            got = [self.read("S", iid, Hybrid(S, cap.a, w_d, events_of(top[name][:M], shape))) for M in self.ms]
            by[name] = {"logodds": [r["logodds"] for r in got], "pick_gold": [r["pick"] == cls for r in got], "flips": [r["flips"] for r in got]}
        every = self.read("S", iid, Hybrid(S, cap.a, w_d, self.every(cap, True)))
        both = self.read("S", iid, Hybrid(S, cap.a, w_d, self.every(cap, True), cap.attn))
        attn = self.read("S", iid, Hybrid(S, cap.a, w_d, self.every(cap, False), cap.attn))
        post = self.read("S", iid, Post(S, cap.post)) if donor == "F" else None
        A_d, A_h = torch.stack([cap.a[L] for L in sorted(cap.a)]).flatten(), torch.stack([a_h[L] for L in sorted(a_h)]).flatten()
        flat, size = sc.flatten(), sz.flatten()
        for name in ("score", "size"):
            idx = top[name][:TOP]
            for i, ad, ah, s, z in zip(idx.tolist(), A_d[idx].tolist(), A_h[idx].tolist(), flat[idx].tolist(), size[idx].tolist()):
                self.top_rows.append({"item": iid, "donor": donor, "ranking": name, "L": i // (R * W), "r": i // W % R, "n": i % W,
                                      "sign_a_d": (ad > 0) - (ad < 0), "a_d": ad, "a_h": ah, "score": s, "size": z})
        neurons = [torch.unique(top["score"][:M] // (R * W) * W + top["score"][:M] % W) for M in self.ms]
        r0 = self.clean["S"][iid]["logodds"]
        it = self.items[iid]
        return {"id": iid, "task": it["task"], "donor": donor, "j_star": p[2]["deciding_offset"], "rows": R, "events": sc.numel(),
                "readout_host": r0, "readout_donor": rd["logodds"], "readout_all": every["logodds"], "readout_mlp_attn": both["logodds"],
                "readout_attn": attn["logodds"], "readout_post": None if post is None else post["logodds"], "by_M": by,
                "smallest": {name: {f"{lvl}:{base}": smallest(self.ms, r0, by[name]["logodds"], every["logodds"], b, lvl)
                                    for lvl in LEVELS for base, b in (("donor", rd["logodds"] - r0), ("ceiling", every["logodds"] - r0))}
                             for name in RANKINGS},
                "distinct_Ln": [len(u) for u in neurons], "distinct_n_by_layer": [torch.bincount(u // W, minlength=self.n_layers).tolist() for u in neurons],
                "first_order_all": float(flat.sum()), "grad_forward_logodds": lo_grad, "grad_forward_gap": abs(lo_grad - r0),
                "grad_expression_gap": abs(lo_grad - lo_check), "prompt_tail": it["context"][-80:], "gold": it["gold"],
                "gold_byte": p[2]["deciding_gold_byte"], "input_bytes": int(p[0].shape[1]) - 1,
                "picks": {"host": self.clean["S"][iid]["pick"], "donor": rd["pick"], "all": every["pick"], "mlp_attn": both["pick"], "attn": attn["pick"]},
                "flips": {"host": self.clean["S"][iid]["flips"], "donor": rd["flips"], "all": every["flips"], "mlp_attn": both["flips"], "attn": attn["flips"]}}

    def part_c(self, donor: str) -> None:
        t0 = time.time()
        for k, iid in enumerate(self.chosen[donor]):
            rec = self.cross(donor, k, iid)
            self.c_recs[donor].append(rec)
            with (self.out.path / "partC_items.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.out.rows("top256", self.top_rows)
            self.out.save(f"part_c_{donor}_progress", {"items_done": k + 1, "of": len(self.chosen[donor]), "memory": memory(),
                                                       "last": {key: rec[key] for key in ("id", "readout_host", "readout_donor", "readout_all")}}, t0)
        recs = self.c_recs[donor]
        out = c_summary(recs, self.ms)
        mine = [r for r in self.top_rows if r["donor"] == donor]
        out["top256"] = {name: top_stats(recs, [r for r in mine if r["ranking"] == name], self.n_layers, self.width) for name in ("score", "size")}
        self.out.save(f"part_c_{donor}", out, t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/tails")
    ap.add_argument("--dev", required=True, help="the dev items, an S3 URI or a local path")
    ap.add_argument("--rows-s", required=True, help="S's stored decode rows on dev (items.parquet), S3 or local")
    ap.add_argument("--rows-f", required=True, help="F's stored decode rows on dev")
    ap.add_argument("--rows-p0", required=True, help="S + P0's stored decode rows on dev")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, <run out>/commits/<n>/ (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--n-items", type=int, default=48, help="items per donor")
    ap.add_argument("--a-items", type=int, default=3, help="items per donor for part A's checks 1 to 4, 6 and 8; at least 3")
    ap.add_argument("--ms", default=MS, help="the counts M of top events added, increasing; every event is read after them")
    a = ap.parse_args()
    assert a.a_items >= 3, "part A's checks read at least three items"
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    import pandas as pd
    from infra.aws_pg.jobs.bytegraft_look2 import Out, fetch_patch, read_bytes, run_out
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "tails")
    out.m["job"] = "tails"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    I, M = lib.core.items, lib.core.models
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    items = {x["id"]: x for x in I.load_set(work / "dev.jsonl")}
    rows = {k: {r["id"]: r for r in pd.read_parquet(io.BytesIO(read_bytes(src))).to_dict("records")}
            for k, src in (("S", a.rows_s), ("F", a.rows_f), ("S+P0", a.rows_p0))}
    for k, v in rows.items():
        assert set(v) == set(items) and all(bytes(r["prompt"]) == items[i]["context"].encode() and bytes(r["gold"]) == items[i]["gold"].encode()
                                            for i, r in v.items()), f"{k}'s stored rows are not the dev items"
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32 residual arithmetic: TF32 matmuls are on"

    t0 = time.time()
    s = lib.model("S")
    lib.tokenizer(s)                     # the tokenizer from S, so the library loads no working model of its own
    f, o = lib.model("F"), lib.model("O")
    otok = M.tokenizer_for("token_1b", o)
    s_state = lib.state("S")
    p0 = fetch_patch(a.p0, work / "p0", M)
    n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
    applied = M.apply(s_state, p0)
    roots = {"applied": M.state_root(applied), "commit": commit_root(a.p0, read_bytes, run_out)}
    sp = M.load("stage1_1b", device=lib.cfg["device"])
    M.load_state(sp, applied)
    del applied
    roots["loaded"] = M.state_root(M.state_of(sp))
    known = lib.known_s_rows(list(rows["S"].values()))
    models = {"S": s, "F": f, "S+P0": sp, "O": o}
    dtypes = {k: sorted({str(q.dtype) for q in m.parameters()}) for k, m in models.items()}
    assert all(v == ["torch.float32"] for v in dtypes.values()), dtypes
    out.save("models", {"p0": a.p0, "p0_N": n_p0, "p0_ops": len(p0.ops), "S+P0_roots": roots, "roots_equal": len(set(roots.values())) == 1,
                        "dtypes": dtypes, "S_rows_recorded": known, "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "memory": memory()}, t0)
    if len(set(roots.values())) != 1:
        out.m["status"] = "stopped: S + P0's state root differs from the commit's recorded root"
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    job = Job(a, out, lib, models, otok, items, rows)
    job.choose()
    job.plan()
    if not job.part_a():
        out.m["status"] = "stopped: part A " + ", ".join(k for k, v in job.gates.items() if not v)
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    job.part_b()
    if not job.grad_ok:
        out.m["status"] = "stopped before part C: the gradient pass's log-odds is more than 1e-3 from S's clean readout on part A's items"
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    for donor in DONORS:
        job.part_c(donor)
    task_of = {i: items[i]["task"] for i in items}
    out.save("overlap", overlap(job.top_rows, {r["id"]: r["rows"] for r in job.c_recs["F"] + job.c_recs["S+P0"]}, task_of, job.width), time.time())
    out.m["status"] = "ok"
    out.save("summary", {d: {k: out.m["steps"][f"part_c_{d}"][k] for k in ("host", "all_events", "donor", "counts")} for d in DONORS},
             time.time())
    print("BYTEGRAFT_TAILS_OK", flush=True)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
