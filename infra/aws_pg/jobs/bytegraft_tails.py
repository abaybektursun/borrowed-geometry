"""BYTEGRAFT `tails_1` (GRAFT.md ways 7 and 8, first steps item 5; LIT_surgery.md §4a): how many neuron events must cross from a donor
into the host S, at S's first wrong byte, for S to gain the donor's skill, and whether F and the LoRA patch P0 cross at the same
neurons; beside it the paper's sparsity read (part B), once, on S, F and O. No training, no LLM. Reviewer notes: NOTES_tails.md.

The step's three lines (MISSION.md).
1. Conventional version: repeat the paper's sparsity table on our models.
2. Doing it: part B only, once, because we use the paper's unit (the neuron's strong activations) on dense models with the RMSNorm after
   the MLP, which the paper did not test.
3. Intention: the number of neuron events that must cross from a donor network to a host of the same lineage for the host to gain a
   skill, and whether F and P0 cross at the same neurons. The paper shows one model is sparse; it does not show that the difference
   between two is. Surprise: a few hundred distinct neurons carry most of F's advantage; then agents describe those units and the same
   set is tried from F into the token model. If it takes thousands, the crossing unit is a direction across many neurons and
   connectors stay directions.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_tails --type g6e.2xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/tails/tails_1 --args " --out /work/out \\
      --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl \\
      --rows-s s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet \\
      --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet \\
      --rows-p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"

Definitions.
- Neuron event (L, r, n): neuron n's write a_n · W_down[:, n] into the MLP's output before its norm, at body layer L and body row r. The
  MLP is down_proj(SiLU(gate_proj(h)) * up_proj(h)) on the raw residual h, and the layer adds post_feedforward_layernorm of its output
  (`modeling_bolmo.py:298-300, 349-353`; OLMo-2 the same, `modeling_olmo2.py:212-214, 254-257`), so the down projection's input is a
  and its output is the MLP's output before the norm. Every hook here sits on `model.layers[L].mlp.down_proj` or on
  `post_feedforward_layernorm`.
- Readout: phase 1's (`bytegraft_reads_script.json`, `components_1`): at S's first wrong answer byte j* (S's stored `decode` rows,
  `known_s_rows`), the folded gold log-odds `bytegraft_lib._gold_logodds` of one `_forward` on the prompt plus gold[:j*] under S's parse
  of it (`_decide` on S). The deciding row is the body row that byte reads, the last row of that forward, so "every row up to and
  including the deciding row" is every body row of it.
- Items: dev items the donor answers and S does not (stored rows), round robin over tasks in a seeded order, up to --n-items per donor;
  S + P0's order takes F's chosen items first within each task, so the two donors share items. An item enters only when the donor's own
  parse of the prompt plus gold[:j*] (`_decide` on the donor) equals S's: then donor and host have the same body rows and the donor's
  run on S's parse is its own clean run. Items left out for that are counted.
- Hybrid run of host S with event set E from donor D (`Hybrid`): D's clean run on the item is stored (a at every layer and row); S runs
  with each down projection's output replaced by out + (a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ, a_H the input of that call in the hybrid
  run; the norm then runs on the result. With E every event this equals D's stored MLP outputs (check 4).

Parts.
  A  known answers, first; any failure saves what exists and exits non-zero. (1) Per-neuron writes sum to the down projection's output,
     relative error below 1e-5 (sum in float64), each model. (2) The empty set leaves S's readout (1e-4). (3) F's every event into F
     leaves F's readout (1e-4). (4) Every event from a donor equals the donor's MLP outputs written in directly (1e-4). (5) The clean
     reads agree with the stored rows: S's pick at j* is the byte its row wrote there, the donor's pick is the gold byte, on every chosen
     item. (6) Part B's hooks with nothing zeroed give the clean readout, norm free and held, each model (1e-4).
  B  within one model (S, F, O; on F's items): at every layer and every row up to the deciding row keep the int(0.08 · 8192) = 655
     strongest activations by |a| and zero the rest; controls: a random 655 kept; the 655 strongest zeroed and the rest kept. Each with
     post_feedforward_layernorm free and with its 1/RMS held at the clean run's value per row. Reads: KL(clean ‖ ablated) in nats of the
     next-byte distribution (folded, 260 ids; O: next-token) at the deciding position, and the gold log-odds. O reads BOS, the prompt's
     tokens and the gold's tokens before the one holding gold byte j* (`token_input`).
  C  host S, donors F and S + P0. Every event is scored from one backward pass of S's clean run: score(L, r, n) = g(L, r) · (a_D,n
     W_D[:, n] − a_H,n W_H[:, n]), g the gradient of the readout with respect to S's MLP output before its norm. The top M by score are
     added (hybrid run), M in --ms (1 to 65,536) and every event; second ranking: the size of the write difference; control: M events
     drawn at random, one seed. Per item: the readouts, the top 256 events by score (top256.parquet). Summary: shares, the smallest M
     reaching 50, 80 and 90%, distinct neurons, layers, deciding row, recurrence over items, and the overlap of F's and P0's top 256
     against random sets.
"""
from __future__ import annotations

import argparse
import collections
import io
import itertools
import json
import math
import pathlib
import random
import sys
import time

import torch

SEED = 20261105
MS = "1,4,16,64,256,1024,4096,16384,65536"               # events added; then every event ("all")
RANKINGS = ("score", "size", "random")
KEEP_SHARE = 0.08                                        # part B: int(0.08 * 8192) = 655 of 8,192, the paper's 320 of 4,096
CONDITIONS = ("top", "random", "zero_top")
DONORS = ("F", "S+P0")
PART_B = ("S", "F", "O")
TOL, TOL_SUM, TOP, RECUR, LEVELS = 1e-4, 1e-5, 256, 100, (0.5, 0.8, 0.9)


def body(m):
    """The body layers: `model.layers` on Bolmo (`modeling_bolmo.py:974-976`) and on OLMo-2 (`modeling_olmo2.py` Olmo2Model)."""
    return m.model.layers


def mean(xs: list) -> float:
    return sum(xs) / len(xs)


class Hooks:
    """Forward hooks on body modules for the length of a `with`; `calls` counts the calls, so a body that runs twice is seen."""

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
    """One forward's down-projection input a [rows, I] (the 8,192 activations SiLU(gate_proj(h)) * up_proj(h)) and output [rows, H] (the
    MLP's output before post_feedforward_layernorm) at every body layer."""

    def __init__(self, m):
        super().__init__(m)
        self.a, self.out = {}, {}

    def install(self, L, layer):
        def keep(_, args, out):
            assert L not in self.a, f"body layer {L} ran twice in one forward"
            self.calls += 1
            self.a[L], self.out[L] = args[0][0].detach().clone(), out[0].detach().clone()
        self.handles.append(layer.mlp.down_proj.register_forward_hook(keep))


class Hybrid(Hooks):
    """The hybrid run (module docstring): each down projection's output becomes out + (a_D ∘ E_L) W_Dᵀ − (a_H ∘ E_L) W_Hᵀ, a_H the input of
    this call, a_D [rows, I] the donor's stored clean run, W_D its down matrix, E_L [rows, I] bool; post_feedforward_layernorm then runs
    on the result as the layer's own code does."""

    def __init__(self, m, a_d: dict, w_d: dict, events):
        super().__init__(m)
        self.a_d, self.w_d, self.events = a_d, w_d, events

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


class Scales(Hooks):
    """The clean run's 1/RMS of post_feedforward_layernorm's input per layer and row, as the norm computes it (`modeling_bolmo.py:81-86`,
    `modeling_olmo2.py:40-45`): rsqrt(mean(x²) + eps), [rows, 1]."""

    def __init__(self, m):
        super().__init__(m)
        self.s = {}

    def install(self, L, layer):
        def keep(mod, args, out):
            self.calls += 1
            self.s[L] = torch.rsqrt(args[0][0].float().pow(2).mean(-1, keepdim=True) + mod.variance_epsilon)
        self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(keep))


class Sparse(Hooks):
    """Part B on one forward: at every layer and row the activations keep their `keep` strongest by |a| ("top"), a fixed random `keep`
    ("random", rows of `rand[L]`), or all but the strongest `keep` ("zero_top"); "none" keeps all. With `scales` (the clean run's, `Scales`)
    post_feedforward_layernorm returns weight · (x · scale) with the clean scale (held); without, it runs as usual (free)."""

    def __init__(self, m, how: str, keep: int, rand: dict, scales):
        super().__init__(m)
        self.how, self.keep, self.rand, self.scales = how, keep, rand, scales

    def mask(self, L, a):
        if self.how == "none":
            return torch.ones_like(a)
        idx = self.rand[L] if self.how == "random" else a.abs().topk(self.keep, dim=-1).indices
        kept = torch.zeros_like(a, dtype=torch.bool).scatter_(1, idx, True)
        return (~kept if self.how == "zero_top" else kept).to(a.dtype)

    def install(self, L, layer):
        def zero(_, args):
            self.calls += 1
            return (args[0] * self.mask(L, args[0][0])[None],) + tuple(args[1:])
        self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(zero))
        if self.scales is not None:
            self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(
                lambda mod, args, out: mod.weight * (args[0].float() * self.scales[L][None])))


def read(lib, m, p) -> dict:
    """Phase 1's readout (module docstring): one `_forward` of m on the prompt plus gold[:j*] under S's parse, the folded gold log-odds at
    the last input byte (`_gold_logodds`), the byte `generate` picks there (`_first_byte`) and the folded next-byte log-probabilities."""
    x, mask, d = p
    C = x.shape[1]
    row = lib._forward(m, x, mask, C - d["deciding_offset"])[C - 1]
    return {"logodds": lib._gold_logodds(row, d["class"]), "pick": lib._first_byte(row)["id"], "logp": lib._fold(row).double()}


def token_input(tok, Z, item: dict, j: int) -> tuple:
    """O's input at the deciding position: BOS and the prompt's tokens, as `token_decode` reads the prompt, then the gold's own tokens
    (a continuation after its context, as OLMES feeds one) before the token holding gold byte j. Returns (ids, that token)."""
    to_bytes = Z.token_byte_map(tok)
    ctx, gold = tok.encode(item["context"], add_special_tokens=False), tok.encode(item["gold"], add_special_tokens=False)
    assert b"".join(to_bytes[i] for i in ctx) == item["context"].encode() and b"".join(to_bytes[i] for i in gold) == item["gold"].encode(), item["id"]
    t = next(k for k, e in enumerate(itertools.accumulate(len(to_bytes[i]) for i in gold)) if e > j)
    return [tok.bos_token_id] + ctx + gold[:t], gold[t]


def read_token(o, q: tuple) -> dict:
    """O's next-token read at the deciding position: the gold token's log-odds (its logit minus logsumexp of all others), the argmax and
    the log-probabilities."""
    ids, target = q
    with torch.no_grad():
        row = o(torch.tensor([ids], device=o.device), use_cache=False).logits[0, -1].double()
    rest = row.clone()
    rest[target] = -float("inf")
    return {"logodds": float(row[target] - torch.logsumexp(rest, 0)), "pick": int(row.argmax()), "logp": torch.log_softmax(row, -1)}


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


def smallest(ms: list, share: list, level: float):
    return next((M for M, s in zip(ms, share) if s >= level), "all")


def top_stats(recs: list, rows: list, n_layers: int) -> dict:
    """Over each item's top 256 events by score: distinct (L, n), the split by layer, the share at the deciding row, recurrence of (L, n)
    over items and the share of the total score on the 100 most recurring."""
    by_item = collections.defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    last = {r["id"]: r["rows"] - 1 for r in recs}
    distinct = {i: {(e["L"], e["n"]) for e in ev} for i, ev in by_item.items()}
    recur = collections.Counter(x for s in distinct.values() for x in s)
    top = {x for x, _ in recur.most_common(RECUR)}
    total = sum(e["score"] for ev in by_item.values() for e in ev)
    on_top = sum(e["score"] for ev in by_item.values() for e in ev if (e["L"], e["n"]) in top)
    at_last = [sum(e["r"] == last[i] for e in ev) / len(ev) for i, ev in by_item.items()]
    score_last = [sum(e["score"] for e in ev if e["r"] == last[i]) / sum(e["score"] for e in ev) for i, ev in by_item.items()]
    return {"items": len(by_item), "distinct_L_n_mean": mean([len(s) for s in distinct.values()]),
            "distinct_L_n_per_item": {i: len(s) for i, s in distinct.items()},
            "by_layer_count": [sum(e["L"] == L for ev in by_item.values() for e in ev) for L in range(n_layers)],
            "by_layer_score": [sum(e["score"] for ev in by_item.values() for e in ev if e["L"] == L) for L in range(n_layers)],
            "deciding_row_count_share_mean": mean(at_last), "deciding_row_score_share_mean": mean(score_last),
            "distinct_L_n_over_items": len(recur), "top_recurring": [[L, n, c] for (L, n), c in recur.most_common(RECUR)],
            "score_share_on_top_recurring": on_top / total, "score_total": total}


def overlap(rows: list, recs: dict, n_layers: int, width: int) -> dict:
    """Per item both donors hold: |A ∩ B| of F's and P0's top 256 at (L, r, n) and at (L, n), against a·b/U for random sets of the same
    sizes (U every event of the item, or every (L, n))."""
    sets = collections.defaultdict(dict)
    for r in rows:
        sets[r["item"]].setdefault(r["donor"], []).append((r["L"], r["r"], r["n"]))
    per = {}
    for i, s in sets.items():
        if set(s) != set(DONORS):
            continue
        a, b = set(s["F"]), set(s["S+P0"])
        a2, b2 = {(L, n) for L, _, n in a}, {(L, n) for L, _, n in b}
        events = n_layers * recs[i] * width
        per[i] = {"Lrn": len(a & b), "Lrn_expected": len(a) * len(b) / events, "Ln": len(a2 & b2),
                  "Ln_expected": len(a2) * len(b2) / (n_layers * width), "Ln_sizes": [len(a2), len(b2)]}
    keys = ("Lrn", "Lrn_expected", "Ln", "Ln_expected")
    return {"items": len(per), "mean": {k: mean([v[k] for v in per.values()]) for k in keys} if per else None, "per_item": per}


# ------------------------------------------------------------------------------------------------ the job
class Job:
    def __init__(self, a, out, lib, models: dict, otok, items: dict, rows: dict):
        self.a, self.out, self.lib, self.models, self.otok, self.items, self.rows = a, out, lib, models, otok, items, rows
        self.Z = lib.core.score
        self.parse, self.chosen, self.dropped, self.clean, self.tq = {}, {}, {}, {"S": {}, "F": {}, "S+P0": {}}, {}
        self.c_recs, self.top_rows, self.gates, self.rate, self.passes = {d: [] for d in DONORS}, [], {}, {}, 0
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
        must have been called once per body layer."""
        m = self.models[name]
        q = self.token(iid) if name == "O" else self.p(iid)          # before any hook: S's parse runs S
        if hooks is None:
            return read_token(m, q) if name == "O" else read(self.lib, m, q)
        with hooks:
            r = read_token(m, q) if name == "O" else read(self.lib, m, q)
        assert hooks.calls == self.n_layers, (type(hooks).__name__, hooks.calls, self.n_layers)
        return r

    def token(self, iid: str) -> tuple:
        if iid not in self.tq:
            self.tq[iid] = token_input(self.otok, self.Z, self.items[iid], self.p(iid)[2]["deciding_offset"])
        return self.tq[iid]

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
                return torch.equal(own, mask)
            return ok
        self.chosen["F"], self.dropped["F"] = choose(order, task_of, eligible["F"], same_parse("F"), self.a.n_items)
        first = set(self.chosen["F"])
        order_p = [i for i in order if i in first] + [i for i in order if i not in first]
        self.chosen["S+P0"], self.dropped["S+P0"] = choose(order_p, task_of, eligible["S+P0"], same_parse("S+P0"), self.a.n_items)
        self.out.save("items", {
            "eligible": {k: len(v) for k, v in eligible.items()}, "chosen": self.chosen, "dropped_parse_differs": self.dropped,
            "chosen_by_task": {k: dict(collections.Counter(task_of[i] for i in v)) for k, v in self.chosen.items()},
            "both_donors": sorted(set(self.chosen["F"]) & set(self.chosen["S+P0"])),
            "j_star": {i: self.p(i)[2]["deciding_offset"] for i in self.parse}, "rows": {i: int(self.p(i)[1][0].sum()) for i in self.parse},
            "selection_forwards": self.passes, "seconds_per_forward": {k: round(mean(v), 4) for k, v in self.rate.items()}}, t0)

    def plan(self) -> None:
        """Forward and backward counts per part (as the code below runs them), with minutes at the assumed seconds and at the seconds per
        forward the selection measured (a backward pass taken as three forwards)."""
        nF, nP, k = len(self.chosen["F"]), len(self.chosen["S+P0"]), self.a.a_items
        union = len(set(self.chosen["F"]) | set(self.chosen["S+P0"]))
        count = {"items": {"forwards": self.passes, "backwards": 0},
                 "A": {"forwards": 4 + len(DONORS) * k * 5 + k * 2 + union + nF + nP + len(PART_B) * 3, "backwards": 0},
                 "B": {"forwards": len(PART_B) * nF * (1 + 2 * len(CONDITIONS)), "backwards": 0},
                 "C": {"forwards": (nF + nP) * (2 + len(self.ms) * len(RANKINGS)), "backwards": nF + nP}}
        assumed = {"forward_s": 0.1, "backward_s": 0.3}
        fw, bw = sum(c["forwards"] for c in count.values()), sum(c["backwards"] for c in count.values())
        measured = max(mean(v) for v in self.rate.values())
        self.out.save("plan", {"count": count, "forwards": fw, "backwards": bw, "assumed": assumed,
                               "minutes_assumed": round((fw * assumed["forward_s"] + bw * assumed["backward_s"]) / 60, 1),
                               "minutes_at_measured_forward": round((fw + 3 * bw) * measured / 60, 1), "measured_forward_s": measured}, time.time())

    # -------------------------------------------------------------------- part A
    def part_a(self) -> bool:
        t0 = time.time()
        self.gates["0 every donor has items for checks 2 to 4"] = all(len(self.chosen[d]) >= self.a.a_items for d in DONORS)
        first = self.chosen["F"][0]
        dec = {}
        for name in ("S", "F", "S+P0", "O"):
            cap = Capture(self.models[name])
            self.read(name, first, cap)
            dec[name] = decomposition(cap, self.w(name))
        self.gates["1 per-neuron writes sum to the MLP output"] = all(v < TOL_SUM for v in dec.values())
        a2, a3, a4 = {}, {}, {}
        S, F = self.models["S"], self.models["F"]

        def every(cap, value: bool):
            return torch.full((self.n_layers, *cap.a[0].shape), value, dtype=torch.bool, device=cap.a[0].device)
        for donor in DONORS:
            for iid in self.chosen[donor][:self.a.a_items]:
                cap = Capture(self.models[donor])
                rd = self.read(donor, iid, cap)
                r0 = self.read("S", iid)["logodds"]
                none = self.read("S", iid, Hybrid(S, cap.a, self.w(donor), every(cap, False)))
                full = self.read("S", iid, Hybrid(S, cap.a, self.w(donor), every(cap, True)))
                direct = self.read("S", iid, Replace(S, cap.out))
                a2[f"{donor}:{iid}"] = abs(none["logodds"] - r0)
                a4[f"{donor}:{iid}"] = {"gap": abs(full["logodds"] - direct["logodds"]), "all": full["logodds"], "direct": direct["logodds"],
                                        "host": r0, "donor": rd["logodds"]}
        for iid in self.chosen["F"][:self.a.a_items]:
            cap = Capture(F)
            rf = self.read("F", iid, cap)
            a3[iid] = abs(self.read("F", iid, Hybrid(F, cap.a, self.w("F"), every(cap, True)))["logodds"] - rf["logodds"])
        self.gates["2 empty set leaves S"] = all(v < TOL for v in a2.values())
        self.gates["3 F's every event into F leaves F"] = all(v < TOL for v in a3.values())
        self.gates["4 every event equals the donor's MLP outputs written in"] = all(v["gap"] < TOL for v in a4.values())
        agree = {}
        for iid in sorted(set(self.chosen["F"]) | set(self.chosen["S+P0"])):
            r = self.clean["S"][iid] = self.read("S", iid)
            agree[f"S:{iid}"] = r["pick"] == self.p(iid)[2]["wrong_class"]
        for donor in DONORS:
            for iid in self.chosen[donor]:
                r = self.clean[donor][iid] = self.read(donor, iid)
                agree[f"{donor}:{iid}"] = r["pick"] == self.p(iid)[2]["class"]
        self.gates["5 clean picks agree with the stored rows"] = all(agree.values())
        a6 = {}
        for name in PART_B:
            sc = Scales(self.models[name])
            clean = self.read(name, first, sc)
            for held in (False, True):
                r = self.read(name, first, Sparse(self.models[name], "none", self.keep, {}, sc.s if held else None))
                a6[f"{name}:{'held' if held else 'free'}"] = abs(r["logodds"] - clean["logodds"])
        self.gates["6 part B hooks with nothing zeroed leave the readout"] = all(v < TOL for v in a6.values())
        self.out.save("part_a", {"gates": self.gates, "tolerance": TOL, "tolerance_sum": TOL_SUM, "1_decomposition": dec, "2_empty": a2,
                                 "3_identity_F": a3, "4_two_paths": a4, "5_agree": agree, "6_partB_none": a6,
                                 "pass": all(self.gates.values())}, t0)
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
                sc = Scales(m)
                clean = self.read(name, iid, sc)
                rows = len(self.token(iid)[0]) if name == "O" else int(self.p(iid)[1][0].sum())
                rand = self.random_sets(rows, SEED + k)
                rec = {"id": iid, "model": name, "rows": rows, "clean": clean["logodds"], "clean_pick": clean["pick"]}
                for how in CONDITIONS:
                    for held in (False, True):
                        r = self.read(name, iid, Sparse(m, how, self.keep, rand, sc.s if held else None))
                        rec[f"{how}:{'held' if held else 'free'}"] = {"logodds": r["logodds"], "kl": kl(clean, r), "pick": r["pick"]}
                recs.append(rec)
                with (self.out.path / "partB_items.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            self.out.save("part_b_progress", {"items_done": k + 1, "of": len(self.chosen["F"])}, t0)
        cells = {}
        for name in PART_B:
            mine = [r for r in recs if r["model"] == name]
            cells[name] = {"clean_logodds_mean": mean([r["clean"] for r in mine])}
            for how in CONDITIONS:
                for side in ("free", "held"):
                    key = f"{how}:{side}"
                    ok = [r for r in mine if math.isfinite(r[key]["logodds"]) and math.isfinite(r[key]["kl"])]
                    cells[name][key] = {"finite": len(ok), "of": len(mine), "kl_mean_finite": mean([r[key]["kl"] for r in ok]) if ok else None,
                                        "logodds_mean_finite": mean([r[key]["logodds"] for r in ok]) if ok else None,
                                        "clean_logodds_mean_finite": mean([r["clean"] for r in ok]) if ok else None,
                                        "pick_unchanged": mean([r[key]["pick"] == r["clean_pick"] for r in mine])}
        self.out.save("part_b", {"keep": self.keep, "width": self.width, "items": len(self.chosen["F"]), "cells": cells,
                                 "kl_units": "nats; Bolmo: folded 260-id next-byte distribution; O: next-token distribution",
                                 "held": "post_feedforward_layernorm's 1/RMS per layer and row fixed at the clean run's value; a read whose "
                                         "logits are not finite is counted in `finite` and left out of the means"}, t0)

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
        assert shape[1] == int(p[1][0].sum()), f"{iid}: the body ran on {shape[1]} rows, the parse has {int(p[1][0].sum())} patches"
        keys = {"score": sc.flatten(), "size": sz.flatten(),
                "random": torch.rand(sc.numel(), generator=torch.Generator().manual_seed(SEED + 1000 * DONORS.index(donor) + k)).to(sc.device)}
        k_top = max(self.ms[-1], TOP)
        assert k_top < sc.numel(), (k_top, sc.numel())
        top = {name: torch.topk(v, k_top).indices for name, v in keys.items()}
        by = {name: [self.read("S", iid, Hybrid(S, cap.a, w_d, events_of(top[name][:M], shape)))["logodds"] for M in self.ms] for name in RANKINGS}
        every = self.read("S", iid, Hybrid(S, cap.a, w_d, torch.ones(shape, dtype=torch.bool, device=sc.device)))
        idx = top["score"][:TOP]
        R, W = shape[1], shape[2]
        A_d, A_h = torch.stack([cap.a[L] for L in sorted(cap.a)]).flatten(), torch.stack([a_h[L] for L in sorted(a_h)]).flatten()
        flat = sc.flatten()
        for i, ad, ah, s in zip(idx.tolist(), A_d[idx].tolist(), A_h[idx].tolist(), flat[idx].tolist()):
            self.top_rows.append({"item": iid, "donor": donor, "L": i // (R * W), "r": i // W % R, "n": i % W,
                                  "sign_a_d": (ad > 0) - (ad < 0), "a_d": ad, "a_h": ah, "score": s})
        it, x = self.items[iid], p[0]
        return {"id": iid, "task": it["task"], "donor": donor, "j_star": p[2]["deciding_offset"], "rows": R, "events": sc.numel(),
                "readout_host": self.clean["S"][iid]["logodds"], "readout_donor": rd["logodds"], "readout_all": every["logodds"], "by_M": by,
                "first_order_all": float(flat.sum()), "grad_forward_logodds": lo_grad, "grad_forward_gap": abs(lo_grad - self.clean["S"][iid]["logodds"]),
                "grad_expression_gap": abs(lo_grad - lo_check), "prompt_tail": it["context"][-80:], "gold": it["gold"],
                "gold_byte": p[2]["deciding_gold_byte"], "picks": {"host": self.clean["S"][iid]["pick"], "donor": rd["pick"], "all": every["pick"]},
                "input_bytes": int(x.shape[1])}

    def part_c(self, donor: str) -> None:
        t0 = time.time()
        for k, iid in enumerate(self.chosen[donor]):
            rec = self.cross(donor, k, iid)
            self.c_recs[donor].append(rec)
            with (self.out.path / "partC_items.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.out.rows("top256", self.top_rows)
            self.out.save(f"part_c_{donor}_progress", {"items_done": k + 1, "of": len(self.chosen[donor]),
                                                       "last": {key: rec[key] for key in ("id", "readout_host", "readout_donor", "readout_all")}}, t0)
        recs = self.c_recs[donor]
        r0, ra, rd = (mean([r[key] for r in recs]) for key in ("readout_host", "readout_all", "readout_donor"))
        out = {"items": len(recs), "readout_host_mean": r0, "readout_all_mean": ra, "readout_donor_mean": rd,
               "ceiling_share_of_donor_advantage": (ra - r0) / (rd - r0), "first_order_all_mean": mean([r["first_order_all"] for r in recs]),
               "grad_forward_gap_max": max(r["grad_forward_gap"] for r in recs), "grad_expression_gap_max": max(r["grad_expression_gap"] for r in recs)}
        for name in RANKINGS:
            means = [mean([r["by_M"][name][i] for r in recs]) for i in range(len(self.ms))]
            share = [(v - r0) / (ra - r0) for v in means]
            out[name] = {"M": self.ms, "readout_mean": means, "share": share, "smallest_M": {str(t): smallest(self.ms, share, t) for t in LEVELS}}
        out["top256"] = top_stats(recs, [r for r in self.top_rows if r["donor"] == donor], self.n_layers)
        self.out.save(f"part_c_{donor}", out, t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/tails")
    ap.add_argument("--dev", required=True, help="the dev items, an S3 URI or a local path")
    ap.add_argument("--rows-s", required=True, help="S's stored decode rows on dev (items.parquet), S3 or local")
    ap.add_argument("--rows-f", required=True, help="F's stored decode rows on dev")
    ap.add_argument("--rows-p0", required=True, help="S + P0's stored decode rows on dev")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, written for S (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--n-items", type=int, default=48, help="items per donor")
    ap.add_argument("--a-items", type=int, default=2, help="items per donor for part A's checks 2 to 4")
    ap.add_argument("--ms", default=MS, help="the counts M of top events added, increasing; every event is read after them")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    import pandas as pd
    from infra.aws_pg.jobs.bytegraft_look2 import Out, fetch_patch, read_bytes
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
    sp = M.load("stage1_1b", device=lib.cfg["device"])
    M.load_state(sp, M.apply(s_state, p0))
    known = lib.known_s_rows(list(rows["S"].values()))
    models = {"S": s, "F": f, "S+P0": sp, "O": o}
    dtypes = {k: sorted({str(q.dtype) for q in m.parameters()}) for k, m in models.items()}
    assert all(v == ["torch.float32"] for v in dtypes.values()), dtypes
    out.save("models", {"p0": a.p0, "p0_N": n_p0, "p0_ops": len(p0.ops), "S+P0_root": M.state_root(M.state_of(sp)), "dtypes": dtypes,
                        "S_rows_recorded": known, "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)}, t0)
    job = Job(a, out, lib, models, otok, items, rows)
    job.choose()
    job.plan()
    if not job.part_a():
        out.m["status"] = "stopped: part A " + ", ".join(k for k, v in job.gates.items() if not v)
        out.save("summary", {"stopped": out.m["status"]}, time.time())
        raise RuntimeError(out.m["status"])
    job.part_b()
    for donor in DONORS:
        job.part_c(donor)
    out.save("overlap", overlap(job.top_rows, {r["id"]: r["rows"] for r in job.c_recs["F"] + job.c_recs["S+P0"]}, job.n_layers, job.width),
             time.time())
    out.m["status"] = "ok"
    out.save("summary", {"F": {k: out.m["steps"]["part_c_F"][k] for k in ("readout_host_mean", "readout_all_mean", "readout_donor_mean")},
                         "S+P0": {k: out.m["steps"]["part_c_S+P0"][k] for k in ("readout_host_mean", "readout_all_mean", "readout_donor_mean")}},
             time.time())
    print("BYTEGRAFT_TAILS_OK", flush=True)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
