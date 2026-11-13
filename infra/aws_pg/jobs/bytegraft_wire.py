"""BYTEGRAFT `wire`: a scoring service where a candidate join is data. A spec is a JSON list of parts composed in one host forward:
- {"part": "weights", "pairs": [[hl, hh, fl, fh], ...], "scale": s}: host head (hl, hh) at the deciding rows uses F head (fl, fh)'s
  attention weights, moved onto the host's rows by route_1's rule (`bytegraft_route.key_map`), over the host's own values and o_proj
  (`WeightsSwap`); with a scale other than 1 the head's output is its own plus s times (that output minus its own); the weights parts of
  a spec are merged and no host head may appear twice;
  The controls: "donor": "S" takes S's weights (the donor without the skill) in place of F's; "other": true (decode only, every part of
  a weights-only spec) has the donors read another item of the task, rows matched from the end of the last line (route_1's w_other);
- {"part": "heads", "set": [[l, h], ...]}: select's carry of F's head outputs (`LandedHybrid`; on main only, for known answers);
- for stacking: {"part": "out", "map": "U"|"proc", "layers": [...], "scale": s}, the difference form of dF_U / dF_proc (F minus S through
  the map, added after the host's post-attention norm at the deciding rows) at those layers (`DiffHybrid`); {"part": "direct", "map":
  "U"|"proc", "scale": s}, the same vectors over all layers written once at the final norm's input (`FinalAdd`); {"part": "rot",
  "layer": l, "scale": s}, the residual rotation dR_l (`ResidAdd`). These three need a separately trained host (H). On a host of another
  family (Pythia) out and direct take map U only, fitted over the tokens both vocabularies spell with the same bytes (`other_u_map`), and
  out names its layers as [F layer, host layer] pairs ({"part": "out", "map": "U", "layers": [[fl, hl], ...], "scale": s}; the default
  map is `proportional_layers`, F layer l to host layer floor(l * 24 / 16 + 1/2) on Pythia); out writes at the host's attention output
  (`NeoXWrites`), direct at its final norm's input; rot is refused there.
Request kinds: `score` (select's scorer on this host's fit items, teacher-forced at the host's first departure; on a Yes or No task at
the first answer token of a balanced set on which F is right, `yes_no_fit`, where the host alone is right on some: `share` and `exact`
are not gains, and every score result carries the host alone's beside them), `decode` (free-running
strict accuracy on 40 dev edit items, the same on every host: per task the last 10 of select's seeded order, checked at start to be
outside this host's fit items; ids saved), `match` (the published matching rule: on the fit items at the deciding rows, the cosine
between each host head's attention-weight row and each donor head's row moved onto the host's rows, averaged over items and rows, for F
and for S; also with key row 0 (BOS) removed from both rows, and with only the keys of the item's last line; 256 × 256 each, rows host
heads, columns donor heads, index layer * 16 + head; in the response and out/match.json),
`screen` (the first-order gain in the fit score from giving host head i F head j's weights, `screen`, computed once at start; the same
layout under "F"; in the response and out/screen.json).
`count` (right counts on a decode list, check, select, test or fresh, from one teacher-forced pass per item and spec read by bytes,
`count_items`; per task; one row per item at out/counts/<id>.jsonl; "donor": "S" and "other": true taken).
`seq` and `exact` read the target (gold + closing) by bytes (`measure`, `by_bytes`): a closing written together with what follows
counts, and a target spelled in other tokens is scored wrong and counted (`other_tokens`).
Everything on F's and S's side of a fit item is computed once at start (F's moved weights for every head, the mapped differences for
every map and layer, the rotated residual differences, F's head placement), so a scored spec is one host forward per fit item with hooks
that write stored tensors. Every scored or decoded spec is appended to `out/board.jsonl`. Requests and responses go through select's
store layout (`requests/<requester>--<id>.json`, `responses/...`; `stop.json` under the run's own prefix; an idle limit); one run-level
cap on scored specs. Known answers at start, each stopping the service when it fails: 1 the empty spec is the host alone; on main, 3 heads
reproduce select_1's reference scores and 4 identity weights pairs for all 256 heads reproduce route_1's w_only texts on 10 items; on H,
2a to 2c out U, direct proc and rot 11 reproduce diff_1's and diff_3h's stored texts on 10 items; on both, 5 (real models only: the
stand-in models' scores sit at float32 resolution for it) the screen equals the central difference of the score in the weights scale at
its 3 pairs of largest estimate, 6 a crossed pair (host 13 2 from F 12 6) writes into host head 13 2's slice of o_proj's input exactly
F's moved weights times that head's values, recomputed independently, and 7 the decode items are outside this host's fit items. Beside
them, the screen's estimate and the true score for 20 single pairs with their rank correlation (a readout, no threshold).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import difflib
import hashlib
import inspect
import io
import json
import pathlib
import random
import time

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_heads as H
from infra.aws_pg.jobs import bytegraft_join as BJ
from infra.aws_pg.jobs import bytegraft_route as R
from infra.aws_pg.jobs import bytegraft_select as SEL
from infra.aws_pg.jobs import bytegraft_tails as T
from infra.pg import bytegraft_bench_client as BC
from infra.pg import bytegraft_items as IT
from infra.pg import bytegraft_models as MS
from infra.pg import bytegraft_score as ZS
from infra.pg import bytegraft_wire_client as WC

MAPS = ("U", "proc")
# Join.decode passes another item only for conditions whose DIFFS mode ends in "other"; WireJoin.host takes "wire_other" before any DIFFS
# dispatch, so this entry only lets decode pass the other item through (as bytegraft_route's "w_other").
BJ.DIFFS["wire_other"] = (None, "all", "wire_other")
DEC_ITEMS = 40                  # the decode list "check": the last 10 per task of select's order
SELECT_ITEMS = 120              # the decode list "select": the 30 per task before them
KA_ITEMS = 10
KA3_TOL = 1e-4                  # on select_1's reference scores (3.904 and 0.562), four orders below them
CACHE_BUDGET = 12 * 2 ** 30     # bytes the fit items' cache (both views' vectors, the host's prefix keys and values) may take at the real shapes
KV_TOL = 1e-4                   # known answers 8 and 9: the largest gap in an item's gold log-odds between two ways of computing it
BATCH = 32                      # weights-only specs scored in one forward per item (`score_batch`)
KV_ITEMS = 10                   # known answers 8 and 9: the first fit items they read (7 minutes on all 80 with the float64 pass)
FD_EPS, FD_REL, FD_ABS = 1e-2, 0.05, 2e-4      # known answer 5: the scale step, and |difference − estimate| ≤ FD_REL |estimate| + FD_ABS
FD_ROOM = 10 * FD_ABS           # known answer 5 needs a largest |estimate| at least this, or the rule could not fail
FD_PAIRS, READ_PAIRS = 3, 20
CROSS, CROSS_TOL = [13, 2, 12, 6], 1e-4         # known answers 6 and 13: the crossed pair and the relative gap allowed
SHARED_PER_DIM = 2              # the U map of a host of another family: fit rows (shared tokens) per host coordinate, at least
ZERO_ITEMS = 3                  # known answers 20 and 21: fit items with deciding rows
SUM_TOL = 1e-5                  # known answer 14: |the moved weights' row sum − 1|
IDENT_K, IDENT_ABS, IDENT_CEIL, RULE_ROOM = 4.0, 1e-6, 1e-2, 100.0    # known answer 13: the multiple of the float32 error, its floor, the ceiling, the failing readings' room
IDENT64_TOL = 1e-9              # known answer 13: the adapter's float64 recomputation against the module's own float64 re-run
# known answers 8 and 9, measured: PROBE_ITEMS fit items and PROBE_SPECS specs scored in float32 and with the whole host in float64; in
# float64 the cached (batched) path must equal the full forward (cached) within EXACT64; in float32 the gap must stay within NOISE_K
# times the host's own float32 error per item (its float32 full forward against its float64 one) plus NOISE_ABS, below ITEM_CEIL; the
# float32 error of a score (a mean over the probe items) must stay below SCORE_CEIL (single pairs on H scored up to 0.5, seq gains per
# greedy step were 0.01 to 0.1); the wrong inputs (another item's cache; specs in reverse order) must miss by NOISE_ROOM times the allowance.
PROBE_ITEMS, PROBE_SPECS, EXACT64, NOISE_K, NOISE_ABS, ITEM_CEIL, SCORE_CEIL, NOISE_ROOM = 8, 5, 1e-9, 8.0, 1e-5, 1e-2, 1e-3, 10.0
IDENT_ITEMS = 20                # known answer 13: token lists checked at every layer
TEXT_ITEMS = 5                  # known answer 1: check items decoded both with the empty spec and plainly
CROSS_ALL = [CROSS, [13, 2, 12, 6, 0.3], [13, 2, [[12, 6, 0.7], [11, 3, 0.3]], 0.5]]     # also scaled, and a scaled mixture
CROSS_ADD = [13, 2, 12, 6, 0.5]                                                             # and in add mode
MIX_ONE = [[10, 7, 12, 8], [13, 2, 12, 6], [10, 3, 12, 6]]       # known answer 10: each beside its mixture with one weight of 1
KA2 = {"dF_U": [{"part": "out", "map": "U", "layers": list(range(16)), "scale": 1.0}], "P1H_proc": [{"part": "direct", "map": "proc", "scale": 1.0}],
       "dR_11": [{"part": "rot", "layer": 11, "scale": 1.0}]}


def pair_reason(q, host_layers: int = 16, host_heads: int = 16):
    """None for a valid weights pair, else the reason. Forms: [hl, hh, fl, fh], [hl, hh, fl, fh, s], [hl, hh, [[fl, fh, c], ...]],
    [hl, hh, [[fl, fh, c], ...], s]; host layers in 0..host_layers − 1, host heads in 0..host_heads − 1, F's layers and heads in 0..15;
    mixture weights c non-negative, summing to 1, each F head once."""
    head = lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 16      # noqa: E731
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)      # noqa: E731
    forms = (f"a pair is [hl, hh, fl, fh], [hl, hh, fl, fh, s], [hl, hh, [[fl, fh, c], ...]] or [hl, hh, [[fl, fh, c], ...], s], host layers "
             f"in 0..{host_layers - 1}, host heads in 0..{host_heads - 1}, F's layers and heads in 0..15")
    if not (isinstance(q, list) and len(q) >= 3 and isinstance(q[0], int) and not isinstance(q[0], bool) and 0 <= q[0] < host_layers
            and isinstance(q[1], int) and not isinstance(q[1], bool) and 0 <= q[1] < host_heads):
        return forms
    if isinstance(q[2], list):
        t = q[2]
        if len(q) not in (3, 4) or (len(q) == 4 and not num(q[3])) or not t or \
                not all(isinstance(x, list) and len(x) == 3 and head(x[0]) and head(x[1]) and num(x[2]) and x[2] >= 0 for x in t):
            return forms
        if abs(sum(x[2] for x in t) - 1.0) > 1e-6:
            return "a mixture's weights sum to 1"
        if len({(x[0], x[1]) for x in t}) != len(t):
            return "an F head appears once in a mixture"
        return None
    return None if len(q) in (4, 5) and head(q[2]) and head(q[3]) and (len(q) == 4 or num(q[4])) else forms


def pair_terms(q, scale: float) -> tuple:
    """(hl, hh, [(fl, fh, c), ...], s) of a valid weights pair; s is the pair's own scale, else the part's `scale`."""
    if isinstance(q[2], list):
        return q[0], q[1], [tuple(x) for x in q[2]], float(q[3]) if len(q) == 4 else scale
    return q[0], q[1], [(q[2], q[3], 1.0)], float(q[4]) if len(q) == 5 else scale


def pair_weights(vec: dict, terms: list, donor: str = "F"):
    """Σ c · the donor's moved weights over the pair's donor heads (one term with c = 1: those weights exactly); F's, or S's (`sw`); or
    the oracle's one-hot weights (`oracle_weights`; its rows not set are left to the head's own, by `pair_rows`)."""
    if donor == "oracle":
        return oracle_weights(vec)
    key = {"F": "fw", "S": "sw"}[donor]
    return sum(c * vec[key][fl][fh] for fl, fh, c in terms)


def pair_rows(vec: dict, donor: str = "F"):
    """The deciding rows (indices into vec["rows"]) a pair writes: all of them (None), or for the oracle the rows its pointer sets."""
    return vec["oracle"]["set"] if donor == "oracle" else None


def token_sources(line: bytes, target: bytes, ends: list, t_starts: set, t_ends: set) -> list:
    """The oracle's alignment of `target` (the gold through its closing, its tokens ending at the byte offsets `ends`) with `line` (the
    prompt's last line, whose host tokens start at the offsets `t_starts` and end at `t_ends`), token by token in order. A source is an
    occurrence of the gold token's bytes that starts at a host token's start and ends at a host token's end (whole tokens: " a" cannot
    land inside " and", nor a piece inside a word). The sentence segment is the quoted segment of the line (quotes paired from the line's
    start) whose matching blocks with the target hold the most bytes, ties to the later (on a swap the longest single block can be a
    swapped word in the instruction's quotes: ' mouth "' shares 7 bytes as one block, the sentence 6). A cursor starts at the segment's start; each gold token
    takes its next source at or after the cursor, which then moves past it; else a source inside the sentence segment (a swapped word the
    cursor has passed) and the cursor stays; else its first source in the line (an inserted or substituted word sits in the instruction);
    else none. The review of f2cb45be1 found the earlier rule, bytes with no token boundary and first matches anywhere, wrong on swaps.
    [line offset of each token's source, or None]."""
    quotes = [i for i, c in enumerate(line) if c == ord('"')]
    segs = [(quotes[i] + 1, quotes[i + 1] + 1) for i in range(0, len(quotes) - 1, 2)] or [(0, len(line))]      # quoted segments, closing quote kept
    share = lambda g: sum(b_.size for b_ in difflib.SequenceMatcher(None, line[g[0]:g[1]], target, autojunk=False).get_matching_blocks())      # noqa: E731
    s0, s1 = max(reversed(segs), key=share)          # the sentence: the quoted segment matching the most target bytes (ties: the later)

    def aligned(piece: bytes, lo: int, hi: int) -> int:
        k = line.find(piece, lo, hi)
        while k >= 0 and not (k in t_starts and k + len(piece) in t_ends):
            k = line.find(piece, k + 1, hi)
        return k
    cur, out, at = s0, [], 0
    for e in ends:
        piece = target[at:e]
        k = aligned(piece, cur, len(line))
        if k >= 0:
            cur = k + len(piece)
        else:
            k = aligned(piece, s0, s1)
            k = k if k >= 0 else aligned(piece, 0, len(line))
        out.append(k if k >= 0 else None)
        at = e
    return out


def oracle_pointer(J, ids: list, n_prompt: int, context: str, target: bytes, rows: list) -> dict:
    """The oracle's pointer, the object step 41 tests (it uses the gold: a control, never a method). `target` is the gold through its
    closing (the strictified gold); `ids` the prompt and the answer's tokens so far; `rows` the deciding rows. The source is the prompt's
    last line (the instruction and the sentence to edit), as bytes, aligned with `target` token by token by `token_sources` (the host
    tokenizer's tokens of `target`; a source runs over whole host tokens of the line). At deciding row r the bytes written so far are those of ids[n_prompt:r + 1]; if they are not a prefix
    of `target` (the host has left the gold), or the whole target is written, the pointer is not set. Otherwise the piece about to be
    written runs from that offset to the end of the target token that holds it, and its source span is that token's source moved by the
    offset within the token (the whole token when the host writes the gold's own tokens); a token with no source leaves the pointer
    unset. The pointed host row is the row whose token holds the span's last byte (the last-byte rule that moves F's weights). ({"set":
    [indices into rows], "to": [pointed host row for each], "src": [the span in the line], "piece": [its bytes], "T": len(ids)})."""
    ctx = context.encode("utf-8")
    start = ctx.rindex(b"\n") + 1 if b"\n" in ctx else 0
    line, spans = ctx[start:], H.token_spans(ids, J.to_bytes)
    ends, at = [], 0
    for t in J.otok.encode(target.decode("utf-8"), add_special_tokens=False):
        at += len(J.to_bytes[t])
        ends.append(at)
    assert at == len(target), "the target's tokens do not rebuild its bytes"
    line_tokens = [(a_ - start, b_ - start) for a_, b_ in spans[1:n_prompt] if a_ >= start]      # the host's tokens of the last line
    srcs = token_sources(line, target, ends, {a_ for a_, _ in line_tokens}, {b_ for _, b_ in line_tokens})
    out = {"set": [], "to": [], "src": [], "piece": [], "T": len(ids)}
    for i, r in enumerate(rows):
        written = b"".join(J.to_bytes[t] for t in ids[n_prompt:r + 1])
        if not target.startswith(written) or len(written) >= len(target):
            continue
        off = len(written)
        k = next(x for x, e in enumerate(ends) if e > off)
        if srcs[k] is None:
            continue
        s0 = srcs[k] + off - (ends[k - 1] if k else 0)
        piece = target[off:ends[k]]
        last = start + s0 + len(piece) - 1
        p = next(j for j, (a_, b_) in enumerate(spans) if a_ <= last < b_)
        assert p <= r, (p, r)
        out["set"].append(i)
        out["to"].append(p)
        out["src"].append((s0, s0 + len(piece)))
        out["piece"].append(piece.decode("latin-1"))
    return out


def oracle_weights(vec: dict):
    """[rows, T]: one-hot at the pointed host row for each deciding row the oracle's pointer sets (`oracle_pointer`), zeros elsewhere."""
    o = vec["oracle"]
    A = torch.zeros(len(vec["rows"]), o["T"])
    A[o["set"], o["to"]] = 1.0
    return A


def oracle_reason(p: dict):
    """None for a valid weights part with "donor": "oracle", else the reason: single pairs [hl, hh, 0, 0] or [hl, hh, 0, 0, s] (the
    donor head fields are zero: the oracle has no head), no add, no other."""
    if not all(isinstance(q, list) and len(q) in (4, 5) and q[2] == 0 and q[3] == 0 and not isinstance(q[2], bool) for q in p.get("pairs", [])):
        return "an oracle pair is [hl, hh, 0, 0] or [hl, hh, 0, 0, s]: the oracle has no donor head"
    if p.get("add", False) or p.get("other", False):
        return "the oracle takes no add and no other"
    return None


@torch.no_grad()
def oracle_checks(J, fit: list, heads: list) -> tuple:
    """Known answers 26a to 26d for the oracle (`oracle_pointer`) on OFF_ITEMS fit items with deciding rows, wired at the host heads
    `heads`, each with its registered input:
    (a) on a view whose pointer sets a row, the pointer emptied gives exactly the host alone (the input: the real pointer does not);
    (b) on the tokens, in both views: at every row the pointer sets, the line's bytes at the source span are the piece's, the pointed
    row's token ends exactly where the source ends, and the source starts at a token's start, found a second way from the tokens' byte
    ends (the input: every pointed row moved one back);
    (c) the pointer depends on the item: with each item's gold replaced by the next fit item's of the same task, it differs (run only
    where some gold differs from its replacement; the count readout beside it is in the start-up);
    (d) the written weights are one-hot and sum to 1, and a single wired head writes, at each set row, exactly the host's value vector at
    the pointed row (the input: the value one row earlier).
    Also the share of deciding rows at which the pointer is set. (passed per answer, the record)."""
    items = [it for it in fit if it["vec"]["rows"]][:OFF_ITEMS]
    for it in items:
        attach_oracle(J, it)
    spec = [{"part": "weights", "pairs": [[hl, hh, 0, 0] for hl, hh in heads], "donor": "oracle"}]
    views_ = [(it, vk, ids, golds) for it in items for vk, ids, golds in (("vec", it["ids"], [it["target"]]), ("vseq", it["ids_seq"], it["gold_ids"]))]

    def b_bad(shift: int) -> int:
        bad = 0
        for it, vk, ids, _ in views_:
            o, ctx = it[vk]["oracle"], it["item"]["context"].encode("utf-8")
            start = ctx.rindex(b"\n") + 1 if b"\n" in ctx else 0
            ends, at = [0], 0
            for t in ids[1:]:
                at += len(J.to_bytes[t])
                ends.append(at)                      # row k's token ends at ends[k] (row 0 is the beginning-of-text row)
            starts = set(ends[:-1])                  # each token starts where the one before it ends
            for (s0, s1), piece, to in zip(o["src"], o["piece"], o["to"]):
                k = to + shift                       # the pointed token ends exactly at the source's end, and the source starts at a token's start
                bad += not (ctx[start + s0:start + s1] == piece.encode("latin-1") and 1 <= k < len(ends) and ends[k] == start + s1 and start + s0 in starts)
        return bad
    it_a, vk_a, ids_a, g_a = next((v for v in views_ if v[0][v[1]]["oracle"]["set"]), (None,) * 4)
    assert it_a is not None, "known answer 26a: the pointer sets no row on these items"
    vec = it_a[vk_a]
    alone = J.run(ids_a, {"rows": []}, [], None, len(g_a))
    emptied = J.run(ids_a, dict(vec, oracle=dict(vec["oracle"], set=[], to=[])), spec, None, len(g_a))
    real = J.run(ids_a, vec, spec, None, len(g_a))
    W_, set_ = oracle_weights(vec), vec["oracle"]["set"]
    onehot = bool(((W_[set_] == 1).sum(-1) == 1).all() and ((W_[set_] == 0).sum(-1) == W_.shape[1] - 1).all() and torch.equal(W_[set_].sum(-1), torch.ones(len(set_))))
    hl, hh = heads[0]                                # (d) one wired head: its layer's input is untouched by the write, so the values are the plain forward's
    A_, O, dd = J.hostA, J.models["O"], J.hgeo[2]
    got = {}
    hk = A_.out_proj(A_.attn(A_.layers(O)[hl])).register_forward_hook(lambda m, a, o: got.__setitem__("z", a[0][0].detach().clone()))
    with contextlib.ExitStack() as es:
        es.callback(hk.remove)
        J.run(ids_a, vec, [{"part": "weights", "pairs": [[hl, hh, 0, 0]], "donor": "oracle"}], None, len(g_a))
    held = host_inputs(J, ids_a)[0]
    v = A_.values(A_.attn(A_.layers(O)[hl]), held[hl][0], J.hgeo[1])[:, hh].float()
    rows_ = [vec["rows"][j] for j in set_]
    written = got["z"][rows_][:, hh * dd:(hh + 1) * dd].float()
    d_gap, d_bad = rel(written, v[vec["oracle"]["to"]]), rel(written, v[[max(t - 1, 0) for t in vec["oracle"]["to"]]])
    shifted, differ = {}, []
    for it in items:
        at_ = next(i for i, x in enumerate(fit) if x is it)
        nxt = next((x for x in fit[at_ + 1:] + fit[:at_] if x["task"] == it["task"]), None)
        if nxt is not None and nxt["item"]["gold"] != it["item"]["gold"]:
            o2 = oracle_pointer(J, it["ids_seq"], it["n_prompt"], it["item"]["context"], (nxt["item"]["gold"] + J.Z.closing(nxt["item"])).encode("utf-8"), it["vseq"]["rows"])
            differ.append((o2["set"], o2["to"]) != (it["vseq"]["oracle"]["set"], it["vseq"]["oracle"]["to"]))
    n_rows = sum(len(it[vk]["rows"]) for it, vk, _, _ in views_)
    n_set = sum(len(it[vk]["oracle"]["set"]) for it, vk, _, _ in views_)
    passed = {"a": torch.equal(emptied, alone) and not torch.equal(real, alone), "b": b_bad(0) == 0 and b_bad(-1) > 0,
              "d": onehot and d_gap <= 1e-6 and d_bad > 1e-3}
    if differ:
        passed["c"] = any(differ)
    return passed, {"items": len(items), "heads": heads, "rows_set": n_set, "deciding_rows": n_rows, "share_set": n_set / max(n_rows, 1),
                    "a": {"view": f"{it_a['id']} {vk_a}", "rows_set": len(set_)}, "b": {"rows_failing": b_bad(0), "moved_one_back_failing": b_bad(-1)},
                    "c": {"items_with_another_gold": len(differ), "pointers_that_differ": sum(differ)},
                    "d": {"one_hot": onehot, "written_against_the_pointed_value": d_gap, "against_the_value_one_row_earlier": d_bad}}


SPELL_TASKS = ("spell", "spell_inverse")


def oracle_refused(tasks: tuple):
    """None, or why the oracle (a control for copying whole tokens) is not defined on a service of `tasks`: a Yes or No answer copies
    nothing; on the spell tasks the gold's letters (spell) or word (spell_inverse) are not whole host tokens of the prompt, so the pointer
    is unset almost everywhere and the oracle reads as the host alone (the review of 2828f39cb, N1)."""
    yn, sp = sorted(set(tasks) & set(ZS.YES_NO)), sorted(set(tasks) & set(SPELL_TASKS))
    why = ([f"on {', '.join(yn)} (a Yes or No answer) nothing is copied"] if yn else []) + \
        ([f"on {', '.join(sp)} the gold's letters or word are not whole host tokens of the prompt, so the pointer is unset almost everywhere"] if sp else [])
    return "the oracle is a control for copying whole tokens: " + "; ".join(why) if why else None


def task_reason(spec: list, tasks: tuple):
    """None, or why `spec` is refused on a service of `tasks` (`oracle_refused`)."""
    return oracle_refused(tasks) if uses_oracle(spec) else None


def uses_oracle(spec: list) -> bool:
    return any(isinstance(p, dict) and p.get("donor") == "oracle" for p in spec)


def attach_oracle(J, it: dict) -> None:
    """A fit item's oracle pointer in both views (`oracle_pointer`, the gold through its closing), kept beside the vectors."""
    target = (it["item"]["gold"] + J.Z.closing(it["item"])).encode("utf-8")
    for vk, ids in (("vec", it["ids"]), ("vseq", it["ids_seq"])):
        if "oracle" not in it[vk]:
            it[vk]["oracle"] = oracle_pointer(J, ids, it["n_prompt"], it["item"]["context"], target, it[vk]["rows"])


OTHER_FAMILY = {"pythia": ("pythia_1b4", "neox"), "smollm2": ("smollm2", "llama"), "dscoder": ("dscoder", "llama")}   # host: (model key, adapter)
UNSEEN = ("smollm2", "dscoder")      # hosts kept unseen for the swarm, with no known wiring: --exact-spec optional (known answers 16 and 22)
STOP_EVERY_S = 20.0                  # during a request, stop.json is read at most this often (--stop-every-s)


SITE_FROM, SITE_TO = ("resid", "attn", "mlp"), ("resid", "attn")


def site_reason(p: dict, host_layers: int):
    """None for a valid site part on a host of `host_layers` layers, else the reason (GRAFT step 42)."""
    integer = lambda v: isinstance(v, int) and not isinstance(v, bool)      # noqa: E731
    f, t = p.get("from"), p.get("to")
    if set(p) - {"part", "from", "to", "map", "scale", "donor", "other"}:
        return "a site part has part, from, to, map, scale, donor and other"
    if not (isinstance(f, dict) and set(f) == {"layer", "kind", "what"} and f["kind"] in SITE_FROM and f["what"] in ("F", "F-S") and integer(f["layer"])
            and (1 <= f["layer"] <= 16 if f["kind"] == "resid" else 0 <= f["layer"] < 16)):
        return ("from is {layer, kind, what}: kind resid (layer 1..16, the residual stream entering that layer; 16 is the input of F's final "
                "norm), attn or mlp (layer 0..15, the block's write into the residual); what F (F's value) or F-S (F minus S)")
    if not (isinstance(t, dict) and set(t) == {"layer", "kind"} and t["kind"] in SITE_TO and integer(t["layer"])
            and (0 <= t["layer"] <= host_layers if t["kind"] == "resid" else 0 <= t["layer"] < host_layers)):
        return (f"to is {{layer, kind}}: kind resid (layer 0..{host_layers}, the residual stream entering that layer; {host_layers} is the "
                f"final norm's input) or attn (layer 0..{host_layers - 1}, the attention block's write, where out writes)")
    if p.get("map") != "fit":
        return "map is fit (a ridge map fitted on ordinary prompts from the donor site to the host site)"
    if p.get("donor", "F") not in ("F", "S") or not isinstance(p.get("other", False), bool):
        return "donor is F or S (S in F's place: the control); other is true or false"
    if not isinstance(p.get("scale", 1.0), (int, float)) or isinstance(p.get("scale"), bool):
        return "scale is a number"
    return None


def site_parts(spec: list) -> list:
    return [p for p in spec if isinstance(p, dict) and p.get("part") == "site"]


def site_fit_key(p: dict) -> tuple:
    """The fitted map a site part reads: (the model the map is fitted from, its site kind and layer, the host site's kind and layer). A
    value of F goes through a map fitted from F's site; a difference F − S through one fitted from S's: S is the plain model the
    difference is taken against, and its rows are byte patches matched to the host's rows as F's are."""
    f, t = p["from"], p["to"]
    return ("F" if f["what"] == "F" else "S", f["kind"], f["layer"], t["kind"], t["layer"])


def site_id(p: dict) -> str:
    return json.dumps([p["from"], p["to"], p.get("donor", "F")], sort_keys=True)


def spec_reason(spec, host, kind: str = "score", host_layers: int = 16, host_heads: int = 16):
    """None for a valid spec for a request of `kind` on `host` ("H", "main", or a host of another family in OTHER_FAMILY, whose layer
    and head counts are `host_layers` and `host_heads`; True is main, False H), else the reason."""
    host = {True: "main", False: "H"}.get(host, host)
    host_is_main = host == "main"
    if not isinstance(spec, list):
        return "a spec is a list of parts"
    others = [isinstance(p, dict) and p.get("other", False) is True for p in spec]
    if any(others) and (kind not in ("decode", "count") or not all(others) or not all(p.get("part") in ("weights", "site") for p in spec)):
        return "other (the donor reads another item of the task) is for decode and count only, on every part of a spec of weights and site parts"
    if site_parts(spec):                             # a donor site through a fitted map into a host site (step 42), with weights parts or alone
        if host == "main":
            return "site writes through a map fitted to a separately trained host or one of another family (H, pythia or a Llama host), not main"
        if kind not in ("score", "count"):
            return "site is for score and count (and a greedy, which scores or counts)"
        if any(not isinstance(p, dict) or p.get("part") not in ("site", "weights") for p in spec):
            return "a spec with a site part holds site and weights parts only"
        why = next((w_ for w_ in (site_reason(p, host_layers) for p in site_parts(spec)) if w_ is not None), None)
        if why is not None:
            return why
        if len({site_id(p) for p in site_parts(spec)}) != len(site_parts(spec)):
            return "a site pair (from, to, donor) appears once in a spec"
        spec = [p for p in spec if p.get("part") != "site"]
        if not spec:
            return None
    if any(isinstance(p, dict) and p.get("part") == "donor_off" for p in spec):      # F's parts switched off, then the wiring as usual
        why = off_reason(spec, kind)
        if why is not None:
            return why
        spec = wiring_of(spec)
    if host in OTHER_FAMILY:                         # weights single pairs (scale; donor; other), and out and direct through U
        integer = lambda v, n: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < n      # noqa: E731
        for p in spec:
            if not isinstance(p, dict) or p.get("part") not in ("weights", "out", "direct"):
                return (f"on {host} the parts are weights, out and direct: rot needs a residual rotation fitted between hosts of one layer "
                        f"layout, and heads carries F's head outputs unmapped (main only)")
            if p["part"] in ("out", "direct"):
                if set(p) - {"part", "map", "scale"} - ({"layers"} if p["part"] == "out" else set()):
                    return "an out part has part, map, layers and scale; a direct part has part, map and scale"
                if p.get("map") != "U":
                    return f"on {host} map is U (proc is fitted from landed outputs between hosts of one layer layout)"
                if p["part"] == "out" and not (isinstance(p.get("layers"), list) and p["layers"] and all(
                        isinstance(q, list) and len(q) == 2 and integer(q[0], 16) and integer(q[1], host_layers) for q in p["layers"])):
                    return f"on {host} layers is a non-empty list of [F layer 0..15, host layer 0..{host_layers - 1}] pairs"
                if not isinstance(p.get("scale", 1.0), (int, float)) or isinstance(p.get("scale"), bool):
                    return "scale is a number"
                continue
            if set(p) - {"part", "pairs", "scale", "donor", "other"}:
                return f"on {host} a weights part has pairs, scale, donor and other only (mixtures and add come later)"
            if p.get("donor", "F") not in ("F", "S", "oracle") or not isinstance(p.get("other", False), bool):
                return "donor is F, S or oracle; other is true or false"
            if p.get("donor") == "oracle" and oracle_reason(p) is not None:
                return oracle_reason(p)
            if not (isinstance(p.get("pairs"), list) and p["pairs"]):
                return "pairs is a non-empty list of pairs"
            why = next((w_ for w_ in (pair_reason(q, host_layers, host_heads) for q in p["pairs"]) if w_ is not None), None)
            if why is not None:
                return why
            if any(isinstance(q[2], list) for q in p["pairs"]):
                return f"on {host} a pair is [hl, hh, fl, fh] or [hl, hh, fl, fh, s] (mixtures come later)"
            if not isinstance(p.get("scale", 1.0), (int, float)) or isinstance(p.get("scale"), bool):
                return "scale is a number"
        taken = [(q[0], q[1]) for p in spec if p["part"] == "weights" for q in p["pairs"]]
        return None if len(set(taken)) == len(taken) else "a host head takes weights from one F head only (over all weights parts of the spec)"
    for p in spec:
        if not isinstance(p, dict) or p.get("part") not in ("out", "direct", "rot", "heads", "weights"):
            return "each part is a dict with part out, direct, rot, heads or weights"
        if p["part"] == "weights":
            if not (isinstance(p.get("pairs"), list) and p["pairs"]):
                return "pairs is a non-empty list of pairs"
            if not isinstance(p.get("add", False), bool) or not isinstance(p.get("other", False), bool):
                return "add and other are true or false"
            if p.get("donor", "F") not in ("F", "S", "oracle"):
                return "donor is F, S or oracle"
            if p.get("donor") == "oracle" and oracle_reason(p) is not None:
                return oracle_reason(p)
            why = next((w_ for w_ in map(pair_reason, p["pairs"]) if w_ is not None), None)
            if why is not None:
                return why
        if p["part"] == "heads" and not host_is_main:
            return "heads carries F's head outputs unmapped; on main only"
        if p["part"] in ("out", "direct", "rot") and host_is_main:
            return f"{p['part']} needs a separately trained host (this service runs on main)"
        if p["part"] in ("out", "direct") and p.get("map") not in MAPS:
            return "map is U or proc"
        if p["part"] == "out" and not (isinstance(p.get("layers"), list) and p["layers"] and all(isinstance(v, int) and 0 <= v < 16 for v in p["layers"])):
            return "layers is a non-empty list of 0..15"
        if p["part"] == "rot" and not (isinstance(p.get("layer"), int) and 0 <= p["layer"] < 16):
            return "layer is 0..15"
        if p["part"] in ("out", "direct", "rot", "weights") and (not isinstance(p.get("scale", 1.0), (int, float)) or isinstance(p.get("scale"), bool)):
            return "scale is a number"
        if p["part"] == "heads":
            heads, why = SEL.valid_set(p.get("set"), True)
            if why is not None:
                return why
    taken = [(q[0], q[1]) for p in spec if p["part"] == "weights" for q in p["pairs"]]
    if len(set(taken)) != len(taken):
        return "a host head takes weights from one F head only (over all weights parts of the spec)"
    return None


class OlmoHost:
    """The host adapter for OLMo-2 (and every host of F's own family): what the service reads from and writes into a host. Layers at
    model.layers; the attention `self_attn`, called with its input as `hidden_states=` and the rotary terms as `position_embeddings=`;
    q_norm and k_norm over the flat projections, the head split, rotary on the whole head (`bytegraft_route.qkv`); values `v_proj`;
    the output projection `o_proj`, whose input is every head's output side by side."""
    name = "olmo2"

    def layers(self, m):
        return T.body(m)

    def attn(self, layer):
        return layer.self_attn

    def out_proj(self, attn):
        return attn.o_proj

    def attn_input(self, args, kwargs) -> tuple:
        return kwargs["hidden_states"], kwargs["position_embeddings"]

    def geometry(self, m) -> tuple:
        return H.geometry(m)

    def qkv(self, attn, h, pe, nh: int) -> tuple:
        return R.qkv(attn, h, pe, nh)

    def values(self, attn, h, nh: int):
        return attn.v_proj(h).view(h.shape[0], nh, -1)

    def qkv_plain(self, attn, h, nh: int) -> tuple:
        return R.qkv(attn, h, None, nh, "no_rotary")

    def final_norm(self, m):
        return m.model.norm

    def unembed(self, m):
        return BJ.unembed(m)

    def writes(self, O, rows: list, adds: dict, total) -> list:
        """out and direct: diff_1's hook after each layer's post_attention_layernorm (`DiffHybrid`), diff_2's at the final norm's input."""
        return ([BJ.DiffHybrid(O, rows, adds, {})] if adds else []) + ([BJ.FinalAdd(O, rows, total)] if total is not None else [])


class NeoXHost(OlmoHost):
    """The host adapter for GPT-NeoX (Pythia), against transformers 4.57.3's modeling_gpt_neox.py. Layers at model.gpt_neox.layers; the
    attention `attention`, which GPTNeoXLayer calls with input_layernorm(x) as its first positional argument and the rotary terms as
    `position_embeddings=`; one fused `query_key_value` (with bias) whose output is laid out per head as [q | k | v] (viewed as [rows,
    heads, 3 · head size], not three blocks); rotary on the first `rotary_ndims` dimensions of q and k only (rotary_pct), the rest passed
    through; no q or k norm; scale head_size^-0.5; the output projection `dense` (with bias, added once after the heads are joined, so one
    head's slice of its input is that head's output). The layer adds attention and MLP in parallel (use_parallel_residual: x + attn(ln1 x)
    + mlp(ln2 x)), so a head written here reaches later layers only, not this layer's MLP."""
    name = "gpt_neox"

    def layers(self, m):
        return m.gpt_neox.layers

    def attn(self, layer):
        return layer.attention

    def out_proj(self, attn):
        return attn.dense

    def attn_input(self, args, kwargs) -> tuple:
        assert args and "hidden_states" not in kwargs, "GPT-NeoX's layer passes the attention input positionally"
        return args[0], kwargs["position_embeddings"]

    def geometry(self, m) -> tuple:
        c = m.config
        assert c.hidden_size % c.num_attention_heads == 0
        return c.num_hidden_layers, c.num_attention_heads, c.hidden_size // c.num_attention_heads

    def split(self, attn, h, nh: int) -> tuple:
        d = attn.head_size
        qkv = attn.query_key_value(h).view(h.shape[0], nh, 3 * d).transpose(0, 1)      # [heads, rows, 3 · head size]
        return qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]

    def qkv(self, attn, h, pe, nh: int) -> tuple:
        q, k, v = self.split(attn, h, nh)
        cos, sin = pe
        r = cos.shape[-1]
        assert r == attn.rotary_ndims, (r, attn.rotary_ndims)
        turn = lambda t: torch.cat([t[..., :r] * cos + R.rotate_half(t[..., :r]) * sin, t[..., r:]], dim=-1)      # noqa: E731
        return turn(q), turn(k), v

    def values(self, attn, h, nh: int):
        return self.split(attn, h, nh)[2].transpose(0, 1)

    def qkv_plain(self, attn, h, nh: int) -> tuple:
        return self.split(attn, h, nh)

    def final_norm(self, m):
        return m.gpt_neox.final_layer_norm

    def unembed(self, m):
        """U′: the output matrix (embed_out in transformers 4.57.3, lm_head in 5) times the final layer norm's gain (its bias adds the same
        logits to every row and is left out)."""
        return m.get_output_embeddings().weight * m.gpt_neox.final_layer_norm.weight[None, :]

    def writes(self, O, rows: list, adds: dict, total) -> list:
        return [NeoXWrites(O, self, rows, adds, total)]


class NeoXWrites:
    """out and direct on a GPT-NeoX host: + adds[L] (one row each) at `rows` of layer L's attention output (dense's output, which
    GPTNeoXLayer adds straight into the residual, x + attn(ln1 x) + mlp(ln2 x), so this layer's MLP, reading x, does not see it; GPT-NeoX's
    `post_attention_layernorm` is the MLP's input norm, not a norm on the attention output), and + total at `rows` of the final norm's
    input (final_layer_norm, after the last layer). Rows as `run` counts them."""

    def __init__(self, O, A, rows: list, adds: dict, total=None):
        self.O, self.A, self.rows, self.adds, self.total, self.handles = O, A, rows, adds, total, []

    def put(self, x, v):
        x = x.clone()
        x[0, self.rows] += v.to(x.dtype)
        return x

    def __enter__(self):
        lay = self.A.layers(self.O)
        for L, v in self.adds.items():
            self.handles.append(self.A.out_proj(self.A.attn(lay[L])).register_forward_hook(lambda m, a, o, v=v: self.put(o, v)))
        if self.total is not None:
            self.handles.append(self.A.final_norm(self.O).register_forward_pre_hook(lambda m, a: (self.put(a[0], self.total),) + tuple(a[1:])))
        return self

    def __exit__(self, *exc):
        for h_ in self.handles:
            h_.remove()


def attn_write(A, layer):
    """The module whose output is a host layer's attention write into the residual, where `out` writes (`writes`): OLMo-2's
    post_attention_layernorm; GPT-NeoX's dense and a Llama layer's o_proj (their output is added to the residual as it is)."""
    return layer.post_attention_layernorm if A.name == "olmo2" else A.out_proj(A.attn(layer))


class ResidIn:
    """site's write into the residual stream entering host layer `layer`, by a forward pre-hook on that layer: + v at `rows` of its
    hidden-state input (positional or keyword, as the host's layer loop passes it), which the layer and every later one read. Rows as
    `run` counts them."""

    def __init__(self, O, A, layer: int, rows: list, v):
        self.mod, self.rows, self.v = A.layers(O)[layer], rows, v

    def __enter__(self):
        def pre(mod, args, kwargs):
            x = (args[0] if args else kwargs["hidden_states"]).clone()
            x[0, self.rows] += self.v.to(x.dtype)
            return ((x,) + tuple(args[1:]), kwargs) if args else (args, dict(kwargs, hidden_states=x))
        self.handle = self.mod.register_forward_pre_hook(pre, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def host_adapter(kind: str):
    """The adapter of a host of another family: `NeoXHost`, or `LlamaHost` (`bytegraft_host_llama.py`, imported here because it imports
    this module)."""
    if kind == "neox":
        return NeoXHost()
    assert kind == "llama", kind
    from infra.aws_pg.jobs.bytegraft_host_llama import LlamaHost
    return LlamaHost()


def host_dim(J) -> int:
    return J.hgeo[2]


class WeightsSwap:
    """For batch element b and each host layer in `per_b[b]` ({layer: [(head, weights [rows, keys], scale, add)]}): a forward pre-hook on
    its o_proj replaces each listed head's slice of o_proj's input at the deciding `rows` by the given weights over the host's own values,
    or with a scale s other than 1 by its own slice plus s times the difference; in add mode, by its own slice plus s times the given
    weights over the values (the head keeps its own output and gets F's routing on top). Without a cache (batch 1) the values are v_proj of the
    self_attn input a forward pre-hook keeps. With a prefix `cache` (the forward runs only the rows from P on, `rows` counted from P;
    expanded to the batch for several specs) the values of every key are the cache's for this layer, which the attention has already
    extended by this forward's rows when o_proj runs."""

    def __init__(self, O, rows: list, per_b: list, cache=None, host=None, geo=None):
        self.O, self.rows, self.per_b, self.held, self.handles, self.cache = O, rows, per_b, {}, [], cache
        self.A, (_, self.nh, self.d) = host, geo                             # the host adapter (`OlmoHost`, `NeoXHost`) and geometry
        assert cache is not None or len(per_b) == 1, "several specs in one forward need the prefix cache"

    def __enter__(self):
        body = self.A.layers(self.O)
        for L in sorted(set().union(*self.per_b)):
            at = self.A.attn(body[L])
            if self.cache is None:
                self.handles.append(at.register_forward_pre_hook(lambda m, a, kw, L=L: self.held.__setitem__(L, self.A.attn_input(a, kw)[0][0]), with_kwargs=True))
            self.handles.append(self.A.out_proj(at).register_forward_pre_hook(lambda m, a, L=L: self.put(L, a)))
        return self

    def __exit__(self, *exc):
        for h_ in self.handles:
            h_.remove()

    def put(self, L: int, args):
        attn, z, d = self.A.attn(self.A.layers(self.O)[L]), args[0].clone(), self.d
        if self.cache is None:
            v = self.A.values(attn, self.held[L].to(z.dtype), self.nh)[None]     # [1, keys, heads, dim], in the host's dtype
        else:
            v = self.cache.layers[L].values.transpose(1, 2).to(z.dtype)           # [batch, keys, heads, dim], this forward's rows included
        for b, by in enumerate(self.per_b):
            for h_, A, s_, add, *keep in by.get(L, ()):
                sl = slice(h_ * d, (h_ + 1) * d)
                new = (A[:, :v.shape[1]].to(v.dtype).to(v.device) @ v[b, :, h_]).to(z.dtype)
                rows = self.rows
                if keep and keep[0] is not None:          # only the rows this pair writes (the oracle's set rows); the rest keep their own
                    rows, new = [self.rows[j] for j in keep[0]], new[keep[0]]
                    if not rows:
                        continue
                if add:
                    z[b, rows, sl] = z[b, rows, sl] + s_ * new
                else:
                    z[b, rows, sl] = new if s_ == 1.0 else z[b, rows, sl] + s_ * (new - z[b, rows, sl])
        return (z,) + tuple(args[1:])


def moved_weights(attn, held: tuple, nh: int, q_rows: list, d_rows: list, d2h: list, T_len: int, host=None):
    """[heads, rows, T_len]: a model's attention weights at its rows `d_rows` (one per host deciding row) moved onto the host's rows by
    `d2h` (route_1's rule), the host's deciding rows `q_rows` bounding each (a key placed after its row is dropped). `host`: the adapter
    that reads q and k (the donors' own, `OlmoHost`, when None)."""
    q, k, _ = (host or OlmoHost()).qkv(attn, held[0].float(), held[1], nh)
    out = torch.zeros(nh, len(q_rows), T_len, device=q.device)
    to = torch.tensor([-1 if r is None else r for r in d2h], device=q.device)
    for i, (qh, qd) in enumerate(zip(q_rows, d_rows)):
        A, t = R.weights(q, k, qd, q.shape[-1]), to[:qd + 1]
        keep = (t >= 0) & (t <= qh)
        out[:, i].index_add_(1, t[keep], A[:, keep])
    return out


class WireJoin(BJ.Join):
    """`Join` whose host step composes a spec's parts (`kind` "wire", the spec in `self.spec`), with the donors' residual states after every
    body layer kept (for `rot`) and, while `full`, their attention inputs kept per layer (`capture`, `extend`; for `weights` and `match`)."""
    spec: list = []
    full = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hostA, self.hgeo = OlmoHost(), self.geo            # the host's adapter and geometry; `geo` stays the donors' (F's)

    def capture(self, name: str, x, mask, n_prompt: int):
        held, hs = {}, []
        if name in ("F", "S") and self.full:
            hs = [layer.self_attn.register_forward_pre_hook(
                lambda m, a, kw, L=L: held.__setitem__(L, (kw["hidden_states"][0].detach(), tuple(t[0].detach() for t in kw["position_embeddings"]))), with_kwargs=True)
                for L, layer in enumerate(T.body(self.models[name]))]
        r = super().capture(name, x, mask, n_prompt)
        for h_ in hs:
            h_.remove()
        self.attn_last = held if self.full else None
        return r

    def extend(self, name: str, state: dict, new: list, keep: bool) -> dict:
        out = super().extend(name, state, new, keep)
        if name in ("F", "S") and "attn" not in out and self.attn_last is not None:
            out["attn"] = self.attn_last           # the capture of this parse's last forward; a memoized state already holds its own
        return out

    @torch.no_grad()
    def vectors(self, ids: list, states: dict, n_prompt: int, f_layers=None, s_layers=(), template=None, donors=("F", "S")) -> dict:
        """What a spec adds at this step, from the donors' states: the deciding rows (`row_set`), per map and layer the mapped difference
        n_S(F_out) − n_S(S_out) · T (row form, as `diff_step`), per layer the rotated residual difference (as `resid_step`), F's head
        outputs at the deciding rows only (`placed`; `run` rebuilds `H.at_rows`'s full-length placement from them), F's weights moved
        onto the host's rows for the layers `f_layers` (all when None) and S's for `s_layers`. With `template` (the donors read another
        item's text) rows are matched by `align` and keys moved with route_1's shift, counted from the end of the last line. `donors`: the
        difference's two sides (("S", "S"): exactly zero, known answer 20)."""
        spans = H.token_spans(ids, self.to_bytes)
        n_d = {n: states[n]["x"].shape[1] - 1 for n in ("F", "S")}
        maps = {n: H.row_map(spans, H.patch_spans(states[n]["mask"])) if template is None
                else self.align(spans, H.patch_spans(states[n]["mask"]), template, spans[-1][1], n_d[n]) for n in ("F", "S")}
        shared = sorted(set(maps["F"]) & set(maps["S"]))
        rows = sorted(self.row_set("deciding", shared, n_prompt))
        fr, sr = [maps["F"][r] for r in rows], [maps["S"][r] for r in rows]
        out = {"rows": rows, "td": {}, "rot": {}}
        if not rows:
            return out
        at, (a_, b_) = {"F": fr, "S": sr}, donors
        for L in range(self.geo[0]):
            f, g = states[a_]["z"][L][at[a_]] @ self.w[a_][L].T, states[b_]["z"][L][at[b_]] @ self.w[b_][L].T
            nS = T.body(self.models["S"])[L].post_attention_layernorm
            d = (nS.forward(f) - nS.forward(g)).double()
            for M in self.diff_maps:
                if M in MAPS:
                    out["td"][(M, L)] = d @ self.diff_maps[M][L]
            if f"rot{L}" in self.diff_maps:
                out["rot"][L] = (states["F"]["hs"][L][fr] - states["S"]["hs"][L][sr]).double() @ self.diff_maps[f"rot{L}"][L]
        out["placed"] = {L: z[fr] for L, z in states["F"]["z"].items()}                      # H.at_rows's rows, kept alone
        nh = self.geo[1]
        for n, key, layers, dr in (("F", "fw", range(self.geo[0]) if f_layers is None else f_layers, fr), ("S", "sw", s_layers, sr)):
            if layers:
                d2h, _ = R.key_map(H.patch_spans(states[n]["mask"]), spans, max(dr) + 1, None if template is None else (template, n_d[n], spans[-1][1]))
                out[key] = {L: moved_weights(T.body(self.models[n])[L].self_attn, states[n]["attn"][L], nh, rows, dr, d2h, len(ids)) for L in layers}
        out["maps"], out["spans"] = maps, spans
        return out

    use_kv = False

    def run(self, ids: list, vec: dict, spec: list, cache=None, last: int = 1):
        """The host's logits at the last row ([vocab]; with `last` > 1, at the last `last` rows, [last, vocab]) with the spec's parts added
        (no part, or no deciding row: the host alone, without a cache). With `cache`, the host's keys and values over the rows before P
        (`kv_prefix`), the forward runs only rows P onward and every hook's rows are counted from P; the cache is cut back to P after it
        (`heads` runs without one)."""
        cache = cache if vec["rows"] else None
        O, P = self.models["O"], 0 if cache is None else cache.get_seq_length()
        rows = [r - P for r in vec["rows"]]
        assert all(r >= 0 for r in rows) and not (cache is not None and any(p["part"] == "heads" for p in spec)), (P, vec["rows"])
        adds, total, hooks, resid_in = collections.defaultdict(float), 0.0, [], collections.defaultdict(float)
        for p in spec if rows else []:
            s_ = float(p.get("scale", 1.0))
            if p["part"] == "out":
                for q in p["layers"]:                    # an F layer onto the same host layer, or [F layer, host layer]
                    fl, hl = (q, q) if isinstance(q, int) else q
                    adds[hl] = adds[hl] + s_ * vec["td"][(p["map"], fl)]
            elif p["part"] == "direct":
                total = total + s_ * sum(vec["td"][(p["map"], L)] for L in range(self.geo[0]))
            elif p["part"] == "rot":
                hooks.append(BJ.ResidAdd(O, p["layer"], rows, s_ * vec["rot"][p["layer"]]))
            elif p["part"] == "heads":
                placed, carried = H.at_rows(vec["placed"], len(ids), {r: i for i, r in enumerate(rows)})
                hooks.append(BJ.LandedHybrid(O, placed, self.w["F"], H.events([tuple(h_) for h_ in p["set"]], self.geo, carried, placed[0].device)))
            elif p["part"] == "site":                    # vec["site"] from `site_writes`: at an attention write as out writes, at the final norm's input as direct
                t_, v_ = p["to"], s_ * vec["site"][site_id(p)]
                if t_["kind"] == "attn":
                    adds[t_["layer"]] = adds[t_["layer"]] + v_
                elif t_["layer"] == self.hgeo[0]:
                    total = total + v_
                else:
                    resid_in[t_["layer"]] = resid_in[t_["layer"]] + v_
        by = collections.defaultdict(list)
        for p in spec if rows else []:
            for q in (p["pairs"] if p["part"] == "weights" else []):
                hl, hh, terms, s_ = pair_terms(q, float(p.get("scale", 1.0)))
                by[hl].append((hh, pair_weights(vec, terms, p.get("donor", "F")), s_, bool(p.get("add", False)), pair_rows(vec, p.get("donor", "F"))))
        if by:
            hooks.append(WeightsSwap(O, rows, [dict(by)], cache, self.hostA, self.hgeo))
        if adds or not isinstance(total, float):
            hooks += self.hostA.writes(O, rows, dict(adds), None if isinstance(total, float) else total)
        hooks += [ResidIn(O, self.hostA, l_, rows, v_) for l_, v_ in resid_in.items()]
        with contextlib.ExitStack() as st, torch.no_grad():
            for h_ in hooks:
                st.enter_context(h_)
            if cache is None:
                logits = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0, -last:]
            else:
                logits = O(torch.tensor([ids[P:]], device=O.device), past_key_values=cache, use_cache=True).logits[0, -last:]
                cache.crop(-(len(ids) - P))                   # remove this forward's rows (a negative count works in transformers 4.57 and 5)
                assert cache.get_seq_length() == P, (cache.get_seq_length(), P)
        self.forwards["O"] += 1
        return logits[0] if last == 1 else logits

    def reference_step(self, ids: list, states: dict, n_prompt: int) -> tuple:
        """Known answer 15's reference on a host of another family, for a spec of single weights pairs at scale 1 from F: the deciding rows
        (host rows from n_prompt − 1 on whose byte span equals an F patch's and an S patch's), F's weights for each pair placed from the
        spans (`placed_from_spans`), and the host's own forward with those heads replaced inside its attention (`reference_attention`).
        Nothing of the adapter, `vectors`, `moved_weights` or `WeightsSwap` is read. (logits at the last row, carried share, last row carried)."""
        assert all(set(p) == {"part", "pairs"} and all(len(q) == 4 for q in p["pairs"]) for p in self.spec), "the reference takes single pairs from F at scale 1"
        O, spans = self.models["O"], H.token_spans(ids, self.to_bytes)
        fsp, ssp = H.patch_spans(states["F"]["mask"]), H.patch_spans(states["S"]["mask"])
        mf, ms = ({s_: i for i, s_ in enumerate(sp)} for sp in (fsp, ssp))
        rows = [r for r, s_ in enumerate(spans) if r >= n_prompt - 1 and s_ in mf and s_ in ms]
        listed = collections.defaultdict(dict)
        for p in self.spec:
            for hl, hh, fl, fh in p["pairs"]:
                listed[hl][hh] = placed_from_spans(T.body(self.models["F"])[fl].self_attn, states["F"]["attn"][fl], spans, fsp, rows,
                                                   [mf[spans[r]] for r in rows], fh, self.geo[1], len(ids))
        with reference_attention(O, dict(listed), rows), torch.no_grad():
            logits = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0, -1]
        self.forwards["O"] += 1
        self.last_record = {"rows": rows}
        return logits, len(rows) / len(ids), len(ids) - 1 in rows

    def decode(self, item: dict, cond: str, *args, **kwargs) -> dict:
        self.item_now = item                         # the oracle's pointer reads its gold (strictified, as the lists hold it)
        return super().decode(item, cond, *args, **kwargs)

    def host(self, ids: list, states: dict, kind: str, write, template=None, n_prompt=None) -> tuple:
        if kind == "wire_ref":
            return self.reference_step(ids, states, n_prompt)
        if kind not in ("wire", "wire_other"):
            return super().host(ids, states, kind, write, template, n_prompt)
        layers = {d: sorted({t[0] for p in self.spec if p["part"] == "weights" and p.get("donor", "F") == d for q in p["pairs"] for t in pair_terms(q, 1.0)[2]})
                  for d in ("F", "S")}
        vec = self.vectors(ids, states, n_prompt, layers["F"], layers["S"], template)
        if uses_oracle(self.spec):
            vec["oracle"] = oracle_pointer(self, ids, n_prompt, self.item_now["context"], self.item_now["gold"].encode("utf-8"), vec["rows"])
        self.last_record = {"rows": vec["rows"]}
        n_shared = len(vec["rows"])
        return self.run(ids, vec, self.spec), n_shared / len(ids), len(ids) - 1 in vec["rows"]


@torch.no_grad()
def item_states(J, it: dict) -> tuple:
    """One fit item's vectors, `fit_states`' work for it: (vec with hw, vseq, the tokens of gold + closing, ids_seq)."""
    O = J.models["O"]
    prefix = b"".join(J.to_bytes[t] for t in it["ids"][it["n_prompt"]:])
    st = {n_: SEL.parse(J, n_, it["item"], prefix) for n_ in ("F", "S")}
    v = J.vectors(it["ids"], st, it["n_prompt"], None, range(J.geo[0]))
    if v["rows"]:
        held, T_len, lay = host_inputs(J, it["ids"])[0], len(it["ids"]), J.hostA.layers(O)
        v["hw"] = {L: moved_weights(J.hostA.attn(lay[L]), held[L], J.hgeo[1], v["rows"], v["rows"], list(range(T_len)), T_len, J.hostA)
                   for L in range(J.hgeo[0])}
        del held
    del st
    target = it["item"]["gold"] + J.Z.closing(it["item"])                    # the seq view: the prompt and gold + closing but its last token
    g = J.otok.encode(target, add_special_tokens=False)
    assert b"".join(J.to_bytes[t] for t in g) == target.encode("utf-8"), f"{it['id']}: gold + closing does not rebuild from its tokens"
    gg = J.otok.encode(it["item"]["gold"], add_special_tokens=False)
    assert g[:len(gg)] == gg, f"{it['id']}: the gold's own tokens are not a prefix of the tokens of gold + closing (the closing merged across the boundary)"
    assert it["ids"][it["n_prompt"]:] == g[:len(it["ids"]) - it["n_prompt"]], \
        f"{it['id']}: the departure prefix is not a prefix of the tokens of gold + closing (the closing merged across the boundary)"
    ids_seq = it["ids"][:it["n_prompt"]] + g[:-1]
    st = {n_: SEL.parse(J, n_, it["item"], b"".join(J.to_bytes[t] for t in g[:-1])) for n_ in ("F", "S")}
    vseq = {k: v_ for k, v_ in J.vectors(ids_seq, st, it["n_prompt"], None, range(J.geo[0])).items()
            if k in ("rows", "td", "rot", "placed", "fw", "sw", "maps", "spans")}
    return v, vseq, g, ids_seq


def states_gap(a: dict, b: dict) -> float:
    """The largest relative gap between two views' vectors over every tensor they hold (`rel`); inf when their keys, rows, row maps or
    spans differ."""
    if set(a) != set(b) or any(a[k] != b[k] for k in ("rows", "maps", "spans") if k in a):
        return float("inf")
    gaps = [0.0]
    for k in set(a) - {"rows", "maps", "spans"}:
        if set(a[k]) != set(b[k]):
            return float("inf")
        gaps += [rel(a[k][j], b[k][j]) for j in a[k]]
    return max(gaps)


@torch.no_grad()
def fit_states(J, fit: list) -> None:
    """Per fit item, inside the loop: F's and S's parses of the prompt and the gold up to the departure, in full (attention inputs and
    residuals; the select parse is dropped first), the vectors every spec draws from (`vectors`) and, for `match`, the host's own
    attention weights and S's moved onto the host's rows at the deciding rows; then the parses and the host's capture are dropped, so an
    item keeps only `CACHE_KINDS` (`cache_layout`). The same once more for the seq view (`views`): the donors parse the prompt and the
    whole gold but its last token, and the item keeps that view's vectors (no hw, sw) under `vseq`. The items are what the cache store
    keeps under `fit_key` (with `kv` built after, from the host)."""
    assert J.full and set(J.keep_resid) == set(range(J.geo[0])), "the fit items' vectors need the donors' attention inputs and residuals"
    for it in fit:
        it.pop("states")
        it["vec"], it["vseq"], it["gold_ids"], it["ids_seq"] = item_states(J, it)


@torch.no_grad()
def crossed_first(J, fit: list, checks: list) -> list:
    """Known answer 6 on the first fit item with deciding rows, its donors parsed again (the fit items may come from the cache store):
    each (applied, expected[, add, expect_add, donor]) through `crossed_check`."""
    it = next(x for x in fit if x["vec"]["rows"])
    prefix = b"".join(J.to_bytes[t] for t in it["ids"][it["n_prompt"]:])
    st = {n_: SEL.parse(J, n_, it["item"], prefix) for n_ in ("F", "S")}
    return [crossed_check(J, it, st, *c) for c in checks]


def spread(xs: list, n: int) -> list:
    """n items taken at an even step through `xs` (the fit items come task by task, so the first n are one task)."""
    return xs[::max(1, len(xs) // n)][:n]


def fit_key(rev: str, dev: bytes, units: set, per_task: int, maps_key: str, adapter, lib, tasks: tuple, reserved: int) -> str:
    """The cache store's key of the fit items and their vectors: the host's revision, and the code and inputs that make them (the
    modules that choose and parse the items, the wire functions that build the vectors, the dev set, the units kept out (test and
    fresh), the items per task, the maps' key, as td reads the maps, the tasks, and the decode lists' items a Yes or No task's fit
    leaves out)."""
    return f"fit/{rev}/" + code_key(BJ, H, T, R, SEL, ZS, MS, IT, lib, WireJoin, OlmoHost, NeoXHost, adapter, fit_states, item_states, moved_weights, host_inputs, yes_no_fit,
                                    edit_fit, FIT_MIN, dev, sorted(units), per_task, maps_key, SCORE_GOLD, tasks, reserved)


FIT_MIN = 10                    # a task's fit items: fewer than min(FIT_MIN, FIT_PER_TASK) qualifying outside the check and select lists stops the start


def edit_fit(J, dev: list, units: set, t: str, reserved: int) -> tuple:
    """The fit items of a task with a written answer: select's rule (`SEL.fit_items`: the host, teacher-forced, first departs from the
    gold at token t, and F writes token t's bytes greedily) in select's seeded order for the task, but only among the items before its
    last `reserved` (the check and select lists' items). wire_2t_h stopped at known answer 7: spell had too few qualifying items before
    them, and select's rule, which reads the whole order, took one of the reserved. The first FIT_PER_TASK that qualify, or every one when
    fewer do; the start stops below min(FIT_MIN, FIT_PER_TASK). Where FIT_PER_TASK qualify before the reserved items these are
    `SEL.fit_items`' items. Beside them, from the same candidates in the same order, as many items as departing ones kept on which the
    host is right (teacher-forced, its argmax is the gold token at every position) and F is right too (F writes the whole gold's bytes
    greedily), fewer when fewer exist; each read at the first answer token (no departure). With only departing items a wiring that
    breaks items the host had right still climbs (wire_2u_h: seq +0.396 on spell's fit items, and its ten pairs took H from 46 to 33 of
    80 test items); with them, breaking a right item costs score. Each item is marked `kind` departs or right. ([fit item], {t: counts})."""
    tok, tb = J.otok, J.to_bytes
    xs = [x for x in dev if x["task"] == t and x["word_or_sentence"] not in units]
    order = random.Random(f"{SEL.SEED}:select:{t}").sample(xs, len(xs))
    cands, good, right = order[:max(0, len(order) - reserved)], [], []
    for x in cands:
        d = SEL.departure(J, x)
        if d is None:                                # the host is right: a right item when F writes the whole gold too
            ok, st_f = SEL.f_writes(J, x, b"", x["gold"].encode("utf-8"))
            if ok:
                right.append((x, st_f))
            continue
        ok, st_f = SEL.f_writes(J, x, d[3], d[4])
        if ok:
            good.append((x, d, st_f))
    floor = min(FIT_MIN, SEL.FIT_PER_TASK)
    assert len(good) >= floor, (f"{t}: {len(good)} of {len(cands)} dev items before the check and select lists' {len(order) - len(cands)} qualify as "
                                f"fit items; the start needs {floor}")
    keep = []
    for x, (ids, target, n, prefix, _), st_f in good[:SEL.FIT_PER_TASK]:
        st_s = SEL.parse(J, "S", x, prefix)
        keep.append({"id": x["id"], "task": t, "kind": "departs", "item": x, "ids": ids, "target": target, "n_prompt": n,
                     "states": {"F": st_f, "S": {"x": st_s["x"], "mask": st_s["mask"]}}})
    n_dep = len(keep)
    for x, st_f in right[:n_dep]:
        ctx, gold = tok.encode(x["context"], add_special_tokens=False), tok.encode(x["gold"], add_special_tokens=False)
        assert b"".join(tb[i] for i in ctx) == x["context"].encode() and b"".join(tb[i] for i in gold) == x["gold"].encode(), x["id"]
        st_s = SEL.parse(J, "S", x, b"")
        keep.append({"id": x["id"], "task": t, "kind": "right", "item": x, "ids": [tok.bos_token_id] + ctx, "target": gold[0], "n_prompt": 1 + len(ctx),
                     "states": {"F": st_f, "S": {"x": st_s["x"], "mask": st_s["mask"]}}})
    return keep, {t: {"rule": "the host departs, F writes the departing token; beside them as many on which both are right", "candidates": len(cands),
                      "reserved_left_out": len(order) - len(cands), "qualify": len(good), "right_available": len(right), "fit": len(keep),
                      "fit_departing": n_dep, "fit_right": len(keep) - n_dep, "asked": SEL.FIT_PER_TASK}}


def yes_no_fit(J, dev: list, units: set, t: str, reserved: int) -> tuple:
    """The fit items of a Yes or No task. Select's rule (the host departs from the gold and F writes the departing token) takes the host's
    bias: a host that says Yes to everything departs only on No items, and a wiring that flips its default answer would gain on every fit
    item (the review of 2828f39cb, B1). Here: in select's seeded order for the task, leaving out its last `reserved` items (the check and
    select lists'), every item on which F writes the gold (Yes or No) greedily from the prompt, whether or not the host is right; then the
    first FIT_PER_TASK / 2 of each answer, kept in that order, so a wiring that flips the host's default loses on the items the host had
    right; when F writes fewer of an answer, as many of each answer as F writes of the scarcer one. Each is read at the first answer
    token, the prompt's last row (no departure). Stops below min(FIT_MIN, FIT_PER_TASK) items.
    Beside the counts, the host alone's teacher-forced right count on the chosen items (its argmax at that row is the gold's first token),
    per answer. ([fit item], {t: counts})."""
    tok, tb, O = J.otok, J.to_bytes, J.models["O"]
    need = SEL.FIT_PER_TASK // 2
    assert SEL.FIT_PER_TASK % 2 == 0 and need >= 1, f"{t}: a Yes or No task takes an even number of fit items per task, at least 2 ({SEL.FIT_PER_TASK})"
    xs = [x for x in dev if x["task"] == t and x["word_or_sentence"] not in units]
    order = random.Random(f"{SEL.SEED}:select:{t}").sample(xs, len(xs))
    cands = order[:max(0, len(order) - reserved)]
    golds = collections.Counter(x["gold"] for x in cands)
    assert set(golds) <= {"Yes", "No"}, f"{t}: golds other than Yes and No: {dict(golds)}"
    right, st_of = {"Yes": 0, "No": 0}, {}
    for x in cands:
        ok, st_f = SEL.f_writes(J, x, b"", x["gold"].encode())
        right[x["gold"]] += ok
        if ok and right[x["gold"]] <= need:
            st_of[x["id"]] = st_f
    each = min([need] + list(right.values()))
    assert 2 * each >= min(FIT_MIN, SEL.FIT_PER_TASK), (f"{t}: F writes the gold on {right} of {len(cands)} dev items (golds {dict(golds)}; {len(order)} in "
                                                         f"select's order, the last {reserved} left to the check and select lists); {each} of each answer "
                                                         f"balance the fit items, fewer than the {min(FIT_MIN, SEL.FIT_PER_TASK)} items the start needs")
    kept, n_of = {}, {"Yes": 0, "No": 0}             # the first `each` of each answer in select's order
    for x in cands:
        if x["id"] in st_of and n_of[x["gold"]] < each:
            kept[x["id"]], n_of[x["gold"]] = st_of[x["id"]], n_of[x["gold"]] + 1
    st_of = kept
    keep, host_right = [], {"Yes": 0, "No": 0}
    for x in [x for x in cands if x["id"] in st_of]:
        ctx, gold = tok.encode(x["context"], add_special_tokens=False), tok.encode(x["gold"], add_special_tokens=False)
        assert b"".join(tb[i] for i in ctx) == x["context"].encode() and b"".join(tb[i] for i in gold) == x["gold"].encode(), x["id"]
        ids = [tok.bos_token_id] + ctx
        with torch.no_grad():
            host_right[x["gold"]] += int(O(torch.tensor([ids], device=O.device), use_cache=False).logits[0, -1].argmax()) == gold[0]
        st_s = SEL.parse(J, "S", x, b"")
        keep.append({"id": x["id"], "task": t, "kind": "yes_no", "item": x, "ids": ids, "target": gold[0], "n_prompt": len(ids),
                     "states": {"F": st_of[x["id"]], "S": {"x": st_s["x"], "mask": st_s["mask"]}}})
    fit_golds = collections.Counter(it["item"]["gold"] for it in keep)
    assert fit_golds["Yes"] == fit_golds["No"] == each, (t, dict(fit_golds))
    return keep, {t: {"rule": "balanced: F writes the gold, the host right or not", "candidates": len(cands), "candidate_golds": dict(golds),
                      "qualify": sum(right.values()), "f_right": right, "fit_golds": dict(fit_golds), "host_right_teacher_forced": host_right}}


CACHE_KINDS = ("td", "rot", "placed", "fw", "hw", "sw")
SCORE_GOLD = "gold+closing by bytes"     # what seq and exact read: the strictified gold, the decode lists' target, read by bytes (`measure`)
EXACT_ITEMS = 20                # known answer 16: fit items whose exact flag is set against a strict decode
ORACLE_MARGIN = 3               # known answer 26c: the check list's count under the next item's golds must be at least this many below the
                                # count under the true golds (20 items; run when the true golds' count reaches it)
ORACLE_MARGIN_FROM = ("wire_3i_pythia (f2cb45be1, where the pair was recorded, not gated), the 15 host heads of wire_exact_pythia_15.json: "
                      "12 right under the true golds, 2 under the next item's, of 20 check items; pointer set at 38 of 38 deciding rows")
COUNT_ITEMS = 20                # known answer 22: check items whose count flag is set against a strict decode
SITE_MAX = 256                  # fitted site maps a session holds (each (donor width + 1) x host width in float64: 33.6 MB at 2048 x 2048)
SELF_TOL = 0.01                 # known answer 27a: the held-out relative error of the host's site fitted to itself
RANDOM_TOL = 0.01               # known answer 27b: a map fitted on rows paired at random may fall this far below the mean predictor's held-out
                                # error (its weight is chosen on the true held-out pairs, so a chance alignment can take it a little below)


def cache_layout(nL: int, nh: int, hd: int, hidden: int, rows: int, T_len: int, n_maps: int, rot: bool, P: int, rows_seq: int, T_seq: int,
                 hgeo=None) -> dict:
    """The tensors one fit item keeps, by kind: (count, shape, bytes per element), as `vectors`, `fit_states` and `kv_prefix` build them.
    (nL, nh, hd) is F's geometry, `hgeo` the host's (F's when None; the host's own weights and its prefix cache follow it). The first view
    has `rows` deciding rows over `T_len` tokens (none: no tensors), the seq view `rows_seq` over `T_seq`, the prefix cache P rows (0
    without one)."""
    hL, hnh, hhd = hgeo or (nL, nh, hd)
    out = {}
    if rows:
        out |= {"td": (n_maps * nL, (rows, hidden), 8), "rot": (nL if rot else 0, (rows, hidden), 8), "placed": (nL, (rows, nh * hd), 4),
                "fw": (nL, (nh, rows, T_len), 4), "hw": (hL, (hnh, rows, T_len), 4), "sw": (nL, (nh, rows, T_len), 4)}
    if rows_seq:
        out |= {"seq_td": (n_maps * nL, (rows_seq, hidden), 8), "seq_rot": (nL if rot else 0, (rows_seq, hidden), 8),
                "seq_placed": (nL, (rows_seq, nh * hd), 4), "seq_fw": (nL, (nh, rows_seq, T_seq), 4), "seq_sw": (nL, (nh, rows_seq, T_seq), 4)}
    return out | {"kv": (2 * hL, (P, hnh * hhd), 4)}


@torch.no_grad()
def kv_prefix(J, it: dict):
    """The host's keys and values over item `it`'s rows before the first deciding row of either view (`views`; no spec changes them;
    the two views' token lists agree there)."""
    O, P = J.models["O"], min(v[2]["rows"][0] for v in views(it, True) if v[2]["rows"])
    assert it["ids"][:P] == it["ids_seq"][:P]
    return O(torch.tensor([it["ids"][:P]], device=O.device), use_cache=True).past_key_values


def kv_bytes(cache) -> int:
    return sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))


def layout_bytes(layout: dict) -> int:
    return sum(n * int(np.prod(shape)) * b for n, shape, b in layout.values())


def cache_bytes(fit: list) -> dict:
    """The bytes the fit items' cache holds, read from every tensor under each item's `vec`, by its key there and device."""
    out = collections.Counter()

    def walk(k, x):
        if torch.is_tensor(x):
            out[f"{k} {x.device.type}"] += x.numel() * x.element_size()
        for y in (x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ()):
            walk(k, y)
    for it in fit:
        for k, x in it["vec"].items():
            walk(k, x)
        for k, x in it["vseq"].items():
            walk("seq_" + k, x)
        if "kv" in it:
            out[f"kv {it['kv'].layers[0].keys.device.type}"] += kv_bytes(it["kv"])
    return dict(out) | {"total": sum(out.values())}


def gpu_memory():
    """GiB in use and the most in use so far, on the GPU (None without one)."""
    if not torch.cuda.is_available():
        return None
    return {"allocated_gib": torch.cuda.memory_allocated() / 2 ** 30, "max_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
            "total_gib": torch.cuda.get_device_properties(0).total_memory / 2 ** 30}


def crossed_check(J, it: dict, st: dict, applied: list, expected: list, add: bool = False, expect_add: bool = None, donor: str = "F") -> dict:
    """Known answer 6: run the one-pair spec `applied` (weights from `donor`) on fit item `it` (the donors' full parses `st`) and compare
    host head (hl, hh)'s slice of o_proj's input at the deciding rows, as o_proj received it, with an independent recomputation for
    `expected` (any pair form): for each of its donor heads (fl, fh, c), the donor's layer fl head fh softmax at each matching donor row
    from the donor's own attention input, placed on the host's rows by a loop over route_1's key map; their c-weighted sum mixed with the
    host head's own softmax, recomputed from its attention input, as (1 − s) · A_host + s · A_d (`expect_add`, which is `add` unless
    given: A_host + s · A_d); times host layer hl head hh's values in the same forward. `applied` runs in add mode when `add`."""
    expect_add, st_f = add if expect_add is None else expect_add, st[donor]
    hl, hh, terms, s_ = pair_terms(expected, 1.0)
    vec, O = it["vec"], J.models["O"]
    A_ = J.hostA
    rows, attn = vec["rows"], A_.attn(A_.layers(O)[hl])
    d, nh, nd, got = host_dim(J), J.hgeo[1], J.geo[1], {}

    def keep(a, kw):
        h_, pe_ = A_.attn_input(a, kw)
        got.update(h=h_[0].detach(), pe=tuple(t[0].detach() for t in pe_))
    hs = [attn.register_forward_pre_hook(lambda m, a, kw: keep(a, kw), with_kwargs=True),
          A_.out_proj(attn).register_forward_hook(lambda m, a, o: got.__setitem__("z", a[0][0].detach()))]
    J.run(it["ids"], vec, [{"part": "weights", "pairs": [applied], "add": add, "donor": donor}])
    for h_ in hs:
        h_.remove()
    fr = [vec["maps"][donor][r] for r in rows]
    f2h, _ = R.key_map(H.patch_spans(st_f["mask"]), vec["spans"], max(fr) + 1)
    with torch.no_grad():
        qo, ko, vo = A_.qkv(attn, got["h"].float(), got["pe"], nh)
        v = vo[hh]
        want = torch.zeros(len(rows), d, device=v.device)
        for i, (qh, qd) in enumerate(zip(rows, fr)):
            w = (1.0 if expect_add else 1.0 - s_) * torch.cat([R.weights(qo, ko, qh, d)[hh], torch.zeros(len(it["ids"]) - qh - 1, device=v.device)])
            for fl, fh, c in terms:
                fa, (fh_in, fpe) = T.body(J.models[donor])[fl].self_attn, st_f["attn"][fl]
                q, k, _ = R.qkv(fa, fh_in.float(), fpe, nd)
                A = R.weights(q, k, qd, fa.head_dim)[fh]
                for j in range(qd + 1):
                    if f2h[j] is not None and f2h[j] <= qh:
                        w[f2h[j]] += s_ * c * A[j]
            want[i] = w @ v
    mine = got["z"][rows, hh * d:(hh + 1) * d].float()
    rel = float((mine - want).abs().max()) / max(float(want.abs().max()), 1e-12)
    return {"applied": applied, "expected": expected, "add": add, "donor": donor, "item": it["id"], "relative_gap": rel, "passed": rel <= CROSS_TOL}


@torch.no_grad()
def host_inputs(J, ids: list, calls: bool = False) -> tuple:
    """One plain host forward: per host layer, the attention's input and rotary terms ([rows, width], ([rows, rot], [rows, rot])) and the
    output projection's input ([rows, heads · dim]), read through the adapter; with `calls`, also each attention call's own positional and
    keyword arguments (for `forward64`)."""
    A_, O, held, z, call = J.hostA, J.models["O"], {}, {}, {}

    def keep(L, a, kw):
        h_, pe_ = A_.attn_input(a, kw)
        held[L] = (h_[0].detach(), tuple(t[0].detach() for t in pe_))
        if calls:
            call[L] = (tuple(a), dict(kw))
    hs = []
    for L, layer in enumerate(A_.layers(O)):
        at = A_.attn(layer)
        hs.append(at.register_forward_pre_hook(lambda m, a, kw, L=L: keep(L, a, kw), with_kwargs=True))
        hs.append(A_.out_proj(at).register_forward_hook(lambda m, a, o, L=L: z.__setitem__(L, a[0][0].detach())))
    O(torch.tensor([ids], device=O.device), use_cache=False)
    for h_ in hs:
        h_.remove()
    return (held, z, call) if calls else (held, z)


def attend(A_, attn, h, pe, nh: int, dtype, plain: bool = False) -> tuple:
    """One host layer's attention output ([rows, heads · dim], heads side by side as the output projection reads them) recomputed through
    the adapter from the captured input: q, k, v (`plain`: q and k without rotary), q kᵀ · head size^-0.5, causal softmax, · v, all in
    `dtype`. Float64 converts the module's own weights for the call and back (float32 → float64 → float32 is exact). (output, scores)."""
    if dtype == torch.float64:
        attn.double()
        h, pe = h.double(), tuple(t.double() for t in pe)
    q, k, v = (A_.qkv_plain(attn, h.to(dtype), nh) if plain else A_.qkv(attn, h.to(dtype), pe, nh))
    if dtype == torch.float64:
        attn.float()
        assert all(p_.dtype == torch.float32 for p_ in attn.parameters()), "the module did not return to float32"
    n = q.shape[1]
    s_ = torch.einsum("hqd,hkd->hqk", q, k) * float(q.shape[-1]) ** -0.5
    s_ = s_.masked_fill(~torch.ones(n, n, dtype=torch.bool, device=s_.device).tril(), float("-inf"))
    return (torch.softmax(s_, -1) @ v).transpose(0, 1).reshape(n, -1), s_


def forward64(A_, attn, call: tuple):
    """The host's own attention module re-run in float64 on its captured call (positional and keyword arguments, floating tensors cast to
    float64; the module's weights converted for the call and back), its output projection's input ([rows, heads · dim])."""
    args, kwargs = call
    cast = lambda t: t.double() if torch.is_tensor(t) and t.is_floating_point() else tuple(cast(x) for x in t) if isinstance(t, tuple) else t      # noqa: E731
    got = {}
    hk = A_.out_proj(attn).register_forward_hook(lambda m, a, o: got.__setitem__("z", a[0][0].detach()))
    attn.double()
    attn(*[cast(x) for x in args], **{k: cast(v) for k, v in kwargs.items()})
    attn.float()
    hk.remove()
    assert all(p_.dtype == torch.float32 for p_ in attn.parameters()), "the module did not return to float32"
    return got["z"]


def rel(a, b) -> float:
    return float((a.double() - b.double()).abs().max()) / max(float(b.abs().max()), 1e-30)


def forward_facts(J) -> dict:
    """What the host's forward does that could differ in arithmetic from the adapter's recomputation."""
    O = J.models["O"]
    return {"attn_implementation": O.config._attn_implementation if hasattr(O, "config") else "the stand-in host's own (no config)",
            "parameter_dtypes": sorted({str(p_.dtype) for p_ in O.parameters()}), "buffer_dtypes": sorted({str(b_.dtype) for b_ in O.buffers()}),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "sdp_backends": {k: getattr(torch.backends.cuda, f"{k}_sdp_enabled")() for k in ("flash", "mem_efficient", "math", "cudnn")
                             if hasattr(torch.backends.cuda, f"{k}_sdp_enabled")}}


@torch.no_grad()
def identity_check(J, seqs: list) -> tuple:
    """Known answer 13 (the identity pair), with its own noise floor. On each token list, at every host layer, from the captured attention
    call and the module's weights: the attention output recomputed through the adapter in float32 and float64, and the module itself re-run
    in float64 (`forward64`), against the output projection's input in the forward. Per layer (the largest over the lists): a = adapter
    float32 against the forward; b = adapter float64 against the forward; c = adapter float32 against adapter float64 (the adapter's own
    float32 error); e = the forward against its own float64 re-run (the forward's float32 error); d = adapter float64 against the
    forward's float64 re-run. The rule: d within IDENT64_TOL (in float64 the adapter and the forward compute the same quantity), and a
    within IDENT_K times the larger float32 error (c, e) plus IDENT_ABS, below IDENT_CEIL (a wrong layout gives about 1). At the worst
    layer three wrong readings (values rolled across heads, q and k without rotary, each head against the next head's slice) must miss
    by RULE_ROOM times the allowance, so the rule could fail. (passed, the record: per-layer gaps and largest scores, the worst layer's
    head, row and largest score there, the failing readings, the forward's facts)."""
    A_, O, (hL, nh, d) = J.hostA, J.models["O"], J.hgeo
    layers = A_.layers(O)
    per = [{"layer": L, "adapter32_vs_forward": 0.0, "adapter64_vs_forward": 0.0, "adapter32_vs_adapter64": 0.0, "forward_vs_forward64": 0.0,
            "adapter64_vs_forward64": 0.0, "largest_abs_score": 0.0} for L in range(hL)]
    worst = {"gap": -1.0}
    for n_, ids in enumerate(seqs):
        held, z, calls = host_inputs(J, ids, True)
        for L in range(hL):
            at = A_.attn(layers[L])
            m32, s32 = attend(A_, at, held[L][0], held[L][1], nh, torch.float32)
            m64, _ = attend(A_, at, held[L][0], held[L][1], nh, torch.float64)
            f, f64 = z[L].float(), forward64(A_, at, calls[L])
            g = {"adapter32_vs_forward": rel(m32, f), "adapter64_vs_forward": rel(f, m64), "adapter32_vs_adapter64": rel(m32, m64),
                 "forward_vs_forward64": rel(f, f64), "adapter64_vs_forward64": rel(m64, f64)}
            r_ = per[L]
            for k_, v_ in g.items():
                r_[k_] = max(r_[k_], v_)
            r_["largest_abs_score"] = max(r_["largest_abs_score"], float(s32.masked_fill(torch.isinf(s32), 0).abs().max()))
            if g["adapter32_vs_forward"] > worst["gap"]:
                row, col = divmod(int((m32 - f).abs().argmax()), m32.shape[1])
                head = col // d
                worst = {"gap": g["adapter32_vs_forward"], "layer": L, "list": n_, "head": head, "row": row,
                         "largest_abs_score_at_head_row": float(s32[head, row, :row + 1].abs().max())}
    for r_ in per:
        r_["allowance"] = IDENT_K * max(r_["adapter32_vs_adapter64"], r_["forward_vs_forward64"]) + IDENT_ABS      # reported, not gated
        r_["passed"] = r_["adapter32_vs_forward"] <= IDENT_CEIL and r_["adapter64_vs_forward64"] <= IDENT64_TOL
    L, ids = worst["layer"], seqs[worst["list"]]
    held, z = host_inputs(J, ids)[:2]
    at, f = A_.attn(layers[L]), z[L].float()
    m32, _ = attend(A_, at, held[L][0], held[L][1], nh, torch.float32)
    q, k, v = A_.qkv(at, held[L][0].float(), held[L][1], nh)
    n = q.shape[1]
    s_ = (torch.einsum("hqd,hkd->hqk", q, k) * float(d) ** -0.5).masked_fill(~torch.ones(n, n, dtype=torch.bool, device=q.device).tril(), float("-inf"))
    rolled = (torch.softmax(s_, -1) @ v.roll(1, 0)).transpose(0, 1).reshape(n, -1)
    failing = {"values_rolled_across_heads": rel(rolled, f), "q_and_k_without_rotary": rel(attend(A_, at, held[L][0], held[L][1], nh, torch.float32, plain=True)[0], f),
               "next_heads_slice": rel(m32.view(n, nh, d).roll(1, 1).reshape(n, -1), f)}
    room = all(v_ >= NOISE_ROOM * IDENT_CEIL for v_ in failing.values())
    passed = all(r_["passed"] for r_ in per) and room
    return passed, {"per_layer": per, "worst": worst, "failing_readings": failing, "failing_readings_have_room": room,
                    "rule": f"adapter64_vs_forward64 <= {IDENT64_TOL} (the logic, in float64) and adapter32_vs_forward <= {IDENT_CEIL} (a fixed float32 "
                            f"ceiling), every layer; failing readings >= {NOISE_ROOM} x that ceiling at the worst layer; the measured float32 allowance "
                            f"({IDENT_K} x the larger float32 error + {IDENT_ABS}) is reported beside, not gated",
                    "forward": forward_facts(J), "lists": len(seqs)}


def sum_check(fit: list) -> tuple:
    """Known answer 14: F's weights moved onto the host's rows sum to 1 at every deciding row, every layer and head, in both views (a key
    the map placed after its row would be dropped and show here). (passed, the largest |sum − 1|)."""
    worst = max([0.0] + [float((t.sum(-1) - 1).abs().max()) for it in fit for vw in ("vec", "vseq") for t in it[vw].get("fw", {}).values()])
    return worst <= SUM_TOL, worst


def as_other_host(J, model, tok, host) -> None:
    """A host of another family as J's O: its model, tokenizer and byte map (an added token that is not special maps to its text), its
    adapter and geometry. The donors and `geo` (F's) stay;
    the host's output-projection weights are not read (the parts that need them are refused on such a host)."""
    J.models["O"], J.otok, J.to_bytes = model, tok, J.Z.token_byte_map(tok, added_text=True)      # non-special added tokens are text (review N1)
    J.hostA, J.hgeo, J.w["O"] = host, host.geometry(model), None
    J.memo.clear()


def shared_tokens(a: dict, b: dict) -> tuple:
    """The token pairs of two byte maps (id to bytes, `token_byte_map`) whose byte strings are identical and not empty, [(id in a, id in
    b)] sorted by a's id, over the strings each map holds once; and how many shared strings were left out because a map holds one twice."""
    ca, cb = collections.Counter(a.values()), collections.Counter(b.values())
    inv = {v: i for i, v in b.items() if cb[v] == 1}
    pairs = sorted((i, inv[v]) for i, v in a.items() if v and ca[v] == 1 and v in inv)
    return pairs, sum(1 for v in set(a.values()) & set(b.values()) if v and (ca[v] > 1 or cb[v] > 1))


def final_scale(model, A, prompts: list, tok) -> dict:
    """The final norm's input at the last prompt row (row 0 the tokenizer's beginning-of-text id, as `BJ.final_rms`), over `prompts`:
    its mean RMS and its mean centered standard deviation (what a layer norm divides by; an RMS norm divides by the RMS)."""
    got = []

    def keep(mod, args):
        x = args[0][0, -1].double()
        got.append((float(x.pow(2).mean().sqrt()), float((x - x.mean()).pow(2).mean().sqrt())))
    h_ = A.final_norm(model).register_forward_pre_hook(keep)
    with torch.no_grad():
        for x in prompts:
            model(torch.tensor([[tok.bos_token_id] + tok.encode(x["context"], add_special_tokens=False)], device=model.device), use_cache=False)
    h_.remove()
    return {"rms": float(np.mean([r_ for r_, _ in got])), "std": float(np.mean([s_ for _, s_ in got]))}


def other_u_map(o, otok, host, htok, A, held: list, Z, n_layers: int) -> tuple:
    """U for a host of another family (another tokenizer and layer count): `vocab_maps`' U fit, U′_H T ≈ U′_main (U′ the output matrix
    times the final norm's gain), over the token pairs both vocabularies spell with the same bytes (`shared_tokens`; the host's added
    tokens that are not special count as text), the same seeded 90% of them fitted (`BJ.token_fit`, the same ridge) and the rest held out;
    R = ρ Tᵀ. ρ is the host's final-norm divisor over main's at the last prompt row of the held question prompts (`BJ.final_rms` for main's
    RMS norm); the host's final norm is a layer norm, which divides by the centered standard deviation, so ρ uses that and the record keeps
    the RMS ratio beside it. No task item enters the fit. Fails when the shared tokens give fewer than SHARED_PER_DIM fit rows per host
    coordinate. The record's errors (relative, on the held-out tokens): the map's; the mean predictor's; `shuffled`, a map fitted on the
    fit tokens' rows in a fixed shuffled order, tested on the true pairs (`token_fit`'s); `paired_at_random`, a map fitted and tested with
    every shared token's host row given to another token at random (known answer 19's registered input). ({"U": {F layer: R}}, the record)."""
    pairs, dup = shared_tokens(Z.token_byte_map(otok), Z.token_byte_map(htok, added_text=True))
    Uo, Uh = BJ.unembed(o).detach(), A.unembed(host).detach()
    n = len(pairs)
    order = np.random.default_rng(BJ.MAP_SEED).permutation(n)
    fit, hold = [torch.as_tensor(np.sort(v), device=Uo.device) for v in (order[:int(BJ.TOKEN_FIT_SHARE * n)], order[int(BJ.TOKEN_FIT_SHARE * n):])]
    assert len(fit) >= SHARED_PER_DIM * Uh.shape[1], \
        f"{n} shared tokens give {len(fit)} fit rows, fewer than {SHARED_PER_DIM} per host coordinate ({Uh.shape[1]})"
    X = Uh[torch.as_tensor([j for _, j in pairs], device=Uh.device)].to(Uo.device)
    Y = Uo[torch.as_tensor([i for i, _ in pairs], device=Uo.device)]
    T_, err, mean_err, shuf_err = BJ.token_fit(X, Y, fit, hold)
    paired_at_random = BJ.token_fit(X[torch.as_tensor(np.random.default_rng(BJ.MAP_SEED + 1).permutation(n), device=X.device)], Y, fit, hold)[1]
    hs, rm = final_scale(host, A, held, htok), BJ.final_rms(o, held, otok)
    layer_norm = isinstance(A.final_norm(host), torch.nn.LayerNorm)
    rho = (hs["std"] if layer_norm else hs["rms"]) / rm
    R = rho * T_.T
    return {"U": {L: R for L in range(n_layers)}}, {
        "shared_tokens": n, "shared_left_out_twice_in_a_vocabulary": dup, "token_fit_rows": len(fit), "token_heldout_rows": len(hold),
        "heldout_error": err, "mean_predictor": mean_err, "shuffled": shuf_err, "paired_at_random": paired_at_random, "rho": rho, "rho_from_rms": hs["rms"] / rm,
        "rho_from": "the host's centered standard deviation (a layer norm)" if layer_norm else "the host's RMS", "host_final_input": hs,
        "main_final_rms": rm, "rows": {"main": Uo.shape[0], "host": Uh.shape[0]}, "held_prompts": len(held)}


def map_gate(rec: dict) -> bool:
    """Known answer 19: the map's held-out error is below the mean predictor's and below the shuffled fit's, and the same rule rejects the
    map fitted and tested with the tokens paired at random (the registered input)."""
    rule = lambda e: e < rec["mean_predictor"] and e < rec["shuffled"]      # noqa: E731
    return rule(rec["heldout_error"]) and not rule(rec["paired_at_random"])


def proportional_layers(n_donor: int, n_host: int) -> list:
    """The default layer map of an out part on a host with another layer count: [[F layer l, host layer floor(l * n_host / n_donor + 1/2)]
    for every F layer] (Pythia: 0 to 0, 1 to 2, 2 to 3, 3 to 5, ..., 15 to 23; halves rounded up, so F's last layer lands on the host's last)."""
    return [[l_, int(l_ * n_host / n_donor + 0.5)] for l_ in range(n_donor)]


def map_specs(J) -> dict:
    """The map's two specs at scale 1 on a host of another family: out U from every F layer onto the host's layers in proportion, direct U."""
    return {"out U": [{"part": "out", "map": "U", "layers": proportional_layers(J.geo[0], J.hgeo[0]), "scale": 1.0}],
            "direct U": [{"part": "direct", "map": "U", "scale": 1.0}]}


@torch.no_grad()
def zero_check(J, fit: list, allowance: float) -> tuple:
    """Known answer 20 (a host of another family): on ZERO_ITEMS fit items with deciding rows, the donors parsed again, out U and direct U
    (`map_specs`) with S as both donors (`vectors` with donors S, S: the difference is exactly zero) must leave the gold log-odds at the
    first departure within `allowance` of the host alone's, and the same specs from F minus S must move it by NOISE_ROOM times `allowance`
    on some item (a write that does nothing fails). (passed, the record)."""
    rows = []
    for it in [x for x in fit if x["vec"]["rows"]][:ZERO_ITEMS]:
        prefix = b"".join(J.to_bytes[t] for t in it["ids"][it["n_prompt"]:])
        st = {n_: SEL.parse(J, n_, it["item"], prefix) for n_ in ("F", "S")}
        vz, vf = J.vectors(it["ids"], st, it["n_prompt"], [], (), donors=("S", "S")), J.vectors(it["ids"], st, it["n_prompt"], [], ())
        del st
        alone = SEL.logodds(J.run(it["ids"], {"rows": []}, []), it["target"])
        for name, sp in map_specs(J).items():
            rows.append({"item": it["id"], "spec": name, "s_minus_s": abs(SEL.logodds(J.run(it["ids"], vz, sp), it["target"]) - alone),
                         "f_minus_s": abs(SEL.logodds(J.run(it["ids"], vf, sp), it["target"]) - alone)})
    zero = max(r_["s_minus_s"] for r_ in rows)
    moved = {k_: max(r_["f_minus_s"] for r_ in rows if r_["spec"] == k_) for k_ in map_specs(J)}
    return zero <= allowance and min(moved.values()) >= NOISE_ROOM * allowance, {"rows": rows, "largest_s_minus_s": zero, "largest_f_minus_s": moved,
                                                                                  "allowance": allowance, "room": NOISE_ROOM}


def write_reference(J, ids: list, vec: dict, spec: list, shift: int = 0):
    """Known answer 21's reference, from the layer's definition; nothing of `run`, `writes` or `NeoXWrites` is read. The direct total is
    added to the last layer's output (the final norm reads it). An out part's s · td[(U, fl)] for each [fl, hl] goes where the layer adds
    its attention into the residual: on GPT-NeoX's parallel-residual layer (its output is its input plus its attention output plus its
    MLP output) to layer hl's output; on a Llama layer (sequential, pre-norm: x + self_attn(ln x), then that plus mlp(ln of it)) to the
    attention module's output, which the layer's own MLP then reads. At the deciding rows, by forward hooks; `shift` −1 writes each one
    layer earlier (the registered input). The logits at every row."""
    O, A_ = J.models["O"], J.hostA
    parallel = bool(getattr(O.config, "use_parallel_residual", False))
    assert parallel or A_.name == "llama", "the reference knows GPT-NeoX's parallel residual and Llama's sequential one"
    lay = A_.layers(O)
    at = {}

    def add(mod, v):
        at[id(mod)] = (mod, at[id(mod)][1] + v if id(mod) in at else v)
    for p in spec:
        s_ = float(p.get("scale", 1.0))
        if p["part"] == "out":
            for fl, hl in p["layers"]:
                add(lay[hl + shift] if parallel else A_.attn(lay[hl + shift]), s_ * vec["td"][(p["map"], fl)])
        else:
            assert p["part"] == "direct", p
            add(lay[len(lay) - 1 + shift], s_ * sum(vec["td"][(p["map"], L)] for L in range(J.geo[0])))

    def put(out, v):
        h_ = (out[0] if isinstance(out, tuple) else out).clone()
        h_[0, vec["rows"]] += v.to(h_.dtype)
        return (h_,) + tuple(out[1:]) if isinstance(out, tuple) else h_
    hs = [mod.register_forward_hook(lambda m, a, o, v=v: put(o, v)) for mod, v in at.values()]
    with torch.no_grad():
        logits = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0]
    for h_ in hs:
        h_.remove()
    return logits


def write_check(J, fit: list, spec: list) -> dict:
    """Known answer 21 (a host of another family): with the whole host in float64, on ZERO_ITEMS fit items with deciding rows, the logits
    at every row of `run` (out and direct through `NeoXWrites`) against `write_reference`, and against the reference one layer earlier
    (the registered input); the largest relative gaps (`rel`) over the items."""
    O, gap, bad = J.models["O"], 0.0, 0.0
    O.double()
    for it in [x for x in fit if x["vec"]["rows"]][:ZERO_ITEMS]:
        a_ = J.run(it["ids"], it["vec"], spec, None, len(it["ids"]))
        gap = max(gap, rel(a_, write_reference(J, it["ids"], it["vec"], spec)))
        bad = max(bad, rel(a_, write_reference(J, it["ids"], it["vec"], spec, -1)))
    O.float()
    assert all(p_.dtype == torch.float32 for p_ in O.parameters()), "the host did not return to float32"
    return {"largest_relative_gap": gap, "one_layer_earlier": bad, "tolerance": EXACT64, "room": RULE_ROOM, "spec": spec}


def no_bos(it: dict):
    return torch.arange(len(it["ids"])) > 0


def last_line(it: dict):
    tb = BJ.template_bytes(it["item"])
    return torch.tensor([a >= tb and b > a for a, b in it["vec"]["spans"]])


def cosines(J, fit: list, a_key: str, b_key: str, keep=None):
    """[L*nh, L*nh]: the mean over fit items and deciding rows of the cosine between head i's row under `a_key` and head j's under
    `b_key` (each a per-item {layer: [heads, rows, T]}), over the keys `keep(item)` selects (all when None; no renormalization, a cosine
    does not need one); with the number of rows."""
    acc, n = 0.0, 0
    for it in fit:
        v = it["vec"]
        if not v["rows"]:
            continue
        a_, b_ = (torch.stack([v[k_][L] for L in range(J.geo[0])]) for k_ in (a_key, b_key))      # [layers, heads, rows, T]
        m = None if keep is None else keep(it).to(a_.device)
        for r in range(len(v["rows"])):
            a, b = a_[:, :, r].reshape(-1, a_.shape[-1]), b_[:, :, r].reshape(-1, b_.shape[-1])
            if m is not None:
                a, b = a[:, m], b[:, m]
            a, b = torch.nn.functional.normalize(a, dim=-1), torch.nn.functional.normalize(b, dim=-1)
            acc = acc + (a @ b.T).double().cpu()
        n += len(v["rows"])
    return acc / n, n


def match(J, fit: list) -> dict:
    """The published matching rule's matrices, host heads against F's heads and against S's (`cosines`): over every key, without key
    row 0 (BOS), and over the keys of the item's last line (the task line)."""
    out = {"index": "layer * heads + head; rows host heads, columns donor heads"}
    for suffix, keep in (("", None), ("_no_bos", no_bos), ("_last_line", last_line)):
        for name, key in (("F", "fw"), ("S", "sw")):
            m, out["rows"] = cosines(J, fit, "hw", key, keep)
            out[name + suffix] = [[round(x, 6) for x in r] for r in m.tolist()]
    return out


def decode_items(dev: list, test_units: set, Z, per_task: int, skip: int = 0) -> list:
    """`per_task` per edit task from the end of select's seeded order for the task (the order `fit_items` reads, whose first qualifying
    items are the fit items), after leaving out its last `skip`; strictified. The same on every host."""
    out = []
    for t in SEL.EDIT:
        xs = [x for x in dev if x["task"] == t and x["word_or_sentence"] not in test_units]
        order = random.Random(f"{SEL.SEED}:select:{t}").sample(xs, len(xs))
        assert len(order) >= skip + per_task, (t, len(order), skip, per_task)
        out += [BJ.strictify(x, Z) for x in order[len(order) - skip - per_task:len(order) - skip]]
    return out


def screen(J, fit: list):
    """[L*nh, L*nh] (rows host heads i, columns F heads j): the first-order change in the fit score from giving host head i F head j's
    weights at the deciding rows, the mean over fit items of Σ_rows g_i · (A_F,j v_i − z_i), where g_i is the gradient of the gold
    log-odds with respect to head i's slice of o_proj's input (through every later layer), v_i head i's values and z_i its own output;
    an item without deciding rows adds 0. One backward pass per item; the derivative of the score in a one-pair weights part's scale at 0."""
    O, (nL, nh, _) = J.models["O"], J.geo
    O.requires_grad_(False)                          # gradients are taken with respect to the added zeros only
    body, acc = T.body(O), 0.0
    for it in fit:
        vec = it["vec"]
        rows = vec["rows"]
        if not rows:
            continue
        held, zs, ds = {}, {}, {}

        def add_zero(L, a):
            zs[L], ds[L] = a[0][0].detach(), torch.zeros_like(a[0], requires_grad=True)
            return (a[0] + ds[L],) + tuple(a[1:])
        hs = [body[L].self_attn.register_forward_pre_hook(lambda m, a, kw, L=L: held.__setitem__(L, kw["hidden_states"][0].detach()), with_kwargs=True)
              for L in range(nL)] + [body[L].self_attn.o_proj.register_forward_pre_hook(lambda m, a, L=L: add_zero(L, a)) for L in range(nL)]
        with torch.enable_grad():
            row = O(torch.tensor([it["ids"]], device=O.device), use_cache=False).logits[0, -1].double()
            t = it["target"]
            lo = row[t] - torch.logsumexp(torch.cat([row[:t], row[t + 1:]]), 0)
            gs = torch.autograd.grad(lo, [ds[L] for L in range(nL)])
        for h_ in hs:
            h_.remove()
        U, own = [], []
        with torch.no_grad():
            for L in range(nL):
                d = body[L].self_attn.head_dim
                g = gs[L][0, rows].view(len(rows), nh, d)
                v = body[L].self_attn.v_proj(held[L].float()).view(-1, nh, d)
                U.append(torch.einsum("khd,rhd->hrk", v, g))                       # [heads, rows, T]: g · v at each key
                own.append((g * zs[L][rows].view(len(rows), nh, d)).sum((0, 2)))
            U = torch.cat(U).reshape(nL * nh, -1).double()
            AF = torch.cat([vec["fw"][L] for L in range(nL)]).reshape(nL * nh, -1).double()
            acc = acc + (U @ AF.T - torch.cat(own).double()[:, None]).cpu()
    return acc / len(fit)


def one_pair(i: int, j: int, nh: int, scale: float = 1.0) -> list:
    return [{"part": "weights", "pairs": [[i // nh, i % nh, j // nh, j % nh]], "scale": scale}]


def fd_check(J, est, many) -> tuple:
    """Known answer 5: at the FD_PAIRS pairs of largest |estimate|, the central difference of the score in the scale (± FD_EPS) against
    the estimate; `many` scores a list of specs. (passed, the rows)."""
    nh, flat = J.geo[1], est.flatten()
    picks = [divmod(k, est.shape[1]) for k in flat.abs().argsort(descending=True)[:FD_PAIRS].tolist()]
    got = many([one_pair(i, j, nh, s_) for i, j in picks for s_ in (FD_EPS, -FD_EPS)])
    out = []
    for n_, (i, j) in enumerate(picks):
        up, dn = got[2 * n_], got[2 * n_ + 1]
        fd = (up - dn) / (2 * FD_EPS)
        out.append({"pair": one_pair(i, j, nh)[0]["pairs"][0], "estimate": float(est[i, j]), "difference": fd,
                    "passed": abs(fd - float(est[i, j])) <= FD_REL * abs(float(est[i, j])) + FD_ABS})
    return all(r["passed"] for r in out) and float(flat.abs().max()) >= FD_ROOM, out


def screen_readout(J, est, many) -> dict:
    """READ_PAIRS single pairs, the 10 of largest estimate and 10 at evenly spaced ranks below them: the estimate beside the true score
    (scale 1; `many` scores a list of specs), with the Spearman rank correlation."""
    nh, order = J.geo[1], est.flatten().argsort(descending=True).tolist()
    picks = [divmod(k, est.shape[1]) for k in order[:10] + [order[10 + k * (len(order) - 11) // 9] for k in range(10)]]
    got = many([one_pair(i, j, nh) for i, j in picks])
    rows = [{"pair": one_pair(i, j, nh)[0]["pairs"][0], "estimate": float(est[i, j]), "score": g} for (i, j), g in zip(picks, got)]
    rank = lambda xs: np.argsort(np.argsort(xs))      # noqa: E731
    a, b = rank([r["estimate"] for r in rows]), rank([r["score"] for r in rows])
    return {"pairs": rows, "spearman": float(np.corrcoef(a, b)[0, 1])}


def fit_maps(J, o, host, qs: list, dev: list, word: list, a) -> tuple:
    """The maps diff_1 to diff_4 fitted for `host`: U from the held question prompts, proc and the residual rotation at every layer from
    the fit question prompts and dev prompts. (maps, the U record)."""
    held = qs[a.fit_prompts:a.fit_prompts + a.heldout_prompts]
    fit_prompts = qs[:a.fit_prompts] + BJ.dev_prompts({x["id"]: x for x in dev}, word, a.dev_per_task)
    u = BJ.u_map(J, o, host, held, BJ.final_rms(o, held, J.otok))
    maps = dict(J.diff_maps)
    maps["proc"] = BJ.proc_maps(BJ.map_moments(o, host, fit_prompts + held, J.otok, len(fit_prompts), BJ.landed_outputs, "main")[0])
    rtrain = BJ.map_moments(o, host, fit_prompts + held, J.otok, len(fit_prompts), lambda m, i: BJ.residual_outputs(m, i, tuple(range(J.geo[0]))), "main")[0]
    for L in range(J.geo[0]):
        maps[f"rot{L}"] = {L: BJ.resid_rotation(rtrain, L)[0]}
    return maps, u


def repo_path(p: str):
    """An s3:// URI or absolute path as given; a relative path from the repository's root (launch scripts name repository files)."""
    return p if p.startswith("s3://") or p.startswith("/") else pathlib.Path(__file__).resolve().parents[3] / p


def code_key(*parts) -> str:
    """16 hex digits of the sha256 of the parts: module files' bytes, function sources, the arguments that decide a result."""
    h = hashlib.sha256()
    for x in parts:
        h.update(pathlib.Path(x.__file__).read_bytes() if inspect.ismodule(x) else x if isinstance(x, bytes) else
                 inspect.getsource(x).encode() if callable(x) else str(x).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def from_cache(cache, key: str, make, device) -> tuple:
    """`make()`'s (tensors, record) kept under `key` in the cache store (`key`/tensors.pt, `key`/record.json): loaded when present, else
    made and put there. (tensors, record, "loaded" or "made")."""
    if any(n_ == "tensors.pt" for _, n_ in cache.list(key)):
        return torch.load(io.BytesIO(cache.get(f"{key}/tensors.pt")), map_location=device), json.loads(cache.get(f"{key}/record.json")), "loaded"
    tensors, record = make()
    buf = io.BytesIO()
    torch.save(tensors, buf)
    cache.put(f"{key}/tensors.pt", buf.getvalue())
    cache.put(f"{key}/record.json", json.dumps(record).encode())
    return tensors, record, "made"


def path_of(J, spec: list) -> str:
    """"kv" (the prefix cache) when the service built one and the spec has no heads part, else "full"."""
    return "kv" if J.use_kv and not any(p["part"] == "heads" for p in spec) else "full"


def views(it: dict, seq: bool) -> list:
    """An item's scored views, (name, token ids, vectors, gold tokens read): "first", the prompt and the gold up to the host's first
    departure, read at the last row (the departing token; on a Yes or No task the prompt, read at its last row, `yes_no_fit`); "seq", the prompt and the whole gold answer but its last token, teacher-forced,
    read at every row that predicts a gold token."""
    return [("first", it["ids"], it["vec"], [it["target"]])] + ([("seq", it["ids_seq"], it["vseq"], it["gold_ids"])] if seq else [])


_ENDINGS = {}


def ending_ids(J, rem: bytes, device):
    """The token ids whose bytes begin with `rem`, built once per byte map, ending and device."""
    key = (id(J.to_bytes), rem, str(device))
    if key not in _ENDINGS:
        _ENDINGS[key] = torch.tensor(sorted(i for i, b in J.to_bytes.items() if b.startswith(rem)), device=device)
    return _ENDINGS[key]


def by_bytes(J, top: list, golds: list) -> dict:
    """The by-bytes rule over one teacher-forced target (`golds`, the tokens of gold + closing; `top`, the argmax token at each row that
    predicts one). Position by position: the argmax is right when it is the gold token; it ends the target when the remaining target
    bytes are a prefix of its bytes (a closing written together with what follows, as dolma2's ` "\n`), and the item is right. An argmax
    whose bytes are a prefix of the remaining target bytes but which is not the gold token spells the same bytes in other tokens, which
    teacher forcing cannot follow: the item is scored wrong and flagged `other_tokens`. Anything else is wrong. ({right, other_tokens,
    fail: the first failing position or None, argmax_bytes: that argmax token's bytes (latin-1) or None})."""
    tb = J.to_bytes
    for k, (a, g) in enumerate(zip(top, golds)):
        if a == g:
            continue
        rem, ab = b"".join(tb[t] for t in golds[k:]), tb.get(a)
        if ab is not None and ab.startswith(rem):
            return {"right": True, "other_tokens": False, "fail": None, "argmax_bytes": None}
        return {"right": False, "other_tokens": bool(ab) and rem.startswith(ab), "fail": k, "argmax_bytes": None if ab is None else ab.decode("latin-1")}
    return {"right": True, "other_tokens": False, "fail": None, "argmax_bytes": None}


def measure(J, name: str, logits, golds: list) -> tuple:
    """"first": (the gold token's log-odds, whether it is the argmax) at the last row. "seq", over the rows that predict the target's
    tokens ([len(golds), vocab]; the target is gold + closing): (the mean log-probability of the target's tokens, where the last
    position's is the log-probability of every token whose bytes begin with the last token's bytes, a closing written together with what
    follows, as a log-sum-exp over that set; the by-bytes exact flag; its record, `by_bytes`)."""
    if name == "first":
        return SEL.logodds(logits, golds[0]), int(logits.argmax()) == golds[0]
    lsm = torch.log_softmax(logits.reshape(len(golds), -1).double(), -1)
    lp = lsm[torch.arange(len(golds), device=lsm.device), torch.tensor(golds, device=lsm.device)]
    lp[-1] = torch.logsumexp(lsm[-1, ending_ids(J, J.to_bytes[golds[-1]], lsm.device)], 0)
    info = by_bytes(J, lsm.argmax(-1).tolist(), golds)
    return float(lp.mean()), info["right"], info


def summary(vals: dict, base, path: str) -> dict:
    """`score` (first: the mean gain in gold log-odds over the host alone on the same path), `share`, and with the seq view `seq` (the
    mean gain in mean gold log-probability) and `exact` (the share of items right by bytes, `by_bytes`), with `other_tokens` (the items
    whose argmax spelled the target's bytes in other tokens, scored wrong)."""
    lo, top = zip(*vals["first"])
    r = {"score": float(np.mean(np.asarray(lo) - np.asarray(base["first"][path]))) if base is not None else None, "share": float(np.mean(top)),
         "path": path, "logodds": list(lo)} | ({"host_alone": {"share": base["share"][path]}} if base is not None else {})
    if "seq" in vals:
        lp, ex, info = zip(*vals["seq"])
        r |= {"seq": float(np.mean(np.asarray(lp) - np.asarray(base["seq"][path]))) if base is not None else None, "exact": float(np.mean(ex)),
              "other_tokens": sum(i_["other_tokens"] for i_ in info), "seq_lp": list(lp)}
        if base is not None:                         # share and exact are not gains: the host alone's, read on the same path as the gains
            r["host_alone"]["exact"] = base["exact"][path]
    return r


def score(J, fit: list, spec: list, base, path: str = None, seq: bool = True) -> dict:
    """One spec on the fit items, one forward per view per item (`views`, `measure`, `summary`), against the host alone on the same path
    (`base`, `baselines`)."""
    path = path or path_of(J, spec)
    if site_parts(spec):                             # the donors parsed for the site writes (`score_site`); known answer 8's float64 pass takes one
        return score_site(J, fit, base, [spec], path=path)[0]
    vals = collections.defaultdict(list)
    for it in fit:
        for name, ids, vec, golds in views(it, seq):
            vals[name].append(measure(J, name, J.run(ids, vec, spec, it.get("kv") if path == "kv" else None, len(golds)), golds))
    return summary(vals, base, path)


def baselines(J, fit: list) -> dict:
    full = score(J, fit, [], None, "full")
    kv = score(J, fit, [], None, "kv") if J.use_kv else full
    return {"first": {"full": full["logodds"], "kv": kv["logodds"]}, "seq": {"full": full["seq_lp"], "kv": kv["seq_lp"]}, "exact": {"full": full["exact"], "kv": kv["exact"]},
            "share": {"full": full["share"], "kv": kv["share"]}}


def kv_check(J, fit: list, specs: list) -> tuple:
    """Known answer 8: per spec, the largest gap over the fit items between the prefix cache and the full forward, in the gold log-odds
    (first) and in the mean gold log-probability (seq). (passed, rows)."""
    out = []
    for spec in specs:
        a_, b_ = score(J, fit, spec, None, "kv"), score(J, fit, spec, None, "full")
        out.append({"spec": spec, "largest_gap": max(abs(x - y) for k in ("logodds", "seq_lp") for x, y in zip(a_[k], b_[k])),
                    "spread": float(np.ptp(np.asarray(b_["logodds"])))})
    return all(r["largest_gap"] <= KV_TOL for r in out), out


def weights_only(spec: list) -> bool:
    return bool(spec) and all(p["part"] == "weights" for p in spec)


@torch.no_grad()
def score_batch(J, fit: list, specs: list, base, seq: bool = True) -> list:
    """`score` of each weights-only spec in `specs` on the prefix-cache path, BATCH specs per forward per item and view: the item's cache
    expanded to the batch in place, every element's pairs written by one `WeightsSwap`, then the cache cut back to its prefix and returned
    to batch 1. A view without deciding rows is the host alone for every spec."""
    assert J.use_kv and all(weights_only(sp) for sp in specs)
    O, vals = J.models["O"], [collections.defaultdict(list) for _ in specs]
    for it in fit:
        for name, ids, vec, golds in views(it, seq):
            if not vec["rows"]:
                got = [measure(J, name, J.run(ids, vec, [], None, len(golds)), golds)] * len(specs)
            else:
                cache, got = it["kv"], []
                P = cache.get_seq_length()
                rows, n = [r - P for r in vec["rows"]], len(ids) - P
                for c0 in range(0, len(specs), BATCH):
                    chunk, per_b = specs[c0:c0 + BATCH], []
                    for spec in chunk:
                        by = collections.defaultdict(list)
                        for p in spec:
                            for q in p["pairs"]:
                                hl, hh, terms, s_ = pair_terms(q, float(p.get("scale", 1.0)))
                                by[hl].append((hh, pair_weights(vec, terms, p.get("donor", "F")), s_, bool(p.get("add", False)), pair_rows(vec, p.get("donor", "F"))))
                        per_b.append(dict(by))
                    cache.batch_repeat_interleave(len(chunk))
                    with WeightsSwap(O, rows, per_b, cache, J.hostA, J.hgeo):
                        logits = O(torch.tensor([ids[P:]] * len(chunk), device=O.device), past_key_values=cache, use_cache=True).logits[:, -len(golds):]
                    cache.crop(-n)
                    cache.batch_select_indices(torch.tensor([0], device=O.device))
                    assert cache.get_seq_length() == P and cache.layers[0].keys.shape[0] == 1, (cache.get_seq_length(), P)
                    J.forwards["O"] += 1
                    got += [measure(J, name, logits[b, -1] if name == "first" else logits[b], golds) for b in range(len(chunk))]
            for k in range(len(specs)):
                vals[k][name].append(got[k])
    return [summary(v, base, "kv") | {"path": "kv_batch"} for v in vals]


def batch_check(J, fit: list, specs: list) -> tuple:
    """Known answer 9: per weights-only spec, the largest gap over the fit items between scoring in a batch and scoring alone on the
    prefix cache, in the gold log-odds (first) and the mean gold log-probability (seq). (passed, rows)."""
    got = score_batch(J, fit, specs, None)
    out = []
    for spec, g in zip(specs, got):
        one = score(J, fit, spec, None, "kv")
        out.append({"spec": spec, "largest_gap": max(abs(x - y) for k in ("logodds", "seq_lp") for x, y in zip(g[k], one[k]))})
    return all(r["largest_gap"] <= KV_TOL for r in out), out


def rest_of(pool: dict, xs: list) -> dict:
    """`pick_others`' fallback for a decode list: per task, the pool's other items of that task ({task: [ids]})."""
    ids, out = {x["id"] for x in xs}, collections.defaultdict(list)
    for i, y in pool.items():
        if i not in ids:
            out[y["task"]].append(i)
    return out


def earlier_decodes(store, cmp) -> tuple:
    """A decode request's `compare`: an earlier response, by request id in this store or as <store>/responses/<request id>.json for
    another store (an s3:// prefix under the bench root, or a local folder). ({spec as sorted JSON: its decode result}, None), or
    (None, the reason it cannot be read)."""
    if not isinstance(cmp, str):
        return None, "compare is a request id or <store>/responses/<request id>.json"
    src, key = (store, f"{cmp}.json") if "/responses/" not in cmp else (None, cmp.rsplit("/responses/", 1)[1])
    if src is None:
        root = cmp.rsplit("/responses/", 1)[0]
        if root.startswith("s3://") and not root.startswith(BC.ROOT):
            return None, f"compare: {root} is not under {BC.ROOT}"
        src = BC.open_store(root, None)
    if not any(n_ == key for _, n_ in src.list("responses")):
        return None, f"compare: no response {key} there"
    resp = json.loads(src.get(f"responses/{key}"))
    return {json.dumps(r["spec"], sort_keys=True): r["decode"] for r in resp.get("results", []) if isinstance(r, dict) and "decode" in r}, None


def others_ok(lists: dict, others: dict) -> bool:
    """Known answer 12 (route_1's gate 4): every decode item's other item is another item of the same task, never the item itself."""
    return all(others[k][x["id"]]["id"] != x["id"] and others[k][x["id"]]["task"] == x["task"] for k, xs in lists.items() for x in xs)


ROUTE_PAIRS = [[10, 7, 12, 6], [12, 0, 12, 8], [13, 2, 13, 12]]      # known answer 15: a crossed weights spec of three chosen pairs
ROUTE_ITEMS = 5                 # known answer 15: check items decoded both ways


def route_pairs(pairs: list, swap: bool = False) -> dict:
    """PAIR_CELL's pairs, {(host layer, head): (F layer, head)}; `swap` reads each pair in the wrong order (the registered input)."""
    return {((q[2], q[3]) if swap else (q[0], q[1])): ((q[0], q[1]) if swap else (q[2], q[3])) for q in pairs}


@torch.no_grad()
def route_outputs(J, Jr, items: list, pairs: list, swap: bool = False) -> float:
    """Known answer 15, the outputs: on each item's prompt (the first decoding step), o_proj's output at the deciding rows of every host
    layer with a listed head, written by WeightsSwap (o_proj's input replaced, through the adapter; J) and by route_1's path (`Jr`, a
    `bytegraft_route.RouteJoin` on the same models: PAIR_CELL recomputes every head of the layer with route_1's own q, k, softmax and
    0/1 placement matrix, a listed head taking its F head's weights, and replaces o_proj's output). The largest relative gap; inf where
    one side writes a layer or row the other does not."""
    O, layers, worst = J.models["O"], sorted({q[0] for q in pairs}), 0.0
    Jr.pairs = route_pairs(pairs, swap)
    for x in items:
        J.memo.clear()
        Jr.memo.clear()
        ids = [J.otok.bos_token_id] + J.otok.encode(x["context"], add_special_tokens=False)
        st_w, st_r = {n_: J.start(n_, x, False) for n_ in ("F", "S")}, {n_: Jr.start(n_, x, False) for n_ in ("F", "S")}
        vec = J.vectors(ids, st_w, len(ids), sorted({q[2] for q in pairs}))
        got, lay = {}, J.hostA.layers(O)
        hs = [J.hostA.out_proj(J.hostA.attn(lay[L])).register_forward_hook(lambda m, a, o, L=L: got.__setitem__(L, o[0].detach())) for L in layers]
        J.run(ids, vec, [{"part": "weights", "pairs": pairs}])
        for h_ in hs:
            h_.remove()
        Jr.diff_item = x["id"]
        Jr.host(ids, st_r, R.PAIR_CELL, contextlib.nullcontext(), None, len(ids))
        written = Jr.last_record["written"]
        if set(written) != set(layers) or any(set(written[L]) != set(vec["rows"]) for L in layers):
            return float("inf")
        worst = max([worst] + [rel(got[L][q_], written[L][q_]) for L in layers for q_ in vec["rows"]])
    return worst


NEOX_PAIRS = [[10, 9, 12, 8], [12, 15, 12, 6], [13, 2, 13, 12]]      # known answer 15 on a host of another family (host layers below
                                                                      # F's 16, so the pairs read in the wrong order are still valid)


def placed_from_spans(F_attn, f_held: tuple, host_spans: list, f_spans: list, rows: list, frows: list, fh: int, nh: int, T_len: int):
    """[rows, T_len]: F head fh's softmax at F row frows[i] (route_1's `qkv` and `weights` on F's captured attention input), each F key j
    put on the host row with j's byte span, else on the host row holding j's last byte, else row 0, and dropped when that row is after the
    host row; route_1's last-byte rule written a second time from the spans (the service's is `bytegraft_route.key_map` with `index_add_`)."""
    q, k, _ = R.qkv(F_attn, f_held[0].float(), f_held[1], nh)
    where, out = {s_: i for i, s_ in enumerate(host_spans)}, torch.zeros(len(rows), T_len, device=q.device)
    for i, (r, qd) in enumerate(zip(rows, frows)):
        A = R.weights(q, k, qd, F_attn.head_dim)[fh]
        for j in range(qd + 1):
            a, b = f_spans[j]
            t = where.get((a, b))
            if t is None:
                t = next((x for x, (u, w) in enumerate(host_spans) if u <= max(a, b - 1) < w), 0) if b > a else 0
            if t <= r:
                out[i, t] += A[j]
    return out


@contextlib.contextmanager
def reference_attention(O, listed: dict, rows: list):
    """The host's own attention, through transformers' own sdpa (its own q, k, v after its own split and rotary, its own `dense` after),
    with each listed head's output at `rows` replaced by its given weights over the module's own values ({layer: {head: [rows, keys]}});
    the registry's sdpa entry is overridden for the forward and restored after."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    assert O.config._attn_implementation == "sdpa", O.config._attn_implementation
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def fn(module, query, key, value, attention_mask, **kw):
        o_, w_ = sdpa(module, query, key, value, attention_mask, **kw)      # [batch, rows, heads, dim]
        heads = listed.get(module.layer_idx, {})
        if heads:
            o_ = o_.clone()
            for hh, A in heads.items():
                o_[0, rows, hh, :] = (A[:, :value.shape[2]].to(value.dtype) @ value[0, hh]).to(o_.dtype)
        return o_, w_
    ALL_ATTENTION_FUNCTIONS["sdpa"] = fn
    yield
    del ALL_ATTENTION_FUNCTIONS["sdpa"]
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is sdpa


@torch.no_grad()
def neox_outputs(J, items: list, pairs: list, allow: dict, swap: bool = False) -> float:
    """Known answer 15 on a host of another family, the outputs: on each item's prompt (the first decoding step), `dense`'s output at the
    deciding rows of every layer with a listed head, through WeightsSwap and through the reference (`reference_step`: deciding rows,
    F's weights and their placement written from the spans; the module's own attention through transformers' sdpa with the listed heads
    replaced). The largest ratio of the relative gap to the layer's measured allowance (known answer 13's); inf where one side writes a
    layer or row the other does not. `swap` reads the pairs in the wrong order on the reference's side."""
    O, layers, worst = J.models["O"], sorted({q[0] for q in pairs}), 0.0
    ref = [[q[2], q[3], q[0], q[1]] if swap else q for q in pairs]
    for x in items:
        J.memo.clear()
        ids = [J.otok.bos_token_id] + J.otok.encode(x["context"], add_special_tokens=False)
        st = {n_: J.start(n_, x, False) for n_ in ("F", "S")}
        vec = J.vectors(ids, st, len(ids), sorted({q[2] for q in pairs}))
        got, lay = {"swap": {}, "ref": {}}, J.hostA.layers(O)

        def grab(side):
            return [J.hostA.out_proj(J.hostA.attn(lay[L])).register_forward_hook(lambda m, a, o, L=L: got[side].__setitem__(L, o[0].detach()))
                    for L in sorted(set(layers) | {q[0] for q in ref})]
        hs = grab("swap")
        J.run(ids, vec, [{"part": "weights", "pairs": pairs}])
        for h_ in hs:
            h_.remove()
        hs, J.spec = grab("ref"), [{"part": "weights", "pairs": ref}]
        J.reference_step(ids, st, len(ids))
        for h_ in hs:
            h_.remove()
        if J.last_record["rows"] != vec["rows"] or {q[0] for q in ref} != set(layers):
            return float("inf")
        worst = max([worst] + [rel(got["swap"][L][q_], got["ref"][L][q_]) / allow[L] for L in layers for q_ in vec["rows"]])
    return worst


def flags_against_decode(J, items: list, flags: list, spec: list) -> dict:
    """Known answers 16 and 22: per item (strictified, as the decode lists are), a teacher-forced flag and its `by_bytes` record against
    the strict flag of a decode of the same item under the same spec by the decode code the lists use (`Join.decode`, kind "wire"), the
    decoded token ids kept. A disagreement where the teacher-forced pass spelled the target in other tokens is counted apart. ({"rows",
    "disagree", "apart", "right": the strict-right items})."""
    rows = []
    for x, (flag, info) in zip(items, flags):
        J.spec = spec
        rec = J.decode(x, "wire")
        J.memo.clear()
        strict = bool(rec["correct"])
        kind = "agree" if flag == strict else "other_tokens" if info["other_tokens"] else "disagree"
        rows.append({"id": x["id"], "exact": flag, "strict": strict, "kind": kind, "generated": rec["generated"], "tokens": rec["tokens"],
                     "fail": info["fail"], "argmax_bytes": info["argmax_bytes"]})
    return {"rows": rows, "disagree": sum(r_["kind"] == "disagree" for r_ in rows), "apart": sum(r_["kind"] == "other_tokens" for r_ in rows),
            "right": sum(r_["strict"] for r_ in rows)}


def exact_against_decode(J, entries: list, spec: list) -> dict:
    """Known answer 16: per fit-item entry (`decode_item` strictified, `ids_seq`, `gold_ids`, `vseq`), the seq view's exact flag by bytes
    (teacher-forced through the full forward) against a strict decode (`flags_against_decode`)."""
    flags = [measure(J, "seq", J.run(e["ids_seq"], e["vseq"], spec, None, len(e["gold_ids"])), e["gold_ids"])[1:] for e in entries]
    return flags_against_decode(J, [e["decode_item"] for e in entries], flags, spec)


STOPPED = "stop.json was read during this request"


def score_results(J, fit: list, base, specs: list, halted=None) -> list:
    """Score results for `specs`, as a score request answers them: the weights-only specs on the cached path scored together, in order
    (`score_batch`), the rest one at a time (`score`). `halted()` true before a spec scored alone: it and the rest are {"stopped"}."""
    if any(uses_oracle(sp) for sp in specs):           # the oracle's pointer, beside each fit item's vectors
        for it in fit:
            attach_oracle(J, it)
    off_i = [i for i, sp in enumerate(specs) if off_part(sp) is not None]          # donor_off specs: items outer (`score_off`)
    got = dict(zip(off_i, score_off(J, fit, base, [specs[i] for i in off_i], halted))) if off_i else {}
    site_i = [i for i, sp in enumerate(specs) if site_parts(sp)]                    # site specs: items outer (`score_site`)
    got |= dict(zip(site_i, score_site(J, fit, base, [specs[i] for i in site_i], halted))) if site_i else {}
    batched = [i for i, sp in enumerate(specs) if i not in got and J.use_kv and weights_only(sp)]
    got |= dict(zip(batched, score_batch(J, fit, [specs[i] for i in batched], base))) if batched else {}
    out = []
    for i, sp in enumerate(specs):
        if (i not in got and halted is not None and halted()) or "stopped" in got.get(i, {}):
            out.append({"stopped": STOPPED})
            continue
        sc = got[i] if i in got else score(J, fit, sp, base)
        out.append({"first": sc["score"], "share": sc["share"], "seq": sc["seq"], "exact": sc["exact"], "other_tokens": sc["other_tokens"],
                    "path": sc["path"], "score_gold": SCORE_GOLD, "host_alone": sc["host_alone"]})      # share and exact are not gains (`summary`)
    return out


def yes_no_marks(rows: list, right: str) -> dict:
    """Beside a count or decode on a Yes or No task (rows marked `gold_yes`, `wrote_yes`; `right` the row's flag): the items, the Yes
    golds, the Yes answers written, and the right count on Yes golds and on No golds, so a host that says Yes to everything, or a wiring
    that flips the host's default answer, shows in one line; {} when no row is on such a task."""
    yn = [row for row in rows if "gold_yes" in row]
    return {"yes_no_items": len(yn), "yes_golds": sum(row["gold_yes"] for row in yn), "yes_written": sum(row["wrote_yes"] for row in yn),
            "right_on_yes_golds": sum(bool(row[right]) for row in yn if row["gold_yes"]),
            "right_on_no_golds": sum(bool(row[right]) for row in yn if not row["gold_yes"])} if yn else {}


def count_result(rows: list, which: str, path=None) -> dict:
    """A count request's result for one spec from its rows (`count_items`): right, share, other tokens, per task (`yes_no_marks`)."""
    per_task = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        per_task[row["task"]][0] += int(row["right"])
        per_task[row["task"]][1] += 1
    right = sum(row["right"] for row in rows)
    return {"count": {"list": which, "items": len(rows), "right": right, "share": right / len(rows), "other_tokens": sum(row["other_tokens"] for row in rows),
                      "right_per_task": dict(sorted(per_task.items()))} | yes_no_marks(rows, "right"),
            "rows": path, "score_gold": SCORE_GOLD}


GREEDY_LEAD, GREEDY_EVERY = 40, 5   # the greedy request's defaults: candidates rescored per step, and every how many steps all of them
GREEDY_KA = 3                       # known answer 23: candidates from the exact-spec file


def greedy_path(value_of, candidates: list, start: list, lead=None, every: int = GREEDY_EVERY, step_done=None, halted=None) -> list:
    """The greedy inside the service: forward selection from `start` over `candidates` (parts). `value_of(specs)` gives the value to climb
    for each spec, a list compared in order (the client's `KEYS`; [-inf] for a spec answered with an error). A step rescores the `lead`
    remaining candidates of largest value at their last scoring; at the first step, every `every`-th step after it, and whenever the leading
    ones raise nothing, it rescores every remaining candidate, so the search stops only after a full rescoring. `lead` None rescores every
    candidate at every step: the client's `greedy` exactly. Ties go to the earlier candidate. `step_done(path, spec)` after each step;
    `halted()` true before a step ends the search there. The path [{added, value, rescored, step}]."""
    cur, left, last = list(start), list(range(len(candidates))), {}
    path = [{"added": None, "value": value_of([cur])[0], "rescored": 1, "step": 0}]
    step = 0

    def rescore(cs):
        for c, v in zip(cs, value_of([cur + [candidates[c]] for c in cs])):
            last[c] = v
    while left and not (halted is not None and halted()):
        step += 1
        full = lead is None or (step - 1) % every == 0 or len(left) <= lead
        pick = list(left) if full else sorted(left, key=lambda c: ([-v for v in last[c]], c))[:lead]
        rescore(pick)
        n_ = len(pick)
        best = max(pick, key=lambda c: (last[c], -c))
        if not full and last[best] <= path[-1]["value"]:
            rest = [c for c in left if c not in set(pick)]
            rescore(rest)
            n_ += len(rest)
            best = max(left, key=lambda c: (last[c], -c))
        if last[best] <= path[-1]["value"]:
            break
        cur.append(candidates[best])
        left.remove(best)
        path.append({"added": candidates[best], "value": last[best], "rescored": n_, "step": step})
        if step_done is not None:
            step_done(path, cur)
    return path


def greedy_reason(body: dict, lists: dict, n_scored: int, cap: int):
    """None for a valid greedy request ({kind: greedy, candidates: [part, ...], start: spec, by: seq|exact|first|count, items: a decode
    list (count), lead: a count or null, every: a count}), else the reason. The run's cap must hold the worst case, every candidate
    rescored at every step."""
    by, lead, every, cands = body.get("by", "seq"), body.get("lead", GREEDY_LEAD), body.get("every", GREEDY_EVERY), body.get("candidates")
    count_ = lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1      # noqa: E731
    if not (isinstance(cands, list) and cands and all(isinstance(c, dict) for c in cands)) or not isinstance(body.get("start", []), list):
        return "candidates is a non-empty list of parts; start is a spec"
    if by not in WC.KEYS or by == "decode":
        return "by is seq, exact, first or count"
    if uses_oracle(cands) or uses_oracle(body.get("start", [])):
        return "the oracle uses the gold: a control, never a greedy's candidate or start"
    if by == "count" and body.get("items") not in ("check", "select"):
        return "by count needs items check or select: a greedy selects, and test and fresh are the final-read lists"
    if not (lead is None or count_(lead)) or not count_(every):
        return "lead is a count or null (every candidate at every step); every is a count"
    worst = 1 + len(cands) * (len(cands) + 1) // 2
    return None if n_scored + worst <= cap else f"the run's cap of {cap} scored specs cannot hold this greedy's worst case ({worst} specs)"


def split_parts(spec: list) -> list:
    """A spec's parts as greedy candidates: the parts that are not weights first, then each weights pair as a part of its own."""
    return [p for p in spec if p["part"] != "weights"] + [{**p, "pairs": [q]} for p in spec if p["part"] == "weights" for q in p["pairs"]]


OFF_ITEMS = 3                   # known answers 24a to 24d: fit items with deciding rows
OFF_TOL = 1e-5                  # known answer 24d: a float32 replacement against its float64 definition (relative to its largest value)
OFF_PAIRS = [[10, 7, 12, 8], [13, 2, 12, 6], [10, 3, 12, 6], [4, 3, 13, 4]]      # known answer 24's wiring when the exact-spec file has no weights
                                # parts: known answer 10's pairs and host head 4 3 (the dry run's fake hosts answer to it, so 24c's input has room)


def off_part(spec: list):
    """A spec's donor_off part, or None."""
    return next((p for p in spec if p.get("part") == "donor_off"), None)


def wiring_of(spec: list) -> list:
    """A spec without its donor_off part."""
    return [p for p in spec if p.get("part") != "donor_off"]


def reads_of(spec: list) -> set:
    """The F heads (layer, head) the weights parts of `spec` read."""
    return {(t[0], t[1]) for p in spec if p["part"] == "weights" for q in p["pairs"] for t in pair_terms(q, 1.0)[2]}


def off_reason(spec: list, kind: str):
    """None for a valid donor_off spec, else the reason: one part {"part": "donor_off", "heads": [[layer, head], ...], "mlps": [layer, ...],
    "with": "mean" | "S"} (F's body, layers and heads 0..15, each once), in a score or count request, beside weights parts from F."""
    offs = [p for p in spec if isinstance(p, dict) and p.get("part") == "donor_off"]
    rest = [p for p in spec if not (isinstance(p, dict) and p.get("part") == "donor_off")]
    small = lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 16      # noqa: E731
    p = offs[0]
    if len(offs) != 1:
        return "one donor_off part per spec"
    if kind not in ("score", "count"):
        return "donor_off is served in score and count requests (not decode)"
    if set(p) - {"part", "heads", "mlps", "with"} or p.get("with") not in ("mean", "S"):
        return "a donor_off part has heads, mlps and with (mean or S)"
    heads, mlps = p.get("heads", []), p.get("mlps", [])
    if not (isinstance(heads, list) and all(isinstance(q, list) and len(q) == 2 and small(q[0]) and small(q[1]) for q in heads)
            and len({tuple(q) for q in heads}) == len(heads) and isinstance(mlps, list) and all(small(v) for v in mlps) and len(set(mlps)) == len(mlps)):
        return "heads is a list of distinct [layer, head] of F's body (0..15 each); mlps a list of distinct layers 0..15"
    if not rest or not all(isinstance(q, dict) and q.get("part") == "weights" and q.get("donor", "F") == "F" and not q.get("other", False) for q in rest):
        return "donor_off switches off parts of F under weights parts that read F (no out, direct, rot, heads, donor S or other)"
    return None


def s_rows(fs: list, ss: list) -> list:
    """For each of F's body rows (byte span [a, b)), S's body row holding the same last byte b − 1 (BOS to BOS), which is the row of the
    same span when the two patch alike; for a byte past S's last closed patch (S has not closed it yet), S's last row."""
    out = []
    for a, b in fs:
        j = 0 if (a, b) == (0, 0) else next((i for i, (a_, b_) in enumerate(ss) if a_ <= b - 1 < b_), None)
        if j is None:
            assert b - 1 >= ss[-1][1], f"S has no row holding byte {b - 1} (F's row [{a}, {b})), and the byte is not past S's last patch"
            j = len(ss) - 1
        out.append(j)
    return out


@torch.no_grad()
def mlp_blocks(J, name: str, st: dict, layers: list) -> dict:
    """{layer: [rows, width]}: the MLP block's output (post_feedforward_layernorm's output, the block's addition to the residual) of
    `name`'s body at `layers`, from one forward on its parse's bytes and boundaries."""
    body, got = T.body(J.models[name]), {}
    with contextlib.ExitStack() as es:              # the hooks come off whatever happens in the forward (the error still propagates)
        for L in layers:
            es.callback(body[L].post_feedforward_layernorm.register_forward_hook(lambda m, a, o, L=L: got.__setitem__(L, o[0].detach().clone())).remove)
        J.capture(name, st["x"], st["mask"], st["n_prompt"])
    assert set(got) == set(layers), (sorted(got), layers)
    return got


@torch.no_grad()
def ablated_state(J, st: dict, off: dict, n_bytes: int, blocks=None, record=None) -> dict:
    """F's state from one forward on its clean parse's bytes and boundaries (`st["F"]`: the byte encoder, the pooling into rows and the
    boundaries stay F's own), with each of `off`'s body heads' outputs (its slice of o_proj's input) and body MLPs' outputs (the MLP
    block's addition to the residual, post_feedforward_layernorm's output) replaced at every row: "mean", by its mean over the prompt's
    rows (F's rows whose bytes end within the prompt's first `n_bytes`), the same value at every row, so no answer byte reaches a row
    the host reads (review of 55b416c84, B1: a mean over all rows carried later answer bytes back); "S", by S's at the row holding the
    same last byte (`s_rows`; S's clean parse `st["S"]`, its MLP block outputs `blocks`), which is causal. `record` (known answer 24d):
    filled with each replaced tensor before the replacement, each MLP block's output after it, and the prompt rows."""
    body, d, mean = T.body(J.models["F"]), J.geo[2], off["with"] == "mean"
    fs = H.patch_spans(st["F"]["mask"])
    prow = [i for i, (_, b_) in enumerate(fs) if b_ <= n_bytes]
    sr = None if mean else torch.tensor(s_rows(fs, H.patch_spans(st["S"]["mask"])), device=st["F"]["x"].device)
    if record is not None:
        record["prompt_rows"] = prow
    by = collections.defaultdict(list)
    for L, h_ in off["heads"]:
        by[L].append(h_)

    def heads_pre(L):
        def f(m, args):
            x = args[0].clone()
            for h_ in by[L]:
                sl = slice(h_ * d, (h_ + 1) * d)
                if record is not None:
                    record[("head", L, h_)] = x[0, :, sl].clone()
                x[0, :, sl] = x[0, prow, sl].mean(0, keepdim=True) if mean else st["S"]["z"][L][sr][:, sl].to(x.dtype)
            return (x,) + tuple(args[1:])
        return f

    def mlp_post(L):
        def f(m, args, o):
            o = o.clone()
            if record is not None:
                record[("mlp", L)] = o[0].clone()
            o[0] = o[0][prow].mean(0, keepdim=True) if mean else blocks[L][sr].to(o.dtype)
            return o
        return f
    with contextlib.ExitStack() as es:              # the hooks come off whatever happens in the forward (the error still propagates)
        for L in by:
            es.callback(body[L].self_attn.o_proj.register_forward_pre_hook(heads_pre(L)).remove)
        for L in off["mlps"]:
            es.callback(body[L].post_feedforward_layernorm.register_forward_hook(mlp_post(L)).remove)
            if record is not None:                   # after the replacement: what the residual add receives
                es.callback(body[L].post_feedforward_layernorm.register_forward_hook(
                    lambda m, a, o, L=L: record.__setitem__(("mlp_after", L), o[0].detach().clone())).remove)
        z, _ = J.capture("F", st["F"]["x"], st["F"]["mask"], st["F"]["n_prompt"])
    return {"x": st["F"]["x"], "mask": st["F"]["mask"], "z": z, "n_prompt": st["F"]["n_prompt"], "h": J.h_last, "hs": J.hs_last, "attn": J.attn_last}


@torch.no_grad()
def off_checks(J, fit: list, wiring: list, ceiling: float) -> tuple:
    """Known answers 24a to 24d on OFF_ITEMS fit items with deciding rows, under the weights parts `wiring` (from F); each with its
    registered input. Scores are compared as their per-item, per-view log-odds and mean log-probabilities.
    (a) nothing switched off gives the clean score exactly (the input: (b)'s and (c)'s differences);
    (b) a head the wiring reads in its top layer, switched off, gives exactly the wiring without the pairs that read it, since its output
    reaches no other read head (the input: those pairs are gone from the wiring it runs); on the first item a head and an MLP in the layer above every head the wiring reads change none of
    their moved weights, exactly (the input: the same one layer below that top layer must change them);
    (c) every head and MLP switched off (mean, and S) drops every pair and gives exactly the host alone (the input: the clean wiring is
    not the host alone);
    (d) on the seq view of the first item with an answer row in F's parse, the replaced outputs against their definitions in float64:
    the mean over the prompt's rows; S's at the row holding the same last byte, the rows found a second way; within OFF_TOL (the inputs: a
    mean that also takes the first answer row; another head's mean; S's rows moved by one; each must exceed OFF_TOL).
    Also the seconds of the parses and of one donor_off spec per item and view. (passed per answer, the record)."""
    items = [it for it in fit if it["vec"]["rows"]][:OFF_ITEMS]
    reads, path, nh, d = reads_of(wiring), "kv" if J.use_kv else "full", J.geo[1], J.geo[2]
    top = max(L for L, _ in reads)
    assert 1 <= top < 15, f"known answer 24b needs a layer above and below the wiring's top F layer ({top})"
    off = lambda heads, mlps, w="mean": {"part": "donor_off", "heads": [list(q) for q in heads], "mlps": list(mlps), "with": w}     # noqa: E731
    vals = lambda sc: sc["logodds"] + sc["seq_lp"]      # noqa: E731
    gap = lambda a_, b_: max(abs(x - y) for x, y in zip(vals(a_), vals(b_)))      # noqa: E731
    clean, alone = score(J, items, wiring, None, path), score(J, items, [], None, path)
    t1 = time.time()
    empty = score_off(J, items, None, [wiring + [off([], [])]], path=path)[0]
    t_one = time.time() - t1
    t1 = time.time()
    score_off(J, items, None, [wiring + [off([], [])], wiring + [off([], [top + 1])]], path=path)
    t_two = time.time() - t1
    own = sorted(x for x in reads if x[0] == top)[0]      # a read head of the top layer: its output reaches no other head the wiring reads
    own_off = score_off(J, items, None, [wiring + [off([own], [])]], path=path)[0]
    without = kept_wiring(wiring, off([own], []))
    dropped = sum(len(p["pairs"]) for p in wiring) - sum(len(p["pairs"]) for p in without)
    without_sc = score(J, items, without, None, path) if without else alone
    every = [(L, h_) for L in range(16) for h_ in range(nh)]
    all_m, all_s = (score_off(J, items, None, [wiring + [off(every, range(16), w)]], path=path)[0] for w in ("mean", "S"))
    it = items[0]
    n_b = len(it["item"]["context"].encode("utf-8"))
    st = {n_: SEL.parse(J, n_, it["item"], b"".join(J.to_bytes[t] for t in it["ids"][it["n_prompt"]:])) for n_ in ("F", "S")}
    fw = lambda o: off_vectors(J, it["ids"], it["n_prompt"], st, o, reads, n_b)["fw"]      # noqa: E731
    base_w, up_w, dn_w = fw(off([], [])), fw(off([(top + 1, 0)], [top + 1])), fw(off([(top - 1, 0)], [top - 1]))
    moved = lambda w_: max(float((w_[L][h_] - base_w[L][h_]).abs().max()) for L, h_ in reads)      # noqa: E731
    for it_d in items:                               # (d): the seq view, which holds answer rows in F's parse
        n_d = len(it_d["item"]["context"].encode("utf-8"))
        st_d = {n_: SEL.parse(J, n_, it_d["item"], b"".join(J.to_bytes[t] for t in it_d["gold_ids"][:-1])) for n_ in ("F", "S")}
        if any(b_ > n_d for _, b_ in H.patch_spans(st_d["F"]["mask"])):
            break
    else:
        raise AssertionError("known answer 24d: no item's seq view has an answer row in F's parse")
    L2 = (own[0], (own[1] + 1) % nh)
    rec, rec_s = {}, {}
    st_m = ablated_state(J, st_d, off([own, L2], [top - 1]), n_d, record=rec)
    blocks = mlp_blocks(J, "S", st_d["S"], [top - 1])
    st_s = ablated_state(J, st_d, off([own], [top - 1], "S"), n_d, blocks, record=rec_s)
    fs, ss = H.patch_spans(st_d["F"]["mask"]), H.patch_spans(st_d["S"]["mask"])
    ends = [b_ for _, b_ in ss]
    rows2 = [0 if sp == (0, 0) else min(len(ss) - 1, next((i for i, e in enumerate(ends) if e >= sp[1]), len(ss) - 1)) for sp in fs]   # a second way
    prow = [i for i, (_, b_) in enumerate(fs) if b_ <= n_d]
    first_answer = next(i for i, (_, b_) in enumerate(fs) if b_ > n_d)
    sl = lambda h_: slice(h_ * d, (h_ + 1) * d)      # noqa: E731
    r_ = lambda a_, b_: rel(a_.double(), b_.double())      # noqa: E731
    mean_of = lambda t, rows: t.double()[rows].mean(0, keepdim=True).expand(t.shape[0], -1)      # noqa: E731
    d_gaps = {"mean head": r_(st_m["z"][own[0]][:, sl(own[1])], mean_of(rec[("head", *own)], prow)),
              "mean head 2": r_(st_m["z"][L2[0]][:, sl(L2[1])], mean_of(rec[("head", *L2)], prow)),
              "mean mlp": r_(rec[("mlp_after", top - 1)], mean_of(rec[("mlp", top - 1)], prow)),
              "S head": r_(st_s["z"][own[0]][:, sl(own[1])], st_d["S"]["z"][own[0]][rows2][:, sl(own[1])]),
              "S mlp": r_(rec_s[("mlp_after", top - 1)], blocks[top - 1][rows2])}
    shift = [min(r + 1, len(ss) - 1) for r in rows2]
    d_bad = {"a mean that also takes the first answer row": r_(st_m["z"][own[0]][:, sl(own[1])], mean_of(rec[("head", *own)], prow + [first_answer])),
             "another head's mean": r_(st_m["z"][own[0]][:, sl(own[1])], mean_of(rec[("head", *L2)], prow)),
             "S's rows moved by one": r_(st_s["z"][own[0]][:, sl(own[1])], st_d["S"]["z"][own[0]][shift][:, sl(own[1])])}
    passed = {"a": vals(empty) == vals(clean),
              "b": vals(own_off) == vals(without_sc) and dropped > 0,
              "c": vals(all_m) == vals(alone) and vals(all_s) == vals(alone) and gap(clean, alone) > 0,
              "d": max(d_gaps.values()) <= OFF_TOL and min(d_bad.values()) > OFF_TOL}      # each input breaks the tolerance (one answer row moves a mean of
                                                                                        # hundreds of prompt rows by little: 6e-5 on the fakes, against 1e-7 passing)
    passed["b"] = passed["b"] and moved(up_w) == 0.0 and moved(dn_w) > 0
    per_spec = max(t_two - t_one, 0.0) / (2 * len(items))
    parse = max(t_one / (2 * len(items)) - per_spec, 0.0)
    return passed, {"items": len(items), "wiring": wiring, "own_head": own, "top_layer": top, "a_gap": gap(empty, clean),
                    "b": {"own_head_off_against_the_wiring_without_its_pairs": gap(own_off, without_sc), "pairs_dropped": dropped,
                          "above_moved": moved(up_w), "below_moved": moved(dn_w)},
                    "c": {"every_part_off_mean_against_the_host_alone": gap(all_m, alone), "every_part_off_S_against_the_host_alone": gap(all_s, alone),
                          "the_clean_wiring_against_the_host_alone": gap(clean, alone), "ceiling": ceiling},
                    "d": {"item": it_d["id"], "gaps": d_gaps, "failing": d_bad, "tolerance": OFF_TOL, "f_rows": len(fs), "prompt_rows": len(prow),
                          "s_rows": len(ss), "same_span_rows": sum(a_ == b_ for a_, b_ in zip(fs, [ss[r] for r in rows2]))},
                    "seconds_per_item_view": {"parses": parse, "each_donor_off_spec": per_spec},
                    "estimate_s": {"one spec on 80 fit items (both views)": 160 * (parse + per_spec), "each further spec in the same request (fit)": 160 * per_spec,
                                   "one spec on 120 select items (count)": 120 * (parse + per_spec), "each further spec (select)": 120 * per_spec}}


def kept_wiring(wiring: list, off: dict) -> list:
    """The wiring a donor_off spec runs: every pair that reads a head `off` switches off is dropped, so that host head keeps its own
    weights (the review of 55b416c84: uniform weights there could make the head look needed); a part left with no pair is dropped."""
    gone = {tuple(q) for q in off["heads"]}
    out = []
    for p in wiring:
        pairs = [q for q in p["pairs"] if not any((fl, fh) in gone for fl, fh, _ in pair_terms(q, 1.0)[2])]
        out += [dict(p, pairs=pairs)] if pairs else []
    return out


@torch.no_grad()
def off_vectors(J, ids: list, n_prompt: int, st: dict, off: dict, reads: set, n_bytes: int, blocks=None) -> dict:
    """The vectors a donor_off spec reads on one view (token ids `ids`, the donors' clean parses `st`, the prompt's `n_bytes`): F's moved
    weights at the layers of the heads the wiring reads (`reads`), from `ablated_state`. The pairs reading a switched-off head are
    dropped from the wiring (`kept_wiring`), not given other weights."""
    if off["with"] == "S" and off["mlps"] and blocks is None:          # S's MLP block outputs, when the caller has not taken them
        blocks = mlp_blocks(J, "S", st["S"], off["mlps"])
    stF = ablated_state(J, st, off, n_bytes, blocks)
    return J.vectors(ids, {"F": stF, "S": st["S"]}, n_prompt, sorted({L for L, _ in reads}), [])


@torch.no_grad()
def score_off(J, fit: list, base, specs: list, halted=None, path: str = None) -> list:
    """`score` of donor_off specs, items outer: per fit item and view, the donors parsed once (as `fit_states` parses them), S's MLP block
    outputs taken once when a spec gives MLPs S's, then each spec's vectors (`off_vectors`) and one host forward on the same path as
    `score`. `halted()` true before an item: every spec is {"stopped"}. (summaries, as `summary` gives them)."""
    path = path or ("kv" if J.use_kv else "full")
    offs, wirs = [off_part(sp) for sp in specs], [wiring_of(sp) for sp in specs]
    reads, vals = [reads_of(w) for w in wirs], [collections.defaultdict(list) for _ in specs]
    s_mlps = sorted({L for o in offs if o["with"] == "S" for L in o["mlps"]})
    for it in fit:
        if halted is not None and halted():
            return [{"stopped": STOPPED} for _ in specs]
        for name, ids, _, golds in views(it, True):
            st = {n_: SEL.parse(J, n_, it["item"], b"".join(J.to_bytes[t] for t in ids[it["n_prompt"]:])) for n_ in ("F", "S")}
            blocks = mlp_blocks(J, "S", st["S"], s_mlps) if s_mlps else None
            n_bytes = len(it["item"]["context"].encode("utf-8"))
            for k in range(len(specs)):
                vec = off_vectors(J, ids, it["n_prompt"], st, offs[k], reads[k], n_bytes, blocks)
                vals[k][name].append(measure(J, name, J.run(ids, vec, kept_wiring(wirs[k], offs[k]), it.get("kv") if path == "kv" else None, len(golds)), golds))
            del st, blocks
    return [summary(v, base, path) for v in vals]


def site_needs(specs: list) -> set:
    """(model, kind, layer) of every donor quantity the site parts of `specs` read (with donor S, S in F's place)."""
    out = set()
    for sp in specs:
        for p in site_parts(sp):
            f = p["from"]
            out |= {(p.get("donor", "F"), f["kind"], f["layer"])} | ({("S", f["kind"], f["layer"])} if f["what"] == "F-S" else set())
    return out


@torch.no_grad()
def donor_sites(J, st: dict, needs: set, rows_of: dict) -> dict:
    """{(model, kind, layer): [rows, width] float64}: each donor quantity of `needs` at the donor rows `rows_of[model]` of its parse
    `st[model]`. resid l: the residual stream entering body layer l (layer l − 1's output, which `capture` keeps; l = 16 is the final
    norm's input); attn l: the layer's attention write into the residual (its own post_attention_layernorm of o_proj's output); mlp l:
    the MLP block's write (post_feedforward_layernorm's output, `mlp_blocks`: one more forward of that donor)."""
    blocks = {n: mlp_blocks(J, n, st[n], sorted({l for m, k, l in needs if m == n and k == "mlp"})) for n in sorted({m for m, k, _ in needs if k == "mlp"})}
    out = {}
    for n, k, l in needs:
        r = rows_of[n]
        if k == "resid":
            out[(n, k, l)] = st[n]["hs"][l - 1][r].double()
        elif k == "attn":
            out[(n, k, l)] = T.body(J.models[n])[l].post_attention_layernorm(st[n]["z"][l][r] @ J.w[n][l].T).double()
        else:
            out[(n, k, l)] = blocks[n][l][r].double()
    return out


def site_writes(J, spec: list, q: dict) -> dict:
    """{site_id: [rows, host width] float64} for each site part of `spec`, from the donor quantities `q` (`donor_sites`): F's value, or F
    minus S (with donor S, S in F's place, so F minus S is exactly 0), through its fitted map: a value through the whole affine map (x A
    + b, the host site's vector it predicts), a difference through its linear part only (the bias cancels)."""
    out = {}
    for p in site_parts(spec):
        f, d, A = p["from"], p.get("donor", "F"), J.site_maps[site_fit_key(p)]
        x = q[(d, f["kind"], f["layer"])]
        out[site_id(p)] = x @ A[:-1] + A[-1] if f["what"] == "F" else (x - q[("S", f["kind"], f["layer"])]) @ A[:-1]
    return out


@torch.no_grad()
def host_sites(J, ids: list, sites: set) -> dict:
    """{(kind, layer): [tokens, width] float64}: the host's own vectors at `sites` on one forward over `ids`: resid l, the input of layer
    l (of the final norm for l equal to the layer count); attn l, the attention write (`attn_write`)."""
    O, A_ = J.models["O"], J.hostA
    lay, got = A_.layers(O), {}
    with contextlib.ExitStack() as es:
        for k, l in sites:
            if k == "attn":
                es.callback(attn_write(A_, lay[l]).register_forward_hook(lambda m, a, o, key=(k, l): got.__setitem__(key, (o[0] if isinstance(o, tuple) else o)[0].double())).remove)
            elif l == len(lay):
                es.callback(A_.final_norm(O).register_forward_pre_hook(lambda m, a, key=(k, l): got.__setitem__(key, a[0][0].double())).remove)
            else:
                es.callback(lay[l].register_forward_pre_hook(lambda m, a, kw, key=(k, l): got.__setitem__(key, (a[0] if a else kw["hidden_states"])[0].double()),
                                                             with_kwargs=True).remove)
        O(torch.tensor([ids], device=O.device), use_cache=False)
    assert set(got) == set(sites), (sorted(got), sorted(sites))
    return got


@torch.no_grad()
def fit_sites(J, prompts: list, n_fit: int, keys: list, compare: dict = None) -> dict:
    """Closed-form maps for `keys` ((the model fitted from: F, S or host; its site kind and layer; the host site's kind and layer)), in one
    pass over `prompts` (the first n_fit fit them, the rest are held out): per prompt the host's sites (`host_sites`) and each donor's
    parse of the prompt alone (`J.start`, the parse every join reads) and quantities (`donor_sites`), rows matched by byte span
    (`H.row_map`), the host's row 0 (the beginning of text) left out; with `host`, the host's own site at every row but 0. Moments as map_1
    keeps them (`BJ.Moments`), and the same rows paired at random (prompt k's donor rows with prompt k + 1's host rows, cyclic, the
    host's rows permuted). Per key the ridge map with its weight chosen on the held-out rows (`BJ.choose_ridge`), the same for the rows
    paired at random, and the mean predictor's held-out error; `compare` maps a key to another map ([width + 1, host width]) whose
    held-out error on the same rows is recorded. No task label and no gold enters. ({key: ({"A", "A_random"}, record)})."""
    tok, t0 = J.otok, time.time()
    train, held, shuf = BJ.Moments(), BJ.Moments(), BJ.Moments()
    hsites = {(k[3], k[4]) for k in keys if k[3] != "image"} | {(k[1], k[2]) for k in keys if k[0] == "host"}
    rng = np.random.default_rng(BJ.MAP_SEED)

    def pair(X, Y):
        out_x, out_y = {}, {}
        for k in X:
            n_ = min(len(X[k]), len(Y[k]))
            perm = torch.as_tensor(rng.permutation(n_), device=Y[k].device)
            out_x[k], out_y[k] = X[k][:n_], Y[k][perm]
        return out_x, out_y
    full, J.full, first, prev = J.full, False, None, None
    for k_, x in enumerate(prompts):
        ids = [tok.bos_token_id] + tok.encode(x["context"], add_special_tokens=False)
        spans, hv = H.token_spans(ids, J.to_bytes), host_sites(J, ids, hsites)
        X, Y = {}, {}
        for n in sorted({k[0] for k in keys} - {"host"}):
            st = J.start(n, x, False)
            rm = H.row_map(spans, H.patch_spans(st["mask"]))
            hr = sorted(r for r in rm if r > 0)
            ks = [k for k in keys if k[0] == n]
            q = donor_sites(J, {n: st}, {(n, k[1], k[2]) for k in ks}, {n: [rm[r] for r in hr]})
            for k in ks:
                X[k], Y[k] = q[(n, k[1], k[2])], hv[(k[3], k[4])][hr]
            del st, q
        for k in keys:
            if k[0] == "host" and k[3] == "image":  # known answer 27f: the host's site to a fixed linear image of itself
                X[k] = hv[(k[1], k[2])][1:]
                Y[k] = X[k] @ image_matrix(X[k].shape[1], X[k].device)
            elif k[0] == "host":
                X[k], Y[k] = hv[(k[1], k[2])][1:], hv[(k[3], k[4])][1:]
        J.memo.clear()
        if k_ < n_fit:
            train.add(X, Y)
            if prev is None:
                first = Y
            else:
                shuf.add(*pair(prev, Y))
            prev = X
        else:
            held.add(X, Y)
    shuf.add(*pair(prev, first))
    J.full, out = full, {}
    for k in keys:
        A, lam, errs, edge = BJ.choose_ridge(train, held, k)
        Ar, lam_r, errs_r, _ = BJ.choose_ridge(shuf, held, k)
        mean = torch.zeros_like(train.C[k])
        mean[-1] = train.C[k][-1] / train.G[k][-1, -1]
        rec = {"key": list(k), "rows_fit": int(train.G[k][-1, -1]), "rows_held": int(held.G[k][-1, -1]), "ridge_factor": lam, "edge": edge,
               "heldout_error": errs[lam], "mean_predictor": BJ.map_error(mean, held, k), "random_paired": errs_r[lam_r], "random_ridge_factor": lam_r,
               "map_bytes": A.numel() * A.element_size(), "prompts": [n_fit, len(prompts) - n_fit], "pass_seconds": time.time() - t0, "pass_keys": len(keys)}
        if compare is not None and k in compare:
            rec["compare_heldout_error"] = BJ.map_error(compare[k], held, k)
        out[k] = ({"A": A, "A_random": Ar}, rec)
    return out


def site_dev_prompts(dev: list, word: list, per_task: int, out_ids: set, out_ctx: set) -> list:
    """`BJ.dev_prompts`' task-format fit text for the site maps: per task of the dev file up to `per_task` dev contexts by its seed, none
    sharing a word, sentence or stem with the test items (its rule), and none of this run's list or fit items (`out_ids`, `out_ctx`: the
    map is then out of sample at their prompt rows, the first deciding row among them; the review of 1d1f69405, N2); fewer where fewer
    remain."""
    units = {x["word_or_sentence"] for x in word}
    stems = {BJ.stem(u) for u in units if " " not in u}
    by = collections.defaultdict(list)
    for x in sorted(dev, key=lambda y: y["id"]):
        if x["id"] not in out_ids and x["context"] not in out_ctx and x["word_or_sentence"] not in units and (" " in x["word_or_sentence"] or BJ.stem(x["word_or_sentence"]) not in stems):
            by[x["task"]].append(x)
    return [x for t in sorted(by) for x in random.Random(f"{BJ.MAP_SEED}:dev:{t}").sample(by[t], min(per_task, len(by[t])))]


IMAGE_SEED = 20261113           # known answer 27f: the fixed asymmetric matrix a host site is mapped to


def image_matrix(d: int, device):
    """Known answer 27f's fixed asymmetric matrix [d, d] (Gaussian, seeded; its transpose is another matrix)."""
    return (torch.randn(d, d, generator=torch.Generator(device="cpu").manual_seed(IMAGE_SEED), dtype=torch.float64) / d ** 0.5).to(device)


def need_sites(J, specs: list) -> None:
    """Every map the site parts of `specs` read that the session does not hold, fitted or loaded (`J.site_fit`)."""
    keys = sorted({site_fit_key(p) for sp in specs for p in site_parts(sp)} - set(J.site_maps))
    if keys:
        J.site_fit(keys)


@torch.no_grad()
def score_site(J, fit: list, base, specs: list, halted=None, path: str = None) -> list:
    """`score` of specs with site parts, items outer: per fit item and view the donors parsed once (as `fit_states` parses them) and every
    donor quantity the specs read taken at the view's deciding rows (`donor_sites`), then per spec its writes (`site_writes`) beside the
    item's stored vectors and one host forward on the same path as `score`. `halted()` true before an item: every spec is {"stopped"}.
    (summaries, as `summary` gives them)."""
    need_sites(J, specs)
    path, needs, vals = path or ("kv" if J.use_kv else "full"), site_needs(specs), [collections.defaultdict(list) for _ in specs]
    for it in fit:
        if halted is not None and halted():
            return [{"stopped": STOPPED} for _ in specs]
        for name, ids, vec, golds in views(it, True):
            q = {}
            if vec["rows"]:
                st = {n_: SEL.parse(J, n_, it["item"], b"".join(J.to_bytes[t] for t in ids[it["n_prompt"]:])) for n_ in ("F", "S")}
                q = donor_sites(J, st, needs, {n_: [vec["maps"][n_][r] for r in vec["rows"]] for n_ in ("F", "S")})
                del st
            for k, sp in enumerate(specs):
                v = dict(vec, site=site_writes(J, sp, q) if vec["rows"] else {})
                vals[k][name].append(measure(J, name, J.run(ids, v, sp, it.get("kv") if path == "kv" else None, len(golds)), golds))
    return [summary(v, base, path) for v in vals]


def site_reference(J, ids: list, vec: dict, spec: list, shift: int = 0):
    """Known answer 27e's reference, from the layer's definition; nothing of `run`, `ResidIn`, `writes`, `DiffHybrid`, `FinalAdd` or
    `NeoXWrites` is read. A write into the residual entering layer l is added to layer l − 1's output, and for l equal to the layer count
    to the final norm's input by a pre-hook on that norm (on the real hosts the last layer's output; the dry run's fake H puts a running
    mean and a softplus between them); an attention write where the layer adds its attention into the residual:
    OLMo-2's post_attention_layernorm output, GPT-NeoX's layer output (parallel residual), a Llama layer's self_attn output. At the
    deciding rows, by forward hooks; `shift` −1 writes each one layer earlier (the registered input). The logits at every row."""
    O, A_ = J.models["O"], J.hostA
    lay, at, final = A_.layers(O), {}, 0.0
    assert A_.name != "gpt_neox" or O.config.use_parallel_residual, "the reference knows GPT-NeoX's parallel residual"
    for p in site_parts(spec):
        t, v = p["to"], float(p.get("scale", 1.0)) * vec["site"][site_id(p)]
        l = t["layer"] + shift
        assert l >= 1 or t["kind"] == "attn", "the reference writes the residual entering layer 1 and later"
        if t["kind"] == "resid" and l == len(lay):
            final = final + v
            continue
        mod = lay[l - 1] if t["kind"] == "resid" else lay[l].post_attention_layernorm if A_.name == "olmo2" else lay[l] if A_.name == "gpt_neox" else A_.attn(lay[l])
        at[id(mod)] = (mod, at[id(mod)][1] + v if id(mod) in at else v)

    def put(out, v):
        h_ = (out[0] if isinstance(out, tuple) else out).clone()
        h_[0, vec["rows"]] += v.to(h_.dtype)
        return (h_,) + tuple(out[1:]) if isinstance(out, tuple) else h_
    hs = [mod.register_forward_hook(lambda m, a, o, v=v: put(o, v)) for mod, v in at.values()]
    if not isinstance(final, float):
        hs.append(A_.final_norm(O).register_forward_pre_hook(lambda m, a: (put(a[0], final),) + tuple(a[1:])))
    with torch.no_grad():
        logits = O(torch.tensor([ids], device=O.device), use_cache=False).logits[0]
    for h_ in hs:
        h_.remove()
    return logits


def site_part(fk: str, fl: int, what: str, tk: str, tl: int, scale: float = 1.0, donor: str = "F") -> dict:
    return {"part": "site", "from": {"layer": fl, "kind": fk, "what": what}, "to": {"layer": tl, "kind": tk}, "map": "fit", "scale": scale} | (
        {"donor": donor} if donor != "F" else {})


@torch.no_grad()
def site_checks(J, fit: list, base, on_h: bool) -> tuple:
    """Known answers 27a to 27e (GRAFT step 42) on this host, fitted or loaded through `J.site_fit` in one pass: S's residual entering
    layer 14 into the host's residual at the proportional layer (R), S's attention write at layer 12 into the host's at the proportional
    layer (At), S's residual at the final norm's input into the host's (Fi), and the host's residual at R's layer to itself. (The dry
    run's fake F differs from S only from layer 12 on, so the sites are late ones; the real pair differs everywhere.)
    (a) the host's site mapped to itself has a held-out error at most SELF_TOL; the input, the same fit on rows paired at random, above it.
    (b) R's map has a held-out error below the mean predictor's; its map fitted on rows paired at random (the fit that learned nothing:
    the input) is at or above the mean predictor's less RANDOM_TOL. Recorded beside it, not gated: a write of F − S through the random
    map, scaled to the real write's energy on the items (e) reads (a random map's raw size follows its ridge weight, not what it
    learned), against the same write through R's map, each as the mean over fit items of the absolute change in the gold log-odds.
    Whether F − S through a fitted map moves the host more than through a random one is the question step 42 asks (on the dry run's
    fake Pythia, whose map barely beats the mean predictor, it does not), so it does not stop a start.
    (c) R with S in F's place scores first and seq exactly 0; the input, R with F, does not.
    (d) on H a readout: per layer, S's attention write into H's (the sites `proc`'s `out` and `direct` read) against `proc`'s Procrustes
    map, their held-out errors on the same rows, and the scores of the 16 site parts against out proc on every layer.
    (f) the host's residual at R's layer fitted to a fixed asymmetric linear image of itself (`image_matrix`), applied through
    `site_writes` to two held-out prompts' rows, reproduces the image within SELF_TOL; the input, the same map with its linear part
    transposed, does not (both widths are 2048 on these hosts, so nothing else would catch a transposed map: the review of 1d1f69405, N1).
    (e) in float64 on ZERO_ITEMS fit items, R, At and Fi through `run` against `site_reference`, and against it one layer earlier (the
    input), each through a fixed random map in place of its fitted one (where a write lands does not depend on the map, and a fitted map
    can be near 0 where the host site barely varies). (passed, the record)."""
    nH = J.hgeo[0]
    pl = {fl: hl for fl, hl in proportional_layers(16, nH)}
    R, At, Fi, Sf = ("S", "resid", 14, "resid", pl[14]), ("S", "attn", 12, "attn", pl[12]), ("S", "resid", 16, "resid", nH), ("host", "resid", pl[14], "resid", pl[14])
    IM = ("host", "resid", pl[14], "image", pl[14])
    proc = {("S", "attn", L, "attn", L): torch.cat([J.diff_maps["proc"][L], torch.zeros_like(J.diff_maps["proc"][L][:1])]) for L in range(16)} if on_h else {}
    t0 = time.time()
    got = J.site_fit([R, At, Fi, Sf, IM] + list(proc), proc)
    t_fit = time.time() - t0
    rec = {k_: got[k][1] for k_, k in (("R", R), ("At", At), ("Fi", Fi), ("self", Sf))} | {"fit_seconds": t_fit}
    ok = {"a": got[Sf][1]["heldout_error"] <= SELF_TOL < got[Sf][1]["random_paired"]}
    tok = J.otok                                     # (f) orientation: the image map applied through `site_writes` to held-out host rows
    X_h = torch.cat([host_sites(J, [tok.bos_token_id] + tok.encode(x["context"], add_special_tokens=False), {("resid", pl[14])})[("resid", pl[14])][1:]
                     for x in J.site_held[:2]])
    probe, A_im = site_part("resid", 1, "F", "resid", 0), got[IM][0]["A"]
    kp = site_fit_key(probe)
    kept = J.site_maps.get(kp)
    errs_f = []
    for A_ in (A_im, torch.cat([A_im[:-1].T, A_im[-1:]])):                     # the fitted map, and its linear part transposed (the input)
        J.site_maps[kp] = A_
        errs_f.append(rel(site_writes(J, [probe], {("F", "resid", 1): X_h})[site_id(probe)], X_h @ image_matrix(X_h.shape[1], X_h.device)))
    if kept is None:
        del J.site_maps[kp]
    else:
        J.site_maps[kp] = kept
    ok["f"] = errs_f[0] <= SELF_TOL < errs_f[1]
    rec["f"] = {"heldout_rows": len(X_h), "error": errs_f[0], "transposed": errs_f[1], "tolerance": SELF_TOL, "fit": got[IM][1]}
    pR, pS = [site_part("resid", 14, "F-S", "resid", pl[14])], [site_part("resid", 14, "F-S", "resid", pl[14], donor="S")]
    t1 = time.time()
    real, zero = score_site(J, fit, base, [pR, pS])
    t_spec = (time.time() - t1) / 2
    O, items = J.models["O"], [x for x in fit if x["vec"]["rows"]][:ZERO_ITEMS]
    specs = [[site_part("resid", 14, "F-S", "resid", pl[14])], [site_part("attn", 12, "F-S", "attn", pl[12])], [site_part("resid", 16, "F-S", "resid", nH)]]
    qs_ = []
    for it in items:                                 # the donor quantities of (b)'s energy match and of (e), on the items (e) reads
        st = {n_: SEL.parse(J, n_, it["item"], b"".join(J.to_bytes[t] for t in it["ids"][it["n_prompt"]:])) for n_ in ("F", "S")}
        qs_.append(donor_sites(J, st, site_needs(specs), {n_: [it["vec"]["maps"][n_][r] for r in it["vec"]["rows"]] for n_ in ("F", "S")}))
        del st
    energy = lambda A: sum(float(((q[("F", "resid", 14)] - q[("S", "resid", 14)]) @ A[:-1]).pow(2).sum()) for q in qs_)      # noqa: E731
    assert energy(got[R][0]["A_random"]) > 0, "the map fitted on rows paired at random writes exactly 0"
    ratio = (energy(got[R][0]["A"]) / energy(got[R][0]["A_random"])) ** 0.5     # the random map's write scaled to the real write's energy
    J.site_maps[R] = got[R][0]["A_random"]
    rand = score_site(J, fit, base, [[site_part("resid", 14, "F-S", "resid", pl[14], ratio)]])[0]
    J.site_maps[R] = got[R][0]["A"]
    move = lambda r_: float(np.mean(np.abs(np.asarray(r_["logodds"]) - np.asarray(base["first"][r_["path"]]))))      # noqa: E731
    rR = got[R][1]
    ok["b"] = rR["heldout_error"] < rR["mean_predictor"] and rR["random_paired"] >= rR["mean_predictor"] - RANDOM_TOL
    ok["c"] = (zero["score"], zero["seq"]) == (0.0, 0.0) and real["score"] != 0.0
    rec |= {"b": {"move_real": move(real), "move_random": move(rand), "random_scale_to_real_energy": ratio, "random_moves_less": move(rand) < move(real)},
            "c": {"S_in_F": [zero["score"], zero["seq"]], "F": [real["score"], real["seq"]]},
            "seconds_per_site_spec": t_spec}
    if on_h:
        sites16 = [site_part("attn", L, "F-S", "attn", L) for L in range(16)]
        rec["d"] = {"per_layer": [{"layer": L, "site_heldout_error": got[k][1]["heldout_error"], "proc_heldout_error": got[k][1].get("compare_heldout_error"),
                                   "mean_predictor": got[k][1]["mean_predictor"]} for L, k in enumerate(proc)],
                    "site_attn_every_layer": {k_: v_ for k_, v_ in score_site(J, fit, base, [sites16])[0].items() if k_ in ("score", "seq", "exact", "share")},
                    "out_proc_every_layer": {k_: v_ for k_, v_ in score(J, fit, [{"part": "out", "map": "proc", "layers": list(range(16)), "scale": 1.0}], base).items()
                                             if k_ in ("score", "seq", "exact", "share")},
                    "how_they_differ": ("proc: per layer orthogonal Procrustes (no bias, no ridge) from main's landed attention writes at token rows "
                                        "to H's; site: a ridge map with a bias, its weight chosen on held-out rows, from S's attention writes at byte "
                                        "patches matched by span to H's rows; proc's difference puts F's and S's o_proj outputs through S's "
                                        "post_attention_layernorm, site puts each through its own")}
    g_ = torch.Generator(device="cpu").manual_seed(BJ.MAP_SEED)
    for k in (R, At, Fi):                            # fixed random maps for the placement check; the fitted ones come back after it
        A = J.site_maps[k]
        J.site_maps[k] = (torch.randn(A.shape, generator=g_, dtype=torch.float64) / A.shape[0] ** 0.5).to(A.device)
    vecs = [[dict(it["vec"], site=site_writes(J, sp, q)) for sp in specs] for it, q in zip(items, qs_)]
    O.double()
    per = {n_: [0.0, 0.0] for n_ in ("R", "At", "Fi")}
    for it, vs in zip(items, vecs):
        for n_, sp, v in zip(("R", "At", "Fi"), specs, vs):
            a_ = J.run(it["ids"], v, sp, None, len(it["ids"]))
            per[n_] = [max(per[n_][0], rel(a_, site_reference(J, it["ids"], v, sp))), max(per[n_][1], rel(a_, site_reference(J, it["ids"], v, sp, -1)))]
    gap, bad = max(v_[0] for v_ in per.values()), min(v_[1] for v_ in per.values())
    O.float()
    assert all(p_.dtype == torch.float32 for p_ in O.parameters()), "the host did not return to float32"
    for k in (R, At, Fi):
        J.site_maps[k] = got[k][0]["A"]
    ok["e"] = gap <= EXACT64 and bad >= RULE_ROOM * EXACT64
    rec["e"] = {"largest_relative_gap": gap, "one_layer_earlier": bad, "per_spec": per, "tolerance": EXACT64, "room": RULE_ROOM, "specs": specs}
    return ok, rec


def seen_right(r16: dict) -> bool:
    """Known answers 16 and 22: no disagreement, and every spec but the host alone has a strict-right item among its items (a comparison
    of two flags that never sees a true one proves nothing)."""
    return all(r_["disagree"] == 0 for r_ in r16.values()) and all(r_["right"] > 0 for k_, r_ in r16.items() if k_ != "the host alone")


def spec_layers(specs: list, donor: str) -> list:
    """The donor layers the weights parts of `specs` read from `donor` (F or S)."""
    return sorted({t[0] for sp in specs for p in sp if p["part"] == "weights" and p.get("donor", "F") == donor for q in p["pairs"] for t in pair_terms(q, 1.0)[2]})


@torch.no_grad()
def count_items(J, items: list, specs: list, others: dict = None, index: list = None, write=None, halted=None, pointer_golds=None) -> list:
    """`count`: per item of a decode list (strictified, so its gold runs through the closing), one teacher-forced pass per spec over the
    prompt and the target's tokens but its last. The donors parse the item's prompt (a spec with "other": its other item's, rows matched
    as the decode matches them) plus the target's bytes before its last token; the vectors are built once per item for every spec's
    layers; each spec's argmax tokens are read by the by-bytes rule (`by_bytes`). `write` gets each item's rows as it finishes; `halted()`
    true before an item ends the pass there (the caller reads `halted()` again to know). Per spec
    (`index` its index in the request), the rows {spec_index, id, task, right, other_tokens, fail (the first failing position),
    argmax_bytes (that argmax token's bytes), other (the other item's id)}."""
    index = list(range(len(specs))) if index is None else index
    uses = [any(p.get("other", False) for p in sp) for sp in specs]
    offs = [off_part(sp) for sp in specs]                # donor_off specs: F's clean parse kept for the switched-off forwards (`off_vectors`)
    s_mlps = sorted({L for o in offs if o is not None and o["with"] == "S" for L in o["mlps"]})
    fl, sl, out = spec_layers(specs, "F"), spec_layers(specs, "S"), [[] for _ in specs]
    needs = site_needs(specs)                            # site specs: the donor quantities at each item's deciding rows, then each spec's writes
    if needs:
        need_sites(J, specs)
    for x in items:
        if halted is not None and halted():
            break
        prompt = [J.otok.bos_token_id] + J.otok.encode(x["context"], add_special_tokens=False)
        g = J.otok.encode(x["gold"], add_special_tokens=False)
        assert b"".join(J.to_bytes[t] for t in g) == x["gold"].encode("utf-8"), f"{x['id']}: the target does not rebuild from its tokens"
        ids, prefix, vecs, clean = prompt + g[:-1], b"".join(J.to_bytes[t] for t in g[:-1]), {}, None
        for uo in sorted(set(uses)):
            src = others[x["id"]] if uo else x
            st = {n_: SEL.parse(J, n_, src, prefix) for n_ in ("F", "S")}
            vecs[uo] = J.vectors(ids, st, len(prompt), fl, sl, BJ.template_bytes(x) if uo else None)
            if needs and vecs[uo]["rows"]:
                vecs[uo]["site_q"] = donor_sites(J, st, needs, {n_: [vecs[uo]["maps"][n_][r] for r in vecs[uo]["rows"]] for n_ in ("F", "S")})
            if not uo and any(o is not None for o in offs):
                clean = st
            del st
        blocks = mlp_blocks(J, "S", clean["S"], s_mlps) if s_mlps else None
        if any(uses_oracle(sp) for sp in specs):
            ptr = (x["gold"] if pointer_golds is None else pointer_golds[x["id"]]).encode("utf-8")
            vecs[False]["oracle"] = oracle_pointer(J, ids, len(prompt), x["context"], ptr, vecs[False]["rows"])
        rows = []
        for k, (sp, uo) in enumerate(zip(specs, uses)):
            vec = vecs[uo] if offs[k] is None else off_vectors(J, ids, len(prompt), clean, offs[k], reads_of(sp), len(x["context"].encode("utf-8")), blocks)
            if site_parts(sp):
                vec = dict(vec, site=site_writes(J, sp, vec["site_q"]) if vec["rows"] else {})
            top = J.run(ids, vec, wiring_of(sp) if offs[k] is None else kept_wiring(wiring_of(sp), offs[k]), None, len(g)).reshape(len(g), -1).argmax(-1).tolist()
            info = by_bytes(J, top, g)
            rows.append({"spec_index": index[k], "id": x["id"], "task": x["task"], "right": info["right"], "other_tokens": info["other_tokens"],
                         "fail": info["fail"], "argmax_bytes": info["argmax_bytes"], "other": others[x["id"]]["id"] if uo else None}
                        | ({"gold_yes": x["gold"].startswith("Yes"), "wrote_yes": J.to_bytes.get(top[0], b"").startswith(b"Yes")} if x["task"] in ZS.YES_NO else {}))
            out[k].append(rows[-1])
        if write is not None:
            write(rows)
        del clean, blocks
    return out


def s_identity(J, fit: list, base) -> tuple:
    """Known answer 11: S's weights on every head's identity pair, scored (first and seq). On main S's body is the host's, so it leaves
    both at 0 within KV_TOL. (passed, the two scores)."""
    spec = [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads], "donor": "S"}]
    r = score_batch(J, fit, [spec], base)[0] if J.use_kv else score(J, fit, spec, base)
    return max(abs(r["score"]), abs(r["seq"])) <= KV_TOL, {"first": r["score"], "seq": r["seq"], "exact": r["exact"]}


def view_gap(A, B) -> float:
    """The largest |difference| over items and both views (first's log-odds, seq's mean log-probability) between two lists of scores."""
    return max([0.0] + [abs(x - y) for a_, b_ in zip(A, B) for k in ("logodds", "seq_lp") for x, y in zip(a_[k], b_[k])])


def float64_norms(O) -> list:
    """For the float64 pass: every RMS norm of the host that casts its input to float32 inside (transformers' Olmo2RMSNorm does:
    `hidden_states.to(torch.float32)`, then the result back to the input's dtype) gets a forward with the same arithmetic in its input's
    dtype; restored with `del m.forward`. GPT-NeoX's norms are nn.LayerNorm and keep the input's dtype. The patched modules."""
    patched = []
    for m in O.modules():
        if type(m).__name__.endswith("RMSNorm") and hasattr(m, "variance_epsilon"):
            m.forward = lambda x, m=m: m.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + m.variance_epsilon))
            patched.append(m)
    return patched


def noise_floor(J, fit: list, specs: list, wspecs: list, faithful_norms: bool = True) -> dict:
    """The host's own float32 error and the float64 exactness of the cache and the batch, on PROBE_ITEMS fit items with deciding rows:
    `specs` scored by the full forward in float32, then with the whole host in float64 (`.double()`, and back to float32 after, which is
    exact) by the full forward, the cached path (prefix caches rebuilt in float64) and, for the weights-only `wspecs`, batched against
    alone. item_floor: the largest float32-against-float64 gap of an item's log-odds or mean log-probability; score_floor: the same for a
    score (the mean over the probe items); exact_cached, exact_batched: the float64 gaps that must vanish. The host's RMS norms that cast
    to float32 inside run in float64 for the pass (`float64_norms`; `faithful_norms` False leaves them, the registered input: on OLMo the
    float64 gaps then sit at float32 rounding, 3.7e-7 on H). The rotary cos and sin stay the model's own float32 values, the same in both
    paths for every position."""
    O, t1 = J.models["O"], time.time()
    probe = [dict(it) for it in fit if it["vec"]["rows"]][:PROBE_ITEMS]
    f32 = [score(J, probe, sp, None, "full") for sp in specs]
    O.double()
    patched = float64_norms(O) if faithful_norms else []
    for it in probe:
        it["kv"] = kv_prefix(J, it)
    f64, c64 = [score(J, probe, sp, None, "full") for sp in specs], [score(J, probe, sp, None, "kv") for sp in specs]
    b64, a64 = score_batch(J, probe, wspecs, None), [score(J, probe, sp, None, "kv") for sp in wspecs]
    mem64 = gpu_memory()
    for m in patched:
        del m.forward
    O.float()
    assert all(p_.dtype == torch.float32 for p_ in O.parameters()), "the host did not return to float32"
    mean_gap = max(max(abs(float(np.mean(a_[k])) - float(np.mean(b_[k]))) for k in ("logodds", "seq_lp")) for a_, b_ in zip(f32, f64))
    return {"item_floor": view_gap(f32, f64), "score_floor": mean_gap, "exact_cached": view_gap(c64, f64), "exact_batched": view_gap(b64, a64),
            "items": len(probe), "specs": specs, "batched_specs": len(wspecs), "seconds": time.time() - t1, "memory_float64": mem64,
            "rms_norms_run_in_float64": len(patched), "rotary": "the model's own float32 cos and sin, the same values in both paths"}


def cache_gates(J, fit: list, specs: list, many: list, probe_extra: list = ()) -> tuple:
    """Known answers 8 (cached against full, the 20 `specs`) and 9 (batched against alone, the weights-only `many`) against the measured
    noise floor (`noise_floor`, on the first PROBE_SPECS of each). (passed 8, passed 9, the record)."""
    floor = noise_floor(J, fit, specs[:PROBE_SPECS] + list(probe_extra), many[:PROBE_SPECS])      # probe_extra: cached out and direct, where the host has them
    allow = NOISE_K * floor["item_floor"] + NOISE_ABS
    _, rows8 = kv_check(J, fit, specs)
    _, rows9 = batch_check(J, fit, many)
    gap8, gap9 = max(r_["largest_gap"] for r_ in rows8), max(r_["largest_gap"] for r_ in rows9)
    crossed = []                                     # each item given the next item's cache, where its prefix is no longer than the item's own
    for k, it in enumerate(fit):
        kv_o, firsts = fit[(k + 1) % len(fit)].get("kv"), [v_["rows"][0] for _, _, v_, _ in views(it, True) if v_["rows"]]
        if kv_o is not None and firsts and kv_o.get_seq_length() <= min(firsts):
            crossed.append(dict(it, kv=kv_o))
    bad8 = max(r_["largest_gap"] for r_ in kv_check(J, crossed, specs[1:3])[1])
    rev = many[:8]
    bad9 = view_gap(score_batch(J, fit, rev, None), [score(J, fit, sp, None, "kv") for sp in reversed(rev)])
    ok8 = floor["exact_cached"] <= EXACT64 and gap8 <= ITEM_CEIL and floor["score_floor"] <= SCORE_CEIL and bad8 >= NOISE_ROOM * ITEM_CEIL
    ok9 = floor["exact_batched"] <= EXACT64 and gap9 <= ITEM_CEIL and bad9 >= NOISE_ROOM * ITEM_CEIL
    rule = (f"float64 (the logic): gap <= {EXACT64}; float32: gap <= {ITEM_CEIL} (a fixed ceiling) and score_floor <= {SCORE_CEIL}; the wrong input >= "
            f"{NOISE_ROOM} x {ITEM_CEIL}; the measured allowance ({NOISE_K} x item_floor + {NOISE_ABS}) is reported beside, not gated")
    return ok8, ok9, {"floor": floor, "allowance": allow, "rule": rule,
                      "kv": {"rows": rows8, "largest_gap": gap8, "another_items_cache": bad8, "passed": ok8},
                      "batch": {"rows": rows9, "largest_gap": gap9, "specs_in_reverse_order": bad9, "batch": BATCH, "passed": ok9}}


def kv_specs(J, on_main: bool) -> list:
    """Known answer 8's 20 specs: the empty spec and 9 weights specs (single, crossed, scaled, two pairs, every head's identity pair), then
    10 more weights specs on main, or on H 10 specs of out, direct and rot alone and stacked with weights."""
    nL, nh, _ = J.geo
    w = lambda *q, s=1.0: {"part": "weights", "pairs": [list(x) for x in q], "scale": s}      # noqa: E731
    ident = [[L, h_, L, h_] for L, h_ in J.heads]
    specs = [[], [w([12, 6, 12, 6])], [w([13, 2, 12, 6])], [w([0, 0, 15, 15])], [w([5, 3, 5, 3], s=0.5)], [w([9, 9, 9, 9], [9, 10, 3, 1])],
             [{"part": "weights", "pairs": ident}], [{"part": "weights", "pairs": ident, "scale": 2.0}], [w([15, 15, 0, 0])], [w([7, 1, 7, 1], s=-1.0)]]
    if on_main:
        return specs + [[w([L, (3 * L) % nh, (L + 5) % nL, (7 * L + 1) % nh])] for L in range(10)]
    o_, d_, r_ = (lambda M, Ls, s=1.0: {"part": "out", "map": M, "layers": Ls, "scale": s}), (lambda M, s=1.0: {"part": "direct", "map": M, "scale": s}), \
        (lambda L, s=1.0: {"part": "rot", "layer": L, "scale": s})
    return specs + [KA2["dF_U"], [o_("proc", [3, 4], 0.5)], KA2["P1H_proc"], [d_("U", 2.0)], KA2["dR_11"], [r_(5, 0.5)], [w([12, 6, 12, 6]), o_("U", [15])],
                    [r_(8), d_("proc")], [o_("proc", list(range(nL))), r_(11)], [w([13, 2, 12, 6]), r_(11), d_("proc", 0.5)]]


def screen_start(J, fit: list, base, a, M, cache, fit_ids: set, gates: dict, out, stop, t0) -> None:
    """The screen at start (on H and main): made or loaded (`from_cache`), known answer 5 on the real models, the 20-pair readout, and
    out/screen.json; the matrix kept as J.screen_matrix for the screen request."""
    t1 = time.time()
    rev = BJ.HOST_REVISIONS[BJ.MAP_HOST][0] if a.host == "H" else M.PINS["token_1b"]["revision"]
    skey = f"screen/{rev}/" + code_key(BJ, H, T, R, SEL, screen, moved_weights, WireJoin, sorted(fit_ids))
    est, _, s_how = from_cache(cache, skey, lambda: (screen(J, fit), {}), "cpu")
    t_screen = time.time() - t1
    out.save("screen", {"how": s_how, "key": skey, "seconds": t_screen}, t0)
    if J.use_kv:
        many = lambda specs: [r["score"] for r in score_batch(J, fit, specs, base, seq=False)]      # noqa: E731
    else:
        many = lambda specs: [score(J, fit, sp, base, seq=False)["score"] for sp in specs]      # noqa: E731
    if a.core == "real":                             # the stand-in models' scores sit at float32 resolution for this rule (NOTES_wire.md)
        ok5, fd_rows = fd_check(J, est, many)
        gates["5 the screen equals the central difference of the score in the weights scale at its pairs of largest estimate"] = ok5
        out.save("known_answer_5", {"rows": fd_rows, "eps": FD_EPS, "tolerance": [FD_REL, FD_ABS], "room": FD_ROOM, "seconds_for_the_screen": t_screen}, t0)
        if not ok5:
            stop("known answer 5")
    readout = screen_readout(J, est, many)
    out.save("screen_readout", readout, t0)
    for r in readout["pairs"]:
        print(f"[wire screen] pair {r['pair']}: estimate {r['estimate']:+.4f}, score {r['score']:+.4f}", flush=True)
    print(f"[wire screen] rank correlation over {len(readout['pairs'])} pairs: {readout['spearman']:.3f}", flush=True)
    scr = {"F": est.tolist(), "items": len(fit), "index": "layer * heads + head; rows host heads, columns F heads"}
    (out.path / "screen.json").write_text(json.dumps(scr))
    J.screen_matrix = scr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, kw in (("--out", {"required": True}), ("--work", {"default": "/work/wire"}), ("--core", {"default": "real"}), ("--host", {"default": "H", "choices": ("H", "main") + tuple(OTHER_FAMILY)}),
                  ("--dev", {"required": True}), ("--published", {"required": True}), ("--items-from", {"required": True}), ("--ids-from", {"required": True}),
                  ("--per-task", {"type": int, "default": 40}), ("--questions", {}), ("--fit-prompts", {"type": int, "default": 300}),
                  ("--heldout-prompts", {"type": int, "default": 50}), ("--dev-per-task", {"type": int, "default": 25}),
                  ("--diff1-from", {}), ("--diff3h-from", {}), ("--references-from", {}), ("--route1-from", {}),
                  ("--store", {"required": True}), ("--control", {"required": True}),
                  ("--idle-s", {"type": float, "default": 300.0}), ("--cap", {"type": int, "default": 2000000}),
                  ("--fit-per-task", {"type": int, "default": SEL.FIT_PER_TASK}),
                  ("--cache-root", {"default": "s3://pg-lineage-769063704696/results/bytegraft/bench/wire_cache"}), ("--readout-specs", {}), ("--fresh-from", {}), ("--exact-spec", {}), ("--stop-every-s", {"type": float, "default": STOP_EVERY_S}), ("--tasks", {"default": ",".join(BJ.EDIT_TASKS)}), ("--decode-per-task", {"type": int, "default": DEC_ITEMS // 4}), ("--kv", {"action": "store_true"}),
                  ("--select-per-task", {"type": int, "default": SELECT_ITEMS // 4})):
        ap.add_argument(k, **kw)
    a = ap.parse_args()
    on_main, other = a.host == "main", a.host in OTHER_FAMILY
    SEL.FIT_PER_TASK = a.fit_per_task                # select's rule; 20 per task unless a dry run asks for fewer
    tasks = tuple(a.tasks.split(","))                  # the tasks of the fit items and every list (the four word edits by default)
    assert tasks and all(t in IT.TASKS for t in tasks) and len(set(tasks)) == len(tasks), f"--tasks names the bank's tasks once each ({', '.join(IT.TASKS)}): {a.tasks}"
    SEL.EDIT = tasks
    assert on_main or a.exact_spec or a.host in UNSEEN or tasks != BJ.EDIT_TASKS, \
        f"--exact-spec (a wiring for known answers 16 and 22) is required on H and Pythia on the word edits; optional on {', '.join(UNSEEN)} and on other tasks (no known wiring)"
    assert (on_main and a.references_from and a.route1_from) or (a.host == "H" and a.questions and a.diff1_from and a.diff3h_from) \
        or (other and a.questions and not a.readout_specs), \
        "--host main takes --references-from and --route1-from; --host H takes --questions, --diff1-from and --diff3h-from; another family takes --questions (its U map's prompts) and no readout specs yet"
    a.mode = "wire"
    a.row0 = ("id 0, <|endoftext|>, prepended as row 0: Pythia has no beginning-of-text token, and id 0 is the separator before each "
              "document in its training data") if a.host == "pythia" else \
        "the tokenizer's beginning-of-text token, which must be the config's bos_token_id, prepended as row 0" if other else "the host tokenizer's beginning-of-text token"
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "wire")
    out.m["job"] = f"wire_{a.host}"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"
    I, M, Z = lib.core.items, lib.core.models, lib.core.score
    s = lib.model("S")
    lib.tokenizer(s)
    o = lib.model("O")
    J = WireJoin(lib, {"S": s, "F": lib.model("F"), "O": o}, M.tokenizer_for("token_1b", o), [(L, h) for L in range(16) for h in range(16)])
    for m_ in J.models.values():                     # nothing is trained here: no forward builds a graph or holds its tensors
        m_.requires_grad_(False)
    J.keep_resid = tuple(range(J.geo[0]))
    J.sets["wire"] = J.heads
    gates, t0 = {}, time.time()
    cache = BC.open_store(a.cache_root, None)
    if other:                                        # a host of another family through its adapter (OTHER_FAMILY); F's family stays the donors'
        hkey, hkind = OTHER_FAMILY[a.host]
        ph = M.load(hkey, device=str(o.device))
        ph.requires_grad_(False)
        ptok = M.tokenizer_for(hkey, ph)
        if a.host == "pythia":
            assert a.core != "real" or (ptok.bos_token_id == 0 and ptok.convert_ids_to_tokens(0) == "<|endoftext|>"), "row 0 is not id 0, <|endoftext|>"
        assert ptok.bos_token_id is not None and ptok.bos_token_id == ph.config.bos_token_id, \
            f"row 0: the tokenizer's beginning-of-text id {ptok.bos_token_id} is not the config's {ph.config.bos_token_id}"
        otok_main = J.otok                            # main's tokenizer, for the U map
        as_other_host(J, ph, ptok, host_adapter(hkind))
        out.save("host", {"host": a.host, "pin": M.HOST_PINS[hkey], "adapter": J.hostA.name, "geometry": list(J.hgeo), "row0": a.row0,
                          "row0_id": ptok.bos_token_id, "row0_token": ptok.convert_ids_to_tokens(ptok.bos_token_id),
                          "byte_map_tokens": len(J.to_bytes), "vocab_rows": ph.get_output_embeddings().weight.shape[0]}, t0)
    memory = {"models": gpu_memory()}
    print(f"[wire] GPU memory after the models load: {memory['models']}", flush=True)

    def stop(why):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])
    (work / "published.jsonl").write_bytes(read_bytes(a.published))
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    published = {x["id"]: x for x in I.load_set(work / "published.jsonl")}
    dev = I.load_set(work / "dev.jsonl")
    ids, stored3 = BJ.join2_items([json.loads(x) for x in read_bytes(a.items_from).decode().splitlines() if x.strip()], published, a.per_task)
    assert ids == json.loads(read_bytes(a.ids_from))["steps"]["items"]["ids"], "the items are not join_3's"
    word = [published[i] for i in ids if published[i]["task"] in BJ.WORD_TASKS]
    if a.host == "H":                                # the host H and its maps, fitted as diff_1 to diff_4 fitted them
        host, facts = BJ.load_host(J, M, o, BJ.MAP_HOST, gates, out, stop, "H")
        host.requires_grad_(False)
        memory["host"] = gpu_memory()
        (work / "questions.jsonl").write_bytes(read_bytes(a.questions))
        qs = BJ.I_load(work)
        BJ.check_s_norm(J, o)
        mkey = "maps/" + BJ.HOST_REVISIONS[BJ.MAP_HOST][0] + "/" + code_key(BJ, H, T, fit_maps, read_bytes(a.questions), read_bytes(a.dev),
                                                                          a.fit_prompts, a.heldout_prompts, a.dev_per_task, sorted(x["id"] for x in word))
        maps, u, how = from_cache(cache, mkey, lambda: fit_maps(J, o, host, qs, dev, word, a), o.device)
        J.diff_maps = maps                           # known answers 2a to 2c check them, made or loaded
        out.save("maps", {"u_map": u, "maps": sorted(maps), "how": how, "key": mkey}, t0)
    if other:                                        # U between main and a host of another family, over the tokens both spell alike
        (work / "questions.jsonl").write_bytes(read_bytes(a.questions))
        held = BJ.I_load(work)[a.fit_prompts:a.fit_prompts + a.heldout_prompts]
        mkey = "maps/" + M.HOST_PINS[hkey]["revision"] + "/" + code_key(BJ, other_u_map, shared_tokens, final_scale, type(J.hostA), read_bytes(a.questions),
                                                                                a.fit_prompts, a.heldout_prompts)
        maps, u, how = from_cache(cache, mkey, lambda: other_u_map(o, otok_main, ph, ptok, J.hostA, held, Z, J.geo[0]), o.device)
        J.diff_maps = maps
        out.save("maps", {"u_map": u, "maps": sorted(maps), "how": how, "key": mkey}, t0)
        k19 = ("19 the U map's held-out error is below the mean predictor's and the shuffled fit's, and the same rule rejects the map fitted "
               "and tested with the tokens paired at random")
        gates[k19] = map_gate(u)
        print(f"[wire] U map ({a.host}, {how}): {u['shared_tokens']} shared tokens ({u['token_fit_rows']} fitted, {u['token_heldout_rows']} held out, "
              f"{u['shared_left_out_twice_in_a_vocabulary']} left out as spelled twice in a vocabulary); held-out error {u['heldout_error']:.4f}, mean "
              f"predictor {u['mean_predictor']:.4f}, shuffled fit {u['shuffled']:.4f}, tokens paired at random {u['paired_at_random']:.4f}; rho {u['rho']:.4f} ({u['rho_from']}; from the RMS "
              f"{u['rho_from_rms']:.4f})", flush=True)
        if not gates[k19]:
            stop("known answer 19")
    test = [published[i] for i in ids if published[i]["task"] in tasks]       # join_3's items: 40 per task, for every task of the bank
    fresh = [published[i] for i in json.loads(read_bytes(a.fresh_from))["steps"]["items"]["ids"]
             if published.get(i, {}).get("task") in tasks] if a.fresh_from else []      # pair_1's fresh items: 20 per task, for every task of the bank
    assert fresh or not a.fresh_from, f"--fresh-from holds no item of {', '.join(tasks)}"
    units = {x["word_or_sentence"] for x in test + fresh}           # sentences or words kept out of the fit items and the check and select lists
    fresh_out = sum(x["task"] in tasks and x["word_or_sentence"] in units - {y["word_or_sentence"] for y in test} for x in dev)
    t0 = time.time()
    rev = BJ.HOST_REVISIONS[BJ.MAP_HOST][0] if a.host == "H" else M.HOST_PINS[hkey]["revision"] if other else M.PINS["token_1b"]["revision"]
    reserved = a.decode_per_task + a.select_per_task                 # the check and select lists' items, which a Yes or No task's fit leaves out
    fkey = fit_key(rev, read_bytes(a.dev), units, a.fit_per_task, "" if on_main else mkey, type(J.hostA), lib, tasks, reserved)

    def make_fit():
        J.full, keep_ = False, J.keep_resid          # select's parses during the choice keep no attention inputs or residuals
        J.keep_resid = ()
        fit_, counts_ = [], {}
        for t_ in tasks:                             # task by task, in the order named, outside the check and select lists: select's rule, or the balanced rule on a Yes or No task
            f_, c_ = (yes_no_fit if t_ in ZS.YES_NO else edit_fit)(J, dev, units, t_, reserved)
            fit_, counts_ = fit_ + f_, counts_ | c_
        J.full, J.keep_resid = True, keep_
        fit_states(J, fit_)
        return fit_, {"counts": counts_}
    fit, frec, fhow = from_cache(cache, fkey, make_fit, J.models["O"].device)      # the fit items and their vectors, made or loaded
    assert fit, f"no dev item of {', '.join(tasks)} qualifies as a fit item (the host departs from the gold and F writes the departing token)"
    counts = frec["counts"]
    print(f"[wire] fit items' states {fhow} ({fkey}): {len(fit)} items, {time.time() - t0:.0f} s; dev items of the tasks left out as sharing their "
          f"sentence or word with a fresh item (not a test item) {fresh_out}", flush=True)
    for t_, c_ in counts.items():
        if t_ not in ZS.YES_NO:
            print(f"[wire] fit items of {t_}: {c_['fit_departing']} departing of {c_['asked']} asked ({c_['qualify']} of the {c_['candidates']} dev items "
                  f"before the check and select lists' {c_['reserved_left_out']} qualify), and {c_['fit_right']} on which the host and F are right "
                  f"({c_['right_available']} available)", flush=True)
        if t_ in ZS.YES_NO:                          # the balance: F writes the gold on these, the host right or not
            print(f"[wire] fit items of {t_} (balanced): golds {c_['fit_golds']}; F writes the gold on {c_['f_right']} of {c_['candidates']} "
                  f"candidates (golds {c_['candidate_golds']}); the host alone right, teacher-forced at the first answer token, on "
                  f"{c_['host_right_teacher_forced']} of the fit items", flush=True)
    k_ = next(i for i, x in enumerate(fit) if x["vec"]["rows"])      # known answer 25: one item recomputed now against the states held (a stale load stops)
    v25, vs25, g25, ids25 = item_states(J, {k: fit[k_][k] for k in ("id", "item", "ids", "n_prompt")})
    gap25 = max(states_gap(v25, fit[k_]["vec"]), states_gap(vs25, fit[k_]["vseq"]), 0.0 if (g25, ids25) == (fit[k_]["gold_ids"], fit[k_]["ids_seq"]) else float("inf"))
    other25 = next(x for x in fit[k_ + 1:] if x["vec"]["rows"])
    bad25 = max(states_gap(v25, other25["vec"]), states_gap(vs25, other25["vseq"]))      # the registered input: another item's states
    k25 = "25 one fit item's vectors recomputed now equal the states held (made or loaded), and another item's do not"
    gates[k25] = gap25 <= 1e-6 and bad25 > 1e-3
    out.save("known_answer_25", {"item": fit[k_]["id"], "largest_relative_gap": gap25, "another_item": bad25, "states": fhow}, t0)
    if not gates[k25]:
        stop("known answer 25")
    c6s = crossed_first(J, fit, [(q, q) for q in CROSS_ALL[:2]] + [(CROSS_ALL[1], CROSS_ALL[1], False, None, "S")] if other else
                        [(q, q) for q in CROSS_ALL] + [(CROSS_ADD, CROSS_ADD, True), (CROSS_ALL[1], CROSS_ALL[1], False, None, "S")])
    c6 = {"checks": c6s, "passed": all(c["passed"] for c in c6s)}
    assert not a.kv or (a.core != "real" and other), "--kv turns the key-value cache on for a stand-in host of another family (a transformers model); a real host always takes it"
    J.use_kv = a.core == "real" or a.kv             # the stand-in H and main take no key-value cache; the stand-in Pythia and Llama take one with --kv
    for it in fit if J.use_kv else []:
        if it["vec"]["rows"] or it["vseq"]["rows"]:
            it["kv"] = kv_prefix(J, it)
    cb = cache_bytes(fit)
    memory["cache"] = gpu_memory()
    print(f"[wire] fit items' cache: {cb['total'] / 2 ** 20:.1f} MiB; GPU memory after it: {memory['cache']}", flush=True)
    fit_ids = {it["id"] for it in fit}
    gates["6 a crossed weights pair (alone, scaled, a scaled mixture, added, from S) writes into that head exactly the weights recomputed independently, (1 − s) · own + s · Σ c · the donor's (added: own + s · the donor's), times its values"] = c6["passed"]
    out.save("known_answer_6", c6, t0)
    if not c6["passed"]:
        stop("known answer 6")
    lists = {"check": decode_items(dev, units, Z, a.decode_per_task), "select": decode_items(dev, units, Z, a.select_per_task, a.decode_per_task)}
    inside = sorted({x["id"] for k in ("check", "select") for x in lists[k]} & fit_ids)
    lists["test"] = [BJ.strictify(x, Z) for x in test]                 # route_1's final-read lists: the published and fresh edit items
    if a.fresh_from:
        lists["fresh"] = [BJ.strictify(x, Z) for x in fresh]
    gold = {x["id"]: x["gold"] for x in dev} | {x["id"]: published[x["id"]]["gold"] for k in ("test", "fresh") for x in lists.get(k, [])}   # unstrictified, for lenient
    devd = {x["id"]: x for x in dev}
    pools = {"check": devd, "select": devd, "test": published, "fresh": published}
    others = {k: {i: pools[k][v["id"]] for i, v in BJ.pick_others(xs, rest_of(pools[k], xs), pools[k], Z.YES_NO).items()} for k, xs in lists.items()}
    gates["12 every decode item's other item is another item of its task"] = others_ok(lists, others)
    if not gates["12 every decode item's other item is another item of its task"]:
        stop("known answer 12")
    gates["7 the decode items (check and select) are outside this host's fit items"] = not inside
    bare = {vw: sum(not it[vw]["rows"] for it in fit) for vw in ("vec", "vseq")}       # items that score 0 for every spec (review N4)
    out.save("fit", {"counts": counts, "fit_ids": sorted(fit_ids), "states": fhow, "key": fkey, "dev_left_out_for_fresh": fresh_out, "no_deciding_row": {"first": bare["vec"], "seq": bare["vseq"]}, "score_gold": SCORE_GOLD, "decode_ids": {k: [x["id"] for x in v] for k, v in lists.items()}, "decode_inside_fit": inside,
                     "cache_bytes": cb, "memory": dict(memory), "items_rows_tokens": [[len(it["vec"]["rows"]), len(it["ids"]), it["kv"].get_seq_length() if "kv" in it else 0,
                                                                                   len(it["vseq"]["rows"]), len(it["ids_seq"])] for it in fit],
                     "layout": {"n_maps": sum(M_ in J.diff_maps for M_ in MAPS), "rot": any(k.startswith("rot") for k in J.diff_maps),
                                "hidden": J.hostA.out_proj(J.hostA.attn(J.hostA.layers(J.models["O"])[0])).out_features, "geo": list(J.geo),
                                "host_geo": list(J.hgeo)}}, t0)
    if inside:
        stop("known answer 7")
    base = baselines(J, fit)
    plain, plain_seq = [], []
    for it in fit:
        with torch.no_grad():
            plain.append(SEL.logodds(J.models["O"](torch.tensor([it["ids"]], device=J.models["O"].device), use_cache=False).logits[0, -1], it["target"]))
            g = it["gold_ids"]
            plain_seq.append(measure(J, "seq", J.models["O"](torch.tensor([it["ids_seq"]], device=J.models["O"].device), use_cache=False).logits[0, -len(g):], g))
    empty = score(J, fit, [], base)
    k1 = "1 the empty spec is the host alone: first and seq 0, the forward's own log-odds and log-probabilities, the host's teacher-forced exact rate"
    gates[k1] = empty["score"] == 0.0 and empty["seq"] == 0.0 and plain == base["first"]["full"] and [m_[0] for m_ in plain_seq] == base["seq"]["full"] \
        and float(np.mean([m_[1] for m_ in plain_seq])) == base["exact"]["full"]
    out.save("known_answer_1", {"host_exact_teacher_forced": base["exact"]["full"], "host_mean_gold_logprob": float(np.mean(base["seq"]["full"]))}, t0)
    if not gates[k1]:
        stop("known answer 1")
    t1, texts = time.time(), []                      # known answer 1, the texts: the empty spec decodes as the host alone does
    for x in lists["check"][:TEXT_ITEMS]:
        J.spec = []
        texts.append((J.decode(x, "wire")["generated"], J.decode(x, "O")["generated"]))
        J.memo.clear()
    per_item = (time.time() - t1) / (2 * len(texts))
    gates["1b the empty spec's decoded texts equal the host's own greedy decode"] = all(a_ == b_ for a_, b_ in texts)
    out.save("known_answer_1b", {"items": len(texts), "texts": texts}, t0)
    if not gates["1b the empty spec's decoded texts equal the host's own greedy decode"]:
        stop("known answer 1b")
    ok13, r13 = identity_check(J, [it["ids_seq"] for it in fit[:IDENT_ITEMS]])
    gates["13 the host's own attention weights and values through the adapter equal its attention output at every layer within the float32 error measured there (the identity pair)"] = ok13
    out.save("known_answer_13", r13 | {"adapter": J.hostA.name}, t0)
    w13 = r13["worst"]
    print(f"[wire] known answer 13 ({J.hostA.name}): worst layer {w13['layer']} head {w13['head']} row {w13['row']}, gap {w13['gap']:.2e}, largest score "
          f"there {w13['largest_abs_score_at_head_row']:.1f}; at that layer {json.dumps({k: f'{v:.2e}' for k, v in r13['per_layer'][w13['layer']].items() if k != 'layer' and not isinstance(v, bool)})}; "
          f"failing readings {json.dumps({k: f'{v:.2e}' for k, v in r13['failing_readings'].items()})}; forward {json.dumps(r13['forward'])}", flush=True)
    if not ok13:
        stop("known answer 13")
    ok14, gap14 = sum_check(fit)
    gates["14 F's weights moved onto the host's rows sum to 1 at every deciding row"] = ok14
    out.save("known_answer_14", {"largest_gap": gap14, "tolerance": SUM_TOL}, t0)
    if not ok14:
        stop("known answer 14")
    if other:                                        # known answer 15 on a host of another family: WeightsSwap against a reference from the definition
        items15 = lists["check"][:ROUTE_ITEMS]
        allow15 = {r_["layer"]: r_["allowance"] for r_ in r13["per_layer"]}         # reported beside; the gate is the fixed float32 ceiling
        unit = {L: 1.0 for L in allow15}
        gap15, bad15 = neox_outputs(J, items15, NEOX_PAIRS, unit), neox_outputs(J, items15[:1], NEOX_PAIRS, unit, swap=True)
        k15 = "15a a crossed weights spec writes the same dense outputs at the deciding rows through WeightsSwap as through a reference from the definition, within a fixed float32 ceiling"
        gates[k15] = gap15 <= IDENT_CEIL and bad15 >= NOISE_ROOM * IDENT_CEIL
        out.save("known_answer_15", {"pairs": NEOX_PAIRS, "items": len(items15), "largest_relative_gap": gap15, "pairs_swapped_on_reference_side": bad15,
                                     "ceiling": IDENT_CEIL, "measured_allowance": {L: allow15[L] for L in sorted({q[0] for q in NEOX_PAIRS})}}, t0)
        if not gates[k15]:
            stop("known answer 15a")
        J.spec, stored15 = [{"part": "weights", "pairs": NEOX_PAIRS}], {}
        for x in items15:
            stored15[x["id"]] = J.decode(x, "wire_ref")
            J.memo.clear()
        BJ.decode_against(J, items15, stored15, "wire", "15b a crossed weights spec decodes the same texts through WeightsSwap as through the reference", out, stop, gates, near=True)
    if not other:                                    # known answer 15: WeightsSwap against route_1's own path, on a crossed spec
        Jr = R.RouteJoin(lib, {n_: J.models[n_] for n_ in ("S", "F", "O")}, J.otok, J.order)
        items15 = lists["check"][:ROUTE_ITEMS]
        Jr.templates = {x["id"]: BJ.template_bytes(x) for x in items15}
        gap15, bad15 = route_outputs(J, Jr, items15, ROUTE_PAIRS), route_outputs(J, Jr, items15[:1], ROUTE_PAIRS, swap=True)
        k15 = "15a a crossed weights spec writes the same o_proj outputs at the deciding rows through WeightsSwap as through route_1's path"
        gates[k15] = gap15 <= R.TOL and bad15 > R.TOL
        out.save("known_answer_15", {"pairs": ROUTE_PAIRS, "items": len(items15), "largest_relative_gap": gap15, "tolerance": R.TOL,
                                     "pairs_swapped_on_route_side": bad15}, t0)
        if not gates[k15]:
            stop("known answer 15a")
        Jr.pairs, stored15 = route_pairs(ROUTE_PAIRS), {}
        for x in items15:
            stored15[x["id"]] = Jr.decode(x, R.PAIR_CELL)
            Jr.memo.clear()
        J.spec = [{"part": "weights", "pairs": ROUTE_PAIRS}]
        BJ.decode_against(J, items15, stored15, "wire", "15b a crossed weights spec decodes the same texts through WeightsSwap as through route_1's path",
                          out, stop, gates, near=True)
    def greedy_values(by, which_, specs_, tally) -> list:
        """The values a greedy climbs for `specs_` (`WC.KEYS[by]`): score results, or count shares on the list `which_`; [-inf] for a spec
        with a reason against it. `tally[0]` counts the scored specs."""
        whys = [spec_reason(sp, a.host, "count" if by == "count" else "score", J.hgeo[0], J.hgeo[1]) for sp in specs_]
        ok_ = [sp for sp, w_ in zip(specs_, whys) if w_ is None]
        tally[0] += len(ok_)
        res = iter(([count_result(r_, which_) for r_ in count_items(J, lists[which_], ok_, others[which_])] if by == "count" else score_results(J, fit, base, ok_))
                   if ok_ else [])
        return [list(WC.KEYS[by](next(res))) if w_ is None else [float("-inf")] for w_ in whys]

    def client_ask(which_):
        """`WC.greedy`'s ask, answered in this process as a score or count request would answer it."""
        return lambda kind_, specs_: ([count_result(r_, which_) for r_ in count_items(J, lists[which_], specs_, others[which_])] if kind_ == "count"
                                      else score_results(J, fit, base, specs_))
    specs16 = {"the host alone": []}                 # known answer 16: exact (gold + closing) against a strict decode, on the first fit items
    if a.exact_spec:
        specs16["the exact-spec file"] = json.loads(read_bytes(str(repo_path(a.exact_spec))))
        assert spec_reason(specs16["the exact-spec file"], a.host, "score", J.hgeo[0], J.hgeo[1]) is None, spec_reason(specs16["the exact-spec file"], a.host, "score", J.hgeo[0], J.hgeo[1])
    def show(n_, rr):
        for k_, r_ in rr.items():
            print(f"[wire] known answer {n_}, {k_}: {sum(x['kind'] == 'agree' for x in r_['rows'])} agree, {r_['apart']} spelled the target in other "
                  f"tokens, {r_['disagree']} disagree; by bytes {sum(x['exact'] for x in r_['rows'])}, strict {r_['right']} of {len(r_['rows'])}", flush=True)
            for x in r_["rows"]:
                if x["kind"] != "agree":
                    print(f"[wire]   {x['kind']}: {x['id']} by bytes {x['exact']} strict {x['strict']} generated {x['generated']!r}, first failing position "
                          f"{x['fail']}, argmax there {x['argmax_bytes']!r}", flush=True)
    spec22 = specs16.get("the exact-spec file", [])      # known answer 22 (first): the count's flags against a strict decode, on the first check items
    r22 = {"the exact-spec file" if a.exact_spec else "the host alone": flags_against_decode(
        J, lists["check"][:COUNT_ITEMS], [(r_["right"], r_) for r_ in count_items(J, lists["check"][:COUNT_ITEMS], [spec22])[0]], spec22)}
    host_only = "" if a.exact_spec else " (here on the host alone only: no wiring is known, so the right-item rule could not apply and counts are not tied to decodes)"
    k22 = "22 the count's flags (by bytes, one teacher-forced pass) equal a strict decode's flags on the first check items under the exact-spec file, which decodes a right item there" + host_only
    gates[k22] = seen_right(r22)
    out.save("known_answer_22", {"score_gold": SCORE_GOLD, "items": COUNT_ITEMS, "specs": r22}, t0)
    show("22", r22)
    if not gates[k22]:
        stop("known answer 22")
    entries16 = [{"decode_item": BJ.strictify(it["item"], Z), "ids_seq": it["ids_seq"], "gold_ids": it["gold_ids"], "vseq": it["vseq"]} for it in spread(fit, EXACT_ITEMS)]
    r16 = {k_: exact_against_decode(J, entries16, sp) for k_, sp in specs16.items()}     # 16: the fit items' stored seq view against strict decodes
    k16 = ("16 the exact flag by bytes (gold + closing) equals a strict decode's flag on fit items across the tasks, for the host alone and the "
           "exact-spec file, and the exact-spec file decodes a right item there" + host_only)
    gates[k16] = seen_right(r16)
    out.save("known_answer_16", {"score_gold": SCORE_GOLD, "items": len(entries16), "specs": r16}, t0)
    show("16", r16)
    if not gates[k16]:
        stop("known answer 16")
    if not a.exact_spec and not on_main:                 # a host with no known wiring (UNSEEN): the right-item rule could not be applied
        tied = (f"COUNTS ARE NOT YET TIED TO DECODES ON {a.host}: known answers 16 and 22 ran on the host alone, which decodes "
                f"{r22['the host alone']['right']} of {len(r22['the host alone']['rows'])} check items and {r16['the host alone']['right']} of "
                f"{len(r16['the host alone']['rows'])} fit items right, so their right-item rule was not applied; a count or exact on this host "
                f"is tied to decodes only once a wiring that decodes a right item has passed 16 and 22 as --exact-spec")
        out.save("counts_tied", {"tied_to_decodes": False, "why": tied}, t0)
        print(f"[wire] {tied}", flush=True)
    t1 = time.time()                                 # known answer 23: the service's greedy, every candidate rescored at every step, is the client's
    if not spec22 and not on_main:
        print(f"[wire] known answer 23 not run on {a.host}: no wiring is known that would raise seq (the greedy is checked on H and Pythia)", flush=True)
    if spec22 or on_main:
        cands23 = split_parts(spec22)[:GREEDY_KA] if spec22 else [{"part": "heads", "set": [list(h_) for h_ in J.heads]}] + [{"part": "weights", "pairs": [q]} for q in MIX_ONE[:2]]
        path_s = greedy_path(lambda sp_: greedy_values("seq", None, sp_, [0]), cands23, [], None)
        path_c = WC.greedy(None, None, cands23, [], "start", "seq", None, ask=client_ask(None))
        first23 = path_s[1]["added"] if len(path_s) > 1 else None
        path_w = WC.greedy(None, None, [c for c in cands23 if c != first23], [], "start", "seq", None, ask=client_ask(None))     # the registered input
        same = lambda a_, b_: [(x["added"], x["value"]) for x in a_] == [(x["added"], x["value"]) for x in b_]      # noqa: E731
        k23 = ("23 the service's greedy with every candidate rescored at every step gives the client's greedy path exactly on the exact-spec file's "
               "first parts, adds at least one, and differs from the client's path without the first part it adds")
        gates[k23] = same(path_s, path_c) and len(path_s) > 1 and not same(path_s, path_w)
        out.save("known_answer_23", {"candidates": cands23, "service": path_s, "client": path_c, "client_without_first": path_w, "seconds": time.time() - t1}, t0)
        print(f"[wire] known answer 23: the service's greedy adds {len(path_s) - 1} of {len(cands23)} candidates ({[x['value'] for x in path_s]}), the client's "
              f"{len(path_c) - 1}, without the first {len(path_w) - 1} ({time.time() - t1:.0f} s)", flush=True)
        if not gates[k23]:
            stop("known answer 23")
    alone = {}                                       # the host alone on the decode lists, and its teacher-forced exact on the fit items
    for k in ("check", "select"):
        recs = [J.decode(x, "O") for x in lists[k]]
        alone[k] = {"right": sum(bool(r_["correct"]) for r_ in recs), "items": len(recs)}
    host_counts = {"fit_items": len(fit), "per_task": counts, "dev_edit_items": sum(c["candidates"] for c in counts.values()),
                   "qualifying": sum(c["qualify"] for c in counts.values())}
    out.save("host_alone", {"decoded": alone, "teacher_forced_exact": base["exact"]["full"], "teacher_forced_share_first": base["share"]["full"], "fit_counts": host_counts}, t0)
    print(f"[wire] host alone ({a.host}): check {alone['check']['right']}/{alone['check']['items']}, select {alone['select']['right']}/{alone['select']['items']}, "
          f"teacher-forced exact {base['exact']['full']:.3f}, share at the first token {base['share']['full']:.3f}; dev items qualifying as fit items (an "
          f"edit task: the host departs and F writes the departing token; a Yes or No task: F writes the gold) {host_counts['qualifying']} of "
          f"{host_counts['dev_edit_items']} ({json.dumps(counts)}), fit items {len(fit)}, of which without a deciding row: first view "
          f"{bare['vec']}, seq view {bare['vseq']} (they score 0 for every spec)", flush=True)
    J.site_maps, J.site_records = {}, {}
    if not on_main:                                  # step 42: maps fitted on request between a donor site and a host site, kept here and in the cache store
        qs_site = BJ.I_load(work)
        out_ids = fit_ids | {x["id"] for xs in lists.values() for x in xs}         # the run's list and fit items stay out of the fit (review of 1d1f69405, N2)
        out_ctx = {it["item"]["context"] for it in fit} | {x["context"] for xs in lists.values() for x in xs}
        J.site_held = qs_site[a.fit_prompts:a.fit_prompts + a.heldout_prompts]
        site_prompts = qs_site[:a.fit_prompts] + site_dev_prompts(dev, word, a.dev_per_task, out_ids, out_ctx) + J.site_held
        n_site_fit = len(site_prompts) - len(J.site_held)
        skey = "sitemaps/" + rev + "/" + code_key(fit_sites, host_sites, donor_sites, mlp_blocks, attn_write, image_matrix, IMAGE_SEED, site_dev_prompts, BJ, H, T, MS, lib,
                                                  type(J.hostA), read_bytes(a.questions), read_bytes(a.dev), a.fit_prompts, a.heldout_prompts, a.dev_per_task,
                                                  sorted(x["id"] for x in word), sorted(out_ids))

        def site_fit(keys, compare=None):
            got_ = {}
            for k_ in keys:
                kpath = skey + "/" + "_".join(map(str, k_))
                if any(n_ == "tensors.pt" for _, n_ in cache.list(kpath)):
                    got_[k_] = (torch.load(io.BytesIO(cache.get(f"{kpath}/tensors.pt")), map_location=J.models["O"].device), json.loads(cache.get(f"{kpath}/record.json")) | {"how": "loaded"})
            missing = [k_ for k_ in keys if k_ not in got_]
            if missing:
                for k_, (t_, r_) in fit_sites(J, site_prompts, n_site_fit, missing, compare).items():
                    buf = io.BytesIO()
                    torch.save(t_, buf)
                    cache.put(skey + "/" + "_".join(map(str, k_)) + "/tensors.pt", buf.getvalue())
                    cache.put(skey + "/" + "_".join(map(str, k_)) + "/record.json", json.dumps(r_).encode())
                    got_[k_] = (t_, r_ | {"how": "made"})
            for k_, (t_, r_) in got_.items():
                J.site_maps[k_], J.site_records[k_] = t_["A"], r_
            out.save("site_maps", {"held": len(J.site_maps), "max": SITE_MAX, "bytes": sum(v_.numel() * v_.element_size() for v_ in J.site_maps.values()),
                                   "key": skey, "records": list(J.site_records.values())}, t0)
            return got_
        J.site_fit = site_fit
        t1 = time.time()
        ok27, r27 = site_checks(J, fit, base, a.host == "H")
        for k_, why_ in (("a", "the host's site fitted to itself is the identity within SELF_TOL, and the same fit on rows paired at random is not"),
                         ("b", "a site map has a held-out error below the mean predictor's, and the same fit on rows paired at random does not"),
                         ("c", "a site write with S in F's place (F minus S with F replaced by S) moves nothing, exactly, and with F it moves"),
                         ("e", "a site write lands at the named host site and rows (against the layer's definition in float64), and not one layer earlier"),
                         ("f", "a site map applied through site_writes reproduces a known asymmetric linear image on held-out rows, and transposed it does not")):
            gates[f"27{k_} site: {why_}"] = ok27[k_]
        out.save("known_answer_27", r27 | {"passed": ok27, "seconds": time.time() - t1}, t0)
        print(f"[wire] known answers 27 (site maps, step 42): {json.dumps(ok27)}; fits {r27['fit_seconds']:.0f} s for {len(J.site_maps)} maps; R held-out error "
              f"{r27['R']['heldout_error']:.4f} (mean predictor {r27['R']['mean_predictor']:.4f}, rows paired at random {r27['R']['random_paired']:.4f}); self "
              f"{r27['self']['heldout_error']:.2e}; moves (not gated) real {r27['b']['move_real']:.2e}, random at the real energy {r27['b']['move_random']:.2e}; S in F's place "
              f"{r27['c']['S_in_F']}; e {r27['e']['largest_relative_gap']:.1e} (one layer earlier {r27['e']['one_layer_earlier']:.1e}); "
              f"{r27['seconds_per_site_spec']:.1f} s per site spec" + (f"; d {json.dumps(r27['d'])}" if "d" in r27 else ""), flush=True)
        if not all(ok27.values()):
            stop("known answers 27")
    if J.use_kv:
        specs8 = kv_specs(J, on_main or other) + (list(map_specs(J).values()) + [
            [{"part": "direct", "map": "U", "scale": 2.0}], [{"part": "weights", "pairs": [[12, 6, 12, 6]]}, {"part": "out", "map": "U", "layers": [[15, J.hgeo[0] - 1]], "scale": 0.5}]]
            if other else [])
        many = [sp for sp in kv_specs(J, on_main) if weights_only(sp)] + [[{"part": "weights", "pairs": [q]}] for q in CROSS_ALL[1:]] + \
            [[{"part": "weights", "pairs": [CROSS_ADD], "add": True}], [{"part": "weights", "pairs": [[10, 7, 12, 8], [10, 4, 12, 6, 0.3]], "add": True}],
             [{"part": "weights", "pairs": [[10, 7, 12, 8], [13, 2, [[12, 6, 0.5], [11, 3, 0.5]]]], "donor": "S"}],
             [{"part": "weights", "pairs": [[10, 9, 12, 8], [12, 15, 12, 6, 0.5]], "donor": "S"}]]
        many = [sp for sp in many if spec_reason(sp, a.host, "score", J.hgeo[0], J.hgeo[1]) is None]
        many += [one_pair(k, (37 * k + 11) % len(J.heads), J.geo[1]) for k in range(BATCH + 8 - len(many))]     # past one batch
        probe_extra = [KA2["dF_U"], [{"part": "direct", "map": "U", "scale": 1.0}]] if a.host == "H" else list(map_specs(J).values()) if other else []
        if not on_main:                              # a site write on the cached path, in the float64 pass (review of 1d1f69405, N3)
            probe_extra = probe_extra + [[site_part("resid", 14, "F-S", "resid", dict(map(tuple, proportional_layers(16, J.hgeo[0])))[14])]]
        ok8, ok9, r89 = cache_gates(J, spread(fit, KV_ITEMS), specs8, many, probe_extra)
        fl_ = r89["floor"]
        out.save("noise_floor", {k: v for k, v in fl_.items() if k != "specs"} | {"allowance": r89["allowance"], "rule": r89["rule"]}, t0)
        out.save("known_answer_8", r89["kv"] | {"floor": fl_["item_floor"], "allowance": r89["allowance"], "exact_cached": fl_["exact_cached"]}, t0)
        out.save("known_answer_9", r89["batch"] | {"floor": fl_["item_floor"], "allowance": r89["allowance"], "exact_batched": fl_["exact_batched"]}, t0)
        print(f"[wire] noise floor ({a.host}): float32 against float64 per item {fl_['item_floor']:.2e}, per score {fl_['score_floor']:.2e}; float64 cached against "
              f"full {fl_['exact_cached']:.1e}, batched against alone {fl_['exact_batched']:.1e} ({fl_['seconds']:.0f} s, {fl_['memory_float64']}); allowance "
              f"{r89['allowance']:.2e}; cached against full {r89['kv']['largest_gap']:.2e} (another item's cache {r89['kv']['another_items_cache']:.2e}); batched "
              f"against alone {r89['batch']['largest_gap']:.2e} (reverse order {r89['batch']['specs_in_reverse_order']:.2e})", flush=True)
        gates["8 scores with the host's prefix cache equal scores without it on 20 specs (24 with out and direct on a host of another family) on 10 fit items, within the host's own float32 error (exact in float64)"] = ok8
        if not ok8:
            stop("known answer 8")
        gates["9 weights-only specs scored several to a forward equal the same specs scored alone on 10 fit items, within the host's own float32 error (exact in float64)"] = ok9
        if not ok9:
            stop("known answer 9")
    if other:                                        # known answers 20 and 21: the map's writes on a host of another family
        allow20 = ITEM_CEIL                              # a fixed float32 ceiling; the measured allowance is reported beside
        ok20, r20 = zero_check(J, fit, allow20)
        r20["measured_allowance"] = r89["allowance"] if J.use_kv else None
        gates["20 out U and direct U with S as both donors leave the host's gold log-odds within a fixed float32 ceiling, and from F minus S they move it past ten times that"] = ok20
        out.save("known_answer_20", r20, t0)
        spec21 = [{"part": "out", "map": "U", "layers": [q for q in proportional_layers(J.geo[0], J.hgeo[0]) if q[1] >= 1], "scale": 0.7},
                  {"part": "direct", "map": "U", "scale": 1.3}]
        r21 = write_check(J, fit, spec21)
        ok21 = r21["largest_relative_gap"] <= EXACT64 and r21["one_layer_earlier"] >= RULE_ROOM * EXACT64
        gates["21 out and direct write at the layers and rows the spec names: equal in float64 to the reference from the layer's definition, and not to it one layer earlier"] = ok21
        out.save("known_answer_21", r21, t0)
        print(f"[wire] known answer 20: S minus S moves the gold log-odds by {r20['largest_s_minus_s']:.2e} at most (allowance {allow20:.2e}); F minus S "
              f"by up to {json.dumps({k_: round(v_, 4) for k_, v_ in r20['largest_f_minus_s'].items()})}; known answer 21: against the reference "
              f"{r21['largest_relative_gap']:.1e}, one layer earlier {r21['one_layer_earlier']:.1e}", flush=True)
        if not ok20:
            stop("known answer 20")
        if not ok21:
            stop("known answer 21")
        if a.host in UNSEEN:                         # the readout decodes out U and direct U: a result on the host, kept unseen for the swarm
            print(f"[wire] map readout not run on {a.host}: the host is kept unseen (known answers 19 to 21 check the map's machinery)", flush=True)
        else:
            t1, mr = time.time(), {"host_alone": alone["check"]["right"], "items": len(lists["check"])}     # the map's readout: decoded on the check list
            for k_, sp in map_specs(J).items():
                right = 0
                for x in lists["check"]:
                    J.spec = sp
                    right += bool(J.decode(x, "wire")["correct"])
                    J.memo.clear()
                mr[k_] = {"spec": sp, "right": right}
            out.save("map_readout", mr | {"seconds": time.time() - t1}, t0)
            print(f"[wire] map readout ({a.host}), strict on the check list: host alone {mr['host_alone']}/{mr['items']}, out U {mr['out U']['right']}/{mr['items']}, "
                  f"direct U {mr['direct U']['right']}/{mr['items']} ({time.time() - t1:.0f} s)", flush=True)
    w24 = [p for p in spec22 if p["part"] == "weights"] or [{"part": "weights", "pairs": OFF_PAIRS}]      # known answers 24a to 24d: donor_off
    ok24, r24 = off_checks(J, fit, w24, ITEM_CEIL)          # a fixed float32 ceiling; the measured allowance is reported beside
    r24["c"]["measured_allowance"] = r89["allowance"] if J.use_kv else None
    for k_, why_ in (("a", "nothing switched off gives the clean score exactly"),
                     ("b", "one of the wiring's own F heads switched off gives exactly the wiring without its pairs, and a head and MLP above every head it reads change none"),
                     ("c", "every F head and MLP switched off drops every pair and gives exactly the host alone"),
                     ("d", "the replaced outputs equal their definitions (mean over the prompt's rows; S's at the row holding the same last byte) in float64")):
        gates[f"24{k_} donor_off: {why_}"] = ok24[k_]
    out.save("known_answer_24", r24 | {"passed": ok24}, t0)
    print(f"[wire] known answers 24a to 24d (donor_off, {r24['items']} fit items, wiring of {len(reads_of(w24))} F heads, top layer {r24['top_layer']}): "
          f"{json.dumps(ok24)}; a gap {r24['a_gap']:.1e}; b {json.dumps({k: f'{v:.1e}' for k, v in r24['b'].items()})}; c {json.dumps({k: f'{v:.1e}' if isinstance(v, float) else v for k, v in r24['c'].items()})}; "
          f"d {json.dumps({k: f'{v:.1e}' for k, v in r24['d']['gaps'].items()})} (failing {json.dumps({k: f'{v:.1e}' for k, v in r24['d']['failing'].items()})}), "
          f"F and S rows of the same span {r24['d']['same_span_rows']} of {r24['d']['f_rows']}; seconds per item and view: parses "
          f"{r24['seconds_per_item_view']['parses']:.2f}, each donor_off spec {r24['seconds_per_item_view']['each_donor_off_spec']:.2f}; estimate "
          f"{json.dumps({k: round(v) for k, v in r24['estimate_s'].items()})}", flush=True)
    if not all(ok24.values()):
        stop("known answers 24")
    heads26 = sorted({(q[0], q[1]) for p in w24 for q in p["pairs"]})      # known answers 26a to 26d: the oracle (step 41), at the wiring's host heads
    if oracle_refused(tasks):
        print(f"[wire] known answers 26 not run: {oracle_refused(tasks)}", flush=True)
        ok26, r26 = {}, None
    else:
        ok26, r26 = oracle_checks(J, fit, heads26)
    if r26 is not None:
        t1 = time.time()                                 # the count beside 26c: the check list with the true golds and with the next item's in the task
        by_task = collections.defaultdict(list)
        for x in lists["check"]:
            by_task[x["task"]].append(x)
        shift_g = {x["id"]: xs[(i + 1) % len(xs)]["gold"] for xs in by_task.values() for i, x in enumerate(xs)}
        spec26 = [{"part": "weights", "pairs": [[hl, hh, 0, 0] for hl, hh in heads26], "donor": "oracle"}]
        cnt26 = {k_: sum(r_["right"] for r_ in count_items(J, lists["check"][:COUNT_ITEMS], [spec26], pointer_golds=pg)[0]) for k_, pg in (("true golds", None), ("the next item's golds", shift_g))}
        r26["count_on_check"] = cnt26 | {"items": len(lists["check"][:COUNT_ITEMS]), "seconds": time.time() - t1}
        differ_g = any(shift_g[x["id"]] != x["gold"] for x in lists["check"][:COUNT_ITEMS])
        if differ_g and cnt26["true golds"] >= ORACLE_MARGIN:            # the count beside 26c, its failing input: the next item's golds must lose
            ok26["c"] = ok26.get("c", True) and cnt26["the next item's golds"] <= cnt26["true golds"] - ORACLE_MARGIN
        r26["count_margin"] = {"margin": ORACLE_MARGIN, "run": bool(differ_g and cnt26["true golds"] >= ORACLE_MARGIN), "set_against": ORACLE_MARGIN_FROM}
        for k_, why_ in (("a", "the oracle's pointer emptied gives the host alone exactly, and the real pointer does not"),
                         ("b", "at every row it sets, the pointed row's token holds the end of the next gold piece's source, whose bytes are the piece's"),
                         ("c", "the oracle's pointer depends on the item: another item's gold gives another pointer, and its count on the check list falls by the margin"),
                         ("d", "the oracle writes one-hot weights summing to 1, and a wired head writes exactly the value at the pointed row")):
            if k_ in ok26:
                gates[f"26{k_} oracle: {why_}"] = ok26[k_]
        out.save("known_answer_26", r26 | {"passed": ok26}, t0)
        print(f"[wire] known answers 26 (the oracle, {len(heads26)} host heads): {json.dumps(ok26)}; pointer set at {r26['rows_set']} of {r26['deciding_rows']} deciding rows; "
              f"b {json.dumps(r26['b'])}; c {json.dumps(r26['c'])}; d {json.dumps({k: (f'{v:.1e}' if isinstance(v, float) else v) for k, v in r26['d'].items()})}; "
              f"count on the check list {json.dumps(cnt26)}" + ("" if "c" in ok26 else " (26c not run: no item's gold differs from the next item's)"), flush=True)
        if not all(ok26.values()):
            stop("known answers 26")
    if J.use_kv and on_main:                         # the stand-in models' S is not main's body
        ok11, r11 = s_identity(J, fit, base)
        gates["11 on main, S's weights on every head's identity pair leave first and seq at 0"] = ok11
        out.save("known_answer_11", r11 | {"tolerance": KV_TOL}, t0)
        if not ok11:
            stop("known answer 11")
    if not other:                                    # mixtures are refused on a host of another family, for now
        mixed = [(score(J, fit, [{"part": "weights", "pairs": [q]}], base)["logodds"], score(J, fit, [{"part": "weights", "pairs": [[q[0], q[1], [[q[2], q[3], 1.0]]]]}], base)["logodds"])
                 for q in MIX_ONE]
        gates["10 a mixture with one weight of 1 equals the single pair"] = all(a_ == b_ for a_, b_ in mixed)
        out.save("known_answer_10", {"pairs": MIX_ONE, "largest_gap": max(max(abs(x - y) for x, y in zip(a_, b_)) for a_, b_ in mixed)}, t0)
        if not gates["10 a mixture with one weight of 1 equals the single pair"]:
            stop("known answer 10")
    if a.host == "H":                                # known answer 2: each part reproduces its stored run on 10 items (2 per word task)
        rows1 = [json.loads(x) for x in read_bytes(a.diff1_from).decode().splitlines() if x.strip()]
        rows3 = [json.loads(x) for x in read_bytes(a.diff3h_from).decode().splitlines() if x.strip()]
        stored = {"dF_U": {r["id"]: r for r in rows1 if r.get("host") == BJ.MAP_HOST and r["condition"] == "dF_U"},
                  **{c: {r["id"]: r for r in rows3 if r.get("host") == BJ.MAP_HOST and r["condition"] == c} for c in ("P1H_proc", "dR_11")}}
        wd = [BJ.strictify(x, Z) for x in word]
        bt = collections.defaultdict(list)
        for x in wd:
            bt[x["task"]].append(x)
        ten = [x for t in sorted(bt) for x in bt[t][:2]]
        t1 = time.time()
        for k, (name, spec) in zip("abc", KA2.items()):
            J.spec = spec
            BJ.decode_against(J, ten, stored[name], "wire", f"2{k} the {spec[0]['part']} part reproduces {name}'s stored texts", out, stop, gates, near=True)
        per_item = (time.time() - t1) / (3 * len(ten))
    elif on_main:                                    # known answer 3: the heads part reproduces select_1's reference scores
        refs = json.loads(read_bytes(a.references_from))
        dep = [it for it in fit if it["kind"] == "departs"]  # select_1 scored the departing items only
        base_dep = baselines(J, dep)
        s_all = score(J, dep, [{"part": "heads", "set": [list(h_) for h_ in J.heads]}], base_dep)["score"]
        s_one = score(J, dep, [{"part": "heads", "set": [[12, 6]]}], base_dep)["score"]
        want_one = next(r["score"] for r in refs["singles"] if r["set"] == [[12, 6]])
        gates["3 heads on main reproduce select_1's references (all 256, head 12 6)"] = abs(s_all - refs["all_256"]["score"]) <= KA3_TOL and abs(s_one - want_one) <= KA3_TOL
        out.save("known_answer_3", {"all_256": s_all, "stored_all_256": refs["all_256"]["score"], "head_12_6": s_one, "stored_head_12_6": want_one, "tolerance": KA3_TOL}, t0)
        if not gates["3 heads on main reproduce select_1's references (all 256, head 12 6)"]:
            stop("known answer 3")
        r1 = [json.loads(x) for x in read_bytes(a.route1_from).decode().splitlines() if x.strip()]
        stored4 = {r["id"]: r for r in r1 if r["condition"] == "w_only" and r.get("set") == "test" and r.get("host") == "main"}
        bt = collections.defaultdict(list)
        for i in ids:
            if published[i]["task"] in BJ.EDIT_TASKS:
                bt[published[i]["task"]].append(BJ.strictify(published[i], Z))
        ten = [x for k in range(KA_ITEMS) for t in sorted(bt) for x in bt[t][k:k + 1]][:KA_ITEMS]
        J.spec = [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}]
        t1 = time.time()
        BJ.decode_against(J, ten, stored4, "wire", "4 weights with identity pairs for all 256 heads on main reproduce route_1's w_only texts", out, stop, gates, near=True)
        per_item = (time.time() - t1) / len(ten)
    if not other:
        screen_start(J, fit, base, a, M, cache, fit_ids, gates, out, stop, t0)
    readout = [dict(r) for r in json.loads(read_bytes(str(repo_path(a.readout_specs))))] if a.readout_specs else []
    if on_main:
        readout.append({"name": "every head's identity weights pair (decoded 0.45 to 0.48 on main)", "spec": [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}]})
    for r in readout:
        why = spec_reason(r["spec"], a.host)
        assert why is None, (r["name"], why)
        got = (score_batch(J, fit, [r["spec"]], base)[0] if J.use_kv and weights_only(r["spec"]) else score(J, fit, r["spec"], base))
        r |= {"first": got["score"], "seq": got["seq"], "exact": got["exact"]}
        print(f"[wire seq readout] {r['name']}: first {r['first']:+.3f}, seq {r['seq']:+.4f}, exact {r['exact']:.3f}, decoded {r.get('decoded')}", flush=True)
    known = [r for r in readout if isinstance(r.get("decoded"), (int, float))]
    rank = lambda xs: np.argsort(np.argsort(xs))      # noqa: E731
    corr = {k: float(np.corrcoef(rank([r[k] for r in known]), rank([r["decoded"] for r in known]))[0, 1]) for k in ("first", "seq", "exact")} if len(known) >= 3 else None
    print(f"[wire seq readout] rank correlation with the decoded accuracy over {len(known)} specs: {corr}", flush=True)
    out.save("seq_readout", {"specs": readout, "rank_correlation_with_decoded": corr}, t0)
    timed = {"one weights pair": [{"part": "weights", "pairs": [[12, 6, 12, 6]]}],
             "every head's identity weights pair": [{"part": "weights", "pairs": [[L, h_, L, h_] for L, h_ in J.heads]}]}
    if a.host == "H":
        timed["out U on every layer"] = KA2["dF_U"]
    if other:
        timed["out U on every F layer, in proportion"] = map_specs(J)["out U"]
    per_spec = {}
    for k, spec in timed.items():
        for path in ("kv", "full") if J.use_kv else ("full",):
            t1 = time.time()
            score(J, fit, spec, base, path)
            per_spec[f"{k} ({path}, first and seq)"] = time.time() - t1
    if J.use_kv:
        pairs = [one_pair(k, (101 * k + 7) % len(J.heads), J.geo[1]) for k in range(4 * BATCH)]
        for seq_ in (False, True):
            t1 = time.time()
            score_batch(J, fit, pairs, base, seq=seq_)
            per_spec[f"{len(pairs)} single pairs in batches of {BATCH} (kv_batch, {'first and seq' if seq_ else 'first only'}), per spec"] = (time.time() - t1) / len(pairs)
    print(f"[wire] seconds per scored spec: {json.dumps({k: round(v, 4) for k, v in per_spec.items()})}", flush=True)
    memory["known_answers"] = gpu_memory()
    print(f"[wire] GPU memory after the known answers: {memory['known_answers']}", flush=True)
    per_spec["decoded item (the known answers' decodes), per item"] = per_item
    out.save("known_answers", {"gates": dict(gates), "seconds_per_scored_spec": per_spec, "fit_items": len(fit), "memory": memory,
                               "seconds_per_decoded_spec": {k: per_item * len(v) for k, v in lists.items()}}, t0)
    store, control, board, n_scored = BC.open_store(a.store, None), BC.open_store(a.control, None), out.path / "board.jsonl", 0
    seen_stop = [-float("inf"), False]

    def halted() -> bool:
        """stop.json under the run's own prefix, read during a request at most every --stop-every-s seconds, and kept once seen: a
        score reads it before each spec it scores alone, a decode before each spec, a count before each item, a greedy before each step."""
        if not seen_stop[1] and time.time() - seen_stop[0] >= a.stop_every_s:
            seen_stop[0], seen_stop[1] = time.time(), any(n_ == "stop.json" for _, n_ in control.list(""))
        return seen_stop[1]
    served, last, polls, t0 = set(), time.time(), 0, time.time()
    while True:
        polls += 1
        (out.path / "alive").write_text(f"{polls} {time.time():.1f}\n")
        if any(n_ == "stop.json" for _, n_ in control.list("")):
            why = "stopped: stop.json"
            break
        waiting = [n_[:-5] for _, n_ in store.list("requests") if n_.endswith(".json") and n_[:-5] not in served]
        if not waiting:
            if time.time() - last >= a.idle_s:
                why = f"idle: no request for {a.idle_s} s"
                break
            time.sleep(SEL.POLL_S)
            continue
        name = waiting[0]
        served.add(name)
        body, m_ = json.loads(store.get(f"requests/{name}.json")), SEL.REQ.match(name)
        kind, specs = (body.get("kind"), body.get("specs")) if isinstance(body, dict) else (None, None)
        which = body.get("items", "check") if isinstance(body, dict) else None
        cmp = body.get("compare") if isinstance(body, dict) else None
        earlier, cmp_why = (earlier_decodes(store, cmp) if kind == "decode" and cmp is not None else (None, None))
        if cmp_why is not None:
            resp = {"refused": cmp_why}
        elif not m_ or kind not in ("score", "decode", "count", "match", "screen", "greedy") or (kind in ("score", "decode", "count") and not isinstance(specs, list)) \
                or (kind in ("decode", "count") and which not in lists):
            resp = {"refused": f"requests/<requester>--<id>.json holding {{kind: score|decode|count, specs: [spec, ...]}} (decode and count: items "
                               f"{'|'.join(lists)}), {{kind: greedy, candidates, start, by, items, lead, every}} or {{kind: match|screen}}"}
        elif kind == "greedy" and greedy_reason(body, lists, n_scored, a.cap) is not None:
            resp = {"refused": greedy_reason(body, lists, n_scored, a.cap)}
        elif kind == "greedy":                       # the greedy inside the service: each step on the board and in out/greedy/<id>.json
            by, gwhich, lead, every = body.get("by", "seq"), body.get("items"), body.get("lead", GREEDY_LEAD), body.get("every", GREEDY_EVERY)
            start, prog, tally, t1 = body.get("start", []), out.path / "greedy" / f"{name}.json", [0], time.time()
            prog.parent.mkdir(exist_ok=True)

            def step_done(path_, cur_, done=False):
                prog.write_text(json.dumps({"request": name, "by": by, "items": gwhich, "lead": lead, "every": every, "step": len(path_) - 1, "spec": cur_,
                                            "path": path_, "scored": tally[0], "seconds": time.time() - t1, "done": done, "stopped": halted()}))
                if not done:
                    with board.open("a") as fh:
                        fh.write(json.dumps({"requester": m_.group(1), "request": name, "kind": "greedy", "by": by, "items": gwhich, "step": path_[-1]["step"], "spec": cur_,
                                             "added": path_[-1]["added"], "value": path_[-1]["value"], "rescored": path_[-1]["rescored"],
                                             "n": n_scored + tally[0], "score_gold": SCORE_GOLD}) + "\n")
            gpath = greedy_path(lambda sp_: greedy_values(by, gwhich, sp_, tally), body["candidates"], start, lead, every, step_done, halted)
            final_spec = list(start) + [x["added"] for x in gpath[1:]]
            step_done(gpath, final_spec, True)
            n_scored += tally[0]
            resp = {"requester": m_.group(1), "kind": kind, "path": gpath, "spec": final_spec, "progress": f"out/greedy/{name}.json",
                    "seconds": time.time() - t1, "specs_scored": tally[0], "scored": n_scored, "cap": a.cap} | ({"stopped": STOPPED} if halted() else {})
        elif kind in ("match", "screen") and other:
            resp = {"refused": f"{kind} is not served on {a.host} yet"}
        elif kind == "screen":
            resp = {"requester": m_.group(1), "kind": kind, "results": [J.screen_matrix]}
        elif kind == "match":
            mt = match(J, fit)
            (out.path / "match.json").write_text(json.dumps(mt))
            resp = {"requester": m_.group(1), "kind": kind, "results": [mt]}
        else:
            results, todo, site_new = [], [], set()
            for spec in specs:                       # reasons and the cap first, in order; then the batched weights-only specs together
                why = spec_reason(spec, a.host, kind, J.hgeo[0], J.hgeo[1]) or task_reason(spec, tasks)
                if why is not None:
                    results.append({"spec": spec, "error": why})
                elif n_scored + len(todo) >= a.cap:
                    results.append({"spec": spec, "refused": f"the run's cap of {a.cap} scored specs is used"})
                elif len(set(J.site_maps) | site_new | {site_fit_key(p_) for p_ in site_parts(spec)}) > SITE_MAX:
                    results.append({"spec": spec, "refused": f"the session holds at most {SITE_MAX} fitted site maps"})
                else:
                    results.append(None)
                    todo.append((len(results) - 1, spec))
                    site_new |= {site_fit_key(p_) for p_ in site_parts(spec)}
            off0 = next((sp for _, sp in todo if off_part(sp) is not None), None)     # a donor_off request: the clean score before and after it
            chk = [x for x in fit if x["vec"]["rows"]][:OFF_ITEMS]
            pre = score(J, chk, wiring_of(off0), None) if off0 is not None else None
            got = dict(zip([i for i, _ in todo], score_results(J, fit, base, [sp for _, sp in todo], halted))) if kind == "score" and todo else {}
            counted = {}
            if kind == "count" and todo:                 # one teacher-forced pass per item for every spec of the request
                count_path = out.path / "counts" / f"{name}.jsonl"
                count_path.parent.mkdir(exist_ok=True)

                def keep_rows(rows_):
                    with count_path.open("a") as fh:
                        fh.write("".join(json.dumps(r_ | {"list": which}) + "\n" for r_ in rows_))
                counted = dict(zip([i for i, _ in todo], count_items(J, lists[which], [sp for _, sp in todo], others[which], [i for i, _ in todo], keep_rows,
                                                                    halted)))
                if halted():                             # the pass ended early: its rows so far are on disk, its counts are not whole
                    counted = {i: None for i, _ in todo}
            for i, spec in todo:
                if kind == "score":
                    r = got[i] | ({} if a.exact_spec or "stopped" in got[i] else {"tied_to_decodes": False})
                elif kind == "count":
                    r = {"stopped": STOPPED, "rows": f"out/counts/{name}.jsonl"} if counted[i] is None else \
                        count_result(counted[i], which, f"out/counts/{name}.jsonl") | ({} if a.exact_spec else {"tied_to_decodes": False})
                elif halted():                               # a decode reads the stop between its specs
                    r = {"stopped": STOPPED}
                else:
                    J.spec, rows = spec, []
                    rows_path = out.path / "decodes" / f"{name}.jsonl"
                    rows_path.parent.mkdir(exist_ok=True)
                    use_other = any(p.get("other", False) for p in spec)
                    for x in lists[which]:                   # each item's row is written as it finishes, so a stopped session keeps it
                        o_ = others[which][x["id"]] if use_other else None
                        rec = J.decode(x, "wire_other", other=o_) if use_other else J.decode(x, "wire")
                        J.memo.clear()
                        row = {"spec_index": i, "list": which, "id": x["id"], "task": x["task"], "generated": rec["generated"], "gold": gold[x["id"]],
                               "strict": bool(rec["correct"]), "lenient": BJ.Q.answer_of(rec["generated"]).strip() == gold[x["id"]].strip(),
                               "n_steps": rec["n_steps"], "other": o_["id"] if o_ is not None else None} \
                            | ({"gold_yes": x["gold"].startswith("Yes"), "wrote_yes": rec["generated"].startswith("Yes")} if x["task"] in ZS.YES_NO else {})
                        rows.append(row)
                        with rows_path.open("a") as fh:
                            fh.write(json.dumps(row) + "\n")
                    per_task = collections.defaultdict(lambda: [0, 0])
                    for row in rows:
                        per_task[row["task"]][0] += int(row["strict"])
                        per_task[row["task"]][1] += 1
                    right = sum(row["strict"] for row in rows)
                    r = {"decode": {"list": which, "items": len(rows), "right": right, "strict": right / len(rows),
                                    "lenient": float(np.mean([row["lenient"] for row in rows])), "right_per_task": dict(sorted(per_task.items()))}
                         | yes_no_marks(rows, "strict"),
                         "rows": f"out/decodes/{name}.jsonl"}
                    if earlier is not None:
                        e = earlier.get(json.dumps(spec, sort_keys=True))
                        r["compare"] = {"found": False} if e is None else \
                            {"found": True, "earlier_list": e["list"], "earlier_right": round(e["strict"] * e["items"]), "right": right,
                             "equal": e["list"] == which and round(e["strict"] * e["items"]) == right}
                if uses_oracle(spec):                       # the oracle uses the gold: a control
                    r = r | {"uses_gold": True}
                if "stopped" in r:
                    results[i] = {"spec": spec, **r}
                    continue
                n_scored += 1
                results[i] = {"spec": spec, **r, "n": n_scored}
                final = kind in ("decode", "count") and which in ("test", "fresh")
                if final:
                    print(f"[wire] final read ({kind}) on {which} by {m_.group(1)}: {json.dumps(spec)} -> "
                          f"{r['decode']['strict'] if kind == 'decode' else r['count']['share']:.3f}", flush=True)
                with board.open("a") as fh:
                    fh.write(json.dumps({"requester": m_.group(1), "request": name, "kind": kind, "spec": spec, **r, "n": n_scored, "score_gold": SCORE_GOLD}
                                        | ({"final_read": which} if final else {})) + "\n")
            if off0 is not None:
                post = score(J, chk, wiring_of(off0), None)
                if (post["logodds"], post["seq_lp"]) != (pre["logodds"], pre["seq_lp"]):
                    stop("a donor_off request changed the clean score after it: some part of F stayed switched off")
            resp = {"requester": m_.group(1), "kind": kind, "results": results, "scored": n_scored, "cap": a.cap}
        store.put(f"responses/{name}.json", json.dumps(resp).encode())
        last = time.time()
        out.save("serving", {"requests": len(served), "scored": n_scored}, t0)
        if halted():
            why = "stopped: stop.json, read during a request"
            break
    out.m["status"] = "ok"
    out.save("summary", {"why": why, "gates": gates, "scored": n_scored}, time.time())
    print("BYTEGRAFT_WIRE_OK", why, flush=True)


if __name__ == "__main__":          # on the instance through bytegraft_entry, which enters the baked venv (bg_launch.sh)
    main()
