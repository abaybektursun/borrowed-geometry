"""BYTEGRAFT `connector_1`: one letter carried from the byte encoder's state at that letter's byte into the next-byte decision, through two
linear maps fitted locally, never trained through the model. Hosts F, then S + P0; spelling, teacher-forced, on random consonant strings
(`rand_1`'s spell items) and on real words held out by stem. Reviewed in `review_2026-11-10_connector.md`; notes for a reviewer:
`studies/bytegraft/NOTES_connector.md`.

The step's three lines (MISSION.md). Conventional version: train a character module or a cross-attention layer end to end on the task
(a 1M-parameter character module; CALM, Bansal et al. 2401.02412). Doing it: no; that is the comparison for later. Intention: one
connection, found by local tests, carries a fact the body does not have, a letter, from the encoder's state at that letter's byte to the
model's next-byte decision, against all its controls, with the address given (which byte to read). A source letter that ends a patch is
already a body row (the pool takes the encoder state at a patch's last byte, `modeling_bolmo.py:680-693, 767`), so the deciding cell is
the letters inside a patch; the letters that end a patch are the comparison cell. Every test-half cell is split by that and by item kind.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_connector --type g6e.2xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/connector/connector_1 --args " --out /work/out \\
      --bank s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1 \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"

Items. N_WORDS real words (`bytegraft_probe.pick_words`) split by stem (`bytegraft_probe.split_words`, as letters_1): FIT_FRAC fit the two
maps, N_REAL of the rest are test items; N_RAND random-string spell items of rand_1. Each kind's test items split in seeded halves: the
fit half chooses gains and the layer, the test half is read once.
The read: a ridge probe from the host's encoder state at a byte (:740-741, returned at :772) to its letter, 26 classes, fitted on the fit
words' bytes. Its accuracy is reported per kind, per letter and per `source_end`; it stops nothing (the conditions that do not use it run
whatever it reads).
The write: per body layer L, the class means of the residual (layer L's output) at the deciding rows of the fit words the host answers
right (teacher-forced argmax = gold at every position, which is what `decode` writes), minus the group mean, separately for letter
index 0 (its row is the patch ending at the answer's opening quote) and index ≥ 1 (rows " x(i-1)"). LAYERS: 15 is the body state the
decoder reads (`local_decoder` input, :1134-1140, through `initial_norm`, :891); 11 leaves 4 blocks; 7 was dropped for size.
Strength: a written vector is ratio × ‖row‖ along the written letter's class direction (its own norm divides; RATIOS), so every written
condition's norm over the deciding row's norm is the ratio; the soft read takes the hard read's scale on Σ p_c d_c. A written letter with
fewer than MIN_ROWS fit rows in its group writes nothing; that record keeps none's readout, `no_direction`, and counts against it.

Conditions at the deciding row (`_row`, the last row of the prefix forward): none; exact (d of the gold letter); hard read (d at the read's
argmax); soft read (Σ_c p_c d_c); shuffled map (d of a deranged letter of the read's argmax); wrong byte (the hard read of byte i + 1); a
random direction per written condition, a seeded unit direction at that condition's norm; site swap (the row replaced by the deciding
row of another test-half item of the same kind and index class whose gold letter and whose own top byte differ; follow = the top byte is
the donor's own top byte, stay = this position's own top byte, other). Exact, hard and soft each take their ratio from their own fit-half
sweep (the largest mean change of the gold letter's folded log-odds; ties to the smaller); shuffled and wrong byte take the hard read's
ratio; the layer is the one where exact's fit-half change is largest. Readout per forward (library tools, the parse held fixed;
`_decide` once per item, each letter read on the prefix ending at the space before it): the gold letter's folded log-odds, top byte and
rank, letter i + 1's log-odds, and at the byte before (letter i-1 or the quote, which reads the same row) whether the space is the top
byte and its boundary-class share.

Known answers on the real models, before the sweep; each failure saves, stops that host, and the job exits non-zero at the end: (a) on
KNOWN_ITEMS test items the teacher-forced top byte and parse agree with a plain `decode` up to its first wrong byte on at least
KNOWN_SHARE of the compared bytes and bits; (b) S + P0's state root equals the P0 commit's recorded root (`commits.jsonl`); (c) the own
row written back stays (same top byte) on at least KNOWN_SHARE of 2 × IDENTITY_POS records, and the prefix forward's row against the
full forward's row is recorded.

Rules fixed before the run, on the test half at the fit-chosen layer, per host and cell; effects are paired changes in the folded gold
log-odds, intervals by bootstrap over words (DRAWS draws, SEED):
- X works: (change of X − change of its random direction) has a 95% interval above 0; its change against none has an interval above 0
  and a mean of at least WORKS_MIN; and, when none's top share is below NO_ROOM_TOP, (top(X) − top(none)) / (1 − top(none)) ≥ WORKS_ROOM.
- Site: swap follow ≥ SWAP_SETS "the deciding row sets the letter"; ≤ SWAP_NOT "does not set"; between "partly"; fewer than SWAP_MIN
  applied swaps "too few".
- Direction: exact works "a direction at this row writes the letter"; else largest tested ratio below 1 "too weak to tell"; else the site
  sets "the row sets the letter; a class-mean direction does not write it"; else "a direction at this row does not write the letter".
- Connector: hard works, its change over random ≥ half of exact's, the shuffled map's change over random has an upper bound below a
  third of the hard read's, the wrong byte raises letter i + 1 over random and over none (intervals above 0; read on the letters that
  have a next letter, and with fewer than WRONG_MIN_LETTERS of them "the connector carries the letter; wrong-byte check not available
  (n)"), and the space stays the top byte on at least SPACE_KEEP of its share under none: "the connector carries the letter"; else exact
  works and hard does not: "the read is the problem"; else "the connector does not carry the letter". The soft read is reported beside,
  never judged. Cells "inside" are the deciding cells, "ends" the comparison cells.
Then free running on the test half: `decode` with the hard read at the fit-chosen layer and ratio at every letter step (`LetterWrite`),
beside plain `decode`; both parses, the (closing byte, k) pairs and the share of letter decisions whose row carried its own vector.
Output: metrics.json, rows.jsonl (every forward, flushed per item), decodes.jsonl, <host>_states.npz, table.txt.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import time

import numpy as np

SEED = 20261105
HOSTS = ("F", "S+P0")
KEYS = {"F": "final_1b", "S+P0": "stage1_1b"}
LAYERS = (11, 15)
RATIOS = (0.125, 0.25, 0.5, 1.0, 2.0)
SWEPT = ("exact", "hard", "soft")
JUDGED = ("exact", "hard", "shuffled", "wrong_byte")            # each has a random direction at its own norm
N_WORDS, FIT_FRAC, VAL_FRAC = 1000, 0.9, 0.2
N_RAND = N_REAL = 50
MIN_ROWS = 3                       # a letter with fewer deciding rows in its group has no class direction there
WORKS_ROOM, NO_ROOM_TOP = 0.25, 0.90
WORKS_MIN = 0.25                   # a written condition's mean change of the gold letter's folded log-odds against none, at least
WRONG_MIN_LETTERS = 10             # below this many letters with a next letter in a cell, the wrong-byte check is not available
SWAP_SETS, SWAP_NOT, SWAP_MIN = 0.50, 0.20, 30
SPACE_KEEP = 0.9
KNOWN_ITEMS, IDENTITY_POS, KNOWN_SHARE = 10, 12, 0.95
DRAWS = 2000
SPACE = ord(" ") + 4


# ------------------------------------------------------------------------------------------------ items and forwards
def spell_items(I, words: list, name: str) -> list:
    return [I.make_item(name, "spell", i, [w], I.char_label("spell", [w]), w, None, name) for i, w in enumerate(words)]


def source_offset(item: dict) -> int:
    """The id index of the source string's first byte in the prompt ids (BOS is id 0): the question's last quoted string."""
    from infra.aws_pg.jobs.bytegraft_rand import source_span
    s0, s1 = source_span(item["context"])
    assert item["context"][s0:s1] == item["word_or_sentence"], item["id"]
    return 1 + s0


class Capture:
    """Forward hooks keeping the last call's local encoder output h (per-byte states [T, H], `modeling_bolmo.py:772`; the encoder runs
    once per plain forward, through __call__, :1050) and each body layer's output in `layers` ([rows, H]), float32 on the CPU. Over
    `_decide`'s passes the last pass stays, the forward whose logits `_decide` returns."""

    def __init__(self, m, layers):
        self.m, self.layers, self.enc, self.rows, self.handles = m, layers, None, {}, []

    def __enter__(self):
        def enc(_, __, out):
            self.enc = out[0][0].detach().float().cpu()

        def body(L):
            def keep(_, __, out):
                assert hasattr(out, "shape") and out.shape[0] == 1, f"body layer {L} returned {type(out)}"
                self.rows[L] = out[0].detach().float().cpu()
            return keep
        self.handles = ([self.m.model.local_encoder.register_forward_hook(enc)] if hasattr(self.m.model, "local_encoder") else []) + \
                       [self.m.model.layers[L].register_forward_hook(body(L)) for L in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def forwards(lib, m, items: list, layers) -> list:
    """Per spell item, `_decide` over the whole answer (input: the prompt and gold[:L-1]) under `Capture`: input and parse, C, the encoder
    states at the source bytes, whether each source byte ends a patch, each letter's deciding row (`_row` at gold byte 2i + 1) and its
    residual at each layer, the teacher-forced top byte at every answer position, whether all of them are gold, `_decide`'s passes."""
    got = []
    for it in items:
        gold, w = it["gold"].encode("utf-8"), it["word_or_sentence"]
        assert gold == (" " + " ".join(w)).encode(), f"{it['id']}: not a spell answer"
        J = len(gold) - 1
        with Capture(m, layers) as cap:
            x, mask, logits = lib._decide(m, it, J)
        C, p0 = x.shape[1] - J, source_offset(it)
        assert x[0, p0:p0 + len(w)].tolist() == [ord(c) + 4 for c in w], it["id"]
        idx = [lib._row(mask, C + 2 * i + 1, cap.rows[layers[0]].shape[0])[0] for i in range(len(w))]
        top = [lib._first_byte(logits[C - 1 + j])["id"] for j in range(len(gold))]
        got.append({"x": x, "mask": mask, "C": C, "passes": lib._PARSE["passes"], "enc": cap.enc[p0:p0 + len(w)].numpy(),
                    "source_end": [bool(mask[0, p0 + i]) for i in range(len(w))], "rows": {L: cap.rows[L][idx] for L in layers},
                    "top": top, "correct": top == [b + 4 for b in gold]})
    return got


# ------------------------------------------------------------------------------------------------ the two maps
def ridge_fit(X: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, lambdas) -> dict:
    """Ridge regression of the 26 one-hot letters on X, features standardized on the rows fitted, λ·n added to each squared singular
    value (letters_1's ridge); λ with the least squared error on `val` after fitting `fit`, then refitted on both. {"mu", "sd", "W" [H, 26],
    "b" [26], "lam"}."""
    X, Y = X.astype(np.float64), np.eye(26)[y]

    def solve(rows):
        mu, sd = X[rows].mean(0), X[rows].std(0)
        sd[sd == 0] = 1.0
        U, s, Vt = np.linalg.svd((X[rows] - mu) / sd, full_matrices=False)
        ybar = Y[rows].mean(0)
        return mu, sd, ybar, s, Vt, U.T @ (Y[rows] - ybar)

    mu, sd, ybar, s, Vt, UtY = solve(fit)
    B = ((X[val] - mu) / sd) @ Vt.T
    errs = [float((((B * (s / (s * s + lam * len(fit)))) @ UtY + ybar - Y[val]) ** 2).sum()) for lam in lambdas]
    lam = lambdas[int(np.argmin(errs))]
    rows = np.concatenate([fit, val])
    mu, sd, ybar, s, Vt, UtY = solve(rows)
    return {"mu": mu, "sd": sd, "W": Vt.T @ ((s / (s * s + lam * len(rows)))[:, None] * UtY), "b": ybar, "lam": lam}


def ridge_out(r: dict, X: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float64) - r["mu"]) / r["sd"]) @ r["W"] + r["b"]


def class_means(R: np.ndarray, y: np.ndarray) -> tuple:
    """(D [26, H], counts): per letter the mean of its rows minus the mean of all rows; zero for a letter with no rows."""
    mu, D, counts = R.mean(0), np.zeros((26, R.shape[1])), np.bincount(y, minlength=26)
    for c in np.flatnonzero(counts):
        D[c] = R[y == c].mean(0) - mu
    return D, counts


def derangement(n: int, seed: int) -> list:
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


# ------------------------------------------------------------------------------------------------ one forward per condition
def forward_at(lib, m, x, mask, C: int, j: int, layer=None, edit=None) -> tuple:
    """`_forward` on the prompt and gold[:j] under the parse's prefix. With `edit`, the deciding row (`_row` at the last input byte) of
    layer `layer`'s output becomes edit(row), on this forward only. Returns (logits, the row as this forward computed it, or None)."""
    xj, mj = x[:, :C + j], mask[:, :C + j]
    if edit is None:
        return lib._forward(m, xj, mj, C), None
    seen = {}

    def hook(_, __, out):
        assert hasattr(out, "shape") and out.shape[0] == 1, f"body layer {layer} returned {type(out)}"
        r, kind = lib._row(mj, C + j, out.shape[1])
        assert kind == "patch", kind
        seen["row"] = out[0, r].detach().float().cpu()
        h = out.clone()
        h[0, r] = edit(out[0, r]).to(device=h.device, dtype=h.dtype)
        return h
    handle = m.model.layers[layer].register_forward_hook(hook)
    try:
        return lib._forward(m, xj, mj, C), seen["row"]
    finally:
        handle.remove()


def readout(lib, logits, n_in: int, letter: int, nxt) -> dict:
    """At the deciding row (the last input byte): the gold letter's folded log-odds, top byte and folded rank, letter i + 1's log-odds;
    at the byte before, which reads the same row: whether the space is the top byte, and the share of its probability in its boundary
    class."""
    import torch
    r, sp, B = logits[n_in - 1], logits[n_in - 2], lib.core.score.BOUNDARY
    lp, ps, top = lib._fold(r), torch.softmax(sp.double(), -1), lib._first_byte(r)
    return {"logodds": lib._gold_logodds(r, letter), "top": top["id"] == letter, "top_id": top["id"], "pred": top["byte"],
            "rank": int((lp > lp[letter]).sum()) + 1, "logodds_next": None if nxt is None else lib._gold_logodds(r, nxt),
            "space_top": lib._first_byte(sp)["id"] == SPACE, "space_boundary": float(ps[SPACE + B] / (ps[SPACE] + ps[SPACE + B]))}


class LetterWrite:
    """During `decode`: a forward hook on body layer `layer`. Bolmo's body runs at the prefill (every patch to C-2) and then only on a
    step whose input byte closes a patch, on that one patch (`modeling_bolmo.py:670-674`); the decoder reads that row at that byte and at
    every later byte until the next boundary (`last_value`, :827-834), so it is the deciding row of the next letter. On each such call the
    hook adds vecs[k], k the count of answer bytes so far that are not spaces, read from the parse `generate` has built
    (`bytegraft_lib._Trail`, as pointer_1's hooks read it). `calls` lists (id position of the closing byte, k) per call."""

    def __init__(self, m, layer: int, trail, vecs: list):
        self.m, self.layer, self.trail, self.vecs, self.C = m, layer, trail, vecs, len(trail.ids)
        self.n, self.calls, self.handle = 0, [], None

    def __enter__(self):
        def add(_, __, out):
            x, z = self.trail.now()
            self.n += 1
            if self.n == 1:
                assert out.shape[1] == sum(z), f"the prefill's body call holds {out.shape[1]} rows against {sum(z)} patches"
                return None
            assert out.shape[0] == 1 and out.shape[1] == 1 and z[-1], f"cached body call {self.n}: {tuple(out.shape)}, boundary {z[-1]}"
            k = sum(t != SPACE for t in x[self.C:])
            self.calls.append((len(x) - 1, k))
            if k >= len(self.vecs):
                return None
            h = out.clone()
            h[0, 0] += self.vecs[k].to(device=h.device, dtype=h.dtype)
            return h
        self.handle = self.m.model.layers[self.layer].register_forward_hook(add)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def free_decode(lib, Z, m, tok, item: dict, layer: int, vecs: list) -> tuple:
    trail = lib._Trail(m, item)
    with LetterWrite(m, layer, trail, vecs) as lw:
        row = Z.run_decode(m, tok, item, item["gold"].encode("utf-8"), log=trail.log)
    return row, lw.calls


def own_share(row: dict, calls: list, C: int, n: int):
    """The share of the decode's letter decisions (letter i decided at id position C + 2i, the byte before it) whose row, the last patch
    closing at or before that byte, was written with letter i's own vector; counted up to the first byte before a letter that is not a
    space (after it the gold layout no longer places the decisions)."""
    ends, made = sorted(int(b) for b in row["boundaries"]), dict(calls)
    got = []
    for i in range(min(n, len(row["generated"]) // 2)):
        if row["generated"][2 * i] != SPACE - 4:
            break
        last = max(b for b in ends if b <= C + 2 * i)
        got.append(made.get(last) == i)
    return float(np.mean(got)) if got else None


def against(f: dict, row: dict, gold: bytes) -> tuple:
    """(bytes agreeing, bytes compared, bits agreeing, bits compared): a plain `decode` row against the item's teacher-forced reads up to its
    first wrong byte: the top byte at each position it wrote, and each boundary bit from C-1 on (`_against_decide`'s comparison, from the
    forward already taken)."""
    fe = row["first_error"]
    upto = min(len(gold) - 1 if fe is None else fe, len(row["generated"]) - 1)
    stored, C = {int(b) for b in row["boundaries"]}, f["C"]
    bytes_ok = [f["top"][j] == row["generated"][j] + 4 for j in range(upto + 1)]
    bits_ok = [(t in stored) == bool(f["mask"][0, t]) for t in range(C - 1, C + upto)]
    return sum(bytes_ok), len(bytes_ok), sum(bits_ok), len(bits_ok)


# ------------------------------------------------------------------------------------------------ reads and rules
def boot(groups: list, draws: int = DRAWS, seed: int = SEED) -> dict:
    """The mean over every position, and its 95% interval over a bootstrap of the words (a word's positions drawn together)."""
    groups = [g for g in groups if len(g)]
    if not groups:
        return {"mean": None, "interval": None, "n_words": 0, "n": 0}
    sums, counts = np.array([float(np.sum(g)) for g in groups]), np.array([len(g) for g in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), (draws, len(groups)))
    lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
    return {"mean": float(sums.sum() / counts.sum()), "interval": [float(lo), float(hi)], "n_words": len(groups), "n": int(counts.sum())}


def paired(idx: dict, pos: list, cond: str, L, key: str = "logodds", random_too: bool = True) -> list:
    """Per word, the paired changes of `cond` at layer L against none, minus its random direction's change when `random_too`."""
    g = collections.defaultdict(list)
    for p in pos:
        none, x, r = idx.get((p, "none", None)), idx.get((p, cond, L)), idx.get((p, "random_" + cond, L))
        if none is None or x is None or x[key] is None or (random_too and r is None):
            continue
        g[p[0]].append(x[key] - none[key] - ((r[key] - none[key]) if random_too else 0.0))
    return list(g.values())


def share(idx: dict, pos: list, cond: str, L, key: str):
    v = [idx[(p, cond, L)][key] for p in pos if (p, cond, L) in idx]
    return float(np.mean(v)) if v else None


def works(idx: dict, pos: list, cond: str, L) -> dict:
    """X works when (i) its change minus its random direction's has a 95% interval above 0, (ii) its change against none has an interval
    above 0 and a mean of at least WORKS_MIN, and (iii) with room (none's top share below NO_ROOM_TOP) its room-scaled rise is at least
    WORKS_ROOM (review W5: beating a random direction that lowers the letter more is not writing it)."""
    b, a = boot(paired(idx, pos, cond, L)), boot(paired(idx, pos, cond, L, random_too=False))
    none, top = share(idx, pos, "none", None, "top"), share(idx, pos, cond, L, "top")
    rise = None if none is None or top is None or none >= NO_ROOM_TOP else (top - none) / (1 - none)
    ok = (b["interval"] is not None and b["interval"][0] > 0 and a["interval"][0] > 0 and a["mean"] >= WORKS_MIN
          and (rise is None or rise >= WORKS_ROOM))
    return {"works": bool(ok), "over_random": b, "over_none": a, "top": top, "none_top": none, "room_scaled_rise": rise}


def verdict_cell(idx: dict, pos: list, L, ratio_max: float, suffix: str = "", space: bool = True) -> dict:
    """The frozen rules on one cell's positions at layer L (see the module docstring). `suffix` names another set of written conditions
    (connector_O's Bolmo directions: exact_bolmo, hard_bolmo, shuffled_bolmo, wrong_byte_bolmo); `space` False drops the space check
    (a token model writes no separate space)."""
    exact_c, hard_c, shuf_c, wrong_c = (c + suffix for c in ("exact", "hard", "shuffled", "wrong_byte"))
    w = {"exact": works(idx, pos, exact_c, L), "hard": works(idx, pos, hard_c, L)}
    swaps = [idx[(p, "swap", L)]["outcome"] for p in pos if (p, "swap", L) in idx]
    follow = swaps.count("follow") / len(swaps) if swaps else None
    site = ("too few" if len(swaps) < SWAP_MIN else "the deciding row sets the letter" if follow >= SWAP_SETS
            else "the deciding row does not set the letter" if follow <= SWAP_NOT else "partly")
    if w["exact"]["works"]:
        direction = "a direction at this row writes the letter"
    elif ratio_max < 1:
        direction = "too weak to tell"
    elif site == "the deciding row sets the letter":
        direction = "the row sets the letter; a class-mean direction does not write it"
    else:
        direction = "a direction at this row does not write the letter"
    hard, exact = w["hard"]["over_random"]["mean"], w["exact"]["over_random"]["mean"]
    shuf = boot(paired(idx, pos, shuf_c, L))
    wrong, wrong_none = (boot(paired(idx, pos, wrong_c, L, key="logodds_next", random_too=r)) for r in (True, False))
    sp_none, sp_hard = (share(idx, pos, "none", None, "space_top"), share(idx, pos, hard_c, L, "space_top")) if space else (None, None)
    checks = {"hard_works": w["hard"]["works"], "hard_at_least_half_of_exact": hard is not None and exact is not None and hard >= exact / 2,
              "shuffled_below_a_third": shuf["interval"] is not None and hard is not None and shuf["interval"][1] < hard / 3,
              "wrong_byte_raises_next": wrong["interval"] is not None and wrong["interval"][0] > 0 and wrong_none["interval"][0] > 0,
              **({"space_stays_top": sp_none is not None and sp_hard is not None and sp_hard >= SPACE_KEEP * sp_none} if space else {})}
    rest = all(v for k, v in checks.items() if k != "wrong_byte_raises_next")
    if rest and wrong["n"] < WRONG_MIN_LETTERS:
        connector = f"the connector carries the letter; wrong-byte check not available ({wrong['n']} letters, {wrong['n_words']} words)"
    elif rest and checks["wrong_byte_raises_next"]:
        connector = "the connector carries the letter"
    else:
        connector = "the read is the problem" if w["exact"]["works"] and not w["hard"]["works"] else "the connector does not carry the letter"
    return {"positions": len(pos), "layer": L, "site": site, "swap_follow": follow, "swaps": len(swaps),
            "swap_outcomes": dict(collections.Counter(swaps)), "direction": direction, "connector": connector, "works": w,
            "shuffled_over_random": shuf, "wrong_byte_next_over_random": wrong, "wrong_byte_next_over_none": wrong_none,
            "space_top": {"none": sp_none, "hard": sp_hard},
            "connector_checks": checks, "soft_over_random": boot(paired(idx, pos, "soft", L, random_too=False))}


# ------------------------------------------------------------------------------------------------ shared with connector_O
def fit_read(fit: list, fit_items: list) -> tuple:
    """(the ridge read, X, y): the read fitted on the fit words' encoder states at their own bytes, the ridge chosen on a seeded VAL_FRAC of
    the words."""
    from infra.aws_pg.jobs.bytegraft_probe import LAMBDAS
    word_of = np.concatenate([[k] * len(f["enc"]) for k, f in enumerate(fit)])
    X, y = np.concatenate([f["enc"] for f in fit]), np.array([ord(c) - 97 for it in fit_items for c in it["word_or_sentence"]])
    val_words = set(np.random.default_rng(SEED).permutation(len(fit))[:round(VAL_FRAC * len(fit))].tolist())
    is_val = np.array([k in val_words for k in word_of])
    return ridge_fit(X, y, np.flatnonzero(~is_val), np.flatnonzero(is_val), LAMBDAS), X, y


def directions(rows: list, words: list, good: list, layers, width: int) -> tuple:
    """({(L, g): D [26, H]}, {g: rows per letter}): class means at each layer for letter index 0 (g 0) and index ≥ 1 (g 1), review C3, over
    the fit words in `good`; rows[k][L] holds word k's deciding-row residuals, one per letter."""
    import torch
    D, counts = {}, {}
    for g, sel in ((0, lambda i: i == 0), (1, lambda i: i >= 1)):
        letters = np.array([ord(c) - 97 for k in good for i, c in enumerate(words[k]) if sel(i)], dtype=int)
        counts[g] = np.bincount(letters, minlength=26)
        for L in layers:
            R = torch.cat([rows[k][L][[i for i in range(len(words[k])) if sel(i)]] for k in good]).numpy() if good else np.zeros((0, width))
            D[(L, g)] = class_means(R, letters)[0] if good else np.zeros((26, width))
    return D, counts


def read_accuracy(P: list, tests: list, ends: list) -> tuple:
    """(hit per (item id, letter), {"by_kind", "by_source_end", "by_letter"}): whether the read's argmax is the letter, as shares."""
    pos = [((it["id"], i), it["kind"], e[i], ord(c) - 97, int(P[k][i].argmax()))
           for k, (it, e) in enumerate(zip(tests, ends)) for i, c in enumerate(it["word_or_sentence"])]
    hit = {key: a == c for key, _, _, c, a in pos}
    by = lambda f: {str(v): float(np.mean([hit[q[0]] for q in pos if f(q) == v])) for v in sorted({f(q) for q in pos})}   # noqa: E731
    return hit, {"by_kind": by(lambda q: q[1]), "by_source_end": by(lambda q: (q[1], q[2])), "by_letter": by(lambda q: chr(97 + q[3]))}


def build_sets(I, dev: list, files: dict, n_words: int, n_real: int, n_rand: int) -> tuple:
    """(fit items, test items, half per test item id, counts): the random-string spell items of rand_1 (the first n_rand), n_words real
    words split by stem into fit words and held-out words, n_real of those as test items; each kind's test items in seeded halves."""
    from infra.aws_pg.jobs.bytegraft_probe import pick_words, split_words
    from infra.aws_pg.jobs.bytegraft_rand import build_items
    exclude = set(files["train_rand_words.txt"].decode().split()) | {x["word_or_sentence"] for x in dev}
    rand_items = [{**x, "kind": "rand"} for x in build_items(I, dev, ("spell",), exclude) if x["condition"] == "rand"][:n_rand]
    words = [w for w, _ in pick_words(files["vocab.txt"].decode().split(), files["train_words.txt"].decode().split(), n_words)]
    fit_mask = split_words(words, FIT_FRAC, SEED)
    fit_items = spell_items(I, [w for w, f in zip(words, fit_mask) if f], "conn_fit")
    held = [w for w, f in zip(words, fit_mask) if not f]
    random.Random(f"{SEED}:connector:real").shuffle(held)
    tests = rand_items + [{**x, "kind": "real"} for x in spell_items(I, held[:n_real], "conn_real")]
    half = {}
    for kind in ("rand", "real"):
        ids = sorted(x["id"] for x in tests if x["kind"] == kind)
        random.Random(f"{SEED}:connector:half:{kind}").shuffle(ids)
        half.update({x: "fit" if k < len(ids) // 2 else "test" for k, x in enumerate(ids)})
    return fit_items, tests, half, {"random": len(rand_items), "real_test": len(tests) - len(rand_items), "fit_words": len(fit_items),
                                    "held_out_words": len(held), "halves": dict(collections.Counter(f"{x['kind']}:{half[x['id']]}" for x in tests)),
                                    "letters": sum(len(x["word_or_sentence"]) for x in tests)}


# ------------------------------------------------------------------------------------------------ one host
def host_run(lib, Z, name: str, m, tok, fit_items: list, tests: list, half: dict, ratios: tuple, out: pathlib.Path, save, rows_f) -> dict:
    import torch
    t0 = time.time()
    fit = forwards(lib, m, fit_items, LAYERS)
    n_passes = sum(f["passes"] for f in fit)
    save(f"{name}_fit_forwards", {"items": len(fit), "passes": n_passes, "correct": sum(f["correct"] for f in fit),
                                  "s_per_forward": round((time.time() - t0) / n_passes, 4)}, t0)

    t0 = time.time()
    read, X, y = fit_read(fit, fit_items)
    good = [k for k, f in enumerate(fit) if f["correct"]]
    D, counts = directions([f["rows"] for f in fit], [it["word_or_sentence"] for it in fit_items], good, LAYERS, X.shape[1])
    del fit

    tf = forwards(lib, m, tests, LAYERS)
    P = [ridge_out(read, f["enc"]) for f in tf]
    pos = [{"key": (it["id"], i), "k": k, "item": it, "f": f, "i": i, "kind": it["kind"], "half": half[it["id"]], "letter": ord(c) - 97,
            "source_end": f["source_end"][i], "n": len(it["word_or_sentence"]), "group": 0 if i == 0 else 1}
           for k, (it, f) in enumerate(zip(tests, tf)) for i, c in enumerate(it["word_or_sentence"])]
    hit, acc = read_accuracy(P, tests, [f["source_end"] for f in tf])
    maps = {"read": {"lam": read["lam"], **acc},
            "write": {"items_correct": len(good), "of": len(fit_items), "rows_per_letter": {g: counts[g].tolist() for g in (0, 1)}},
            "test_forwards": {"items": len(tf), "passes": sum(f["passes"] for f in tf)},
            "positions": dict(collections.Counter(f"{p['half']}:{p['kind']}:{'ends' if p['source_end'] else 'inside'}" for p in pos))}
    np.savez(out / f"{name.replace('+', '_')}_states.npz", fit_enc=X.astype(np.float32), fit_letter=y, read_W=read["W"], read_b=read["b"],
             read_mu=read["mu"], read_sd=read["sd"], **{f"write_{L}_{g}": D[(L, g)].astype(np.float32) for L, g in D},
             test_enc=np.concatenate([f["enc"] for f in tf]).astype(np.float32),
             **{f"test_rows_{L}": torch.cat([f["rows"][L] for f in tf]).numpy() for L in LAYERS})
    save(f"{name}_maps", maps, t0)

    dev = lambda v: torch.as_tensor(v, dtype=torch.float32, device=m.device)      # noqa: E731
    Dt = {key: dev(v) for key, v in D.items()}
    dnorm = {key: v.norm(dim=1) for key, v in Dt.items()}
    shuf = derangement(26, SEED)
    idx, memo = {}, {}

    def has_dir(p):
        return counts[p["group"]][p["letter"]] >= MIN_ROWS

    def run_one(p, cond, L, ratio, edit_key, edit, extra=None):
        """One forward (or its memo when the same edit was read at this letter), recorded under (position, condition, layer)."""
        it, f, i = p["item"], p["f"], p["i"]
        mk = (p["key"], L if edit is not None else None, edit_key)
        if mk not in memo:
            w = it["word_or_sentence"]
            logits, seen = forward_at(lib, m, f["x"], f["mask"], f["C"], 2 * i + 1, L, edit)
            memo[mk] = {**readout(lib, logits, f["C"] + 2 * i + 1, ord(w[i]) + 4, ord(w[i + 1]) + 4 if i + 1 < len(w) else None),
                        "prefix_row_diff": None if seen is None else float((seen - f["rows"][L][i]).norm() / f["rows"][L][i].norm())}
        rec = {"host": name, "item": it["id"], "kind": p["kind"], "half": p["half"], "i": i, "n": p["n"], "letter": chr(97 + p["letter"]),
               "source_end": p["source_end"], "condition": cond, "layer": L, "ratio": ratio, "read_correct": hit[p["key"]], **memo[mk], **(extra or {})}
        if "donor_top" in rec:
            rec["outcome"] = "follow" if rec["top_id"] == rec["donor_top"] else "stay" if rec["top_id"] == rec["own_top"] else "other"
            rec["wrote_donor_gold"] = rec["top_id"] == rec["donor_gold"]
        idx[(p["key"], cond, L)] = rec
        rows_f.write(json.dumps(rec) + "\n")
        return rec

    def vector(p, cond, L, ratio):
        """ratio × ‖row‖ along the written letter's class mean, scaled by that letter's own norm (no gold information outside exact); the
        soft read takes the hard read's scale on Σ p_c d_c. None when the written letter has fewer than MIN_ROWS fit rows in its group."""
        g, i, k = p["group"], p["i"], p["k"]
        a = int(P[k][i].argmax())
        if cond == "exact":
            letter = p["letter"]
        elif cond == "shuffled":
            letter = shuf[a]
        elif cond == "wrong_byte":
            letter = int(P[k][i + 1].argmax())                    # the hard read of byte i + 1, written at this letter's row
        else:
            letter = a
        if counts[g][letter] < MIN_ROWS:
            return None
        s = ratio * float(p["f"]["rows"][L][i].norm()) / float(dnorm[(L, g)][letter])
        return s * (dev(P[k][i]) @ Dt[(L, g)]) if cond == "soft" else s * Dt[(L, g)][letter]

    def add(p, cond, L, ratio, v):
        return run_one(p, cond, L, ratio, ("add", v.cpu().numpy().tobytes()), lambda row: row + v.to(row), {"added_norm": float(v.norm())})

    def write(p, cond, name, L, ratio):
        """Condition `cond` recorded as `name`, with its random direction when it is judged on the test half; a written letter with no
        class direction writes nothing (none's readout, `no_direction`), which counts against the condition at that letter."""
        v = vector(p, cond, L, ratio)
        names = [name] + (["random_" + name] if name in JUDGED else [])
        if v is None:
            for n in names:
                run_one(p, n, L, ratio, None, None, {"no_direction": True, "added_norm": 0.0})
            return None
        add(p, name, L, ratio, v)
        if name in JUDGED:
            add(p, "random_" + name, L, None, unit(p, L) * v.norm())
        return v

    def unit(p, L):
        gen = torch.Generator().manual_seed(SEED + 1000003 * p["k"] + 1009 * p["i"] + L)
        r = torch.randn(Dt[(L, 0)].shape[1], generator=gen)
        return dev(r / r.norm())

    def none(p):
        return run_one(p, "none", None, None, None, None)

    # ---- known answers (a) and (c), before the sweep
    t0 = time.time()
    test_items = [it for it in tests if half[it["id"]] == "test"]
    agree = [against(tf[tests.index(it)], Z.decode(m, tok, it), it["gold"].encode()) for it in test_items[:KNOWN_ITEMS]]
    agree = np.array(agree).sum(0)
    parse = {"bytes": float(agree[0] / max(agree[1], 1)), "bits": float(agree[2] / max(agree[3], 1)), "bytes_compared": int(agree[1]),
             "bits_compared": int(agree[3]), "items": min(KNOWN_ITEMS, len(test_items))}
    ident = []
    for p in [p for p in pos if p["half"] == "test"][:IDENTITY_POS]:
        base = none(p)
        for L in LAYERS:
            own = p["f"]["rows"][L][p["i"]]
            r = run_one(p, "identity", L, None, ("identity",), lambda row, own=own: own.to(row))
            ident.append((r["top_id"] == base["top_id"], r["prefix_row_diff"]))
    known = {"parse": parse,
             "identity": {"stays": float(np.mean([s for s, _ in ident])), "records": len(ident), "prefix_row_diff_max": max(d for _, d in ident)},
             "line": KNOWN_SHARE}
    failed = [k for k, v in (("parse bytes", parse["bytes"]), ("parse bits", parse["bits"]), ("identity", known["identity"]["stays"])) if v < KNOWN_SHARE]
    save(f"{name}_known", known, t0)
    rows_f.flush()
    if failed:
        return {"maps": maps, "known": known, "stopped": f"known answer failed: {failed}"}

    # ---- fit half: each swept condition's ratio per layer, then the layer
    t0 = time.time()
    fit_pos = [p for p in pos if p["half"] == "fit"]
    for p in fit_pos:
        none(p)
        if has_dir(p):
            for L in LAYERS:
                for ratio in ratios:
                    for c in SWEPT:
                        write(p, c, f"{c}@{ratio}", L, ratio)
        rows_f.flush()
    fkeys = [p["key"] for p in fit_pos if has_dir(p)]
    sweep = {c: {L: {r: boot(paired(idx, fkeys, f"{c}@{r}", L, random_too=False))["mean"] for r in ratios} for L in LAYERS} for c in SWEPT}
    chosen = {c: {L: max(ratios, key=lambda r: (sweep[c][L][r] if sweep[c][L][r] is not None else -np.inf, -r)) for L in LAYERS} for c in SWEPT}
    layer = max(LAYERS, key=lambda L: sweep["exact"][L][chosen["exact"][L]] if sweep["exact"][L][chosen["exact"][L]] is not None else -np.inf)
    save(f"{name}_fit_half", {"sweep": sweep, "chosen": chosen, "layer": layer,
                              "at_grid_edge": {c: {L: chosen[c][L] in (min(ratios), max(ratios)) for L in LAYERS} for c in SWEPT}}, t0)

    # ---- test half
    t0 = time.time()
    test_pos = [p for p in pos if p["half"] == "test"]
    base = {p["key"]: none(p) for p in test_pos}
    rng = random.Random(f"{SEED}:{name}:swap")
    for p in test_pos:
        if has_dir(p):
            for L in LAYERS:
                for c in ("exact", "hard", "soft", "shuffled", "wrong_byte")[:5 if p["i"] + 1 < p["n"] else 4]:
                    write(p, c, c, L, chosen[c if c in SWEPT else "hard"][L])
        donors = [q for q in test_pos if q["kind"] == p["kind"] and q["group"] == p["group"] and q["item"] is not p["item"]
                  and q["letter"] != p["letter"] and base[q["key"]]["top_id"] != base[p["key"]]["top_id"]]
        if donors:
            q = rng.choice(donors)
            for L in LAYERS:
                donor = q["f"]["rows"][L][q["i"]]
                run_one(p, "swap", L, None, ("swap", q["key"]), lambda row, donor=donor: donor.to(row),
                        {"donor": list(q["key"]), "donor_top": base[q["key"]]["top_id"], "own_top": base[p["key"]]["top_id"],
                         "donor_gold": q["letter"] + 97 + 4})
        rows_f.flush()
    cells = {f"{kind}/{'ends' if end else 'inside'}": [p["key"] for p in test_pos if p["kind"] == kind and p["source_end"] == end and has_dir(p)]
             for kind in ("rand", "real") for end in (False, True)}
    verdicts = {cell: {"deciding": cell.endswith("inside"), **verdict_cell(idx, keys, layer, max(ratios))} for cell, keys in cells.items()}
    no_direction = dict(collections.Counter(r["condition"] for r in idx.values() if r.get("no_direction")))
    other = {cell: {L: {c: {"change": boot(paired(idx, keys, c, L, random_too=False)), "over_random": boot(paired(idx, keys, c, L))
                            if c in JUDGED else None, "top": share(idx, keys, c, L, "top"), "space_top": share(idx, keys, c, L, "space_top"),
                            "space_boundary": share(idx, keys, c, L, "space_boundary")}
                        for c in ("exact", "hard", "soft", "shuffled", "wrong_byte")} for L in LAYERS} for cell, keys in cells.items()}
    save(f"{name}_test_half", {"verdicts": {c: {k: v[k] for k in ("deciding", "site", "direction", "connector", "positions")} for c, v in verdicts.items()},
                               "no_direction": no_direction}, t0)

    # ---- free running
    t0 = time.time()
    dec = []
    for it in test_items:
        f, k = tf[tests.index(it)], tests.index(it)
        ps = [p for p in pos if p["k"] == k]
        vecs = [(vector(p, "hard", layer, chosen["hard"][layer]) if has_dir(p) else None) for p in ps]
        vecs = [torch.zeros_like(Dt[(layer, 0)][0]) if v is None else v for v in vecs]
        plain = Z.decode(m, tok, it)
        row, calls = free_decode(lib, Z, m, tok, it, layer, vecs)
        dec.append({"host": name, "item": it["id"], "kind": it["kind"], "gold": it["gold"], "layer": layer, "ratio": chosen["hard"][layer],
                    "plain": plain["generated"].decode("latin-1"), "plain_correct": bool(plain["correct"]), "plain_boundaries": plain["boundaries"],
                    "connector": row["generated"].decode("latin-1"), "connector_correct": bool(row["correct"]), "boundaries": row["boundaries"],
                    "calls": calls, "own_vector_share": own_share(row, calls, f["C"], len(ps))})
    with (out / "decodes.jsonl").open("a") as fh:
        fh.writelines(json.dumps(d) + "\n" for d in dec)
    free = {kind: {"plain": boot([[100.0 * d["plain_correct"]] for d in dec if d["kind"] == kind]),
                   "connector": boot([[100.0 * d["connector_correct"]] for d in dec if d["kind"] == kind]),
                   "own_vector_share": boot([[d["own_vector_share"]] for d in dec if d["kind"] == kind and d["own_vector_share"] is not None])}
            for kind in ("rand", "real")}
    save(f"{name}_free_running", {"layer": layer, "ratio": chosen["hard"][layer], "by_kind": free}, t0)
    return {"maps": maps, "known": known, "fit_half": {"sweep": sweep, "chosen": chosen, "layer": layer}, "verdicts": verdicts,
            "cells": other, "free_running": free, "forwards": len(memo), "no_direction": no_direction, "stopped": None}


def table(hosts: dict) -> str:
    f = lambda c: "-" if c is None or c["mean"] is None else f"{c['mean']:6.2f} [{c['interval'][0]:6.2f}, {c['interval'][1]:6.2f}]"   # noqa: E731
    lines = []
    for name, h in hosts.items():
        lines.append(f"{name}: read by kind {h['maps']['read']['by_kind']}, by kind and source_end {h['maps']['read']['by_source_end']}; "
                     f"write maps from {h['maps']['write']['items_correct']} of {h['maps']['write']['of']} fit words; known {h['known']}")
        if h["stopped"]:
            lines.append(f"  stopped: {h['stopped']}")
            continue
        lines.append(f"  fit half: ratios {h['fit_half']['chosen']}, layer {h['fit_half']['layer']}; test half per cell at that layer:")
        for cell, v in h["verdicts"].items():
            lines.append(f"  {cell:12s}{' [deciding]' if v['deciding'] else ' [comparison]'} n {v['positions']}: {v['site']} (follow "
                         f"{v['swap_follow']}, {v['swaps']} swaps); {v['direction']}; {v['connector']}")
            for c in ("exact", "hard"):
                lines.append(f"    {c:9s} over random {f(v['works'][c]['over_random'])}, top {v['works'][c]['top']}, none {v['works'][c]['none_top']}, "
                             f"room-scaled {v['works'][c]['room_scaled_rise']}")
            lines.append(f"    shuffled over random {f(v['shuffled_over_random'])}; wrong byte, letter i+1 over random {f(v['wrong_byte_next_over_random'])}; "
                         f"soft {f(v['soft_over_random'])}; space top {v['space_top']}; checks {v['connector_checks']}")
        lines.append(f"  free running at layer {h['fit_half']['layer']}: " + "; ".join(
            f"{k}: plain {f(v['plain'])}, connector {f(v['connector'])}, own vector {f(v['own_vector_share'])}" for k, v in h["free_running"].items()))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the job
def run(a) -> dict:
    import torch
    from infra.aws_pg.jobs.bytegraft_look2 import fetch_patch, read_bytes, run_out
    from infra.aws_pg.jobs.bytegraft_probe import MODELING_MD5, modeling_md5
    from infra.aws_pg.jobs.bytegraft_rand import bank_files
    from infra.pg import bytegraft_lib as lib
    out, work = pathlib.Path(a.out), pathlib.Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda" if a.core == "real" else "cpu"
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": device}))
    lib.boot(str(work / "lib.json"))
    I, M, Z = lib.core.items, lib.core.models, lib.core.score
    ratios = tuple(float(r) for r in a.ratios.split(","))
    m_ = {"job": "bytegraft_connector", "status": "running", "steps": {}, "constants": {
        "layers": LAYERS, "ratios": ratios, "works_room": WORKS_ROOM, "no_room_top": NO_ROOM_TOP, "swap": [SWAP_SETS, SWAP_NOT, SWAP_MIN],
        "space_keep": SPACE_KEEP, "known_share": KNOWN_SHARE, "min_rows": MIN_ROWS, "seed": SEED, "draws": DRAWS}}

    def save(step, value, t0):
        m_["steps"][step] = {"seconds": round(time.time() - t0, 1), **value}
        (out / "metrics.json").write_text(json.dumps(m_, indent=1, default=str))
        print(f"[{step}] {json.dumps(value, default=str)[:400]}", flush=True)

    t0 = time.time()
    files = bank_files(a.bank, ("dev.jsonl", "train_rand_words.txt", "vocab.txt", "train_words.txt"), read_bytes)
    (work / "dev.jsonl").write_bytes(files["dev.jsonl"])
    dev = I.load_set(work / "dev.jsonl")
    fit_items, tests, half, counts = build_sets(I, dev, files, a.n_words, a.n_real, a.n_rand)
    (out / "items.jsonl").write_text("".join(json.dumps({**x, "half": half.get(x["id"])}) + "\n" for x in tests + fit_items))
    save("items", counts, t0)

    p0 = fetch_patch(a.p0, work / "p0", M)
    n_commit = int(a.p0.rstrip("/").rsplit("/", 1)[1])
    root = next(json.loads(x)["state_root"] for x in read_bytes(run_out(a.p0) + "/commits.jsonl").decode().splitlines()
                if x.strip() and json.loads(x).get("event") == "result" and json.loads(x).get("n") == n_commit)
    hosts, stopped = {}, {}
    rows_f = (out / "rows.jsonl").open("w")
    for name in a.hosts.split(","):
        t0 = time.time()
        m = M.load(KEYS[name], device=device)
        loaded = {}
        if name == "S+P0":
            s_state = M.state_of(m)
            n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
            sp_state = M.apply(s_state, p0)
            loaded = {"p0_N": n_p0, "state_root": M.state_root(sp_state), "commit_state_root": root}
            M.load_state(m, sp_state)
            del s_state, sp_state
        md5 = modeling_md5(m)
        assert a.core != "real" or md5 == MODELING_MD5, f"{name} loaded modeling_bolmo.py with md5 {md5}, not {MODELING_MD5}"
        assert str(next(m.parameters()).dtype) == "torch.float32", name
        tok = lib.tokenizer(m)
        save(f"{name}_load", {"modeling_md5": md5, **loaded}, t0)
        if loaded and loaded["state_root"] != root:
            hosts[name] = stopped[name] = {"stopped": f"known answer failed: S + P0's state root {loaded['state_root'][:12]} is not the commit's {root[:12]}"}
        else:
            with torch.no_grad():
                hosts[name] = host_run(lib, Z, name, m, tok, fit_items, tests, half, ratios, out, save, rows_f)
            if hosts[name]["stopped"]:
                stopped[name] = hosts[name]["stopped"]
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    rows_f.close()
    m_["hosts"] = hosts
    text = table({k: v for k, v in hosts.items() if "maps" in v})
    (out / "table.txt").write_text(text + "\n")
    m_["status"] = "finished" if not stopped else f"known_failed: {sorted(stopped)}"
    save("summary", {"stopped": stopped, "verdicts": {k: {c: (v["site"], v["direction"], v["connector"]) for c, v in h["verdicts"].items()}
                                                      for k, h in hosts.items() if h.get("stopped") is None}}, time.time())
    print(text, flush=True)
    if stopped:
        raise SystemExit(f"{m_['status']}: {stopped}")
    print("BYTEGRAFT_CONNECTOR_OK", flush=True)
    return m_


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/connector")
    ap.add_argument("--bank", required=True, help="the item-set folder, S3 or local: dev.jsonl, train_rand_words.txt, vocab.txt, train_words.txt, manifest.json")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, <run out>/commits/<n>/, written for S (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--hosts", default=",".join(HOSTS))
    ap.add_argument("--n-words", type=int, default=N_WORDS, help="real words, split by stem into fit words and held-out test words")
    ap.add_argument("--n-real", type=int, default=N_REAL, help="held-out real-word test items")
    ap.add_argument("--n-rand", type=int, default=N_RAND, help="random-string spell items (rand_1's, in its order)")
    ap.add_argument("--ratios", default=",".join(str(r) for r in RATIOS), help="the exact vector's norm over the deciding row's norm")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    run(a)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
