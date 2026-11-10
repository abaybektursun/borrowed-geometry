"""BYTEGRAFT `pointer_2` (GRAFT.md first steps 6): is "which word to edit" one direction at the candidate word's row? Dev items of
del_word, sub_word and ins_word only, the pairs of `pointer_1`; no check file is read; no training, no LLM. Notes: `NOTES_pointer2.md`.

The step's three lines (MISSION.md). Conventional version: train a probe or a rotation (DAS) for the variable. Doing it: no; directions
come from differences of rows, no training. Intention: one vector that makes a model edit the word at whichever row it is added to,
shared by a byte model and a token model; that is the address a connector opens on. The answer that would surprise: it holds across the
three tasks and from F into O + P0; then every word-level connector uses this one address. If no direction does it, the condition must be
read from the full row or from the operand match itself.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_pointer2 --type g6e.2xlarge,g6e.4xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/pointer/pointer_2 --args " --out /work/out \\
      --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ \\
      --p1 s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out"

Unchanged from `pointer_1` (imported from `bytegraft_pointer`): the pairs (`build_pairs`; the job stops unless they equal pointer_1's
stored pairs.json), the rows of each prompt and their alignment (`bolmo_spans`, `token_spans`, `sites`), the hooks that write only on
the prompt's body calls (`Interchange`, `decode`), the plain decode of every prompt that keeps a pair (`Job.filter`). Models F, S + P0,
O + P0 as there.

Halves. The SENTENCES are split, not the items: a sentence text sits in one half for every task (`split`). Everything chosen or fitted
(the point p*, the row variant, every direction and its coordinates, the third word's rule) uses the fit half; every C read is on the
test half; `disjoint` stops the job when a direction's pairs and the pairs it is read on share a sentence.

Parts, per model (F, S + P0, O + P0); every decode is a row of runs.jsonl with its generated text.
  A  known answers on the B pairs (fit half, --n-b per task) and pointer_1's part-1 pairs. A1: the base's own rows written back at the
     rows of w1, w2 and the third word at points 5, 7, 9, 11 stay on at least --stop-share. A2: pointer_1's w1 swap and w2 swap at point 9
     write the text runs.jsonl stores; at most 1 pair in 24 differs (a pair this job does not keep counts as differing). A failure
     saves what exists, stops that model, and the job exits non-zero at the end.
  B  both candidate words' rows from the other prompt at once, points 5, 7, 9, 11, on the B pairs: the edit should follow the other
     prompt. p* = the point with the highest follow share, ties to the lower point. B is run again at p* on every C test pair: the most
     a word-row write does on the pairs MOVE is read on (the ceiling, review W1).
  C  at p*. For each fit sentence and each of its two candidate words, the word's row when it is the operand minus its row when it is
     not (the pair's two prompts; `direction`). Rows: the word's last row (the row holding its last byte), or with --variants last,all
     also all its rows averaged, the variant chosen on the fit half (MOVE at k = 1 on the B pairs, ties to the last row); pointer_1
     always swapped every row of a word, so its runs cannot tell which row matters ("all" is cut by default to stay near 20
     GPU-minutes). d = the mean difference, u = d/|d|; for k > 1 the basis is u and then the top k − 1 principal directions of the
     differences with their component along u removed, so the k-subspace holds u (review C2). Per task and pooled over the tasks.
     A write sets the coordinate: x' = x + (t − x·u) u, t = the fit half's mean coordinate of rows that are the operand ("set") or are
     not ("clear"); for k > 1 the same in the subspace (`writes`). Test half, each pair: SET at the third word, CLEAR at w1, MOVE = both;
     controls for MOVE at k = 1: a random direction with the same shift (t − x·u) per row, and the normalized mean difference between
     rows of two different words neither of which is the operand (a candidate word where it is not the operand minus the third word,
     same prompt, same sentences, same count); for MOVE at each k > 1, a random k-dimensional subspace with the same coordinate shifts.
     Every write records |x' − x| / |x| per written word (review C3). Outcomes by exact strings built with the item rules
     (`outcome_strings`). Across tasks: a task's d on another task's test pairs (six ordered pairs, MOVE, k = 1). Pooled d: MOVE, k = 1,
     on every test pair.
  X  across models: F's d in S + P0 and in O + P0, S + P0's d in F (MOVE, k = 1, fitted at the host's p* and row variant), on the host's
     test pairs whose written rows have the same byte spans in the donor (as pointer_1's part 3), twice: with the donor's set and clear,
     and with the host's own set and clear along the donor's u (review C4); beside the host's own d on the same pairs.
  Reading (frozen; test half; shares with 95% intervals, bootstrap over sentences). The pooled cell (all tasks) is the headline; a task
  cell rests on about 6 sentences. Fewer than --min-pairs test pairs: "too few". Else, when B's follow share at p* on the cell's test
  pairs is under 0.50: "ceiling below the line: full rows move the edit on <B>; the direction on <MOVE>", and no other word (frozen
  2026-11-10 after review W1). Else, with MOVE / B printed beside: "a direction sets the address" when MOVE at k = 1 gives moved on at
  least 0.50 and both controls give moved on at most 0.10; "controls move too" when MOVE is at least 0.50 and a control above 0.10 (the
  case the brief left open); "partly" from 0.20 to below 0.50; below 0.20, "a small subspace" when MOVE at the largest k reaches 0.50 and
  its random subspace moves at most 0.10, else "no". Cross-task, pooled and cross-model shares are printed beside the same-task,
  same-model share on the same pairs, with no verdict word.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from types import SimpleNamespace

from infra.aws_pg.jobs import bytegraft_pointer as P

SEED = P.SEED
TASKS = P.TASKS
MODELS = ("F", "S+P0", "O+P0")
POINTS = ("5", "7", "9", "11")
A2_POINT = "9"
CROSS = (("F", "S+P0"), ("F", "O+P0"), ("S+P0", "F"))
OUTCOMES = ("stay", "moved", "both", "no_edit", "other")
ARMS = ("set", "clear", "move")
CONTROLS = ("move_random", "move_words")
VARIANTS = ("last", "all")
TENSORS = ("u", "words", "random", "k", "on", "off")      # a direction's tensors, kept out of metrics.json
HEADLINE = ("The pooled cell (all tasks) is the headline; a task cell rests on about 6 sentences and reads too few under --min-pairs "
            "pairs.")
RATE ={"bolmo": 0.46, "token": 0.17}       # seconds per decode measured in pointer_1 (filter_F, filter_O+P0)


# ------------------------------------------------------------------------------------------------ halves, words, rows
def split(prompts: dict, pairs: list) -> dict:
    """Sentence text to "fit" or "test": every sentence of the pairs, sorted, in a seeded order, the first half "fit"."""
    sents = sorted({prompts[pr["base"]]["word_or_sentence"] for pr in pairs})
    random.Random(f"{SEED}:pointer2:half").shuffle(sents)
    return {s: "fit" if i < len(sents) // 2 else "test" for i, s in enumerate(sents)}


def disjoint(fit_ids, test_ids, sentence: dict) -> None:
    """Raises when pairs used to fit and pairs read share a sentence."""
    both = {sentence[i] for i in fit_ids} & {sentence[i] for i in test_ids}
    if both:
        raise ValueError(f"fit and test pairs share {len(both)} sentences: {sorted(both)[:3]}")


def same_pairs(prompts: dict, pairs: list, stored: dict) -> None:
    """Raises unless the pairs built here equal pointer_1's stored pairs.json, prompts included."""
    if json.loads(json.dumps({"prompts": prompts, "pairs": pairs})) != stored:
        raise ValueError("the pairs differ from pointer_1's pairs.json")


def third_word(I, task: str, inputs: list, w1: str, w2: str, key: str, mt):
    """The word SET writes at: chosen by a seed fixed per dev item among the sentence's alphabetic Moses tokens that occur once as a
    token and once as a whole word, are not the first or last such token, not w1 or w2, and not the item's other input (the new word
    of sub_word and ins_word). None when there is none."""
    s, t = inputs[-1], P.TARGET[task]
    toks = I.tokens_of(s, mt)
    alpha = [w for w in toks if w.isascii() and w.isalpha()]
    cands = sorted({w for w in alpha if toks.count(w) == 1 and len(P.word_spans(s, w)) == 1}
                   - {x for k, x in enumerate(inputs[:-1]) if k != t} - {w1, w2, alpha[0], alpha[-1]})
    return random.Random(f"{SEED}:third:{key}").choice(cands) if cands else None


def span_of(prompt: dict, word: str) -> list:
    """[start, end) bytes of `word` in the prompt's context, inside its sentence (as `bytegraft_pointer.geometry`)."""
    s = prompt["word_or_sentence"]
    (i, j), = P.word_spans(s, word)
    sb = prompt["geom"]["sentence"][0]
    return [sb + len(s[:i].encode()), sb + len(s[:j].encode())]


def rows_of(spans: list, span: list, variant: str) -> list:
    """A word's rows: every row overlapping its bytes ("all"), or the last of them, the row holding its last byte ("last")."""
    over = [r for r, (a, b) in enumerate(spans) if a < span[1] and b > span[0]]
    return over if variant == "all" else over[-1:]


def check_rows(context: bytes, spans: list, word: str, span: list, rows: list, variant: str) -> None:
    """Raises unless `rows` are `word`'s rows of `variant`, read from the text: the span holds the word's bytes, every row overlaps it,
    the rows are consecutive, the last holds the word's last byte, and with "all" the first holds its first byte."""
    ok = (bool(rows) and context[span[0]:span[1]] == word.encode() and rows == list(range(rows[0], rows[-1] + 1))
          and all(spans[r][0] < span[1] and spans[r][1] > span[0] for r in rows)
          and spans[rows[-1]][0] < span[1] <= spans[rows[-1]][1]
          and (len(rows) == 1 if variant == "last" else spans[rows[0]][0] <= span[0]))
    if not ok:
        raise ValueError(f"rows {rows} are not the {variant} rows of {word!r} at {span}")


def same_text(ctx_a: bytes, spans_a: list, rows_a: list, ctx_b: bytes, spans_b: list, rows_b: list) -> None:
    """Raises unless rows of two prompts cover the same text: a difference is taken between one word's rows only."""
    ta, tb = (b"".join(c[slice(*s[r])] for r in rows) for c, s, rows in ((ctx_a, spans_a, rows_a), (ctx_b, spans_b, rows_b)))
    if not rows_a or ta != tb:
        raise ValueError(f"the rows cover different text: {ta!r} against {tb!r}")


# ------------------------------------------------------------------------------------------------ outcomes
def edited(I, task: str, inputs: list, targets: list, mt, md) -> str:
    """The answer when the task's rule (`word_label`) is applied to each word of `targets` in turn; with none, the sentence as given."""
    s, t = inputs[-1], P.TARGET[task]
    for w in targets:
        inp = list(inputs)
        inp[t], inp[-1] = w, s
        s = I.word_label(task, inp, mt, md)
    return " " + s


def outcome_strings(I, task: str, inputs: list, w1: str, w3: str, mt, md) -> dict:
    """stay: the base's answer (w1 edited); moved: the third word edited instead; both: w1 and the third word; no_edit: the sentence."""
    out = {"stay": edited(I, task, inputs, [w1], mt, md), "moved": edited(I, task, inputs, [w3], mt, md),
           "both": edited(I, task, inputs, [w1, w3], mt, md), "no_edit": edited(I, task, inputs, [], mt, md)}
    assert len(set(out.values())) == 4, out
    return out


def classify(generated: bytes, strings: dict) -> str:
    """The outcome whose string the generated bytes start with (the longest, when one string is a prefix of another), else "other"."""
    hits = [o for o, s in strings.items() if generated.startswith(s.encode("utf-8"))]
    return max(hits, key=lambda o: len(strings[o])) if hits else "other"


def tally(runs: list, cluster: dict, min_pairs: int, classes=OUTCOMES, draws: int = 2000) -> dict:
    """`bytegraft_pointer.tally` with these classes and the bootstrap over sentence texts (a sentence's pairs drawn together, across
    tasks): runs [(pair id, outcome, applied)]."""
    import numpy as np
    assert all(x in classes for _, x, _ in runs), {x for _, x, _ in runs}
    ids = {o: [p for p, x, _ in runs if x == o] for o in classes}
    groups = sorted({cluster[p] for p, _, _ in runs})
    out = {"n": len(runs), "sentences": len(groups), "too_few": len(runs) < min_pairs, "not_applied": sum(not a for *_, a in runs), "ids": ids}
    if not runs:
        return {**out, **{o: None for o in classes}, "interval": None}
    col = {g: i for i, g in enumerate(groups)}
    count, hits = np.zeros(len(groups)), np.zeros((len(classes), len(groups)))
    for p, x, _ in runs:
        count[col[cluster[p]]] += 1
        hits[classes.index(x), col[cluster[p]]] += 1
    pick = np.random.default_rng(SEED).integers(0, len(groups), (draws, len(groups)))
    lo, hi = np.percentile(hits[:, pick].sum(-1) / count[pick].sum(-1), [2.5, 97.5], axis=1)
    return {**out, **{o: len(v) / len(runs) for o, v in ids.items()},
            "interval": {o: [float(lo[i]), float(hi[i])] for i, o in enumerate(classes)}}


def verdict(move: dict, rand: dict, words: dict, b: dict, move_k, rand_k, min_pairs: int) -> str:
    """The frozen reading of one cell (see the module text): MOVE at k = 1, its two controls and B (full rows) on the same pairs;
    `move_k`, `rand_k` MOVE and its random subspace at the largest k, None when that k was not run."""
    if min(c["n"] for c in (move, rand, words, b)) < min_pairs:
        return "too few"
    if b["follow"] < 0.50:
        return f"ceiling below the line: full rows move the edit on {b['follow']:.2f}; the direction on {move['moved']:.2f}"
    if move["moved"] >= 0.50:
        return "a direction sets the address" if max(rand["moved"], words["moved"]) <= 0.10 else "controls move too"
    if move["moved"] >= 0.20:
        return "partly"
    if (move_k is not None and min(move_k["n"], rand_k["n"]) >= min_pairs and move_k["moved"] >= 0.50
            and rand_k["moved"] <= 0.10):
        return "a small subspace"
    return "no"


def ratio(move: list, b: list, cluster: dict, draws: int = 2000) -> dict:
    """MOVE's moved count over B's follow count on the same pairs (runs [(pair id, outcome, applied)]), with a 95% interval from a
    bootstrap over sentences drawn together for both; draws in which B follows on no pair are left out and counted."""
    import numpy as np
    m, f = {p: x == "moved" for p, x, _ in move}, {p: x == "follow" for p, x, _ in b}
    assert set(m) == set(f), "MOVE and B on different pairs"
    if not any(f.values()):
        return {"ratio": None, "interval": None, "draws_without_b": None}
    groups = sorted({cluster[p] for p in m})
    col = {g: i for i, g in enumerate(groups)}
    num, den = np.zeros(len(groups)), np.zeros(len(groups))
    for p in m:
        num[col[cluster[p]]] += m[p]
        den[col[cluster[p]]] += f[p]
    pick = np.random.default_rng(SEED).integers(0, len(groups), (draws, len(groups)))
    n_, d_ = num[pick].sum(-1), den[pick].sum(-1)
    ok = d_ > 0
    lo, hi = np.percentile(n_[ok] / d_[ok], [2.5, 97.5])
    return {"ratio": float(num.sum() / den.sum()), "interval": [float(lo), float(hi)], "draws_without_b": int((~ok).sum())}


# ------------------------------------------------------------------------------------------------ directions and writes
def complement(u):
    """[H, H − 1] orthonormal columns spanning the space orthogonal to the unit vector u: a Householder reflection sends u to ∓e₀, so
    its columns 1 to H − 1 are orthogonal to u."""
    import torch
    e = torch.zeros_like(u)
    e[0] = 1.0
    v = u + (1.0 if float(u[0]) >= 0 else -1.0) * e
    return (torch.eye(len(u), dtype=u.dtype) - 2.0 * torch.outer(v, v) / (v @ v))[:, 1:]


def fit_direction(on, off, ctrl, ks: list, key: str) -> dict:
    """From fit rows [n, H]: `on` a word's row(s) where it is the operand, `off` the same word's where it is not, `ctrl` a non-operand
    word minus the third word. u = mean(on − off) normalized, its "set" and "clear" coordinates (the mean of on·u and off·u); for each
    k > 1 up to the count of rows, the basis u and then the top k − 1 right singular vectors of on − off with their component along u
    removed (taken inside u's orthogonal complement, so the basis is orthonormal), with the mean coordinates of on and off in it and a
    seeded random k-subspace; the words control (mean of ctrl, normalized) and a seeded random unit direction. |d| is also given against
    the mean norm of the "off" rows."""
    import torch
    D = (on - off).double()
    d = D.mean(0)
    if float(d.norm()) == 0.0:
        raise ValueError("the mean difference is zero")
    ud = d / d.norm()
    u = ud.float()
    Q = complement(ud)
    _, _, vh = torch.linalg.svd(D @ Q, full_matrices=False)
    k_dirs = {}
    for k in ks:
        if 1 < k <= len(D):
            B = torch.cat([ud[None], vh[:k - 1] @ Q.T]).float()
            k_dirs[k] = {"basis": B, "set": (on @ B.T).mean(0), "clear": (off @ B.T).mean(0),
                         "random": P.random_basis(k, D.shape[1], f"{key}:k{k}")}
    c = ctrl.double().mean(0)
    on_u, off_u = on @ u, off @ u
    energy = {"1": float((D @ ud).pow(2).sum() / D.pow(2).sum())}
    energy.update({str(k): float((D.float() @ K["basis"].T).pow(2).sum() / D.float().pow(2).sum()) for k, K in k_dirs.items()})
    return {"n": len(D), "u": u, "set": float(on_u.mean()), "clear": float(off_u.mean()), "norm": float(d.norm()),
            "norm_over_row": float(d.norm() / off.double().norm(dim=1).mean()),
            "sd_on": float(on_u.std()) if len(D) > 1 else None, "sd_off": float(off_u.std()) if len(D) > 1 else None,
            "energy": energy, "words": (c / c.norm()).float(), "cos_words": float(c @ d / (c.norm() * d.norm())),
            "random": P.random_basis(1, D.shape[1], key)[0], "k": k_dirs, "on": on, "off": off}


def change(put: dict, x_rows: dict, rows: list):
    """The mean over `rows` written by `put` of |x' − x| / |x|, x the stored row and x' what `Interchange` writes on it; None when
    none of `rows` is written."""
    out = []
    for r in rows:
        if r in put:
            t, b = put[r]
            x = x_rows[r]
            new = t if b is None else x + ((t - x) @ b.T) @ b
            out.append(float((new - x).norm() / x.norm()))
    return sum(out) / len(out) if out else None


def writes(dirn: dict, k: int, arm: str, rows3: list, rows1: list, x_rows: dict) -> dict:
    """{row: (target, basis)} for `Interchange` at one point, which writes x + ((target − x) Bᵀ) B. set, clear, move: the coordinate in u
    (k = 1) or in the k-subspace set to "set" at the third word's rows, to "clear" at w1's, or both. move_random, move_words (k = 1): each
    row moved along that direction by the shift u's write gives it, (t − x·u), x the base's own row at that point (`x_rows`).
    move_random (k > 1): each row moved in the random k-subspace by the coordinate shifts the k-subspace's write gives it."""
    if arm in ARMS:
        if k == 1:
            basis, ts, tc = dirn["u"][None], dirn["set"] * dirn["u"], dirn["clear"] * dirn["u"]
        else:
            K = dirn["k"][k]
            basis, ts, tc = K["basis"], K["set"] @ K["basis"], K["clear"] @ K["basis"]
        out = {r: (ts, basis) for r in rows3} if arm in ("set", "move") else {}
        out.update({r: (tc, basis) for r in rows1} if arm in ("clear", "move") else {})
        return out
    if k > 1:
        assert arm == "move_random", (k, arm)
        K = dirn["k"][k]
        R = K["random"]
        out = {r: (x_rows[r] + (K["set"] - x_rows[r] @ K["basis"].T) @ R, R) for r in rows3}
        out.update({r: (x_rows[r] + (K["clear"] - x_rows[r] @ K["basis"].T) @ R, R) for r in rows1})
        return out
    assert arm in CONTROLS, (k, arm)
    v, u = dirn["random" if arm == "move_random" else "words"], dirn["u"]
    out = {r: (x_rows[r] + (dirn["set"] - float(x_rows[r] @ u)) * v, v[None]) for r in rows3}
    out.update({r: (x_rows[r] + (dirn["clear"] - float(x_rows[r] @ u)) * v, v[None]) for r in rows1})
    return out


# ------------------------------------------------------------------------------------------------ the job
class Job(P.Job):
    """pointer_1's job for its filter, plain decodes, row spans and swaps (`capture`, `filter`, `run`, `spans`, `trial`), with the
    sentence halves, the third words and the parts of this job."""

    def __init__(self, a, out, lib, prompts: dict, pairs: list, half: dict, third: dict, strings: dict, p1_runs: list):
        super().__init__(SimpleNamespace(**vars(a), points="input," + ",".join(POINTS)), out, lib, prompts, pairs)
        del self.half                        # pointer_1's halves per task; this job splits sentences (`split`)
        self.a, self.points = a, list(POINTS)
        self.sentence_half, self.third, self.strings, self.p1_runs = half, third, strings, p1_runs
        self.sentence = {pr["id"]: prompts[pr["base"]]["word_or_sentence"] for pr in pairs}
        self.pair = {pr["id"]: pr for pr in pairs}
        self.ctx = {pid: v["context"].encode("utf-8") for pid, v in prompts.items()}
        self.rows, self.dirs, self.pstar, self.variant, self.b_pairs, self.test_pairs = {}, {}, {}, {}, {}, {}

    def log(self, rec: dict) -> None:
        self.runs.append(rec)
        with (self.out.path / "runs.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def capture(self, model: str, pid: str, gold: bytes, keep_all: bool = False) -> dict:
        c = super().capture(model, pid, gold, keep_all)
        self.log({"part": "capture", "host": model, "prompt": pid, "generated": c["generated"].decode("utf-8", "replace")})
        done = sum(r["part"] == "capture" and r["host"] == model for r in self.runs)
        if done % 20 == 0 or done == len(self.prompts):
            self.save("progress", {"part": "filter", "model": model, "done": done, "of": len(self.prompts)}, time.time())
        return c

    def cell(self, runs: list, classes=OUTCOMES) -> dict:
        return tally(runs, self.sentence, self.a.min_pairs, classes)

    def word_rows(self, x: str, pr: dict):
        """{variant: {"w1", "w2", "third": rows}} of a pair `x` keeps, on the base prompt (the source's rows have the same indices,
        asserted); None when the pair has no third word or the third word's rows touch the operand's, w1's, w2's or the last row."""
        key = (x, pr["id"])
        if key not in self.rows:
            st, w3 = self.sites[x].get(pr["id"]), self.third[pr["id"]]
            self.rows[key] = None
            if st and w3:
                got = {v: {} for v in VARIANTS}
                for v in VARIANTS:
                    for name, w in (("w1", pr["w1"]), ("w2", pr["w2"]), ("third", w3)):
                        rb, rs = (rows_of(self.cap[x][q]["spans"], span_of(self.prompts[q], w), v) for q in (pr["base"], pr["source"]))
                        assert rb == rs, (x, pr["id"], w, rb, rs)
                        got[v][name] = rb
                if not set(got["all"]["third"]) & set(st["operand"] + st["w1"] + st["w2"] + st["last"]):
                    self.rows[key] = got
        return self.rows[key]

    def chosen(self, x: str, half: str, n: int) -> list:
        """The first `n` pairs per task, in pair order, of sentences in `half` that `x` keeps with a third word (`word_rows`)."""
        got: dict = {}
        for pr in self.pairs:
            if self.sentence_half[self.sentence[pr["id"]]] == half and self.word_rows(x, pr) and len(got.setdefault(pr["task"], [])) < n:
                got[pr["task"]].append(pr)
        return [pr for t in TASKS for pr in got.get(t, [])]

    def mean_row(self, x: str, pid: str, rows: list, point: str):
        import torch
        return torch.stack([self.cap[x][pid]["vec"][point][r] for r in rows]).mean(0)

    def direction(self, x: str, tasks: tuple, point: str, variant: str) -> dict:
        """`fit_direction` on `x`'s fit sentences of `tasks` (one pair per dev item, with a third word), at `point`, with `variant`'s rows:
        per sentence, w1 (operand in the base prompt) and w2 (operand in the source), each against itself in the other prompt; the
        control, each where it is not the operand, against the third word in that prompt."""
        import torch
        key = (x, tasks, point, variant)
        if key not in self.dirs:
            on, off, ctrl, used, seen = [], [], [], [], set()
            for pr in self.pairs:
                if pr["task"] not in tasks or self.sentence_half[self.sentence[pr["id"]]] != "fit" or pr["dev"] in seen:
                    continue
                rows = self.word_rows(x, pr)
                if rows is None:
                    continue
                seen.add(pr["dev"])
                used.append(pr["id"])
                r = rows[variant]
                for w, word, here, there in (("w1", pr["w1"], pr["base"], pr["source"]), ("w2", pr["w2"], pr["source"], pr["base"])):
                    same_text(self.ctx[here], self.cap[x][here]["spans"], r[w], self.ctx[there], self.cap[x][there]["spans"], r[w])
                    assert self.third[pr["id"]] != word and inputs_operand(self.prompts[there]) not in (word, self.third[pr["id"]])
                    on.append(self.mean_row(x, here, r[w], point))
                    off.append(self.mean_row(x, there, r[w], point))
                    ctrl.append(off[-1] - self.mean_row(x, there, r["third"], point))
            assert used, f"{x}: no fit sentence for {tasks}"
            self.dirs[key] = {**fit_direction(torch.stack(on), torch.stack(off), torch.stack(ctrl), self.a.ks,
                                              f"{x}:{'+'.join(tasks)}:{point}:{variant}"), "pairs": used}
        return self.dirs[key]

    def trial_c(self, part: str, host: str, donor: str, pr: dict, dir_task: str, k: int, arm: str, dirn: dict, point: str,
                variant: str, **extra) -> tuple:
        rows, w3 = self.word_rows(host, pr)[variant], self.third[pr["id"]]
        base = self.prompts[pr["base"]]
        cap = self.cap[host][pr["base"]]
        for w, rr in ((w3, rows["third"]), (pr["w1"], rows["w1"])):
            check_rows(self.ctx[pr["base"]], cap["spans"], w, span_of(base, w), rr, variant)
        put = {point: writes(dirn, k, arm, rows["third"], rows["w1"], cap["vec"][point])}
        strings = self.strings[pr["id"]]
        row, ix = self.run(host, base, max(strings.values(), key=len).encode("utf-8"), put=put)
        applied = {(point, r) for r in put[point]} <= ix.applied
        oc = classify(row["generated"], strings)
        self.log({"part": part, "host": host, "donor": donor, "pair": pr["id"], "task": pr["task"], "dir_task": dir_task, "point": point,
                  "variant": variant, "k": k, "arm": arm, "third": w3, "outcome": oc, "applied": applied,
                  "change": {w: change(put[point], cap["vec"][point], rows[w]) for w in ("third", "w1")},
                  "generated": row["generated"].decode("utf-8", "replace"), **extra})
        return pr["id"], oc, applied

    # -------------------------------------------------------------------- plan
    def plan(self) -> None:
        """Decodes per part and model with the kept pairs (C at most: a k with fewer fit rows than k is not run; X at most: a pair
        without matching spans is not run), and minutes at the filter's measured rates and at pointer_1's."""
        per_pair = len(ARMS) * len(self.a.ks) + len(CONTROLS) + (len(self.a.ks) - 1) + 1 + (len(TASKS) - 1)
        hosts = {h for _, h in CROSS}
        count = {}
        for x in MODELS:
            n_b, n_t = len(self.chosen(x, "fit", self.a.n_b)), len(self.chosen(x, "test", self.a.n_test))
            n_p1 = len({r["pair"] for r in self.p1_runs if r["part"] == "part1" and r["host"] == x and r["point"] == A2_POINT})
            count[x] = {"filter": len(self.prompts), "A1": n_b, "A2": 2 * n_p1, "B": len(POINTS) * n_b,
                        "variant": (len(self.a.variants) if len(self.a.variants) > 1 else 0) * n_b, "C": per_pair * n_t,
                        "Btest": n_t, "X": 2 * n_t if x in hosts else 0}
        total = {x: sum(v.values()) for x, v in count.items()}
        kind = {x: self.handles[x][1] for x in MODELS}
        self.save("plan", {"decodes": count, "total": total,
                           "minutes_measured": round(sum(total[x] * self.rate[x] for x in MODELS) / 60, 1),
                           "minutes_pointer_1_rates": round(sum(total[x] * RATE[kind[x]] for x in MODELS) / 60, 1),
                           "seconds_per_decode": {x: round(self.rate[x], 4) for x in MODELS}}, time.time())

    # -------------------------------------------------------------------- A
    def known(self, x: str) -> bool:
        t0 = time.time()
        prs = self.b_pairs[x] = self.chosen(x, "fit", self.a.n_b)
        ident = []
        for pr in prs:
            rows, base = self.word_rows(x, pr)["all"], self.cap[x][pr["base"]]["vec"]
            every = sorted(set(rows["w1"] + rows["w2"] + rows["third"]))
            ident.append(self.trial("A1", x, None, pr, "w1+w2+third", "+".join(POINTS), {p: {r: (base[p][r], None) for r in every} for p in POINTS}))
            self.save("progress", {"part": "A1", "model": x, "done": len(ident), "of": len(prs)}, t0)
        a1 = self.cell(ident, P.OUTCOMES)
        stored: dict = {}
        for r in self.p1_runs:
            if r["part"] == "part1" and r["donor"] is None and r["host"] == x and r["site"] in ("w1", "w2") and r["point"] == A2_POINT:
                stored.setdefault(r["pair"], {})[r["site"]] = r["generated"]
        assert stored and all(set(v) == {"w1", "w2"} for v in stored.values()), f"{x}: pointer_1's runs hold no w1 and w2 swaps at {A2_POINT}"
        differ: dict = {}
        for i, (pid, want) in enumerate(stored.items()):
            pr, st = self.pair[pid], self.sites[x].get(pid)
            if st is None:
                differ[pid] = f"not kept here: {self.why[x][pid]}"
                continue
            src = self.cap[x][pr["source"]]["vec"][A2_POINT]
            for site in ("w1", "w2"):
                self.trial("A2", x, None, pr, site, A2_POINT, {A2_POINT: {r: (src[r], None) for r in st[site]}})
                if self.runs[-1]["generated"] != want[site]:
                    differ.setdefault(pid, []).append({"site": site, "stored": want[site], "now": self.runs[-1]["generated"]})
            self.save("progress", {"part": "A2", "model": x, "done": i + 1, "of": len(stored), "differ": len(differ)}, t0)
        a1_ok = bool(prs) and not a1["too_few"] and a1["stay"] >= self.a.stop_share
        a2_ok = len(differ) * 24 <= len(stored)
        self.save(f"A_{x}", {"A1_identity": a1, "A1_pass": a1_ok, "stop_share": self.a.stop_share, "A2_pairs": len(stored),
                             "A2_differ": differ, "A2_pass": a2_ok, "A2_rule": "at most 1 pair in 24 differs", "pass": a1_ok and a2_ok}, t0)
        if not (a1_ok and a2_ok):
            self.stopped[x] = f"A1 {'passed' if a1_ok else 'failed'} (stay {a1['stay']}, n {a1['n']}), A2 {'passed' if a2_ok else 'failed'} " \
                              f"({len(differ)} of {len(stored)} pairs differ)"
        return a1_ok and a2_ok

    # -------------------------------------------------------------------- B
    def part_b(self, x: str) -> None:
        t0 = time.time()
        prs, cells = self.b_pairs[x], {}
        for p in POINTS:
            runs = []
            for pr in prs:
                st, src = self.sites[x][pr["id"]], self.cap[x][pr["source"]]["vec"][p]
                runs.append(self.trial("B", x, None, pr, "w1+w2", p, {p: {r: (src[r], None) for r in st["w1"] + st["w2"]}}))
            cells[p] = self.cell(runs, P.OUTCOMES)
            self.save(f"B_{x}", {"pairs": len(prs), "cells": cells}, t0)
        self.pstar[x] = max(POINTS, key=lambda p: (cells[p]["follow"] or 0.0, -POINTS.index(p)))
        self.save(f"B_{x}", {"pairs": len(prs), "cells": cells, "p_star": self.pstar[x],
                             "rule": "the point with the highest follow share on the fit half, ties to the lower point"}, t0)

    # -------------------------------------------------------------------- C
    def choose_variant(self, x: str) -> None:
        t0 = time.time()
        p, shares = self.pstar[x], {}
        if len(self.a.variants) > 1:
            for v in self.a.variants:
                runs = [self.trial_c("variant", x, x, pr, pr["task"], 1, "move", self.direction(x, (pr["task"],), p, v), p, v)
                        for pr in self.b_pairs[x]]
                shares[v] = self.cell(runs)
        self.variant[x] = max(self.a.variants, key=lambda v: ((shares[v]["moved"] or 0.0) if shares else 0.0, v == "last"))
        self.save(f"variant_{x}", {"point": p, "moved_by_variant": shares, "chosen": self.variant[x],
                                   "rule": "MOVE at k = 1 on the B pairs (fit half), the higher moved share, ties to the last row"}, t0)

    def fit_table(self, x: str) -> dict:
        import torch
        p, v = self.pstar[x], self.variant[x]
        groups = [(t,) for t in TASKS] + [TASKS]
        out = {"+".join(g): {k: d for k, d in self.direction(x, g, p, v).items() if k not in TENSORS + ("pairs",)} for g in groups}
        us = {"+".join(g): self.direction(x, g, p, v)["u"] for g in groups}
        out["cos_between"] = {f"{a}|{b}": float(torch.dot(us[a], us[b])) for a in us for b in us if a < b}
        return out

    def part_c(self, x: str) -> None:
        t0 = time.time()
        self.choose_variant(x)
        p, v = self.pstar[x], self.variant[x]
        test = self.test_pairs[x] = self.chosen(x, "test", self.a.n_test)
        ids = [pr["id"] for pr in test]
        for g in [(t,) for t in TASKS] + [TASKS]:
            disjoint(self.direction(x, g, p, v)["pairs"], ids, self.sentence)
        self.save(f"fit_{x}", {"point": p, "variant": v, "directions": self.fit_table(x)}, t0)
        for i, pr in enumerate(test):
            st, src, base = self.sites[x][pr["id"]], self.cap[x][pr["source"]]["vec"][p], self.cap[x][pr["base"]]["vec"][p]
            put = {r: (src[r], None) for r in st["w1"] + st["w2"]}
            self.trial("Btest", x, None, pr, "w1+w2", p, {p: put}, change={w: change(put, base, st[w]) for w in ("w1", "w2")})
            own = self.direction(x, (pr["task"],), p, v)
            for k in self.a.ks:
                if k == 1 or k in own["k"]:
                    for arm in ARMS:
                        self.trial_c("C", x, x, pr, pr["task"], k, arm, own, p, v)
            for arm in CONTROLS:
                self.trial_c("C", x, x, pr, pr["task"], 1, arm, own, p, v)
            for k in self.a.ks[1:]:
                if k in own["k"]:
                    self.trial_c("C", x, x, pr, pr["task"], k, "move_random", own, p, v)
            self.trial_c("C", x, x, pr, "pooled", 1, "move", self.direction(x, TASKS, p, v), p, v)
            for other in TASKS:
                if other != pr["task"]:
                    self.trial_c("C", x, x, pr, other, 1, "move", self.direction(x, (other,), p, v), p, v)
            self.save("progress", {"part": "C", "model": x, "done": i + 1, "of": len(test)}, t0)
        self.save(f"C_{x}", {"point": p, "variant": v, "test_pairs": len(test), **self.c_table(x)}, t0)

    def runs_of(self, **want) -> list:
        return [r for r in self.runs if all(r.get(k) == v for k, v in want.items())]

    def c_table(self, x: str) -> dict:
        runs = self.runs_of(part="C", host=x)
        btest = {r["pair"]: (r["pair"], r["outcome"], r["applied"]) for r in self.runs_of(part="Btest", host=x)}
        kmax = max(self.a.ks)

        def cell(sel) -> dict:
            got = [r for r in runs if sel(r)]
            return {**self.cell([(r["pair"], r["outcome"], r["applied"]) for r in got]),
                    "change": {w: P.mean([r["change"][w] for r in got]) for w in ("third", "w1")}}
        table, verdicts = {}, {}
        for task in TASKS + ("all",):
            def inn(r, task=task):
                return (task == "all" or r["task"] == task) and r["dir_task"] == r["task"]
            t = {str(k): {arm: cell(lambda r, k=k, arm=arm: inn(r) and r["k"] == k and r["arm"] == arm) for arm in ARMS} for k in self.a.ks}
            t["1"].update({arm: cell(lambda r, arm=arm: inn(r) and r["k"] == 1 and r["arm"] == arm) for arm in CONTROLS})
            for k in self.a.ks[1:]:
                t[str(k)]["move_random"] = cell(lambda r, k=k: inn(r) and r["k"] == k and r["arm"] == "move_random")
            move = [(r["pair"], r["outcome"], r["applied"]) for r in runs if inn(r) and r["k"] == 1 and r["arm"] == "move"]
            t["B"] = self.cell([btest[q] for q, _, _ in move], P.OUTCOMES)
            t["move_over_B"] = ratio(move, [btest[q] for q, _, _ in move], self.sentence)
            mine = {q for q, _, _ in move}
            t["pooled_move"] = cell(lambda r: r["pair"] in mine and r["dir_task"] == "pooled")
            table[task] = t
            big = t[str(kmax)] if kmax > 1 and t[str(kmax)]["move"]["n"] else None
            verdicts[task] = verdict(t["1"]["move"], t["1"]["move_random"], t["1"]["move_words"], t["B"],
                                     big and big["move"], big and big["move_random"], self.a.min_pairs)
        cross = {}
        for a in TASKS:
            for b in TASKS:
                if a != b:
                    got = [r for r in runs if r["task"] == b and r["dir_task"] == a]
                    pairs = {r["pair"] for r in got}
                    cross[f"{a}>{b}"] = {"move": cell(lambda r, a=a, b=b: r["task"] == b and r["dir_task"] == a),
                                         "own": cell(lambda r, pairs=pairs: r["pair"] in pairs and r["dir_task"] == r["task"]
                                                     and r["k"] == 1 and r["arm"] == "move")}
        return {"headline": HEADLINE, "table": table, "verdict": verdicts, "largest_k": kmax, "cross_task": cross}

    # -------------------------------------------------------------------- X
    def cross_model(self, g: str, h: str) -> None:
        t0 = time.time()
        p, v = self.pstar[h], self.variant[h]
        runs, unmatched, offsets = {"donor": [], "host": []}, [], {}
        for pr in self.test_pairs[h]:
            rows = self.word_rows(h, pr)[v]
            hs, ds = self.cap[h][pr["base"]]["spans"], self.cap[g][pr["base"]]["spans"]
            if ds is None or not {tuple(hs[r]) for r in rows["third"] + rows["w1"]} <= {tuple(s) for s in ds}:
                unmatched.append(pr["id"])
                continue
            dirn, mine = self.direction(g, (pr["task"],), p, v), self.direction(h, (pr["task"],), p, v)
            disjoint(dirn["pairs"] + mine["pairs"], [pr["id"]], self.sentence)
            at_host = {**dirn, "set": float((mine["on"] @ dirn["u"]).mean()), "clear": float((mine["off"] @ dirn["u"]).mean())}
            offsets[pr["task"]] = {"donor": [dirn["set"], dirn["clear"]], "host": [at_host["set"], at_host["clear"]]}
            runs["donor"].append(self.trial_c("X", h, g, pr, pr["task"], 1, "move", dirn, p, v, offsets="donor"))
            runs["host"].append(self.trial_c("X", h, g, pr, pr["task"], 1, "move", at_host, p, v, offsets="host"))
            self.save("progress", {"part": "X", "donor": g, "host": h, "done": len(runs["donor"]) + len(unmatched), "of": len(self.test_pairs[h])}, t0)
        own = {r["pair"]: (r["pair"], r["outcome"], r["applied"]) for r in self.runs_of(part="C", host=h, k=1, arm="move")
               if r["dir_task"] == r["task"]}
        table = {}
        for task in TASKS + ("all",):
            pick = {o: [q for q in rr if task == "all" or self.pair[q[0]]["task"] == task] for o, rr in runs.items()}
            table[task] = {"donor": self.cell(pick["donor"]), "donor_u_host_offsets": self.cell(pick["host"]),
                           "host_own": self.cell([own[q[0]] for q in pick["donor"]])}
        self.save(f"X_{g}>{h}", {"point": p, "variant": v, "unmatched_spans": unmatched, "table": table, "set_clear_along_donor_u": offsets,
                                 "rule": "the donor's u fitted on the donor's fit half at the host's p* and row variant, with the donor's "
                                         "set and clear, and with the host's own (the mean of the host's fit rows along the donor's u)"}, t0)


def inputs_operand(prompt: dict) -> str:
    return P.inputs_of(prompt)[P.TARGET[prompt["task"]]]


def share(c: dict, o: str = "moved") -> str:
    """A share as printed, with its interval and n; "too few" below the minimum."""
    if not c or c[o] is None:
        return "  -  "
    return f"{c[o]:.2f} [{c['interval'][o][0]:.2f}, {c['interval'][o][1]:.2f}] n {c['n']}" + (" (too few)" if c["too_few"] else "")


def summary(job: Job) -> list:
    lines = [f"reading: {P.READING}"]
    lines += [f"{x} stopped: {why}" for x, why in job.stopped.items()]
    for x in MODELS:
        t = job.tables.get(f"A_{x}")
        if t:
            lines.append(f"A {x}: identity stays {share(t['A1_identity'], 'stay')}; pointer_1 reproduced: {len(t['A2_differ'])} of "
                         f"{t['A2_pairs']} pairs differ; pass {t['pass']}")
        t = job.tables.get(f"B_{x}")
        if t and "p_star" in t:
            lines.append(f"B {x}: both words' rows swapped, follow by point: " + "; ".join(f"{p} {share(t['cells'][p], 'follow')}" for p in POINTS)
                         + f"; p* {t['p_star']}")
        t = job.tables.get(f"variant_{x}")
        if t:
            lines.append(f"  rows: {t['chosen']} (MOVE k 1 on the fit half: " + "; ".join(f"{v} {share(c)}" for v, c in t["moved_by_variant"].items()) + ")")
        t = job.tables.get(f"C_{x}")
        if t:
            lines.append(f"C {x} at point {t['point']}, rows {t['variant']}, test half, own task's d. {t['headline']}")
            for task in ("all",) + TASKS:
                c, q = t["table"][task], t["table"][task]["move_over_B"]
                ks = [k for k in c if k.isdigit() and k != "1"]
                lines.append(f"  {task:8s} B (full rows) follow {share(c['B'], 'follow')} | k1 MOVE moved {share(c['1']['move'])} | MOVE/B "
                             + (f"{q['ratio']:.2f} [{q['interval'][0]:.2f}, {q['interval'][1]:.2f}]" if q["ratio"] is not None else "-")
                             + f" -> {t['verdict'][task]}")
                lines.append(f"  {'':8s} k1 SET both {share(c['1']['set'], 'both')} | CLEAR no_edit {share(c['1']['clear'], 'no_edit')} | "
                             f"random {share(c['1']['move_random'])} | words {share(c['1']['move_words'])} | "
                             + " | ".join(f"k{k} MOVE moved {share(c[k]['move'])}, random k{k} {share(c[k]['move_random'])}" for k in ks)
                             + f" | pooled d MOVE moved {share(c['pooled_move'])}")
                lines.append(f"  {'':8s} |x' - x| / |x| at the third word and w1: MOVE {c['1']['move']['change']}, random "
                             f"{c['1']['move_random']['change']}, words {c['1']['move_words']['change']}")
            lines.append("  across tasks, MOVE k 1 moved (the task's own d on the same pairs): "
                         + "; ".join(f"{k} {share(v['move'])} ({share(v['own'])})" for k, v in t["cross_task"].items()))
    for g, h in CROSS:
        t = job.tables.get(f"X_{g}>{h}")
        if t:
            lines.append(f"X {g}'s u into {h} at {t['point']}, MOVE k 1 moved with the donor's set and clear / with the host's own "
                         f"(the host's own d on the same pairs), {len(t['unmatched_spans'])} pairs without matching spans: "
                         + "; ".join(f"{task} {share(c['donor'])} / {share(c['donor_u_host_offsets'])} ({share(c['host_own'])})"
                                     for task, c in t["table"].items()))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/pointer2")
    ap.add_argument("--dev", required=True, help="the dev items pointer_1 read, an S3 URI or a local path")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, written for S (S3 or local)")
    ap.add_argument("--p1", required=True, help="pointer_1's out folder with pairs.json and runs.jsonl (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--sentences", type=int, default=60, help="sentences per task, as pointer_1 (its pairs are checked)")
    ap.add_argument("--n-b", type=int, default=7, help="pairs per task and model for A1, B and the row variant (fit half)")
    ap.add_argument("--n-test", type=int, default=12, help="test pairs per task and model for C, B at p* and X")
    ap.add_argument("--ks", default="1,16", help="subspace sizes of C; 1 first (k = 4 cut to stay near 20 GPU-minutes)")
    ap.add_argument("--variants", default="last", help='the word rows: "last" (its last row), "all" (every row, averaged); "last,all" '
                                                        "chooses on the fit half (cut by default to stay near 20 GPU-minutes)")
    ap.add_argument("--stop-share", type=float, default=0.95)
    ap.add_argument("--min-pairs", type=int, default=10, help="a cell with fewer pairs is marked too few; A1 too")
    a = ap.parse_args()
    a.ks, a.variants = [int(k) for k in a.ks.split(",")], a.variants.split(",")
    assert a.ks[0] == 1 and len(set(a.ks)) == len(a.ks) and set(a.variants) <= set(VARIANTS) and a.variants, (a.ks, a.variants)
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    import torch
    from infra.aws_pg.jobs.bytegraft_look2 import Out, check_body, fetch_patch, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "pointer2")
    out.m["job"] = "pointer2"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    I, M = lib.core.items, lib.core.models
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    dev = I.load_set(work / "dev.jsonl")

    t0 = time.time()
    mt, md = I.moses()
    prompts, pairs, counts = P.build_pairs(I, dev, TASKS, a.sentences, mt, md)
    p1 = a.p1.rstrip("/")
    same_pairs(prompts, pairs, json.loads(read_bytes(p1 + "/pairs.json")))
    p1_runs = [json.loads(x) for x in read_bytes(p1 + "/runs.jsonl").decode("utf-8").splitlines()]
    half = split(prompts, pairs)
    third = {pr["id"]: third_word(I, pr["task"], P.inputs_of(prompts[pr["base"]]), pr["w1"], pr["w2"], pr["dev"], mt) for pr in pairs}
    strings = {pr["id"]: outcome_strings(I, pr["task"], P.inputs_of(prompts[pr["base"]]), pr["w1"], third[pr["id"]], mt, md)
               for pr in pairs if third[pr["id"]]}
    assert all(strings[pr["id"]]["stay"] == prompts[pr["base"]]["gold"] for pr in pairs if pr["id"] in strings), "stay is not the base's gold"
    (out.path / "pairs.json").write_text(json.dumps({"prompts": prompts, "pairs": pairs, "half": half, "third": third, "strings": strings}, indent=1))
    out.save("pairs", {"dev": a.dev, "p1": a.p1, "equal_to_pointer_1": True, "by_task": counts, "pairs": len(pairs),
                       "sentences": {h: sum(v == h for v in half.values()) for h in ("fit", "test")},
                       "no_third_word": sum(v is None for v in third.values()), "p1_runs": len(p1_runs)}, t0)

    t0 = time.time()
    f = lib.model("F")
    tok = lib.tokenizer(f)
    p0 = fetch_patch(a.p0, work / "p0", M)
    s_state, o_state = lib.state("S"), lib.state("O")
    body = lambda st: M.state_root({k: v for k, v in st.items() if M.BODY_KEY.match(k)})     # noqa: E731
    assert body(s_state) == body(o_state), "S's body differs from O's, so a patch written for S does not apply to O as it is"
    n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
    assert check_body(o_state, p0, M) == n_p0
    sp = M.load("stage1_1b", device=lib.cfg["device"])
    M.load_state(sp, M.apply(s_state, p0))
    o = lib.model("O")
    op0 = M.apply(o_state, p0)
    M.load_state(o, op0)
    otok = M.tokenizer_for("token_1b", o)
    out.save("models", {"p0": a.p0, "p0_N": n_p0, "body_S_equals_O": True, "S+P0_root": M.state_root(M.state_of(sp)),
                        "O+P0_root": M.state_root(op0), "O+P0_loaded_root": M.state_root(M.state_of(o))}, t0)

    job = Job(a, out, lib, prompts, pairs, half, third, strings, p1_runs)
    job.handles = {"F": (f, "bolmo", tok), "S+P0": (sp, "bolmo", tok), "O+P0": (o, "token", otok)}
    job.filter(MODELS)
    job.plan()
    alive = [x for x in MODELS if job.known(x)]
    for x in alive:
        job.part_b(x)
        job.part_c(x)
    for g, h in CROSS:
        if g in alive and h in alive:
            job.cross_model(g, h)
    banked = {f"{x}|{'+'.join(g)}": {k: v for k, v in job.direction(x, g, job.pstar[x], job.variant[x]).items() if k not in ("k", "on", "off")}
              for x in alive for g in [(t,) for t in TASKS] + [TASKS]}
    torch.save(banked, out.path / "directions.pt")
    lines = summary(job)
    out.m["status"] = "ok" if not job.stopped else f"partial: stopped {sorted(job.stopped)}"
    out.save("summary", {"lines": lines, "stopped": job.stopped}, time.time())
    print("\n".join(lines), flush=True)
    if job.stopped:
        raise RuntimeError(out.m["status"])
    print("BYTEGRAFT_POINTER2_OK", flush=True)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
