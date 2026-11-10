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
     prompt. p* = the point with the highest follow share, ties to the lower point.
  C  at p*. For each fit sentence and each of its two candidate words, the word's row when it is the operand minus its row when it is
     not (the pair's two prompts; `direction`). Rows: the word's last row (the row holding its last byte), or all its rows averaged;
     pointer_1 always swapped every row of a word, so its runs cannot tell which row matters, and the variant is chosen on the fit half
     (MOVE at k = 1 on the B pairs, ties to the last row). d = the mean difference, u = d/|d|; the top k principal directions of the
     differences (SVD, uncentered, as pointer_1's part 2). Per task and pooled over the three tasks.
     A write sets the coordinate: x' = x + (t − x·u) u, t = the fit half's mean coordinate of rows that are the operand ("set") or are
     not ("clear"); for k > 1 the same in the subspace (`writes`). Test half, each pair: SET at the third word, CLEAR at w1, MOVE = both;
     controls for MOVE at k = 1: a random direction with the same shift (t − x·u) per row, and the normalized mean difference between
     rows of two different words neither of which is the operand (a candidate word where it is not the operand minus the third word,
     same prompt, same sentences, same count). Outcomes by exact strings built with the item rules (`outcome_strings`).
     Across tasks: a task's d on another task's test pairs (six ordered pairs, MOVE, k = 1). Pooled d: MOVE, k = 1, on every test pair.
  X  across models: F's d in S + P0 and in O + P0, S + P0's d in F (MOVE, k = 1, the donor's u and t, fitted at the host's p* and row
     variant), on the host's test pairs whose written rows have the same byte spans in the donor (as pointer_1's part 3), beside the
     host's own d on the same pairs.
  Reading (frozen; test half; shares with 95% intervals, bootstrap over sentences): "a direction sets the address" when MOVE at k = 1
  gives moved on at least 0.50 and both controls give moved on at most 0.10; "partly" from 0.20 to below 0.50; "no" below 0.20; if k = 1
  says no and the largest k reaches 0.50, "a small subspace"; fewer than --min-pairs test pairs, "too few". Added here, the case the brief
  leaves open: MOVE at least 0.50 with a control above 0.10 reads "controls move too". Cross-task, pooled and cross-model shares are
  printed beside the same-task, same-model share on the same pairs, with no verdict word.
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
RATE = {"bolmo": 0.46, "token": 0.17}       # seconds per decode measured in pointer_1 (filter_F, filter_O+P0)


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
    out = {"n": len(runs), "too_few": len(runs) < min_pairs, "not_applied": sum(not a for *_, a in runs), "ids": ids}
    if not runs:
        return {**out, **{o: None for o in classes}, "interval": None}
    groups = sorted({cluster[p] for p, _, _ in runs})
    col = {g: i for i, g in enumerate(groups)}
    count, hits = np.zeros(len(groups)), np.zeros((len(classes), len(groups)))
    for p, x, _ in runs:
        count[col[cluster[p]]] += 1
        hits[classes.index(x), col[cluster[p]]] += 1
    pick = np.random.default_rng(SEED).integers(0, len(groups), (draws, len(groups)))
    lo, hi = np.percentile(hits[:, pick].sum(-1) / count[pick].sum(-1), [2.5, 97.5], axis=1)
    return {**out, **{o: len(v) / len(runs) for o, v in ids.items()},
            "interval": {o: [float(lo[i]), float(hi[i])] for i, o in enumerate(classes)}}


def verdict(move: dict, rand: dict, words: dict, move_k, min_pairs: int) -> str:
    """The frozen reading of one cell (see the module text). `move_k` is MOVE at the largest k, None when that k was not run."""
    if move["n"] < min_pairs or rand["n"] < min_pairs or words["n"] < min_pairs:
        return "too few"
    if move["moved"] >= 0.50:
        return "a direction sets the address" if max(rand["moved"], words["moved"]) <= 0.10 else "controls move too"
    if move["moved"] >= 0.20:
        return "partly"
    if move_k is not None and move_k["n"] >= min_pairs and move_k["moved"] >= 0.50:
        return "a small subspace"
    return "no"


# ------------------------------------------------------------------------------------------------ directions and writes
def fit_direction(on, off, ctrl, ks: list, key: str) -> dict:
    """From fit rows [n, H]: `on` a word's row(s) where it is the operand, `off` the same word's where it is not, `ctrl` a non-operand
    word minus the third word. u = mean(on − off) normalized, its "set" and "clear" coordinates (the mean of on·u and off·u); for each
    k > 1 up to the count of rows, the top k right singular vectors of on − off with the mean coordinates of on and off in them; the
    words control (mean of ctrl, normalized) and a seeded random unit direction."""
    import torch
    D = (on - off).double()
    d = D.mean(0)
    if float(d.norm()) == 0.0:
        raise ValueError("the mean difference is zero")
    u = (d / d.norm()).float()
    _, sv, vh = torch.linalg.svd(D, full_matrices=False)
    k_dirs = {}
    for k in ks:
        if 1 < k <= vh.shape[0]:
            B = vh[:k].float()
            k_dirs[k] = {"basis": B, "set": (on @ B.T).mean(0), "clear": (off @ B.T).mean(0)}
    c = ctrl.double().mean(0)
    on_u, off_u = on @ u, off @ u
    return {"n": len(D), "u": u, "set": float(on_u.mean()), "clear": float(off_u.mean()), "norm": float(d.norm()),
            "sd_on": float(on_u.std()) if len(D) > 1 else None, "sd_off": float(off_u.std()) if len(D) > 1 else None,
            "energy": {str(k): float((sv[:k] ** 2).sum() / (sv ** 2).sum()) for k in ks if k <= len(sv)},
            "cos_pc1": float(abs(vh[0].float() @ u)), "words": (c / c.norm()).float(), "cos_words": float(c @ d / (c.norm() * d.norm())),
            "random": P.random_basis(1, D.shape[1], key)[0], "k": k_dirs}


def writes(dirn: dict, k: int, arm: str, rows3: list, rows1: list, x_rows: dict) -> dict:
    """{row: (target, basis)} for `Interchange` at one point, which writes x + ((target − x) Bᵀ) B. set, clear, move: the coordinate in u
    (k = 1) or in the k-subspace set to "set" at the third word's rows, to "clear" at w1's, or both. move_random, move_words (k = 1): each
    row moved along that direction by the shift u's write gives it, (t − x·u), x the base's own row at that point (`x_rows`)."""
    if arm in ARMS:
        if k == 1:
            basis, ts, tc = dirn["u"][None], dirn["set"] * dirn["u"], dirn["clear"] * dirn["u"]
        else:
            K = dirn["k"][k]
            basis, ts, tc = K["basis"], K["set"] @ K["basis"], K["clear"] @ K["basis"]
        out = {r: (ts, basis) for r in rows3} if arm in ("set", "move") else {}
        out.update({r: (tc, basis) for r in rows1} if arm in ("clear", "move") else {})
        return out
    assert k == 1 and arm in CONTROLS, (k, arm)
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
                variant: str) -> tuple:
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
                  "generated": row["generated"].decode("utf-8", "replace")})
        return pr["id"], oc, applied

    # -------------------------------------------------------------------- plan
    def plan(self) -> None:
        """Decodes per part and model with the kept pairs (C at most: a k with fewer fit rows than k is not run), and minutes at the
        filter's measured rates and at pointer_1's."""
        per_pair = len(ARMS) * len(self.a.ks) + len(CONTROLS) + 1 + (len(TASKS) - 1)
        hosts = {h for _, h in CROSS}
        count = {}
        for x in MODELS:
            n_b, n_t = len(self.chosen(x, "fit", self.a.n_b)), len(self.chosen(x, "test", self.a.n_test))
            n_p1 = len({r["pair"] for r in self.p1_runs if r["part"] == "part1" and r["host"] == x and r["point"] == A2_POINT})
            count[x] = {"filter": len(self.prompts), "A1": n_b, "A2": 2 * n_p1, "B": len(POINTS) * n_b,
                        "variant": (len(self.a.variants) if len(self.a.variants) > 1 else 0) * n_b, "C": per_pair * n_t,
                        "X": n_t if x in hosts else 0}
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
        out = {"+".join(g): {k: d for k, d in self.direction(x, g, p, v).items() if k not in ("u", "words", "random", "k", "pairs")}
               for g in groups}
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
            own = self.direction(x, (pr["task"],), p, v)
            for k in self.a.ks:
                if k == 1 or k in own["k"]:
                    for arm in ARMS:
                        self.trial_c("C", x, x, pr, pr["task"], k, arm, own, p, v)
            for arm in CONTROLS:
                self.trial_c("C", x, x, pr, pr["task"], 1, arm, own, p, v)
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
        kmax = max(self.a.ks)

        def cell(sel) -> dict:
            return self.cell([(r["pair"], r["outcome"], r["applied"]) for r in runs if sel(r)])
        table, verdicts = {}, {}
        for task in TASKS + ("all",):
            def inn(r, task=task):
                return (task == "all" or r["task"] == task) and r["dir_task"] == r["task"]
            t = {str(k): {arm: cell(lambda r, k=k, arm=arm: inn(r) and r["k"] == k and r["arm"] == arm) for arm in ARMS} for k in self.a.ks}
            t["1"].update({arm: cell(lambda r, arm=arm: inn(r) and r["k"] == 1 and r["arm"] == arm) for arm in CONTROLS})
            mine = {r["pair"] for r in runs if inn(r)}
            t["pooled_move"] = cell(lambda r: r["pair"] in mine and r["dir_task"] == "pooled")
            table[task] = t
            verdicts[task] = verdict(t["1"]["move"], t["1"]["move_random"], t["1"]["move_words"],
                                     t[str(kmax)]["move"] if t[str(kmax)]["move"]["n"] else None, self.a.min_pairs)
        cross = {}
        for a in TASKS:
            for b in TASKS:
                if a != b:
                    got = [r for r in runs if r["task"] == b and r["dir_task"] == a]
                    pairs = {r["pair"] for r in got}
                    cross[f"{a}>{b}"] = {"move": cell(lambda r, a=a, b=b: r["task"] == b and r["dir_task"] == a),
                                         "own": cell(lambda r, pairs=pairs: r["pair"] in pairs and r["dir_task"] == r["task"]
                                                     and r["k"] == 1 and r["arm"] == "move")}
        return {"table": table, "verdict": verdicts, "largest_k": kmax, "cross_task": cross}

    # -------------------------------------------------------------------- X
    def cross_model(self, g: str, h: str) -> None:
        t0 = time.time()
        p, v = self.pstar[h], self.variant[h]
        runs, unmatched = [], []
        for pr in self.test_pairs[h]:
            rows = self.word_rows(h, pr)[v]
            hs, ds = self.cap[h][pr["base"]]["spans"], self.cap[g][pr["base"]]["spans"]
            if ds is None or not {tuple(hs[r]) for r in rows["third"] + rows["w1"]} <= {tuple(s) for s in ds}:
                unmatched.append(pr["id"])
                continue
            dirn = self.direction(g, (pr["task"],), p, v)
            disjoint(dirn["pairs"], [pr["id"]], self.sentence)
            runs.append(self.trial_c("X", h, g, pr, pr["task"], 1, "move", dirn, p, v))
            self.save("progress", {"part": "X", "donor": g, "host": h, "done": len(runs) + len(unmatched), "of": len(self.test_pairs[h])}, t0)
        own = {r["pair"]: (r["pair"], r["outcome"], r["applied"]) for r in self.runs_of(part="C", host=h, k=1, arm="move")
               if r["dir_task"] == r["task"]}
        table = {}
        for task in TASKS + ("all",):
            mine = [q for q in runs if task == "all" or self.pair[q[0]]["task"] == task]
            table[task] = {"donor": self.cell(mine), "host_own": self.cell([own[q[0]] for q in mine])}
        self.save(f"X_{g}>{h}", {"point": p, "variant": v, "unmatched_spans": unmatched, "table": table,
                                 "rule": "the donor's u, set and clear, fitted on the donor's fit half at the host's p* and row variant"}, t0)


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
            lines.append(f"C {x} at point {t['point']}, rows {t['variant']}, test half, own task's d:")
            for task in TASKS + ("all",):
                c = t["table"][task]
                lines.append(f"  {task:8s} k1 SET both {share(c['1']['set'], 'both')} | CLEAR no_edit {share(c['1']['clear'], 'no_edit')} | "
                             f"MOVE moved {share(c['1']['move'])} | random {share(c['1']['move_random'])} | words {share(c['1']['move_words'])}")
                lines.append(f"  {'':8s} " + " | ".join(f"k{k} MOVE moved {share(c[k]['move'])}" for k in c if k not in ("1", "pooled_move"))
                             + f" | pooled d MOVE moved {share(c['pooled_move'])} -> {t['verdict'][task]}")
            lines.append("  across tasks, MOVE k 1 moved (the task's own d on the same pairs): "
                         + "; ".join(f"{k} {share(v['move'])} ({share(v['own'])})" for k, v in t["cross_task"].items()))
    for g, h in CROSS:
        t = job.tables.get(f"X_{g}>{h}")
        if t:
            lines.append(f"X {g}'s d into {h} at {t['point']}, MOVE k 1 moved (the host's own d on the same pairs), "
                         f"{len(t['unmatched_spans'])} pairs without matching spans: "
                         + "; ".join(f"{task} {share(c['donor'])} ({share(c['host_own'])})" for task, c in t["table"].items()))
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
    ap.add_argument("--n-b", type=int, default=8, help="pairs per task and model for A1, B and the row variant (fit half)")
    ap.add_argument("--n-test", type=int, default=12, help="test pairs per task and model for C and X")
    ap.add_argument("--ks", default="1,16", help="subspace sizes of C; 1 first (k = 4 cut to stay near 20 GPU-minutes)")
    ap.add_argument("--variants", default="last,all", help='the word rows: "last" (its last row), "all" (every row, averaged)')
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
    banked = {f"{x}|{'+'.join(g)}": {k: v for k, v in job.direction(x, g, job.pstar[x], job.variant[x]).items() if k != "k"}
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
