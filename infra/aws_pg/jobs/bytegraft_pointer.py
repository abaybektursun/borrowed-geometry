"""BYTEGRAFT `pointer_1` (GRAFT.md G5, first steps 1 and 2): where and when one variable of the editing procedure lives, "which word of the
sentence is the one to edit", found by moving it between two prompts and seeing the edit follow; then whether it moves between two
models. Dev items of the word tasks only; no check file is read; no training, no LLM.

The step's three lines (MISSION.md). Conventional version: label units by the text that activates them most, or train a full alignment
map between two models on a large corpus. Doing it: no. Intention: (1) show where and when the variable lives by moving it between two
prompts and seeing the edit follow; (2) move it between two models with different interfaces, with no map, and see whether the other
model's edit follows, which no one has shown on real language models. Either way informative: if F's value drives S + P0's edit at the
same rows with no map, the two solutions hold the variable in the same coordinates; if it does not, a connector must be built per host.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_pointer --type g6e.4xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/pointer/pointer_1 --args " --out /work/out \\
      --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"

Items. Counterfactual pairs built with the item builder's own functions (`bytegraft_items.make_item`, `word_label`, `tokens_of`), not by
string surgery: a dev item's inputs are read from its own instruction line and rebuilt (the rebuilt item must equal the dev item, else the
job stops); the word to edit is replaced by w1 (base) and w2 (source), two words that each occur exactly once in the sentence (as a Moses
token and as a whole word), alphabetic, not the item's new word. Each sentence gives both directions, so w1 comes before w2 in exactly
half the pairs; a pair whose two golds are prefixes of one another is left out. Sentences are split in two halves per task (seeded):
part 2 fits on one half; every read is on the other.

Models. F; S + P0 (P0 the rank-1 LoRA patch written for S); O + P0 (the same patch on O's body, `bytegraft_look2.check_body`); S and O
alone for the row-alignment check. A pair counts for a model when the model's `decode` writes both golds and its body rows on the two
prompts cover the same text (`sites`).

The interchange (DAS's interchange intervention, no training; `Interchange`). The source prompt's run stores the residual stream at every
body row and chosen point (the body's input, or the output of a body layer); the base prompt's run takes the stored vectors at a site's
rows, or only their projection on a subspace. Rows are matched by the byte spans of text they cover (`bolmo_spans`, `token_spans`, `tag`).
Hooks act only on body rows of the prompt: on Bolmo the prefill's body call holds the patches ending at or before C-2
(`modeling_bolmo.py:1284-1294, 1363-1373, 1115-1124`) and the first cached step holds the patch ending at C-1 when the forced step sets a
boundary there (`:1377-1397, 670-674`); later steps add answer patches only. On O the prefill holds every prompt token
(`generation/utils.py:2777-2785` of transformers 4.57.3) and each later step one new token (`:449-481`). Generation then runs as usual: rows
after a changed row, and every later layer at the changed rows, are computed from the changed values and kept in the cache.

Readout per pair and run: the base prompt is decoded with the answer length of the longer gold; the answer follows (its first bytes are
the source's gold), stays (the base's gold), or other. Tables give the shares by site and point with the pair ids of each outcome; every
run is a row of runs.jsonl; pointer.json holds the tables, the pairs and the runs.

Parts.
  align   O's rows replaced by S's on the same prompt, and S's by O's, at each point; outputs must stay on at least the share where S and
          O already write the same answer (how exactly S's front end copies O's interface).
  filter  every prompt decoded once per model, storing its rows: the pairs kept, per model.
  part1   per model: the known answers first (the base's own vectors written back at every site row and point must leave answers as
          they were; the operand's rows at the body's input must make the answer follow the source; the job stops if either holds on
          fewer than --stop-share of the pairs), then sites operand, w1, w2, last, control by point.
  part2   per model F and S + P0, at the best site and point of part 1 (point not the input; ties to the later point): the top k
          principal directions of (source − base) on the fit half, only that projection replaced on the test half, beside
          --n-random random subspaces of the same k.
  part3   between models, full residual at rows with the same byte spans, the donor's run on the source prompt into the host's run on
          the base prompt at the same point: F into S + P0, S + P0 into F, F into O + P0; beside the host's part-1 share.
  part4   between models, the donor's part-2 subspace at --k-between, projected in the donor's coordinates and replaced in the host's,
          no map, beside a random subspace of the same k.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import time

SEED = 20261105
TASKS = ("del_word", "sub_word", "ins_word")
TARGET = {"del_word": 0, "sub_word": 0, "ins_word": 1}     # the index of the word to edit among the builder's inputs (`word_inputs`)
SITES = ("operand", "w1", "w2", "last", "control")
POINTS = "input,1,3,5,7,9,11,13,15"                        # every second body layer: the full grid of 17 points is about 2.3 times the cost
DIRECTIONS = (("F", "S+P0"), ("S+P0", "F"), ("F", "O+P0"))
MARK = "<<OPERAND>>"
OUTCOMES = ("follow", "stay", "other")


# ------------------------------------------------------------------------------------------------ pairs
def word_spans(sentence: str, w: str) -> list:
    return [m.span() for m in re.finditer(rf"(?<![A-Za-z0-9']){re.escape(w)}(?![A-Za-z0-9'])", sentence)]


def inputs_of(item: dict) -> list:
    """A word-task item's inputs for the builder (`word_inputs`' order), read from its own instruction line: the quoted strings."""
    return re.findall(r'" (.*?) "', item["context"].rsplit("\n", 1)[1])


def geometry(I, task: str, inputs: list, context: str, words) -> dict:
    """Byte spans in one prompt: the operand (the instruction's named word), the sentence, and each of `words` inside the sentence. The
    operand's offset is read from the prompt built with a marker in its place."""
    t, sentence = TARGET[task], inputs[-1]
    marked = list(inputs)
    marked[t] = MARK
    m = I.olmes_query(I.template(task).format(*marked))
    assert m.replace(MARK, inputs[t]) == context, "the prompt built with the marker differs from the prompt"
    op = len(m[:m.index(MARK)].encode())
    s0 = context.rindex(f'" {sentence} "') + 2
    sb = len(context[:s0].encode())
    spans = {}
    for w in words:
        (i, j), = word_spans(sentence, w)
        spans[w] = [sb + len(sentence[:i].encode()), sb + len(sentence[:j].encode())]
    return {"operand": [op, op + len(inputs[t].encode())], "sentence": [sb, sb + len(sentence.encode())], "words": spans,
            "n": len(context.encode()), "line": len(context[:context.rfind("\n") + 1].encode())}


def build_pairs(I, dev: list, tasks, per_task: int, mt, md) -> tuple:
    """(prompts {id: item with "geom", "partner"}, pairs, counts per task). `per_task` sentences per task, two pairs each."""
    prompts, pairs, counts = {}, [], {}
    for task in tasks:
        items = sorted((x for x in dev if x["task"] == task), key=lambda x: x["id"])
        rng = random.Random(f"{SEED}:pointer:{task}")
        rng.shuffle(items)
        c = {"dev_items": len(items), "sentences": 0, "fewer_than_two_words": 0, "gold_prefix": 0}
        t = TARGET[task]
        for item in items:
            if c["sentences"] == per_task:
                break
            inputs = inputs_of(item)
            again = I.make_item("pointer", task, 0, inputs, I.word_label(task, inputs, mt, md), inputs[-1], None, "pointer")
            assert (again["context"], again["gold"]) == (item["context"], item["gold"]), f"{item['id']}: the builder does not rebuild it"
            sentence = inputs[-1]
            toks = I.tokens_of(sentence, mt)
            cands = sorted({w for w in toks if w.isascii() and w.isalpha() and toks.count(w) == 1 and len(word_spans(sentence, w)) == 1}
                           - {x for k, x in enumerate(inputs[:-1]) if k != t})
            if len(cands) < 2:
                c["fewer_than_two_words"] += 1
                continue
            a, b = sorted(rng.sample(cands, 2), key=lambda w: word_spans(sentence, w)[0][0])
            made = {}
            for w in (a, b):
                inp = list(inputs)
                inp[t] = w
                x = I.make_item("pointer", task, 0, inp, I.word_label(task, inp, mt, md), sentence, None, "pointer")
                made[w] = {**x, "id": f"{item['id']}|{w}", "geom": geometry(I, task, inp, x["context"], (a, b))}
            ga, gb = (made[w]["gold"].encode("utf-8") for w in (a, b))
            if ga.startswith(gb) or gb.startswith(ga):
                c["gold_prefix"] += 1
                continue
            for w, v in ((a, b), (b, a)):
                prompts[made[w]["id"]] = {**made[w], "partner": made[v]["id"]}
                pairs.append({"id": f"{item['id']}|{w}>{v}", "task": task, "dev": item["id"], "base": made[w]["id"], "source": made[v]["id"],
                              "w1": w, "w2": v, "w1_first": w == a})
            c["sentences"] += 1
        counts[task] = c
    return prompts, pairs, counts


def halves(pairs: list) -> dict:
    """Dev item to "fit" or "test": per task, the sentences in a seeded order, the first half "fit"."""
    out = {}
    for task in sorted({p["task"] for p in pairs}):
        devs = sorted({p["dev"] for p in pairs if p["task"] == task})
        random.Random(f"{SEED}:half:{task}").shuffle(devs)
        out.update({d: "fit" if i < len(devs) // 2 else "test" for i, d in enumerate(devs)})
    return out


# ------------------------------------------------------------------------------------------------ rows and their text
def bolmo_spans(row: dict, n: int):
    """Byte spans [start, end) in the prompt text of Bolmo's body rows of the prompt, from the parse its `decode` built
    (`bytegraft_score.make_row`: the predictor's mask up to C-2, the forced step's bit at C-1). Row 0 is BOS, [0, 0); row r is the patch
    from the byte after the previous boundary through its own boundary byte (a boundary at id position e is text byte e-1). None when
    the last prompt byte ends no patch, so the prompt has no last row of its own."""
    ends = [b for b in row["boundaries"] if b <= n]
    if not ends or ends[0] != 0 or ends[-1] != n:
        return None
    return [[0, 0]] + [[a, b] for a, b in zip(ends, ends[1:])]


def token_spans(tok, Z, context: str) -> list:
    """Byte spans of O's rows: BOS [0, 0), then each token's bytes (`bytegraft_score.token_byte_map`), which must spell the prompt."""
    ids = tok.encode(context, add_special_tokens=False)
    to_bytes = Z.token_byte_map(tok)
    assert b"".join(to_bytes[i] for i in ids) == context.encode("utf-8"), "the tokens do not spell the prompt"
    spans, at = [[0, 0]], 0
    for i in ids:
        spans.append([at, at + len(to_bytes[i])])
        at += len(to_bytes[i])
    return spans


def tag(t: int, op) -> tuple:
    """Where byte offset t sits against the operand span: before it (with t), inside it, or after it (with the distance from its end)."""
    if t <= op[0]:
        return ("pre", t)
    if t >= op[1]:
        return ("post", t - op[1])
    return ("in",)


def sites(gb: dict, gs: dict, w1: str, w2: str, spans_b, spans_s, key: str) -> tuple:
    """(rows of each site on the base prompt, None) for one pair in one model, or (None, reason). The two prompts' rows must cover the same
    text: the same count, and each row's two ends at the same place against the operand (`tag`), so source row r covers what base row
    r covers, shifted by the difference in the operand's length. operand: rows over the instruction's named word; w1, w2: rows over the
    two words inside the sentence; last: the row of the last prompt byte; control: as many other sentence rows as w1 and w2 hold, seeded."""
    if spans_b is None or spans_s is None:
        return None, "no boundary at the last prompt byte"
    if len(spans_b) != len(spans_s) or any(tag(a, gb["operand"]) != tag(c, gs["operand"]) or tag(b, gb["operand"]) != tag(d, gs["operand"])
                                           for (a, b), (c, d) in zip(spans_b, spans_s)):
        return None, "rows differ"

    def over(span):
        return [r for r, (a, b) in enumerate(spans_b) if a < span[1] and b > span[0]]
    out = {"operand": over(gb["operand"]), "w1": over(gb["words"][w1]), "w2": over(gb["words"][w2]), "last": [len(spans_b) - 1]}
    s0, s1 = gb["sentence"]
    rest = [r for r, (a, b) in enumerate(spans_b) if s0 <= a and b <= s1 and r not in out["w1"] + out["w2"]]
    k = len(out["w1"]) + len(out["w2"])
    if len(rest) < k:
        return None, "too few other sentence rows"
    out["control"] = sorted(random.Random(f"{SEED}:control:{key}").sample(rest, k))
    used = [r for s in SITES for r in out[s]]
    if len(used) != len(set(used)):
        return None, "sites share a row"
    return out, None


# ------------------------------------------------------------------------------------------------ the interchange
class Interchange:
    """Hooks on the body's residual stream: a forward pre-hook on body layer 0 (point "input", the body's input) and a forward hook on
    each body layer l (point "l", its output); `m.model.layers` on Bolmo (`modeling_bolmo.py:974-976, 1115-1124`) and on O
    (`modeling_olmo2.py:323-325, 376-385`), both layers take the stream as their first positional argument and return a tensor.
    `R()`, called once per body call, gives the count of rows of the parse so far; the call's n rows are rows R-n to R-1 (a prefill
    holds every row so far, a cached step the newest; a model that recomputes every row holds all of them). `put` {point: {row:
    (target [H], basis [k, H] or None)}} sets a row to the target, or replaces only its projection on the basis rows (orthonormal):
    x + ((t - x) B^T) B. `grab` names the points at which every row is recorded the first time a call holds it."""

    def __init__(self, m, R, put=None, grab=()):
        self.m, self.R, self.put, self.grab = m, R, put or {}, set(grab)
        self.lo, self.applied, self.got, self.handles = None, set(), {}, []

    def _at(self, point: str, h):
        n = h.shape[-2]
        todo = {r: v for r, v in self.put.get(point, {}).items() if self.lo <= r < self.lo + n}
        if todo:
            h = h.clone()
            for r, (target, basis) in todo.items():
                x, t = h[0, r - self.lo], target.to(device=h.device, dtype=h.dtype)
                if basis is not None:
                    b = basis.to(device=h.device, dtype=h.dtype)
                    t = x + ((t - x) @ b.T) @ b
                h[0, r - self.lo] = t
                self.applied.add((point, r))
        if point in self.grab:
            block = h[0].detach().float().cpu()
            for i in range(n):
                self.got.setdefault((point, self.lo + i), block[i])
        return h

    def __enter__(self):
        layers = self.m.model.layers

        def pre(_, args):
            h = args[0]
            n, R = h.shape[-2], self.R()
            if h.shape[0] != 1 or n > R:
                raise ValueError(f"a body call of {tuple(h.shape)} against {R} rows in the parse so far")
            self.lo = R - n
            return (self._at("input", h),) + tuple(args[1:])
        self.handles.append(layers[0].register_forward_pre_hook(pre))
        for layer_i, layer in enumerate(layers):
            self.handles.append(layer.register_forward_hook(lambda _, __, out, p=str(layer_i): self._at(p, out)))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def decode(kind: str, m, tok, item: dict, gold: bytes, Z, lib, put=None, grab=()) -> tuple:
    """One `decode` of `item` on `m` (`bytegraft_score.run_decode` on Bolmo, `token_decode` on O) with answer length len(gold), under the
    hooks. On Bolmo the rows so far come from the parse `generate` has built when the body runs (`bytegraft_lib._Trail`: the predictor's
    mask to C-2, then each step's bit); on O they are the prompt's tokens plus one per body call after the prefill. Returns (row, hooks)."""
    if kind == "bolmo":
        trail = lib._Trail(m, item)
        with Interchange(m, lambda: sum(trail.now()[1]), put, grab) as ix:
            row = Z.run_decode(m, tok, item, gold, log=trail.log)
        return row, ix
    calls = iter(range(1 + len(tok.encode(item["context"], add_special_tokens=False)), 1 << 40))
    with Interchange(m, lambda: next(calls), put, grab) as ix:
        row = Z.token_decode(m, tok, {**item, "gold": gold.decode("utf-8")})
    return row, ix


def outcome(generated: bytes, gb: bytes, gs: bytes) -> str:
    f, s = generated[:len(gs)] == gs, generated[:len(gb)] == gb
    assert not (f and s), "a pair's golds are built so that neither is a prefix of the other"
    return "follow" if f else "stay" if s else "other"


def tally(runs: list) -> dict:
    """Shares of each outcome over runs [(pair id, outcome, applied)], the pair ids of each, and the runs whose put missed a row."""
    ids = {o: [p for p, x, _ in runs if x == o] for o in OUTCOMES}
    return {"n": len(runs), **{o: (len(v) / len(runs) if runs else None) for o, v in ids.items()},
            "not_applied": sum(not a for *_, a in runs), "ids": ids}


def random_basis(k: int, H: int, key: str):
    """k orthonormal rows in H dimensions, a Gaussian draw seeded by `key`."""
    import hashlib
    import torch
    g = torch.Generator().manual_seed(int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:15], 16))
    return torch.linalg.qr(torch.randn(H, k, generator=g, dtype=torch.float64)).Q.T.float()


def parse_points(text: str) -> list:
    pts = ["input"] + [str(i) for i in range(16)] if text == "all" else text.split(",")
    assert pts[0] == "input" and all(p.isdigit() and int(p) < 16 for p in pts[1:]) and len(set(pts)) == len(pts), f"points: {text}"
    return pts


# ------------------------------------------------------------------------------------------------ the job
class Job:
    def __init__(self, a, out, lib, prompts: dict, pairs: list):
        self.a, self.out, self.lib = a, out, lib
        self.Z, self.M = lib.core.score, lib.core.models
        self.points = parse_points(a.points)
        self.prompts, self.pairs, self.half = prompts, pairs, halves(pairs)
        self.handles, self.cap, self.sites, self.why, self.tables, self.subspace, self.rate = {}, {}, {}, {}, {}, {}, {}
        self.gold = {k: v["gold"].encode("utf-8") for k, v in prompts.items()}
        self.longer = {k: max(self.gold[k], self.gold[v["partner"]], key=len) for k, v in prompts.items()}
        self.runs = []

    def save(self, name: str, value: dict, t0: float) -> None:
        self.tables[name] = value
        self.out.save(name, value, t0)

    def run(self, model: str, item: dict, gold: bytes, put=None, grab=()) -> tuple:
        m, kind, tok = self.handles[model]
        return decode(kind, m, tok, item, gold, self.Z, self.lib, put, grab)

    def spans(self, model: str, row: dict, item: dict):
        m, kind, tok = self.handles[model]
        return bolmo_spans(row, len(item["context"].encode("utf-8"))) if kind == "bolmo" else token_spans(tok, self.Z, item["context"])

    def capture(self, model: str, pid: str, gold: bytes, keep_all: bool = False) -> dict:
        """One plain decode of prompt `pid` recording its rows at every point: the rows of its last line (instruction and sentence), or
        every row with `keep_all`."""
        item = self.prompts[pid]
        row, ix = self.run(model, item, gold, grab=self.points)
        spans = self.spans(model, row, item)
        keep = [] if spans is None else range(len(spans)) if keep_all else [r for r, (s0, _) in enumerate(spans) if s0 >= item["geom"]["line"]]
        return {"spans": spans, "generated": row["generated"], "vec": {p: {r: ix.got[(p, r)].clone() for r in keep} for p in self.points}}

    def trial(self, part: str, host: str, donor, pr: dict, site: str, point: str, put: dict, k=None, basis=None) -> tuple:
        row, ix = self.run(host, self.prompts[pr["base"]], self.longer[pr["base"]], put=put)
        applied = {(p, r) for p, rows in put.items() for r in rows} <= ix.applied
        oc = outcome(row["generated"], self.gold[pr["base"]], self.gold[pr["source"]])
        rec = {"part": part, "host": host, "donor": donor, "pair": pr["id"], "task": pr["task"], "site": site, "point": point, "k": k,
               "basis": basis, "outcome": oc, "applied": applied, "generated": row["generated"].decode("utf-8", "replace")}
        self.runs.append(rec)
        with (self.out.path / "runs.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return pr["id"], oc, applied

    def take(self, models, half: str, per_task: int) -> list:
        got: dict = {}
        for pr in self.pairs:
            if self.half[pr["dev"]] == half and all(self.sites[x].get(pr["id"]) for x in models) and len(got.setdefault(pr["task"], [])) < per_task:
                got[pr["task"]].append(pr)
        return [pr for t in sorted(got) for pr in got[t]]

    # -------------------------------------------------------------------- the row-alignment check (part 3 i)
    def align(self) -> None:
        t0 = time.time()
        pids = [pid for t in sorted({pr["task"] for pr in self.pairs})
                for pid in list(dict.fromkeys(pr["base"] for pr in self.pairs if pr["task"] == t))[:self.a.n_align]]
        base_rows, stay, match, agree, skipped = {}, {("O", p): [] for p in self.points}, {"O": [], "S": []}, [], 0
        stay.update({("S", p): [] for p in self.points})
        for pid in pids:
            cs, co = (self.capture(x, pid, self.gold[pid], keep_all=True) for x in ("S", "O"))
            if cs["spans"] is None:
                skipped += 1
                continue
            agree.append(cs["generated"] == co["generated"])
            in_s = {tuple(s): r for r, s in enumerate(cs["spans"])}
            o_to_s = {r: in_s[tuple(s)] for r, s in enumerate(co["spans"]) if tuple(s) in in_s}
            match["O"].append(len(o_to_s) / len(co["spans"]))
            match["S"].append(len(o_to_s) / len(cs["spans"]))
            for p in self.points:
                for host, own, put in (("O", co, {p: {ro: (cs["vec"][p][rs], None) for ro, rs in o_to_s.items()}}),
                                       ("S", cs, {p: {rs: (co["vec"][p][ro], None) for ro, rs in o_to_s.items()}})):
                    row, _ = self.run(host, self.prompts[pid], self.gold[pid], put=put)
                    stay[(host, p)].append(row["generated"] == own["generated"])
            base_rows[pid] = {"S": cs["generated"].decode("utf-8", "replace"), "O": co["generated"].decode("utf-8", "replace")}
        base = sum(agree) / len(agree)
        shares = {h: {p: sum(stay[(h, p)]) / len(stay[(h, p)]) for p in self.points} for h in ("O", "S")}
        self.save("align", {"prompts": len(agree), "skipped_no_last_row": skipped, "S_equals_O": base,
                            "stay_O_with_S_rows": shares["O"], "stay_S_with_O_rows": shares["S"],
                            "rows_matched_share": {"O": sum(match["O"]) / len(match["O"]), "S": sum(match["S"]) / len(match["S"])},
                            "pass": all(v >= base for h in shares for v in shares[h].values()), "outputs": base_rows,
                            "rule": "every stay share at least the share where S and O write the same answer"}, t0)

    # -------------------------------------------------------------------- filter
    def filter(self, models) -> None:
        for x in models:
            t0 = time.time()
            self.cap[x] = {pid: self.capture(x, pid, self.longer[pid]) for pid in self.prompts}
            self.rate[x] = (time.time() - t0) / len(self.prompts)
            self.sites[x], self.why[x] = {}, {}
            for pr in self.pairs:
                cb, cs = self.cap[x][pr["base"]], self.cap[x][pr["source"]]
                gb, gs = self.gold[pr["base"]], self.gold[pr["source"]]
                if cb["generated"][:len(gb)] != gb or cs["generated"][:len(gs)] != gs:
                    self.why[x][pr["id"]] = "wrong"
                    continue
                st, why = sites(self.prompts[pr["base"]]["geom"], self.prompts[pr["source"]]["geom"], pr["w1"], pr["w2"], cb["spans"],
                                cs["spans"], pr["id"])
                self.sites[x][pr["id"]] = st
                self.why[x][pr["id"]] = why or "kept"
            by = {t: {} for t in sorted({p["task"] for p in self.pairs})}
            for pr in self.pairs:
                by[pr["task"]][self.why[x][pr["id"]]] = by[pr["task"]].get(self.why[x][pr["id"]], 0) + 1
            self.save(f"filter_{x}", {"pairs": len(self.pairs), "kept": sum(1 for v in self.sites[x].values() if v), "by_task": by,
                                      "seconds_per_decode": round(self.rate[x], 4)}, t0)

    def plan(self) -> None:
        """Decodes per part with the kept pairs, and minutes at the rates the filter measured."""
        P, S = len(self.points), len(SITES)
        n1 = {x: len(self.take([x], "test", self.a.n1)) for x in ("F", "S+P0", "O+P0")}
        n2 = {x: len(self.take([x], "test", self.a.n2)) for x in ("F", "S+P0")}
        n3 = {f"{d}>{h}": len(self.take([d, h], "test", self.a.n3)) for d, h in DIRECTIONS}
        count = {"part1": {x: n1[x] * (1 + S * P) for x in n1}, "part2": {x: n2[x] * len(self.a.ks) * (1 + self.a.n_random) for x in n2},
                 "part3": {k: n3[k] * S * P for k in n3}, "part4": {k: n3[k] * len(self.a.k_between) * 2 for k in n3}}
        host = lambda k: k.split(">")[-1]     # noqa: E731
        minutes = sum(v * self.rate[host(k)] for part in count.values() for k, v in part.items()) / 60
        self.save("plan", {"pairs": {"part1": n1, "part2": n2, "part3_4": n3}, "decodes": count, "minutes": round(minutes, 1),
                           "seconds_per_decode": {k: round(v, 4) for k, v in self.rate.items()}}, time.time())

    # -------------------------------------------------------------------- part 1
    def part1_known(self, x: str) -> None:
        t0 = time.time()
        runs = {"identity": [], "operand_input": []}
        prs = self.take([x], "test", self.a.n1)
        for pr in prs:
            st, base, src = self.sites[x][pr["id"]], self.cap[x][pr["base"]]["vec"], self.cap[x][pr["source"]]["vec"]
            every = sorted({r for s in SITES for r in st[s]})
            runs["identity"].append(self.trial("part1", x, None, pr, "identity", "all",
                                               {p: {r: (base[p][r], None) for r in every} for p in self.points}))
            runs["operand_input"].append(self.trial("part1", x, None, pr, "operand", "input", {"input": {r: (src["input"][r], None) for r in st["operand"]}}))
        t = {k: tally(v) for k, v in runs.items()}
        ok = bool(prs) and t["identity"]["stay"] >= self.a.stop_share and t["operand_input"]["follow"] >= self.a.stop_share
        self.save(f"part1_{x}_known", {**t, "stop_share": self.a.stop_share, "pass": ok}, t0)
        if not ok:
            self.out.m["status"] = f"stopped: the known answers of part 1 on {x} hold below {self.a.stop_share}"
            self.out.save("stopped", {}, time.time())
            raise RuntimeError(self.out.m["status"])

    def part1(self, x: str) -> None:
        t0 = time.time()
        known = self.tables[f"part1_{x}_known"]["operand_input"]
        table = {s: {} for s in SITES}
        for s in SITES:
            for p in self.points:
                if (s, p) == ("operand", "input"):
                    table[s][p] = known
                    continue
                runs = []
                for pr in self.take([x], "test", self.a.n1):
                    st, src = self.sites[x][pr["id"]], self.cap[x][pr["source"]]["vec"]
                    runs.append(self.trial("part1", x, None, pr, s, p, {p: {r: (src[p][r], None) for r in st[s]}}))
                table[s][p] = tally(runs)
        self.save(f"part1_{x}", table, t0)

    # -------------------------------------------------------------------- part 2
    def part2(self, x: str) -> None:
        import torch
        t0 = time.time()
        t1 = self.tables[f"part1_{x}"]
        site, point = max(((s, p) for s in SITES for p in self.points if p != "input"),
                          key=lambda sp: (t1[sp[0]][sp[1]]["follow"] or 0.0, self.points.index(sp[1])))
        diffs, fit_pairs = [], 0
        for pr in self.pairs:
            st = self.sites[x].get(pr["id"])
            if st and self.half[pr["dev"]] == "fit":
                fit_pairs += 1
                diffs += [self.cap[x][pr["source"]]["vec"][point][r] - self.cap[x][pr["base"]]["vec"][point][r] for r in st[site]]
        D = torch.stack(diffs)
        _, sv, vh = torch.linalg.svd(D, full_matrices=False)
        energy = (sv ** 2).cumsum(0) / (sv ** 2).sum()
        self.subspace[x] = (site, point, vh)
        table = {}
        for k in self.a.ks:
            if k > vh.shape[0]:
                table[str(k)] = {"note": f"{vh.shape[0]} fit rows, fewer than k"}
                continue
            bases = [("pca", vh[:k])] + [(f"random{j}", random_basis(k, D.shape[1], f"{x}:{k}:{j}")) for j in range(self.a.n_random)]
            table[str(k)] = {}
            for name, b in bases:
                runs = []
                for pr in self.take([x], "test", self.a.n2):
                    st, src = self.sites[x][pr["id"]], self.cap[x][pr["source"]]["vec"]
                    runs.append(self.trial("part2", x, None, pr, site, point, {point: {r: (src[point][r], b) for r in st[site]}}, k, name))
                table[str(k)][name] = tally(runs)
        self.save(f"part2_{x}", {"site": site, "point": point, "part1_follow": t1[site][point]["follow"], "fit_pairs": fit_pairs,
                                 "fit_rows": len(diffs), "energy": {str(k): float(energy[k - 1]) for k in self.a.ks if k <= len(energy)},
                                 "k": table}, t0)

    # -------------------------------------------------------------------- parts 3 and 4
    def donor_rows(self, donor: str, host: str, pr: dict, rows: list):
        """Each host base row's donor row on the source prompt: the donor's row with the byte span of the host's source row of the same
        index (`sites`). None when one has no donor row with that span."""
        where = {tuple(s): i for i, s in enumerate(self.cap[donor][pr["source"]]["spans"])}
        hs = self.cap[host][pr["source"]]["spans"]
        m = {r: where.get(tuple(hs[r])) for r in rows}
        return None if None in m.values() else m

    def part3(self, donor: str, host: str) -> None:
        t0 = time.time()
        prs = self.take([donor, host], "test", self.a.n3)
        table, unmatched, same = {s: {p: [] for p in self.points} for s in SITES}, {s: 0 for s in SITES}, {"all": [], "line": []}
        for pr in prs:
            hs, ds = self.cap[host][pr["source"]]["spans"], {tuple(s) for s in self.cap[donor][pr["source"]]["spans"]}
            line = self.prompts[pr["source"]]["geom"]["line"]
            same["all"].append(sum(tuple(s) in ds for s in hs) / len(hs))
            same["line"].append(sum(tuple(s) in ds for s in hs if s[0] >= line) / sum(s[0] >= line for s in hs))
            st, dvec = self.sites[host][pr["id"]], self.cap[donor][pr["source"]]["vec"]
            for s in SITES:
                m = self.donor_rows(donor, host, pr, st[s])
                if m is None:
                    unmatched[s] += 1
                    continue
                for p in self.points:
                    table[s][p].append(self.trial("part3", host, donor, pr, s, p, {p: {r: (dvec[p][d], None) for r, d in m.items()}}))
        ceiling = self.tables[f"part1_{host}"]
        self.save(f"part3_{donor}>{host}", {"pairs": len(prs), "unmatched_by_site": unmatched,
                                             "same_span_share": {k: (sum(v) / len(v) if v else None) for k, v in same.items()},
                                             "table": {s: {p: {**tally(table[s][p]), "host_part1_follow": ceiling[s][p]["follow"]} for p in self.points}
                                                       for s in SITES}}, t0)

    def part4(self, donor: str, host: str) -> None:
        t0 = time.time()
        site, point, vh = self.subspace[donor]
        prs, table, unmatched = self.take([donor, host], "test", self.a.n3), {}, 0
        for k in self.a.k_between:
            if k > vh.shape[0]:
                table[str(k)] = {"note": f"{vh.shape[0]} fit rows in the donor, fewer than k"}
                continue
            table[str(k)] = {}
            for name, b in (("donor_pca", vh[:k]), ("random", random_basis(k, vh.shape[1], f"between:{donor}>{host}:{k}"))):
                runs = []
                for pr in prs:
                    m = self.donor_rows(donor, host, pr, self.sites[host][pr["id"]][site])
                    if m is None:
                        unmatched += 1
                        continue
                    dvec = self.cap[donor][pr["source"]]["vec"]
                    runs.append(self.trial("part4", host, donor, pr, site, point, {point: {r: (dvec[point][d], b) for r, d in m.items()}}, k, name))
                table[str(k)][name] = tally(runs)
        within = self.tables.get(f"part2_{host}", {}).get("k", {})
        self.save(f"part4_{donor}>{host}", {"site": site, "point": point, "pairs": len(prs), "unmatched_runs": unmatched, "k": table,
                                             "host_own_subspace": {str(k): within.get(str(k)) for k in self.a.k_between}}, t0)


def fmt(x) -> str:
    return "  - " if x is None else f"{x:.2f}"


def summary(job: Job) -> list:
    """The printed summary: one line per table row, follow shares."""
    lines = []
    t = job.tables.get("align")
    if t:
        lines.append(f"align: S writes O's answer on {fmt(t['S_equals_O'])}; stays, O with S's rows "
                     f"{[fmt(v) for v in t['stay_O_with_S_rows'].values()]}, S with O's rows {[fmt(v) for v in t['stay_S_with_O_rows'].values()]}; "
                     f"pass {t['pass']}")
    for x in ("F", "S+P0", "O+P0"):
        t = job.tables.get(f"part1_{x}")
        if t:
            lines.append(f"part1 {x}, follow by point {job.points}, n {t['last'][job.points[-1]]['n']}:")
            lines += [f"  {s:8s} " + " ".join(fmt(t[s][p]["follow"]) for p in job.points) for s in SITES]
    for x in ("F", "S+P0"):
        t = job.tables.get(f"part2_{x}")
        if t:
            lines.append(f"part2 {x} at {t['site']} {t['point']}, follow by k, pca then random:")
            lines += [f"  k {k}: " + " ".join(fmt(v[b]["follow"]) for b in v) for k, v in t["k"].items() if "pca" in v]
    for d, h in DIRECTIONS:
        t = job.tables.get(f"part3_{d}>{h}")
        if t:
            lines.append(f"part3 {d} into {h}, follow, the host's own part-1 share in brackets, same-span share {t['same_span_share']}:")
            lines += [f"  {s:8s} " + " ".join(f"{fmt(c['follow'])}({fmt(c['host_part1_follow'])})" for c in (t["table"][s][p] for p in job.points))
                      for s in SITES]
        t = job.tables.get(f"part4_{d}>{h}")
        if t:
            lines.append(f"part4 {d} into {h} at {t['site']} {t['point']}: " + "; ".join(
                f"k {k} donor {fmt(v['donor_pca']['follow'])} random {fmt(v['random']['follow'])}" for k, v in t["k"].items() if "random" in v))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/pointer")
    ap.add_argument("--dev", required=True, help="the dev items, an S3 URI or a local path")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, written for S (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--sentences", type=int, default=60, help="sentences per task; two pairs each")
    ap.add_argument("--points", default=POINTS, help='"input" first, then body layers whose output is a point; "all" for all 17')
    ap.add_argument("--n1", type=int, default=8, help="part 1 pairs per task and model")
    ap.add_argument("--n2", type=int, default=5, help="part 2 test pairs per task and model")
    ap.add_argument("--n3", type=int, default=5, help="parts 3 and 4 pairs per task and direction")
    ap.add_argument("--n-align", type=int, default=7, help="prompts per task of the row-alignment check")
    ap.add_argument("--ks", default="1,2,4,8,16,32")
    ap.add_argument("--k-between", default="8,32")
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--stop-share", type=float, default=0.95)
    a = ap.parse_args()
    a.ks, a.k_between = [int(k) for k in a.ks.split(",")], [int(k) for k in a.k_between.split(",")]
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.aws_pg.jobs.bytegraft_look2 import Out, check_body, fetch_patch, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "pointer")
    out.m["job"] = "pointer"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    I, M = lib.core.items, lib.core.models
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    dev = I.load_set(work / "dev.jsonl")

    t0 = time.time()
    tasks = a.tasks.split(",")
    assert set(tasks) <= set(TASKS), tasks
    prompts, pairs, counts = build_pairs(I, dev, tasks, a.sentences, *I.moses())
    (out.path / "pairs.json").write_text(json.dumps({"prompts": prompts, "pairs": pairs}, indent=1))
    out.save("pairs", {"dev": a.dev, "by_task": counts, "pairs": len(pairs), "prompts": len(prompts),
                       "w1_first": sum(p["w1_first"] for p in pairs), "length_differs": sum(len(p["w1"]) != len(p["w2"]) for p in pairs)}, t0)

    t0 = time.time()
    f, s, o = lib.model("F"), lib.model("S"), lib.model("O")
    tok = lib.tokenizer(f)
    otok = M.tokenizer_for("token_1b", o)
    p0 = fetch_patch(a.p0, work / "p0", M)
    s_state, o_state = lib.state("S"), lib.state("O")
    n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
    assert check_body(o_state, p0, M) == n_p0
    sp = M.load("stage1_1b", device=lib.cfg["device"])
    M.load_state(sp, M.apply(s_state, p0))
    job = Job(a, out, lib, prompts, pairs)
    job.handles = {"F": (f, "bolmo", tok), "S+P0": (sp, "bolmo", tok), "S": (s, "bolmo", tok), "O": (o, "token", otok)}
    out.save("models", {"p0": a.p0, "p0_N": n_p0, "S+P0_root": M.state_root(M.state_of(sp))}, t0)

    job.align()
    M.load_state(o, M.apply(o_state, p0))           # O holds O + P0 from here on
    job.handles["O+P0"] = job.handles.pop("O")
    del job.handles["S"]
    job.filter(("F", "S+P0", "O+P0"))
    job.plan()
    for x in ("F", "S+P0", "O+P0"):
        job.part1_known(x)
    for x in ("F", "S+P0", "O+P0"):
        job.part1(x)
    for x in ("F", "S+P0"):
        job.part2(x)
    for d, h in DIRECTIONS:
        job.part3(d, h)
    for d, h in DIRECTIONS:
        job.part4(d, h)
    lines = summary(job)
    out.m["status"] = "ok"
    out.save("summary", {"lines": lines}, time.time())
    (out.path / "pointer.json").write_text(json.dumps({"metrics": out.m, "pairs": pairs,
                                                       "kept": {x: job.why[x] for x in job.why}, "sites": job.sites, "runs": job.runs}))
    print("\n".join(lines), flush=True)
    print("BYTEGRAFT_POINTER_OK", flush=True)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
