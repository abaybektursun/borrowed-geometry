"""BYTEGRAFT `chain_1`: the text route for the four character edits at 1B (research pass 9, section A). Plain decodes only: no hooks, no
donors, no joins.

Items: the character-edit items among join_3's 480 (40 each of ins_char, del_char, sub_char, swap_char), in join_3's order. Per model X in
{F, O (main)}, conditions:
- `direct`: join_3's stored rows for X (known answer 1 re-decodes 5 per task and requires them).
- `s1`: the bank's `spell` prompt for the item's word; gold the true spelling (" t h e").
- `s2_oracle`: the bank's word-edit prompt of the matching kind (ins_word, del_word, sub_word, swap_word) whose "sentence" is the true
  spelling and whose operands are the item's named letters; gold the bank's word-edit function (`word_label`) on that letter sequence.
  Its four shots are the same task's format on the letter sequences of the first four dev items of the matching char task (their words
  and named letters), golds by `word_label`.
- `s3_oracle`: the bank's `spell_inverse` prompt on the true edited letter sequence; gold the char item's gold.
- `chain`: s1 by X, then s2 by X on X's own s1 answer, then s3 by X on X's own s2 answer (`chain_s2` is the middle stage), scored against
  the char item's gold.

A letter sequence is the word's letters joined by single spaces ("t h e"), the string the spell answer and the word-edit sentence slot both
hold between their quote paddings (`" t h e "`), so no conversion is needed. A stage's answer passes to the next prompt as the text before
its first double quote (all of it when none was written, `answer_of`), with one leading and one trailing space removed (the paddings) and
nothing else changed: no repair. Each decode is bounded by its stage gold as every condition is (the strict gold plus 8): s1 and s2 by the
true spelling and the true edited sequence, s3 by the char item's gold. F decodes with `bytegraft_score.decode_strict` (Bolmo's custom
`generate`), O with `token_decode` on the strict item (gold plus its closing ` "`), as join_3 decoded both.

Known answers (each stops the job): 1, direct re-decodes reproduce join_3's stored F and O rows (5 per task, text and strict flag); 2, the
prompt builder reproduces the bank's stored dev prompts byte for byte (10 dev items each of spell, spell_inverse and del_word); 3, for all
160 items, `word_label` on the true spelling, letters re-joined, gives the char item's gold (each failing item printed); 4, each s2 shot's
gold, re-joined, equals its dev item's stored char gold.

Sentences (frozen; four tasks, 160 items, strict, lenient beside, mean of task means, paired intervals), per model: "the chain is above the
direct route" when (chain − direct) has its interval above 0, else "the chain is not above the direct route"; "the three procedures compose
at 1B" when also chain is at least 0.40, "partly" when the chain is above direct but under 0.40; the weakest stage by oracle-input accuracy
(s1, s2_oracle, s3_oracle); for the chain's wrong items, the stage at which the first error enters; per task and condition the right counts;
the chain's wrong answers equal to the unedited word.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np
import torch

from infra.aws_pg.jobs import bytegraft_jeopardy as Q
from infra.aws_pg.jobs.bytegraft_join import join2_items, strictify, summarize, task_draws
from infra.pg import bytegraft_items as I

CHAR_TASKS = ("ins_char", "del_char", "sub_char", "swap_char")
WORD_OF = {"ins_char": "ins_word", "del_char": "del_word", "sub_char": "sub_word", "swap_char": "swap_word"}
SHOTS = 4                       # the bank's four example lines per task
DIRECT_PER_TASK = 5             # known answer 1: 20 items per model
FORMAT_ITEMS, FORMAT_TASKS = 10, ("spell", "spell_inverse", "del_word")
COMPOSE_LINE = 0.40
MODELS = ("F", "O")
CONDS = ("direct", "s1", "s2_oracle", "s3_oracle", "chain_s2", "chain")
ORACLE = ("s1", "s2_oracle", "s3_oracle")
START_MIN = 6.0                 # start, weight sync and loading, as the join runs measured with two models fewer
ABOVE, NOT_ABOVE = "the chain is above the direct route", "the chain is not above the direct route"
COMPOSE, PARTLY = "the three procedures compose at 1B", "partly"


# ------------------------------------------------------------------------------------------------ prompts and golds
def operands(x: dict) -> list:
    """The item's inputs, read back from its last line by its task's question form (the bank writes them with `template`)."""
    q = I.PUBLISHED[x["task"]][-1]
    line = x["context"][x["context"].rfind("\n") + 1:-len(I.ANSWER_MARK)]
    parts, rest = [], line
    pieces = q.split("{}")
    assert rest.startswith(pieces[0]), (x["id"], line)
    rest = rest[len(pieces[0]):]
    for k, piece in enumerate(pieces[1:]):
        cut = rest.index(piece) if k < len(pieces) - 2 else len(rest) - len(piece)
        assert rest[cut:cut + len(piece)] == piece, (x["id"], line)
        parts.append(rest[:cut])
        rest = rest[cut + len(piece):]
    assert not rest and parts[-1] == x["word_or_sentence"], (x["id"], line, parts)
    return parts


def letters(word: str) -> str:
    return " ".join(word)


def build(task: str, inputs: list, shots=None) -> str:
    """The bank's prompt (`olmes_query(template(task).format(*inputs))`) with `shots`, a list of (inputs, answer), in place of the four
    published example lines when given. The inputs go in after the transform, so a model's answer passes as is."""
    instruction, *lines, question = I.PUBLISHED[task]
    if shots is not None:
        lines = [f'{n}. {question.format(*inp)} Answer: " {ans} "' for n, (inp, ans) in enumerate(shots, 1)]
    assert len(lines) == SHOTS
    marks = [f"\x00{k}\x00" for k in range(len(inputs))]
    ctx = I.olmes_query(I.INDENT.join([instruction, "", *lines, "", "Question: " + question.format(*marks)]))
    for m, v in zip(marks, inputs):
        ctx = ctx.replace(m, v)
    return ctx


def edited(x: dict, seq: str, mt, md) -> str:
    """The bank's word-edit function of the item's kind on a letter sequence, with the item's named letters."""
    return I.word_label(WORD_OF[x["task"]], operands(x)[:-1] + [seq], mt, md)


def passed(generated: str) -> str:
    """A stage's answer as the next prompt gets it: the text before the first double quote, one padding space off each end."""
    a = Q.answer_of(generated)
    a = a[1:] if a.startswith(" ") else a
    return a[:-1] if a.endswith(" ") else a


def stage(x: dict, name: str, context: str, gold: str) -> dict:
    return {"id": f"{x['id']}:{name}", "task": x["task"], "word_or_sentence": x["word_or_sentence"], "word_rank": x["word_rank"],
            "stratum": x["stratum"], "context": context, "gold": gold}


def shots_of(dev: list, mt, md) -> dict:
    """Per char task: the first SHOTS dev items of that task, as (inputs of the word task on the letter sequence, `word_label`'s answer),
    and whether each answer re-joined equals the dev item's stored gold (known answer 4)."""
    out, ok = {}, {}
    for t in CHAR_TASKS:
        xs = [x for x in dev if x["task"] == t][:SHOTS]
        assert len(xs) == SHOTS, t
        out[t] = [(operands(x)[:-1] + [letters(x["word_or_sentence"])], edited(x, letters(x["word_or_sentence"]), mt, md)) for x in xs]
        ok[t] = [" " + ans.replace(" ", "") == x["gold"] for x, (_, ans) in zip(xs, out[t])]
    return out, ok, {t: [x["word_or_sentence"] for x in dev if x["task"] == t][:SHOTS] for t in CHAR_TASKS}


# ------------------------------------------------------------------------------------------------ decoding and scoring
def decode(Z, name: str, model, tok, x: dict) -> dict:
    """One plain greedy decode under the strict rule: F with `decode_strict`, O with `token_decode` on the strict item."""
    r = Z.token_decode(model, tok, strictify(x, Z)) if name == "O" else Z.decode_strict(model, tok, x)
    g = bytes(r["generated"]).decode("latin-1")
    return {"generated": g, "correct": bool(r["correct"]), "stop": r["stop"], "lenient": Q.answer_of(g).strip() == x["gold"].strip()}


def first_error(r: dict) -> str:
    """The stage at which a chain's first error enters: s1 when its spelling is wrong (strict), else s2 when its edited sequence is,
    else s3."""
    return "s1" if not r["s1"]["correct"] else "s2" if not r["chain_s2"]["correct"] else "s3"


def sentences(d_chain_direct: dict, chain: dict) -> str:
    """(chain − direct)'s interval and chain's mean of task means, strict."""
    if d_chain_direct["lo"] <= 0:
        return NOT_ABOVE
    return f"{ABOVE}; " + (COMPOSE if chain["mean"] >= COMPOSE_LINE else PARTLY)


def results(items: list, recs: dict) -> dict:
    """Per model: accuracy of every condition (strict and lenient), chain − direct, the sentences, the weakest oracle stage, the first
    error stage of the chain's wrong items, right counts per task, and the chain's wrong answers equal to the unedited word."""
    dr, out = task_draws(items), {}
    flag = lambda m, c, rule: np.asarray([recs[m][x["id"]][c]["correct" if rule == "strict" else "lenient"] for x in items], float)  # noqa: E731
    for m in recs:
        acc = {c: {rule: summarize(dr, flag(m, c, rule), CHAR_TASKS) for rule in ("strict", "lenient")} for c in CONDS}
        diff = {rule: summarize(dr, flag(m, "chain", rule) - flag(m, "direct", rule), CHAR_TASKS) for rule in ("strict", "lenient")}
        wrong = [x for x in items if not recs[m][x["id"]]["chain"]["correct"]]
        out[m] = {"accuracy": acc, "chain_minus_direct": diff,
                  "sentence": sentences(diff["strict"]["mean"], acc["chain"]["strict"]["mean"]),
                  "sentence_lenient": sentences(diff["lenient"]["mean"], acc["chain"]["lenient"]["mean"]),
                  "weakest_stage": min(ORACLE, key=lambda c: acc[c]["strict"]["mean"]["mean"]),
                  "first_error": {t: dict(collections.Counter(first_error(recs[m][x["id"]]) for x in wrong if x["task"] == t)) for t in CHAR_TASKS},
                  "right": {c: {t: int(sum(recs[m][x["id"]][c]["correct"] for x in items if x["task"] == t)) for t in CHAR_TASKS} for c in CONDS},
                  "chain_reverts_to_word": {t: int(sum(Q.answer_of(recs[m][x["id"]]["chain"]["generated"]).strip() == x["word_or_sentence"]
                                                       for x in wrong if x["task"] == t)) for t in CHAR_TASKS},
                  "chain_wrong": {t: sum(x["task"] == t for x in wrong) for t in CHAR_TASKS}}
    return out


def samples(items: list, recs: dict, m: str) -> list:
    """One chain scored right and one scored wrong, with every stage's prompt line, answer and gold (CLAUDE.md: a number with samples)."""
    out = []
    for want in (True, False):
        x = next((x for x in items if recs[m][x["id"]]["chain"]["correct"] == want), None)
        if x is not None:
            r = recs[m][x["id"]]
            out.append({"id": x["id"], "right": want, **{c: {k: r[c][k] for k in ("question", "generated", "gold", "correct")} for c in CONDS if c != "direct"},
                        "direct": r["direct"]["generated"]})
    return out


# ------------------------------------------------------------------------------------------------ the job
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/chain")
    ap.add_argument("--core", default="real")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--published", required=True)
    ap.add_argument("--items-from", required=True, help="join_3's decodes.jsonl (its items and stored F and O rows)")
    ap.add_argument("--ids-from", required=True, help="join_3's metrics.json (its item ids, asserted)")
    ap.add_argument("--per-task", type=int, default=40)
    ap.add_argument("--max-minutes", type=float, required=True)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    from infra.aws_pg.jobs.bytegraft_look2 import Out, read_bytes
    from infra.pg import bytegraft_lib as lib
    out = Out(pathlib.Path(a.out), "chain")
    out.m["job"] = "chain_1"
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": "cuda" if a.core == "real" else "cpu"}))
    lib.boot(str(work / "lib.json"))
    Z, M = lib.core.score, lib.core.models
    (work / "dev.jsonl").write_bytes(read_bytes(a.dev))
    (work / "published.jsonl").write_bytes(read_bytes(a.published))
    dev = I.load_set(work / "dev.jsonl")
    published = {x["id"]: x for x in I.load_set(work / "published.jsonl")}
    rows3 = [json.loads(x) for x in read_bytes(a.items_from).decode().splitlines() if x.strip()]
    ids, stored = join2_items(rows3, published, a.per_task)
    assert ids == json.loads(read_bytes(a.ids_from))["steps"]["items"]["ids"], "the items are not join_3's"
    items = [published[i] for i in ids if published[i]["task"] in CHAR_TASKS]
    counts = collections.Counter(x["task"] for x in items)
    assert set(counts) == set(CHAR_TASKS) and len(set(counts.values())) == 1, counts
    mt, md = I.moses()
    gates, t0 = {}, time.time()

    def stop(why: str):
        out.m["status"] = "stopped: " + why
        out.save("summary", {"stopped": out.m["status"], "gates": gates}, time.time())
        raise RuntimeError(out.m["status"])

    # known answers 2 to 4: no model needed
    fmt = {}
    for t in FORMAT_TASKS:
        xs = [x for x in dev if x["task"] == t][:FORMAT_ITEMS]
        assert len(xs) == FORMAT_ITEMS, t
        inputs = lambda x: [x["word_or_sentence"]] if t == "spell" else [letters(x["word_or_sentence"])] if t == "spell_inverse" else operands(x)  # noqa: E731,B023
        fmt[t] = [x["id"] for x in xs if build(t, inputs(x)) != x["context"]]
    gates["2 the prompt builder reproduces the bank's stored dev prompts (spell, spell_inverse, del_word; 10 each)"] = not any(fmt.values())
    bad_edit = [{"id": x["id"], "operands": operands(x), "edited": edited(x, letters(x["word_or_sentence"]), mt, md), "gold": x["gold"]}
                for x in items if " " + edited(x, letters(x["word_or_sentence"]), mt, md).replace(" ", "") != x["gold"]]
    gates["3 word_label on the true spelling, re-joined, gives every char item's gold"] = not bad_edit
    shots, shot_ok, shot_words = shots_of(dev, mt, md)
    gates["4 each s2 shot's answer, re-joined, equals its dev item's stored gold"] = all(all(v) for v in shot_ok.values())
    overlap = sorted({w for v in shot_words.values() for w in v} & {x["word_or_sentence"] for x in items})
    out.save("known_answers_text", {"gates": dict(gates), "format_differ": fmt, "edit_differ": bad_edit, "shot_ok": shot_ok,
                                    "shot_words": shot_words, "shot_words_among_items": overlap,
                                    "shot_lines": {t: build(WORD_OF[t], shots[t][0][0], shots[t]).split("\n")[:SHOTS] for t in CHAR_TASKS}}, t0)
    if bad_edit:
        print(f"[chain edit gate] items whose gold the word-edit function does not give: {json.dumps(bad_edit)}", flush=True)
    if not all(gates.values()):
        stop("known answer " + next(k for k, v in gates.items() if not v).split()[0])
    assert not overlap, f"s2 shot words among the items: {overlap}"

    assert not (a.core == "real" and torch.backends.cuda.matmul.allow_tf32), "fp32: TF32 matmuls are on"
    t0 = time.time()
    f, o = lib.model("F"), lib.model("O")
    models = {"F": (f, lib.tokenizer(f)), "O": (o, M.tokenizer_for("token_1b", o))}
    dtypes = {k: sorted({str(q.dtype) for q in m.parameters()}) for k, (m, _) in models.items()}
    assert all(v == ["torch.float32"] for v in dtypes.values()), dtypes
    out.save("models", {"dtypes": dtypes}, t0)

    # known answer 1: direct re-decodes against join_3's stored rows; the measured seconds per decode for the plan
    t0, per, differ = time.time(), {}, {}
    by_t = collections.defaultdict(list)
    for x in items:
        by_t[x["task"]].append(x)
    ka = [x for t in CHAR_TASKS for x in by_t[t][:DIRECT_PER_TASK]]
    for m, (model, tok) in models.items():
        s0 = time.time()
        mine = {x["id"]: decode(Z, m, model, tok, x) for x in ka}
        per[m] = (time.time() - s0) / len(ka)
        differ[m] = [{"id": x["id"], "mine": mine[x["id"]]["generated"], "stored": stored[(x["id"], m)]["generated"]} for x in ka
                     if (mine[x["id"]]["generated"], mine[x["id"]]["correct"]) != (stored[(x["id"], m)]["generated"], stored[(x["id"], m)]["correct"])]
        gates[f"1 {m}'s direct re-decodes reproduce join_3's stored rows (5 per task)"] = not differ[m]
    out.save("known_answers", {"gates": dict(gates), "differ": differ, "seconds_per_decode": per}, t0)
    if not all(gates.values()):
        stop("known answer 1")

    # the plan: five decodes per item per model, each scaled from the measured direct decode by its gold's length
    gold_len = lambda xs: float(np.mean([len(x["gold"]) + 2 for x in xs]))        # noqa: E731
    base = gold_len(ka)
    spelled = [len(letters(x["word_or_sentence"])) + 3 for x in items]
    stage_bytes = 2 * float(np.mean(spelled)) + float(np.mean(spelled)) + 2 * gold_len(items)      # s1, s2 (twice) and s3 (twice)
    minutes = {m: len(items) * per[m] * stage_bytes / base / 60 for m in models}
    plan = {"items": len(items), "decodes_per_model": 5 * len(items) + len(ka), "seconds_per_direct_decode": per,
            "minutes_by_model": minutes, "minutes_left": sum(minutes.values()), "minutes_with_start": START_MIN + sum(minutes.values()),
            "max_minutes": a.max_minutes}
    out.save("plan", plan, time.time())
    if plan["minutes_with_start"] > a.max_minutes:
        stop(f"the plan's {plan['minutes_with_start']:.1f} minutes exceed --max-minutes {a.max_minutes}")

    # the decodes, per item, written as they come
    t0, recs = time.time(), {m: {} for m in models}
    for n, x in enumerate(items):
        word, seq_true = x["word_or_sentence"], letters(x["word_or_sentence"])
        e_true = edited(x, seq_true, mt, md)
        rows = []
        for m, (model, tok) in models.items():
            st = {"s1": stage(x, "s1", build("spell", [word]), " " + seq_true),
                  "s2_oracle": stage(x, "s2_oracle", build(WORD_OF[x["task"]], operands(x)[:-1] + [seq_true], shots[x["task"]]), " " + e_true),
                  "s3_oracle": stage(x, "s3_oracle", build("spell_inverse", [e_true]), x["gold"])}
            r = {c: {**decode(Z, m, model, tok, s), "question": s["context"].rsplit("\n", 1)[1], "gold": s["gold"]} for c, s in st.items()}
            s2 = stage(x, "chain_s2", build(WORD_OF[x["task"]], operands(x)[:-1] + [passed(r["s1"]["generated"])], shots[x["task"]]), " " + e_true)
            r["chain_s2"] = {**decode(Z, m, model, tok, s2), "question": s2["context"].rsplit("\n", 1)[1], "gold": s2["gold"]}
            s3 = stage(x, "chain", build("spell_inverse", [passed(r["chain_s2"]["generated"])]), x["gold"])
            r["chain"] = {**decode(Z, m, model, tok, s3), "question": s3["context"].rsplit("\n", 1)[1], "gold": s3["gold"]}
            d = stored[(x["id"], m)]
            r["direct"] = {"generated": d["generated"], "correct": bool(d["correct"]), "lenient": Q.answer_of(d["generated"]).strip() == x["gold"].strip(),
                           "question": x["context"].rsplit("\n", 1)[1], "gold": x["gold"]}
            recs[m][x["id"]] = r
            rows += [{"id": x["id"], "task": x["task"], "model": m, "condition": c, **r[c]} for c in CONDS]
        with (out.path / "decodes.jsonl").open("a") as fh:
            fh.write("".join(json.dumps(z) + "\n" for z in rows))
        out.save("progress", {"items_done": n + 1, "of": len(items)}, t0)

    res = results(items, recs)
    for m, v in res.items():
        acc, d = v["accuracy"], v["chain_minus_direct"]
        pr = lambda c: f"{c} strict {acc[c]['strict']['mean']['mean']:.3f} lenient {acc[c]['lenient']['mean']['mean']:.3f}"  # noqa: E731,B023
        print(f"[chain {m}] {v['sentence']} (chain − direct: strict {json.dumps(d['strict']['mean'])}, lenient {json.dumps(d['lenient']['mean'])}; "
              f"{'; '.join(pr(c) for c in CONDS)}; weakest stage {v['weakest_stage']}; lenient rule: {v['sentence_lenient']})", flush=True)
        print(f"[chain {m} per task] right {json.dumps(v['right'])}; chain wrong {json.dumps(v['chain_wrong'])}, first error "
              f"{json.dumps(v['first_error'])}, reverts to the word {json.dumps(v['chain_reverts_to_word'])}", flush=True)
    out.save("results", {"chain": res, "samples": {m: samples(items, recs, m) for m in models},
                         "letter_sequence": "the word's letters joined by single spaces, between the quote paddings of both formats",
                         "passing": "the text before the first double quote, one padding space off each end, nothing else changed"}, time.time())
    out.m["status"] = "ok"
    out.save("summary", {"sentences": {m: v["sentence"] for m, v in res.items()}, "gates": gates}, time.time())
    print("BYTEGRAFT_CHAIN_OK", flush=True)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":   # as bytegraft_join: re-exec in the baked venv
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
