"""BYTEGRAFT `rand_1`: spelling and character edits on real words and on random consonant strings of the same length, by S, S + P0, F
(`decode`) and O (`token_decode`). Dev items; no check file is read; no training, no LLM. Reviewed in `review_2026-11-10_connector.md`.

The step's three lines (MISSION.md). Conventional version: a benchmark evaluation. Doing it: yes, once, because it defines the
comparison the first connector must beat (`bytegraft_connector`) and tells whether the ability exists anywhere in the three models.
Intention: learn whether spelling and character edits hold up on strings no table of known words can hold. The surprise is F spelling
random strings as well as real words: then the letters reach the answer by a path the probe did not see, and the connector's target
changes. Two things bound that reading. F's training mix holds CUTE's seven random-string tasks, about 150,000 items each
(RESEARCH_bolmo.md, "Bolmo's training templates"), so random consonant strings are a trained class for F, not an unseen one. And a
consonant string splits into short patches (CUTE: 1.6 characters per token against 5.4 for words), so many of its letters end a patch,
where pooling keeps them. Each Bolmo row stores `source_ends`, the source-relative offsets of the patch ends inside the string, and
spell's per-letter accuracy is split by whether the letter ends a patch, so the two paths can be told apart letter by letter.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_rand --type g6e.2xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/rand/rand_1 --args " --out /work/out \\
      --bank s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1 \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ \\
      --known F=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet \\
      --known S=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet \\
      --known S+P0=s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet \\
      --known O=s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet"

Items (`build_items`). Per task, every dev item ("word"), and beside it an item on a random consonant string of the same length
("rand"), drawn by the item builder's own rule (`draw_rand`: `rng.sample(CONSONANTS, length)`, distinct letters) and built by its own
functions (`char_inputs`, `char_label`, `make_item`), so prompt, few-shot block and format are the same. A string is drawn once per dev
word and serves every task, as dev's word does; strings in train_rand_words.txt (F's training strings) or among the dev words are drawn
again. contains_char's twin keeps the dev item's answer: its letter is drawn from the string when the dev gold is Yes, from outside it
when No. The scorer folder's rand_round.jsonl holds 71 or 72 random items per task, by the same rule, at lengths from the test
histogram: not matched to dev, so not used. Random strings hold no vowel and no repeated letter; contains_char's "No" items often ask
about a vowel. Tasks: spell, spell_inverse, del_char, contains_char; ins_char, sub_char and swap_char cost decodes (`--tasks` adds them).

The known answer gates each model (`known_check`). The stored rows are read before any model loads, and every `--known` key must be a
model the job runs. Per Bolmo model the dev word items are decoded first and compared item by item with the stored `decode` rows of the
same items (F and S: `explore_pre_3/out/F_dev`, `S_dev`, F on spell 83.0; S + P0: the P0 commit's replay rows). For O, a fixed slice of
O_SLICE published items is decoded first and compared with the stored `token_decode` rows of `look2 --part otransfer`. Prompt and gold
bytes must be equal on every item, else the item set is wrong and the job stops. The stored rows were decoded in float32, as this job
decodes (`bytegraft_scorer.score_state` and look2 load with `bytegraft_models.load`'s default; S's and F's config.json are equal, so F's
state in S's object, as F_dev was read, is F), so the line is KNOWN_LINE, a share of the items with a different `correct` (not 0: the
determinism of the mLSTM kernels on the GPU is not known). Every differing item is banked with both outputs and both gold
probabilities. Above the line the model's status is known_failed, its remaining decodes (Bolmo: the random strings; O: all) are
skipped, the other models finish, and the job exits non-zero at the end.

Models are loaded one at a time: S, then S + P0 in the same object, then F, then O. Output: metrics.json (per model, task and
condition: accuracy with a bootstrap interval over items, the paired difference word − rand, the first-wrong-byte histogram, for spell
the per-letter-position accuracy, the first wrong letter and the accuracy of letters that end a patch against those inside one,
contains_char's adjusted score, one right and one wrong sample with gold probabilities; the known answers), rows.jsonl (every decode;
generated and gold in latin-1, one character per byte), items.jsonl, table.txt.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import pathlib
import random
import re
import sys
import time

import numpy as np

SEED = 20261105
TASKS = ("spell", "spell_inverse", "del_char", "contains_char")
MODELS = ("S", "S+P0", "F", "O")
KEYS = {"S": "stage1_1b", "S+P0": "stage1_1b", "F": "final_1b", "O": "token_1b"}
CONDITIONS = ("word", "rand")
KNOWN_LINE = 0.02          # at most this share of the known items may differ in `correct` (same precision as the stored rows)
O_SLICE = 50               # published items in O's known answer
DRAWS = 10_000


# ------------------------------------------------------------------------------------------------ items
def rand_string(word: str, exclude: set, I) -> str:
    """A random consonant string of the word's length by the builder's rule (`draw_rand`), seeded by the word, drawn again while in
    `exclude`."""
    rng = random.Random(f"{SEED}:rand_string:{word}")
    while True:
        s = "".join(rng.sample(I.CONSONANTS, len(word)))
        if s not in exclude:
            return s


def build_items(I, dev: list, tasks, exclude: set) -> list:
    """Every dev item of `tasks` ("word") and its random twin ("rand"): the same task, a consonant string of the word's length, the task's
    letters drawn with a seeded generator (`char_inputs`; contains_char keeps the dev item's Yes or No), the item built by `make_item`.
    Each item gets "condition" and "pair" (the dev id). The string is the same for every task of one dev word."""
    out = []
    for task in tasks:
        for x in (y for y in dev if y["task"] == task):
            s = rand_string(x["word_or_sentence"], exclude, I)
            rng = random.Random(f"{SEED}:rand:{task}:{x['id']}")
            if task == "contains_char":
                inputs = [rng.choice(sorted(set(s)) if x["gold"] == "Yes" else sorted(set(I.ALPHABET) - set(s))), s]
            else:
                inputs = I.char_inputs(task, s, rng)
            r = I.make_item("rand", task, int(x["id"].rsplit(":", 1)[1]), inputs, I.char_label(task, inputs), s, None, "rand")
            out += [{**x, "condition": "word", "pair": x["id"]}, {**r, "condition": "rand", "pair": x["id"]}]
    return out


def source_span(context: str) -> tuple:
    """[start, end) byte offsets of the question's last quoted string (the word, or for spell_inverse its spelled form)."""
    assert context.isascii(), "character-task prompts are ASCII"
    line0 = context.rfind("\n") + 1
    m = list(re.finditer(r'" (.*?) "', context[line0:]))[-1]
    return line0 + m.start(1), line0 + m.end(1)


def source_ends(row: dict, context: str) -> list:
    """Offsets k inside the source string whose byte ends a patch in a Bolmo `decode` row's parse: a boundary at id position e ends a
    patch at text byte e - 1 (BOS is id 0)."""
    s0, s1 = source_span(context)
    return sorted(int(b) - 1 - s0 for b in row["boundaries"] if s0 + 1 <= int(b) <= s1)


# ------------------------------------------------------------------------------------------------ the known answer
def read_stored(path: str, read_bytes) -> dict:
    """Stored decode rows by id: prompt, gold and generated bytes, correct, gold probabilities."""
    import pandas as pd
    d = pd.read_parquet(io.BytesIO(read_bytes(path)))
    return {r["id"]: {"prompt": bytes(r["prompt"]), "gold": bytes(r["gold"]), "generated": bytes(r["generated"]), "correct": bool(r["correct"]),
                      "gold_prob": [float(p) for p in r["gold_prob"]]} for r in d.to_dict("records")}


def known_check(items: list, rows: list, stored: dict) -> dict:
    """This run's decode rows of `items` against the stored rows of the same ids: "items_match" (every id stored, prompt and gold bytes
    equal); the items whose `correct` differs, each with both outputs and gold probabilities; "pass" when at most KNOWN_LINE of the items
    differ."""
    wrong_set = [x["id"] for x, r in zip(items, rows) if x["id"] not in stored or (stored[x["id"]]["prompt"], stored[x["id"]]["gold"]) != (r["prompt"], r["gold"])]
    out = {"n": len(items), "items_match": not wrong_set, "items_not_matching": wrong_set[:20], "line": KNOWN_LINE}
    if wrong_set:
        return {**out, "pass": False}
    differ = [{"id": x["id"], "gold": r["gold"].decode("latin-1"), "ours": r["generated"].decode("latin-1"),
               "stored": stored[x["id"]]["generated"].decode("latin-1"), "ours_correct": bool(r["correct"]), "gold_prob_ours": list(r["gold_prob"]),
               "gold_prob_stored": stored[x["id"]]["gold_prob"]} for x, r in zip(items, rows) if bool(r["correct"]) != stored[x["id"]]["correct"]]
    return {**out, "differ": len(differ), "allowed": int(KNOWN_LINE * len(items)), "pass": len(differ) <= int(KNOWN_LINE * len(items)),
            "same_generated": float(np.mean([r["generated"] == stored[x["id"]]["generated"] for x, r in zip(items, rows)])),
            "ours_accuracy": float(100 * np.mean([r["correct"] for r in rows])),
            "stored_accuracy": float(100 * np.mean([stored[x["id"]]["correct"] for x in items])), "differing": differ}


# ------------------------------------------------------------------------------------------------ scores
def interval(values, draws: int = DRAWS, seed: int = SEED) -> dict:
    """Mean and its 95% interval over a bootstrap of the items (seeded), in the values' units."""
    values = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    lo, hi = np.percentile(values[idx].mean(1), [2.5, 97.5])
    return {"mean": float(values.mean()), "interval": [float(lo), float(hi)], "n": len(values)}


def letters_read(rows: list) -> dict:
    """Spell rows (gold " a b c"): per letter position i, the share of rows with at least i + 1 letters whose byte 2i + 1 is the gold's;
    where the first wrong byte falls, in letter positions (byte j is letter j // 2, a letter at odd j, a space at even j); on Bolmo rows,
    the accuracy of the letters that end a patch in the prompt against those inside one."""
    gold = [r["gold"].encode("latin-1") for r in rows]
    gen = [r["generated"].encode("latin-1") for r in rows]
    right = [[gn[2 * i + 1:2 * i + 2] == g[2 * i + 1:2 * i + 2] for i in range(len(g) // 2)] for g, gn in zip(gold, gen)]
    n = max(len(x) for x in right)
    out = {"letter_accuracy": {i: float(np.mean([x[i] for x in right if len(x) > i])) for i in range(n)},
           "first_wrong": dict(sorted(collections.Counter(f"{r['first_error'] // 2}:{'letter' if r['first_error'] % 2 else 'space'}"
                                                          for r in rows if not r["correct"]).items()))}
    if rows[0]["source_ends"] is not None:
        ends = [[i in r["source_ends"] for i in range(len(x))] for r, x in zip(rows, right)]
        for name, want in (("ends_patch", True), ("inside_patch", False)):
            hits = [h for x, e in zip(right, ends) for h, k in zip(x, e) if k == want]
            out[name] = {"accuracy": float(np.mean(hits)) if hits else None, "letters": len(hits)}
    return out


def sample(rows: list, ok: bool):
    r = next((r for r in rows if r["correct"] == ok), None)
    return None if r is None else {k: r[k] for k in ("id", "unit", "gold", "generated", "gold_prob")}


def summarize(rows: list, Z) -> dict:
    """Per model, task and condition: accuracy (percent) with its interval, the paired difference word − rand, and the reads above."""
    out, by = {}, collections.defaultdict(list)
    for r in rows:
        by[(r["model"], r["task"], r["condition"])].append(r)
    for (model, task, cond), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["pair"])
        cell = {**interval([100.0 * r["correct"] for r in rs]), "first_error": dict(collections.Counter(str(r["first_error"]) for r in rs)),
                "stops": dict(collections.Counter(r["stop"] for r in rs)), "right": sample(rs, True), "wrong": sample(rs, False)}
        if task == "spell":
            cell.update(letters_read(rs))
        if task in Z.YES_NO:
            cell["adjusted"] = Z.adjusted([{"gold": r["gold"].encode(), "correct": r["correct"]} for r in rs])
        if rs[0]["source_ends"] is not None:
            cell["source_patches_mean"] = float(np.mean([len(r["source_ends"]) for r in rs]))
        out.setdefault(model, {}).setdefault(task, {})[cond] = cell
    for model, tasks in out.items():
        for task, cells in tasks.items():
            if set(cells) >= set(CONDITIONS):
                w = {r["pair"]: r["correct"] for r in by[(model, task, "word")]}
                cells["word_minus_rand"] = interval([100.0 * (w[r["pair"]] - r["correct"]) for r in sorted(by[(model, task, "rand")], key=lambda r: r["pair"])])
    return out


def table(summary: dict, known: dict) -> str:
    f = lambda x: f"{x['mean']:5.1f} [{x['interval'][0]:5.1f}, {x['interval'][1]:5.1f}]"     # noqa: E731
    lines = ["accuracy (percent, 95% interval over items), real words | random consonant strings of the same length | word − rand;"
             " Bolmo: patches ending inside the source string, word | rand"]
    for model, tasks in summary.items():
        for task, c in tasks.items():
            if "rand" not in c:
                lines.append(f"{model:5s} {task:14s} {f(c['word'])} | no random-string decodes")
                continue
            w, r = c["word"], c["rand"]
            patches = f"  patches {w['source_patches_mean']:.2f} | {r['source_patches_mean']:.2f}" if "source_patches_mean" in w else ""
            lines.append(f"{model:5s} {task:14s} {f(w)} | {f(r)} | {f(c['word_minus_rand'])}{patches}")
        for cond, s in tasks.get("spell", {}).items():
            if cond in CONDITIONS:
                ends = "" if "ends_patch" not in s else (f"; letters that end a patch {s['ends_patch']['accuracy']} ({s['ends_patch']['letters']}), "
                                                        f"inside one {s['inside_patch']['accuracy']} ({s['inside_patch']['letters']})")
                lines.append(f"{model:5s} spell {cond:4s} by letter position: " + " ".join(f"{i}:{v:.2f}" for i, v in s["letter_accuracy"].items()) + ends)
    for model, k in known.items():
        lines.append(f"known answer {model}: " + (f"{k['differ']} of {k['n']} items differ in correct (allowed {k['allowed']}), pass {k['pass']}; "
                                                 f"ours {k['ours_accuracy']:.1f}, stored {k['stored_accuracy']:.1f}" if k["items_match"] else "item set differs"))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the job
def bank_files(bank: str, names, read_bytes) -> dict:
    """The named files of the item-set folder (S3 or local), each checked against its manifest.json."""
    manifest = json.loads(read_bytes(f"{bank.rstrip('/')}/manifest.json"))
    out = {}
    for n in names:
        out[n] = read_bytes(f"{bank.rstrip('/')}/{n}")
        got = hashlib.sha256(out[n]).hexdigest()
        assert got == manifest[n], f"{n}: sha256 {got[:12]}, manifest {manifest[n][:12]}"
    return out


def run(a) -> dict:
    import torch
    from infra.aws_pg.jobs.bytegraft_look2 import fetch_patch, read_bytes
    from infra.aws_pg.jobs.bytegraft_probe import MODELING_MD5, modeling_md5
    from infra.pg.bytegraft_kernel import load_core
    core = load_core(a.core)
    I, M, Z = core.items, core.models, core.score
    device = "cuda" if a.core == "real" else "cpu"
    out, work = pathlib.Path(a.out), pathlib.Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    m = {"job": "bytegraft_rand", "status": "running", "steps": {}, "known": {}}

    def save(step, value, t0):
        m["steps"][step] = {"seconds": round(time.time() - t0, 1), **value}
        (out / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
        print(f"[{step}] {json.dumps(value, default=str)[:400]}", flush=True)

    t0 = time.time()
    paths = dict(s.split("=", 1) for s in a.known)
    assert len(paths) == len(a.known) and set(paths) <= set(MODELS), f"--known keys {[s.split('=')[0] for s in a.known]}: each once, each one of {MODELS}"
    stored = {k: read_stored(v, read_bytes) for k, v in paths.items()}
    files = bank_files(a.bank, ("dev.jsonl", "train_rand_words.txt") + (("published.jsonl",) if "O" in stored else ()), read_bytes)
    (work / "dev.jsonl").write_bytes(files["dev.jsonl"])
    dev = I.load_set(work / "dev.jsonl")
    tasks = a.tasks.split(",")
    assert set(tasks) <= set(I.TASKS_CHAR), tasks
    exclude = set(files["train_rand_words.txt"].decode().split()) | {x["word_or_sentence"] for x in dev}
    items = build_items(I, dev, tasks, exclude)
    o_items = []
    if "O" in stored:
        (work / "published.jsonl").write_bytes(files["published.jsonl"])
        ids = sorted(stored["O"])
        pick = set(ids[::len(ids) // O_SLICE][:O_SLICE])
        o_items = [x for x in I.load_set(work / "published.jsonl") if x["id"] in pick]
        assert len(o_items) == O_SLICE, f"{len(o_items)} of the {O_SLICE} stored O ids are published items"
    (out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items + o_items))
    save("items", {"by_task": dict(collections.Counter(f"{x['task']}:{x['condition']}" for x in items)), "o_known_items": len(o_items),
                   "known": paths, "lengths_equal": all(len(x["word_or_sentence"]) == len(y["word_or_sentence"]) for x, y in zip(items[::2], items[1::2])),
                   "contains_char_answers_equal": all(x["gold"] == y["gold"] for x, y in zip(items[::2], items[1::2]) if x["task"] == "contains_char")}, t0)

    rows, failed = [], []
    rows_f = (out / "rows.jsonl").open("w")
    p0 = fetch_patch(a.p0, work / "p0", M)
    model = None
    for name in MODELS:
        t0 = time.time()
        if name == "S+P0":
            s_state = M.state_of(model)
            n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
            M.load_state(model, M.apply(s_state, p0))                # S's object, which holds S, now holds S + P0
            del s_state
        else:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            model = M.load(KEYS[name], device=device)
        kind = "token" if name == "O" else "bolmo"
        if kind == "bolmo":
            md5 = modeling_md5(model)
            assert a.core != "real" or md5 == MODELING_MD5, f"{name} loaded modeling_bolmo.py with md5 {md5}, not {MODELING_MD5}"
        tok = M.tokenizer_for(KEYS[name], model)
        assert str(next(model.parameters()).dtype) == "torch.float32", name
        decode = (lambda x: Z.decode(model, tok, x)) if kind == "bolmo" else (lambda x: Z.token_decode(model, tok, x))      # noqa: E731

        def keep(x, r):
            row = {"model": name, "id": x["id"], "pair": x["pair"], "task": x["task"], "condition": x["condition"], "unit": x["word_or_sentence"],
                   "gold": r["gold"].decode("latin-1"), "generated": r["generated"].decode("latin-1"), "correct": bool(r["correct"]),
                   "first_error": r["first_error"], "stop": r["stop"], "gold_prob": list(r["gold_prob"]),
                   "source_ends": source_ends(r, x["context"]) if kind == "bolmo" else None}
            rows.append(row)
            rows_f.write(json.dumps(row) + "\n")
            rows_f.flush()
        load_s, t1 = time.time() - t0, time.time()
        todo, known_rows = items, []
        if name in stored:
            known_items = o_items if kind == "token" else [x for x in items if x["condition"] == "word"]
            known_rows = [decode(x) for x in known_items]
            k = m["known"][name] = known_check(known_items, known_rows, stored[name])
            if not k["items_match"]:
                m["status"] = f"known_items_differ:{name}"
                save(f"known_{name}", k, t0)
                raise ValueError(f"{name}: the stored rows {paths[name]} are not of these items: {k['items_not_matching'][:5]}")
            if kind == "bolmo":
                for x, r in zip(known_items, known_rows):
                    keep(x, r)
                todo = [x for x in items if x["condition"] == "rand"]
            if not k["pass"]:
                failed.append(name)
                todo = []
            save(f"known_{name}", {kk: v for kk, v in k.items() if kk != "differing"}, t0)
        for x in todo:
            keep(x, decode(x))
        n_dec = len(todo) + len(known_rows)
        save(f"decode_{name}", {"decodes": n_dec, "load_s": round(load_s, 1), "s_per_decode": round((time.time() - t1) / max(n_dec, 1), 4),
                                "known_failed": name in failed, **({"p0_N": n_p0} if name == "S+P0" else {}),
                                **({"modeling_md5": md5} if kind == "bolmo" else {})}, t0)
    rows_f.close()

    t0 = time.time()
    m["summary"] = summarize(rows, Z)
    text = table(m["summary"], m["known"])
    (out / "table.txt").write_text(text + "\n")
    m["status"] = "finished" if not failed else "known_failed:" + ",".join(failed)
    save("summary", {"known_pass": {k: v["pass"] for k, v in m["known"].items()}, "status": m["status"]}, t0)
    print(text, flush=True)
    if failed:
        raise SystemExit(m["status"])
    print("BYTEGRAFT_RAND_OK", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/rand")
    ap.add_argument("--bank", required=True, help="the item-set folder, S3 or local: dev.jsonl, train_rand_words.txt, published.jsonl, manifest.json")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, written for S (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--known", action="append", default=[], help="MODEL=<parquet of stored decode rows>, repeatable; O's are published items")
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
