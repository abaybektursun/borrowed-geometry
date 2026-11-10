"""BYTEGRAFT `rand_1`: spelling and character edits on real words and on random consonant strings of the same length, by S, S + P0, F
(`decode`) and O (`token_decode`). Dev items; no check file is read; no training, no LLM.

The step's three lines (MISSION.md). Conventional version: a benchmark evaluation. Doing it: yes, once, because it defines the
comparison the first connector must beat (`bytegraft_connector`) and tells whether the ability exists anywhere in the three models.
Intention: learn whether spelling and character edits hold up on strings no table of known words can hold. The surprise is F spelling
random strings as well as real words: then the letters reach the answer by a path the probe did not see, and the connector's target
changes. Two things bound that reading. F's training mix holds CUTE's seven random-string tasks, about 150,000 items each
(RESEARCH_bolmo.md, "Bolmo's training templates"), so random consonant strings are a trained class for F, not an unseen one. And a
consonant string splits into short patches (CUTE: 1.6 characters per token against 5.4 for words), so its letters sit near patch ends,
where pooling keeps them; each Bolmo row records `source_patches`, the patches ending inside the string, so the two paths can be told
apart before the decoder is blamed.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_rand --type g6e.2xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/rand/rand_1 --args " --out /work/out \\
      --bank s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1 \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ \\
      --known F=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet \\
      --known S=s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/S_dev/items.parquet \\
      --known S+P0=s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/items.parquet"

Items (`build_items`). Per task, every dev item ("word"), and beside it an item on a random consonant string of the same length
("rand"), drawn by the item builder's own rule (`draw_rand`: `rng.sample(CONSONANTS, length)`, distinct letters) and built by its own
functions (`char_inputs`, `char_label`, `make_item`), so prompt, few-shot block and format are the same. A string is drawn once per dev
word and serves every task, as dev's word does; strings in train_rand_words.txt (F's training strings) or among the dev words are drawn
again. The scorer folder's rand_round.jsonl holds 71 or 72 random items per task, by the same rule, at lengths from the test histogram:
not matched to dev, so not used. The two conditions differ in more than the table: random strings hold no vowel and no repeated letter;
contains_char's "No" items ask about a letter outside the string, often a vowel. Tasks: spell, spell_inverse, del_char, contains_char;
ins_char, sub_char and swap_char cost decodes and are left out (`--tasks` adds them).

Models are loaded one at a time (host memory as letters_1, 7.0 GB peak): S, then S + P0 in the same object, then F, then O. The known
number: on the real words, each Bolmo model's correct/wrong per item against the stored `decode` rows of the same dev items (`--known`;
F on spell 83.0, `explore_pre_3/out/r1_dev.json` `tasks_F.spell`). Output: metrics.json (per model, task and condition: accuracy with a
bootstrap interval over items, the paired difference word − rand, the first-wrong-byte histogram, for spell the per-letter-position
accuracy and the first wrong letter, contains_char's adjusted score, source patches, one right and one wrong sample), rows.jsonl (every
decode), items.jsonl, table.txt.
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
    letters drawn by `char_inputs` with a seeded generator, the item built by `make_item`. Each item gets "condition" and "pair" (the dev
    id). The string is the same for every task of one dev word."""
    out = []
    for task in tasks:
        for x in (y for y in dev if y["task"] == task):
            word = x["word_or_sentence"]
            s = rand_string(word, exclude, I)
            inputs = I.char_inputs(task, s, random.Random(f"{SEED}:rand:{task}:{x['id']}"))
            r = I.make_item("rand", task, int(x["id"].rsplit(":", 1)[1]), inputs, I.char_label(task, inputs), s, None, "rand")
            out += [{**x, "condition": "word", "pair": x["id"]}, {**r, "condition": "rand", "pair": x["id"]}]
    return out


def source_span(context: str) -> tuple:
    """[start, end) byte offsets of the question's last quoted string (the word, or for spell_inverse its spelled form)."""
    assert context.isascii(), "character-task prompts are ASCII"
    line0 = context.rfind("\n") + 1
    m = list(re.finditer(r'" (.*?) "', context[line0:]))[-1]
    return line0 + m.start(1), line0 + m.end(1)


def source_patches(row: dict, context: str) -> int:
    """Patches of a Bolmo `decode` row's parse that end inside the source string: a boundary at id position e ends a patch at text byte
    e - 1 (BOS is id 0)."""
    s0, s1 = source_span(context)
    return sum(s0 + 1 <= int(b) <= s1 for b in row["boundaries"])


# ------------------------------------------------------------------------------------------------ scores
def interval(values: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> dict:
    """Mean and its 95% interval over a bootstrap of the items (seeded), in the values' units."""
    values = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    lo, hi = np.percentile(values[idx].mean(1), [2.5, 97.5])
    return {"mean": float(values.mean()), "interval": [float(lo), float(hi)], "n": len(values)}


def letters_read(rows: list) -> dict:
    """Spell rows (gold " a b c"): per letter position i, the share of rows with at least i + 1 letters whose byte 2i + 1 is the gold's;
    and where the first wrong byte falls, in letter positions (byte j is letter j // 2, a letter at odd j, a space at even j)."""
    n = max(len(r["gold"]) // 2 for r in rows)
    acc = {}
    for i in range(n):
        have = [r for r in rows if len(r["gold"]) > 2 * i + 1]
        acc[i] = sum(r["generated"][2 * i + 1:2 * i + 2] == r["gold"][2 * i + 1:2 * i + 2] for r in have) / len(have)
    first = collections.Counter(f"{r['first_error'] // 2}:{'letter' if r['first_error'] % 2 else 'space'}" for r in rows if not r["correct"])
    return {"letter_accuracy": acc, "first_wrong": dict(sorted(first.items()))}


def sample(rows: list, ok: bool):
    r = next((r for r in rows if r["correct"] == ok), None)
    return None if r is None else {k: r[k] for k in ("id", "unit", "gold", "generated")}


def summarize(rows: list, Z) -> dict:
    """Per model, task and condition: accuracy (percent) with its interval, the paired difference word − rand, and the reads above."""
    out = {}
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["model"], r["task"], r["condition"])].append(r)
    for (model, task, cond), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["pair"])
        cell = {**interval([100.0 * r["correct"] for r in rs]),
                "first_error": dict(collections.Counter(str(r["first_error"]) for r in rs)),
                "stops": dict(collections.Counter(r["stop"] for r in rs)), "right": sample(rs, True), "wrong": sample(rs, False)}
        if task == "spell":
            cell.update(letters_read([{**r, "gold": r["gold"].encode(), "generated": r["generated"].encode()} for r in rs]))
        if task in Z.YES_NO:
            cell["adjusted"] = Z.adjusted([{"gold": r["gold"].encode(), "correct": r["correct"]} for r in rs])
        if rs[0].get("source_patches") is not None:
            cell["source_patches_mean"] = float(np.mean([r["source_patches"] for r in rs]))
            cell["source_letters_per_patch"] = float(np.mean([len(r["unit"]) / max(r["source_patches"], 1) for r in rs]))
        out.setdefault(model, {}).setdefault(task, {})[cond] = cell
    for model, tasks in out.items():
        for task, cells in tasks.items():
            w = {r["pair"]: r["correct"] for r in by[(model, task, "word")]}
            d = [100.0 * (w[r["pair"]] - r["correct"]) for r in sorted(by[(model, task, "rand")], key=lambda r: r["pair"])]
            cells["word_minus_rand"] = interval(d)
    return out


def known_check(rows: list, model: str, path: str, read_bytes) -> dict:
    """The known number: this run's correct/wrong on the real words against a stored `decode` parquet of the same dev items."""
    import pandas as pd
    d = pd.read_parquet(io.BytesIO(read_bytes(path)))
    theirs = dict(zip(d["id"], d["correct"].astype(bool)))
    ours = {r["id"]: r["correct"] for r in rows if r["model"] == model and r["condition"] == "word"}
    common = sorted(set(ours) & set(theirs))
    assert len(common) == len(ours), f"{model}: {len(ours) - len(common)} of this run's real-word items are not in {path}"
    tasks = sorted({r["task"] for r in rows if r["model"] == model and r["condition"] == "word"})
    acc = lambda src, t: float(100.0 * np.mean([src[i] for i in common if i.split(":")[1] == t]))     # noqa: E731
    return {"file": path, "n": len(common), "agree": float(np.mean([ours[i] == theirs[i] for i in common])),
            "differ": [i for i in common if ours[i] != theirs[i]], "ours": {t: acc(ours, t) for t in tasks},
            "stored": {t: acc(theirs, t) for t in tasks}}


def table(summary: dict, known: dict) -> str:
    lines = ["accuracy (percent, 95% interval over items), real words | random consonant strings of the same length | word − rand;"
             " Bolmo: patches ending inside the source string, word | rand"]
    for model, tasks in summary.items():
        for task, c in tasks.items():
            w, r, d = c["word"], c["rand"], c["word_minus_rand"]
            f = lambda x: f"{x['mean']:5.1f} [{x['interval'][0]:5.1f}, {x['interval'][1]:5.1f}]"     # noqa: E731
            patches = f"  patches {w['source_patches_mean']:.2f} | {r['source_patches_mean']:.2f}" if "source_patches_mean" in w else ""
            lines.append(f"{model:5s} {task:14s} {f(w)} | {f(r)} | {f(d)}{patches}")
        if "spell" in tasks:
            for cond in CONDITIONS:
                acc = tasks["spell"][cond]["letter_accuracy"]
                lines.append(f"{model:5s} spell {cond:4s} by letter position: " + " ".join(f"{i}:{v:.2f}" for i, v in acc.items()))
    for model, k in known.items():
        lines.append(f"known number {model}: agrees with the stored rows on {k['agree']:.3f} of {k['n']} real-word items; ours {k['ours']}, "
                     f"stored {k['stored']}")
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
    m = {"job": "bytegraft_rand", "status": "running", "steps": {}}

    def save(step, value, t0):
        m["steps"][step] = {"seconds": round(time.time() - t0, 1), **value}
        (out / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
        print(f"[{step}] {json.dumps(value, default=str)[:400]}", flush=True)

    t0 = time.time()
    files = bank_files(a.bank, ("dev.jsonl", "train_rand_words.txt"), read_bytes)
    (work / "dev.jsonl").write_bytes(files["dev.jsonl"])
    dev = I.load_set(work / "dev.jsonl")
    tasks = a.tasks.split(",")
    assert set(tasks) <= set(I.TASKS_CHAR), tasks
    exclude = set(files["train_rand_words.txt"].decode().split()) | {x["word_or_sentence"] for x in dev}
    items = build_items(I, dev, tasks, exclude)
    (out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    save("items", {"by_task": dict(collections.Counter(f"{x['task']}:{x['condition']}" for x in items)),
                   "lengths_equal": all(len(x["word_or_sentence"]) == len(y["word_or_sentence"]) for x, y in zip(items[::2], items[1::2])),
                   "rand_in_train_rand_words": sum(x["word_or_sentence"] in exclude for x in items if x["condition"] == "rand")}, t0)

    rows = []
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
        load_s, t1 = time.time() - t0, time.time()
        for x in items:
            r = Z.decode(model, tok, x) if kind == "bolmo" else Z.token_decode(model, tok, x)
            row = {"model": name, "id": x["id"], "pair": x["pair"], "task": x["task"], "condition": x["condition"], "unit": x["word_or_sentence"],
                   "gold": r["gold"].decode("utf-8", "replace"), "generated": r["generated"].decode("utf-8", "replace"),
                   "correct": bool(r["correct"]), "first_error": r["first_error"], "stop": r["stop"],
                   "source_patches": source_patches(r, x["context"]) if kind == "bolmo" else None}
            rows.append(row)
            rows_f.write(json.dumps(row) + "\n")
            rows_f.flush()
        save(f"decode_{name}", {"decodes": len(items), "load_s": round(load_s, 1), "s_per_decode": round((time.time() - t1) / len(items), 4),
                                **({"p0_N": n_p0} if name == "S+P0" else {}), **({"modeling_md5": md5} if kind == "bolmo" else {})}, t0)
    rows_f.close()

    t0 = time.time()
    known = {k: known_check(rows, k, v, read_bytes) for k, v in (s.split("=", 1) for s in a.known)}
    m["known"] = known
    m["summary"] = summarize(rows, Z)
    text = table(m["summary"], known)
    (out / "table.txt").write_text(text + "\n")
    m["status"] = "finished"
    save("summary", {"known_agree": {k: v["agree"] for k, v in known.items()}}, t0)
    print(text, flush=True)
    print("BYTEGRAFT_RAND_OK", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/rand")
    ap.add_argument("--bank", required=True, help="the item-set folder, S3 or local: dev.jsonl, train_rand_words.txt, manifest.json")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, written for S (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--known", action="append", default=[], help="MODEL=<parquet of stored decode rows of the dev items>, repeatable")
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
