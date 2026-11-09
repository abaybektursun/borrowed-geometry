"""BYTEGRAFT first preliminary measurements, about 0.3 GPU-h. Print what the models write before anything is pre-registered.

    python -m infra.aws_pg.jobs.bytegraft_look --out /work/out

These reads use published words and training-list words only, kept out of `dev`, `check` and `sealed`, so nothing pre-registered is at risk
(review_2026-11-05_common_sense.md §4). They are exploratory and quote no result.

  L1  S, F, O on published CUTE items, per task, by `decode` (O by `token_decode`) and S, F by `ffold`, with 20 printed outputs per task.
  L2  Token split: single-token and multi-token words from the training list, matched on length, same rank band, 3 tasks.
  L3  Rank cutoff: dictionary words just inside and just outside Bolmo's training list, 3 tasks. F is the read, S the control.
  R5  `stop` counts and `joint` bits per byte, S against F, on 24 ordinary passages.
  R10 50 items scored in two orders must match byte for byte.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import subprocess
import time

SOURCES = "s3://pg-lineage-769063704696/results/bytegraft/bank/sources/"
TASKS = ("spell", "del_char", "contains_char")
PRINT_N = 20


def fetch_sources(root: pathlib.Path) -> dict:
    subprocess.run(f"aws s3 sync {SOURCES} {root} --region us-east-1", shell=True, check=True, capture_output=True)
    return {n: root / n for n in ("unigram_freq.csv", "words_alpha.txt", "train_words.txt")}


def ranks(path) -> dict:
    words = [line.split(",")[0] for line in pathlib.Path(path).read_text().splitlines()[1:]]
    return {w: i for i, w in enumerate(words)}


def split_words(tok, train: list, rank: dict, n: int, seed: int) -> tuple:
    """L2: ranks 10,000 to 40,000, lengths 5 to 9, matched on length."""
    band = [w for w in train if 10000 <= rank.get(w, -1) < 40000 and 5 <= len(w) <= 9]
    rng = random.Random(seed)
    rng.shuffle(band)
    one, many = {}, {}
    for w in band:
        side = one if len(tok.encode(" " + w, add_special_tokens=False)) == 1 else many
        side.setdefault(len(w), []).append(w)
    a, b = [], []
    per = n // 5
    for length in range(5, 10):
        k = min(per, len(one.get(length, [])), len(many.get(length, [])))
        a += [(w, rank[w]) for w in one.get(length, [])[:k]]
        b += [(w, rank[w]) for w in many.get(length, [])[:k]]
    return a, b


def cutoff_words(dictionary: list, rank: dict, train: set, n: int, seed: int) -> tuple:
    """L3: within 20,000 ranks either side of the end of Bolmo's training list, lengths 5 to 9."""
    last = max(rank[w] for w in train if w in rank)
    rng = random.Random(seed)
    inside = [w for w in dictionary if w in train and last - 20000 <= rank.get(w, -1) <= last and 5 <= len(w) <= 9]
    outside = [w for w in dictionary if w not in train and last < rank.get(w, -1) <= last + 20000 and 5 <= len(w) <= 9]
    rng.shuffle(inside)
    rng.shuffle(outside)
    k = min(n, len(inside), len(outside))
    return [(w, rank[w]) for w in inside[:k]], [(w, rank[w]) for w in outside[:k]]


def show(rows: list, n: int = PRINT_N) -> list:
    out = []
    for task in sorted({r["task"] for r in rows}):
        hit = [r for r in rows if r["task"] == task]
        out += [{"task": task, "gold": r["gold"].decode("latin-1"), "generated": r["generated"].decode("latin-1"),
                 "correct": bool(r["correct"]), "stop": r["stop"], "context_tail": r["prompt"].decode("latin-1")[-60:]}
                for r in hit[:n]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=60)
    ap.add_argument("--side", type=int, default=150)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)          # the command, beside the output, first thing
    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()  # before anything imports datasets, which reads the offline flag at import
    from infra.pg import bytegraft_items as I
    from infra.pg import bytegraft_models as M
    from infra.pg import bytegraft_score as Z

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = {"job": "look", "steps": {}}

    def save(name: str, value, t0: float):
        m["steps"][name] = {"seconds": round(time.time() - t0, 1), **value}
        (out / "metrics.json").write_text(json.dumps(m, indent=1))

    src = fetch_sources(out.parent / "sources")
    rank = ranks(src["unigram_freq.csv"])
    train = src["train_words.txt"].read_text().split()
    dictionary = src["words_alpha.txt"].read_text().split()

    t0 = time.time()
    models = {k: M.load(k) for k in M.PINS}
    toks = {k: M.tokenizer_for(k, models[k]) for k in M.PINS}
    save("load", {"keys": list(models)}, t0)

    from datasets import load_dataset
    data = load_dataset("leukas/cute", revision=Z.CUTE_REVISION)
    pub = I.published_items([{"split": s, "prompt": r["prompt"], "answer": r["answer"]} for s in data for r in data[s]])
    by = {}
    for x in pub:
        by.setdefault(x["task"], []).append(x)
    rng = random.Random(20261105)
    items = [x for t in sorted(by) for x in rng.sample(by[t], a.per_task)]

    t0 = time.time()
    table = {}
    for key, name in (("stage1_1b", "S"), ("final_1b", "F")):
        for scorer_name, scorer in (("decode", Z.decode), ("ffold", Z.ffold)):
            rows, tot = Z.score_set(models[key], toks[key], items, scorer)
            table[f"{name}_{scorer_name}"] = tot
            if scorer_name == "decode":
                (out / f"L1_{name}.json").write_text(json.dumps(show(rows), indent=1))
    rows, tot = Z.score_set(models["token_1b"], toks["token_1b"], items, Z.token_decode)
    table["O_decode"] = tot
    (out / "L1_O.json").write_text(json.dumps(show(rows), indent=1))
    save("L1", {"table": table}, t0)

    t0 = time.time()
    one, many = split_words(toks["token_1b"], train, rank, a.side, 2)
    l2 = {"n_each": len(one)}
    for side, words in (("one_token", one), ("many_tokens", many)):
        its = I.char_items(f"look_{side}", words, 2, "look", TASKS)
        for key, name in (("stage1_1b", "S"), ("final_1b", "F")):
            l2[f"{name}_{side}"] = Z.score_set(models[key], toks[key], its, Z.decode)[1]
    save("L2", {"table": l2}, t0)

    t0 = time.time()
    inside, outside = cutoff_words(dictionary, rank, set(train), a.side, 3)
    l3 = {"n_each": len(inside)}
    for side, words in (("inside", inside), ("outside", outside)):
        its = I.char_items(f"look_{side}", words, 3, "look", TASKS)
        for key, name in (("stage1_1b", "S"), ("final_1b", "F")):
            l3[f"{name}_{side}"] = Z.score_set(models[key], toks[key], its, Z.decode)[1]
    save("L3", {"table": l3}, t0)

    t0 = time.time()
    passages = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", "en", split="test", revision="900124b").select(range(24))]
    bpb = {name: [Z.joint(models[key], toks[key], p) for p in passages] for key, name in (("stage1_1b", "S"), ("final_1b", "F"))}
    save("R5", {"S_bits": sum(bpb["S"]) / 24, "F_bits": sum(bpb["F"]) / 24}, t0)

    t0 = time.time()
    few = I.char_items("look_order", one[:10], 4, "look", ("spell", "del_char", "contains_char", "spell_inverse", "sub_char"))
    a1, _ = Z.score_set(models["final_1b"], toks["final_1b"], few, Z.decode)
    a2, _ = Z.score_set(models["final_1b"], toks["final_1b"], list(reversed(few)), Z.decode)
    same = {r["id"]: r["generated"] for r in a1} == {r["id"]: r["generated"] for r in a2}
    save("R10", {"same_outputs": same, "n": len(few)}, t0)
    assert same, "decode output depends on item order"
    print("BYTEGRAFT_LOOK_OK", flush=True)


if __name__ == "__main__":
    from infra.pg import bytegraft_venv
    bytegraft_venv.ensure()
    main()
