"""BYTEGRAFT `pair_1`'s question set: Jeopardy items in the bank's item format, from `soldni/jeopardy` at a pinned revision, config
`mosaicml_gauntlet`, split `train` (the source of OLMES's `jeopardy` task). Run by `bytegraft_join --items-only` on an instance; the
laptop downloads nothing (the dry run builds from a fake parquet of the same schema).

Schema read: OLMES `oe_eval/tasks/oe_eval_tasks/jeopardy.py` (`_process_doc` reads `context`, `continuation` and `category`; it splits
`context` with the regex `(.*?):\\s*(.*)` into the category and the question, and takes `continuation` as the answer), and the dataset
card of `soldni/jeopardy` (columns category, air_date, question, value, answer, round, show_number, context, ee-question,
ee-continuation, ee-category, continuation, id, og-category, mosaicml_gauntlet; configs all_questions and mosaicml_gauntlet, split
train). Read 2026-11-11.

Item: the bank's seven fields (`bytegraft_items.ITEM_FIELDS`). `gold` is the dataset's `continuation` with edge whitespace removed (the
quotes of the format mark the answer's ends, and `bytegraft_score.closing` reads a leading space as a padded answer); the raw string is
kept in `word_or_sentence`. `stratum` holds the category. The prompt: k shots, each `Category: <c>\\nQuestion: <q>\\nAnswer: "<a>"`,
then the item's own block ending `Answer: "`, blocks separated by a blank line; two variants (5 and 3 shots) hold the same items in the
same order, the 3-shot prompt using the first 3 of the item's 5 shots. The answer is not padded with spaces inside the quotes, as the
bank's "Yes"/"No" answers (`bytegraft_items.py:60`).

Scoring (pair_1 review, 2026-11-11): every condition decodes a question until its first closing double quote or QUOTE_BYTES bytes of
answer; `flags` gives `answer` (the text before the first quote), `strict` (closed and the answer equals the gold), `normalized`
(closed and the SQuAD-normalized answer equals the normalized gold; the headline) and `closed` (a quote came within the bound).
"""
from __future__ import annotations

import collections
import random
import re
import string

import numpy as np

MAX_GOLD, SHOTS, SEED, QUOTE_BYTES = 40, (5, 3), 20261111, 48
FIELDS = ("context", "continuation", "category")
SPLIT = re.compile(r"(.*?):\s*(.*)", re.S)          # OLMES's split of `context` into category and question
ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(s: str) -> str:
    """SQuAD's answer normalization: lower case, punctuation removed, the articles a, an, the removed, spaces collapsed."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(ARTICLES.sub(" ", s).split())


def answer_of(generated: str) -> str:
    """The model's answer in a decoded text (latin-1, one character per byte): its UTF-8 text up to the first double quote, all of it
    when no quote was written."""
    text = generated.encode("latin-1").decode("utf-8", "replace")
    return text.split('"', 1)[0]


def flags(generated: str, gold: str) -> dict:
    """A question's record from its decoded text (latin-1): the answer, strict and normalized exact match, and whether it was closed. An
    answer with no closing quote within the bound is wrong under both flags (pair_1 review W2)."""
    answer, closed = answer_of(generated), b'"' in generated.encode("latin-1")
    return {"answer": answer, "strict": closed and answer == gold, "normalized": closed and normalize(answer) == normalize(gold),
            "closed": closed}


def unclosed_changed(recs: list, golds: list) -> dict:
    """Per flag, how many records the closed requirement turns from right to wrong: unclosed answers that match their gold."""
    return {"strict": sum(not r["closed"] and r["answer"] == g for r, g in zip(recs, golds)),
            "normalized": sum(not r["closed"] and normalize(r["answer"]) == normalize(g) for r, g in zip(recs, golds))}


def drop_reason(raw: str):
    gold = raw.strip()
    if '"' in raw:
        return "double_quote"
    if "\n" in raw:
        return "newline"
    if len(gold.encode("utf-8")) > MAX_GOLD:
        return "longer_than_40_bytes"
    if not gold:
        return "empty"
    return None


def block(category: str, question: str, answer=None) -> str:
    return f'Category: {category}\nQuestion: {question}\nAnswer: "' + ("" if answer is None else f'{answer}"')


def build(rows: list, n: int, shots: tuple = SHOTS, seed: int = SEED) -> tuple:
    """({k: items with k shots} for each k in `shots`, report). Rows whose answer holds a double quote or a newline, is empty, or is longer
    than MAX_GOLD bytes are dropped (counted by reason). n items are drawn by `seed` from the rest, in that seeded order; each item's
    max(shots) shots are drawn by a seed of its own from the rows not drawn as items, never one whose normalized answer equals the item's,
    and a k-shot prompt uses the first k."""
    for r in rows:
        assert set(FIELDS) <= set(r), f"a row lacks {set(FIELDS) - set(r)}"
    parsed, dropped = [], collections.Counter()
    for k, r in enumerate(rows):
        why = drop_reason(r["continuation"])
        m = SPLIT.match(r["context"])
        if why is None and not m:
            why = "context_without_category"
        if why:
            dropped[why] += 1
            continue
        parsed.append({"index": k, "category": m[1].strip(), "question": m[2].strip(), "raw": r["continuation"], "gold": r["continuation"].strip()})
    assert len(parsed) >= n + max(shots), f"{len(parsed)} usable rows for {n} items and {max(shots)} shots"
    order = list(range(len(parsed)))
    random.Random(f"{seed}:items").shuffle(order)
    chosen, pool = [parsed[k] for k in order[:n]], [parsed[k] for k in order[n:]]
    draws = {}
    for x in chosen:
        others = [y for y in pool if normalize(y["gold"]) != normalize(x["gold"])]
        draws[x["index"]] = random.Random(f"{seed}:shots:{x['index']}").sample(others, max(shots))
    variants = {k: [{"id": f"jeopardy:{x['index']:05d}", "task": "jeopardy", "word_or_sentence": x["raw"], "gold": x["gold"], "word_rank": None,
                     "stratum": x["category"], "context": "\n\n".join([block(y["category"], y["question"], y["gold"]) for y in draws[x["index"]][:k]]
                                                                    + [block(x["category"], x["question"])])} for x in chosen] for k in shots}
    report = {"rows": len(rows), "dropped": dict(dropped), "usable": len(parsed), "items": n, "shot_pool": len(pool),
              "gold_edge_whitespace_removed": sum(x["raw"] != x["gold"] for x in chosen), "gold_bytes": pct([len(x["gold"].encode("utf-8")) for x in chosen]),
              "categories": len({x["category"] for x in chosen}),
              "variants": {f"{k}shot": {"prompt_bytes": pct([len(x["context"].encode("utf-8")) for x in v]),
                                        "samples": [{"id": x["id"], "prompt": x["context"], "gold": x["gold"]} for x in v[:3]]} for k, v in variants.items()}}
    return variants, report


def pct(v) -> dict:
    """The 5th, 50th and 95th percentiles and the maximum."""
    return {str(q): float(np.percentile(v, q)) for q in (5, 50, 95, 100)}


def fetch(repo: str, revision: str, config: str):
    """The config's one parquet file at the pinned revision (Hugging Face hub; call after `hf_online_setup`), read whole."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    every = list_repo_files(repo, repo_type="dataset", revision=revision)
    files = [f for f in every if f.endswith(".parquet") and config in f.split("/")[:-1] + [f.split("/")[-1].split("-")[0]]]
    assert len(files) == 1, f"{repo}@{revision} {config}: parquet files {files} among {every}"
    path = hf_hub_download(repo, files[0], repo_type="dataset", revision=revision)
    return pd.read_parquet(path), files[0]
