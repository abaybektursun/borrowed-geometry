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
kept in `word_or_sentence`. `stratum` holds the category. The prompt: SHOTS shots, each `Category: <c>\\nQuestion: <q>\\nAnswer: "<a>"`,
then the item's own block ending `Answer: "`, blocks separated by a blank line. The answer is not padded with spaces inside the quotes,
as the bank's "Yes"/"No" answers (`bytegraft_items.py:60`), so the strict target is gold + `"` (`bytegraft_score.py:202-204`).
"""
from __future__ import annotations

import collections
import random
import re
import string

import numpy as np

MAX_GOLD, SHOTS, SEED = 40, 5, 20261111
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


def em(generated: str, gold: str) -> bool:
    """Normalized exact match (the question set's headline flag)."""
    return normalize(answer_of(generated)) == normalize(gold)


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


def build(rows: list, n: int, shots: int = SHOTS, seed: int = SEED) -> tuple:
    """(items, report). Rows whose answer holds a double quote or a newline, is empty, or is longer than MAX_GOLD bytes are dropped
    (counted by reason). n items are drawn by `seed` from the rest; each item's shots are drawn by a seed of its own from the rows not
    drawn as items, never one whose normalized answer equals the item's."""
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
    assert len(parsed) >= n + shots, f"{len(parsed)} usable rows for {n} items and {shots} shots"
    order = list(range(len(parsed)))
    random.Random(f"{seed}:items").shuffle(order)
    chosen, pool = [parsed[k] for k in order[:n]], [parsed[k] for k in order[n:]]
    items = []
    for x in chosen:
        others = [y for y in pool if normalize(y["gold"]) != normalize(x["gold"])]
        shot = random.Random(f"{seed}:shots:{x['index']}").sample(others, shots)
        prompt = "\n\n".join([block(y["category"], y["question"], y["gold"]) for y in shot] + [block(x["category"], x["question"])])
        items.append({"id": f"jeopardy:{x['index']:05d}", "task": "jeopardy", "word_or_sentence": x["raw"], "context": prompt, "gold": x["gold"],
                      "word_rank": None, "stratum": x["category"]})
    pct = lambda v: {str(q): float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95, 100)}     # noqa: E731
    report = {"rows": len(rows), "dropped": dict(dropped), "usable": len(parsed), "items": len(items), "shot_pool": len(pool),
              "gold_edge_whitespace_removed": sum(x["raw"] != x["gold"] for x in chosen),
              "prompt_bytes": pct([len(x["context"].encode("utf-8")) for x in items]), "gold_bytes": pct([len(x["gold"].encode("utf-8")) for x in items]),
              "categories": len({x["stratum"] for x in items}), "samples": [{"id": x["id"], "prompt": x["context"], "gold": x["gold"]} for x in items[:3]]}
    return items, report


def fetch(repo: str, revision: str, config: str):
    """The config's one parquet file at the pinned revision (Hugging Face hub; call after `hf_online_setup`), read whole."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    every = list_repo_files(repo, repo_type="dataset", revision=revision)
    files = [f for f in every if f.endswith(".parquet") and config in f.split("/")[:-1] + [f.split("/")[-1].split("-")[0]]]
    assert len(files) == 1, f"{repo}@{revision} {config}: parquet files {files} among {every}"
    path = hf_hub_download(repo, files[0], repo_type="dataset", revision=revision)
    return pd.read_parquet(path), files[0]
