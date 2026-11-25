"""The stop rule's effect (no model). Every decode stops once len(gold) bytes are out and is scored on its first len(gold) bytes, so an
output whose first bytes equal the gold but whose word goes on (gold ' ja', written ' jan': the word copied, not edited) is scored right.
A token model's last token often runs past the gold, so its banked text shows what came next: strictly right if the text after the gold
is empty or starts with the closing quote (`"` after Yes/No, ` "` after a spaced answer), strictly wrong if it starts with anything else.
A byte model stops at exactly len(gold) bytes, so its banked text cannot show it; F's stored published rows carry `strict_correct`
(decoded through the closing quote) and give its rate.

Data: join/join_{1,2}/out/decodes.jsonl; olora/olora_2/out/lr3e-4/decodes.jsonl; bank dev/published; smoke/rehearsal_2/.../items_bases.F.parquet.
    python audit_strict.py <DATA> <out.json>
"""
import collections
import json
import sys

import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
load = lambda p: [json.loads(x) for x in open(p)]     # noqa: E731
src = {x["id"]: x for f in ("dev", "published") for x in load(f"{DATA}/bank/{f}.jsonl")}


def strict(gold: str, gen: bytes):
    g = gold.encode()
    if gen[:len(g)] != g:
        return "wrong"
    rest = gen[len(g):]
    close = b' "' if gold.startswith(" ") else b'"'
    if not rest:
        return "right_unknown_after"
    return "right" if rest.startswith(close[:len(rest)]) else "strict_wrong"


def run(rows, label):
    by = collections.defaultdict(list)
    for r in rows:
        if "generated" in r:
            by[r.get("condition", label)].append(r)
    out = {}
    for c, rs in by.items():
        cls = collections.Counter(strict(src[r["id"]]["gold"], r["generated"].encode("latin-1")) for r in rs)
        per = collections.defaultdict(collections.Counter)
        for r in rs:
            per[src[r["id"]]["task"]][strict(src[r["id"]]["gold"], r["generated"].encode("latin-1"))] += 1
        tasks = sorted(per)
        lenient = np.mean([(per[t]["right"] + per[t]["right_unknown_after"] + per[t]["strict_wrong"]) / sum(per[t].values()) for t in tasks])
        strict_mean = np.mean([(per[t]["right"] + per[t]["right_unknown_after"]) / sum(per[t].values()) for t in tasks])
        out[c] = {"classes": dict(cls), "mean_12_lenient": round(float(lenient), 4), "mean_12_strict_wrong_counted_wrong": round(float(strict_mean), 4),
                  "strict_wrong_by_task": {t: per[t]["strict_wrong"] for t in tasks if per[t]["strict_wrong"]},
                  "examples": [(r["id"], src[r["id"]]["gold"], r["generated"]) for r in rs
                               if strict(src[r["id"]]["gold"], r["generated"].encode("latin-1")) == "strict_wrong"][:6]}
    return out


res = {"join_1": run(load(f"{DATA}/join/join_1/out/decodes.jsonl"), None),
       "join_2": run(load(f"{DATA}/join/join_2/out/decodes.jsonl"), None),
       "olora_2_lr3e-4": run(load(f"{DATA}/olora/olora_2/out/lr3e-4/decodes.jsonl"), "lora")}
# del_char: the deleted letter is the word's last letter and occurs only there, so the gold is the word minus its last letter and a copy
# of the word passes the stop rule
fb = pd.read_parquet(f"{DATA}/rows/F_pub_bases.parquet")
fb = fb[fb.task.isin(["del_char", "ins_char", "sub_char", "swap_char", "spell_inverse", "spell", "contains_char"])]
res["F_published_bases_strict"] = {t: {"n": int(len(g)), "lenient": int(g.correct.sum()), "strict": int(g.strict_correct.sum()),
                                       "lenient_not_strict": int((g.correct & ~g.strict_correct).sum())} for t, g in fb.groupby("task")}


def copy_passes(x):
    """del_char items where the word minus its last letter is the gold (a copy of the word passes the stop rule)."""
    return x["task"] == "del_char" and x["gold"].strip(" ") == x["word_or_sentence"][:-1]


for run_name in ("join_1", "join_2"):
    met = json.load(open(f"{DATA}/join/{run_name}/out/metrics.json"))["steps"]["items"]["ids"]
    res[f"{run_name}_del_char_last_letter_items"] = sum(copy_passes(src[i]) for i in met)
json.dump(res, open(OUT, "w"), indent=1)
for k, v in res.items():
    if isinstance(v, dict) and k != "F_published_bases_strict":
        for c, r in v.items():
            print(k, c, r["classes"], "lenient", r["mean_12_lenient"], "strict", r["mean_12_strict_wrong_counted_wrong"], r["strict_wrong_by_task"])
    else:
        print(k, v)
