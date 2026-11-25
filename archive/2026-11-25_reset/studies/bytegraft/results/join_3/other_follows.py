"""join_3: does the text of each join follow the item itself or the item whose F writes were carried?

python3 other_follows.py <decodes.jsonl> <metrics.json> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/join_3/out/{decodes.jsonl,metrics.json}; bank/smoke_7/season_1/published.jsonl.
Per item and condition: the generated text before the first double quote, stripped, is compared with the item's own gold and
with the gold of its "other" item (metrics.json steps.items.others) by difflib.SequenceMatcher ratio; the larger wins.
Also recomputes the strict accuracy of every condition from the stored flags, to be laid beside metrics.json.
"""
import collections
import difflib
import json
import sys

decodes, metrics, published, out = sys.argv[1:5]


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8").read().split("\n") if line]


gold = {x["id"]: x["gold"] for x in jsonl(published)}
m = json.load(open(metrics))
others = m["steps"]["items"]["others"]
by = collections.defaultdict(dict)
for row in jsonl(decodes):
    by[row["id"]][row["condition"]] = row
assert len(by) == 480 and all(len(c) == 8 for c in by.values())

tasks = sorted({c["O"]["task"] for c in by.values()})
conditions = ["O", "all", "S", "S_scaled", "other", "F", "O+P0"]
follow = {t: collections.Counter() for t in tasks}
strict = {c: {t: [] for t in tasks} for c in conditions}
for item, conds in by.items():
    task = conds["O"]["task"]
    assert gold[others[item]["id"]] == others[item]["gold"]
    own, other = gold[item].strip(), others[item]["gold"].strip()
    assert own != other
    for c in conditions:
        strict[c][task].append(bool(conds[c]["correct"]))
    for c in ("other", "all", "S_scaled"):
        text = conds[c]["generated"].split('"')[0].strip()
        a = difflib.SequenceMatcher(None, text, other).ratio()
        b = difflib.SequenceMatcher(None, text, own).ratio()
        follow[task][f"{c}:{'other' if a > b else 'own' if b > a else 'tie'}"] += 1
    follow[task]["other:equals_other_gold_exactly"] += conds["other"]["generated"].split('"')[0].strip() == other
    follow[task]["n"] += 1

total = collections.Counter()
for t in tasks:
    total.update(follow[t])
word = [t for t in tasks if t.endswith("_word")]
means = {c: {"mean_12": sum(sum(v) / len(v) for v in strict[c].values()) / len(tasks),
             "mean_word": sum(sum(strict[c][t]) / len(strict[c][t]) for t in word) / len(word)} for c in conditions}
stored = m["steps"]["results"]["accuracy"]
for c in conditions:
    assert abs(means[c]["mean_12"] - stored["all"][c]["mean"]["mean"]) < 1e-9, c
    assert abs(means[c]["mean_word"] - stored["word"][c]["mean"]["mean"]) < 1e-9, c
json.dump({"follow_by_task": {t: dict(follow[t]) for t in tasks}, "follow_total": dict(total),
           "strict_means_recomputed_from_rows": means}, open(out, "w"), indent=1)
print(json.dumps({"follow_total": dict(total), "strict_means": means}, indent=1))
