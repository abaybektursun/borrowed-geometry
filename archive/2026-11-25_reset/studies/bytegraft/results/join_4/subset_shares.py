"""join_4: the two checks fixed in GRAFT.md step 16 before the launch.

python3 subset_shares.py <decodes.jsonl> <metrics.json> <out.json>
Inputs: s3 results/bytegraft/join/join_4/out/{decodes.jsonl,metrics.json}.
1. At the first step (the prompt alone, the same text in every condition) the carried-row share of `context` plus that of
   `deciding` must equal `all`'s on every item, or no reading is made.
2. share(x) = (x - O) / (all - O) on strict flags, for the 12-task mean and the word-task mean, on all 480 items and on the items
   whose last prompt row is carried at the first step; bootstrap over items within task, 2,000 draws, O, all and x drawn together.
Also: the strict means recomputed from the rows against metrics.json.
"""
import collections
import json
import random
import sys

decodes, metrics, out = sys.argv[1:4]
rows = [json.loads(line) for line in open(decodes, encoding="utf-8").read().split("\n") if line]
by = collections.defaultdict(dict)
for row in rows:
    by[row["id"]][row["condition"]] = row
assert len(by) == 480
m = json.load(open(metrics))
stored = m["steps"]["results"]["accuracy"]
tasks = sorted({c["O"]["task"] for c in by.values()})
word = [t for t in tasks if t.endswith("_word")]
joins = ["context", "deciding", "deciding_late", "deciding_early"]

worst = 0.0
last_carried = {}
for item, c in by.items():
    first = {k: c[k]["steps"][0] for k in ("all", "context", "deciding")}
    worst = max(worst, abs(first["all"]["carried_share"] - first["context"]["carried_share"] - first["deciding"]["carried_share"]))
    assert first["context"]["last_carried"] is False
    assert first["all"]["last_carried"] == first["deciding"]["last_carried"]
    last_carried[item] = bool(first["all"]["last_carried"])
assert worst < 1e-12, worst


def mean(items, cond, group):
    per = collections.defaultdict(list)
    for i in items:
        per[by[i]["O"]["task"]].append(bool(by[i][cond]["correct"]))
    return sum(sum(per[t]) / len(per[t]) for t in group if per[t]) / len([t for t in group if per[t]])


def shares(items, group, draws=2000, seed=0):
    rng = random.Random(seed)
    per = collections.defaultdict(list)
    for i in items:
        if by[i]["O"]["task"] in group:
            per[by[i]["O"]["task"]].append(i)
    res = {}
    gain = mean(items, "all", group) - mean(items, "O", group)
    boot = collections.defaultdict(list)
    for _ in range(draws):
        sample = [rng.choice(ids) for ids in per.values() for _ in ids]
        g = mean(sample, "all", group) - mean(sample, "O", group)
        if g <= 0:
            continue
        for k in joins:
            boot[k].append((mean(sample, k, group) - mean(sample, "O", group)) / g)
    for k in joins:
        b = sorted(boot[k])
        res[k] = {"share": (mean(items, k, group) - mean(items, "O", group)) / gain,
                  "lo": b[int(0.025 * len(b))], "hi": b[int(0.975 * len(b)) - 1]}
    return {"n_items": sum(len(v) for v in per.values()), "gain": gain, "O": mean(items, "O", group),
            "all": mean(items, "all", group), "shares": res}


everything = list(by)
subset = [i for i in everything if last_carried[i]]
for cond in ["O", "all", "F"] + joins:
    assert abs(mean(everything, cond, tasks) - stored["all"][cond]["mean"]["mean"]) < 1e-9, cond
    assert abs(mean(everything, cond, word) - stored["word"][cond]["mean"]["mean"]) < 1e-9, cond
result = {
    "first_step_partition_worst_gap": worst,
    "items_last_prompt_row_carried_at_first_step": len(subset),
    "by_task_last_row_carried": {t: sum(last_carried[i] for i in everything if by[i]["O"]["task"] == t) for t in tasks},
    "all_items": {"12_tasks": shares(everything, tasks), "word_tasks": shares(everything, word)},
    "subset_last_row_carried": {"12_tasks": shares(subset, tasks), "word_tasks": shares(subset, word)},
    "text_equals_all": {k: sum(by[i][k]["generated"] == by[i]["all"]["generated"] for i in everything) for k in joins},
}
json.dump(result, open(out, "w"), indent=1)
print(json.dumps(result, indent=1))
