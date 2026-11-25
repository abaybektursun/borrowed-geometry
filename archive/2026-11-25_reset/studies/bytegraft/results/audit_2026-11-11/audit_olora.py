"""Audit of olora_2 from its stored decodes (no model): re-score the LoRA's texts with token_decode's rule (generated[:len(gold)] ==
gold, bytes), recompute both means on join_1's 340 items and on all 1,200 dev items, the paired difference against join_1's all-heads
join with an independent bootstrap, with and without the stem-overlap items; samples.

Data: results/bytegraft/olora/olora_2/out/{metrics.json,unit_overlaps.jsonl,lr3e-4/decodes.jsonl,lr1e-4/decodes.jsonl};
join/join_1/out/{decodes.jsonl,metrics.json}; bank/smoke_7/season_1/dev.jsonl.
    python audit_olora.py <DATA> <out.json>
"""
import collections
import json
import sys

import numpy as np

DATA, OUT = sys.argv[1], sys.argv[2]
WORD = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
rng = np.random.default_rng(11)
DRAWS = 10000
load = lambda p: [json.loads(x) for x in open(p)]     # noqa: E731
dev = {x["id"]: x for x in load(f"{DATA}/bank/dev.jsonl")}
join = collections.defaultdict(dict)
for r in load(f"{DATA}/join/join_1/out/decodes.jsonl"):
    join[r["condition"]][r["id"]] = r
ids = json.load(open(f"{DATA}/join/join_1/out/metrics.json"))["steps"]["items"]["ids"]
overl = load(f"{DATA}/olora/olora_2/out/unit_overlaps.jsonl")
stem_ids = sorted({i for o in overl for i in o["dev_ids"]} & set(ids))
out = {"stem_overlap_join_items": stem_ids, "n_stem_overlap_join_items": len(stem_ids),
       "overlap_rules": dict(collections.Counter(o["rule"] for o in overl)), "n_overlap_rows": len(overl),
       "overlap_dev_words": sorted({w for o in overl for w in o["dev_units"]})}


def table(flags, items, tasks, conds):
    idx = {t: np.array([k for k, i in enumerate(items) if dev[i]["task"] == t]) for t in tasks}
    draws = {t: rng.integers(0, len(v), (DRAWS, len(v))) for t, v in idx.items()}
    res = {}
    for c in conds:
        v = np.asarray(flags[c], dtype=float)
        per = np.stack([v[idx[t]][draws[t]].mean(1) for t in tasks]).mean(0)
        res[c] = {"mean": float(np.mean([v[idx[t]].mean() for t in tasks])), "lo": float(np.percentile(per, 2.5)), "hi": float(np.percentile(per, 97.5))}
    return res


for lr in ("lr3e-4", "lr1e-4"):
    rows = {r["id"]: r for r in load(f"{DATA}/olora/olora_2/out/{lr}/decodes.jsonl")}
    assert set(rows) == set(dev), lr
    mine = {i: r["generated"].encode("latin-1")[:len(dev[i]["gold"].encode())] == dev[i]["gold"].encode() for i, r in rows.items()}
    rec = {"n": len(rows), "rescore_differ": [i for i in rows if mine[i] != bool(rows[i]["correct"])]}
    flags = {"lora": [mine[i] for i in ids], "all": [bool(join["all"][i]["correct"]) for i in ids], "O": [bool(join["O"][i]["correct"]) for i in ids]}
    flags["lora_minus_all"] = [a - b for a, b in zip(flags["lora"], flags["all"])]
    tasks = sorted({dev[i]["task"] for i in ids})
    rec["join_items_12"] = table(flags, ids, tasks, ["lora", "all", "O", "lora_minus_all"])
    rec["join_items_word"] = table(flags, ids, WORD, ["lora", "all", "lora_minus_all"])
    keep = [k for k, i in enumerate(ids) if i not in stem_ids]
    sub = {c: [v[k] for k in keep] for c, v in flags.items()}
    rec["join_items_12_without_stem_items"] = table(sub, [ids[k] for k in keep], tasks, ["lora", "all", "lora_minus_all"])
    rec["per_task"] = {c: {t: round(float(np.mean([flags[c][k] for k, i in enumerate(ids) if dev[i]["task"] == t])), 3) for t in tasks}
                       for c in ("lora", "all")}
    rec["fixed_broken_vs_join"] = {"fixed": sum(a and not b for a, b in zip(flags["lora"], flags["all"])),
                                   "broken": sum(b and not a for a, b in zip(flags["lora"], flags["all"]))}
    alli = sorted(dev)
    rec["dev_1200"] = table({"lora": [mine[i] for i in alli]}, alli, sorted({dev[i]["task"] for i in alli}), ["lora"])["lora"]
    if lr == "lr3e-4":
        pick = lambda v: [v[k] for k in np.random.default_rng(2).choice(len(v), min(5, len(v)), replace=False)]    # noqa: E731
        r_ids = [i for i in ids if mine[i]]
        w_ids = [i for i in ids if not mine[i]]
        rec["samples"] = {k: [{"id": i, "prompt": dev[i]["context"].split("\n")[-1][-90:], "gold": dev[i]["gold"], "lora": rows[i]["generated"],
                               "join": join["all"][i]["generated"]} for i in pick(v)] for k, v in (("right", r_ids), ("wrong", w_ids))}
        # contains tasks: what the LoRA answers
        rec["yes_no"] = {t: dict(collections.Counter(rows[i]["generated"][:3].rstrip('"\n') for i in ids if dev[i]["task"] == t))
                         for t in ("contains_char", "contains_word")}
        rec["gold_yes"] = {t: sum(dev[i]["gold"] == "Yes" for i in ids if dev[i]["task"] == t) for t in ("contains_char", "contains_word")}
    out[lr] = rec

json.dump(out, open(OUT, "w"), indent=1)
for lr in ("lr3e-4", "lr1e-4"):
    r = out[lr]
    print(lr, "rescore differ", len(r["rescore_differ"]))
    for k in ("join_items_12", "join_items_word", "join_items_12_without_stem_items"):
        print(" ", k, {c: (round(v["mean"], 3), round(v["lo"], 3), round(v["hi"], 3)) for c, v in r[k].items()})
    print("  per task", r["per_task"])
    print("  fixed/broken vs join", r["fixed_broken_vs_join"], "dev_1200", r["dev_1200"])
print("stem items", out["n_stem_overlap_join_items"], out["overlap_rules"], out["n_overlap_rows"], out["overlap_dev_words"])
print(out["lr3e-4"]["yes_no"], out["lr3e-4"]["gold_yes"])
for k in ("right", "wrong"):
    for e in out["lr3e-4"]["samples"][k]:
        print(k[0], e["id"].split(":")[1], "|", e["prompt"], "| gold", repr(e["gold"]), "| lora", repr(e["lora"]), "| join", repr(e["join"]))
