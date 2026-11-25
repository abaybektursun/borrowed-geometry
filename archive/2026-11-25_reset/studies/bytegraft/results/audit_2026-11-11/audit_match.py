"""Audit of the match connection (bench questions 2, 3, 5) from the stored per-item texts (no model): re-score each condition from
`generated` against gold (prefix rule, generated[:len(gold)] == gold), compare with the stored tables, compare the connection's answers
with the match classifier alone (sign of match - theta), check the item sets, and recompute the assembled dev mean (question 3) from F's
stored dev rows and the connected request's texts.

Data: studies/bytegraft/results/bench_q1/{match_contains2,match_contains_o,assembled_f1}.json (repo); bench/bench_1/out/
r1794356390815204000_6515df40/result.json (question 3's connected decodes); explore/explore_pre_3/out/F_dev/items.parquet;
bank/smoke_7/season_1/{dev,published}.jsonl; bench/bench_1/wires/match_contains_o.npz.
    python audit_match.py <DATA> <REPO_RESULTS_BENCH_Q1> <out.json>
"""
import collections
import json
import sys

import numpy as np
import pandas as pd

DATA, Q1, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
rng = np.random.default_rng(17)
load = lambda p: [json.loads(x) for x in open(p)]     # noqa: E731
dev = {x["id"]: x for x in load(f"{DATA}/bank/dev.jsonl")}
pub = {x["id"]: x for x in load(f"{DATA}/bank/published.jsonl")}
out = {}


def ci(v):
    v = np.asarray(v, float)
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


for name in ("match_contains2", "match_contains_o"):
    d = json.load(open(f"{Q1}/{name}.json"))
    theta_by_arm = {}
    rec = {}
    for arm, a in d["test"].items():
        items = a["items"]
        theta = a.get("theta", d.get("theta"))
        conds = [k for k in items[0] if isinstance(items[0][k], dict) and "generated" in items[0][k]]
        res = {}
        for c in conds:
            mine = [x[c]["generated"][:len(x["gold"])] == x["gold"] for x in items]
            stored = a["free_running"]["table"].get(c, {}).get("mean")
            res[c] = {"recomputed": ci(mine), "stored_free_running": stored}
        clf = [(x["match_value"] > theta) == (x["gold"] == "Yes") for x in items]
        conn = [x["match"]["generated"][:len(x["gold"])] == x["gold"] for x in items]
        agree = sum(((x["match_value"] > theta) == x["match"]["generated"].startswith("Yes")) for x in items)
        rec[arm] = {"n": len(items), "theta": theta, "strength": a.get("strength"), "conditions": res, "classifier_alone": ci(clf),
                    "connection_answer_equals_classifier_sign": agree,
                    "yes_gold": sum(x["gold"] == "Yes" for x in items),
                    "none_answers": dict(collections.Counter(x["none"]["generated"][:3].rstrip('"\n') for x in items)),
                    "constant_answers": dict(collections.Counter(x["constant"]["generated"][:3].rstrip('"\n') for x in items)),
                    "random_dir_answers": dict(collections.Counter(x["random_direction"]["generated"][:3].rstrip('"\n') for x in items)),
                    "wrong_samples": [{"id": x["id"], "tail": x["prompt_tail"][-40:], "gold": x["gold"], "match": round(x["match_value"], 3),
                                       "gen": x["match"]["generated"]} for x in items if not x["match"]["generated"].startswith(x["gold"])][:5],
                    "right_samples": [{"id": x["id"], "tail": x["prompt_tail"][-40:], "gold": x["gold"], "match": round(x["match_value"], 3),
                                       "none": x["none"]["generated"], "gen": x["match"]["generated"]} for x in items if x["match"]["generated"].startswith(x["gold"])][:5]}
        # how many items lie near theta (the classifier's margin)
        mv = np.array([x["match_value"] for x in items])
        rec[arm]["items_within_0.02_of_theta"] = int((abs(mv - theta) < 0.02).sum())
        ids = [x["id"] for x in items]
        rec[arm]["ids_distinct"] = len(set(ids))
    out[name] = rec

# item sets of question 2's second version
z = np.load(f"{DATA}/bench_wires/match_contains_o.npz")
test_ids = [str(i) for i in z["test_ids"]]
fit_words = set(str(w) for w in z["read_fit_words"])
test_words = [pub[i]["word_or_sentence"] for i in test_ids]
dev_cc_words = {x["word_or_sentence"] for x in dev.values() if x["task"] == "contains_char"}
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0] if "/" in sys.argv[0] else ".")
from audit_common import stem     # noqa: E402
out["items_q2v2"] = {"test_n": len(test_ids), "test_words_distinct": len(set(test_words)),
                     "test_word_in_read_fit": sum(w in fit_words for w in test_words),
                     "test_stem_in_read_fit": sum(stem(w) in {stem(u) for u in fit_words} for w in test_words),
                     "test_word_in_dev": sum(w in dev_cc_words for w in test_words),
                     "test_stem_in_dev": sum(stem(w) in {stem(u) for u in dev_cc_words} for w in test_words),
                     "test_all_published_contains_char": all(pub[i]["task"] == "contains_char" for i in test_ids),
                     "read_fit_words_in_dev": len(fit_words & dev_cc_words),
                     "test_word_lengths": dict(collections.Counter("1-3" if len(w) <= 3 else "4-10" if len(w) <= 10 else "11+" for w in test_words))}

# question 3: F alone from stored dev rows; F + connection from the connected request
fd = {r["id"]: r for r in pd.read_parquet(f"{DATA}/rows/F_dev.parquet").to_dict("records")}
conn = json.load(open(f"{DATA}/bench1/connected_result.json"))
by_prompt = collections.defaultdict(list)
for i, x in dev.items():
    by_prompt[x["context"]].append(i)
f_alone = {i: bool(r["correct"]) for i, r in fd.items()}
f_alone_rescored = {i: bytes(r["generated"]) == dev[i]["gold"].encode() for i, r in fd.items()}
own = dict(f_alone)
vec_of = collections.Counter()
for op, r in zip(conn["request"], conn["results"]):
    ids = by_prompt[op["prompt"]]
    assert len(ids) == 1, op["prompt"][-60:]
    vec = op["edits"][0]["vectors"]["npz"]
    vec_of[vec[:2]] += 1
    if op["model"] == "F" and vec.startswith("v") and "sp" not in vec:
        pass
# which vectors are F's own direction: the script names them; count ops per item
ops_per_item = collections.Counter(by_prompt[op["prompt"]][0] for op in conn["request"])
out["q3_connected_request"] = {"ops": len(conn["request"]), "items": len(ops_per_item), "ops_per_item": dict(collections.Counter(ops_per_item.values())),
                               "vector_names_prefix": dict(vec_of), "tasks": dict(collections.Counter(dev[i]["task"] for i in ops_per_item))}
tasks = sorted({x["task"] for x in dev.values()})
out["q3_F_alone_mean"] = round(100 * float(np.mean([np.mean([f_alone[i] for i in dev if dev[i]["task"] == t]) for t in tasks])), 2)
out["q3_F_alone_rescore_differ"] = [i for i in fd if f_alone[i] != f_alone_rescored[i]]
out["q3_F_alone_per_task"] = {t: float(np.mean([f_alone[i] for i in dev if dev[i]["task"] == t])) for t in tasks}
af = json.load(open(f"{Q1}/assembled_f1.json"))
out["q3_stored_per_task_F+own"] = {t: af["per_task"][t]["F+own"]["mean"] for t in tasks}
out["q3_mean_with_contains_char_at_heldout_0.96"] = round(100 * float(np.mean([0.96 if t == "contains_char" else af["per_task"][t]["F+own"]["mean"] for t in tasks])), 2)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1)[:9000])
