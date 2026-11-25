"""select_3 (GRAFT step 29): every number of the journal entry recomputed from the stored rows on S3.

python3 -I recompute.py <scratch folder for the S3 copies> <out.json>
Host `main`, donor F. Test: the 160 published edit items; fresh: `pair_1`'s 80 edit items. Rows: greedy and script_raw from
select_3_final; agent_a, agent_b, gradient_top16, direct_top16, random and surrogate from select_1's final read (test only);
script_columns and script_direct from select_2_final (and on the fresh items agent_a, agent_b and gradient_top16); none from join_3's `O` rows (test) and pair_1's `O` rows (fresh); all_256 from
join_4's `deciding` rows (test). Strict flags re-scored from text and gold; lenient is the text before the first quote, stripped.
Intervals by the job's method (bytegraft_join.task_draws and summarize at 3ba7f8f93: 2,000 draws per task, numpy default_rng([20261105,
sum of the task name's bytes]), items in the job's order, the 2.5 and 97.5 percentiles of the mean of task means).
"""
import collections
import json
import pathlib
import subprocess
import sys

import numpy as np

work, out = pathlib.Path(sys.argv[1]), sys.argv[2]
B = "s3://pg-lineage-769063704696/results/bytegraft/"
KEYS = ["select/select_3_final/out/metrics.json", "select/select_3_final/out/decodes.jsonl", "select/select_3_final_sets.json",
        "bench/select_3/out/scored.jsonl", "bench/select_3/out/metrics.json", "select/select_1_final_a/out/decodes.jsonl",
        "select/select_1_final_b/out/decodes.jsonl", "select/select_1_final_sets.json", "bench/select_1/out/scored.jsonl",
        "bench/select_1/out/references.json", "select/select_2_final/out/decodes.jsonl", "select/select_2_final_sets.json",
        "join/join_3/out/decodes.jsonl", "join/join_4/out/decodes.jsonl", "pair/pair_1/out/decodes.jsonl",
        "bank/smoke_7/season_1/published.jsonl"]
for k in KEYS:
    if not (work / k).exists():
        subprocess.run(["aws", "s3", "cp", B + k, str(work / k), "--profile", "fuelos", "--region", "us-east-1", "--only-show-errors"],
                       check=True)
J = lambda k: json.load(open(work / k))      # noqa: E731
L = lambda k: [json.loads(x) for x in open(work / k, encoding="utf-8") if x.strip()]      # noqa: E731
m = J("select/select_3_final/out/metrics.json")
assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 7
R = m["steps"]["results"]
bank = {x["id"]: x for x in L("bank/smoke_7/season_1/published.jsonl")}
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]

# rows, and the job's item order (its decode order)
rows = {"test": collections.defaultdict(dict), "fresh": collections.defaultdict(dict)}
order = {"test": [], "fresh": []}
for r in L("select/select_3_final/out/decodes.jsonl"):
    rows[r["set"]][r["condition"]][r["id"]] = r
    if r["condition"] == "greedy":
        order[r["set"]].append(r["id"])
for k in ("select/select_1_final_a/out/decodes.jsonl", "select/select_1_final_b/out/decodes.jsonl"):
    for r in L(k):
        rows["test"][r["condition"]][r["id"]] = r
for r in L("select/select_2_final/out/decodes.jsonl"):
    if r["condition"] in ("script_columns", "script_direct") or r["set"] == "fresh":
        rows[r["set"]][r["condition"]][r["id"]] = r
ids = {s: set(order[s]) for s in order}
assert len(order["test"]) == 160 and len(order["fresh"]) == 80 and not ids["test"] & ids["fresh"]
for r in L("join/join_3/out/decodes.jsonl"):
    if r["condition"] == "O" and r["id"] in ids["test"]:
        rows["test"]["none"][r["id"]] = r
for r in L("join/join_4/out/decodes.jsonl"):
    if r["condition"] == "deciding" and r["id"] in ids["test"]:
        rows["test"]["all_256"][r["id"]] = r
for r in L("pair/pair_1/out/decodes.jsonl"):
    if r["condition"] == "O" and r["id"] in ids["fresh"]:
        rows["fresh"]["none"][r["id"]] = r
assert all(set(rows[s][c]) == ids[s] for s in rows for c in rows[s]), {s: {c: len(v) for c, v in rows[s].items()} for s in rows}


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def lenient(text, gold):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip() == gold.strip()


fl = {rule: {s: {c: np.array([float(f(rows[s][c][i]["generated"], bank[i]["gold"])) for i in order[s]]) for c in rows[s]}
             for s in rows} for rule, f in (("strict", strict), ("lenient", lenient))}
for s in rows:
    for c in rows[s]:
        if "correct" in rows[s][c][order[s][0]]:
            assert (fl["strict"][s][c] == np.array([float(rows[s][c][i]["correct"] in (True, "True")) for i in order[s]])).all(), (s, c)


def draws(s):
    by = collections.defaultdict(list)
    for k, i in enumerate(order[s]):
        by[bank[i]["task"]].append(k)
    return {t: (np.array(v), np.random.default_rng([20261105, sum(t.encode())]).integers(0, len(v), (2000, len(v))))
            for t, v in sorted(by.items())}


def summ(s, v):
    dr = draws(s)
    per = [v[dr[t][0]][dr[t][1]].mean(1) for t in dr]
    mean = float(np.mean([v[dr[t][0]].mean() for t in dr]))
    m_ = np.mean(per, axis=0)
    return {"mean": mean, "lo": float(np.percentile(m_, 2.5)), "hi": float(np.percentile(m_, 97.5))}


res = {"right": {}, "accuracy": {}, "rule_differences": {}, "exploratory_differences": {}}
for s in rows:
    res["right"][s] = {c: {t: int(sum(fl["strict"][s][c][k] for k, i in enumerate(order[s]) if bank[i]["task"] == t)) for t in EDIT}
                       for c in rows[s]}
    for c in rows[s]:
        if c in R["select3"]["strict"][s]["right"]:
            assert res["right"][s][c] == R["select3"]["strict"][s]["right"][c], (s, c)
    res["accuracy"][s] = {c: sum(v.values()) / len(order[s]) for c, v in res["right"][s].items()}
for rule in ("strict", "lenient"):
    res["rule_differences"][rule] = {}
    for s in rows:
        f = fl[rule][s]
        A = (f["agent_a"] + f["agent_b"]) / 2
        d = {"greedy_minus_A": summ(s, f["greedy"] - A), "A_minus_raw": summ(s, A - f["script_raw"]), "A": summ(s, A)}
        for k in ("greedy_minus_A", "A_minus_raw", "A"):
            job = R["select3"][rule][s][k]
            assert abs(d[k]["mean"] - job["mean"]) < 1e-12 and abs(d[k]["lo"] - job["lo"]) < 1e-12 and abs(d[k]["hi"] - job["hi"]) < 1e-12, \
                (rule, s, k, d[k], job)
            d[k]["job"] = job
        res["rule_differences"][rule][s] = d
for s in rows:
    f = fl["strict"][s]
    res["exploratory_differences"][s] = {f"{x} - {y}": summ(s, f[x] - f[y]) for x, y in
                                         (("greedy", "gradient_top16"), ("greedy", "script_columns"), ("greedy", "agent_a"),
                                          ("gradient_top16", "script_raw"), ("script_columns", "script_raw"))}
    five = ("agent_a", "agent_b", "gradient_top16", "script_columns", "script_direct")
    anyfive = np.max([f[c] for c in five], axis=0)
    res.setdefault("greedy_only", {})[s] = int(((f["greedy"] == 1) & (anyfive == 0)).sum())
    res.setdefault("solved_by_one_of_five", {})[s] = int(anyfive.sum())

# greedy's path, budgets, fit scores
sc3 = L("bench/select_3/out/scored.jsonl")
by = collections.Counter(x["requester"] for x in sc3)
path = m["steps"]["checks"]["greedy_path"]
assert [q["scored"] for q in path] == [74 - k for k in range(1, 17)] and by["greedy"] == 1048 and by["script_raw"] == 60
pathv = [{"step": q["step"], "added": q["added"], "score": q["score"], "scored_at_step": q["scored"],
          "scored_cumulative": int(sum(p_["scored"] for p_ in path[:k + 1]))} for k, q in enumerate(path)]
gk = lambda st: tuple(sorted(map(tuple, st)))      # noqa: E731
logged = {}
for x in sc3:
    if x["requester"] == "greedy":
        logged[gk(x["set"])] = x["score"]
for q, p_ in zip(pathv, path):
    assert logged[gk(p_["set"])] == q["score"] and max(v for st, v in logged.items() if len(st) == q["step"]) == q["score"], q["step"]
fit = dict(R["fit_scores"])
s1 = J("select/select_1_final_sets.json")
sc1 = L("bench/select_1/out/scored.jsonl")
key = lambda st: tuple(sorted(map(tuple, st)))      # noqa: E731
fit["direct_top16"] = max(x["score"] for x in sc1 if key(x["set"]) == key(s1["direct_top16"]["set"]))
fit["surrogate"], fit["random"] = s1["surrogate"]["fit_score"], s1["random"]["fit_score"]
first_pass = {name: next(q["step"] for q in pathv if q["score"] > fit[name]) for name in ("agent_a", "agent_b", "script_columns")}
nine = ["greedy", "agent_a", "script_columns", "agent_b", "script_raw", "script_direct", "direct_top16", "surrogate", "random"]


def spearman(xs, ys):
    rx, ry = np.argsort(np.argsort(-np.array(xs))), np.argsort(np.argsort(-np.array(ys)))
    n = len(xs)
    return 1 - 6 * float(((rx - ry) ** 2).sum()) / (n * (n * n - 1))


six = [c for c in nine if c in res["right"]["fresh"]]
rank = {"nine_test": {"sets": nine, "fit": [fit[c] for c in nine], "right": [sum(res["right"]["test"][c].values()) for c in nine]},
        "six_fresh": {"sets": six, "fit": [fit[c] for c in six], "right": [sum(res["right"]["fresh"][c].values()) for c in six]}}
for v in rank.values():
    v["spearman"] = spearman(v["fit"], v["right"])

# single-head ranks of the added pool heads
refs = J("bench/select_1/out/references.json")["singles"]
srt = sorted(refs, key=lambda x: -x["score"])
rnk = {tuple(x["set"][0]): (k + 1, x["score"]) for k, x in enumerate(srt)}
top64 = {tuple(x["set"][0]) for x in srt[:64]}
added_pool = [tuple(h) for h in m["steps"]["checks"]["greedy_pool_added"]]
sets = R["sets"]
sets_all = {**{n: v["set"] for n, v in sets.items()}, **{n: s1[n]["set"] for n in ("direct_top16", "random", "surrogate")}}
taken = [{"head": list(h), "step": next(q["step"] for q in pathv if tuple(q["added"]) == h), "rank_alone": rnk[h][0], "score_alone": rnk[h][1],
          "in_sets": [n for n, st in sets_all.items() if n != "greedy" and h in {tuple(x) for x in st}]}
         for h in added_pool if h in {tuple(x) for x in sets["greedy"]["set"]}]
assert all(tuple(t["head"]) not in top64 for t in taken)
g = {tuple(x) for x in sets["greedy"]["set"]}
overlap = {n: len(g & {tuple(x) for x in st}) for n, st in sets_all.items() if n != "greedy"}
for n, v in R["overlap"].items():
    assert overlap[n] == v, n
res.update({"budgets": dict(by), "greedy_path": pathv, "greedy_first_pass": first_pass, "fit_scores": fit, "rank_order": rank,
            "pool_heads_taken": taken, "overlap_with_greedy": overlap, "sentences": m["steps"]["summary"]["sentences"],
            "greedy_falls": m["steps"]["checks"]["greedy_falls"], "greedy_prefix_steps": m["steps"]["checks"]["greedy_prefix_steps"]})
json.dump(res, open(out, "w"), indent=1)
for s in rows:
    print(s, {c: sum(v.values()) for c, v in res["right"][s].items()})
for rule in res["rule_differences"]:
    for s, d in res["rule_differences"][rule].items():
        print(rule, s, {k: [round(v[x], 4) for x in ("mean", "lo", "hi")] for k, v in d.items()})
for s, d in res["exploratory_differences"].items():
    print(s, {k: [round(v[x], 4) for x in ("mean", "lo", "hi")] for k, v in d.items()})
print("greedy only", res["greedy_only"], "one of five", res["solved_by_one_of_five"], "budgets", dict(by))
print("path", [(q["step"], q["added"], round(q["score"], 3), q["scored_cumulative"]) for q in pathv])
print("first pass", first_pass, "rank", {k: round(v["spearman"], 3) for k, v in rank.items()})
print("taken", taken)
print("overlap", overlap)
print("right per task test greedy, raw", res["right"]["test"]["greedy"], res["right"]["test"]["script_raw"], "fresh",
      res["right"]["fresh"]["greedy"], res["right"]["fresh"]["script_raw"])
