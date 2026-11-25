"""select_2: right counts and the frozen differences recomputed from the rows, asserted equal to select_2_final's metrics.json.

python3 -I recompute.py <select_2_final metrics.json> <select_2_final decodes.jsonl> <select_1_final_a decodes.jsonl>
                        <select_1_final_b decodes.jsonl> <pair_1 decodes.jsonl> <published.jsonl> <out.json>
Host `main`, donor F. Test: the 160 published edit items; the two scripted sets from select_2's rows, agent_a, agent_b and the
gradient top 16 from select_1's stored rows (agent_b's are not re-decoded by any gate, so its per-task counts and every difference
that uses it are checked here against the job). Fresh: `pair_1`'s 80 edit items; five sets from select_2's rows, `main` alone from
pair_1's `O` rows. Strict re-scored from text and gold; A is the per-item mean of the two agents; S is the scripted arm with the higher
fit score. Intervals from 2,000 draws within task (random.Random(20261111)); the job's interval beside.
"""
import json
import random
import sys

metrics, d2, d1a, d1b, dpair, published, out = sys.argv[1:8]
m = json.load(open(metrics))
assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 7
R = m["steps"]["results"]["select2"]
bank = {json.loads(x)["id"]: json.loads(x) for x in open(published, encoding="utf-8")}
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


rows = {"test": {}, "fresh": {}}
for line in open(d2, encoding="utf-8"):
    r = json.loads(line)
    assert (r["condition"], r["id"]) not in rows[r["set"]]
    rows[r["set"]][r["condition"], r["id"]] = r
for path in (d1a, d1b):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["condition"] in ("agent_a", "agent_b", "gradient_top16"):
            rows["test"][r["condition"], r["id"]] = r
fresh_ids = sorted({i for _, i in rows["fresh"]})
for line in open(dpair, encoding="utf-8"):
    r = json.loads(line)
    if r["condition"] == "O" and r["id"] in fresh_ids:
        rows["fresh"]["none", r["id"]] = r
items = {s: sorted({i for _, i in rows[s]}) for s in rows}
assert len(items["test"]) == 160 and len(items["fresh"]) == 80 and not set(items["test"]) & set(items["fresh"])
assert all(bank[i]["task"] in EDIT for s in items for i in items[s])
names = {s: sorted({c for c, _ in rows[s]}) for s in rows}
assert all(len(rows[s]) == len(items[s]) * len(names[s]) for s in rows)
st = {s: {c: {i: float(strict(rows[s][c, i]["generated"], bank[i]["gold"])) for i in items[s]} for c in names[s]} for s in rows}
assert all(st[s][c][i] == float(rows[s][c, i]["correct"] in (True, "True")) for s in rows for c in names[s] for i in items[s]
           if "correct" in rows[s][c, i])
right = {s: {c: {t: int(sum(st[s][c][i] for i in items[s] if bank[i]["task"] == t)) for t in EDIT} for c in names[s]} for s in rows}
for s in rows:
    for c in names[s]:
        assert right[s][c] == R["strict"][s]["right"][c], (s, c)
fit = m["steps"]["results"]["fit_scores"]
S = max(("script_direct", "script_columns"), key=lambda n: fit[n])
assert S == R["strict"]["test"]["S"] == R["strict"]["fresh"]["S"]
for s in rows:
    st[s]["A"] = {i: (st[s]["agent_a"][i] + st[s]["agent_b"][i]) / 2 for i in items[s]}
rng = random.Random(20261111)


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


def paired(s, x, y, job):
    pos = {t: [i for i in items[s] if bank[i]["task"] == t] for t in EDIT}
    d = {i: st[s][x][i] - st[s][y][i] for i in items[s]}
    mean = sum(sum(d[i] for i in p) / len(p) for p in pos.values()) / 4
    b = [sum(sum(d[rng.choice(p)] for _ in p) / len(p) for p in pos.values()) / 4 for _ in range(2000)]
    assert abs(mean - job["mean"]) < 1e-12, (s, x, y)
    return {"mean": mean, "lo": pct(b, 2.5), "hi": pct(b, 97.5), "job_interval": [job["lo"], job["hi"]],
            "only_x": sum(v > 0 for v in d.values()), "only_y": sum(v < 0 for v in d.values())}


diffs = {"test A - S": paired("test", "A", S, R["strict"]["test"]["difference"]),
         "fresh A - S": paired("fresh", "A", S, R["strict"]["fresh"]["difference"]),
         "fresh A - gradient_top16": paired("fresh", "A", "gradient_top16", R["strict"]["fresh"]["gradient_difference"])}
sets = m["steps"]["results"]["sets"]
key = lambda n: {tuple(h) for h in sets[n]["set"]}      # noqa: E731
overlap = {a: {b: len(key(a) & key(b)) for b in ("agent_a", "agent_b", "gradient_top16")} for a in ("script_direct", "script_columns")}
assert overlap == m["steps"]["results"]["overlap"]
res = {"right": right, "S": S, "fit_scores": fit, "differences_strict": diffs, "overlap": overlap,
       "sentences": m["steps"]["summary"]["sentences"]}
json.dump(res, open(out, "w"), indent=1)
for s in rows:
    print(s, {c: sum(v.values()) for c, v in right[s].items()})
for k, v in diffs.items():
    print(k, [round(v[x], 4) for x in ("mean", "lo", "hi")], v["job_interval"], v["only_x"], v["only_y"])
print(overlap)
