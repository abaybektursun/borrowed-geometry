"""select_1: test counts and the three frozen differences recomputed from the two final-read parts' rows, asserted equal to the
combined metrics.

python3 -I recompute.py <final_a decodes.jsonl> <final_b decodes.jsonl> <combined_metrics.json> <published.jsonl> <out.json>
Host `main`, donor F, the 160 published edit items (del, ins, sub, swap word; 40 each). Right counts strict (re-scored from text and
gold) and lenient; A is the mean of the two agents' per-item scores; BB is the search method with the higher fit score. Paired
differences, mean of the four task means, intervals from 2,000 draws within task (random.Random(20261111)); the combined file's
interval beside.
"""
import json
import random
import sys

fa, fb, combined, published, out = sys.argv[1:6]
C = json.load(open(combined))["steps"]["results"]
bank = {json.loads(x)["id"]: json.loads(x) for x in open(published, encoding="utf-8")}
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
rows = {}
for path in (fa, fb):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        assert r["host"] == "main" and (r["condition"], r["id"]) not in rows
        rows[r["condition"], r["id"]] = r
names = sorted({c for c, _ in rows})
items = sorted({i for _, i in rows})
assert len(items) == 160 and all(bank[i]["task"] in EDIT for i in items) and len(rows) == 160 * len(names)


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


ans = lambda t: t.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()      # noqa: E731
st = {c: {i: float(rows[c, i]["correct"] in (True, "True")) for i in items} for c in names}
assert all(st[c][i] == strict(rows[c, i]["generated"], bank[i]["gold"]) for c in names for i in items)
le = {c: {i: float(ans(rows[c, i]["generated"]) == bank[i]["gold"].strip()) for i in items} for c in names}
for f in (st, le):
    f["A"] = {i: (f["agent_a"][i] + f["agent_b"][i]) / 2 for i in items}
right = {c: [int(sum(st[c][i] for i in items if bank[i]["task"] == t)) for t in EDIT] for c in names}
fit = C["fit_scores"]
BB = max(("random", "surrogate"), key=lambda n: fit[n])
assert BB == C["select"]["strict"]["BB"]
pos = {t: [i for i in items if bank[i]["task"] == t] for t in EDIT}
rng = random.Random(20261111)
draws = [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(2000)]


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


def paired(f, x, y):
    d = {i: f[x][i] - f[y][i] for i in items}
    mean = sum(sum(d[i] for i in p) / len(p) for p in pos.values()) / 4
    b = [sum(sum(d[i] for i in dr[t]) / len(dr[t]) for t in EDIT) / 4 for dr in draws]
    return {"mean": mean, "lo": pct(b, 2.5), "hi": pct(b, 97.5)}


diffs = {}
for y in (BB, "gradient_top16", "direct_top16"):
    diffs[f"A - {y}"] = {r: paired(f, "A", y) for r, f in (("strict", st), ("lenient", le))}
    job = C["select"]["strict"]["differences"][y]
    for r in ("strict", "lenient"):
        assert abs(diffs[f"A - {y}"][r]["mean"] - C["select"][r]["differences"][y]["mean"]) < 1e-12, (y, r)
    diffs[f"A - {y}"]["combined_interval"] = [job["lo"], job["hi"]]
for c in names:
    assert abs(sum(st[c].values()) / 160 - C["select"]["strict"]["accuracy"][c]["mean"]) < 1e-12, c
res = {"right_del_ins_sub_swap": right, "BB": BB, "fit_scores": fit, "differences": diffs,
       "strict_equals_lenient": st == le,
       "gradient_single_texts_equal": sum(rows["gradient_top16", i]["generated"] == rows["single_top16", i]["generated"] for i in items),
       "sentences": {k: C["select"]["strict"][k] for k in ("A_vs_BB", "A_vs_gradient", "A_vs_direct")}}
json.dump(res, open(out, "w"), indent=1)
for c in names:
    print(c, right[c], sum(right[c]), round(sum(right[c]) / 160, 4))
for k, v in diffs.items():
    print(k, [round(v["strict"][x], 4) for x in ("mean", "lo", "hi")], v["combined_interval"])
print(res["strict_equals_lenient"], res["gradient_single_texts_equal"], res["sentences"])
