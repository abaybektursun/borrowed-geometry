"""diff_4: the entry's numbers recomputed from the stored rows, asserted equal to metrics.json where the job printed them.

python3 -I recompute.py <diff_4 metrics.json> <diff_4 decodes.jsonl> <diff_3h decodes.jsonl> <published.jsonl> <out.json>
Host H. Edit tasks only (del, ins, sub, swap word): 160 of `join_3`'s items (H alone, dR_11, PR_11 from Run H's rows; dR_11_other from
diff_4's) and `pair_1`'s 80 fresh items (all four from diff_4's rows). Strict right counts re-scored from text and gold; paired
differences, mean of the four task means, intervals from 2,000 draws within task (random.Random(20261111)); the job's interval beside.
Adds the one difference the job did not print: dR_11 - dR_11_other on the 80 fresh items (step 26's reading line).
"""
import collections
import json
import random
import sys

metrics, decodes, d3h, published, out = sys.argv[1:6]
m = json.load(open(metrics))
assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 13
R = m["steps"]["results"]["diff4"]
H = "stage1-step1907359-tokens4001B"
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
bank = {json.loads(x)["id"]: json.loads(x) for x in open(published, encoding="utf-8")}
rows = {"200": collections.defaultdict(dict), "fresh": collections.defaultdict(dict)}
for line in open(decodes, encoding="utf-8"):
    r = json.loads(line)
    assert r["host"] == H and r["id"] not in rows[r["set"]][r["condition"]]
    rows[r["set"]][r["condition"]][r["id"]] = r
for line in open(d3h, encoding="utf-8"):
    r = json.loads(line)
    if r["host"] == H and r["condition"] in ("O", "dR_11", "PR_11"):
        assert r["id"] not in rows["200"][r["condition"]]
        rows["200"][r["condition"]][r["id"]] = r
reproduced = {c: sum(r["generated"] == rows["200"][c][i]["generated"] for i, r in rows["200"][c + "_reproduced"].items())
              for c in ("O", "dR_11", "PR_11")}
assert reproduced == {"O": 20, "dR_11": 20, "PR_11": 20}, reproduced
edit = {s: [i for i in rows[s]["dR_11_other"] if bank[i]["task"] in EDIT] for s in rows}
assert len(edit["200"]) == 160 and len(edit["fresh"]) == 80
assert all(set(edit[s]) <= set(rows[s][c]) for s in rows for c in ("O", "dR_11", "PR_11"))


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


st = {}
for s in rows:
    for c in ("O", "dR_11", "PR_11", "dR_11_other"):
        st[s, c] = {i: rows[s][c][i]["correct"] in (True, "True") for i in edit[s]}
        assert {i: strict(rows[s][c][i]["generated"], bank[i]["gold"]) for i in edit[s]} == st[s, c], (s, c)
right = {f"{s} {c}": sum(v.values()) for (s, c), v in st.items()}
rng = random.Random(20261111)


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (k - lo)


def paired(sets, x, y):
    d = {(s, i): st[s, x][i] - st[s, y][i] for s in sets for i in edit[s]}
    pos = {t: [k for k in d if bank[k[1]]["task"] == t] for t in EDIT}
    mean = sum(sum(d[k] for k in p) / len(p) for p in pos.values()) / 4
    b = [sum(sum(d[rng.choice(p)] for _ in p) / len(p) for p in pos.values()) / 4 for _ in range(2000)]
    return {"mean": mean, "lo": pct(b, 2.5), "hi": pct(b, 97.5), "items": len(d),
            "fixed": sum(v == 1 for v in d.values()), "broken": sum(v == -1 for v in d.values())}


names = {("fresh",): ["dR_11-O", "dR_11-PR_11", "PR_11-O", "dR_11_other-O", "dR_11-dR_11_other"],
         ("200",): ["dR_11-O", "dR_11-PR_11", "dR_11-dR_11_other"], ("200", "fresh"): ["dR_11-dR_11_other"]}
differences = {}
for sets, ns in names.items():
    for n in ns:
        key = {("fresh",): "fresh", ("200",): "200", ("200", "fresh"): "both"}[sets] + " " + n
        differences[key] = paired(sets, *n.split("-"))
        if key in R["differences"]:
            job = R["differences"][key]["edit"]["strict"]["mean"]
            assert abs(job["mean"] - differences[key]["mean"]) < 1e-12, key
            differences[key]["job_interval"] = [job["lo"], job["hi"]]
assert "fresh dR_11-dR_11_other" not in R["differences"]
res = {"right_edit": right, "reproduced_of_20": reproduced, "differences_edit_strict": differences,
       "rotation": R["rotation"], "sentences": m["steps"]["summary"]["sentences"]}
json.dump(res, open(out, "w"), indent=1)
print(right)
for k, v in differences.items():
    print(k, [round(v[x], 4) for x in ("mean", "lo", "hi")], v["fixed"], v["broken"], v.get("job_interval"))
