"""diff_3 Run H: the entry's numbers recomputed from the stored rows, asserted equal to metrics.json.

python3 -I recompute_h.py <diff_3h metrics.json> <diff_3h decodes.jsonl> <diff_2b decodes.jsonl> <published.jsonl> <out.json>
Host H (stage1-step1907359-tokens4001B), `join_3`'s 200 word items; `dF_proc` read from diff_2b's rows (known answer 42). Edit tasks
(del, ins, sub, swap word; 160 items, 80 on the subset): right counts strict (re-scored from text and gold) and lenient; paired
differences with intervals (2,000 draws within task, random.Random(20261111)), means asserted equal to `differences`; fixed and broken;
texts of `dR_11` and `PR_11` equal.
"""
import collections
import json
import random
import sys

metrics, decodes, d2b, published, out = sys.argv[1:6]
m = json.load(open(metrics))
assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 18
R = m["steps"]["results"]["diff3"]
H = "stage1-step1907359-tokens4001B"
ids = m["steps"]["items"]["ids"]
bank = {json.loads(x)["id"]: json.loads(x) for x in open(published, encoding="utf-8")}
rows = collections.defaultdict(dict)
for path, keep in ((decodes, None), (d2b, "dF_proc")):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["host"] == H and (keep is None or r["condition"] == keep):
            assert r["id"] not in rows[r["condition"]]
            rows[r["condition"]][r["id"]] = r
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
edit = [i for i in ids if bank[i]["task"] in EDIT]
assert len(edit) == 160


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


ans = lambda t: t.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()      # noqa: E731
st, le = {}, {}
for c, rs in rows.items():
    st[c] = {i: r["correct"] in (True, "True") for i, r in rs.items()}
    assert {i: strict(r["generated"], bank[i]["gold"]) for i, r in rs.items()} == st[c], c
    le[c] = {i: ans(r["generated"]) == bank[i]["gold"].strip() for i, r in rs.items()}
counts = {c: {"edit_items": sum(i in rows[c] for i in edit), "right": {t: sum(st[c][i] for i in edit if i in rows[c] and bank[i]["task"] == t)
                                                                       for t in EDIT}} for c in rows if not c.endswith("_reproduced")}
rng = random.Random(20261111)


def draws(xs):
    pos = {t: [i for i in xs if bank[i]["task"] == t] for t in EDIT}
    return [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(2000)]


sub = [i for i in edit if i in rows["dR_11_other"]]
DR = {160: draws(edit), 80: draws(sub)}


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def paired(x, y, flags):
    xs = [i for i in edit if i in rows[x] and i in rows[y]]
    d = {i: flags[x][i] - flags[y][i] for i in xs}
    mean = sum(sum(d[i] for i in xs if bank[i]["task"] == t) / sum(bank[i]["task"] == t for i in xs) for t in EDIT) / 4
    b = [sum(sum(d[i] for i in dr[t]) / len(dr[t]) for t in EDIT) / 4 for dr in DR[len(xs)]]
    return {"mean": mean, "lo": pct(b, 2.5), "hi": pct(b, 97.5), "items": len(xs),
            "fixed": sum(flags[x][i] and not flags[y][i] for i in xs), "broken": sum(flags[y][i] and not flags[x][i] for i in xs)}


differences = {}
for name in R["differences"]:
    x, y = name.split("-")
    differences[name] = {"strict": paired(x, y, st), "lenient": paired(x, y, le),
                         "job_interval": [R["differences"][name]["edit"]["strict"]["mean"]["lo"], R["differences"][name]["edit"]["strict"]["mean"]["hi"]]}
    for r, f in (("strict", st), ("lenient", le)):
        assert abs(differences[name][r]["mean"] - R["differences"][name]["edit"][r]["mean"]["mean"]) < 1e-12, (name, r)
res = {"counts_edit": counts, "differences_edit": differences,
       "dR_11_PR_11_texts_equal_edit": sum(rows["dR_11"][i]["generated"] == rows["PR_11"][i]["generated"] for i in edit),
       "subset_right": {c: sum(st[c][i] for i in sub) for c in ("O", "dR_11", "dR_11_other", "PR_11")},
       "dF_proc_reproduced_equal_diff_2b": sum(rows["dF_proc_reproduced"][i]["generated"] == rows["dF_proc"][i]["generated"]
                                               for i in rows["dF_proc_reproduced"]),
       "rotations": R["rotations"], "sentences": m["steps"]["summary"]["sentences"]}
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
print({c: (v["edit_items"], [v["right"][t] for t in EDIT]) for c, v in counts.items()})
for n, v in differences.items():
    print(n, [round(v["strict"][k], 4) for k in ("mean", "lo", "hi")], v["strict"]["fixed"], v["strict"]["broken"], v["job_interval"])
print(res["dR_11_PR_11_texts_equal_edit"], res["subset_right"], res["dF_proc_reproduced_equal_diff_2b"])
