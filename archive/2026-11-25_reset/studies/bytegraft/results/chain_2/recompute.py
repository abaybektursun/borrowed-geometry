"""chain_2: the entry's numbers recomputed from the stored rows, asserted equal to metrics.json.

python3 -I recompute.py <chain_2 metrics.json> <chain_2 decodes.jsonl> <published.jsonl> <out.json>
Per model (F, O) and condition (direct, s1, s2_oracle, s3_oracle, chain_s2, chain) on the 160 items (ins, del, sub, swap char, 40 each):
right counts, strict re-scored from text and gold and lenient; chain − direct with a paired interval (2,000 draws within task,
random.Random(20261111)); the chain's wrong answers equal to the unedited word; the stage where a wrong chain's first error enters,
by the stored strict flags (the job's rule) and by whether the text passed on equals the true sequence (review C1).
"""
import collections
import json
import random
import sys

metrics, decodes, published, out = sys.argv[1:5]
m = json.load(open(metrics))
assert m["status"] == "ok" and all(m["steps"]["summary"]["gates"].values()) and len(m["steps"]["summary"]["gates"]) == 5
R = m["steps"]["results"]["chain"]
word = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    word[r["id"]] = r["word_or_sentence"]
rows = collections.defaultdict(dict)
for line in open(decodes, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        assert r["id"] not in rows[(r["model"], r["condition"])]
        rows[(r["model"], r["condition"])][r["id"]] = r
TASKS = ["ins_char", "del_char", "sub_char", "swap_char"]
CONDS = ["direct", "s1", "s2_oracle", "s3_oracle", "chain_s2", "chain"]
ids = sorted(rows[("F", "direct")])
assert len(ids) == 160 and all(set(rows[k]) == set(ids) for k in rows)
task = {i: rows[("F", "direct")][i]["task"] for i in ids}


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


def passed(text):
    a = answer(text)
    a = a[1:] if a.startswith(" ") else a
    return a[:-1] if a.endswith(" ") else a


flag = lambda v: v in (True, "True")      # noqa: E731
right = {"strict": {}, "lenient": {}}
for k, rs in rows.items():
    right["strict"][k] = {i: flag(r["correct"]) for i, r in rs.items()}
    assert {i: strict(r["generated"], r["gold"]) for i, r in rs.items()} == right["strict"][k], k
    right["lenient"][k] = {i: answer(r["generated"]).strip() == r["gold"].strip() for i, r in rs.items()}
    assert right["lenient"][k] == {i: flag(r["lenient"]) for i, r in rs.items()}, k
mean = lambda v: sum(sum(v[i] for i in ids if task[i] == t) / 40 for t in TASKS) / 4      # noqa: E731
rng = random.Random(20261111)
pos = {t: [i for i in ids if task[i] == t] for t in TASKS}
DR = [{t: [rng.choice(p) for _ in p] for t, p in pos.items()} for _ in range(2000)]


def pct(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


models = {}
for mo in ("F", "O"):
    counts = {c: {t: sum(right["strict"][(mo, c)][i] for i in pos[t]) for t in TASKS} for c in CONDS}
    assert counts == R[mo]["right"], mo
    d = {i: right["strict"][(mo, "chain")][i] - right["strict"][(mo, "direct")][i] for i in ids}
    boot = [sum(sum(d[i] for i in dr[t]) / 40 for t in TASKS) / 4 for dr in DR]
    job = R[mo]["chain_minus_direct"]["strict"]["mean"]
    assert abs(mean(d) - job["mean"]) < 1e-12
    wrong = [i for i in ids if not right["strict"][(mo, "chain")][i]]
    by_flag, by_text = collections.Counter(), collections.Counter()
    for i in wrong:
        s1, s2 = rows[(mo, "s1")][i], rows[(mo, "chain_s2")][i]
        by_flag[(task[i], "s1" if not right["strict"][(mo, "s1")][i] else "s2" if not right["strict"][(mo, "chain_s2")][i] else "s3")] += 1
        ok1 = passed(s1["generated"]) == s1["gold"].strip()
        ok2 = passed(s2["generated"]) == s2["gold"].strip()
        by_text[(task[i], "s1" if not ok1 else "s2" if not ok2 else "s3")] += 1
    fe_flag = {t: {s: by_flag[(t, s)] for s in ("s1", "s2", "s3") if by_flag[(t, s)]} for t in TASKS}
    assert fe_flag == R[mo]["first_error"], (mo, fe_flag)
    rev = {t: sum(answer(rows[(mo, "chain")][i]["generated"]).strip() == word[i] for i in wrong if task[i] == t) for t in TASKS}
    assert rev == R[mo]["chain_reverts_to_word"], mo
    models[mo] = {"right": counts, "means": {c: {r: mean(right[r][(mo, c)]) for r in right} for c in CONDS},
                  "chain_minus_direct": {"mean": mean(d), "lo": pct(boot, 2.5), "hi": pct(boot, 97.5), "job_interval": [job["lo"], job["hi"]]},
                  "first_error_by_strict_flag": fe_flag,
                  "first_error_by_passed_text": {t: {s: by_text[(t, s)] for s in ("s1", "s2", "s3") if by_text[(t, s)]} for t in TASKS},
                  "chain_wrong": {t: sum(task[i] == t for i in wrong) for t in TASKS}, "chain_reverts_to_word": rev}
    for c in CONDS:
        assert abs(models[mo]["means"][c]["strict"] - R[mo]["accuracy"][c]["strict"]["mean"]["mean"]) < 1e-12, (mo, c)


def sample(i):
    return {"id": i, "word": word[i], **{c: {"question_tail": rows[("F", c)][i]["question"][-70:], "gold": rows[("F", c)][i]["gold"],
                                             "text": rows[("F", c)][i]["generated"], "strict": right["strict"][("F", c)][i]} for c in CONDS}}


samples = {"F_chain_right": sample(next(i for i in ids if right["strict"][("F", "chain")][i])),
           "F_chain_wrong_reverts": sample(next(i for i in ids if not right["strict"][("F", "chain")][i]
                                                and answer(rows[("F", "chain")][i]["generated"]).strip() == word[i]))}
json.dump({"items": len(ids), "models": models, "samples": samples, "sentences": m["steps"]["summary"]["sentences"],
           "checks": "5 gates true; strict and lenient flags re-scored equal the stored ones; right counts, means, chain − direct, "
                     "first-error stages by strict flag and reverts-to-word equal metrics.json"}, open(out, "w"), indent=1, ensure_ascii=False)
for mo, v in models.items():
    print(mo, {c: [v["right"][c][t] for t in TASKS] for c in CONDS}, v["chain_minus_direct"])
    print("  by flag", v["first_error_by_strict_flag"]); print("  by text", v["first_error_by_passed_text"])
