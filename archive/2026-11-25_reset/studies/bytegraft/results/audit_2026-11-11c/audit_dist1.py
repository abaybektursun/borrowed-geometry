"""Audit of dist_1 from its stored rows (AUDIT_2026-11-11c §2). Standard library only.

python3 -I audit_dist1.py <dist_1 decodes.jsonl> <dist_1 metrics.json> <join_3 decodes.jsonl> <published.jsonl> <out.json>

Flags re-scored from text and gold (strict and lenient as in audit_srows1.py). Intervals: 10,000 draws within task, seed fixed.
"Follows the item" is measured against a null: the same count with each item's sentence replaced by another item's sentence of the
same task (a fixed cyclic shift within the task, so no item is paired with itself).
"""
import collections
import json
import random
import re
import sys

dec_p, met_p, j3_p, pub_p, out_p = sys.argv[1:6]
TASKS = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
EDIT = TASKS[1:]
DRAWS = 10000
MAIN = "main"


def strict(text, gold):
    t = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


def lenient(text, gold):
    return answer(text).strip() == gold.strip()


def pct(v, q):
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def words(s):
    return re.findall(r"[a-z]+", s.lower())


bank = {}
for line in open(pub_p, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
m = json.load(open(met_p))
ids = m["steps"]["items"]["ids"]
rows = collections.defaultdict(dict)
for line in open(dec_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        h = r.get("host") or MAIN
        assert (h, r["condition"]) not in rows[r["id"]]
        rows[r["id"]][(h, r["condition"])] = r
j3 = collections.defaultdict(dict)
for line in open(j3_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        j3[r["id"]][r["condition"]] = r
HOSTS = [MAIN, "stage1-step1907359-tokens4001B", "stage1-step970000-tokens2035B", "stage1-step190000-tokens399B"]
C = ["O", "all", "S"]
task_of = {i: bank[i]["task"] for i in ids}
by_task = {t: [i for i in ids if task_of[i] == t] for t in TASKS}
rng = random.Random(20261111)
draw_idx = [{t: [rng.randrange(len(by_task[t])) for _ in by_task[t]] for t in TASKS} for _ in range(DRAWS)]


def mean_of(f):
    return sum(sum(f[i] for i in by_task[t]) / len(by_task[t]) for t in TASKS) / len(TASKS)


def boot(f):
    vals = [sum(sum(f[by_task[t][k]] for k in d[t]) / len(d[t]) for t in TASKS) / len(TASKS) for d in draw_idx]
    return {"mean": round(mean_of(f), 6), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


# the null partner: the next item of the same task (cyclic)
other = {}
for t in TASKS:
    v = by_task[t]
    for k, i in enumerate(v):
        other[i] = v[(k + 1) % len(v)]

per_host = {}
for h in HOSTS:
    fl = {r: {c: {i: (strict if r == "strict" else lenient)(rows[i][(h, c)]["generated"], bank[i]["gold"]) for i in ids} for c in C}
          for r in ("strict", "lenient")}
    stored_differ = {c: sum(fl["strict"][c][i] != (rows[i][(h, c)]["correct"] in (True, "True")) for i in ids) for c in C}
    acc = {r: {c: {"right_per_task": [sum(fl[r][c][i] for i in by_task[t]) for t in TASKS],
                   **boot({i: float(fl[r][c][i]) for i in ids})} for c in C} for r in fl}
    diff = {r: {"gain": boot({i: float(fl[r]["all"][i]) - float(fl[r]["O"][i]) for i in ids}),
                "skill_part": boot({i: float(fl[r]["all"][i]) - float(fl[r]["S"][i]) for i in ids}),
                "S_minus_alone": boot({i: float(fl[r]["S"][i]) - float(fl[r]["O"][i]) for i in ids})} for r in fl}
    tok_differ = {c: sum(rows[i][(h, c)]["tokens"] != rows[i][(h, "O")]["tokens"] for i in ids) for c in ("all", "S")}
    text_differ = {c: sum(rows[i][(h, c)]["generated"] != rows[i][(h, "O")]["generated"] for i in ids) for c in ("all", "S")}

    def follows(c, partner):
        """edit-task answers holding a lower-case word of 4 or more letters of the partner item's sentence; and holding any word."""
        n4 = nany = first = 0
        for t in EDIT:
            for i in by_task[t]:
                j = partner(i)
                sw = words(bank[j]["word_or_sentence"])
                aw = set(words(answer(rows[i][(h, c)]["generated"])))
                n4 += any(len(w) >= 4 and w in aw for w in sw)
                nany += any(w in aw for w in sw)
                a = words(answer(rows[i][(h, c)]["generated"]))
                first += bool(a) and a[0] == sw[0]
        return {"word4": n4, "any_word": nany, "first_word_is_sentence_first_word": first}
    fol = {c: {"own": follows(c, lambda i: i), "null_other_item": follows(c, lambda i: other[i])} for c in C}
    texts = {c: [answer(rows[i][(h, c)]["generated"]) for i in ids] for c in C}
    f_eq_s = sum(rows[i][(h, "all")]["generated"] == rows[i][(h, "S")]["generated"] for i in ids)
    first_tok_eq = sum(rows[i][(h, "all")]["tokens"][:1] == rows[i][(h, "S")]["tokens"][:1] for i in ids)
    lead_space = {c: sum(rows[i][(h, c)]["generated"][:1] == " " for t in EDIT for i in by_task[t]) for c in C}
    rel = {}
    rel_first = {}
    for c in ("all", "S"):
        v = [l / o for i in ids for s in rows[i][(h, c)]["steps"] for l, o in zip(s["landed"], s["own"]) if o > 0]
        rel[c] = sum(v) / len(v)
        f = collections.defaultdict(list)
        for i in ids:
            s = rows[i][(h, c)]["steps"][0]
            for L, (l, o) in enumerate(zip(s["landed"], s["own"])):
                if o > 0:
                    f[L].append(l / o)
        rel_first[c] = {L: round(pct(f[L], 50), 3) for L in sorted(f)}
    per_host[h] = {"stored_strict_flags_differ": stored_differ, "accuracy": acc, "differences": diff, "tokens_differ_from_alone": tok_differ,
                   "texts_differ_from_alone": text_differ,
                   "follows": fol, "distinct_answers": {c: len(set(texts[c])) for c in C}, "F_join_text_equals_S_join_text": f_eq_s,
                   "F_join_first_token_equals_S_join_first_token": first_tok_eq, "edit_texts_starting_with_space_of_160": lead_space,
                   "landed_relative_to_own_mean": rel, "first_step_landed_over_own_median_by_layer": rel_first,
                   "alone_text_differs_from_main_alone": sum(rows[i][(h, "O")]["generated"] != rows[i][(MAIN, "O")]["generated"] for i in ids),
                   "stored_landed_relative_to_own": m["steps"]["results"]["dist"][h]["landed_relative_to_own"],
                   "stored_distance": m["steps"]["results"]["dist"][h]["distance"],
                   "stored_steps": m["steps"]["results"]["dist"][h]["steps"],
                   "stored_fraction": m["steps"]["results"]["dist"][h]["fraction_of_main_steps"],
                   "stored_first_token_accuracy": m["steps"]["results"]["dist"][h]["first_token_accuracy"],
                   "stored_reading": m["steps"]["results"]["dist"][h]["reading"]}

# Do the joined texts at an earlier host depend on the donor's content at all? Same item, F join against S join, first token.
# Across hosts: identical joined texts between two earlier hosts.
cross = {}
for a in HOSTS[1:]:
    for b in HOSTS[1:]:
        if a < b:
            cross[f"{a} vs {b}"] = {c: sum(rows[i][(a, c)]["generated"] == rows[i][(b, c)]["generated"] for i in ids) for c in C}
repro = {c: sum(rows[i][(MAIN, c)]["generated"] != j3[i][c]["generated"] for i in ids) for c in ("O_plain", "O", "all", "S")}
repro["F"] = sum(rows[i][(MAIN, "F")]["generated"] != j3[i]["F"]["generated"] for i in ids)
gates = {k: v for k, v in m["steps"]["known_answers"]["gates"].items()}
facts = {h: m["steps"][f"host_{h}_known"]["facts"] for h in HOSTS[1:]}
roots_distinct = len({f["root"] for f in facts.values()}) == 3


def sample(i, h):
    return {"id": i, "host": h, "prompt_tail": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            **{c: {"text": rows[i][(h, c)]["generated"], "strict": strict(rows[i][(h, c)]["generated"], bank[i]["gold"])} for c in C}}


samples = {}
for h in HOSTS:
    for c in C:
        right = [i for i in ids if task_of[i] != "contains_word" and strict(rows[i][(h, c)]["generated"], bank[i]["gold"])]
        wrong = [i for i in ids if task_of[i] != "contains_word" and not strict(rows[i][(h, c)]["generated"], bank[i]["gold"])]
        samples[f"{h} {c}"] = {"right": sample(right[0], h) if right else None, "wrong": sample(wrong[0], h)}
# ten joined texts at stage 1's end, one per task pair, opened in full
opened = [sample(by_task[t][k], HOSTS[1]) for t in EDIT for k in (0, 1)]

res = {"hosts": per_host, "joined_texts_equal_across_earlier_hosts": cross, "main_reproduces_join_3_text_differ": repro,
       "gates": gates, "facts": facts, "earlier_roots_distinct": roots_distinct, "samples": samples, "opened_stage1_end": opened}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for h in HOSTS:
    v = per_host[h]
    print(h, json.dumps({k: v[k] for k in ("stored_strict_flags_differ", "differences", "tokens_differ_from_alone", "follows",
                                            "distinct_answers", "F_join_text_equals_S_join_text", "F_join_first_token_equals_S_join_first_token",
                                            "edit_texts_starting_with_space_of_160", "landed_relative_to_own_mean",
                                            "stored_landed_relative_to_own", "alone_text_differs_from_main_alone")}))
    print(" acc", json.dumps({r: {c: v["accuracy"][r][c] for c in C} for r in v["accuracy"]}))
    print(" first-step landed/own", json.dumps(v["first_step_landed_over_own_median_by_layer"]))
print(json.dumps({"cross": cross, "repro": repro, "roots_distinct": roots_distinct}))
