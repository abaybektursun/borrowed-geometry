"""Audit of select_2 from its stored artifacts (AUDIT_2026-11-12g). Standard library only.

python3 -I audit_select2.py <select_2 s3 copy dir> <select_1 s3 copy dir> <select_1_final decodes_a.jsonl,decodes_b.jsonl> <published.jsonl> \
    <join_3 decodes.jsonl> <pair_1 decodes.jsonl> <out.json>

The select_2 dir holds bench_select_2/out/{scored.jsonl,evidence.csv}, select_2_final/out/{decodes.jsonl,metrics.json} and
select_2_final_sets.json; the select_1 dir holds bench_select_1/out/scored.jsonl. Strict flags are re-scored from text and gold.
Intervals: 10,000 paired draws, items resampled within task, mean of the four task means, seed 20261112.
"""
import collections
import csv
import json
import random
import sys

s2, s1, dec1_p, pub_p, j3_p, p1_p, out_p = sys.argv[1:8]
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
COLS = ("operand", "verb_quotes", "sentence", "previous", "first")


def key(s):
    return tuple(sorted(tuple(x) for x in s))


def strict(text, gold):
    t = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip()


def pct(v, q):
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


bank = {}
for line in open(pub_p, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
log = [json.loads(x) for x in open(f"{s2}/bench_select_2/out/scored.jsonl") if x.strip()]
log1 = [json.loads(x) for x in open(f"{s1}/bench_select_1/out/scored.jsonl") if x.strip()]
ev = list(csv.DictReader(open(f"{s2}/bench_select_2/out/evidence.csv")))
for r in ev:
    for k in r:
        r[k] = float(r[k])
fsets = json.load(open(f"{s2}/select_2_final_sets.json"))
m = json.load(open(f"{s2}/select_2_final/out/metrics.json"))


def top_by(f, n=16):
    return key([(int(r["layer"]), int(r["head"])) for r in sorted(ev, key=lambda r: (-f(r), r["layer"], r["head"]))[:n]])


absd = {c: (lambda r, c=c: abs(r[f"F_{c}"] - r[f"main_{c}"])) for c in COLS}
names = ["direct_effect", "diff_norm", "F_out_norm", "main_out_norm"] + [f"abs_{c}" for c in COLS] + ["abs_sum"]
funcs = [lambda r: r["direct_effect"], lambda r: r["diff_norm"], lambda r: r["F_out_norm"], lambda r: r["main_out_norm"]] + \
    [absd[c] for c in COLS] + [lambda r: sum(absd[c](r) for c in COLS)]
menu = {n: top_by(f) for n, f in zip(names, funcs)}
menu.update({f"layer_{L}": key([(L, h) for h in range(16)]) for L in range(6, 16)})

# ---- the scripted arms, round by round
arms = {}
for arm in ("script_direct", "script_columns"):
    own = [r for r in log if r["requester"] == arm]
    reqs = []
    for r in own:
        if not reqs or reqs[-1][0] != r["request"]:
            reqs.append([r["request"], []])
        reqs[-1][1].append(r)
    fin = key(fsets[arm]["set"])
    pos = next(k for k, r in enumerate(own) if key(r["set"]) == fin)
    arms[arm] = {"scored": len(own), "distinct": len({key(r["set"]) for r in own}), "rounds": [len(x[1]) for x in reqs],
                 "round_best": [max(r["score"] for r in x[1]) for x in reqs], "final_index_1based": pos + 1, "final_fit": own[pos]["score"],
                 "final_is_best": own[pos]["score"] == max(r["score"] for r in own)}
cols_own = [r for r in log if r["requester"] == "script_columns"]
r1 = cols_own[:20]
r1_named = []
for r in r1:
    nm = [n for n, s in menu.items() if s == key(r["set"])]
    r1_named.append({"names": nm, "score": round(r["score"], 4)})
five = sorted(range(len(r1)), key=lambda k: (-r1[k]["score"], k))[:5]
cands = sorted({tuple(p) for k in five for p in r1[k]["set"]})
fin_c = key(fsets["script_columns"]["set"])
origin = {h: [r1_named[k]["names"] for k in five if h in key(r1[k]["set"])] for h in fin_c}
only_from = collections.Counter(tuple(v[0]) if len(v) == 1 else "several" for v in origin.values())
# the same round-1 menu in select_1: which of these sets did the agents score, and what did they read
agents_scored = {}
for n, s in menu.items():
    hit = [r for r in log1 if key(r["set"]) == s]
    agents_scored[n] = {"select_1_scored_by": sorted({r["requester"] for r in hit}), "score": hit[0]["score"] if hit else None}
heads_in_common = {a: {b: len(set(key(fsets[a]["set"])) & set(key(fsets[b]["set"]))) for b in ("agent_a", "agent_b", "gradient_top16", "script_direct", "script_columns")}
                   for a in ("script_direct", "script_columns")}
cand_vs_agents = {a: len(set(cands) & set(key(fsets[a]["set"]))) for a in ("agent_a", "agent_b", "gradient_top16")}
layers_final = {a: dict(collections.Counter(h[0] for h in key(fsets[a]["set"]))) for a in ("script_columns", "script_direct", "agent_a", "agent_b")}

# ---- the reads: test (scripts decoded here; agents and gradient from select_1's stored rows) and fresh (all decoded here)
rows = collections.defaultdict(dict)
for line in open(f"{s2}/select_2_final/out/decodes.jsonl"):
    r = json.loads(line)
    rows[(r["set"], r["condition"])][r["id"]] = r
for path in dec1_p.split(","):
    for line in open(path):
        r = json.loads(line)
        rows[("test", r["condition"])][r["id"]] = r
test_ids = sorted(rows[("test", "script_columns")])
fresh_ids = sorted(rows[("fresh", "script_columns")])
for line in open(j3_p):
    r = json.loads(line)
    if r["condition"] == "O" and r["id"] in rows[("test", "script_columns")]:
        rows[("test", "none")][r["id"]] = r
for line in open(p1_p):
    r = json.loads(line)
    if r["condition"] == "O" and r["id"] in rows[("fresh", "script_columns")]:
        rows[("fresh", "none")][r["id"]] = r
rng = random.Random(20261112)


def setup(ids):
    bt = {t: [i for i in ids if bank[i]["task"] == t] for t in EDIT}
    return bt, [{t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in EDIT} for _ in range(10000)]


SETS = {"test": setup(test_ids), "fresh": setup(fresh_ids)}


def boot(f, which):
    bt, dr = SETS[which]
    mean = sum(sum(f[i] for i in bt[t]) / len(bt[t]) for t in EDIT) / 4
    vals = [sum(sum(f[bt[t][k]] for k in d[t]) / len(d[t]) for t in EDIT) / 4 for d in dr]
    return {"mean": round(mean, 5), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


read = {}
for which, ids in (("test", test_ids), ("fresh", fresh_ids)):
    conds = [c for (w, c) in rows if w == which]
    fl = {c: {i: strict(rows[(which, c)][i]["generated"], bank[i]["gold"]) for i in ids} for c in conds if all(i in rows[(which, c)] for i in ids)}
    stored = {c: sum(fl[c][i] != (rows[(which, c)][i]["correct"] in (True, "True")) for i in ids) for c in fl}
    A = {i: (fl["agent_a"][i] + fl["agent_b"][i]) / 2 for i in ids}

    def pair(x, y):
        fx = A if x == "A" else {i: float(fl[x][i]) for i in ids}
        e = {**boot({i: fx[i] - float(fl[y][i]) for i in ids}, which), "favour_x": sum(fx[i] > fl[y][i] for i in ids),
             "favour_y": sum(fx[i] < fl[y][i] for i in ids)}
        if x != "A":
            e.update(both_right=sum(fl[x][i] and fl[y][i] for i in ids), answers_equal=sum(answer(rows[(which, x)][i]["generated"]) ==
                                                                                       answer(rows[(which, y)][i]["generated"]) for i in ids))
        return e
    read[which] = {"items": len(ids), "stored_flags_differ": stored,
                   "right": {c: [sum(fl[c][i] for i in ids if bank[i]["task"] == t) for t in EDIT] for c in fl},
                   "pairs": {f"{x} - {y}": pair(x, y) for x, y in (("A", "script_columns"), ("A", "script_direct"), ("A", "gradient_top16"),
                                                                    ("agent_a", "script_columns"), ("agent_b", "script_columns"),
                                                                    ("agent_a", "agent_b"), ("script_columns", "gradient_top16"))},
                   "samples": {c: {"right": next(({"id": i, "prompt_tail": bank[i]["context"].split(chr(10))[-1], "gold": bank[i]["gold"],
                                                   "text": rows[(which, c)][i]["generated"]} for i in ids if fl[c][i]), None),
                                   "wrong": next(({"id": i, "prompt_tail": bank[i]["context"].split(chr(10))[-1], "gold": bank[i]["gold"],
                                                   "text": rows[(which, c)][i]["generated"]} for i in ids if not fl[c][i]), None)}
                               for c in ("script_columns", "agent_a")}}
res = {"arms": arms, "round1_columns": r1_named, "round1_five_best": [r1_named[k] for k in five], "candidates": len(cands),
       "candidates_shared_with": cand_vs_agents, "final_columns_head_origin": {f"{h[0]}.{h[1]}": v for h, v in origin.items()},
       "final_columns_heads_from_one_round1_set": {str(k): v for k, v in only_from.items()}, "menu_in_select_1": agents_scored,
       "heads_in_common": heads_in_common, "layers_final": layers_final, "read": read,
       "stored_sentences": m["steps"]["summary"]["sentences"], "stored_gates": m["steps"]["summary"]["gates"]}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("arms", "round1_columns", "round1_five_best", "candidates", "candidates_shared_with", "final_columns_heads_from_one_round1_set",
          "menu_in_select_1", "heads_in_common", "layers_final", "stored_sentences"):
    print(k, json.dumps(res[k]))
for w in read:
    print(w, json.dumps({k: v for k, v in read[w].items() if k != "samples"}))
