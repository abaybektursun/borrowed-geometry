"""Audit of select_1 from its stored artifacts (AUDIT_2026-11-11f). Standard library only.

python3 -I audit_select.py <s3 copy dir> <scratchpad select_1 dir> <agent_a calls.json> <agent_b calls.json> <join_3 decodes.jsonl> \
    <join_4 decodes.jsonl> <published.jsonl> <out.json>

<s3 copy dir> holds bench_select_1/out/*, requests/{requests,responses}/*, select/select_1_final_sets.json; <scratchpad select_1 dir> holds
agent_a/, agent_b/ (the relayed rounds), baselines/baselines.json, final/decodes_{a,b}.jsonl, combine/out/metrics.json. The calls files are
`agent_calls.py`'s output. Strict flags are re-scored from text and gold (the first len(gold + closing quote) bytes equal them).
Intervals: 10,000 paired draws, items resampled within task, mean of the four task means, seed 20261111.
"""
import collections
import csv
import json
import os
import random
import re
import sys

s3, sp, ca_p, cb_p, j3_p, j4_p, pub_p, out_p = sys.argv[1:9]
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
AGENTS = ("agent_a", "agent_b")


def key(s):
    return tuple(sorted(tuple(x) for x in s))


def strict(text, gold):
    t = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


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
log = [json.loads(x) for x in open(f"{s3}/bench_select_1/out/scored.jsonl") if x.strip()]
final = json.load(open(f"{s3}/select/select_1_final_sets.json"))
comb = json.load(open(f"{sp}/combine/out/metrics.json"))
rank = json.load(open(f"{s3}/bench_select_1/out/rankings.json"))
refs = json.load(open(f"{s3}/bench_select_1/out/references.json"))
base = json.load(open(f"{sp}/baselines/baselines.json"))
ev = list(csv.DictReader(open(f"{s3}/bench_select_1/out/evidence.csv")))

# ---- 1. budget and equality of what was proposed, scored, returned and told
counts = collections.Counter(r["requester"] for r in log)
reqs = {}
for fn in sorted(os.listdir(f"{s3}/requests/requests")):
    name = fn[:-5]
    reqs[name] = {"sets": json.load(open(f"{s3}/requests/requests/{fn}")), "resp": json.load(open(f"{s3}/requests/responses/{fn}"))}
eq = {"request_sets_equal_logged": 0, "response_scores_equal_logged": 0, "requests": len(reqs), "mismatches": []}
for name, v in reqs.items():
    logged = [r for r in log if r["request"] == name]
    ok_sets = [key(a) for a in v["sets"]] == [key(r["set"]) for r in logged]
    ok_scores = [x["score"] for x in v["resp"]["results"]] == [r["score"] for r in logged]
    eq["request_sets_equal_logged"] += ok_sets
    eq["response_scores_equal_logged"] += ok_scores
    if not (ok_sets and ok_scores):
        eq["mismatches"].append(name)
told = {}
for a in AGENTS:
    calls = json.load(open(ca_p if a == "agent_a" else cb_p))
    msgs = [e["text"] for e in calls["events"] if e["kind"] == "received"][1:]
    own = [r for r in log if r["requester"] == a]
    n_ok = n = 0
    for rnd, m in enumerate(msgs[:3], 1):
        vals = [(float(s), float(h)) for s, h in re.findall(r"set \d+: score (-?[0-9.]+), share ([0-9.]+)", m)]
        relayed = json.load(open(f"{sp}/{a}/round{rnd}.json"))["sets"]
        sent = [r for r in own if r["request"].startswith(a)][(rnd - 1) * 20:rnd * 20]
        for (s, h), r, p in zip(vals, sent, relayed):
            n += 1
            n_ok += abs(s - r["score"]) < 6e-5 and abs(h - r["share"]) < 6e-4 and key(p) == key(r["set"])
    told[a] = {"scores_told": n, "equal_to_logged_and_relayed": n_ok}
finals = {}
for nm in ("agent_a", "agent_b", "random", "surrogate"):
    own = [r for r in log if r["requester"] == nm]
    hit = [r for r in own if key(r["set"]) == key(final[nm]["set"])]
    best = max(own, key=lambda r: r["score"])
    finals[nm] = {"in_own_scored": bool(hit), "fit_logged": hit[0]["score"] if hit else None, "fit_stated": final[nm].get("fit_score"),
                  "is_own_best": key(best["set"]) == key(final[nm]["set"]), "own_best": best["score"],
                  "distinct_sets": len({key(r["set"]) for r in own})}

# ---- 2. independence: identical sets between the agents, and whether a one-line rule on the table gives them
de_rank = [(int(r["layer"]), int(r["head"])) for r in sorted(ev, key=lambda r: -float(r["direct_effect"]))]
own_sets = {a: [key(r["set"]) for r in log if r["requester"] == a] for a in AGENTS}
by_round = {}
for k in range(3):
    sa, sb = set(own_sets["agent_a"][k * 20:(k + 1) * 20]), set(own_sets["agent_b"][k * 20:(k + 1) * 20])
    shared = sa & sb
    by_round[k + 1] = {"identical_sets": len(shared),
                       "of_them_top_k_by_direct_effect": sum(any(s == key(de_rank[:n]) for n in range(1, 17)) for s in shared),
                       "of_them_one_whole_layer": sum(len({h[0] for h in s}) == 1 and len(s) == 16 for s in shared),
                       "shared": [sorted(s) for s in shared]}
across = len(set(own_sets["agent_a"]) & set(own_sets["agent_b"]))

# ---- 3. one-line rules on the table, and their overlap with the final sets
def col(f):
    return [(int(r["layer"]), int(r["head"])) for r in sorted(ev, key=lambda r: -f(r))][:16]


regions = ("operand", "verb_quotes", "sentence", "previous", "first")
rules = {"direct_effect": col(lambda r: float(r["direct_effect"])), "diff_norm": col(lambda r: float(r["diff_norm"])),
         "attention_shift_L1": col(lambda r: sum(abs(float(r[f"F_{c}"]) - float(r[f"main_{c}"])) for c in regions)),
         "operand_shift": col(lambda r: float(r["F_operand"]) - float(r["main_operand"])),
         "diff_over_main_norm": col(lambda r: float(r["diff_norm"]) / float(r["main_out_norm"])),
         "direct_effect_layers_11_13": col(lambda r: float(r["direct_effect"]) if 11 <= int(r["layer"]) <= 13 else -9e9),
         "layer_12": [(12, h) for h in range(16)]}
named = {**{f"final:{n}": key(final[n]["set"]) for n in ("agent_a", "agent_b", "gradient_top16", "direct_top16", "single_top16", "surrogate", "random")}}
scored_any = {key(r["set"]): r for r in log}
rule_rows = {}
for nm, s in rules.items():
    ks = key(s)
    rule_rows[nm] = {"set": sorted(ks), "fit_if_scored": scored_any[ks]["score"] if ks in scored_any else None,
                     "scored_by": sorted({r["requester"] for r in log if key(r["set"]) == ks}),
                     "overlap": {n: len(set(ks) & set(v)) for n, v in named.items()}}
finals_overlap = {a: {b: len(set(named[a]) & set(named[b])) for b in named} for a in named}
layer_hist = {n: collections.Counter(h[0] for h in v) for n, v in named.items()}
singles = {key(x["set"])[0]: x["score"] for x in refs["singles"]}
single_sum = {n: sum(singles[h] for h in v) for n, v in named.items()}

# ---- 4. test accuracy and paired counts (decodes re-scored), fit against test
dec = {}
for fn in ("decodes_a.jsonl", "decodes_b.jsonl"):
    for line in open(f"{sp}/final/{fn}"):
        r = json.loads(line)
        dec.setdefault(r["condition"], {})[r["id"]] = r
ids = sorted(dec["agent_a"])
assert all(bank[i]["task"] in EDIT for i in ids) and len(ids) == 160
for line in open(j4_p):
    r = json.loads(line)
    if r["condition"] == "deciding" and r["id"] in dec["agent_a"]:
        dec.setdefault("all_256", {})[r["id"]] = r
for line in open(j3_p):
    r = json.loads(line)
    if r["condition"] == "O" and r["id"] in dec["agent_a"]:
        dec.setdefault("none", {})[r["id"]] = r
fl = {c: {i: strict(v[i]["generated"], bank[i]["gold"]) for i in ids} for c, v in dec.items()}
stored_differ = {c: sum(fl[c][i] != (dec[c][i]["correct"] in (True, "True")) for i in ids) for c in dec}
rng = random.Random(20261111)
bt = {t: [i for i in ids if bank[i]["task"] == t] for t in EDIT}
draws = [{t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in EDIT} for _ in range(10000)]


def boot(f):
    mean = sum(sum(f[i] for i in bt[t]) / len(bt[t]) for t in EDIT) / 4
    vals = [sum(sum(f[bt[t][k]] for k in d[t]) / len(d[t]) for t in EDIT) / 4 for d in draws]
    return {"mean": round(mean, 5), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


acc = {c: {"right": sum(fl[c].values()), "per_task": [sum(fl[c][i] for i in bt[t]) for t in EDIT], **boot({i: float(v) for i, v in fl[c].items()})}
       for c in dec}
A = {i: (fl["agent_a"][i] + fl["agent_b"][i]) / 2 for i in ids}


def paired(x, y):
    fx = A if x == "A" else {i: float(fl[x][i]) for i in ids}
    return {**boot({i: fx[i] - float(fl[y][i]) for i in ids}),
            "only_x": sum(fx[i] > fl[y][i] for i in ids), "only_y": sum(fx[i] < fl[y][i] for i in ids),
            "texts_equal": None if x == "A" else sum(dec[x][i]["generated"] == dec[y][i]["generated"] for i in ids)}


pairs = {f"{x} - {y}": paired(x, y) for x, y in (("A", "surrogate"), ("A", "gradient_top16"), ("A", "direct_top16"), ("agent_a", "gradient_top16"),
                                                  ("agent_b", "gradient_top16"), ("agent_a", "agent_b"), ("gradient_top16", "single_top16"),
                                                  ("A", "random"), ("surrogate", "random"), ("agent_a", "surrogate"), ("agent_b", "surrogate"))}
fit = {"agent_a": final["agent_a"]["fit_score"], "agent_b": final["agent_b"]["fit_score"], "random": final["random"]["fit_score"],
       "surrogate": final["surrogate"]["fit_score"], "all_256": final["all_256"]["fit_score"], "none": 0.0,
       "direct_top16": scored_any[key(final["direct_top16"]["set"])]["score"] if key(final["direct_top16"]["set"]) in scored_any else None,
       "gradient_top16": scored_any[key(final["gradient_top16"]["set"])]["score"] if key(final["gradient_top16"]["set"]) in scored_any else None}
fit_test = {n: {"fit": fit.get(n), "single_head_sum": round(single_sum.get(f"final:{n}", 0.0), 3) if f"final:{n}" in single_sum else None,
                "test": acc[n]["mean"]} for n in dec}
# best of each method's 60 against its mean and the agents' later rounds (selection on the fit items)
sel = {n: {"best": max(r["score"] for r in log if r["requester"] == n), "median": pct([r["score"] for r in log if r["requester"] == n], 50),
           "round_best": [max(r["score"] for r in [x for x in log if x["requester"] == n][k * 20:(k + 1) * 20]) for k in range(3)]}
       for n in ("agent_a", "agent_b", "random", "surrogate")}

# ---- 5. the agents' final words
final_words = {}
for a, p in (("agent_a", ca_p), ("agent_b", cb_p)):
    calls = json.load(open(p))
    wrote = [e["text"] for e in calls["events"] if e["kind"] == "wrote"]
    final_words[a] = wrote[-1][-1800:] if wrote else None


def sample(c, right):
    i = next(i for i in ids if fl[c][i] == right)
    return {"id": i, "prompt_tail": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"], "text": dec[c][i]["generated"]}


samples = {c: {"right": sample(c, True), "wrong": sample(c, False)} for c in ("agent_a", "agent_b", "gradient_top16", "surrogate")}
res = {"scored_counts": dict(counts), "equality": eq, "told": told, "finals": finals, "independence": {"by_round": by_round, "identical_over_60": across},
       "rules": rule_rows, "finals_overlap": finals_overlap, "layer_hist": {k: dict(v) for k, v in layer_hist.items()}, "single_head_sum": single_sum,
       "stored_strict_flags_differ": stored_differ, "accuracy": acc, "paired": pairs, "fit_test": fit_test, "selection": sel,
       "combined_sentences": comb["steps"]["summary"]["sentences"], "combined_gates": comb["steps"]["summary"]["gates"],
       "baselines_surrogate_rule": base["surrogate"].get("final_rule"), "final_words": final_words, "samples": samples}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("scored_counts", "equality", "told", "finals", "stored_strict_flags_differ", "fit_test", "selection", "combined_sentences",
          "baselines_surrogate_rule"):
    print(k, json.dumps(res[k]))
print("independence", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "shared"} for k, v in by_round.items()}), "over 60:", across)
for k, v in rule_rows.items():
    print("rule", k, json.dumps({kk: vv for kk, vv in v.items() if kk != "set"}))
print("finals_overlap", json.dumps(finals_overlap))
print("layers", json.dumps(res["layer_hist"]))
print("acc", json.dumps(acc))
print("paired", json.dumps(pairs))
