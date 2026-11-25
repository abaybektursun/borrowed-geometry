"""Audit of select_3 from its stored artifacts (AUDIT_2026-11-12h). Standard library only.

python3 -I audit_select3.py <select_3 copy dir> <select_1 service out dir> <select_1 final decodes_a.jsonl,decodes_b.jsonl> \
    <select_2_final decodes.jsonl> <published.jsonl> <dev.jsonl> <join_3 decodes.jsonl> <join_4 decodes.jsonl> <pair_1 metrics.json> \
    <pair_1 decodes.jsonl> <out.json>

The select_3 copy dir holds S3's layout under results/bytegraft/: bench/select_3/out/{scored.jsonl,references.json,evidence.csv,
fit_items.json}, bench/select_3_requests/{requests,responses}/, select/select_3_final/out/{decodes.jsonl,metrics.json} and
select/select_{1,2,3}_final_sets.json. Strict and lenient flags are re-scored from text and gold. Intervals: 10,000 paired draws,
items resampled within task, mean of the four task means, seed 20261112; percentiles computed in exact rational arithmetic. The frozen
sentences are also read under 50 seeds of 2,000 draws, independent across tasks and with sub_word reusing ins_word's positions (the job's
task_draws seeds both tasks with the same value), and under 10 seeds of 10,000 independent draws.
"""
import collections
import csv
import json
import os
import random
import sys
from fractions import Fraction

s3d, s1out, dec1_p, dec2_p, pub_p, dev_p, j3_p, j4_p, p1m_p, p1d_p, out_p = sys.argv[1:12]
EDIT = ["del_word", "ins_word", "sub_word", "swap_word"]
COLS = ("operand", "verb_quotes", "sentence", "previous", "first")


def key(s):
    return tuple(sorted(tuple(x) for x in s))


def strict(text, gold):
    t = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(t)] == t


def answer(text):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0]


def lenient(text, gold):
    return answer(text).strip() == gold.strip()


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


bank = {r["id"]: r for r in jl(pub_p)}
dev = {r["id"]: r for r in jl(dev_p)}
s1 = json.load(open(f"{s3d}/select/select_1_final_sets.json"))
s2 = json.load(open(f"{s3d}/select/select_2_final_sets.json"))
s3 = json.load(open(f"{s3d}/select/select_3_final_sets.json"))
log = jl(f"{s3d}/bench/select_3/out/scored.jsonl")
refs = json.load(open(f"{s3d}/bench/select_3/out/references.json"))["singles"]
ev = list(csv.DictReader(open(f"{s3d}/bench/select_3/out/evidence.csv")))
for r in ev:
    for k in r:
        r[k] = float(r[k])
fm = json.load(open(f"{s3d}/select/select_3_final/out/metrics.json"))
log1 = jl(f"{s1out}/scored.jsonl")
res = {}

# ---- 1. who is in the log, greedy's pool, and every single head's rank
who = collections.Counter(r["requester"] for r in log)
order1 = sorted(refs, key=lambda r: (-r["score"], tuple(r["set"][0])))
rank1 = {tuple(r["set"][0]): (k + 1, r["score"]) for k, r in enumerate(order1)}
top64 = [tuple(r["set"][0]) for r in order1[:64]]
compared = {"agent_a": s1["agent_a"]["set"], "agent_b": s1["agent_b"]["set"], "gradient_top16": s1["gradient_top16"]["set"],
            "script_columns": s2["script_columns"]["set"], "script_direct": s2["script_direct"]["set"]}
added = sorted({tuple(p) for s in compared.values() for p in s} - set(top64))
pool = top64 + added
res["log_requesters"] = dict(who)
res["pool"] = {"size": len(pool), "added": [list(p) for p in added],
               "added_detail": {f"{p[0]}.{p[1]}": {"single_rank": rank1[p][0], "single_score": round(rank1[p][1], 4),
                                                   "in": [n for n, s in compared.items() if p in key(s)]} for p in added},
               "added_equals_stored": [list(p) for p in added] == fm["steps"]["checks"]["greedy_pool_added"]}

# ---- 2. greedy's path rebuilt from the log
g_rows = [r for r in log if r["requester"] == "greedy"]
prev, path, cum = (), [], 0
for k in range(1, 17):
    step = [r for r in g_rows if len(r["set"]) == k]
    assert all(set(prev) < set(key(r["set"])) for r in step), k
    asked = sorted(next(iter(set(key(r["set"])) - set(prev))) for r in step)
    assert asked == sorted(set(pool) - set(prev)), f"step {k} did not ask exactly the remaining pool"
    ranked = sorted(step, key=lambda r: (-r["score"], tuple(next(iter(set(key(r["set"])) - set(prev))))))
    best, second = ranked[0], ranked[1]
    cum += len(step)
    add = next(iter(set(key(best["set"])) - set(prev)))
    path.append({"step": k, "added": list(add), "set": [list(p) for p in key(best["set"])], "score": best["score"], "scored": len(step), "cumulative": cum,
                 "margin_to_second": best["score"] - second["score"], "second": list(next(iter(set(key(second["set"])) - set(prev)))),
                 "added_single_rank": rank1[add][0], "added_from_widening": add in added})
    prev = key(best["set"])
prefix = max(range(16), key=lambda k: (path[k]["score"], -k))
fits = {"agent_a": s1["agent_a"]["fit_score"], "agent_b": s1["agent_b"]["fit_score"], "random": s1["random"]["fit_score"],
        "surrogate": s1["surrogate"]["fit_score"], "script_columns": s2["script_columns"]["fit_score"],
        "script_direct": s2["script_direct"]["fit_score"], "greedy": s3["greedy"]["fit_score"], "script_raw": s3["script_raw"]["fit_score"],
        "direct_top16": next(r["score"] for r in log1 if key(r["set"]) == key(s1["direct_top16"]["set"]))}
passes = {n: next(({"step": q["step"], "cumulative": q["cumulative"], "score": round(q["score"], 4)} for q in path if q["score"] > fits[n]), None)
          for n in ("agent_a", "agent_b", "script_columns", "script_raw", "script_direct")}
res["greedy"] = {"rows": len(g_rows), "distinct": len({key(r["set"]) for r in g_rows}), "path": path,
                 "prefix_steps": prefix + 1, "kept_score_ever_fell": any(path[k]["score"] < path[k - 1]["score"] for k in range(1, 16)),
                 "final_set_equals_prefix": key(s3["greedy"]["set"]) == key(path[prefix]["set"]) and s3["greedy"]["fit_score"] == path[prefix]["score"],
                 "step1_is_best_single": path[0]["added"] == list(order1[0]["set"][0]) and path[0]["score"] == order1[0]["score"],
                 "passes_fit_of": passes, "path_equals_stored": [(q["added"], q["score"]) for q in path] ==
                 [(q["added"], q["score"]) for q in fm["steps"]["checks"]["greedy_path"]]}

# ---- 3. the request store against the log: what the client sent and what it was told
reqs = sorted(os.listdir(f"{s3d}/bench/select_3_requests/requests"), key=lambda n: n.split("--")[1])
by_req = collections.defaultdict(list)
for r in log:
    by_req[r["request"]].append(r)
store = []
for n in reqs:
    q = json.load(open(f"{s3d}/bench/select_3_requests/requests/{n}"))
    a = json.load(open(f"{s3d}/bench/select_3_requests/responses/{n}"))
    name = n[:-5]
    lg = by_req[name]
    store.append({"request": name, "sets": len(q), "sets_equal_log": [key(s) for s in q] == [key(r["set"]) for r in lg],
                  "scores_equal_log": [x["score"] for x in a["results"]] == [r["score"] for r in lg],
                  "response_keys": sorted(a), "result_keys": sorted({k for x in a["results"] for k in x})})
res["store"] = {"requests": len(store), "all_sets_equal_log": all(x["sets_equal_log"] for x in store),
                "all_scores_equal_log": all(x["scores_equal_log"] for x in store),
                "response_keys": sorted({tuple(x["response_keys"]) for x in store}), "result_keys": sorted({tuple(x["result_keys"]) for x in store}),
                "logged_requests_not_in_store": sorted(set(by_req) - {n[:-5] for n in reqs} - {"reference--check"})}

# ---- 4. script_raw: its rounds and its first-round menu, rebuilt from the evidence table


def top_by(f, n=16):
    return key([(int(r["layer"]), int(r["head"])) for r in sorted(ev, key=lambda r: (-f(r), r["layer"], r["head"]))[:n]])


absd = {c: (lambda r, c=c: abs(r[f"F_{c}"] - r[f"main_{c}"])) for c in COLS}
names = ["direct_effect", "diff_norm", "F_out_norm", "main_out_norm"] + [f"abs_{c}" for c in COLS] + ["abs_sum"]
funcs = [lambda r: r["direct_effect"], lambda r: r["diff_norm"], lambda r: r["F_out_norm"], lambda r: r["main_out_norm"]] + \
    [absd[c] for c in COLS] + [lambda r: sum(absd[c](r) for c in COLS)]
menu = {n: top_by(f) for n, f in zip(names, funcs)}
menu.update({f"layer_{L}": key([(L, h) for h in range(16)]) for L in range(6, 16)})
r_rows = [r for r in log if r["requester"] == "script_raw"]
rounds = [len(by_req[n[:-5]]) for n in reqs if n.startswith("script_raw")]
r1 = r_rows[:rounds[0]]
r1_named = [[n for n, s in menu.items() if s == key(r["set"])] for r in r1]
fin = key(s3["script_raw"]["set"])
pos = next(k for k, r in enumerate(r_rows) if key(r["set"]) == fin)
res["script_raw"] = {"rows": len(r_rows), "distinct": len({key(r["set"]) for r in r_rows}), "rounds": rounds,
                     "round1_named": r1_named, "attention_rankings_in_round1": sorted({n for x in r1_named for n in x if n.startswith("abs_")}),
                     "attention_ranking_sets_scored_anywhere": sorted({n for n in names[4:] for r in r_rows if key(r["set"]) == menu[n]}),
                     "final_index_1based": pos + 1, "final_fit": r_rows[pos]["score"], "final_is_best": r_rows[pos]["score"] == max(r["score"] for r in r_rows)}
res["heads_in_rankings"] = {f"{h[0]}.{h[1]}": {n: (sorted(ev, key=lambda r: (-f(r), r["layer"], r["head"])).index(
    next(r for r in ev if (int(r["layer"]), int(r["head"])) == h)) + 1) for n, f in zip(names, funcs)} for h in ((13, 9), (15, 8))}

# ---- 5. items: test, fresh, fit; their separation
rows = collections.defaultdict(dict)
for r in jl(f"{s3d}/select/select_3_final/out/decodes.jsonl"):
    rows[(r["set"], r["condition"])][r["id"]] = r
test_order = [r["id"] for r in jl(f"{s3d}/select/select_3_final/out/decodes.jsonl") if r["set"] == "test" and r["condition"] == "greedy"]
fresh_order = [r["id"] for r in jl(f"{s3d}/select/select_3_final/out/decodes.jsonl") if r["set"] == "fresh" and r["condition"] == "greedy"]
for p in dec1_p.split(","):
    for r in jl(p):
        rows[("test", r["condition"])][r["id"]] = r
for r in jl(dec2_p):
    rows[(r["set"], r["condition"])][r["id"]] = r
for r in jl(j3_p):
    if r["condition"] == "O" and r["id"] in set(test_order):
        rows[("test", "none")][r["id"]] = r
for r in jl(j4_p):
    if r["condition"] == "deciding" and r["id"] in set(test_order):
        rows[("test", "all_256")][r["id"]] = r
for r in jl(p1d_p):
    if r["condition"] == "O" and r["id"] in set(fresh_order):
        rows[("fresh", "none")][r["id"]] = r
p1_ids = [i for i in json.load(open(p1m_p))["steps"]["items"]["ids"] if bank.get(i, {}).get("task") in EDIT]
fit_ids = [x["id"] for x in json.load(open(f"{s3d}/bench/select_3/out/fit_items.json"))]
unit = lambda i: (bank[i] if i in bank else dev[i])["word_or_sentence"]      # noqa: E731
res["items"] = {"test": len(test_order), "fresh": len(fresh_order), "fit": len(fit_ids),
                "fresh_equals_pair_1_edit_ids": sorted(p1_ids) == sorted(fresh_order),
                "test_equals_select_2_test": sorted(test_order) == sorted(rows[("test", "script_columns")]),
                "test_fresh_shared_ids": len(set(test_order) & set(fresh_order)),
                "fit_test_shared_units": len({unit(i) for i in fit_ids} & {unit(i) for i in test_order}),
                "fit_fresh_shared_units": len({unit(i) for i in fit_ids} & {unit(i) for i in fresh_order}),
                "test_fresh_shared_units": len({unit(i) for i in test_order} & {unit(i) for i in fresh_order}),
                "per_task": {w: dict(collections.Counter(bank[i]["task"] for i in ids)) for w, ids in (("test", test_order), ("fresh", fresh_order))}}

# ---- 6. flags from text; right counts; stored flags
IDS = {"test": test_order, "fresh": fresh_order}
FL = {}
for w, ids in IDS.items():
    conds = sorted(c for (x, c) in rows if x == w and all(i in rows[(x, c)] for i in ids))
    FL[w] = {rule: {c: {i: float(fn(rows[(w, c)][i]["generated"], bank[i]["gold"])) for i in ids} for c in conds}
             for rule, fn in (("strict", strict), ("lenient", lenient))}
res["right"] = {w: {c: [int(sum(FL[w]["strict"][c][i] for i in ids if bank[i]["task"] == t)) for t in EDIT] for c in FL[w]["strict"]}
                for w, ids in IDS.items()}
res["stored_flags_differ"] = {w: {c: sum(FL[w]["strict"][c][i] != float(rows[(w, c)][i]["correct"] in (True, "True")) for i in ids)
                                  for c in FL[w]["strict"]} for w, ids in IDS.items()}
res["right_equals_stored_metrics"] = {w: all(res["right"][w][c] == [fm["steps"]["results"]["select3"]["strict"][w]["right"][c][t] for t in EDIT]
                                             for c in fm["steps"]["results"]["select3"]["strict"][w]["right"]) for w in IDS}

# ---- 7. paired intervals in exact arithmetic


def draws(ids, n, seed, lockstep=False):
    """n draws of within-task item positions, task by task in EDIT order. lockstep: sub_word reuses ins_word's positions, as the job's
    task_draws does (its per-task seed is the byte sum of the task name, 869 for both)."""
    rng = random.Random(seed)
    bt = {t: [i for i in ids if bank[i]["task"] == t] for t in EDIT}
    assert len({len(v) for v in bt.values()}) == 1
    out = []
    for _ in range(n):
        d = {t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in EDIT}
        if lockstep:
            d["sub_word"] = d["ins_word"]
        out.append([k for t in EDIT for k in d[t]])
    return bt, out


def flat(bt):
    return [i for t in EDIT for i in bt[t]]


def pct(v, q):
    """Linear-interpolation percentile (numpy's default) in exact arithmetic; q a Fraction."""
    v = sorted(v)
    pos = (len(v) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def interval(vals, dr):
    """vals: per-item value (multiples of 1/2) aligned with flat(bt); exact mean of task means and its 2.5th and 97.5th percentiles."""
    bt, idx = dr
    n_t = len(bt[EDIT[0]])
    v2 = [int(2 * vals[i]) for i in flat(bt)]
    offs = [k * n_t for k in range(4) for _ in range(n_t)]
    sums = [sum(v2[o + j] for o, j in zip(offs, d)) for d in idx]
    den = 2 * n_t * 4
    lo, hi = pct(sums, Fraction(5, 2)), pct(sums, Fraction(195, 2))
    return {"mean": float(Fraction(sum(v2), den)), "lo": float(lo / den), "hi": float(hi / den), "lo_exact": str(lo / den)}


DR = {w: draws(ids, 10000, 20261112) for w, ids in IDS.items()}


def diff(w, rule, x, y):
    f = FL[w][rule]
    fx = {i: (f["agent_a"][i] + f["agent_b"][i]) / 2 for i in IDS[w]} if x == "A" else f[x]
    fy = {i: (f["agent_a"][i] + f["agent_b"][i]) / 2 for i in IDS[w]} if y == "A" else f[y]
    return {i: fx[i] - fy[i] for i in IDS[w]}


PAIRS = [("greedy", "A"), ("A", "script_raw"), ("greedy", "agent_a"), ("greedy", "agent_b"), ("greedy", "gradient_top16"),
         ("greedy", "script_columns"), ("greedy", "script_direct"), ("gradient_top16", "script_raw"), ("script_columns", "script_raw"),
         ("agent_a", "script_columns"), ("agent_a", "script_raw"), ("agent_b", "script_raw")]
res["intervals"] = {w: {rule: {f"{x} - {y}": interval(diff(w, rule, x, y), DR[w]) for x, y in (PAIRS if rule == "strict" else PAIRS[:2])}
                        for rule in ("strict", "lenient")} for w in IDS}
st = fm["steps"]["results"]["select3"]
res["job_intervals"] = {rule: {w: {"greedy - A": st[rule][w]["greedy_minus_A"], "A - script_raw": st[rule][w]["A_minus_raw"]} for w in IDS}
                        for rule in ("strict", "lenient")}
res["job_sentences"] = {rule: {"room": st[rule]["room"], "raw": st[rule]["raw"]} for rule in ("strict", "lenient")}


def word(lo_t, hi_t, lo_f, hi_f, kind):
    holds = lambda lo, hi: lo <= 0 <= hi      # noqa: E731
    if lo_t > 0 and lo_f > 0:
        return "above"
    if holds(lo_t, hi_t) and holds(lo_f, hi_f):
        return "holds 0 on both"
    if kind == "room" and hi_t < 0 and hi_f < 0:
        return "below"
    return "mixed"


# the job's draw count (2,000) under 50 other seeds: how often each frozen sentence prints, in exact arithmetic
sens = {"room": collections.Counter(), "raw": collections.Counter(), "raw_test_lo": collections.Counter(), "raw_fresh_lo": collections.Counter()}
for s in range(50):
    d2 = {w: draws(ids, 2000, 777000 + s) for w, ids in IDS.items()}
    g = {w: interval(diff(w, "strict", "greedy", "A"), d2[w]) for w in IDS}
    a = {w: interval(diff(w, "strict", "A", "script_raw"), d2[w]) for w in IDS}
    sens["room"][word(g["test"]["lo"], g["test"]["hi"], g["fresh"]["lo"], g["fresh"]["hi"], "room")] += 1
    sens["raw"][word(a["test"]["lo"], a["test"]["hi"], a["fresh"]["lo"], a["fresh"]["hi"], "raw")] += 1
    sens["raw_test_lo"][a["test"]["lo_exact"]] += 1
    sens["raw_fresh_lo"][a["fresh"]["lo_exact"]] += 1
res["sentence_under_50_seeds_2000_draws"] = {k: dict(v) for k, v in sens.items()}

# the job's per-task seeds collide: ins_word and sub_word are resampled in lockstep; the same 50 seeds with that collision copied
res["task_seed_byte_sums"] = {t: sum(t.encode()) for t in EDIT}
lock = {"raw": collections.Counter(), "raw_test_lo": collections.Counter(), "raw_fresh_lo": collections.Counter(), "room": collections.Counter()}
for s in range(50):
    d2 = {w: draws(ids, 2000, 777000 + s, lockstep=True) for w, ids in IDS.items()}
    a = {w: interval(diff(w, "strict", "A", "script_raw"), d2[w]) for w in IDS}
    g = {w: interval(diff(w, "strict", "greedy", "A"), d2[w]) for w in IDS}
    lock["raw"][word(a["test"]["lo"], a["test"]["hi"], a["fresh"]["lo"], a["fresh"]["hi"], "raw")] += 1
    lock["room"][word(g["test"]["lo"], g["test"]["hi"], g["fresh"]["lo"], g["fresh"]["hi"], "room")] += 1
    lock["raw_test_lo"][a["test"]["lo_exact"]] += 1
    lock["raw_fresh_lo"][a["fresh"]["lo_exact"]] += 1
res["sentence_under_50_seeds_2000_draws_lockstep"] = {k: dict(v) for k, v in lock.items()}
big = collections.Counter()
for s in range(10):
    d2 = {w: draws(ids, 10000, 888000 + s) for w, ids in IDS.items()}
    a = {w: interval(diff(w, "strict", "A", "script_raw"), d2[w]) for w in IDS}
    big[word(a["test"]["lo"], a["test"]["hi"], a["fresh"]["lo"], a["fresh"]["hi"], "raw") + f" (lo {a['test']['lo_exact']}, {a['fresh']['lo_exact']})"] += 1
res["raw_sentence_under_10_seeds_10000_draws"] = dict(big)


def poscorr(w, x, y):
    f = diff(w, "strict", x, y)
    by = {t: [i for i in IDS[w] if bank[i]["task"] == t] for t in EDIT}
    a, b = [f[i] for i in by["ins_word"]], [f[i] for i in by["sub_word"]]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((p - ma) * (q - mb) for p, q in zip(a, b)) / len(a)
    return round(cov / (sum((p - ma) ** 2 for p in a) / len(a) * sum((q - mb) ** 2 for q in b) / len(b)) ** 0.5, 3)


res["ins_sub_position_correlation"] = {w: {"A - script_raw": poscorr(w, "A", "script_raw"), "greedy - A": poscorr(w, "greedy", "A")} for w in IDS}

# ---- 8. fit score against unseen reads


def ranks(v):
    o = sorted(range(len(v)), key=lambda k: v[k])
    r = [0.0] * len(v)
    k = 0
    while k < len(o):
        j = k
        while j + 1 < len(o) and v[o[j + 1]] == v[o[k]]:
            j += 1
        for m in range(k, j + 1):
            r[o[m]] = (k + j) / 2 + 1
        k = j + 1
    return r


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


def acc(w, c):
    return sum(sum(FL[w]["strict"][c][i] for i in IDS[w] if bank[i]["task"] == t) / sum(bank[i]["task"] == t for i in IDS[w]) for t in EDIT) / 4


fitread = {}
for w in IDS:
    names_w = [c for c in fits if c in FL[w]["strict"]]
    x, y = [fits[c] for c in names_w], [acc(w, c) for c in names_w]
    others = [k for k, c in enumerate(names_w) if c != "greedy"]
    xo, yo = [x[k] for k in others], [y[k] for k in others]
    mx, my = sum(xo) / len(xo), sum(yo) / len(yo)
    b = sum((a - mx) * (c - my) for a, c in zip(xo, yo)) / sum((a - mx) ** 2 for a in xo)
    gk = names_w.index("greedy")
    fitread[w] = {"sets": dict(zip(names_w, [[round(a, 4), round(c, 4)] for a, c in zip(x, y)])), "spearman": round(pearson(ranks(x), ranks(y)), 4),
                  "spearman_without_greedy": round(pearson(ranks(xo), ranks(yo)), 4),
                  "line_without_greedy": {"slope_per_fit_unit": round(b, 4), "greedy_predicted": round(my + b * (x[gk] - mx), 4), "greedy_observed": round(y[gk], 4)}}
res["fit_vs_read"] = fitread

# ---- 9. overlaps, items no earlier set solves, banked samples, the 20 items of known answers 10 and 12
allsets = {**{n: s1[n]["set"] for n in ("agent_a", "agent_b", "gradient_top16", "direct_top16", "surrogate", "random")},
           **{n: s2[n]["set"] for n in ("script_columns", "script_direct")}, "script_raw": s3["script_raw"]["set"]}
res["overlap_with_greedy"] = {n: len(set(key(s)) & set(key(s3["greedy"]["set"]))) for n, s in allsets.items()}
early = ("agent_a", "agent_b", "gradient_top16", "script_columns", "script_direct")
res["union"] = {w: {"earlier_five_solve": sum(any(FL[w]["strict"][c][i] for c in early) for i in IDS[w]),
                    "greedy_only": sum(FL[w]["strict"]["greedy"][i] and not any(FL[w]["strict"][c][i] for c in early) for i in IDS[w]),
                    "earlier_only": sum(not FL[w]["strict"]["greedy"][i] and any(FL[w]["strict"][c][i] for c in early) for i in IDS[w])} for w in IDS}


def sample(w, c, right):
    """The first item in decode order scored `right`, among items whose prompt and gold are ASCII (some bank items hold mis-encoded
    text; the decodes rows store no token probabilities)."""
    i = next(i for i in IDS[w] if bool(FL[w]["strict"][c][i]) == right and (bank[i]["context"] + bank[i]["gold"]).isascii())
    return {"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"], "generated": rows[(w, c)][i]["generated"],
            "stop": rows[(w, c)][i].get("stop"), "n_steps": rows[(w, c)][i].get("n_steps")}


res["samples"] = {w: {"greedy_right": sample(w, "greedy", True), "greedy_wrong": sample(w, "greedy", False)} for w in IDS}


def five(ids):
    by = collections.defaultdict(list)
    for i in ids:
        by[bank[i]["task"]].append(i)
    return [i for t in sorted(by) for i in by[t][:5]]


res["known_answer_items"] = {g: [{"id": i, "stored": rows[(w, c)][i]["generated"], "strict": bool(FL[w]["strict"][c][i])} for i in five(IDS[w])]
                             for g, w, c in (("10 agent_b test", "test", "agent_b"), ("12 script_columns fresh", "fresh", "script_columns"))}
res["stored_gates"] = fm["steps"]["summary"]["gates"]
res["fit_scores"] = {n: round(v, 4) for n, v in fits.items()}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("log_requesters", "pool", "store", "script_raw", "heads_in_rankings", "items", "right", "stored_flags_differ", "right_equals_stored_metrics",
          "job_sentences", "sentence_under_50_seeds_2000_draws", "task_seed_byte_sums", "sentence_under_50_seeds_2000_draws_lockstep",
          "raw_sentence_under_10_seeds_10000_draws", "ins_sub_position_correlation", "fit_vs_read", "overlap_with_greedy", "union", "fit_scores"):
    print(k, json.dumps(res[k], ensure_ascii=False))
print("greedy", json.dumps({k: v for k, v in res["greedy"].items() if k != "path"}))
for q in res["greedy"]["path"]:
    print(" ", json.dumps(q))
for w in IDS:
    for rule in res["intervals"][w]:
        for p, v in res["intervals"][w][rule].items():
            print(w, rule, p, json.dumps(v))
print("job", json.dumps(res["job_intervals"]))
