"""Audit of map_1 from its stored rows (AUDIT_2026-11-11c §3). Standard library only.

python3 -I audit_map1.py <map_1 decodes.jsonl> <map_1 metrics.json> <dist_1 decodes.jsonl> <join_3 decodes.jsonl> <published.jsonl> <out.json>

Flags re-scored from text and gold (strict and lenient as in audit_srows1.py). Intervals: 10,000 draws within task, seed fixed. The
frozen rule is re-applied to the stored per-layer records and the recomputed differences. "Follows the item" is measured against a
null (each item's sentence replaced by the next item's of the same task, cyclic). Fidelity after the norm: each step record holds,
per layer, landed = ‖N(written) − N(own)‖ over the written rows and own = ‖N(own)‖ (N the host's post_attention_layernorm); their
ratio at the first step is read per layer.
"""
import collections
import difflib
import json
import random
import re
import sys

dec_p, met_p, dist_p, j3_p, pub_p, out_p = sys.argv[1:7]
TASKS = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
EDIT = TASKS[1:]
DRAWS = 10000
H = "stage1-step1907359-tokens4001B"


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
        assert r["host"] == H and r["condition"] not in rows[r["id"]]
        rows[r["id"]][r["condition"]] = r
dist = collections.defaultdict(dict)
for line in open(dist_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        dist[r["id"]][(r.get("host") or "main", r["condition"])] = r
j3 = collections.defaultdict(dict)
for line in open(j3_p, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        j3[r["id"]][r["condition"]] = r
C = ["O", "F_map", "S_map", "main_map", "F_mapT", "S_mapT", "F_shuffled", "F_procrustes"]
SUB_C = {"F_shuffled", "F_procrustes"}
task_of = {i: bank[i]["task"] for i in ids}
sub = [i for i in ids if "F_shuffled" in rows[i]]
assert len(sub) == 100 and all("F_procrustes" in rows[i] for i in sub)
assert all(set(rows[i]) == set(C) - (set() if i in sub else SUB_C) for i in ids)
rng = random.Random(20261111)


def setup(xs):
    bt = {t: [i for i in xs if task_of[i] == t] for t in TASKS}
    dr = [{t: [rng.randrange(len(bt[t])) for _ in bt[t]] for t in TASKS} for _ in range(DRAWS)]
    return bt, dr


SETS = {"all": setup(ids), "sub": setup(sub)}


def boot(f, which):
    bt, dr = SETS[which]
    mean = sum(sum(f[i] for i in bt[t]) / len(bt[t]) for t in TASKS) / len(TASKS)
    vals = [sum(sum(f[bt[t][k]] for k in d[t]) / len(d[t]) for t in TASKS) / len(TASKS) for d in dr]
    return {"mean": round(mean, 6), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


on = lambda c: "sub" if c in SUB_C else "all"      # noqa: E731
fl = {r: {c: {i: (strict if r == "strict" else lenient)(rows[i][c]["generated"], bank[i]["gold"]) for i in ids if c in rows[i]}
          for c in C} for r in ("strict", "lenient")}
stored_differ = {c: sum(fl["strict"][c][i] != (rows[i][c]["correct"] in (True, "True")) for i in fl["strict"][c]) for c in C}
acc = {}
for r in fl:
    acc[r] = {}
    for c in C:
        bt = SETS[on(c)][0]
        acc[r][c] = {"right_per_task": [sum(fl[r][c][i] for i in bt[t]) for t in TASKS], **boot({i: float(v) for i, v in fl[r][c].items()}, on(c))}
    acc[r]["O_on_sub"] = {"right_per_task": [sum(fl[r]["O"][i] for i in SETS["sub"][0][t]) for t in TASKS],
                          **boot({i: float(fl[r]["O"][i]) for i in sub}, "sub")}
PAIRS = [("F_map", "O"), ("F_map", "S_map"), ("S_map", "O"), ("main_map", "O"), ("F_mapT", "O"), ("F_mapT", "S_mapT"), ("S_mapT", "O"),
         ("F_shuffled", "O"), ("F_procrustes", "O"), ("main_map", "S_map")]
diffs = {r: {f"{x}_minus_{y}": boot({i: float(fl[r][x][i]) - float(fl[r][y][i]) for i in fl[r][x]}, on(x)) for x, y in PAIRS} for r in fl}
fixed_broken = {r: {c: {"fixed": sum(fl[r][c][i] and not fl[r]["O"][i] for i in fl[r][c]),
                        "broken": sum(fl[r]["O"][i] and not fl[r][c][i] for i in fl[r][c])} for c in C[1:]} for r in fl}
texts_differ = {c: sum(rows[i][c]["generated"] != rows[i]["O"]["generated"] for i in fl["strict"][c]) for c in C[1:]}
eq = {"main_map_equals_host_alone": sum(rows[i]["main_map"]["generated"] == rows[i]["O"]["generated"] for i in ids),
      "main_map_equals_main_alone_join_3": sum(rows[i]["main_map"]["generated"] == j3[i]["O"]["generated"] for i in ids),
      "F_map_equals_main_F_join_join_3": sum(rows[i]["F_map"]["generated"] == j3[i]["all"]["generated"] for i in ids),
      "H_alone_equals_dist_1_H_alone": sum(rows[i]["O"]["generated"] == dist[i][(H, "O")]["generated"] for i in ids),
      "S_map_equals_main_map": sum(rows[i]["S_map"]["generated"] == rows[i]["main_map"]["generated"] for i in ids)}
cw = [i for i in ids if task_of[i] == "contains_word"]
yes_no = {}
for c in C:
    xs = [i for i in cw if c in rows[i]]
    a = [answer(rows[i][c]["generated"]).strip() for i in xs]
    yes_no[c] = {"items": len(xs), "Yes": a.count("Yes"), "No": a.count("No"), "The": a.count("The"),
                 "starts_The": sum(x.startswith("The") for x in a), "other": len(a) - a.count("Yes") - a.count("No") - a.count("The"),
                 "gold_Yes": sum(bank[i]["gold"] == "Yes" for i in xs)}
lenient_not_strict = {c: [i for i in fl["strict"][c] if fl["lenient"][c][i] and not fl["strict"][c][i]] for c in C}
lenient_not_strict_texts = {c: [rows[i][c]["generated"] for i in v][:3] for c, v in lenient_not_strict.items() if v}
lenient_not_strict = {c: {"n": len(v), "by_task": {t: sum(task_of[i] == t for i in v) for t in TASKS}} for c, v in lenient_not_strict.items()}

# follows the item, against the other-item null
other = {}
for t in TASKS:
    v = [i for i in ids if task_of[i] == t]
    for k, i in enumerate(v):
        other[i] = v[(k + 1) % len(v)]


def follows(get, xs):
    out = {}
    for name, partner in (("own", lambda i: i), ("null_other_item", lambda i: other[i])):
        n4 = first = 0
        ratios = []
        for i in xs:
            j = partner(i)
            a = answer(get(i))
            aw = words(a)
            n4 += any(len(w) >= 4 and w in set(aw) for w in words(bank[j]["word_or_sentence"]))
            first += bool(aw) and aw[0] == words(bank[j]["word_or_sentence"])[0]
            ratios.append(difflib.SequenceMatcher(None, a.strip(), bank[j]["gold"].strip(), autojunk=False).ratio())
        out[name] = {"word4": n4, "first_word": first, "ratio_to_gold_mean": round(sum(ratios) / len(ratios), 3)}
    return out


edit_all = [i for i in ids if task_of[i] in EDIT]
edit_sub = [i for i in sub if task_of[i] in EDIT]
fol = {c: {"items": len(edit_sub if c in SUB_C else edit_all), **follows(lambda i, c=c: rows[i][c]["generated"], edit_sub if c in SUB_C else edit_all)}
       for c in C}
fol["dist_1_nomap_F_join_on_H"] = {"items": 160, **follows(lambda i: dist[i][(H, "all")]["generated"], edit_all)}
fol["dist_1_nomap_S_join_on_H"] = {"items": 160, **follows(lambda i: dist[i][(H, "S")]["generated"], edit_all)}
fol["H_alone_on_sub"] = {"items": 80, **follows(lambda i: rows[i]["O"]["generated"], edit_sub)}
lead_space = {c: sum(rows[i][c]["generated"][:1] == " " for i in (edit_sub if c in SUB_C else edit_all)) for c in C}
right_by_task_edit = {c: {t: sum(fl["strict"][c][i] for i in fl["strict"][c] if task_of[i] == t) for t in EDIT} for c in C}

# fidelity after the norm, in the decodes' own forwards
fid = {}
for c in C[1:]:
    first = collections.defaultdict(list)
    allr = collections.defaultdict(list)
    share = []
    for i in fl["strict"][c]:
        st = rows[i][c]["steps"]
        for L, (l, o) in enumerate(zip(st[0]["landed"], st[0]["own"])):
            if o > 0:
                first[L].append(l / o)
        for s in st:
            share.append(s["carried_share"])
            for L, (l, o) in enumerate(zip(s["landed"], s["own"])):
                if o > 0:
                    allr[L].append(l / o)
    fid[c] = {"first_step_median_by_layer": {L: round(pct(first[L], 50), 3) for L in sorted(first)},
              "first_step_median_over_layers": round(sum(pct(first[L], 50) for L in first) / len(first), 3),
              "all_steps_mean": round(sum(sum(v) for v in allr.values()) / sum(len(v) for v in allr.values()), 3),
              "carried_share_mean": round(sum(share) / len(share), 4)}
for c in ("all", "S"):
    first = collections.defaultdict(list)
    for i in ids:
        s = dist[i][(H, c)]["steps"][0]
        for L, (l, o) in enumerate(zip(s["landed"], s["own"])):
            if o > 0:
                first[L].append(l / o)
    fid[f"dist_1_nomap_{c}_on_H"] = {"first_step_median_by_layer": {L: round(pct(first[L], 50), 3) for L in sorted(first)},
                                     "first_step_median_over_layers": round(sum(pct(first[L], 50) for L in first) / len(first), 3)}

# the fit table from map_fit
mf = m["steps"]["map_fit"]
lay, layT = mf["layers"], mf["layers_task_format"]
mean = lambda v: sum(v) / len(v)      # noqa: E731
fit = {"heldout": {k: mean([r[k] for r in lay]) for k in ("ridge", "identity", "mean_predictor", "procrustes", "shuffled")},
       "items": {k: mean([r["items_error"][k] for r in lay]) for k in ("ridge", "identity", "mean_predictor", "procrustes")},
       "heldout_task_format": mean([r["ridge"] for r in layT]), "items_task_format": mean([r["items_error"]["ridge"] for r in layT]),
       "items_ridge_min_max": [min((r["items_error"]["ridge"], r["layer"]) for r in lay), max((r["items_error"]["ridge"], r["layer"]) for r in lay)],
       "items_ridgeT_min_max": [min((r["items_error"]["ridge"], r["layer"]) for r in layT), max((r["items_error"]["ridge"], r["layer"]) for r in layT)],
       "items_identity_task_format_mean": mean([r["items_error"]["identity"] for r in layT]),
       "stored_summary": {"heldout": m["steps"]["summary"]["heldout_error_mean"], "items": m["steps"]["summary"]["items_error_mean"],
                          "heldout_task_format": m["steps"]["results"]["map"]["heldout_error_mean_task_format"],
                          "items_task_format": m["steps"]["results"]["map"]["items_error_mean_task_format"]}}
edge_gain = {}
for name, L_ in (("ridge", lay), ("ridgeT", layT)):
    edge_gain[name] = {}
    for r in L_:
        if r["lambda_edge"]:
            e = r["heldout_error_by_lambda_factor"]
            edge_gain[name][r["layer"]] = {"at_1e-06": round(e["1e-06"], 5), "at_1e-05": round(e["1e-05"], 5),
                                           "relative_drop_from_1e-05": round((e["1e-05"] - e["1e-06"]) / e["1e-05"], 5)}
fit["lambda_edge_effect"] = edge_gain

# the frozen rule re-applied
REF = m["steps"]["results"]["map"]["reference_skill_part"]


def rule(d, rec):
    if d["lo"] > 0 and d["mean"] >= REF / 2:
        s = "carries"
    elif d["mean"] < REF / 4 or d["lo"] <= 0 <= d["hi"]:
        s = "it does not"
    else:
        s = "partly"
    counted = [r for r in rec]
    passing = [r["layer"] for r in rec if r["coverage"] >= 0.5 and r["ridge_pass"] >= 0.5]
    failing = [r["layer"] for r in rec if not (r["coverage"] >= 0.5 and r["ridge_pass"] >= 0.5)]
    if s == "it does not" and len(passing) < 0.75 * len(counted):
        s = "not readable (layers " + ", ".join(map(str, failing)) + ")"
    return {"sentence": s, "passing_layers": len(passing), "failing": failing,
            "r_above_2": [r["layer"] for r in rec if r["ridge_pass"] > 2], "c_below_0.5": [r["layer"] for r in rec if r["coverage"] < 0.5]}


stored_d = m["steps"]["summary"]["differences"]
rerun = {"question_maps_stored_diff": rule(stored_d["F_map_minus_S_map"], m["steps"]["results"]["map"]["layers"]),
         "task_maps_stored_diff": rule(stored_d["F_mapT_minus_S_mapT"], m["steps"]["results"]["map"]["layers_task_format"]),
         "question_maps_my_diff_strict": rule(diffs["strict"]["F_map_minus_S_map"], m["steps"]["results"]["map"]["layers"]),
         "task_maps_my_diff_strict": rule(diffs["strict"]["F_mapT_minus_S_mapT"], m["steps"]["results"]["map"]["layers_task_format"]),
         "task_maps_my_diff_lenient": rule(diffs["lenient"]["F_mapT_minus_S_mapT"], m["steps"]["results"]["map"]["layers_task_format"]),
         "stored_readings": {"map": m["steps"]["summary"]["map_reading"], "task": m["steps"]["summary"]["map_reading_task_format"],
                             "notes": m["steps"]["summary"]["notes"]},
         "S_map_minus_O_stored_hi": stored_d["S_map_minus_O"]["hi"]}


def sample(i, c):
    return {"id": i, "condition": c, "prompt_tail": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            "text": rows[i][c]["generated"], "strict": fl["strict"][c][i], "lenient": fl["lenient"][c][i],
            "H_alone": rows[i]["O"]["generated"]}


samples = {}
for c in C:
    xs = [i for i in fl["strict"][c] if task_of[i] != "contains_word"]
    right = [i for i in xs if fl["strict"][c][i]]
    rightcw = [i for i in fl["strict"][c] if fl["strict"][c][i]]
    wrong = [i for i in xs if not fl["strict"][c][i]]
    samples[c] = {"right_edit": sample(right[0], c) if right else None, "right_any": sample(rightcw[0], c) if rightcw else None,
                  "wrong_edit": sample(wrong[0], c)}
opened = {c: [sample(i, c)["text"] for i in edit_all if c in rows[i]][:12] for c in ("F_map", "S_map", "main_map", "F_mapT", "S_mapT")}

res = {"stored_strict_flags_differ": stored_differ, "accuracy": acc, "differences": diffs, "fixed_broken": fixed_broken,
       "texts_differ_from_alone": texts_differ, "equalities": eq, "contains_word": yes_no, "lenient_not_strict": lenient_not_strict,
       "lenient_not_strict_texts": lenient_not_strict_texts, "follows_edit_tasks": fol, "edit_texts_starting_with_space": lead_space,
       "right_by_edit_task": right_by_task_edit, "fidelity_after_norm": fid, "fit": fit, "rule_reapplied": rerun,
       "samples": samples, "opened_edit_texts": opened}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
for k in ("stored_strict_flags_differ", "differences", "fixed_broken", "texts_differ_from_alone", "equalities", "contains_word",
          "lenient_not_strict", "follows_edit_tasks", "edit_texts_starting_with_space", "right_by_edit_task", "rule_reapplied"):
    print(k, json.dumps(res[k]))
print("acc", json.dumps({r: {c: acc[r][c] for c in acc[r]} for r in acc}))
print("fit", json.dumps(fit))
for c, v in fid.items():
    print("fid", c, json.dumps(v))
