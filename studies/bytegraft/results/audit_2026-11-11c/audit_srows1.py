"""Audit of srows_1 from its stored rows (AUDIT_2026-11-11c §1). Standard library only.

python3 -I audit_srows1.py <srows_1 decodes.jsonl> <srows_1 metrics.json> <join_3 decodes.jsonl> <join_4 decodes.jsonl> <published.jsonl> <out.json>

Every flag is re-scored from text and gold. Strict: the first len(gold + closing quote) bytes of the text (latin-1, one character per
byte) equal gold + closing quote (` "` after a gold that starts with a space, `"` otherwise; bytegraft_score.closing). Lenient: the
UTF-8 text before the first double quote, stripped, equals the stripped gold (bytegraft_jeopardy.answer_of). Intervals: 10,000 draws,
items resampled within each task, the mean of the five task means; seed fixed.
"""
import collections
import difflib
import json
import random
import sys

dec_p, met_p, j3_p, j4_p, pub_p, out_p = sys.argv[1:7]
TASKS = ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]
DRAWS = 10000


def load_rows(p):
    by = collections.defaultdict(dict)
    for line in open(p, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            key = r["condition"] if r.get("host") is None else (r["host"], r["condition"])
            assert key not in by[r["id"]], (r["id"], key)
            by[r["id"]][key] = r
    return by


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


bank = {}
for line in open(pub_p, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
m = json.load(open(met_p))
ids = m["steps"]["items"]["ids"]
by = load_rows(dec_p)
j3, j4 = load_rows(j3_p), load_rows(j4_p)
assert set(by) == set(ids) and len(ids) == 200
task_of = {i: bank[i]["task"] for i in ids}
assert sorted(set(task_of.values())) == TASKS
C = ["O", "deciding", "S_rows"]

flags = {"strict": {}, "lenient": {}}
stored_differ = {}
for c in C + ["O_plain"]:
    flags["strict"][c] = {i: strict(by[i][c]["generated"], bank[i]["gold"]) for i in ids}
    flags["lenient"][c] = {i: lenient(by[i][c]["generated"], bank[i]["gold"]) for i in ids}
    stored_differ[c] = sum(flags["strict"][c][i] != (by[i][c]["correct"] in (True, "True")) for i in ids)

by_task = {t: [i for i in ids if task_of[i] == t] for t in TASKS}


def mean_of(f):
    return sum(sum(f[i] for i in by_task[t]) / len(by_task[t]) for t in TASKS) / len(TASKS)


rng = random.Random(20261111)
draw_idx = [{t: [rng.randrange(len(by_task[t])) for _ in by_task[t]] for t in TASKS} for _ in range(DRAWS)]


def boot(f):
    """f: id -> number. Mean of task means, with the 2.5th and 97.5th percentiles over the draws."""
    vals = []
    for d in draw_idx:
        vals.append(sum(sum(f[by_task[t][k]] for k in d[t]) / len(d[t]) for t in TASKS) / len(TASKS))
    return {"mean": round(mean_of(f), 6), "lo": round(pct(vals, 2.5), 4), "hi": round(pct(vals, 97.5), 4)}


acc = {}
for r in flags:
    acc[r] = {}
    for c in C:
        f = {i: float(flags[r][c][i]) for i in ids}
        acc[r][c] = {"right_per_task": [sum(flags[r][c][i] for i in by_task[t]) for t in TASKS], **boot(f)}
diffs = {}
for r in flags:
    diffs[r] = {}
    for x, y in (("S_rows", "O"), ("deciding", "O"), ("S_rows", "deciding")):
        f = {i: float(flags[r][x][i]) - float(flags[r][y][i]) for i in ids}
        diffs[r][f"{x}_minus_{y}"] = boot(f)
fixed_broken = {r: {f"{x}_vs_{y}": {"fixed": sum(flags[r][x][i] and not flags[r][y][i] for i in ids),
                                    "broken": sum(flags[r][y][i] and not flags[r][x][i] for i in ids)}
                    for x, y in (("S_rows", "O"), ("deciding", "O"), ("S_rows", "deciding"))} for r in flags}
sx = {i for i in ids if flags["strict"]["S_rows"][i] and not flags["strict"]["O"][i]}
dx = {i for i in ids if flags["strict"]["deciding"][i] and not flags["strict"]["O"][i]}
overlap = {"S_rows_fixed": len(sx), "deciding_fixed": len(dx), "both_fixed": len(sx & dx),
           "S_rows_fixed_by_task": {t: sum(task_of[i] == t for i in sx) for t in TASKS}}

text_differ = {"S_rows_vs_O": sum(by[i]["S_rows"]["generated"] != by[i]["O"]["generated"] for i in ids),
               "deciding_vs_O": sum(by[i]["deciding"]["generated"] != by[i]["O"]["generated"] for i in ids),
               "S_rows_vs_deciding": sum(by[i]["S_rows"]["generated"] != by[i]["deciding"]["generated"] for i in ids)}


def ratio(a, b):
    return difflib.SequenceMatcher(None, answer(a), answer(b), autojunk=False).ratio()


# What the scaled write did to the text: for items whose text changed, the difflib ratio of the answer to O's answer.
change = {}
for c in ("S_rows", "deciding"):
    rs = [ratio(by[i][c]["generated"], by[i]["O"]["generated"]) for i in ids if by[i][c]["generated"] != by[i]["O"]["generated"]]
    change[c] = {"changed": len(rs), "ratio_to_O_median": round(pct(rs, 50), 3), "ratio_to_O_below_0.5": sum(x < 0.5 for x in rs),
                 "ratio_to_O_at_least_0.8": sum(x >= 0.8 for x in rs)}
yes_no = {c: {"Yes": sum(answer(by[i][c]["generated"]).strip() == "Yes" for i in by_task["contains_word"]),
              "No": sum(answer(by[i][c]["generated"]).strip() == "No" for i in by_task["contains_word"]),
              "gold_Yes": sum(bank[i]["gold"] == "Yes" for i in by_task["contains_word"])} for c in C}
# edit tasks: does the answer hold every word of the sentence that the gold keeps, i.e. an edit attempt at all?
sentence_words = {}
for c in C:
    n = 0
    for t in TASKS[1:]:
        for i in by_task[t]:
            words = [w for w in bank[i]["word_or_sentence"].replace(".", " ").split() if len(w) >= 4]
            a = answer(by[i][c]["generated"])
            n += any(w in a.split() or w + "." in a.split() for w in words)
    sentence_words[c] = n

# The cells.
cells = []
for i in ids:
    for si, s in enumerate(by[i]["S_rows"]["steps"]):
        for L, layer in enumerate(s["cells"]):
            for x in layer:
                cells.append((i, si, L, x))
pos = [c for c in cells if c[3]["target"] > 0]
zero = [c for c in cells if c[3]["target"] == 0]
ratios = [c[3]["ratio"] for c in pos]
ks = [c[3]["k"] for c in pos]
inside = [0.8 <= r <= 1.25 for r in ratios]
sat = [bool(c[3]["saturated"]) for c in pos]
by_layer = collections.defaultdict(lambda: {"cells": 0, "saturated": 0, "outside": 0, "k": []})
for c, ins, st in zip(pos, inside, sat):
    b = by_layer[c[2]]
    b["cells"] += 1
    b["saturated"] += st
    b["outside"] += not ins
    b["k"].append(c[3]["k"])
layer_table = {L: {"cells": b["cells"], "saturated": b["saturated"], "outside_band": b["outside"],
                   "k_median": round(pct(b["k"], 50), 3), "k_5": round(pct(b["k"], 5), 3), "k_95": round(pct(b["k"], 95), 3)}
               for L, b in sorted(by_layer.items())}
outside_items = sorted({c[0] for c, ins in zip(pos, inside) if not ins})
cells_out = {"n_target_positive": len(pos), "n_target_zero": len(zero), "inside_band": sum(inside),
             "inside_band_share": sum(inside) / len(pos), "outside_band": len(pos) - sum(inside), "saturated": sum(sat),
             "saturated_inside_band": sum(s and i for s, i in zip(sat, inside)),
             "outside_and_not_saturated": sum((not i) and (not s) for s, i in zip(sat, inside)),
             "ratio_pct": {q: pct(ratios, q) for q in (5, 50, 95)}, "ratio_min": min(ratios), "ratio_max": max(ratios),
             "k_pct": {q: pct(ks, q) for q in (5, 25, 50, 75, 95)}, "k_below_1": sum(k < 1 for k in ks),
             "k_within_10pct_of_1": sum(0.9 <= k <= 1.1 for k in ks), "by_layer": layer_table,
             "items_with_a_cell_outside_band": len(outside_items),
             "stored": m["steps"]["results"]["srows"]["cells"]}

# Per-row size: S_rows' landed per layer equals the root sum of squares of its cells' targets times their ratios (the row-sum identity),
# checked at every step; and at the first step, S_rows' landed over deciding's landed per layer.
first = collections.defaultdict(list)
row_identity_worst = 0.0
for i in ids:
    for s in by[i]["S_rows"]["steps"]:
        for L, layer in enumerate(s["cells"]):
            want = sum((x["target"] * (x["ratio"] or 0.0)) ** 2 for x in layer) ** 0.5
            if s["landed"][L] > 0:
                row_identity_worst = max(row_identity_worst, abs(want - s["landed"][L]) / s["landed"][L])
    a, b = by[i]["S_rows"]["steps"][0], by[i]["deciding"]["steps"][0]
    if a["last_carried"] and b["last_carried"]:
        for L in range(16):
            first[L].append(a["landed"][L] / b["landed"][L])
first_step = {"items": len(first[0]), "layer0_median": pct(first[0], 50), "layer0_max_abs_gap": max(abs(x - 1) for x in first[0]),
              "layers_1_15_pooled": {q: round(pct([v for L in range(1, 16) for v in first[L]], q), 3) for q in (5, 50, 95)},
              "by_layer_median": {L: round(pct(first[L], 50), 3) for L in range(16)}}
# Over every step, the summed landed size (all layers) of S_rows against deciding's at the same step index (different texts after the
# first divergence; reported, not a matched comparison).
tot = []
for i in ids:
    for a, b in zip(by[i]["S_rows"]["steps"], by[i]["deciding"]["steps"]):
        sa, sb = sum(x * x for x in a["landed"]) ** 0.5, sum(x * x for x in b["landed"]) ** 0.5
        if sb > 0:
            tot.append(sa / sb)
all_steps = {"step_pairs": len(tot), "S_rows_over_deciding_total_landed": {q: round(pct(tot, q), 3) for q in (5, 50, 95)}}
# Landed relative to the host's own output after the norm (what share of the row's attention write is replaced).
rel = {}
for c in ("deciding", "S_rows"):
    v = [l / o for i in ids for s in by[i][c]["steps"] for l, o in zip(s["landed"], s["own"]) if o > 0]
    rel[c] = {q: round(pct(v, q), 3) for q in (5, 50, 95)}

# Known answers 10 and 21 from the rows.
repro = {"O_vs_join_3_O_text_differ": sum(by[i]["O"]["generated"] != j3[i]["O"]["generated"] for i in ids),
         "O_plain_vs_O_text_differ": sum(by[i]["O_plain"]["generated"] != by[i]["O"]["generated"] for i in ids),
         "deciding_vs_join_4_deciding_text_differ": sum(by[i]["deciding"]["generated"] != j4[i]["deciding"]["generated"] for i in ids),
         "F_record_vs_join_3_F_text_differ": sum(by[i]["F"]["generated"] != j3[i]["F"]["generated"] for i in ids)}


def sample(i):
    ctx = bank[i]["context"]
    return {"id": i, "prompt_tail": ctx.split("\n")[-1], "gold": bank[i]["gold"],
            **{c: {"text": by[i][c]["generated"], "strict": flags["strict"][c][i], "lenient": flags["lenient"][c][i]} for c in C}}


samples = {}
for c in C:
    right = next(i for i in ids if flags["strict"][c][i] and task_of[i] != "contains_word")
    wrong = next(i for i in ids if not flags["strict"][c][i] and task_of[i] != "contains_word")
    samples[c] = {"right": sample(right), "wrong": sample(wrong)}
samples["S_rows_fixed_items"] = [sample(i) for i in ids if i in sx][:5]
samples["journal"] = {i: sample(i) for i in ("published:del_word:009512", "published:del_word:009539", "published:contains_word:003310")}

res = {"stored_strict_flags_differ_from_rescored": stored_differ, "accuracy": acc, "differences": diffs, "fixed_broken": fixed_broken,
       "fixed_overlap": overlap, "text_differ": text_differ, "text_change": change, "contains_word_answers": yes_no,
       "edit_answers_holding_a_sentence_word_of_4_letters_of_160": sentence_words, "cells": cells_out,
       "landed_rowsum_identity_worst_relative_gap": row_identity_worst, "first_step": first_step, "all_steps": all_steps,
       "landed_over_own": rel, "reproduction": repro, "samples": samples}
json.dump(res, open(out_p, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: res[k] for k in ("stored_strict_flags_differ_from_rescored", "differences", "fixed_broken", "fixed_overlap",
                                       "text_differ", "text_change", "contains_word_answers",
                                       "edit_answers_holding_a_sentence_word_of_4_letters_of_160", "reproduction",
                                       "first_step", "all_steps", "landed_over_own", "landed_rowsum_identity_worst_relative_gap")},
                 indent=1))
print(json.dumps({r: {c: {k: v for k, v in acc[r][c].items()} for c in C} for r in acc}))
print(json.dumps({k: v for k, v in cells_out.items() if k != "by_layer"}, indent=1))
print(json.dumps(cells_out["by_layer"]))
