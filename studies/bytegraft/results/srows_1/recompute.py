"""srows_1: every number of the journal entry recomputed from the stored rows, asserted equal to metrics.json where it is stored.

python3 -I recompute.py <metrics.json> <decodes.jsonl> <published.jsonl> <out.json>
Inputs: s3 results/bytegraft/join/srows_1/out/{metrics.json,decodes.jsonl}; bank/smoke_7/season_1/published.jsonl (gold, prompt).
1. Strict flags: the stored `correct`, and re-scored from text and gold (the first len(gold + closing quote) bytes equal them; the
   closing quote is ` "` after a gold that starts with a space, `"` otherwise, as bytegraft_score.closing).
2. Lenient read: the text before the first double quote, stripped, equals the stripped gold (bytegraft_jeopardy.answer_of).
3. Per task and over the five word tasks, for O, deciding and S_rows under both reads; fixed and broken against O; texts and
   tokens that differ from O's.
4. The S_rows cells (one per row, layer and step where F lands something): count, share inside [0.8, 1.25], share saturated, the
   ratio's and k's percentiles (numpy's default rule, as the job).
5. Review C1 (records only): at the first step both runs write at the last prompt row only; per layer, S_rows' landed size over
   `deciding`'s landed size there. At layer 0 the two streams are equal, so S_rows' target must equal `deciding`'s landed size.
6. Samples: the first item (item order) that S_rows gets right and O wrong, and the first that `deciding` gets right and S_rows
   wrong; each also among the four edit tasks (contains_word left out).
"""
import collections
import json
import sys

import numpy as np

metrics, decodes, published, out = sys.argv[1:5]
m = json.load(open(metrics))
S = m["steps"]["summary"]
cells_stored = m["steps"]["results"]["srows"]["cells"]
ids = m["steps"]["items"]["ids"]
assert len(ids) == 200
bank = {}
for line in open(published, encoding="utf-8"):
    r = json.loads(line)
    bank[r["id"]] = r
by = collections.defaultdict(dict)
for line in open(decodes, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        assert r["condition"] not in by[r["id"]], (r["id"], r["condition"])
        by[r["id"]][r["condition"]] = r
assert set(by) == set(ids) and all(set(c) == {"O_plain", "O", "deciding", "S_rows", "F"} for c in by.values())
CONDS = ["O", "deciding", "S_rows"]
tasks = sorted({bank[i]["task"] for i in ids})
assert tasks == ["contains_word", "del_word", "ins_word", "sub_word", "swap_word"]


def flag(v):
    assert v in (True, False, "True", "False"), v
    return v in (True, "True")


def strict(text, gold):
    target = (gold + (' "' if gold.startswith(" ") else '"')).encode("utf-8")
    return text.encode("latin-1")[:len(target)] == target


def lenient(text, gold):
    return text.encode("latin-1").decode("utf-8", "replace").split('"', 1)[0].strip() == gold.strip()


reads = {"strict": {}, "lenient": {}}
for c in CONDS + ["O_plain"]:
    reads["strict"][c] = {i: flag(by[i][c]["correct"]) for i in ids}
    rescored = {i: strict(by[i][c]["generated"], bank[i]["gold"]) for i in ids}
    assert rescored == reads["strict"][c], c
    reads["lenient"][c] = {i: lenient(by[i][c]["generated"], bank[i]["gold"]) for i in ids}
assert all(by[i]["O_plain"]["generated"] == by[i]["O"]["generated"] for i in ids)


def mean(read, c, task=None):
    sel = [i for i in ids if task is None or bank[i]["task"] == task]
    return sum(reads[read][c][i] for i in sel) / len(sel)


table = {r: {c: {**{t: mean(r, c, t) for t in tasks}, "mean": mean(r, c)} for c in CONDS} for r in reads}
for r in reads:
    for c in CONDS:
        assert abs(table[r][c]["mean"] - S["accuracy"][r][c]["mean"]) < 1e-12, (r, c)
    for x, y in (("S_rows", "O"), ("deciding", "O"), ("S_rows", "deciding")):
        assert abs(table[r][x]["mean"] - table[r][y]["mean"] - S["differences"][r][f"{x}_minus_{y}"]["mean"]) < 1e-12, (r, x, y)


def fixed_broken(r, x, y):
    return {"fixed": sum(reads[r][x][i] and not reads[r][y][i] for i in ids),
            "broken": sum(reads[r][y][i] and not reads[r][x][i] for i in ids)}


paired = {r: {f"{x}_vs_{y}": fixed_broken(r, x, y) for x, y in (("S_rows", "O"), ("deciding", "O"), ("S_rows", "deciding"))}
          for r in reads}
differ = {c: {"text": sum(by[i][c]["generated"] != by[i]["O"]["generated"] for i in ids),
              "tokens": sum(by[i][c]["tokens"] != by[i]["O"]["tokens"] for i in ids)} for c in ("deciding", "S_rows")}
differ["S_rows_vs_deciding"] = {"text": sum(by[i]["S_rows"]["generated"] != by[i]["deciding"]["generated"] for i in ids)}

cells = [x for i in ids for s in by[i]["S_rows"]["steps"] for layer in s["cells"] for x in layer if x["target"] > 0]
ratio = np.array([x["ratio"] for x in cells])
ks = np.array([x["k"] for x in cells])
inside = (ratio >= 0.8) & (ratio <= 1.25)
sat = np.array([bool(x["saturated"]) for x in cells])
pct = lambda v: {str(q): float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)}  # noqa: E731
cells_out = {"n": len(cells), "inside_band_share": float(inside.mean()), "saturated_share": float(sat.mean()),
             "saturated_and_inside": int((sat & inside).sum()), "outside": int((~inside).sum()), "ratio": pct(ratio), "k": pct(ks)}
assert cells_out["n"] == cells_stored["n"] == 132096
assert abs(cells_out["inside_band_share"] - cells_stored["inside_band_share"]) < 1e-12
assert abs(cells_out["saturated_share"] - cells_stored["saturated_share"]) < 1e-12
for q in ("5", "25", "50", "75", "95"):
    assert abs(cells_out["ratio"][q] - cells_stored["ratio"][q]) < 1e-12 and abs(cells_out["k"][q] - cells_stored["k"][q]) < 1e-12

first = []
layer0_gap = 0.0
for i in ids:
    a, b = by[i]["S_rows"]["steps"][0], by[i]["deciding"]["steps"][0]
    if not (a["last_carried"] and b["last_carried"]):
        continue
    assert all(len(layer) == 1 for layer in a["cells"]), i
    layer0_gap = max(layer0_gap, abs(a["cells"][0][0]["target"] - b["landed"][0]) / b["landed"][0])
    first.append([a["landed"][L] / b["landed"][L] for L in range(16)])
first = np.array(first)
assert layer0_gap < 1e-4, layer0_gap
c1 = {"items_both_carry_last_row_at_step_0": len(first), "layer0_target_vs_deciding_landed_worst_relative_gap": layer0_gap,
      "S_rows_landed_over_deciding_landed_by_layer": {str(L): {"5": float(np.percentile(first[:, L], 5)),
                                                               "50": float(np.median(first[:, L])),
                                                               "95": float(np.percentile(first[:, L], 95))} for L in range(16)},
      "layers_1_to_15_pooled": pct(first[:, 1:].ravel()),
      "note": "at step 0 both runs read the same prompt; from layer 1 on, S_rows' stream carries S's scaled writes at earlier layers "
              "and deciding's carries F's, so S_rows' target (F's correction in its own stream) need not equal what deciding applied"}


def sample(i):
    return {"id": i, "prompt_last_line": bank[i]["context"].split("\n")[-1], "gold": bank[i]["gold"],
            **{c: {"text": by[i][c]["generated"], "strict": reads["strict"][c][i], "lenient": reads["lenient"][c][i]} for c in CONDS}}


samples = {}
for name, rule in (("S_rows_right_O_wrong", lambda i: reads["strict"]["S_rows"][i] and not reads["strict"]["O"][i]),
                   ("deciding_right_S_rows_wrong", lambda i: reads["strict"]["deciding"][i] and not reads["strict"]["S_rows"][i])):
    samples[name] = sample(next(i for i in ids if rule(i)))
    samples[name + "_edit_task"] = sample(next(i for i in ids if rule(i) and bank[i]["task"] != "contains_word"))
result = {"items": len(ids), "accuracy": table, "paired": paired, "differ_from_O": differ, "cells": cells_out, "c1_first_step": c1,
          "samples": samples,
          "checks": "strict flags re-scored from text and gold equal the stored ones for O_plain, O, deciding, S_rows; O_plain's text "
                    "equals O's on every item; every mean, difference and cell statistic equals metrics.json"}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: result[k] for k in ("paired", "differ_from_O", "cells")}, indent=1))
print(json.dumps(table, indent=1))
print(json.dumps(c1["layers_1_to_15_pooled"]), c1["items_both_carry_last_row_at_step_0"], layer0_gap)
