"""AUDIT h2, join_3 (code 87cbfadcdf30): tables, the strict scoring block (tables and controls on the strict and the old flags, landed_summary)
rebuilt from stored rows under each draw scheme.

python3 -I run_join_3.py <h2lib folder> <code root> <join_3 decodes.jsonl> <join_3 metrics.json> <published.jsonl> <out.json>
Items: metrics items.ids (equal to the decode order), published items. correct[c] (strict) and correct_old[c] and recs[c] from the stored rows.
"""
import json
import sys

import numpy as np

lib_dir, root, dec_p, m_p, pub_p, out_p = sys.argv[1:7]
sys.path.insert(0, lib_dir)
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("87cbfadcdf30", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
m = json.load(open(m_p))["steps"]
ids, joins = m["items"]["ids"], m["items"]["joins"]
items = [pub[i] for i in ids]
recs = {}
for r in L.jl(dec_p):
    recs.setdefault(r["condition"], {})[r["id"]] = r
assert list(recs) == ["O_plain", "O"] + joins + ["F", "O+P0"], list(recs)
assert all(recs[c][x["id"]]["task"] == x["task"] for c in recs for x in items)
correct = {c: [recs[c][i]["correct"] for i in ids] for c in recs}


def compute() -> dict:
    tab = BJ.tables(items, correct)
    old = {c: [recs[c][i]["correct_old"] for i in ids] for c in recs}
    land = BJ.landed_summary(ids, recs, joins)
    con = lambda cr: BJ.controls(items, cr, land["S_scaled"]["matched"], land["S_scaled"]["ratio"])      # noqa: E731
    strict = {"strict": {**tab, "controls": con(correct)}, "old": {**BJ.tables(items, old), "controls": con(old)},
              "tokens_differ_from_O": {c: sum(recs[c][i]["tokens"] != recs["O"][i]["tokens"] for i in ids) for c in joins}}
    strict["landed"] = land
    strict["other_carried_share"] = float(np.mean([s_["carried_share"] for i in ids for s_ in recs["other"][i]["steps"]]))
    return {"results": {**{k: tab[k] for k in ("accuracy", "differences", "readings", "paired")}, "scoring": strict},
            "summary": {"readings": tab["readings"], "means": {g: {c: tab["accuracy"][g][c]["mean"] for c in correct} for g in tab["accuracy"]},
                        "strict_readings": strict["strict"]["controls"]["readings"],
                        "means_old_rule": {g: {c: strict["old"]["accuracy"][g][c]["mean"] for c in correct} for g in strict["old"]["accuracy"]},
                        "tokens_differ_from_O": strict["tokens_differ_from_O"]}}


sc = m["results"]["scoring"]
stored = {"results": {**{k: m["results"][k] for k in ("accuracy", "differences", "readings", "paired")},
                      "scoring": {k: sc[k] for k in ("strict", "old", "tokens_differ_from_O", "landed", "other_carried_share")}},
          "summary": {k: m["summary"][k] for k in ("readings", "means", "strict_readings", "means_old_rule", "tokens_differ_from_O")}}
r = L.run("join_3", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
mine = compute()["results"]["scoring"]
print("landed_summary equals stored:", json.dumps(mine["landed"], sort_keys=True) == json.dumps(sc["landed"], sort_keys=True),
      "other_carried_share equal:", mine["other_carried_share"] == sc["other_carried_share"])
