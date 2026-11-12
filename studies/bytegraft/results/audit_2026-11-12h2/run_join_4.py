"""AUDIT h2, join_4 (code 425fde9133eb): tables and the strict scoring block (tables and localize on the strict and the old flags) rebuilt
from stored rows under each draw scheme.

python3 -I run_join_4.py <h2lib folder> <code root> <join_4 decodes.jsonl> <join_4 metrics.json> <published.jsonl> <out.json>
Items: metrics items.ids (equal to the decode order), published items. correct[c] (strict), correct_old[c] and recs[c] from the stored rows
(F's rows are join_3's strict records as the run stored them; no O + P0).
"""
import json
import sys

lib_dir, root, dec_p, m_p, pub_p, out_p = sys.argv[1:7]
sys.path.insert(0, lib_dir)
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("425fde9133eb", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
m = json.load(open(m_p))["steps"]
ids, joins = m["items"]["ids"], m["items"]["joins"]
items = [pub[i] for i in ids]
recs = {}
for r in L.jl(dec_p):
    recs.setdefault(r["condition"], {})[r["id"]] = r
assert list(recs) == ["O_plain", "O"] + joins + ["F"], list(recs)
assert all(recs[c][x["id"]]["task"] == x["task"] for c in recs for x in items)
correct = {c: [recs[c][i]["correct"] for i in ids] for c in recs}


def compute() -> dict:
    tab = BJ.tables(items, correct)
    old = {c: [recs[c][i]["correct_old"] for i in ids] for c in recs}
    strict = {"strict": {**tab, "controls": None}, "old": {**BJ.tables(items, old), "controls": None},
              "tokens_differ_from_O": {c: sum(recs[c][i]["tokens"] != recs["O"][i]["tokens"] for i in ids) for c in joins}}
    strict["landed"] = None
    strict["strict"]["localize"], strict["old"]["localize"] = BJ.localize(items, correct), BJ.localize(items, old)
    strict["equals_all"] = {c: sum(recs[c][i]["equals_all"] for i in ids) for c in joins}
    return {"results": {**{k: tab[k] for k in ("accuracy", "differences", "readings", "paired")}, "scoring": strict},
            "summary": {"readings": tab["readings"], "means": {g: {c: tab["accuracy"][g][c]["mean"] for c in correct} for g in tab["accuracy"]},
                        "strict_readings": {g: {"sentences": v["sentences"], "shares": v["shares"], "gain": v["gain"]}
                                            for g, v in strict["strict"]["localize"].items()},
                        "means_old_rule": {g: {c: strict["old"]["accuracy"][g][c]["mean"] for c in correct} for g in strict["old"]["accuracy"]},
                        "tokens_differ_from_O": strict["tokens_differ_from_O"]}}


sc = m["results"]["scoring"]
stored = {"results": {**{k: m["results"][k] for k in ("accuracy", "differences", "readings", "paired")},
                      "scoring": {k: sc[k] for k in ("strict", "old", "tokens_differ_from_O", "landed", "equals_all")}},
          "summary": {k: m["summary"][k] for k in ("readings", "means", "strict_readings", "means_old_rule", "tokens_differ_from_O")}}
L.run("join_4", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
mine = compute()
print("non-interval values equal stored:", {k: json.dumps(mine["results"]["scoring"][k], sort_keys=True) == json.dumps(sc[k], sort_keys=True)
                                            for k in ("tokens_differ_from_O", "equals_all", "landed")})
