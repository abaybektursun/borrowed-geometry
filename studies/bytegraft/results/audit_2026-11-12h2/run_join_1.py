"""AUDIT h2, join_1 (code eafdfbab3060): tables (accuracy, differences, readings) rebuilt from stored rows under each draw scheme.

python3 -I run_join_1.py <h2lib folder> <code root> <join_1 decodes.jsonl> <join_1 metrics.json> <dev.jsonl> <F_dev items.parquet> <out.json>
Items: metrics items.ids (equal to the decode order), dev items. correct[c] from the stored rows; F from the job's --rows-f parquet.
"""
import json
import sys

lib_dir, root, dec_p, m_p, dev_p, rf_p, out_p = sys.argv[1:8]
sys.path.insert(0, lib_dir)
import h2lib as L      # noqa: E402
import pandas as pd    # noqa: E402

BJ, = L.import_jobs("eafdfbab3060", root, ["bytegraft_join"])
job_fn = BJ.task_draws
dev = {x["id"]: x for x in L.jl(dev_p)}
m = json.load(open(m_p))["steps"]
ids = m["items"]["ids"]
items = [dev[i] for i in ids]
rows = L.jl(dec_p)
recs = {}
for r in rows:
    recs.setdefault(r["condition"], {})[r["id"]] = r
assert all(recs[c][x["id"]]["task"] == x["task"] for c in recs for x in items)
rows_f = {r["id"]: r for r in pd.read_parquet(rf_p).to_dict("records")}
assert set(rows_f) == set(dev)
correct = {c: [recs[c][i]["correct"] for i in ids] for c in recs}
correct["F"] = [bool(rows_f[i]["correct"]) for i in ids]


def compute() -> dict:
    tab = BJ.tables(items, correct)
    return {"results": {k: tab[k] for k in ("accuracy", "differences", "readings")},
            "summary": {"readings": tab["readings"], "means": {g: {c: tab["accuracy"][g][c]["mean"] for c in correct} for g in tab["accuracy"]}}}


stored = {"results": {k: m["results"][k] for k in ("accuracy", "differences", "readings")},
          "summary": {k: m["summary"][k] for k in ("readings", "means")}}
L.run("join_1", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
