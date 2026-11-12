"""AUDIT h2, srows_1 (code 68bd16ab2ce4): srows_summary (strict and lenient reads, differences, cells, srows_readings) rebuilt from stored
rows under each draw scheme.

python3 -I run_srows_1.py <h2lib folder> <code root> <srows_1 decodes.jsonl> <srows_1 metrics.json> <published.jsonl> <out.json>
Items: metrics items.ids (join_3's word-task items, equal to the decode order), published items (unstrictified gold, as the job passes them).
"""
import json
import sys

lib_dir, root, dec_p, m_p, pub_p, out_p = sys.argv[1:7]
sys.path.insert(0, lib_dir)
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("68bd16ab2ce4", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
m = json.load(open(m_p))["steps"]
ids = m["items"]["ids"]
items = [pub[i] for i in ids]
recs = {}
for r in L.jl(dec_p):
    recs.setdefault(r["condition"], {})[r["id"]] = r
assert list(recs) == ["O_plain", "O", "deciding", "S_rows", "F"], list(recs)
assert all(recs[c][x["id"]]["task"] == x["task"] for c in recs for x in items)


def compute() -> dict:
    sr = BJ.srows_summary(items, recs)
    return {"results": {"srows": sr},
            "summary": {"srows_readings": sr["readings"], "inside_band_share": sr["cells"]["inside_band_share"],
                        "accuracy": {r: {c: v[c]["mean"] for c in BJ.SROWS} for r, v in sr["accuracy"].items()},
                        "differences": {r: {k: v["mean"] for k, v in d.items()} for r, d in sr["differences"].items()}}}


stored = {"results": {"srows": m["results"]["srows"]},
          "summary": {k: m["summary"][k] for k in ("srows_readings", "inside_band_share", "accuracy", "differences")}}
L.run("srows_1", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
mine = compute()["results"]["srows"]["cells"]
print("cells equal stored:", json.dumps(mine, sort_keys=True) == json.dumps(m["results"]["srows"]["cells"], sort_keys=True))
