"""AUDIT h2, join_2 (code 7f82ca547734): tables and assembly rebuilt from stored rows under each draw scheme.

python3 -I run_join_2.py <h2lib folder> <code root> <join_2 decodes.jsonl> <join_2 metrics.json> <published.jsonl> <out.json>
Items: metrics items.ids (equal to the decode order), published items. correct[c] and recs[c] from the stored rows (F decoded in the run).
character_tasks is not rebuilt (no interval, no sentence; it needs the left-out counts of published_sample).
"""
import json
import sys

lib_dir, root, dec_p, m_p, pub_p, out_p = sys.argv[1:7]
sys.path.insert(0, lib_dir)
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("7f82ca547734", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
m = json.load(open(m_p))["steps"]
ids = m["items"]["ids"]
items = [pub[i] for i in ids]
recs = {}
for r in L.jl(dec_p):
    recs.setdefault(r["condition"], {})[r["id"]] = r
assert list(recs) == ["O_plain", "O", "all", "S", "match", "assembled", "F", "O+P0"]
assert all(recs[c][x["id"]]["task"] == x["task"] for c in recs for x in items)
correct = {c: [recs[c][i]["correct"] for i in ids] for c in recs}


def compute() -> dict:
    tab = BJ.tables(items, correct)
    asm = BJ.assembly(items, recs, correct)
    mine = lambda t: [x["id"] for x in items if x["task"] == t]     # noqa: E731
    asm["acted_by_task"] = {t: {"match": sum(recs["match"][i]["acts"] for i in mine(t)), "assembled": sum(recs["assembled"][i]["acts"] for i in mine(t)),
                                "surface": sum(recs["match"][i]["surface"] for i in mine(t)),
                                "joined_top_not_o_top": sum(recs["assembled"][i]["joined_top"] != recs["assembled"][i]["o_top"] for i in mine(t)),
                                "of": len(mine(t))} for t in sorted({x["task"] for x in items})}
    return {"results": {**{k: tab[k] for k in ("accuracy", "differences", "readings", "paired")}, "assembly": asm},
            "summary": {"readings": tab["readings"], "means": {g: {c: tab["accuracy"][g][c]["mean"] for c in correct} for g in tab["accuracy"]},
                        "assembly_readings": asm["readings"], "contains_char": {c: v["mean"] for c, v in asm["contains_char"].items()},
                        "assembled_minus_all_eleven_tasks": asm["eleven_tasks"], "acted_by_task": asm["acted_by_task"]}}


stored = {"results": {k: m["results"][k] for k in ("accuracy", "differences", "readings", "paired", "assembly")},
          "summary": {k: m["summary"][k] for k in ("readings", "means", "assembly_readings", "contains_char", "assembled_minus_all_eleven_tasks",
                                                   "acted_by_task")}}
L.run("join_2", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
