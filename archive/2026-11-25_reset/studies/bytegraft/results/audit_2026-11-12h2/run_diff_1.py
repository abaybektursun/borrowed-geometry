"""AUDIT h2, diff_1 (code 233ccc46c391): run_diff's differences, accuracies and diff_sentences rebuilt from stored rows under each draw scheme.

python3 -I run_diff_1.py <code root> <diff_1 decodes.jsonl> <diff_1 metrics.json> <map_1 decodes.jsonl> <join_3 metrics.json> <published.jsonl> <out.json>

Items: join_3's ids (steps.items.ids) cut to the word tasks, in join_3's order (main() for diffmode). diff_1's decodes carry main alone,
dF_id and the weight-difference arm at main (the last written as condition "O": the second block of 200 main "O" rows), and the joined
conditions and the weight-difference arm at H (written as condition "O", host H). H alone was not written: gate 27 required it equal to
map_1's stored H alone rows in text and strict flag, so those rows give the same flags. The transport cosines are the stored ones.
"""
import json
import sys

root, d1_p, m1_p, map1_p, j3m_p, pub_p, out_p = sys.argv[1:8]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("233ccc46c391", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
ids = [i for i in json.load(open(j3m_p))["steps"]["items"]["ids"] if pub[i]["task"] in BJ.WORD_TASKS]
items = [pub[i] for i in ids]
d1, m1 = L.jl(d1_p), L.jl(map1_p)
H = BJ.MAP_HOST
main_o = [r for r in d1 if r["host"] == "main" and r["condition"] == "O"]
assert len(main_o) == 400 and [r["id"] for r in main_o[:200]] == ids and [r["id"] for r in main_o[200:]] == ids
recs_m = {"O": {r["id"]: r for r in main_o[:200]}, "dF_id": {r["id"]: r for r in d1 if r["host"] == "main" and r["condition"] == "dF_id"},
          "wdiff": {r["id"]: r for r in main_o[200:]}}
joins = "dF_act,dF_E,dF_U,dF_U_late,dF_Upts,dF_idH,dF_act_other,dF_E_other,dF_U_other,dF_Upts_other".split(",")
recs = {"O": {r["id"]: r for r in m1 if r.get("host") == H and r["condition"] == "O"}}
for c in joins:
    recs[c] = {r["id"]: r for r in d1 if r["host"] == H and r["condition"] == c}
recs["wdiff"] = {r["id"]: r for r in d1 if r["host"] == H and r["condition"] == "O"}
assert all(len(recs[c]) == (100 if c.endswith("_other") else 200) for c in recs) and set(recs["O"]) == set(ids)
stored = json.load(open(m1_p))["steps"]["results"]["diff"]
tc = stored["transport_cosine"]


def compute() -> dict:
    P = {"R": BJ.diff_pair(items, recs_m, "dF_id", "O"), "Rw": BJ.diff_pair(items, recs_m, "wdiff", "O"),
         "wdiff_H": BJ.diff_pair(items, recs, "wdiff", "O"), "dF_idH-O": BJ.diff_pair(items, recs, "dF_idH", "O")}
    for m in BJ.DIFF_FULL:
        P.update({f"{m}-O": BJ.diff_pair(items, recs, m, "O"), f"{m}-dF_idH": BJ.diff_pair(items, recs, m, "dF_idH"),
                  f"{m}-other": BJ.diff_pair(items, recs, m, BJ.DIFF_OTHER[m])})
    for c in [c for c in joins if BJ.DIFFS[c][2] in ("rand", "other")]:
        P[f"{c}-O"] = BJ.diff_pair(items, recs, c, "O")
    return {"accuracy_host": {c: BJ.diff_acc(items, recs, c) for c in recs}, "accuracy_main": {c: BJ.diff_acc(items, recs_m, c) for c in recs_m},
            "differences": P, "sentences": BJ.diff_sentences(P, tc)}


L.run("diff_1", compute, [BJ], job_fn, BJ.SEED, {k: stored[k] for k in ("accuracy_host", "accuracy_main", "differences", "sentences")}, out_p)
