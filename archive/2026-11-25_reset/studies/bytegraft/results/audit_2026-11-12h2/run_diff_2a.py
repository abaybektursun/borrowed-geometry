"""AUDIT h2, diff_2a (code 988d97f7674d): run_diff2a's differences, accuracies and sentences (fresh, fresh_U_late_note, logit) rebuilt
from stored rows under each draw scheme.

python3 -I run_diff_2a.py <code root> <diff_2a decodes.jsonl> <diff_2a metrics.json> <diff_1 decodes.jsonl> <pair_1 metrics.json> <join_3 metrics.json> <published.jsonl> <out.json>

The 200: join_3's ids cut to the word tasks, in join_3's order; H alone, P1, P2, P1H, P1H_early, dF_U_early, dF_U_15 from diff_2a's rows
(set "diff_1 items"); dF_U from diff_1's stored rows at H (as the job). The fresh 100: pair_1's ids cut to the word tasks, in pair_1's
order; all five conditions from diff_2a's rows (set "fresh").
"""
import json
import sys

root, d2_p, m2_p, d1_p, p1m_p, j3m_p, pub_p, out_p = sys.argv[1:9]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("988d97f7674d", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
H = BJ.MAP_HOST
ids = [i for i in json.load(open(j3m_p))["steps"]["items"]["ids"] if pub[i]["task"] in BJ.WORD_TASKS]
items = [pub[i] for i in ids]
d2, d1 = L.jl(d2_p), L.jl(d1_p)
recs = {c: {r["id"]: r for r in d2 if r["host"] == H and r["set"] == "diff_1 items" and r["condition"] == c}
        for c in ("O", "P1", "P2", "P1H", "P1H_early", "dF_U_early", "dF_U_15")}
recs["dF_U"] = {r["id"]: r for r in d1 if r.get("host") == H and r["condition"] == "dF_U"}
assert all(set(v) == set(ids) for v in recs.values())
fresh_ids = [i for i in json.load(open(p1m_p))["steps"]["items"]["ids"] if pub.get(i, {}).get("task") in BJ.WORD_TASKS]
fresh = [pub[i] for i in fresh_ids]
rf = {c: {r["id"]: r for r in d2 if r["host"] == H and r["set"] == "fresh" and r["condition"] == c}
      for c in ("O", "dF_U", "dF_U_late", "dF_idH", "dF_U_other")}
assert all([r["id"] for r in d2 if r["set"] == "fresh" and r["condition"] == c] == fresh_ids for c in rf)


def compute() -> dict:
    P = {"fresh dF_U-O": BJ.diff_pair(fresh, rf, "dF_U", "O"), "fresh dF_U-other": BJ.diff_pair(fresh, rf, "dF_U", "dF_U_other"),
         "fresh dF_U_late-O": BJ.diff_pair(fresh, rf, "dF_U_late", "O"), "fresh dF_U_late-other": BJ.diff_pair(fresh, rf, "dF_U_late", "dF_U_other"),
         "fresh dF_idH-O": BJ.diff_pair(fresh, rf, "dF_idH", "O"), "fresh dF_U_other-O": BJ.diff_pair(fresh, rf, "dF_U_other", "O"),
         **{f"{x}-{y}": BJ.diff_pair(items, recs, x, y) for x, y in (("dF_U", "P1"), ("dF_U", "P2"), ("dF_U", "P1H"), ("dF_U_early", "P1H_early"),
                                                                     ("P1", "O"), ("P2", "O"), ("P1H", "O"), ("P1H_early", "O"), ("dF_U_early", "O"),
                                                                     ("dF_U_15", "O"), ("dF_U", "O"))}}
    g = lambda k: P[k]["edit"]["strict"]["mean"]      # noqa: E731
    return {"differences": P, "accuracy": {**{f"fresh {c}": BJ.diff_acc(fresh, rf, c) for c in rf}, **{c: BJ.diff_acc(items, recs, c) for c in recs}},
            "sentences": {"fresh": BJ.fresh_sentence(g("fresh dF_U-O"), g("fresh dF_U-other")),
                          "fresh_U_late_note": BJ.fresh_sentence(g("fresh dF_U_late-O"), g("fresh dF_U_late-other")),
                          "logit": BJ.logit_sentences(g("dF_U-P1H"), g("dF_U_early-P1H_early"), g("dF_U-P1"), g("dF_U-P2"))}}


stored = json.load(open(m2_p))["steps"]["results"]["diff2"]
L.run("diff_2a", compute, [BJ], job_fn, BJ.SEED, {k: stored[k] for k in ("differences", "accuracy", "sentences")}, out_p)
