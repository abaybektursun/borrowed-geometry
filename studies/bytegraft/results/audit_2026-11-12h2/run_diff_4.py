"""AUDIT h2, diff_4 (code ca2e32504055): the job's differences and d4_sentences rebuilt from stored rows under each draw scheme.

python3 -I run_diff_4.py <code root> <diff_4 decodes.jsonl> <diff_4 metrics.json> <diff_3h decodes.jsonl> <pair_1 metrics.json> <published.jsonl> <out.json>
The 200: H alone, dR_11, PR_11 from run H's rows (host stage1-step1907359-tokens4001B); dR_11_other from diff_4. The fresh 100: pair_1's
word-task ids in their order, all four conditions from diff_4. Item order: diff_4's decode order.
"""
import json
import sys

root, d4_p, m4_p, h3_p, p1m_p, pub_p, out_p = sys.argv[1:8]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("ca2e32504055", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
d4, h3 = L.jl(d4_p), L.jl(h3_p)
order = [r["id"] for r in d4 if r["set"] == "200" and r["condition"] == "dR_11_other"]
items = [pub[i] for i in order]
stored3 = {c: {r["id"]: r for r in h3 if r.get("host") == BJ.MAP_HOST and r["condition"] == c} for c in ("O", "dR_11", "PR_11")}
recs = {c: {i: stored3[c][i] for i in order} for c in stored3}
recs["dR_11_other"] = {r["id"]: r for r in d4 if r["set"] == "200" and r["condition"] == "dR_11_other"}
fresh_ids = [i for i in json.load(open(p1m_p))["steps"]["items"]["ids"] if pub.get(i, {}).get("task") in BJ.WORD_TASKS]
fresh = [pub[i] for i in fresh_ids]
recs_f = {c: {r["id"]: r for r in d4 if r["set"] == "fresh" and r["condition"] == c} for c in ("O", "dR_11", "PR_11", "dR_11_other")}
assert [r["id"] for r in d4 if r["set"] == "fresh" and r["condition"] == "O"] == fresh_ids


def compute() -> dict:
    both = items + fresh
    rb = {c: {**recs[c], **recs_f[c]} for c in ("dR_11", "dR_11_other")}
    P = {"fresh dR_11-O": BJ.diff_pair(fresh, recs_f, "dR_11", "O"), "fresh dR_11-PR_11": BJ.diff_pair(fresh, recs_f, "dR_11", "PR_11"),
         "fresh PR_11-O": BJ.diff_pair(fresh, recs_f, "PR_11", "O"), "fresh dR_11_other-O": BJ.diff_pair(fresh, recs_f, "dR_11_other", "O"),
         "both dR_11-dR_11_other": BJ.diff_pair(both, rb, "dR_11", "dR_11_other"),
         "200 dR_11-dR_11_other": BJ.diff_pair(items, recs, "dR_11", "dR_11_other"), "200 dR_11-O": BJ.diff_pair(items, recs, "dR_11", "O"),
         "200 dR_11-PR_11": BJ.diff_pair(items, recs, "dR_11", "PR_11")}
    g = lambda k, rule="strict": P[k]["edit"][rule]["mean"]      # noqa: E731
    sent = {rule: BJ.d4_sentences(g("fresh dR_11-O", rule), g("fresh dR_11-PR_11", rule), g("both dR_11-dR_11_other", rule)) for rule in ("strict", "lenient")}
    sets = {"200": (items, recs), "fresh": (fresh, recs_f)}
    return {"differences": P, "sentences": sent, "accuracy": {s_: {c: BJ.diff_acc(xs, rr, c) for c in rr} for s_, (xs, rr) in sets.items()}}


stored = json.load(open(m4_p))["steps"]["results"]["diff4"]
L.run("diff_4", compute, [BJ], job_fn, BJ.SEED, {k: stored[k] for k in ("differences", "sentences", "accuracy")}, out_p)
