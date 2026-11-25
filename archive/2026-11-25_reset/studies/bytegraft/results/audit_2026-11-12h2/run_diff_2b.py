"""AUDIT h2, diff_2b (code 988d97f7674d): run_diff2b's per-host differences, accuracies and reach sentences, and the rotation arm's
differences, accuracies and rotation sentences, rebuilt from stored rows under each draw scheme.

python3 -I run_diff_2b.py <code root> <diff_2b decodes.jsonl> <diff_2b metrics.json> <diff_1 decodes.jsonl> <join_3 metrics.json> <published.jsonl> <out.json>

The 200: join_3's ids cut to the word tasks, in join_3's order. Per earlier host: host alone, dF_U, dF_U_other from diff_2b's rows (host
alone was written after gate 35 required it equal to dist_1's stored rows). At H: H alone, dF_proc, dF_Eproc and their other-item
controls from diff_2b's rows; dF_idH from diff_1's stored rows at H (as the job). The transport cosines are the stored ones.
"""
import json
import sys

root, d2_p, m2_p, d1_p, j3m_p, pub_p, out_p = sys.argv[1:8]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("988d97f7674d", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
H = BJ.MAP_HOST
ids = [i for i in json.load(open(j3m_p))["steps"]["items"]["ids"] if pub[i]["task"] in BJ.WORD_TASKS]
items = [pub[i] for i in ids]
d2, d1 = L.jl(d2_p), L.jl(d1_p)
hrecs = {name: {c: {r["id"]: r for r in d2 if r["host"] == name and r["condition"] == c} for c in ("O", "dF_U", "dF_U_other")}
         for name in BJ.DIFF2_HOSTS}
rot = {c: {r["id"]: r for r in d2 if r["host"] == H and r["condition"] == c}
       for c in ("O", "dF_proc", "dF_Eproc", "dF_proc_other", "dF_Eproc_other")}
rot["dF_idH"] = {r["id"]: r for r in d1 if r.get("host") == H and r["condition"] == "dF_idH"}
for rr in list(hrecs.values()) + [rot]:
    assert all(len(v) == (100 if c.endswith("_other") else 200) and set(v) <= set(ids) for c, v in rr.items())
stored = json.load(open(m2_p))["steps"]["results"]["diff2"]
tc = stored["rotation"]["transport_cosine"]


def compute() -> dict:
    hosts = {}
    for name in BJ.DIFF2_HOSTS:
        recs = hrecs[name]
        P = {"dF_U-O": BJ.diff_pair(items, recs, "dF_U", "O"), "dF_U-other": BJ.diff_pair(items, recs, "dF_U", "dF_U_other"),
             "dF_U_other-O": BJ.diff_pair(items, recs, "dF_U_other", "O")}
        hosts[name] = {"differences": P, "accuracy": {c: BJ.diff_acc(items, recs, c) for c in recs},
                       "sentence": BJ.reach_sentence(P["dF_U-O"]["edit"]["strict"]["mean"], P["dF_U-other"]["edit"]["strict"]["mean"])}
    P = {f"{x}-{y}": BJ.diff_pair(items, rot, x, y) for x, y in (("dF_proc", "O"), ("dF_Eproc", "O"), ("dF_proc", "dF_proc_other"),
                                                                 ("dF_Eproc", "dF_Eproc_other"), ("dF_proc_other", "O"), ("dF_Eproc_other", "O"),
                                                                 ("dF_proc", "dF_idH"), ("dF_Eproc", "dF_idH"), ("dF_idH", "O"))}
    return {"hosts": hosts, "rotation": {"differences": P, "accuracy": {c: BJ.diff_acc(items, rot, c) for c in rot},
                                         "sentences": {m: BJ.rotation_line(P, m, tc[m[3:]]) for m in ("dF_proc", "dF_Eproc")}}}


sub = {"hosts": {n: {k: stored["hosts"][n][k] for k in ("differences", "accuracy", "sentence")} for n in BJ.DIFF2_HOSTS},
       "rotation": {k: stored["rotation"][k] for k in ("differences", "accuracy", "sentences")}}
L.run("diff_2b", compute, [BJ], job_fn, BJ.SEED, sub, out_p)
