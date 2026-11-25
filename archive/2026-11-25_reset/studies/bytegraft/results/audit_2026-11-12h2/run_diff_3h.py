"""AUDIT h2, diff_3h (code 659f0727655b): run_diff3h's differences, h sentences per arm and accuracies rebuilt from stored rows under each
draw scheme.

python3 -I run_diff_3h.py <code root> <diff_3h decodes.jsonl> <diff_3h metrics.json> <diff_2b decodes.jsonl> <join_3 metrics.json> <published.jsonl> <out.json>

The 200: join_3's ids cut to the word tasks, in join_3's order. H alone (written after gate 27 required it equal to map_1's stored rows),
P1H_proc, dF_proc_early, P1H_proc_early, dR_l and PR_l on the 200 and dR_l_other on the subset (100 items, 80 on the edit tasks) from
diff_3h's rows; dF_proc from diff_2b's stored rows at H (as the job). Layers from the launch's --joins: 5, 8, 11.
"""
import json
import sys

root, d3_p, m3_p, d2b_p, j3m_p, pub_p, out_p = sys.argv[1:8]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("659f0727655b", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
H = BJ.MAP_HOST
ids = [i for i in json.load(open(j3m_p))["steps"]["items"]["ids"] if pub[i]["task"] in BJ.WORD_TASKS]
items = [pub[i] for i in ids]
d3, d2b = L.jl(d3_p), L.jl(d2b_p)
joins = "dF_proc,P1H_proc,dF_proc_early,P1H_proc_early,dR_5,PR_5,dR_5_other,dR_8,PR_8,dR_8_other,dR_11,PR_11,dR_11_other".split(",")
layers = tuple(l for l in BJ.RESID_LAYERS if f"dR_{l}" in joins)
assert layers == (5, 8, 11), layers
conds = ["O", "P1H_proc", "dF_proc_early", "P1H_proc_early"] + [f"{k}_{l}" for l in layers for k in ("dR", "PR")] + [f"dR_{l}_other" for l in layers]
recs = {c: {r["id"]: r for r in d3 if r["host"] == H and r["condition"] == c} for c in conds}
recs["dF_proc"] = {r["id"]: r for r in d2b if r["host"] == H and r["condition"] == "dF_proc"}
assert all(len(v) == (100 if c.endswith("_other") else 200) and set(v) <= set(ids) for c, v in recs.items())


def compute() -> dict:
    arms = [("dF_proc", "P1H_proc", None), ("dF_proc_early", "P1H_proc_early", None)] + [(f"dR_{l}", f"PR_{l}", f"dR_{l}_other") for l in layers]
    P = {}
    for arm, ctl, oth in arms:
        P.update({f"{arm}-O": BJ.diff_pair(items, recs, arm, "O"), f"{arm}-{ctl}": BJ.diff_pair(items, recs, arm, ctl),
                  f"{ctl}-O": BJ.diff_pair(items, recs, ctl, "O")})
        if oth:
            P.update({f"{arm}-{oth}": BJ.diff_pair(items, recs, arm, oth), f"{oth}-O": BJ.diff_pair(items, recs, oth, "O")})
    g = lambda k: P[k]["edit"]["strict"]["mean"]      # noqa: E731
    sent = {arm: {"sentence": BJ.h_sentence(g(f"{arm}-O"), g(f"{arm}-{ctl}"), g(f"{arm}-{oth}") if oth else None),
                  "texts_equal_arm_control": BJ.equal_texts(recs, arm, ctl)} for arm, ctl, oth in arms}
    return {"differences": P, "sentences": sent, "accuracy": {c: BJ.diff_acc(items, recs, c) for c in recs}}


stored = json.load(open(m3_p))["steps"]["results"]["diff3"]
L.run("diff_3h", compute, [BJ], job_fn, BJ.SEED, {k: stored[k] for k in ("differences", "sentences", "accuracy")}, out_p)
