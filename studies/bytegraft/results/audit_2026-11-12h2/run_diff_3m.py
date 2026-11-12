"""AUDIT h2, diff_3m (code 659f0727655b): run_diff3m's differences, shares (ratio_summary), m sentences, the P2 sentence and the accuracies
rebuilt from stored rows under each draw scheme.

python3 -I run_diff_3m.py <code root> <diff_3m decodes.jsonl> <diff_3m metrics.json> <join_4 decodes.jsonl> <join_3 metrics.json> <published.jsonl> <out.json>

The 200: join_3's ids cut to the word tasks, in join_3's order. Main alone (written after gate 24 required it equal to join_3's stored O
rows), PD, PD_early, PD_late and P2 from diff_3m's rows; deciding, deciding_early and deciding_late from join_4's stored rows (as the job).
"""
import json
import sys

root, d3_p, m3_p, j4_p, j3m_p, pub_p, out_p = sys.argv[1:8]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("659f0727655b", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
ids = [i for i in json.load(open(j3m_p))["steps"]["items"]["ids"] if pub[i]["task"] in BJ.WORD_TASKS]
items = [pub[i] for i in ids]
d3, j4 = L.jl(d3_p), L.jl(j4_p)
recs = {c: {r["id"]: r for r in d3 if r["host"] == "main" and r["condition"] == c} for c in ("O", "PD", "PD_early", "PD_late", "P2")}
assert all([r["id"] for r in d3 if r["host"] == "main" and r["condition"] == c] == ids for c in recs)
for c in ("deciding", "deciding_early", "deciding_late"):
    st = {r["id"]: r for r in j4 if r["condition"] == c}
    assert len(st) == sum(r["condition"] == c for r in j4)
    recs[c] = {i: st[i] for i in ids}


def compute() -> dict:
    P = {f"{x}-{y}": BJ.diff_pair(items, recs, x, y) for j, ctl in BJ.DIFF3_PAIRS_M for x, y in ((j, ctl), (j, "O"), (ctl, "O"))}
    P.update({"deciding-P2": BJ.diff_pair(items, recs, "deciding", "P2"), "P2-O": BJ.diff_pair(items, recs, "P2", "O")})
    out_s = {}
    for j, ctl in BJ.DIFF3_PAIRS_M:
        sh = BJ.ratio_summary(items, recs, (ctl, "O"), (j, "O"))
        out_s[j] = {"sentence": BJ.m_sentence(P[f"{j}-{ctl}"]["edit"]["strict"]["mean"]), "share": sh,
                    "share_text": BJ.NO_SHARE if sh["share"] is None else f"share {sh['share']:.3f} ({sh['lo']:.3f} to {sh['hi']:.3f})",
                    "texts_equal_join_control": BJ.equal_texts(recs, j, ctl)}
    return {"differences": P, "sentences": out_s, "p2": {"sentence": BJ.p2_main_sentence(P["deciding-P2"]["edit"]["strict"]["mean"]),
                                                         "texts_equal_deciding_p2": BJ.equal_texts(recs, "deciding", "P2")},
            "accuracy": {c: BJ.diff_acc(items, recs, c) for c in recs}}


stored = json.load(open(m3_p))["steps"]["results"]["diff3"]
L.run("diff_3m", compute, [BJ], job_fn, BJ.SEED, {k: stored[k] for k in ("differences", "sentences", "p2", "accuracy")}, out_p)
