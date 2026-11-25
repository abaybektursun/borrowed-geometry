"""AUDIT h2, chain_2 (code 37de9d2fd317): bytegraft_chain.results (per model: accuracies, chain − direct, the sentences) rebuilt from
stored rows under each draw scheme.

python3 -I run_chain_2.py <code root> <chain_2 decodes.jsonl> <chain_2 metrics.json> <join_3 metrics.json> <published.jsonl> <out.json>

Items: the character-edit items among join_3's ids, in join_3's order (main()). recs[model][id][condition] = chain_2's stored rows (the
direct rows carry join_3's stored texts, strict flags and the lenient flag the job computed). bytegraft_chain imports task_draws by name
from bytegraft_join: both modules are patched.
"""
import json
import sys

root, c2_p, m2_p, j3m_p, pub_p, out_p = sys.argv[1:7]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

BC, BJ = L.import_jobs("37de9d2fd317", root, ["bytegraft_chain", "bytegraft_join"])
job_fn = BJ.task_draws
assert BC.task_draws is job_fn
pub = {x["id"]: x for x in L.jl(pub_p)}
ids = json.load(open(j3m_p))["steps"]["items"]["ids"]
items = [pub[i] for i in ids if pub[i]["task"] in BC.CHAR_TASKS]
rows = L.jl(c2_p)
recs = {m: {} for m in BC.MODELS}
for r in rows:
    recs[r["model"]].setdefault(r["id"], {})[r["condition"]] = r
assert all(set(recs[m]) == {x["id"] for x in items} and all(set(v) == set(BC.CONDS) for v in recs[m].values()) for m in recs)
assert [r["id"] for r in rows if r["model"] == "F" and r["condition"] == "direct"] == [x["id"] for x in items]


def compute() -> dict:
    res = BC.results(items, recs)
    return {m: {k: res[m][k] for k in ("accuracy", "chain_minus_direct", "sentence", "sentence_lenient", "weakest_stage")} for m in res}


stored = json.load(open(m2_p))["steps"]["results"]["chain"]
sub = {m: {k: stored[m][k] for k in ("accuracy", "chain_minus_direct", "sentence", "sentence_lenient", "weakest_stage")} for m in stored}
L.run("chain_2", compute, [BC, BJ], job_fn, BJ.SEED, sub, out_p)
