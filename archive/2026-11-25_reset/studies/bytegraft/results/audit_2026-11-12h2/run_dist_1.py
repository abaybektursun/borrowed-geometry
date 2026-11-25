"""AUDIT h2, dist_1 (code 68bd16ab2ce4): run_dist's per-host records and dist_readings, then tables and the strict scoring block, rebuilt
from stored rows under each draw scheme.

python3 -I run_dist_1.py <h2lib folder> <code root> <dist_1 decodes.jsonl> <dist_1 metrics.json> <published.jsonl> <out.json>
Items: metrics items.ids (join_3's word-task items, equal to the decode order), published items. Main's recs: rows without `host`; each
earlier host's: rows with that `host`. run_dist's model-dependent values (each host's body distance and first-token accuracy) are taken
from the stored metrics; they enter no interval and no reading.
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
ids, joins = m["items"]["ids"], m["items"]["joins"]
items = [pub[i] for i in ids]
hosts = json.load(open(dec_p.rsplit("/", 1)[0] + "/args.json"))["args"]["host_revision"].split(",")
recs, by_host = {}, {h: {c: {} for c in BJ.DIST} for h in hosts[1:]}
for r in L.jl(dec_p):
    if "host" in r:
        by_host[r["host"]][r["condition"]][r["id"]] = r
    else:
        recs.setdefault(r["condition"], {})[r["id"]] = r
assert list(recs) == ["O_plain", "O"] + joins + ["F"], list(recs)
assert all(recs[c][x["id"]]["task"] == x["task"] for c in recs for x in items)
assert all(list(by_host[h][c]) == ids for h in by_host for c in BJ.DIST)
sd = m["results"]["dist"]


def run_dist() -> dict:
    """run_dist's result code with the models' values from the stored record (distance, first_token_accuracy)."""
    per = {"main": {"revision": BJ.HOST_REVISIONS["main"][0], "steps": BJ.HOST_REVISIONS["main"][1], "distance": 0.0, **BJ.host_record(items, recs)}}
    flags = {"main": BJ.correct_flags(items, recs)}
    per["main"]["first_token_accuracy"] = sd["main"]["first_token_accuracy"]
    for name in hosts[1:]:
        commit, steps = BJ.HOST_REVISIONS[name]
        r = by_host[name]
        per[name] = {"revision": commit, "steps": steps, "distance": sd[name]["distance"], **BJ.host_record(items, r)}
        flags[name] = BJ.correct_flags(items, r)
        per[name]["first_token_accuracy"] = sd[name]["first_token_accuracy"]
    for name, v in BJ.dist_readings(items, flags).items():
        per[name].update(v, fraction_of_main_steps=per[name]["steps"] / BJ.HOST_REVISIONS["main"][1])
    return per


def compute() -> dict:
    dist = run_dist()
    correct = {c: [recs[c][i]["correct"] for i in ids] for c in recs}
    tab = BJ.tables(items, correct)
    old = {c: [recs[c][i]["correct_old"] for i in ids] for c in recs}
    strict = {"strict": {**tab, "controls": None}, "old": {**BJ.tables(items, old), "controls": None},
              "tokens_differ_from_O": {c: sum(recs[c][i]["tokens"] != recs["O"][i]["tokens"] for i in ids) for c in joins}}
    strict["landed"] = None
    return {"results": {**{k: tab[k] for k in ("accuracy", "differences", "readings", "paired")}, "scoring": strict, "dist": dist},
            "summary": {"readings": tab["readings"], "means": {g: {c: tab["accuracy"][g][c]["mean"] for c in correct} for g in tab["accuracy"]},
                        "means_old_rule": {g: {c: strict["old"]["accuracy"][g][c]["mean"] for c in correct} for g in strict["old"]["accuracy"]},
                        "tokens_differ_from_O": strict["tokens_differ_from_O"],
                        "dist": {n: {"reading": v["reading"], "gain_reading": v["gain_reading"], "steps": v["steps"],
                                     "fraction_of_main_steps": v["fraction_of_main_steps"], "S_minus_alone": v["S_minus_alone"],
                                     "skill_minus_half_main": v["skill_minus_half_main"], "skill_minus_quarter_main": v["skill_minus_quarter_main"],
                                     "distance": v["distance"], "gain": v["gain"]["mean"], "skill_part": v["skill_part"]["mean"],
                                     "alone": v["accuracy"]["O"]["mean"]["mean"], "first_token_accuracy": v["first_token_accuracy"]}
                                 for n, v in dist.items()}}}


sc = m["results"]["scoring"]
stored = {"results": {**{k: m["results"][k] for k in ("accuracy", "differences", "readings", "paired", "dist")},
                      "scoring": {k: sc[k] for k in ("strict", "old", "tokens_differ_from_O", "landed")}},
          "summary": {k: m["summary"][k] for k in ("readings", "means", "means_old_rule", "tokens_differ_from_O", "dist")}}
L.run("dist_1", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
mine = compute()
print("dist non-interval values equal stored:",
      {n: {k: json.dumps(v[k], sort_keys=True) == json.dumps(sd[n][k], sort_keys=True) for k in ("tokens_differ_from_alone", "landed_relative_to_own", "fraction_of_main_steps")}
       for n, v in mine["results"]["dist"].items()},
      "tokens_differ_from_O:", mine["results"]["scoring"]["tokens_differ_from_O"] == sc["tokens_differ_from_O"])
