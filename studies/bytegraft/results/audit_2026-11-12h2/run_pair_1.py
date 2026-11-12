"""AUDIT h2, pair_1 (code 9737895c490e): tables on the CUTE side, `pair` (contrasts on the questions by the rows' `normalized` and `strict`
flags and on CUTE by `correct`, pair_readings, two-set means) and the strict scoring block, rebuilt from stored rows under each draw scheme.

python3 -I run_pair_1.py <h2lib folder> <code root> <pair_1 decodes.jsonl> <pair_1 metrics.json> <published.jsonl> <out.json>
Items: metrics items.ids (equal to the decode order): the 240 CUTE ids are published items; the 400 question items are taken as
{id, task} from the rows (contrasts reads only the task; `unclosed_flag_changed`, the one pair entry that needs the questions' gold, is
not rebuilt). pair_readings' per-join sentence lists are joined with " | " into one string (empty list: "") so that a scheme whose list is
empty keeps the path (h2lib.strings drops empty lists, and run() would then fail on that path); a one-sentence list gives the same string
as the stored list.
"""
import json
import sys

import numpy as np

lib_dir, root, dec_p, m_p, pub_p, out_p = sys.argv[1:7]
sys.path.insert(0, lib_dir)
import h2lib as L      # noqa: E402

BJ, = L.import_jobs("9737895c490e", root, ["bytegraft_join"])
job_fn = BJ.task_draws
pub = {x["id"]: x for x in L.jl(pub_p)}
m = json.load(open(m_p))["steps"]
ids_all, joins = m["items"]["ids"], m["items"]["joins"]
recs = {}
for r in L.jl(dec_p):
    recs.setdefault(r["condition"], {})[r["id"]] = r
assert list(recs) == ["O_plain", "O"] + joins + ["F"], list(recs)
task = {i: recs["O"][i]["task"] for i in ids_all}
items_all = [pub[i] if task[i] != "jeopardy" else {"id": i, "task": "jeopardy"} for i in ids_all]
assert all(x["task"] == task[x["id"]] for x in items_all)
items = [x for x in items_all if x["task"] != "jeopardy"]
ids = [x["id"] for x in items]
qi = [x for x in items_all if x["task"] == "jeopardy"]
qids = [x["id"] for x in qi]
assert len(ids) == m["items"]["cute"] and len(qids) == m["items"]["questions"]


def compute() -> dict:
    correct = {c: [recs[c][i]["correct"] for i in ids] for c in recs}
    tab = BJ.tables(items, correct)
    dq = BJ.contrasts(qi, {c: [recs[c][i]["normalized"] for i in qids] for c in recs}, joins)
    dc = BJ.contrasts(items, correct, joins)
    both = {c: (dq["accuracy"][c]["mean"]["mean"] + dc["accuracy"][c]["mean"]["mean"]) / 2 for c in recs}
    rd = BJ.pair_readings(dq["differences"], dc["differences"], joins)
    rd["joins"] = {c: " | ".join(v) for c, v in rd["joins"].items()}
    pair = {"questions": dq, "questions_strict": BJ.contrasts(qi, {c: [recs[c][i]["strict"] for i in qids] for c in recs}, joins), "cute": dc,
            "readings": rd, "two_set_mean": both,
            "better_parent_two_set_mean": (max(dq["accuracy"]["O"]["mean"]["mean"], dq["accuracy"]["F"]["mean"]["mean"])
                                           + max(dc["accuracy"]["O"]["mean"]["mean"], dc["accuracy"]["F"]["mean"]["mean"])) / 2,
            "tokens_differ_from_O": {s_: {c: sum(recs[c][i]["tokens"] != recs["O"][i]["tokens"] for i in v) for c in joins}
                                     for s_, v in (("questions", qids), ("cute", ids))},
            "last_prompt_row_closed": {s_: float(np.mean([recs["all"][i]["steps"][0]["last_carried"] for i in v])) for s_, v in (("questions", qids), ("cute", ids))},
            "closed_share": {c: float(np.mean([recs[c][i]["closed"] for i in qids])) for c in recs}}
    old = {c: [recs[c][i]["correct_old"] for i in ids] for c in recs}
    strict = {"strict": {**tab, "controls": None}, "old": {**BJ.tables(items, old), "controls": None},
              "tokens_differ_from_O": {c: sum(recs[c][i]["tokens"] != recs["O"][i]["tokens"] for i in ids) for c in joins}}
    strict["landed"] = None
    return {"results": {**{k: tab[k] for k in ("accuracy", "differences", "readings", "paired")}, "scoring": strict, "pair": pair},
            "summary": {"readings": tab["readings"], "means": {g: {c: tab["accuracy"][g][c]["mean"] for c in correct} for g in tab["accuracy"]},
                        "pair_readings": rd, "two_set_mean": both,
                        "better_parent_two_set_mean": pair["better_parent_two_set_mean"],
                        "means_old_rule": {g: {c: strict["old"]["accuracy"][g][c]["mean"] for c in correct} for g in strict["old"]["accuracy"]},
                        "tokens_differ_from_O": strict["tokens_differ_from_O"]}}


sc, sp = m["results"]["scoring"], m["results"]["pair"]
stored = {"results": {**{k: m["results"][k] for k in ("accuracy", "differences", "readings", "paired")},
                      "scoring": {k: sc[k] for k in ("strict", "old", "tokens_differ_from_O", "landed")},
                      "pair": {k: sp[k] for k in ("questions", "questions_strict", "cute", "readings", "two_set_mean", "better_parent_two_set_mean",
                                                  "tokens_differ_from_O", "last_prompt_row_closed", "closed_share")}},
          "summary": {k: m["summary"][k] for k in ("readings", "means", "pair_readings", "two_set_mean", "better_parent_two_set_mean",
                                                   "means_old_rule", "tokens_differ_from_O")}}
L.run("pair_1", compute, [BJ], job_fn, BJ.SEED, stored, out_p)
mine = compute()["results"]["pair"]
print("pair non-interval values equal stored:", {k: json.dumps(mine[k], sort_keys=True) == json.dumps(sp[k], sort_keys=True)
                                                 for k in ("two_set_mean", "better_parent_two_set_mean", "tokens_differ_from_O", "last_prompt_row_closed", "closed_share")})
