"""AUDIT h2, select_1 / select_2 / select_3: each read's results rebuilt from stored rows under each draw scheme (h2lib).

python3 -I run_select.py <which: select_1|select_2|select_3> <code root> <data dir> <out.json>
<data dir> holds: published.jsonl, join_3_metrics.json, join_3_decodes.jsonl, join_4_decodes.jsonl, pair_1_metrics.json,
pair_1_decodes.jsonl, select_1_decodes_a.jsonl, select_1_decodes_b.jsonl, select_1_final_sets.json, select_1_combined_metrics.json,
select_2_decodes.jsonl, select_2_final_sets.json, select_2_metrics.json, select_3_decodes.jsonl, select_3_final_sets.json,
select_3_metrics.json. Test items: join_3's ids in order, edit tasks; fresh: pair_1's ids in order, edit tasks (the reads' own rule).
"""
import collections
import json
import sys

which, root, d, out_p = sys.argv[1:5]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import h2lib as L      # noqa: E402

COMMIT = {"select_1": "a50067c6d", "select_2": "3593dde11", "select_3": "3ba7f8f93"}[which]
BJ, SEL = L.import_jobs(COMMIT, root, ["bytegraft_join", "bytegraft_select"])
job_fn = BJ.task_draws
EDIT = BJ.EDIT_TASKS
pub = {x["id"]: x for x in L.jl(f"{d}/published.jsonl")}
test = [pub[i] for i in json.load(open(f"{d}/join_3_metrics.json"))["steps"]["items"]["ids"] if pub[i]["task"] in EDIT]
fresh = [pub[i] for i in json.load(open(f"{d}/pair_1_metrics.json"))["steps"]["items"]["ids"] if pub.get(i, {}).get("task") in EDIT]
tid, fid = {x["id"] for x in test}, {x["id"] for x in fresh}
j3o = {r["id"]: r for r in L.jl(f"{d}/join_3_decodes.jsonl") if r["condition"] == "O" and r["id"] in tid}
j4 = {r["id"]: r for r in L.jl(f"{d}/join_4_decodes.jsonl") if r["condition"] == "deciding" and r["id"] in tid}
p1 = {r["id"]: r for r in L.jl(f"{d}/pair_1_decodes.jsonl") if r["condition"] == "O" and r["id"] in fid}
rows1 = collections.defaultdict(dict)
for p in ("a", "b"):
    for r in L.jl(f"{d}/select_1_decodes_{p}.jsonl"):
        rows1[r["condition"]][r["id"]] = r
rows2 = collections.defaultdict(dict)
for r in L.jl(f"{d}/select_2_decodes.jsonl"):
    rows2[(r["set"], r["condition"])][r["id"]] = r
rows3 = collections.defaultdict(dict)
for r in L.jl(f"{d}/select_3_decodes.jsonl"):
    rows3[(r["set"], r["condition"])][r["id"]] = r
s1 = json.load(open(f"{d}/select_1_final_sets.json"))

if which == "select_1":
    cm = json.load(open(f"{d}/select_1_combined_metrics.json"))["steps"]["results"]
    recs = {n: {x["id"]: rows1[n][x["id"]] for x in test} for n in SEL.FINAL_NAMES if n not in ("all_256", "none")}
    recs.update(all_256={x["id"]: j4[x["id"]] for x in test}, none={x["id"]: j3o[x["id"]] for x in test})
    fit = cm["fit_scores"]

    def compute() -> dict:
        return {"select": SEL.sentences(test, recs, s1, fit)}
    stored = {"select": cm["select"]}
elif which == "select_2":
    sets = json.load(open(f"{d}/select_2_final_sets.json"))
    recs_t = {**{n: {x["id"]: rows1[n][x["id"]] for x in test} for n in SEL.S2_FROM1}, "all_256": {x["id"]: j4[x["id"]] for x in test},
              "none": {x["id"]: j3o[x["id"]] for x in test}, **{n: {x["id"]: rows2[("test", n)][x["id"]] for x in test} for n in SEL.S2_ARMS}}
    recs_f = {"none": {x["id"]: p1[x["id"]] for x in fresh}, **{n: {x["id"]: rows2[("fresh", n)][x["id"]] for x in fresh} for n in SEL.S2_ARMS + SEL.S2_FROM1}}
    fit = {**{n: sets[n]["fit_score"] for n in SEL.S2_ARMS}, **{n: s1[n].get("fit_score") for n in SEL.S2_FROM1}}
    best = max(SEL.S2_ARMS, key=lambda n: fit[n])

    def compute() -> dict:
        res = {}
        for rule in ("strict", "lenient"):
            res[rule] = {}
            for w, xs, rr in (("test", test, recs_t), ("fresh", fresh, recs_f)):
                dr = BJ.task_draws(xs)
                fl = lambda nm: BJ.flags_by(xs, rr, nm, rule)      # noqa: E731,B023
                A = (fl("agent_a") + fl("agent_b")) / 2
                dd = BJ.summarize(dr, A - fl(best), list(dr))["mean"]
                res[rule][w] = {"S": best, "A_vs_S": SEL.t_word(dd), "difference": dd, "A": BJ.summarize(dr, A, list(dr))["mean"],
                                "accuracy": {n: BJ.summarize(dr, fl(n), list(dr))["mean"] for n in rr}}
                if w == "fresh":
                    g = BJ.summarize(dr, A - fl("gradient_top16"), list(dr))["mean"]
                    res[rule][w].update(A_vs_gradient=SEL.three(g, SEL.GRAD_ABOVE, SEL.GRAD_BELOW), gradient_difference=g)
            both = (res[rule]["test"]["A_vs_S"], res[rule]["fresh"]["A_vs_S"])
            res[rule]["joined"] = SEL.T_JOINED if both == (SEL.T_ABOVE, SEL.T_ABOVE) else f"test: {both[0]}; fresh: {both[1]}"
        return {"select2": res}
    st = json.load(open(f"{d}/select_2_metrics.json"))["steps"]["results"]["select2"]
    stored = {"select2": {r: {**{w: {k: v for k, v in st[r][w].items() if k != "right"} for w in ("test", "fresh")}, "joined": st[r]["joined"]}
                          for r in ("strict", "lenient")}}
else:
    s2 = json.load(open(f"{d}/select_2_final_sets.json"))
    recs_t = {**{n: {x["id"]: rows1[n][x["id"]] for x in test} for n in SEL.S2_FROM1}, **{n: {x["id"]: rows2[("test", n)][x["id"]] for x in test} for n in SEL.S2_ARMS},
              "none": {x["id"]: j3o[x["id"]] for x in test}, "all_256": {x["id"]: j4[x["id"]] for x in test},
              **{n: {x["id"]: rows3[("test", n)][x["id"]] for x in test} for n in ("greedy", "script_raw")}}
    recs_f = {**{n: {x["id"]: rows2[("fresh", n)][x["id"]] for x in fresh} for n in SEL.S3_STORED}, "none": {x["id"]: p1[x["id"]] for x in fresh},
              **{n: {x["id"]: rows3[("fresh", n)][x["id"]] for x in fresh} for n in ("greedy", "script_raw")}}

    def compute() -> dict:
        res = {}
        for rule in ("strict", "lenient"):
            dd, res[rule] = {}, {}
            for w, xs, rr in (("test", test, recs_t), ("fresh", fresh, recs_f)):
                dr = BJ.task_draws(xs)
                fl = lambda nm: BJ.flags_by(xs, rr, nm, rule)      # noqa: E731,B023
                A = (fl("agent_a") + fl("agent_b")) / 2
                dd[w] = {"greedy_minus_A": BJ.summarize(dr, fl("greedy") - A, list(dr))["mean"], "A_minus_raw": BJ.summarize(dr, A - fl("script_raw"), list(dr))["mean"]}
                res[rule][w] = {**dd[w], "A": BJ.summarize(dr, A, list(dr))["mean"], "accuracy": {n: BJ.summarize(dr, fl(n), list(dr))["mean"] for n in rr}}
            res[rule]["room"] = SEL.room_word(dd["test"]["greedy_minus_A"], dd["fresh"]["greedy_minus_A"])
            res[rule]["raw"] = SEL.raw_word(dd["test"]["A_minus_raw"], dd["fresh"]["A_minus_raw"])
        return {"select3": res}
    st = json.load(open(f"{d}/select_3_metrics.json"))["steps"]["results"]["select3"]
    stored = {"select3": {r: {**{w: {k: v for k, v in st[r][w].items() if k != "right"} for w in ("test", "fresh")}, "room": st[r]["room"], "raw": st[r]["raw"]}
                          for r in ("strict", "lenient")}}

L.run(which, compute, [BJ], job_fn, BJ.SEED, stored, out_p)
