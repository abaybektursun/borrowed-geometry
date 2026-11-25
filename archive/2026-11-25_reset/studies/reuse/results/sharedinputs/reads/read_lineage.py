"""Exploratory: is each K in the same lineage as J? Lineage = connected component of the graph whose edges are (c, o_star) of the pole's live cases.
Reports, per set, K in J's component against K outside it: count, median driver overlap with J, median I_K, median d_k, with the neurons.

    python3 read_lineage.py       (needs read_recount_seed2.json); writes read_lineage.json
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parents[2]
items = json.loads((R / "inputs/birth_items.json").read_text())
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
alive = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
allc = items["primary"] + items["fresh"]
by = {x["job"]: x for x in allc}
D = json.loads((HERE / "read_recount_seed2.json").read_text())


def component(pole, start):
    edges = [(x["c"], x["o_star"]) for x in allc if x["pole"] == pole and alive[x["job"]]]
    seen, todo = {start}, [start]
    while todo:
        v = todo.pop()
        for a, b in edges:
            for u, w in ((a, b), (b, a)):
                if u == v and w not in seen:
                    seen.add(w)
                    todo.append(w)
    return seen


out = {}
for k in D["K"]:
    c = by[k["job"]]
    k["same_lineage"] = k["k"] in component(c["pole"], c["c"])
    k["d_k"] = [r for r in D["cases"] if r["job"] == k["job"]][0]["I_O"] - k["I_K"]
for s in ("primary", "fresh", "all"):
    for lab, f in (("same", True), ("outside", False)):
        kk = [k for k in D["K"] if (s == "all" or k["set"] == s) and k["same_lineage"] == f]
        out[f"{s} {lab}"] = {"n_K": len(kk), "neurons": len({k["neuron"] for k in kk})} | ({"ov_KJ": float(np.median([k["ov_KJ"] for k in kk])),
                            "I_K": float(np.median([k["I_K"] for k in kk])), "d_k": float(np.median([k["d_k"] for k in kk])),
                            "I_K_values": sorted(round(k["I_K"], 3) for k in kk) if len(kk) <= 20 else None} if kk else {})
(HERE / "read_lineage.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
