"""Is the reverse arm of (J=a, K=b) the same readout as another case's arm? For each reverse_c<b> of case (P, a), look for case (P, b):
its crossK_c<a> (when a is a K of that case) or its crossO (when a is that case's O*), and compare a_before, a_after and the ablated set.

    python3 read_duplicates.py      writes read_duplicates.json beside this script
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BANK = HERE.parents[2] / "results/sharedinputs/1/t15"
cj = json.loads((BANK / "cases.json").read_text())["cases"]
by = {(x["pole"], x["c"]): x for x in cj}
mem = lambda z: sorted((int(l), int(n)) for l, n in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0)
res = {"n_reverse": 0, "dup_of_crossK": 0, "dup_of_crossO": 0, "no_case_for_K": 0, "mismatch": 0, "Kown_dup_of_own": 0, "examples": []}
for x in cj:
    for k in x["K"]:
        b = k["c"]
        res["n_reverse"] += 1
        zr = np.load(BANK / "falls" / f"{x['pole']}__c{x['c']}__reverse_c{b}.npz")
        zk = np.load(BANK / "falls" / f"{x['pole']}__c{x['c']}__Kown_c{b}.npz")
        y = by.get((x["pole"], b))
        if y is None:
            res["no_case_for_K"] += 1
            continue
        if x["c"] in [kk["c"] for kk in y["K"]]:
            name, tag = f"crossK_c{x['c']}", "dup_of_crossK"
        elif y["o_star"] == x["c"]:
            name, tag = "crossO", "dup_of_crossO"
        else:
            res["mismatch"] += 1
            continue
        zo = np.load(BANK / "falls" / f"{y['pole']}__c{y['c']}__{name}.npz")
        same = np.array_equal(zr["a_before"], zo["a_before"]) and np.array_equal(zr["a_after"], zo["a_after"]) and mem(zr) == mem(zo)
        res[tag] += int(same)
        res["mismatch"] += int(not same)
        zw = np.load(BANK / "falls" / f"{y['pole']}__c{y['c']}__own.npz")
        res["Kown_dup_of_own"] += int(np.array_equal(zk["a_before"], zw["a_before"]) and np.array_equal(zk["a_after"], zw["a_after"]) and mem(zk) == mem(zw))
        if len(res["examples"]) < 3:
            res["examples"].append([f"{x['job']} reverse_c{b}", f"{y['job']} {name}", bool(same)])
(HERE / "read_duplicates.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
