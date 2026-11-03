"""Different-model read of SPEC9: the same-pole third-cluster check computed from SPEC6's T_15 bank alone (primary cases, third clusters from other
primary cases on the same pole), to show whether it was available before SPEC9's load. Bootstrap over neurons, 2,000 draws, seed 2.

    python3 studies/reuse/results/sameweights/read/read_spec6_third.py
"""
import collections
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REUSE = HERE.parents[2]
S6 = REUSE / "results/generic/1/generic/t15/prebirth"
items = json.loads((REUSE / "inputs/birth_items.json").read_text())
P = items["primary"]
bv = json.loads((REUSE / "results/birth/verdict_birth.json").read_text())
live = {r["job"]: not r["cancelled"] for r in bv["cases"]["primary_birth"]}
D = {}
for c in P:
    for x in ("J", "O"):
        z = np.load(S6 / f"{c['pole']}__c{c['c']}__{x}.npz")
        D[(c["job"], x)] = set(zip(z["D_layer"].tolist(), z["D_neuron"].tolist()))
bypole = collections.defaultdict(list)
for c in P:
    bypole[c["pole"]].append(c)
rows = []
for a in P:
    if not live[a["job"]]:
        continue
    third = {}
    for b in bypole[a["pole"]]:
        if b["job"] == a["job"]:
            continue
        for x, cl in (("J", b["c"]), ("O", b["o_star"])):
            if cl not in (a["c"], a["o_star"]) and cl not in third:
                third[cl] = (b["job"], x)
    if third:
        s_O = len(D[(a["job"], "J")] & D[(a["job"], "O")]) / 50
        st = float(np.mean([len(D[(a["job"], "J")] & D[k]) / 50 for k in third.values()]))
        rows.append({"neuron": a["pole"][:-1], "s_O": s_O, "s_third": st, "d": s_O - st})


def boot(rs, k, seed=2):
    g = collections.defaultdict(list)
    for r in rs:
        g[r["neuron"]].append(r[k])
    ks = sorted(g)
    rng = np.random.default_rng(seed)
    v = [np.median([x for i in rng.integers(0, len(ks), len(ks)) for x in g[ks[i]]]) for _ in range(2000)]
    return f"{np.median([r[k] for r in rs]):.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"


print("SPEC6 bank only: live primary cases with a third cluster", len(rows), "on", len({r["neuron"] for r in rows}), "neurons")
print("s_O", boot(rows, "s_O"), "| s_third", boot(rows, "s_third"), "| d", boot(rows, "d"))
