"""Gate re-tests on the SPEC10 bank, own code: B_t membership of every banked set rebuilt from high_background.json; the unexcluded top 50 of every
ranked bank against B_t (the exclusion's failing input); every ranked D' equal to the first 50 of its top-200 bank outside B_t; the identity arm;
a_before equal across arms read on the same contexts; and the 17 parent-child pairs read in both directions (new-on-old against old-on-new).

    python3 read_gates.py       writes read_gates.json beside this script (needs read_recount_seed2.json)
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BANK = HERE.parents[2] / "results/sharedinputs/1/t15"
mt = json.loads((BANK / "metrics.json").read_text())
W = int(mt["width"])
hb = json.loads((BANK / "high_background.json").read_text())
B = {(int(l), int(n)) for l, n, *_ in hb["members"]}
res = {"B_count": len(B), "n_files": 0, "n_set_members_in_B": 0, "n_ranked": 0, "n_not_first50_outside_B": 0, "unexcluded_members_in_B": 0,
       "unexcluded_sets_with_B": 0, "identity_max_abs_change": 0.0, "a_before_max_diff_same_contexts": 0.0}
groups = {}
for p in sorted((BANK / "falls").glob("*.npz")):
    z = np.load(p)
    res["n_files"] += 1
    name = p.stem.split("__")[-1]
    if name == "identity":
        res["identity_max_abs_change"] = max(res["identity_max_abs_change"], float(np.abs(z["a_after"][0].astype(np.float64) - z["a_before"]).max()))
        mem = []
    else:
        mem = [(int(l), int(n)) for l, n in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0]
        res["n_set_members_in_B"] += sum(m in B for m in mem)
    if "top_idx" in z.files:
        res["n_ranked"] += 1
        top = [(int(i // W), int(i % W)) for i in z["top_idx"]]
        res["n_not_first50_outside_B"] += int([t for t in top if t not in B][:50] != mem)
        k = sum(t in B for t in top[:50])
        res["unexcluded_members_in_B"] += k
        res["unexcluded_sets_with_B"] += int(k > 0)
    groups.setdefault((str(z["pole"]), tuple(z["tok"].tolist())), []).append(z["a_before"].astype(np.float64))
for g in groups.values():
    for a in g[1:]:
        res["a_before_max_diff_same_contexts"] = max(res["a_before_max_diff_same_contexts"], float(np.abs(a - g[0]).max()))

# parent-child pairs read both ways: case A (J=a) with child K=b (b's O* is a): I_K(A,b) = old-on-new; reverse(A,b) = I_O(B) = new-on-old
D = json.loads((HERE / "read_recount_seed2.json").read_text())
pairs = [{"neuron": k["neuron"], "set": k["set"], "old_on_new": k["I_K"], "new_on_old": k["rev_ratio"], "x": k["rev_ratio"] - k["I_K"]} for k in D["K"] if k["child_of_J"]]
rng = np.random.default_rng(2)
g = {}
for q in pairs:
    g.setdefault(q["neuron"], []).append(q)
keys = sorted(g)
dr = [np.median([q["x"] for i in rng.integers(0, len(keys), len(keys)) for q in g[keys[i]]]) for _ in range(2000)]
res["parent_child_pairs"] = {"n": len(pairs), "neurons": len(keys), "median_new_on_old": float(np.median([q["new_on_old"] for q in pairs])),
                             "median_old_on_new": float(np.median([q["old_on_new"] for q in pairs])),
                             "median_new_minus_old": float(np.median([q["x"] for q in pairs])), "lo": float(np.percentile(dr, 2.5)), "hi": float(np.percentile(dr, 97.5)),
                             "share_new_gt_old": float(np.mean([q["x"] > 0 for q in pairs]))}
(HERE / "read_gates.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
