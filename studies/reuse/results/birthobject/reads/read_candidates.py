"""Different-model read of SPEC8: how many UNITE primary jobs at layers 0 to 3 exist outside the third set (NEXT.md item 8's "the pool holds more").
Reads only j4c_items.json (UNITE's items; sha256 checked) and birthobject_items.json; counts by layer band the primary jobs on neurons outside SPEC4's
sets and outside the third set, and their J and O* sizes. The shared-marked-token filter needs the corpus and is not applied (its count is the builder's).

    python3 read_candidates.py <j4c_items.json>
"""
import collections
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
INPUTS = HERE.parents[2] / "inputs"
J4C_SHA = "96d8a72a4fef2a5a425f3a13e09c96a98b5d3d2efeea0b6ac7ef70676eea9a62"
p = pathlib.Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest() == J4C_SHA, "not UNITE's j4c_items.json"
items = json.loads(p.read_text())
bi = json.loads((INPUTS / "birth_items.json").read_text())
bo = json.loads((INPUTS / "birthobject_items.json").read_text())
neuron = lambda pole: pole[:-1]
used = {neuron(j["pole"]) for j in bi["primary"]} | {neuron(j["pole"]) for j in bi["fresh"]}
third_jobs = {c["job"] for c in bo["cases"]}
third_neurons = {neuron(c["pole"]) for c in bo["cases"]}
layer = lambda pole: int(pole[1:3])
prim = [j for j in items["jobs"] if j["primary"]]
new = [j for j in prim if neuron(j["pole"]) not in used]
cnt = collections.Counter()
for j in new:
    o = next(o for o in j["older"] if o["c"] == j["o_star"])
    band = "L0-3" if layer(j["pole"]) <= 3 else "L4-30" if layer(j["pole"]) <= 30 else "L31"
    size_ok = len(j["ranks"]) >= 6 and len(o["ranks"]) >= 6
    cnt[(band, "in_third_set" if j["job"] in third_jobs else ("sizes_ok_not_in_set" if size_ok else "J_or_O_under_6"))] += 1
    if j["job"] not in third_jobs and band == "L0-3" and neuron(j["pole"]) not in third_neurons:
        cnt[("L0-3", "on_a_neuron_not_in_the_set")] += 1
print("primary jobs", len(prim), "on new neurons", len(new))
for k in sorted(cnt):
    print(k, cnt[k])
print("UNITE primary jobs at L0-3 on SPEC4 neurons:", sum(1 for j in prim if neuron(j["pole"]) in used and layer(j["pole"]) <= 3))
