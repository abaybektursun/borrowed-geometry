"""SPEC3 Phase 0 review: coordinator's recount from the raw answers, the keys and verdict.json, sharing no code with judge_verdict.py.

    python3 studies/reuse/scripts/review/fable_phase0_recount.py > studies/reuse/results/phase0/recount_fable.txt
"""
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import second_review as SR  # noqa: E402

R = pathlib.Path("studies/reuse/results")


def load(stage, batch):
    keys = {json.loads(l)["id"]: json.loads(l) for l in open(R / f"phase0/{stage}/keys/{batch}.jsonl")}
    resp = {json.loads(l)["id"]: json.loads(json.loads(l)["text"])["label"] for l in open(R / f"phase0/{stage}/explain/responses/{batch}.jsonl")}
    assert set(keys) == set(resp)
    return keys, resp


k1, r1 = load("coherence", "reuse3-coherence")
c1 = collections.Counter((k["kind"], r1[i]) for i, k in k1.items())
print("stage 1 counts:", dict(sorted(c1.items())))
halves = collections.defaultdict(list)
for i, k in k1.items():
    if k["kind"] == "ceiling_half":
        halves[k["source"]].append(r1[i])
n_both = sum(all(x == "coherent" for x in v) for v in halves.values())
n_one = sum(sum(x == "coherent" for x in v) == 1 for v in halves.values())
n_none = sum(all(x == "mixed" for x in v) for v in halves.values())
print(f"O* splits {len(halves)}: both halves coherent {n_both}, one {n_one}, none {n_none}")
cohO = {s for s, v in halves.items() if all(x == "coherent" for x in v)}
cohJ = {k["source"] for i, k in k1.items() if k["kind"] == "J" and r1[i] == "coherent"}
print(f"J sets coherent {len(cohJ)} of {sum(k['kind'] == 'J' for k in k1.values())}")

V = json.load(open(R / "primary/verdict.json"))
pairs = [j for j in V["jobs"] if j["job"] in cohJ and j["birth_load"] and j["birth_load"]["ceiling_split"] in cohO]
live = [j for j in pairs if not j["birth_load"]["cancelled"]]
print(f"coherent pairs {len(pairs)}, live {len(live)}")

k2, r2 = load("relatedness", "reuse3-relatedness")
c2 = collections.Counter((k["kind"], k.get("constructed") or k.get("label_clusterer"), r2[i]) for i, k in k2.items())
print("stage 2 counts:", dict(sorted(c2.items())))
prim = {k["source"]: r2[i] for i, k in k2.items() if k["kind"] == "primary"}
assert set(prim) == {j["job"] for j in pairs}
agree = sum(prim[j["job"]] == j["label"] for j in live)
print(f"agreement with the clusterer on {len(live)}: {agree / len(live):.3f}")
rows = [{"neuron": j["birth_load"]["neuron"], "I": j["birth_load"]["I"], "label": j["label"]} for j in live]


def r4(rs):
    x = [r["I"] for r in rs if r["label"] == "related"]
    y = [r["I"] for r in rs if r["label"] == "unrelated"]
    return float(np.median(x) - np.median(y)) if x and y else float("nan")


b = SR.boot(rows, r4, seed=1)
med = {lab: float(np.median([r["I"] for r in rows if r["label"] == lab])) for lab in ("related", "unrelated")}
n = {lab: sum(r["label"] == lab for r in rows) for lab in ("related", "unrelated")}
print(f"R4 under clusterer labels on the coherent pairs (seed 1): {b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}], n {n}, medians {med}, non-finite draws {b['n_nonfinite_draws']} of {b['n_boot']}")

# repeat agreement of the v2 question with itself on identical sets, and shared drivers by reader label on the 20 coherent splits
kv, rv = load_v2 = (None, None)
v2k = {json.loads(l)["id"]: json.loads(l) for l in open(R / "amend2/judge_v2/keys/reuse2-judge-v2.jsonl")}
v2r = {json.loads(l)["id"]: json.loads(json.loads(l)["text"])["label"] for l in open(R / "amend2/judge_v2/explain/responses/reuse2-judge-v2.jsonl")}
v2_by_source = {(k["kind"], k["source"]): v2r[i] for i, k in v2k.items()}
same = collections.Counter()
tot = collections.Counter()
for i, k in k2.items():
    key = (k["kind"], k["source"])
    if key in v2_by_source:
        tot[k["kind"]] += 1
        same[k["kind"]] += v2_by_source[key] == r2[i]
print("v2 question repeated on identical sets, same label:", {kind: f"{same[kind]} of {tot[kind]}" for kind in tot})
cb = {c["split"]: c for c in V["ceilings_at_birth"]}
by_label = collections.defaultdict(list)
for i, k in k2.items():
    if k["kind"] == "ceiling":
        by_label[r2[i]].append(cb[k["source"]]["s"])
print("shared share s of the 20 coherent splits by reader label:", {lab: (len(v), round(float(np.median(v)), 2)) for lab, v in by_label.items()})
ex = cb["L09N2031-__c2"]
print(f"example split L09N2031-__c2: I_ceil {ex['I']:.3f}, s {ex['s']:.2f}")
