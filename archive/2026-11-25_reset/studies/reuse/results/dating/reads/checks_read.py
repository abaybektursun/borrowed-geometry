"""Instrument checks for the different-model read of SPEC5 amendment 5b (the one-off checks run during the read, kept here).

    python3 studies/reuse/results/dating/read/checks_read.py > studies/reuse/results/dating/read/checks_read.txt

1. J and O* contexts inside the pole's 50 scale contexts; J and O* sizes; neurons and poles of the live cases.
2. The same token captured twice at the same checkpoint: the case capture (dating/1) against the 5b scale capture (dating/2).
3. The two runs' T_15 scale captures, all 50 values per pole; the two runs' per-load gate records; device and code commit.
"""
import collections
import json
import pathlib

import numpy as np

R = pathlib.Path(__file__).resolve().parents[3]
D = R / "results/dating"
items = json.loads((R / "inputs/dating_items.json").read_text())
cases = items["cases"]
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
cancelled = {r["job"]: bool(r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
L = [c for c in cases if not cancelled[c["job"]]]

print("1. clusters inside the scale contexts")
print("  every J context in the 50:", all(set(c["J_tok"]) <= set(c["scale_tok"]) for c in cases), "; every O* context:", all(set(c["O_tok"]) <= set(c["scale_tok"]) for c in cases))
print("  J ranks = index in scale_tok:", all([c["scale_tok"].index(t) for t in c["J_tok"]] == c["J_ranks"] for c in cases))
nJO = [len(c["J_tok"]) + len(c["O_tok"]) for c in L]
print(f"  J + O* contexts of the 50, live cases: min {min(nJO)}, median {np.median(nJO)}, max {max(nJO)}")
for tag in ("primary", "fresh"):
    S = [c for c in L if c["set"] == tag]
    print(f"  {tag}: n_J {dict(sorted(collections.Counter(len(c['J_tok']) for c in S).items()))}; n_O {dict(sorted(collections.Counter(len(c['O_tok']) for c in S).items()))}")
print(f"  live cases {len(L)} on {len({c['pole'][:-1] for c in L})} neurons, {len({c['pole'] for c in L})} signed poles")

print("2. same token, same checkpoint: case capture (dating/1) against the 5b scale capture (dating/2)")
for t in range(16):
    n = eq = 0
    rel = []
    for c in cases:
        z = np.load(D / f"1/t{t:02d}/dating/{c['pole']}__c{c['c']}.npz")
        s = np.load(D / f"2/t{t:02d}/scale/{c['pole']}.npz")
        m = dict(zip(s["tok"].tolist(), s["aP"].tolist()))
        for tok, a in zip(z["tok"].tolist(), z["aP"].tolist()):
            n += 1
            if m[tok] == a:
                eq += 1
            else:
                rel.append(abs(m[tok] - a) / max(abs(a), abs(m[tok]), 1e-12))
    rel = np.array(rel)
    print(f"  T_{t}: {n} contexts, bit-equal {eq} ({eq / n:.3f}); differing: relative difference median {np.median(rel):.4f}, p90 {np.percentile(rel, 90):.3f}, max {rel.max():.3f}")

print("3. the two runs")
mx = 0.0
for p in sorted({c["pole"] for c in cases}):
    a = np.load(D / f"2/t15/scale/{p}.npz")["aP"]
    b = np.load(D / f"1/t15/scale/{p}.npz")["aP"]
    mx = max(mx, float(np.max(np.abs(a - b))))
print(f"  T_15 scale captures, all 50 values of 183 poles: max |difference| {mx}")
for t in range(16):
    a = json.loads((D / f"1/t{t:02d}/metrics.json").read_text())
    b = json.loads((D / f"2/t{t:02d}/metrics.json").read_text())
    same = all(a[k] == b[k] for k in ("known_number", "completeness", "capture_identity"))
    print(f"  T_{t}: gate records identical {same}; device {a['device_name']} / {b['device_name']}; code {a['pg_git_sha'][:9]} / {b['pg_git_sha'][:9]}; "
          f"window {a['window']} / {b['window']}, harvest window {a['harvest_window']}")
