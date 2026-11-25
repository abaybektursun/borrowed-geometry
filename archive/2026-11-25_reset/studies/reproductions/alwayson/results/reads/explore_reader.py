"""Exploratory checks beyond the frozen rules (reader): m-based counts, index-matched nulls, |abar|/colnorm-matched low-index counts."""
import json
import numpy as np
from scipy import stats
ROOT = "/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reproductions/alwayson/"
z = np.load(ROOT + "results/1/abar.npz"); it = json.load(open(ROOT + "inputs/items.json")); M = json.load(open(ROOT + "results/1/metrics.json"))
W = 3584; blocks = [15, 19]
L = {b: np.array(sorted(it["loop_set"][str(b)])) for b in blocks}
a = np.abs(z["abar"].astype(np.float64)); m = z["mabs"].astype(np.float64); cn = z["colnorm"].astype(np.float64)
top = lambda x, k: set(np.argsort(-x, kind="stable")[:k].tolist())
# m-based counts
T1m = {b: top(m[b], 36) for b in range(24)}; gm = top(m.ravel(), 860)
A1m = sum(len(T1m[b] & set(L[b].tolist())) for b in blocks)
A2m = sum(1 for b in blocks for k in L[b] if b * W + k in gm)
print("by m: A1", A1m, {b: len(T1m[b] & set(L[b].tolist())) for b in blocks}, "A2", A2m, "T2(m) per block 15/19", sum(1 for j in gm if j // W == 15), sum(1 for j in gm if j // W == 19))
cnorm = {b: set(np.argsort(-cn[b], kind="stable")[:64].tolist()) for b in blocks}
print("by m: C_norm in T1", sum(len(cnorm[b] & T1m[b]) for b in blocks))
print("Jaccard T1(|abar|) vs T1(m) in 15/19", [round(len(top(a[b],36) & T1m[b]) / len(top(a[b],36) | T1m[b]), 3) for b in blocks])
print("Spearman(index, m) 15/19", [round(stats.spearmanr(np.arange(W), m[b]).statistic, 3) for b in blocks])

T1 = {b: top(a[b], 36) for b in blocks}
Ls = {b: set(L[b].tolist()) for b in blocks}
def idx_null(h, n=2000, seed=0):
    rng = np.random.default_rng(seed); out = np.empty(n, int)
    for s in range(n):
        c = 0
        for b in blocks:
            chosen = set()
            for k in L[b]:
                lo, hi = max(0, k - h), min(W - 1, k + h)
                while True:
                    j = int(rng.integers(lo, hi + 1))
                    if j not in chosen and j not in Ls[b]: break
                chosen.add(j)
            c += len(chosen & T1[b])
        out[s] = c
    return out
for h in (25, 50, 100, 200, 400):
    v = idx_null(h)
    print(f"index-matched null +-{h}: mean {v.mean():.2f} [{np.percentile(v,2.5):.0f}, {np.percentile(v,97.5):.0f}]; P(>=11) {(v>=11).mean():.3f}")
# low-index count under |abar|-matched and colnorm-matched nulls (does background or column size explain 19 of 64 <= 100?)
def matched_lowidx(x, n=2000, tol=0.01, seed=0):
    rng = np.random.default_rng(seed); out = np.empty(n, int)
    pct = {b: stats.rankdata(x[b]) / W for b in blocks}
    for s in range(n):
        c = 0
        for b in blocks:
            chosen = set()
            for k in L[b]:
                cand = np.flatnonzero(np.abs(pct[b] - pct[b][k]) <= tol)
                cand = [j for j in cand if j not in Ls[b] and j not in chosen]
                j = int(rng.choice(cand)); chosen.add(j)
            c += sum(1 for j in chosen if j <= 100)
        out[s] = c
    return out
for name, x in (("|abar|", a), ("m", m), ("colnorm", cn)):
    v = matched_lowidx(x, n=500)
    print(f"{name}-percentile-matched (+-1%) null, neurons with index <= 100 (observed 38 of 128): mean {v.mean():.1f} [{np.percentile(v,2.5):.0f}, {np.percentile(v,97.5):.0f}]")
# index <=100 share among all neurons ranked by |abar|
for b in blocks:
    print(b, "neurons <=100 among top 5% |abar|:", sum(1 for k in top(a[b], 179) if k <= 100), "of 179; among loop set", int((L[b] <= 100).sum()))
# spearman intervals for all blocks colnorm from metrics
sp = M["results"]["spearman"]
print("metrics spearman(index,colnorm) by block [point, lo, hi]:", [(int(b), round(v["colnorm"]["point"], 2), round(v["colnorm"]["lo"], 2), round(v["colnorm"]["hi"], 2)) for b, v in sorted(sp.items(), key=lambda t: int(t[0]))])
print("metrics spearman(index,|abar|) by block point:", [round(sp[str(b)]["abs_abar"]["point"], 2) for b in range(24)])
print("Spearman(colnorm, |abar|) 15/19:", [round(stats.spearmanr(cn[b], a[b]).statistic, 3) for b in blocks])
# loop colnorm percentile
for b in blocks:
    p = stats.rankdata(cn[b])[L[b]] / W
    print(b, "loop colnorm percentile median", round(float(np.median(p)), 3), "below median", int((p < 0.5).sum()))
# C_dir overlap with loop
cd = M["results"]["C_dir"]["set"]
print("C_dir overlap with loop set", {b: len(set(cd[str(b)]) & Ls[b]) for b in blocks})
# top neuron by |abar| in block 15 and 19 loop status
for b in blocks:
    o = np.argsort(-a[b], kind="stable")[:5]
    print(b, "top5 by |abar|", [(int(k), round(float(z['abar'][b, k]), 3), int(k) in Ls[b]) for k in o])
