"""Different-model reader's recount of ALWAYSON from abar.npz and items.json. Own code; scipy for Spearman; bootstrap seed 2."""
import json, sys, hashlib
import numpy as np
from scipy import stats

ROOT = "/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reproductions/alwayson/"
z = np.load(ROOT + "results/1/abar.npz")
it = json.load(open(ROOT + "inputs/items.json"))
V = json.load(open(ROOT + "results/verdict/verdict.json"))
M = json.load(open(ROOT + "results/1/metrics.json"))
W = 3584
blocks = [15, 19]
L = {b: np.array(sorted(it["loop_set"][str(b)])) for b in blocks}
assert all(len(set(L[b])) == 64 for b in blocks)
# sources
fm = json.load(open(ROOT + "sources/frozen_weights_manifest.json"))
for b in blocks:
    print("loop set == frozen manifest selected_neurons, block", b, sorted(fm[str(b)]["selected_neurons"]) == sorted(L[b].tolist()))
for k, v in it["sources"].items():
    p = "/Users/abaybektursun/projects/interp_research-clean-neurons/" + v["path"].replace("studies/alwayson/", "studies/reproductions/alwayson/")
    print("sha256", k, hashlib.sha256(open(p, "rb").read()).hexdigest() == v["sha256"])
print("items sha256 == metrics.items_sha256", hashlib.sha256(open(ROOT + "inputs/items.json", "rb").read()).hexdigest() == M["items_sha256"])
print("low index <=100 per block", {b: int((L[b] <= 100).sum()) for b in blocks})

def topset(x, k):
    # largest k by value; check no tie at the cut
    o = np.argsort(x)[::-1]
    assert x[o[k - 1]] != x[o[k]], ("tie at the cut", x[o[k - 1]])
    return set(o[:k].tolist())

def analyse(abar, tag):
    a = np.abs(abar.astype(np.float64))
    T1 = {b: topset(a[b], 36) for b in range(24)}
    g = topset(a.ravel(), 860)
    T2 = {b: {j - b * W for j in g if j // W == b} for b in range(24)}
    A1b = {b: len(T1[b] & set(L[b].tolist())) for b in blocks}
    A2b = {b: len(T2[b] & set(L[b].tolist())) for b in blocks}
    room = sum(min(64, len(T2[b])) for b in blocks)
    print(f"[{tag}] A1 {sum(A1b.values())} per block {A1b}; A2 {sum(A2b.values())} per block {A2b}; T2 members in 15/19: {len(T2[15])}/{len(T2[19])}; room bound {room}")
    print(f"[{tag}] T2 per block {[len(T2[b]) for b in range(24)]}; last-6 share {sum(len(T2[b]) for b in range(18,24))/860:.3f}")
    return a, T1, T2, A1b, A2b

a, T1, T2, A1b, A2b = analyse(z["abar"], "main")
analyse(z["abar_with_pos0"], "with pos0")
A1 = sum(A1b.values())

# which loop neurons are in T1, their index, rank
for b in blocks:
    inn = sorted(T1[b] & set(L[b].tolist()))
    print(f"block {b}: loop neurons in T1 {inn}; T1 members with index<=100: {sum(1 for k in T1[b] if k<=100)} of 36; T1 indices {sorted(T1[b])}")

# C_norm
cn = z["colnorm"].astype(np.float64)
cnorm = {b: set(np.argsort(cn[b])[::-1][:64].tolist()) for b in blocks}
print("C_norm in T1", {b: len(cnorm[b] & T1[b]) for b in blocks}, "in T2", {b: len(cnorm[b] & T2[b]) for b in blocks})
print("C_norm sets match verdict", all(sorted(cnorm[b]) == M["results"]["C_norm"]["set"][str(b)] for b in blocks))
print("loop set in C_norm", {b: len(cnorm[b] & set(L[b].tolist())) for b in blocks})
# column-norm percentile of loop set and of T1
for b in blocks:
    pc = np.array([(cn[b] < cn[b][k]).mean() for k in L[b]])
    pt = np.array([(cn[b] < cn[b][k]).mean() for k in T1[b]])
    print(f"block {b}: colnorm percentile, loop set median {np.median(pc):.3f}; T1 median {np.median(pt):.3f}; |abar| percentile of C_norm median {np.median([(a[b] < a[b][k]).mean() for k in cnorm[b]]):.3f}")
# C_dir
up = z["u_proj"].astype(np.float64)
cdir = {b: set(np.argsort(np.abs(up[i]))[::-1][:64].tolist()) for i, b in enumerate(blocks)}
print("C_dir in T1", {b: len(cdir[b] & T1[b]) for b in blocks}, "in T2", {b: len(cdir[b] & T2[b]) for b in blocks}, "overlap with loop set", {b: len(cdir[b] & set(L[b].tolist())) for b in blocks})

# C_rand, spec rule and an independent hypergeometric
cr = []
for s in range(100):
    rng = np.random.default_rng(s)
    cr.append(sum(len(set(rng.choice(W, 64, replace=False).tolist()) & T1[b]) for b in blocks))
cr = np.array(cr)
print(f"C_rand T1 mean {cr.mean():.3f} max {cr.max()} q97.5 {np.percentile(cr,97.5)}; share >= A1: {(cr>=A1).mean()}")
hg = stats.hypergeom(W, 36, 64)
pmf = np.convolve(hg.pmf(np.arange(37)), hg.pmf(np.arange(37)))
print(f"exact chance mean {2*64*36/W:.4f}; P(X>=11) = {pmf[11:].sum():.3e}; P(X>=32) = {pmf[32:].sum():.3e}; enrichment {A1/(2*64*36/W):.2f}")
# per block
for b in blocks:
    print(f"block {b}: A1_b {A1b[b]} P(X>={A1b[b]}) {hg.sf(A1b[b]-1):.2e}")

# Spearman, scipy, bootstrap seed 2 and seed 0
idx = np.arange(W, dtype=float)
def boot(x, y, seed, nb=2000):
    rng = np.random.default_rng(seed); n = len(x); v = np.empty(nb)
    for i in range(nb):
        j = rng.integers(0, n, n); v[i] = stats.spearmanr(x[j], y[j]).statistic
    return stats.spearmanr(x, y).statistic, np.percentile(v, 2.5), np.percentile(v, 97.5)
for b in blocks:
    for q, y in (("colnorm", cn[b]), ("abs_abar", a[b])):
        p, lo, hi = boot(idx, y, 2)
        vv = V["rules"]["B2"]["intervals"][f"{b}/{q}"]
        print(f"Spearman block {b} index vs {q}: {p:.4f} [{lo:.4f}, {hi:.4f}] (seed 2); verdict {vv[0]:.4f} [{vv[1]:.4f}, {vv[2]:.4f}] (seed 0)")
# also other blocks quickly, point only
print("Spearman(index, colnorm) all blocks", [round(stats.spearmanr(idx, cn[b]).statistic, 2) for b in range(24)])
print("Spearman(index, |abar|) all blocks", [round(stats.spearmanr(idx, a[b]).statistic, 2) for b in range(24)])
print("Spearman(colnorm, |abar|) 15/19", [round(stats.spearmanr(cn[b], a[b]).statistic, 3) for b in blocks])

# split half
J = []
for b in range(24):
    h1 = topset(np.abs(z["abar_half1"][b].astype(np.float64)), 36); h2 = topset(np.abs(z["abar_half2"][b].astype(np.float64)), 36)
    J.append(len(h1 & h2) / len(h1 | h2))
print("Jaccard 15, 19:", round(J[15], 4), round(J[19], 4), "min all", round(min(J), 4), "all", [round(j, 3) for j in J])
rng = np.random.default_rng(0)
h1 = topset(np.abs(z["abar_half1"][15].astype(np.float64)), 36)
print("permuted-control Jaccard example (own perm)", len(h1 & set(rng.permutation(W)[list(h1)].tolist())) / 72)

# identity
d = np.abs(z["abar_id_first"].astype(np.float64) - z["abar_id_second"].astype(np.float64)).max()
dfi = np.abs(z["abar_id_first"].astype(np.float64) - z["abar_id_upproj"].astype(np.float64)).max()
print(f"identity max diff {d:.3e}; failing input (up_proj) {dfi:.4f}; tol 1e-5")

# range
for b in blocks:
    srt = np.sort(a[b])[::-1]
    print(f"range block {b}: cut {srt[35]:.5f} median {np.median(a[b]):.5f} ratio {srt[35]/np.median(a[b]):.3f}")

# percentile ranks of loop neurons by |abar| (share below) and by m
mab = z["mabs"].astype(np.float64)
for b in blocks:
    pct = np.array([(a[b] < a[b][k]).mean() for k in L[b]])
    pm = np.array([(mab[b] < mab[b][k]).mean() for k in L[b]])
    print(f"block {b} |abar| pct: median {np.median(pct):.3f} mean {pct.mean():.3f}; >=0.99 {int((pct>=0.99).sum())} (strict top36 {A1b[b]}), >=0.95 {int((pct>=0.95).sum())}, >=0.90 {int((pct>=0.90).sum())}, >=0.75 {int((pct>=0.75).sum())}, <0.5 {int((pct<0.5).sum())}; top3 {np.round(np.sort(pct)[-3:],4).tolist()}")
    print(f"block {b} m pct: median {np.median(pm):.3f}; in top 36 by m: {len(set(L[b].tolist()) & set(np.argsort(mab[b])[::-1][:36].tolist()))}")
    mw = stats.mannwhitneyu(a[b][L[b]], np.delete(a[b], L[b]), alternative="greater")
    print(f"block {b} Mann-Whitney loop vs rest |abar| p {mw.pvalue:.2e}")
# compare ranks to verdict's metrics ranks
R = M["results"]["ranks"]
ok = all(abs(r["pct_abar"] / 100 - (a[int(b)] < a[int(b)][r["neuron"]]).mean()) < 1e-12 for b in R for r in R[b])
print("ranks in metrics equal own pct", ok)

# index-matched control: draw 64 per block with the loop set's index distribution? simple: low-index (<=100) loop neurons vs others in T1
for b in blocks:
    lo = [k for k in L[b] if k <= 100]; hi = [k for k in L[b] if k > 100]
    print(f"block {b}: loop<=100 in T1 {len(set(lo)&T1[b])}/{len(lo)}; loop>100 in T1 {len(set(hi)&T1[b])}/{len(hi)}; all neurons<=100 in T1 {sum(1 for k in T1[b] if k<=100)}/101")
# index-matched null: for each loop neuron, pick random neuron within +-50 index (excluding itself), count in T1
cnt = []
for s in range(1000):
    rng = np.random.default_rng(1000 + s); c = 0
    for b in blocks:
        chosen = set()
        for k in L[b]:
            while True:
                j = int(np.clip(k + rng.integers(-50, 51), 0, W - 1))
                if j not in chosen and j not in set(L[b].tolist()): break
            chosen.add(j)
        c += len(chosen & T1[b])
    cnt.append(c)
cnt = np.array(cnt)
print(f"index-matched null (+-50, excluding L): mean {cnt.mean():.2f}, q2.5 {np.percentile(cnt,2.5)}, q97.5 {np.percentile(cnt,97.5)}, share >= {A1}: {(cnt>=A1).mean():.3f}")
