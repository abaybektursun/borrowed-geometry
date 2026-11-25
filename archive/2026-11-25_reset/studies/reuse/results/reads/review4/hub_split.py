"""Exploratory split of the REUSE banks by high-background neurons (top 1% of |abar| at the load). Source of SPEC4_birth.md §0 table.
Reads results/primary/1 (jobs at birth and T_15; ceilings at birth), results/sniper/2/t15 (planted at T_15), results/amend2/1 (planted at birth,
ceilings at T_15). $0, no forward."""
import glob
import json
import pathlib

import numpy as np

R = pathlib.Path("/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse")
items = json.load(open(R / "inputs/primary_items.json"))["jobs"]
Q = 1.0  # percent


def abar_of(d):
    for c in (d, d.replace("amend2/1", "primary/1"), d.replace("sniper/2", "primary/1")):
        p = pathlib.Path(c) / "abar.npz"
        if p.exists():
            return np.load(p)["abar"]
    raise SystemExit("no abar " + d)


def cut(ab):
    return float(np.percentile(np.abs(ab[:31]).ravel(), 100 - Q))


def idx(z, arm):
    return list(z["arm"]).index(arm)


def fall(z, arm):
    i = idx(z, arm)
    b = z["a_before"].astype(float)
    a = z["a_after"][i].astype(float)
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else np.nan


def n_hubs(z, arm, ab, t):
    i = idx(z, arm)
    L, N = z["set_layer"][i], z["set_neuron"][i]
    ok = L >= 0
    return int(sum(abs(ab[l, n]) >= t for l, n in zip(L[ok], N[ok])))


def hub_share(z, arm, ab, t):
    i = idx(z, arm)
    L, N = z["set_layer"][i], z["set_neuron"][i]
    ok = L >= 0
    A = np.nan_to_num(z["set_A"][i].astype(float))
    b = z["a_before"].astype(float)
    pos = b > 0
    ish = np.array([abs(ab[l, n]) >= t for l, n in zip(L[ok], N[ok])])
    tot = A[pos][:, ok].sum()
    return float(A[pos][:, ok][:, ish].sum() / tot) if tot else np.nan


T = {}
for d in [str(R / "results/primary/1/t15")] + [str(R / f"results/primary/1/t{n:02d}") for n in range(6, 14)]:
    ab = abar_of(d)
    T[d] = (ab, cut(ab))
print("cuts:", {d.split('/')[-1]: round(t, 3) for d, (ab, t) in T.items()})
for tag in ("birth", "t15"):
    rs = []
    for j in items:
        d = str(R / f"results/primary/1/{'t15' if tag == 't15' else f't{j['birth']:02d}'}")
        ab, t = T[d]
        z = np.load(f"{d}/falls/{j['pole']}__c{j['c']}.npz")
        r = {}
        for arm in ("own", "cross", "foreign", "random"):
            k = f"{arm}_direct_m50"
            r[arm] = fall(z, k)
            r[arm + "_nh"] = n_hubs(z, k, ab, t)
            r[arm + "_sh"] = hub_share(z, k, ab, t)
        r["I"] = r["cross"] / r["own"]
        r["live"] = (r["own"] >= 2 * abs(r["random"])) and ((z["a_before"] > 0).sum() >= 3)
        rs.append(r)
    live = [r for r in rs if r["live"]]
    print(f"== {tag}: {len(live)} live; hubs per set (mean) own {np.mean([r['own_nh'] for r in rs]):.1f} cross {np.mean([r['cross_nh'] for r in rs]):.1f} "
          f"foreign {np.mean([r['foreign_nh'] for r in rs]):.1f} random {np.mean([r['random_nh'] for r in rs]):.1f}; hub share of attribution (median) "
          f"own {np.nanmedian([r['own_sh'] for r in rs]):.2f} cross {np.nanmedian([r['cross_sh'] for r in rs]):.2f} foreign {np.nanmedian([r['foreign_sh'] for r in rs]):.2f}")
    for arm in ("foreign", "cross"):
        z0 = [r[arm] for r in live if r[arm + "_nh"] == 0]
        z1 = [r[arm] for r in live if r[arm + "_nh"] >= 1]
        print(f"   {arm} fall: no hub in set {np.nanmedian(z0):.3f} ({len(z0)}); some {np.nanmedian(z1):.3f} ({len(z1)})")
    I0 = [r["I"] for r in live if r["cross_nh"] == 0]
    I1 = [r["I"] for r in live if r["cross_nh"] >= 1]
    print(f"   I: cross set without hubs {np.nanmedian(I0):.3f} ({len(I0)}); with {np.nanmedian(I1):.3f} ({len(I1)})")
ab, t = T[str(R / "results/primary/1/t15")]
pl = []
for f in sorted(glob.glob(str(R / "results/sniper/2/t15/falls/PL*__planted.npz"))):
    z = np.load(f)
    pl.append((fall(z, "cross_direct_m50") / fall(z, "own_direct_m50"), n_hubs(z, "cross_direct_m50", ab, t)))
print(f"planted null T_15: {len(pl)} pairs; I no-hub {np.nanmedian([p[0] for p in pl if p[1] == 0]):.3f} ({sum(p[1] == 0 for p in pl)}); with-hub {np.nanmedian([p[0] for p in pl if p[1] >= 1]):.3f} ({sum(p[1] >= 1 for p in pl)}); all {np.nanmedian([p[0] for p in pl]):.3f}")
pb = []
for n in range(6, 14):
    abb, tb = T[str(R / f"results/primary/1/t{n:02d}")]
    for f in sorted(glob.glob(str(R / f"results/amend2/1/t{n:02d}/falls/PL*__planted.npz"))):
        z = np.load(f)
        pb.append((fall(z, "cross_direct_m50") / fall(z, "own_direct_m50"), n_hubs(z, "cross_direct_m50", abb, tb)))
print(f"planted null birth: {len(pb)} reads; I no-hub {np.nanmedian([p[0] for p in pb if p[1] == 0]):.3f} ({sum(p[1] == 0 for p in pb)}); with-hub {np.nanmedian([p[0] for p in pb if p[1] >= 1]):.3f} ({sum(p[1] >= 1 for p in pb)})")
ce = []
for f in sorted(glob.glob(str(R / "results/amend2/1/t15/falls/*_ceiling_side2.npz"))):
    z = np.load(f)
    ce.append((fall(z, "cross_direct_m50") / fall(z, "own_direct_m50"), n_hubs(z, "cross_direct_m50", ab, t)))
print(f"ceiling T_15: {len(ce)} reads; no-hub {np.nanmedian([c[0] for c in ce if c[1] == 0]):.3f} ({sum(c[1] == 0 for c in ce)}); with-hub {np.nanmedian([c[0] for c in ce if c[1] >= 1]):.3f} ({sum(c[1] >= 1 for c in ce)})")
