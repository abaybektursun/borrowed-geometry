"""Overlap statistic s (shared top drivers) with null and ceiling, both channels, from the banks. $0."""
import glob, json, pathlib
import numpy as np
R = pathlib.Path("/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse")
items = json.load(open(R / "inputs/primary_items.json"))["jobs"]
setting = json.load(open(R / "inputs/setting_items.json"))
pv = json.load(open(R / "results/primary/verdict.json"))
def sets(z, arm):
    i = list(z["arm"]).index(arm)
    return {(int(l), int(k)) for l, k in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}
def fall(z, arm):
    i = list(z["arm"]).index(arm); b = z["a_before"].astype(float); a = z["a_after"][i].astype(float); pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else np.nan
def wq(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float); o = np.argsort(v, kind="stable"); c = np.cumsum(w[o]); return float(v[o][np.searchsorted(c, q * c[-1])])
live_by_load = {}
for ch, run, m, arm in (("heads", R / "results/ab_primary/1", 10, "direct_m10"), ("mlp", R / "results/amend2/1", 50, "direct_m50")):
    stage = "heads" if ch == "heads" else ""
    print("===", ch, "m", m)
    jobs_s, ceil_s, plant = [], {}, {}
    # jobs: heads from ab_primary birth loads; mlp from results/primary/1 birth loads (set arrays)
    jrun = run if ch == "heads" else R / "results/primary/1"
    for j in items:
        load = f"t{j['birth']:02d}"
        d = jrun / load / stage / "falls" if stage else jrun / load / "falls"
        z = np.load(d / f"{j['pole']}__c{j['c']}.npz")
        own, cross = sets(z, f"own_{arm}"), sets(z, f"cross_{arm}")
        o, r = fall(z, f"own_{arm}"), fall(z, f"random_{arm}")
        live = (o >= 2 * abs(r)) and ((z["a_before"] > 0).sum() >= 3)
        jobs_s.append({"s": len(own & cross) / m, "live": live, "tercile": j["tercile"], "label": j["label"], "load": load, "cross": fall(z, f"cross_{arm}"), "own": o})
        ck = (load, f"{j['pole']}__c{j['ceiling']['c']}_ceiling_side2.npz")
        if ck not in ceil_s:
            cd = d
            zc = np.load(cd / ck[1]); ceil_s[ck] = {"s": len(sets(zc, f"own_{arm}") & sets(zc, f"cross_{arm}")) / m, "tercile": j["tercile"], "cross": fall(zc, f"cross_{arm}"), "own": fall(zc, f"own_{arm}")}
    loads = sorted({x["load"] for x in jobs_s})
    w_load = {s: sum(1 for x in jobs_s if x["live"] and x["load"] == s) for s in loads}
    for p in setting["planted"]:
        for s in loads:
            d = (run / s / "heads/falls") if ch == "heads" else (run / s / "falls")
            z = np.load(d / f"{p['unit']}__planted.npz")
            plant[(p["unit"], s)] = {"s": len(sets(z, f"own_{arm}") & sets(z, f"cross_{arm}")) / m, "tercile": p["tercile"], "w": w_load[s] / 3 / sum(1 for q in setting["planted"] if q["tercile"] == p["tercile"]), "cross": fall(z, f"cross_{arm}"), "own": fall(z, f"own_{arm}")}
    live = [x for x in jobs_s if x["live"]]
    pv_ = np.array([v["s"] for v in plant.values()]); pw = np.array([v["w"] for v in plant.values()])
    p95, pmed = wq(pv_, pw, 0.95), wq(pv_, pw, 0.5)
    cs = np.array([c["s"] for c in ceil_s.values()])
    print(f"s: real live median {np.median([x['s'] for x in live]):.3f} (n {len(live)}); related {np.median([x['s'] for x in live if x['label']=='related']):.3f}, unrelated {np.median([x['s'] for x in live if x['label']=='unrelated']):.3f}")
    print(f"   planted weighted median {pmed:.3f}, p95 {p95:.3f} (reads {len(plant)}); ceiling median {np.median(cs):.3f} (n {len(cs)}); room on s = {np.median(cs) - p95:.3f}")
    print(f"   real live above planted p95: {sum(x['s'] > p95 for x in live)} of {len(live)}; unrelated above: {sum(x['s'] > p95 for x in live if x['label']=='unrelated')} of {sum(1 for x in live if x['label']=='unrelated')}")
    for t in (0, 1, 2):
        pt = np.array([v["s"] for v in plant.values() if v["tercile"] == t]); print(f"   tercile {t}: real {np.median([x['s'] for x in live if x['tercile']==t]):.3f}, planted p95 {np.percentile(pt, 95):.3f}, ceiling {np.median([c['s'] for c in ceil_s.values() if c['tercile']==t]):.3f}")
    # absolute cross falls
    pc = np.array([v["cross"] for v in plant.values()]); pc = pc[np.isfinite(pc)]
    print(f"absolute cross fall: real live median {np.median([x['cross'] for x in live]):.3f}; ceiling {np.median([c['cross'] for c in ceil_s.values()]):.3f}; planted median {np.median(pc):.3f}, p95 {np.percentile(pc, 95):.3f}; planted own median {np.nanmedian([v['own'] for v in plant.values()]):.3f}")
    print(f"   real live above planted cross p95: {sum(x['cross'] > np.percentile(pc, 95) for x in live)} of {len(live)}")
