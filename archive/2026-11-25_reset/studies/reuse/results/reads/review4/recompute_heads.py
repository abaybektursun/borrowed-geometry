"""Independent recount of SPEC B (heads) and SPEC A (output sniper) from the raw falls npz. Shares no code with verdict_heads.py / fable_heads_recount.py.
Seed 11 for the bootstrap over neurons."""
import glob
import json
import pathlib

import numpy as np

R = pathlib.Path("/Users/abaybektursun/projects/interp_research-clean-neurons/studies/reuse")
RUN = R / "results/ab_primary/1"
SN = R / "results/ab_sniper/1"
H = 10
rng = np.random.default_rng(11)

items = json.load(open(R / "inputs/primary_items.json"))["jobs"]
setting = json.load(open(R / "inputs/setting_items.json"))
pv = json.load(open(R / "results/primary/verdict.json"))
mlp = {j["job"]: j["birth_load"] for j in pv["jobs"] if j["birth_load"] is not None}


def silu(x):
    return x / (1 + np.exp(-x))


def fall(z, arm):
    names = list(z["arm"])
    i = names.index(arm)
    b = z["a_before"].astype(np.float64)
    a = z["a_after"][i].astype(np.float64)
    pos = b > 0
    f = (b[pos] - a[pos]) / b[pos]
    return (float(f.mean()) if pos.any() else np.nan), int(pos.sum())


def sets(z, arm):
    i = list(z["arm"]).index(arm)
    return {(int(l), int(k)) for l, k in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}


ARMS = ["own", "cross", "random", "foreign", "active"]


def read(load, fname, arms=ARMS):
    z = np.load(RUN / load / "heads/falls" / fname)
    out = {}
    for x in arms:
        out[x], n_pos = fall(z, f"{x}_direct_m{H}")
    out["n_pos"] = n_pos
    out["I"] = out["cross"] / out["own"]
    own, cross = sets(z, f"own_direct_m{H}"), sets(z, f"cross_direct_m{H}")
    out["s"] = len(own & cross) / H
    out["own_set"] = own
    if "random" in out:
        out["cancelled"] = (not (out["own"] >= 2 * abs(out["random"]))) or n_pos < 3
    return out


def boot_med(rows, key, n=2000):
    """percentile bootstrap over neurons of the median of key."""
    by = {}
    for r in rows:
        by.setdefault(r["neuron"], []).append(r[key])
    keys = list(by)
    vals = [v for k in keys for v in by[k]]
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        d = [v for i in pick for v in by[keys[i]]]
        draws.append(np.median(d))
    return float(np.median(vals)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), len(keys)


def wq(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


# ---------------------------------------------------------------- jobs at birth and T_15
B, T = {}, {}
for j in items:
    jid, pole, c = j["job"], j["pole"], j["c"]
    fname = f"{pole}__c{c}.npz"
    bl = f"t{j['birth']:02d}"
    for D, load in ((B, bl), (T, "t15")):
        r = read(load, fname)
        r.update(neuron=pole[:-1], layer=j["layer"], tercile=j["tercile"], label=j["label"], birth=j["birth"], job=jid, load=load)
        r["last4"] = float(np.mean([l >= j["layer"] - 4 for l, _ in r["own_set"]]))
        D[jid] = r
run_b = list(B.values())
live_b = [r for r in run_b if not r["cancelled"]]
live_t = [r for r in T.values() if not r["cancelled"]]
print(f"jobs {len(run_b)}; cancelled at birth {sum(r['cancelled'] for r in run_b)}; live at birth {len(live_b)}; live at T_15 {len(live_t)}")
w_load = {}
for r in live_b:
    w_load[f"t{r['birth']:02d}"] = w_load.get(f"t{r['birth']:02d}", 0) + 1
print("live by load", dict(sorted(w_load.items())))
for x in ARMS:
    print(f"  median {x} fall at birth over 150: {np.median([r[x] for r in run_b]):.4f}; over live: {np.median([r[x] for r in live_b]):.4f}; T_15 over 150: {np.median([r[x] for r in T.values()]):.4f}")
print("positive control own", round(float(np.median([r["own"] for r in run_b])), 4), "random", round(float(np.median([r["random"] for r in run_b])), 4))
m, lo, hi, nn = boot_med(live_b, "I")
print(f"R1h median I_head at birth {m:.4f} [{lo:.3f}, {hi:.3f}] over {len(live_b)} live, {nn} neurons")
for r in live_b:
    r["cmf"] = r["cross"] - r["foreign"]
    r["cma"] = r["cross"] - r["active"]
    r["fo"] = r["foreign"] / r["own"]
m, lo, hi, _ = boot_med(live_b, "cmf"); print(f"R2h cross - foreign {m:.4f} [{lo:.3f}, {hi:.3f}]")
m, lo, hi, _ = boot_med(live_b, "cma"); print(f"R2h cross - active  {m:.4f} [{lo:.3f}, {hi:.3f}]")
pr5 = [{"neuron": r["neuron"], "d": r["I"] - mlp[r["job"]]["I"], "Ih": r["I"], "Im": mlp[r["job"]]["I"], "s": r["s"], "sm": mlp[r["job"]].get("s")} for r in live_b if r["job"] in mlp and not mlp[r["job"]]["cancelled"]]
m, lo, hi, _ = boot_med(pr5, "d"); print(f"R5h paired I_head - I_MLP {m:.4f} [{lo:.3f}, {hi:.3f}] on {len(pr5)}")
m, lo, hi, _ = boot_med(live_t, "I"); print(f"I_head at T_15 {m:.4f} [{lo:.3f}, {hi:.3f}] over {len(live_t)}")
print("s_head median", np.median([r["s"] for r in live_b]), "; last4 over half", sum(r["last4"] > 0.5 for r in live_b), "of", len(live_b))
for lb in ("related", "unrelated"):
    rs = [r for r in live_b if r["label"] == lb]
    print(f"  I_head by label {lb}: median {np.median([r['I'] for r in rs]):.3f} n {len(rs)}")
fo = np.array([r["fo"] for r in live_b])
print(f"foreign/own over live: median {np.median(fo):.4f}, p95 {np.percentile(fo, 95):.4f}")

# ---------------------------------------------------------------- ceilings at birth
ceil = {}
for j in items:
    load = f"t{j['birth']:02d}"
    key = (load, f"{j['pole']}__c{j['ceiling']['c']}_ceiling_side2.npz")
    if key in ceil:
        continue
    z = np.load(RUN / load / "heads/falls" / key[1])
    own, _ = fall(z, f"own_direct_m{H}"); cross, _ = fall(z, f"cross_direct_m{H}")
    ceil[key] = {"I": cross / own, "own": own, "cross": cross, "neuron": j["pole"][:-1], "tercile": j["tercile"], "layer": j["layer"]}
ceil_rows = [c for c in ceil.values() if np.isfinite(c["I"])]
ceil_med = float(np.median([c["I"] for c in ceil_rows]))
m, lo, hi, _ = boot_med(ceil_rows, "I")
print(f"ceiling reads at birth {len(ceil)} finite {len(ceil_rows)}; median I_ceil {ceil_med:.4f} [{lo:.3f}, {hi:.3f}]; own {np.median([c['own'] for c in ceil_rows]):.3f} cross {np.median([c['cross'] for c in ceil_rows]):.3f}")

# ---------------------------------------------------------------- planted null at birth
loads = sorted(w_load)
units = {p["unit"]: p for p in setting["planted"]}
P = {}
for u, p in units.items():
    P[u] = {"tercile": p["tercile"], "layer": p["layer"], "lam": p["lam"], "I": {}, "Ish": {}, "rows": {}}
    for load in loads:
        z = np.load(RUN / load / "heads/falls" / f"{u}__planted.npz")
        own, npos = fall(z, f"own_direct_m{H}"); cross, _ = fall(z, f"cross_direct_m{H}"); rnd, _ = fall(z, f"random_direct_m{H}")
        s = len(sets(z, f"own_direct_m{H}") & sets(z, f"cross_direct_m{H}")) / H
        zs = np.load(RUN / load / "heads/falls" / f"{u}__planted_shuffled.npz")
        o2, _ = fall(zs, f"own_direct_m{H}"); c2, _ = fall(zs, f"cross_direct_m{H}")
        P[u]["I"][load] = cross / own
        P[u]["Ish"][load] = c2 / o2
        P[u]["rows"][load] = {"own": own, "cross": cross, "random": rnd, "n_pos": npos, "s": s, "I": cross / own, "z": z}
w_ter = {t: sum(j["tercile"] == t for j in items) / len(items) for t in (0, 1, 2)}
wl = np.array([w_load[s] for s in loads], float)


def planted_ref(key):
    point, allv, allw, byt = 0.0, [], [], {}
    for t in (0, 1, 2):
        Pt = sorted(u for u in P if P[u]["tercile"] == t)
        Vt = np.array([[P[u][key][s] for s in loads] for u in Pt])
        Wt = np.broadcast_to(wl, Vt.shape)
        ok = np.isfinite(Vt)
        mt = wq(Vt[ok], Wt[ok], 0.5)
        point += w_ter[t] * mt
        allv.append(Vt[ok]); allw.append(w_ter[t] / len(Pt) * Wt[ok])
        byt[t] = (mt, wq(Vt[ok], Wt[ok], 0.95), len(Pt), int((~ok).sum()))
    return point, wq(np.concatenate(allv), np.concatenate(allw), 0.95), byt


pm, p95, byt = planted_ref("I")
sm, s95, _ = planted_ref("Ish")
print(f"head null at birth: weighted median {pm:.4f}, weighted p95 {p95:.4f}; by tercile (median, p95, pairs, nonfinite) {byt}")
print(f"shuffled: median {sm:.4f}, p95 {s95:.4f}; room {ceil_med - p95:.4f}; shuffled room {ceil_med - s95:.4f}")
for t in (0, 1, 2):
    cm = np.median([c["I"] for c in ceil_rows if c["tercile"] == t])
    jm = np.median([r["I"] for r in live_b if r["tercile"] == t])
    fm = np.median([r["fo"] for r in live_b if r["tercile"] == t])
    sh = np.median([r["s"] for r in live_b if r["tercile"] == t])
    print(f"  tercile {t}: ceiling median {cm:.3f}, null p95 {byt[t][1]:.3f}, room {cm - byt[t][1]:.3f}; real I_head median {jm:.3f} (n {sum(r['tercile']==t for r in live_b)}), foreign/own {fm:.3f}, s_head {sh:.2f}")

# unweighted planted reads
reads = [(u, s, P[u]["rows"][s]) for u in P for s in loads]
Iv = np.array([r["I"] for _, _, r in reads]); fin = np.isfinite(Iv)
print(f"planted reads {len(reads)}, finite {fin.sum()}: median {np.median(Iv[fin]):.4f}, q75 {np.percentile(Iv[fin], 75):.4f}, p95 {np.percentile(Iv[fin], 95):.4f}, share >= 0.8 {np.mean(Iv[fin] >= 0.8):.3f}")
sv = np.array([r["s"] for _, _, r in reads]); print(f"planted sides' head overlap median {np.median(sv):.3f}, share >= 0.5 {np.mean(sv >= 0.5):.3f}")
# would-cancel under the cases' rule
wc = np.array([(not (r["own"] >= 2 * abs(r["random"]))) or r["n_pos"] < 3 for _, _, r in reads])
tail = fin & (Iv >= 0.8)
print(f"planted reads that the cases' cancel rule would drop: {wc.sum()} of {len(reads)}; among the {tail.sum()} tail reads (I >= 0.8): {(wc & tail).sum()}")
print(f"  own fall: tail median {np.median([r['own'] for (_, _, r), t in zip(reads, tail) if t]):.3f}; non-tail median {np.median([r['own'] for (_, _, r), t, f in zip(reads, tail, fin) if f and not t]):.3f}")
print(f"  random fall: tail median {np.median([r['random'] for (_, _, r), t in zip(reads, tail) if t]):.3f}; cross fall tail median {np.median([r['cross'] for (_, _, r), t in zip(reads, tail) if t]):.3f}")
keep = fin & ~wc
print(f"  unweighted p95 with would-cancel reads removed: {np.percentile(Iv[keep], 95):.4f} (n {keep.sum()}); median {np.median(Iv[keep]):.4f}")
# weighted p95 with the cancel rule applied (exploratory)
for u in P:
    P[u]["Ic"] = {s: (P[u]["I"][s] if not ((not (P[u]["rows"][s]["own"] >= 2 * abs(P[u]["rows"][s]["random"]))) or P[u]["rows"][s]["n_pos"] < 3) else np.nan) for s in loads}
pmc, p95c, bytc = planted_ref("Ic")
print(f"  weighted null with the cancel rule applied: median {pmc:.4f}, p95 {p95c:.4f}, room {ceil_med - p95c:.4f}; by tercile {bytc}")
tail_by_t = {t: sum(1 for (u, s, r), tt in zip(reads, tail) if tt and P[u]["tercile"] == t) for t in (0, 1, 2)}
print(f"  tail reads by tercile {tail_by_t}; by load", {s: sum(1 for (u, ss, r), tt in zip(reads, tail) if tt and ss == s) for s in loads})

# term split on the tail reads
t1s, t2s, sh2 = [], [], []
for (u, s, r), tt in zip(reads, tail):
    if not tt:
        continue
    z = r["z"]
    g, uu = z["g_before"].astype(np.float64), z["u_before"].astype(np.float64)
    b = z["a_before"].astype(np.float64)
    X = np.stack([silu(g[:, 0]) * uu[:, 0], silu(g[:, 1]) * uu[:, 1]], 1)
    coef, *_ = np.linalg.lstsq(X, b, rcond=None)
    err = np.abs(X @ coef - b).max()
    i = list(z["arm"]).index(f"cross_direct_m{H}")
    ga, ua = z["g_after"][i].astype(np.float64), z["u_after"][i].astype(np.float64)
    Xa = np.stack([silu(ga[:, 0]) * ua[:, 0], silu(ga[:, 1]) * ua[:, 1]], 1)
    pos = b > 0
    d1 = (coef[0] * (X[:, 0] - Xa[:, 0]))[pos] / b[pos]
    d2 = (coef[1] * (X[:, 1] - Xa[:, 1]))[pos] / b[pos]
    t1s.append(d1.mean()); t2s.append(d2.mean())
    tot = d1.mean() + d2.mean()
    sh2.append(d2.mean() / tot if tot != 0 else np.nan)
    if err > 1e-4:
        print("  coefficient fit error", u, s, err, coef, P[u]["lam"])
print(f"tail reads {len(t1s)}: cross fall through side 1's own term median {np.median(t1s):.4f}; through side 2's term median {np.median(t2s):.4f}; side 2 share median {np.nanmedian(sh2):.3f}, above 0.5 in {int(np.nansum(np.array(sh2) > 0.5))}")

# ---------------------------------------------------------------- rise birth -> T_15, head arms (F1-style)
both = [j for j in B if j in T and not B[j]["cancelled"] and not T[j]["cancelled"]]
print(f"live at both {len(both)}; paired medians birth -> T_15:")
for x in ARMS + ["I", "s"]:
    d = [T[j][x] - B[j][x] for j in both]
    print(f"  {x}: birth {np.median([B[j][x] for j in both]):.4f} -> T_15 {np.median([T[j][x] for j in both]):.4f}, paired median change {np.median(d):+.4f}")
rows = [{"neuron": B[j]["neuron"], "d": T[j]["I"] - B[j]["I"]} for j in both]
m, lo, hi, _ = boot_med(rows, "d"); print(f"rise of I_head over jobs {m:.4f} [{lo:.3f}, {hi:.3f}]")
# ceilings at T_15 for the rise
ct = {}
for (load, fname), c in ceil.items():
    z = np.load(RUN / "t15/heads/falls" / fname)
    own, _ = fall(z, f"own_direct_m{H}"); cross, _ = fall(z, f"cross_direct_m{H}")
    ct[(load, fname)] = cross / own
crows = [{"neuron": c["neuron"], "d": ct[k] - c["I"]} for k, c in ceil.items() if np.isfinite(c["I"]) and np.isfinite(ct[k])]
m, lo, hi, _ = boot_med(crows, "d"); print(f"rise of the head ceiling {m:.4f} [{lo:.3f}, {hi:.3f}] over {len(crows)}")

# ---------------------------------------------------------------- correlations
from scipy.stats import spearmanr
Ih = np.array([p["Ih"] for p in pr5]); Im = np.array([p["Im"] for p in pr5]); sh = np.array([p["s"] for p in pr5])
print(f"Spearman I_head vs I_MLP over {len(pr5)}: {spearmanr(Ih, Im).correlation:.3f}; I_head vs s_head: {spearmanr(Ih, sh).correlation:.3f}")
sm_ = np.array([p["sm"] if p["sm"] is not None else np.nan for p in pr5])
if np.isfinite(sm_).any():
    ok = np.isfinite(sm_); print(f"  s_head vs s_MLP Spearman: {spearmanr(sh[ok], sm_[ok]).correlation:.3f}")
# I_head by s_head bins
for lo_, hi_ in ((0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
    rs = [r for r in live_b if lo_ <= r["s"] < hi_]
    if rs:
        print(f"  s_head in [{lo_}, {hi_}): n {len(rs)}, median I_head {np.median([r['I'] for r in rs]):.3f}, related share {np.mean([r['label']=='related' for r in rs]):.2f}")
# candidate heads per job and chance overlap
Ls = np.array([r["layer"] for r in live_b]); print(f"live jobs' layer: median {np.median(Ls)}, candidate heads 32*L median {32*np.median(Ls):.0f}; chance overlap 10/(32L) median {np.median(10/(32*Ls)):.3f}")

# ---------------------------------------------------------------- heads sniper: h freeze
print("--- heads sniper, T_15, 6 jobs")
sj = json.load(open(R / "inputs/sniper_items.json"))["jobs"]
for h in (10, 20, 40):
    rs = []
    for j in sj:
        z = np.load(SN / "t15/heads/falls" / f"{j['pole']}__c{j['c']}.npz")
        d = {x: fall(z, f"{x}_direct_m{h}")[0] for x in ARMS}
        d["I"] = d["cross"] / d["own"]; rs.append(d)
    ce = [np.load(f) for f in sorted(glob.glob(str(SN / "t15/heads/falls/*_ceiling_side2.npz")))]
    cI = [fall(z, f"cross_direct_m{h}")[0] / fall(z, f"own_direct_m{h}")[0] for z in ce]
    pl = [np.load(f) for f in sorted(glob.glob(str(SN / "t15/heads/falls/PL*__planted.npz")))]
    pI = [fall(z, f"cross_direct_m{h}")[0] / fall(z, f"own_direct_m{h}")[0] for z in pl]
    print(f"  h {h}: own {np.nanmedian([r['own'] for r in rs]):.3f} cross {np.nanmedian([r['cross'] for r in rs]):.3f} foreign {np.nanmedian([r['foreign'] for r in rs]):.3f} active {np.nanmedian([r['active'] for r in rs]):.3f} I {np.nanmedian([r['I'] for r in rs]):.3f}; ceiling median {np.median(cI):.3f} planted p95 {np.percentile(pI, 95):.3f} room {np.median(cI) - np.percentile(pI, 95):.3f}")

# ---------------------------------------------------------------- output sniper (SPEC A)
print("--- output sniper, SPEC A")
for load in ("t15", "t10"):
    for r_ in (10, 20, 50):
        E, S = {x: [] for x in ("own", "cross", "random", "foreign")}, []
        for j in sj:
            f = SN / load / "output/falls" / f"{j['pole']}__c{j['c']}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            names = list(z["arm"]); b = z["a_before"].astype(np.float64); pos = b > 0
            for x in E:
                i = names.index(f"{x}_r{r_}")
                aid, ah = z["set_a_id"][i][:, :r_].astype(np.float64), z["set_a_held"][i][:, :r_].astype(np.float64)
                e = np.abs(aid - ah).sum(1) / np.abs(aid).sum(1)
                E[x].append(e[pos].mean())
                if x == "own":
                    S.append((np.abs(aid - ah).sum(1) / z["total_abs_delta"].astype(np.float64))[pos].mean())
        print(f"  {load} r {r_}: n {len(S)}; E own {np.median(E['own']):.4f} cross {np.median(E['cross']):.4f} random {np.median(E['random']):.4f} foreign {np.median(E['foreign']):.4f}; own share of total {np.median(S):.4f}; I_out {np.median(np.array(E['cross'])/np.array(E['own'])):.3f}")
