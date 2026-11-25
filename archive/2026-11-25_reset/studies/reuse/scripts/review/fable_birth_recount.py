"""Independent recount of the SPEC4 BIRTH bank (studies/reuse/SPEC4_birth.md §3, §7) for the review: every gate and rule from falls/*.npz, prebirth/*.npz
and abar.npz alone, with its own mask, its own fall, live and weighting code and its own bootstrap (seed 1 against the verdict's seed 0). Shares
nothing with verdict_birth.py. Prints the numbers beside the verdict's where the verdict JSON is given.

    python3 studies/reuse/scripts/review/fable_birth_recount.py --run <dir with t15, t05..> --items birth_items.json [--verdict verdict_birth.json]
"""
import argparse
import collections
import json
import pathlib

import numpy as np

M, FRAC, SEED, NB = 50, 0.01, 1, 2000
A = {"own": "own_direct_m50", "cross": "cross_direct_m50", "random": "random_direct_m50", "foreign": "foreign_direct_m50", "rj": "rj_direct_m50"}


def fall(z, arm):
    i = list(z["arm"]).index(arm)
    b, a = z["a_before"].astype(np.float64), z["a_after"][i].astype(np.float64)
    pos = b > 0
    return (float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan")), int(pos.sum())


def sset(z, arm):
    i = list(z["arm"]).index(arm)
    return {(int(l), int(k)) for l, k in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}


def ratio(x, y):
    return x / y if y != 0 else float("nan")


def boot(rows, stat, seed=SEED, nb=NB):
    """rows: dicts with 'neuron'; stat over a list of rows; percentile interval over neuron resamples."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    keys = sorted(by)
    if not keys:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nb):
        pick = rng.choice(len(keys), len(keys), replace=True)
        vals.append(stat([r for i in pick for r in by[keys[i]]]))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows), "n_neurons": len(keys)}


def med(key):
    return lambda rs: float(np.nanmedian([r[key] for r in rs]))


def wq(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def null_ref(pairs, w_load, w_ter, key):
    """SPEC2 B1: per tercile the weighted median over (pair, load) with weight w_load[s] / n_pairs_in_tercile; point = sum of share x median; p95 over all."""
    val, wt, by_t = [], [], collections.defaultdict(lambda: ([], []))
    n_t = collections.Counter(p["tercile"] for p in pairs.values())
    for u, p in pairs.items():
        for s, x in p[key].items():
            if not np.isfinite(x):
                continue
            w = w_load[s] / n_t[p["tercile"]]
            val.append(x); wt.append(w); by_t[p["tercile"]][0].append(x); by_t[p["tercile"]][1].append(w)
    point = sum(w_ter[t] * wq(*by_t[t], 0.5) for t in by_t)
    # interval: bootstrap over pairs within tercile, seed 1
    rng = np.random.default_rng(SEED)
    units = sorted(pairs)
    draws = []
    for _ in range(NB):
        pick = {t: rng.choice([u for u in units if pairs[u]["tercile"] == t], n_t[t], replace=True) for t in n_t}
        pt = 0.0
        for t in n_t:
            vs, ws = [], []
            for u in pick[t]:
                for s, x in pairs[u][key].items():
                    if np.isfinite(x):
                        vs.append(x); ws.append(w_load[s] / n_t[t])
            pt += w_ter[t] * wq(vs, ws, 0.5)
        draws.append(pt)
    return {"value": point, "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "p95": wq(val, wt, 0.95), "n_reads": len(val)}


def overlap(a, b):
    return bool(a["lo"] <= b["hi"] and b["lo"] <= a["hi"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    items = json.load(open(a.items))
    P, F = items["primary"], items["fresh"]
    byP, byF = {j["job"]: j for j in P}, {j["job"]: j for j in F}
    V = json.load(open(a.verdict)) if a.verdict else None
    loads = sorted(d.name for d in run.iterdir() if d.is_dir() and d.name.startswith("t"))
    out = {}
    # ---- masks, exclusion scan
    masks, excl = {}, {}
    for s in loads:
        ab = np.load(run / s / "abar.npz")["abar"]
        hb = json.load(open(run / s / "high_background.json"))
        n_up = hb["n_up"]
        mag = np.abs(ab[:n_up].astype(np.float64)).ravel()
        k = int(round(FRAC * mag.size))
        idx = np.argsort(-mag, kind="stable")[:k]
        m = np.zeros(mag.size, bool); m[idx] = True
        masks[s] = m.reshape(n_up, -1)
        mine = {(int(i // ab.shape[1]), int(i % ab.shape[1])) for i in idx}
        theirs = {(int(l), int(n)) for l, n, _ in hb["members"]}
        n_sets = n_mem = n_in = n_flag = 0
        for p in sorted((run / s / "falls").glob("*.npz")):
            z = np.load(p)
            for i in range(len(z["arm"])):
                S = {(int(l), int(k_)) for l, k_ in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}
                if not S:
                    continue
                n_sets += 1; n_mem += len(S); n_in += sum(masks[s][l, k_] for l, k_ in S); n_flag += int(z["set_in_B"][i].sum())
        for p in sorted((run / s / "prebirth").glob("*.npz")) if (run / s / "prebirth").exists() else []:
            z = np.load(p)
            S = list(zip(z["D_layer"].tolist(), z["D_neuron"].tolist()))
            n_sets += 1; n_mem += len(S); n_in += sum(masks[s][l, k_] for l, k_ in S); n_flag += int(z["D_in_B"].sum())
        excl[s] = {"k": k, "count_file": hb["count"], "members_equal": mine == theirs, "cut": float(mag[idx].min()), "cut_file": hb["cut"], "n_sets": n_sets, "n_members": n_mem, "n_in_B": n_in, "n_flags": n_flag}
    out["exclusion"] = excl
    # ---- cases
    def read_case(s, j, arms):
        z = np.load(run / s / "falls" / f"{j['pole']}__c{j['c']}.npz")
        f = {k: fall(z, A[k])[0] for k in arms}
        own, npos = fall(z, A["own"])
        r = {"job": j["job"], "neuron": j["pole"][:-1], "tercile": j["tercile"], "birth": j["birth"], "label": j["label"], "falls": f, "I": ratio(f["cross"], f["own"]),
             "s": len(sset(z, A["own"]) & sset(z, A["cross"])) / M, "live": (own >= 2 * abs(f["random"])) and npos >= 3, "n_pos": npos, "npz": z}
        return r
    bP = {j["job"]: read_case(f"t{j['birth']:02d}", j, ("own", "cross", "random", "foreign", "rj")) for j in P}
    tP = {j["job"]: read_case("t15", j, ("own", "cross", "random", "foreign", "rj")) for j in P}
    bF = {j["job"]: read_case(f"t{j['birth']:02d}", j, ("own", "cross", "random")) for j in F}
    liveP, liveT, liveF = [r for r in bP.values() if r["live"]], [r for r in tP.values() if r["live"]], [r for r in bF.values() if r["live"]]
    w_load = collections.Counter(f"t{r['birth']:02d}" for r in liveP)
    w_ter = {t: sum(j["tercile"] == t for j in P) / len(P) for t in (0, 1, 2)}
    out["count"] = {"primary_live_birth": len(liveP), "primary_live_T15": len(liveT), "fresh_live_birth": len(liveF), "w_load": dict(w_load)}
    for tag, rr in (("primary", list(bP.values())), ("fresh", list(bF.values()))):
        out[f"positive_control {tag}"] = {"own": float(np.median([r["falls"]["own"] for r in rr])), "random": float(np.median([r["falls"]["random"] for r in rr]))}
        out[f"cancel_share {tag}"] = sum(not r["live"] for r in rr) / len(rr)
    # ---- ceilings
    def ceil(s, key):
        z = np.load(run / s / "falls" / f"{key}_ceiling_side2.npz")
        return {"I": ratio(fall(z, A["cross"])[0], fall(z, A["own"])[0]), "s": len(sset(z, A["own"]) & sset(z, A["cross"])) / M}
    cb = {}
    for j in P:
        if j["ceiling"] is not None:
            k = (f"t{j['birth']:02d}", f"{j['pole']}__c{j['ceiling']['c']}")
            if k not in cb:
                cb[k] = {**ceil(*k), "neuron": j["pole"][:-1], "split": k[1], "step": k[0]}
    cbf = {}
    for j in F:
        if j["ceiling"] is not None:
            k = (f"t{j['birth']:02d}", f"{j['pole']}__c{j['ceiling']['c']}")
            if k not in cbf:
                cbf[k] = {**ceil(*k), "neuron": j["pole"][:-1], "split": k[1], "step": k[0]}
    c15 = {}
    for j in P:
        k = f"{j['pole']}__c{j['ceiling']['c']}"
        if k not in c15:
            c15[k] = {**ceil("t15", k), "neuron": j["pole"][:-1]}
    out["ceilings"] = {"birth_primary_reads": len(cb), "birth_primary_median": float(np.median([c["I"] for c in cb.values()])), "T15_reads": len(c15), "T15_median": float(np.median([c["I"] for c in c15.values()])), "fresh_reads": len(cbf)}
    # ---- planted
    def pairs_at(sts):
        pairs = {}
        for s in sts:
            for p in items["planted"]:
                z, zs = np.load(run / s / "falls" / f"{p['unit']}__planted.npz"), np.load(run / s / "falls" / f"{p['unit']}__planted_shuffled.npz")
                q = pairs.setdefault(p["unit"], {"tercile": p.get("tercile", int(p["layer"] >= 11) + int(p["layer"] >= 22)), "I": {}, "I_sh": {}, "s": {}})
                q["I"][s] = ratio(fall(z, A["cross"])[0], fall(z, A["own"])[0]); q["I_sh"][s] = ratio(fall(zs, A["cross"])[0], fall(zs, A["own"])[0])
                q["s"][s] = len(sset(z, A["own"]) & sset(z, A["cross"])) / M
        return pairs
    births = sorted(w_load)
    pb, p15 = pairs_at(births), pairs_at(["t15"])
    nb, nb_sh = null_ref(pb, w_load, w_ter, "I"), null_ref(pb, w_load, w_ter, "I_sh")
    n15, n15_sh = null_ref(p15, {"t15": 1}, w_ter, "I"), null_ref(p15, {"t15": 1}, w_ter, "I_sh")
    sb = null_ref(pb, w_load, w_ter, "s")
    out["null_birth"], out["null_T15"], out["null_s_birth"] = nb, n15, sb
    out["room_c"] = {"room": out["ceilings"]["birth_primary_median"] - nb["p95"], "shuffled": out["ceilings"]["birth_primary_median"] - nb_sh["p95"]}
    out["room_c15"] = {"room": out["ceilings"]["T15_median"] - n15["p95"], "shuffled": out["ceilings"]["T15_median"] - n15_sh["p95"]}
    # ---- rules
    Ib, I15, Ibf = boot(liveP, med("I")), boot(liveT, med("I")), boot(liveF, med("I"))
    out["I_prime"] = {"birth_primary": Ib, "T15_primary": I15, "birth_fresh": Ibf}
    out["R1c"] = {"overlap": overlap(Ib, nb), "real_higher": Ib["lo"] > nb["hi"]}
    out["R1c15"] = {"overlap": overlap(I15, n15), "real_higher": I15["lo"] > n15["hi"]}
    out["M1"] = boot([{"neuron": r["neuron"], "d": r["falls"]["foreign"] - r["falls"]["random"]} for r in liveT], med("d"))
    out["M2"] = {"diff": n15["value"] - nb["value"], "overlap": overlap(n15, nb)}
    out["R2c"] = {"cross_minus_foreign": boot([{"neuron": r["neuron"], "d": r["falls"]["cross"] - r["falls"]["foreign"]} for r in liveP], med("d")),
                  "cross_minus_rj": boot([{"neuron": r["neuron"], "d": r["falls"]["cross"] - r["falls"]["rj"]} for r in liveP], med("d"))}
    both = [{"neuron": bP[x]["neuron"], "d": tP[x]["I"] - bP[x]["I"]} for x in bP if bP[x]["live"] and tP[x]["live"]]
    cr = [{"neuron": c["neuron"], "d": c15[c["split"]]["I"] - c["I"]} for c in cb.values() if np.isfinite(c["I"]) and np.isfinite(c15[c["split"]]["I"])]
    def joint(bj, bc):
        byj, byc = collections.defaultdict(list), collections.defaultdict(list)
        for r in bj: byj[r["neuron"]].append(r["d"])
        for r in bc: byc[r["neuron"]].append(r["d"])
        keys = sorted(set(byj) | set(byc)); rng = np.random.default_rng(SEED); vals = []
        for _ in range(NB):
            pick = rng.choice(len(keys), len(keys), replace=True)
            dj = [d for i in pick for d in byj.get(keys[i], [])]; dc = [d for i in pick for d in byc.get(keys[i], [])]
            vals.append(np.median(dj) - np.median(dc))
        vals = np.array(vals); vals = vals[np.isfinite(vals)]
        return {"value": float(np.median([r["d"] for r in bj]) - np.median([r["d"] for r in bc])), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n_cases": len(bj), "n_ceil": len(bc)}
    out["R3c"] = joint(both, cr)
    out["S1"] = {**boot(liveF, med("s")), "null_p95": sb["p95"]}
    out["S3"] = {**boot(liveP, med("s")), "null_p95": sb["p95"]}
    out["S2_ceiling_s_median"] = float(np.median([c["s"] for c in list(cb.values()) + list(cbf.values())]))
    # ---- Part A
    def silu(x): return x / (1 + np.exp(-x))
    def coef(g, u):
        s = 1 / (1 + np.exp(-g)); return (s + g * s * (1 - s)) * u, g * s
    def part_a(j, r):
        key = f"{j['pole']}__c{j['c']}"
        b, p = f"t{j['birth']:02d}", f"t{j['t_before']:02d}"
        Z = {(rd, sd): np.load(run / t / "prebirth" / f"{key}__{sd}.npz") for rd, t in (("b", b), ("p", p)) for sd in ("J", "O")}
        z = r["npz"]; DJ, DO = sset(z, A["own"]), sset(z, A["cross"])
        cg, cu = coef(Z["b", "J"]["gP"].astype(np.float64), Z["b", "J"]["uP"].astype(np.float64)); cg, cu = cg.mean(), cu.mean()
        def ra(sd, D):
            return float(np.median([Z["p", sd]["a_mean_abs"][l, k] / Z["b", sd]["a_mean_abs"][l, k] for l, k in D]))
        def rw(D):
            o = []
            for l, k in D:
                wb = cg * Z["b", "J"]["loadsG"][l, k] + cu * Z["b", "J"]["loadsU"][l, k]; wp = cg * Z["p", "J"]["loadsG"][l, k] + cu * Z["p", "J"]["loadsU"][l, k]
                o.append(0.0 if np.sign(wb) != np.sign(wp) else abs(wp) / abs(wb))
            return float(np.median(o))
        sg = 1.0 if j["pole"].endswith("+") else -1.0
        aP = lambda z_: sg * silu(z_["gP"].astype(np.float64)) * z_["uP"].astype(np.float64)
        Dpre = set(zip(Z["p", "J"]["D_layer"].tolist(), Z["p", "J"]["D_neuron"].tolist()))
        gb, gp = Z["b", "J"]["gP"].astype(np.float64), Z["p", "J"]["gP"].astype(np.float64)
        ub, up = Z["b", "J"]["uP"].astype(np.float64), Z["p", "J"]["uP"].astype(np.float64)
        # exploratory, beyond §3.1: what P reads on J before birth, and which factor of a_P = silu(g) u moves
        W_ = Z["b", "J"]["a_mean_abs"].shape[1]
        mass = lambda z_, mk: float(z_["top_A"][[bool(mk[int(i // W_), int(i % W_)]) for i in z_["top_idx"]]].sum() / z_["top_A"].sum()) if z_["top_A"].sum() > 0 else float("nan")
        return {"neuron": r["neuron"], "rho_a_J": ra("J", DJ), "rho_a_O": ra("O", DO), "rho_w_J": rw(DJ), "rho_w_O": rw(DO), "r_a": ratio(ra("J", DJ), ra("O", DO)), "r_w": ratio(rw(DJ), rw(DO)),
                "rho_g": float(gp.mean() / gb.mean()), "rho_u": float(up.mean() / ub.mean()), "rho_P": float(aP(Z["p", "J"]).mean() / aP(Z["b", "J"]).mean()), "share_pre": len(DJ & Dpre) / M,
                "pre_J_reads_O": len(Dpre & DO) / M, "pre_J_in_O_or_J": len(Dpre & (DO | DJ)) / M, "s_birth": len(DJ & DO) / M,
                "g_pos_pre": float((sg * gp > 0).mean()), "g_pos_birth": float((sg * gb > 0).mean()),
                "rho_silu_g": float(silu(sg * gp).mean() / silu(sg * gb).mean()), "rho_abs_u": float(np.abs(up).mean() / np.abs(ub).mean()),
                "hub_mass_J_birth": mass(Z["b", "J"], masks[b]), "hub_mass_O_birth": mass(Z["b", "O"], masks[b]), "tercile": r["tercile"]}
    for tag, rr in (("primary", liveP), ("fresh", liveF)):
        pa = [part_a(byP.get(r["job"]) or byF[r["job"]], r) for r in rr]
        out[f"part_a {tag}"] = {k: boot(pa, med(k)) for k in ("rho_a_O", "rho_w_O", "r_a", "r_w", "rho_g", "rho_u", "rho_P", "share_pre")}
        out[f"explore {tag}"] = {k: boot(pa, med(k)) for k in ("pre_J_reads_O", "pre_J_in_O_or_J", "s_birth", "g_pos_pre", "g_pos_birth", "rho_silu_g", "rho_abs_u", "hub_mass_J_birth", "hub_mass_O_birth")}
        out[f"explore {tag} by tercile"] = {t: {k: float(np.nanmedian([x[k] for x in pa if x["tercile"] == t])) for k in ("r_a", "r_w", "rho_P", "pre_J_reads_O", "hub_mass_J_birth")} for t in (0, 1, 2) if any(x["tercile"] == t for x in pa)}
        out[f"explore {tag} rows"] = [{k: v for k, v in x.items()} for x in pa]
    # ---- print, beside the verdict
    def f(b): return f"{b['value']:.4f} [{b['lo']:.4f}, {b['hi']:.4f}]" if isinstance(b, dict) and "lo" in b else (f"{b:.4f}" if isinstance(b, float) else str(b))
    print("RECOUNT (seed 1) vs VERDICT (seed 0)")
    print("exclusion per load:", {s: (e["n_in_B"], e["n_flags"], e["n_members"], e["members_equal"], e["k"] == e["count_file"]) for s, e in excl.items()})
    print("counts:", out["count"], "| verdict:", {k: V["count"][k] for k in ("primary_live_at_birth", "primary_live_at_T15", "fresh_live_at_birth", "primary_live_at_birth_by_load")} if V else "")
    g = V["gates"] if V else {}
    for tag in ("primary", "fresh"):
        print(f"positive control {tag}: own {out[f'positive_control {tag}']['own']:.4f} random {out[f'positive_control {tag}']['random']:.4f}", "| verdict", f"{g[f'positive_control {tag}']['value']:.4f} / {g[f'positive_control {tag}']['failing_input']['value']:.4f}" if V else "")
        print(f"cancel share {tag}: {out[f'cancel_share {tag}']:.4f}", "| verdict", f"{g[f'cancel_share {tag}']['value']:.4f}" if V else "")
    print("null birth:", f(nb), "p95", f"{nb['p95']:.4f}", "| verdict", f(V["reported"]["nulls"]["birth"]) + f" p95 {V['reported']['nulls']['birth']['p95']:.4f}" if V else "")
    print("null T15:", f(n15), "p95", f"{n15['p95']:.4f}", "| verdict", f(V["reported"]["nulls"]["T15"]) + f" p95 {V['reported']['nulls']['T15']['p95']:.4f}" if V else "")
    print("ceiling birth median:", f"{out['ceilings']['birth_primary_median']:.4f}", f"({out['ceilings']['birth_primary_reads']})", "T15:", f"{out['ceilings']['T15_median']:.4f}", f"({out['ceilings']['T15_reads']})", "| verdict", f"{g['room_c']['ceiling_median']:.4f} ({g['room_c']['n_ceiling_reads']}) {g['room_c15']['ceiling_median']:.4f} ({g['room_c15']['n_ceiling_reads']})" if V else "")
    print("room-c:", f"{out['room_c']['room']:.4f}", "shuffled", f"{out['room_c']['shuffled']:.4f}", "| verdict", f"{g['room_c']['value']:.4f} / {g['room_c']['failing_input']['value']:.4f}" if V else "")
    print("room-c15:", f"{out['room_c15']['room']:.4f}", "shuffled", f"{out['room_c15']['shuffled']:.4f}", "| verdict", f"{g['room_c15']['value']:.4f} / {g['room_c15']['failing_input']['value']:.4f}" if V else "")
    R = V["rules"] if V else {}
    for k in ("birth_primary", "T15_primary", "birth_fresh"):
        print(f"I' {k}:", f(out["I_prime"][k]), "| verdict", f(V["reported"]["I_prime"][k]) if V else "")
    print("R1c:", out["R1c"], "| verdict", R["R1c"]["verdict"] if V else "")
    print("R1c15:", out["R1c15"], "| verdict", R["R1c15"]["verdict"] if V else "")
    print("M1:", f(out["M1"]), "| verdict", (f(R["M1"]) if "lo" in R["M1"] else R["M1"]["verdict"]) if V else "")
    print("M2:", out["M2"], "| verdict", R["M2"].get("difference"), R["M2"].get("overlap") if V else "")
    print("R2c:", f(out["R2c"]["cross_minus_foreign"]), f(out["R2c"]["cross_minus_rj"]), "| verdict", (f(R["R2c"]["cross_minus_foreign"]) + " " + f(R["R2c"]["cross_minus_rj"])) if V and "cross_minus_foreign" in R["R2c"] else "")
    print("R3c:", f(out["R3c"]), f"(cases {out['R3c']['n_cases']}, ceil {out['R3c']['n_ceil']})", "| verdict", f(R["R3c"]) if V and "lo" in R["R3c"] else "")
    print("S1 fresh s':", f(out["S1"]), "null p95", f"{sb['p95']:.4f}", "| verdict", (f(R["S1"]["s"]) + f" p95 {R['S1']['null_s']['p95']:.4f}") if V and "s" in R["S1"] else "")
    print("S3 primary s':", f(out["S3"]), "| verdict", f(R["S3"]["s"]) if V and "s" in R["S3"] else "")
    for tag in ("primary", "fresh"):
        pa = out[f"part_a {tag}"]
        print(f"gate L {tag}: rho_a(O*) {f(pa['rho_a_O'])} rho_w(O*) {f(pa['rho_w_O'])} rho_P {f(pa['rho_P'])}", "| verdict", json.dumps({k: round(v, 4) for k, v in g[f'gate_L {tag}']['value'].items()}) + f" rho_P {g[f'gate_L {tag}']['failing_input']['value']:.4f}" if V else "")
        ex = out[f"explore {tag}"]
        print(f"explore {tag}: pre-birth D(J) in D_b(O*) {f(ex['pre_J_reads_O'])}; in D_b(O*) or D_b(J) {f(ex['pre_J_in_O_or_J'])}; s at birth {f(ex['s_birth'])}; share of J contexts with g>0 pre {f(ex['g_pos_pre'])} birth {f(ex['g_pos_birth'])}; rho silu(g) {f(ex['rho_silu_g'])} rho |u| {f(ex['rho_abs_u'])}; hub mass of top-200 A: J {f(ex['hub_mass_J_birth'])} O {f(ex['hub_mass_O_birth'])}")
        print(f"explore {tag} by tercile:", json.dumps({t: {k: round(v, 3) for k, v in d.items()} for t, d in out[f'explore {tag} by tercile'].items()}))
        print(f"L1 {tag}: r_a {f(pa['r_a'])} r_w {f(pa['r_w'])} rho_g {f(pa['rho_g'])} rho_u {f(pa['rho_u'])} share_pre {f(pa['share_pre'])}", "| verdict", (f"r_a {f(R[f'L1 {tag}']['medians']['r_a'])} r_w {f(R[f'L1 {tag}']['medians']['r_w'])} -> {R[f'L1 {tag}']['verdict']}") if V and "medians" in R[f"L1 {tag}"] else "")
    json.dump({k: v for k, v in out.items()}, open(run.parent / "recount_fable.json", "w"), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))


if __name__ == "__main__":
    main()
