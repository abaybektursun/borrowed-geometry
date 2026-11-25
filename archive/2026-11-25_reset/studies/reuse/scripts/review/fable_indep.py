"""REUSE review: independent recomputation of the primary verdict (SPEC §13.4 item 4). Read-only. Written by the coordinator (Fable 5.1), not by
the verdict's author, and sharing no code with verdict.py: every number comes from falls/*.npz directly (a_before, a_after, arm), the planted and
ceiling references from the S3 t15 npz files, the labels and births from the items. Bootstraps run under another seed (default 1).

    python3 studies/reuse/scripts/review/fable_indep.py --primary-run studies/reuse/results/primary/1 --verdict studies/reuse/results/primary/verdict.json
    python3 studies/reuse/scripts/review/fable_indep.py --primary-run studies/reuse/results/sniper/1 --dry-run-s1s2 --verdict <dry verdict.json>

Prints, per quantity: verdict.py's value, the independent value, the difference. Point estimates must agree to 1e-6; intervals differ by seed
and are shown; every categorical verdict (R1–R4, each gate) must agree, else exit 1. Also lists any gate in verdict.json without a failing-input
value (SPEC §13.4 item 4: "confirm each gate's failing-input value is present").
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

M = 50
N_BOOT = 2000
FLOOR, CANCEL_MAX, ROOM_FLOOR = 0.25, 0.40, 0.20
ID_TOL = 1e-3


def tercile(L: int) -> int:
    return 0 if L < 11 else 1 if L < 22 else 2


def parse_pole(p: str):
    L, rest = p[1:].split("N")
    return int(L), int(rest[:-1]), rest[-1]


def neuron_of(p: str) -> str:
    return p[:-1]


def mean_fall(b, a):
    b, a = np.asarray(b, np.float64), np.asarray(a, np.float64)
    pos = b > 0
    return (float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan")), int(pos.sum())


def after(z, name: str):
    names = list(z["arm"])
    assert name in names, (name, names)
    return z["a_after"][names.index(name)]


def ratio(x, y):
    return x / y if y != 0 else float("nan")


def read_job(d: pathlib.Path, pole: str, c: int, m: int = M) -> dict:
    z = np.load(d / "falls" / f"{pole}__c{c}.npz")
    b = z["a_before"].astype(np.float64)
    f = {}
    for x in ("own", "cross", "random", "foreign"):
        f[x], npos = mean_fall(b, after(z, f"{x}_direct_m{m}"))
    ident = np.abs((b - after(z, "identity")) / b)
    I = ratio(f["cross"], f["own"])
    cancelled = (not (f["own"] >= 2.0 * abs(f["random"]))) or npos < 3
    L = parse_pole(pole)[0]
    return {"pole": pole, "neuron": neuron_of(pole), "layer": L, "tercile": tercile(L), "falls": f, "n_pos": npos, "n": int(b.size), "I": I,
            "cf": f["cross"] - f["foreign"], "cancelled": cancelled, "identity_max": float(np.nanmax(ident)), "identity_n": int(ident.size)}


def read_ceiling(d: pathlib.Path, pole: str, cc: int, m: int = M) -> dict:
    z = np.load(d / "falls" / f"{pole}__c{cc}_ceiling_side2.npz")
    b = z["a_before"].astype(np.float64)
    own, _ = mean_fall(b, after(z, f"own_direct_m{m}"))
    cross, _ = mean_fall(b, after(z, f"cross_direct_m{m}"))
    ident = np.abs((b - after(z, "identity")) / b)
    L = parse_pole(pole)[0]
    return {"split": f"{pole}__c{cc}", "pole": pole, "neuron": neuron_of(pole), "layer": L, "tercile": tercile(L), "I": ratio(cross, own),
            "identity_max": float(np.nanmax(ident)), "identity_n": int(ident.size)}


def boot_neurons(rows: list, stat, seed: int, n_boot: int = N_BOOT) -> dict:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    keys = sorted(by)
    if not keys:
        return {"value": None, "lo": None, "hi": None, "n": 0, "n_neurons": 0}
    rng = np.random.default_rng(seed)
    point = stat(rows)
    dr = np.empty(n_boot)
    for i in range(n_boot):
        dr[i] = stat([r for k in rng.integers(0, len(keys), len(keys)) for r in by[keys[k]]])
    ok = dr[np.isfinite(dr)]
    return {"value": float(point), "lo": float(np.percentile(ok, 2.5)), "hi": float(np.percentile(ok, 97.5)), "n": len(rows), "n_neurons": len(keys),
            "n_nonfinite": int(n_boot - ok.size)}


def med(key):
    return lambda rs: float(np.median([r[key] for r in rs]))


# ------------------------------------------------------------------------------------------ the S3 references, from the npz files alone
def planted_reference(s3: pathlib.Path, weights: dict, seed: int, m: int = M) -> dict:
    pairs = []
    for p in sorted((s3 / "falls").glob("*__planted_draws.npz")):
        unit = p.name.split("__")[0]
        L = int(unit[2:4])
        z = np.load(p)
        b = z["a_before"].astype(np.float64)
        Is = []
        for d in range(z["j"].shape[0]):
            j = z["j"][d]
            own, _ = mean_fall(b[j], z[f"own_after_m{m}"][d][j])
            cross, _ = mean_fall(b[j], z[f"cross_after_m{m}"][d][j])
            Is.append(ratio(cross, own))
        Is = np.array(Is)
        zs = np.load(s3 / "falls" / f"{unit}__planted_shuffled.npz")
        bs = zs["a_before"].astype(np.float64)
        so, _ = mean_fall(bs, after(zs, f"own_direct_m{m}"))
        sc, _ = mean_fall(bs, after(zs, f"cross_direct_m{m}"))
        pairs.append({"unit": unit, "layer": L, "tercile": tercile(L), "I_cm": float(np.median(Is[np.isfinite(Is)])), "I_shuffled": ratio(sc, so)})
    by_ter = {t: np.array([r["I_cm"] for r in pairs if r["tercile"] == t and np.isfinite(r["I_cm"])]) for t in (0, 1, 2)}
    rng = np.random.default_rng(seed)
    point, draws = 0.0, np.zeros(N_BOOT)
    for t in (0, 1, 2):
        v = by_ter[t]
        point += weights[t] * float(np.median(v))
        draws += weights[t] * np.median(v[rng.integers(0, v.size, (N_BOOT, v.size))], axis=1)
    pv = np.concatenate([by_ter[t] for t in (0, 1, 2)])
    shuf = np.array([r["I_shuffled"] for r in pairs if np.isfinite(r["I_shuffled"])])
    ceil = [read_ceiling(s3, p.name.split("__c")[0], int(p.name.split("__c")[1].split("_")[0]), m) for p in sorted((s3 / "falls").glob("*_ceiling_side2.npz"))]
    cv = np.array([c["I"] for c in ceil if np.isfinite(c["I"])])
    cby = collections.defaultdict(list)
    for c in ceil:
        if np.isfinite(c["I"]):
            cby[c["neuron"]].append(c["I"])
    keys = sorted(cby)
    rng = np.random.default_rng(seed)
    dd = np.empty(N_BOOT)
    for i in range(N_BOOT):
        cc = np.concatenate([cby[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        dd[i] = np.median(cc) - np.percentile(rng.choice(pv, pv.size), 95)
    m_r = float(2 * dd.std(ddof=1))
    return {"pairs": pairs, "by_ter": by_ter, "planted_median": float(point), "planted_lo": float(np.percentile(draws, 2.5)), "planted_hi": float(np.percentile(draws, 97.5)),
            "planted_draws": draws, "bands": {t: (float(np.percentile(v, 5)), float(np.percentile(v, 95))) for t, v in by_ter.items()}, "p95": float(np.percentile(pv, 95)),
            "ceiling_median": float(np.median(cv)), "n_splits": int(cv.size), "room": float(np.median(cv) - np.percentile(pv, 95)), "m_r": m_r,
            "line": max(ROOM_FLOOR, m_r), "room_shuffled": float(np.median(cv) - np.percentile(shuf, 95)), "pv": pv}


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary-run", required=True)
    ap.add_argument("--verdict", required=True, help="verdict.py's verdict.json to compare against")
    ap.add_argument("--s3-run", default="studies/reuse/results/sniper/2")
    ap.add_argument("--items", default=None)
    ap.add_argument("--setting", default="studies/reuse/inputs/setting_items.json")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run-s1s2", action="store_true")
    a = ap.parse_args()
    items = json.loads(pathlib.Path(a.items or ("studies/reuse/inputs/sniper_items.json" if a.dry_run_s1s2 else "studies/reuse/inputs/primary_items.json")).read_text())
    V = json.loads(pathlib.Path(a.verdict).read_text())
    jobs = items["jobs"]
    if a.dry_run_s1s2:
        lab = {j["job"]: j["label"] for j in json.loads(pathlib.Path(a.setting).read_text())["setting_jobs"]}
        for j in jobs:
            j["label"] = lab[j["job"]]
    N = len(jobs)
    weights = {t: sum(j["tercile"] == t for j in jobs) / N for t in (0, 1, 2)}
    run = pathlib.Path(a.primary_run)
    step_dir = (lambda n: run / ("s1" if n == 15 else "s2")) if a.dry_run_s1s2 else (lambda n: run / (f"t{n:02d}" if n < 15 else "t15"))

    B, T, ceils, missing = {}, {}, {}, collections.Counter()
    for j in jobs:
        db, dt = step_dir(j["birth"]), step_dir(15)
        if (db / "falls" / f"{j['pole']}__c{j['c']}.npz").exists():
            B[j["job"]] = {**read_job(db, j["pole"], j["c"]), "label": j["label"], "birth": j["birth"], "job": j["job"]}
            key = f"{j['pole']}__c{j['ceiling']['c']}"
            if not a.dry_run_s1s2 and (db / "falls" / f"{key}_ceiling_side2.npz").exists():
                ceils[(j["birth"], key)] = read_ceiling(db, j["pole"], j["ceiling"]["c"])
        else:
            missing[j["birth"]] += 1
        if (dt / "falls" / f"{j['pole']}__c{j['c']}.npz").exists():
            T[j["job"]] = {**read_job(dt, j["pole"], j["c"]), "label": j["label"], "job": j["job"]}
    run_b = [B[j["job"]] for j in jobs if j["job"] in B]
    live_b = [r for r in run_b if not r["cancelled"]]
    both = [{"neuron": B[x]["neuron"], "d": T[x]["I"] - B[x]["I"], "Ib": B[x]["I"], "It": T[x]["I"]} for x in B if x in T and not B[x]["cancelled"] and not T[x]["cancelled"]]
    live_t = [r for r in T.values() if not r["cancelled"]]
    ref = planted_reference(pathlib.Path(a.s3_run) / "t15", weights, a.seed)

    ind = {}
    ind["count"] = {"run": len(run_b), "not_run": N - len(run_b), "cancelled_at_birth": len(run_b) - len(live_b), "live_at_birth": len(live_b), "live_at_both": len(both)}
    ind["R1"] = boot_neurons(live_b, med("I"), a.seed)
    ind["R2"] = boot_neurons(live_b, med("cf"), a.seed)
    ind["R3"] = boot_neurons(both, med("d"), a.seed)

    def r4(rs):
        x, y = [r["I"] for r in rs if r["label"] == "related"], [r["I"] for r in rs if r["label"] == "unrelated"]
        return float(np.median(x) - np.median(y)) if x and y else float("nan")
    ind["R4"] = boot_neurons(live_b, r4, a.seed)
    ind["positive_control"] = float(np.median([r["falls"]["own"] for r in run_b]))
    ind["positive_control_failing"] = float(np.median([r["falls"]["random"] for r in run_b]))
    ind["cancel_share"] = (len(run_b) - len(live_b)) / len(run_b)
    ind["identity_max"] = max([r["identity_max"] for r in list(B.values()) + list(T.values()) + list(ceils.values())])
    ind["room"], ind["room_shuffled"], ind["m_r"], ind["line"] = ref["room"], ref["room_shuffled"], ref["m_r"], ref["line"]
    ind["planted"] = (ref["planted_median"], ref["planted_lo"], ref["planted_hi"])
    ind["ceiling_setting_median"] = ref["ceiling_median"]
    ind["I_ceil_own"] = boot_neurons(list(ceils.values()), med("I"), a.seed) if ceils else None
    ind["I_T15"] = boot_neurons(live_t, med("I"), a.seed)
    ind["I_unrelated"] = boot_neurons([r for r in live_b if r["label"] == "unrelated"], med("I"), a.seed)
    ind["I_by_tercile"] = {t: boot_neurons([r for r in live_b if r["tercile"] == t], med("I"), a.seed) for t in (0, 1, 2)}
    band = ref["bands"]
    inside = lambda r: band[r["tercile"]][0] <= r["I"] <= band[r["tercile"]][1]
    f_j = float(np.mean([inside(r) for r in live_b]))
    f_c = float(np.mean([inside(c) for c in ceils.values() if np.isfinite(c["I"])])) if ceils else None
    ind["band_share"] = {"f_jobs": f_j, "f_ceil": f_c, "packed_share": (f_j - f_c) / (1 - f_c) if f_c is not None and f_c < 1 else None}
    ind["position_setting"] = (ind["R1"]["value"] - ref["planted_median"]) / (ref["ceiling_median"] - ref["planted_median"])
    if ceils:
        mc = float(np.median([c["I"] for c in ceils.values() if np.isfinite(c["I"])]))
        ind["position_own"] = (ind["R1"]["value"] - ref["planted_median"]) / (mc - ref["planted_median"])

    # verdicts, independently derived
    def side(b, lo, hi):
        if b["value"] is None:
            return "undefined"
        return "overlap" if (b["lo"] <= hi and lo <= b["hi"]) else ("higher" if b["lo"] > hi else "lower")
    vd = {"R1": side(ind["R1"], ref["planted_lo"], ref["planted_hi"]),
          "R2": "specific" if ind["R2"]["value"] is not None and ind["R2"]["lo"] > 0 else "not specific",
          "R3": "undefined" if ind["R3"]["value"] is None else "consolidation" if ind["R3"]["lo"] > 0 else "separation" if ind["R3"]["hi"] < 0 else "no change",
          "R4": "undefined" if ind["R4"]["value"] is None else "holds" if ind["R4"]["lo"] > 0 else "refuted",
          "positive_control": "pass" if ind["positive_control"] >= FLOOR and ind["positive_control_failing"] < 0.5 * ind["positive_control"] else "FAIL",
          "cancel_share": "pass" if ind["cancel_share"] < CANCEL_MAX else "FAIL",
          "room": "pass" if ind["room"] >= ind["line"] and ind["room_shuffled"] < ind["line"] else "FAIL",
          "identity": "pass" if ind["identity_max"] <= ID_TOL else "FAIL"}

    # ------------------------------------------------------------------ compare with verdict.json
    R, G, C = V["rules"], V["gates"], V["count"]
    rows = []

    def cmp(name, mine, theirs, tol=1e-6):
        d = None if mine is None or theirs is None else abs(float(mine) - float(theirs))
        rows.append((name, theirs, mine, d, (d is not None and d <= tol)))

    for k in ("run", "not_run", "cancelled_at_birth", "live_at_birth", "live_at_both"):
        cmp(f"count.{k}", ind["count"][k], C[k], 0)
    for k in ("R1", "R2", "R3", "R4"):
        cmp(f"{k}.value", ind[k]["value"], R[k]["value"])
        cmp(f"{k}.lo (seed {a.seed} vs 0)", ind[k]["lo"], R[k]["lo"], 0.05)
        cmp(f"{k}.hi (seed {a.seed} vs 0)", ind[k]["hi"], R[k]["hi"], 0.05)
    cmp("planted median", ind["planted"][0], R["R1"]["planted"]["value"])
    cmp("planted lo (seed)", ind["planted"][1], R["R1"]["planted"]["lo"], 0.02)
    cmp("planted hi (seed)", ind["planted"][2], R["R1"]["planted"]["hi"], 0.02)
    cmp("positive_control", ind["positive_control"], G["positive_control"]["value"])
    cmp("positive_control failing input", ind["positive_control_failing"], G["positive_control"]["failing_input"]["value"])
    cmp("cancel_share", ind["cancel_share"], G["cancel_share"]["value"])
    cmp("room", ind["room"], G["room"]["value"])
    cmp("room failing input", ind["room_shuffled"], G["room"]["failing_input"]["value"])
    cmp("room m_r (seed)", ind["m_r"], G["room"]["m_r"], 0.02)
    idv = max(v["value"] for k, v in G.items() if k.startswith("identity") and v["value"] is not None)
    cmp("identity max |fall|", ind["identity_max"], idv)
    rep = V["reported"]
    if ind["I_ceil_own"] and rep["I_ceil_own_birth_ceilings"].get("value") is not None:
        cmp("I_ceil own birth ceilings", ind["I_ceil_own"]["value"], rep["I_ceil_own_birth_ceilings"]["value"])
        cmp("position (own ceilings)", ind["position_own"], rep["position_own_ceilings"]["value"])
        cmp("packed share", ind["band_share"]["packed_share"], rep["band_share"]["packed_share"]["value"])
    cmp("position (setting ceilings)", ind["position_setting"], rep["position_setting_ceilings"]["value"])
    cmp("band share jobs", ind["band_share"]["f_jobs"], rep["band_share"]["f_jobs_inside"])
    cmp("I_T15 live", ind["I_T15"]["value"], rep["I_T15"]["value"])
    cmp("I unrelated", ind["I_unrelated"]["value"], rep["I_unrelated_vs_planted"]["value"])
    for t in (0, 1, 2):
        cmp(f"I tercile {t}", ind["I_by_tercile"][t]["value"], rep["I_by_tercile"][str(t)]["value"])

    print(f"{'quantity':40s} {'verdict.py':>12s} {'independent':>12s} {'diff':>10s}")
    bad = []
    for name, theirs, mine, d, ok in rows:
        f = lambda x: "null" if x is None else f"{float(x):.4f}"
        print(f"{name:40s} {f(theirs):>12s} {f(mine):>12s} {('null' if d is None else f'{d:.2e}'):>10s} {'' if ok else '  <-- differs'}")
        if not ok:
            bad.append(name)
    theirs_v = {"R1": R["R1"]["verdict"], "R2": R["R2"]["verdict"], "R3": R["R3"]["verdict"], "R4": R["R4"]["verdict"],
                "positive_control": "pass" if G["positive_control"]["ok"] else "FAIL", "cancel_share": "pass" if G["cancel_share"]["ok"] else "FAIL",
                "room": "pass" if G["room"]["ok"] else "FAIL", "identity": "pass" if all(v["ok"] for k, v in G.items() if k.startswith("identity")) else "FAIL"}
    agree = {"R1": {"overlap": "refuted", "higher": "not refuted", "lower": "lower than planted"}, "R2": {"specific": "specific", "not specific": "not specific"},
             "R3": {"consolidation": "consolidation", "separation": "separation", "no change": "no change"}, "R4": {"holds": "holds", "refuted": "refuted"}}
    print("\nverdicts (independent -> verdict.py):")
    for k, mine in vd.items():
        want = agree.get(k, {}).get(mine, mine)
        ok = theirs_v[k].startswith(want)
        print(f"  {k:18s} {mine:14s} -> {theirs_v[k]}{'' if ok else '   <-- DISAGREES'}")
        if not ok:
            bad.append(f"verdict {k}")
    print("\ngates in verdict.json without a failing-input value:", [k for k, g in G.items() if g["failing_input"]["value"] is None] or "none")
    print("loads that do not count:", [k for k, g in G.items() if k.startswith("known_number") and not g["load_counts"]] or "none")
    print("missing birth banks by checkpoint:", dict(missing) or "none")
    print("ceiling splits read at birth (independent):", len(ceils))
    if bad:
        print("INDEP_DISAGREES:", bad)
        sys.exit(1)
    print("INDEP_OK: point estimates equal to 1e-6, every verdict agrees under seed", a.seed)


if __name__ == "__main__":
    main()
