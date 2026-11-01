"""REUSE amendment 2 review: independent recomputation of verdict2's rules from falls/*.npz (SPEC2 §6.5, "Fable reviews"). Read-only. Shares no
code with verdict2.py; reuses only second_review.falls (the fall reader the second review wrote) and boot. Bootstraps under seed 1 (verdict2: 0).

    python3 studies/reuse/scripts/review/fable_indep2.py            # from the worktree root; prints each rule's value and compares with verdict2.json

Point estimates must agree with verdict2.json to 1e-6, verdicts must agree; intervals differ by seed and are shown. Exit 1 on any disagreement.
"""
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import second_review as SR  # noqa: E402

A2 = SR.ROOT / "results/amend2/1"
BIRTH = {6: "t06", 7: "t07", 8: "t08", 9: "t09", 10: "t10", 11: "t11", 12: "t12", 13: "t13"}
SEED, M = 1, 50
ROOM_LINE = 0.200


def arm_after(z, name):
    names = [str(a) for a in z["arm"]]
    return z["a_after"][names.index(name)].astype(np.float64)


def mean_fall(b, a):
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean())


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, 0.5)])


def wpct(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(c, q), v.size - 1)])


def main():
    items = json.loads((SR.ROOT / "inputs/primary_items.json").read_text())
    V2 = json.loads((SR.ROOT / "results/amend2/verdict2.json").read_text())
    label = {j["job"]: j["label"] for j in items["jobs"]}
    birth = {j["job"]: int(j["birth"]) for j in items["jobs"]}
    ter_of = {j["job"]: int(j["tercile"]) for j in items["jobs"]}
    split_of = {j["job"]: f"{j['pole']}__c{j['ceiling']['c']}" for j in items["jobs"]}

    # ---- primary bank: I at birth and T_15, cross falls, live sets, own ceilings at birth (second_review.falls, unchanged code)
    prim = {}
    for t, d in SR.LOADS.items():
        m = json.loads((SR.P / d / "metrics.json").read_text())
        for jid, v in m["jobs"].items():
            prim[(jid, t)] = SR.falls(np.load(SR.P / d / v["falls_path"]))
    ceil_b = {}
    for t, d in SR.LOADS.items():
        if t == 15:
            continue
        m = json.loads((SR.P / d / "metrics.json").read_text())
        for name, v in m["ceiling"].items():
            ceil_b[(name, t)] = SR.falls(np.load(SR.P / d / v["side2"]["falls_path"]))
    live_b = {j for j in birth if not ((prim[(j, birth[j])]["own"] < 2 * abs(prim[(j, birth[j])]["random"])) or prim[(j, birth[j])]["n_pos"] < 3)}
    live_t = {j for j in birth if not ((prim[(j, 15)]["own"] < 2 * abs(prim[(j, 15)]["random"])) or prim[(j, 15)]["n_pos"] < 3)}
    both = sorted(live_b & live_t)
    n_live_by_load = collections.Counter(BIRTH[birth[j]] for j in live_b)
    assert len(live_b) == 148 and len(both) == 147 and len(ceil_b) == 138

    # ---- amend2 bank
    rj, pl, plsh, ceil15 = {}, {}, {}, {}
    for d in list(BIRTH.values()) + ["t15"]:
        m = json.loads((A2 / d / "metrics.json").read_text())
        assert m["status"] == "done" and m["stage"] == "amend2", d
        for jid, v in m["jobs"].items():
            z = np.load(A2 / d / v["falls_path"])
            rj[(jid, d)] = mean_fall(z["a_before"].astype(np.float64), arm_after(z, f"rj_direct_m{M}"))
        for unit, v in m["planted"].items():
            z = np.load(A2 / d / "falls" / f"{unit}__planted.npz")
            b = z["a_before"].astype(np.float64)
            pl[(unit, d)] = mean_fall(b, arm_after(z, f"cross_direct_m{M}")) / mean_fall(b, arm_after(z, f"own_direct_m{M}"))
            zs = np.load(A2 / d / "falls" / f"{unit}__planted_shuffled.npz")
            bs = zs["a_before"].astype(np.float64)
            plsh[(unit, d)] = mean_fall(bs, arm_after(zs, f"cross_direct_m{M}")) / mean_fall(bs, arm_after(zs, f"own_direct_m{M}"))
        for name, v in m["ceiling"].items():
            assert d == "t15"
            z = np.load(A2 / d / v["side2"]["falls_path"])
            b = z["a_before"].astype(np.float64)
            ceil15[name] = mean_fall(b, arm_after(z, f"cross_direct_m{M}")) / mean_fall(b, arm_after(z, f"own_direct_m{M}"))
    setting = json.loads((SR.ROOT / "inputs/setting_items.json").read_text())
    pter = {p["unit"]: int(p["tercile"]) for p in setting["planted"]}
    assert len({u for u, _ in pl}) == 56 and len(ceil15) == 129

    # ---- B1: planted reference at birth. Weights: within a tercile each load carries that load's live-job count; each tercile one third.
    # SPEC §6 / SPEC2 B1 convention (as the T_15 reference): within a tercile a weighted median over (pair, load) with the load's live-job count as
    # weight; the point is the tercile-count-weighted sum of the three tercile medians; the 95th percentile is pooled, each tercile weighted by its
    # job count and each pair within a tercile equally.
    w_ter = {t: sum(ter_of[j] == t for j in birth) / len(birth) for t in (0, 1, 2)}
    by_ter = {t: sorted(u for u in pter if pter[u] == t) for t in (0, 1, 2)}

    def tercile_values(units, table):
        v, w = [], []
        for u in units:
            for d in BIRTH.values():
                x = table[(u, d)]
                if np.isfinite(x):
                    v.append(x)
                    w.append(float(n_live_by_load[d]))
        return np.array(v), np.array(w)

    def planted_point(units_by_ter, table):
        point, pv, pw = 0.0, [], []
        for t in (0, 1, 2):
            v, w = tercile_values(units_by_ter[t], table)
            point += w_ter[t] * wmedian(v, w)
            pv.append(v)
            pw.append(w_ter[t] / len(units_by_ter[t]) * w)
        return point, np.concatenate(pv), np.concatenate(pw)
    pb_med, v, w = planted_point(by_ter, pl)
    pb_p95 = wpct(v, w, 0.95)
    rng = np.random.default_rng(SEED)
    draws = np.empty(SR.N_BOOT)
    for i in range(SR.N_BOOT):
        res = {t: [by_ter[t][k] for k in rng.integers(0, len(by_ter[t]), len(by_ter[t]))] for t in (0, 1, 2)}
        draws[i] = planted_point(res, pl)[0]
    pb_lo, pb_hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    _, vs, ws = planted_point(by_ter, plsh)
    sh_p95 = wpct(vs, ws, 0.95)
    ceil_b_med = float(np.median([f["I"] for f in ceil_b.values()]))
    room_b, room_b_sh = ceil_b_med - pb_p95, ceil_b_med - sh_p95

    # ---- R1b
    R1 = SR.boot([{"neuron": SR.neuron_of(j), "I": prim[(j, birth[j])]["I"]} for j in live_b], SR.med("I"), seed=SEED)
    overlap = R1["lo"] <= pb_hi and pb_lo <= R1["hi"]
    r1b = ("cannot separate at birth" if room_b < ROOM_LINE else "refuted (overlap)" if overlap else "not refuted: real I higher" if R1["lo"] > pb_hi else "real I lower")

    # ---- R2b: cross (primary) − R_J (amend2) at birth over live jobs
    rows = [{"neuron": SR.neuron_of(j), "d": prim[(j, birth[j])]["cross"] - rj[(j, BIRTH[birth[j]])], "rj": rj[(j, BIRTH[birth[j]])]} for j in live_b]
    R2b = SR.boot(rows, SR.med("d"), seed=SEED)
    rj_med = float(np.median([r["rj"] for r in rows]))
    own_med = float(np.median([prim[(j, birth[j])]["own"] for j in birth]))
    pc_rj_fails = float(np.median([rj[(j, BIRTH[birth[j]])] for j in birth])) < 0.25

    # ---- R3b: joint bootstrap over the union of neurons
    jd = [{"neuron": SR.neuron_of(j), "d": prim[(j, 15)]["I"] - prim[(j, birth[j])]["I"]} for j in both]
    cd = [{"neuron": SR.neuron_of(name), "d": ceil15[name] - f["I"]} for (name, t), f in ceil_b.items() if np.isfinite(f["I"]) and np.isfinite(ceil15[name])]
    byj, byc = collections.defaultdict(list), collections.defaultdict(list)
    for r in jd:
        byj[r["neuron"]].append(r["d"])
    for r in cd:
        byc[r["neuron"]].append(r["d"])
    keys = sorted(set(byj) | set(byc))
    stat = lambda ks: float(np.median([x for k in ks for x in byj.get(k, [])]) - np.median([x for k in ks for x in byc.get(k, [])]))
    point = stat(keys)
    rng = np.random.default_rng(SEED)
    dr = np.array([stat([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(SR.N_BOOT)])
    dr = dr[np.isfinite(dr)]
    R3b = {"value": point, "lo": float(np.percentile(dr, 2.5)), "hi": float(np.percentile(dr, 97.5))}
    r3b = "reuse grows beyond" if R3b["lo"] > 0 else "generic" if R3b["lo"] <= 0 <= R3b["hi"] else "same-job rise larger"
    ceil_rise = SR.boot([{"neuron": r["neuron"], "d": r["d"]} for r in cd], SR.med("d"), seed=SEED)

    # ---- compare with verdict2.json
    g, R = V2["gates"], V2["rules"]
    pbv = V2["reported"]["planted_birth"]
    rows_cmp = [("planted birth median", pbv["value"], pb_med), ("planted birth p95", pbv["p95"], pb_p95), ("room-b", g["room_b"]["value"], room_b),
                ("room-b shuffled", g["room_b"]["failing_input"]["value"], room_b_sh), ("R2b", R["R2b"]["value"], R2b["value"]), ("R3b", R["R3b"]["value"], R3b["value"]),
                ("ceiling rise", V2["reported"]["B3"]["ceiling_rise"]["value"], ceil_rise["value"]), ("R_J fall median (live, birth)", V2["reported"]["B2"]["rj_fall_birth_live"]["value"], rj_med)]
    bad = []
    print(f"{'quantity':32s} {'verdict2':>10s} {'indep':>10s} {'diff':>9s}")
    for name, theirs, mine in rows_cmp:
        d = abs(float(theirs) - float(mine))
        print(f"{name:32s} {float(theirs):10.4f} {float(mine):10.4f} {d:9.2e} {'' if d <= 1e-6 else ' <-- differs'}")
        if d > 1e-6:
            bad.append(name)
    print(f"\nintervals (seed {SEED} vs 0): planted birth [{pb_lo:.3f}, {pb_hi:.3f}] vs [{pbv['lo']:.3f}, {pbv['hi']:.3f}]; R2b [{R2b['lo']:.3f}, {R2b['hi']:.3f}] vs "
          f"[{R['R2b']['lo']:.3f}, {R['R2b']['hi']:.3f}]; R3b [{R3b['lo']:.3f}, {R3b['hi']:.3f}] vs [{R['R3b']['lo']:.3f}, {R['R3b']['hi']:.3f}]")
    mine_v = {"R1b": r1b, "R2b": "specific beyond activity" if R2b["lo"] > 0 else "not specific beyond activity", "R3b": r3b,
              "room_b": "pass" if room_b >= ROOM_LINE and room_b_sh < ROOM_LINE else "FAIL", "positive_control_rj": "pass" if own_med >= 0.25 and pc_rj_fails else "FAIL"}
    theirs_v = {"R1b": R["R1b"]["verdict"], "R2b": R["R2b"]["verdict"], "R3b": R["R3b"]["verdict"], "room_b": "pass" if g["room_b"]["pass"] else "FAIL",
                "positive_control_rj": "pass" if g["positive_control_rj"]["pass"] else "FAIL"}
    print("\nverdicts (independent -> verdict2):")
    for k in mine_v:
        ok = theirs_v[k].lower().startswith(mine_v[k].split(" (")[0].lower().split(":")[0][:12])
        print(f"  {k:20s} {mine_v[k]:34s} -> {theirs_v[k]}{'' if ok else '   <-- DISAGREES'}")
        if not ok:
            bad.append(f"verdict {k}")
    print(f"\nR1 at birth (seed {SEED}) {R1['value']:.3f} [{R1['lo']:.3f}, {R1['hi']:.3f}]; own ceilings at birth median {ceil_b_med:.3f}; own fall median at birth {own_med:.3f}")
    if bad:
        print("INDEP2_DISAGREES:", bad)
        sys.exit(1)
    print("INDEP2_OK: point estimates equal to 1e-6, every verdict agrees under seed", SEED)


if __name__ == "__main__":
    main()
