"""SPEC B review: coordinator's recount of R1h, R2h, R5h, room and the positive control from the heads bank's falls/*.npz, sharing no code with
verdict_heads.py beyond second_review.boot. Bootstraps under seed 1 (verdict_heads: 0).

    python3 studies/reuse/scripts/review/fable_heads_recount.py [--h 10] > studies/reuse/results/ab_primary/recount_fable.txt
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import second_review as SR  # noqa: E402

ROOT = SR.ROOT
BIRTH = {6: "t06", 7: "t07", 8: "t08", 9: "t09", 10: "t10", 11: "t11", 12: "t12", 13: "t13"}
SEED = 1


def after(z, name):
    names = [str(a) for a in z["arm"]]
    return z["a_after"][names.index(name)].astype(np.float64)


def mean_fall(b, a):
    pos = b > 0
    return (float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan")), int(pos.sum())


def wq(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results/ab_primary/1"))
    ap.add_argument("--h", type=int, default=10)
    a = ap.parse_args()
    run, h = pathlib.Path(a.run), a.h
    items = json.loads((ROOT / "inputs/primary_items.json").read_text())
    setting = json.loads((ROOT / "inputs/setting_items.json").read_text())
    pter = {p["unit"]: int(p["tercile"]) for p in setting["planted"]}
    V = json.loads((ROOT / "results/primary/verdict.json").read_text())
    I_mlp = {j["job"]: j["birth_load"] for j in V["jobs"] if j["birth_load"]}

    def job(d, pole, c):
        z = np.load(d / "falls" / f"{pole}__c{c}.npz")
        b = z["a_before"].astype(np.float64)
        f = {}
        for x in ("own", "cross", "random", "foreign", "active"):
            f[x], npos = mean_fall(b, after(z, f"{x}_direct_m{h}"))
        return {**f, "n_pos": npos, "I": f["cross"] / f["own"] if f["own"] != 0 else float("nan"),
                "cancelled": (not (f["own"] >= 2 * abs(f["random"]))) or npos < 3}

    B, T = {}, {}
    for j in items["jobs"]:
        d = run / BIRTH[int(j["birth"])] / "heads"
        B[j["job"]] = {**job(d, j["pole"], j["c"]), "neuron": SR.neuron_of(j["job"]), "label": j["label"], "birth": int(j["birth"]), "tercile": int(j["tercile"]),
                       "split": f"{j['pole']}__c{j['ceiling']['c']}"}
        T[j["job"]] = job(run / "t15" / "heads", j["pole"], j["c"])
    live = [B[j] for j in B if not B[j]["cancelled"]]
    n_live_by_load = collections.Counter(BIRTH[r["birth"]] for r in live)
    print(f"jobs 150, live at birth {len(live)}, live at T_15 {sum(not T[j]['cancelled'] for j in T)}, cancelled at birth {150 - len(live)}")

    # own ceilings at birth (one read per split per birth load it appears at), and T_15 reads of the 129 splits
    ceil_b = {}
    for j in items["jobs"]:
        d = run / BIRTH[int(j["birth"])] / "heads"
        key = f"{j['pole']}__c{j['ceiling']['c']}"
        p = d / "falls" / f"{key}_ceiling_side2.npz"
        if (key, int(j["birth"])) in ceil_b or not p.exists():
            continue
        z = np.load(p)
        b = z["a_before"].astype(np.float64)
        own, _ = mean_fall(b, after(z, f"own_direct_m{h}"))
        cross, _ = mean_fall(b, after(z, f"cross_direct_m{h}"))
        ceil_b[(key, int(j["birth"]))] = {"neuron": SR.neuron_of(key), "I": cross / own if own != 0 else float("nan")}
    cb = np.array([c["I"] for c in ceil_b.values() if np.isfinite(c["I"])])
    print(f"own ceiling reads at birth {len(ceil_b)}, finite {cb.size}, median I_ceil {np.median(cb):.4f}")

    # planted at the birth loads: per (pair, load) full-side I and shuffled I
    pl, sh = {}, {}
    for s in BIRTH.values():
        d = run / s / "heads"
        for u in pter:
            z = np.load(d / "falls" / f"{u}__planted.npz")
            b = z["a_before"].astype(np.float64)
            own, _ = mean_fall(b, after(z, f"own_direct_m{h}"))
            cross, _ = mean_fall(b, after(z, f"cross_direct_m{h}"))
            pl[(u, s)] = cross / own if own != 0 else float("nan")
            zs = np.load(d / "falls" / f"{u}__planted_shuffled.npz")
            bs = zs["a_before"].astype(np.float64)
            own, _ = mean_fall(bs, after(zs, f"own_direct_m{h}"))
            cross, _ = mean_fall(bs, after(zs, f"cross_direct_m{h}"))
            sh[(u, s)] = cross / own if own != 0 else float("nan")
    w_ter = {t: sum(int(j["tercile"]) == t for j in items["jobs"]) / 150 for t in (0, 1, 2)}
    by_ter = {t: sorted(u for u in pter if pter[u] == t) for t in (0, 1, 2)}

    def planted_point(units_by_ter, table):
        point, pv, pw = 0.0, [], []
        for t in (0, 1, 2):
            v, w = [], []
            for u in units_by_ter[t]:
                for s in BIRTH.values():
                    x = table[(u, s)]
                    if np.isfinite(x):
                        v.append(x)
                        w.append(float(n_live_by_load[s]))
            v, w = np.array(v), np.array(w)
            point += w_ter[t] * wq(v, w, 0.5)
            pv.append(v)
            pw.append(w_ter[t] / len(units_by_ter[t]) * w)
        return point, np.concatenate(pv), np.concatenate(pw)
    pb, v, w = planted_point(by_ter, pl)
    p95 = wq(v, w, 0.95)
    rng = np.random.default_rng(SEED)
    draws = np.array([planted_point({t: [by_ter[t][k] for k in rng.integers(0, len(by_ter[t]), len(by_ter[t]))] for t in (0, 1, 2)}, pl)[0] for _ in range(SR.N_BOOT)])
    _, vs, ws = planted_point(by_ter, sh)
    room, room_sh = float(np.median(cb)) - p95, float(np.median(cb)) - wq(vs, ws, 0.95)
    print(f"head null at birth {pb:.4f} [{np.percentile(draws, 2.5):.4f}, {np.percentile(draws, 97.5):.4f}], p95 {p95:.4f}; room {room:.4f} (line 0.200), shuffled {room_sh:.4f}")

    R1 = SR.boot(live, SR.med("I"), seed=SEED)
    lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
    side = "overlap" if (R1["lo"] <= hi and lo <= R1["hi"]) else ("real higher" if R1["lo"] > hi else "real lower")
    print(f"R1h median I_head at birth {R1['value']:.4f} [{R1['lo']:.4f}, {R1['hi']:.4f}] on {len(live)} live, {R1['n_groups']} neurons -> {side}" + ("; room under the line: cannot separate" if room < 0.2 else ""))
    cf = SR.boot([{"neuron": r["neuron"], "d": r["cross"] - r["foreign"]} for r in live], SR.med("d"), seed=SEED)
    ca = SR.boot([{"neuron": r["neuron"], "d": r["cross"] - r["active"]} for r in live], SR.med("d"), seed=SEED)
    print(f"R2h cross - foreign {cf['value']:.4f} [{cf['lo']:.4f}, {cf['hi']:.4f}]; cross - active {ca['value']:.4f} [{ca['lo']:.4f}, {ca['hi']:.4f}] -> {'specific' if cf['lo'] > 0 and ca['lo'] > 0 else 'not specific'}")
    both = [{"neuron": r["neuron"], "d": r["I"] - I_mlp[j]["I"]} for j, r in B.items() if not r["cancelled"] and j in I_mlp and not I_mlp[j]["cancelled"]]
    R5 = SR.boot(both, SR.med("d"), seed=SEED)
    print(f"R5h paired I_head - I_MLP {R5['value']:.4f} [{R5['lo']:.4f}, {R5['hi']:.4f}] on {len(both)} -> {'heads more' if R5['lo'] > 0 else 'heads less' if R5['hi'] < 0 else 'alike'}")
    for k in ("own", "cross", "random", "foreign", "active"):
        print(f"  median {k} fall at birth over 150: {np.median([B[j][k] for j in B]):.4f}; over live: {np.median([r[k] for r in live]):.4f}")
    rel = [r["I"] for r in live if r["label"] == "related"]
    unr = [r["I"] for r in live if r["label"] == "unrelated"]
    print(f"  I_head by clusterer label (descriptive): related {np.median(rel):.3f} (n {len(rel)}), unrelated {np.median(unr):.3f} (n {len(unr)})")
    t15 = [T[j]["I"] for j in T if not T[j]["cancelled"]]
    print(f"  I_head at T_15 median {np.median(t15):.4f} over {len(t15)} live")


if __name__ == "__main__":
    main()
