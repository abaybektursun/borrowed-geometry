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

    # the planted null's tail and head overlaps (review F1): pooled, unweighted, over every (pair, load) read
    def topset(z, name):
        i = [str(x) for x in z["arm"]].index(name)
        return set(zip(z["set_layer"][i][:h].tolist(), z["set_neuron"][i][:h].tolist()))
    pv, ov = [], []
    for s in BIRTH.values():
        for u in pter:
            z = np.load(run / s / "heads" / "falls" / f"{u}__planted.npz")
            pv.append(pl[(u, s)])
            ov.append(len(topset(z, f"own_direct_m{h}") & topset(z, f"cross_direct_m{h}")) / h)
    pv, ov = np.array(pv), np.array(ov)
    ok = np.isfinite(pv)
    print(f"  planted (pair, load) reads {pv.size}, finite {ok.sum()}: head I median {np.median(pv[ok]):.3f}, q75 {np.percentile(pv[ok], 75):.3f}, p95 {np.percentile(pv[ok], 95):.3f}, "
          f"share >= 0.8 {np.mean(pv[ok] >= 0.8):.2f}; the two sides' top-{h} head overlap median {np.median(ov):.2f}, share >= 0.5 {np.mean(ov >= 0.5):.2f}")
    sj, used = [], collections.Counter()
    for j in items["jobs"]:
        z = np.load(run / BIRTH[int(j["birth"])] / "heads" / "falls" / f"{j['pole']}__c{j['c']}.npz")
        o, c = topset(z, f"own_direct_m{h}"), topset(z, f"cross_direct_m{h}")
        sj.append(len(o & c) / h)
        for hh in o:
            used[hh] += 1
    print(f"  real jobs at birth: top-{h} head overlap of J and O* median {np.median(sj):.2f}; distinct heads in the 150 own sets {len(used)}; the most used head appears in {max(used.values())} of 150")

    # the tail of the planted null, split by term: a planted unit is c1 silu(g1) u1 + c2 silu(g2) u2 (side 1's neuron and lambda times side 2's);
    # the coefficients are recovered per read by least squares from the banked g, u and a_before (exact to 1e-6), and the cross arm's fall on
    # each context is split into the part through term 1 and the part through term 2.
    def silu(x):
        return x / (1 + np.exp(-x))
    parts = []
    for s in BIRTH.values():
        for u in pter:
            if not (np.isfinite(pl[(u, s)]) and pl[(u, s)] >= 0.8):
                continue
            z = np.load(run / s / "heads" / "falls" / f"{u}__planted.npz")
            names = [str(x) for x in z["arm"]]
            b = z["a_before"].astype(np.float64)
            tb = silu(z["g_before"].astype(np.float64)) * z["u_before"].astype(np.float64)        # [N, 2]
            c, *_ = np.linalg.lstsq(tb, b, rcond=None)
            assert np.abs(tb @ c - b).max() <= 1e-5 * max(1.0, np.abs(b).max()), (u, s, "the two terms do not rebuild a_before")
            i = names.index(f"cross_direct_m{h}")
            ta = silu(z["g_after"][i].astype(np.float64)) * z["u_after"][i].astype(np.float64)
            pos = b > 0
            d = (tb[pos] - ta[pos]) * c / b[pos][:, None]                                          # per-context fall through each term
            parts.append((float(d[:, 0].mean()), float(d[:, 1].mean())))
    parts = np.array(parts)
    share2 = np.abs(parts[:, 1]) / (np.abs(parts[:, 0]) + np.abs(parts[:, 1]))
    print(f"  planted tail reads (I >= 0.8): {len(parts)}; cross fall through side 1's own term median {np.median(parts[:, 0]):.3f}, through lambda x side 2's term median {np.median(parts[:, 1]):.3f}; "
          f"side 2's share of the cross fall median {np.median(share2):.2f}, above 0.5 in {int((share2 > 0.5).sum())} of {len(parts)}")

    # would a foreign-pole null have room? foreign fall / own fall over live jobs against the ceiling median, with the frozen room definition
    fr = np.array([r["foreign"] / r["own"] for r in live if r["own"] != 0])
    print(f"  foreign/own over {fr.size} live jobs: median {np.median(fr):.3f}, p95 {np.percentile(fr, 95):.3f}; ceiling median {np.median(cb):.3f}; room with that null {np.median(cb) - np.percentile(fr, 95):.3f} (line 0.200)")


if __name__ == "__main__":
    main()
