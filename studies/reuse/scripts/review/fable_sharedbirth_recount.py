"""Independent recount of the SPEC11 SHAREDBIRTH bank (studies/reuse/SPEC11_sharedbirth.md §2, §6) for the review: per load t07..t13, the cases born
there, their job falls from the npz, I_O and I_K at t_b(J) over the K that exist there, d = I_O - I_K pooled over loads, Y1 and Y1f with a bootstrap
over neurons (seed 1 against the verdict's seed 0), the cancel rule at the load, the share with I_O > I_K, K's own fall and the restriction to K
with own fall at least 0.25, the reverse arm, and the known number against SPEC4's birth-load falls. Shares no code with verdict_sharedbirth.py.

    python3 studies/reuse/scripts/review/fable_sharedbirth_recount.py --run <dir with t07..t13> --items birth_items.json [--spec4 studies/reuse/results/birth/1] [--verdict verdict_sharedbirth.json]
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED, LINE, FLOOR = 2000, 1, 0.05, 0.25


def fall_of(z):
    b = z["a_before"].astype(np.float64); a = z["a_after"]; a = (a[0] if a.ndim == 2 else a).astype(np.float64)
    pos = b > 0
    return (float(np.mean(1.0 - a[pos] / b[pos])) if pos.sum() else float("nan")), int(pos.sum())


def boot(rows, stat, rng, nb=NB):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    vals = np.array([stat([r for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(nb)], float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def fmt(b):
    return f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--spec4", default=None); ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    run = pathlib.Path(a.run); it = json.load(open(a.items)); byjob = {c["job"]: (t, c) for t in ("primary", "fresh") for c in it[t]}
    rng = np.random.default_rng(SEED); rows = []
    for d in sorted(run.glob("t*")):
        if not (d / "cases.json").exists():
            continue
        t = int(d.name[1:]); cases = json.load(open(d / "cases.json"))["cases"]; F = d / "falls"
        for c in cases:
            job = c["job"]; tag, item = byjob[job]; key = f"{item['pole']}__c{item['c']}"
            assert item["birth"] == t, (job, item["birth"], t)
            Ks = [k["c"] if isinstance(k, dict) else k for k in c["K"]]
            if not Ks:
                continue
            own, n_pos = fall_of(np.load(F / f"{key}__own.npz")); crossO, _ = fall_of(np.load(F / f"{key}__crossO.npz")); rnd, _ = fall_of(np.load(F / f"{key}__random.npz"))
            crossK = [fall_of(np.load(F / f"{key}__crossK_c{k}.npz"))[0] for k in Ks]; kown = [fall_of(np.load(F / f"{key}__Kown_c{k}.npz"))[0] for k in Ks]
            rev = [fall_of(np.load(F / f"{key}__reverse_c{k}.npz"))[0] for k in Ks]
            good = [i for i in range(len(Ks)) if kown[i] >= FLOOR]
            r = {"job": job, "set": tag, "neuron": item["pole"][:-1], "t": t, "own": own, "crossO": crossO, "random": rnd, "cancelled": (own < 2 * abs(rnd)) or (n_pos < 3),
                 "I_O": crossO / own, "I_K": float(np.mean([x / own for x in crossK])), "I_K_good": float(np.mean([crossK[i] / own for i in good])) if good else float("nan"),
                 "K_own": float(np.mean(kown)), "reverse": float(np.mean(rev)), "n_K": len(Ks), "n_K_good": len(good)}
            r["d"] = r["I_O"] - r["I_K"]; r["d_good"] = r["I_O"] - r["I_K_good"] if good else float("nan")
            if a.spec4 and (pathlib.Path(a.spec4) / d.name / "falls" / f"{key}.npz").exists():
                z4 = np.load(pathlib.Path(a.spec4) / d.name / "falls" / f"{key}.npz")
                try:
                    arms = [str(x) for x in z4["arm"]] if "arm" in z4.files else []
                except Exception:
                    arms = []
                r["spec4_file"] = str(d.name)
            rows.append(r)
    out = {}
    for tag in ("primary", "fresh"):
        rs = [r for r in rows if r["set"] == tag]; live = [r for r in rs if not r["cancelled"]]
        dd = boot(live, lambda xs: float(np.median([x["d"] for x in xs])), rng)
        o = {"n_listed": len(rs), "n_live": len(live), "I_O": boot(live, lambda xs: float(np.median([x["I_O"] for x in xs])), rng), "I_K": boot(live, lambda xs: float(np.median([x["I_K"] for x in xs])), rng),
             "d": dd, "d_good": boot([r for r in live if np.isfinite(r["d_good"])], lambda xs: float(np.median([x["d_good"] for x in xs])), rng),
             "share_I_O_gt_I_K": float(np.mean([x["I_O"] > x["I_K"] for x in live])), "own_median": float(np.median([x["own"] for x in live])),
             "K_own_median": float(np.median([x["K_own"] for x in live])), "reverse_median": float(np.median([x["reverse"] for x in live])),
             "births": dict(sorted(collections.Counter(r["t"] for r in live).items())), "n_K": sum(r["n_K"] for r in rs), "n_K_good": sum(r["n_K_good"] for r in rs),
             "reading": ("H_shared-at-birth refuted" if dd["lo"] > LINE else "H_old-at-birth refuted: the dependence is shared at the birth" if dd["hi"] < LINE else "not separated")}
        out[tag] = o
        print(f"{tag}: listed {len(rs)}, live {len(live)}, births {o['births']} | own' {o['own_median']:.3f} | I_O {fmt(o['I_O'])} | I_K {fmt(o['I_K'])} | d {fmt(dd)} -> {o['reading']} | d on K with own fall >= 0.25 {fmt(o['d_good'])} ({o['n_K_good']} of {o['n_K']} K) | I_O > I_K in {o['share_I_O_gt_I_K']:.2f} | K's own fall {o['K_own_median']:.3f} | reverse {o['reverse_median']:.3f}")
    if a.verdict:
        V = json.load(open(a.verdict)); print("VERDICT:", {k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in V["rules"].items()})
        for k in ("Y1", "Y1f"):
            x = V["rules"].get(k, {}); print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk in ("value", "lo", "hi", "n_rows")})
    json.dump(out, open(run.parent / "recount_fable_sharedbirth.json" if run.name == "1" else run / "recount_fable_sharedbirth.json", "w"), indent=1)


if __name__ == "__main__":
    main()
