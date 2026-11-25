"""SPEC4 §12.6 samples, opened before any rule is read: per tercile the live primary cases with the highest and the lowest I′ at birth, one fresh case
per tercile, and one pre-birth case with its ratios; each with the prompt as forwarded, the marked token, a_P before and after own′ and cross′, and
the five largest ablated drivers with their ā and their B_t flag. Reads samples/arms.jsonl, falls/*.npz and prebirth/*.npz only.

    python3 studies/reuse/scripts/review/birth_samples.py --run studies/reuse/results/birth/1 --items studies/reuse/inputs/birth_items.json
"""
import argparse
import json
import pathlib

import numpy as np

M = 50


def fall(z, arm):
    i = list(z["arm"]).index(arm)
    b, a = z["a_before"].astype(np.float64), z["a_after"][i].astype(np.float64)
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan"), int(pos.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    items = json.load(open(a.items))
    rows = {}
    for j in items["primary"] + items["fresh"]:
        s = f"t{j['birth']:02d}"
        z = np.load(run / s / "falls" / f"{j['pole']}__c{j['c']}.npz")
        own, npos = fall(z, "own_direct_m50"); cross, _ = fall(z, "cross_direct_m50"); rnd, _ = fall(z, "random_direct_m50")
        rows[j["job"]] = {"j": j, "s": s, "own": own, "cross": cross, "random": rnd, "I": cross / own if own else float("nan"), "live": own >= 2 * abs(rnd) and npos >= 3,
                          "fresh": j in items["fresh"]}
    hb = {s: {(l, k) for l, k, _ in json.load(open(run / s / "high_background.json"))["members"]} for s in {r["s"] for r in rows.values()}}

    def show(jid, why):
        r = rows[jid]; j, s = r["j"], r["s"]
        key = f"{j['pole']}__c{j['c']}"
        samp = [json.loads(x) for x in open(run / s / "samples" / "arms.jsonl") if x.strip()]
        print(f"\n== {why}: {jid} (layer {j['layer']}, tercile {j['tercile']}, born {s}, label {j['label']}, {'fresh' if r['fresh'] else 'primary'}) own′ {r['own']:.3f} cross′ {r['cross']:.3f} random′ {r['random']:.3f} I′ {r['I']:.3f} live {r['live']}")
        for arm in ("own_direct_m50", "cross_direct_m50"):
            x = next(x for x in samp if x["unit"] == key and x["arm"] == arm)
            c = x["contexts"][0]
            print(f"  {arm}: job fall {x['job_fall']['mean']:.3f} on {x['job_fall']['n_pos']} positive contexts | context tok {c['tok']} marked {c['marked_token']!r} a_P {c['a_before']:.3f} -> {c['a_after']:.3f} (fall {c['fall']:.3f})")
            print(f"    prompt: ...{c['prompt'][-160:]!r}")
            print("    five largest ablated drivers (layer, neuron, A, a, ā, in B_t):", [(t["layer"], t["neuron"], round(t["A"], 3), round(t["a"], 3), round(t["r"], 3), (t["layer"], t["neuron"]) in hb[s]) for t in c["top_ablated"]])

    for t in (0, 1, 2):
        live = [x for x in rows.values() if x["live"] and not x["fresh"] and x["j"]["tercile"] == t and np.isfinite(x["I"])]
        if live:
            show(max(live, key=lambda x: x["I"])["j"]["job"], f"tercile {t}, highest I′")
            show(min(live, key=lambda x: x["I"])["j"]["job"], f"tercile {t}, lowest I′")
        fr = [x for x in rows.values() if x["fresh"] and x["j"]["tercile"] == t]
        if fr:
            show(sorted(fr, key=lambda x: x["j"]["job"])[0]["j"]["job"], f"tercile {t}, one fresh case")
    # one pre-birth case with its ratios
    j = next(x["j"] for x in rows.values() if x["live"] and not x["fresh"])
    key, b, p = f"{j['pole']}__c{j['c']}", f"t{j['birth']:02d}", f"t{j['t_before']:02d}"
    Z = {(rd, sd): np.load(run / tt / "prebirth" / f"{key}__{sd}.npz") for rd, tt in (("birth", b), ("prebirth", p)) for sd in ("J", "O")}
    z = np.load(run / b / "falls" / f"{key}.npz"); names = list(z["arm"])
    DJ = [(int(l), int(k)) for l, k in zip(z["set_layer"][names.index("own_direct_m50")], z["set_neuron"][names.index("own_direct_m50")]) if l >= 0]
    DO = [(int(l), int(k)) for l, k in zip(z["set_layer"][names.index("cross_direct_m50")], z["set_neuron"][names.index("cross_direct_m50")]) if l >= 0]
    sg = 1.0 if j["pole"].endswith("+") else -1.0
    silu = lambda x: x / (1 + np.exp(-x))
    aP = lambda q: (sg * silu(q["gP"].astype(np.float64)) * q["uP"].astype(np.float64)).mean()
    ra = lambda sd, D: float(np.median([Z["prebirth", sd]["a_mean_abs"][l, k] / Z["birth", sd]["a_mean_abs"][l, k] for l, k in D]))
    print(f"\n== pre-birth case {j['job']} (born {b}, before {p}): a_P mean on J at birth {aP(Z['birth', 'J']):.4f}, before {aP(Z['prebirth', 'J']):.4f} (ρ_P {aP(Z['prebirth', 'J']) / aP(Z['birth', 'J']):.3f}); "
          f"ρ_a(J) {ra('J', DJ):.3f}, ρ_a(O*) {ra('O', DO):.3f}; J contexts {len(Z['birth', 'J']['tok'])}, O* contexts {len(Z['birth', 'O']['tok'])}; banks read {str(Z['birth', 'J']['read'])}/{str(Z['prebirth', 'J']['read'])} at {str(Z['birth', 'J']['t'])}/{str(Z['prebirth', 'J']['t'])}")
    print("   a_mean_abs shape", Z["birth", "J"]["a_mean_abs"].shape, "| loadsG shape", Z["birth", "J"]["loadsG"].shape, "| first driver of J", DJ[0], "activity before/at birth",
          round(float(Z["prebirth", "J"]["a_mean_abs"][DJ[0]]), 4), round(float(Z["birth", "J"]["a_mean_abs"][DJ[0]]), 4))


if __name__ == "__main__":
    main()
