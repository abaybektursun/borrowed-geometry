"""W1 recount (task D): the prebirth arrays are present in the worktree (studies/reuse/results/generic/1/generic/t15/prebirth/, 300 files,
not committed). Per live case (free-scale cancel rule, read from recount_read.json): omega_k = |mean c_g * loadsG + mean c_u * loadsU| with
c_g = silu'(g) u, c_u = silu(g) over the J contexts' gP, uP; B_t excluded; the top 50 against D'(J); the proxy mean|a_k| s_l omega_k; the shuffled
control as the verdict defines it (next live case in item order, cyclic, with layer >= L and another neuron, its omega restricted to layers < L).
Median over live cases, bootstrap over neurons, seed 2.

    python3 studies/reuse/results/generic/read/w1_read.py
"""
import collections
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"


def top50(score, excl):
    s = score.copy()
    s[excl[: s.shape[0]]] = -np.inf
    W = s.shape[1]
    idx = np.argsort(-s.ravel(), kind="stable")[:50]
    return {(int(i // W), int(i % W)) for i in idx}


def boot(rows, key, seed=2, nb=2000):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["neuron"]].append(r[key])
    ks = sorted(g)
    rng = np.random.default_rng(seed)
    d = [np.median([x for i in rng.integers(0, len(ks), len(ks)) for x in g[ks[i]]]) for _ in range(nb)]
    return float(np.median([r[key] for r in rows])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    rc = json.loads((HERE / "recount_read.json").read_text())
    live = {r["job"] for r in rc["cases"] if not r["cancel_free"]}
    finite = {r["job"] for r in rc["cases"] if not r["cancel_free"] and np.isfinite(r["I_held"]) and np.isfinite(r["own_held"]) and np.isfinite(r["random_held"])}
    hb = json.loads((T15 / "high_background.json").read_text())
    B = np.zeros((hb["n_up"], 11008), bool)
    for l, k, _ in hb["members"]:
        B[int(l), int(k)] = True
    items = [j for j in json.loads((REPO / "studies/reuse/inputs/birth_items.json").read_text())["primary"] if j["job"] in live]
    bank = {}
    for j in items:
        z = np.load(T15 / "prebirth" / f"{j['pole']}__c{j['c']}__J.npz")
        g, u = z["gP"].astype(np.float64), z["uP"].astype(np.float64)
        sg = 1 / (1 + np.exp(-g))
        cg, cu = float(np.mean((sg + g * sg * (1 - sg)) * u)), float(np.mean(g * sg))
        om = np.abs(cg * z["loadsG"].astype(np.float64) + cu * z["loadsU"].astype(np.float64))
        D = set(zip(z["D_layer"].astype(int).tolist(), z["D_neuron"].astype(int).tolist()))
        bank[j["job"]] = {"L": j["layer"], "neuron": j["pole"].rstrip("+-"), "om": om, "D": D,
                          "prox": z["a_mean_abs"].astype(np.float64) * z["s_mean"].astype(np.float64)[:, None] * om}
    order = [j["job"] for j in items]
    rows = []
    for i, k in enumerate(order):
        b = bank[k]
        other = next((order[(i + s) % len(order)] for s in range(1, len(order)) if bank[order[(i + s) % len(order)]]["L"] >= b["L"]
                      and bank[order[(i + s) % len(order)]]["neuron"] != b["neuron"]), None)
        rows.append({"job": k, "neuron": b["neuron"], "w1": len(top50(b["om"], B) & b["D"]) / 50, "proxy": len(top50(b["prox"], B) & b["D"]) / 50,
                     "shuffled": len(top50(bank[other]["om"][: b["L"]], B) & b["D"]) / 50})
    for key in ("w1", "proxy", "shuffled"):
        v, lo, hi = boot(rows, key)
        vf, lof, hif = boot([r for r in rows if r["job"] in finite], key)
        print(f"{key}: {v:.3f} [{lo:.3f}, {hi:.3f}] over {len(rows)} live; {vf:.3f} [{lof:.3f}, {hif:.3f}] over {len(finite)} held-finite")
    w = np.array([r["w1"] for r in rows])
    print(f"W1 per case: share of cases at exactly 0.12 {np.mean(w == 0.12):.3f}; below {np.mean(w < 0.12):.3f}; above {np.mean(w > 0.12):.3f}; "
          f"median == 0.12 exactly: {float(np.median(w)) == 0.12}")


if __name__ == "__main__":
    main()
