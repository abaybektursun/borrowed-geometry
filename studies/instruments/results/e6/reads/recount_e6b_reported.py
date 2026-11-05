"""Independent reader's recount of E6b's reported quantities: the exclusion gate's counts, the high-background gate and set, the |ā| profiles
(OLMo-2 beside Olmo-3 under E1b's rule, gemma and Qwen), the background positions, and T5 (the members' write) with bootstrap intervals and a
depth-matched comparison. Run from the main worktree root:  uv run --no-project --with numpy python <this file> <out.json>"""
import json
import pathlib
import sys

import numpy as np

R = pathlib.Path("studies/instruments/results")
N_BOOT, SEED = 2000, 0
out = {}

# ---- exclusion gate, recounted from the pair npz against the run's high_background.json
hb = json.loads((R / "e6/b/1/e1b/high_background.json").read_text())
inB = {(int(l), int(k)) for l, k, _ in hb["members"]}
items = json.loads((R / "e6/b/1/items/e6b_items.json").read_text())["models"]["o2"]
n_in = {"e": 0, "u": 0}
for p in items["planted"]:
    z = np.load(R / "e6/b/1/e1b/e1b/o2/pairs" / f"{p['unit']}.npz")
    for x in z.files:
        for e in ("e", "u"):
            if x.startswith("set_") and x.endswith(f"_{e}_layer"):
                n_in[e] += sum((int(l), int(k)) in inB for l, k in zip(z[x], z[x.replace("_layer", "_neuron")]))
out["exclusion_counts"] = n_in

# ---- high-background gate and set from values.npz
def cut_ratio(ab):
    x = np.abs(np.asarray(ab, np.float64))
    k = int(round(0.01 * x.shape[1]))
    return -np.sort(-x, 1)[:, k - 1] / np.median(x, 1)

prof = {}
for name, path in {"o2": R / "e6/b/1/e1b/values.npz", "o7_e5t4": R / "e5/1/t4/values.npz", "o7_e1": R / "e1/1/t15/values.npz",
                   "g4": R / "e1b/1/g4/values.npz", "q4b": R / "e1b/1/q4b/values.npz"}.items():
    z = np.load(path)
    ab = z["abar"].astype(np.float64)
    n_up = ab.shape[0] if name != "o7_e1" else ab.shape[0]
    x = np.abs(ab)
    med = np.median(x, 1)
    r = cut_ratio(ab)
    flat = x.ravel()
    k = int(round(0.01 * flat.size))
    cut = float(-np.sort(-flat)[k - 1])
    per_layer = (x >= cut).sum(1)
    top = np.dstack(np.unravel_index(np.argsort(-flat)[:3], x.shape))[0]
    prof[name] = {"shape": list(ab.shape), "median_abs_first": float(med[0]), "median_abs_last": float(med[-1]), "rise_last_over_first": float(med[-1] / med[0]),
                  "hb_share_layers_ratio_ge_10": float(np.mean(r >= 10)), "n_layers_ge_10": int((r >= 10).sum()), "global_cut_1pct": cut,
                  "n_B_t": int((x >= cut).sum()), "B_t_last_layer": int(per_layer[-1]),
                  "top3": [[int(l), int(n), float(x[l, n])] for l, n in top], "keys": list(z.files)}
out["abar"] = prof
o2bg = np.array(items["background"]["positions"])
e5 = json.loads(pathlib.Path("studies/instruments/inputs/e5_items.json").read_text())["models"]["o7"]
o7bg = np.array(e5["background"]["positions"])
out["background_positions_o2_equal_o7_e5t4"] = bool(np.array_equal(np.sort(o2bg), np.sort(o7bg)))
out["tokens_sha256_o2_equal_o7_e5t4"] = items["tokens_sha256"] == e5.get("tokens_sha256")
out["tokens_sha256"] = {"o2": items["tokens_sha256"], "o7_e5t4": e5.get("tokens_sha256")}

# ---- T5: per-member write (median over the 200 positions), median over members; bootstrap ratios over members
def per_member(path):
    z = np.load(path)
    return np.median(z["write"].astype(np.float64), 0), z["members_layer"].astype(int)

T = {"o2": R / "e6/b/1/e1b/t5/o2.npz", "o7": R / "e5/1/t5/t5/o7.npz", "g4": R / "e5/1/t5/t5/g4.npz", "q4b": R / "e5/1/t5/t5/q4b.npz"}
D = {"o2": 4096, "o7": 4096, "g4": 2560, "q4b": 2560}
W = {k: per_member(p) for k, p in T.items()}
t5 = {k: {"n": int(w.size), "median": float(np.median(w)), "p90": float(np.percentile(w, 90)), "median_over_sqrt_d": float(np.median(w) / np.sqrt(D[k])),
          "layer_range": [int(L.min()), int(L.max())], "n_at_layers_ge_26": int((L >= 26).sum())} for k, (w, L) in W.items()}

def ratio_boot(a, b, da, db):
    rng = np.random.default_rng(SEED)
    pt = (np.median(a) / np.sqrt(da)) / (np.median(b) / np.sqrt(db))
    d = [(np.median(a[rng.integers(0, a.size, a.size)]) / np.sqrt(da)) / (np.median(b[rng.integers(0, b.size, b.size)]) / np.sqrt(db)) for _ in range(N_BOOT)]
    return {"value": float(pt), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}

t5["ratio_over_sqrt_d"] = {f"{a}/{b}": ratio_boot(W[a][0], W[b][0], D[a], D[b]) for a, b in (("o2", "o7"), ("o2", "g4"), ("o2", "q4b"), ("o7", "g4"))}
w2, L2 = W["o2"]
w7, L7 = W["o7"]
m = L2 <= L7.max()
t5["o2_depth_matched_to_o7_layers"] = {"max_layer": int(L7.max()), "n": int(m.sum()), "median": float(np.median(w2[m])),
                                        "ratio_to_o7": ratio_boot(w2[m], w7, 4096, 4096)}
t5["o2_members_layers_ge_26_median"] = float(np.median(w2[L2 >= 26]))
t5["planted_2x_check_o2_vs_o2x2"] = ratio_boot(2 * w2, w2, 4096, 4096)
out["t5"] = t5
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "abar"}, indent=1))
for k, v in prof.items():
    print(k, {x: y for x, y in v.items() if x != "keys"})
