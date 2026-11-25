"""Independent recount of E6a (READ_e6ac.md). Offline, NumPy. Inputs: E5's T5 bank (writes), the pairs' member lists, e6a_writes.json (to compare).
Own write rule (write / sqrt(d), median over positions), own bootstrap (seeds 0 and 1), the planted control for every statistic. Writes recount_e6a.json."""
import json, pathlib
import numpy as np

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments")
RES = MAIN / "results"
OUT = pathlib.Path(__file__).resolve().parent
NB = 2000
D = {"o7": 4096, "g4": 2560, "q4b": 2560}
PAIRS = {"o7": (RES / "e5/1/t12/e5/pairs", "set_members"), "g4": (RES / "e1b/1/g4/e1b/g4/pairs", "set_J_members"),
         "q4b": (RES / "e1b/1/q4b/e1b/q4b/pairs", "set_J_members")}
rec = json.loads((RES / "e6/e6a_writes.json").read_text())
items = {"o7": json.loads((MAIN / "inputs/e5_items.json").read_text())["models"]["o7"]["hidden"],
         **{k: json.loads((MAIN / "inputs/e1b_items.json").read_text())["models"][k]["hidden"] for k in ("g4", "q4b")}}
assert items == D, items

W, keys, err = {}, {}, {}
for mk in D:
    z = np.load(RES / f"e5/1/t5/t5/{mk}.npz")
    L = z["members_layer"].astype(int)
    re = np.abs(z["abar"].astype(np.float64))[None] * z["dnorm"].astype(np.float64)[None] * z["s"].astype(np.float64)[:, L] / z["rms"].astype(np.float64)[:, L]
    err[mk] = float(np.abs(re - z["write"]).max() / np.abs(z["write"]).max())
    W[mk] = np.median(re / np.sqrt(D[mk]), 0)
    keys[mk] = {(int(l), int(n)): i for i, (l, n) in enumerate(zip(L, z["members_neuron"]))}
pm = {}
for mk, (p, k) in PAIRS.items():
    pm[mk] = {}
    for f in sorted(p.glob("*.npz")):
        z = np.load(f)
        ms = [(int(l), int(n)) for l, n in zip(z[f"{k}_layer"], z[f"{k}_neuron"])]
        pm[mk][f.stem] = np.sort([W[mk][keys[mk][m]] for m in ms])[::-1]


def boot(a, b, sa, sb, seed):
    rng = np.random.default_rng(seed)
    pt = sa(a) / sb(b)
    d = np.array([sa(a[rng.integers(0, a.size, a.size)]) / sb(b[rng.integers(0, b.size, b.size)]) for _ in range(NB)])
    return {"value": float(pt), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n_a": int(a.size), "n_b": int(b.size)}


def read(d):
    return "write more" if d["lo"] > 1.5 else ("do not" if d["hi"] < 1.2 else "not separated")


def planted(d, v=2.0):
    c = v / d["value"]
    return {"value": v, "lo": d["lo"] * c, "hi": d["hi"] * c, "reads": read({"lo": d["lo"] * c, "hi": d["hi"] * c}),
            "smallest_point_that_reads_write_more": 1.5 * d["value"] / d["lo"], "largest_point_that_reads_do_not": 1.2 * d["value"] / d["hi"]}


top = lambda n: (lambda v: float(np.median(np.sort(v)[-n:])))
out = {"recompute_rel_err": err, "n_members": {k: int(v.size) for k, v in W.items()},
       "max_abs_vs_record_w": {k: float(np.abs(np.asarray(rec["per_member_writes"][k]["w"]) - W[k]).max()) for k in D},
       "medians": {k: float(np.median(v)) for k, v in W.items()}, "stats": {}}
o = W["o7"]
for X in ("g4", "q4b"):
    s = {}
    for seed in (0, 1):
        s[f"matched_seed{seed}"] = boot(o, W[X], np.median, top(o.size), seed)
        s[f"unmatched_seed{seed}"] = boot(o, W[X], np.median, np.median, seed)
        for k in (1, 2, 3):
            a = np.array([v[:k].sum() for v in pm["o7"].values() if len(v) >= k])
            b = np.array([v[:k].sum() for v in pm[X].values() if len(v) >= k])
            s[f"S{k}_seed{seed}"] = boot(a, b, np.median, np.median, seed)
        a = np.array([v.sum() for v in pm["o7"].values() if len(v)]); b = np.array([v.sum() for v in pm[X].values() if len(v)])
        s[f"S_all_seed{seed}"] = boot(a, b, np.median, np.median, seed)
    for name in ("matched", "S1", "S2", "S3", "S_all"):
        d = s[f"{name}_seed0"]
        s[f"{name}_reading_if_read"] = read(d)
        s[f"{name}_planted2"] = planted(d)
        r = rec["measured"]["per_member"][X]["matched"] if name == "matched" else rec["measured"]["per_pair"][X].get(name if name != "S_all" else "S_all_unmatched")
        s[f"{name}_record_minus_mine_seed0"] = [r["value"] - d["value"], r["lo"] - d["lo"], r["hi"] - d["hi"]]
    out["stats"][X] = s
json.dump(out, open(OUT / "recount_e6a.json", "w"), indent=1)
print(json.dumps(out, indent=1))
