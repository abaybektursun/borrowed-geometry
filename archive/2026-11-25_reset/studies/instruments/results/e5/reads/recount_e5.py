"""Independent recount of E5 (reader, branch research/inst-read5). Banks read-only by absolute path in the main worktree; NumPy only.
Own job-fall, own bootstrap (seed 0 to match the verdict, seed 1 as the second seed), own tercile-weighted median (inverted CDF per tercile).

    <harvest venv python> studies/instruments/results/e5/read/recount_e5.py  ->  recount_e5.json beside this file
"""
import json
import pathlib

import numpy as np

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments")
R5 = MAIN / "results/e5/1"
OUT = pathlib.Path(__file__).resolve().parent / "recount_e5.json"
NB = 2000
D_MODEL = {"o7": 4096, "g4": 2560, "q4b": 2560}


def jfall(b, a):
    b, a = np.asarray(b, np.float64), np.asarray(a, np.float64)
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean()) if p.any() else np.nan


def boot(x, seed, stat=np.median):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    idx = np.random.default_rng(seed).integers(0, x.size, (NB, x.size))
    d = np.array([stat(x[i]) for i in idx])
    return {"value": float(stat(x)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n": int(x.size)}


def lower_median(v):
    v = np.sort(np.asarray(v, np.float64))
    return float(v[int(np.ceil(0.5 * v.size)) - 1])       # inverted CDF: smallest value whose cumulative weight reaches 0.5


def ter_null(vals: dict, ter: dict, seed):
    """Tercile-weighted (1/3 each) inverted-CDF median of per-pair values; pairs resampled within tercile; draws returned."""
    units = sorted(u for u in vals if np.isfinite(vals[u]))
    rng = np.random.default_rng(seed)
    pt, draws = 0.0, np.zeros(NB)
    for t in (0, 1, 2):
        V = np.array([vals[u] for u in units if ter[u] == t])
        pt += lower_median(V) / 3
        idx = rng.integers(0, V.size, (NB, V.size))
        draws += np.array([lower_median(V[i]) for i in idx]) / 3
    return {"value": pt, "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "n": len(units)}, draws


def ival(d):
    return f"{d['value']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"


out = {}
# ------------------------------------------------------------------ t12: T1, T2 on E1's 56 pairs
it1 = json.loads((MAIN / "inputs/e1_items.json").read_text())
ter1 = {p["unit"]: p["tercile"] for p in it1["planted"]}
lay1 = {p["unit"]: p["layer"] for p in it1["planted"]}
m12 = json.loads((R5 / "t12/metrics.json").read_text())
F, maxdev, gates = {}, 0.0, {"heldclean": 0.0, "heldclean1": 0.0, "shift_min": 9.0, "shift_max": 0.0, "determinism": 0.0, "nonfinite_held": 0,
                              "n_held_readouts": 0, "inf_nonfinite_share": None, "free_vs_E1_max_abs_a": 0.0, "free_vs_E1_max_fall": 0.0}
members = {}
for p in it1["planted"]:
    u = p["unit"]
    z = np.load(R5 / f"t12/e5/pairs/{u}.npz")
    names = [str(x) for x in z["J_arms"]]
    b, b2, A = z["J_a_before"].astype(np.float64), z["J_a_before2"].astype(np.float64), z["J_a_after"].astype(np.float64)
    F[u] = {n: jfall(b, A[i]) for i, n in enumerate(names)}
    for n in names:
        r = m12["pairs"][u]["falls"][n]["mean"]
        if np.isfinite(r):
            maxdev = max(maxdev, abs(F[u][n] - r))
    rel = lambda n: float(np.abs(A[names.index(n)] - b2).max() / np.abs(b2).max())
    gates["heldclean"] = max(gates["heldclean"], rel("heldclean"))
    gates["heldclean1"] = max(gates["heldclean1"], rel("heldclean1"))
    gates["shift_min"], gates["shift_max"] = min(gates["shift_min"], rel("heldclean_shift")), max(gates["shift_max"], rel("heldclean_shift"))
    gates["determinism"] = max(gates["determinism"], float(np.abs(b2 - b).max()))
    for n in names:
        if n.startswith(("held__", "held1__", "heldclean")) and n != "heldclean_inf":
            gates["n_held_readouts"] += 1
            gates["nonfinite_held"] += int(not np.isfinite(A[names.index(n)]).all())
    if "heldclean_inf" in names:
        gates["inf_nonfinite_share"] = float((~np.isfinite(A[names.index("heldclean_inf")])).mean())
    e1 = np.load(MAIN / f"results/e1/1/t15/e1/pairs/{u}.npz")
    en = [str(x) for x in e1["J_arms"]]
    assert np.array_equal(e1["J_tok"], z["J_tok"]), u
    for x in ("own_u", "cross_u", "own_e", "cross_e"):
        a_e1 = e1["J_a_after"][en.index(f"{x}__mean")].astype(np.float64)
        gates["free_vs_E1_max_abs_a"] = max(gates["free_vs_E1_max_abs_a"], float(np.abs(a_e1 - A[names.index(f"free__{x}")]).max()))
        gates["free_vs_E1_max_fall"] = max(gates["free_vs_E1_max_fall"], abs(jfall(e1["J_a_before"], a_e1) - F[u][f"free__{x}"]))
    members[u] = int(len(z["set_members_layer"]))
out["t12_falls_npz_vs_metrics_max_abs"] = maxdev
out["t12_gates_recount"] = gates

units = sorted(F)
col = lambda arm: np.array([F[u][arm] for u in units])
T = {}
for seed in (0, 1):
    T[seed] = {f"{c}__{x}": boot(col(f"{c}__{x}"), seed) for c in ("free", "held", "held1", "marked") for x in ("own_u", "cross_u", "own_e", "cross_e")}
    for c in ("held", "held1", "marked"):
        for x in ("cross_u", "own_u"):
            T[seed][f"free_minus_{c}__{x}"] = boot(col(f"free__{x}") - col(f"{c}__{x}"), seed)
    # the ratio cross/own per condition: ratio of medians, median of per-pair ratios, tercile-weighted median of per-pair ratios
    for c in ("free", "held", "held1", "marked"):
        r = col(f"{c}__cross_u") / col(f"{c}__own_u")
        T[seed][f"ratio_permedian_{c}"] = boot(r, seed)
        T[seed][f"ratio_ternull_{c}"] = ter_null(dict(zip(units, r)), ter1, seed)[0]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(units), (NB, len(units)))
        cr, ow = col(f"{c}__cross_u"), col(f"{c}__own_u")
        d = np.array([np.median(cr[i]) / np.median(ow[i]) for i in idx])
        T[seed][f"ratio_of_medians_{c}"] = {"value": float(np.median(cr) / np.median(ow)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    # the cross fall the hold would leave if it only scaled every fall by the own set's factor (global attenuation), per pair
    for c in ("held", "held1", "marked"):
        expect = col("free__cross_u") * col(f"{c}__own_u") / col("free__own_u")
        T[seed][f"specific_{c}"] = boot(expect - col(f"{c}__cross_u"), seed)
        T[seed][f"attenuation_own_{c}"] = boot(col(f"{c}__own_u") / col("free__own_u"), seed)
out["t12_seed0"], out["t12_seed1"] = T[0], T[1]
# by depth and by members
dep = {}
for L in sorted(set(lay1.values())):
    us = [i for i, u in enumerate(units) if lay1[u] == L]
    dep[str(L)] = {arm: float(np.median(col(arm)[us])) for arm in ("free__cross_u", "held__cross_u", "held1__cross_u", "marked__cross_u", "free__own_u", "held__own_u", "marked__own_u")}
    dep[str(L)]["n"] = len(us)
for name, sel in (("with_members", lambda u: members[u] > 0), ("member_free", lambda u: members[u] == 0)):
    us = [i for i, u in enumerate(units) if sel(u)]
    dep[name] = {arm: float(np.median(col(arm)[us])) for arm in ("free__cross_u", "held__cross_u", "held1__cross_u", "marked__cross_u")}
    dep[name]["n"] = len(us)
out["t12_by_layer_and_members"] = dep
out["t12_three_pairs"] = {u: {arm: round(F[u][arm], 4) for arm in ("free__cross_u", "held__cross_u", "held1__cross_u", "marked__cross_u", "free__own_u", "held__own_u",
                                                                     "marked__own_u")} for u in ("PL15_00", "PL26_03", "PL05_07") if u in F}
out["t12_three_pairs_metrics"] = {u: {arm: round(m12["pairs"][u]["falls"][arm]["mean"], 4) for arm in out["t12_three_pairs"][u]} for u in out["t12_three_pairs"]}

# the samples' banked rms at the marked token (clean, ablated before the hold) at the target layer
S = [json.loads(l) for l in (R5 / "t12/samples/e5.jsonl").read_text().split("\n") if l.strip()]
rr = {}
for x in S:
    if x["test"] != "T1":
        continue
    L = str(x["layer"])
    q = [c["held_rms_clean_ablated"][L]["g"][1] / c["held_rms_clean_ablated"][L]["g"][0] for c in x["contexts"]]
    f = [c["fall_free"] for c in x["contexts"]]
    rr.setdefault(f"{x['condition']}__{x['set']}", []).append({"pair": x["pair"], "ablated_over_clean_rms_g_target_layer_median": float(np.median(q)),
                                                             "range": [float(min(q)), float(max(q))], "free_fall_mean": float(np.mean(f)),
                                                             "test_fall": x["job_fall"]})
out["t12_samples_rms_ratio"] = rr

# ------------------------------------------------------------------ T4 and E1's N
it5 = json.loads((MAIN / "inputs/e5_items.json").read_text())
P4 = it5["models"]["o7"]["planted"]
ter4 = {p["unit"]: p["tercile"] for p in P4}
m4 = json.loads((R5 / "t4/metrics.json").read_text())


def side_ratio(path, s="J"):
    z = np.load(path)
    n = [str(x) for x in z[f"{s}_arms"]]
    b, A = z[f"{s}_a_before"], z[f"{s}_a_after"]
    c, o = jfall(b, A[n.index("cross_u__mean")]), jfall(b, A[n.index("own_u__mean")])
    return c, o, int(z[f"set_{s}_cross_u_in_B"].sum()), int(z["layer"])


def n_block(paths, ter, tag):
    C, O, M, Lr = {}, {}, {}, {}
    for u, pth in paths.items():
        C[u], O[u], M[u], Lr[u] = side_ratio(pth)
    I = {u: C[u] / O[u] if O[u] != 0 else np.nan for u in C}
    res = {}
    draws = {}
    for seed in (0, 1):
        res[f"N_seed{seed}"], draws[seed] = ter_null(I, ter, seed)
    res["plain_median_ratio"] = boot(np.array(list(I.values())), 1)
    res["cross_fall_median"], res["own_fall_median"] = float(np.median(list(C.values()))), float(np.median(list(O.values())))
    res["ratio_of_median_falls"] = res["cross_fall_median"] / res["own_fall_median"]
    res["by_tercile_median_ratio"] = {t: float(np.median([I[u] for u in I if ter[u] == t])) for t in (0, 1, 2)}
    res["by_tercile_cross"] = {t: float(np.median([C[u] for u in C if ter[u] == t])) for t in (0, 1, 2)}
    res["layers"] = sorted(set(Lr.values()))
    res["members_per_J_cross_u_set_mean"] = float(np.mean(list(M.values())))
    res["pairs_with_a_member"] = int(sum(v > 0 for v in M.values()))
    res["member_slots"] = int(sum(M.values()))
    print(tag, {k: (ival(v) if isinstance(v, dict) and "lo" in v else v) for k, v in res.items()})
    return res, draws, I


t4, d4, I4 = n_block({p["unit"]: R5 / f"t4/e1b/o7/pairs/{p['unit']}.npz" for p in P4}, ter4, "T4")
t4["lam_median"] = float(np.median([p["lam"] for p in P4]))
e1n, d1, I1 = n_block({p["unit"]: MAIN / f"results/e1/1/t15/e1/pairs/{p['unit']}.npz" for p in it1["planted"]}, ter1, "E1")
e1n["lam_median"] = float(np.median([p["lam"] for p in it1["planted"]]))
dd = d1[1] - d4[1]
out["T4"], out["E1_N"] = t4, e1n
out["E1_minus_T4_N"] = {"value": e1n["N_seed1"]["value"] - t4["N_seed1"]["value"], "lo": float(np.percentile(dd, 2.5)), "hi": float(np.percentile(dd, 97.5)),
                        "share_draws_T4_above_E1": float(np.mean(dd < 0))}
out["T4_metrics_N"] = {k: m4.get(k) for k in ("status",)}
# T4's high-background gate value
out["T4_high_background_gate_note"] = "the gate reads the share of layers whose top-1% |ā| cut is >= its line times the layer median; it defines B_t (the excluded construction and members), not the unexcluded N_T4"

# ------------------------------------------------------------------ T5
t5 = {}
for mk in ("o7", "g4", "q4b"):
    z = np.load(R5 / f"t5/t5/{mk}.npz")
    L = z["members_layer"].astype(int)
    w = np.abs(z["abar"].astype(np.float64))[None] * z["dnorm"].astype(np.float64)[None] * z["s"][:, L].astype(np.float64) / z["rms"][:, L].astype(np.float64)
    per = np.median(w, 0)
    rec = {"n": int(per.size), "max_abs_vs_banked_write": float(np.abs(w - z["write"]).max() / np.abs(z["write"]).max()),
           "median": float(np.median(per)), "p90": float(np.percentile(per, 90)), "max": float(per.max()),
           "median_over_sqrt_d": float(np.median(per) / np.sqrt(D_MODEL[mk])), "p90_over_sqrt_d": float(np.percentile(per, 90) / np.sqrt(D_MODEL[mk])),
           "raw_norm_median": float(np.median(np.median(np.abs(z["abar"])[None] * z["dnorm"][None] * z["s"][:, L], 0))),
           "layers": np.bincount(L).nonzero()[0].tolist(), "member_layer_median": float(np.median(L)),
           "rms_range_upstream": [float(np.median(z["rms"][:, 0])), float(np.median(z["rms"][:, -1]))],
           "top34_median": float(np.median(np.sort(per)[-34:])) if per.size >= 34 else None,
           "abar_check_max": float(np.abs(z["abar"] - z["abar_capture"]).max())}
    t5[mk] = rec
    t5[mk]["_per"] = per
    t5[mk]["_L"] = L
    t5[mk]["_K"] = z["members_neuron"].astype(int)
    t5[mk]["_z"] = z

# per member-slot: the write relative to the residual rms at the TARGET's layer (the reader), and the change |a - ā| from the banked draws/median
banks = {"o7": (MAIN / "results/e1/1/t15/e1/pairs", [p["unit"] for p in it1["planted"]]),
         "g4": (MAIN / "results/e1b/1/g4/e1b/g4/pairs", [p["unit"] for p in json.loads((MAIN / "inputs/e1b_items.json").read_text())["models"]["g4"]["planted"]]),
         "q4b": (MAIN / "results/e1b/1/q4b/e1b/q4b/pairs", [p["unit"] for p in json.loads((MAIN / "inputs/e1b_items.json").read_text())["models"]["q4b"]["planted"]])}
for mk, (d, us) in banks.items():
    z5 = t5[mk]["_z"]
    key = {(int(l), int(k)): j for j, (l, k) in enumerate(zip(t5[mk]["_L"], t5[mk]["_K"]))}
    at_target, at_member, change_rel, within_set, slots, pair_sum = [], [], [], [], 0, []
    for u in us:
        z = np.load(d / f"{u}.npz")
        Lt = int(z["layer"])
        lm, km, am = z["set_J_members_layer"], z["set_J_members_neuron"], z["set_J_members_abar"].astype(np.float64)
        dr, md = z["set_J_members_draws"].astype(np.float64), z["set_J_members_median"].astype(np.float64)
        inB = z["set_J_cross_u_in_B"]
        ordinary = np.abs(z["set_J_cross_u_abar"][~inB].astype(np.float64))
        ps = 0.0
        for i, (l, k) in enumerate(zip(lm, km)):
            j = key[(int(l), int(k))]
            slots += 1
            rL = z5["rms"][:, min(Lt, z5["rms"].shape[1] - 1)].astype(np.float64)
            at_target.append(float(np.median(np.abs(am[i]) * z5["dnorm"][j] * z5["s"][:, int(l)] / rL)))
            wm = float(np.median(np.abs(am[i]) * z5["dnorm"][j] * z5["s"][:, int(l)] / z5["rms"][:, int(l)]))
            at_member.append(wm)
            ps += wm
            change_rel.append(float(np.mean(np.abs(dr[:, i] - am[i])) / abs(am[i])))
            if ordinary.size:
                within_set.append(float(abs(am[i]) / np.median(ordinary)))
        if len(lm):
            pair_sum.append(ps)
    t5[mk]["slots"] = slots
    t5[mk]["write_at_member_layer_per_slot_median"] = float(np.median(at_member))
    t5[mk]["pairs_with_members"] = len(pair_sum)
    t5[mk]["per_pair_summed_member_write_median"] = float(np.median(pair_sum))
    t5[mk]["per_pair_summed_member_write_p90"] = float(np.percentile(pair_sum, 90))
    t5[mk]["write_at_target_layer_median"] = float(np.median(at_target))
    t5[mk]["write_at_target_layer_p90"] = float(np.percentile(at_target, 90))
    t5[mk]["change_over_abar_median_4draws"] = float(np.median(change_rel))
    t5[mk]["abar_over_set_ordinary_median_abar"] = {"median": float(np.median(within_set)), "p90": float(np.percentile(within_set, 90))}
    t5[mk]["change_write_median"] = t5[mk]["median"] * t5[mk]["change_over_abar_median_4draws"]
for mk in t5:
    for k in ("_per", "_L", "_K", "_z"):
        t5[mk].pop(k)
out["T5"] = t5
r = lambda k: t5["o7"][k] / t5["g4"][k]
out["T5_olmo_over_gemma"] = {"as_reported (median)": r("median"), "over_sqrt_d (||write|| / ||h||)": r("median_over_sqrt_d"), "p90": r("p90"),
                             "max": r("max"), "top34_median": t5["o7"]["median"] / t5["g4"]["top34_median"], "at_target_layer": r("write_at_target_layer_median"),
                             "raw_norm (no residual normalization)": r("raw_norm_median"), "change_write": r("change_write_median"),
                             "per_slot_at_member_layer": r("write_at_member_layer_per_slot_median"), "per_pair_summed": r("per_pair_summed_member_write_median"),
                             "within_set_abar_ratio": t5["o7"]["abar_over_set_ordinary_median_abar"]["median"] / t5["g4"]["abar_over_set_ordinary_median_abar"]["median"]}
OUT.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
for k in ("free__cross_u", "held__cross_u", "held1__cross_u", "marked__cross_u", "free__own_u", "held__own_u", "held1__own_u", "marked__own_u",
          "free_minus_held__cross_u", "free_minus_held1__cross_u", "free_minus_marked__cross_u", "free_minus_held__own_u", "free_minus_marked__own_u",
          "ratio_of_medians_free", "ratio_of_medians_held", "ratio_of_medians_marked", "ratio_permedian_free", "ratio_permedian_held",
          "ratio_ternull_free", "ratio_ternull_held", "specific_held", "specific_held1", "attenuation_own_held", "attenuation_own_marked"):
    print(f"{k:28s} s0 {ival(T[0][k])}   s1 {ival(T[1][k])}")
print("gates", gates, "npz-vs-metrics", maxdev)
print("depth", json.dumps(dep))
print("samples rms", json.dumps(rr))
print("E1-T4", out["E1_minus_T4_N"])
print("T5", json.dumps(t5, indent=0))
print("T5 ratio", out["T5_olmo_over_gemma"])
