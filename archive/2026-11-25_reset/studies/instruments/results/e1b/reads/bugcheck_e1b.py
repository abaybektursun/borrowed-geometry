"""BUGCHECK_e1b: is E1b's near-zero cross fall a code or construction artefact? Offline, banks read-only, no model.

    <harvest venv python> studies/instruments/results/e1b/read/bugcheck_e1b.py   # writes bugcheck_e1b.json beside this file

Per model (olmo = E1 T_15, g4, q4b), per pair, side J unless named:
  H1  layers of A and B (items), cross-set members at or above the pole's layer.
  H2  target identity: J_terms column 0 against the bank's a_A at J contexts, column 1 / lam against the bank's a_B at O contexts; terms sum = a_before;
      purity; lam = a_rank25 / b_rank25; J_cross == O_own and O_cross == J_own (no swapped labels).
  H3  identity arm |Δ| (must be 0); the same set on its own side O (the cross set's own fall).
  H5  first-order fall Σ_k (a_k(x) - ā_k) c_k(x) / a_P(x) from the banked U_a, U_c (c includes r_L), the job-fall rule (mean over a_P > 0);
      failing input: c columns permuted within the union (the own-arm correlation must collapse).
  H6  per-context |Δ| / max|a_P| (sign-free size of the cross write), single-member write measured vs first-order (indirect path live),
      B_t members in u and e sets, own/cross overlap, by tercile and at Olmo's relative depths; pairs sharing a 2,048-token chunk across sides;
      BOS as forwarded (the banked sample prompts' first token and token count).
"""
import glob
import json
import pathlib

import numpy as np

R = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results")
INP = pathlib.Path(__file__).resolve().parents[3] / "inputs"
BANK = {"olmo": R / "e1/1/t15/e1/pairs", "g4": R / "e1b/1/g4/e1b/g4/pairs", "q4b": R / "e1b/1/q4b/e1b/q4b/pairs"}
VAL = {"olmo": R / "e1/1/t15/values.npz", "g4": R / "e1b/1/g4/values.npz", "q4b": R / "e1b/1/q4b/values.npz"}
NL = {"olmo": 32, "g4": 34, "q4b": 36}


def jf(b, a):
    b, a = np.asarray(b, float), np.asarray(a, float)
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean())


def lin(z, ab, s, Ua, Uc, b, uidx):
    sl, sn = z[f"set_J_{s}_layer"].astype(int), z[f"set_J_{s}_neuron"].astype(int)
    ii = [uidx[(l, k)] for l, k in zip(sl, sn)]
    assert np.allclose(ab[sl, sn], z[f"set_J_{s}_abar"]), s
    d = ((Ua[:, ii] - ab[sl, sn]) * Uc[:, ii]).sum(1)
    p = b > 0
    return float((d[p] / b[p]).mean())


def model(mk):
    ab = np.load(VAL[mk])["abar"]
    items = None
    if mk != "olmo":
        items = {p["unit"]: p for p in json.loads((INP / "e1b_items.json").read_text())["models"][mk]["planted"]}
    rng = np.random.default_rng(0)
    rows = []
    for f in sorted(glob.glob(str(BANK[mk] / "*.npz"))):
        z = np.load(f)
        L, u = int(z["layer"]), str(z["unit"])
        nm = [str(x) for x in z["J_arms"]]
        b, aft = z["J_a_before"].astype(float), z["J_a_after"].astype(float)
        g = lambda n: aft[nm.index(n)]
        sc = np.abs(b).max()
        ul, un = z["U_layer"].astype(int), z["U_neuron"].astype(int)
        uidx = {(l, k): i for i, (l, k) in enumerate(zip(ul, un))}
        Ua, Uc = z["J_U_a"].astype(float), z["J_U_c"].astype(float)
        Uc_perm = Uc[:, rng.permutation(Uc.shape[1])]
        S = lambda x: list(zip(z[f"set_{x}_layer"].tolist(), z[f"set_{x}_neuron"].tolist()))
        nO = [str(x) for x in z["O_arms"]]
        bO, aO = z["O_a_before"].astype(float), z["O_a_after"].astype(float)
        r = {"unit": u, "L": L, "tercile": int(z["tercile"]),
             "cross_ge_L": int((z["set_J_cross_u_layer"] >= L).sum() + (z["set_J_cross_e_layer"] >= L).sum()),
             "cross_layer_median": float(np.median(z["set_J_cross_u_layer"])), "own_layer_median": float(np.median(z["set_J_own_u_layer"])),
             "label_mismatch": int((S("J_cross_u") != S("O_own_u")) + (S("O_cross_u") != S("J_own_u")) + (S("J_cross_e") != S("O_own_e")) + (S("O_cross_e") != S("J_own_e"))),
             "identity_abs": float(np.abs(g("identity") - b).max() / sc),
             "O_own_fall": jf(bO, aO[nO.index("own_u__mean")]), "O_cross_fall": jf(bO, aO[nO.index("cross_u__mean")]),
             "overlap": len(set(S("J_own_u")) & set(S("J_cross_u"))) / 50,
             "cross_u_in_B": int(z["set_J_cross_u_in_B"].sum()), "cross_e_in_B": int(z["set_J_cross_e_in_B"].sum())}
        for s in ("own_u", "cross_u", "random_u", "own_e", "cross_e"):
            r[f"{s}_meas"] = jf(b, g(f"{s}__mean"))
            r[f"{s}_lin"] = lin(z, ab, s, Ua, Uc, b, uidx)
            r[f"{s}_abs"] = float(np.mean(np.abs(g(f"{s}__mean") - b)) / sc)
        r["own_u_lin_permuted_c"] = lin(z, ab, "own_u", Ua, Uc_perm, b, uidx)
        sl, sn = int(z["set_J_single_layer"][0]), int(z["set_J_single_neuron"][0])
        i = uidx[(sl, sn)]
        r["single_meas_abs"] = float(np.mean(np.abs(g("planted_dose1") - b)) / sc)
        r["single_lin_abs"] = float(np.mean(np.abs((Ua[:, i] - ab[sl, sn]) * Uc[:, i])) / sc)
        if items is not None:
            p = items[u]
            tJ, tO = z["J_terms"].astype(float), z["O_terms"].astype(float)
            assert p["layer"] == L and p["a"] != p["b"]
            r.update({"lam_rule_err": abs(p["lam"] - p["a_rank25"] / p["b_rank25"]),
                      "terms_sum_err": float(np.max(np.abs(tJ.sum(1) - z["J_a_before"]) / np.abs(z["J_a_before"]).max())),
                      "aA_vs_bank": float(np.median(np.abs(tJ[:, 0] - np.array(p["J_a_bank"][:12])) / np.array(p["J_a_bank"][:12]))),
                      "aB_vs_bank": float(np.median(np.abs(tO[:, 1] / p["lam"] - np.array(p["O_a_bank"][:12])) / np.array(p["O_a_bank"][:12]))),
                      "purity_J": float(np.mean(tJ[:, 0] > tJ[:, 1])), "purity_O": float(np.mean(tO[:, 1] > tO[:, 0]))})
        rows.append(r)
    return rows


def summary(mk, rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    med = lambda k: float(np.median(a(k)))
    out = {"n_pairs": len(rows), "cross_members_at_or_above_L": int(a("cross_ge_L").sum()), "label_mismatches": int(a("label_mismatch").sum()),
           "identity_abs_max": float(a("identity_abs").max()), "O_own_fall_median": med("O_own_fall"), "O_cross_fall_median": med("O_cross_fall"),
           "own_cross_overlap_median": med("overlap"), "own_cross_overlap_mean": float(a("overlap").mean()),
           "cross_u_B_t_members": int(a("cross_u_in_B").sum()), "cross_e_B_t_members": int(a("cross_e_in_B").sum())}
    for s in ("own_u", "cross_u", "random_u", "own_e", "cross_e"):
        out[s] = {"measured": med(f"{s}_meas"), "first_order": med(f"{s}_lin"), "abs_change_over_max_aP": med(f"{s}_abs")}
    x, y = a("own_u_lin"), a("own_u_meas")
    rk = lambda v: np.argsort(np.argsort(v))
    keep = x < np.percentile(x, 99)
    out["own_u_first_order_vs_measured"] = {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(np.corrcoef(rk(x), rk(y))[0, 1]),
                                            "pearson_without_top_pair": float(np.corrcoef(x[keep], y[keep])[0, 1]),
                                            "top_pair": rows[int(np.argmax(x))]["unit"],
                                            "failing_input_c_permuted_pearson": float(np.corrcoef(a("own_u_lin_permuted_c"), y)[0, 1]),
                                            "failing_input_c_permuted_spearman": float(np.corrcoef(rk(a("own_u_lin_permuted_c")), rk(y))[0, 1])}
    out["cross_measured_over_first_order"] = med("cross_u_meas") / med("cross_u_lin")
    out["single_member_dose1"] = {"measured_abs": med("single_meas_abs"), "first_order_abs": med("single_lin_abs")}
    out["by_tercile"] = {}
    for t in (0, 1, 2):
        s = [r for r in rows if r["tercile"] == t]
        out["by_tercile"][t] = {"layers": [min(r["L"] for r in s), max(r["L"] for r in s)], "n": len(s),
                                "cross_u_measured": float(np.median([r["cross_u_meas"] for r in s])),
                                "cross_u_first_order": float(np.median([r["cross_u_lin"] for r in s])),
                                "N": float(np.median([r["cross_u_meas"] / r["own_u_meas"] for r in s]))}
    out["at_olmo_depths"] = {}
    for fr in (5 / 32, 15 / 32, 26 / 32):
        t = fr * NL[mk]
        s = [r for r in rows if abs(r["L"] - t) <= 2]
        out["at_olmo_depths"][f"{t:.1f}"] = {"n": len(s), "cross_u_measured": float(np.median([r["cross_u_meas"] for r in s])),
                                             "N": float(np.median([r["cross_u_meas"] / r["own_u_meas"] for r in s]))}
    if "purity_J" in rows[0]:
        out.update({"lam_rule_err_max": float(a("lam_rule_err").max()), "terms_sum_err_max": float(a("terms_sum_err").max()),
                    "aA_vs_bank_median": med("aA_vs_bank"), "aB_vs_bank_median": med("aB_vs_bank"),
                    "purity_J_median": med("purity_J"), "purity_J_min": float(a("purity_J").min()),
                    "purity_O_median": med("purity_O"), "purity_O_min": float(a("purity_O").min())})
    return out


def windows_shared():
    """Pairs with a J context and an O context in one 2,048-token harvest chunk (a shared prefix the cross set could act through)."""
    HW = 2048
    e1 = json.loads((INP / "e1_items.json").read_text())["planted"]
    e1b = json.loads((INP / "e1b_items.json").read_text())["models"]
    out = {}
    for mk, P in (("olmo", e1), ("g4", e1b["g4"]["planted"]), ("q4b", e1b["q4b"]["planted"])):
        out[mk] = int(sum(any(j // HW == o // HW for j in p["J_tok"][:12] for o in p["O_tok"][:12]) for p in P))
    return out


def bos_in_samples():
    """BOS as forwarded: the banked sample prompts (decoded packed rows) and their token counts (a full window is 256 tokens, 257 with a BOS)."""
    out = {}
    for mk, f in (("olmo", R / "e1/1/t15/samples/e1.jsonl"), ("g4", R / "e1b/1/g4/samples/e1b_g4.jsonl"), ("q4b", R / "e1b/1/q4b/samples/e1b_q4b.jsonl")):
        ctx = [c for line in f.read_text().splitlines() if line.strip() for c in json.loads(line)["contexts"]]
        out[mk] = {"contexts": len(ctx), "n_tokens_max": max(c["n_tokens"] for c in ctx),
                   "prompts_starting_with_a_special_token": sum(c["prompt"].startswith(("<|endoftext|>", "<bos>")) for c in ctx)}
    return out


def main():
    res = {mk: summary(mk, model(mk)) for mk in BANK}
    res["pairs_sharing_a_chunk_across_sides"] = windows_shared()
    res["bos_in_samples"] = bos_in_samples()
    res["script"] = "studies/instruments/results/e1b/read/bugcheck_e1b.py"
    pathlib.Path(__file__).with_name("bugcheck_e1b.json").write_text(json.dumps(res, indent=1))
    for mk in BANK:
        s = res[mk]
        print(mk, json.dumps({k: s[k] for k in ("cross_members_at_or_above_L", "label_mismatches", "identity_abs_max", "O_own_fall_median",
                                                 "own_u", "cross_u", "random_u", "cross_e", "own_u_first_order_vs_measured", "single_member_dose1",
                                                 "cross_measured_over_first_order", "own_cross_overlap_mean")}))
    print("shared chunks", res["pairs_sharing_a_chunk_across_sides"])
    print("BOS", res["bos_in_samples"])
    print("BUGCHECK_E1B_OK")


if __name__ == "__main__":
    main()
