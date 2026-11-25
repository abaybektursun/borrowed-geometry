"""Reader 1: the 48 E1 sample lines against the npz bank and the value tables. Writes recount_e1_samples.json beside this script."""
import json
import pathlib

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e1/1/t15")
HERE = pathlib.Path(__file__).resolve().parent
vals = np.load(BANK / "values.npz")
ab2 = np.load(BANK / "abar.npz")["abar"]
abar, med, draws = vals["abar"], vals["median"], vals["draws"]
hb = {(int(l), int(k)) for l, k, _ in json.loads((BANK / "high_background.json").read_text())["members"]}
rows = [json.loads(x) for x in (BANK / "samples/e1.jsonl").read_text().split("\n") if x]
res = []
for x in rows:
    z = np.load(BANK / "e1/pairs" / f"{x['pair']}.npz")
    s, arm, cons, v = x["side"], x["arm"], x["construction"], x["value"]
    key = f"set_{s}_{arm}_{cons}"
    L, K = z[f"{key}_layer"], z[f"{key}_neuron"]
    mem = x["members"]
    same_set = [(int(m[0]), int(m[1])) for m in mem] == [(int(l), int(k)) for l, k in zip(L, K)]
    abar_ok = max(abs(m[2] - abar[m[0], m[1]]) for m in mem) if mem else 0.0
    abar2_ok = max(abs(m[2] - ab2[m[0], m[1]]) for m in mem) if mem else 0.0
    if v == "mean":
        want = [[abar[m[0], m[1]]] for m in mem]
    elif v == "zero":
        want = [[0.0] for m in mem]
    elif v == "median":
        want = [[med[m[0], m[1]]] for m in mem]
    else:
        want = [[draws[d, m[0], m[1]] for d in range(4)] for m in mem]
    wr = max(abs(a - b) for m, w in zip(mem, want) for a, b in zip(m[3], w)) if mem else 0.0
    names = [str(n) for n in z[f"{s}_arms"]]
    vn = {"resample": ["res0", "res1", "res2", "res3"]}.get(v, [v])
    b = z[f"{s}_a_before"].astype(np.float64)
    da = 0.0
    for i, c in enumerate(x["contexts"]):
        da = max(da, abs(c["a_before"] - b[i]))
        for j, vv in enumerate(vn):
            da = max(da, abs(c["a_after"][j] - z[f"{s}_a_after"][names.index(f"{arm}_{cons}__{vv}")][i]))
    falls = []
    for vv in vn:
        a = z[f"{s}_a_after"][names.index(f"{arm}_{cons}__{vv}")].astype(np.float64)
        p = b > 0
        falls.append(float(((b[p] - a[p]) / b[p]).mean()))
    res.append({"pair": x["pair"], "side": s, "arm": arm, "cons": cons, "value": v, "n_members": len(mem), "set_equals_npz": same_set,
                "n_members_in_B_t": sum((int(m[0]), int(m[1])) in hb for m in mem), "abar_vs_values_max_abs": float(abar_ok), "abar_vs_abar_npz_max_abs": float(abar2_ok),
                "written_vs_table_max_abs": float(wr), "a_before_after_vs_npz_max_abs": float(da),
                "job_fall_line": x["job_fall"], "job_fall_recomputed": falls, "job_fall_max_abs_diff": float(max(abs(a - b) for a, b in zip(x["job_fall"], falls)))})
summ = {"n_lines": len(res), "pairs": sorted({r["pair"] for r in res}), "layers": sorted({int(np.load(BANK / "e1/pairs" / f"{p}.npz")["layer"]) for p in {r["pair"] for r in res}}),
        "all_sets_equal_npz": all(r["set_equals_npz"] for r in res), "max_abar_diff": max(r["abar_vs_values_max_abs"] for r in res),
        "max_abar_npz_diff": max(r["abar_vs_abar_npz_max_abs"] for r in res), "max_written_diff": max(r["written_vs_table_max_abs"] for r in res),
        "max_a_diff": max(r["a_before_after_vs_npz_max_abs"] for r in res), "max_fall_diff": max(r["job_fall_max_abs_diff"] for r in res),
        "members_in_B_t_any_line": sum(r["n_members_in_B_t"] for r in res),
        "u_equals_e_sets_on_sample_pairs": all(list(np.load(BANK / "e1/pairs" / f"{p}.npz")[f"set_J_{a}_u_neuron"]) == list(np.load(BANK / "e1/pairs" / f"{p}.npz")[f"set_J_{a}_e_neuron"])
                                                for p in {r["pair"] for r in res} for a in ("own", "cross"))}
(HERE / "recount_e1_samples.json").write_text(json.dumps({"summary": summ, "lines": res}, indent=1))
print(json.dumps(summ))
for r in res[:16:5]:
    print(r)
