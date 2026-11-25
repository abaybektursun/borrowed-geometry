"""S5d critic, step 1: every session-2 gate, θ_E and θ_M with intervals, the exploratory ratios, per-unit costs,
the band mean-offset share, the EM/band block table and RT/band on D and F, recomputed from the per-window NLL
files, metrics.json, arm_stats.json, env.json and g14pre.json, and compared with what S5c wrote (JOURNAL.md S5c
entry, RESULT.md R7, CLAIMS.md C23-C26) and with verdict.json / exploratory.json.

Run from the repository root:  python3 studies/realizednull/results/q14_critic/recompute.py
Writes studies/realizednull/results/q14_critic/recompute.json. A claim "reproduces" when the recomputed value
rounds to the claimed digits (|diff| <= half a unit in the claimed last place).
"""
import json
import math

import numpy as np
from scipy import stats

import critic_lib as L

nll = L.read_nll()
Y = L.per_window_Y(nll)
v = L.load("verdict.json")
ex = L.load("exploratory.json")
m = L.load("metrics.json")
jm = m["job_metrics"]
ast = L.load("arm_stats.json")
env = L.load("env.json")
g14 = L.load("g14pre.json")
NC = ast["per_basis"]["C_w0_63"]
checks = []


def check(name, claimed, got, source, artifact=None):
    """claimed: a decimal string (its digits set the tolerance) or an exact string/int/bool."""
    if isinstance(claimed, str) and claimed.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).isdigit() is False \
            and not _is_num(claimed):
        ok = claimed == got
        tol = None
    elif isinstance(claimed, (bool, int)) and not isinstance(claimed, float) and not isinstance(claimed, str):
        ok = claimed == got
        tol = None
    else:
        tol = _tol(claimed)
        ok = abs(float(got) - float(claimed)) <= tol + 1e-12
    row = {"name": name, "claimed": claimed, "recomputed": got, "status": "reproduces" if ok else "DIFFERS",
           "source": source}
    if tol is not None:
        row["tolerance"] = tol
    if artifact is not None:
        row["artifact"] = artifact
        row["artifact_equals_recomputed"] = (artifact == got if not isinstance(got, float)
                                             else math.isclose(artifact, got, rel_tol=1e-9, abs_tol=1e-15))
    checks.append(row)
    return got


def _is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _tol(s):
    s = s.lower()
    if "e" in s:
        mant, exp = s.split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return 0.5 * 10 ** (int(exp) - dec)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10 ** (-dec)


J = "JOURNAL.md S5c entry"
c = lambda arm, ws: L.cost(Y, arm, ws)
fam_n = {"em": 40, "em_mean": 40, "rt": 40, "emt": 40, "spec": 5, "rthalf": 3, "rt2x": 3, "haar": 5, "em_zt": 5,
         "rt_zt": 5, "rt_mean": 5, "spec_mean": 3, "haar_mean": 3}
arms = {f: L.draws(Y, f, n) for f, n in fam_n.items()}
for f, n in fam_n.items():
    assert len(arms[f]) == n, (f, len(arms[f]))

# ---------------------------------------------------------------- inputs
inputs = {p: L.sha256(L.RUN / p) for p in ("verdict.json", "registry.json", "exploratory.json", "thresholds.json",
                                            "discovery.json", "controls.json", "metrics.json", "arm_stats.json",
                                            "window_nll_rd.jsonl", "sealed/window_nll_confirm.jsonl", "g14pre.json",
                                            "env.json")}
check("verdict.json sha256", "511e9bd8f21bb41df46c725a6097319840bc4cd2c76dd0a7f879f8c7857aac0f", inputs["verdict.json"], J)
check("registry.json sha256", "82dffb4df7f4ad88cb6b89555c46ca3dc83abd54bd89cbd7f15db79491df5721", inputs["registry.json"], J)
check("exploratory.json sha256", "af7fe8e6701afc790c2ed70dcc86b8ec67ab3f28411c547a331af3f1780c75ed", inputs["exploratory.json"], J)
check("thresholds.json sha256", "125d1c0418e02d6338397fd351769757f90af292b208ace2326f337071cbb380", inputs["thresholds.json"], J)
check("window_nll_confirm.jsonl sha256", "435ef916f2db6053ea39e89cdfd760ec45a64dddaf8342de8bfcdc90fb72e5b4",
      inputs["sealed/window_nll_confirm.jsonl"], J)

# every local run file (tracked or not, samples included) against the committed _done.json hashes
done = L.load("_done.json")["artifacts"]
man = {"listed": len(done), "absent_locally": [k for k in done if not (L.RUN / k).exists()]}
man["hash_mismatch"] = [k for k in done if (L.RUN / k).exists() and L.sha256(L.RUN / k) != done[k]["sha256"]]
man["checked"] = man["listed"] - len(man["absent_locally"])
check("local run files whose sha256 differs from _done.json", 0, len(man["hash_mismatch"]), "_done.json (tracked)")
check("run files listed in _done.json and absent locally", 1, len(man["absent_locally"]), "HANDOFF: banks.npz stays on S3")

# ---------------------------------------------------------------- costs: every arm against verdict.json
cost_diff = 0.0
for a, rec in v["arms"].items():
    for split, ws in (("D", L.D), ("F", L.F)):
        cost_diff = max(cost_diff, abs(rec[split]["c"] - c(a, ws)))
for f, rec in v["families"].items():
    for split, ws in (("D", L.D), ("F", L.F)):
        for a, x in zip(rec[split]["arms"], rec[split]["c"]):
            cost_diff = max(cost_diff, abs(x - c(a, ws)))
costs = {"max_abs_diff_vs_verdict_json_every_arm_D_and_F": cost_diff}
check("every arm cost on D and F equals verdict.json (max abs diff, nats/token)", "0.0000000000", cost_diff,
      "verdict.json arms, families")
check("ppl_D(none), windows 64-97", "6.1729", L.ppl(nll, "none", L.D), J)
check("ppl_F(none), windows 98-195", "6.9190", L.ppl(nll, "none", L.F), J)
check("ppl_F(band)", "7.0817", L.ppl(nll, "band", L.F), J)
check("c_D(band)", "0.021975", c("band", L.D), J, v["arms"]["band"]["D"]["c"])
check("c_F(band)", "0.023248", c("band", L.F), J, v["arms"]["band"]["F"]["c"])
check("c_F(band) window CI lo", "0.019800", L.window_ci(Y["band"][L.F])[0], J, v["arms"]["band"]["F"]["c_ci"][0])
check("c_F(band) window CI hi", "0.026855", L.window_ci(Y["band"][L.F])[1], J, v["arms"]["band"]["F"]["c_ci"][1])
check("c_D(band) window CI lo", "0.014693", L.window_ci(Y["band"][L.D])[0], J)
check("c_D(band) window CI hi", "0.029910", L.window_ci(Y["band"][L.D])[1], J)
check("c_F(band_zt)", "0.023013", c("band_zt", L.F), J)
check("c_D(band_mean)", "0.015323", c("band_mean", L.D), J)
check("c_F(band_mean)", "0.012514", c("band_mean", L.F), J)
for a, cl in (("topenergy32", "2.789923"), ("topsigma32", "3.090354"), ("anti32", "3.077751"),
              ("bottomsigma32", "-0.000131"), ("topenergy32_mean", "0.155682"), ("topsigma32_mean", "0.500605")):
    check(f"c_F({a})", cl, c(a, L.F), J)
hD = [c(a, L.D) for a in arms["haar"]]
hF = [c(a, L.F) for a in arms["haar"]]
hmD = [c(a, L.D) for a in arms["haar_mean"]]
hmF = [c(a, L.F) for a in arms["haar_mean"]]
check("c_D(haar) min", "0.003673", min(hD), J)
check("c_D(haar) max", "0.005322", max(hD), J)
check("c_D(haar) geometric mean", "0.004619", L.gm(hD), J)
check("c_F(haar) min", "0.002354", min(hF), J)
check("c_F(haar) max", "0.004259", max(hF), J)
check("c_F(haar) geometric mean", "0.002969", L.gm(hF), J)
check("c_D(haar_mean) min", "0.002291", min(hmD), J)
check("c_D(haar_mean) max", "0.003779", max(hmD), J)
check("c_F(haar_mean) min", "0.001197", min(hmF), J)
check("c_F(haar_mean) max", "0.002728", max(hmF), J)

# ---------------------------------------------------------------- gates
gates = {}
# G-ENV (q14 parameter set: sdpa, SPEC §3.8)
missing = [k for k in ("transformers", "torch", "numpy", "cuda", "gpu_name", "instance_type") if not env.get(k)]
gates["G-ENV"] = {"missing": missing, "attn": env["_attn_implementation"],
                  "pass": not missing and env["_attn_implementation"] == "sdpa"}
check("G-ENV pass", True, gates["G-ENV"]["pass"], J, v["gates"]["G-ENV"]["pass"])

# G14-PRE: run ppl on windows 0-97 from the per-window file, references as g14pre.json records them;
# GB-3's own per-window file (results/q14_gscale_prediction/v1abl_window_nll.json) for band ΔNLL, E/C and equality.
R = list(range(98))
rows = {}
for arm, r in g14["rows"].items():
    p = L.ppl(nll, arm, R)
    rows[arm] = {"ppl_w0_97": p, "gb3_ppl_recorded": r["gb3_ppl"], "rel": abs(p / r["gb3_ppl"] - 1)}
largest = max(rows, key=lambda a: rows[a]["rel"])
gb3 = json.loads((L.STUDY / "results/q14_gscale_prediction/v1abl_window_nll.json").read_text())["per_window"]
gb3_name = {"none": "none", "band": "core32", "anti32": "anti32", "haar_s0": "haar32_s0", "haar_s1": "haar32_s1",
            "haar_s2": "haar32_s2", "bottomsigma32": "bottomsigma32", "topsigma32": "topsigma32",
            "topenergy32": "topenergy32", "topenergy128": "topenergy128", "em_s3": "energymatched32_s3",
            "em_s4": "energymatched32_s4", "em_s5": "energymatched32_s5"}
equal = {a: bool(np.array_equal(np.array(gb3[g]["nll"], dtype=np.float64), nll[a][0][:98])) for a, g in gb3_name.items()}
maxdiff = {a: float(np.max(np.abs(np.array(gb3[g]["nll"], dtype=np.float64) - nll[a][0][:98]))) for a, g in gb3_name.items()}
gb3_ntok = np.array(gb3["none"]["ntok"], dtype=np.float64)
gb3_Y = {g: (np.array(gb3[g]["nll"]) - np.array(gb3["none"]["nll"])) / gb3_ntok for g in gb3_name.values()}
d_band = math.log(L.ppl(nll, "band", R) / L.ppl(nll, "none", R))
d_band_gb3 = float(gb3_Y["core32"].mean())
ec = float(np.mean([math.log(L.ppl(nll, f"em_s{s}", R) / L.ppl(nll, "none", R)) for s in (3, 4, 5)])) / d_band
ec_gb3 = float(np.mean([gb3_Y[f"energymatched32_s{s}"].mean() for s in (3, 4, 5)])) / d_band_gb3
gates["G14-PRE"] = {"rows": rows, "largest_rel_arm": largest, "largest_rel": rows[largest]["rel"],
                    "rows_pass": all(r["rel"] <= 1e-3 for r in rows.values()),
                    "band_dnll_run": d_band, "band_dnll_gb3_per_window_file": d_band_gb3,
                    "band_dnll_spec_value": 0.02413, "band_dnll_tol": max(0.002, 0.02 * d_band_gb3),
                    "E_over_C_run": ec, "E_over_C_gb3_per_window_file": ec_gb3, "E_over_C_spec_value": 5.516,
                    "nll_sums_equal_gb3_per_window_file_windows_0_97": equal,
                    "nll_sums_max_abs_diff_vs_gb3": maxdiff,
                    "references": "gb3_ppl as recorded in g14pre.json (from v1abl_rows.json, not in the repo); band "
                                  "ΔNLL and E/C from GB-3's banked per-window file"}
gates["G14-PRE"]["pass"] = (gates["G14-PRE"]["rows_pass"] and abs(d_band - d_band_gb3) <= gates["G14-PRE"]["band_dnll_tol"]
                            and abs(ec / ec_gb3 - 1) <= 0.05)
check("G14-PRE largest ppl rel (arm topsigma32)", "6.74e-4", rows[largest]["rel"], J)
check("G14-PRE largest-rel arm", "topsigma32", largest, J)
check("G14-PRE none ppl rel", "2.42e-4", rows["none"]["rel"], J)
check("G14-PRE band ΔNLL, run", "0.0241297", d_band, J)
check("G14-PRE band ΔNLL, GB-3 per-window file", "0.0241297", d_band_gb3, J)
check("G14-PRE E/C, run", "5.51605", ec, J)
check("G14-PRE pass", True, gates["G14-PRE"]["pass"], J, v["gates"]["G14-PRE"]["pass"])
check("G14-PRE: the 10 checked arms' NLL sums equal GB-3's per-window file on all 98 windows", True,
      all(equal[a] for a in g14["rows"]), "JOURNAL.md S5b; RESULT.md T14/T15")

# G-ID1 / G-ID3 / G-ID2
for gid, arm in (("G-ID1", "ident_zero"), ("G-ID3", "ident_mean")):
    gates[gid] = {"max_abs_Y_0_97": float(np.max(np.abs(Y[arm][:98]))),
                  "max_abs_Y_98_195": float(np.max(np.abs(Y[arm][98:])))}
    gates[gid]["pass"] = max(gates[gid].values()) <= 1e-3
    check(f"{gid} max |Y({arm})| on 98-195", "0.0", gates[gid]["max_abs_Y_98_195"], J)
    check(f"{gid} max |Y({arm})| on 0-97", "0.0", gates[gid]["max_abs_Y_0_97"], "JOURNAL.md S5b")
sid = abs(math.log(c("band_dup", L.D) / c("band", L.D)))
gates["G-ID2"] = {"s_id": sid, "pass": sid <= 0.02}
check("G-ID2 |ln(c_D(band_dup)/c_D(band))|", "0.0", sid, J)
check("band_dup equals band per window on all 196 windows", True, bool(np.array_equal(Y["band_dup"], Y["band"])), "C23")

# G-SCALE
gs = c("band", L.D) / max(hD)
gates["G-SCALE"] = {"c_D_band": c("band", L.D), "haar_max_D": max(hD), "value": gs, "range": [5, 500],
                    "pass": 5 <= gs <= 500}
check("G-SCALE on D", "4.1290", gs, J, v["gates"]["G-SCALE"]["value"])
check("G-SCALE on D (5 digits)", "4.12903", gs, J)
check("G-SCALE pass", False, gates["G-SCALE"]["pass"], J, v["gates"]["G-SCALE"]["pass"])
check("G-SCALE-form ratio on F (not a gate)", "5.4586", c("band", L.F) / max(hF), J)

# G-POS, G-MEANPOS
te = c("topenergy32", L.D)
gates["G-POS"] = {"c_D_topenergy32": te, "floor": 10 * max(hD), "ceiling": 20.0,
                  "pass": math.isfinite(te) and 10 * max(hD) <= te <= 20}
check("G-POS c_D(topenergy32)", "2.95678", te, J, v["gates"]["G-POS"]["value"]["c_topenergy32"])
check("G-POS floor 10 x haar max", "0.05322", 10 * max(hD), J)
check("G-POS pass", True, gates["G-POS"]["pass"], J, v["gates"]["G-POS"]["pass"])
ts = c("topsigma32_mean", L.D)
fl = max(0.1, 10 * max(hmD))
gates["G-MEANPOS"] = {"c_D_topsigma32_mean": ts, "floor": fl, "pass": fl <= ts <= 20}
check("G-MEANPOS c_D(topsigma32_mean)", "0.63150", ts, J)
check("G-MEANPOS floor", "0.1", fl, J)
check("G-MEANPOS pass", True, gates["G-MEANPOS"]["pass"], J, v["gates"]["G-MEANPOS"]["pass"])

# G-MDENOM (gutenberg_core.boot_mean_ci's stream: one window draw per replicate in a loop)
yb = Y["band_mean"][L.D]
rng = np.random.default_rng(L.SEED)
reps = np.array([yb[rng.integers(0, yb.size, yb.size)].mean() for _ in range(L.N_BOOT)])
ci = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
fires = (ci[0] <= 0 <= ci[1]) or ci[1] < max(hmD)
gates["G-MDENOM"] = {"c_D_band_mean": float(yb.mean()), "ci": ci, "haar_mean_max_D": max(hmD), "fires": fires}
check("G-MDENOM CI lo", "0.010226", ci[0], J, v["gates"]["G-MDENOM"]["value"]["ci"][0])
check("G-MDENOM CI hi", "0.020787", ci[1], J, v["gates"]["G-MDENOM"]["value"]["ci"][1])
check("G-MDENOM fires", False, fires, J, v["gates"]["G-MDENOM"]["fires"])

# draw validity: G-EMATCH, G-MATCH, G-GEN, construction
floor = 32 / 5120
em_rej = [s for s, rr in enumerate(jm["ematch"]) if rr is not None and any(
    x["e_target"] >= floor and abs(x["e_realized"] - x["e_target"]) > 0.10 * x["e_target"] for x in rr)]
gates["G-EMATCH"] = {"rejected": em_rej, "fresh_slots": sum(rr is not None for rr in jm["ematch"])}
check("G-EMATCH rejected draws", 0, len(em_rej), J)


def match_ok(vc):
    N, t = np.array(vc["N"]), np.array(vc["targets"])
    heavy = t >= 0.01 * t.sum()
    return abs(N.sum() / t.sum() - 1) <= 0.01 and bool(np.all(np.abs(N[heavy] / t[heavy] - 1) <= 0.055)), \
        float(N.sum() / t.sum())


valid = {"em": [s not in em_rej for s in range(40)]}
for fam in ("rt", "emt", "rthalf", "rt2x"):
    recs, ver, gen = jm["construction"][fam], jm["verify_C"][fam], jm["gen_D"][fam]
    mt = [match_ok(x) for x in ver]
    gr = [g["N_sum"] / g["target_sum"] for g in gen]
    gok = [abs(x - 1) <= 0.05 for x in gr]
    valid[fam] = [bool(r["matched"]) and mo[0] and go for r, mo, go in zip(recs, mt, gok)]
    gates[f"G-GEN:{fam}"] = {"ratios": gr, "rejected": int(sum(not x for x in gok)), "n": len(gr),
                             "min": min(gr), "max": max(gr), "median": float(np.median(gr))}
    gates[f"G-MATCH:{fam}"] = {"summed_ratio_min": min(x[1] for x in mt), "summed_ratio_max": max(x[1] for x in mt),
                               "rejected": int(sum(not x[0] for x in mt))}
    gates[f"construction:{fam}"] = {"unreachable": sum(not r["reachable"] for r in recs),
                                    "pivot": sum(bool(r["pivot"]) for r in recs),
                                    "exhausted": sum(bool(r["exhausted"]) for r in recs),
                                    "unmatched": sum(not r["matched"] for r in recs)}
for fam, cl in (("rt", ("40", "0.9322", "0.9475", "0.9403")), ("emt", ("40", "0.9142", "0.9332", "0.9256")),
                ("rt2x", ("3", "0.9277", "0.9347", None)), ("rthalf", ("0", "0.9692", "0.9712", None))):
    g = gates[f"G-GEN:{fam}"]
    check(f"G-GEN:{fam} rejected", int(cl[0]), g["rejected"], J, len(v["gates"][f"G-GEN:{fam}"]["value"]))
    check(f"G-GEN:{fam} min ratio", cl[1], g["min"], J)
    check(f"G-GEN:{fam} max ratio", cl[2], g["max"], J)
    if cl[3]:
        check(f"G-GEN:{fam} median ratio", cl[3], g["median"], J)
check("G-MATCH:rt summed ratio min", "0.9952", gates["G-MATCH:rt"]["summed_ratio_min"], "JOURNAL.md S5b")
check("G-MATCH:rt summed ratio max", "1.0048", gates["G-MATCH:rt"]["summed_ratio_max"], "JOURNAL.md S5b")
check("G-MATCH:emt summed ratio min", "0.9951", gates["G-MATCH:emt"]["summed_ratio_min"], "JOURNAL.md S5b")
check("G-MATCH:emt summed ratio max", "1.0049", gates["G-MATCH:emt"]["summed_ratio_max"], "JOURNAL.md S5b")
for fam in ("rt", "emt", "rthalf", "rt2x"):
    check(f"G-MATCH:{fam} rejected", 0, gates[f"G-MATCH:{fam}"]["rejected"], J)
    cs = gates[f"construction:{fam}"]
    check(f"G-REACH/PIVOT/EXHAUST:{fam} (unreachable+pivot+exhausted)", 0,
          cs["unreachable"] + cs["pivot"] + cs["exhausted"], J)
nvalid = {"E": sum(valid["em"]), "M": sum(valid["em"]), "R": sum(valid["rt"]), "T": sum(valid["emt"])}
gates["G-DRAWS"] = {k: {"valid": x, "planned": 40, "pass": x >= 32} for k, x in nvalid.items()}
for k, cl in (("E", 40), ("M", 40), ("R", 0), ("T", 0)):
    check(f"G-DRAWS:{k} valid", cl, nvalid[k], J, v["gates"][f"G-DRAWS:{k}"]["value"]["valid"])
check("validity equals verdict.json → families.<f>.D.valid (em, rt, emt, rthalf, rt2x)", True,
      all(valid[f] == v["families"][f]["D"]["valid"] for f in ("em", "rt", "emt", "rthalf", "rt2x")), "verdict.json")

# G-BRACKET (D), G-DOSE
emD = [c(a, L.D) for a in arms["em"]]
emmD = [c(a, L.D) for a in arms["em_mean"]]
gates["G-BRACKET:E"] = {"share": sum(not (max(hD) < x < te) for x in emD) / 40}
gates["G-BRACKET:M"] = {"share": sum(not (max(hmD) < x < ts) for x in emmD) / 40}
check("G-BRACKET:E share", "0.0", gates["G-BRACKET:E"]["share"], J)
check("G-BRACKET:M share", "0.0", gates["G-BRACKET:M"]["share"], J)
gates["G-DOSE"] = {"n_steps": 0, "why": "no valid RT draw, so neither rt/rthalf nor rt2x/rt is computable"}

# run-gate verdict, own tree (SPEC §6.4 first line; q14 run gates per SPEC §3.8 / N1 family_params)
run_gates = ["G-ENV", "G14-PRE", "G-ID1", "G-ID3", "G-ID2", "G-SCALE", "G-POS"]
failing = [g for g in run_gates if not gates[g]["pass"]]
label = f"RUN-DOES-NOT-COUNT ({', '.join(failing)})" if failing else "(tree continues to step E)"
check("label", "RUN-DOES-NOT-COUNT (G-SCALE)", label, J, v["label"])
check("notes", "[]", json.dumps(v["notes"]), J)
check("stopped_at", "RUN", v["numbers"]["stopped_at"], J)

# ---------------------------------------------------------------- θ_E, θ_M (and independent stream)
theta = {}
for stat, fam, comp, cl_F, cl_D in (
        ("E", "em", "band", ("3.2355", "2.6546", "3.8731", "3.1273", "3.3475", "0.1064", "3.2161", "3.2571"),
         ("7.5844", "5.8585", "10.6289", "0.0607")),
        ("M", "em_mean", "band_mean", ("4.2990", "3.6260", "5.2038", "4.1651", "4.4372", "0.0989", "4.2805", "4.3213"),
         ("6.3905", "4.8807", "9.1539", "0.0642"))):
    tF = L.theta_interval(Y, arms[fam], comp, L.F)
    tD = L.theta_interval(Y, arms[fam], comp, L.D)
    tI = L.theta_interval(Y, arms[fam], comp, L.F, seed=7, order="draws_first")
    theta[stat] = {"F": tF, "D": tD, "F_independent_stream_seed7_draws_first": tI,
                   "abs_ln_F_minus_ln_D": abs(math.log(tF["theta"]) - math.log(tD["theta"]))}
    a = v["numbers"]["stats"][stat]
    for k, cl, art in (("theta", cl_F[0], a["theta"]), ("lo", cl_F[1], a["lo"]), ("hi", cl_F[2], a["hi"])):
        check(f"θ_{stat} on F {k}", cl, tF[k], J, art)
    check(f"θ_{stat} on F log-t lo", cl_F[3], tF["logt"][0], J, a["logt"][0])
    check(f"θ_{stat} on F log-t hi", cl_F[4], tF["logt"][1], J, a["logt"][1])
    check(f"θ_{stat} on F degenerate replicates (G-BOOT)", 0, tF["n_degenerate"], J, a["n_degenerate"])
    check(f"sd(ln r) {stat} on F", cl_F[5], tF["sd_ln_r"], J)
    check(f"θ_{stat} leave-one-out min on F", cl_F[6], tF["loo"][0], J)
    check(f"θ_{stat} leave-one-out max on F", cl_F[7], tF["loo"][1], J)
    check(f"θ_{stat} on D", cl_D[0], tD["theta"], J)
    check(f"θ_{stat} on D lo", cl_D[1], tD["lo"], J)
    check(f"θ_{stat} on D hi", cl_D[2], tD["hi"], J)
    check(f"sd(ln r) {stat} on D", cl_D[3], tD["sd_ln_r"], J)
check("|ln θ_E,F − ln θ_E,D|", "0.8519", theta["E"]["abs_ln_F_minus_ln_D"], J, v["systematic"]["E"])
check("|ln θ_M,F − ln θ_M,D|", "0.3964", theta["M"]["abs_ln_F_minus_ln_D"], J, v["systematic"]["M"])
check("per-draw r em on F min", "2.4952", theta["E"]["F"]["r_min"], J)
check("per-draw r em on F max", "4.0891", theta["E"]["F"]["r_max"], J)
check("per-draw r em_mean on F min", "3.5113", theta["M"]["F"]["r_min"], J)
check("per-draw r em_mean on F max", "5.0831", theta["M"]["F"]["r_max"], J)
emF = [c(a, L.F) for a in arms["em"]]
emmF = [c(a, L.F) for a in arms["em_mean"]]
check("EM geometric mean c_F", "0.075218", L.gm(emF), J)
check("EM geometric mean c_D", "0.166669", L.gm(emD), J)
check("EM_mean geometric mean c_F", "0.053796", L.gm(emmF), J)
check("EM draws c_F min", "0.058007", min(emF), J)
check("EM draws c_F max", "0.095064", max(emF), J)
check("EM_mean draws c_F min", "0.043939", min(emmF), J)
check("EM_mean draws c_F max", "0.063608", max(emmF), J)

# ---------------------------------------------------------------- exploratory ratios (all draws, counted or not)
expl = {}
for name, fam, comp, cl_F, cl_D in (
        ("rt/band", "rt", "band", ("0.3589", "0.3009", "0.1714", "0.6930"), ("0.9053", "0.148", "0.670", "1.334")),
        ("emt/band", "emt", "band", ("3.3219", "0.1029", "2.5489", "4.0012"), ("7.7764", "0.071", None, None)),
        ("rt2x/band", "rt2x", "band", ("0.9358", "0.2473", "0.7124", "1.1537"), ("2.2587", None, None, None)),
        ("rt_zt/band_zt", "rt_zt", "band_zt", ("0.3894", "0.2068", "0.2757", "0.4588"), ("0.8527", None, None, None)),
        ("rt_mean/band_mean", "rt_mean", "band_mean", ("0.5474", "0.2765", "0.3919", "0.7879"), ("0.7346", None, None, None)),
        ("rthalf/band", "rthalf", "band", ("0.2011", "0.2763", "0.1549", "0.2685"), ("0.4885", None, None, None)),
        ("spec/band", "spec", "band", ("3.0655", None, None, None), ("7.148", None, None, None)),
        ("em_zt/band", "em_zt", "band", ("2.9382", None, None, None), ("7.113", None, None, None)),
        ("haar/band", "haar", "band", ("0.1277", None, None, None), ("0.2102", None, None, None)),
        ("spec_mean/band", "spec_mean", "band", ("1.6694", None, None, None), ("2.596", None, None, None)),
        ("haar_mean/band", "haar_mean", "band", ("0.0681", None, None, None), ("0.1272", None, None, None))):
    sF, sD = L.ratio_stats(Y, arms[fam], comp, L.F), L.ratio_stats(Y, arms[fam], comp, L.D)
    expl[name] = {"F": sF, "D": sD}
    check(f"{name} on F, geometric mean over all draws", cl_F[0], sF["gm"], J)
    if cl_F[1]:
        check(f"{name} on F, sd ln r", cl_F[1], sF["sd_ln_r"], J)
        check(f"{name} on F, min", cl_F[2], sF["min"], J)
        check(f"{name} on F, max", cl_F[3], sF["max"], J)
    check(f"{name} on D, geometric mean over all draws", cl_D[0], sD["gm"], J)
    if cl_D[1]:
        check(f"{name} on D, sd ln r", cl_D[1], sD["sd_ln_r"], J)
    if cl_D[2]:
        check(f"{name} on D, min", cl_D[2], sD["min"], J)
        check(f"{name} on D, max", cl_D[3], sD["max"], J)
# The §7 table (N5 p_table) divides every arm by `band` (zero), mean-ablation and zero_text arms included; the
# within-operation ratios are recorded beside it, with no claim attached.
for name, fam, comp in (("em_zt/band_zt", "em_zt", "band_zt"), ("spec_mean/band_mean", "spec_mean", "band_mean"),
                        ("haar_mean/band_mean", "haar_mean", "band_mean")):
    expl[name] = {"F": L.ratio_stats(Y, arms[fam], comp, L.F), "D": L.ratio_stats(Y, arms[fam], comp, L.D),
                  "note": "within-operation comparator; not the §7 table's"}
tab = {r["arm"]: r for r in ex["F"]["table"]}
for name, fam in (("spec/band", "spec"), ("rthalf/band", "rthalf"), ("haar/band", "haar"), ("em_zt/band", "em_zt"),
                  ("spec_mean/band", "spec_mean"), ("haar_mean/band", "haar_mean")):
    check(f"exploratory.json F table {fam} ratio equals recomputed (rel 1e-9)", True,
          math.isclose(tab[fam]["ratio"], expl[name]["F"]["gm"], rel_tol=1e-9), "exploratory.json → F.table")
for a, cl in (("band_zt", "0.9899"), ("band_mean", "0.5383"), ("topenergy32", "120.008"), ("topsigma32", "132.931"),
              ("anti32", "132.389"), ("bottomsigma32", "-0.0056"), ("topenergy32_mean", "6.6966"),
              ("topsigma32_mean", "21.5334")):
    check(f"c_F({a})/c_F(band)", cl, c(a, L.F) / c("band", L.F), J)
check("topenergy32_mean/topenergy32 on F", "0.0558", c("topenergy32_mean", L.F) / c("topenergy32", L.F), J)

# ---------------------------------------------------------------- per unit of realized perturbation N (on T, on C)
Nb = NC["band"]["N_T_sum"]
per_unit = {}
for name, fam, cl_med, cl_F, cl_D in (
        ("EM", "em", "5.3531", ("0.6077", "0.4711", "0.7826"), "1.4245"),
        ("EM_T", "emt", "5.3436", ("0.6219", "0.4767", "0.7526"), "1.4557"),
        ("spec", "spec", "4.0558", ("0.7601", "0.6453", "0.8839"), "1.7725"),
        ("RT", "rt", "0.9971", ("0.3594", "0.1712", "0.6954"), "0.9066"),
        ("RT_half", "rthalf", "0.4996", ("0.4025", "0.3100", "0.5371"), "0.9779"),
        ("RT2x", "rt2x", "1.9974", ("0.4684", "0.3554", "0.5776"), "1.1306"),
        ("Haar", "haar", "0.2278", ("0.5612", "0.4444", "0.8095"), "0.9236")):
    q = np.array([NC[a]["N_T_sum"] / Nb for a in arms[fam]])
    puF = np.array([c(a, L.F) / c("band", L.F) for a in arms[fam]]) / q
    puD = np.array([c(a, L.D) / c("band", L.D) for a in arms[fam]]) / q
    per_unit[name] = {"n": len(q), "median_N_over_N_band_C": float(np.median(q)), "F_gm": L.gm(puF),
                      "F_min": float(puF.min()), "F_max": float(puF.max()), "D_gm": L.gm(puD),
                      "D_min": float(puD.min()), "D_max": float(puD.max())}
    check(f"per unit N {name}: median N/N(band) on C", cl_med, per_unit[name]["median_N_over_N_band_C"], J)
    check(f"per unit N {name} on F", cl_F[0], per_unit[name]["F_gm"], J)
    check(f"per unit N {name} on F min", cl_F[1], per_unit[name]["F_min"], J)
    check(f"per unit N {name} on F max", cl_F[2], per_unit[name]["F_max"], J)
    check(f"per unit N {name} on D", cl_D, per_unit[name]["D_gm"], J)
qem = [NC[a]["N_T_sum"] / Nb for a in arms["em"]]
check("GB-2c rule N(EM)/N(band) on C min", "4.9256", min(qem), J)
check("GB-2c rule N(EM)/N(band) on C max", "5.4446", max(qem), J)

# w_top1 (mean over layers 1-47 on C) and within-family Spearman against per unit N on F
wt = {}
for name, fam in (("band", None), ("spec", "spec"), ("EM", "em"), ("EM_T", "emt"), ("RT", "rt"), ("RT_half", "rthalf"),
                  ("Haar", "haar")):
    al = ["band"] if fam is None else arms[fam]
    w = [float(np.mean(NC[a]["w_top1"][1:])) for a in al]
    wt[name] = {"median": float(np.median(w)), "mean": float(np.mean(w))}
for name, cl in (("band", "0.231"), ("spec", "0.198"), ("EM", "0.147"), ("EM_T", "0.145"), ("RT", "0.024"),
                 ("RT_half", "0.012"), ("Haar", "0.006")):
    check(f"w_top1 mean over layers 1-47 on C, {name} (median over draws)", cl, wt[name]["median"], J)
rho = {}
for name, fam, cl_r, cl_p in (("EM", "em", "-0.068", "0.68"), ("EM_T", "emt", "-0.171", "0.29"), ("RT", "rt", "-0.329", "0.038")):
    w = [float(np.mean(NC[a]["w_top1"][1:])) for a in arms[fam]]
    pu = [(c(a, L.F) / NC[a]["N_T_sum"]) / (c("band", L.F) / Nb) for a in arms[fam]]
    r, p = stats.spearmanr(w, pu)
    rho[name] = {"rho": float(r), "p": float(p), "n": len(w)}
    check(f"Spearman w_top1 vs per unit N on F, {name}", cl_r, float(r), J)
    check(f"Spearman p, {name}", cl_p, float(p), J)

# ---------------------------------------------------------------- mean-offset share, zero vs mean
mo = {"F": 1 - c("band_mean", L.F) / c("band", L.F), "D": 1 - c("band_mean", L.D) / c("band", L.D)}
check("band mean-offset share on F", "0.4617", mo["F"], J)
check("band mean-offset share on D", "0.3027", mo["D"], J)
check("band position-0 part on F (zero − zero_text)", "0.000235", c("band", L.F) - c("band_zt", L.F), J)
check("band text-position mean part on F (zero_text − mean)", "0.010499", c("band_zt", L.F) - c("band_mean", L.F), J)

# ---------------------------------------------------------------- window blocks
blocks = [("0-31", range(0, 32)), ("32-63", range(32, 64)), ("64-97", range(64, 98)), ("98-130", range(98, 131)),
          ("131-163", range(131, 164)), ("164-195", range(164, 196))]
btab = {}
for (bn, ws), cl_em, cl_b in zip(blocks, ("6.623", "3.123", "7.584", "3.878", "1.638", "3.800"),
                                  ("0.0282", "0.0224", "0.0220", "0.0254", "0.0191", "0.0252")):
    ws = list(ws)
    btab[bn] = {"n_windows": len(ws), "c_band": c("band", ws),
                "em_over_band": L.ratio_stats(Y, arms["em"], "band", ws)["gm"],
                "emt_over_band": L.ratio_stats(Y, arms["emt"], "band", ws)["gm"],
                "rt_over_band_mean_of_costs": float(np.mean([c(a, ws) for a in arms["rt"]])) / c("band", ws),
                "rt_draws_nonpositive_cost": int(sum(c(a, ws) <= 0 for a in arms["rt"])),
                "c_em_gm": L.gm([c(a, ws) for a in arms["em"]]),
                "g_scale_form": c("band", ws) / max(c(a, ws) for a in arms["haar"])}
    check(f"block {bn}: em/band", cl_em, btab[bn]["em_over_band"], J)
    check(f"block {bn}: c(band)", cl_b, btab[bn]["c_band"], J)

# ---------------------------------------------------------------- session 1 beside (from its artifacts)
p1 = json.loads((L.STUDY / "results/pg1_full_a1/verdict.json").read_text())
p1c = json.loads((L.STUDY / "results/pg1_full_a1/closeout_2026-11-02.json").read_text())["results"]
s1 = {"G-SCALE_D": p1["gates"]["G-SCALE"]["value"],
      "G-SCALE_form_F": p1["arms"]["band"]["F"]["c"] / max(p1["families"]["haar"]["F"]["c"]),
      "theta_R": p1["numbers"]["stats"]["R"]["theta"], "theta_T": p1["numbers"]["stats"]["T"]["theta"],
      "per_unit": {k: p1c["per_unit"][k]["per_unit_rel_band_gm"] for k in ("em", "emt", "spec", "rt", "rthalf", "haar")},
      "mean_offset_share": p1c["mean_var"]["band"]["mean_offset_share"]}
for k, cl, x in (("session 1 G-SCALE on D", "17.41", s1["G-SCALE_D"]), ("session 1 G-SCALE form on F", "20.33", s1["G-SCALE_form_F"]),
                 ("session 1 θ_R", "0.4455", s1["theta_R"]), ("session 1 θ_T", "3.1947", s1["theta_T"]),
                 ("session 1 per unit EM", "0.97", s1["per_unit"]["em"]), ("session 1 per unit EM_T", "1.11", s1["per_unit"]["emt"]),
                 ("session 1 per unit spec", "1.18", s1["per_unit"]["spec"]), ("session 1 per unit RT", "0.445", s1["per_unit"]["rt"]),
                 ("session 1 per unit RT_half", "0.423", s1["per_unit"]["rthalf"]), ("session 1 per unit Haar", "0.215", s1["per_unit"]["haar"]),
                 ("session 1 band mean-offset share", "0.948", s1["mean_offset_share"])):
    check(k, cl, x, "JOURNAL.md S5c entry, session-1 column")

bad = [r for r in checks if r["status"] != "reproduces" or r.get("artifact_equals_recomputed") is False]
out = {"what": "S5d critic recomputation of session 2 (q14_full_a1); independent code (critic_lib.py), same formulas",
       "inputs_sha256": inputs, "n_checks": len(checks), "n_differ": len(bad), "differ": bad, "checks": checks,
       "manifest": man, "costs": costs, "gates": gates, "theta": theta, "exploratory_ratios": expl, "per_unit": per_unit,
       "w_top1": wt, "spearman_w_top1_vs_per_unit_F": rho, "mean_offset_share": mo, "blocks": btab,
       "session1": s1}
sha = L.write("recompute.json", out)
print(f"{len(checks)} checks, {len(bad)} differ; recompute.json sha256 {sha}")
for r in bad:
    print("DIFFERS:", r["name"], "claimed", r["claimed"], "recomputed", r["recomputed"], "artifact", r.get("artifact"))
