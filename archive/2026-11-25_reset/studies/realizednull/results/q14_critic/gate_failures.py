"""S5d critic, step 2: can G-SCALE, G-GEN, G14-PRE, G-ID1/2/3 and G-POS fail, and could the failing ones pass?

Part A feeds the frozen N1 gate code (infra/pg/realizednull_core.py gates() and verdict()) the session-2 run's own
inputs, built as scripts/realizednull_analyze.py's unblind builds them, first unchanged (it must return verdict.json's
gates and label), then with one registered failing input at a time, each a one-line edit of the real input. Part B
runs the analysis script's own --synthetic cases for the same gates (PG1-shaped synthetic runs). G14-PRE has no
synthetic case; its registered failing input is infra/vast/cells/test_realizednull_q14.py::
test_g14pre_fails_on_a_planted_wrong_number, which Part A replays on the real record.

Run from the repository root:  python3 studies/realizednull/results/q14_critic/gate_failures.py
Writes studies/realizednull/results/q14_critic/gate_failures.json. Reads only local files; no model, no network.
"""
import copy
import io
import json
import math
import pathlib
import sys
import tempfile
from contextlib import redirect_stdout

import critic_lib as L

sys.path.insert(0, str(L.ROOT / "scripts"))
import realizednull_analyze as A  # noqa: E402
from infra.pg import realizednull_core as R  # noqa: E402

v = L.load("verdict.json")
disc = L.load("discovery.json")
th = L.load("thresholds.json")
run = A.load_run(L.RUN)
Yf, _, wf, _ = A.split_Y(run, sealed=True)
params = run["params"]
boot = {s: ({"n_degenerate": v["numbers"]["stats"][s]["n_degenerate"], "n_boot": v["numbers"]["stats"][s]["n_boot"]}
            if v["numbers"]["stats"][s] is not None else {"n_degenerate": 0, "n_boot": R.N_BOOT}) for s in "EMRT"}
DC = {**disc["gates_input"], "id_max": A.id_max(Yf), "id_windows": "98-195", "boot": boot}
JM = run["jm"]
STATS = v["numbers"]["stats"]


def evaluate(jm, dc, stats=STATS):
    g = R.gates(jm, dc, params)
    out = R.verdict(stats, g, th, params)
    return g, out["label"]


def brief(g, gid):
    x = g[gid]
    return {"value": x["value"], "pass": x["pass"]}


g0, label0 = evaluate(JM, DC)
same = {gid: g0[gid]["pass"] == v["gates"][gid]["pass"] for gid in v["gates"]}
base = {"label": label0, "label_equals_verdict_json": label0 == v["label"],
        "every_gate_pass_flag_equals_verdict_json": all(same.values()), "gates_differing": [k for k, s in same.items() if not s],
        "values": {gid: brief(g0, gid) for gid in ("G-SCALE", "G14-PRE", "G-ID1", "G-ID3", "G-ID2", "G-POS", "G-GEN:rt",
                                                     "G-GEN:emt", "G-DRAWS:R", "G-DRAWS:T")}}
base["values"]["G14-PRE"] = {"pass": g0["G14-PRE"]["pass"],
                             "largest_rel": max(r["rel"] for r in g0["G14-PRE"]["value"]["rows"].values())}


def g14_record(jm):
    """Rewrite the run-side numbers of the cell's g14pre.json record from jm['ppl_R'] (the record must agree with
    ppl_R, or N1 raises); the references are left as recorded."""
    rec, ppl = jm["g14pre"], jm["ppl_R"]
    none = ppl["none"]
    bad = []
    for arm, r in rec["rows"].items():
        r["ppl_w0_97"] = ppl[arm]
        r["rel"] = abs(ppl[arm] / r["gb3_ppl"] - 1)
        r["pass"] = r["rel"] <= rec["ppl_rel_tol"]
        bad += [] if r["pass"] else [arm]
    d = math.log(ppl["band"] / none)
    rec["band_dnll"]["dnll_w0_97"] = d
    rec["band_dnll"]["pass"] = abs(d - rec["band_dnll"]["gb3"]) <= rec["band_dnll"]["tol"]
    ec = sum(math.log(ppl[f"em_s{s}"] / none) for s in (3, 4, 5)) / 3 / d
    rec["E_over_C"]["E_over_C_w0_97"] = ec
    rec["E_over_C"]["rel"] = abs(ec / rec["E_over_C"]["gb3"] - 1)
    rec["E_over_C"]["pass"] = rec["E_over_C"]["rel"] <= 0.05
    rec["pass"] = not bad and rec["band_dnll"]["pass"] and rec["E_over_C"]["pass"]


cases = []


def case(name, gid, registered, edit, expect_pass=False):
    jm, dc = copy.deepcopy(JM), copy.deepcopy(DC)
    edit(jm, dc)
    g, label = evaluate(jm, dc)
    x = g[gid]
    val = x["value"]
    if gid == "G14-PRE":
        val = {"failing": x["label"], "largest_rel": max(r["rel"] for r in val["rows"].values()),
               "band_dnll": val["band_dnll"]["dnll"], "E_over_C": val["E_over_C"]["E_over_C"]}
    if gid.startswith("G-GEN"):
        val = {"rejected_draws": len(val), "G-DRAWS:R valid": g["G-DRAWS:R"]["value"]["valid"]}
    row = {"case": name, "gate": gid, "registered_input": registered, "gate_value": val, "gate_pass": x["pass"],
           "label": label, "as_expected": x["pass"] == expect_pass}
    cases.append(row)
    return row


def scale_cD(f):
    def edit(jm, dc):
        dc["c_D"]["band"] *= f
        dc["c_D"]["band_dup"] *= f
    return edit


haar_max = max(DC["c_D_draws"]["haar"])
case("G-SCALE: band cost set to the Haar maximum (ratio 1.0)", "G-SCALE", "infra/pg/test_realizednull_core.py::test_scale_band_equals_haar",
     lambda jm, dc: dc["c_D"].update(band=haar_max, band_dup=haar_max))
case("G-SCALE: every Haar cost 0 (ratio undefined)", "G-SCALE", "test_scale_haar_zero",
     lambda jm, dc: dc["c_D_draws"].update(haar=[0.0] * len(dc["c_D_draws"]["haar"])))
case("G-SCALE: band cost x 1.25 (ratio 5.16) passes", "G-SCALE", "room to pass (not registered)", scale_cD(1.25), True)
case("G-SCALE: band cost x 1.2109 (ratio 4.99996) fails", "G-SCALE", "floor boundary", scale_cD(4.99996 / 4.12903176832778))
case("G-SCALE: band cost x 1.2110 (ratio 5.0001) passes", "G-SCALE", "floor boundary", scale_cD(5.0001 / 4.12903176832778), True)


def gen_all(f, first=None):
    def edit(jm, dc):
        for gd in jm["gen_D"]["rt"]:
            gd["N_sum"] = f * gd["target_sum"]
        if first is not None:
            jm["gen_D"]["rt"][0]["N_sum"] = first * jm["gen_D"]["rt"][0]["target_sum"]
    return edit


case("G-GEN:rt: every RT draw's D ratio set to 1.0 passes", "G-GEN:rt", "room to pass (not registered)", gen_all(1.0), True)
case("G-GEN:rt: as above, draw 0 at 1.06", "G-GEN:rt", "infra/pg/test_realizednull_core.py::test_gen_rejects_overfit_match",
     gen_all(1.0, 1.06))
case("G-GEN:rt: every RT draw at 0.951 passes", "G-GEN:rt", "bound boundary", gen_all(0.951), True)
case("G-GEN:rt: every RT draw at 0.949 fails", "G-GEN:rt", "bound boundary", gen_all(0.949))


def g14(arm, f):
    def edit(jm, dc):
        jm["ppl_R"][arm] *= f
        g14_record(jm)
    return edit


case("G14-PRE: topsigma32 ppl x (1 - 0.0015), away from its reference", "G14-PRE",
     "infra/vast/cells/test_realizednull_q14.py::test_g14pre_fails_on_a_planted_wrong_number (0.15% shift)",
     g14("topsigma32", 1 - 0.0015))
case("G14-PRE: topsigma32 ppl x 1.0015, toward its reference (the run sits 6.74e-4 below it), passes", "G14-PRE",
     "same 0.15% shift, other direction", g14("topsigma32", 1.0015), True)
case("G14-PRE: none ppl x 1.0009 passes", "G14-PRE", "same test, its passing line", g14("none", 1.0009), True)
case("G14-PRE: band ppl x exp(0.0021)", "G14-PRE", "same test, band ΔNLL + 0.0021", g14("band", math.exp(0.0021)))


def plant_id(arm, w):
    def edit(jm, dc):
        y = Yf[arm].copy()
        y[w - wf[0]] += 2e-3
        dc["id_max"][arm] = float(abs(y).max())
    return edit


case("G-ID1: Y(ident_zero) at window 150 + 2e-3 nats/token", "G-ID1",
     "infra/pg/test_realizednull_core.py::test_identity_gate_rejects_leaky_hook", plant_id("ident_zero", 150))
case("G-ID3: Y(ident_mean) at window 150 + 2e-3 nats/token", "G-ID3", "test_identity_gate_rejects_leaky_hook",
     plant_id("ident_mean", 150))
case("G-ID2: c_D(band_dup) = 1.03 c_D(band)", "G-ID2", "infra/pg/test_realizednull_core.py::test_id2_nondeterministic",
     lambda jm, dc: dc["c_D"].update(band_dup=1.03 * dc["c_D"]["band"]))
case("G-POS: c_D(topenergy32) = 0.05 (< 10 x Haar max 0.0532)", "G-POS",
     "infra/pg/test_realizednull_core.py::test_pos_control_dead", lambda jm, dc: dc["c_D"].update(topenergy32=0.05))
case("G-POS: c_D(topenergy32) = NaN", "G-POS", "test_pos_control_nan",
     lambda jm, dc: dc["c_D"].update(topenergy32=float("nan")))
case("G-POS: c_D(topenergy32) = 25 (> 20 ceiling)", "G-POS", "test_pos_control_nan (ceiling line)",
     lambda jm, dc: dc["c_D"].update(topenergy32=25.0))

# Part B: the analysis script's synthetic cases (PG1-shaped runs, both phases each)
SYN = ["G-SCALE", "G-GEN one draw", "G-DRAWS:R", "G-ID1 on 98-195", "G-ID3 on 98-195", "G-ID2", "G-POS"]
buf = io.StringIO()
synthetic = []
root = pathlib.Path(tempfile.mkdtemp(prefix="s5d_synthetic_"))
journal = A._journal_repo(root)
for name in SYN:
    with redirect_stdout(buf):
        r = A.run_case(name, root, journal)
    synthetic.append({k: r[k] for k in ("case", "gate", "expected", "reached", "notes", "gate_result", "ok")})

out = {"what": __doc__.split("\n\n")[0], "baseline_real_inputs": base, "part_A_real_inputs": cases,
       "part_A_all_as_expected": all(c["as_expected"] for c in cases),
       "part_B_synthetic": synthetic, "part_B_all_ok": all(s["ok"] for s in synthetic),
       "G14-PRE_synthetic": "none in scripts/realizednull_analyze.py CASES (PG1 family); cell test "
                            "infra/vast/cells/test_realizednull_q14.py -k g14pre: 3 passed (run separately, S5d)"}
sha = L.write("gate_failures.json", out)
print("baseline:", base["label"], "| equals verdict.json:", base["label_equals_verdict_json"],
      "| gate flags equal:", base["every_gate_pass_flag_equals_verdict_json"], base["gates_differing"])
for c in cases:
    print(("ok " if c["as_expected"] else "BAD"), c["case"], "->", "pass" if c["gate_pass"] else "FAIL", "|", c["label"])
for s in synthetic:
    print(("ok " if s["ok"] else "BAD"), "synthetic", s["case"], s["gate"], s["gate_result"], "|", s["reached"])
print("gate_failures.json sha256", sha)
