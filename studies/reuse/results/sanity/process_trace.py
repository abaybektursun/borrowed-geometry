"""Process sanity check: trace quoted numbers from RESULTS.md (Results 24-37) and the ALWAYSON RESULTS.md to banked artifacts.
Read-only. Run from the worktree root: python3 -I studies/reuse/results/sanity/process_trace.py
Each row: the quoted text, the artifact key, the artifact value, and whether it matches at the printed precision."""
import json
import pathlib
import numpy as np

R = pathlib.Path("studies")
J = lambda p: json.loads((R / p).read_text())
vb = J("reuse/results/birth/verdict_birth.json")
bn = J("reuse/results/birth/before_nulls.json")
ex = J("reuse/results/birth/explore_rhoP_O.json")
vd = J("reuse/results/dating/verdict_dating.json")
v5 = J("reuse/results/dating/amend5b/verdict_dating.json")
jo = J("reuse/results/dating/explore_jo.json")
xr = J("reuse/results/dating/read/exploratory_read.json")
r5 = J("reuse/results/dating/recount_fable_dating_5b.json")
va = J("alwayson/results/verdict/verdict.json")
ma = J("alwayson/results/1/metrics.json")

rows = []


def row(n, quote, where, got, want, tol):
    ok = all(abs(g - w) <= tol for g, w in zip(np.atleast_1d(got), np.atleast_1d(want)))
    rows.append((n, quote, where, [round(float(g), 4) for g in np.atleast_1d(got)], "MATCH" if ok else "MISMATCH"))


iv = lambda d: (d["value"], d["lo"], d["hi"])
# SPEC4, Results 24-31
row(1, "R25 I' at birth 0.207 [0.156, 0.291]", "verdict_birth.json rules.R1c.I", iv(vb["rules"]["R1c"]["I"]), (0.207, 0.156, 0.291), 5e-4)
row(2, "R25 null' at birth 0.012 [0.002, 0.024]", "verdict_birth.json rules.R1c.null", iv(vb["rules"]["R1c"]["null"]), (0.012, 0.002, 0.024), 5e-4)
row(3, "R26 unexcluded I at T_15 0.375 [0.303, 0.446]", "verdict_birth.json reported.I_beside_I_prime.I_T15_primary_bank",
    iv(vb["reported"]["I_beside_I_prime"]["I_T15_primary_bank"]), (0.375, 0.303, 0.446), 5e-4)
row(4, "R26 unexcluded full-side null 0.163 [0.110, 0.220], p95 0.468", "before_nulls.json T15_full_side_unexcluded",
    iv(bn["T15_full_side_unexcluded"]) + (bn["T15_full_side_unexcluded"]["p95"],), (0.163, 0.110, 0.220, 0.468), 5e-4)
row(5, "R27 M2 difference 0.053 (0.003 over the 0.05 line)", "verdict_birth.json rules.M2.difference", vb["rules"]["M2"]["difference"], 0.053, 5e-4)
row(6, "R27 M1 0.011 [0.004, 0.033]", "verdict_birth.json rules.M1", iv(vb["rules"]["M1"]), (0.011, 0.004, 0.033), 5e-4)
row(7, "R24 exclusion failing input 2,665 of 43,800", "verdict_birth.json gates.exclusion.failing_input_*",
    (vb["gates"]["exclusion"].get("failing_input", {}).get("value", np.nan) if isinstance(vb["gates"]["exclusion"].get("failing_input"), dict) else np.nan,
     vb["gates"]["exclusion"]["failing_input_n_members"]), (2665, 43800), 0.5)
row(8, "R29 S1 s' 0.120 [0.080, 0.160] against p95 0.060", "verdict_birth.json rules.S1",
    iv(vb["rules"]["S1"]["s"]) + (vb["rules"]["S1"]["null_s"]["p95"],), (0.12, 0.08, 0.16, 0.06), 5e-4)
row(9, "R30 rho_P 0.95 [0.85, 1.11] primary", "verdict_birth.json reported.part_a.primary.rho_P", iv(vb["reported"]["part_a"]["primary"]["rho_P"]),
    (0.95, 0.85, 1.11), 5e-3)
prim = [x["rel"] for x in ex if x["set"] == "primary"]
row(10, "SPEC5 s0 / journal 14:25: ratio of ratios 0.77 (primary, 149), under 1 in 113 of 149", "explore_rhoP_O.json median of rel (recomputed here)",
    (np.median(prim), sum(x < 1 for x in prim), len(prim)), (0.77, 113, 149), 5e-3)
# SPEC5, Results 32-37
a = vd["gates"]["anchor"]
row(11, "R32 anchor median 0.0026, max 0.028, 17 over", "verdict_dating.json gates.anchor", (a["median_abs_diff"], a["value"], a["n_over_tol"]), (0.0026, 0.028, 17), 5e-4)
bc = v5["gates"]["scale"]["bank_comparison"]["by_t"]
row(12, "R32 bank vs job scale: median 0.48 at T_1, 0.16 at T_4, 0.055 at T_8; 171 over 5% at T_1, 97 at T_8, 16 at T_15",
    "amend5b gates.scale.bank_comparison.by_t", (bc["T_1"]["median_rel_diff"], bc["T_4"]["median_rel_diff"], bc["T_8"]["median_rel_diff"],
                                                  bc["T_1"]["n_over_5pct"], bc["T_8"]["n_over_5pct"], bc["T_15"]["n_over_5pct"]), (0.48, 0.16, 0.055, 171, 97, 16), 5e-3)
row(13, "R33 D1 (5b) 0.497 [0.423, 0.577] 74/149; 0.560 [0.449, 0.659] 51/91", "amend5b rules.D1 primary/fresh",
    iv(v5["rules"]["D1 primary"]) + iv(v5["rules"]["D1 fresh"]) + (v5["rules"]["D1 primary"]["n_with_doubling"], v5["rules"]["D1 fresh"]["n_with_doubling"]),
    (0.497, 0.423, 0.577, 0.560, 0.449, 0.659, 74, 51), 5e-4)
row(14, "R33 D1 from T_9 only 0.19 [0.12, 0.26] and 0.20 [0.12, 0.28] (labelled seed 1)", "read/exploratory_read.json X2_room.*.D1_pairs_from_T9_only_valid_from_T9 (the read, seed 2)",
    iv(xr["X2_room"]["primary"]["D1_pairs_from_T9_only_valid_from_T9"]) + iv(xr["X2_room"]["fresh"]["D1_pairs_from_T9_only_valid_from_T9"]),
    (0.19, 0.12, 0.26, 0.20, 0.12, 0.28), 6e-3)
g = jo["primary"]["two_step_gain_at_tb"], jo["fresh"]["two_step_gain_at_tb"]
row(15, "R34 J/O* two-step gain 1.27 [1.15, 1.42] and 1.16 [1.04, 1.32]; J below O* 81%, 85%", "explore_jo.json *.two_step_gain_at_tb, share_J_below_O_at_tb",
    iv(g[0]) + iv(g[1]) + (jo["primary"]["share_J_below_O_at_tb"], jo["fresh"]["share_J_below_O_at_tb"]), (1.27, 1.15, 1.42, 1.16, 1.04, 1.32, 0.81, 0.85), 6e-3)
row(16, "R35 D3 8/149 0.054 [0.021, 0.092]; 2/91 0.022 [0.000, 0.058]", "amend5b rules.D3 primary/fresh", iv(v5["rules"]["D3 primary"]) + iv(v5["rules"]["D3 fresh"]),
    (0.054, 0.021, 0.092, 0.022, 0.0, 0.058), 5e-4)
row(17, "R35 argmax before t_b-1 in 122/149 and 79/91; D3 ceiling 0.18 and 0.13", "read/exploratory_read.json X2_room",
    (xr["X2_room"]["primary"]["n_argmax_before_tb_minus_1"], xr["X2_room"]["fresh"]["n_argmax_before_tb_minus_1"], xr["X2_room"]["primary"]["D3_ceiling"],
     xr["X2_room"]["fresh"]["D3_ceiling"]), (122, 79, 0.18, 0.13), 5e-3)
row(18, "R32 valid shares 0.955 T_9, 0.992 T_10, 1.0 T_11", "amend5b gates.scale.valid_share_by_t",
    tuple(v5["gates"]["scale"]["valid_share_by_t"][k] for k in ("T_9", "T_10", "T_11")), (0.955, 0.992, 1.0), 5e-4)
# ALWAYSON
row(19, "AO R2 A1 11 of 128; C_rand 1.31 (max 4)", "verdict.json counts.A1, C_rand_T1_mean; metrics results.C_rand",
    (va["counts"]["A1"], va["counts"]["C_rand_T1_mean"], max(ma["results"]["C_rand"]["T1"]["counts"])), (11, 1.31, 4), 5e-3)
row(20, "AO R1 split-half Jaccard 0.946; range 10.4, 11.3", "verdict.json gates.split_half, gates.range",
    (va["gates"]["split_half"]["value"], va["gates"]["range"]["value"]["15"], va["gates"]["range"]["value"]["19"]), (0.946, 10.4, 11.3), 6e-2)
sp = va["rules"]["B2"]["intervals"]
row(21, "AO R5 Spearman |abar| -0.28 [-0.32,-0.25], -0.33 [-0.36,-0.29]; colnorm +0.30, +0.55", "verdict.json rules.B2.intervals",
    tuple(sp["15/abs_abar"]) + tuple(sp["19/abs_abar"]) + (sp["15/colnorm"][0], sp["19/colnorm"][0]), (-0.28, -0.32, -0.25, -0.33, -0.36, -0.29, 0.30, 0.55), 6e-3)
rk = ma["results"]["ranks"]
row(22, "AO R2 percentile medians 0.80 and 0.73; 18 and 25 below median", "metrics.json results.ranks (recomputed here)",
    (np.median([x["pct_abar"] for x in rk["15"]]) / 100, np.median([x["pct_abar"] for x in rk["19"]]) / 100,
     sum(x["pct_abar"] < 50 for x in rk["15"]), sum(x["pct_abar"] < 50 for x in rk["19"])), (0.80, 0.73, 18, 25), 6e-3)
t2 = va["T2_per_block"]
row(23, "AO R3 block 23 holds 330 of 860, block 15 20, block 19 75; 80% in last six", "verdict.json T2_per_block; metrics results.T2_share_last6",
    (t2[23], sum(t2), t2[15], t2[19], ma["results"]["T2_share_last6"]), (330, 860, 20, 75, 0.80), 5e-3)
pm = [x for b in ("15", "19") for x in rk[b]]
row(24, "AO R2 mean|a|: 25 of 128 in their block's top 1% (read)", "metrics.json results.ranks pct_m (recomputed here: rank_m < 36)",
    sum(x["rank_m"] < 36 for x in pm), 25, 0.5)

w = max(len(r[1]) for r in rows)
for n, q, wh, got, st in rows:
    print(f"{n:>2} {st:8} {q}\n            <- {wh} = {got}")
print("\nNot resolvable to any banked artifact (prose only):")
print(" - R27 / REVIEW_birth F2 / NOTE / NEXT / POST_full: the remainder's joint interval [0.025, 0.085] (seed 1), the read's [0.022, 0.077],")
print("   and '40 to 53% of draws under the 0.05 line': no json/txt in results/birth holds them; READ_birth.md was left in the session scratchpad.")
print(" - R33/R34 (and REVIEW_dating table): the seed-1 mean-scale intervals 0.584 [0.514, 0.654], 0.637 [0.531, 0.742], J ratio 1.18 [1.12, 1.30]:")
print("   only the read's seed-2 values are banked (read/READ_dating.md E1: 0.584 [0.512, 0.650], 0.637 [0.529, 0.736]); the coordinator's seed-1 code is not committed.")
print(" - Row 14: the T_9-on intervals quoted as seed 1 resolve only to the read's seed-2 values (points equal, upper ends 0.253/0.272 vs 0.26/0.28).")
