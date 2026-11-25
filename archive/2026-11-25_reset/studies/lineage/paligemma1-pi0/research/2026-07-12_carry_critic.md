# CARRY — adversarial critic (artifact-level verification of the result doc)

Critic pass over `2026-07-12_carry_result.md` (claims) + `2026-07-12_carry_journal.md`
(E1–E14). Every headline number re-fetched from `s3://pg-lineage-769063704696/results/carry_*`
and RE-COMPUTED, never read from prose. R12/B2 skipped (still running). Creed: a caught error is
a WIN, reported plainly.

Tags: **[CONFIRMED-OK]** = number matches its artifact; **[ERROR]** = number does not match;
**[OVERCLAIM/CONFOUND]** = interpretation overreaches its evidence.

---

## 1. [CONFIRMED-OK] R1 — Gate-0 anchor, preflight, re-salt
Artifact `carry_gate0/out/gate0.json`.
- `ppl_anchor.ppl = 22.42582860877315` **==** `ref = 22.42582860877315` — exact to the digit. ✓
- `preflight`: banked 0.8458333, reproduced 0.8458333, **delta = 0.0**, n = 800. ✓ (doc: "delta 0.0")
- `resalt_audit` agreements: vqav2 0.4773, textvqa 0.508, coco_captions 0.4907, refcoco 0.518 —
  **all ∈ (0.4, 0.6)**. Doc range "0.477–0.518" ✓.

## 2. [ERROR] R1 — "|act| at 738 = 472× the median at L0" is a factual misstatement (minor)
Artifact `gamma_sink_readout`:
- L0: `max_abs[738] = 472.0`, `median_abs = 13.1875` → ratio = **35.8×**, NOT 472×. The value
  472 is the ABSOLUTE activation, not a multiple of the median.
- L9: `max_abs[738] = 2976.0`, `median_abs = 2.6875` → ratio = **1107×**. Doc's "1106× at L9" is
  CORRECT (this one IS a median-multiple).
- So the R1 sentence "472× the median at L0, 1106× at L9" is internally inconsistent: at L0 it
  quotes the absolute value as if it were a median-multiple; at L9 it quotes the true median-
  multiple. Traces to journal E6 ("472× at L0, 2976× at L9 (1106× the median)") where "×" was
  used loosely for the L0 absolute value. Substance (738 dominant, grows with depth) is fine;
  the "472× the median" phrasing overstates the L0 ratio by ~13×.
- Minor cosmetic: R1 lists coords "738, 674, 604, 2015" — this is the L9/W2 sink set
  `[738,674,2015,604,...]` with 604↔2015 order swapped; L0's actual top coords are `[738,604,674,1120]`.

## 3. [CONFIRMED-OK] R2 — the MDE headline, rc summary
Artifact `carry_c_sealed/out/metrics.json → rc`:
- `dcarry = 0.11303` (doc +0.113 ✓); `ci95 = [0.08637, 0.16077]` — **excludes 0** ✓ (doc [+0.086,+0.161]).
- `median_gf_stiff = 0.75831` (doc 0.758 ✓); `median_gf_flat = 0.88971` (doc 0.890 ✓).
- `stiff_beats_band = true`, `flat_beats_band = false`, `verdict = H_partial`, `n_scored = 12`,
  `n_void = 6`. ✓ VOID FTs = {nlvr2, refcoco-seg, rsvqa-hr, rsvqa-lr, scicap, screen2words} —
  **exactly** the 6 predicted range-failers. ✓

## 4. [CONFIRMED-OK] R2 — the "12/12 unanimous" claim is EXACTLY true (recomputed per-FT)
Recomputed from the 12 scored cells (`stiff.gain_frac` vs `max(randA@0..2)`, `flat.gain_frac` vs
`max(randB@0..2)`):
- **stiff > randA_max: 12/12** (unanimous, not 11/12). ✓
- **flat < randB_max: 12/12** (flat never beats its band). ✓
- median gf_stiff 0.7583, median gf_flat 0.8897 — reproduce rc exactly.

Robustness beyond the summary flag (stiff and flat vs the individual seed min/med/max):
- **stiff beats randA on EVERY seed statistic (min, median, max): 12/12 each.** The enrichment is
  not a max-cherry-pick; stiff even clears the WEAKEST random draw for all 12. Strong result.
- flat is below randB **median 11/12** and below randB **min 9/12** (only vqav2, aokvqa-da,
  coco35l sit inside/above the random band's lower part). So flat-depletion is genuine, not merely
  "below the max." The summary `flat_beats_band = false` (a flat > randB_max test) is a weak bar,
  but the underlying per-seed data confirms real depletion.

## 5. [CONFIRMED-OK] R2 — stiff_energy_fraction across 24 FTs
Artifact `carry_c_assign/out/metrics.json → assign[*].stiff_energy_fraction`:
- min 0.3387, max 0.3808, **median 0.3521**, chance floor `679/2048 = 0.33154`. Doc "0.339–0.381
  (median 0.352) vs 679/2048 = 0.332 chance floor" ✓. The stiff mass is ~6% relatively enriched by
  energy — "essentially chance," as stated. (n_range_passing = 18; discovery FTs and sealed split
  match E9.)

## 6. [CONFIRMED-OK] Setup — carry_scope
Artifact `carry_scope/out/metrics.json`:
- `split.k_stiff = 679`, `d = 2048` → flat = 1369 ✓; `trace_share_at_k = 0.50013` (doc "50% of
  tr(Q)" ✓); `chance_energy_floor_kd = 0.33154` ✓.
- `materialization_max_rel_err = 1.15e-15` — dense Q vs closed-form agree far below the doc's
  "< 1e-8" claim ✓. `metric.n_spikes = 2` (doc "2 spikes") ✓. 8 promoted spikes match carry_p.
- (ρ = 0.927 completion fidelity and the K-FAC ρ = 0.103 kill are SPECTER-arm numbers, not
  recomputable from CARRY artifacts — accepted as cross-arm references.)

## 7. [CONFIRMED-OK] R3 — discovery→sealed stability
Artifact `carry_c_disc/out/metrics.json`:
- `rc.dcarry = 0.02178` (doc +0.022 ✓); `ci95 = [−0.02960, +0.13134]` covers 0 ✓;
  `stiff_beats_band = true`, `flat_beats_band = false`. Per-FT recompute: 6/6 stiff > randA_max,
  0/6 flat > randB_max. Every entry in the E10 discovery table (science-qa … gqa,
  gf_stiff/gf_flat/randA_max/randB_max) reproduces to the printed precision. Non-additivity:
  aokvqa-mc 0.209+0.240 = 0.449 (subadditive), gqa 0.815+0.756 = 1.571 (superadditive) — doc
  "[0.45, 1.6]" ✓.

## 8. [CONFIRMED-OK] R4 — carry_p per-spike sink fractions + H_mixed
Artifact `carry_p/out/metrics.json`:
- `rp.sink_fracs = [0.0602, 0.0458, 0.1049, 0.5205, 0.4023, 0.8270, 0.1884, 0.8470]` — matches the
  doc list "[0.06, 0.046, 0.105, 0.52, 0.40, 0.83, 0.19, 0.85]" element-for-element ✓.
- `rp.verdict = H_mixed`, `n_content = 4` (< 6 threshold), `n_sink_loaded = 2` (< 4 threshold) —
  neither fires ✓.
- Top-3 by curvature (eval/λ): u_dc (0.060), sin4-idx0 (0.046), dc-idx1 (0.105); the two sink-loaded
  (0.827, 0.847) are the lowest-curvature spikes (idx5, idx7). The λ-graded ordering claim holds ✓.
- **Minor [ERROR] (rounding):** doc says the 3 highest-λ spikes are "content-clean (sink_frac ≤ 0.10)",
  but the third (dc-idx1) is **0.1049 > 0.10**. The doc's own array prints 0.105, so it is internally
  inconsistent with its "≤ 0.10" phrasing. Does not affect the substance (dominant curvature is
  content-positioned; SPECTER's u_dc reading is clean at 0.060).

## 9. [CONFIRMED-OK] R5 — isoperimetry (carry_n_ab / rn_b)
Artifact `carry_n_ab/out/metrics.json → rn_b`:
- L0_all `cv_ratio = 62.80`, `c_hat = 11.26` (doc 62.8×/11.3 ✓); L0_text 17.96/1.865 (doc 18.0/1.87 ✓);
  L14_all 38.96/45.40 (doc 39.0/45.4 ✓); L14_text 6.92/0.381 (doc 6.9/0.38 ✓). All verdicts
  `H_non-isoperimetric`. L14_text ĉ = 0.38 < 2 (tail leg passes) ✓; every reported ratio ≫ 2×.

## 10. [CONFIRMED-OK] R7/R8 — carry_n_cd
Artifact `carry_n_cd/out/metrics.json`:
- `rn_c`: 144 heads, `n_sink_heads = 0`, `verdict = VOID-no-sink-heads`, `median_qk_curv = 9.51e-9`
  (doc ~1e-8/9.5e-9 ✓). Recomputed from head_rows: **max attn_sink_frac = 0.5276 at L3h4** (doc
  0.528, E14 "L3h4" ✓), median 0.2136 (doc 0.214 ✓), **0 heads ≥ 0.9** ✓.
- `rn_d`: `top_ggn = 6.181e-5`, `top_hess = 8.144e-5`, **ratio = 0.7589** (doc 0.759 ✓),
  `verdict = descriptive`. GGN underestimates by 1.32× (24% gap) ✓.

## 11. [CONFIRMED-OK] R9 — error families (carry_e)
Artifact `carry_e/out/metrics.json`:
- `re.rho = 0.23810` (doc 0.238 ✓), `verdict = H_families-escape`, `span_ratio = 18.40` (doc 18.4× ✓),
  `p_value = 0.2918` (doc 0.29 ✓).
- `quarot`: raw 0.4532 → incoherent 0.6800, **`reduction = −0.22684`** — sign correct: incoherence
  INCREASED damage by +0.227 (doc "0.453 → 0.680, +0.227", reduction −0.227) ✓.
- `lp_exponents`: quant_perm **2.600 > 2**, quant_qshuffle **2.519 > 2** ✓; quant_signflip 1.504,
  rotated_error 1.065, quant_incoherent 1.159, gaussian_iid 1.781, sae_error 0.0, quant = null
  (non-mono) — all match E12 ✓.
- All 8 per-family damage values (log1p_dppl at headline amp) match the E12 table exactly: quant
  0.453, rotated 0.577, incoherent 0.680, signflip 0.913, sae 1.351, perm 2.024, qshuffle 2.648,
  **gaussian_iid 8.340 (most malignant)** ✓. gaussian_iid q_pred 4.63e-3 ≈ 17× the structured
  ~2.6e-4 (doc "18×") ✓.

## 12. [CONFIRMED-OK] R10 — sink/gauge controls (carry_w2)
Artifact `carry_w2/out/metrics.json`:
- `rw2_rotation`: `verdict = H_instrument-certified`, `max_rel_err = 3.571e-6` (doc u_dc rel 3.6e-6 ✓),
  `rel_ppl = 3.997e-9` (doc 4.0e-9 ✓).
- `sink_triple`: mean_sub log1p_dppl −0.4110 / dvqa +0.00167 (doc −0.411 / +0.002 ✓); zero
  1.1503 / −0.565 (doc +1.150 / −0.565 to floor ✓, base_vqa 0.565); rms_preserving 0.9806
  (doc +0.981 ✓).
- `rw2_meansub`: meansub_over_band 14.913 (doc 14.9× ✓), zero_over_band 41.734 (doc 41.7× ✓),
  seed_band 0.02756 (doc 0.0276 ✓), `verdict = H_deviates` ✓.
- `random_token`: persistence_ratio 3.250 (doc 3.2× ✓), real 2964 / random 9632 (doc ✓).

## 13. [CONFIRMED-OK] R11 — intruder census (carry_d2)
Artifact `carry_d2/out/metrics.json`:
- `rd2.median_counts = {0.6:0, 0.7:0, 0.8:0, 0.9:0}` — all 0 ✓; `verdict = H_full-FT-clean`,
  n_fts = 24.
- `null_rows`: every (site × ε) entry = **10** (10/10 intruders on the entry-shuffled base) ✓.
- Right tail recomputed from `per_ft_counts`: max per-FT count 47 (ε 0.6) → 126 → 250 → **434**
  (ε 0.9). Doc "47→434" ✓.

## 14. [CONFIRMED-OK] "stiff enriched" is fairly stated (the RELATIVE-to-matched-null framing checks out)
The doc does NOT hide that Δcarry is positive because flat's raw gain-fraction (0.890) exceeds
stiff's (0.758). It attributes this to energy (flat holds 65%, stiff 35%) and pins the enrichment
claim to the matched-rank random nulls. Verified this is exactly what the flags measure:
`stiff_beats_band` = stiff(679-dim) vs a random 679-dim eigen-subset (randA); `flat_beats_band` =
flat(1369-dim) vs its complement (randB, 1369-dim). Both comparisons are **internally matched-rank**.
Function-per-energy: stiff 0.758/0.35 = 2.17 vs randA 0.52/0.33 = 1.58 — stiff wins even after
normalizing for its 2% energy edge. Fair.

## 15. [CONFIRMED-OK — attack fails] The randA/randB rank-asymmetry does NOT undermine the headline
This was the sharpest pre-registered attack: randA = 679 dims, randB = 1369 dims, so randB captures
more energy by size, making "flat doesn't beat randB" potentially trivial. Verdict after recompute:
**the attack fails; the stiff-enriched headline survives.**
- Each comparison is matched-rank *internally*: stiff(679) vs randA(679); flat(1369) vs randB(1369).
  The rank difference is BETWEEN the two comparisons, not within either, so it cannot manufacture
  either result.
- Energy is near-matched within each: stiff 35% vs randA ≈33%; flat 65% vs randB ≈67%. randB even
  has ~2% MORE energy than flat, which works slightly AGAINST the finding — yet flat still loses by
  margins far larger than 2% (e.g. ocrvqa flat 0.328 vs randB_median 0.666 — half).
- The two results are logically DUAL and mutually reinforcing: randB (a random 1369-subset) contains
  ~454 of the top-679 stiff directions, while flat (bottom-1369) contains ZERO of them — so flat <
  randB is the direct consequence of function living in the top directions, i.e. the same fact that
  makes stiff > randA. Not a size artifact; it is the mechanism.
- The stiff side is the cleaner leg (12/12 beating even the MIN random draw), so the headline rests
  on the strong comparison, not the weak one.

## 16. [OVERCLAIM/CONFOUND] "bounds S10" glosses the weight-Hessian vs activation-GN space difference
The doc's one-sentence headline and R2 assert CARRY "bounds S10 (top-curvature carries zero function
per-step) on accumulated writes." The doc DOES name the regime difference (S10 is per-step; CARRY is
accumulated ΔW) and frames it as settling a transfer caveat Arm L pre-flagged (S10.C0/C3) — that part
is careful. What it does NOT surface at the point of the claim is the **space/operator difference**:
S10 concerns top-curvature directions of the per-step LOSS HESSIAN in WEIGHT space; CARRY's stiff/flat
split is defined by the SPECTER operator Q — an ACTIVATION-space GN/Fisher operator at (L0, dc, ppl) —
applied to the residual-facing projection of accumulated ΔW. R8/N(d) bridges only the GN-vs-Hessian
gap at the TOP eigenpair in ACTIVATION space (ratio 0.76), not the weight-space object S10 studies.
So "top-curvature carries MORE than zero function" and S10's "carries zero per-step" are measured with
different operators in different spaces as well as different regimes. The claim is defensible as a
transfer-scope statement but the "bounds S10" phrasing reads stronger than the bridge supports;
the space/operator caveat belongs beside it (the doc's Caveats note the single-site L0 metric but not
the weight-vs-activation operator mismatch relative to S10). Medium-low severity — hedged elsewhere,
but the headline should carry the qualifier.

---

## Tally
- **[CONFIRMED-OK]: 13** — R1 anchor/preflight/resalt (#1), R2 rc summary (#3), R2 12/12 unanimity
  recomputed (#4), R2 stiff_energy (#5), scope k_stiff/tr(Q) (#6), R3 discovery (#7), R4 carry_p
  (#8), R5 isoperimetry (#9), R7/R8 (#10), R9 error-families (#11), R10 W2 (#12), R11 D2 (#13),
  stiff-enriched-fairly-stated (#14). Plus the randA/randB attack resolved in the doc's favour (#15).
- **[ERROR]: 2 (both minor/rounding)** — R1 "472× the median at L0" (true L0 ratio 35.8×; 472 is the
  absolute value) (#2); R4 top-3 spikes "sink_frac ≤ 0.10" while one is 0.105 (#8 sub-note).
- **[OVERCLAIM/CONFOUND]: 1** — "bounds S10" does not acknowledge the weight-Hessian vs activation-GN
  space/operator difference (#16).

## Single most important finding
**The headline survives its sharpest attack.** The randA/randB rank asymmetry (679 vs 1369) does NOT
undermine "stiff is functionally enriched vs a matched-rank random subspace": each comparison is
internally matched-rank, energy is near-matched within each (and the ~2% imbalance works *against*
the flat finding, not for it), and the stiff/flat results are logically dual — flat < randB is the
direct consequence of the same fact that gives stiff > randA. The stiff enrichment is the strong,
robust leg (12/12 beating even the minimum of 3 random draws; unanimity is exactly 12/12, not 11/12).
The only interpretive soft spot is the "bounds S10" framing, which names the per-step→accumulated
regime gap but not the weight-Hessian→activation-GN space gap; every quantitative claim in R1–R11
reproduces from its artifact (two minor rounding/phrasing slips aside).
