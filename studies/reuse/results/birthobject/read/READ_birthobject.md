# SPEC8 (birth object, third case set): different-model read, 2026-11-03

Short answer: the frozen readings recompute from the bank (E1 not separated, E2 refuted, E3 refuted, E4 not refuted, every gate passing under the spec's 0.90 line), but the write-up cannot be closed as written. It describes the layers 4 to 30 stratum as "the population the first two sets came from". In fact all 59 of those cases share a document, and the first two sets had none. The low-layer lead's gain number, 1.46, comes from a stricter entering rule than the spec's; under the spec's rule it is 1.14 [0.90, 1.69]. And "under its own scale neither cluster moves" is contradicted by O*'s 0.90 [0.82, 0.96].

Reader: Opus 5.5. Read only on the bank `birthobject/1/` and the items; no model was run. Scripts and outputs are all in this directory:

| file | what it does |
|---|---|
| `read_recount.py` → `read_recount.json`, `read_recount.stdout` | independent recount, seed 2, no study code imported: s_P, g_L, validity, live, J/O*, E1 to E4, gain under both entering rules, aligned medians, every stratum with within-stratum nulls |
| `read_checks.py` → `read_checks.json`, `read_checks.stdout` | E2 seed sweep and seed-free E2; calendar-matched null; per-context locking; starting level; gain with sign changes; scale statements; jump calendar |
| `read_checks2.py` → `read_checks2.stdout` | within-case J/O* trend; E1 positive control (planted breaks) |
| `read_candidates.py` → `read_candidates.stdout` | layer 0 to 3 UNITE jobs outside the set (reads UNITE's `j4c_items.json`, sha256 checked) |
| `rerun/` | the verdict script rerun on the bank, plus its five failing inputs, with exit codes |

`_rows_cache.npy` is read_recount's per-case cache for the two check scripts.

## 1. Recount: verdict (seed 0), recount (seed 1), this read (seed 2)

The verdict script rerun on the bank reproduces `verdict_birthobject.json` exactly: 0 differing values outside artifact paths. It exits 0; the five failing inputs each exit 1 (`rerun/exit_codes.txt`).

| quantity | verdict, seed 0 | recount, seed 1 | this read, seed 2 | difference explained |
|---|---|---|---|---|
| cases; live; neurons | 127; 127; 65 | 127; 127 | 127; 127; 65 | |
| valid share T_0, T_1, T_8, T_9, T_10, T_11, T_12 | 0.307, 0.677, 0.937, 0.945, 0.937, 0.976, 1.000 | same (2 decimals) | same | |
| E1 share within one step | 0.307 [0.225, 0.395] (39/127) | 0.307 [0.228, 0.395] | 0.307 [0.230, 0.395] | bootstrap seed |
| E1 null median; p95 | 0.236; 0.283 | 0.236; 0.283 | 0.236; 0.291 | the p95 sits on the step between 36/127 and 37/127 |
| E1 break before / after / at t_b | 99 / 23 / 5 | | 99 / 23 / 5; median break − t_b −3 | |
| E2 J concentration | 0.540 [0.494, 0.585] | 0.540 [0.493, 0.584] | 0.540 [0.495, 0.586] | |
| E2 mixed 3 J + 3 O* | 0.501 [0.450, 0.553] | 0.492 [0.431, 0.549] | 0.482 [0.421, 0.543] | one seeded draw per case |
| E2 difference | 0.038 [−0.020, 0.097] | 0.048 [−0.009, 0.106] | **0.058 [0.005, 0.110]** | the draw decides the reading (§4.1) |
| E2 O* own | 0.585 [0.526, 0.647] | 0.585 [0.523, 0.648] | 0.585 [0.525, 0.647] | |
| E2 different-cases null median; p95 | 0.343; 0.377 | | 0.343; 0.375 | |
| E3 layer scale J; O* (122) | 2.427 [2.050, 3.434]; 1.867 [1.704, 2.119] | 2.427 [2.050, 3.434]; 1.867 [1.692, 2.116] | 2.427 [2.050, 3.434]; 1.867 [1.674, 2.116] | bootstrap seed |
| E3 pole's median scale J; O* | 1.042 [0.937, 1.192]; 0.901 [0.816, 0.959] | | 1.042 [0.937, 1.188]; 0.901 [0.819, 0.956] | |
| E3 pole's mean scale J; O* | 1.178 [1.053, 1.412]; 0.921 [0.871, 0.972] | | 1.178 [1.053, 1.412]; 0.921 [0.871, 0.971] | |
| E4 modal pair; share; null p95; at pair into t_b | T_8; 0.110 [0.060, 0.171]; 0.189; 22 | T_8; 0.110; 0.189 | T_8; 0.110 [0.060, 0.171]; 0.189; 22 | |
| gain over elsewhere, spec rule (valid, mean O* > 0) | 1.052 [0.985, 1.266] (121) | | 1.052 [0.985, 1.266] (121) | |
| gain over elsewhere, strict rule (also mean J > 0) | | 1.128 [1.011, 1.286] (113) | 1.128 [1.021, 1.286] (113) | entering rule |
| gain into t_b, spec; strict | | —; 1.429 [1.191, 1.598] | 1.350 [1.135, 1.542]; 1.429 [1.188, 1.603] | entering rule |
| J/O* aligned, spec rule, −8 … +3 | 0.189, 0.261, 0.296, 0.349, 0.404, 0.359, 0.431, 0.418, 0.574, 0.755, 0.871, 0.890 | | same | |
| J/O* aligned, strict rule, −8 … −1 | | 0.40, 0.45, 0.41, 0.43, 0.53, 0.44, 0.48, 0.43 | 0.402, 0.454, 0.410, 0.433, 0.525, 0.441, 0.480, 0.427 | entering rule; differs at every negative offset |
| g_L pooled over layers, T_0; T_9; T_15 | 3.331; 0.0629; 0.00296 (metrics) | | 3.331; 0.0629; 0.00296 | |

**Which gain rule is the spec's.** SPEC8 §2 defines J/O* "on pairs where mean a_P over O* > 0 and s_P(t) > 0.01 s_P(T_15)", and §6 reports "SPEC5's" gain, which is `explore_jo.py`'s statistic. `explore_jo.py` enters checkpoints that are valid with mean O* > 0, with no condition on J. The verdict uses that rule, so the verdict's is the spec's.

The recount and `explore_strata.json` drop every checkpoint where mean J ≤ 0. The two rules part on exactly 8 cases, all at layers 0 to 3, where J/O*(t_b−2) < 0 < J/O*(t_b). The spec's rule gives these cases negative gains, which rank below every real fall. So cases where J/O* rises from below zero are scored as falls. The recount drops them. Counting them as the largest gains gives 1.171 [1.025, 1.498] on the whole set (`read_checks.stdout` [5]). The spec's construction has a defect in its sign handling. Its whole-set "not above 1" (lower end 0.985) holds only under that defect.

## 2. Strata: `explore_strata.json` (seed 1) against this read (seed 2)

The numbers in `explore_strata.json` reproduce to three decimals (point values; intervals within bootstrap noise). Its gain rows use the strict rule; its n of 55 + 58 = 113 matches the recount. This read adds the spec-rule gain, E2, E4 and within-stratum nulls, which no artifact of the write-up holds.

| quantity | layers 0 to 3 | layers 4 to 30 | separate documents | shared documents |
|---|---|---|---|---|
| cases; neurons | 68; 28 | 59; 37 | 51; 26 | 76; 48 |
| share sharing a document | 0.25 (17 of 68) | **1.00 (59 of 59)** | 0 | 1 |
| births at T_12 or T_13 | 0.60 | 0.37 | 0.63 | 0.41 |
| J/O*(t_b−2); J/O*(t_b); J/O*(T_15), medians | 0.217; 0.481; 0.945 | 0.700; 0.760; 0.941 | 0.183; 0.483; 0.940 | 0.623; 0.731; 0.944 |
| mean J ≤ 0 at t_b−2 | 0.18 | 0.02 | 0.20 | 0.04 |
| E1 share (strata file) | 0.456 [0.333, 0.612] | 0.136 [0.058, 0.220] | 0.451 [0.300, 0.622] | 0.211 [0.127, 0.294] |
| E1 share (this read) | 0.456 [0.329, 0.593] | 0.136 [0.057, 0.211] | 0.451 [0.286, 0.625] | 0.211 [0.132, 0.296] |
| E1 within-stratum null median; p95 | 0.279; **0.353** | 0.186; 0.254 | 0.333; 0.431 | 0.184; 0.250 |
| E1 break before t_b; median break − t_b | 47 of 68; −1 | 52 of 59; −5 | 34 of 51; −1 | 65 of 76; −3.5 |
| E2 difference (seed 2) | 0.121 [0.042, 0.203] | −0.040 [−0.124, 0.042] | 0.106 [−0.002, 0.218] | 0.056 [−0.014, 0.124] |
| E2 difference, seed-free | 0.099 [0.041, 0.161] | −0.011 [−0.053, 0.033] | | |
| E3 layer scale J; O* | 4.255; 2.154 | 1.989; 1.749 | 4.211; 1.996 | 2.175; 1.788 |
| E3 pole's median scale J; O* | 0.957 [0.781, 1.591]; **0.603 [0.415, 0.997]** | 1.079 [0.995, 1.202]; 0.924 [0.867, 1.014] | 0.951; 0.567 | 1.080; 0.921 |
| E4 share at mode; within null p95; at pair into t_b | 0.132; 0.250; 17 | 0.136; 0.186; 5 | 0.157; 0.275; 14 | 0.118; 0.184; 8 |
| gain over elsewhere, spec rule | **1.138 [0.899, 1.689]** (63) | 1.024 [0.960, 1.253] (58) | 1.205 [0.746, 1.928] (46) | 1.032 [0.985, 1.205] (75) |
| gain over elsewhere, strict (= strata file) | 1.459 [1.052, 2.397] (55) | 1.024 [0.985, 1.253] (58) | 1.556 [1.052, 2.622] (40) | 1.037 [0.988, 1.245] (73) |
| gain over elsewhere, sign changes as largest | 1.638 [1.138, 3.118] (63) | 1.024 [0.985, 1.239] (58) | | |
| gain into t_b, spec; strict | 1.603 [1.262, 2.545]; 2.080 [1.560, 3.082] | 1.170; 1.170 | 1.601; 2.377 | 1.193; 1.193 |

**The layer and document factors are nested, not crossed.** Every layer 4 to 30 case shares a document, and every separate-document case is at layers 0 to 3. The layers-4-to-30 cell with separate documents is empty. This follows from the build: a new neuron with an L ≥ 4 case and no shared document would have been in the REUSE pool, and so in SPEC4's sets. The document factor can be read only inside layers 0 to 3: there, 17 shared cases read E1 0.471 and 51 separate cases read 0.451.

## 3. Gate tests

| gate | value | failing input (value) | a real test? |
|---|---|---|---|
| known number, 16 loads (tolerance 0.01) | 0 to 0.0017 (T_14) | previous checkpoint's bank: 0.030 (T_9) to 1.27 (T_1) | yes; the smallest margin is 3× the tolerance |
| completeness, 16 loads (0.01) | 0.0009 to 0.0028 | wrong layer's column: 0.22 to 0.37 | yes; no failing-input run exists for it, but its value is banked per load |
| capture identity, 16 loads (1e-5) | 0 | hook on L−1 for the first case L01N10284−: 0.26 (T_15) to 67.6 (T_3) | yes; tests one case only |
| the same 48 gates for the scale stage | equal to the dating stage's to every digit | equal | no added test: same weights, same process, recomputed. 52 distinct gates, not 100 |
| known number scale T_15 (0.05) | 0.0131 | the bank's T_14: 0.314 | yes |
| scale: s_P(T_15) > 0 | 0 non-positive | none | no failing input |
| scale: valid share ≥ 0.90 from T_9 | 0.937 (T_10) | none | could fail (5 more invalid cases at T_10 would fail it, and it fails under 0.95). But the line was set on these same 127 cases' harvest-bank shares (0.945, 0.937), which the capture then reproduced exactly. It tests capture-bank agreement, not validity on unseen data |
| scale: scale stage = dating stage at T_15 (1e-5) | 0.0 | the next pole's: 18.19 | only as a determinism check: same capture code, same weights, one process |
| global scale (0.05) | 0.00088 | SPEC4's T_13: 0.531 | yes: an independent run on the same 200 positions |
| null power (< 0.5) | 0.283; 0.189 | shuffled observations land inside: E1 lower end 0.145, E4 0.157 | must-not-fire only. A shuffled observation is a draw from the null, so it lands inside by construction. The "identity" share of 1.0 is asserted, not computed |

Positive control computed here (`read_checks2.stdout` [B]): E1 fires once 10 more breaks are planted at t_b (49 of 127; 0.386 [0.299, 0.467] > 0.283). E4 would fire once the modal pair holds 25 of 127, 11 more than its 14. So both rules had room to fire.

E2 and E3 have no failing input. Under the layer scale, E3 has almost no room toward "not refuted". The median factor g_L(t_b−2)/g_L(t_b) is 2.23 (3.11 at layers 4 to 30), so O*'s ratio stays above 0.8 unless O*'s raw activation falls to below about 0.36 of its value at t_b−2.

**The validity-line correction.** `VALID_SHARE` enters only the scale gate (`verdict_birthobject.py` lines 68, 333, 336–337). `code_line_095/verdict_birthobject.json` holds a `reported` block, E1/E2/E4 rows and per-case block identical to the main run's. No rule value moves with the line, and under 0.95 every rule reads "not read". The scale gate failed there at both T_9 (0.945) and T_10 (0.937), not at T_10 alone.

The tag `reuse-freeze-8` holds both numbers: 0.90 in the spec (amended before the tag) and 0.95 in the verdict code. The spec is the registration and the code is its implementation. Correcting the code to the spec's verbatim 0.90 had no free parameter, so it introduces no selection, even though the rule values had already been printed: by the recount at 00:15 CST, and as rows in `code_line_095/`. The readings keep their pre-registered status under the spec's text.

Two qualifications belong in the record:

- **(i)** Under the code as tagged, the outcome is "instrument artifact, every rule not read". Both outcomes stay visible; the write-up does this.
- **(ii)** The 0.90 line was set on the confirmation cases' own bank values, against CLAUDE.md's "freeze thresholds on control data". The gate component that admitted the rules sat 0.037 (five cases) under a value its author could predict.

B44's status line should state (ii).

## 4. Exploratory checks on the low-layer lead

Seed 2; no rule attaches.

**4.1. Does the E1 lead survive its own stratum's null, and is it the starting level?**

The whole-set null mixes strata whose births differ: 60% of layer 0 to 3 births are at T_12 or T_13, against 37% at layers 4 to 30. Births shuffled within layers 0 to 3 give a null median of 0.279 and a p95 of 0.353. The stratum's interval [0.33, 0.59] contains that p95, so E1's form reads "not separated". At layers 4 to 30 the share, 0.136 [0.057, 0.211], lies wholly below its own null's p95 (0.254) and below its median (0.186). E1's form reads "refuted" there: the break precedes UNITE's birth in 52 of 59 cases, by a median of five steps.

The starting level does not explain the gap. Split at J/O*(t_b−2) = 0.4:

- layers 0 to 3: 0.391 below the split (46 cases) and 0.529 above (17);
- layers 4 to 30: 0.000 below (11) and 0.170 above (47).

The E1 difference between strata is real in point terms (0.456 against 0.136), but against its own null the low-layer share does not separate.

**4.2. Is the rise into t_b locked to the case's own birth, or to the calendar?**

Low-layer J/O* rises late for every case: medians 0.08 at T_4, 0.12 at T_8, 0.39 at T_12, 0.95 at T_15. Low-layer births are late. A gain measured against the case's own other two-step gains, which come mostly from earlier checkpoints, therefore exceeds 1 without any locking to the case's birth.

A calendar-matched null removes this. Rank each case's own change in J/O* into t_b among the same calendar pair's change in other cases of its stratum whose birth is at least 3 steps away. The mean percentile is:

- layers 0 to 3: 0.591 [0.528, 0.660] (63 cases);
- layers 4 to 30: 0.556 [0.475, 0.637] (58);
- whole set: 0.598 [0.542, 0.654].

The two strata overlap.

At the context level, J's contexts jump within one step of t_b more often than the same case's O* contexts in both strata: 0.266 [0.166, 0.362] at layers 0 to 3 and 0.114 [0.076, 0.154] at layers 4 to 30. Part of this is the birth rule, since J's median crossing at t_b is the definition. What remains specific to the low layers is a larger per-context locking (0.27 against 0.11) and a positive seed-free E2 difference (0.099 [0.041, 0.161] against −0.011). That E2 difference is expected from J and O* jumping at different times (median about 2 against 5 steps before t_b), not only from a J-specific event.

**Also found:**

- **E2's frozen reading depends on its one random draw.** Over 300 seeds of the 3 + 3 draw, 33% give a lower end above 0. Averaged over 2,000 draws per case, the difference is 0.048 [0.009, 0.090].
- **No pre-birth trend within cases.** The mean per-case Spearman correlation of J/O* with t before t_b is 0.08 [−0.01, 0.17] on the whole set and 0.05 [−0.08, 0.17] at layers 4 to 30. The rise is from t_b to T_15.
- **The layer scale's fall is the fall of neuron means.** g_L falls 212-fold (layer 30) to 2,500-fold (layer 3) from T_0 to T_15, median 981. Over the same loads the case contexts' median |a_P| is 0.65, 1.92 and 0.48 at T_0, T_9 and T_15, and the median |s_P(T_0)|/|s_P(T_15)| is 0.10. g_L measures how far neuron means sit from zero, not activation size.
- **The harvest holds no new low-layer cases.** It has no further layer 0 to 3 UNITE job with |J| and |O*| ≥ 6 on any neuron. The 62 others at layers 0 to 3 all have a side under 6, and 9 of them are on neurons outside the set (`read_candidates.stdout`).

## 5. Corrections (file, sentence, correction)

1. **RESULTS.md SPEC8 header.** "so the first run (`code_line_095/`) failed the scale gate on 0.937 at T_10". It was the second run; the first raised in the samples block. Under 0.95 both T_9 (0.945) and T_10 (0.937) are under the line (`code_line_095 → gates.scale.checkpoints_under_line`).
2. **RESULTS.md Definitions.** "g_L(t) is the median over layer L's neurons of |ā| … (the layer's scale)". It is the median magnitude of the neurons' mean activations. It falls 212× to 2,500× per layer from T_0 to T_15 while the pole's activations on its contexts do not (median |a_P| 0.65, 1.92, 0.48 at T_0, T_9, T_15). Add: all 59 cases at layers 4 to 30 share a document, and all 51 separate-document cases are at layers 0 to 3.
3. **RESULTS.md Result 44.** "known number 0 to 0.00025 against 0.030 to 0.31 for the failing input; capture identity 0 against 0.26 to 8.2; completeness 0.0009 to 0.0029".
   - Known number: 0 to 0.0017 (T_14) against 0.030 (T_9) to 1.27 (T_1).
   - Capture identity: 0 against 0.26 (T_15) to 67.6 (T_3).
   - Completeness: 0.0009 to 0.0028.
   - "Both stages' gates pass at every load": the scale stage's 48 per-load gates equal the dating stage's to every digit (one load, recomputed), so they are 52 distinct gates, not 100.
   - "The job's code at the tag carried SPEC5's 0.95 line": it was the verdict script's constant.
4. **RESULTS.md Result 45.**
   - "the break falls before t_b in 99 cases (median two steps before)": the median is three steps before over all 127 cases (four over the 99 before); the mode is one step before (22 cases).
   - "0.136 [0.058, 0.220] at layers 4 to 30 (59), the stratum the §6 lines were set on": the lines were set on SPEC5's cases at layers 4 to 31 with no shared document, and all 59 here share a document.
   - The strata need their own nulls. Layers 0 to 3: p95 0.353, which the interval [0.33, 0.59] contains, so not separated. Layers 4 to 30: p95 0.254, with the interval wholly below it.
5. **RESULTS.md Result 46.**
   - "the single contexts behind J do not jump together more than the same pole's mixed contexts do": the frozen reading (seed 0) stands but depends on one random draw. 33% of 300 seeds give a lower end above 0; seed 2 gives 0.058 [0.005, 0.110]; averaged over draws 0.048 [0.009, 0.090]. The positive part is layers 0 to 3 (0.099 [0.041, 0.161]); layers 4 to 30 read −0.011 [−0.053, 0.033].
   - "so what the contexts of one pole share is the pole, not the cluster": not supported. J (0.540) and O* (0.585) are each more concentrated than the mixed set (0.501), so each cluster's contexts share a timing the other's lack (J's median jump about 2 steps before t_b, O*'s about 5).
6. **RESULTS.md Result 47.**
   - "so the 'old cluster's decline' of SPEC5 was a property of the pole's own scale": overstated. On this set O* falls under the pole's own scale (0.90 [0.82, 0.96]; mean scale 0.92 [0.87, 0.97]; layers 0 to 3 0.60 [0.42, 1.00]). The layer-scale ratios carry g_L's own fall over the two steps, a median factor of 2.23, so E3's 0.8 and 1.2 lines had almost no room under that scale.
   - "falls from 3.3 at T_0 to 0.063 at T_9 and 0.003 at T_15 (a thousandfold over training …)": these are medians pooled over 31 layers. Per layer the fall is 212× (layer 30) to 2,500× (layer 3), median 981×, and it is a fall of neuron means, not of activation size.
7. **RESULTS.md Result 49, headline and first sentence.**
   - "the new cluster rises on the old one over the grid … 0.19 eight steps before, 0.42 one step before": within cases J/O* has no pre-birth trend (Spearman 0.08 [−0.01, 0.17]). The aligned medians' rise comes from layers 0 to 3 (0.026 to 0.24), from changing counts (76 cases at −8, 127 at −1) and from negative J/O* values. At layers 4 to 30 the medians are 0.64 at −8 and 0.60 at −1; under the strict rule the whole set reads 0.40 and 0.43. The rise is from t_b on, which the birth rule partly builds in.
   - The bold "the low-layer stratum shows a birth-locked rise the high-layer stratum lacks" carries no "exploratory" label and is overstated; see 9.
8. **RESULTS.md Result 49, gain.**
   - "1.05 [0.99, 1.27]": the lower end is 0.985, which is [0.98, 1.27] at two decimals; the figure prints 0.98.
   - "the rise into the birth is not above the case's own rise elsewhere on the whole set": this holds only because the spec's rule ranks the 8 cases that rise from below zero below every real fall. Dropped, they give 1.13 [1.02, 1.29]; counted as the largest gains, 1.17 [1.03, 1.50].
9. **RESULTS.md Result 49, strata.**
   - "layers 4 to 30, the population of the first two sets": all 59 share a document, and the first two sets had none.
   - "layers 0 to 3, 1.46 [1.05, 2.40] … a gain into t_b of 2.08 [1.56, 3.22]": these use the strict rule (n 55), not the rule of the whole-set 1.05. Under the spec's rule they are 1.14 [0.90, 1.69] and 1.60 [1.26, 2.55] (n 63). The matching whole-set strict number is 1.13.
   - "the shared-document split follows the layer split": the splits are nested. Within layers 0 to 3, shared cases read E1 0.47 and separate cases 0.45.
10. **RESULTS.md Decision.**
    - "The drift branch, taken": §1's branch is "Drift, or events not at the birth". It is taken because the event branch's condition (E1's interval above the null's p95) is not met. E1 not separated neither shows nor excludes an event at the birth.
    - "on the population the first two sets came from (layers 4 to 30)": see 9.
    - "rises on its first over the whole run": see 7.
    - "by three threshold-free readings (E1, E2, E4)": the rules were read on the whole set, and no artifact holds E2 or E4 by stratum. This read's exploratory strata support the claim at layers 4 to 30 (E1 0.136 against its own p95 of 0.254; seed-free E2 −0.011 [−0.053, 0.033]; E4 0.136 against 0.186; gain 1.02 [0.985, 1.25]) and should be cited as exploratory.
    - "under its own scale neither cluster moves across the birth": O* 0.90 [0.82, 0.96] (median scale) and 0.92 [0.87, 0.97] (mean scale); J 1.18 [1.05, 1.41] under the mean scale.
    - "the break at t_b in 46% … against a null of about 28%; the gain into the birth 1.5 times …, where poles at layers 4 to 30 show none": against its own null (p95 0.353) the interval [0.33, 0.59] is not separated. The 1.5 uses the strict rule; the spec's gives 1.14 [0.90, 1.69]. Against a calendar-matched null the two strata read 0.59 [0.53, 0.66] and 0.56 [0.48, 0.64].
    - "confirmation on new low-layer poles": the harvest has no further layer 0 to 3 job with |J| and |O*| ≥ 6.
11. **RESULTS.md Limits.**
    - Add the nesting: layer and document cannot be separated except inside layers 0 to 3.
    - "The layer's scale decays a thousandfold": 212× to 2,500× per layer, and it is a fall of neuron means.
    - Beside the line-correction sentence add: the 0.90 line was set on these cases' own bank shares, which the capture reproduced, five cases from failing.
12. **REVIEW_birthobject.md §1 table, aligned row.** "−8 to −5 differ by the entering rule": they differ at every negative offset (−4: 0.404 against 0.525; −1: 0.418 against 0.427).
13. **REVIEW_birthobject.md F1.**
    - "the break lands at the birth at the shuffled null's rate": the point 0.307 is above the null's median (0.236) and its p95 (0.283), with the interval straddling the p95. It is not separated, not "at the null's rate".
    - The E2 clause needs the seed caveat (5).
    - "1.02 [0.96, 1.25] on the stratum the first two sets came from": see 9.
14. **REVIEW_birthobject.md F2.**
    - "under the pole's own median scale neither moves (1.04 and 0.90)": O* falls (0.90 [0.82, 0.96]).
    - "falls a thousandfold over training (3.3 at T_0, 0.003 at T_15)": pooled; see 6.
    - "Only the scale-free J/O* reads the same way under every construction": its gain over elsewhere reads 1.05, 1.13 or 1.17 by entering and sign rule, with the lower end on either side of 1.
    - "SPEC5's 'the old cluster declines' was its scale's picture": O* declines under the pole's scale on this set too.
15. **REVIEW_birthobject.md F3.** "the gain into the birth is 2.08 [1.56, 3.22] and 1.46 [1.05, 2.40] …; (null about 0.28)": strict rule (see 9); the stratum's own null p95 is 0.353; the splits are nested.
16. **REVIEW_birthobject.md F4.**
    - "requires J/O* valid at both t_b and t_b−2 and positive means at both": the recount drops every checkpoint with mean J ≤ 0, and the 8 cases it loses are the sign changes the spec's rule scores as negative gains.
    - "the reading is the same": seed 2 reads E2 "not refuted"; see 5.
17. **REVIEW_birthobject.md verdict and §3 Disposition.** "the drift branch … is taken for the population the program's cases came from" and "confirmation on new low-layer poles": see 9 and 10.
18. **NEXT.md item 7.**
    - "lands at UNITE's birth at the shuffled null's rate": not separated, with the point above the p95.
    - "1.05 [0.99, 1.27]": [0.98, 1.27].
    - "(1.02 on layers 4 to 30, the first two sets' population)": all shared-document.
    - "where under the pole's own scale neither moves": O* 0.90 [0.82, 0.96].
    - "the layer's scale decays a thousandfold": 212× to 2,500× per layer, of neuron means.
19. **NEXT.md item 8.**
    - "against a null of about 0.28": the stratum's own p95 is 0.353, and the interval contains it.
    - "1.46 [1.05, 2.40] … and 2.08 [1.56, 3.22]": strict rule. Under the spec's rule they are 1.14 [0.90, 1.69] and 1.60 [1.26, 2.55], so the item's own refuting observation ("the gain over elsewhere's interval containing 1") already holds on these 68 cases under the spec's statistic.
    - "the pool holds more; the builder's count of candidates by layer is in BUILD_NOTES": BUILD_NOTES gives no count by layer, and the harvest holds no further qualifying layer 0 to 3 job (62 with a side under 6; 9 of them on new neurons).
    - Structure: item 7's "The original entry follows for the record" is followed by item 8. The original item-7 text ("Phase 0 done 2026-11-02 … Decision: whether a birth has any activation signature beyond its definition …") sits at the end of item 8.
20. **JOURNAL.md 2026-11-03 00:15 CST.**
    - "known number 0 to 0.00025 against 0.030 to 0.31 …; capture identity 0 against 0.26 to 8.2; completeness 0.0009 to 0.0029": as 3.
    - "and 3.3 at T_0": pooled over layers; per layer at T_0, 0.080 (layer 0) to 8.88 (layer 30).
    - "4,087 s after launch" against the ops record's 03:00:53Z to 04:09:07Z (4,094 s): 7 s apart.
21. **JOURNAL.md 2026-11-03 00:40 CST.**
    - "Recount (seed 1) agrees on every rule value": E2's reading is seed-dependent (5).
    - "layers 4 to 30 (59 cases, the first two sets' population)": see 9.
    - "2.08 and 1.46 [1.05, 2.40]": strict rule.
    - "falls from 3.3 at T_0 to 0.003 at T_15": pooled.
22. **infra/aws_pg/operations/2026-11-03_reuse_birthobject_run.md.** "the watcher saw STATUS 4,087 s later, at 04:09:07Z": 03:00:53Z + 4,087 s is 04:09:00Z, so one of the two is 7 s off. The cost ($2.54 at $2.24/h), the per-load times (214 to 244 s, T_15 634 s) and the cap (8.50 → 9.64) check.
23. **figures/fig1_birthobject.png.**
    - Panel 2 title, "lands at the birth no more often than shuffled births allow": not separated (0.307 against p95 0.283).
    - Panel 3 title, "under the pole's own scale neither moves": O*'s bar, 0.90 [0.82, 0.96], is below 1 in the panel itself.
    - Panel 1 title, "rises on the old one over the grid": see 7. Panel 1 shows no case counts per offset.
24. **CLAIMS.md.**
    - B46: add that the reading depends on the draw seed.
    - B47: "under the pole's own scale neither moves (1.04, 0.90)": see 6.
    - B49: "[0.99": should be [0.98. The strata numbers are the strict rule beside a whole-set number under the spec's rule, and "layers 4 to 30" is the shared-document population.
    - B44: add qualification (ii) of §3.

## 6. Verdict

The pre-registered readings reproduce: the rerun matches the verdict JSON exactly, three seeds agree on E1, E3 and E4, and the five failing inputs exit 1. Under the spec's text the readings stand; the 0.95-to-0.90 correction moves no rule value. But the write-up cannot be closed as written:

- It identifies layers 4 to 30 with "the population the first two sets came from", though all 59 of those cases share a document and the first two sets had none.
- It states that under the pole's own scale neither cluster moves, against O*'s 0.90 [0.82, 0.96].
- It rests the low-layer lead on numbers from a stricter entering rule than the spec's, without saying so. Under the spec's rule the gain over elsewhere is 1.14 [0.90, 1.69]. Against its own stratum's shuffled null, E1's interval [0.33, 0.59] contains the 95th percentile (0.353). Against a calendar-matched null the two strata are indistinguishable (0.59 against 0.56).
- It reports E2's refutation as stable, though one random draw decides it (seed-free difference 0.048 [0.009, 0.090]).
- It asserts a gradual pre-birth rise that the within-case trend does not show.

The drift-or-not-at-the-birth branch follows from §1 only because the event branch's condition was not met. The layers 4 to 30 picture (break before the birth, no E2 or E4 signal, gain 1.02) supports it as an exploratory reading on shared-document cases. NEXT item 8 needs its statistic named, within-stratum nulls, and a new harvest, since no qualifying low-layer cases remain. Corrections 2 to 10, 13, 14, 18, 19, 23 and 24 change claims; the rest are precision. Once they are applied the result can be closed.
