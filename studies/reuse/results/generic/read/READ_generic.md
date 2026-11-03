# SPEC6 different-model read (Opus 5.5, 2026-11-02)

**The pre-registered outcome stands and can be closed: SPEC6 is an instrument artifact and every rule is "not read". The exploratory half cannot be closed as written.** The worst error: Result 39 sets the unexcluded null 0.163 "on the 30 finite pairs" beside the held 0.188. On those 30 pairs the free null is 0.130, and 0.163 is the value over all 56. Beyond that, the "norm compensates / the term is direct" conclusion does not follow from the quantities measured, and the Decision acts on three rules that were never read (N2, N3, W1). For W1 it goes against the rule's frozen wording.

Read-only on the bank `studies/reuse/results/generic/1/generic/t15/`. Every script below is in this directory and shares no code with `verdict_generic.py` or `fable_generic_recount.py`, except that `held_excess_ratio.py` imports this directory's `recount_read.py`. One correction to the brief: the `prebirth/` arrays are present in the worktree (300 files, 390 MB, not committed), so W1 was recomputed (`w1_read.py`).

| script | task | output |
|---|---|---|
| `recount_read.py` | A: falls, nulls, N1–N3, cases, members, single (seed 2, 2,000 draws) | `recount_read.json` |
| `nonfinite_read.py`, `nonfinite_strata.py`, `nonfinite_layer.py` | B: where the held readouts are NaN | `nonfinite_read.json`, `nonfinite_strata.json` |
| `known_c_check.py` | C: is known_c a reproduction or a copy | stdout |
| `held_vs_free.py`, `held_excess_ratio.py`, `cut_compare.py`, `w1_read.py` | D, E | `held_vs_free.json`, stdout |

## 1. Recount (task A)

Job falls: 3,460 npz files recomputed (the mean over contexts with a_P > 0 of 1 − a_after/a_before). Every finite fall equals `metrics.json` exactly, and the 209 non-finite falls are non-finite in both.

| quantity | verdict (seed 0) | Fable recount (seed 1) | this read, verdict's statistic (seed 2) | this read, pooled statistic (seed 2) |
|---|---|---|---|---|
| null none, free (56) | 0.163 [0.109, 0.220], p95 0.468 | 0.126 [0.104, 0.198] | 0.163 [0.106, 0.220], p95 0.468 | 0.126 |
| null none, held (30 finite) | 0.188 [0.092, 0.418], p95 0.919 | 0.223 [0.081, 0.325] | 0.188 [0.090, 0.425], p95 0.919 | 0.223 |
| null none, free, **on the same 30** | not reported | not reported | **0.130 [0.053, 0.201]** | — |
| null g1, free (56) | 0.067 [0.034, 0.089], p95 0.384 | 0.061 [0.040, 0.100] | 0.067 [0.033, 0.087] | 0.061 |
| null g1, held (36 finite) | 0.068 [0.027, 0.139], p95 1.455 | 0.056 [0.034, 0.115] | 0.068 [0.031, 0.136], p95 1.455 | 0.056 |
| null g1, free, **on the same 36** | not reported | not reported | **0.040 [0.010, 0.058]** | — |
| null g3 free; held (49) | 0.026 [0.014, 0.041]; 0.030 [0.020, 0.062] | 0.033 [0.016, 0.043]; — | 0.026 [0.013, 0.042]; 0.030 [0.021, 0.062] | 0.033; 0.035 |
| null pl1 free; held (56) | 0.015 [0.008, 0.030]; 0.018 [0.010, 0.034], p95 0.143 | 0.018 [0.010, 0.026]; — | 0.015 [0.008, 0.031]; 0.018 [0.010, 0.034], p95 0.143 | 0.018; 0.023 |
| N1 Δ_held none (30) | −0.079 [−0.246, −0.015] | −0.059 [−0.109, −0.014] | −0.079 [−0.252, −0.015] | −0.059 [−0.129, −0.011] |
| Δ_held g1 (36) | −0.045 [−0.480, −0.009] | −0.017 [−0.048, −0.007] | −0.045 [−0.476, −0.010] | −0.017 [−0.048, −0.007] |
| N2 Δ_cut (56) | 0.029 [0.001, 0.053] | 0.008 [0.000, 0.071] | 0.029 [0.001, 0.054] | 0.008 [0.000, 0.071] |
| N3 pl1 − g1 (56) | −0.042 [−0.082, −0.016] | −0.030 [−0.072, −0.008] | −0.042 [−0.082, −0.017] | −0.030 [−0.072, −0.008] |
| members-alone free; held | 0.086 (33); 0.139 (32) | 0.086; 0.152 (pooled) | 0.086 (33); 0.139 (32); held > free 29/32 | — |
| single largest free; held (56) | 0.035; 0.045 | 0.034; 0.043 | 0.035; 0.045; held > free 41/56 | — |
| live; cancelled free; held | 149; 1; 38 | 149 | 149; 1; 38 (34 of the 38 have a non-finite own′ or random′) | — |
| I′ free, 149 live | 0.294 [0.231, 0.352] | 0.294 [0.232, 0.349] | 0.294 [0.232, 0.352] | — |
| I′ free; held, 113 finite | 0.302 [0.237, 0.378]; 0.353 [0.293, 0.458] | —; 0.353 [0.293, 0.458] | 0.302 [0.237, 0.378]; 0.353 [0.293, 0.458] | — |
| I′ free − held, 113 | −0.014 [−0.030, −0.008] | −0.014 [−0.031, −0.008] | −0.014 [−0.030, −0.008] | — |
| own′ free; held | 0.509; 0.585 (113) | 0.506 (149); 0.585 (124) | 0.509; 0.585 (113) | — |
| W1; proxy; shuffled (149) | 0.120 [0.100, 0.140]; 0.700 [0.680, 0.720]; 0.000 | 0.120; 0.700; — | 0.120 [0.100, 0.140]; 0.700 [0.680, 0.720]; 0.000 [0.000, 0.000] | — |

Differences, explained:
- **The verdict against this read.** Every point estimate is the same to three decimals. The intervals differ only in the third decimal (at most 0.007), which is the bootstrap seed.
- **The Fable recount against the verdict.** The two compute different statistics; the cause is not the seed and not the weights. The primary cases split 50/50/50 across terciles, so the weights are thirds in both (`verdict_generic.json → inputs.weights_tercile`). SPEC2's `planted_ref`, which the verdict uses, takes **the mean of the three tercile medians**: (0.0387 + 0.2470 + 0.2032)/3 = 0.163. The recount takes **one weighted median of the pooled pairs**, which gives 0.126. This read reproduces both numbers from the same falls. The recount therefore checked the falls, the case-level numbers and W1, but none of the verdict's nulls and none of its paired differences. SPEC6 §2, the Definitions paragraph of RESULTS and `before_nulls.json` all call the statistic a "tercile-weighted median". The name invites the recount's reading.
- **Case sets.** The recount's I′ free (0.294) and own′ free (0.506) are over 149 live cases. Its own′ held (0.585) is over 124 cases, because it drops only a non-finite own′. The verdict's exploratory values are over 113 cases. These differences come from the case sets, not the seeds.

## 2. The non-finite readouts (task B)

- **Where.** 209 of the 1,730 held files hold a NaN, 1,597 contexts in all. No free file holds one, and no a_before is non-finite. Per file, 1 to 12 contexts are NaN; 45 files are NaN in all 12 of their contexts.
  - Pairs: 26 pairs (15 at layer 15, 11 at layer 26). Layer-5 pairs have 0.
  - (pair, exclusion) conditions with a non-finite ratio: none 26, g1 20, g3 7, pl1 0, which makes 53 of 224 held conditions. They come from 71 own or cross files, plus 1 of 33 members-alone files and 0 of 56 single-member files.
  - Cases: 36 of 150 have a NaN in own′, cross′ or random′. Counting foreign′, 59 of 150 have a NaN in at least one arm.
  - Ceiling splits: 23 of 129 (37 files).
  - The lowest pole layer with a NaN is 10.
- **NaN or inf, g or u.** There is no inf anywhere in a, g or u. g_after and u_after are NaN in exactly the same 1,597 contexts. Neither comes first: both are projections of the same un-normed residual at the pole layer, and the bank holds only the pole's marked token. The finite held contexts show no partial amplification: max |g| is 10.19 held and 9.88 clean, and max |u| is 6.81 held and 6.84 clean. The readout is all or nothing. That fits a blow-up at any earlier position reaching the marked token through attention.
- **What predicts a NaN.**
  - Every NaN file's set holds a member of its layer's top 1% by |ā| (209 of 209). The median largest within-layer ratio |ā|/layer-median is 244 in NaN files and 21 in finite ones.
  - The per-layer-1% sets of the same layer-15 and layer-26 pairs hold the same number of layers (median 10 and 11), and none of their 76 held files is NaN.
  - Among sets whose largest-ratio member (ratio ≥ 100) sits in layers 0 to 10: NaN in 5 of 280 files with at most 5 held layers above that member, and in 126 of 136 files with 6 or more.
  - One held layer (the single-member arm) gives 0 NaN in 56 files. The members-alone arm (median 3 held layers) gives 1 in 33.
- **The clean RMS.** The bank holds no clean RMS for any position other than the marked token, and none for the pairs.
  - The one proxy is prebirth `s_mean`: the mean over the 12 J contexts of 1/rms of `post_feedforward_layernorm`'s input at the marked token, per case and layer. It reaches 949 at layers 1 to 5. The cap is 1/sqrt(eps), so eps ≤ 1.1e-6: near-zero clean divisors do occur at those layers.
  - They do not predict a NaN. For case files at poles L ≥ 11, by the largest s over the held layers: s ≥ 80 gives 7 NaN of 34 files, 20 to 80 gives 72 of 229, and under 20 gives 20 of 137.
  - One held norm can raise its output by at most about 1/sqrt(eps), roughly 1,000, which is far from fp32 or bf16 overflow.
- **On the coordinator's account** ("clean divisor near zero at some positions, injected means amplified, overflow downstream"):
  - The injected means of within-layer outliers: supported.
  - Overflow downstream: consistent (NaN without inf at the pole) but not observed.
  - A near-zero divisor as the cause: untestable at positions other than the marked token, and not predictive at the marked token.
  - The bank instead shows a threshold in the number of held layers after the outlier's layer. That fits un-normalised growth compounded through a run of held layers: OLMo 3's MLP reads the raw residual, and a held norm passes its MLP's output without renormalising it. That alternative needs no near-zero divisor. A floor on the divisor is therefore not shown to be the fix; holding one layer at a time never ran away here.

## 3. Gate tests (task C)

| gate | bank value | failing input value | could fail | failing input a real test on this bank |
|---|---|---|---|---|
| known_number (job) | 0.0 | 0.195 | yes | yes |
| completeness (job) | 0.00103 | 0.324 | yes | yes |
| identity (free) | 0.0 | 1,464 contexts | yes | yes |
| held_identity | 0.0 (20 contexts + 3,025 contexts of every identity-held arm) | 0.209 | yes | yes, but blind to the failure that happened: an empty set seeds no perturbation |
| held_completeness | 0.0 | 0.795 | yes | yes, but read on L04N10274+:c2 (pole layer 4, 4 held layers); no NaN occurs below pole layer 10 |
| known_a | 0.0036 | 0.157 | yes | yes (`known_t14`, exit 1) |
| known_b | 0.0013 | 0.120 | yes | yes |
| known_c | 0.0 | 0.096 | yes | yes; 0.0 because the bank's planted none-free a_after equal the SPEC2 sniper bank's bit for bit in 112 of 112 files (both on an L40S with torch 2.12.0+cu130 and transformers 5.9.0; the job recomputes them, so this is a reproduction, not a copy) |
| positive_control | NaN (frozen); 0.585 (finite) | NaN (frozen); 0.0146 (finite) | yes | frozen run: **no**, the input "fails" by being NaN, the same reason the bank fails. Finite run: yes |
| room | −0.722 (both runs) | −50.3 | yes | **no**: the bank already fails, so exit 1 cannot show that the gate tells the input from the bank. −50.3 comes from swapping own and cross, which inverts the ratio onto near-zero cross falls |
| cancel | 0.0067 | 1.0 | yes | yes |
| exclusion | 0 | 264 | yes | yes |
| W1 (no gate; `w1_shuffled`) | rule not read | 0.000 [0.000, 0.000] | — | **not run**: see below |

- **Room.** The −0.722 rests on one pair. PL15_19's I_g1_held of 1.455 (held cross 0.638 against free 0.064) is the maximum, and it sets the p95 because tercile 1 kept 6 of 20 pairs, so each pair carries 5.6% of the weight, more than the 5% tail. Without that pair the room is 0.177, still under 0.20. The ceiling′_held median of 0.733 is over 106 of 129 splits.
- **`w1_shuffled` exit 3.** W1 is stamped not read whenever a gate fails, so the target branch was never evaluated. The script's exit 3 says "the target passed: broken", which misreports a test that was not run. The shuffled value 0.0 [0.0, 0.0], reproduced here, would fall in W1's "refuted" branch (hi < 0.12, median < 0.06), the branch the failing input targets. So the value stands in for the statistic's response. It does not stand in for a registered pass: the branch logic was exercised only in the dry run (journal 22:05).
- **Summary.** On this bank, three failing inputs are informative: `known_t14`, `held_wrong_layer` and `completeness_free`. `positive_random` is informative only in the finite run. `room_shuffled` is never informative, and `w1_shuffled` was not run.

## 4. Numbered corrections (task D)

R = `results/RESULTS.md` section "## SPEC6"; RV = `results/REVIEW_generic.md`; N = `NOTE_high_background.md` addendum 2; J = `JOURNAL.md`.

1. **R header, "Six failing inputs each exit 1."** Five exit 1 and `w1_shuffled` exits 3. Of the five, `positive_random` (frozen run) and `room_shuffled` target gates that already fail on the bank, so three were informative tests (§3).
2. **R Definitions, "tercile-weighted median".** The statistic is the mean of the three tercile medians (inverted-CDF median within each tercile, weight 1/3 each). One weighted median over the pooled pairs gives 0.126, not 0.163. Name the statistic exactly.
3. **R38, "NaN for some contexts in 36 of 150 cases".** True for own′, cross′ and random′. Counting foreign′ it is 59 of 150, and the ceiling splits add 23 of 129. In all: 209 held files, 1,597 contexts.
4. **R38, "53 of the 448 pair conditions (22 own and 25 cross files of the layer-15 pairs, 15 and 9 of the layer-26 pairs)".** The 53 is out of 224 held (pair, exclusion) conditions: none 26, g1 20, g3 7, pl1 0. The parenthesis counts files, which sum to 71, from 26 pairs. One members-alone file adds to these.
5. **R38, "The NaN starts at a held norm in a lower layer where the clean output's RMS at a position is near zero ... the residual stream overflows downstream."** This is stated as an observation. It is an inference, and the near-zero-divisor part is not supported (§2):
   - The bank holds no RMS for any position other than the marked token, no inf and no intermediate activations.
   - The clean 1/rms at the marked token, which reaches 949, does not predict a NaN.
   - A NaN needs a within-layer |ā| outlier followed by ≥ 6 held layers: 126 of 136 files, against 5 of 280 with ≤ 5.
6. **R38, "the registered gates read one case's 20 contexts, all finite".** Held identity also read every identity-held arm (3,025 contexts), all finite by construction. The completeness case has pole layer 4, and no NaN occurs below layer 10. Neither gate could see the failure.
7. **R38, "room gate reads −0.72 (... 1.455)".** The p95 of 1.455 is a single pair, PL15_19 (§3). Without it the room is 0.177, still failing. The ceiling′_held is over 106 of 129 splits.
8. **R39 headline, "holding the scale raises every fall".** It raises the median of every arm. Per unit it does not hold every time. Held > free in:
   - members-alone 29/32 and single 41/56;
   - pl1 own 49/56 and pl1 cross 42/56;
   - case own′ 113/125, cross′ 108/126, random′ 101/130 and foreign′ 99/119;
   - 73.6% of 12,477 finite contexts.

   The "unexcluded null" is a ratio cross/own, not a fall.
9. **R39, "so the model's post-feedforward norm partly compensates a replacement".** This is one reading among several. The held excess (held − free fall) has the runaway's predictors:
   - It is 0.114 on the finite contexts of partly-NaN units, against 0.016 in wholly finite units.
   - It grows with the set's largest within-layer |ā| ratio (Spearman 0.35 own′, 0.45 cross′, 0.37 random′).
   - It grows with the number of held layers on the pl1 arm (Spearman 0.47).

   Only the one-layer arm is free of compounding, and there it is +0.007 (41/56). For a multi-layer set the held fall includes every later held layer's un-normalised response, so it is not "a set's direct contribution".
10. **R39, "On the 30 pairs finite under both scales the unexcluded null is 0.163 free and 0.188 held".** On those 30 pairs the free null is **0.130 [0.053, 0.201]**; 0.163 is over 56. At layer 15, the 5 kept pairs have a free I of 0.147 and the 15 dropped pairs 0.384.
11. **R39, "the recount on the same pairs −0.059 [−0.109, −0.014]".** That is the pooled statistic, a different quantity. The verdict's statistic recounted with seed 2 gives −0.079 [−0.252, −0.015]. A third of the −0.079 (−0.103/3) comes from the layer-5 pairs, whose sets hold no B_t member at all.
12. **R39, "the 1%-excluded null 0.067 free and 0.068 held on 36 finite pairs".** On those 36 pairs the free value is **0.040 [0.010, 0.058]**. Like for like, the excluded null rises from 0.040 to 0.068 (paired −0.045 [−0.480, −0.009]).
13. **R39, members-alone "(33 pairs) 0.086 free and 0.139 held".** The held value is over 32 pairs, with one NaN in a layer-26 file. The per-pair norm-share median is −0.90.
14. **R39, "H_norm's prediction ... is refuted in sign where it can be read".** The sign is also negative where no B_t member exists (layer 5: −0.103). So the sign reflects a generic rise under the held scale, not the high-background term. The relevant quantity is the gap I_none − I_g1 under each scale. On the 12 layer-15 and layer-26 pairs finite in all four conditions it is 0.092 free and 0.074 held (median per-pair change +0.004, negative in 4 of 12). The verdict statistic over 30 pairs gives +0.003 [−0.231, 0.046]. Holding the scale does not remove the gap (12 pairs), and that, with the members-alone arm, is the evidence against H_norm. Neither is a rule.
15. **R39, "the 38 cases cancelled under the held scale ... and the 36 non-finite ones overlap".** They overlap in 34. Four finite cases are cancelled under the held scale only.
16. **R40, "(the recount 0.061 and 0.033)".** That is the pooled statistic. "Not separated" is N2's branch word, and N2 is stamped not read, so it should read "would read not separated". Δ_cut comes from tercile 1 alone (tercile medians −0.001, 0.086, 0.004), and the pooled statistic gives 0.008. The 3% cut also lowers the own fall (0.415 to 0.390; at layer 5, 0.546 to 0.458, where the 1% cut removes nothing). The ceiling′ under 3% was not read, so a tail cannot be told from cut signal, which is SPEC6 §8's own threat.
17. **R41 headline, "H_depth not refuted".** N3 is stamped not read; the text should say "N3's wording would read not refuted". N3 has no lower branch, so a per-layer null below the 1% null is "not refuted" by default.
18. **R41, "(recount 0.018 [0.010, 0.026])".** That is the pooled statistic. The verdict's statistic gives 0.015 [0.008, 0.031].
19. **R41, "its held value ... the one held condition with room (95th percentile 0.143)".** By the same arithmetic the 3% held null also clears the line: 0.733 − 0.429 = 0.304, with 7 non-finite pairs. The pl1 null is the one held condition with no non-finite pair. The ceiling′ was read on g1 sets, so a "room" against the pl1 null mixes cuts and is not the registered gate.
20. **R41, the per-layer comparison.** The two cuts are not matched on what they remove:
    - The per-layer cut takes 550, 1,650 and 2,860 candidates from the upstream pool of a layer-5, 15 and 26 pair. The global 1% cut takes 0, 13 and 285.
    - It removes 360 of 2,800 unexcluded own-set members and 375 cross-set members, against 129 and 135.
    - It lowers the pairs' own fall to 0.383, against 0.415 under the global cut, and at layer 5 to 0.439 against 0.546.

    That the 55 B_t members fall inside both cuts is confirmed. "Does the global cut's work" is not shown, because the per-layer cut also removes signal-carrying members, and its ceiling′ and own′ on cases were not read.
21. **R43, "seven of eleven §7 rows landed ... the two held-null rows and the norm-share row refuted".** Seven plus three is ten. The GPU row (0.31 h, refuted if over 2.5) also landed, so it is eight of eleven. Two of the eight (own′_held, I′_held) land only on the finite subset, null′_1%_held is on 36 pairs, and the frozen grid shows five landed.
22. **Decision, "non-finite where the clean divisor is near zero".** Not shown. The readout is non-finite where a within-layer outlier is followed by ≥ 6 held layers (item 5).
23. **Decision, "the free-scale fall under-reads a set's direct contribution because the post-feedforward norm rescales the remaining neurons up when a set's contribution goes".** This was not measured:
    - The held fall is not a direct contribution for multi-layer sets.
    - Whether a replacement lowers or raises a layer's RMS is not in the bank.
    - The held excess tracks the runaway's predictors (item 9).

    What the bank supports: holding one layer's scale raises a single member's fall from 0.035 to 0.045 (41 of 56 pairs).
24. **Decision, "holding the scale raises the unexcluded null rather than lowering it, so the term is direct".** This is a non sequitur.
    - The rise is generic. It appears in the layer-5 pairs, which hold no B_t member (0.039 to 0.115); in the 1% null on the same 36 pairs (0.040 to 0.068); and in the 3% and per-layer nulls (paired Δ_held −0.009 [−0.014, −0.004] and −0.004 [−0.006, −0.001]).
    - The finite subset drops the pairs that carry the term (item 10).
    - The supportable statement: the members-alone fall does not need the norm scale of the ablated layers (29/32 larger when held), and the none-minus-1% gap survives holding (12 pairs). Withdrawing the mechanism paragraph is justified.
    - "Direct", meaning not through attention or later layers, was not tested.
25. **Decision, "The exclusion stays, and its next definition is per layer (Result 41)".** This rests on an unread rule and an unmatched comparison (item 20). It should be stated as a proposal to test, with the ceiling′ and own′ read under pl1.
26. **Decision, "The 1% cut is not a boundary by the 3% reading (not separated)".** "Not separated" refutes neither H_tail nor H_boundary, and N2 was not read. Correct wording: the 3% reading does not separate tail from boundary, and the drop comes from the layer-15 pairs.
27. **Decision, "Driver lineage from weights alone is not available (Result 42)".** This contradicts Result 42. By the frozen wording H_weights would be not refuted: the median is exactly 6/50 = 0.12, with 48% of cases below, 9% at and 42% above. It can only be stated as the coordinator's judgment that 0.12 is too low to use.
28. **Decision, "the proxy with activity statistics is the cheap instrument for lineage across checkpoints".**
    - The proxy mean|a_k| · s_l · |c̄_g G·d_k + c̄_u U·d_k| is the attribution score that ranks D′(J), with per-context products replaced by means, on the same J contexts. Its 0.70 overlap is largely by construction.
    - It needs the same captures (a_k, s_l) as D′.
    - Neither "instrument for lineage" nor "cheap" is shown.
29. **Limits, "Every held-scale number is on the finite subset ...".** True, but R39 sets free values on all 56 pairs beside those held values (items 10 and 12). Free values belong on the same subset.
30. **Limits, "a selection that excludes the contexts where the replacement's direct contribution is largest ... so the held falls are lower bounds".** This was not measured. What the bank shows:
    - The dropped units are those with an outlier followed by ≥ 6 held layers.
    - The dropped pairs carry higher free-scale ratios: 0.384 against 0.147 at layer 15 with no exclusion, and 0.110 against 0.037 under the 1% cut. They are the pairs that carry the high-background term.
    - The dropped cases have larger free random′ (0.038 against 0.007) and foreign′ (0.047 against 0.015).
    - No value exists for a NaN context, so "lower bounds" has no support.
    - On the dropped pairs readable on common finite contexts, Δ_held keeps its sign in 2 of 3 (none) and 4 of 6 (1%). No reversal is visible, but the magnitude is not representative.
31. **Limits, "A held scale with a floor on the clean divisor ... is a new instrument".** The bank points elsewhere: one held layer never ran away (single arm, 0/56), so holding one layer at a time is the better-supported redesign.
32. **RV table, "null, no exclusion, free; held (finite pairs) 0.163 ...; 0.188 ... (30 of 56) | 0.126 ...; 0.223 ... (30)".** The free values in both columns are over 56 pairs. On the 30 pairs the free null is 0.130.
33. **RV, "differs ... because the two weight the terciles differently: the verdict uses ... the primary cases' tercile shares, the recount splits each third equally".** The shares are thirds in both. The difference is mean-of-tercile-medians against a pooled weighted median (§1). The recount verified no null and no paired difference.
34. **RV, "The sign and size of every difference agree."** The sign agrees; the size does not. Δ_cut 0.029 against 0.008; Δ_held(g1) −0.045 against −0.017; N1 −0.079 against −0.059; N3 −0.042 against −0.030.
35. **RV table, members-alone "(33 pairs) 0.086; 0.139"; cases "I′ free 0.302 (113) | 0.294 (113)"; "own′ 0.509; 0.585 | 0.506; 0.585".** The held members-alone value is over 32 pairs. The recount's I′ free and own′ free are over 149 cases and its own′ held over 124. The rows compare different case sets.
36. **RV, "Six failing inputs: five fail their gate as they must".** Same as item 1.
37. **RV F1, "where the clean RMS at a position is near zero ... concentrated on poles at layers 15 and 26 ... Stolfo et al. ... where the RMS is never near zero; moving it to every upstream layer was the step that broke it".** Same as item 5. The cases' NaN poles span layers 10 to 31. The bank points to holding many layers at once (one layer: 0/56; members, median 3 layers: 1/33), not to the upstream position as such. "Never near zero" at the final norm is unverified.
38. **RV F2, "Holding the scale raises every fall: the unexcluded null from 0.163 to 0.188 (recount 0.126 to 0.223 on the same 30 pairs) ... therefore direct, not norm-mediated".** The like-for-like change is 0.130 to 0.188. The recount's 0.126 is over 56 pairs. For the rest, see items 8, 9 and 24.
39. **RV F3, "H_depth is not refuted; the exclusion's next definition is per layer"; "the one held condition with no non-finite pair and with room".** The stamp is missing (item 17), and so is the unmatched comparison (item 20). The room is read against a g1 ceiling (item 19).
40. **RV F4 and Disposition, "Driver lineage from weights alone is not available; the proxy is the cheap instrument"; "the cuts behave as a tail with the per-layer rule the better exclusion".** See items 27 and 28. A tail is not established (N2 not separated, from one tercile), and "better" is not shown (item 20).
41. **N, "raises every fall rather than lowering it (the unexcluded two-neuron null 0.163 to 0.188 on the 30 pairs ...)".** It is 0.130 to 0.188, and it is the median of every arm that rises (items 8 and 10).
42. **N, "the model's norm partly compensates a replacement and the free-scale fall under-reads a set's direct contribution; the high-background neurons act directly".** See items 9, 23 and 24. The supportable form: their effect does not run through their own layers' norm scale.
43. **N, "(non-finite where the clean divisor is near zero)".** See item 5.
44. **N, "a per-layer 1% cut lowers the null further than the global cut (0.015 against 0.067) and is the exclusion's next definition".** N3 was not read, and the comparison is unmatched (item 20).
45. **J 22:50, "Reading of the mechanism, from the npz: the NaN appears in g and u at the pole after a held norm at a lower layer, where the clean output's RMS at a position is near zero".** The npz holds g and u only at the pole's marked token. It cannot show where the NaN starts or any RMS. "36 of the 150 cases (some held arm)" should be 59 if "some held arm" includes foreign′.
46. **J 23:25, "holding the scale raises every fall, so the norm compensates ... the high-background term is direct"; "the per-layer held null is the one held condition with room".** See items 8, 9, 19 and 24.
47. **Figure `fig1_generic.png`.** Fixes needed in each panel:
    - Panel 1: the y-label says "weighted median, 56 pairs", but the held bars are on 30, 36, 49 and 56 finite pairs while the free bars are on 56. The statistic is a mean of tercile medians. The title "holding the norm scale raises it" compares different pair sets.
    - Panel 2: the title says "every fall is larger", but the bars are medians, and the text box covers the top of the own′ held bar.
    - Regenerate after the corrections.
48. **"Not read" stamps elsewhere.** Correctly carried by R42 (`rules.W1 not read`), CLAIMS G40 to G42, and the journal 22:50 entry for N2 and N3. Missing from R40's "not separated", R41's headline, the Decision (N2, N3 and W1 used as outcomes), RV F3 and F4, N addendum 2, the journal 23:25 entry ("H_depth not refuted"), `NEXT.md` item 6 and the `README.md` SPEC6 line. CLAIMS G39, `README.md` line 12 and `NEXT.md` item 2 also carry "0.163 → 0.188", "raises every fall", "the high-background term is direct" and "non-finite where the clean divisor is near zero".
49. **Timestamps (provenance, minor).** The instance launched at 02:45:40Z, which is 20:45 CST. That is before SPEC6's "drafted 20:50 CST" and its "pre-freeze amendments 21:55 CST". The run's `pg_git_sha` 06c5ae29da42 is the freeze tag, so the freeze did precede the run. The CST stamps cannot be used to order events.

Verified as written: the job's known numbers (0.0036 and 0.0013), held identity 0 and held completeness 0; the free nulls 0.163, 0.067, 0.026 and 0.015, and the held null values 0.188, 0.068, 0.030 and 0.018 on their finite pairs; Δ_held −0.079 and Δ_cut 0.029; N3 −0.042; the case values on 113 cases (own′ 0.509/0.585, cross′ 0.134/0.191, random′ 0.008/0.015, I′ 0.302/0.353, difference −0.014); members-alone 0.086/0.139; single 0.035/0.045; the pairs' own falls 0.474, 0.415 and 0.390; the share of the gap removed (1.5×); the 55 B_t members inside both cuts; W1 0.12 [0.10, 0.14], 0.14 on 113 cases, the proxy 0.70 (0.72 on O*), shuffled 0.0, and "at the line"; the costs (0.305 h from launch to STATUS, units 652 s, 37,331 forwards, 10,965,965 tokens, job wall 0.275 h; study 8.195 + 0.305 = 8.50 GPU-h per `infra/aws_pg/operations/2026-11-02_reuse_generic_run.md`, with SPEC8 running separately).

## 5. Exploratory check: is the larger held fall an artifact of the held definition? (task E)

Question: does the held excess (held − free job fall) carry the signature of the instrument's runaway? Four readings, all over the falls npz (`held_vs_free.py`, `held_excess_ratio.py`):

1. **Next to the runaway.** On the finite contexts of the 137 units that are partly NaN (569 contexts), the per-context held excess has a median of **0.114**, positive in 90%. On the wholly finite units at poles L ≥ 11 (744 units, 7,464 contexts) it is **0.016**, positive in 76%. On the same partly-NaN units, the free falls of the contexts that go NaN (0.215) and of those that stay finite (0.175) are similar. So the excess is a held-scale property and not a property of high-fall contexts.
2. **Against the runaway's trigger.** On wholly finite files at L ≥ 11, the held excess grows with the set's largest within-layer |ā| ratio:
   - own′ g1: Spearman 0.35; median 0.055 below a ratio of 100 and 0.140 at or above it;
   - cross′ g1: 0.45; 0.026 and 0.374;
   - random′ g1: 0.37; 0.005 and 0.073.
3. **Against the run of held layers, where no runaway can occur.** The pl1 arm has no NaN, so there is no selection. Spearman(held layers, excess) is 0.47 for own and 0.42 for cross, and held > free in 49 of 56 own and 42 of 56 cross. Tercile-0 cases show no trend (Spearman 0.01 to 0.16).
4. **One held layer, so no compounding.** In the single-member arm held > free in 41 of 56 pairs, with a median excess of +0.007 (0.035 to 0.045).

Two examples, both on finite pairs, show how large the amplification can be: PL05_05's cross fall goes from 0.053 free to 0.620 held, at a layer-5 pair with no B_t member; PL15_19's from 0.064 to 0.638.

**Reading.** The larger held fall has the same predictors as the runaway (a within-layer outlier in the set, more held layers) and is seven times larger next to it. Much of it is plausibly the held definition's un-normalised growth through the run of held layers, not a property of the model's norm. A small excess survives where nothing can compound (one layer: +0.007; pl1 sets: own 0.383 to 0.437). "The norm compensates" is consistent with that residue, but the size of the held excess in multi-layer sets cannot be attributed to it. This check is exploratory and post hoc.

## 6. Verdict

The frozen result can be closed: the held-scale instrument failed its gates (positive control non-finite; room negative even on finite pairs), every rule is "not read", and the pre-registered outcome is an instrument artifact. The exploratory half cannot be closed as written, for five reasons:

- **Mixed populations.** The held-versus-free comparisons set free nulls on 56 pairs beside held nulls on 30 and 36 finite pairs. Like for like, the unexcluded null goes 0.130 → 0.188 and the 1% null 0.040 → 0.068.
- **The recount checked a different statistic.** The seed-1 recount used a pooled weighted median, so before this read no null or paired difference had been verified independently. This read reproduces every verdict point estimate exactly, with seed-2 intervals within 0.007.
- **The NaN mechanism is asserted, not shown.** The bank instead points to compounding through a run of six or more held layers after a within-layer |ā| outlier.
- **The interpretation does not follow.** "Raises every fall", "the norm compensates" and "the term is direct" do not follow from the quantities measured: the rise is generic (present where no B_t member exists), the finite subset drops the pairs that carry the term, and the held excess tracks the runaway's predictors.
- **The Decision acts on rules that were not read.** It turns N2, N3 and W1 into program practice. W1's conclusion runs opposite to its frozen wording, and the per-layer comparison is not matched on what the cut removes.

After corrections 1 to 49 the defensible exploratory content is narrower:

- The held scale as defined runs away when an outlier is followed by a run of held layers.
- Holding one layer's scale raises a single member's fall slightly (0.035 → 0.045).
- The members-alone fall and the none-minus-1% gap survive holding the scale. That is evidence against the norm-scale mechanism, not for a "direct" path.
- The 3% and per-layer cuts lower the free null to 0.026 and 0.015, while also lowering the own fall.
- W1 sits at its line.
