# READ_e6b: independent read of INSTRUMENTS E6b (OLMo-2-1124-7B)

Reader: Opus 5.5, branch `research/inst-read7`, 2026-11-04. Offline, no model, no weights. Every number below was recomputed by the scripts beside this file, run from the main worktree root on the pulled bank `studies/instruments/results/e6/b/1/`:

- `recount_e6b.py` → `recount_e6b.json`, `.stdout`: N on side J for OLMo-2 and for the four reference banks (E5 T4 Olmo-3, E1 Olmo-3, E1b gemma, E1b Qwen) under three median conventions; side O; set overlaps; falls checked against each job's `metrics.json`.
- `recount_e6b_reported.py` → `.json`, `.stdout`: the exclusion counts, the high-background gate and set, the |ā| profiles of five banks, the background positions, T5 with bootstrap intervals and a depth-matched comparison.
- `recount_e6b_p95_exact.py` → `.stdout`: the weighted 95th percentiles in exact arithmetic.
- `recount_e6b_gap.py` → `.stdout`: OLMo-2 minus Olmo-3 (E1b's rule) on side J, side O and both sides.

Terms. N is the two-neuron null: the fall of neuron J's activation when the 50 top contributors of a different neuron O (the "cross" set) are written to a constant, divided by the fall when J's own top 50 are written (the "own" set); the fall per context is (before − after) / before over contexts with before > 0, then the mean over contexts (`infra/pg/reuse_ablate.py` lines 220 to 231, inlined). "Unexcluded" (u) sets may contain members of B_t, the global top 1 percent of |ā| (ā is a neuron's mean activation over 200 background positions); "excluded" (e) sets may not. The registered statistic is the median within each layer tercile, the three terciles weighted one third each, bootstrap over pairs within tercile (2,000 draws, seed 0).

## Items

**1. The headline N_O2 reproduces exactly.** Unexcluded, mean value, side J: **0.12326 [0.08728, 0.16852]**, n 56 (18, 20, 18), tercile medians 0.0341, 0.2014, 0.1342, weighted 95th percentile 0.438. All 5,807 job falls recomputed from the pair npz equal `e6/b/1/e1b/metrics.json` to 0.0, so the number is also recoverable from the tracked `metrics.json` (the pair npz are untracked, as in every earlier stage). The verdict's interval reproduces only with `verdict2.planted_ref`'s draw order: one `default_rng(0)` drawing a (2000, n_t) index array for tercile 0, then 1, then 2. The coordinator's recount drew all three terciles inside each replicate, which is why its intervals differ. Verdict: **reproduces**.

**2. The median convention is the registered one, and the reading does not depend on it.** `verdict_e1.null` calls `verdict2.planted_ref`. Its `wq` is the inverted CDF ("the smallest value whose cumulative weight reaches q", `studies/reuse/scripts/verdict2.py` lines 17 and 63 to 68): the lower middle value in an even-count tercile. SPEC6's Quantities paragraph names "inverted-CDF weighted quantiles" for SPEC4's null, and E1/E1b/E6b inherit that null. With numpy's median on the same draw indices: **0.1305 [0.0956, 0.1786]**. The record's "[0.0927, 0.1810]" comes from the coordinator's different draw order. Plain median over the 56 pairs: **0.1496 [0.1004, 0.1991]**. Under all three the point is at or above 0.10 and the lower end is above 0.05. The terciles have even counts, so no float tie arises at the median. Verdict: **reproduces**. The convention is correctly described. The other convention would not change the reading.

**3. The excluded and zero variants reproduce exactly.** Excluded, mean 0.0671 [0.0216, 0.1017], p95 0.452. Unexcluded, zero 0.0525 [0.0241, 0.1581], p95 0.675. Excluded, zero 0.0266 [0.0073, 0.0476], p95 0.325. The exact-arithmetic 95th percentiles equal the float ones, so there is no tie of the E1b-g kind. Plain medians: 0.0424, 0.0494, 0.0134. Verdict: **reproduces**.

**4. The reading rests on side J and on the middle tercile. Not in the record.** Side O (O's own and cross sets read on O's contexts) gives 0.0895 [0.0512, 0.1495]. That point is under the 0.10 line, so side O alone would read "not separated". The mean of the two sides gives 0.1040. Leaving one tercile out (point only): without tercile 0, 0.168; without tercile 1, **0.084**; without tercile 2, 0.118. By tercile, the pairs above 0.10 are 6 of 18, 17 of 20 and 12 of 18. Tercile 0 (layers 1 to 10) holds five negative ratios down to −0.274. Side J is the registered side, so the reading stands. It clears the line by 0.023 and is narrower than "the term is in OLMo-2 too" conveys. Verdict: **fine (registered), qualification missing**.

**5. Like for like, the references reproduce, and only one comparison is clean.** Same code, same statistic:

| bank | pair rule | N(mean, u), side J |
|---|---|---|
| E5 T4 Olmo-3 | E1b's | 0.1276 [0.0858, 0.2204] |
| E1 Olmo-3 | SPEC4's pairs | 0.1630 [0.1094, 0.2200] |
| E1b gemma | E1b's | 0.0042 [−0.0257, 0.0414] |
| E1b Qwen | E1b's | 0.0033 [−0.0008, 0.0079] |

- **The clean comparison is OLMo-2 against E5 T4.** Both use E1b's pair rule, E1b's job and the same adapter facts (`olmo2` ≡ `olmo3` in `infra/pg/instruments_adapter.py` ARCH). The token stream is identical (tokens sha `2aca80ca…`), and so are the 200 background positions (verified equal). The differences are the checkpoint (Olmo-3 at `stage1-step1413814`, OLMo-2 at its released base) and the harvest's sampled pool (320 against 360 neurons). OLMo-2 minus Olmo-3: side J −0.004 [−0.108, 0.050] (ratio 0.97); side O −0.073 [−0.125, 0.026] (ratio 0.55); both sides −0.063 [−0.108, 0.003] (ratio 0.62). No gap is separated from zero.
- **The comparison with E1's 0.163 is not clean.** It uses SPEC4's pairs at layers 5, 15 and 26 only, and E1's own job rather than the adapter.
- **The comparisons with gemma and Qwen share the rule and code.** They differ in tokenization and positions, and in scale (item 10).
- **Result 34's ratio uses the unclean number.** Its "its null is three quarters of Olmo-3's" is 0.123 / 0.163. The like-for-like ratio is 0.97 on the registered side and 0.55 on side O.

All four models' nulls in fig_e6b panel a are the same statistic: side J, unexcluded, mean value, thirds. Verdict: **reproduces; Result 34's ratio is overstated in kind (wrong reference)**.

**6. Gates: each could fail on this data except where noted, and each failing-input directory shows the failure.** Each line gives the value against the line, then the failing input and how it works.

| gate | value / line | failing input; mechanism |
|---|---|---|
| harvest G0 | max over layers 0.0061 (layer 3; layers range 0.0017 to 0.0061) ≤ 0.01 | gelu_tanh: 0.025 to 0.569 per layer (all 32 layers over the tolerance); u × 1.1: about 0.10 on every layer. Same comparison code, with the activation swapped. Has room. |
| known_activation | 0.0, exact (as on E1b g4, q4b and E5 T4) | another pole's bank: 0.627 |
| completeness | 0.00094 | wrong layer: 0.258. Ten times the tolerance on the failing side. |
| capture | 0.0 | 1.014 |
| coefficient | 1.9e-7 | 0.687 |
| own_fall (median over 30 singles) | 0.4217 ≥ 0.3, recounted | partner's sets: 0.0834. A real measured arm. |
| random_matched | 0.0165 < 0.211 | own in place of random. **Cannot not fail** (own < 0.5 × own is impossible), as erratum E1b-f said. |
| identity | 0.0 over 142 sides | 0.999 |
| resample_known | 0.0 | 2ā: 0.394 |
| planted | 35 of 36 = 0.972 ≥ 0.9 (the one failing side is PL24_54, where dose 10 moves less than dose 1) | same-layer neuron: 0.0. Exact by construction. |
| samples | 54 | 0 (file absent). Trivial. |
| exclusion | 0 B_t members in excluded sets, recounted | 773 in the unexcluded sets, recounted. By construction. |
| t5_capture | 0.0 | 0.867. Not a gate on the reading (`verdict_e6.py` drops `t5.` from the cancel list). |
| high_background (reported) | **0.387 = 12 of 31 layers, under 0.5: fails** | Gaussian ā: 0.0. The real value and the failing input both fail, so at its line the gate cannot tell OLMo-2's ā from noise. The same holds on Olmo-3: E1 bank 0.387, T4 0.355. |

On the known number: a median |a_ours − a_bank| of 0 means at least 9 of each pole's 16 contexts are bitwise equal. `known_number_e1b_o2.json` prints 2 per pole (6 equal pairs). The record's "equal at 16 top contexts" overstates what the artifact shows. Other evidence shows the job does compute activations rather than copy them: at window 256, a_before over the bank's a at window 2048 has a median of 0.968, with p5 0.29 and p95 1.87.

The ten failing-input directories each stamp their target gate failed: exit 3 for G0, T5, known and completeness; exit 4 for the others. Verdict: **reproduces**. Result 34's "Every gate passed with its failing input failing" is wrong for the high-background gate, and the random_matched failing input carries no information.

**7. The samples are what the spec says.** I opened the following.
- **Harvest.** Top contexts in `contexts.jsonl` for L07N8341+ (" aire", " and", " namely", " but"; 45 distinct documents in its top 50), L07N10397+ (" again" 28 times and " Again" 13 times in its top 50; a = 2.317 at g 1.023, u 3.078, which equals silu(g)·u) and L22N10498+ (" was", " to", " be"; a = 35.05). In `first_batch.json`, L00N9354± contexts are spam and dating-site web text: real corpus text of low quality. a equals silu(g)·u to four digits in every context checked.
- **E1b job.** Records in `e1b_o2.jsonl`, pair PL07_00, side J: model o2; 257 tokens, which is BOS 100257 plus a 256-token window with the marked token last; own_u fall 0.594 and cross_u fall 0.245 under the mean. The written values sit in the right place: ā for mean, equal to `values.npz` to 0.0; 0.0 for zero; the set's median for median; the four draws for resample. The random_u arm for this pair, read from the npz, falls 0.054 (layers 1 and 3 to 6, no B_t member). Single L01N9431+ random_u falls −0.003, with all members in layer 0 (the only upstream layer).
- **Set checks.** cross_u on side J equals own_u on side O in 56 of 56 pairs, as E1b's rule states. Within a pair, documents and marked tokens are disjoint. Across pairs, 79 of 1,248 documents recur, at most 5 times. 2 of 112 sides have 11 positive contexts rather than 12.
- **Set overlap.** Own and cross sets share a member in 54 percent of OLMo-2 pairs, and a B_t member in 41 percent. On gemma, whose null is about 0, the shares are 62 and 61 percent. Shared high-background members alone therefore do not make the term.

Verdict: **fine**.

**8. The T5 numbers reproduce, but the units are misstated and the comparison has no power and is confounded by depth.** Per member, the median over positions of |ā_k| ‖γ_post ⊙ W_down[:, k]‖ s_l / rms(h_l), then the median over members:
- OLMo-2 0.2993 (p90 2.070; 71 members, recounted as the distinct B_t members of the side-J cross sets);
- Olmo-3 0.8964 (34);
- gemma 0.0873 (189);
- Qwen 0.1129 (61).

Problems:
- **Units.** 0.299 is relative to the residual's RMS, not its length. As a share of the length it is 0.299 / √4096 = **0.0047 (0.47 percent)**. This is the unit error that erratum E5-b corrected. The SPEC "Reported" paragraph, Result 34 and I51 all say "0.30 of the residual's length".
- **No power.** OLMo-2 over Olmo-3 (both over √d): **0.334 [0.179, 1.071]**, an interval that contains 1. A planted doubling of OLMo-2's own members reads **2.0 [0.77, 5.19]**, so this per-member statistic cannot separate 2 from 1. E6a was cancelled for the same reason.
- **Depth.** Olmo-3's 34 members come from E1's pairs and sit at layers 7 to 25. OLMo-2's 71 come from E1b-rule pairs and sit at layers 6 to 30, with 39 at layers 26 or deeper (median 0.179). Restricted to layers ≤ 25 (32 members), OLMo-2's median is **1.165**, against Olmo-3's 0.896: ratio **1.30 [0.66, 3.42]**.
- **Positions.** The positions differ too: E1's 200 for Olmo-3, E1b-rule positions for OLMo-2.
- **Four points.** The orderings of write and N agree (Olmo-3 > OLMo-2 > Qwen ≈ gemma), and two of the four points sit at zero. They cannot test proportionality against a threshold or a saturating relation.

"A third of Olmo-3's" and "the term's size does not scale with the members' write" are **not supported**. "About three times gemma's and Qwen's" holds roughly: raw 3.4 and 2.65; over √d 2.7 [1.6, 6.4] and 2.1 [1.3, 4.4].

**9. The |ā| profile and the high-background set reproduce.** Median |ā| from layer 0 to layer 30: OLMo-2 0.00052 to 0.0525 (100.1-fold); Olmo-3 under T4 0.00036 to 0.0427 (119.7-fold; on E1's bank 125.5-fold). Both are at the same 200 positions. For context, gemma falls (0.65-fold) and Qwen rises 45-fold. "The same shape" separates the two OLMo models from gemma, not clearly from Qwen. The record claims nothing more. B_t holds 3,412 of 341,248 entries at a cut of 0.268, 1,732 of them in layer 30. The largest three are L27N3008 21.93, L26N7755 21.17 and L28N1897 20.05. Verdict: **reproduces**.

**10. Confounds the decision leaves out, and how far the record goes.** With two models on each side, every property shared by OLMo-2 and Olmo-3 and absent in gemma and Qwen is collinear with "lineage":
1. No input norm before attention or the MLP. Gemma has pre- and post-norms; Qwen has pre-norms.
2. Scale: d_model 4096 against 2560, 7B against 4B, MHA 32/32 against GQA, untied against tied embeddings (`results/e1b/read/OLMO_DIFFERENCES.md`, Part A).
3. QK-norm over the whole projection rather than per head. This is verified for Olmo-3 in `olmo_diff_arch.json`. For OLMo-2 the adapter asserts that q_norm and k_norm exist, not their dimension.
4. The tokenizer. OLMo-2's is byte-identical to Olmo-3's, so the harvest reused the olmo3 corpus tokenization: the same token stream and the same positions. That makes OLMo-2 against Olmo-3 matched. Gemma and Qwen see the same documents under other token boundaries.
5. The probe corpus. It is `allenai/dolma3_mix-6T-1025-7B` (`infra/pg/neurons_corpus.py` line 40), Olmo-3's own pretraining mix. The measured text is in the OLMo models' training distribution. How much of it OLMo-2, gemma or Qwen saw is unknown.
6. The training recipe: the same lab, z-loss, no distillation.

Shared code is not a confound. The write is the same forward pre-hook on `down_proj` for all four models. Set selection uses the adapter's identical olmo entries, checked on OLMo-2 by completeness at 0.0009. The pair rule is the same code, copied into the job, and the dry run asserts identical output on three banks. The checkpoint stage differs (Olmo-3 stage 1, OLMo-2 released base), which removes "stage-1 checkpoint" as an explanation.

The registered wording, "the OLMo lineage, architecture or shared recipe, carries it; the Olmo-3-specific-run explanation is refuted", is **supported**. The record goes further in three places:
- (a) The Decision lists **QK-norm** as an OLMo-lineage property. Gemma 3 and Qwen 3 both have QK-norm (per head; `olmo_diff_arch.json` lines 176 and 181). The Decision also omits scale and the probe corpus.
- (b) "Not proportional to the members' write scale (E6b against E5 T5)" is not supported (item 8).
- (c) "On any OLMo-family model the instrument is zero at every position with the exclusion, or the mean at the measured token only with the exclusion", and the method note's "so the rule above is the rule for the OLMo family". The marked-token instrument never ran on OLMo-2. OLMo-2's zero-excluded 95th percentile is 0.325, against the 0.205 that the rule cites for Olmo-3.

Verdict: **registered reading supported; Decision overstated**.

**11. The high-background line is reported faithfully, under the wrong citation.** Amendment 43 says "T4's high-background gate is reported, not read", which names E5 T4 only. E6b's own paragraph registers the gate as "a high-background set exists reported". So reporting 0.387 without reading it is pre-registered for E6b, and the citation should be that paragraph (with E1b-f), not amendment 43. The value is OLMo-2's own: 12 of 31 layers have a top-1 percent cut ≥ 10 × the layer median, recomputed from `values.npz`. It equals E1b-f's Olmo-3 0.387 because both are 12/31. Verdict: **fine, mis-cited**.

**12. The figure, the grid, the README and the claims.**
- **fig_e6b, panel a.** The values and intervals match the verdict, and the construction labels are right.
- **fig_e6b, panel b.** It plots the profiles above. Its legend "Olmo-3-1025-7B (E5 T4)" omits the `stage1-step1413814` checkpoint.
- **§14.** 0.123 lies inside the predicted [0.04, 0.18], and "lineage" was one of the two predicted readings, so "landed" is right. The prediction covered two of three outcomes. The third ("specific", interval below 0.03) had little room: gemma's own interval [−0.026, 0.041] would have read "not separated".
- **README.** 12.2 + 0.6 + 0.2 + 5.0 = 18.0 GPU-h, correct. E6b's 4.97 h (launch 20:12:55Z to STATUS 01:11:20Z) matches `pipeline_status.json` and the operations record.
- **Claims.**
  - I49 HOLDS: correct, with item 4's qualification.
  - I50: correct.
  - I51: wrong unit, and its last clause is not supported. It should be retagged.
  - I52: "every registered gate passed" contradicts the failed high-background gate.

**13. Smaller points.**
- "bf16 weights with fp32 residual arithmetic". The readout forwards run in bf16 end to end (`neurons_harvest.load_model`, dtype bfloat16, sdpa). fp32 applies to the attribution and completeness arithmetic. This is the same for every model.
- NEXT's "a post-norm model outside the OLMo family". Gemma 3 is such a model, and its null is 0.004. The test needs a model with output norms and no input norm.
- The run facts reproduce: 62,568 forwards, 1,068 s after load, 50,515,866 tokens at 3,263 tokens per second, sha `7df9a825`, window 256, BOS kept.

## Disagreements with the record (errata, in order of importance)

1. **The T5 conclusion is not supported.** This hits Result 34, the Decision on the cause, I51 and the SPEC "Reported" paragraph. OLMo-2 over Olmo-3 per member is 0.33 [0.18, 1.07]. A planted doubling reads 2.0 [0.77, 5.19]. Depth-matched (members at layers ≤ 25), OLMo-2's members write 1.30 [0.66, 3.42] times Olmo-3's. The two models' members come from different constructions and positions. Withdraw "a third of Olmo-3's" and "the term's size does not scale with / is not proportional to the members' write". Retag I51 NOT SEPARATED.
2. **The T5 unit is wrong** in SPEC, Result 34 and I51. 0.30 is relative to the residual's RMS. As a share of the residual's length the write is 0.0047 (0.47 percent), against Olmo-3's 1.4 percent (erratum E5-b's units).
3. **The Decision's list of lineage properties is wrong and incomplete.** QK-norm is present on gemma and Qwen too (per head; OLMo's spans the whole projection). The list omits scale (d 4096 against 2560, 7B against 4B, MHA against GQA). It omits that the probe corpus is Olmo-3's own pretraining mix (dolma3_mix-6T-1025-7B). Every item is collinear with lineage. Keep the registered wording and drop "a property of the OLMo lineage" stated as settled.
4. **"Its null is three quarters of Olmo-3's" uses E1's 0.163**, which is not like for like. Against E5 T4 the ratio is 0.97 on side J (gap −0.004 [−0.108, 0.050]), 0.55 on side O and 0.62 for both sides; no gap is separated. Add the qualification: side O alone reads 0.0895 [0.0512, 0.1495] (under 0.10), and without the middle tercile the point is 0.084. The registered side-J reading clears by 0.023.
5. **Result 34's "Every gate passed with its failing input failing", and I52's "every registered gate passed", are wrong.** The registered high-background gate failed (0.387 < 0.5), and its failing input also fails. random_matched's failing input fails by construction. Cite E6b's paragraph ("reported"), not amendment 43, which names E5 T4.
6. **The practice extension goes beyond the data.** It appears in the Decision ("on any OLMo-family model…") and in the method note's postscript ("the rule above is the rule for the OLMo family"). The marked-token instrument has not run on OLMo-2. OLMo-2's zero-excluded 95th percentile is 0.325, not the 0.205 the rule cites. State it as untested on OLMo-2.
7. **Minor.**
   - The known number is "a median of 0 over 16 contexts per pole (at least 9 bitwise equal), 6 printed", not "equal at 16".
   - The coordinator's numpy-median interval is [0.0956, 0.1786] under the verdict's draw order (the record's [0.0927, 0.1810] uses another).
   - fig_e6b's legend should name Olmo-3's `stage1-step1413814`.
   - The run line's "fp32 residual arithmetic" should read "bf16 forward, fp32 attribution".
   - NEXT should say "output-norm-only" rather than "post-norm".

**Does the registered reading (the term is in OLMo-2 too) stand on the artifacts?** Yes. N_O2 = 0.1233 [0.0873, 0.1685] reproduces exactly and clears the 0.10 line with its interval above 0.05 under every median convention. Three qualifications apply. It clears on the registered side J by 0.023, and side O (0.090) and the leave-out-the-middle-tercile point (0.084) would not clear it. It names a bundle of properties the two OLMo models share (no input norm, scale, tokenizer, recipe, and a probe corpus drawn from Olmo-3's own training mix), not any one of them. And nothing in E6b shows that the term is unrelated to the members' write.
