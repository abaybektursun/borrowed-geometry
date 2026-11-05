A hole in three papers is not a

# INSTRUMENTS (E0 to E6c): a common-sense read of the real inputs and outputs (2026-11-04)

Read-only. Every number below was printed by a short script run with `python3 -I` on the banked files (banks by absolute path under `/Users/abaybektursun/projects/interp_research/studies/instruments/results/`, the committed JSON in this worktree). The scripts lived in the session scratchpad and are not committed (the brief allows one file); each finding states the computation exactly so it can be redone. No model, no download, no API call. Units: falls are fractions of a_P (the target's activation at the marked token), side J, unless named. "Job fall" is `reuse_ablate.job_fall` (mean over contexts with a_P > 0).

## Findings

**1. E1's "resample" arm is a per-neuron random constant held over the whole window, not the resample ablation of the papers it is compared with.**
- Where: SPEC §3.2 ("one draw per forward, written at every position >= start as the mean is"); `infra/pg/instruments_values.py` lines 10 to 12; Result 6; the Decision for Q1 ("resample ablation is the worst choice ... in agreement with the orderings of Li and Janson 2024 and Pochinkov et al. 2024").
- Looked at: `e1/1/t15/values.npz` (`abar`, `median`, `draws`, `draw_idx`), the 48 lines of `samples/e1.jsonl`, the pair npz files.
- Expected: a value the neuron actually takes, and, if it is to be compared with resample ablation, the activation vector of another input at each position.
- Found:
  - Each draw is one of the neuron's own 200 background values, so the value is realistic. But each neuron gets its own random position (`draw_idx` takes all 200 values within one layer), and that one value is written at all 256 positions. The written vector is not an activation pattern that occurs at any position, and it does not vary along the window.
  - Size: over all Olmo neurons the median |draw| is 0.0137 against a median |ā| of 0.0030 and a median |median| of 0.0009. For ordinary neurons (|ā| under 10 times the layer median) |draw| is 4.2 times |ā| in the median. So for ordinary neurons mean, median and zero are three nearly equal small values, and resample is a constant offset of typical spread size. For the 65 neurons above 100 times their layer median, draw/ā has median 1.02 (10th to 90th percentile 0.22 to 1.69): there resample is close to the mean.
  - Noise: the range of the four draws' cross_e falls has median 0.059 over the 56 pairs (above 0.1 on 18 percent), against a mean-value cross_e fall of 0.027. One draw's cross fall is noise of twice the effect being measured; four draws average it down.
  - The samples show this exactly: in PL05_00 the cross set's four resample falls are 0.036, 0.050, 0.079 and 0.049 against 0.027 under the mean and -0.002 under zero.
- What this means: "resample adds the largest generic term" is a property of writing 50 independent random constants into the window. Li and Janson and McGrath's "naturally-occurring set of activations" describe another operation. The ordering may still hold for the real operation, but E1 did not test it.
- Matters: weakens the literature sentence in the Decision for Q1 and the label "resample" in A1. No frozen reading changes.

**2. The zero null of 0.007 is not a floor effect, but "the real cases' ratio does not move under zero" is a pooled coincidence: in the deepest third of cases the median ratio halves.**
- Where: Result 7 (R3 zero -0.003), Result 8, the Decision for Q1 ("the headline ratio 0.293 stands"), CLAIMS I8.
- Looked at: the 56 pair npz and 150 case npz files in `e1/1/t15/e1/`; per-context falls; the cross sets' activations at the marked token (`J_U_a`).
- Expected: if zero simply wrote nothing to neurons already near zero, the zero write would not move a_P at all. If zero removes a generic push that the mean adds, it should remove it from the real cases too.
- Found, on the pairs:
  - The cross_e set's neurons are not near zero on J's contexts: at the marked token their |a_k(x)| has median 0.014 against |ā| 0.0026.
  - Under zero the cross_e write still moves a_P by a mean absolute 0.021 per context (mean value: 0.037), but the signs cancel: signed 0.0035 against 0.027 under the mean. The zero write is active and unbiased, not inert. At layer 26 it is nearly inert (0.0066 per context against 0.029).
  - Paired mean minus zero on the pairs: cross_e +0.018, random_e +0.017, own_e +0.005.
- Found, on the 150 cases (excluded sets):
  - Paired mean minus zero: random_e +0.011, but cross_e +0.0006 and own_e +0.0005. Zero removes the generic push from the random arm of the cases, yet the cases' cross fall stays.
  - By depth (median I over cases, bootstrap over neurons, 2,000 draws, seed 0):

| case layers | cases (neurons) | I under the mean | I under zero | zero minus mean |
|---|---|---|---|---|
| 4 to 10 | 50 (34) | 0.399 [0.297, 0.478] | 0.407 [0.329, 0.495] | +0.008 [-0.062, +0.084] |
| 11 to 20 | 44 (31) | 0.280 [0.208, 0.410] | 0.290 [0.219, 0.399] | +0.010 [-0.053, +0.075] |
| 21 to 31 | 56 (39) | 0.218 [0.094, 0.315] | 0.112 [0.054, 0.243] | -0.106 [-0.143, -0.005] |
| all | 150 (104) | 0.294 [0.231, 0.349] | 0.293 [0.216, 0.356] | -0.001 [-0.048, +0.039] |

  - In the deepest third the median cross fall goes from 0.102 to 0.053. Two cases end to end: L28N4613+:c0, mean value: own 0.483, cross 0.152, random 0.194 (the random set falls more than the cross set); zero: own 0.476, cross 0.016, random 0.008. L26N5599+:c1: cross 0.118 under the mean, 0.004 under zero.
  - 39 percent of cases change their ratio by more than 0.05 between the two values.
  - E6c's marked-token write gives the deepest third 0.155 [0.057, 0.244] (erratum E6-c), so two different instruments agree that the deep cases' mean-value ratio carries a large generic part.
- What this means: zero is a clean null on the pairs. On the cases it does not leave the headline unchanged: it lowers the deep third by half and raises the shallow cases slightly, and the pooled median lands on the same number. The 0.293 is not evidence that the 0.294 was free of the generic term.
- Matters: blocks the sentence "the real cases' ratio does not move under zero" as a stability claim. The headline needs its depth split under each instrument (exploratory; computed after unblinding).

**3. The "1%-excluded" sets still hold always-on within-layer outliers on about half of the pairs.**
- Where: A1's "global top-1% excluded" column, Result 6, "Limits known now" (which names the global mask but not this).
- Looked at: |ā| of every cross_e member against its layer's median |ā| (`values.npz`); median/ā for the same units.
- Found: 27 of 56 excluded cross sets contain a unit above 50 times its layer's median |ā| (median of the maximum: 290x for layer-5 pairs, 244x for layer-15 pairs, 20x for layer-26 pairs). Examples: L2N2601 (ā 0.106, 401x, median/ā 0.87) in four pairs; L4N4791 (0.135, 290x, 0.94); L6N502 (0.215, 244x, 0.97). The global cut is |ā| 0.241, so these units sit below it only because early layers have small activations. They are the same kind of unit as the excluded members (dense, at 23 to 262 times their layer median). The mean-minus-zero cross-fall gap is 0.022 on pairs with such a unit and 0.008 without, but this split follows the layer and is not clean.
- What this means: "excluded" means "the 3,412 largest |ā| removed", not "no outlier left". This sharpens erratum E1-e and the earlier sanity read's finding 4 (the global cut is mostly depth).
- Matters: weakens the A1 column label; a per-layer cut is the natural control.

**4. E1's samples show only layer-5 sides; what they show is consistent.**
- Where: `samples/e1.jsonl` (48 lines), erratum E1-i.
- Looked at: all 48 lines. Three pairs (PL05_00 to PL05_02) x four values x two constructions x own and cross.
- Found: contexts are 257-token windows starting with `<|endoftext|>` and ending at the marked token (PL05_00: a voting-theory paper, marked " apping" of "self-mapping"; a_P 1.80). Each set lists 50 members with (layer, index, ā, written value per draw); the written values equal ā, the median, 0 or the four draws. Own falls: 0.686 (mean), 0.674 (zero), 0.690 (median), 0.691 (resample). The own set's members have |a_k(x)| at the marked token of median 0.064 against |ā| 0.0024, so any of mean, median or zero removes almost all of their activity, which is why own falls do not depend on the value. No sample line holds a B_t member or a deep pair.
- Matters: cosmetic; the samples cannot show the members, as the read said.

**5. E1b: the contexts are sensible and the own falls are real dependence, but one pair per model has a target that does not fire on its own contexts, and Qwen's own falls often leave the sense range.**
- Where: Results 18 and 19, A1's E1b sentence, SPEC §11 ("own fall 0.2 to 0.9 of a_P").
- Looked at: the 108 sample lines; all 56 pair npz per model; `inputs/e1b_items.json` (`J_a_bank`, `lam`).
- Found:
  - Contexts and marked tokens read as one neuron each: gemma PL03_00 ("Montesquieu" -ieu, Slavic "-ka" endings), PL07_01 (" SSL", " Solvent", code tokens), PL06_02 (essay-assignment vocabulary); Qwen PL03_00 ("-seek" compounds), PL07_01 (the second number of a page range, "344-37"), PL04_02 (plural endings "utes", "nels", "Is"). Every prompt ends at its marked token. Qwen's layer-1 single fires at a_P 0.002 to 0.004.
  - Dead sides. gemma PL08_15: on its J contexts the summed target reads a median -0.006 of the bank's activation of neuron a (5 of 12 contexts positive; λ 0.77); own fall -0.379. Qwen PL01_09: -0.88 of the bank's value (2 of 12 positive; λ 14.2, so the partner's term dominates); own fall 1.348, cross 0.853, cross/own 0.633. That 0.633 is Qwen's largest pair ratio, so the upper end of Qwen's p95 interval quoted in the read ([0.05, 0.63]) is this pair. The next ratio is 0.43.
  - Own falls outside 0.2 to 0.9: Qwen 12 of 56 above 0.9, 4 above 1.0; gemma 2 above 1.0 and 1 negative; Olmo 2 below 0.2 (0.14 and 0.19, both layer 5) and none above 0.9.
  - Is the null of 0.004 a sign that the cross sets never touch the target? On Qwen the cross_u set moves a_P by a mean absolute 0.011 per context, the same as the random set (0.011). On gemma the cross_u set moves it by 0.061 per context (random 0.036) with signs that cancel (signed 0.002). On Olmo: 0.086 unsigned, 0.074 signed. The cross sets are upstream and do touch the target (as BUGCHECK_e1b found); on Qwen no more than a random set, on gemma in both directions, on Olmo in one.
- What this means: the null of 0.004 is plausible. The sum-of-two-neurons construction can produce a target that is near zero on one side; no gate checks a_P on the sides against the bank.
- Matters: cosmetic for the medians; the Qwen tail interval and gemma's negative own fall should be stamped with the dead pairs.

**6. E2: on what a reader sees as a loop at the end of an answer, every ranked edit at 64 or more columns removes nearly all of base's loops (P16 most of them), and the random columns remove a sixth or less. The rep flag's differences among the ranked arms come from repetition earlier in the answer.**
- Where: Results 23 to 25, A3, A4, CLAIMS I31 to I34 and I37.
- Looked at: 15 answers by eye (base 3, 57, 190; E 12, 141; D 25, 88, 233; A 64, 175, 281; P64 9, 260; R_KL 44, 199), then every answer of the nine arms (2,700) with one strict readout: the answer is cut at the cap and its last 200 or more characters are an exact repetition of a text unit (period 15 to 1,500 characters, at least two full periods, the unit not mostly whitespace). Eye checks of the readout: base 182 ("Wait, is 2 in Set 1? Yes." three-line cycle), base 239, base 188 and R_norm 261 are verbatim loops; E 137, 157, 262, 180 and D 60, 58 end in ongoing reasoning that varies line by line.
- Expected: the edits make loops less frequent; the arms ordered as by the flag.
- Found:

| arm | answers ending in a verbatim loop (of 300) | reduction against base [95% paired bootstrap over problems, seed 0] | rep flag share |
|---|---|---|---|
| base | 173 | | 0.760 |
| E | 0 | 0.577 [0.520, 0.633] | 0.443 |
| D | 2 | 0.570 [0.513, 0.627] | 0.453 |
| A | 7 | 0.553 [0.497, 0.610] | 0.523 |
| P16 | 26 | 0.490 [0.427, 0.553] | 0.670 |
| P64 | 1 | 0.573 [0.517, 0.630] | 0.507 |
| P256 | 2 | 0.570 [0.513, 0.627] | 0.383 |
| R_norm | 147 | 0.087 [0.020, 0.150] | 0.667 |
| R_KL | 121 | 0.173 [0.107, 0.240] | 0.680 |

  - Paired: E - D +0.007 [0.000, 0.017]; E - A +0.023 [0.007, 0.043]; P64 - P16 +0.083 [0.053, 0.117]; R_KL - R_norm +0.087 [0.017, 0.153].
  - The flag misses long loops. It searches strides of 10 to 45 tokens (`alwayson_edit.rep_flag`). Base 57 ends in a three-line verbatim cycle repeated 11 times in its last 3,000 characters at a period of about 80 tokens, and its flag is False. Of base's 173 terminal loops, 67 have a period above 45 tokens and 27 are not flagged.
  - The edits do not make answers finish: E's cut share is 0.877, base's 0.953. E 12 and D 233 (both unflagged) end in reasoning that circles, with lines repeated at irregular gaps (D 233: "So $S_2$ is not an integer." four times). The ranked edits turn verbatim loops into varied circling that still runs to the cap.
- What this means: E2's question (which factor names the edit) has a different answer on this readout. Direction-only, activation-only and the product at 64 or 256 columns are all equal to the editor's edit within 0.03; the dose saturates at 64; A matches E at an eighth of the loss; and the KL-matched random control is stricter than the norm-matched one (+0.087), the direction H_match predicted. Result 23's "E beats D by +0.080 on an end-of-answer check" depends on the check (strict: +0.007). This readout was built after unblinding and is exploratory.
- Matters: blocks A4 ("the norm-matched control is as strict") as stated, and the separation of arms in Results 23 and 24 as a statement about loops. The flag reads early transient repetition (lists and enumerations, READ_e2 item 28) as much as loops.

**7. E2: the edits introduce a whitespace runaway that base never shows.**
- Where: not mentioned in RESULTS.
- Looked at: P64 problem 9 (274,754 characters in 8,192 tokens, ending in runs of spaces around "`\sqrt`"); every answer's longest run of spaces.
- Found: answers with a run of at least 200 spaces: base 0, E 12 (0.040), D 10, A 2, P16 3, P64 18 (0.060), P256 17, R_norm 1, R_KL 2. They are nested bullet lists whose indentation grows until the text is mostly spaces (E 48 reaches 390,884 characters). Almost all are rep-flagged, so R counts them as loops. No answer in any arm switches language in its last 2,000 characters.
- Matters: a collateral of the column edits that Δloss, KL and accuracy do not see; worth one sentence in A3.

**8. E2: "accuracy" is a completion rate, and the scorer misses two or three correct answers per arm.**
- Where: Result 27, fig_e2 panel d, SPEC §11 ("accuracy of E above base").
- Looked at: every boxed answer against its gold, with the job's normalisation and with a looser one (`\dfrac` as `\frac`, `\sqrt2` as `\sqrt{2}`, `\frac 34` as `\frac{3}{4}`, degrees).
- Found: base boxes 14 answers and all 14 are correct; E boxes 37 and 36 are correct (3 scorer misses: problem 106 `\frac{33}{100}` against `\dfrac{33}{100}`, 141 `11\sqrt{2}` against `11\sqrt2`, 265 `\frac{3}{4}` against `\frac 34`; one real miss, "x=3"). Problem 141 is missed in 8 of 9 arms; every edited arm loses 2 or 3 correct answers (0.007 to 0.010); base loses none.
- What this means: "accuracy" is the share of answers that finish within 8,192 tokens; nearly every finished answer is right.
- Matters: cosmetic for the rules; the label should say so.

**9. E2: the presence penalty of 1.5 is the editor's setting, but at this length it is a near-uniform shift and does not act on loops.**
- Looked at: for each emitted token, whether its id had appeared earlier in the answer.
- Found: share of base's emitted tokens never seen before in the answer: 0.455 (tokens 0 to 250), 0.087 (1,000 to 2,000), 0.045 (2,000 to 4,000), 0.015 (4,000 to 8,192); a base answer uses a median of 456 distinct ids. Base loops start at a median of 4,752 tokens, where about 98 percent of what the model emits is already penalized equally. With the 8,192 cap, 95 percent of base answers are cut inside thinking.
- What this means: the setting is defensible for comparability with the editor. The repetition readout is "a loop forms before 8,192 tokens", so part of R_E is delay (E's median onset is not reached).
- Matters: no change to a reading; one sentence of method.

**10. E3: the clusterer never splits a token and is not a token sorter; Ward's agreement with it holds on pairs whose tokens differ. Average linkage does not make groupings a person would make; Ward mostly does.**
- Where: Results 12 to 14, 17, CLAIMS I16 to I18.
- Looked at: the two sample poles (L02N10963-, L03N6696+), five more (L05N2634-, L11N445-, L12N5641-, and two drawn at random from layers 20 and up, L21N10623-, L25N8888+), with C (names from `inputs/e3_items.json`), V (`partitions.json`), Ward W (`partitions_ward.json`) and the marked tokens from the bank; then pair counts over all 351 poles.
- Found, by eye:
  - L02N10963-: V0 merges "clinical" (18), "dispos-" (12) and "other terms" (6) into 36; Ward separates " clinical" (W0, 16 of 17 clinical), " dispos" (W1, 5 of 5) and " Today" (W3, 6 of 6). A person would make Ward's groups.
  - L03N6696+: the clusterer itself sorts by token here (10 of 11 clusters are one string: " Photo", "bard", "Far", " hereby", "_REDIRECT"); Ward reproduces them (ARI 0.81). V puts 22 contexts of 8 clusters together.
  - L05N2634-: Ward's W0 is the clusterer's "verb right after its subject" (21 of 24, all different tokens). Ward splits the clusterer's "garbled spam word endings" into " decided, died, came, was, were" and plural endings, which reads better than the clusterer's bin.
  - L12N5641-: V matches C at 0.97: the "second occurrence of a repeated word" cluster (10 different tokens) and two kinds of " /" (division slash against breadcrumb after "Home") are separated by the drivers, not by the token.
  - L11N445-: Ward puts 43 of 50 contexts in one group and V 40. L21N10623-: V's largest group (23) and Ward's (16) mix five and six of the clusterer's six clusters. On both poles the clusterer's own sets include a leftover bin ("mid-word fragments and rare tokens", "miscellaneous word-completion").
  - L25N8888+: Ward isolates the 18 " v" fragments exactly; its large W1 mixes adjectives and fragments.
- Found, over 351 poles: the clusterer keeps same-token pairs together with median recall 1.000 (72 percent of poles never split a token), but only 0.175 of its within-cluster pairs share a token (0.334 at layers 1 to 3, 0.112 deeper); more than half on 16 percent of poles (31 percent of low-layer poles). On pairs with different tokens, Ward agrees with the clusterer at phi 0.358 against a 50-permutation 95th percentile of 0.063 (88 percent of poles above); average linkage at 0.190.
- What this means: K is nested inside C on most poles, so ARI(K, C) is held down by K's fine grain (a median 28 distinct strings in 50). The check "W is not the token partition: ARI(W, K) 0.146" is the wrong test for the same reason; the cross-token agreement is the right one, and it supports the Ward reading.
- Matters: strengthens Result 14 (exploratory) on common-sense grounds; weakens R1's token control as a fair comparison.

**11. Readers (E0, E3r): 20 answers are defensible; the question is a surface-form question that the clusterer shares with the reader, and a third of E0's depth contrast is single-token sets.**
- Where: Results 1, 2, 16, 17; CLAIMS I2, I20.
- Looked at: 20 answers drawn with one seed (E0: 3 low real, 3 deep real, 2 same-token controls, 2 mixed controls; E3r: 3 low and 3 deep driver sets, 2 same-document controls, 2 mixed controls), with the set's tokens and the reader's sentence; then E0's labels by the number of distinct marked strings.
- Found:
  - Every sentence names the marked tokens and their positions. 18 of 20 labels are ones I would give. Two I would question: the E0 mixed control of identifier fragments from two neurons ("_Model", ".Spec", " GAM") read coherent as "mid-identifier fragments" (the known control weakness), and the E3r driver set " Mondays, Monday, Tues, Friday, Halloween" read mixed because of "Halloween" (strict).
  - Coherent sets are mostly one string ("cc" of breccia x 11, "atern" of Quaternary x 6); the question ("the same kind of word or symbol, in the same kind of position ... Ignore what the passages are about") rewards token identity. The clusterer is an LLM reading the same text; the driver partition is not. R3 compares them on the clusterer's ground.
  - E0: single-string sets are 26.8 percent of low-band sets and 5.1 percent of deep sets. Coherent shares: single 0.726 (low) and 0.875 (deep); multi-string 0.391 and 0.239. Per-pole means on multi-string sets alone: 0.389 (162 poles) against 0.257 (227), a difference of about 0.13 against the 0.197 quoted.
- Matters: weakens Result 2's depth contrast by a third and puts a qualifier on Result 17 ("less readable" under a token-friendly question).

**12. E5 and E6c: the samples are what they say, and the other-positions channel survives one deep pair followed end to end.**
- Where: Results 28 to 31 and 33.
- Looked at: `e5/1/t12/samples/e5.jsonl` (18 T1/T2 lines, 3 T5 lines); the npz of PL26_03 and PL15_00 in `e5/1/t12/e5/pairs/` against E1's npz; `e6c/1/t15/samples/e6c.jsonl` (6 lines).
- Found:
  - What was held: the inputs of the readers at every layer from the lowest ablated layer to the target (own_u in PL05_00: layers 2 to 5; cross_u: 0 to 5) or the target layer alone ("held1"). What was written in T2: the value at the last position of each row only ("position n_tokens - 1"), which is the marked token. The samples are the three layer-5 pairs again.
  - PL26_03 (7 B_t members in its cross_u set, |ā| 0.25 to 2.9; tokens and a_P bitwise E1's): cross_u falls 0.102 when every position is written and 0.006 when only the marked token is; per context the marked-only falls lie in [-0.011, +0.016] while the free ones range from -0.071 to 0.251. Own falls 0.516 and 0.445. PL15_00: cross 0.157 to 0.026, own 0.347 to 0.270. The claim survives a per-context look.
  - E6c's three sample cases are the known-number cases, and two of them are cases the earlier sanity read flagged: L04N10274+:c2 is the "miscellaneous word fragments" leftover bin (" deton", " batter", " violently", a_P 0.13 to 0.24), and L22N10231+:c0 is one dating-spam text in two spun copies (" Madison" twice). On L11N4690-:c2 (" price"), I_marked 0.248 (own 0.435, cross 0.108) against free 0.290. On the " batter" context of L04N10274+ the own set's marked write moves nothing (-0.024) while the free write takes 0.122.
- Matters: no change. The samples still never show a deep or tail case.

**13. Figures: fig_e1 still carries the withdrawn E1 claims; fig_summary's titles mostly match.**
- Where: `results/e1/figures/fig_e1.png` (unchanged since commit 94f132e72), `results/figures/fig_summary.png`.
- Found:
  - fig_e1 panel c is titled "first-order share of the fall (R4)" and its legend reads "members-alone arm: slope 1.04" and "pooled: slope 0.56 [0.50, 0.62], r 0.90": the claims errata E1-a and E1-b withdrew. Panel a draws no 95th percentile, the practice number. The repo rule is to regenerate figures after every correction.
  - fig_summary: the A1 panel draws the zero-unexcluded tick at the float-tie value 0.661 (exact 0.575; the caption says so). Panel 3 leads with "not separated (amendment 39)" and gives the frozen "cancelled" second, against erratum E2-a. The A3 panel title lacks "exploratory". The figure was drawn at 3e4d1f8c4 and holds nothing from E5 or E6.
  - fig_e2 titles read "cancelled", consistent with the frozen verdict; panel d's "exact-match accuracy" is a completion rate (finding 8). fig_e6c now draws the 0.098 line in panel b. fig_e5's T5 panel prints the registered reading.
- Matters: fig_e1 must be regenerated; the rest is cosmetic.

**14. The common-sense tables of SPEC §11 against the banks.**
- E1: identity falls 0 on every pair; N(mean, unexcluded) 0.163 inside 0.12 to 0.22; the four resample draws' range has median 0.046 to 0.059 by arm (inside 0.1; maximum 0.30); members-alone 0.086 under the same 33 sides' cross_u 0.117 (above it on 9 sides, never by more than 0.02); own falls inside 0.2 to 0.9 on 54 of 56 pairs. No non-finite value in E1, E1b, E2, E3 or E4 `metrics.json`; E5's t12 holds two NaN entries, both in `heldclean_inf`, the registered infinite-input failing input.
- E1b: own falls outside the range (finding 5).
- E2: rep_base 0.760 inside 0.5 to 0.95; generation at 552 to 638 tokens per second per arm (inside 500 to 1,200); Δloss at most 0.0146 nats, far under 0.3; accuracy E 0.110 above base 0.047; base answers are step-by-step mathematics that drifts into repeated "Wait, ..." lines (yes); E's answers visibly less repetitive at their ends (yes, finding 6).
- E3: ARI(V, V) = 1, the null's median near 0, the bank's marked tokens reproduced (READ_e3 items 6 and 12); the top drivers of two contexts in one large average-linkage cluster share 0.10 of their top 200 (READ_e3 item 12), so that clause fails on V's large clusters.
- E0: the same-token controls failed (20 of 30), as recorded; cost $2.98 against the $2.6 estimate, inside a factor of 2.

## Bottom line

A careful person would change five things in RESULTS.md and its figures. Result 7's "the real cases' ratio does not move under zero" should give the depth split, because the deepest third falls from 0.218 to 0.112 and the pooled match is a coincidence (finding 2), and the Decision for Q1 should drop "in agreement with Li and Janson and Pochinkov", because E1's resample is a random constant per neuron, not their operation (finding 1). Results 23 to 25, A3 and A4 should say that on loops at the end of an answer every ranked edit at 64 or 256 columns removes nearly all of base's 173 (0.55 to 0.58 of 300 answers; P16 0.49) while random columns remove 0.09 to 0.17, so the arm differences and "the norm-matched control is as strict" belong to the 10-gram flag, not to looping (findings 6 and 7). Result 2's depth contrast should be stated with a third of it due to single-token sets, and fig_e1 must be regenerated without the withdrawn first-order claims (findings 11 and 13).

## Not checked

- E4's samples and its Ward cases beyond the reader's checks; E0b's 60 answers; E6a's write statistics (offline, no samples).
- Whether the strict end-of-answer readout (finding 6) agrees with a human rater on a blind sample; it was built after unblinding and only spot-checked by eye on 10 answers beside the 15 opened.
- Whether the whitespace runaway (finding 7) comes from the edit, the penalty or their combination.
- Per-position activations: the banks keep a_P and a_k only at the marked token, so what the free write does at the other 255 positions was not inspected.
- The E1b dead-pair check against the bank on E1's Olmo pairs (E1's items carry no per-side bank activation in the form used here).
- Figures other than fig_summary, fig_e1, fig_e2 and fig_e6c were checked from their scripts' title strings, not opened.
- Anything under `research-evaluation/` or E6b (running).
