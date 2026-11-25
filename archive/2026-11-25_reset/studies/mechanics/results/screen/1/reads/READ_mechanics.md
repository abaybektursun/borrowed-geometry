A hole in three papers is not a (proof of read: the first eight words of the last sentence of SPEC §10)

# READ_mechanics: independent reader, MECHANICS screen run 1

Every number in `verdict_mechanics.json` recomputes exactly from the bank with the reader's own code. R1 holds and R3 holds survive every
attack below. R2 reads refuted on a point median 0.021 above its line, with an interval that crosses the line. R4's "not separated" is not a
measurement: the frozen T line flags 352,073 of 352,256 neurons, so the any-flag share is 1.0 in both audit groups.

Reader: Opus 5.5, fresh; did not build or run the screen. Branch `research/mechanics-read` from 08627a7f6. Inputs: the committed bank
(`metrics.json`, `families.json`, `exploratory_families.json`, `contexts/*.jsonl`, `samples/`, `verdict_mechanics.json`) and the four npz files,
which are not committed. They were read from the runner's worktree
(`/Users/abaybektursun/projects/interp_research-mechanics/studies/mechanics/results/screen/1/`). Their sha256 equals the verdict's `files_sha256`.
The harvest bank (`../interp_research-neurons-harvest/bank/neurons/w3/grid/1/out/t15_step1413814/`) was read for q999, pos0_share and topk.
Code (no import from the study's scripts): `read/recount_mechanics.py` and `read/check_samples.py`. Outputs: `read/recount_mechanics.json`,
`read/recount_mechanics_stdout.txt`, `read/check_samples.json` and `read/rerun_verdict.txt`. Bootstrap: 2,000 draws over neurons, seeds 0, 1 and 2,
percentile interval 2.5 to 97.5.

## Items

1. **C, provenance.** The sha256 of `signatures.npz`, `heads.npz`, `flagged.npz`, `contexts/flags.npz`, `metrics.json`, `families.json` and
   `inputs/audit_poles.json` equal the verdict's (asserted). The four npz files exist only as untracked files in the runner's worktree. The
   verdict's numbers therefore rest on files outside git (see item 22).

2. **C, internal consistency.** E equals (D_rep − D_A) / s to 1.1e-7. E′ equals (D_B − D_A) / s to 4.5e-8. E_abl, E_rand and E_neg equal their D
   arrays to at most 9.6e-8. E recomputed from the 8 bin means agrees to 1.6e-7, and P from the bins to 1.2e-7. For the 1,747 flagged neurons,
   E, F and R recomputed from the banked per-position means agree to at most 5.9e-8 (relative for F and R). s equals the larger of the harvest's
   two q999 poles for all 352,256 neurons (relative difference 0).

3. **C, realized ablation.** E_abl − E is exactly 0 for every neuron in layers 0 to 6, which lie below the lowest ablated induction head (layer
   7). At or above layer 7 it reaches 1.18. E_rand − E is exactly 0 in layers 0 to 2 (the lowest random head is at layer 3). E_neg − E is exactly
   0 in layers 0 to 8 (the lowest negative-copy head is at layer 9). The ablation changes only the layers it can reach.

4. **R, frozen lines and counts.** The lines: E 0.2 (null q999 0.00662), P 0.2 (0.0601), T 0.10 (0.01715), U 0.10 (0.01723), F 3. Counts:
   N_E 1,336, N_P 1,077, N_T 352,073, N_U 2,939, N_F 12,875, unexpected 0, any 352,198. Null neurons above each line: E 0, P 9, T 0, U 0.
   All equal the verdict.

5. **R, R1.** N_ind is 1,336 against 0 null neurons, so R1 holds. The layer histogram equals the verdict's: it peaks at 171 in layer 13, and
   layers 9 to 16 hold 1,096 of the 1,336. The induction heads were recomputed from `heads.npz` as the top 8 by prefix score among heads with
   copy > 0: (15,5), (7,5), (19,26), (7,26), (23,7), (19,18), (13,19), (12,24). This equals the banked list. The first head is at layer 7, and
   the share of N_ind at or after it is 0.9948 (equal). A uniform layer distribution would give 25/32 = 0.78, so this test is weak. Seven
   neurons at layers 4 to 6 clear the line with no ablated head upstream. E_early: 1,052 neurons above 0.2, null 0.

6. **R, R1 attack: noise and the floor.** E′ compares two independent non-repeated sets (B against A). Its sd is 0.00125, its max 0.0551 and its
   min −0.0353. Without the floor the line is the null's q999, 0.00662. 94,655 neurons clear it, against 353 null neurons. 13,703 neurons clear
   the null's maximum. So R1 holding does not depend on the 0.2 floor; the floor only sets the count. Under no effect, the noise of E′ is if
   anything larger than that of E: pass 2 repeats pass 1's ids, so the id term cancels in D_rep. The null is therefore conservative. However,
   the failing input `R1_null_swap` reads refuted only because the floor binds. Without the floor, E′ would put 353 neurons above its own q999,
   and R1 would read holds.

7. **R, R1 side finding: the negative side.** 1,237 neurons have E < −0.2, against 0 null neurons. They sit in the same layers (the peak is 164
   at layer 11). The repeat moves neurons in both directions, but the frozen rule and the families count only the positive side. For the top
   100 positive neurons, the median of mean a / s is −0.070 on pass 1 and +0.649 on pass 2. 75 of the 100 have |pass 2| > |pass 1|, and 86 have
   a positive pass-2 mean. So positive E is mostly a neuron firing on the repeat. The top neuron, L12N10523, is one of the 25 exceptions. On
   the four sample rows, 11 of its 16 pass-1 values are below −s (s = 0.266), down to −1.02. Its 16 pass-2 values lie between −0.02 and 0.37. Its R is
   1.58. Its + pole contexts carry no repeat flag (rate 0.00), and the first one is a forum date line: `14.03.2013 at 09:24 Ar[[ash]]ill:`.

8. **R, R2.** The median E_abl / E over the top 100 is 0.771 [0.706, 0.839] with seed 0, equal to the verdict. Seed 1 gives [0.705, 0.832]
   and seed 2 gives [0.706, 0.836]. Ablating the random heads gives 0.980 [0.957, 0.994], and ablating the negative-copy heads gives 0.990
   [0.981, 1.000], both equal. Over all 1,336 neurons the median is 0.809. The smallest E among the top 100 is 0.590.

9. **D, R2's reading is marginal.** The point is 0.021 above the 0.75 line. The interval crosses the line, and 31% of the seed-0 bootstrap
   medians fall below 0.75. The frozen §4 text reads the point (the verdict's deviation 5), so "refuted" is the frozen reading. It should be
   quoted with its interval: refuted at the point, with an interval of [0.706, 0.839] that crosses 0.75. The commit message's bare "R2 refuted"
   overstates it. The numbers agree; this disagreement is about the wording.

10. **R, R2 attack: only 8 heads.** In `heads.npz`, 9 heads have prefix > 0.5 and copy > 0. Only (19,31), with prefix 0.556, is not ablated.
    15 heads have prefix > 0.3 and copy > 0, and 49 have prefix > 0.1 and copy > 0. The median ratio by layer band of the top-100 neurons, with
    the number of ablated heads upstream in parentheses:
    - layers 0 to 11 (2): 0.721, n 45
    - layer 12 (3): 0.892, n 9
    - layers 13 to 14 (4): 0.872, n 23
    - layers 15 to 18 (5): 0.606, n 14
    - layers 19 to 22 (7): 0.915, n 2
    - layers 23 to 31 (8): 0.801, n 7

    The random-head ratio is 0.91 to 1.03 in every band. The ratio does not fall as more ablated heads become upstream. The two layer-7 heads
    alone remove 28% of E for the 45 neurons at layers ≤ 11. So the refutation is not explained by the strongest heads sitting above most
    induction neurons. Ablating 8 of 15 heads with prefix > 0.3 does leave other routes, which is the scope that amendment 9 already states.
    The copying scores of the four ablated heads at layers 7 to 13 are 1.1e-4 to 9.2e-4. The heads at layers 19 to 23 score 0.030 to 0.178. A
    direct-path projection that close to 0 at layers 7 to 13 may not mean copying.

11. **R, R3.** The ratio is 8 [4, 12] with seed 0 (equal to the verdict), 8 [4, 11.5] with seed 1 and 8 [4, 12] with seed 2. The medians are
    0.16 (induction) and 0.02 (random). The − pole gives 2.5 [1.25, 7] (equal). R3 holds. The means are 0.254 and 0.054, a ratio of 4.7. The
    random median is 1 context of 50, so the median ratio moves in large steps.

12. **C, repeat flag.** The flag was recomputed from `window_ids` for all 3,494 poles (174,700 contexts). There are 0 disagreements with the
    jsonl flags and 0 with `contexts/flags.npz`. Every window length equals min(256, tok mod 2048 + 1). The last id equals `marked_id` in every
    context. The tok and a values in `flags.npz` equal the harvest topk for every pole (0 mismatches). One example of each outcome, both from
    the induction family's top 5:
    - Flagged: L08N10704+, rank 0, `the league's\n\nbalanced,[[ that]] makes`.
    - Not flagged: L14N2139+, rank 0, `stacking blade vortex chieftain.N,[[ strength]] stacking blade vortex`. This context is the first token of
      a repeated random-word run. The flag misses the first token of a repeat because the two preceding ids differ, so the flag undercounts.

13. **R, R3 attack: code passages, line passages and window length.** Each context's text (64 before, 16 after) was given one kind. Code means
    at least 3 characters from ``{}[];=<>|\_` ``. Lines means a run of 2 or more line breaks, and not code. Plain means neither.
    - Mean share of + pole contexts, induction against random: code 0.173 against 0.142; lines 0.543 against 0.606; plain 0.284 against 0.252.
    - Pooled repeat rate within each kind, induction against random: code 0.292 against 0.111; lines 0.254 against 0.043; plain 0.230 against
      0.049.
    - The ratio of medians is 6.2 [5.2, 9.6] on non-code contexts and 6.3 [4.0, 10.6] on full 256-id windows only. On plain contexts only, the
      random median is 0, so the ratio has no bound; the ratio of means is 4.96.

    R3 is not carried by code passages, line passages or window length.

14. **D, R4 had no room and has no power for E.** Every audited neuron has T > 0.10 (the minimum is 0.240). So the any-flag share is 1.0 among
    the 249 not-understood poles and among the 351 understood poles, and the difference is 0 [0, 0]. The verdict's "not separated" and the §5
    row "R4 in range: True" are degenerate readings. They should read cancelled (no room) and not scoreable. There is also no power for E. At
    each layer's flag rate, 300 neurons with the audited layers are expected to hold 1.16 induction neurons, and 0 are observed. The per-flag
    shares (not understood against understood) equal the verdict's:
    - E: 0 against 0
    - P: 0 against 0
    - T: 1 against 1
    - U: 0.016 against 0.006, difference 0.010 [0, 0.032]
    - F: 0.056 against 0.034, difference 0.022 [−0.017, 0.064]
    - unexpected: 0 against 0

    Exploratory comparisons, not the frozen rule:
    - Any of E, P, U or F: 0.0723 against 0.0399, difference 0.032 [−0.007, 0.077].
    - The same plus T ≥ 0.9 and unexpected_x: 0.0763 against 0.0427, difference 0.034 [−0.007, 0.079].
    - 16 audited neurons carry one of E, P, U or F, against 15.2 expected at the population's rates.

    The pre-freeze observation (amendment 10: 12 of 13 explanations that describe a repeat are not understood) cannot be tested through R4
    with these flags.

15. **R, T attack.** T's null permutes the id labels. Its median, 0.01561, equals the chance value (K − 1) / (N − 1) = 2047 / 131071 = 0.01562,
    and its q999 is 0.01715. The null is calibrated, and the inflation from 64 tokens per id is only about 0.016. The observed T has median
    0.627, 0.1th percentile 0.136 and 10th percentile 0.459. 99.95% of neurons are above 0.10, 83.8% are above 0.5, and 0.62% (2,168) are at or
    above 0.9. The median by layer runs from 0.48 (layer 12) to 0.80 (layer 1); no layer is near 0.10. The saturation is not an artifact of
    how the narrow set was built. On random ids, the current id explains most of every neuron's variance at every depth. The 0.10 floor was
    frozen without checking T's distribution on the screen's own inputs (the CLAUDE.md rule on room for a kill condition). By layer, T ≥ 0.9
    holds 268 neurons at layer 0, 495 at layer 1, and 205, 143 and 157 at layers 16 to 18.

16. **R, F attack.**
    - **N_F by layer** rises with depth: 159 at layer 0, 1 to 10 per layer at layers 1 to 6, 27 to 278 at layers 7 to 17, 371 to 1,319 at
      layers 18 to 29 (the maximum is at layer 26), and 731 and 559 at layers 30 and 31. Layers 0 to 3 hold 1.3% of the family.
    - **Median F by layer** rises from 0.89 (layer 0) to 2.36 (layer 26). The whole deep population carries more |a| at the first positions,
      and F ≥ 3 is the tail of that shift.
    - **Profile of the 300 banked first-family neurons**, as the median |a| at position p over the mean |a| at positions 64 to 255: 8.2, 8.4,
      7.5 and 6.9 at p = 0 to 3; 6.4 at 4; 4.3 at 8; 2.7 at 16; 2.0 at 24; 1.7 at 32; 1.4 at 48; 1.25 at 63.
    - **The same profile for the layer-matched random family**: 1.4 to 1.55 at p = 0 to 5, 1.3 at 16 and 1.1 at 63.
    - **Reading:** the excess decays smoothly over about 50 positions, and position 0 holds 26% of the positions 0 to 3 excess (25% would be
      an even split). This is a short-context effect on random ids. It is neither a step at positions 0 to 3 nor a single first-token
      attention-sink position.
    - **Natural-text cross-check:** the harvest's pos0_share is the share of a pole's top 50 at window position 0. Its median is 0 for neurons
      with F ≥ 3 and for neurons with F < 3. 0.19% and 0.03% of them, respectively, have pos0_share ≥ 0.5.

17. **R, R attack (why so few neurons are active on gibberish).** R has median 0.043, 99th percentile 0.247 and 99.9th percentile 0.491. The
    share with R ≥ 0.3 is 0.0049 (1,739 neurons).
    - **The line is far above natural activity.** On natural text, R_nat has median 0.054, and only 39 neurons reach 0.3. s is a 99.9th
      percentile, so a typical neuron's mean |a| is about 5% of s on natural text, and 0.3 asks for six times that.
    - **Deep layers are quieter on random ids.** The median neuron gives 0.72 of its natural mean |a| on random ids. By layer, R / R_nat is 2.96
      at layers 0 and 1, about 1.0 at layers 8 and 9, and 0.33 to 0.46 at layers 26 to 31. The share with R ≥ 0.3 is 1.4% at layers 0, 1, 4
      and 5, and 0.03% to 0.08% at layers 18 to 29.
    - **Consequence:** the §5 prediction (0.15) assumed a scale on which 0.3 is ordinary.

18. **C, exploratory families.** token_detector (T ≥ 0.9) has 2,168 neurons and unexpected_x has 923, equal to the file. Both top-300 lists are
    equal, in order, and unexpected_x by layer is equal. Layer 0 holds 12.4% of the token detectors. The file states that it was registered
    after unblinding.

19. **C, verdict rerun.** `verdict_mechanics.py` (sha256 bbedd117…, unchanged since 21a31d5) was rerun into a scratch bank. Its JSON equals the
    committed one except for the bank path, the git sha and the R5 labels path. It exits 4 (R5 pending). The failing inputs:
    - `known_next_pole`: exit 3.
    - `identity_one_neuron`, `ablation_all_heads_one_layer`, `detector_shuffled` and `samples_missing`: exit 4; each gate fails as it must.
    - `R1_null_swap`: exit 4; R1 reads refuted with N_ind 0.
    - `R3_flags_permuted`: exit 4; the ratio is 1 [1, 1.2], not separated.

    Record: `read/rerun_verdict.txt`.

20. **C, samples.**
    - **Sequence rows (10).** The 4 rep rows have pass 2 equal to pass 1 at all 128 positions. Their tokens at positions 133, 168, 208 and 248
      equal those at 5, 40, 80 and 120. The 2 A, 2 B and 2 narrow rows have 0 equal positions between halves. The narrow rows use only the
      2,048 banked narrow ids. No random row contains the BOS id. One natural row contains id 100257, which is a document end and expected.
      In every row, s and E equal `signatures.npz`, and a / s equals `a_over_s` exactly.
    - **Pole rows (5 poles, 3 contexts each).** The contexts equal the first 3 lines of `contexts/<pole>.jsonl` (rank, before, token, after,
      a, repeat). Their E, E_early, E_abl, P, T, U, F and R equal the bank.
    - **Known activation.** The 6 banked contexts' tok and a_bank equal the harvest topk, and |a_job − a_bank| / |a_bank| is 0.0013 to 0.0075.

21. **R, scoring of the §5 predictions and the amendment rows.**

    | quantity | prediction | observed | in range |
    |---|---|---|---|
    | N_ind | 200 [50, 1,000], after the first head's layer | 1,336; share at or after layer 7 0.995 | no (above); concentration yes |
    | heads' layers, frozen §5 text (replaced) | 2 to 8 of 32 | 15, 7, 19, 7, 23, 19, 13, 12 | no (2 of 8) |
    | heads' layers, amendment 3 | spread over 2 to 24, strongest below 16 | max 23; strongest (15,5) | yes |
    | R2 median ratio | 0.4 [0.2, 0.7] | 0.771 [0.706, 0.839] | no |
    | R3 ratio | 4 [2, 10] | 8 [4, 12] | yes (point) |
    | share R ≥ 0.3 | 0.15 [0.05, 0.40] | 0.0049 | no (10 times below the lower bound) |
    | unexpected neurons | 2,000 [200, 20,000] | 0 (unexpected_x, exploratory: 923) | no; the frozen count is 0 by T's saturation |
    | R4 difference | +0.10 [0.00, 0.25] | 0 [0, 0] | not scoreable (no room); the verdict says yes |
    | R5 difference | −0.15 [−0.30, 0.00] | pending (no labels.json) | — |
    | first-positions family, amendment 11 | 300 [50, 2,000], mostly layers 0 to 3 | 12,875; 1.3% in layers 0 to 3 | no (6.4 times the upper bound; deep layers) |

22. **S, suggestions.**
    - (a) Commit the four npz files, or record their S3 paths beside their sha256, so that the verdict rests on versioned files.
    - (b) Retag R4 as cancelled (no room) in RESULTS and the claims list. Report the comparison without T only as exploratory: 0.032
      [−0.007, 0.077].
    - (c) Quote R2 with its interval (item 9).
    - (d) Give the 1,237 neurons with E < −0.2 to the discovery stage beside the positive family.
    - (e) For a next screen, freeze lines from the screen's own distributions. T's line could sit near its upper tail (0.9 was used post hoc).
      R could be read relative to R_nat. F could use a position-profile criterion instead of a fixed ratio of 3.
    - (f) A head-redundancy test of R2 would ablate all 15 heads with prefix > 0.3 and copy > 0, or ablate one head at a time. That needs a
      GPU forward and was not run.

## Bottom line

The bank is internally consistent, and every verdict number recomputes exactly. That covers the lines, the counts, R1 to R4 with their
intervals, the repeat flags of all 174,700 contexts, the samples and the known-activation sample. The rerun of the verdict equals the
committed JSON, and all seven failing inputs exit as they must.

- **R1 holds, robustly.** 1,336 neurons clear 0.2 against 0 null neurons. Without the floor, 94,655 clear the null's 99.9th percentile against
  353. A symmetric negative side of 1,237 neurons is not counted.
- **R3 holds, robustly.** 8 [4, 12], with 6.2 to 6.3 when code contexts or short windows are removed. It is not carried by code passages or
  line passages.
- **R2 is marginal.** It reads refuted at the point, 0.771, but the interval [0.706, 0.839] crosses 0.75. The neurons at layers ≤ 11 lose 28%
  of E when only the two layer-7 heads are ablated. So the refutation says "most of the excess survives removing these 8 heads". It does not
  say "the neurons do not read induction heads".
- **R4 is not a result.** The frozen T line (0.10) sits far below T's distribution on random ids (median 0.627, 99.95% above), so every
  audited pole is flagged and the comparison has no room. The audit sample is also expected to hold only 1.2 induction neurons.
- **F and R behave differently from the predictions.** The first-positions family is a deep-layer short-context effect that decays smoothly over
  about 50 positions; it is not a positions 0 to 3 attention-sink step. "Active on gibberish" is rare because R's line is six times a typical
  neuron's natural-text activity in units of s.
- **H_audit is untested.** This screen cannot say whether mechanics neurons are over-represented among the not-understood poles.
