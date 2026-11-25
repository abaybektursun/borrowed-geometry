# ALWAYSON, different-model read (Opus 5.5), 2026-11-02

Every pre-registered number recomputes exactly (A1 11, A2 12, room bound 84, C_norm 0, C_rand mean 1.31). Every gate and rule outcome follows from §5 and §6. The headline sentence "different populations" does not follow. The two sets overlap 8.6 times more than uniform chance. Block 15's two largest-|ā| neurons are loop-writing neurons. Under the note's own measure (mean |a|), 25 of 128 are in the block top 1% and 30 of 128 in the global top 1%. In exploratory checks, the index position of the loop neurons accounts for most of the enrichment.

Read-only on `/Users/abaybektursun/projects/interp_research-reuse`. Spec, verdict script, items and instrument code are unchanged since `alwayson-freeze-1` (`ca772e13e`), and `metrics.pg_git_sha` is `ca772e13ec64`. Reader scripts:
- `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/9b12fe90-628d-48c7-977a-bba6e4969df4/scratchpad/read_alwayson/recount_reader.py`: the pre-registered quantities, own code, scipy Spearman, bootstrap seed 2.
- `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/9b12fe90-628d-48c7-977a-bba6e4969df4/scratchpad/read_alwayson/explore_reader.py`: exploratory checks, not pre-registered.
- `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/9b12fe90-628d-48c7-977a-bba6e4969df4/scratchpad/read_alwayson/longsent.py`: sentence lengths.

## Numbers

### Pre-registered quantities

| quantity | verdict / metrics.json | recount_fable.txt | reader | agree |
|---|---|---|---|---|
| k per block; k global | 36; 860 | 36; 860 | 36; 860 (no tie at either cut) | yes |
| A1 (block 15 + block 19) | 11 | 11 | 11 (8 + 3) | yes |
| A2 | 12 | 12 | 12 (7 + 5) | yes |
| T2 members in blocks 15; 19; room bound | 20; 75; 84 | 20; 75; 84 | 20; 75; 84 | yes |
| C_norm in T1 / T2 | 0 / 0 | 0 / not computed | 0 / 0 | yes |
| C_dir in T1 / T2 | 1 / 4 | **not computed** (the 1 and 4 in the file are the verdict's counts, printed back) | 1 / 4 | yes, but see M5 |
| C_rand in T1, mean over seeds 0–99 (max) | 1.31 (4) | 1.31 (4) | 1.31 (4); exact hypergeometric mean 1.286; P(A1 ≥ 11) = 4.6e-8 | yes |
| C_rand in T2, mean | 1.70 | not computed | 1.70 (max 6); exact 1.70 | yes |
| Spearman(index, column norm), block 15 | 0.3008 [0.2707, 0.3298] (seed 0) | 0.301 [0.271, 0.331] (seed 1) | 0.3008 [0.2705, 0.3310] (seed 2) | yes |
| Spearman(index, \|ā\|), block 15 | −0.2834 [−0.3154, −0.2514] | −0.283 [−0.316, −0.252] | −0.2834 [−0.3133, −0.2506] | yes |
| Spearman(index, column norm), block 19 | 0.5457 [0.5194, 0.5713] | 0.546 [0.519, 0.571] | 0.5457 [0.5196, 0.5701] | yes |
| Spearman(index, \|ā\|), block 19 | −0.3266 [−0.3579, −0.2945] | −0.327 [−0.356, −0.295] | −0.3266 [−0.3588, −0.2953] | yes |
| split-half Jaccard, blocks 15; 19; minimum over 24 | 0.946; 0.946; 0.895 | same | same | yes |
| identity max \|Δā\|; failing input (hook on up_proj) | 0.0; 4.709 | 0.0; 4.71 | 0.0; 4.709 | yes |
| range: cut / median \|ā\|, blocks 15; 19 | 10.351; 11.319 | 10.4; 11.3 | 10.351; 11.319 | yes |
| loop set percentile rank by \|ā\| (share of the block below), median 15; 19 | 79.70; 73.21 (%) | 0.797; 0.732 | 0.797; 0.732 | yes |
| top three loop ranks by \|ā\| | 0.9989–0.9997 (15); 0.9936–0.9967 (19) | same | same | yes |
| with position 0 included: A1; A2 | 11; 12 | — | 11; 12 | yes |
| share of T2 in the last 6 blocks; block 23 | 0.803; 330 | — | 0.803; 330 | yes |
| sources sha256; items sha256; loop set equals the frozen manifest | ok | — | ok (all three files, both blocks) | yes |

The recount and the verdict agree on every pre-registered number. The one exception is C_dir, which the recount never computed (M5).

### Reader's exploratory numbers, not pre-registered

| quantity | value |
|---|---|
| ranks by \|ā\| of the loop neurons in T1 | block 15: 1, 2, 4, 12, 13, 18, 20, 36 (neuron 50 sits exactly at the cut); block 19: 12, 22, 23 |
| block 15 top five by \|ā\| | 1184 (loop), 1047 (loop), 66, 39 (loop), 95 |
| block 19 top five by \|ā\| | 0 (ā 4.19, 7× the second; not loop), 6, 16, 14, 28; none loop |
| counts under the note's measure m = mean \|a\| | A1(m) 25 (13 + 12); A2(m) 30; C_norm in T1(m) 0 |
| Jaccard of T1 by \|ā\| with T1 by m | 0.20 (block 15), 0.33 (block 19) |
| index-matched null for A1: each loop neuron replaced by a random non-loop neuron within ±h indices, 2,000 draws | ±25: 9.5 [5, 14], P(≥11) 0.34; ±50: 8.7 [4, 13], 0.21; ±100: 7.6 [3, 12], 0.10; ±200: 6.4 [2, 11], 0.04; ±400: 4.5 [1, 9], 0.004 |
| loop neurons with index ≤ 100: 38 of 128 (uniform 3.6); percentile-matched null (±1%, 500 draws) | matched on m: 29.1 [25, 34]; on \|ā\|: 7.4 [3, 12]; on column norm: 4.9 [1, 9] |
| loop set column-norm percentile, median | 0.28 (block 15), 0.33 (block 19); 47 and 40 of 64 below the block median; 0 and 2 of 64 in C_norm |
| Spearman(column norm, \|ā\|) | −0.30 (block 15), −0.40 (block 19) |
| Spearman(index, column norm) over all 24 blocks (`metrics.json results.spearman`) | positive in blocks 0–2 and 12–23; **negative with intervals excluding 0 in blocks 3–8** (−0.11 to −0.31); near 0 in 9–11 |
| Spearman(index, \|ā\|) over all 24 blocks | negative in all 24 (−0.15 to −0.50) |
| global cut / global median \|ā\| | 21.4 (cut 0.120, median 0.0056) |
| loop set ∩ C_dir | 31 (block 15), 18 (block 19) of 64 |
| Mann-Whitney, loop set against the rest of the block, \|ā\| | p 2.5e-7 (block 15), 2.2e-4 (block 19) |

## Gates and rules (task item 2)

- **The gates follow §5.** Known weights: on-instance bfloat16 hashes equal `base_sha256`, and blocks 14 and 18 fail. Loop set: the item set equals the manifest and the frozen-manifest file, and the shift-by-one input fails. Split-half: halves are [0, 1000) and [1000, 2000) in draw order, and the permuted input gives 0.0 in the read blocks. Identity: the main forward's first 20 windows against a re-forward, and the up_proj hook gives 4.71. Range: reported only, and it decides B1. A gate counts as "ok" only when its value passes and its failing input fails on the same bank. That design is correct.
- **The rules follow §6, and every outcome follows from the numbers.** A1: 11 < 32, so refuted. A2: 12 < 32 with bound 84, so refuted and not "no room". B1: C_norm 0 is neither ≥ 11 nor < −5, so neither. B2: all four intervals lie outside [−0.1, 0.1], so not refuted.
- **The §7 outcomes match GRID.md.** One row is refuted: Spearman in block 19, 0.546 against [−0.4, 0.3]. Six rows are not refuted.
- **Spec defects the documents should carry.** The review states only (a).
  - (a) B1's refuted branch needs C_norm < A1 − 16. It cannot fire for A1 ≤ 16. The author's own §7 prediction (A1 12 [4, 30]) placed A1 mostly in that range, so B1 was expected to have no room.
  - (b) B2 ignores sign, but H_index is directional. Its "large neurons" clause has the wrong sign: low index goes with smaller columns.
  - (c) The §7 refuted-if ranges for A1, A2 and C_norm start at 0, so they can fire only from above. C_norm's 0 lies outside its predicted interval [8, 40].
  - (d) The "known number" is a weight hash. No gate checks the forward's output. The Gated DeltaNet blocks ran on the torch reference path under transformers 5.9.0, while §9 named 5.20.2 and said the job pins it. The job did not pin it. A deterministic but wrong forward would pass identity, split-half and range.
  - (e) The §7 GPU-time row reads job wall time (0.090 h). The billed instance time is 0.14 h. Neither changes the outcome.

## Samples (task item 3)

`samples/windows.jsonl` holds ten windows of real web text: a spam page about SQL servers, a laptop-diagnostics page, a TeamDesk support menu, a mango-dryer page, an Elementor plugin review, a news story on Darryl Strawberry, a board-game review, a Statistics Canada fact sheet, a Wikipedia-style "Lake island" text and a running blog. The `doc_id` values equal `abar.npz doc_ids`. Every corpus ā in the file equals `abar.npz` to 1e-7, and the m values match too. Per-window means of the top neurons sit near their corpus ā. Block 19 neuron 0 reads 3.8 to 4.9 on each window against ā 4.19 and m 4.19, so it is positive on every position. The hooked tensor is [16, 512, 3584] bfloat16.

## Items, must-fix first

### Must-fix

**M1. "Different populations" overstates the result.** It appears in four places:
- `RESULTS.md` L12: "H_on refuted: the loop-writing neurons of the weight-space edit and the high-background neurons are different populations".
- `JOURNAL.md` L2034: "Decision: the loop-writing neurons and the high-background neurons are different populations".
- `NEXT.md` L37: "The loop-writing population and the high-background population are different".
- `REVIEW_alwayson.md` L41: "records that the loop-writing population and the high-background population differ".

The same paragraph reports an 8.6-fold overlap. Block 15's ranks 1, 2 and 4 by |ā| are loop neurons. Fix: "H_on refuted: 117 of the 128 loop-writing neurons are outside their block's top 1% by |ā| (11 against a line of 32). The high-background set is therefore not an edit target list by this test. The two sets still overlap more than uniform chance (11 against 1.29)." See item 5 below.

**M2. The enrichment is compared against uniform draws only.** `RESULTS.md` L6: "so the loop set is enriched about eight-fold over chance". Also REVIEW F1 and the RESULTS decision. A structured control is missing. In an exploratory index-matched null (±50 indices), 8.7 [4, 13] of 128 land in T1, and 21% of draws reach 11. Fix: give 8.6-fold against uniform, then the index-matched number, labelled exploratory. Add that block 15's two largest-|ā| neurons are loop neurons.

**M3. The counts under the user's own measure are missing.** The note's refuting observation is stated in "mean |activation|" (`sources/NOTE_2026-11-02_weightspace.md` L56–57). §2 banks m as "the note's wording". The documents report only |ā|. Under m, A1 is 25 (13 + 12) and A2 is 30 against the line of 32, while C_norm stays 0. Fix: add one sentence to Result 2, labelled exploratory: under mean |a|, 25 of 128 within block and 30 globally, still under 32; the frozen |ā| rule decides.

**M4. The token count describes the wrong forward.** `RESULTS.md` L3: "ā is each FFN neuron's mean activation over positions 1 to 511 of 2,000 windows of 512 tokens (1,049,600 tokens)". The figure 1,049,600 counts all 2,050 forwarded windows, including the identity re-forward, the up_proj forward and the ten sample windows. ā averages 2,000 × 511 = 1,022,000 positions. Fix: "(1,022,000 positions; 1,049,600 tokens forwarded in all)".

**M5. C_dir is listed as recounted, but the recount never computed it.** `REVIEW_alwayson.md` L13: "C_norm in T1 / T2; C_dir in T1 / T2 | 0 / 0; 1 / 4 | 0; 1 (T2 not recounted)". Also L3: "its own top-1% sets, counts, controls". `fable_alwayson_recount.py` has no C_dir code. The 1 comes from its `VERDICT:` line, which prints `verdict.json counts`. Fix: write "C_dir not recounted". The reader's recount from `u_proj` gives 1 / 4.

**M6. A2's prediction is misstated.** `REVIEW_alwayson.md` L35: "A2 4 → 12 and C_norm 20 → 0 landed only inside their refuted-if bands". A2 = 12 lies inside its predicted interval [0, 15]. Only C_norm missed its interval [8, 40]. Fix: "A2 4 → 12, inside the predicted interval [0, 15]; C_norm 20 → 0, outside [8, 40] and on the floor of [0, 60], which cannot be crossed from below".

**M7. The proposed next control cannot fail.** `REVIEW_alwayson.md` L41: "whether the eight-fold enrichment survives a matched control (64 neurons per block matched to the loop set on |ā| rank)". T1 membership is defined by |ā| rank. A set matched on |ā| rank reproduces the count by construction. Fix: match on neuron index, on m, or on the selection's contrast term. The index-matched null (M2) already gives 8.7 [4, 13].

**M8. The index–column-norm claim is selective and too strong.**
- `RESULTS.md` L9: "in this model a neuron's index predicts its background activation and its output column norm".
- `REVIEW_alwayson.md` L31: "Neuron index is a model property in Qwen3.5-0.8B … +0.33 and +0.08 in the first two blocks".
- `NEXT.md` L37: "neuron index predicts … column norm (+0.3 to +0.55) in this model".

`metrics.json` holds all 24 blocks. Index against column norm is negative in blocks 3–8 (−0.11 to −0.31, intervals excluding 0) and near zero in blocks 9–11. Citing blocks 0–1 and omitting 3–8 is selective. With ρ between 0.28 and 0.55, "predicts" is too strong. Fix: "In blocks 15 and 19, index correlates with |ā| (Spearman −0.28, −0.33) and with column norm (+0.30, +0.55). The |ā| correlation is negative in all 24 blocks. The column-norm correlation changes sign: it is negative in blocks 3–8."

**M9. A cause is asserted without a test.**
- `RESULTS.md` L9: "The editor's selection of 19 of 64 neurons with index ≤ 100 in each block (uniform chance 1.8) is a property of the model's neuron ordering".
- `REVIEW_alwayson.md` L31: "therefore reflects the model's ordering of neurons".

B2 correlates index with column norm and |ā| over all neurons. It does not test the loop set. In the reader's matched nulls, |ā| accounts for 7.4 of the 38 low-index loop neurons and column norm for 4.9. Mean |a| accounts for 29.1 [25, 34]. Fix: "Not tested by the rule. Exploratory: neurons matched to the loop set on mean |a| include 29 [25, 34] with index ≤ 100 against the observed 38. Matched on |ā| the figure is 7, and on column norm 5."

**M10. The OLMo comparison mixes two different quantities, and one claim has no artifact.** `REVIEW_alwayson.md` L29: "the within-block cut is 10 to 11 times the median in the read blocks (OLMo 3's cut at the final checkpoint was 81 times the median)".
- The OLMo figure is a global cut over a global median (`NOTE_high_background.md`: 0.241 against 0.003, which is 80, not 81). Qwen's like-for-like global ratio is 21.4. The phrase "unlike it in size" never defines size.
- Same line: "The published early-layer super-activation neurons are again not at the top of ā over random non-first positions". This study identifies no published Qwen3.5 neurons and has no artifact for the claim.

Fix: compare global with global (21.4 against about 80) and drop the super-activation sentence.

**M11. The launch-to-STATUS time contradicts its own timestamps.** "518 s from launch" appears in `RESULTS.md` L3, `JOURNAL.md` L2034 and the ops record L8. The ops record's own times, 21:09:47 to 21:18:34, give 527 s. The same pair ("Watch elapsed 518 s … 527 s from launch") appears in the 2026-11-01 sniper record (`studies/reuse/results/sniper/SNIPER.md` L15). Fix: give 527 s from the record's timestamps, or cite the watch log that shows 518 s.

### Should-fix

**S1. Result 4 cites evidence for a different claim.** `RESULTS.md` L8: "The loop set is not "big neurons": the 64 largest `down_proj` columns per block hold none of the top-1-percent neurons (0 of 128), and B1 reads neither."
- The cited count shows that big-column neurons are not high-background. The direct evidence that the loop set is not big is its own column norms: median percentile 0.28 and 0.33, and 2 of 128 in C_norm.
- The sentence should also say B1 could not refute, since that needs C_norm < −5.

**S2. "Landed" hides a missed interval.** `RESULTS.md` L10: "six of seven §7 rows landed … (inside the band) … (inside the band, far from the point)". Also `REVIEW_alwayson.md` L5: "Six of seven predictions landed". "Landed" and "band" are undefined. C_norm missed its predicted interval. The refuted-if ranges of A1, A2 and C_norm cannot fire from below. Fix: "six of seven not refuted", then name the miss and the one-sided ranges.

**S3. The "not refuted" heading hides the sign.** `RESULTS.md` L9 heading: "H_index not refuted". Only the |ā| half matches H_index's direction. Low index goes with smaller columns, which is opposite to the "large neurons" clause. Add one clause, and add B2's sign-blindness to REVIEW F6.

**S4. Not every loop neuron is above the median.** `REVIEW_alwayson.md` L27: "They are above-median background neurons". In fact 18 and 25 of 64 lie below the block median. Fix: "their median percentile is 0.80 and 0.73".

**S5. "Heavily" has no number.** `REVIEW_alwayson.md` L33: "overlap the loop set heavily". Give the counts: 31 and 18 of 64.

**S6. The correlation argument is indirect.** `REVIEW_alwayson.md` L37: "the two correlate with index in opposite directions". Two correlations with index do not fix the correlation between the two quantities. Cite the direct Spearman(column norm, |ā|): −0.30 and −0.40. Add spec defects (b) and (c) above, and the point that §7 predicted A1 in B1's no-room range.

**S7. The Limits paragraph is missing two items.** `RESULTS.md` L14 should add:
- No gate checks the forward's output, because the known number is a weight hash.
- The DeltaNet blocks ran on the torch reference path under transformers 5.9.0. This is an unstamped deviation from §9's "pins … 5.20.2".

**S8. Two different cost figures appear without labels.** `verdict/GRID.md` has "0.090, $0.20" (job wall × $2.2 per hour). `RESULTS.md` L3 has "0.14 instance-hours, about $0.32". Say which figure is GPU-hours. The 0.14 h and $0.32 have no artifact beyond the ops record.

**S9. NEXT.md contradicts itself.** `NEXT.md` L42 says "items 3 and 4 run on AWS", but item 4 is "Not run". Delete "and 4".

**S10. Result 1 is imprecise in two places.** `RESULTS.md` L5:
- "a second forward reproduces ā exactly" should add "on the first 20 windows".
- "the two halves of the corpus" should read "the two halves of the 2,000 windows".

**S11. One interval is rounded wrong.** `RESULTS.md` L9 has block 19 |ā| as "[−0.36, −0.30]". The artifact upper bound is −0.2945, so write [−0.36, −0.29].

**S12. Several terms are undefined.**
- "always-on" (REVIEW F1, F4, F6) is used as a second name for high-background.
- "landed"; "band" and "refuted-if band".
- "model property" (F3).
- "size" (F2).
- "heavily" (F4).
- "the index excess is the model's" (RESULTS L14).
- "percentile rank": define it as the share of the block's 3,584 neurons with smaller |ā|.

**S13. Sentences over 30 words.** Word counts are approximate.
- `RESULTS.md`:
  - L3: "Bank `1/` …" (31) and "ā is each FFN neuron's …" (about 45).
  - L5: Result 1 body (89).
  - L6: "Chance is 1.3 …" (38) and "The loop neurons sit above …" (35).
  - L7: "The global top 1 percent sits …" (42).
  - L8: "The direction u was recovered …" (38).
  - L9: "Spearman of index against |ā| …" (38) and "The editor's selection …" (43).
  - L10: prediction list (57).
  - L12: decision (43).
  - L14: limits (59).
- `REVIEW_alwayson.md`:
  - L3 (53), L5 (32), L23 (44), L29 (47), L31 (38), L33 (43), L35 (43).
  - L37: "§6's B1 lower branch …" (about 38).
  - L41 (57).
- `JOURNAL.md` L2034:
  - "`STATUS exit=0` …" (31).
  - "Samples opened first …" (41).
  - "Verdict once …" (104).
- `NEXT.md`:
  - L37: "Run 2026-11-02 …" (48).
  - L38: "Project the loop direction …" (44).
- ops record L8: "`STATUS exit=0`, 518 s …" (44).

### Low

**L1. Journal entries are out of order.** The `JOURNAL.md` entry headed 15:30 CST sits after the 15:10 entry. It describes the state before 15:10 (C_dir dropped, later restored), so its time is probably wrong. This entry is outside the assigned scope.

**L2. A pointer names the wrong file.** `RESULTS.md` L6 cites `results.ranks`, but that key is in `metrics.json`, not `verdict.json`.

**L3. The spec has a leftover step.** §4 still says line 62 of `tool_calls.jsonl` is saved beside the items. §2's amendment replaced it, and `items.json` has no such source.

**L4. One process claim has no artifact.** `REVIEW_alwayson.md` L23: "passed on the first convention tried".

## Task item 5: the reading

**Is "different populations" the right sentence? No.** The frozen rule is right, and so is its decision: H_on refuted, and item 4 not run. 117 of 128 loop neurons lie outside the high-background set, so that set is not a target list. "Different populations" would describe an overlap near chance (about 1.3). What was measured is different:
- The overlap is 11, which is 8.6 times chance (P = 5e-8 under uniform draws).
- 8 of block 15's 36 high-background neurons are loop-writing, including its top two.
- The whole loop set sits above the block median in |ā| (median percentile 0.80 and 0.73).
- Under the note's measure (mean |a|), 25 of 128 are in the block top 1% and 30 of 128 in the global top 1%.
- The enrichment is largely shared with neuron index. An index-matched null (±50) gives 8.7 [4, 13]. Index in turn tracks mean |a|.

The accurate sentence: "Most loop-writing neurons are not high-background neurons (117 of 128 outside the top 1% by |ā|), but the two sets overlap 8.6 times more than uniform chance; in an exploratory check, matching on neuron index accounts for most of that overlap."

**Is the index finding stated at the right strength? No, it is too strong in three ways.**
- "Predicts" overstates a Spearman correlation of 0.28 to 0.55.
- "In this model" holds for |ā| (negative in all 24 blocks) but not for column norm, which is negative in blocks 3–8.
- The causal step, "the editor's low-index excess is a property of the model's ordering", was not tested. The two quantities B2 read account for little of it: 7 and 5 of 38. Mean |a| accounts for most of it (29 of 38), which fits the selection's contrast term favouring neurons with large activation magnitude.

The width-pruned or importance-sorted FFN reading is labelled a hypothesis in RESULTS, which is right. REVIEW F3's "therefore" is not. The column-norm sign change across blocks 3–8 is an observation that bears on that hypothesis.
