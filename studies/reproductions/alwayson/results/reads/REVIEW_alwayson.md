# ALWAYSON review, 2026-11-02 (Opus built, Fable 5.1 coordinated and reviews; revised after an Opus read, 27 items, all applied)

Read-only on the bank. Own recount `../scripts/review/fable_alwayson_recount.py` (output `recount_fable.txt`): top-1-percent sets, the loop counts, the largest-column and random controls, split-half Jaccards, the identity difference and the Spearman bootstrap (seed 1), from `1/abar.npz` and `../inputs/items.json` alone; it does not compute the direction control. The different-model read (`read/READ_alwayson.md`, scripts `read/recount_reader.py`, `read/explore_reader.py`; seed 2) reproduced every pre-registered number and supplied the exploratory nulls cited below. Samples (`1/samples/windows.jsonl`): the hooked tensor [16, 512, 3584] bfloat16, ten windows of real web text, the five largest-|ā| neurons per read block with their corpus ā and their mean on each window; every ā in the file equals `abar.npz`. The job printed its counts in its final line before the samples were opened on the laptop; a process defect, recorded.

**Verdict.** Every gate passes on the real checkpoint. A1 is 11 of 128 against the line of 32: H_on refuted. A2 is 12 (room 84): H_on-global refuted. B1 neither (the largest-column control holds 0; the rule's refuted branch needs a count under A1 − 16 = −5 and cannot fire). B2 not refuted in its sign-blind form. Six of seven §7 rows not refuted; the Spearman prediction refuted; the C_norm point outside its predicted interval.

## 1. Verified, recount against `verdict/verdict.json`

| quantity | verdict | recount (seed 1) | read (seed 2) |
|---|---|---|---|
| k per block; k global | 36; 860 | same | same |
| A1 (block 15 + 19); A2; room bound | 11 (8 + 3); 12 (7 + 5); 84 | 11; 12; 84 | same |
| C_norm in T1 / T2; C_dir in T1 / T2 | 0 / 0; 1 / 4 | 0; C_dir not recounted | 0 / 0; 1 / 4 |
| C_rand in T1, mean over 100 seeds (max); exact uniform mean | 1.31 (4) | 1.31 (4) | 1.31; 1.286 |
| T2 members in block 15; 19; share in the last six blocks | 20; 75; 0.803 | 20; 75 | same |
| cut over median \|ā\|, block 15; 19; global | 10.35; 11.32; — | 10.4; 11.3 | 10.35; 11.32; 21.4 |
| split-half Jaccard, blocks 15 and 19; minimum over 24 | 0.946; 0.895 | same | same |
| identity max difference; failing input | 0.0; 4.71 | same | same |
| Spearman(index, column norm) 15; 19 | 0.301 [0.271, 0.330]; 0.546 [0.519, 0.571] | 0.301 [0.271, 0.331]; 0.546 [0.519, 0.571] | within 0.002 |
| Spearman(index, \|ā\|) 15; 19 | −0.283 [−0.315, −0.251]; −0.327 [−0.358, −0.295] | −0.283 [−0.316, −0.252]; −0.327 [−0.356, −0.295] | within 0.002 |
| loop set percentile rank by \|ā\| within block, median 15; 19 | 0.797; 0.732 | same | same |
| counts with position 0 included: A1; A2 | 11; 12 | — | 11; 12 |

Failing inputs: `loop_shifted` fails the loop-set gate; `split_permuted` the split-half gate (Jaccard 0.0); `hook_up_proj` the identity gate (4.71); `known_shifted` the known-weights gate (blocks 14 and 18); each exits 1. The known-weights gate passed on the bfloat16 row-major convention that `apply_edit.py` uses. The edited tensors rebuilt from the released sparse edit reproduce the released `edited_sha256` in both blocks; the rank-1 check gives first-to-second singular values of 1,771 and 1,552.

## 2. Findings

**F1. The frozen rule refutes H_on, and the right sentence is "most, with an overlap above chance".** 117 of 128 loop neurons are outside their block's top 1 percent; 11 are inside against a line of 32. Uniform chance is 1.29, so the overlap is 8.6 times chance (block 15's top two neurons by |ā|, 1184 and 1047, are loop neurons; 8 of its 36 top-1-percent neurons are). Exploratory (read): a null that keeps each loop neuron's index within 50 gives 8.7 [4, 13], so the overlap is mostly an index effect; under mean |a| the counts are 25 within block and 30 globally, under the line. The decision holds: the high-background set is not an edit target list by this test.

**F2. Placement like OLMo 3, size unlike it, like for like.** 80 percent of the global top 1 percent sits in the last six of 24 blocks (330 of 860 in the last). The global cut over the global median is 21.4 here against about 80 in OLMo 3 at its final checkpoint (`../../reuse/NOTE_high_background.md`); the within-block cut in the read blocks is 10 to 11.

**F3. Index correlates with background activation in every block and with column norm in most, with a sign change.** Index against |ā|: negative in all 24 blocks (−0.15 to −0.50; −0.28 and −0.33 in the read blocks). Index against column norm: positive in blocks 0 to 2 and 12 to 23 (+0.30 and +0.55 in the read blocks), negative in blocks 3 to 8 (−0.11 to −0.31), near 0 in 9 to 11. Column norm against |ā|: −0.30 and −0.40 in the read blocks. Whether the editor's low-index excess (38 of 128 with index ≤ 100; uniform 3.6) follows from this was not tested by B2, which reads all neurons and is blind to sign. Exploratory (read): neurons matched to the loop set on mean |a| include 29 [25, 34] low-index neurons; matched on |ā|, 7; on column norm, 5. So the low-index excess tracks mean |a|, which the editor's contrast term favours. A width-pruned or importance-sorted FFN would give such an ordering; the sign change in blocks 3 to 8 bears on that hypothesis, which was not tested.

**F4. The loop set has small output columns; the direction control is mostly the loop set.** Loop column norms: median percentile 0.28 and 0.33; 0 and 2 of 64 among the 64 largest. The 64 columns most aligned with the recovered loop direction overlap the loop set by 31 and 18 of 64, and hold 1 top-1-percent neuron within block and 4 globally. The largest-column control holds 0.

**F5. Predictions.** A1 12 → 11 and C_rand 1.3 → 1.31 on their points; A2 4 → 12 inside its predicted [0, 15]; C_norm 20 → 0 outside its predicted [8, 40] and on the floor of a range that cannot be crossed from below; Spearman in block 19 −0.05 → +0.55 refuted; the placement row and the time row not refuted (0.090 h of job wall; the instance billed 0.14 h).

**F6. Spec defects, recorded for the next author.** (a) B1's refuted branch needs C_norm < A1 − 16 and cannot fire for A1 ≤ 16; §7's own prediction (A1 12 [4, 30]) placed A1 mostly there. (b) B2 is blind to sign while H_index is directional, and its "large neuron" clause has the wrong sign (low index, smaller columns). (c) The §7 refuted-if ranges for A1, A2 and C_norm start at 0. (d) The known number is a weight hash; no gate checks the forward's output. (e) §9 said the job pins transformers 5.20.2; the image's 5.9.0 already had the model class and the job ran on it, an unstamped deviation. (f) §4 still names line 62 of `tool_calls.jsonl` as a source; the amendment of §2 replaced it. (g) §7's GPU-time row reads job wall time, not billed time. (h) The job prints its counts in its final line.

**F7. Errata of this review's first version (journal 15:55 CST).** It said "different populations" (overstated; see F1); "the loop set is enriched eight-fold over chance" without the index-matched null; it omitted the mean |a| counts; it listed C_dir as recounted; it said A2 landed only inside its refuted-if band (it is inside its predicted interval); it proposed a control matched on |ā| rank, which cannot fail because the top 1 percent is defined by |ā| rank; it compared OLMo's global cut ratio with Qwen's within-block one and asserted the absence of published super-activation neurons without an artifact; it said "518 s from launch" (527 by the timestamps); it called the loop neurons "above-median" (18 and 25 of 64 are below); it said index "predicts" column norm "in this model" while blocks 3 to 8 go the other way; it asserted the ordering as the cause of the low-index excess.

## 3. Disposition

H_on refuted; H_size neither by the rule, with the largest-column control at 0; H_index not refuted in its sign-blind form. The REUSE queue records the outcome (`../../reuse/NEXT.md` item 3) and the conditional edit test is not run. Next, if pursued, each a new pre-registration: the cause of the index ordering (whether column norm and |ā| are monotone in index across blocks, and what the model's training report says about width pruning); whether the overlap survives a null matched on neuron index and on mean |a| at once; and a forward-output known number for this model class.
