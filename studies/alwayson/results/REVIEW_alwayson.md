# ALWAYSON review, 2026-11-02 (Opus built, Fable 5.1 coordinated and reviews; a different-model read follows)

Read-only on the bank. Own recount `../scripts/review/fable_alwayson_recount.py` (output `recount_fable.txt`): its own top-1% sets, counts, controls, split-half Jaccards, identity difference and Spearman bootstrap (seed 1) from `1/abar.npz` and `../inputs/items.json` alone; no code shared with `verdict_alwayson.py`. Samples opened before the verdict ran: `1/samples/windows.jsonl` holds the hooked tensor's shape and dtype ([16, 512, 3584], bfloat16), the five largest-|ā| neurons of each read block with their corpus ā and their mean on each sampled window, and ten windows of real corpus text (a SQL-server page, a laptop-diagnostics page, a support-site menu). The job's final line printed the counts before the samples were opened on the laptop; the counts were not acted on before the samples and the verdict.

**Verdict.** Every gate passes on the real checkpoint. A1 is 11 of 128 against the line of 32: H_on refuted. A2 is 12 (room 84): H_on-global refuted. B1 neither (C_norm 0, which lies between A1 − 16 = −5 and A1 = 11; with A1 under 16 the rule's "refuted" branch cannot fire, a defect of §6 noted below). B2: H_index not refuted (index correlates with |ā| at −0.28 and −0.33 and with column norm at +0.30 and +0.55 in the two read blocks). Six of seven predictions landed; the Spearman prediction was refuted.

## 1. Verified, recount against `verdict/verdict.json`

| quantity | verdict | recount (seed 1) |
|---|---|---|
| k per block; k global | 36; 860 | same |
| A1; A2; A2 room bound | 11; 12; 84 | same |
| C_norm in T1 / T2; C_dir in T1 / T2 | 0 / 0; 1 / 4 | 0; 1 (T2 not recounted) |
| C_rand in T1, mean over 100 seeds (max) | 1.31 | 1.31 (4) |
| T2 members in block 15; 19 | 20; 75 | same |
| cut over median |ā|, block 15; 19 | 10.35; 11.32 | 10.4; 11.3 |
| split-half Jaccard, blocks 15 and 19; minimum over 24 | 0.946; 0.895 | same |
| identity max difference; failing input | 0.0; 4.71 | same |
| Spearman(index, column norm) 15; 19 | 0.30; 0.55 | 0.301 [0.271, 0.331]; 0.546 [0.519, 0.571] |
| Spearman(index, |ā|) 15; 19 | −0.28; −0.33 | −0.283 [−0.316, −0.252]; −0.327 [−0.356, −0.295] |
| loop set percentile rank by |ā| within block, median 15; 19 | | 0.797; 0.732 |

Failing inputs: `loop_shifted` fails the loop-set gate, `split_permuted` the split-half gate (Jaccard 0.0), `hook_up_proj` the identity gate (4.71), `known_shifted` the known-weights gate (blocks 14 and 18), each exit 1. The known-weights gate passed on the first convention tried (bfloat16 row-major bytes), the one `apply_edit.py` uses; the edited tensors rebuilt from the released sparse edit reproduce the released `edited_sha256` in both blocks, and the rank-1 check gives first-to-second singular values of 1,771 and 1,552.

## 2. Findings

**F1. The loop-writing neurons are not the high-background set, and the refutation is not close.** 11 of 128 within block, 12 globally, against 32; chance 1.3. They are above-median background neurons (median rank 0.80 and 0.73 within block), eight times chance in the top 1%, and nowhere near a quarter of the set. The decision follows: the always-on set is not a target list for edits found without an editor, by this test.

**F2. The high-background set of this model is like OLMo 3's in placement and unlike it in size.** 80% of the global top 1% sits in the last six of 24 blocks (330 of 860 in the last block); the within-block cut is 10 to 11 times the median in the read blocks (OLMo 3's cut at the final checkpoint was 81 times the median). The published early-layer super-activation neurons are again not at the top of ā over random non-first positions.

**F3. Neuron index is a model property in Qwen3.5-0.8B.** Low-index neurons have larger background activation (Spearman −0.28 and −0.33 in the read blocks; −0.23 to −0.34 in the first two blocks too) and smaller output columns (+0.30 and +0.55; +0.33 and +0.08 in the first two blocks). The editor's low-index excess (19 of 64 with index ≤ 100 per block) therefore reflects the model's ordering of neurons. A width-pruned or importance-sorted FFN would produce such an ordering; that is a hypothesis for the record.

**F4. The direction control.** The 64 columns per block most aligned with the recovered loop direction overlap the loop set heavily (the edit was rank-1 on those columns, so this is expected) and hold 1 top-1% neuron within block and 4 globally; the largest-column control holds none. Neither control is always-on.

**F5. Predictions.** A1 12 → 11 and C_rand 1.3 → 1.31 landed on their points; A2 4 → 12 and C_norm 20 → 0 landed only inside their refuted-if bands; the Spearman prediction (−0.05) was refuted by +0.55; T2's placement and the GPU time landed.

**F6. Defects.** §6's B1 lower branch (C_norm under A1 − 16) cannot fire when A1 is under 16, as here; B1 therefore reads "neither" for a count of 0 that any reader would call "the big-column neurons are not always-on". §7's C_norm prediction (20) and the author's belief that column size tracks background activation were wrong: the two correlate with index in opposite directions. The job printed the counts in its final line before the samples were opened; a future job should print only the gates there.

## 3. Disposition

H_on refuted; H_size neither by the rule, with C_norm at 0; H_index not refuted. The REUSE write-up records that the loop-writing population and the high-background population differ (`../../reuse/NEXT.md`). Next, if pursued, each a new pre-registration: the cause of the index ordering (a width-pruned or sorted FFN; check the model's training report and whether column norms and |ā| are monotone in index across all blocks), and whether the eight-fold enrichment survives a matched control (64 neurons per block matched to the loop set on |ā| rank).
