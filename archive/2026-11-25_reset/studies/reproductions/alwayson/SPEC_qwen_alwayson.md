# ALWAYSON: are the 128 loop-writing neurons of Qwen3.5-0.8B high-background neurons?

Status: **frozen 2026-11-02 at the commit tagged `alwayson-freeze-1`** (the commit after the dry run passed and the verdict failed on each failing input); no forward before it. Earlier status: draft. Parents: the REUSE SPEC4 result on high-background neurons (`studies/reuse/results/RESULTS.md` Results 24–27, `studies/reuse/NOTE_high_background.md`), the weight-space note (`NOTE_2026-11-02_weightspace.md` of the reviewing session, copied to `studies/alwayson/sources/`), and Takehi, Teoh, Zhang and Khattab, "Sparks of Weight-Space Programming" (MIT CSAIL, posted 2026-11-02; logs `github.com/RikiyaT/lm_understand-logs`). Written by the coordinator (Fable 5.1). The user proposed the hypothesis and its refuting observation; the premise is corrected in §0.

## 0. The premise, stated from the artifacts

In `allenai/Olmo-3-1025-7B`, the top 1% of upstream MLP neurons by |ā| (ā: the mean activation over 200 random corpus positions; the value mean replacement writes) carry a median 3% of a region's top-200 attribution and about three of every 50 attribution-ranked drivers, yet their mean replacement lowers almost any downstream neuron: with them excluded from every set the two-neuron null at the final checkpoint falls from 0.174 to 0.065, a foreign neuron's drivers lose most of their effect (0.08 to 0.017 above activity-matched neurons), and the real cross-region ratio falls from 0.375 to 0.294. They are most, not all, of the generic term in mean-replacement controls (the hypothesis that they were all of it was refuted by 0.003). In that model they sit in the last layers (layer 30 holds 1,575 of 3,412; layers 0 to 18 hold 0 to 3 each). The note's "62 to 67% of the cross-job attribution" is the share of a *foreign* set's attribution they carry (`studies/reuse/results/review4/hub_split.out`), not the cross-region set's (0.13) or the own set's (0.04).

In Qwen3.5-0.8B (24 blocks, hidden size 1,024, FFN width 3,584; 6 × (3 Gated DeltaNet blocks + 1 gated-attention block), each with an FFN; to be verified against `config.json` at the pinned revision), the editor of Takehi et al. removed a looping direction u from 64 FFN output columns in each of blocks 15 and 19, chosen by score(n) = (u · W_down[:, n]) × (mean activation of n on repetitive contexts − on productive contexts) over all 3,584 neurons (`runs/p50c/tool_calls.jsonl` line 62). 19 of the 64 in each block have index ≤ 100 (uniform chance 1.8).

## 1. Question, decision, hypotheses

**Question.** Are the 128 loop-writing neurons high-background neurons of their model: in the top 1% by |ā| on ordinary text?

**Decision.** If yes, the high-background set is a candidate target list for behaviour edits found without an LLM editor, and the next spec tests the edit on that set against the editor's set and a matched random set. If no, the two populations are different; the REUSE write-up says so and the high-background term stays a control problem, not an editing lever.

| hypothesis | statement | refuted when |
|---|---|---|
| H_on | The loop-writing neurons are high-background neurons of their blocks | fewer than 32 of the 128 are in the top 1% by \|ā\| within their own block (A1) |
| H_on-global | They are high-background neurons of the model | fewer than 32 of the 128 are in the top 1% by \|ā\| over all 86,016 FFN neurons (A2, reported beside A1; the depth profile may decide it, §8) |
| H_size (boring) | The selection favours neurons with large output columns, and large columns go with large \|ā\|; the loop-writing set is "big neurons", not "always-on neurons" | the top 64 per block by down_proj column norm land in the top 1% by \|ā\| no more often than the loop-writing set does (B1) |
| H_index (boring) | The low-index excess is a property of large or always-on neurons: index correlates with column norm or with \|ā\| | Spearman of index against column norm and against \|ā\| inside [−0.1, 0.1] in both blocks (B2) |
| Instrument artifact | | any gate of §5 fails |

## 2. The measurement

**ā.** For each FFN neuron k of each block l, ā_k = the mean over positions of a_k = act(g_k) u_k at the input of `down_proj`, over about 1,000,000 tokens of ordinary text: the program's W1 corpus (`docs.jsonl.gz`, raw documents) tokenized with the Qwen3.5 tokenizer, 2,000 windows of 512 tokens drawn with seed 0, positions 1 to 511 of each window (position 0 excluded, as UNITE's background positions exclude a window's first position). Banked: ā [24, 3584] fp32; also m_k = mean |a_k| (the note's wording) and the per-block |ā| cut.

**The sets.** T1 (per block l): the 36 neurons of block l with the largest |ā| (top 1% of 3,584). T2: the 860 neurons with the largest |ā| over all blocks (top 1% of 86,016). L: the 128 loop-writing neurons, 64 per block, read from `selected_neurons` of `exp8_math/runs/p50c/work_notes/frozen_weights_manifest.json` in the released logs at commit `4d09ba6d6a7e` (2026-10-29; copied to `studies/alwayson/sources/`, sha256 recorded by the items builder); the base weights' hashes come from `exp8_math/runs/p50c/edit/manifest.json` (§5). Amended 2026-11-02 before freeze: the draft read the set from `tool_calls.jsonl` line 62; the manifest is the frozen record of the edit and is used instead. Count A1 = |L ∩ (T1(15) ∪ T1(19))|; A2 = |L ∩ T2|.

**Controls (§5).** C_norm: the 64 per block with the largest ‖W_down[:, n]‖ (weights only). C_dir: the 64 per block with the largest |u · W_down[:, n]| over all 3,584 columns, u the top left singular vector of D = W_down_edited − W_down_base restricted to the 64 edited columns, the edited tensor rebuilt from the released `edit/edit.npz` (sparse bfloat16 entries; `studies/alwayson/sources/edit_edit.npz`, sha256 `e92a92aa…`) and the base weights on the instance; the ratio of D's first two singular values is reported as the rank-1 check. (The draft of 14:20 CST dropped C_dir on the belief that no edited tensors were released; the worker found them at 14:50 CST.) C_rand: 64 per block uniformly at random, seeds 0 to 99 (the null's distribution of counts). Each control's count in T1 and T2 is reported beside L's.

## 3. Design

One job, one load of Qwen3.5-0.8B at the pinned revision, one forward pass over the 2,000 windows with a hook on every block's `down_proj` input, the sets computed offline from the banked ā and the weights. No ablation, no generation. The known number (§5) and the split-half gate come from the same forward; the direction control C_dir needs only the base weights and the released sparse edit.

## 4. Data

Model `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17` (from the note; the executor records the revision's `config.json` and tokenizer hashes). Corpus `s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz` (sha256 recorded at launch), tokenized in-job; the 2,000 windows are the first 512 tokens of 2,000 documents drawn with seed 0 from those with at least 512 tokens; window ids and the token hash go to `manifest.json`. Logs repository at a recorded commit; line 62 of `runs/p50c/tool_calls.jsonl` saved beside the items with its sha256. Discovery and confirmation: none needed; the rule is one count against a fixed line.

## 5. Gates, each with value, failing input and identity value

| gate | passes when | failing input, must fail |
|---|---|---|
| Known weights | sha256 of the bfloat16 bytes of the base `down_proj` weights of blocks 15 and 19 (row-major, as the checkpoint stores them) equal `base_sha256` in the released `edit/manifest.json` (`studies/alwayson/sources/edit_manifest.json`, sha256 `83185c1d…`; `frozen_weights_manifest.json`'s hashes are of the edited float32 tensors and are not used) | the weights of blocks 14 and 18 |
| Loop set | 64 distinct indices per block, in [0, 3584), equal to the manifest's `selected_neurons`, and the manifest's `changed_values` equal to 64 × 1,024 per block | every index shifted by one (mod 3,584) |
| Split-half | the per-block top-1% sets from the first and second 1,000 windows (in draw order) overlap by Jaccard ≥ 0.6 in blocks 15 and 19, the blocks A1 reads; the other 22 blocks' Jaccards are reported | the second half's set with neuron indices permuted within block (Jaccard about 0.01) |
| Identity | ā from a second forward of the first 20 windows equals the first to 1e-5 | the same with the hook on `up_proj` instead of `down_proj` input |
| Range | the within-block cut of \|ā\| is at least 10 times the block's median \|ā\| in blocks 15 and 19 (a high-background set exists to be in) | reported; if it fails, A1 is read but H_size is not |

## 6. Frozen rules

- **A1 (primary).** A1 ≥ 32 → H_on not refuted; A1 < 32 → refuted. Chance under uniform draws of 64 per block is 0.64 per block, 1.3 in all; C_rand gives the null's distribution; the line is 25% of the set.
- **A2 (reported).** A2 ≥ 32 → H_on-global not refuted; else refuted; with T2's per-block counts beside it. A2 cannot reach 32 when the sum over the two blocks of min(64, the block's members of T2) is under 32; then it is stamped "no room" and that bound is reported.
- **B1.** C_norm's count in T1 ≥ A1 → H_size not refuted (the loop set is no more always-on than big neurons are); C_norm's count < A1 − 16 → H_size refuted; a count between A1 − 16 and A1 → neither, reported. C_dir's and C_rand's counts are reported beside it, no rule.
- **B2.** Spearman(index, ‖W_down[:, n]‖) and Spearman(index, |ā|) per block with 95% bootstrap intervals over neurons; both intervals inside [−0.1, 0.1] → H_index refuted (the low-index excess is not a size or background effect); either interval entirely outside → not refuted, and the sign is reported; an interval straddling ±0.1 → neither, reported.
- Every count is reported with L's per-block percentile ranks (the whole distribution), so any other cut is readable afterwards without being the rule.

## 7. Point predictions, before any forward

| quantity | predicted | refuted if |
|---|---|---|
| A1 | 12 [4, 30] (the selection's contrast term favours large activations but the direction term does not) | outside [0, 45] |
| A2 | 4 [0, 15] | outside [0, 30] |
| C_norm in T1 | 20 [8, 40] | outside [0, 60] |
| C_rand in T1 | 1.3 [0, 4] | over 6 |
| Spearman(index, column norm), block 19 | −0.05 [−0.2, 0.1] | outside [−0.4, 0.3] |
| where T2 sits | over half of T2 in the last 6 blocks | under a third |
| GPU time | 0.1 h [0.05, 0.25] | over 0.5 h |

The author expects H_on to be refuted: in OLMo the high-background neurons are not attribution drivers and the loop-writing selection is an attribution-like score times a contrast; the prediction is written so that the opposite outcome is the interesting one.

## 8. Threats

| threat | effect | mitigation |
|---|---|---|
| The global top 1% sits in the last blocks, as in OLMo | A2 refuted for a depth reason | A1 within block is primary; T2's per-block counts reported |
| "Ordinary text" differs from the editor's contexts | ā on text is not the editor's activation regime | the corpus is the program's; the note's hypothesis is about ordinary text |
| Position-0 spikes | ā inflated for first-token neurons | position 0 excluded; the including version reported |
| The loop set is not recoverable exactly from the logs | L wrong | the loop-set gate; stop before the forward if it fails |
| Tokenizer or architecture mismatch with our hooks (DeltaNet blocks) | the hook reads the wrong tensor | the identity gate's failing input (hook on `up_proj`) and the known-weights gate |
| One model, one corpus | | stated |

## 9. Runbook

1. Worktree `../interp_research-alwayson`, branch `research/alwayson`. NEW: `infra/pg/alwayson.py` (the hook, ā, the sets, the controls, u recovery), `infra/aws_pg/jobs/alwayson_qwen.py` (one load, one forward, banks ā, `manifest.json`, `samples/` with ten windows' text and the top-5 neurons' activations per block, `metrics.json`), `studies/alwayson/scripts/build_items.py` (the loop set from the manifest, with hashes), `studies/alwayson/scripts/verdict_alwayson.py` (gates, A1, A2, B1, B2, the §7 table, failing inputs `--failing-input loop_shifted | split_permuted | hook_up_proj | known_shifted`), a dry run on a tiny random Qwen3.5 text model with both block types (`infra/aws_pg/jobs/alwayson_dryrun.py`). The job pins `transformers` at a version that has `transformers.models.qwen3_5` (5.20.2 locally) and records it; the DeltaNet blocks run on the torch path if the fused kernels are absent. REUSED: `neurons_harvest` loaders, `unite_route.pack` conventions, `unite_stats.boot_neurons`.
2. Dry run green; verdict fails on each failing input; freeze `alwayson-freeze-1`.
3. Upload `studies/alwayson/inputs/items.json` and `studies/alwayson/sources/edit_edit.npz` to `s3://pg-lineage-769063704696/results/alwayson/inputs/`; launch on the AWS lane: `./infra/aws_pg/pg run infra.aws_pg.jobs.alwayson_qwen --args ' --items s3://pg-lineage-769063704696/results/alwayson/inputs/items.json --corpus s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz --edit s3://pg-lineage-769063704696/results/alwayson/inputs/edit_edit.npz' --no-weights --type g6e.2xlarge --budget-min 40 --s3-prefix results/alwayson/1 --json --detach`; the vast lane is not used until its program ceiling (`infra/vast/budget.json`, $36 against $35.69 realized on 2026-11-02) is raised on the user's top-up. Cap 0.5 GPU-h, about $1.10; API $0.
4. Samples opened before any number: ten windows' text, the hooked tensor's shape and dtype, the top-5 neurons per block with their ā. Verdict once. A different model reads the artifacts. Results as numbered sentences in `studies/alwayson/results/RESULTS.md`.

## 10. Grid, filled once

| row | predicted | observed | verdict |
|---|---|---|---|
| A1 | 12 | | |
| A2 | 4 | | |
| B1 (C_norm in T1) | 20 | | |
| B2 (Spearman, two blocks, two quantities) | about 0 | | |
| gates: known weights, loop set, split-half, identity, range | pass | | |
| GPU hours, dollars | 0.1, $0.25 | | |

## Errata, post-freeze (2026-11-02, after the different-model read; the frozen text above is unchanged)

§4 still names line 62 of `tool_calls.jsonl` as a source; §2's amendment replaced it with the released manifest, and `items.json` has no such source. §9 says the job pins transformers 5.20.2; the image's 5.9.0 already had `transformers.models.qwen3_5` and the job ran on it (the Gated DeltaNet blocks on the torch reference path), an unstamped deviation. §6: B1's refuted branch (C_norm under A1 − 16) cannot fire for A1 ≤ 16, which §7's own prediction expected; B2 is blind to sign while H_index is directional, and its "large neuron" clause has the wrong sign on this model. §7: the refuted-if ranges of A1, A2 and C_norm start at 0, so they fire only from above; the GPU-time row reads the job wall time, not the billed instance time. §5: the known number is a weight hash; no gate checks the forward's output. The job prints its counts in its final line; a future job should print only the gates there.

**Erratum (2026-11-02 20:15 CST, after the sanity check `../reuse/results/sanity/SANITY_science.md` item 10).** The premise paragraph mixes two null constructions ("0.174 to 0.065": the first is the unexcluded full-side null at T_15 under the first pre-registration's weighting, the second the excluded null′) and repeats SPEC4's uncorrected "0.08 to 0.017" (the corrected foreign′ − random′ figures are 0.039 to 0.011). The test's rules did not read these numbers.
