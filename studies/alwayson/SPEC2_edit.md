# ALWAYSON SPEC2: can the loop-direction edit be carried by the 64 largest-background columns? (Qwen3.5-0.8B; REUSE queue item 4 as rewritten in `../reuse/NEXT.md`)

Status: pre-registered, drafted 2026-11-03 02:40 CST (08:40Z) by the coordinator (Fable 5.1) before any forward; to be frozen as tag `alwayson-freeze-2` after the builder's dry run. Parent documents: `SPEC_qwen_alwayson.md` (frozen `alwayson-freeze-1`, H_on refuted), `results/RESULTS.md`, `results/REVIEW_alwayson.md`, `../reuse/NEXT.md` item 4, `../reuse/SPEC4_birth.md` queue row 4. Written in the REUSE specs' format (§0 to §10).

## 0. What is known

The weight-space editor of the released logs (`sources/exp8_math_README.md`, run `p50c`) subtracted a loop direction u from the 64 `down_proj` columns of blocks 15 and 19 of Qwen3.5-0.8B that write it most on repetitive contexts, W ← W − 6 u (uᵀW), and the edited model's MATH-500 accuracy went from 7.9 to 48.1 with answers cut at the 32,768-token limit from 93.0% to 33.1% (README table; eval: vLLM, thinking on, temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5). SPEC1 found that these 128 neurons are not the model's high-background neurons (11 of 128 in the top 1% by |ā| against a line of 32; the overlap mostly follows neuron index) and the decision rule said the conditional edit test was not run. `NEXT.md` item 4 replaced it with an intervention: project u out of the 64 largest-|ā| columns per block instead of the editor's 64 and measure the loop share in generation against the editor's edit and a norm-matched random edit.

Offline gate, from the SPEC1 bank alone (`scripts/review/fable_edit_offline.py` → `results/edit/offline_fable.json`): the 64 largest-|ā| columns (S_on) carry 1.3% (block 15) and 2.0% (block 19) of Σ_n (u·W_n)², the loop direction's weight-space writing, at the level of 64 random columns (1.8% and 1.9%, 95th percentiles 3.3% and 3.8%); the editor's 64 carry 25% and 16%. The edit on S_on at strength 6 has Frobenius norm 0.40 and 0.49 against 1.75 and 1.40 for the editor's. S_on overlaps the editor's set by 10 and 4 of 64 and the 64 columns most aligned with u by 1 and 2 (*corrected 02:55 CST before freeze from "0", which an inline computation with an empty control set had produced; `offline_fable.json` holds 1 and 2*). Weighted by the background activation on ordinary text, S_on's share of Σ_n |ā_n (u·W_n)| is 14% and 19%, at the editor's set's level (17% and 10%), because these neurons are always on. So the weights say the edit on S_on removes almost none of the loop direction's writing capacity, while the background activation says S_on writes a steady component along u of the editor's set's size on ordinary text; what S_on writes along u on repetitive contexts is not in any bank. The generation experiment is therefore not decided offline, and it is cheap.

Literature (read for these claims, 2026-11-03): Hiraoka and Inui (NAACL 2025, arXiv 2410.13497) select repetition neurons by the activation difference between the repetition range and the preceding range (Δ_n = ā_n − a_n, top K) and report that setting them to zero from the onset of repetition "reduces the number of samples with repetition by up to 25%"; they concentrate in the last layer; no background-activation measure is given. Yona et al. (ICML 2025, arXiv 2503.08908) pick "sink neurons" by the norm of their contribution on the first token (an early-layer MLP neuron, e.g. LLaMA-2 layer 1 neurons 7890 and 10411), patch their activation at inference, and report qualitative examples; they report no loop metric for free generation and tie the sink neurons to massive activations only through a related-work citation. Arditi et al. 2024 (arXiv 2406.11717) is the direction-orthogonalization method the editor's form follows. None of the three edits high-background columns and reads a generation loop metric; that is a hole in three specific papers.

## 1. Question, decision, hypotheses

**Question.** Does removing the loop direction from the 64 largest-background columns per block lower the model's loop share in generation, as removing it from the editor's 64 does?

**Decision.** If it does by half the editor's reduction or more, the high-background set is an edit target found without behaviour data, and SPEC1's decision sentence ("not an editing lever") is retracted. If it does not, the sentence stands with an intervention behind it: the always-on columns' steady component along u does not carry the loop, and the loop direction's writing is in the context-dependent columns.

| hypothesis | statement | refuted when |
|---|---|---|
| H_const | The loop depends on the total component along u at a position, the always-on columns' steady part included; the edit on S_on lowers the loop share by at least half of the editor's reduction | ρ = R_on/R_ed has its interval below 0.5 (E1) |
| H_contrast | The loop depends on the context-dependent writing along u, which the editor's columns carry and S_on does not; the edit on S_on does less than half of the editor's reduction | ρ's interval above 0.5 (E1) |
| Boring: any edit of that size does it | A random 64-column edit of the same Frobenius norm lowers the loop share as much as the S_on edit | R_on − R_rand has its interval above 0.05 (E2) refutes it |
| Instrument artifact | | any gate of §5 fails |

## 2. The measurement

**Model and decoding.** `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`, bfloat16, `Qwen3_5ForConditionalGeneration` under transformers 5.20.2, installed in-job when the image carries another version (*amended 02:55 CST before freeze: the draft said the AMI's 5.9.0; the dry run exercised `generate` on 5.20.2 and generation on 5.9.0 is untested; the Gated DeltaNet blocks run on the torch reference path either way*), `attn_implementation="sdpa"`, `use_kernels=False`. Generation by `model.generate` with the chat template, thinking enabled, the user message = problem + " Please reason step by step, and put your final answer within \boxed{}." (the editor's prompt), sampling with temperature 0.6, top_p 0.95, top_k 20, no presence penalty (transformers has none; a recorded deviation from the editor's eval), at most 4,096 new tokens, one sample per problem, the generator seeded with 1000 + the batch's first problem's position in the drawn order before each batch (*amended 02:55 CST before freeze: one seed per batch, so a sample depends on its batch mates; the pilot's draws differ from the full run's*), prompts left-padded in batches of 50 in a fixed order; the chat template's `enable_thinking=True` (the template defaults to thinking off and would append an empty thinking block; the job asserts the prompt ends with the opened thinking block); every sampling setting the model's generation config carries (such as a repetition penalty) turned off and asserted absent.

**Problems.** `HuggingFaceH4/MATH-500`, split `test` (500 rows; fields `problem`, `answer`, `unique_id`), streamed with `hf_online_setup()`; a permutation of the 500 with seed 0 and its first 200 rows; the pilot is the first 8 of those. The 200 `unique_id`s and the dataset's row hashes are banked in the items file.

**Arms (weights).** Five models that differ only in `model.language_model.layers.{15,19}.mlp.down_proj.weight` (shape [1024, 3584], bfloat16): A0 the base; A1 the editor's edit, rebuilt from `sources/edit_edit.npz` by `infra/pg/alwayson.rebuild_edited` and hash-checked against `edited_sha256` (the known number); A2 the always-on edit: for each block b, S_on(b) = the 64 columns with the largest |ā_b| from the SPEC1 bank (`results/1/abar.npz → abar`, indices banked in the items file), W[:, S] ← W[:, S] − 6 u_b (u_bᵀ W[:, S]) in fp32 with u_b = the bank's `u[b]` (the top left singular vector of the editor's change), cast to bfloat16; A3 the random-column edit: 64 columns per block uniformly at random (seed 0, banked), the same form at the strength s_b that makes ‖ΔW_b‖_F equal to A2's for that block (s_b = 6 √(Σ_{S_on}(u·W_n)² / Σ_{S_rand}(u·W_n)²), computed by the job from the tensors); A4 the editor's 64 columns at A2's ‖ΔW_b‖_F per block (the same formula over the editor's set; a dose control). The job records each arm's ‖ΔW_b‖_F, its strength, and the tensors' sha256.

**Per answer.** The generated token ids, the decoded text, the number of new tokens, whether the cap was hit, whether `\boxed{` occurs after the thinking block (the text after the first `</think>`; a capped answer whose thinking never closes counts as cut even if `\boxed{}` appears inside the thinking), and two loop flags: (i) rep: the token ids contain a 10-gram that appears three times at equal intervals within 100 tokens (Hiraoka and Inui §2.2's definition of a repetitive text, adopted verbatim and applied to the generated ids); (ii) cut: the cap was hit and no `\boxed{` occurs. loop = rep or cut. The loop share of an arm L_a = the mean of loop over the 200 problems; R_a = L_0 − L_a with the paired per-problem differences kept.

**Exact instrument.** NEW `infra/pg/alwayson_edit.py`: `edit_columns(W, cols, u, strength)`, `frobenius_match(W, cols_target, cols_ref, u)`, `rep_flag(ids, n=10, times=3, window=100)`, `cut_flag`, the hashes; NEW `infra/aws_pg/jobs/alwayson_edit.py`: one load, the five weight arms applied by swapping the two tensors in place (the base tensors kept on the CPU and restored between arms; the identity gate reads them back), the pilot then the full run, `metrics.json` rewritten after every batch, `samples/` after the pilot; `generations/<arm>.jsonl` with every answer. REUSED: `infra/pg/alwayson.py` (`rebuild_edited`, `sha256_tensor`, `text_layers`), `infra/aws_pg/jobs/alwayson_qwen.load`, `infra/pg/diff_harvest.hf_online_setup`.

## 3. Design and data

One load, five arms, 200 problems each, in the order pilot (8 problems × 5 arms, written and uploaded first) then A0, A1, A2, A3, A4 over the 200 (the pilot's 8 included again, so every arm has the same 200). About 1,000 generations of at most 4,096 tokens; at the torch reference path's batched throughput (SPEC1 forwarded 19,600 tokens per second in 512-token windows; generation steps are smaller and sequential) the estimate is 0.5 to 1.5 GPU-h; budget 150 min on a g6e.2xlarge. Primary is the 200 problems; there is no discovery/confirmation split (one rule, one reading; the pilot's 8 are not scored separately).

## 4. Known numbers

The rebuilt A1 tensors hash to the released `edited_sha256` of both blocks (SPEC1 reproduced this); the base tensors hash to `base_sha256`. The editor's eval read 93.0% of base answers cut at 32,768 tokens and 33.1% after the edit; under this spec's cap and decoding the absolute shares will differ, and the positive control (§5) reads the difference, not the levels.

## 5. Gates (every gate has a value, a failing input that fails it, and an identity value where one exists; a failed gate stamps every rule "not read")

- **known_number.** sha256 of the rebuilt A1 tensors equals `edited_sha256` for both blocks, and sha256 of the base tensors equals `base_sha256`. Failing input: the rebuilt tensor with two of its edited columns swapped. Identity: the base against itself.
- **restore.** After each arm the tensors read back equal the base bitwise (the edit was undone). Failing input: A2's tensors against the base.
- **identity_forward.** The base model's logits on the first pilot prompt, taken before the first arm and after the last, agree to 1e-3 max abs (bfloat16). Failing input: A1's logits against the base's.
- **positive_control (floor on the editor's effect).** R_1 = L_0 − L_1 ≥ 0.15 on the 200. Failing input: A0's flags in A1's place (R = 0).
- **room (floor on the base).** L_0 ≥ 0.50. Failing input: A0's flags with every loop set to 0 (*amended 02:55 CST before freeze: the draft's failing input, A1's flags in A0's place, fails only when L_1 < 0.50, which §7 does not expect; a data-dependent failing input could cancel a sound run*).
- **detector.** On the pilot, the rep flag fires on at least one generation of A0 and the planted sequence (a 10-gram repeated three times at stride 10) fires it; a shuffled copy of that sequence does not. Failing input: the shuffled copy in the planted sequence's place.
- **completeness.** 200 answers per arm, none empty (decoded text ""; the new-token count excludes the stop token, so a capped answer has exactly 4,096); the generation of each is recorded with its seed. Failing input: an arm with 199. *Amended 02:55 CST before freeze: completeness is per rule as §8 says (E1 needs A0, A1, A2; E2 needs A0, A2, A3); an incomplete arm fails the gate (exit 4) and the rules whose arms are complete are still read and stamped so.*
- **samples.** `samples/pilot.jsonl`: for every arm and each of the 8 pilot problems, the prompt as the model saw it (the templated text), the first 200 and last 200 characters of the generation, the token count, the cap flag, the boxed flag, the rep flag and the 10-gram that fired it. Missing → not read.

## 6. Frozen rules

- **E1 (decides).** ρ = R_2/R_1 where R_a = L_0 − L_a over the 200 problems; bootstrap over problems (2,000 draws, seed 0; each draw resamples the 200 problems and recomputes L_0, L_1, L_2; 95% percentile interval; draws with R_1 = 0 dropped and counted, *settled 02:55 CST before freeze*): interval above 0.5 → H_contrast refuted (the always-on set carries the edit); below 0.5 → H_const refuted; containing → not separated. Cancelled (does not count) if the positive control or the room gate fails.
- **E2.** R_2 − R_3 with the same bootstrap: interval above 0.05 → the always-on columns act beyond a random set of the same edit size; below 0.05 → they do not; containing → not separated.
- **Reported, no rule.** L_a with intervals for every arm; the rep and cut shares separately; the boxed share; mean and median new-token counts; R_4 (the editor's columns at A2's norm) beside R_2; exact-match accuracy of the last `\boxed{}` content against `answer` after whitespace and `\left`/`\right` removal (exploratory; no symbolic grader on the AMI); each arm's ‖ΔW_b‖_F and strength.

## 7. Point predictions, before any forward

| quantity | predicted | refuted if |
|---|---|---|
| L_0 (base loop share, 4,096 cap, no presence penalty) | 0.80 [0.55, 0.95] | under 0.50 (the room gate) |
| L_1 (editor's edit) | 0.45 [0.25, 0.65] | R_1 under 0.15 (the positive control) |
| R_2 (always-on edit) | 0.02 [−0.08, 0.12] | outside [−0.20, 0.30] |
| ρ = R_2/R_1 (E1) | 0.05 [−0.20, 0.35] | above 0.5 |
| R_2 − R_3 (E2) | 0.01 [−0.08, 0.10] | outside [−0.20, 0.25] |
| R_4 (editor's columns at a quarter of the norm) | 0.12 [0.00, 0.30] | outside [−0.10, 0.45] |
| GPU hours (launch to STATUS) | 1.0 [0.5, 2.0] | over 2.5 |

The author expects H_const refuted: the weight-space share decides (S_on carries 1.3% and 2.0% of the loop direction's writing capacity, the random level), and the always-on columns' steady component along u on ordinary text does not carry the context-dependent loop.

## 8. Threats

| threat | effect | mitigation |
|---|---|---|
| Generation on the torch reference DeltaNet path is slow | the run exceeds the budget; arms missing | the pilot first; per-batch `metrics.json`; arm order A0, A1, A2, A3, A4 so the deciding arms come first; the verdict stamps missing arms and reads E1 only if A0 to A2 are complete |
| No presence penalty, a 4,096 cap | absolute loop shares unlike the editor's eval | the rules read paired differences; the positive control sets the margin; the cut and rep flags reported separately |
| The S_on edit is small by construction (a quarter of the editor's Frobenius norm) | a null means "too small", not "the wrong columns" | A4 (the editor's columns at the same norm) and A3 (random columns at the same norm) are read beside A2 |
| The S_on columns have the smallest output norms (median percentile 0.05 to 0.08); the edit may damage them | fewer boxed answers, shorter or broken text | the boxed share, token counts and the exploratory accuracy reported per arm |
| One sample per problem | a share's standard error about 0.03 | 200 problems; paired bootstrap; the lines (0.5 and 0.05) set before the data |
| The detector's definition | a different rule gives different levels | Hiraoka and Inui's published rule, adopted verbatim; every generation banked so any rule can be rerun; the cut flag reported beside it |
| transformers 5.9.0's recurrent decoding for Gated DeltaNet | a wrong forward loops or does not for the wrong reason | the identity gate on logits; the positive control (the editor's edit must act) |

## 9. Runbook

1. Worktree `../interp_research-alwayson`, branch `research/alwayson` (at main `541fb3248`). NEW: `infra/pg/alwayson_edit.py`, `infra/aws_pg/jobs/alwayson_edit.py`, `studies/alwayson/scripts/build_items_edit.py` (writes `inputs/items_edit.json`: S_on per block with the bank's sha256, u per block, the 200 `unique_id`s from the seeded permutation, the editor's set, the random set with its seed, the manifest hashes), `studies/alwayson/scripts/verdict_edit.py` (gates, E1, E2, the §7 table, `GRID2.md`; failing inputs `--failing-input known_swapped | restore_edited | identity_editor | positive_base | room_zeroed | detector_shuffled | completeness_199`), `infra/aws_pg/jobs/alwayson_dryrun_edit.py` (a tiny random Qwen3.5 text model with both block types, `generate` for 32 tokens, a planted looping id sequence, the edits applied and restored, the samples written; the verdict exits 4 on the dry bank, 0 on a planted bank that passes, 1 under each failing input). The job prints only its gates and counts.
2. Dry run green; the verdict fails on each failing input; the coordinator's own dry run; freeze `alwayson-freeze-2`.
3. Upload `inputs/items_edit.json`, `sources/edit_edit.npz` (already at `s3://pg-lineage-769063704696/results/alwayson/inputs/edit_edit.npz`) and `results/1/abar.npz` to `s3://pg-lineage-769063704696/results/alwayson/inputs/`; launch `./infra/aws_pg/pg run infra.aws_pg.jobs.alwayson_edit --args ' --items s3://pg-lineage-769063704696/results/alwayson/inputs/items_edit.json --edit s3://pg-lineage-769063704696/results/alwayson/inputs/edit_edit.npz --abar s3://pg-lineage-769063704696/results/alwayson/inputs/abar.npz' --no-weights --type g6e.2xlarge,g6e.4xlarge --budget-min 150 --s3-prefix results/alwayson/edit/1 --json --detach`; `pg watch` under a background shell. API $0.
4. The pilot's `samples/pilot.jsonl` opened from S3 as soon as it lands: the prompt is the templated problem, the text is a model answer, the flags match the text; if not, kill the instance. Nothing scored before `STATUS`. Verdict once; failing inputs; the coordinator's recount from `generations/*.jsonl`; a different model reads; Results as numbered sentences in `results/RESULTS.md` (a second section); REUSE's `NEXT.md` item 4, `SPEC4_birth.md` queue row 4, `CLAIMS.md`, `README.md` and the journal updated.

## Amendments before the freeze (2026-11-03 02:55 CST, 08:55Z; builder's report `results/review2/BUILD_NOTES_edit.md`)

Marked inline above: the room gate's failing input; transformers 5.20.2 in-job; the seed per batch; the thinking switch and the generation config; the after-thinking text; completeness per rule; the bootstrap's level and the R_1 = 0 draws; the overlap with the u-aligned columns (1 and 2); R_4's norm ratio: the §7 row says "a quarter of the norm"; the matched norms are 0.23 and 0.35 of the editor's per block (the row text is left verbatim because the verdict embeds it). Settled without a text change: the prompt separator is the leading space before "Please reason"; the drawn `unique_id`s and row hashes go to the job's `problems.json`; the identity forward runs after every restore; the verdict exits 5 on an incomplete bank and 3 on a failing input that does not fail; the pilot adds about a quarter to the step count, inside the budget.

## Post-freeze amendment 2b (2026-11-03 03:10 CST, 09:10Z; exploratory deviation, written after the pilot's 40 samples were opened and before any full-run number existed; the frozen text above is unchanged)

The pilot (`samples/pilot.jsonl`, 8 problems × 5 arms, read from S3 at 09:05Z) shows the frozen loop flag saturated: every one of the 40 answers hit the 4,096-token cap inside its thinking block (0 of 40 closed `</think>`, 0 of 40 boxed an answer) in every arm, the editor's edit (A1) included, so cut = 1 and loop = 1 for all, and the frozen E1 and E2 cannot be read through the positive control (R_1 = 0 at the pilot). The prompts and texts are as specified (the templated problem with the opened thinking block; coherent step-by-step reasoning that drifts into repeated "Wait, let's check…" lines), and the rep flag (Hiraoka and Inui's rule within the 4,096 tokens) fires on 6, 5, 6, 5, 5 of 8 in A0 to A4. The defect is the spec's: §7 predicted L_1 at 0.45 under a cap one eighth of the editor's eval's and did not foresee that a 0.8B model's thinking block alone exceeds 4,096 tokens on nearly every problem; §8's "absolute loop shares unlike the editor's eval" did not cover saturation. The run continues to `STATUS` because the five arms' generations are the data any rule needs and the cost is about $1.

Registered now, before the full-run numbers: the exploratory reading reads the rep flag alone (rep_a = the share of the 200 answers of arm a whose first 4,096 generated tokens contain a 10-gram at three equal-interval positions within 100 tokens), with the same gates applied to it (positive control R_1^rep = rep_0 − rep_1 ≥ 0.15; room rep_0 ≥ 0.50; both with the same failing inputs) and the same lines (E1 on ρ^rep = R_2^rep/R_1^rep against 0.5; E2 on R_2^rep − R_3^rep against 0.05; the same bootstrap). Its outcome is reported as exploratory beside the frozen rules' "not read"; it decides nothing pre-registered. Predictions for it, from the pilot's counts and the weights-only share: rep_0 0.70 [0.50, 0.90]; R_1^rep 0.10 [−0.10, 0.30] (the editor's edit may not act within 4,096 tokens without the presence penalty; if R_1^rep < 0.15 the exploratory reading is not read either); ρ^rep 0.1 [−0.5, 0.6]. A confirmatory re-run, if the exploratory reading or the throughput warrants one, would be a new pre-registration with a cap the editor's eval supports (at least 16,384 tokens; a presence penalty of 1.5 as a logits processor) or thinking off, decided before launch.

**Erratum, 2026-11-03 04:55 CST (10:55Z), found by the different-model read (`results/edit/read/READ_edit.md` c5); the frozen text above is left as written.** §8's "median percentile 0.05 to 0.08" of output column norm for S_on does not match its artifact: `results/edit/offline_fable.json → column_norm_percentile_median.S_on_64` holds 0.036 (block 15) and 0.029 (block 19); 0.056 and 0.077 are S_on's mabs-weighted shares in the same file, a different quantity.

## 10. Grid, filled once

| rule | reading | outcome |
|---|---|---|
| E1 | | |
| E2 | | |
| gates | | |
| GPU hours | | |
