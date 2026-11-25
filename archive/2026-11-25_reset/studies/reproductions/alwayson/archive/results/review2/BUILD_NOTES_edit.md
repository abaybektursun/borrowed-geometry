# ALWAYSON SPEC2 build notes (2026-11-03)

Builder: Opus 5.5, worktree `../interp_research-alwayson`, branch `research/alwayson`, from `1c800347a`. Nothing ran on AWS; no model was
downloaded. The dry run used `/Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python` (numpy 2.5.4, torch 2.14.1,
transformers 5.20.2, which has `transformers.models.qwen3_5`). The AMI carries transformers 5.9.0; the dry run cannot test that version.

## What was built (all new files)

| file | content |
|---|---|
| `infra/pg/alwayson_edit.py` | `edit_columns`, `proj`, `frobenius_of_edit`, `frobenius_from_proj`, `strength_matching`, `strength_from_proj`, `rep_flag`, `text_after_think`, `cut_flag`, `boxed_last`, `normalise`, `answer_flags`, `planted_sequence`, `shuffled_copy`, `row_sha256`, `draw_problems`, `completeness`, `draw_matrix`, `interval`, `side`, `selfcheck()`. NumPy and Python only. |
| `infra/aws_pg/jobs/alwayson_edit.py` | The job. `main()` calls `hf_online_setup()` first, then `ensure_qwen3_5()`, then imports datasets, torch and transformers; streams MATH-500; downloads the model; reuses `alwayson_qwen.load`. `run()` holds everything after the load, so the dry run calls the same code. |
| `studies/alwayson/scripts/build_items_edit.py` | Writes `studies/alwayson/inputs/items_edit.json` (sha256 `ce9df361a270…`). |
| `studies/alwayson/scripts/verdict_edit.py` | Gates, E1, E2, reported items, the §7 table and §10 grid in `GRID2.md`, and `verdict_edit.json`. |
| `infra/aws_pg/jobs/alwayson_dryrun_edit.py` | The weight-free dry run. |

Job outputs under `--out`: `metrics.json` (rewritten after every step and batch), `items_edit.json` (a copy, its sha256 in metrics),
`problems.json` (the 200 drawn rows with index, row, unique_id, answer and row sha256, plus all 500 row hashes and unique_ids),
`pilot/generations.jsonl` (full pilot records), `samples/pilot.jsonl` (the §5 sample fields), `generations/<arm>.jsonl` (one record per
answer: arm, problem_index, row, unique_id, answer, seed, batch, eos, n_new, cap_hit, think_closed, boxed, boxed_content, rep, rep_ngram,
cut, loop, exact, text, ids), and `identity_logits.npz` (the last-position logits of every identity forward).

## What was verified

1. Items against the offline gate (`results/edit/offline_fable.json`). S_on and S_ed equal its indices in both blocks. Expected
   ‖ΔW‖_F at strength 6, computed from `u_proj`: S_on 0.40310 (block 15) and 0.49417 (block 19); S_ed 1.74879 and 1.39872. The largest
   absolute difference from the offline values is 9.0e-8 (the builder asserts under 1e-3). Matched strengths from `u_proj`: A3 6.613 and
   5.064; A4 1.383 and 2.120. Overlaps: S_on with S_ed 10 and 4; S_on with S_rand 0 and 0; S_ed with S_rand 2 and 2. u survives the JSON
   round trip bitwise.
2. `alwayson_edit.selfcheck()` passes. It checks: columns outside the set are unchanged; uᵀW′ = (1 − s) uᵀW on the edited columns;
   the Frobenius formula matches the direct norm; the matched strength gives equal norms; rep fires at stride 10 and 45 and not at
   46; the planted sequence fires and its shuffle does not; a constant run of 30 fires and one of 29 does not; nested-brace `\boxed`;
   cut; exact match; the draw is deterministic; completeness; the bootstrap matrix.
3. The dry run passes end to end (about 16 s on the laptop CPU). Its last lines:
   ```
   PASS verdict on the dry bank: exit 4, gates failed ['positive_control', 'room', 'detector']
   PASS verdict on the planted bank: exit 0; {"E1": ["not separated", 0.16666666666666674, {"lo": 0.0, "hi": 0.5000000000000001, "n_boot": 2000, "n_nonfinite": 0}], "E2": ["not separated", 0.08333333333333337, {"lo": 0.0, "hi": 0.25, "n_boot": 2000, "n_nonfinite": 0}]}
   PASS verdict on the planted bank without A4: exit 4 (completeness), E1 'not separated', E2 'not separated'
   PASS verdict on the planted bank without A2: exit 4 (completeness), E1 'not read', E2 'not read'
   PASS failing input known_swapped: gate known_number failed, exit 1
   PASS failing input restore_edited: gate restore failed, exit 1
   PASS failing input identity_editor: gate identity_forward failed, exit 1
   PASS failing input positive_base: gate positive_control failed, exit 1
   PASS failing input room_zeroed: gate room failed, exit 1
   PASS failing input detector_shuffled: gate detector failed, exit 1
   PASS failing input completeness_199: gate completeness failed, exit 1
   ALWAYSON_DRYRUN_EDIT_OK
   ```
   Known answers on the tiny model (4 blocks of both types, hidden 64, FFN 96, vocab 384, edited blocks 1 and 3, 8 columns per block,
   12 problems, a pilot of 3, batch 4, 32 new tokens):
   - known_number passes and its swapped-column input fails.
   - 10 restores, all bitwise equal to the base.
   - Base-to-base logit difference exactly 0. A1 against the base: 0.0508, above the 1e-3 tolerance.
   - A0 changes nothing. A1 and A2 each change their 8 columns.
   - A3's and A4's intended norms equal A2's to 1e-9 relative. Every realized bf16 norm is within 5% of its intended value.
   - Every banked flag equals the recomputation.
   - The chat-template switch is recorded.
   - On items with a wrong base hash, the job exits 1 at the known_number gate before any generation.
   - The verdict exits 5 on a bank without `problems.json` and writes nothing.
   - Running `infra.aws_pg.jobs.alwayson_edit` and its imports leaves `transformers` out of `sys.modules` until `ensure_qwen3_5()` runs.
4. Every new file parses (`ast.parse`). None contains try/except, and none contains a banned word.

## Facts the build established

- **Thinking switch.** I read Qwen3.5-0.8B's `chat_template.jinja` at revision `2fc06364…` on the Hub (the text only; no weights). Its
  generation prompt is `<|im_start|>assistant\n` followed by `<think>\n` only when `enable_thinking is defined and enable_thinking is true`.
  Otherwise it appends the empty block `<think>\n\n</think>\n\n`. **The template's default is thinking off.** The job therefore passes
  `enable_thinking=True` to `tok.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`. Before any forward it asserts
  that this render ends with `<think>\n` and differs from the `enable_thinking=False` render. It records both tails and the template's
  sha256. The template takes a plain-string user message and adds no system message.
- **Generation settings.** transformers fills unset generate arguments from the model's `generation_config` (local 5.20.2 source:
  call kwargs > model generation_config > global defaults). So the job passes `repetition_penalty=1.0`, `no_repeat_ngram_size=0`,
  `min_p=None` and `num_beams=1` explicitly, alongside the spec's temperature, top_p, top_k and max_new_tokens. It records the model's
  generation_config and the merged settings. It stops before any forward if a merged setting changes the sampling distribution (for
  example typical_p, epsilon/eta cutoffs, bad_words_ids, suppress_tokens, min_new_tokens or guidance_scale). The dry run checks that a
  config with repetition_penalty 1.1 and typical_p 0.9 is rejected.

## Deviations from the spec, with reasons

1. **identity_forward is read after every restore, not only after the last arm.** The base forward runs after each of the 10 restores,
   and the gate value is the largest max |diff| among them. This is strictly stronger than the spec. It also keeps the gate readable
   when the budget kills the run during A3 or A4, which §8 requires for E1. The identity pair is two base forwards before any arm. The
   failing input is A1's logits, taken during the pilot. Differences are over every position of the first pilot prompt; only the last
   position is banked (full logits are 248k floats per position). The verdict checks that the banked last-position differences do not
   exceed the job's whole-prompt values.
2. **The function is named `strength_matching(W, cols_target, cols_ref, u, strength_ref)`, as the brief has it.** §2 of the spec
   calls it `frobenius_match(W, cols_target, cols_ref, u)`.
3. **The unique_ids and row hashes go to `problems.json`, not to the items file.** The laptop does not download the dataset, as the
   brief specifies. The items file carries the rule: dataset, split, permutation seed 0, 200 problems, a pilot of 8.
4. **Exit codes.** The verdict returns 5 when the bank lacks `metrics.json`, `items_edit.json` or `problems.json`; the brief uses 4 for
   a failed gate. It returns 3 when a failing input does not fail its gate (the SPEC1 convention).
5. **The verdict takes an optional `--gpu-hours`.** The §7 row reads "launch to STATUS", which the bank does not contain. Without the
   flag, the row uses the job's wall time and is stamped "job wall time, not launch to STATUS".
6. **The samples gate has an internal failing input** (the file without its last row). It is not a CLI option, because the spec lists
   exactly seven failing inputs.
7. **The restore gate's identity value** is the loaded parameter's hash before any arm against base_sha256. The spec gives none.

## Unsettled points (my choice and why; the coordinator decides before `alwayson-freeze-2`)

1. **The room gate's failing input depends on the data and can cancel the run.** "A1's flags in A0's place" fails the gate only if
   L_1 < 0.50. §7 predicts L_1 = 0.45 [0.25, 0.65]. I followed SPEC1's convention: a gate is ok only when its value passes and its
   failing input fails. Under that convention, L_1 ≥ 0.50 marks the room gate not ok, so every rule is "not read", even though nothing
   is wrong with the instrument. The dry bank shows this case: L_1 = 1.0, and the job printed `GATE room: pass; failing input DID NOT FAIL`.
   Options:
   - (a) Keep it strict, as built.
   - (b) Count room on its value alone and report its failing input.
   - (c) Register a failing input that does not depend on the data, such as all-zero loop flags in A0's place.
2. **§5 and §8 conflict on completeness.** §5 says a failed gate stamps every rule "not read". §8 says E1 is read if A0 to A2 are
   complete. As built, completeness is read per rule on the arms that rule needs: E1 needs A0, A1 and A2; E2 needs A0, A2 and A3. Missing
   arms are stamped in the rule. The exit code is still 4 whenever any arm is incomplete. Every other gate failing stamps both rules
   "not read". Without this reading, §8's mitigation could never apply.
3. **Seeds are per batch, not per answer.** `torch.manual_seed(1000 + i)`, with i the problem index (position in the permuted order,
   0 to 199) of the batch's first problem, runs before each batch. All answers in a batch share one random stream, so an answer's draw
   depends on its batch mates and the padding. Each record stores its batch's seed. The pilot batch (8 problems, seed 1000) and the
   first full batch (50 problems, also seed 1000) therefore give the pilot's 8 problems different draws.
4. **What "after the thinking block" means.** The prompt ends with `<think>\n`. The thinking block ends at the first `</think>` in the
   generated text, and boxed, cut and exact read only the text after it. If `</think>` never appears, that text is empty: boxed is
   false, and a capped answer counts as cut even when it wrote `\boxed{}` inside its thinking. rep reads all generated ids (thinking
   included, stop token excluded). `think_closed` is banked for every answer.
5. **n_new excludes the stop token.** So cap hit ⇔ no stop token ⇔ n_new = 4096, and the verdict asserts this for every answer. The
   stop set is the model generation_config's `eos_token_id` plus the tokenizer's `eos_token_id`.
6. **"None empty" means decoded text == "".** An edited model that emits the stop token first would produce an empty answer and fail
   completeness, cancelling the run. With thinking on this is unlikely, but a damaging edit could cause it.
7. **The interval is the 95% percentile bootstrap** (2.5 and 97.5; rule constant `interval`). The spec says "interval" without a level;
   SPEC1 used 95%. ρ draws with R_1 = 0 are dropped as not finite, and their count is reported.
8. **The prompt separator.** The spec's user message is problem + " Please reason step by step, …" with a leading space; I used that.
   The editor's README shows the concatenation without stating the separator, and its `code/profiles.py` is not in `sources/`.
9. **The pilot's cost.** It is five generate calls of 8 prompts each. When the base loops, each of them runs the full 4,096 steps, so
   the pilot adds 5 to the 20 full batches in step count. The spec's 0.5 to 1.5 GPU-h estimate does not mention this. The pilot's
   per-batch `tokens_per_second` and `steps` in `metrics.json` are the first throughput reading on the torch reference DeltaNet path.

## Observations outside the build

- §0 of the spec says S_on overlaps "the 64 columns most aligned with u by 0". `offline_fable.json` has `overlap_S_on.with_C_dir` = 1
  (block 15) and 2 (block 19).
- The §7 row "R_4 (editor's columns at a quarter of the norm)": the measured norm ratios S_on/S_ed are 0.23 (block 15) and 0.35
  (block 19).
- The exploratory normaliser removes every `\left` and `\right` substring, including the one inside `\rightarrow`. It does this to both
  sides of the comparison, so identical strings still match.
