# Review of `olora_1` (worktree `interp_research-bytegraft-olora`, commit 02daaec23, 2026-11-11)

olora_1 may launch as is. I found no error that would make a reported number wrong. The LoRA is PEFT's form on the 112 body matrices,
753,664 numbers. Its start, optimizer, schedule, clip, rows, row order and steps per fit are phase 1's, line for line. The loss is cross
entropy over the answer's tokens only. Scoring and bootstrap draws are join_1's.

Three things weaken what the result can carry:
- **C1.** Training prompts are D_c's zero-shot documents; evaluation prompts are the 4-shot item-builder contexts. Your question 2
  assumes one format; there are two. This mirrors phase 1 and F's own training, so it is a design matter, not a code error.
- **C2.** The leak check is by id and by exact question against dev. Nothing checks by word or sentence. Disjointness holds by how the
  bank was built, not by an assertion in the job.
- **C3.** Two rates are decoded on the same evaluation items, and no rule says which one is quoted.

Read (read only, nothing run, no dry run): `bytegraft_olora.py` whole (477 lines), `NOTES_olora.md`; the dry run's check list;
`bytegraft_fit.py` whole; `bytegraft_lib.py:700-814` (`_train_factors`, `lora_start`, `factor_fit`) and `:630-634`; the matched script now
and at the mirrored commit 9872f212 (cells 0-1, `bytegraft_fit.py` DEFAULTS and `schedule` there); `bytegraft_models.py:58-92, 290-328`;
`bytegraft_items.py` (templates, `olmes_query`, `olmes_answer`, `char_label`, the word pool); `bytegraft_season.py:38, 60-130,
160-220`; `bytegraft_score.py:270-286`; `RESEARCH_bolmo.md:392-423`. The worktree was clean at 02daaec23.

Line numbers: `o:` is `bytegraft_olora.py`, `lib:` is `bytegraft_lib.py`, `fit:` is `bytegraft_fit.py`, `items:` is
`bytegraft_items.py`, all at 02daaec23 unless a commit is named.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **The LoRA.** Every part matches:
   - **Form.** A forward hook on each `nn.Linear` adds `(x V) Uᵀ · 32` to its output (o:198-204). This is PEFT's
     `lora_B(lora_A(x)) · scaling`, with U = lora_B (m × 1), V = lora_Aᵀ (n × 1), scaling α/r = 32, no rsLoRA and no dropout.
   - **Start.** U = 0. V is uniform in ±1/√n, which is PEFT's kaiming_uniform(a=√5) bound. It is drawn by one generator seeded by the
     mirrored SEED over the sorted names (o:170-178). That equals phase 1's draw: `lib:777-789`, and the inline draw at 9872f212 cell 0.
   - **Matrices.** Every 2-D key under `model.layers.` (o:165-167) on OLMo-2 is q, k, v, o, gate, up and down × 16 = 112. Each must be a
     bias-free Linear (o:203). Σ(m + n) = 16 × (4 × 4,096 + 3 × 10,240) = 753,664. Rank 1 from SIZE is asserted (o:370), and the count is
     asserted equal to the mirrored N (o:386).
   - **Frozen and fp32.** All of O's parameters have `requires_grad_(False)` (o:359-360). Only U and V are in the optimizer (o:404).
     Weights are fp32 (o:363) and TF32 is off (o:356).
   - **Gradient.** Autograd through the hook gives ∂U = c G V and ∂V = c Gᵀ U, the same as phase 1's explicit form (lib:745-750).
   - **Optimizer.** AdamW, betas (0.9, 0.95), eps 1e-8 (default), weight decay 0. A fresh optimizer per fit with U and V carried, as
     each `factor_fit(P, f, alpha)` call at 9872f212 cell 1 does (lib:720, 802).
   - **Clip and schedule.** U and V are clipped together at 0.5 (o:409, lib:751). `schedule(s, 2000, rate, 0.1)` restarts each fit
     (o:410, lib:752). The values are the same at 9872f212.
   - **Merge.** `bytegraft_models.apply`: a float64 sum, cast last (o:433-435). Its stored factors are (α/r)U and V, the format phase 1
     stores (o:211-218, lib:771-773).
2. **The loss on tokens.**
   - **Answer only.** [BOS] + encode(prompt) + encode(answer), with the cut after the last `Answer: "` as `cute_style_row` cuts (o:71-74,
     151-161). Targets are logits[t] → id t + 1 over the answer span only (`fit.positions`, o:244-245). The loss is 0.5 · mean CE over
     the batch's answer tokens (o:248-251). The prompt is masked.
   - **Padding.** Right padding with id 0 and no attention mask. Causal attention, so no real position reads a pad, and no pad position
     is a target.
   - **Answer start and end.** The answer starts where the gold starts: `olmes_answer` puts a leading space on non-Yes/No golds
     (items:162-163), and D_c's answers start ` o r g …` or `Yes`. The answer runs to the document's end (`".`), not to an end token.
     That does not matter: `token_decode` stops at L bytes (or a token outside the byte map) and scores the first L bytes
     (`bytegraft_score.py:278-286`).
   - **Prompt format.** Not one format: C1. Training prompts are D_c documents, `Question: <q>\nAnswer: "` with zero shots. Evaluation
     prompts are the item builder's OLMES contexts: four example lines, then `<q> Answer: "` with no "Question:" (items:145-160).
3. **Leakage.**
   - **By construction.** D_c is Bolmo's own `cute_style_character` shard (`bytegraft_season.py:38, 216`). The bank's word pool removes
     that shard's 149,998 words (`train_words.txt`), CUTE's test words and `_rand` strings, and asserts it (items:331-345). Its sentence
     pool removes the shard's 133,409 sentences (items:376-381; RESEARCH_bolmo.md:394-423). Dev items are drawn from that pool, so no
     dev word or sentence is a D_c word or sentence.
   - **In the job.** It checks by id (fit ids against dev ids) and by exact question string against dev questions (o:338-348). It does
     not check by word or sentence, or by stem: C2.
   - **Published and check items.** Neither is evaluated, so neither needs a check. D_c does overlap CUTE's published set: 160 of 1,000
     contains_word sentences and 105 spell_rand strings (RESEARCH_bolmo.md).
4. **The budget mapping.**
   - **Rows and steps.** The rows are the logged ids, 32 D_c then 8 D_o per step, split as phase 1 logged them (lib:756-757; o:111).
     Order is kept, steps per fit are kept, and fit 2 repeats fit 1's first 832 batches, as phase 1 did.
   - **d2.** It recomputes phase 1's padded byte count with phase 1's own `cute_style_row`, `ordinary_row` and `step_bytes`, at phase 1's
     `w_anchor` 0.2 and batch sizes. It requires `before < cap <= total` for each fit (o:117-127), which is phase 1's stop rule
     (lib:765-766).
   - **Supervision.** Plainly: this LoRA gets less supervision per row than P0 did. It has the same rows and steps, but:
     - it has labels at the answer's token positions only (about half as many targets as P0's byte positions: spelled letters are two
       bytes per token);
     - it has no teacher distribution (P0 had KL to F's top 32 byte classes at weight 1.0, 59% of its loss weight);
     - it has no anchor rows.
   - **Against the LoRA.** Less supervision, and phase 1's truncated schedule (rate at 0.34 and 0.65 of peak when it stops), which was
     not tuned for O.
   - **For the LoRA.**
     - It trains through O's own token interface (P0 was trained on S's bytes and carried over).
     - It runs in fp32 (the mirrored run was BF16).
     - Its labels are the gold (F's distribution carries F's errors).
     - No anchor constrains it.
     - Two rates (C3).
   - **Shared by both.** The zero-shot training format (C1).
5. **Evaluation.**
   - **Ids.** All 340 ids are checked to be dev items with O, O_plain, all and O + P0 records (d4, o:346-348).
   - **O-alone texts.** 20 of them are checked against join_1's stored texts, exactly, before training (gate 2, o:380-385). Not all
     340: N3.
   - **Pairing.** By id (o:456-457).
   - **Intervals.** `bytegraft_join.task_draws` on the items in join_1's order, so the join rows' draws and intervals are join_1's
     (o:258-260).
   - **Scoring.** `token_decode`'s `correct` (first L bytes equal the gold), the same as join_1's O_plain and O + P0.
   - **Rows of the table.** The O-alone row is join_1's "O" (step path), not "O_plain": N2. The paired difference is computed against
     the all-heads join only: N1.
6. **Known answers.**
   - **Each of the ten gates can fail.** Each has a registered failing input in the dry run, and each stops through `check`
     (o:311-315).
   - **Gate 1 (U = 0).** It reproduces O's stored rows byte for byte on 20 published items, and must, since the hook adds an exact
     zero. For the same reason it cannot detect a misplaced hook; gate 6 does that.
   - **Gate 4 (loss after 20 steps).** It compares the first batch's loss after 20 updates with its loss before any update (o:415-421).
     It can fail at rate 0.
   - **Gate 5 (merge).** Relative error against W0 + c U Vᵀ in float64 below 1e-6, while the merge without α/r sits above 1e-6
     (o:221-234). Since c = 32 is a power of 2, (α/r)U in fp32 is exact; the expected error is the fp32 cast alone, about 3e-8.
   - **Gate 6 (merged against hooked logits).** A doubt about its tolerance: N4.
7. **Cost and memory.**
   - **Training.** 3,048 steps per rate (1,385 + 832 + 831). At about 7.4e12 FLOPs per step (4 × 1.28e9 × about 1,440 positions),
     0.2 s per step is about 37 TFLOPS, 40% of the L40S's fp32 peak. That is about 10 minutes per rate.
   - **Decoding.** 1,200 items per rate at about 0.25 s each is 5 minutes. With setup, about 34 GPU-minutes, as stated.
   - **The speed is a projection.** It is recorded at step 20 (`projected_training_minutes`) but nothing stops on it. At twice the step
     time the job is still under an hour.
   - **Memory.** GPU: O at 5.9 GB, activations for 32 × ~60 positions × 16 layers, logits 32 × T × 100,352 in fp32: well under 48 GB.
     Host: the 2.85M-row D_c parse, plus W0 (5.9 GB), plus the merged body copy (4.3 GB): under 64 GB.
   - **Saving.** Inside the loop. `train.jsonl` and the factors every 100 steps and at each fit's end (o:422-427). Decodes are flushed
     per item (o:447-455). A metrics step is saved each time.
8. **What the fakes cannot show, and the first-run check for each.**
   - **Hook placement on OLMo-2's real modules.** Gate 6, with `merged_vs_hooked` recorded.
   - **Real formats.** That d3's question match can fire at all on real files: it needs D_c's question surface to equal the CUTE
     template's. RESEARCH_bolmo shows spell's forms agree. Record one D_c question and one dev question per task side by side (part of
     C2).
   - **Real D_c and D_o id namespaces.** For d1's "D_o id among D_c ids": `missing_ids` and `n_missing` are recorded.
   - **Real token counts and speed.** `plan.counts`, `loss_check.seconds_per_step`.
   - **The loss start on real data.** About 0.5 × O's CE on 32 D_c answers.
   - **Gate 6's gap at fp32 on 1.5 GB of weights.** N4.
   - **join_1's table reproduced.** "all" 0.390 (0.346 to 0.433), O + P0 0.296, O 0.192.

---

## Findings that would make a reported number wrong

None.

---

## Findings that weaken what a result can carry

### C1. Training and evaluation prompts have two formats (o:71-74, 151-161; items:145-160)

- **Training.** D_c documents as Bolmo's data has them: `Question: Spell out the word " x ".\nAnswer: " x … ".`, zero-shot.
- **Evaluation.** `olmes_query` contexts: four published example lines, then `Spell out the word " x ". Answer: "`, with no
  "Question:", and the instruction and answer on one line.
- **Effect.** The LoRA learns the skill in one surface and is scored in another. This pushes its number down, and pushes it down
  exactly toward the reading in the job's docstring: "at or below 0.390, a join with no trained number matches standard training". P0
  and F were trained on the same zero-shot format, so against them the comparison is matched. Against "standard training on the task",
  it is not.
- **Fix, for the coordinator to choose.** Either state the format beside every number ("trained on phase 1's rows in their zero-shot
  format"), or add a second arm. In that arm each logged D_c row's question goes through the same task's published block and
  `olmes_query`, with the same answer bytes, steps and order. The 7 `_rand` tasks would use their character task's block. That arm is a
  design change, about 10 GPU-minutes per rate.

### C2. The leak check is by id and exact question only (o:338-348)

- **The id check cannot fire on real files.** Dev ids are `dev:<task>:<nnnn>` (items:282), and D_c ids come from bolmo_mix.
- **The question check fires only if D_c's question surface equals CUTE's template.** Spell's does (RESEARCH_bolmo.md:401); the
  others are not shown.
- **The guarantee rests on the bank's construction.** The pool removes D_c's 149,998 words and 133,409 sentences (items:331-345,
  376-381). Your question asks whether the job asserts it by word or sentence; it does not.
- **Fix.** On CPU before O loads, assert that no `word_or_sentence` of the 1,200 dev items is the content of a quoted span in any of the
  70,473 fit rows' questions, after stripping the padding spaces. Record the count, and one D_c and one dev question per task. This
  takes seconds.

### C3. Two rates on the evaluation items, with no rule for which is quoted (o:394-467)

- **What the job does.** Both 1e-4 and 3e-4 are trained and decoded on the same 340 and 1,200 dev items, and the summary prints both.
- **Why it matters.** "The LoRA's number" read as the better of the two is a maximum over two estimates on the evaluation items. That
  favours the LoRA by its noise. Phase 1 chose its rates on `check`.
- **Fix.** Freeze the rule before the run. Either choose the rate on the 860 dev items outside join_1's 340, which the job already
  decodes, and read the chosen one on the 340, or quote 1e-4 (the mirrored rate) and mark 3e-4 exploratory.

---

## Small items

- **N1.** The paired difference and the fixed and broken counts are computed against the all-heads join only (o:262-269). Your
  question 5 names O alone and O + P0 as well. Add LoRA − O and LoRA − (O + P0) with their intervals: two more `summarize` calls.
- **N2.** The O-alone row is join_1's "O" (step path, no cache). The LoRA is scored by `token_decode` (cached), which is join_1's
  "O_plain". `o_step_equals_plain` is recorded. Use O_plain for the O-alone row, or print both.
- **N3.** Gate 2 checks 20 of the 340 O-alone texts. All 340 cost about 1.5 GPU-minutes.
- **N4 (doubt).** Gate 6 takes the maximum absolute gap over every answer-position logit of the first batch, about 3e7 values, at
  tolerance 1e-3 (o:440-442). Two computation orders have measured up to 2.2e-4 on single log-odds (tails_1, tails_2). A maximum over
  3e7 values with a correct merge could pass 1e-3 and stop a correct run after the first rate's training; the factors are saved. I
  cannot construct the input. Record the median and the answer tokens' log-probability gap beside the maximum.
- **N5.** The 1,200-item table has no O-alone row (o:458), so the LoRA's 1,200-item number has no paired baseline. O alone on 1,200
  costs about 5 minutes. Otherwise, say so beside the number.

---

## What I checked and found correct

- **`fits_of`, `fit_steps`** (o:95-128). FITS is parsed as the script parses it. d1 checks one line per fit, a multiple of 40 ids per
  step, and every id present in its file. d2 uses phase 1's functions at 9872f212's DEFAULTS (batch 32 and 8, `w_anchor` 0.2,
  `BYTES_PER_TOKEN` 6).
- **`counts`** (o:131-148). Token and byte units per fit. D_o rows are counted and their bytes recorded, never trained on.
- **The training loop** (o:403-427):
  - the lr is set after the clip and before `step`, as lib:751-755;
  - gate 4 runs at fit 0, step 20, on the same first batch as `rec[0]`;
  - train rows and factors are saved every 100 steps and at each fit's end.
- **After training** (o:429-443):
  - the hooked logits are taken before `detach`;
  - the merge goes from the stored patch;
  - `load_state` is strict;
  - `state_of` is a CPU clone (bytegraft_models.py:78-79), so W0 survives the merge and the restore (o:468);
  - the next rate's start is asserted equal to W0 (o:399).
- **Decoding** (o:445-455). `token_decode` on the merged model with no hooks attached.
- **`tables`** (o:255-270). join_1's draws and `summarize`. Items are in join_1's order (the first appearance in its `decodes.jsonl`),
  so the join rows' intervals are join_1's.
- **The mirrored run** at 9872f212 passes no `amp` (BF16 autocast) and carries P from fit to fit; the job's notes say both.

## What I did not check

- The dry run (not run, by instruction).
- The stored files:
  - the mirrored `args.json` script-set, `fit_log.jsonl` and `result.json` N;
  - D_c's question surfaces for the 11 tasks other than spell;
  - the id forms of D_c and D_o;
  - join_1's `decodes.jsonl`.
- OLMo-2's config on the instance (no GQA is implied by Σ(m + n) = 753,664 and gate 3).

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| C1 | o:71-74, 151-161; items:145-160 | Zero-shot D_c prompts in training, 4-shot OLMES contexts in evaluation | State it beside each number, or a second arm through the item builder (coordinator's choice) |
| C2 | o:338-348 | Leak check by id (cannot fire) and exact question only, no word or sentence | Assert no dev unit is a quoted span of a fit question; record the forms per task |
| C3 | o:394-467 | Two rates on the evaluation items, no rule for which is quoted | Choose the rate on the 860 other dev items, or freeze 1e-4 |

Verdict: olora_1 may launch as is. C3's rule should be frozen before launch, since it costs nothing. C2's assertion takes seconds and
could go in with it. C1 is the coordinator's decision about what the comparison is meant to be.
