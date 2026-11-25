# `olora_1`: a rank-1 LoRA trained on the token model O, with phase 1's data and budget (built 2026-11-10; not launched)

Job: `infra/aws_pg/jobs/bytegraft_olora.py`. Tests: `infra/aws_pg/jobs/bytegraft_dryrun_olora.py`. GRAFT.md first steps item 12 (b).
Review: `review_2026-11-11_olora.md` (may launch as is; C1, C2 and C3 addressed below on 2026-11-11).

**Which rate is quoted.** Frozen before launch (2026-11-11): the headline is the rate 3e-4 run (phase 1's better rate for the byte
model); the 1e-4 run is printed beside it. Nothing is chosen on the evaluation items. The job runs 3e-4 first and prints this sentence
in `summary.headline_rule` and in each run's `results`.

**Beside every number below and in the output** (`conditions` in every table, `side_by_side` and the summary): training prompts are the
bank's zero-shot D_c documents (`Question: <q>\nAnswer: "`) and evaluation uses the 4-shot contexts, as phase 1 trained P0 and as F
itself was trained. This LoRA sees the same rows and steps as P0 but has labels only at the answer's token positions, with no teacher
distribution and no anchor rows.

## The step's three lines

1. Conventional version: train a LoRA on the host for the tasks. This is it.
2. Doing it: yes, once, in the field's own form, because a result must be read against it: the token model O joined at run time to a
   fine-tuned byte model, with no training, scored 0.390 over 12 tasks on 340 dev items (O alone 0.192; O carrying a LoRA that was
   trained for the byte model, 0.296; `join_1`).
3. Intention: where the untrained join stands against the cheapest standard training inside the same host. If the LoRA trained on O
   is well above 0.390, the join is a way to compose without training, not a way to do better than training, and that is how it is
   written. If it is at or below 0.390, a join with no trained number matches standard training at 753,664 numbers.

## The recipe, and the phase-1 line each choice mirrors

Line numbers are at this branch unless a commit is named. The mirrored run is `m1m_lora_lr1e-4_1` (PG_GIT_SHA 9872f212 in its
`out/args.json`): script-set `SIZE=1000000`, `FITS=2500000:0:1e-4,1500000:0:1e-4,1500000:1:1e-4`, `ARM=lora`, `SEED=0`.

| choice | here | phase 1 |
|---|---|---|
| tensors | every 2-D weight under `model.layers.` (q, k, v, o, gate, up, down × 16 = 112), sorted names | `bytegraft_matched_grad_script.json:3` (cell 1, `BODY2D`) |
| rank | r = 1, checked as SIZE // Σ(m + n) = 1,000,000 // 753,664 | script `:3` (`r = SIZE // per_rank`) |
| form | y = W0 x + (x V) Uᵀ · α/r, a forward hook beside the frozen weight (PEFT's lora_B(lora_A(x)) · scaling) | W0 + c U Vᵀ written into the weight each step, whole-tensor gradient G, ∂U = c G V, ∂V = c Gᵀ U (`bytegraft_lib.py:731-750`) |
| α | 32, so c = 32 | script `:3` (`ALPHA = 32`); `factor_fit` scales `:802` |
| start | U = 0 (m × 1); V uniform in ±1/√n (n × 1), one generator seeded by SEED = 0 over the sorted names | `lora_start`, `bytegraft_lib.py:777-789` (O's body equals S's by hash on all 176 tensors, JOURNAL J0a, so the draw is the same) |
| trained numbers | 753,664 | `calls.jsonl` seq 1 ("N 753664"); `result.json` N |
| optimizer | AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0; a fresh AdamW per fit, U and V carried | `bytegraft_lib.py:720`; `bytegraft_fit.py:31-33` (DEFAULTS); one `factor_fit` call per fit, script `:6` |
| clip | U's and V's gradients clipped together at 0.5 | `bytegraft_lib.py:751`; DEFAULTS `clip` |
| schedule | `bytegraft_fit.schedule` over 2,000 steps, 10% warmup, peak = the run's rate, restarted per fit | `bytegraft_lib.py:752-755`; `bytegraft_fit.py:193-196`; DEFAULTS `steps`, `warmup` |
| data per step | the logged 32 D_c rows of each step, in the logged order | `bytegraft_lib.py:722-723` (order seeded by the fit's seed), `:740-741` (32 D_c and 8 D_o rows per step), `:756-757` (ids logged) |
| steps per fit | 1,385, 832, 831 (the logged counts), 3,048 in all | stop at the first step whose padded bytes reach tokens × 6, `bytegraft_lib.py:758, 765-766`; `bytegraft_fit.py:29, 249-253` |
| answer span | every byte after the last `Answer: "` of a D_c document | `bytegraft_fit.cute_style_row`, `bytegraft_fit.py:109-115` |
| positions | logits[t] predicts id t + 1, t from start − 1 to end − 2 (`bytegraft_fit.positions`, called) | `bytegraft_fit.py:123-130` |
| loss | 0.5 · cross entropy on the answer's tokens, mean over the batch's answer positions | the CE term of `skill_loss` at DEFAULTS `w_ce` 0.5, `bytegraft_fit.py:157-168` |
| padding | right, id 0, one batch padded to its longest row | `PAD_ID = 0`, `bytegraft_fit.py:27`; Bolmo's batches pad to a multiple of 64 for its kernel (`:43-44, 61-72`), not needed for O |
| stored factors | one `lowrank` op per tensor, sorted, `u{i}` = (α/r) U, `v{i}` = V | `bytegraft_lib.py:771-773`; `factor_fit` docstring `:792-798`; P0's `patch.json` (112 ops, u0 = layer 0 down_proj) |
| merge | `bytegraft_models.apply` (CPU, float64 sum, cast last) of the stored factors onto O's state | `bytegraft_models.py:290-296, 308-328` |
| rates | 1e-4 and 3e-4, one run each in the job, same start | JOURNAL "`components_2` … and the LoRA rate sweep": 1e-4 +17.62, 3e-4 +18.46 on `check`, the two best of four |
| scoring | `token_decode` (greedy, BOS + the prompt's tokens, the first L bytes through the token-to-bytes map) | `bytegraft_score.py:270-286`, as `join_1` |
| intervals | `bytegraft_join.task_draws` and `summarize` (2,000 draws per task, join_1's seed), so the join conditions' intervals are join_1's | `bytegraft_join.py:272-288` |

## What differs for the token interface

1. The loss. Phase 1's loss had three terms: 1.0 · KL(F ‖ θ) on D_c's answer positions over F's top 32 of 520 byte classes, 0.5 · cross
   entropy on D_c's answer bytes, and 0.2 · KL(S ‖ θ) on D_o (`bytegraft_fit.py:31-33, 157-180, 238-246`; script header `:3`, shares
   59%, 29% and 12% of the weight). Only the cross-entropy term is here. KL(F ‖ θ) has no counterpart: F's classes are bytes, O's are
   100,352 tokens. The anchor could be moved as KL(O ‖ θ) on D_o's tokens; the design decided cross entropy alone, so it is left out, and
   the 24,384 logged D_o rows are counted, not read. The cross-entropy term keeps phase 1's weight 0.5; with Adam the weight matters only
   through the clip at 0.5, which `train.jsonl` records as each step's gradient norm before clipping.
2. What a "fit token" was. `FITS=2500000:0:1e-4` means: at most 2,500,000 × 6 = 15,000,000 padded byte positions, data order seed 0,
   peak rate 1e-4. The count is of padded positions of both batches: D_c's 32 rows and D_o's 8 rows, each batch padded to a multiple of
   64 with at least one pad byte (`step_bytes`, `bytegraft_fit.py:249-253`), checked after each step. The three fits stopped at 1,385,
   832 and 831 steps (`calls.jsonl` seq 2; `fit_log.jsonl` holds 55,400, 33,280 and 33,240 ids, 40 per step). None ran its 2,000-step
   schedule to the end: the rate at the last step was 0.34 of the peak in fit 1 and 0.65 in fits 2 and 3.
3. How the budget is mapped. The token model trains on the same items and passes: the 97,536 logged D_c rows (3,048 steps × 32;
   70,473 distinct), in the logged order, on the same per-fit schedules with the same stop steps. Fits 1 and 2 share seed 0, so fit 2 repeats fit 1's first 832
   steps of rows in the same order (its 33,280 logged ids equal fit 1's first 33,280); of the 70,473 distinct rows 43,667 are seen
   once, 26,549 twice and 257 three times (from the banked log; the job records the same as `plan.counts.times_seen`). Known answer
   d2 recomputes phase 1's padded byte count over the logged rows with phase 1's own functions and requires each fit's cap to be reached
   at exactly the logged step, which shows the log and the rows read here are the ones phase 1 counted. Both units are reported
   (`plan.counts`): the token model's real tokens, answer tokens and padded positions; the rows' bytes and answer bytes; phase 1's
   padded byte positions per fit (`data.budget`).
4. Tokenization. A D_c document is cut where phase 1 cut it; the prompt is encoded as `token_decode` encodes a context ([BOS] + its
   tokens, no special tokens), the answer separately, so the answer's first token is the one O must write after the opening quote, as
   at scoring.
5. Precision. fp32 forwards and weights with TF32 matmuls off (asserted), as phase 1's FP32 = 1 runs (`EXTRA` `amp: False`, script
   `:3`). The mirrored 1e-4 run itself ran in BF16 autocast: at 9872f212 cell 2 called `factor_fit(P, f, alpha=ALPHA)` with no `amp`
   (`calls.jsonl` seq 2) and `bytegraft_fit.forward` autocast always (`bytegraft_fit.py:77` at 9872f212); phase 1's one fp32 LoRA run
   was `m1m_lora_fp32_1` at 3e-4 (JOURNAL, rate sweep entry). Every number here is fp32. The BF16 second run is not built: it would add
   about 10 minutes and break the 40-minute aim, and it would not be phase 1's setting anyway: phase 1's BF16 forward cast the merged
   weight W0 + c U Vᵀ to BF16, quantizing the change with W0 at 8 bits, while PEFT's branch computes it apart from W0.
6. No train mode. Bolmo's fits ran in `train()` because its kernel needs it; OLMo-2 has no dropout, and the job stays in `eval()`.

## Evaluation

- (i) join_1's 340 dev items (ids in the order of `join_1/out/decodes.jsonl`), paired with join_1's stored per-item results for O alone
  (its "O" condition, the step path; equal to its `token_decode` "O_plain" item by item, recorded), the all-heads join and O + P0:
  accuracy per task and the two means (five word tasks; 12 tasks) with 95% intervals, the LoRA's mean beside the all-heads join's
  with the interval of their paired difference (`side_by_side`), and fixed and broken counts of the LoRA against the all-heads join.
- (ii) All 1,200 dev items, per task and the two means with intervals. The 340 are read from these decodes.
- Every number in (i) and (ii) twice (the stem rule below): on all items, and with the items whose word has a stem overlap with a fit
  row left out (on the bank 11 of the 340 and 56 of the 1,200).
- One right and one wrong decode banked per run (`samples`: prompt, gold, generated). No verdict words are printed.
- Dev is read for the leak checks (d3, d5) and for evaluation only. No `check_r*` file is read.
- Each table carries the training conditions (`conditions`, the sentence at the top of this file); each run's `results` carries
  `headline_rule` and whether it is the headline run.

## The leak check by word or sentence (review C2), and what it finds on the bank

d5 runs on CPU before O loads. A question's word or sentence is the text between its (2k + 1)-th and its last double quote, k the
template's single quoted operands (spell and spell_inverse 0; contains and delete 1; add, substitute and swap 2), padding spaces
stripped, spell_inverse's letters joined (`unit_of`); d5a requires this to give every dev item's `word_or_sentence`. Then no fit row's
word or sentence may equal a dev item's exactly. Overlaps for a single word by stem (`bytegraft_probe.stem`, the rule
bytegraft_join's published sample uses) are listed. join_1's 340 are dev items, so they are inside the comparison. The counts compared,
one D_c and one dev question per task, and every overlap (`unit_overlaps.jsonl`) are saved.

**The rule (decided 2026-11-11 by the coordinator, printed as `stem_rule` in each run's results and the summary):** an exact overlap of
word or sentence between a fit row and a dev item stops the job; an overlap by stem does not stop it: each is listed with both words
(`stem_overlaps`), and every evaluation number is reported twice, on all items (`all_items`) and with the evaluation items whose word has
a stem overlap left out (`stem_overlap_items_left_out`, with `left_out` counts). Reason: these are different words that share a stem,
the fit set is the one P0 saw, and dropping rows would break the mirror of phase 1.

Run offline on 2026-11-11 with the job's own `unit_overlap` on the bank's files (D_c streamed from S3, not stored): d5a passes on all
1,200 dev items and the parser reads all 70,473 fit rows. Compared: 70,473 fit rows (66,580 distinct words or sentences, 49,619 single
words) against 200 dev units (99 single-word stems) and join_1's 152 units. **Exact overlaps: 0. Overlaps by stem: 13 fit rows, all
single words of character tasks, on 8 dev words; 10 of the 13 rows are on words of join_1's items.** Under the rule the job does not
stop (rerun offline with the final code: d5a and d5 pass). The second reading leaves out the dev items on those 8 words: **11 of
join_1's 340 items and 56 of the 1,200 dev items** (each of the 8 words is the unit of 7 dev items, one per character task). The 13 (fit
row, its word, the shared stem, the dev word; * on a word of join_1's items):

| fit row | fit word | stem | dev word |
|---|---|---|---|
| contains_char_17190 | logger | log | loggings |
| contains_char_5411 | logging | log | loggings |
| contains_char_37757 | moped | mop | mopper * |
| spell_148293 | moping | mop | mopper * |
| spell_inverse_139367 | mope | mop | mopper * |
| contains_char_9564 | visions | vision | visioner * |
| spell_787 | vision | vision | visioner * |
| del_char_35575 | plunder | plund | plunders * |
| ins_char_105804 | boger | bog | bogging * |
| spell_inverse_42539 | bogged | bog | bogging * |
| ins_char_67866 | parched | parch | parch * |
| swap_char_93206 | yarder | yard | yarding * |
| spell_inverse_17808 | dotted | dot | doted |

The stem rule is crude on purpose (it can only put more words on one side): moped and mopper, boger and bogging share a stem by it
without sharing a word.

## Known answers (each a stop that saves and exits non-zero) and their registered failing inputs

| gate | registered failing input (dry run) |
|---|---|
| d1 one fit-log line per fit, 40 ids per step, D_c ids then D_o ids | a D_o id among a step's D_c ids |
| d2 phase 1's padded bytes reach each cap at the logged step | a cap doubled |
| d3 no fit row is an evaluation item, by id or by question | a dev item's id as a D_c row, and a D_c row asking a dev item's question (job run) |
| d4 every join_1 item is a dev item with O, O_plain, all and O + P0 records | one item's all-heads record removed (job run) |
| d5a the unit parser gives every dev item's word or sentence | a dev item whose word_or_sentence is not its question's |
| d5 no fit row's word or sentence is a dev item's exactly | a fit row on a dev word under another question (job run); and, not a failing input, a fit row sharing only a stem with a dev word: the job finishes, lists it with both words and leaves the one dev item on that word out of the second reading (job run) |
| 1 with U = 0 the hooked O reproduces O's stored rows on 20 published items | a stored row altered (job run) |
| 2 O alone reproduces join_1's stored O-alone texts on 20 of its items | a stored text altered (job run) |
| 3 trained numbers = the mirrored run's N = Σ(m + n) | a mirrored N one more (job run) |
| 4 after 20 steps the loss on the first fit batch is below its start | rate 0 (job run: the loss equals its start) |
| 5 merged weights = W0 + (α/r) U Vᵀ in float64, relative error < 1e-6 < the error a merge without α/r would show | the patch applied as U Vᵀ without α/r |
| 6 merged model's answer logits = hooked model's within 1e-3 of the trained change (the largest logit change from O), which must exceed 1e-3 (relative since 2026-11-11: on the fake an exact merge gave 2.9e-3 on a change of 53, review N4) | each term hooked onto another tensor of the same shape |

## Tests (`bytegraft_dryrun_olora.py`, 27 checks: units 14, job runs 13; BYTEGRAFT_DRYRUN_OLORA_OK on 2026-11-11)

`PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_olora --out <dir>` (a venv with torch, pandas, pyarrow and safetensors).

Fake O: heads_1's `HeadsToken` (byte tokens, 112 2-D body weights, 6,016 trained numbers); no head writes the KEY coordinate, so O never
writes 'Q'; one rank-1 term on one o_proj makes it. Planted task: D_c rows `Question: Say the letter for fit case <w>.\nAnswer: "Q`,
held-out dev items `Say the letter for case <c>. Answer: "` with gold 'Q'. The mirrored run's fit log is written by phase 1's own data
path (`phase1_log`: `cute_style_row`, `ordinary_row`, the seeded orders, `next_rows`, `step_bytes`, the byte stop). The fake needs a peak
rate of 0.3, since phase 1's schedule reaches 3% of its peak by step 20. Unit checks: the cut against `cute_style_row`; the two question
parsers; the start against `bytegraft_lib.lora_start` tensor by tensor; the hook against W0 + c U Vᵀ in float64; the stored factors; gates
5 and 6 with their failing inputs; d1 and d2 with theirs; the counts; the tables against join_1's own. Job runs: the main run (every gate
passes; O alone 0 and the LoRA 1.0 on join_1's items and on every held-out dev item; train rows and factors saved in the loop; the saved
factors applied to a fresh O decode 'Q'), then one run per registered failing input above.

## What a fake cannot show, and the first-run check for each

1. That the hooks sit on OLMo-2's real projections. Gate 1 shows the hooks change nothing at U = 0; gate 6 on the real O shows the
   trained terms act where the merge writes them. Read `lr3e-4.after_training.forward`: merged_vs_hooked against trained_vs_O (the gate
   needs the first below 1e-3 of the second; two computation orders on these models differed by up to 2.2e-4 on single log-odds in
   tails_1 and tails_2), and median_gap.
2. The real formats. Read `items`: `same_question` and `same_id` empty, `fit_rows_unique` 70,473; `data.budget`: steps 1,385, 832,
   831, each `stops_at_logged_step` true. Checked before the build: the job's parsers read all 1,200 dev questions (1,200 distinct) and
   the 4,166 sampled D_c rows (none asks a dev question; the cut equals `cute_style_row`'s on all of them).
3. Token counts and speed. Read `plan.counts.total.token_model` and `lr3e-4.loss_check.seconds_per_step` with its
   `projected_training_minutes`. If the projection is above 15 minutes per rate, the job runs over the 40-minute aim.
4. The loss on real data. Read `lr3e-4.loss_check.start` and `after_20_steps`: the start is 0.5 × O's cross entropy on 32 D_c answers.
5. The table code on real rows. Read `lr3e-4.results.join_items.accuracy.all`: "all" must read 0.390 (0.346 to 0.433), "O+P0" 0.296
   (0.260 to 0.333), "O" 0.192, as in JOURNAL `join_1`; the word means 0.595 (0.525 to 0.66), 0.540 (0.48 to 0.605), 0.220.
6. The merge on 1.5 GB of weights. Read `after_training.merge`: relative_error near 3e-8 (fp32 rounding), without_alpha_error far above
   1e-6.

## Sizing (assumed, to be replaced by the first run's numbers)

- Steps: 3,048 per rate (1,385 + 832 + 831), 32 rows each: 97,536 D_c rows, 70,473 of them distinct (counted from the banked
  `fit_log.jsonl`).
- Bytes: a D_c row is 87.0 bytes on average and its answer 17.7 (a sample of 4,166 rows read at 14 offsets of `d_c.jsonl`); the
  longest of 32 random rows averages 167 bytes. 97,536 rows are about 8.5M bytes.
- Tokens: assumed 3 bytes per token on average (spelled letters and random strings run near 2, sentences near 4): about 30 tokens per
  row with BOS and 45 in a batch's longest row, so about 2.9M real tokens and 4.4M padded positions per rate.
- Training: about 7.4e12 FLOPs per step (4 × 1.28e9 × 1,440 positions: frozen weights, no weight gradients, logits on every
  position); assumed 0.2 s per step at about 40 TFLOPS in fp32 on the L40S, hooks included: 10.2 minutes per rate.
- Decoding: 1,200 items × about 12 steps × 0.02 s (join_1's measured `token_decode` step): about 5 minutes per rate.
- Setup: weights sync, D_c (378 MB) read and checked, 70,473 rows tokenized, 40 known-answer decodes: about 4 minutes.
- Total: about 34 minutes, 0.57 GPU-hours on one g6e.2xlarge; one job, two runs (one per rate).

## Launch (checked with `BG_DRY=1` on 2026-11-11 for `olora_2`; nothing launched by this worktree; the prefix is empty)

`olora_1` (launched from a2defeb40) stopped with exit 1 before any model loaded, about 8 instance-minutes: the job's `jsonl` split the
bank's `d_o.jsonl` with `str.splitlines()`, which also splits on U+2028, U+0085 and other characters that ordinary text leaves raw
inside its JSON strings (`JSONDecodeError: Unterminated string`). Fixed: `jsonl` splits on "\n" alone through
`bytegraft_items.jsonl_lines`, the splitter written for the same failure on 2026-11-09; the dry run's own readers use it too; registered
input: a row holding U+2028, U+0085 and a form feed reads as one row (unit check), and the fake bank's `d_o.jsonl` holds such a row raw
(job runs). Read offline with the fixed reader (S3 text only, sha256 equal to the manifest): `d_o.jsonl` 20,000 rows (20,000 newlines and
distinct ids; 4 rows hold U+2028, U+2029 or U+0085; the old reader fails on it), `d_c.jsonl` 2,849,928 rows (as many newlines and
distinct ids; none holds those characters).

Under the stem rule of 2026-11-11 the job does not stop at d5 on the real bank (0 exact overlaps; 13 by stem, listed).

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_olora --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/olora/olora_2 --args " --out /work/out --bank s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1 --mirrored s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out --join s3://pg-lineage-769063704696/results/bytegraft/join/join_1/out/decodes.jsonl --stored-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --rates 3e-4,1e-4 --headline 3e-4"`

Outputs under `out/`: `metrics.json` (steps `data`, `items`, `plan`, `known_answers`, then per rate `lr<rate>.loss_check`,
`.train`, `.after_training`, `.decode`, `.results`, and `summary`), and per rate `lr<rate>/train.jsonl` (one row per step),
`lr<rate>/factors/` (patch.json and patch.safetensors in phase 1's format, rewritten every 100 steps and at each fit's end) and
`lr<rate>/decodes.jsonl` (one row per dev item, flushed per item).
