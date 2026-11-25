# bench_q3: `q_token_rows` (O's prompt rows written into F)

O's residual-stream rows at point 3 did not raise F on the questions. On the 300 test questions F with O's rows reads 0.390 and F
alone 0.400 (paired difference −0.010, interval −0.043 to 0.023). On CUTE the score fell from 0.5375 to 0.333 (−0.204, −0.258 to
−0.150). The one sentence printed was "CUTE falls".

- Script: `studies/bytegraft/bench/q_token_rows.py` (commit `237da289f`); `--selftest` runs the weight-free checks.
- Session: `s3://pg-lineage-769063704696/results/bytegraft/bench/bench_3`. Server `bytegraft_bench` at `c55069b3b`; start-up known
  answers a to g passed. Instance `i-08036415cf07cb6e9` (g6e.2xlarge), 07:52:56Z to 08:32:29Z. 20 requests, 1,260 server s.
- Data: `q_token_rows.json` holds every per-item text and flag, the row map, the fit table, the readings, two samples and the request
  ids. A copy is at `<session>/q3/q_token_rows.json`. O alone comes from `pair_1`'s stored condition `O`.

## Known answers (all passed)

| | check | result |
|---|---|---|
| a | F alone through the bench against `pair_1`'s stored F records (400 questions: answer text, closed and normalized flags, stored text a prefix of ours; 240 CUTE: text and strict flag) | 0 of 640 differ; 0.3825 and 0.5375 |
| b | F's own rows captured, then written back at the same rows at input, 3 and 7 together | 0 of 48 texts changed (20,853 row writes) |
| c | every written row has the same byte span in the donor's rows and in the parse of the host decode that wrote it | asserted on every decode |

Row map (BOS left out): written rows are 0.950 of F's question prompt rows (minimum 0.878) and 0.918 of O's. On CUTE they are 0.951
(minimum 0.872). F's last prompt row ends at the last prompt byte and is matched on every item. S's rows match 0.984 of F's rows. In
the derangement, 0.971 of the rows are written, and the last row has a donor row on 149 of 300 items.

Before each edited decode, a one-byte decode runs with the same prefill writes, to check that F's boundary at the last prompt byte
holds. That boundary never moved under O's rows or S's rows. Under the derangement it moved on 3 items, so the last row was not
written there (146 of 149).

## Fit (100 questions; F alone 0.33, O alone 0.45)

| point | meaning | accuracy |
|---|---|---|
| input | the stream entering body layer 0 (F: pooled patch embedding after out_projection; O: token embedding) | 0.34 |
| **3** | body layer 3's output, after 4 of 16 layers (the stage-1 agreement point) | **0.36** (chosen) |
| 7 | body layer 7's output, after 8 of 16 layers | 0.34 |

## Test (point 3)

| condition | 300 test questions (normalized EM) | 240 CUTE (strict) |
|---|---|---|
| F alone | 0.400 [0.347, 0.453] | 0.5375 [0.475, 0.600] |
| F with O's rows | 0.390 [0.337, 0.443] | 0.333 [0.275, 0.396] |
| F with O's rows from another question (derangement) | 0.040 [0.020, 0.063] | |
| F with S's rows | 0.360 [0.310, 0.413] | |
| O alone (pair_1) | 0.460 [0.403, 0.517] | 0.183 [0.137, 0.238] |

- R1, questions, F with O's rows minus F alone: −0.010 [−0.043, 0.023]. Fixed 12, broke 15. O alone minus F alone: +0.060. Not printed.
- R2, CUTE, F with O's rows minus F alone: −0.204 [−0.258, −0.150]. Gained 3, lost 52. Printed "CUTE falls"; "CUTE is kept" not printed.
- R3, two-set mean, F with O's rows minus F alone: −0.107 [−0.140, −0.075]. Not printed. The two-set means are F 0.469, F with O's
  rows 0.362, O 0.322.
- Controls minus F alone: derangement −0.360 [−0.413, −0.307]; S's rows −0.040 [−0.083, 0.003].
- CUTE by task (F alone → F with O's rows, right of 20): ins_word 15 → 3, swap_word 11 → 1, del_word 15 → 6, sub_word 18 → 10,
  contains_word 20 → 17, spell 14 → 12, del_char 4 → 1, sub_char 3 → 0, ins_char 2 → 0, swap_char 1 → 1, contains_char 10 → 11,
  spell_inverse 16 → 18.

Samples (full prompts in the JSON):
- Fixed, `jeopardy:00833`, gold "circadian rhythms". F alone wrote "circadian". F with O's rows, S's rows and O alone each wrote
  "circadian rhythms". The derangement wrote `Answer: "Emily"`.
- Broke, `jeopardy:01301`, gold "James Cook". F alone and O alone each wrote "James Cook". F with O's rows and S's rows each wrote
  "Captain Cook".

## Notes

- Seconds per full F decode: 0.50 on questions (48 bytes), 0.25 on CUTE.
- A question decodes 48 bytes and is scored on the text before the first quote. Some decodes end on the end-of-text class right after
  the quote: 39 of 300 in the main test run and 73 of 100 at point 7 in the fit [corrected 2026-11-11, AUDIT b §8.9]. One decode at point 7 ended before any quote and is
  scored unclosed.
- Derangement rows: each host row gets the other question's O row with the same index from the start. Only indices that exist in the
  other prompt are written.
