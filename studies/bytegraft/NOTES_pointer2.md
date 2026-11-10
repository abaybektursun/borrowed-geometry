# pointer_2: notes for a reviewer (2026-11-10, before any GPU run)

Job `infra/aws_pg/jobs/bytegraft_pointer2.py` (cited as `p2:`); pointer_1's job `bytegraft_pointer.py` (`p1:`), imported and not
changed; item rules `infra/pg/bytegraft_items.py` (`items:`); Bolmo `modeling_bolmo.py` (md5 d09585a7), O `modeling_olmo2.py` of
transformers 4.57.3 (md5 d7bb61b3). Tests `bytegraft_dryrun_pointer2.py`, 65 checks, `BYTEGRAFT_DRYRUN_POINTER2_OK` (29 s on the laptop).

## The step's three lines
1. Conventional version: train a probe or a rotation (DAS) for the variable.
2. Doing it: no. Directions come from differences of rows, no training.
3. Intention: one vector that makes a model edit the word at whichever row it is added to, shared by a byte model and a token model;
   that is the address a connector opens on. The answer that would surprise: it holds across the three tasks and from F into O + P0;
   then every word-level connector uses this one address. If no direction does it, the condition must be read from the full row or
   from the operand match itself.

## Definitions, each with what it rests on
- **Pairs, rows, writes: pointer_1's, unchanged.** Pairs `p1:118` (`build_pairs`); the job stops unless they equal pointer_1's stored
  `pairs.json`, prompts included (`p2:93` `same_pairs`, called before any model loads). Row spans: Bolmo `p1:171` (a row is a patch;
  its body input is the encoder state at the patch's last byte, `modeling_bolmo.py:663-695, 761-767`), O `p1:182` (a row is a token,
  `modeling_olmo2.py:350`). Alignment of the two prompts' rows `p1:203` (`sites`). Writes only on the prompt's body calls, `p1:242`
  (`Interchange`; the replacement `p1:269` is x + ((target − x) Bᵀ) B); points: "l" is the output of body layer l (`modeling_bolmo.py:
  974-976, 1115-1124`, `modeling_olmo2.py:323-325, 376-385`). Plain decodes of every prompt and the kept pairs: `p1:486` (`filter`).
- **Halves by sentence.** `p2:79` (`split`): 92 distinct sentences under pointer_1's 360 pairs (48 sit in two tasks, 20 in three), 46
  fit and 46 test. pointer_1 split items per task (`p1:160`), which would put one sentence in the fit half of one task and the test half
  of another. `p2:86` (`disjoint`) stops the job when a direction's fit pairs and the pairs it is read on share a sentence; called for
  every direction in C (`p2:447`) and X (`p2:503`).
- **Third word.** `p2:99`: seeded per dev item among the sentence's alphabetic Moses tokens (`items:235`) that occur once as a token and
  once as a whole word, not the first or last such token, not w1, w2 or the item's new word. 6 of 360 pairs have none. A pair is used
  only when the third word's rows touch none of the operand's, w1's, w2's or the last row (`p2:277`).
- **The word's row.** `p2:119` (`rows_of`): "last", the row holding the word's last byte; "all", every row overlapping the word,
  averaged. pointer_1's word sites always wrote every row of the word (`p1:216`), so its runs cannot tell which row matters; the job
  keeps both and chooses on the fit half (`p2:425`: MOVE at k = 1 on the B pairs, the higher moved share, ties to "last"). Every C
  write checks from the text that its rows are the intended word's (`p2:125` `check_rows`).
- **Direction.** `p2:307` and `p2:203`: per fit sentence (one pair per dev item), w1's row(s) in the base prompt (operand) minus in the
  source (not operand), and w2's in the source minus in the base; each difference is checked to be between rows of the same text
  (`p2:136` `same_text`). d = mean, u = d/|d|; "set" and "clear" = the mean of on·u and off·u. k > 1: the top k right singular vectors
  of the differences, uncentered as pointer_1's part 2 (`p1:584`), with mean coordinates of on and off; a k above the count of fit
  differences is not run. Per task and pooled; fitted at any of the four points from the stored rows, no decode.
- **Writes.** `p2:229` (`writes`), through `Interchange`: SET puts the coordinate at "set" at the third word's row(s), CLEAR at "clear"
  at w1's, MOVE both, x' = x + (t − x·u) u (in the subspace for k > 1). Controls, MOVE at k = 1 only: (a) a seeded random unit
  direction r per model and task, each row moved by (t − x·u) r with x the base's row at p*; (b) the words control: the normalized
  mean, over the same fit sentences and with the same count, of (a candidate word's row where it is not the operand) minus (the third
  word's row in the same prompt), moved the same way. The two directions of one sentence give opposite differences between different
  words, so a control built from "base w1 minus source w2" over both directions is exactly zero; this one is not.
- **Outcomes.** `p2:154` (`outcome_strings`), `p2:144` (`edited`): the task's rule `word_label` (`items:262`) applied to w1 (stay =
  the base's gold, asserted), to the third word (moved), to both in turn (both), to none (no_edit = the sentence as given). On
  pointer_1's 354 pairs with a third word, applying the rule twice equals the token-level edit of both words in every case, and the
  four strings are distinct (asserted). `p2:162` (`classify`): the string the generated bytes start with, the longest when one is a
  prefix of another, else other. C decodes run to the longest of the four strings (on average 1.10 times pointer_1's decode length).
- **A.** `p2:373`. A1: on the B pairs, the base's own rows written back at every row of w1, w2 and the third word at points 5, 7, 9,
  11; stay ≥ 0.95 and at least --min-pairs pairs. A2: each of pointer_1's part-1 pairs (24 per model, `runs.jsonl` part1, sites w1
  and w2, point 9), the same swap and decode length (`p1:430`); the generated text must equal the stored text; a pair this job does
  not keep counts as differing; pass when differing pairs × 24 ≤ pairs. A failure stops that model; everything is saved; exit non-zero.
- **B.** `p2:410`: w1's and w2's rows from the other prompt together, pointer_1's outcome (`p1:316`); p* = highest follow share, ties to
  the lower point.
- **X.** `p2:503`: the donor's u, set and clear, fitted on the donor's fit half at the host's p* and row variant, written in the host
  at the host's rows; a host test pair is used when the host's written rows have byte spans the donor's parse of the same prompt also
  has (no donor vector is written, so this is the row-span condition of pointer_1's part 3 applied to the written rows); beside the
  host's own MOVE at k = 1 on the same pairs.
- **Reading.** `p2:189` (`verdict`), frozen as briefed, on the test half, intervals by a bootstrap over sentence texts (`p2:168`): "a
  direction sets the address" (MOVE k 1 moved ≥ 0.50, both controls ≤ 0.10), "partly" (0.20 to 0.50), "no" (< 0.20), "a small
  subspace" (k 1 says no, the largest k ≥ 0.50), "too few" (< 10 pairs). Added, the case the brief leaves open: MOVE ≥ 0.50 with a
  control above 0.10 reads "controls move too". "partly" and "a small subspace" carry no control condition in the brief; the control
  shares are printed beside them.
- **Outputs.** `metrics.json` (steps `pairs`, `models`, `filter_*`, `plan`, `A_*`, `B_*`, `variant_*`, `fit_*`, `C_*`, `X_*`,
  `progress` written after every pair, `summary`); `runs.jsonl`, one row per decode with its generated text, plain decodes included;
  `pairs.json` (pairs, halves, third words, outcome strings); `directions.pt` (u, set, clear, both controls per model and task).

## What the fakes show and what they cannot
The fakes (`P2Bolmo`, `P2Token`) write one coordinate, the state, at each word's last row from body layer 6 on (1 where the word is the
operand), and edit every word whose state is set. They show: MOVE at k = 1 moves the edit and both controls do not; SET edits both,
CLEAR none; B follows from point 7 and p* is 7; each task's d and F's d work everywhere in shared coordinates; F's d in a rotated O moves
nothing while O's own d moves every pair; an F that ignores the rows reads "no"; the plan's counts equal the decodes run. Registered
failing inputs, each shown to fail: rows of different words in a difference (raises; its direction moves nothing), the coordinate set on
another row (raises; at the first row of a split word the base's answer stays), fit and test sharing a sentence (raises), pairs that
differ from pointer_1's (raises), rows that change from run to run (A1 fails), one altered stored text (A2 fails), every verdict branch.

| A fake cannot show | First-run check that covers it |
|---|---|
| Bolmo's byte path (the encoder's byte states and the decoder's direct input carry the base's operand around the body rows) | B per model: the full two-word swap is the most a word-row write does; read F and S + P0 beside O + P0, which has no byte path |
| that a trial's row at p* equals the stored base row (the controls' shift and pointer_1's swaps use stored rows) | A1 and A2, before any C read |
| which row of a real word holds the state | `variant_<model>` on the fit half |
| whether real "set" and "clear" are separated against their spread | `fit_<model>`: set, clear, sd_on, sd_off, energy of k directions, cosine of u with the words control and across tasks |
| the random control's size in 2048 dimensions (about 1/√2048 of u against 1/4 in the fakes) | the words control is the structured one; both are printed |
| third words, span matches and kept pairs on real parses | `plan` (pairs per part), `X_*.unmatched_spans` |
| pointer_1's pairs on the real dev file | `same_pairs`, before the models load |
| decode rates | `plan.minutes_measured` after the filter |
| a real model writing a near-miss of a string (other spacing) | every decode's text is in `runs.jsonl` |

## Launch (not run; checked with `BG_DRY=1`, exit 0, the arguments name no repo file)
`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_pointer2 --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/pointer/pointer_2 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ --p1 s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out"`

The weight names are pointer_1's; they are not in `infra/pg/matrix_repo_facts.json`, which lists the earlier program's models.

## Cost (assumed; `plan` records the measured figure)
Expected kept pairs from pointer_1's `filter_*` counts per task and this split; per model, B pairs 24 (8 per task), test pairs F 36,
S + P0 35, O + P0 36. Decodes per model: plain decodes 360, A1 24, A2 48, B 96, row variant 48, C 11 per test pair (k 1: SET, CLEAR,
MOVE, two controls; k 16: SET, CLEAR, MOVE; pooled MOVE; two other tasks' MOVE), X 1 per host test pair: F 1,008, S + P0 996, O + P0
1,008. At 0.46 s (Bolmo) and 0.17 s (O): 18.2 GPU-minutes, about 18.8 with C's longer decodes. With k = 4 it is 20.2, so k = 4 is cut
(`--ks 1,4,16` restores it). The plain decodes are 6.5 of those minutes. S + P0 keeps 20 del_word pairs in pointer_1, so its del_word
test cell will hold about 10 pairs and may read "too few"; its pooled cell holds about 35.
