# BYTEGRAFT instruments, checked against known answers (2026-11-08)

Inputs: `s3://pg-lineage-769063704696/results/bytegraft/look2/1/twin/out/` (`metrics.json`, `twin_{S,F}_decode.parquet`,
`twin_{S,F}_tf_{same,next}.parquet`). C is the prompt length with BOS, so row C-1 is the last prompt byte and predicts the first
answer byte. Line numbers are those of `infra/pg/bytegraft_score.py` at `3ec08340b`. "Decode-correct" means `decode` got the item
right, so the teacher-forced input equals `decode`'s own output.

## 1. Cause of the zero

Samples are present: the parquet rows above (1,200 per file: prompt, gold, generated, stop, boundaries, gold_prob, gold_rank) and
`metrics.json` `steps.twin_<state>.<same|next>.samples` (5 items each where the scorers disagree). The cause is in the parse:
- Line 451, `mask[0, C - 1] = False`, together with line 456, which reads rows from C-1 only, and line 459, which writes bits from
  position `C - 1 + shift`. Under "next" (shift 1), z_{C-1} stays False at every pass. `decode` has a boundary at C-1 on 1,200 of
  1,200 items, on both S and F. The teacher-forced scorer under "next" has one there on 0 of 1,200.
- Rows from C-1 up to the first later boundary then read the body output of the patch before the prompt's last patch (` "`).
  Gold rank 1 at answer position 0 (row C-1), decode-correct items: 0/286 (S) and 0/652 (F), under both conventions. On stable
  "next" items, decode-correct only: gold rank 1 on rows before that first boundary 33/241 (S), 2/579 (F); on rows from it on
  679/860 (S), 7446/7976 (F). `correct` needs every position, so C = 0.
- "same" (shift 0) writes row t's bit at z_t, so row C-1's bit lands on its own input. `head_parse` puts row C-1+j's bit at C+j
  (lines 136-139). `joint` targets z_{t+1} for row t (line 296). So "same" is one position early. Measured at answer positions past
  the stale rows (stable decode-correct items): the "next" bit equals decode's bit at the same position on 695/705 (S) and
  7451/7515 (F) positions, and decode's bit one position later on 396 and 4747. The "same" bit equals decode's bit one position
  later on 11/11 positions (S, 8 stable items) and at the same position on 2/11.
- Under "same", the final forward also had z_{C-1} False. The first answer output is the same under both conventions on 1200/1200
  items (S and F). Row C-1's gold_prob and gen_prob are bit-equal between the conventions on 1169/1200 (S) and 1134/1200 (F).
  `tf_unstable` under "same" is 1186 (S) and 1197 (F). Each of those runs ended at the 3-pass limit.
- First answer output, both conventions: `"` on 727 (S) and 657 (F) items; eos on 447 (F) items. This is the source of the stop
  counts: `twin_F.same.C_tf.stops` = {eos 561, L 639}; `twin_F.next` = {eos 451, L 749}; `twin_S.same` = {L 1197, eos 3}.
- Two more faults. Line 463 took the argmax of the folded probabilities, whereas `generate` folds the argmax over all 520
  classes. In the saved `decode` rows the two picks differ on 5 decode-correct items and at the first error of 9 decode-wrong
  items on S (5 and 10 on F): up to 14 of 1,200 S items, against the 6 that 99.5% agreement allows. Line 461 replaced the mask
  after the last forward, so on items that did not converge the saved boundaries were not the parse behind the logits.

## 2. Why the dry run passed

`test_decode_tf` checked the row fields, a pass count from 1 to 3, the convention string, boundary positions in range, that
`correct == (generated == gold and stop == "L")`, an eos-only head, determinism, and that an unknown convention raises. It never
compared `decode_tf`'s bytes with a known answer or with `decode`; its docstring left agreement to the real model. The
fake could not have shown the fault anyway. `FakeBolmo` adds `0.1 * mask` at the row itself (`bytegraft_dryrun_core.py:211`), so
no row reads a patch output. Its `generate` passes an all-False mask (`:235`), so it ignores boundaries. A first version of the
new fake, whose rows read a running mean at the last boundary, also let both old rules pass on 12 of 12 seeds; the committed
version reads the byte at the last boundary.

## 3. Fix

- `infra/pg/bytegraft_score.py`, `decode_tf`: z_{C-1} is the class that row C-2 prefers of the last prompt byte's two classes,
  as `generate`'s forced step decides it. Row C-1+j's argmax bit goes to C+j only; `bit_at="same"` raises. The byte is the folded
  argmax over all 520 classes. The loop stops before replacing the mask, so the saved boundaries are the parse behind the logits.
- `infra/aws_pg/jobs/bytegraft_dryrun_core.py` adds:
  - `ParseBolmo`, a fake whose forward and `generate` agree; row t reads the byte at the last boundary at or before t.
  - `Misparse`, which runs the old rules (`last_false`, `one_early`) as registered failing inputs.
  - `test_decode_tf_known` (8 checks). Its known item has decode's own output as gold, with a boundary at C-1. `decode_tf` must
    give `decode`'s bytes, parse and gold probabilities; both old rules must miss it; an item that needs more than 3 forwards saves
    `tf_stable` False and reads right with L+1. On the fake, 4 of 40 seeds need more than 3 passes, all 4 flagged; with L+1
    passes, 40 of 40 match `decode`.
  - `FakeBolmo.generate` keeps `self.classes`. `test_decode_tf` checks "next" and that "same" raises.
- `infra/aws_pg/jobs/bytegraft_look2.py`: the `--part twin` job runs "next" only; `--bit-at` defaults to "next". `out/twin_samples.jsonl`
  gets, inside the state loop, the first 3 items of each state: prompt tail, gold, both outputs and stops, `tf_passes`,
  `tf_stable`, both parses from C-1, both gold ranks. Agreement is in `metrics.json` `twin_<state>.next.agreement`,
  `tf_unstable`, `speedup`.
- Offline: look2 `--part twin` and `--part fits` with `--scorer tf` both end OK on the arms fake; the arms dry run passes 1,313 checks.

## 4. Core dry run

`PYTHONPATH=. <dryvenv>/bin/python -m infra.aws_pg.jobs.bytegraft_dryrun_core --out <scratchpad>/dry_core` printed `checks: 415`;
final line, verbatim: `BYTEGRAFT_DRYRUN_CORE_OK`

## 5. CUTE comparison

Ours: `metrics.json` `steps.twin_S.C_decode.tasks` and `steps.twin_F.C_decode.tasks`, 100 items per task.

| task | published S | ours S (`decode`) | published F | ours F (`decode`) |
|---|---|---|---|---|
| spell | not reported | 51.0 | not reported | 80.0 |
| spell_inverse | not reported | 69.0 | not reported | 86.0 |
| contains_char | not reported | 48.0 | not reported | 49.0 |
| contains_word | not reported | 68.0 | not reported | 96.0 |
| ins_char | not reported | 5.0 | not reported | 15.0 |
| ins_word | not reported | 7.0 | not reported | 69.0 |
| del_char | not reported | 13.0 | not reported | 25.0 |
| del_word | not reported | 11.0 | not reported | 72.0 |
| sub_char | not reported | 1.0 | not reported | 14.0 |
| sub_word | not reported | 12.0 | not reported | 92.0 |
| swap_char | not reported | 0.0 | not reported | 1.0 |
| swap_word | not reported | 1.0 | not reported | 53.0 |
| CUTE, one number | 26.2 (Nature ED Table 6); 28.8 (arXiv v2 Table 3) | C = 23.83 (12 tasks) | 57.2 (Nature ED Table 3); 60.0 (arXiv v2 Table 2) | C = 54.33 (12 tasks) |

Sources:
- Minixhofer et al., "Retrofitting language models to operate over bytes", Nature 658, 915-922 (online 2026-10-07),
  https://www.nature.com/articles/s41586-026-11111-4. Extended Data Table 3: Bolmo 1B 57.2, OLMo 2 1B 23.6. Extended Data Table 6
  ("Comparison of boundary predictors after Stage 1 training"), row "Learned boundary prediction, End, NC(F)": 26.2; the paper does
  not say this row is the released `allenai/Bolmo-1B-Stage1`. Extended Data Table 2: CUTE, ICL 4, "Greedy Cont.", Acc, # sub "-".
  The live page redirects to a cookie login; the tables were read from the page copy and table images saved 2026-11-05 under
  `.../a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/bolmo_research/nature/`.
- arXiv 2512.15586 v2, https://arxiv.org/html/2512.15586v2: Table 2 (Bolmo 1B 60.0, OLMo 2 1B 27.5); Table 3 (Learned, End,
  NC(F) 28.8); Table 6 (CUTE, 4 shots, Acc). https://huggingface.co/allenai/Bolmo-1B has no evaluation table. None of these
  breaks CUTE out by task.

Setup differences:
- Splits and items. Ours: 12 splits (orth and sem dropped), 100 rows per split sampled with seed 20261105 from `leukas/cute`
  @ 34e3d23 via `bank/smoke_7/season_1/published.jsonl`. Published: OLMES `cute`, which `RESEARCH_bolmo.md` Q3 reads as all 14
  splits and 14,000 rows. The paper states no item count.
- Averaging: our C is the mean of 12 task accuracies; published CUTE is one number over its splits.
- Prompt: ours is the OLMES `cute.py` transform of fork `b501f11`, 4 examples inside the prompt, BOS first. Nature: 4 shots.
  arXiv v2 used an earlier prompt format (`RESEARCH_bolmo.md`, citing the peer-review file).
- Scoring. Ours is `decode`: free-running greedy `generate`, batch 1, correct when the first L bytes equal gold. Published is
  "Greedy Cont." Acc. Per `RESEARCH_bolmo.md` Q3, that is OLMES `greedy_acc`: one teacher-forced forward on context, gold and a
  newline, with the predictor's mask, which reads one byte ahead. It counts as correct when the folded argmax equals every gold
  byte. The published batch size is not stated.
- Checkpoints: S is `allenai/Bolmo-1B-Stage1` @ `c5ac3c1b`, F is `allenai/Bolmo-1B` @ `452690a8`.
- Our own read on the same 12 tasks, 60 items each (`studies/bytegraft/results/look_1/metrics.json` `steps.L1.table`): `ffold`,
  the OLMES-style read, S 26.1, F 57.9; `decode` S 24.9, F 55.0.

## 6. Known-answer coverage

| instrument | test, or ABSENT | what it compares |
|---|---|---|
| `decode` | `test_decode_stops` (core) | `generated`, `correct`, `stop`, `first_error`, `gold_rank` against a scripted fake's known output; `test_head_patches`: a forced stop class gives C 0 with the known stop, the echo program gives 0 |
| `decode_tf` | `test_decode_tf_known` (core, new) | bytes, parse and gold_prob against `decode` on an item whose gold is decode's own output; two old rules must miss; `tf_stable` flags non-convergence |
| layer map (`layer_map`) | ABSENT | round1 stage A runs it on the arms fake; no check reads its output |
| five-part swap map | `round1` (arms), "the fake's skill sits in body and decoder" | `parts`: body > 0, decoder > 0, encoder = 0 on a fake with its skill weights in body and decoder (sign and support only); `test_compose` (core), `test_fits` (arms): no part = S, all parts = F by hash |
| accuracy with one slice kept, `slice_support` | ABSENT | no test calls it |
| accuracy with one slice kept, `neuron_support` | `test_selectors` (arms), "one neuron is a row of gate and up and a column of down" | support indices against the hand-written indices of one neuron; F's values on the mask, S's off it |
| O reads (`graft_body`) | ABSENT | runs in round1 `o_reads` and look2 L8 on the fake; neither the grafted tensors nor the read is compared |
| neuron map (`bytegraft_neuronmap.py`) | ABSENT | runs in round1 stage A on the fake; `neurons_topk` is not checked |
| R1 defect (look2 `R1_defect`) | ABSENT | runs in the look2 offline run; the drop is compared to nothing |
| `with_override` | ABSENT | no dry run calls it |
| `dense_fit` | ABSENT | runs in round1 stage B (the `R1.fprime` entry is checked by name) and in the look2 fits offline run; no loss or value check |
| `compose_layers` | ABSENT | no test calls it; it runs only inside `layer_map` |
| scorer per-task `adjusted` | `test_totals` (core) | always-Yes gives 0, perfect gives 100, 90 and 70 give 60, the floor is 0, one class absent gives None; C is the mean over tasks |

## 7. Commit

The commit that adds this file.

## 8. Left undone

- The corrected scorer has not run on the real model (no GPU in this brief): its agreement, `tf_unstable` and speedup are unknown.
- Non-convergence at 3 passes on the real model is unmeasured. On the fake, 4 of 40 seeds need more than 3 passes.
- `infra/aws_pg/jobs/bytegraft_bank.py:70` (`--bit-at` default "same") and `studies/bytegraft/scripts/launch_look2.sh`
  (`BIT=${4:-same}`) are outside the files this brief allows me to edit. `decode_tf` now raises on "same", so a teacher-forced read
  through either one, without "next", stops at its first item.
- No source publishes per-task CUTE numbers for these checkpoints, so the per-task columns hold no published values.
- The harness dry run was not run (not required). Another agent's uncommitted edits in `bytegraft_dryrun_harness.py`,
  `bytegraft_editor.py` and `bytegraft_loop.py` were left untouched and are not in this commit.
