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

Kept as written at `948262231`. The current table is §9.2, which adds the checks of `f40a466e5` and `b217c9cd3`; every ABSENT row below has a check there.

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

## 9. Addendum, 2026-11-08: the review of the per-item instruments, and the checks added since

Inputs: `review_2026-11-08_instruments.md` (commit `bd24152a1`, an adversarial review of `948262231` and `f40a466e5`), the per-item
instruments and checks of `f40a466e5`, and the stage A code of `b217c9cd3`. No GPU has run any of this code. SPEC v2.7 writes the
outcome into the plan (`SPEC.md` §1.1, C40 to C46). In the SPEC, `direct_effect` is now called `attribution` (attribution patching,
Syed et al. 2023); the code and the check names below keep the identifier `direct_effect`.

### 9.1 The review's findings, with their status

"Fixed in `b217c9cd3`" means the change is committed and checked on a fake. "Stage A read" means only the real model settles it, and
stage A reads it. "Open" means not done at `b217c9cd3`. "Being fixed" means the code agent's work of 2026-11-08, not yet committed.

| finding | status |
|---|---|
| W1, the Y34 pair had opposite sign and unit | fixed in `b217c9cd3`: `ablate_effect` returns `logit_change` and `logprob_change` in float64; A18 reads Spearman(attribution, −`logit_change`); SPEC v2.7 §3.8 and Y34 define it |
| C1, R1's precision and recall read undone writes | open; SPEC v2.7 §8 (R1's row) asks for the standing commit's support, with the whole-file score beside it |
| C2, `direct_effect` offered with no recorded check | partly fixed in `b217c9cd3`: the TOOLS text lists it only when stage A offered it; the function still runs with no record (open) |
| C3, `patch` pairs host and donor calls by count | fixed in `b217c9cd3` by another rule than the review's: `patch` and `step` run the donor under the host's mask (`_Trail`); the deciding-row check counts `parse_differs_S_F` |
| C4, `read_share.any` credits `acts` | open: `NAMED_BY` still lacks `ablate_effect`, and `acts` still counts; SPEC v2.7 §4.3 sets the rule |
| C5, `summary` raises on a 0-d integer; calls through `bytegraft_lib.<fn>` go unrecorded | open |
| C6, reasons: no field for support neurons without a reason, rows matched by neuron only, edits outside the body MLPs invisible | open; SPEC v2.7 §4.3 asks for `unexplained` and `changed_outside_neurons` |
| C7, realized change mixes a parse change with a residual change | fixed in `b217c9cd3`: `realized_change` returns `parse_differs` and `items_same_parse`, with same-parse means; `step` returns `parse_differs`; the dose match uses the same-parse means |
| C8, a cell can edit S's cached state in place | open |
| U1, `_decide` against `generate`'s row C-1 on Bolmo | stage A read: the deciding-row check, first after the references, tolerance 1e-4, a mismatch stops the job (`b217c9cd3`) |
| U2, TF32 in the mLSTM kernels | stage A read: A18 in two child processes, default and `TRITON_F32_DEFAULT=ieee` (`b217c9cd3`) |
| U3, which 50 neurons; ties at zero | fixed in `b217c9cd3`, read in stage A: the top 25 by \|attribution\| and 25 uniform; logit change in float64; the count at or below the two-forward spread |
| U4, `_row`'s patch branch runs in no dry run | open: no fake runs its body on pooled rows; A3's 72-item GPU check is the first read of the row rule on Bolmo |
| U5, `decode_tf` counts unstable items in C | open; the teacher-forced scorer stays cancelled until a rerun of the agreement check |
| U6, no floor for the break rate | stage A read: the empty patch `R1.empty`, the first entry after S (`b217c9cd3`) |
| no number 1, `patch` leaves the inference cache prepared after a raise | fixed in `b217c9cd3`: `free_cache` in `patch`'s `finally` |
| no number 2, a scratch row without "layer" or "fn" stops the scorer | open |
| no number 3, `copy_effect` rereads S on every call | fixed in `b217c9cd3`: S's rows cached by (id, context, gold); three tensors written into S's model and restored, S's hash checked; A2 is 15,050 `decode` items |
| no number 4, the name `direct_effect` | SPEC v2.7 renames it `attribution` (C40); the code identifier is unchanged at `b217c9cd3` (open) |
| no number 5, `residual_change` in `bytegraft_bank.py` names no item set | open |

Two faults the stage A code agent found, not in the review:
- The editor's data folder never received the neuron map or the layer map. `build_mount` copies neither `neurons_topk/` nor
  `layer_map.json`, so `copy_effect.json`, the neuron map and the contexts `top_contexts` reads were missing. The fault is older than
  `b217c9cd3`, which added only `direct_effect.json` to `MOUNT_FILES`. Being fixed.
- Round 1 ran every read in one process: the round-1 job has no four-process scorer, so its 58,322 `decode` items take about 3.6 h of
  wall clock at 0.22 s per item, against 1.9 h with the four processes `SPEC.md` §16 assumes. Being fixed.

### 9.2 Known-answer coverage, updated

Each check runs in a dry run; "core" and "arms" name `bytegraft_dryrun_core.py` and `bytegraft_dryrun_arms.py`. Dry runs at
`b217c9cd3`: core 495 checks, harness 30 scenarios, arms 1,586 checks, all green.

| instrument | check (dry run), commit | known answer |
|---|---|---|
| `decode` | `test_decode_stops`, `test_head_patches` (core), `948262231` and earlier | as §6 |
| `decode_tf` | `test_decode_tf_known` (core), `948262231` | as §6 |
| scorer per-task `adjusted` | `test_totals` (core) | as §6 |
| five-part swap map | `round1` (arms), `test_compose`, `test_fits` | as §6 |
| `neuron_support` | `test_selectors` (arms) | as §6 |
| layer map | "each single-layer read is compose_layers of that layer, by hash", "... each last-k read ...", "single-layer gains sum to all layers' gain" (arms), `f40a466e5` | state hashes; on the fake, the sum of single-layer gains equals the last-16 gain, above 0 |
| `slice_support` | "gate rows / down columns of the named neurons, nothing else", "up rows equal gate rows' indices", unknown part raises (arms), `f40a466e5` | hand-written flat indices |
| O reads, `graft_body` | "every body tensor is F's by hash, every other tensor is O's", "the graft is the body swap by hash", 3 failing inputs (arms), `f40a466e5` | tensor sha256 |
| neuron map | "top ‖Δ(n)‖ holds exactly the planted neurons", failing input S against S (arms), `f40a466e5` | the planted set |
| R1 defect | "the planted down columns are zero", "nothing else moved" (arms), `f40a466e5` | zeros on 6 named columns; `torch.equal` elsewhere |
| `with_override` | "the override's tensors by hash"; missing tensor and wrong shape raise (arms), `f40a466e5` | the saved file's state root |
| `dense_fit` | "lowers the loss it minimizes on its own data"; failing input LR 0 leaves loss and state (arms), `f40a466e5` | CE on all D_c rows before and after |
| `compose_layers` | "no layer is S", "every layer is S with F's body", "one layer takes that layer's tensors from F" (arms), `f40a466e5` | hashes and tensor identity |
| `acts` | `test_item_instruments` (core, fake `SkillBolmo`, skill in neurons 5 and 40 of layer 9), `f40a466e5` | skill activations 6·silu(6) on F, 0 on S; decides = C-1; byte rows only (U4 open) |
| `patch` | `test_item_instruments`, `f40a466e5`; "with two predictor masks it runs, and all neurons equal the donor under the host's mask" (core), `b217c9cd3` | the skill pair F→S flips the item, gold probability after = F's; other neurons bit-equal; failing input: the donor's own mask |
| `ablate_effect` | `test_item_instruments`, `f40a466e5`; logit and log-probability changes, `b217c9cd3` | "before" = `decode`'s gold_prob[0] within 1e-5; skill pair drop below −0.5; 0 on S |
| `attribution` (`direct_effect`) | `test_item_instruments`, `f40a466e5`; "direct_effect against −logit_change, the A18 definition (review W1)" (core), `b217c9cd3` | skill neurons top 2 on F; Spearman ≥ 0.9 (0.998 against the negated probability change at `f40a466e5`); failing input, the unnegated change, reads below −0.9 |
| `step` | `test_item_instruments`, `f40a466e5`; F under S's mask, `b217c9cd3` | cosine above 1 − 1e-5 before layer 9; first_below = 9 |
| `copy_effect` | `test_item_instruments`, `f40a466e5`; S's rows cached, `b217c9cd3` | skill neurons gain 8 of 8, 4 random neurons gain 0; S's hash unchanged |
| `write_neuron` | `test_item_instruments`, `f40a466e5` | empty reason refused with no row and no change; slices read back; one log row |
| `realized_change` | `test_item_instruments`, `f40a466e5`; `parse_differs` and same-parse means, `b217c9cd3` | 0 at identity; 0 before layer 9 and above 1 from 9 on, on same-parse items |
| `sparse_sample` | `test_item_instruments`, `f40a466e5` | fraction 1.0 = F by hash on the core fake; drawn counts within 1% |
| entry fields (`break_rate`, `super_weights`, `neurons_of`, `reasons_for`, `record_calls`, `tool_use`, `reason_scores`) | `test_entry_fields` (core), `f40a466e5` | break rate 1 of 4 = 0.25; precision 2/3, recall 1/2; shares 0.5, 0.25, 0, 0.25 |
| `dose_match` (adoption A19) | "a linear change is matched, α above 1 allowed", "a change that cannot reach the target is recorded as not matched", a cubic curve (arms), `b217c9cd3` | α = 1.5 in 2 reads; not matched |
| empty patch `R1.empty` | "the empty patch, stage A's first entry after S ..." (arms), `b217c9cd3` | N 0, break_dev 0.0 |
| deciding-row check | matching rows, and "registered failing input, one stored gold probability 1e-3 off stops the job" (arms), `b217c9cd3` | 0 mismatches; RuntimeError with the id written |
| A1, one ulp | "with a zero perturbation no output changes", "one float32 ulp up ...", bf16 step (arms), `b217c9cd3` | 0 changed; `nextafter` on all 8 entries; bf16 bits +1 |
| A17, DARE sample | "fraction 1.0 is S with F's MLP tensors by hash" (arms), `b217c9cd3` | equal hash |
| A18 | as `attribution` above; both environments run in child processes | |
| A2, copy-effect map | "the planted table neurons rank first by copy effect and no other neuron gains an item" (arms), `b217c9cd3` | only table neurons gain; one ranks first |
| A3, `graft_hooks`, `graft_decode` | "every row equals S with F's body", "no row equals S", "the answer span carries the skill, the instruction span does not" (core), `b217c9cd3`; 72-item row check on the GPU | output bytes of the body swap, of S |
| A4, scaling fit | "the scaling fit on planted neurons lowers its loss and moves the multipliers from 1"; failing input lr 0 (arms), `b217c9cd3` | loss falls; lr 0 leaves every multiplier 1 and the state S |
| A5, `add_at` | "a zero direction equals S by output bytes"; positive control, coordinate 7 writes the skill byte (core), `b217c9cd3` | S's bytes; all items correct |
| A6, gate rows | "the planted neurons' activations are zero under the gate-row ablation and not on F" (arms; the same check runs on the GPU), `b217c9cd3` | max \|act\| 0.0 under the ablation, 11.1 on F |
| A13, `intersect` | "the intersection of identical lists is the list" (arms), `b217c9cd3` | the list |
| A16, layer line | "a Spearman across the layers from the layer map"; Spearman unit checks (arms), `b217c9cd3` | 1, −1, and 1 with ties |
| O1, O2 | `compose_layers` by hash; "the layer map holds opening O2's entries and the last-4 entry beside them" (arms), `b217c9cd3` | hash equality |
| reader runs R-A and R-B and the two control runs (`bytegraft_reader`, API, no GPU) | `bytegraft_dryrun_reader.py`, 133 checks (108 at the branch's head, 133 after the decisions of `6886a06cf`), fake SDK client, branch `research/bytegraft-reader` | on a fake editor's data folder with 4 chosen and 4 uniform neurons and fake stage A and stage B job `out/` folders: every input of each reading in the requests, labelled with where it came from, and a folder without any one of R-A's 11 rows or R-B's 6 raises; samples only for R1.S, R1.F, R1.empty, the swaps, the keep entries at S50 = 100,000 (at 1,000,000, the largest read, when `s50.S50` is `null`) and the slices, 16 `dev` rows, `boundaries` left out, the one `check`-set row dropped and counted (failing input: left in, the search for check words refuses it); a check word planted in an S.json context or in the job's LESSONS.md raises before any count or send; shuffled is a permutation with its fixed points recorded (failing input: a label given twice); mixed holds exactly 2 of 3 foreign contexts per neuron, sign and model (failing input: one put back reads 1); prompts identical outside the contexts (failing input: one byte changed); the validator accepts the canned DIAGNOSIS.md and rejects one without Openings, one with a check word, one with Openings empty, one out of order; manifest hashes equal the files of both sources (failing input: one byte appended to each); every request counted through count_tokens (10 for 8 neurons); an oversized `rows` array is dropped and named, an oversized record without one is refused with nothing sent |

Still without a check on a fake, by construction: `_decide` against Bolmo's cached `generate` (the deciding-row check reads it on the
real model), the row rule of `patch`, `step` and A3 on pooled rows (review U4; A3's GPU check reads it), and `attribution`'s gradient
through Bolmo's mLSTM decoder (A18 reads it).

Data folder filter (C47, after `2c9db5965`): `board.build_mount` drops each neuron-map context in the folder's `neurons_topk/S.json` and `F.json` that holds a drawn `check` word and turns each such word in a `.md` or `.txt` file into `[word]`, counts in the folder's `mount.json`, then runs the unchanged scan; known answer on the arms fake: a word planted in one S.json context drops that context alone (total 1, per neuron 1), one in DIAGNOSIS.md reads `[word]` (count 1), and one in swap_map.json raises.

## 10. Addendum, 2026-11-08: the stage A review's findings, with their status

Inputs: `review_2026-11-08_stage_a.md` (commit `53112e467`, an adversarial review of the stage A code at `b217c9cd3` and
`2c9db5965`), the code at `b8926b9b8`, and the fixes committed with this addendum. The coordinator decided two rules on 2026-11-08,
before any round-1 data: the deciding row (SPEC §3.8, C49) and the check on `attribution` (SPEC §3.8, C50). No GPU has run any of this
code. In the SPEC these findings are written "stage A review W1" and so on.

The fact the deciding row rests on, read offline from look2's stored rows (`results/bytegraft/look2/1/twin/out/twin_F_decode.parquet`):
in each of the 10 generation tasks all 100 golds begin with a space, and so do all 100 of F's `decode` outputs; in `contains_char` and
`contains_word` none do. 1,000 of 1,200 in all, on both counts. F's median probability of the space is 0.9949 to 1.0 per task, and of
the next gold byte 0.5436 (`swap_char`) to 0.9995 (`ins_word`). On all 1,000 spaced items `decode` put a boundary at the last prompt
byte and none at the space.

### 10.1 The findings, with their status

"Fixed" means changed in code and checked on a fake in this commit. "Open" means not done; "GPU" means only the real model settles it.

| finding | status |
|---|---|
| W1, the deciding row predicted the gold's leading space | fixed by C49: `_deciding` and `_decide` read a spaced gold on the prompt plus the space, on `generate`'s parse (the forced step's class at C-1, the row before's preference at the space); `acts`, `patch`, `ablate_effect`, `attribution`, `step`, `realized_change` and the deciding-row check use that row, and their records carry `deciding_offset` and `deciding_gold_byte`. (a) KL and residual change are read at that row. (b) The copy-effect screen ranks the deciding byte's logit. (c) A18's items come from the ten generation tasks. (d) The deciding-row check compares `gold_prob[j]` at the deciding offset, with the stored boundaries from C-1 on and the byte at j; items whose stored output does not begin with the space are counted in `no_stored_position` and not compared |
| C1, A18 did not implement the rule of `6fa43cfdb` | fixed by C50: every neuron of the layer ablated, Spearman over those above the two-forward spread, 200 to decide, up to three items, else "not decidable at this size" with the counts as the lesson line. The review's other point stands as recorded: two identical forwards in one process may differ by exactly 0, so "above the spread" may mean "not exactly 0"; the rule keeps that spread, and its value and the count above it are in the record |
| C2, 0.7 could not fail an attribution that ranks nothing inside the top 25 | fixed by C50: no top-25-plus-uniform construction; the overlap of the two top-25 lists is recorded |
| C3, A3's check recorded, not enforced, blind to row positions, on 12 items | fixed: 72 items (6 per task); every row against the body swap, no row against S, and S patched into S, by bytes and every gold probability within 1e-5; the cached steps' row positions, the answer-span graft's `decode` probability of the deciding byte against the plain forward's under the same hooks within 1e-4; a share below 1.0 stops the job on the real core. On the fakes a span that holds one known position grafts that row alone. The arms fake answers from a table, so there the shares are recorded and the stop is not applied |
| C4, the dose match compared means over different item sets | fixed: `realized_change` keeps each same-parse item's total (`per_item`), and at each dose both sides are averaged over the items both keep (`items_both`) |
| C5, keystone counts written but never acted on | fixed: the keystone list is read before A17; each random set of A17, A4 and A6 is drawn again with the next seed while it holds a keystone, at most 10 draws, recorded in `keystone_draw` |
| C6, A5's mean held the BOS row | fixed: rows 1 to 5 after the BOS row; the mean F − S norm at row 0 and at the rows used are recorded |
| C7, `launch_round1.sh` fixed the smoke folder | fixed: the item-set folder is a required third argument, an S3 prefix |
| U1, exact matches in the deciding-row check, no noise band | open, GPU. The comparison now sits at the deciding byte, where p is further from 1 |
| U2, nothing shows `TRITON_F32_DEFAULT=ieee` reaches the mLSTM kernels | open, GPU |
| U3, four-process reads compared only by order; memory | open, GPU; the worker count from free memory is recorded under `readers` (C48) |
| U4, the patch-row fake cannot show Bolmo's cached `generate` | partly: the one-row span known answer on both skill fakes, and A3's cached-against-plain comparison on the GPU; the cached path itself has no fake |
| U5, the leak scan would refuse the folder with the neuron map | fixed in `b8926b9b8` (C47) |
| N1, `check` values reached the editor's data folder unrounded | fixed: `board.round_check` with `CHECK_FIELDS`, in the folder's copy only: points to the round's η grid, per-task values to 5 points, shares, ratios, counts and text drawn from `check` removed; a round record with no η stops the build; `mount.json` records the η used |
| N2, cost against §16 | open: SPEC §8 states the new costs (A18 about 0.15 to 0.3 GPU-h, the deciding-row check about 0.15, A3's check about 430 `decode` items and 72 `patch` reads); §16's totals are not recomputed |
| N3, two side doors | half: `_attribution` is gone, and `attribution` is the one path, run before its check only in the A18 child, which sets `attribution_check_read`. Open: reason rows can still be appended to `patch_reasons.jsonl` with plain `open()` |
| N4, `decode_tf`'s stable count never reached the results table | fixed: `bank.stable_fields` adds `C_stable_dev` and `unstable_dev` to an entry when the `dev` totals hold them |
| N5, three small items | fixed: (1) on a mismatch the deciding-row check adds its record to `stage_a.json` beside what it holds; (2) A1's state record says its residual change is 0 by construction; (3) the record names the copy-effect branch that ran, and the attribution branch runs in the arms dry run on a recorded check |

### 10.2 Known-answer checks added

Core dry run, on `skill_core` and `pooled_skill_core` each: "attribution: the library has no second, unchecked path a kernel cell could
call"; "the A18 child's flag lets the check's own read run"; "refused under a record that did not offer it"; "the fake: the predictor's
bit at C-1 with the space ahead equals the forced step's on some prompts and not on others"; "deciding row: a gold ' Q' reads deciding
offset 1 and deciding byte Q"; "deciding row: gold ' Q' on the prompt gives the input, parse and logits of gold 'Q' on the prompt plus
' ' (known answer, C49)"; "acts and ablate_effect read that same row"; "step reads the byte after the space"; registered failing input
"the old rule (the row after the prompt, gold byte 0) reads the space and another row than the known answer"; "where the predictor's bit
at C-1 differs from the forced step's, `_decide` keeps `generate`'s class there", with the prompt-plus-space item registered as failing
there; "realized_change counts the items read at offset 1"; "graft_hooks: a span holding only position p grafts row k alone", with
registered failing input "row positions one byte late graft another row, or none"; "graft_hooks on an input that holds the gold's space
read the span in prompt coordinates".

Arms dry run: "dose_match (stage A review C4): when the comparison drops 5 of 72 items the patch moves most, both sides average over the
67 both keep: α 1", with the 72-item mean (α 1.625) registered as failing; "results-table fields (stage A review N4)"; three
`fair_random` checks, the last with every neuron a keystone as the failing input; the deciding-row check "every item compared at its
deciding offset", "a stored row whose output does not begin with the gold's space has no stored position there", "the space's own
probability is not compared", the failing input "a spaced item's stored probability at its deciding offset 1e-3 off stops the job", and
"on a mismatch stage_a.json keeps what it held"; four `a18_outcome` checks (an item under 200 moves to the next; 200 at 0.7 offers; 0.69
fails; three items under 200 read not decidable); three A3 checks (`a3_failed`, `same_read` at 1e-5); "the attribution branch of the
copy-effect map runs on a recorded check"; on the whole stage A record, A18 reads not decidable on the fake's 16 neurons with the per-neuron
lists kept whole, the copy-effect set holds no Yes/No item, the random sets record their draws, A3 records 6 items per task with the row
positions, A5 leaves the BOS row out; on the editor's data folder, "§5.4 in the data folder" for `stage_a.json`, `stage_a_ulp.json` and
`slice_keep.json`, with "a round record with check values and no η for its round stops the build" as the failing input.

## 11. Addendum, 2026-11-09: the deciding row moves to S's first wrong byte (C51)

The change (SPEC §3.8, §1.1 C51; the coordinator's decision of 2026-11-09, before any round-1 data). The deciding offset j* of an item is
S's first wrong answer byte under `decode`, or C49's byte when S is right; the deciding row predicts gold byte j* on the prompt plus
gold[:j*], on the parse `generate` builds. The measurement that moved it, recomputed from look2's stored rows on 2026-11-09: of the 350
published items in the ten generation tasks that F gets right and S wrong, S's first error is at C49's byte on 127 (36.3%); C49's row
read a byte S already ranks first on 222 of the other 223 (`JOURNAL.md` 2026-11-09).

Code (`infra/pg/bytegraft_lib.py`): `_s_first_error(item)` is the one source of j* (S's `decode` row, kept by item id, text and S's state
root; `known_s_rows` takes rows the round job already read); `_deciding(item, offset)` returns j*, the gold byte and the rule;
`_decide(m, item, j)` builds the forced-prefix parse in plain forwards to a fixed point (at most j + 2 forwards; one that does not settle
raises); `acts`, `patch`, `ablate_effect`, `attribution`, `step` and `realized_change` take `offset=` and carry `deciding_rule`.
`realized_change` reports `deciding_offsets` in place of `deciding_offset_1`. Round 1 (`bytegraft_round1.py`): S and F on the 1,200 now
run before the deciding-row check, so this job's S rows give the offsets there; the check compares at j*, records `deciding_offsets`,
`deciding_rules` and `s_first_error_differs`, and keeps the Y36 counts on the items whose input holds the gold's space.

Known answers added (core dry run, 663 checks; arms dry run, see `HANDOFF.md` §9):

| check | known answer | registered failing input |
|---|---|---|
| C51 against C49 | where j* is C49's byte (gold "Q", S wrong at 0; and the late-skill fake's " QQ", j* = 1), the input, parse and logits equal C49's code, kept in the core dry run as the reference | j off by one |
| the row where S errs later | `LateSkillABolmo` ("AQQ": S writes A right and errs at byte 1): at j* S picks its own wrong byte, F picks Q, `step` parts at the skill layer, `ablate_effect` of the skill neurons lowers F's gold logit by more than 1 | C49's byte (offset 0): both models write A, no part, no change |
| the forced-prefix parse | equals the fake `generate`'s own boundaries over the prefix (S at j* = 1, F at 2) on prompts where the predictor's bit at C-1 differs from the forced class and where it does not, and equals a forced `generate` (one step per byte keeping gold byte i's two classes; this fake recomputes the whole prefix each step, so it tests where each bit lands, not Bolmo's cached steps), S at 2 where S's own argmax is not gold | a row that prefers the other bit every forward never settles and raises |
| `offset=` | at j* equals the default; offset 0 reads another row | offsets 3 and -1 on a 3-byte answer raise |
| S's first error | from S's own decode, decoded once per item and kept; `known_s_rows` gives it with no decode; the key holds S's state root, and an S of another state root decodes again (and, right, reads C49's byte) | S's cached state changed in place stops the lookup; a row that gives a known item another first error raises |
| the deciding-row check at j* (arms) | offsets equal S's own decode's first errors; no mismatch on rows made from the fake's forward | a stored probability 1e-3 off at j* stops the job; a stored generated byte other than `_decide`'s argmax at j* stops the job |
| Y36 at C51 (arms) | the counts equal a count made in the test from the fake's predictor, on the spaced items with j* at least 1 | the inverted bit; the bit at C-2 equals the bit at C-1 on all 6 items read on this fake, so a C-2 record has no room to differ there |

### 11.1 C52, the same day: margins, the forced first divergence read, the first-divergence table, the strict scorer, unchanged entries

Code: `bytegraft_lib._margins` (B4) in the records of `acts`, `patch` (before and after, from each run's step logits), `ablate_effect`
(`margin_change`, float64), `step` and `realized_change`; `bytegraft_lib._forced_divergence` and `bytegraft_score.ForceGold` /
`decode_forced` (B2, B3); `infra/pg/bytegraft_first_errors.row`, the one copy of the first-divergence row (the results script calls it and
rewrote its two files byte-identical); `bytegraft_bank.strict_fields` (B5) and the strict columns of both results tables;
`bytegraft_round1.delta_unchanged` (B7); the reader's phase-2 input of the table. Dry runs: core 683, arms 1,835, reader 139, harness 30.

| check | known answer | registered failing input |
|---|---|---|
| B4, the margin's sign | on `LateSkillABolmo` at j*, S's margin is negative and F's positive; ablating F's skill neurons gives a negative `margin_change`; S's decision at j* has its margin's sign on every item; null with the reason when S is right or at another offset | a row built so the folded margin is positive while the argmax over 520 classes writes the wrong byte |
| B2, the forced first divergence | `TableBolmo`: no forced byte is `decode`; forcing every byte returns gold; "aZc" completes with one forced byte, "aZcYe" needs exactly two (the second at byte 3) | a processor that starts forcing one step late writes a wrong byte where gold was forced, and the read stops |
| B3, divergent tokens | "aZc" reads sdt 1, "aZcYe" sdt 2; picked bytes, folded ranks and margin signs per position as the table sets them | sdt on the folded argmax reads 1 on "aZcYe", where the row reading 'c' puts the gold byte's two classes at 10 each and d's at 10.5 |
| the first-divergence table (arms, whole stage A) | `dev` and published rows of the ten generation tasks only, every row with its margins (null exactly where S is right), byte classes, forced count and `sdt` fields | the reader's draw caps a task at 40 S-wrong `dev` rows (45 in the fake), sends no published or S-right row |
| B5, the strict scorer | a fake patch that writes gold then repeats it: right by `decode`, wrong by `decode_strict`, `stops_dev` 0; the closing bytes: 100, 100, 100 | gold then a stop class: wrong by `decode_strict`, counted as a stop; `decode_tf` rows give None |
| B7, unchanged entries | F equal to S on one tensor reads 24 of 24 within 1e-5 and bit-equal; 1e-6 on 5 entries reads 5 within and 0 bit-equal; totals over the body MLP tensors and over all | a change of 2e-5 is not within 1e-5 (and is within 1e-4); different dtypes raise |

## 12. Addendum, 2026-11-09: the review of the C51 code (`review_2026-11-09_c51.md`), with the status of each finding

The review read b0051894d against `modeling_bolmo.py` at the pinned revisions: no finding would give a wrong number; by reading, the
fixed-point parse is the parse `generate` builds when it writes gold[:j*], exact up to float rounding. The coordinator's decision on each
finding came the same day; the code is in the commit after the C52 commit `119db271f`. Dry runs: core 694, harness 30, arms 1,843, reader 139.

| finding | status | what changed, and its check |
|---|---|---|
| C1, the check against another job's `generate` | fixed | the deciding-row check compares `_decide` with this job's own `bases` rows; look2's rows a recorded comparison (`look2_comparison`) that never stops the job; the invariant (S's pick at j* is not gold on items read by S's first wrong byte). Check: core `test_deciding_row_late` on the late-skill fake, equal against the job's own rows, and j* one byte early (C49's byte there) fails the invariant and stops the job; on the arms fake that failing input has no room (its forward rarely writes the leading space) |
| C2, A18's children decode S again | fixed | the job passes j*, S's first error and wrong byte and the rule (`given_s_wrong`); the child reads with `offset=j` and never loads S (`S_loaded_in_this_process` false in both environments on the arms whole run); `attribution_read` raises if the ieee read's offset is not the default read's |
| C3, `patch`'s deciding probability after a wrong byte | fixed | `deciding_prefix_kept_before` and `_after`, `first_error_after`, `deciding_note`; the deciding probabilities and margins are None where the prefix is not kept. Check: core, at j* = 0 the prefix is kept by both runs and the after probability is read |
| U1, float noise at the contested row | rule decided (SPEC C53), first read on the GPU | `rounding_outcome`: "equal", "equal within float rounding" (median |Δ log p| ≤ 0.005, 99th percentile ≤ 0.05, bytes and bits equal above a 0.1-logit margin), else a stop; per-item records with the passes `_decide` took; the ieee diagnostic child and one `tl.dot` against float64 (`bytegraft_tldot`, imported only with Triton and CUDA, so no dry run reaches it). Checks: arms, the job's own fake-forward rows read equal; noise of 0.5, a row one position off and one flipped bit at a large margin each stop the job; on records built here, the review's arithmetic (p = 0.164, 1e-3 in logit: within float rounding, not equal), the margin line for bytes and bits, the 99th-percentile line. A3's row-position check takes the same rule |
| U2, the forced parse where the model's argmax is not gold | folded into the forced first divergence read, recorded | each forced run still wrong is compared at its first wrong byte with `_decide` there (`_against_decide`), and F forced through j* − 1 on up to 50 items of `no_stored_position`; `forced_parse_check`, which does not stop the job on its first run; the lesson line carries its quantiles |
| U3, `dose_match` with no shared item | fixed | recorded as not matched with `no_item_keeps_both_parses`, the job goes on; `same_parse_share` in every `realized_change` record. Check: arms |
| N1, "cached steps" in the dry run's wording | fixed | `forced_generate`'s docstring and its check, and §11's table, say the fake recomputes the whole prefix each step |
| N2, `_row`'s patch branch with a boundary inside gold[:j*] | fixed | core `test_pooled_late_row`: the pooled skill fake at j* = 2 (gold = S's first two bytes, then Q) with F's parse ending a patch inside gold[:2]; `acts` names the last body row, F's skill neurons hold the gold logit; failing input: a `_row` counting only the prompt's boundaries names an earlier patch and the drop vanishes |
| N3, Y36's C-2 failing input | fixed | the arms test's rows come from the fake's forward with an S whose first error is past the leading space, so every spaced item is read for Y36 and some have different predictor bits at C-2 and C-1; the C-2 failing input is restored, with its room checked |
| N4, the cost of `_decide` | recorded | the forwards each `_decide` took are in every comparison record and counted per check; no memo (it would need a fingerprint of the weights and is more than a few lines) |
| N5, j* per item in `realized_change` | fixed | `deciding_offset_per_item` |
| N6, S's GPU weights unchecked | fixed | `_param_fp`, taken when S loads and checked before `_S_FIRST` is filled; `copy_effect` refreshes it after its restore. Failing input: core, S's model written on the GPU stops the lookup |
| N7, two answers to where S and F part | fixed | `disagree` gives C51's deciding offset and rule through `_deciding` and drops `differ_at` (nothing read it) |


## 13. Addendum, 2026-11-09: the second review, of the C52 and C53 code (`review_2026-11-09_c52_c53.md`), with the status of each finding

The review read 119db271f and 0a41ec76a against `modeling_bolmo.py` (md5 d09585a7): no finding would give a wrong number in round 1; by
reading, the forced read writes answer byte i at processor call i+1, keeps both of the gold byte's classes, and continues from the cache
of a run that chose those bytes. The coordinator's decisions came the same day; rule changes are SPEC C54. The code is in the commit after
`6baa6b2bc`. Dry runs: core 702, harness 30, arms 1,863, reader 140.

| finding | status | what changed, and its check |
|---|---|---|
| C1, a j* one byte late is invisible to the check | fixed (C54) | an S item with no stored position stops the job, its ids in `deciding_row_mismatch.json` (`S_no_stored_position_ids`). Check: core `test_deciding_row_late`, registered failing input j* one byte late (every S item moves to no stored position) stops the job, beside the one-early input; arms, S's count is 0 on the whole run |
| C2, Y37 counts items completed by construction | rule amended (C54, before any data) | Y37's population leaves out the items whose first wrong byte is the last gold byte: 321 of the 350 in look2's rows (29 out, recomputed). Recorded beside it: the share over all F-right S-wrong items with those counted, and per item `j_star_is_last_byte` and `last_forced_is_last_byte`. Check: core, gold "abc" on the table fake is wrong at its last byte only, completes with the one forced byte and is marked; arms, the population count is the F-right count less the marked items |
| C3, `check` beside the Ladder in the editor's table | fixed (C54) | `BOARD_editor.md` shows `C_dev`, `C_strict_dev`, `stops_dev`, `stops_dev_F`; an entry's own `check` reads (`ENTRY_CHECK_FIELDS`) leave the editor's rows; `BOARD.md` and the entry rows keep them. Check: arms mount test, no file of the editor's data folder holds any of those five names, and `BOARD.md` still holds `C_check` and `C_strict_check`. Left as they were: stage_a.json's `readout.S` and `readout.F` (R1.S's and R1.F's C on `check`) and `drift.C_first`, `drift.C_second`, on the η grid by CHECK_FIELDS |
| U1, GPU memory at the ieee diagnostic | fixed, first read on the GPU | the check's outcome is written and synced before the diagnostic, which now runs after A1; its child loads S alone (`lib.tokenizer(source)` takes the tokenizer from S, so no working model loads); `memory_before_child` records free GPU and host memory. Check: arms, `models_loaded` is ["S"] in the child |
| U2, the leak scan on the first-divergence table | fixed (C54) | in the folder's copy, rows that hold a drawn `check` word or sentence are dropped (`drop_rows`) and counted in `mount.json` (`first_error_rows_dropped`, per set and task); the table under the results-table root keeps every row. Measured first, offline, on `bank/smoke_8/season_1` only, on each row's question line, source and gold (S's and F's outputs need a model): of the table's 100 `dev` rows per task, round 1's words drop 0 in every task and all five rounds' words drop 1 in each of `spell`, `spell_inverse`, `del_char`; of its 1,000 published rows (the 1,200's ten generation tasks), 0 and 0. Over the whole published set (10,000 rows of those tasks), 2 and 7, from spelled forms such as "a i n s" inside "a g a i n s t". Check: arms, a check word planted in one row drops that row alone |
| U3, the reader's request size | fixed | `stage_a_forced.json` holds the summary and per-task counts; the per-item records sit in `rounds/R1/stage_a/forced/items.json`, which no mount pattern reaches and no reader reads; `first_errors.jsonl` keeps each published item's `forced_needed` and `sdt`. Check: arms |
| N1, `sdt`'s free known answer | fixed | per item `sdt_first`, `sdt_first_is_j_star`, the top-two margin of the teacher-forced row where they first part; the record counts the items that differ above 0.1. Check: core, j* on the table fake's three items |
| N2, the first 50 of the 1,200 | fixed | the ieee diagnostic and O10's F checks draw 5 items per task by seed 20261109 (`per_task_draw`). Check: arms, 5 items in each of 12 tasks |
| N3, decoded strings indexed by byte offset | fixed | `bytegraft_first_errors.row` indexes the bytes, then decodes one byte. The rerun of `results/look2_first_errors/first_errors.py` on the stored rows wrote both files byte-identical: the one row with a multi-byte character has it after j* |
| N4, `first_error_table` reads every key of the Part record | fixed | it reads the task keys only |
| N5, `_deciding` with `offset=` decodes S | fixed | an offset given reads S's first error only when this process holds it (`_s_wrong_known`), else `wrong_note` says it is not known. Check: core, an item never decoded reads no wrong class and adds nothing to the store; at a known j* the wrong class is read |
| N6, reads that decide nothing can stop the job | fixed (order, C54) | the empty patch, the bases, the check's outcome, the keystones and A1 are written and synced before the look2 comparison, the ieee diagnostic, O10, the table and Δ's counts; `written_in_order` in the record. The look2 comparison counts an id look2's rows lack (`missing_in_look2`); the S3 copy that fails and a `_decide` that does not settle still raise. Check: arms, the order, and one id removed from look2's rows counted |
| N7, cost | recorded | `sdt_passes` per item, `sdt_passes_max` in the record |
| `generate`'s processor list, which the review could not see | checked in the read | `lib.generate_processors` watches S's `_get_logits_processor` in one forced decode before O10's items; anything but [["ForceGold", "StepLog"]] raises; the names go in the O10 record. Check: core, the table fake's list is right, and a fake that adds a processor stops the read |

**Two decisions of the coordinator on what §13 left open (2026-11-09):**
- `stage_a.json`'s `readout.S`, `readout.F` and `drift` values stay in the editor's data folder on the η grid. S and F are references,
  not entries under selection, and the goal text gives the editor C(S) and C(F) anyway.
- `leak_pattern`'s spelled form also matches inside a longer spelled word ("a i n s" inside "a g a i n s t"). It stays as it is for now,
  since it can only drop or refuse too much. **Open item:** tighten the spelled form so a hit has no letter-and-space before it and no
  space-and-letter after it.

## 14. Addendum, 2026-11-09: the third review, of O13 to C59 (`review_2026-11-09_o13_to_c59.md`), with the status of each finding

The review read dd22e5473..b4db1863c against `modeling_bolmo.py` (md5 d09585a7): no finding is wrong on the real model; 3 rest on
assumptions nobody verified, 7 are small. The coordinator's decisions came the same day; the code is in the commit after `b4db1863c`.

| finding | status | what changed, and its check |
|---|---|---|
| U1, the parse swap pools prompt bits and answer bits | fixed; Y38 amended before any O13 data on the real model | `lib._parse_swap` adds a third forward per model: its own prompt bits 0..C-2 with the other model's bits from C-1 on (`S_under_F_answer`, `F_under_S_answer`); Y38's shares are read on that swap over the items whose masks differ from C-1 on; the whole swap's shares stay beside it, split by "differ only from C-1 on" and "differ in the prompt too". Check: core `PromptSwapBolmo`, whose predictors also differ at a prompt byte: the whole swap and the answer-only swap give different picks; on `SwapBolmo` the two agree |
| U2, C56 has no count | fixed, smallest form | tied reads count as rounding only up to max(3, 0.25% of the reads compared); with no clean read left the outcome is "differs"; the 0.1 line stays. Check: arms, 4 tied of 50 differ and 3 do not; tied reads alone differ |
| U3, a worker's peak GPU memory assumed 6.5 GB | fixed | each worker resets its peak counter after moving its model to the GPU and reports `peak_gpu_gb` in its reply; the memory record keeps the largest per read (`worker_peak_gpu_gb_max`) |
| N1, no edit row inside the answer | fixed | a sixth kind, "no edit row inside the answer", when edit_row ≥ len(gold); `failure_kinds.json` and the stored table regenerated: published:del_char:008901, del_char:008472 and sub_char:010438 move from "before the edit row, other" (84 → 81) to the new kind (3) |
| N2, `kind` decodes S's output and encodes it again | fixed | `kind` takes S's bytes; `failure_kinds.py` reads the stored text and encodes it, as it can only |
| N3, the invariant on reads C56 sets aside | fixed | the deciding-row check's invariant reads clean reads only (`bits_equal`) |
| N4, the last layer's margin flag from the gold target's item | fixed | taken from the margin target's own outcome |
| N5, stderr files never closed | fixed | closed in `Readers.close` and `kill` |
| N6, near-tied class pairs under `max` | recorded | `gold_pair_gap` and `wrong_pair_gap` per A18 read, beside the margin Spearman |
| N7, the transformers source behind `_get_logits_processor` | noted | nothing to do; the forced read checks the processor list on the instance |

## 15. Addendum, 2026-11-09: the fourth review, of O16, C61 and the third review's fixes (`review_2026-11-09_o16_c61.md`), with the status of each finding

The review read b4db1863c..161b91270 against `modeling_bolmo.py` (md5 d09585a7): 0 C, 1 U, 4 N, none wrong on the real model. The
coordinator's decisions came the same day; the code is in the commit after `161b91270`.

| finding | status | what changed, and its check |
|---|---|---|
| U1, nothing records row 0's part of the all-row read | fixed | `attribution(rows="all")` returns `row0`, each neuron's row-0 term (the BOS patch, the same in every prompt), and `row0_abs_share`, row 0's share of the summed absolute attribution; A18's all-row record keeps per layer and target `row0_share`, `row0_share_margin`, and the Spearman with row 0 left out of the attribution (`spearman_without_row0`, `spearman_margin_without_row0`), labelled exploratory, since the exact ablation still zeroes row 0. If Y41 reads low, the record says whether row 0 is the reason. Check: core, `row0` has the effect's shape and its share lies in [0, 1]; arms, the fields are in the record |
| N1, `row_text` does not say where a row is read | fixed | `row_read_at` beside `row_text`: the bytes predicted at the positions that read each row under depool, the next patch's bytes, the last row's ending with the deciding gold byte. Check: core, on the byte fake row 'S' is read at 'a' and the last row at the gold byte |
| N2, a free identity on prompt-only differences not taken | fixed | where the two masks differ only in the prompt, the answer-bits-only forward must equal the model's own: `answer_identity_max_abs` per item, and the record's `answer_identity` holds the count and the largest difference; a nonzero difference stops the job, as the identity does. Check: core, an item on `PromptSwapBolmo` differing only at the prompt byte 't' reads 0 and is counted; registered failing input, a nonzero difference raises |
| N3, the tie line is a fixed 0.1 logit | noted | nothing to do; the count bounds it |
| N4, cost assumed | noted | nothing to do; `seconds` records it |

## 16. Addendum, 2026-11-09: the fifth review, of the fourth review's fixes and B9 to B11 (`review_2026-11-09_o17.md`), with the status of each finding

The review read 161b91270..d02358e19 against `modeling_bolmo.py` (md5 d09585a7): 0 C, 1 U, 2 N, none wrong on the real model. The
coordinator's decisions came the same day; the code is in the commit after `d02358e19`.

| finding | status | what changed, and its check |
|---|---|---|
| U1, O17 never reads the whole body swap in its own job | fixed | O17's record gains a third `decode` read on the same 1,200 published items, S with F's whole body (all 176 body tensors on Bolmo), and `Y42.this_job` shows each half's gain as a fraction of this job's whole-body gain, the two halves' summed gain beside it, this job's S and whole-body C, and the whole-body C less look2's 42.3. Y42's registered lines (30.0 and 33.1, from look2's 23.83 and 42.3) still decide. Check: arms, the whole-body read equals the two sets applied together by hash; on the fake, whose body skill sits in MLP tensors, it reads as the MLP-only swap, fractions 0 and 1 |
| N1, `rows="all_but_first"` with a single body row zeroes nothing | fixed | an empty row slice raises `ValueError`. Check: core, with `_row` returning row 0 the call raises |
| N2, the kernels behind the prompt-only identity not verified | noted | nothing to do; a false stop would show as a tiny `max_abs`, which the record keeps |

## 17. Addendum, 2026-11-09: the sixth review, of C63 and the outcome rule of Y39 and Y41 (`review_2026-11-09_c63.md`), with the status of each finding

The review read c9a366a58..f0f65e052 against `modeling_bolmo.py` (md5 d09585a7): 0 C, 1 U, 1 N. The coordinator's decisions came the same
day; the code is in the commit after `f0f65e052`.

| finding | status | what changed, and its check |
|---|---|---|
| U1, the svd fit arm drops the predictor's components and does not spend that budget elsewhere | fixed | for every arm fitted by gradient, the selector's candidates leave out the tensors a gradient cannot reach (`bytegraft_fit.unreached`, the "predictor" part; `Rankings.keep(..., fit=True)`, `arm_lowrank`), so the arm spends its whole size on entries it can train; the closed-form keep arms keep every tensor. `arms.selected` asserts that such a fit drops nothing and records `left_out_of_candidates`; a hand-written support naming a predictor entry still follows the drop rule. Check: arms, at 64 numbers the old svd candidates took a predictor component and its reset ended at 48; the fit arm now holds exactly 64 trainable numbers; a selector-built start holding a predictor component stops the fit |
| N1, entries inside reached tensors with exactly zero gradient (`byte_embedding` rows 260 to 519, absent subword ids) | noted | in SPEC C63's line; nothing to build |
