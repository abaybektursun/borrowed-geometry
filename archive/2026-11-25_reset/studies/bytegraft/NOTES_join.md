# join_1 to join_4 and pair_1: notes for a reviewer

diff_4, PT (not built), diff_3, diff_2, diff_1, map_1, then dist_1 and srows_1 (2026-11-11) are first, then pair_1, join_4, join_3, join_2 and join_1 as they were reviewed (status and test counts updated).

# The bootstrap seed (2026-11-12, audit h)

`task_draws` seeded each task with the sum of its name's bytes. That sum is equal for ins_word and sub_word (869) and for ins_char and
sub_char (839), so whenever two of those tasks held the same number of items they were resampled at identical positions; every interval
from `task_draws` since join_1 has this. The seed is now the name's bytes themselves, distinct for every task. `test_draws` checks every
pair of tasks with equal counts, with the old rule as its registered failing input. Intervals computed from now on differ from stored ones
for this reason; the stored results are being recomputed by the auditor. `decode_against` now saves each reproduction gate under its own
key (`diff_reproduction_<gate number>`), so a later gate no longer replaces an earlier one's record.

# diff_4 (2026-11-11)

Same job file, `--diff4` (GRAFT step 23's one read for diff_3 run H's `dR_11` branch; the coordinator's brief with its frozen rules).
Built, not launched. Weight-free tests in `bytegraft_dryrun_join.py`: 133 checks, all pass (diff_4 4).

**Why.** At H on the edit tasks, run H's `dR_11` read 31 of 160 against H alone's 12 (+0.119; 21 fixed, 2 broken) and against its
direct-write control `PR_11`'s 17 (+0.088, interval 0.038 to 0.137). On the 80-item subset, `dR_11` read 13, `dR_11_other` 9 and H alone 7,
so following the item was not shown. Run H printed "carries; the body takes part; does not follow the item".

## The transport cosine that read 0.0 in run H: a defect, fixed

`transport()` computed the per-layer cosines correctly (`per_layer`). Its summary then averaged over `range(len(MA))`, the layers 0 to
len(MA) − 1:
- for the landed-write maps of diff_1 and diff_2, all 16 layers are present, so the range is every layer and their numbers stand;
- run H's residual rotations passed one layer each (`{5: …}`, `{8: …}`, `{11: …}`), so the range was {0}, no layer matched, and the
  "no layer" branch returned 0.0 for both `transport_cosine` and `transport_identity` at all three layers.

The summary now averages over the layers present (`set(MA)`). Run H did not store `per_layer`, so its three true values cannot be
recovered from its files. diff_4 stores the layer-11 value with its per-layer record.

## Run (`results/bytegraft/join/diff_4`), host H = stage 1's end

- **The rotation.** The layer-11 residual rotation is fitted as run H fitted it: the same fit text (300 question prompts plus 25 dev
  prompts per task, 50 held out), `map_moments` with `residual_outputs(…, (11,))`, and `resid_rotation`. Known answer 45: its held-out
  error equals run H's stored 0.534184 within a relative 1e-6.
- **On diff_1's 200 items.** H alone, `dR_11` and `PR_11` are run H's stored rows. Known answers 46 to 48 re-decode 4 items per task of
  each and require run H's texts (the near-tie rule for the two joins). `dR_11_other` is decoded on all 200, with join_3's pairs.
- **On pair_1's 100 fresh word items** (diff_2a's set): H alone, `dR_11`, `PR_11` and `dR_11_other` are decoded. The pairs are drawn by
  join_3's rule inside the set. Known answer 49: they equal diff_2a's stored pairs; checked on the real files before the build, 100 of
  100.
- Main's known answers 1 to 6 and the host's 17 and 18 run as in every run.
- Rows are written per item under their true condition, host and set (`200` or `fresh`).

## Sentences (frozen; edit tasks, strict, lenient beside, paired intervals; `d4_sentences`)

- **fresh:** "holds on fresh items" when (dR_11 − H alone) on the 80 fresh edit items has its interval above 0 and its mean is at least
  0.059; "does not hold" when the interval holds 0 or lies below 0; else "partly".
- **body:** "the body takes part on fresh items" when (dR_11 − PR_11) on the 80 fresh edit items has its interval above 0; else "not
  shown on fresh items".
- **item:** "follows the item" when (dR_11 − dR_11_other) over the 240 edit items of both sets has its interval above 0; else "does not
  follow the item".
- **joined:** "the internal part crosses at layer 11" only when all three are the positive sentence; otherwise the three sentences as they
  are.
- **Printed beside:**
  - per condition and set, right per task (both rules), fixed and broken against H alone, texts that differ, stops at end of text,
    contains_word's Yes and No;
  - texts equal between dR_11 and PR_11 per set;
  - on the 200, dR_11 − dR_11_other, dR_11 − H alone and dR_11 − PR_11;
  - the rotation's held-out error beside run H's, its scale, and the transport cosine with the identity's.

## Sizing

Joined decodes: 200 (dR_11_other) + 300 (fresh) + 40 (known answers 47 and 48) = 540. Run H measured 0.169 s per joined step (3,266 s
over 19,349 joined forwards) and about 9.2 steps per decode. So:
- the joined decodes take 540 × 9.2 × 0.169 s ≈ 14.0 minutes;
- the residual-moment pass about 3.1 minutes (run H's two passes took 370 s);
- the transport pass about 0.3 minutes, and H alone on 120 items about 0.5;
- H's loading with 17 and 18 about 1.0, and start, loading and main's known answers about 7.5.

About 26 GPU-minutes in all; the plan's every-decode estimate, which leaves out the start, about 18. `--max-minutes 45`.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> infra/aws_pg/launch/bytegraft/diff_4.sh` holds the run's exact launch. It prints how to wait:
`bash infra/aws_pg/bg_wait.sh results/bytegraft/join/diff_4 90`.

## Tests (diff_4)

`test_diff4` (2 checks):
- every sentence branch, 0.059 itself included;
- the transport fix: a map at layer 11 alone reads its layer-11 cosine (near 1 for a rotation plus noise, where the old mean read 0.0),
  and a map at all 16 layers reads the mean of its 16 per-layer cosines, as before.

`test_job_diff4` (2 checks):
- run H on the fakes, then diff_4 on its outputs: exit 0; known answers 1 to 6, 17, 18 and 45 to 49 true; the sentences; the transport
  cosine read from its layer-11 record; rows per item with set labels (dR_11_other on the 200, the four conditions on the 8 fresh items,
  the re-decoded rows); no two rows share a key;
- the registered input for 45: a stored held-out error 0.1% off run H's stops the job.

The fakes' last-row residuals are equal across items, so on them no pair counts and the statistic reads 0.0 with 0 pairs. The statistic
itself is checked in `test_diff4`.

# PT, not built (2026-11-11)

The coordinator's brief asked for proxy tuning in its published form for our pair: greedy token decoding of the host with score(t) =
log P_host(t | text) + log P_F(bytes(t) | text) − log P_S(bytes(t) | text) over a candidate set C (the host's top 32 plus the first host token
of F's and of S's greedy byte continuation), on main and on H, 200 word items each. The brief said to stop before building if
P_X(bytes | text) could not be made exact. It could not, at a cost that fits, and the coordinator decided not to build the arm. The
analysis, for the record:

1. **The exact byte probability needs 2^(n−1) parses per candidate.** Bolmo's output row is a joint over (byte, boundary after it): 520
   classes, class k + 260 being class k with a boundary (`bytegraft_score.py`: OFFSET 4, BOUNDARY 260, VOCAB 520). Each boundary bit
   changes the patches that every later byte is read on (the encoder pools at boundaries; byte p reads the last patch ending at or before
   p: `bytegraft_lib._decide`'s docstring, `modeling_bolmo.py:680-692, 856-861`). So the probability that X's continuation starts with
   bytes b_1..b_n is a sum over the 2^(n−1) bit paths of b_1..b_{n−1} (the last byte's bit folds), each path its own teacher-forced
   forward: up to 128 forwards for an 8-byte token, about 34 candidates per step, two experts.
2. **The single-parse form that would have been used, and what it drops.** The parse `generate` builds when it writes those bytes
   (`bytegraft_lib._decide`'s rule, implemented for the donors in `Join.extend`): the predictor's boundaries up to C−2, the forced step's
   bit at C−1, and at each later position t, z_t = 1 when row t−1's logit for (x_t, boundary) is strictly larger than for (x_t, no
   boundary), a tie giving no boundary (the "next" convention: row t's class carries z_{t+1}, as `decode_tf` and `head_parse`); then
   log P_X(bytes) = Σ_j log `fold_probs`(row)[b_j] (p(byte, no boundary) + p(byte, boundary)). On X's own greedy bytes this is exactly
   `generate`'s parse; for other bytes it is the parse of a decode forced to write them. It drops the paths that take the other bit after
   a byte, and is neither an upper nor a lower bound on the exact sum (the joint form Σ_j log p(b_j, z_j) on the same parse is a strict
   lower bound).
3. **Batch 1.** Bolmo is read at batch 1 because batch composition changes its logits (`bytegraft_lib.py:87-91`: in eval() the last S
   mod 16 positions run a forward-only Triton step). Batched candidate scoring would not reproduce batch-1 scores exactly, and probably
   saves little: a batch-1 forward on these prompts took 0.045 s (below), which looks near the GPU's compute limit for about 800 tokens
   (an inference, not measured), so the cost is the shared prompt recomputed per candidate.
4. **Two more points the build would have needed decided.** The F-alone known answer (score = log P_F(bytes(t)) alone reproduces F's
   stored texts) can fail with no bug: a long on-path token's score sums over all its bytes and can lose to a short off-path candidate
   (first byte 0.5 then four bytes at 0.9 give 0.33 against an off-path byte at 0.38), and `generate` takes the argmax over the 520 joint
   classes, not the folded one; adding every prefix of F's greedy continuation that is a host token would keep the argmax on F's path
   except at joint-against-fold disagreements. The host's end-of-text token has no bytes, so log P_X(empty) = 0 would leave stopping
   free of the experts; X's stop class (id 1, read as "eos" by `split_stop`), folded, would have scored it.
5. **Cost, from measured inputs** (diff_2a: 2,635 s over 59,160 batch-1 forwards of O, F and S, 0.045 s each; 7.9 decoded steps per
   item):

   | form | forwards per step | seconds per step | GPU-minutes, both hosts |
   |---|---|---|---|
   | K = 32, batch 1, single parse | 34 candidates × 1.7 parse passes × 2 experts + about 20 for the greedy continuations ≈ 136 | 6.1 | PT on 400 decodes about 320; with the gates (zero, F alone, host alone) and the K = 64 check about 400 |
   | K = 8, 100 items per host, batch 1 | about 54 | 2.4 | about 63 plus the gates |
   | K = 32, main only, batch 1 | 136 | 6.1 | about 160 |
   | prompt cache (Bolmo's inference cache copied per candidate; new machinery, with a cached-against-full gate) | about 20 full + incremental | about 1 to 1.5 (estimated) | about 55 to 75 |
   | exact sum over bit paths | up to 2^(n−1) per candidate | — | not feasible |

The coordinator's reasons for not building: about 400 GPU-minutes in the candidate form; any cheaper form is new machinery with its own
risk; main is close to S, so host + F − S is about F; and no claim needs it (GRAFT's correction: the join is level with the donor alone,
and proxy tuning in its own form was not run).

# diff_3 (2026-11-11)

Same job file, `--diff3 m` (GRAFT step 23; the coordinator's brief with its frozen rules). Built, not launched. Scope cut by the
coordinator during the build: run M only is to be launched. Run H (`--diff3 h`: dF_proc against P1H_proc, the residual rotations dR_5, dR_8,
dR_11 with PR_l and dR_l_other) was already written and its dry-run checks pass; it stays in the file, is not launched, and got no further
work (the cross-network line reduces to proxy tuning, which is published). Weight-free tests in `bytegraft_dryrun_join.py`: 129 checks,
all pass (diff_3 7: `test_diff3` 5, two of them run H's residual hook and rotation; `test_job_diff3m` 1; `test_job_diff3h` 1, left in).

## Run M (`results/bytegraft/join/diff_3m`), host main, the 200 word items

- Joins, replace form at the deciding rows (O's last prompt row and every generated row, among the rows both parses match): `deciding`
  (every head of layers 0 to 15), `deciding_early` (layers 0 to 11), `deciding_late` (layers 12 to 15). These are join_4's rows, read by
  true label from join_4's `decodes.jsonl`. Settings checked against the real files: join_4 ran `--sample join2 --strict --earlier-strict`
  on join_3's items (its `args.json`), its three conditions hold all 200 ids, the decode length is `len(gold) + EXTRA_NEW` at join_4's
  commit 425fde913 and now, the head sets are the same (`LATE = 4`: late = layers 12 to 15, early = the rest), and the scoring modules
  are unchanged since that commit. srows_1's `deciding` rows equal join_4's on the 200 (text and tokens), so join_4's file is the one read.
  Known answer 40 re-decodes 4 items per task of each join and requires join_4's texts (near-tie rule, TOL_ORDER 1e-3); nothing is
  re-decoded on all 200.
- Direct-path controls `PD`, `PD_early`, `PD_late`: at each deciding row and step, Σ over the layer set of [n_l(F_out_l) − n_l(main_out_l)]
  added once to main's final-norm input, nothing written in the body (`DirectAdd`). F_out_l is F's o_proj output at its row matched to
  main's (F's head inputs times F's o_proj weight, the same vector the replace form writes); n_l is main's post_attention_layernorm of
  layer l, called through `forward`. **The definition of the direct path here:** main_out_l is main's own o_proj output at that row in
  the same forward that carries the control. That forward writes nothing in the body, so it is main's unmodified forward, and the sum is
  the landed change the replace form makes at each layer when every other layer is untouched. It is not the landed change inside the
  join's own forward, where later layers' main_out_l already see the earlier replacements.
- The hooks on main, transformers 4.57.3 (the baked venv, `bytegraft_bake.py:23`; read from the public v4.57.3 source):
  `Olmo2Attention.forward` computes `attn_output = self.o_proj(attn_output)` (`modeling_olmo2.py:197`), so a forward hook on o_proj
  reads main_out_l and changes nothing; the decoder layer then calls `hidden_states = self.post_attention_layernorm(hidden_states)` and
  adds the residual (`:250-251`); the layer loop (`:376-385`) ends and `Olmo2Model.forward` calls `hidden_states = self.norm(hidden_states)`
  once (`:387`); a forward pre-hook on `model.norm` adds the sum at the deciding rows of its input. `logits_to_keep` is 0 (`:421`), so
  `self.lm_head(hidden_states[:, slice_indices, :])` (`:454-455`) reads every row. The hook asserts one norm call and one o_proj call per
  layer of the set per forward.
- Main alone on the 200 (known answer 24: join_3's stored texts).
- `P2` on main (the comparison in published form, owed since research pass 7; added by the coordinator during the build): exactly
  diff_2a's `P2` with main as the host. At each deciding row and step, main's logits get + U_main · n_final,main(x_F) − U_main ·
  n_final,main(x_S), U_main main's raw lm_head weight, n_final,main main's final norm, x_F and x_S the donors' residual states after
  their last body layer at the row matched to main's (`logit_step`, `LogitAdd`: a forward hook on lm_head's output, `modeling_olmo2.py:454-455`).
  P1's U′ and r_main are not built here (P2 does not read them).
- Known answers: main's 1 to 6; 13 and 14 (the row-set identities, run because the joins are row-set conditions); 24; 40 for each join;
  41 for each control: with main's own writes passed as the donor's (`PD_zero`, `PD_early_zero`, `PD_late_zero`) the addition is exactly
  0 and the tokens are main alone's, on 4 items per task; 44: `P2` with S as both donors (`P2_zero`) gives main alone's tokens on the
  same 20 items.

## Sentence (m) (frozen; edit tasks, 160 items, strict, lenient beside, paired intervals)

For each layer set: "the body takes part" when (join − its direct-path control) has its interval above 0; "a direct write to the final
norm accounts for it" when the interval holds 0 or lies below 0 (`m_sentence`). Beside each, the share (control − main alone) / (join −
main alone): the ratio of the two task-mean differences, with a paired bootstrap interval of the ratio from the same task draws
(`ratio_summary`); "no share: the join's gain is not above 0" when the denominator's interval holds 0 or lies wholly below 0 (decided: a
ratio over a negative gain is not a share; the brief names only "holds 0"). The published comparison: "proxy tuning on body outputs
reaches the join on main" when (deciding − P2) has an interval that holds 0 or lies below 0, else "the join on main is above proxy tuning on
body outputs" (`p2_main_sentence`), with that difference and its interval printed, P2 − main alone beside, P2's stops at end of text, and
the number of items on which P2's and deciding's texts are equal. Printed for every condition: right per task (both rules),
fixed and broken against main alone, texts that differ, stops at end of text, contains_word's Yes and No; for each join and its control,
the number of items on which the two texts are equal. Rows are written per item under their true condition and host (`write_decodes`); the
re-decoded join rows as `<join>_reproduced`.

## What could not be built as written, or was decided

1. The no-share rule also covers a gain interval wholly below 0 (above).
2. The stored joins are join_4's rows (all three conditions in one file, the same rows as srows_1's `deciding`); no condition differed in
   any setting, so none is re-decoded on all 200.
3. Run H is in the code and the dry run (`run_diff3h`, `ResidAdd`, `resid_rotation`, `test_job_diff3h`), not launched (scope cut).

## Sizing

Run M: GPU-minutes ≈ 7.5 + 0.5 + 140 · 7.9 · j / 60 + 4 · s · j / 60, with s = 1,575 decoded steps on the 200 items and j = 0.17 s per joined
step (diff_2a measured 2,635 s over 16,765 joined forwards, 0.157 s). Terms: start, loading and main's known answers; main alone;
known answers 40, 41 and 44 (140 decodes); PD, PD_early, PD_late and P2 on 200 (800 joined decodes). About 7.5 + 0.5 + 3.1 + 17.9 = 29
GPU-minutes. `--max-minutes 80`.
Peak: three models (F, S, main), as srows_1.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/diff_3m --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --diff3 m --joins P2,PD,PD_early,PD_late,deciding,deciding_early,deciding_late --join4-from s3://pg-lineage-769063704696/results/bytegraft/join/join_4/out/decodes.jsonl --max-minutes 80 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests (diff_3)

`test_diff3`: every branch of (m) and (h), and both branches of the P2 sentence; the share is 0.5 on a constructed case with its interval around it, and "no share" when the
gain holds 0 and when it lies below 0. On a host whose body passes the added vectors on unchanged (`IdentityBody`), each replace-form
join at the deciding rows equals its PD control (max logit gap below 1e-4, while the join moves the logits), and each zero variant gives
the host alone bit-equal. Run H's pieces are also tested here: the residual hook adds exactly at layer 8's output, at the deciding rows
only, once per forward, and layer 9 reads the changed output; `resid_rotation` recovers 1.6 Rotᵀ for a known non-symmetric rotation.
`test_job_diff3m`: run M end to end on the diff fakes with join_4-style stored rows; exit 0, known answers 1 to 6, 13, 14, 24, three 40s
and three 41s, and 44; a sentence, a share and an equal-text count per layer set; the P2 sentence, deciding − P2 and P2's counts;
no two rows share a key. `test_job_diff3h` (run H, left in).

# diff_2 (2026-11-11)

Same job file, `--diff2 a` and `--diff2 b`: two launches from one commit (GRAFT step 22; the coordinator's brief with its frozen rules).
Built, not launched. Reviewed at f1a51b89a (`review_2026-11-11_diff2.md`: W1, W2, C1, C2 and N1 to N5 handled as the coordinator ordered,
below). Weight-free tests in `bytegraft_dryrun_join.py`: 122 checks, all pass (diff_2 8, and diff_1's defect check). Why:
diff_1 (all 18 gates true) printed "not readable" everywhere by its frozen rule (R on main −0.025 strict; dF_id on main stops at end of
text on 93 of 200 items), but at H on the edit tasks `dF_U` reached 0.281 against H alone 0.075 (33 fixed, 0 broken; +0.2375 over its
other-item control on 80 items) and `dF_U_late` 0.269. The simplest account: U adds the direct effect of d on the token logits as main's
unembedding reads it, a hidden-state form of proxy tuning. diff_2 tests that account, reads dF_U on fresh items, and reads its reach.

## The defect fixed first

diff_1's `decodes.jsonl` carried the weight-difference rows as `condition: "O"` and wrote no H-alone rows. Every decoded row is now
written under its true condition and host (`write_decodes`), each host's alone rows included; the dry run checks that no two rows share a
(host, condition, set, id) key (diff_1's and both diff_2 runs).

## Run A (`results/bytegraft/join/diff_2a`), host H = stage 1's end

- (a) The frozen fresh read: pair_1's fresh items of the five word tasks (`steps.items.ids` of pair_1's metrics, `published:<task>:<n>`;
  asserted 100, 20 per task, none among diff_1's 200; read from the real file: 100, 20 per task, no overlap). Conditions: H alone, dF_U,
  dF_U_late, dF_idH, dF_U_other with pairs drawn inside the fresh set by join_3's rule (`pick_others` with no outer pool: same task, no
  shared word, sentence or stem, opposite gold on contains_word, seeded per item; the pairs stored in `diff2_setup.fresh_pairs`).
- (b) On diff_1's 200 items: `P1H`, `P1H_early`, `P1`, `P2`, `dF_U_early` (U at layers 0 to 11), `dF_U_15` (U at layer 15). `dF_U` on the 200 is diff_1's
  stored rows, read by gate: known answer 32 re-decodes it on 4 items per task with the same U map (the same token split, ridge and ρ
  prompts as diff_1) and requires diff_1's texts, a first difference allowed only at a near-tie (top-two gap below 1e-3).
- `P1H` (the review's W1, the matched control): the same vectors dF_U writes, Σ over the 16 layers of ρ T d_l (U's row form, the same
  map and ρ), added once to H's final norm's input at the deciding rows, with no write inside the body (`FinalAdd`, a forward pre-hook
  on `model.norm`; in 4.57.3 the norm is called once, after the layer loop, `modeling_olmo2.py:376, 387`). That is exactly the direct
  path of what dF_U writes. `P1H_early` is the same with the sum over layers 0 to 11, beside `dF_U_early`.
- `P1`, the logit form of dF_U in published form (a comparison), with no write into H's body: at each deciding row and step, H's logits get + U′_main · (Σ over the 16
  layers of d_l) / r_main, U′_main = main's lm_head weight times its final norm's gain (columns), d_l = n_S,l(F_out) − n_S,l(S_out) as in
  dF_U, r_main = the mean RMS of main's final-norm input at the last prompt row over the 50 held-out question prompts, the same number
  as ρ's denominator (`final_rms`). Why that scalar: dF_U adds ρ T d_l to H's residual at every layer with U′_H T ≈ U′_main and ρ =
  r_H / r_main; the direct logit effect of a residual change Δ is U′_H Δ / r_H to first order, so Σ_l U′_H ρ T d_l / r_H = U′_main Σ_l d_l
  / r_main. The first-order term of the RMS norm's projection (the part of Δ along the residual itself) is left out, as the brief's
  formula leaves it.
- `P2`, proxy tuning on body outputs: at each deciding row and step, H's logits get + U_main · n_final,main(x_F) − U_main ·
  n_final,main(x_S), U_main main's raw lm_head weight, n_final,main main's final norm, x_F and x_S F's and S's residual states after their
  last body layer at the body row matched to H's row. Those states exist at every body row: the last body layer's output, at the same
  rows (patches) as the head inputs; `Join.capture` now keeps it (`h_last`, stored in each donor state as "h") with one more forward hook.
- The logits hook (`LogitAdd`) is a forward hook on H's lm_head output. In the pinned transformers 4.57.3 (the baked venv,
  `bytegraft_bake.py:23`), `Olmo2ForCausalLM.forward` computes `slice_indices = slice(-logits_to_keep, None)` and
  `logits = self.lm_head(hidden_states[:, slice_indices, :])` (`modeling_olmo2.py:454-455`) with `logits_to_keep` 0 by default (`:421`), so
  every row's logits pass through lm_head and the row index is the token's; the final norm before it is `:387`
  (`hidden_states = self.norm(hidden_states)`). Read from the public v4.57.3 source.
- Known answers: main's 1 to 6; H's 17 and 18; 27, H alone reproduces map_1's stored texts on the 200; 32 (above); 33, 34, 36 and 37,
  P1, P2, P1H and P1H_early with S passed as both donors add exactly 0 and give H alone's tokens on 4 items per task (plumbing checks;
  their content rests on the code, the dry run's identity-body check of P1H, and the printed logit-account cosine: review N3).
- The logit-account statistic, no decoding: at the first-step deciding row of the 200 items, the cosine between H's actual logit change
  under dF_U (joined minus alone) and P1's added logits, and under dF_U_late; mean and quartiles (`logit_account`).

## Run B (`results/bytegraft/join/diff_2b`), distance and the rotation maps

- The hosts `stage1-step970000-tokens2035B` (a2105044…) and `stage1-step190000-tokens399B` (7439d5c4…), one after the other, beside F, S
  and main: 17 and 18 per host; host alone on the 200 (35: dist_1's stored host-alone texts for that host); dF_U on the 200 with the U
  map built for that host (its own ρ, its vocabulary fits' held-out errors printed); dF_U_other on the 100-item subset (join_3's pairs).
  Printed per host: the vocabulary-fit errors, ρ, the distance, and the per-tensor norms and cosines against main, by tensor kind.
- At H: 27 (H alone against map_1's stored texts); `dF_proc`, per layer orthogonal Procrustes between main's and H's landed attention
  writes over the task-format fit text (`proc_maps`: U Vᵀ of XᵀY's SVD from the moments; its held-out error and the transport cosine
  printed; the dry run checks a known non-symmetric rotation through `proc_maps`, review C2);
  `dF_Eproc`, orthogonal Procrustes with one isotropic scale between the token-embedding rows (`eproc_fit`: Q = U Vᵀ of E_mainᵀE_H's SVD,
  s = tr(Σ)/‖E_main‖², R = s Q in row form, so the applied column map sends a main residual vector to H's; the dry run checks a known
  rotation and scale); each on the 200 with its other-item control on the subset. `dF_idH` at H is diff_1's stored rows, read by true
  label (known answer 38: 200 rows, ids equal to the items).

## Sentences (frozen; the edit tasks by the strict rule; lenient and five-task numbers printed beside; paired intervals)

- (i) Fresh read (run A): "holds" when (dF_U − H alone) on the 80 fresh edit items has its interval above 0 and its mean is at least
  0.103, and (dF_U − dF_U_other) on the same items has its interval above 0; "does not hold" when the first interval holds 0 or its mean
  is below 0.052; else "partly". The same line for dF_U_late, as a note.
- (ii) Logit account (run A; replaced after the review's W1; edit tasks, 160 items): "a direct write to the final norm accounts for
  it" when (dF_U − P1H) has an interval that holds 0 or lies below 0; "the body takes part" when it is above 0; and separately "layers
  12 to 15 use what is written at layers 0 to 11" when (dF_U_early − P1H_early) has its interval above 0, else "no use of the early
  writes beyond their direct effect is shown"; beside, as comparisons, (dF_U − P1) with "proxy tuning in main's readout reaches it"
  when that interval holds 0 or lies below 0, else "… does not reach it", and (dF_U − P2) with "proxy tuning on body outputs reaches
  it" or "… does not reach it" (`logit_sentences`). P1, P2, P1H, P1H_early, dF_U_early, dF_U_15 and dF_U, each minus H alone, printed with
  fixed and broken counts, and the share of dF_U's steps whose newest row is carried (P1, P2 and P1H add nothing at a step whose newest
  row is not carried, while dF_U still writes at the earlier carried rows: review N5).
- (iii) Distance (run B), per host: "reaches" when (dF_U − host alone) has its interval above 0, its mean is at least 0.103 (half of
  diff_1's +0.206 at H, since run B decodes no dF_U at H; printed beside: review N2), and (dF_U − dF_U_other) on the subset's edit items
  has its interval above 0; "does not" when the first interval holds 0 or lies wholly below 0 (the coordinator is writing that reading
  into GRAFT: review N1); else "partly".
- (iv) Rotation maps (run B; built after the review's W2 from diff_1's amended rule, `map_line`'s clauses, with the reference +0.206 in
  place of R and without the R line, `rotation_line`): "carries" / "does not" / "partly" against 0.103 and 0.0515; a "does not" prints
  "not readable: this map does not carry main's own differences into H's" when the map's transport cosine is below 0.5; a "carries" or
  "partly" gets "above no map" or "not above no map: the gain is not the map's" from (map − dF_idH, diff_1's stored rows at H), and
  "follows the item" or "does not follow the item: the reading does not count as skill" from its other-item control; "the scoring rules
  disagree: exploratory" when the lenient numbers give another sentence.
- Per condition: right per task (both rules), fixed and broken against the host alone, texts that differ, stops at end of text,
  contains_word's Yes and No.

## What could not be built as written, or was decided

1. (iii) reads an interval wholly below 0 as "does not" (`reach_sentence`); the coordinator confirmed it and is writing it into GRAFT.
2. dF_U on the 200 is diff_1's stored rows, reproduced on 20 items by known answer 32, not re-decoded (saves about 4.5 GPU-minutes).
3. P1's first-order form follows the brief's formula, without the RMS norm's projection term; P1H is the matched control (W1).
4. P2's donor states are captured by a new hook on the donor's last body layer (the head-input capture did not keep the residual).
5. Decoded rows are written per item with progress after each, in both runs (review C1).
6. The review's notes: N1 and N2 are in (iii)'s text and print; N3 is stated beside the known answers; N4: `LogitAdd` still adds at the
   earlier deciding rows (harmless, nothing reads their logits), and the step record now keeps the last row's addition only; N5 prints
   beside (ii). None left.

## Sizing

Run A: GPU-minutes ≈ 7.5 + 1.0 + 0.5 + 0.3 + (20 + 80) · 7.9 · j / 60 + 3 · 200 · j / 60 + (6 · s + 4 · s/2) · j / 60 + 0.25, with s = 1,575 decoded
steps on the 200 items, j = 0.17 s per joined step. Terms: start, loading and main's known answers; H's loading, 17 and 18; H alone; the
U map and ρ; known answers 32, 33, 34, 36 and 37 (100 decodes); the logit account (about 3 forwards per item); P1, P2, P1H, P1H_early,
dF_U_early, dF_U_15 on 200 and the four fresh conditions on 100; fresh H alone. About 7.5 + 1.0 + 0.5 + 0.3 + 2.2 + 1.7 + 35.8 + 0.25 = 49
GPU-minutes; the plan's every-decode estimate about 41.

Run B: GPU-minutes ≈ 7.5 + 2 · (1.0 + 0.5 + 0.3 + 1.5 · s · j / 60) + (1.0 + 0.5 + 1.5 + 1.3) + 2 · 1.5 · s · j / 60, the same s and j. Terms:
start; per earlier host its loading, alone, U map, dF_U on 200 and its control on 100; at H its loading, alone, the landed-write moments
for Procrustes, the transport's first-step pass; dF_proc and dF_Eproc on 200 with their controls on 100. About 7.5 + 17.0 + 4.3 + 13.4 =
42 GPU-minutes; the plan's every-decode estimate about 32. Both with `--max-minutes 80`. Peak: four models (run B one earlier host at a
time beside F, S and main, then H), about 24 GB on the GPU plus the moments.

## Launches (each checked with `BG_DRY=1`; nothing launched; run side by side)

Run A:

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/diff_2a --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --diff2 a --joins P1,P1H,P1H_early,P2,dF_U,dF_U_15,dF_U_early,dF_U_late,dF_U_other,dF_idH --alone-from s3://pg-lineage-769063704696/results/bytegraft/join/map_1/out/decodes.jsonl --diff1-from s3://pg-lineage-769063704696/results/bytegraft/join/diff_1/out/decodes.jsonl --fresh-from s3://pg-lineage-769063704696/results/bytegraft/pair/pair_1/out/metrics.json --questions s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 80 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

Run B:

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--OLMo-2-0425-1B/snapshots/a2105044c4860b76c86d8e3e4ab5657d129d3b4b,models--allenai--OLMo-2-0425-1B/snapshots/7439d5c49253e0cf956616b511d783c0c407cb81,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/diff_2b --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --diff2 b --joins dF_Eproc,dF_Eproc_other,dF_U,dF_U_other,dF_proc,dF_proc_other --alone-from s3://pg-lineage-769063704696/results/bytegraft/join/map_1/out/decodes.jsonl --diff1-from s3://pg-lineage-769063704696/results/bytegraft/join/diff_1/out/decodes.jsonl --dist1-from s3://pg-lineage-769063704696/results/bytegraft/join/dist_1/out/decodes.jsonl --questions s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 80 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests (diff_2)

`test_diff2`: the logits hook and the final-norm hook add exactly their additions at the deciding rows, leave every other row bit-equal
(no body layer's output changes under the final-norm hook), one call per forward, and zero additions leave the logits bit-equal; on a
host whose body passes the added vectors on unchanged (`IdentityBody`: every o_proj and down_proj zero, readout lm_head(norm(h))), P1H's
logits equal dF_U's; the scaled Procrustes map recovers 1.7 Rot as R = 1.7 Rotᵀ and `proc_maps` a non-symmetric Rot as Q = Rotᵀ in row
form; every branch of (i) to (iv), (iv) by diff_1's amended rule (transport qualifier, above no map, the full other-item clause, the
lenient disagreement). `test_job_diff2a` and `test_job_diff2b` on the diff fakes (`diff_core`: main `DiffToken`, the stage-1-end
revision `NearHost`, the two earlier revisions near hosts scaled at layers 3 and 5): run A with diff_1's stored dF_U rows written by the
job's own U map and 8 fresh items in the published format; run B with dist_1's stored host-alone rows; every known answer passes, the
sentences, counts and fits are written, and no two decoded rows share a key. `test_job_diff` adds the defect check for diff_1's run.

# diff_1 (2026-11-11)

Same job file, `--joins dF_act,dF_E,dF_U,dF_U_late,dF_Upts,dF_idH,dF_act_other,dF_E_other,dF_U_other,dF_Upts_other --alone-from <map_1
decodes> --srows-from <srows_1 decodes> --ids-from <join_3 metrics> --questions <bank>` (GRAFT step 21; the coordinator's brief with its
two additions, the `Upts` map and the `wdiff` arm; the review at a80a0c783, `review_2026-11-11_diff1.md`, C1, C2, N1, N2 and N5 fixed;
then the round after audit 2026-11-11c §6, below). Built, not launched. Weight-free tests in `bytegraft_dryrun_join.py`: 113 checks, all
pass (diff_1 8). Why: map_1 (all 12 gates true) gave H alone 0.170, F_map 0.000, S_map 0.120, main_map 0.105 with text equal to H alone on
6 of 200, F_mapT 0.045, S_mapT 0.110: the replace form fails on fidelity, so this form keeps the host's own writes and adds only the
skill part.

## The join form

At the deciding rows only (`Join.row_set`, `bytegraft_join.py:685`: O's last prompt row and every generated row, among the rows both
parses match) and for each layer of the condition's set, the host's landed attention write gets an added term after its own
post_attention_layernorm: + T_l d_l[row], d_l = n_S,l(F_out_l[row_F]) − n_S,l(S_out_l[row_S]), F_out and S_out the donors' o_proj outputs
(z W_oᵀ over every head) at their body rows matched to the host's, n_S,l S's post_attention_layernorm (asserted equal to main's at every
layer at the start, gain and epsilon, review N2). No bias; the host's own attention output and norm are untouched (`Join.diff_step`, `bytegraft_join.py:755`;
`DiffHybrid`, `:368`).

The hook is a forward hook on each host layer's `post_attention_layernorm`. Its output has no consumer but the residual add: OLMo-2's
decoder layer in the version that runs, the baked venv's transformers 4.57.3 (`bytegraft_bake.py:23`; the job re-execs in that venv,
`bytegraft_venv.ensure()`), `transformers/models/olmo2/modeling_olmo2.py:250-251`: `hidden_states = self.post_attention_layernorm(hidden_states)`
then `hidden_states = residual + hidden_states`; each layer builds its own norm (review N1, read at the pinned source).

## Maps T (row form: mapped row = d R; the applied column map is Rᵀ), float64 on the GPU

- `act`: per layer, ridge with bias, X = main's landed write n_main,l(main_out_l), Y = H's landed write, over every row of map_1's
  task-format fit text (the 300 question prompts and the same 300 dev prompts, by `dev_prompts`), λ factor of {1e-6, …, 1} by the 50
  held-out question prompts; R = the linear part. Per layer: the held-out error of ridge, identity, mean predictor and the shuffled
  pairing; coverage of d (the share of ‖d‖² in the eigen-directions of main's centered fit rows holding 99% of their variance); pass
  ‖d R‖ / ‖d‖ over the 200 first-step deciding rows.
- `E`: E_main A ≈ E_H over a seeded 90% of token ids (rows), ridge 1e-9 × the mean diagonal, R = A (applied Aᵀ); the held-out 10%'s
  relative error beside the mean predictor's and a shuffled fit's.
- `U`: U′_H T ≈ U′_main, U′ = lm_head's weight times the final norm's gain by columns, the same 90% and ridge, R = ρ Tᵀ, ρ = the mean RMS
  of the final norm's input at the last prompt row in H over the same in main, on the 50 held-out prompts. The final norm is asserted
  an RMS or layer norm with a per-coordinate gain (`unembed`; OLMo-2's `Olmo2RMSNorm`, `modeling_olmo2.py:50-66`).
- `Upts` (EMB2EMB, arXiv 2503.21073): U_main A ≈ U_H on raw lm_head rows, the same 90% and ridge, R = A (applied Aᵀ). For x_H = M x_main,
  E and U recover M and Upts recovers M⁻ᵀ, which is M only when M is orthogonal. The three are assembled in `vocab_maps`; for x_H =
  M x_main it gives, in row form, R_E = Mᵀ, R_U = ρ Mᵀ, R_Upts = M⁻¹, which the dry run checks on stub models (review C2).
- `U_late`: `U` at layers 12 to 15 only; the other maps act at all 16 layers.
- Printed: whether each model's embedding and unembedding are tied, and their shapes; the agreement table on the 200 first-step deciding
  rows per layer (the mean cosine between each pair of the four mapped skill parts; the mean ‖d R‖ / ‖H's own landed write‖ per map,
  with ‖d‖ / ‖main's own landed write‖ beside).

## Conditions, on map_1's 200 word-task items in its order (the subset is map_1's F_shuffled items, asserted)

At H: H alone; `dF_idH` (the difference form with T = the identity, no map; audit §6 item 1) and `dF_act`, `dF_E`, `dF_U`, `dF_U_late`,
`dF_Upts` on the 200; `dF_act_other`, `dF_E_other`, `dF_U_other`, `dF_Upts_other` on the 100-item subset (audit §6 item 2): the same map
applied to n_S(F_out) − n_S(S_out) taken from join_3's other item of the task (its recorded pairing, `steps.items.others`, every pair
re-checked by `other_ok`: same task, no shared word, sentence or stem, opposite gold on contains_word), the donors reading that item's
prompt followed by the host's answer so far, rows matched by `Join.align` (the last line's rows, the deciding rows among them, by their
span counted from the end: join_3's own rule, so no new alignment rule), added at the same rows and layers; `wdiff` on the 200. At main
(host = main, T = the identity) on all 200 items (audit §6 item 4): main alone, `dF_id`, `wdiff` (asserted equal to F's body grafted into
main). The random controls (`dF_<map>_rand`, seeded from (map, item, layer, row)) stay in the code and the dry run, not in this launch.

## The positive control for T (audit §6 item 3; no decoding)

On the 200 items' last prompt rows, for consecutive items of a task (i, i + 1; 195 pairs), per layer: Δ_main = main's landed attention
write at i minus at i + 1, Δ_H = H's own; per map and layer the mean cosine between Δ_main R and Δ_H and the mean ‖Δ_main R‖ / ‖Δ_H‖, the
identity's beside as the floor (`transport`). Per map, `transport_cosine` = the mean cosine over the layers it acts at (12 to 15 for
U_late), in `steps.summary`.

## Known answers (each stops)

Main's 1 to 6 (unchanged); the host's 17 to 20; 24, main alone reproduces join_3's stored O texts and strict flags on all 200; 25, the
whole landed change added after the norm gives srows_1's stored deciding texts on 4 items per task, a first difference allowed only where
this decode's top-two gap is below 1e-3 (recorded); 26 and 31, main and H restored exactly after the weight-difference arm (state roots);
27, H alone reproduces map_1's stored O texts and flags on the 200; 28, each map fitted main -> main is the identity on its held-out rows
(relative error at most 1e-4; the entry-wise deviation from I printed beside, not gated; for E, U and Upts a code check, as the audit's
item 7 says); 29, S as both donors (d = 0) gives H alone's tokens on 4 items per task; 30, each random vector's realized norm equals
‖T d‖ (when random controls run).

## Scores and the sentences (frozen; in `steps.summary`; audit §6 item 5)

Every condition by the strict and the lenient rule, per task and as the mean of task means, on all five tasks and on the four edit tasks
(del_word, ins_word, sub_word, swap_word: 160 items, 80 on the subset), with paired intervals (`diff_pair`) for (condition − host
alone), (map − dF_idH), (map − its other-item control, on the subset), R = dF_id − main alone, Rw = wdiff at main − main alone, and wdiff at
H − H alone. The edit tasks by the strict rule decide; contains_word is printed apart with its Yes and No counts and enters no sentence;
all five-task numbers and the lenient reads stay on stdout and in the metrics. The rule (`map_line`, `diff_sentences`):
- R < 0.25 (half of main's edit-task skill part in dist_1, 96 against 16 of 160: 0.500): every map prints "not readable: the difference
  form does not carry the skill on main".
- Else per map, and for `dF_idH` read by the same rule as "no map": "carries" when (m − H alone) has its interval above 0 and its mean is
  at least R/2; "does not" when below R/4 or its interval holds 0; else "partly".
- A "does not" prints as "not readable: this map does not carry main's own differences into H's" when the map's transport cosine is below
  0.5 (not for `dF_idH`).
- Appended to "carries" or "partly": "above no map" when (m − dF_idH) has its interval above 0, else "not above no map: the gain is not the
  map's"; and "follows the item" when (m − its other-item control) on the subset's edit tasks has its interval above 0, else "does not
  follow the item: the reading does not count as skill" (`dF_U_late` takes `dF_U_other` as a note).
- When the same rule on the lenient numbers gives another sentence: "the scoring rules disagree: exploratory".
- `wdiff`: "not readable: the weight difference does not carry the skill on main" when Rw (edit tasks, all 200) is below 0.10 or its
  interval holds 0; else "the weight difference carries the skill into H" when (wdiff at H − H alone) on the edit tasks has its interval
  above 0 and is at least Rw/2, "it does not" when below Rw/4 or its interval holds 0, else "partly".
Printed per condition: texts that differ from the host alone, fixed and broken against it, decodes stopped at end of text, contains_word's
Yes and No. For G4's distance axis (audit §6 item 9), `diff_host.facts` holds each of the 176 body tensors' Frobenius norm in main and in
H and their cosine, and `s_landed_over_own_first_step`: per layer, S's write on H at the first step, landed over own (‖N(b + c_S) −
N(b)‖ / ‖N(b)‖ at the carried rows), the mean over the 200 items.

## What the code shows to be different from the brief

1. The self-fit gate reads the map's output on held-out rows (relative error at most 1e-4) and prints the entry-wise deviation from I
   without gating it (a ridge cannot be I entry-wise where its rows do not vary; the fakes show deviation 1.0).
2. On the fakes `act` does not carry and its transport cosine is below 0.5 (main's landed writes differ between items only by round-off
   along a direction its map drops), so its "does not" prints "not readable"; E, U, Upts and U_late carry but are "not above no map" and
   "do not follow the item" (the near host's identity does as well, and the fake's skill is the same on the other item).

## Sizing

GPU-minutes ≈ 7.5 + 6.6 + 1.9 + 4.2 + (6 · s + 4 · s/2) · j / 60 + 1.1, with s = 1,575 decoded steps per condition on the 200 items and
j = 0.17 s per joined step. Terms: start, loading and main's known answers 1 to 6; main's phase on all 200 (main alone, 25 on 20 items,
dF_id, wdiff with its state built, loaded and restored); H's loading and 17 to 20; H alone, the first-step differences with S's
first-step join and the hosts' own writes (200 items), the act fit (1,300 forwards, about 53 TFLOP of float64 moments), the token fits,
the transport and 29; dF_idH and the five maps on 200, the four other-item controls on 100; wdiff at H. About 7.5 + 6.6 + 1.9 + 4.2 + 35.9
+ 1.1 = 57 GPU-minutes. The plan's every-decode estimate is about 49, under `--max-minutes 90`. Peak about 37 GB on the GPU during the
token fits (the review's N6), about 40 GB of host memory.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/diff_1 --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --joins dF_act,dF_E,dF_U,dF_U_late,dF_Upts,dF_idH,dF_act_other,dF_E_other,dF_U_other,dF_Upts_other --alone-from s3://pg-lineage-769063704696/results/bytegraft/join/map_1/out/decodes.jsonl --srows-from s3://pg-lineage-769063704696/results/bytegraft/join/srows_1/out/decodes.jsonl --questions s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 90 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests (diff_1)

`test_diff` and `test_job_diff`. The hook, captured before and after it on the same norm: each chosen layer's output gains exactly its
addition at the chosen rows, other rows and earlier layers are bit-equal, every layer counts a call; a zero addition leaves the logits
bit-equal; the whole landed change added after the norm equals the pre-norm replace path (`PreNormReplace`); the random vector has ‖T d‖'s
norm and is fixed by its seed; through decodes, a control's vector at one (item, layer, row) is the same at two steps and two maps'
controls draw different directions (review C1, N3). `vocab_maps` on stub models (only `embed_tokens`, `lm_head`, an RMS final norm) with a
non-orthogonal Mn gives R_E = Mnᵀ, R_U = ρ Mnᵀ, R_Upts = Mn⁻¹; a swapped (X, Y) tuple or a dropped transpose would give a matrix far
from each (review C2; the comment beside the check names which assertion catches which). Token fits on synthetic anchors: for x_H = M x_main, E and U give M and Upts gives M⁻ᵀ (M for an orthogonal
M, not for a stretched one), held-out error below the mean predictor's and a shuffled fit's. The sentence rule on synthetic numbers:
carries, partly, does not, not readable (R below 0.2225), the control moving the host, and the weight difference's four branches. The job
run on `DiffToken` (the late fake with an RMS final norm) and `NearHost` (main with one MLP weight scaled by 1.01): known answers 1 to 6,
17 to 20 and 24 to 31 pass; R = 1.0; E, U, Upts and U_late carry (the host shares main's embedding and unembedding), act does not
(coverage 0); the scores, counts, fits, agreement table and sentences are written.

# map_1 (2026-11-11)

Same job file, `--joins F_map,S_map,main_map,F_shuffled,F_procrustes,F_mapT,S_mapT --nomap-from <dist_1 decodes> --questions <bank>`.
Built, not launched; the stage-1-end snapshot (9d3e4365…) is in S3. Reviewed at 5a2f0f920 (`review_2026-11-11_map1.md`); W1, C1 to C3
and the coordinator's task-format arm are in. Weight-free tests in `bytegraft_dryrun_join.py`: 105 checks, all pass (map_1 7). After
dist_1 (every earlier host's joined text unrelated strings for both donors, accuracy 0.000) and srows_1 (S_rows 0.195 against O 0.175,
99.9% of cells in the band: "a no-skill write of F's size at the answer rows does not give the gain").

## The step's three lines

1. Conventional version: model stitching: a linear map per layer fitted by least squares between the two networks' activations on the
   same text.
2. Doing it: yes, in the field's own form, once: dist_1 shows the map is the missing connection, and the closed-form fit on text holding
   no editing item is the strongest conventional comparison; it runs before any map built another way.
3. Intention: F's editing skill carried into the stage-1-end host through per-layer linear maps, with controls. Surprise: the map
   restores the join fully (word tasks at 0.5 or more). If it does, the reach of a join is set by a cheap linear fit. If it does not, the
   mismatch is not linear at the attention outputs and where it breaks is the next question.

## Design

- Host H = `stage1-step1907359-tokens4001B` (`MAP_HOST`); main (O) loaded beside it to fit and check the maps. One tokenizer, so on any
  text the two models' rows are the same positions.
- The captured tensor: each body layer's attention output, o_proj's output before post_attention_layernorm, kept by `HeadCapture`
  (`bytegraft_heads.py:99`, `out[0]`); it is the tensor the join's correction is added to (`bytegraft_join.py:265`). Fit rows: every
  row of each prompt, BOS included.
- Moments (`Moments`, `map_moments`, `prompt_moments`): nothing is kept per row; per layer X̃ᵀX̃ (X̃ = [X, 1]), X̃ᵀY, Σ‖Y‖² and the row
  count accumulate in float64 on the GPU. Sets: the 300 question fit prompts; the 50 held-out question prompts (λ is chosen here, never
  on an editing item); the shuffled pairing (main's rows of fit prompt k with H's rows of fit prompt k + 1, cyclic, a fixed permutation,
  truncated to the shorter); H to itself, fit and held out; the 200 word-task items' prompts (review C3: errors only, nothing chosen on
  them); and, after the question maps are fitted, the 300 dev prompts added to the question fit set (the task-format arm). The error of a
  map A on any set comes from its moments: ‖X̃A − Y‖² = tr(AᵀGA) − 2 tr(AᵀC) + Σ‖Y‖².
- Maps per layer: ridge (the headline), λ = c × the mean diagonal of XᵀX, c from {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1} by the held-out
  error, a choice at either edge flagged (review C1); orthogonal Procrustes (U Vᵀ of XᵀY's SVD); the shuffled map at the ridge's c; the
  self map at c = 1e-9; the task-format ridge maps (question fit prompts plus dev prompts, c chosen on the same held-out question
  prompts). Dev prompts (`dev_prompts`): 25 per task over the dev file's 12 tasks by a seed of their own, contexts only, none of the 200
  test items and none sharing a word, sentence or (for a word) stem with them (`assert_clean`'s rule), asserted after the draw (the real
  dev file holds 100 eligible per task).
- Skill directions (review W1, `skill_differences`, `coverage`, `relative_pass`): d = F's attention output − S's at the first step's
  deciding row (O's last prompt row) of each of the 200 items where both parses match it. Per layer and map set: coverage c = the share
  of Σ‖d‖² inside the eigen-directions of the fit rows' centered XᵀX that hold 99% of its trace; relative pass r = (Σ‖d A_X‖² / Σ‖d‖²)^½
  over (tr(A_Xᵀ C A_X) / tr(C))^½, C that centered matrix; for the ridge, Procrustes and task-format maps. A centered matrix whose trace is
  below 1e-10 of the uncentered one counts as 0 (rows that do not vary leave only round-off, whose eigen-directions span everything).
- Conditions on H, strict, texts stored (`host` field): H alone (the step path); `F_map`, H's attention output at every matched row (the
  join's row rule) replaced by [a_F, 1] A_l (`MappedHybrid`); `S_map` the same with S; `main_map`, main on H's own tokens, every row;
  `F_mapT` and `S_mapT` through the task-format maps; all on the 200 items; `F_shuffled` and `F_procrustes` on 100 items (20 per task by a
  seed of their own), said so in the output.
- Records (`map_readings`, `run_map`): accuracy per task and the word-task mean with intervals per condition; paired differences F_map −
  H alone (gain), F_map − S_map (skill part), S_map − H alone, main_map − H alone, F_mapT − H alone, F_mapT − S_mapT, S_mapT − H alone,
  and F_shuffled and F_procrustes − H alone on their 100 items; fixed and broken against H alone; texts that differ from H alone; F_map's
  texts equal to main's F-join text in join_3; main_map's texts equal to H alone's and to main alone's in join_3; per layer c, r, λ and
  its edge, and each map's error on the held-out question prompts and on the word-task prompts.
- Frozen readings on the word-task mean, against main's skill part and joined accuracy computed from dist_1's stored main records (0.445
  and 0.630 on these items), one sentence per map set (`map_sentence`): "the closed-form map carries F's skill into this host" when
  F − S through it has its interval above 0 and is at least half of main's skill part; "it does not" when below a quarter or its interval
  holds 0; otherwise "the closed-form map partly carries F's skill into this host". "It does not" prints as "not readable: the map does
  not pass F's skill directions (layers …)" when fewer than 3/4 of the layers where F's difference from S is not 0 have both c ≥ 0.5 and
  r ≥ 0.5 for that map set (12 of 16 when every layer counts); the other sentences stand. The task-format sentence prints under "maps
  fitted with the tasks' prompt format in the fit text (dev prompts, no labels)". "the shuffled map gives nothing" when F_shuffled − H
  alone's interval holds 0 or is below it, else "the shuffled map also raises the host: the reading does not count". Printed, not gated:
  c and r per layer for every map set, S_map − H alone and main_map − H alone, F_map's accuracy against main's joined 0.630, and the
  fidelity note when S_map (or S_mapT) − H alone's interval is below 0.
- Known answers: main's 1 to 6; H's 17 to 20; 22, the no-map all-heads join on H reproduces dist_1's stored texts and strict flags for
  this host on 8 items per task, stopping at the first difference; 23, the self maps' held-out error is at most 1e-4 at every layer, and
  H joined to itself through them gives H's own texts on 24 items, or each item that differs differs first at a token whose top-two
  logit gap in H alone is below 1e-3 (recorded; review C2).
- Memory: F, S, main and H (dist_1's peak 24 GB); six moment sets of 1.07 GB during the question fit (three freed before the dev pass);
  five map sets of 0.54 GB. About 33 GB of 46.

## What the code shows to be wrong, or decided differently

1. The identity check cannot use a λ from the grid (ridge shrinks low-variance directions), nor λ = 0 where the outputs are
   rank-deficient (the pseudo-inverse inverts round-off: 2e-3 on the fakes); the self map uses c = 1e-9 (3e-7 on the fakes).
2. The maps are fitted on main's outputs and applied to F's (the review's W1): now recorded per layer (c, r) and frozen into the
   negative sentence.
3. "12 of the 16 layers" is applied as 3/4 of the layers where F's difference from S is not 0: the same on the real model unless a layer's
   difference is exactly 0, and needed on the fakes, where only the 2 planted layers carry F's skill.
4. A layer where main's outputs do not vary would show a coverage of 1 from round-off; such a centered matrix counts as 0.

## Sizing

GPU-minutes ≈ 6 + 1.5 + 1.9 + 0.9 + 0.5 + 1.7 + 0.2 + s · (0.02 + 0.06) / 60 + s · (j + m) · (k + k_sub / 2) / 60, with s = 1,575 decoded steps
per condition on the 200 items, j = 0.17 s per joined step, m ≈ 0.02 s for the map's float64 products, k = 4 byte-donor map conditions on
200 items (F_map, S_map, F_mapT, S_mapT), k_sub = 2 on 100 (F_shuffled, F_procrustes). Terms: start and loading; main's known answers;
H's loading, distance, root, 19 and 20; 22; the skill differences (400 parses); the fit passes (1,700 forwards, about 42 TFLOP of float64
products, the solves and eigen-decompositions); 23; H alone and main_map. About 6 + 1.5 + 1.9 + 0.9 + 0.5 + 1.7 + 0.2 + 2.1 + 20.0 + 5.0 = 40
GPU-minutes. The plan's every-decode estimate is about 34, under `--max-minutes 55`.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/map_1 --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --joins F_map,S_map,main_map,F_shuffled,F_procrustes,F_mapT,S_mapT --nomap-from s3://pg-lineage-769063704696/results/bytegraft/join/dist_1/out/decodes.jsonl --questions s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 55 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests (map_1)

`test_map`, `test_job_map` and `test_job_map_mark`, on the map fakes: `MapToken` (main) and `MapBolmo` (S, F) with a head that writes KEY
at the planted layers, from coordinate 1, so main's attention outputs vary along F's skill direction. The coverage rule on hand-built
layer records (12 of 16 passing stands, 11 prints "not readable" with the layers, a positive sentence is untouched, layers with no
difference are not counted). Readings on hand-built records (the shuffled map raising the host; the fidelity note; the task-format
sentence under its label). `FoldHost` (registered input): the ridge map fits main's outputs and passes F's skill directions (c and r 1)
but F's KEY write lies beyond the fold: "it does not", readable. The job run on `RotatedHost` (registered input): the no-map join gives
unrelated text (22 reproduces it), the ridge, task-format and Procrustes maps restore the F join's text on every item, S_map, S_mapT,
the shuffled map and main_map do not raise the host, both sentences carry, the shuffled map gives nothing, known answers 1 to 6, 17 to
20, 22 and 23 pass; then a stored no-map text that differs stops the job (22, registered failing input). The job run on the MARKED fakes
(review W1's registered input): main's writer reads a coordinate that only the byte 'f' sets and no module writes, so main writes along
F's skill direction on the dev prompts and never on the question prompts: the question maps' coverage is 0 at the skill layers and
"not readable: the map does not pass F's skill directions (layers 4, 10)" prints, while the task-format maps pass it and carry F's skill.

# dist_1 (2026-11-11)

Same job file, flag `--host-revision` (`GRAFT.md` "First steps" item 19). Built, not launched; the three earlier checkpoints are not
seeded yet. Reviewed at 458d050cf (`review_2026-11-11_dist1.md`): W1 and C1 are in, as the coordinator decided. Weight-free tests in
`bytegraft_dryrun_join.py`: 105 checks, all pass (dist_1 6, srows_1 5).

## The step's three lines

1. Conventional version: compare the two networks' representations (CKA) across checkpoints, or stitch them with a trained layer.
2. Doing it: not the similarity score; the direct measure, once, because the standing objection to every join result here is that this
   pair was built to be patchable.
3. Intention: the join's gain on the word tasks as a function of how far the host is from the donor's base, in training steps.
   Surprise: the gain holds for a host at half of training. If it holds, the next host is an unrelated network with a small map. If it
   falls quickly, the map between two bodies is the missing connection, and the next step compares a closed-form map with connections
   found by agents on the nearest host where the no-map join fails.

## Facts (the hub's API for `allenai/OLMo-2-0425-1B`, read 2026-11-11; metadata only)

- 268 branches, no tags: `main`; 195 `stage1-step<N>-tokens<T>B` (step 0 to 1,907,359, 0 to 4,001B tokens; SPEC.md's 195 holds); and
  24 per `stage2-ingredient{1,2,3}-step<N>-tokens<T>B` (step 1,000 to 23,852, 3B to 51B tokens).
- `main` is commit a1847dff35000b4271fa70afc5db10fd29fedbdf (the pin, `bytegraft_models.py:26`). Its two safetensors' sha256 differ
  from every branch's, `stage2-ingredient3-step23852-tokens51B`'s included, while the safetensors headers (names, shapes, F32, offsets)
  are equal. The model card says the 1B's stage 2 is one 50B run, ingredient 3, not merged (ingredients 1 and 2 exploratory). So no
  public revision is main byte for byte; main's steps are taken as 1,907,359 + 23,852 = 1,931,211. Stage-2 checkpoints exist between
  stage 1's end and main (ingredient 3: 24, step 1,000 to 23,852).
- Every revision read has main's `config.json` (oid 0e6dffcd…: `Olmo2ForCausalLM`, 16 layers, 16 heads, width 2048, float32) and
  tokenizer files (`tokenizer.json` oid 5fe17212…), and the same two shards: 4,983,360,992 + 956,326,560 bytes (5.94 GB, F32).

| host | revision | commit | steps | share of main's |
|---|---|---|---|---|
| main | `main` | a1847dff35000b4271fa70afc5db10fd29fedbdf | 1,931,211 | 1.00 |
| stage 1's end | `stage1-step1907359-tokens4001B` | 9d3e43659f00c17e6da23cf32333afd1fc39fa1a | 1,907,359 | 0.99 |
| 50% | `stage1-step970000-tokens2035B` | a2105044c4860b76c86d8e3e4ab5657d129d3b4b | 970,000 | 0.50 |
| 10% | `stage1-step190000-tokens399B` | 7439d5c49253e0cf956616b511d783c0c407cb81 | 190,000 | 0.10 |

Stage 1's end replaces the 1,740,000 host (the coordinator's decision): main against it is stage 2 alone, and the two stage-1 hosts
against it are training steps alone.

## Seeding (not run)

`SEED_REPOS="allenai/OLMo-2-0425-1B@stage1-step1907359-tokens4001B,allenai/OLMo-2-0425-1B@stage1-step970000-tokens2035B,allenai/OLMo-2-0425-1B@stage1-step190000-tokens399B" SEED_TAG=dist_1 bash infra/aws_pg/seed_launch_cpu.sh`

`seed_weights_cpu.sh:66-68` splits `repo@revision` and calls `snapshot_download(repo, revision=...)`, so each lands in the HF cache as
`hub/models--allenai--OLMo-2-0425-1B/snapshots/<commit>/` beside main's, and `:85` syncs it to `s3://pg-lineage-769063704696/weights/hf/`.
17.8 GB downloaded; about 35.6 GB in S3 (the seeder stores blobs and snapshots as two copies, `run_job.sh:210-213`).
`bytegraft_models.load(key, revision=<commit>)` (`bytegraft_models.py:58-64`) reads `snapshots/<commit>`; a missing snapshot raises
(`:50-55`).

## Which snapshots a job syncs

`run_job.sh:221-223` syncs, for each comma-separated `--weights` entry m, `--include "hub/$m/*"` with blobs excluded; `pg.py` passes the
list through unchecked (`PG_WEIGHTS_INCLUDE`, `pg.py:95`). So an entry may be a path below the model's folder:
- main alone: `models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf`. `aws s3 sync --dryrun` with that rule
  lists main's 12 snapshot files and nothing else; `models--allenai--OLMo-2-0425-1B` lists the same plus `trees/<commit>.json`, and after
  the seed would add the other three snapshots (17.8 GB, about 100 s at run_job's measured 171 MB/s).
- dist_1: the four snapshot paths, named one by one (in the launch command below).
Every other job that names `models--allenai--OLMo-2-0425-1B` should name main's snapshot path once the seed has run.

## What assumed the host is main (`bytegraft_join.py`)

- S's body equals O's (asserted for main): at an earlier host the S join replaces the host's head writes with main's (S's body is
  main's, on S's byte parse), and so, to first order, does the F join. Hence the reading on the skill part (below).
- Known answers 1 (O's stored published rows), 3 (heads_1's readout), 4 (O + P0's root) and 10 (join_3's records) are main's and run on
  main only.
- heads_1's order (fitted with main) decides only top32 and top64; dist_1 joins every head.
- The geometry and O's o projections are read at construction: `as_host` swaps the host's model and o projections in and asserts the
  geometry. O's tokenizer is main's snapshot's; the files are equal at every revision (hub oids; not asserted, review N1).

## Design

- Items: join_3's 200 word-task items (`--sample join2 --items-from <join_3 decodes> --ids-from <join_3 metrics> --per-task 40
  --strict --earlier-strict`, the ids asserted equal to join_3's 480 before the word tasks are kept), strict.
- Hosts (`--host-revision`, main first, names from `HOST_REVISIONS`): main's decodes are the main loop's (O_plain, O, all, S; F's record
  is join_3's, not decoded; no O + P0), and known answer 10 compares O_plain, O, all and S with join_3's stored strict texts and flags
  item by item, stopping at the first difference. Then each earlier host (`run_dist`) is loaded beside F, S and main, checked, decoded
  alone (the step path), joined to F (every head, every matched row) and joined to S, and freed before the next.
- Per host: accuracy with intervals per condition; gain = joined to F − alone, skill part = joined to F − joined to S, and S join −
  alone (what main's attention outputs give the host), each paired (2,000 draws per task, the mean over the five tasks); items whose
  tokens differ from the host alone; the F and S joins' landed size ‖N(b + c) − N(b)‖ over the host's own ‖N(b)‖ at the carried rows
  (mean over layer-steps, `own_size`); the distance from main, sqrt(Σ‖W_host − W_main‖² / Σ‖W_main‖²) over the 176 body tensors in
  float64 on the GPU; the share of main's steps.
- Readings (frozen, on the word-task mean, `dist_readings`; review W1, the coordinator's decision). The deciding sentence is on the
  skill part against main's skill part: "the join carries F's skill at this distance" when its interval is above 0 and it is at least
  half of main's; "it does not at this distance" when it is below a quarter of main's or its interval holds 0; otherwise "the join
  partly carries F's skill at this distance". When the skill part's interval holds 0 while the gain's is above 0, "(the S join gains as
  much: main's writes, not F's skill)" is added. Beside it, labelled "gain over the host alone (includes what any main-body donor
  gives)", the same rule on the gain against main's gain ("the join works / fails / partly works at this distance"). Review C1: the
  paired intervals of (host's skill part − half of main's) and (− a quarter of main's), on the same items and draws, are recorded and
  printed beside; the sentences stay on the rule. No reading when main's value is not above 0.
- Not gated, printed: the host alone on the word tasks and its first-token accuracy on the first 50 pair_1 questions (`--questions`),
  since an early checkpoint can be weaker in every respect and a low gain there means less.
- Known answers: main's 1 to 6 and 10; per earlier host, 17 its tensor names and shapes equal main's, 18 its state root differs from
  main's, 19 its own heads as the donor give its own tokens, 20 the empty head set gives its own tokens (20 items each); a failure stops.
- `--max-minutes` (60) now reads an estimate of every decode after the plan (review): the joined decodes of every host, O_plain and O
  on main and O on each earlier host at 0.02 s per step, F at 0.055 s per byte where decoded, O + P0 where decoded, and the earlier
  hosts' known answers 19 and 20.
- Memory: F, S and main stay on the GPU, one earlier host beside them (join_3's peak 19.1 GB for F, S and O; plus 5.9 GB: about 25 GB of
  the L40S's 48). Host memory: join_3's 17.9 GB plus one 5.9 GB copy for the state root.

## Sizing

GPU-minutes ≈ 6 + 1.5 + H · (2 · s · j + 0.02 · s) / 60 + 0.5 + (H − 1) · (1 + 2 · 20 · 7.9 · j / 60), with H hosts, s = 1,575 decoded steps
per condition on the 200 items (join_3's strict word-task decodes: O 1,566, all 1,579, S 1,569), j the joined step (join_3: 0.15 s in
its known answers, about 0.17 s in its main decodes). Terms: start and loading F, S and main; main's known answers 1 to 6; per host the
F and S joins and the host alone; main's O_plain; per earlier host its loading, distance and root, and known answers 19 and 20. H = 4,
j = 0.17: 7.5 + 37.8 + 0.5 + 5.7, about 51 GPU-minutes. The plan's every-decode estimate is about 41, under `--max-minutes 60`.

## Launch (checked with `BG_DRY=1`; nothing launched; seed first)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--OLMo-2-0425-1B/snapshots/a2105044c4860b76c86d8e3e4ab5657d129d3b4b,models--allenai--OLMo-2-0425-1B/snapshots/7439d5c49253e0cf956616b511d783c0c407cb81,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/dist_1 --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --joins all,S --host-revision main,stage1-step1907359-tokens4001B,stage1-step970000-tokens2035B,stage1-step190000-tokens399B --questions s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 60 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## What the design or the checkpoints qualify

1. Main's step count is inferred from the card, since no branch is main byte for byte.
2. At an earlier host the S join carries main's writes, not the host's own; the skill part reads F's skill over them, and S join −
   alone is itself a measure of what main's attention outputs give the host.
3. The tokenizer files are taken equal from the hub's oids (review N1); the snapshot's files are not checked against the hub's sha256
   (N2).

## Tests (dist_1)

`test_dist` and `test_job_dist` in the dry run, on join_4's context fake. Readings on hand-built values (works, partly, fails by
interval and by size, no reading when main's value is not above 0). A host identical to main gives main's texts, tokens and record
exactly at distance 0, and its equal state root makes known answer 18 fail (registered input); main and the twin read "the join
carries F's skill at this distance", main's skill part minus a half of its own is 0.5. `PermutedQuoteToken`, the host with its residual
coordinates permuted (KEY and coordinate 3 swapped in every weight, gain and the readout), gives main's tokens alone, passes its
own-heads and empty known answers, has another root at distance 0.436, and reads "it does not at this distance", its gain "fails"
(registered input). `SideHost` (review W1's registered input), whose answer reads the coordinate main's bias head writes and whose own
bias head writes nothing, misses alone and is answered by the S join as much as by the F join: "it does not at this distance (the S
join gains as much: main's writes, not F's skill)", its gain "works", S join − alone 1.0. The job run: main and the 10% revision (the
permuted fake), main's known answers 1 to 6 and 10, the host's 17 to 20, word tasks only, the readings, the records, every decode in
the plan, printed sanity scores, the host's decodes stored with its name.

# srows_1 (2026-11-11)

The same job file, `--joins deciding,S_rows --deciding-from <join_4 decodes>`, on main only, its own launch beside dist_1.
`AUDIT_2026-11-11b.md` §1: join_3's `S_scaled` was matched per layer on the norm summed over all carried rows; the deciding rows (the
last prompt row and the generated rows), which carry 0.93 of the gain in join_4, hold under 1% of that size, so the control's size at
the rows that matter was never matched; and its fall below O under strict scoring was a format effect (the right word without its
leading space).

## Design

- Items: join_3's 200 word-task items, strict, as dist_1's. Conditions: O alone (O_plain and the step path), `deciding` (F's writes at
  the deciding rows only, join_4's row set) and `S_rows`. F's record is join_3's, not decoded; no O + P0.
- `S_rows` (`RowScaledHybrid`): at the deciding rows only, the S correction s = (z_S ∘ E) W_Sᵀ − (z_H ∘ E) W_Hᵀ, scaled per layer, per
  step and per row by its own k so that its landed change at that row, ‖N(b_r + k s_r) − N(b_r)‖, equals the F join's at that row in the
  same forward (`match_k` on one row: the same bisection, 20 halvings on [0, 1,000]); the other rows keep the host's own attention
  output. Recorded per (row, layer, step) cell: k, the target, the achieved ratio, saturation.
- Known answers: main's 1 to 6 and 10 (O_plain and O against join_3), 13 and 14 (the row-set identities), and 21: `deciding` reproduces
  join_4's stored strict texts and both flags on the 200 items, item by item, stopping at the first difference (join_4's decodes hold
  all 200, deciding strict 0.625).
- Records (`srows_summary`): accuracy with intervals for O, deciding and S_rows under the strict read and the lenient one (the text
  before the first quote, stripped, against the stripped gold; the audit's read); paired differences S_rows − O, deciding − O and
  S_rows − deciding under both; over the cells where F lands something, the share inside [0.8, 1.25], the share saturated, and the
  ratio's and k's percentiles.
- Frozen readings (`srows_readings`; every sentence whose rule holds prints): "a no-skill write of F's size at the answer rows does not
  give the gain" when S_rows − O's interval holds 0 or is below it under both reads and at least 0.9 of the cells are inside the band;
  "it gives part of the gain" when S_rows − O's interval is above 0 under either read, with the share of deciding's gain per read; "the
  control could not be matched" when fewer than 0.9 of the cells are inside the band.

## Sizing

GPU-minutes ≈ 6 + 1.5 + 1.5 + 2 · 0.02 · s / 60 + s · j / 60 + s · (j + 16 · r · 22 · t) / 60, with s = 1,575 steps, j = 0.17 s, r the mean
count of deciding rows per step (about 4.4: the last prompt row plus the generated ones, 7.9 steps per item), t about 80 µs per
one-row norm evaluation with its read-back (22 per cell: target, 21 bisection points and the check). Terms: start and loading;
known answers 1 to 6; 13 and 14; O_plain and O; deciding; S_rows with its bisection (about 0.12 s per step). About 6 + 1.5 + 1.5 + 1.0 +
4.5 + 7.6 = 22 GPU-minutes. The plan's every-decode estimate counts S_rows at j (about 10), under `--max-minutes 30`.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/srows_1 --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --joins deciding,S_rows --deciding-from s3://pg-lineage-769063704696/results/bytegraft/join/join_4/out/decodes.jsonl --max-minutes 30 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests (srows_1)

`test_srows` and `test_job_srows`, on join_4's late fake (F's writes at the deciding rows carry the answer). Readings on hand-built
differences (no gain; part of the gain with the share per read; unmatched alone and beside part of the gain). The plain late fake:
its no-skill donor writes what the host writes at the deciding rows, so every cell saturates at k = 1,000 and "the control could not be
matched" prints (registered input: a row's target cannot be reached). `FaintLateBolmo`, whose no-skill donor writes KEY at 0.01 at its
planted heads: every cell inside the band, S_rows solves every item under both reads, and "it gives part of the gain (share of
deciding's gain: strict 1.00, lenient 1.00)" prints (registered input: the no-skill donor's direction at the deciding row carries the
answer). The job run: known answers 1 to 6, 10, 13, 14 and 21, word tasks only, both reads, the differences and cells; then a stored
deciding text that differs stops the job at that item (known answer 21, registered failing input).

# pair_1 (2026-11-11)

Same job file, `infra/aws_pg/jobs/bytegraft_join.py`, flags `--items-only` (phase 1) and `--sample pair --items-b --exclude-from
--per-task 20 --strict --joins all,S --n-questions 400 --max-minutes 60` (phase 2); the question set's builder is a new module,
`infra/aws_pg/jobs/bytegraft_jeopardy.py`. Weight-free tests in `infra/aws_pg/jobs/bytegraft_dryrun_join.py`: 122 checks, all pass
(join_1 28, join_2 20, join_3 16, join_4 9, pair_1 14, dist_1 6, srows_1 5, map_1 7, diff_1 9, diff_2 8). Plan: the
coordinator's message of 2026-11-11 after `FEASIBILITY_pair2_2026-11-11.md` sections 1, 5 and 6. Nothing launched.

## The step's three lines

1. Conventional version: score both parents and the merged system on a benchmark where each parent leads, as model-merging papers do.
2. Doing it: yes, once, in that form, because "above both parents" is the field's own claim and the 1B pair's published table has the gap.
3. Intention: nobody has shown a run-time join of a byte model and a token model scoring above both on a two-skill task set. Surprise:
   the all-heads join keeps the host's lead on the question set (join_3 showed the joined text follows the donor, so I expect it to fall
   to F's level). If it falls, that is the selective-join problem (carry what gives CUTE without what costs the questions), the first
   search problem for many agents, read against a black-box search at an equal number of evaluations. If it keeps the lead, the next run
   measures the two-set margin at a size that resolves it.

## The question set (phase 1, `--items-only`)

- Source: `soldni/jeopardy` at revision `aebec90f5249`, config `mosaicml_gauntlet`, split `train`, the config's one parquet file
  (`bytegraft_jeopardy.fetch`: the file is found in the repo listing at that revision and read whole, after `hf_online_setup`).
- Schema: OLMES `oe_eval/tasks/oe_eval_tasks/jeopardy.py` `_process_doc` reads `context`, `continuation` and `category`, splits
  `context` with `(.*?):\s*(.*)` into the category and the question, and takes `continuation` as the answer; the dataset card lists the
  columns category, air_date, question, value, answer, round, show_number, context, ee-question, ee-continuation, ee-category,
  continuation, id, og-category, mosaicml_gauntlet (both read 2026-11-11). The builder asserts the three fields OLMES reads.
- Drops, counted by reason in `items_report.json`: an answer holding a double quote, a newline, empty, or longer than 40 bytes; a context
  with no category. 400 items by a fixed seed from the rest, in that seeded order.
- Prompt: k shots, each `Category: <c>\nQuestion: <q>\nAnswer: "<a>"`, then the item's block ending `Answer: "`, blocks separated by
  a blank line. Two variants hold the same items in the same order: `jeopardy_items_5shot.jsonl` and `jeopardy_items_3shot.jsonl`, the
  3-shot prompt using the first three of the item's five shots. Shots are drawn by a seed of their own per item from the rows not drawn
  as items (so no test item's answer appears in any prompt), never one whose normalized answer equals the item's.
- Quoting: the answer is not padded with spaces inside the quotes. The bank pads CUTE's words and strings (`" alphabet "`, the published
  task's own format) and leaves its "Yes"/"No" answers unpadded (`infra/pg/bytegraft_items.py:60`); a Jeopardy answer is free text that
  both models read in running prose as `"Copernicus"`, and neither tokenizer needs the padding. The strict target is then gold + `"`,
  as `bytegraft_score.closing` gives for a gold with no leading space (`infra/pg/bytegraft_score.py:202-204`).
- Gold: the dataset's `continuation` with edge whitespace removed (a leading space would make `closing` expect ` "` where the format
  writes `"`); the raw string is kept in the item's `word_or_sentence`, and the report counts the golds that changed. The category is in
  `stratum`. The items have the bank's seven fields, so `bytegraft_items.load_set` reads them.
- Report: rows, drops by reason, usable rows, the shot pool, the gold's length in bytes and in O's tokens (by `allenai/dolma2-tokenizer`,
  OLMo 2's, from the pinned snapshot), and per variant the prompt's length in bytes and in O's tokens (5th, 50th and 95th percentiles
  and the maximum) and three full prompts. The main run takes one file (`--items-b`) and its first N questions (`--n-questions N`), so
  the shots and N are chosen from these lengths.

## Phase 2 (`--sample pair`)

- Items: CUTE, 20 published items per task (240) in `published_sample`'s seeded order under its dev rule (no word, sentence or stem of a
  dev item; heads_1's fit items are dev items), none of join_2's 600 (`--exclude-from` join_2's `decodes.jsonl`; asserted); the question
  rule of join_2 (question 5's words) is not applied, there being no match connection, so the CUTE words keep the published lengths. The
  questions: the banked file whole (`--items-b`), read from S3; the run never touches the hub.
- Conditions on both sets: O alone (`O_plain`, `O`); F alone (`decode_strict`); `all`; `S`; and whatever else `--joins` lists (`top64`,
  `context`, `deciding`, `deciding_late`, `deciding_early`). No match connection, no O + P0.
- Scoring, CUTE: every decode runs to len(gold + closing quote) bytes and is scored strictly, as join_3 (exact there).
- Scoring, questions (review of 2026-11-11): every condition decodes until its first closing double quote or 48 bytes of answer,
  whichever comes first, so a right answer written longer or with an article is read whole. The token model and the joins stop after
  the first token whose bytes hold a double quote, at a token outside the byte map, or once 48 bytes are out (`Join.decode(quote_at=)`,
  and `token_decode_quote`, `token_decode`'s generate call with `QuoteStop`); F runs `run_decode` with a 48-byte bound and
  `StopAfterQuote`, a logits processor that keeps only the end-of-text class after a step writes the quote. Stored per row: the full text,
  `answer` (the text before the first quote), `closed` (a quote came within the bound), `strict` (closed and the answer equals the
  stripped gold), `normalized` (closed and SQuAD's rule: lower case, punctuation, the articles a, an, the and extra spaces removed, on
  both; the headline); also `correct` (= strict) and `correct_old`. An answer with no closing quote is wrong under both flags, also when
  it ended at an end-of-text token right after the gold (review W2); `results.pair.unclosed_flag_changed` counts, per condition and flag,
  the items this requirement turns from right to wrong.
- Multi-byte characters (22 of the 400 banked prompts hold curly quotes): every row is matched by byte span, never by character. F's
  and S's parses read one id per UTF-8 byte (`bytegraft_lib.py:353-358` through `bytegraft_score.py:70-74`, which asserts the byte
  rule), their rows' spans come from the boundary positions over those ids (`bytegraft_heads.py:210-215`), and the generated bytes extend
  them byte by byte (`bytegraft_join.py:637`). O's rows' spans are each token's raw bytes from the vocabulary
  (`bytegraft_heads.py:218-224`, `bytegraft_score.py:241-248`), and `Join.decode` asserts that O's tokens give the prompt's exact UTF-8
  bytes (`bytegraft_join.py:628`), so a tokenizer that normalized a character would stop the job (review N4). `row_map` (`bytegraft_heads.py:227-230`) pairs
  equal byte spans.
- Records (`results.pair`), each set under its own scoring: accuracy with intervals per condition (per task on CUTE); paired differences
  with intervals O − F and, per join, join − F and join − O (S − O among them); fixed and broken against O; items whose tokens differ
  from O; the share of items whose last prompt row is closed in both parses (from `all`'s first step). The generic join tables read the
  CUTE side.

## Frozen readings (paired bootstrap, 2,000 draws; `pair_readings`)

G1, on the questions' O − F: "the token model leads on the questions in this format" when at least 0.04 with its interval above 0. The
published gap, 76.4 against 69.6 (Bolmo paper v2 Table 2), is on the rank-choice form (`jeopardy:rc::gen2mc:xlarge`, `allenai/jeopardy-gen2mc`,
scored by likelihood), a different measure from this run's free generation; the job prints both side by side, labelled so
(`results.pair.published_rank_choice`, `summary.questions_free_generation_vs_published_rank_choice`). Above
0.25 "F's decode on this format is suspect" and no reading; else "no token-led gap here" and no G2. Per join other than S: G2 "the join
keeps the host's lead" when join − F on the questions has its interval above 0 and join − O its lower end above −0.04; "the join gives
the host's lead away" when join − O has its interval below 0. Both can hold (join − F above 0, join − O below 0 with its lower end
above −0.04): then both print, followed by "(both hold: above F, below O)" (review W1). G3 "the byte model's skill carries on fresh items" when join − O on CUTE
has its interval above 0. G4: S − O within ±0.04 on both sets, else every G2 and G3 sentence carries "(control moved)". Not gated: the
two-set mean of each condition and of the better parent per set.

## Known answers

join_3's that apply on the CUTE side: 1 to 6, 7 (F's `decode_strict` text and strict flag against `items_bases.F.parquet` where it has
the item), and the row-set identities (13, 14) when a row-set join is listed. On the questions: 15, O's own heads as the donor give O's
tokens on 24 items; 16, the empty head set gives O's tokens on those items. Every question prompt is parsed by F and S in the joined
decodes (a parse that does not settle raises); the share whose last prompt row is closed in both is recorded, not gated.
`--max-minutes` (pair_1: 60) stops the job after the plan when its estimate of the joined decodes is above it. The estimate takes each
decode's steps as its gold's token count (the closing quote included) at the joined step measured on the known-answer items, a question
step scaled by O's mean prompt rows over the questions divided by that over the known-answer items, both counted at the plan (review
C1; `plan.question_step_scale`).

## What the design or the dataset qualifies

1. Table 2's Jeopardy (76.4 against 69.6) is the rank-choice task `jeopardy:rc::gen2mc:xlarge` on `allenai/jeopardy-gen2mc`, scored by
   likelihood (`RESEARCH_bolmo.md:277`), not OLMES's generation task on `soldni/jeopardy`. The join scores free-running text only, so the
   published gap is for another format; G1 tests whether a gap exists in this one.
2. The questions' decodes now run to the model's own closing quote (bound 48 bytes), so an answer longer than the gold is read whole;
   a decode that reaches 48 bytes, or ends, without a quote is scored wrong and counted (`closed_share` and `unclosed_flag_changed` per
   condition).
3. The feasibility estimate charges Jeopardy steps at CUTE's 0.172 s; a five-shot question prompt is about three times as many bytes
   (CUTE's published prompts: median 309 bytes, 96 rows), and a joined step's cost grows with them.

## Sizing (a formula; the items report gives r)

GPU-minutes ≈ 10 + J · (4 + 2.9e-5 · r · N · s) + 1.3 + 9.5e-6 · r · N · s, with r O's rows per question prompt, N questions, s decoded
steps per question, J joined conditions. The terms: 10 for start, loading and known answers; 4 per joined condition for CUTE's 240 items
(about 1,300 steps at join_3's 0.18 s); a joined question step at 0.18 s × r / 105 (CUTE's prompts: median 96 rows, mean 105, 309 bytes);
O's two decodes and F at 0.02 s × r / 105 per step. s is the answer's tokens plus the closing quote: about 5 when the answer is the
gold's length; decoding to the quote adds steps only where an answer runs longer than the gold, at most to the 48-byte bound (about 13
tokens, so s ≤ about 14). Example, r = 250 (five shots, assumed), N = 320, s = 5: 10 + J · 15.6 + 5.1, so 46 for two joined conditions (O,
F, `all`, `S`) and 77 for four; with r = 160 (three shots, assumed), 36 and 56. Measured by the items report (five shots): r = 207
(median; 188 to 226), so for the launch below (J = 2, N = 400, s = 5): 10 + 2 · 16.0 + 1.3 + 3.9, about 47 GPU-minutes.
`--max-minutes 60` stops the job after the plan's measured estimate.

## Launch (both checked with `BG_DRY=1`; phase 1 ran, exit 0; phase 2 not launched)

Phase 1, a CPU instance (the env AMI runs on CPU types; `plenum_agg_launch.sh:107` launched r7i and m7i through `pg run --no-weights`;
`run_job.sh` lets `nvidia-smi` be absent), only O's tokenizer synced:

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type m7i.large,m6i.large,c7i.xlarge --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/bank/jeopardy_1 --args " --out /work/out --items-only --jeopardy-repo soldni/jeopardy --jeopardy-revision aebec90f5249 --jeopardy-config mosaicml_gauntlet --n-questions 400"`

Phase 2:

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/pair/pair_1 --args " --out /work/out --sample pair --per-task 20 --strict --joins all,S --items-b s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --n-questions 400 --max-minutes 60 --exclude-from s3://pg-lineage-769063704696/results/bytegraft/join/join_2/out/decodes.jsonl --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

Review of the diff: `studies/bytegraft/review_2026-11-11_pair1.md` (W1, W2 fixed; C1 fixed; C2 and N1 to N7 open, N4 in by the
assertion above).

## Tests

`test_pair` and `test_job_pair` in the dry run. A fake parquet of the real schema (the card's 15 columns), 31 rows of which 28 are usable: 18 distinct
answers, 9 that all normalize to "moon" (duplicate answers among shots), one answer with a double quote, one longer than 40 bytes, one with
a newline, one with spaces around it; one question with curly quotes (the second item in the seeded order). Checks: the three drops counted; 12 items with five shots, none the item's answer or one
normalizing to it, a "moon" item among them; the item's block last, ending `Answer: "`; the gold stripped and the raw kept; the 3-shot
variant holding the same items in the same order with the first three shots; the question flags (answer, strict, normalized on case,
punctuation, articles and spaces, closed); an answer equal to the gold with no closing quote wrong under both (registered input, W2) and
the count of such changes per flag; a question with curly quotes decoded as the ASCII one, and a tokenizer that changes their bytes
stopping the decode (registered input); a fake O that answers "the moon" for the gold "Moon", read whole by the quote-bounded decode and
scored right by normalized match where the old cut at the gold's length stopped at "the m" (registered input), the plain generate path
stopping at the same quote; `StopAfterQuote` leaving the last prompt byte's step alone and ending F's decode after the quote; the readings
on hand-built flags: the join keeping the lead and carrying CUTE, giving the lead away, a moved control, F leading ("no token-led gap
here", registered failing input), O − F of 1.0 ("F's decode on this format is suspect", registered failing input), and on 400
questions the join above F and 6 below O, both G2 sentences with "both hold" (registered input, W1). Job runs: the
items-only phase on the fake parquet (both variants, the same 12 items in the same order, the report per variant, no known answer run),
then the pair run on the 5-shot file's first 8 questions beside fake CUTE items, four of which an earlier run held (known answers 1 to 7,
15, 16; none of the earlier items; every question row with its text, answer, strict, normalized and closed flags; contrasts on both
sets; readings, two-set means, the closed share and the count W2 changes per condition, no row right while unclosed, the published
rank-choice numbers printed beside the measured ones; the last prompt row's closed share; no O + P0; the curly-quote question decoded by
every condition, F and S parsing it in the joined decodes; the plan's question step scale from measured prompt rows). The CUTE side's reproductions (known answers 1 and 7) pass unchanged.

# join_4 (2026-11-11)

# join_4 (2026-11-11)

Same job file, `infra/aws_pg/jobs/bytegraft_join.py`, with flags `--sample join2 --items-from <join_3's decodes.jsonl> --ids-from
<join_3's metrics.json> --per-task 40 --strict --earlier-strict --localize --joins all,context,deciding,deciding_late,deciding_early`;
the earlier jobs' paths are unchanged without them. Weight-free tests in `infra/aws_pg/jobs/bytegraft_dryrun_join.py`: 73 checks at
the time, all pass (join_1 28, join_2 20, join_3 16, join_4's pieces 6, join_4's job runs 3). Plan: the coordinator's message of 2026-11-11 after
join_3 (strict 12-task means O 0.227, joined 0.456; the other-item join's text follows the other item on 397 of 480 items). Not launched.

## The step's three lines

1. Conventional version: activation patching by position and by layer, to localize where an effect enters.
2. Doing it: yes, once, as a fork between two readings with different next steps.
3. Intention: if F's writes on the context rows alone give most of the gain, the host's own deciding rows compute the answer from the
   donor's writes on the prompt, and agents can look for the named variables there (this would surprise me). If the deciding rows alone
   give it and the last four layers suffice, the join is F's answer read through O's unembedding and the wholesale join at 1B is not
   built on further. If the deciding rows need layers 0 to 11, O's MLPs compute on F's states.

## Items and scoring

join_3's 480 items: read from join_3's `decodes.jsonl` (its records of O's step path, in its order; 40 per task, so the seeded cut keeps
all) and asserted equal to join_3's `metrics.json` `steps.items.ids`. Strict scoring with both flags and the strict texts stored, as in
join_3. F's records (strict text and both flags) are join_3's (`--localize`: no F decode); no O + P0.

## Row sets and conditions

- At each step, on the host's rows: DECIDING = O's last prompt row and every generated row; CONTEXT = every row before the last prompt
  row (`Join.row_set`, `bytegraft_join.py:485-488`). The last prompt row is row n_prompt − 1, n_prompt the length of BOS plus the
  prompt's tokens (`bytegraft_join.py:566-567`); its output is the first answer token. A carried row is, as before, a row matching both
  F's and S's parses; the row set restricts which of them are carried, the rest keep O's own attention output. At every step of every
  row-set condition the job asserts that the context and deciding rows partition the carried rows.
- Conditions: O alone (`O_plain`, `O`); `all` (every carried row, every layer); `context` (context rows, all 16 layers); `deciding`
  (deciding rows, all 16 layers); `deciding_late` (deciding rows, the heads of layers 12 to 15); `deciding_early` (deciding rows, layers
  0 to 11). `rows_empty` and `late_plus_early` serve known answers 13 and 14 only.

## Records and frozen readings

- Per condition, under both rules (`results.scoring.strict`, `.old`): accuracy per task and the two means with intervals; paired
  differences with intervals against O alone and against `all` (`localize.<group>.differences`); fixed and broken against O
  (`paired`); items whose tokens differ from O alone (`tokens_differ_from_O`); the share of rows carried (`results.carried_share_mean`);
  per item whether the text equals `all`'s (`equals_all` in each row; counts in `scoring.equals_all`).
- Frozen, strict rule, for the 12-task mean and the word-task mean separately (`localize`, printed, and `summary.strict_readings`):
  G = all − O must have its interval above 0, else "the gain did not reproduce" and no other sentence. share(x) = (x − O) / G, the
  point value from the means and an interval from the bootstrap draws within task (draws where G's mean is 0 left out). "the context
  rows suffice: the host's deciding rows read the donor's writes on the prompt" when share(context) ≥ 2/3; "the deciding rows suffice:
  the donor's writes at the rows that write the answer carry it" when share(deciding) ≥ 2/3; "neither row set alone carries it" when
  both are below (both shares and their sum printed). Only when the deciding rows suffice: "the last four layers suffice" when
  share(deciding_late) ≥ 2/3; "layers 0 to 11 suffice" when share(deciding_early) ≥ 2/3; "the deciding rows need both layer ranges"
  when both are below. Every share is printed with its interval whatever the sentences.

## Known answers (each a stop that saves and exits non-zero)

join_1's 1 to 6 on the strict items; 7 (F's stored rows) does not apply, F is not decoded. Then:

| # | check | line |
|---|---|---|
| 10 | O alone (`O_plain` and `O`) and `all` give join_3's stored strict text, strict flag and old flag, item by item during the main decodes; stop at the first difference (`--earlier-strict`) | exact |
| 13 | `deciding_late` and `deciding_early` applied together, as two hybrids in one forward, equal `deciding`: tokens, every step's logits and carried shares (24 items, two per task, the first of each task in join_3's order) | exact |
| 14 | the empty row set gives O's tokens (20 items) | exact |

The set identity (context and deciding partition the carried rows) is asserted inside every row-set step, so a violation stops the job.

## What the design or the code qualifies

1. At the first step the deciding rows are one row, O's last prompt token. It is carried only when F's and S's parses each close a
   patch exactly at that token's bytes; join_1 measured the newest row carried on 0.91 of steps, and every step's `last_carried` is in
   the rows. Where it is not carried, `deciding` and its two layer ranges carry nothing for the first answer token.
2. Known answer 10 needs `--earlier-strict`: join_2's stored rows were not strict, join_3's are, and the job cannot tell them apart from
   the rows alone once both carry an old flag.

## What a fake cannot show, and the first-run check

| Not shown by a fake | First GPU run |
|---|---|
| that `all` and O alone give join_3's strict texts on the real models | known answer 10, item by item |
| how often the last prompt row is carried on real prompts | `last_carried` at step 0 in each row |

## Sizing (join_3 measured: 2,043.8 s of main decodes for 480 items and four joins whose texts differ)

Steps: about 2,600 decoded steps per condition (join_3's strict decodes); five joins, about 13,000 joined steps, about 40 minutes at
join_3's rate when every condition's text differs from `all`'s (a condition whose text equals `all`'s reuses its donor parses and costs
only O forwards); O alone twice, about 5,200 O forwards, 2 minutes; known answers about 3 minutes (24 × 2 joined decodes for 13, 20 for
14); loading and the instance's start about 7. About 52 GPU-minutes at most, over the 50 line when no text coincides. The first cut is
`deciding_early` (about 8 minutes), as the coordinator ordered.

## Launch (checked with `BG_DRY=1`, nothing launched; the prefix is empty)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/join_4 --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --localize --joins all,context,deciding,deciding_late,deciding_early --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests for join_4 (9 of the 79 checks)

Fakes: `EveryByteBolmo` puts a boundary after every byte, so every host row, the newest included, is carried; `QuoteToken` is heads_1's
O (its answer reads KEY averaged over every row) with the closing quote winning after a 'Q', so the join's 'Q"' is strictly right;
`LateBolmo` and `LateQuoteToken` move the planted layers to 12 and 13 and read KEY over the deciding rows only. Checks: on the context
fake the F join and the context rows write 'Q"', the deciding rows do not, and the reading is "the context rows suffice" (registered
input); the deciding rows hold one carried row at the first step and two at the second; on the late fake the deciding rows and their
last four layers write it, the context rows and layers 0 to 11 do not, and the readings are "the deciding rows suffice" and "the last
four layers suffice" (registered input); a context row leaking into the deciding rows breaks the asserted partition (registered failing
input); known answers 13 and 14; `localize`'s other sentences on hand-built flags. Job runs: an earlier strict run's records written
with the job's own decodes, then join_4 on them (nine gates, the items asserted equal, the readings and shares with intervals,
differences with O and `all`, texts equal to `all`'s, carried shares), then a stored `all` text that differs, which stops known answer
10 at that item.

# join_3 (2026-11-11)

# join_3 (2026-11-11)

Same job file, `infra/aws_pg/jobs/bytegraft_join.py`, with flags `--sample join2 --items-from <join_2's decodes.jsonl> --per-task 40
--strict --joins all,S,S_scaled,other`; join_1's and join_2's paths are unchanged without them (their dry-run checks still pass).
Weight-free tests in `infra/aws_pg/jobs/bytegraft_dryrun_join.py`: 64 checks, all pass (join_1's 28, join_2's 20, join_3's pieces 10,
join_3's job runs 6). Plan: the coordinator's message of 2026-11-11 after `AUDIT_2026-11-11.md` (its stop-rule finding and sections 1
and 2). Reviewed 2026-11-11 (`review_2026-11-11_join3.md`: may launch after W1); the changes are listed at the end of this part. Not
launched.

## The step's three lines

1. Conventional version: rerun with the correct scorer and a matched control.
2. Doing it: yes, once, because the audit found the scorer loose and the control unmatched.
3. Intention: the join's number under strict scoring, beside a no-skill donor matched to F on the size of its change and beside F's
   writes taken from another item. Surprise: the size-matched no-skill donor also raises the host; then the gain is not the donor's
   skill and the earlier reading falls. If F's writes from another item of the same task raise the host as much as the item's own, the
   join carries a task-level push, not this item's content.

## Scoring

- Every decode reads the item with its gold followed by the closing quote (`strictify`: gold + `bytegraft_score.closing`, `"` after
  "Yes"/"No", ` "` after a spaced answer; `decode_strict`'s target). The token model's decode, plain (`token_decode`) or step by step
  (`Join.decode`), ends when len(gold + closing) bytes are out or at a token outside the byte map (the eos token among them), at most
  that length + 8 tokens: the same stop as `decode_strict`'s on Bolmo, counted in bytes through the token-to-bytes map. Strict right
  (`correct`): those bytes equal the gold and the closing quote. Stopping at the first quote instead would give the same verdict on
  every output, since a right answer ends exactly at the quote.
- Old rule (`correct_old`, join_1's and join_2's): the first len(gold) bytes of the same decode equal the gold. A greedy decode's first
  len(gold) bytes do not depend on where it stops, so these reproduce join_2's (known answer 10).
- F alone: `decode_strict`, its text kept through the closing quote in `decodes.jsonl` (review C3), the old flag from its first
  len(gold) bytes (as `decode_both` takes it). Every condition's stored text is the strict decode's, so every flag recomputes from
  the stored rows.
- O + P0 now keeps its generated text (the audit could not re-score it).

## Items

join_2's 600 published items in its order (its records of O alone's step path), cut to 40 per task by a seeded subsample
(`join2_items`, seed `20261105:join3:<task>`) because 50 per task is estimated over 50 GPU-minutes (Sizing): 480 items. Their strict
golds hold 2,460 of O's tokens (old golds 1,980) and 8,546 bytes; 35 have stored F rows. The few-shot lines are the same bytes in every
item of a task (checked on all 1,000 published items per task, and asserted for every other-item pair).

## Conditions per item

O alone (`O_plain`, `token_decode`; `O`, the step path); joined to F, all heads (`all`, the item's own run); joined to S, all heads
(`S`); `S_scaled`; `other`; O + P0 alone; F alone. No match connection.

- `S_scaled` (`ScaledHybrid`, review W1): the S join, rows and heads as `S`, with each layer's correction k · s, s = (z_S ∘ E) W_Sᵀ −
  (z_H ∘ E) W_Hᵀ, matched on what lands in the residual stream. OLMo-2 adds post_attention_layernorm(attention output) to the stream,
  and the norm rescales each row, so a correction along the host's own output lands as nothing and a large one saturates. The target,
  per layer and step over the carried rows, is what F's correction f = (z_F ∘ E) W_Fᵀ − (z_H ∘ E) W_Hᵀ lands in the same forward:
  ‖N(b + f) − N(b)‖, b O's attention output in that forward, F's head inputs at the same rows (F's parse of the same text is built
  anyway for the row rule). k ≥ 0 by bisection (`match_k`: 20 halvings of [0, 1e3], k the upper end) so that ‖N(b + k s) − N(b)‖ equals
  it; if 1e3 lands less, k = 1e3 and the layer-step is marked saturated; a target of 0 gives k = 0 and no ratio. Recorded per step and
  layer: k, the target, the achieved ratio (S's landed size over F's) and saturation; `results.scoring.landed.S_scaled` gives the
  ratio's distribution, the share inside [0.8, 1.25], the share saturated, and k's 5th, 50th and 95th percentiles per layer.
- Every join records what it lands per layer and step (`LandedHybrid`); `landed.first_step_landed_over_F` gives each control's landed
  size against the F join's at the first step (the same text for all), per item and layer.
- `other` (`Join.align`): the donors read another item of the same task followed by the host's answer so far. The other item
  (`pick_others`, review C2) is a seeded draw among the task's sampled items that share neither the item's word or sentence nor, for
  single words, its stem, and on contains_char and contains_word have the opposite gold; when none does, among join_2's remaining
  items of the task (`others_from_join2_rest` counts them); its id and gold are recorded in the items record and in each `other` row. A host row that starts in the few-shot lines maps to the donor row of the same byte span; a row
  of the last line, answer included, maps to the donor row at the same distance from the end, if that span lies in the donor's last
  line; rows with no partner keep the host's output; the row rule (rows matching both F's and S's parses) as in `all`. The carried share
  per step is recorded (`results.scoring.other_carried_share`, its mean). With the item itself as the other this is `row_map`.

## Results and frozen readings

- Under both rules (`results.scoring.strict`, `.old`): accuracy per task and the two means with intervals; join_1's tables; paired
  differences with intervals (`controls.differences`): all − O, all − S, all − S_scaled, all − other, S_scaled − O, other − O; fixed
  and broken counts for every join. Tokens that differ from O alone, per join (`tokens_differ_from_O`; join_1 had 259 for F and 123 for S).
- Frozen, strict rule, on the 12-task mean and the word-task mean (`controls.readings`, also `summary.strict_readings`, printed):
  "the gain is the donor's skill on this item" when all − S_scaled and all − other both have intervals above 0; "a matched push without
  skill gives part of it" when S_scaled − O has its interval above 0; "another item's writes give part of it" when other − O does; each
  with the share of all − O it gives, printed only where all − O has its interval above 0. All three can print; none prints when no
  line is crossed. Frozen before the run (review W1): the two readings that rest on S_scaled print only when its achieved ratio lies
  in [0.8, 1.25] on at least 0.9 of the layer-steps where F lands something; otherwise "the scaled no-skill donor could not be matched"
  prints in their place, with the ratio's distribution. The old rule's readings are recorded too.

## Known answers (each a stop that saves and exits non-zero)

join_2's 1 to 7 (8 and 9 belong to the match connection), now on the strict items; known answer 7 compares F's `decode_both` text and
strict flag with the stored rows (35 items). Then:

| # | check | line |
|---|---|---|
| 10 | the old rule's flag and the first len(gold) bytes equal join_2's stored record for O alone (`O_plain` and `O`), the F join, the S join and F, item by item during the main decodes; stop at the first difference | exact |
| 11 | the scaled S join with every k forced to 1 equals the plain S join: tokens, every step's logits and carried shares (20 items) | exact |
| 12 | the other-item join with the item as its own other equals the F join, the same three (20 items) | exact |

Known answer 10 adds `O_plain` and F to the three conditions the plan names; each is deterministic and was decoded by join_2.

## What the design or the code qualifies

1. k per item, layer and step (above), capped at 1e3 by the bisection (review C1). On the fake, S's correction at its two planted
   layers lies along O's own output, so it lands as nothing: every such layer-step saturates and the scaled join reads "could not be
   matched", which the job test checks.
2. The other-item donors read the host's own answer bytes after another item's question, so the answer rows carry F's states on the
   host's text conditioned on the other question; only the question line differs from `all`.
3. `bytegraft_score._BYTE_MAPS` is keyed by `id(tok)` (`infra/pg/bytegraft_score.py:244`): a tokenizer created after another was freed
   can get the freed one's map. One tokenizer per job never meets it; the dry run, which makes many, clears the map at each fake token
   model's load.

## What a fake cannot show, and the first-run check

| Not shown by a fake | First GPU run |
|---|---|
| that the longer decodes give join_2's first bytes on the real models | known answer 10, item by item |
| the size of k and the achieved ratio on the real models | `landed.S_scaled` |
| how many rows the other-item alignment carries on real prompts | `other_carried_share` |

## Sizing (join_2 measured: 1,294.5 s of main decodes for 600 items, about 0.18 s per joined step with a distinct text)

Steps: 2,460 strict gold tokens per condition at 40 per task, about 2,600 decoded steps; four joins whose texts differ (`all`, `S`,
`S_scaled`, `other`): about 10,300 joined steps, about 32 minutes; the bisection, about 22 norm evaluations per layer on the carried
rows at each of about 2,600 scaled steps, about 1.5 minutes, and the landed sizes of the other joins under a minute; the other item's
prompt parses, about 2,400 donor forwards, 2 to 3 minutes; O alone twice and O + P0, about 7,800 O forwards, 3 minutes; 480 F strict
decodes, 1 to 2 minutes; known answers about 3 minutes; loading and the instance's start about 6. About 49 GPU-minutes. At 50 per task
the same count gives about 58, over the 50 line, hence 40.

## Launch (checked with `BG_DRY=1`, nothing launched; the prefix is empty)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/join_3 --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_2/out/decodes.jsonl --per-task 40 --strict --joins all,S,S_scaled,other --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests for join_3 (16 of the 79 checks)

Fakes: join_2's (`YesNoToken`, `CodedBolmo`), with the closing quote winning after a "Yes" or "No" token so an answer can be strictly
right; a `none` core where F equals S. Checks: the strict and old rules on a copy that runs past the gold; on the fakes the F join's
"QQ" for gold "Q" right by the old rule and wrong by the strict one (the registered loose-rule copy) and O's `No"` right by both; the
scaled S join records k per layer and step and does not solve the item the F join solves, while a scaled donor that writes F's
correction does (registered failing input); with F equal to S the scaled donor gives the plain donor's tokens; `match_k` on a
hand-built norm: a correction along the host's own output lands as zero, fails the band when matched before the norm and is marked
saturated by the bisection, and one mostly along it fails the band when matched before the norm and lands inside it when matched after
(registered failing input); `other_ok` rejecting the same word, the same stem and the same gold, and `pick_others` then taking join_2's
remaining item (registered failing input); `align` on hand-built spans; the other-item join's carried share and answer; known answers
11 and 12, and few-shot rows misaligned by a byte failing 12 (registered failing input); `controls`' readings each way. Job runs: join_2
run on the fakes, then join_3 on its decodes (ten gates, the subsample in join_2's order, every other item passing the rule with its
gold recorded, both rules, the F join's del_word 1.0 by the old rule and 0.0 by the strict one, controls, tokens differing from O, k by
layer, the other join's carried share, the scaled join saturated and "could not be matched" in place of its readings, every join's
landed size against F's, F's stored text as long as the strict gold), then a stored join_2 flag that differs, which stops known answer
10 at that item.

## Review of 2026-11-11 (join_3) and what changed

- W1: the scaled S join is matched on what lands after post_attention_layernorm (bisection, k ≤ 1e3, saturation marked); its achieved
  ratio is recorded and gates its readings ([0.8, 1.25] on at least 0.9 of layer-steps, frozen); every join's landed size recorded.
- C1: covered by the bisection's bound; k's 5th to 95th percentiles per layer reported.
- C2: the other item shares no word, sentence or stem and, on the Yes/No tasks, has the opposite gold; drawn from join_2's remaining
  items when the sample has none; id, gold and source recorded.
- C3: F decoded with `decode_strict`, its full text stored; every condition's strict text is in `decodes.jsonl`.
- N3: shares of the gain printed only when all − O has its interval above 0. Not done: N1 (an assertion on `_BYTE_MAPS`), N2 (a
  registered failing input for known answer 11: on these fakes a rescaled S correction lands as nothing, so a perturbed k does not move
  the tokens), N4 (per-item medians of k).

# join_2 (2026-11-11)

Same job file, `infra/aws_pg/jobs/bytegraft_join.py`, with flags `--sample published --per-task 50 --match <npz> --q5 <json>` and
`--joins all,S`; join_1's path is unchanged when the flags are absent (its 28 dry-run checks still pass). Weight-free tests in
`infra/aws_pg/jobs/bytegraft_dryrun_join.py`: 48 checks at the time, all pass (join_1's 28, join_2's pieces 12, join_2's job runs 8). Plan of record
`GRAFT.md` first steps item 12 (a) and (d); design, items, conditions, readings and known answers are the coordinator's message of
2026-11-11. Reviewed 2026-11-11 (`review_2026-11-11_join2.md`: may launch after W1); the changes are listed at the end of this part.
Not launched.

## The two things, each with its three lines

(a) The fresh read.
1. Conventional version: repeat a result on new items.
2. Doing it: yes, once, because the claim rests on one item set.
3. Intention: the all-heads join read on items no job has decoded, with more items per task. Surprise: the number moves by more than
   its interval; then dev was favourable and the smaller number is the one quoted.

(b) The assembled token model.
1. Conventional version: none.
2. Doing it: the step.
3. Intention: the first system of two networks joined by two kinds of connection, each tested alone first: F's attention writes
   (join_1) and the match connection for "does the word contain this letter" (bench question 5: O 0.53 to 0.95 on 100 published items).
   Surprise: the two do not interfere: contains_char reaches the match connection's level and the other eleven tasks stay where the join
   alone puts them. If they interfere, the job shows on which items and at which step (`results.assembly.changed_outside_contains_char`:
   each changed item with the step it departs from the join alone, whether the connection acted, the match and the write size).

## Items (counted on the laptop with the job's own `published_sample` on smoke_7's files and heads_1's metrics)

- Source: `bank/smoke_7/season_1/published.jsonl`, 1,000 items per task. A fixed-seed sample of 50 per task (seed
  `20261105:join2:<task>`), 600 items.
- Left out (`published_sample`, then `assert_clean` checks the sample by word and by stem, `bytegraft_probe.stem`, for single words):
  every item whose word or sentence is a dev item's (200 units; heads_1's 44 fit items hold 37 of them, asserted inside dev), a question
  5 test item's (100 words) or one of the 796 words question 5's read was fitted on (`read_fit_words` in the npz), or whose word has the
  stem of one of those; and the 100 test items themselves. Per task: 821 left out in each character task but swap_char (816), 179
  remaining (184). By rule, an item counted under every rule it meets (contains_char; swap_char in brackets): read-fit word 681 (678),
  read-fit stem 694 (689), test word 100, test-word stem 124, test item 100 (0), dev stem 3, dev word 0. The five word tasks lose none
  (no published sentence is a dev sentence). The sample is full: 50 per task.
- The sample's words are not the published set's (review C2): connector_1's fit words, from which question 5's read was fitted, are
  the published words of 4 to 10 letters, so excluding them and their stems leaves mostly short and long words. contains_char: sampled
  50 = 25 of 1 to 3 letters, 16 of 4 to 10, 9 of 11 or more (mean 5.4); the 179 kept 89, 73, 17; the 821 excluded 23, 795, 3; the
  published 1,000 112, 868, 20 (no word holds another character). swap_char, for comparison: sampled 21, 28, 1. The job records these
  counts per character task (`items.left_out.<task>.word_lengths`: sampled, kept, excluded, published) and prints them beside each
  character task's accuracies (`results.character_tasks`, also in `summary`, with every condition's accuracy by length class). The
  fresh read of the character tasks covers that range, not the published distribution.
- The 600 golds hold 2,510 of O's tokens and 9,706 bytes. The surface rule holds on 50 contains_char, 50 del_char and 4 del_word items
  of the sample (del_word: deleting "a"); the connection acts only where O's top first token is also "Yes" or "No".

## Conditions per item

O alone (`O_plain`, `token_decode`; `O`, the step path); joined to F, all 256 heads (`all`); joined to S, all heads (`S`); O with the
match connection alone (`match`); joined to F with the match connection (`assembled`); O + P0 alone (`token_decode` after P0 is loaded
into O, last); F alone (`F`, `bytegraft_score.decode` here, as its stored rows were made; known answer 7 ties it to the 41 sampled items
that have stored rows in `smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet`).

## The match connection inside the job (`Match`, `MatchWrite`, `surface`)

- Numbers from `s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1/wires/match_contains_o.npz` (present; its README beside it,
  made by `wire_match_contains_o.py` from bench_1's stored arrays, commit 789d9e12d): mu, sd, W [2048, 26], b, theta 0.15534614779747363,
  O's own d (unit), strength 2.0, point "15". Nothing is refitted.
- Read and match as the README's steps 1 to 3: S's local encoder states from `_decide` at answer offset 0 and one forward under
  `bytegraft_connector.Capture` (bench_1's `readout` path), text byte t at id position t + 1; r(x) = ((x − mu) / sd) W + b in float64;
  m = max over the word's bytes of r(word byte) · r(letter byte). Character offsets from `surface` are turned into byte offsets.
- Write as step 4: at the output of O's last block (layer 15) at O's last prompt row, before the first answer token, v = s · |row| ·
  (m − θ) · d, |row| the norm of that row as it arrives. It is written at the first step only; a row after the last block feeds only its
  own logits, so writing it at later steps would change nothing.
- Condition, with no task label (`Join.decide`, review W1): at the first step the forward the write would go into runs once without it,
  and the connection acts when that forward's top first token is "Yes" or "No" (one token each in O's tokenizer, asserted: 9642 and
  2822) and `surface` holds. In `match` that forward is O alone; in `assembled` it is the joined forward, head corrections included, and
  where the connection acts the joined forward runs again with the write. Every `assembled` record holds the joined top token
  (`joined_top`) and O alone's (`o_top`); `acted_by_task` counts, per task, the items where each condition acted and where the two tops
  differ. `surface` holds when the prompt's last line holds exactly two quoted spans, the first one byte
  without its padding spaces. `surface` is `q_assembled_f1.surface` copied (studies/ is not shipped to the instance,
  `infra/aws_pg/config.py:53`) with one change: the first span's length is counted in bytes, as the rule says;
  `q_assembled_f1.py:37` counts characters, so a one-character non-ASCII span passes there (one published contains_word item in this
  sample, `" € "` in a mis-encoded sentence; 11 contains_word items in the whole published set pass either way, a one-letter word). The
  dry run checks the two agree on ASCII prompts and differ on that case.
- In `assembled` the write is added in the same forward as the head corrections (`Join.step` under `MatchWrite`).

## Known answers (join_1's six, then three; each a stop that saves and exits non-zero)

| # | check | line | basis |
|---|---|---|---|
| 7 | F's decodes equal its stored published rows, every sampled item that has one (41) | exact; at least one item | one code path (`decode`), as bench_1 (b) reproduced F's rows |
| 8 | the match connection alone (`match`) on question 5's 100 test items against its stored answers, compared only where the job's condition lets it write (question 5 wrote on all 100; review C1): the generated text and the (point, row) written; each difference listed with the write's size; each skipped item listed with its reason (surface rule, O alone's top token), question 5's text and O alone's, not a difference | at most 2 compared texts differ; rows exact; at least one compared | a different code path (step path against `generate` with a cache) |
| 9 | the match connection at strength 0 (scale 0 where it acts) gives O's tokens on those 100 items | exact | one path |

Question 5's stored answers are read from bench_1's own record of its test request on O with O's own direction
(`bench/bench_1/out/r1794357134236422000_fd3303c8/result.json`, request tag `test_O_own` in `match_contains_o.json`): the decode
operations whose write is the vector "match<k>", found by prompt (no published contains_char prompt repeats). `match_contains_o.json`
is not on the instance; its per-item `match_value` can be compared offline with `known_answers.8_match_q5.items[*].match`. In question
5, O's top first token was "Yes" or "No" on all 100 items (98 "No", 2 "Yes"), so the connection should act on all 100.

## Results and frozen readings

- As join_1: accuracy per task and two means with intervals, all − O and all − S, join_1's sentences per task and mean (`readings`),
  paired fixed and broken counts (now also for `match` and `assembled`), per-task carried shares (joins and `assembled`).
- Added (`results.assembly`, the readings also in `summary`): per task assembled − all with interval, fixed and broken, the share of
  items whose tokens change, and the share where the connection acted (`acted_by_task`: acted, surface rule held, of); the same over the
  eleven tasks other than contains_char; contains_char for every condition.
- "the two connections do not interfere" when, on the eleven tasks other than contains_char, assembled − all (mean over the eleven
  tasks) has an interval that includes 0 and at most 2% of their items change tokens; else "the two connections interfere".
- "the assembled system does contains_char" when its contains_char accuracy is at least 0.85 and assembled − all there has its interval
  above 0; else "no".

## What the design or the code qualifies

1. The condition costs one extra host forward per item at the first step in `match` and `assembled` (about 40 s over 600 items), and
   the match is computed wherever `surface` holds (about 104 items), whether or not the connection then acts.
2. In `assembled`, |row| is the joined row's norm (head corrections included), the README's "same row in the forward with no write";
   the review agrees (its answer 1).
3. The surface rule also holds on contains_word items whose word is one letter ("a"; 11 of the 1,000 published, none in this sample),
   where O's top first token is "Yes" or "No" and the match would run over a sentence's bytes through a read fitted on lowercase letters.
   On del_char and del_word ("a") it holds too, and O's first token decides there. Any item outside contains_char that changes is listed.
4. Known answer 7 trusts that the rehearsal's F rows were made by the same `decode`; a mismatch stops the job before the main decodes
   (about 10 minutes lost).
5. join_1's `tables` counted fixed and broken over every join name and would have failed whenever `--joins` left one out (its own
   documented cut `--joins all,top32,S`); it now counts the conditions present.

## What a fake cannot show, and the first-run check

| Not shown by a fake | First GPU run |
|---|---|
| the step path's match write against question 5's cached `generate` on real O | known answer 8, with write sizes |
| S's encoder states through `Capture` against bench_1's stored ones | known answer 8 (answers), and the match values offline |
| F's in-job decodes against the rehearsal rows | known answer 7 |
| how often the connection acts outside contains_char | `results.assembly.acted_by_task` |
| time per joined step on 600 items | `plan.minutes_at_measured_joined_step`, written before the main decodes |

## Sizing

Steps: 2,510 per condition; three joined conditions (all, S, assembled), about 7,500 joined steps, of which `assembled` repeats `all`'s
donor parses (kept per text within an item) except where the connection changes the text; three O-only decodes per item (`O_plain`, `O`,
`match`) and O + P0, about 10,000 O forwards; 600 F decodes over 9,706 answer bytes; known answers about 2 minutes (join_1's 54 s, 41 F
decodes, 300 short O decodes and 100 S encoder reads). join_1 measured 0.127 s per joined step in its main loop (997 s for 7,864 joined
steps over four joins whose texts differ); here about two distinct texts per item: about 15 minutes of joined decoding, 3 to 5 for F,
about 2 for the O-only decodes, plus loading and the instance's start: about 30 GPU-minutes, under the 45 line, so 50 items per task.

## Launch (checked with `BG_DRY=1`, nothing launched; the prefix is empty)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/join_2 --args " --out /work/out --sample published --per-task 50 --joins all,S --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/ --match s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1/wires/match_contains_o.npz --q5 s3://pg-lineage-769063704696/results/bytegraft/bench/bench_1/out/r1794357134236422000_fd3303c8/result.json"`

## Tests for join_2 (`bytegraft_dryrun_join.py`, 20 of its 79 checks)

Fakes: `YesNoToken` is O with "Yes" and "No" tokens that win after a '?' ("No" by 0.5; "Yes" gains 3 per unit of the last block's
coordinate 0 at that row); `CodedBolmo` calls its local encoder as Bolmo does, each letter's state a one-hot code, so with the identity
read in the fake npz the match is 1 when the letter is in the word and 0 when not (θ 0.5, d coordinate 0). Question 5's stored answers
on the fakes come from bench_1's own code path (`bytegraft_bench.Hooks` capture and add on `token_decode`'s generate), with a decoy
condition beside them. Checks: `surface` against `q_assembled_f1.surface` on every fake prompt and the bank's prompt forms; the match
value and scale; the condition off on a three-span '?' item, a contains_word item and a non-question item, and on with the surface rule
loosened (registered failing input); the assembled condition deciding from the joined forward: after a '!' the F join turns the
first token into "Yes" (KEY above 0) and `assembled` writes while `match` does not, after a '~' the join moves it off "Yes"/"No" and
`assembled` does not write while `match` does, and a join deciding from O alone's token gets both wrong (registered failing input); the
write's row, size and answers, strength 0 exact; known answers 8 and 9 pass against the bench path, with an item the condition skips
listed and not counted, and the write one row early fails 8 (registered failing input: all six rows and the three "Yes" answers differ);
`published_sample`'s counts per rule, and `assert_clean` raising on a word whose stem is a read-fit word's (registered failing input);
the word-length records; `assembly`'s two readings each way on hand-built records. Job runs: the main run (nine gates; counts; known
answers 7 to 9; the connection acts on the six contains_char items only; contains_char 1.0 with it and 0.5 without; "do not
interfere", "does contains_char"; every condition scored; the character tasks' word lengths and accuracies printed and recorded; every
assembled record holding both top tokens), then a stored question 5 answer differing on three items (8 stops alone) and a stored F row
that differs (7 stops alone).

## Review of 2026-11-11 and what changed

- W1: the assembled condition decides from the joined forward's own top first token, taken from that forward without the write
  (`Join.decide` inside `decode`); `match` decides from O alone, its own forward. Both top tokens recorded for every item.
- C1: known answer 8 compares only the items where the job's condition writes; skipped items are listed with their reason and are not
  differences; the stop stays at more than 2 differing among the compared items, and at least one must be compared.
- C2: the word-length distribution of the sampled, kept and excluded items of each character task is recorded and printed beside their
  accuracies (numbers under Items).
- N1 to N3 change no number; N3 is stated under qualification 3. Not done: N1's rewording of the coordinator's line (a) and N2's two
  row norms per item (the write's size and scale are recorded).

# join_1 (2026-11-10)

Job `infra/aws_pg/jobs/bytegraft_join.py`; weight-free tests `infra/aws_pg/jobs/bytegraft_dryrun_join.py` (28 of its 79 checks, all
pass); plan of record `GRAFT.md` first steps item 11; the result it follows, `JOURNAL.md` 2026-11-10 `heads_1` (all of F's head writes
carried into O make it pick the gold token on 0.88 of 48 items it had wrong, teacher-forced at one position). Design, rules and known
answers are the coordinator's message of 2026-11-10. Reviewed 2026-11-10 (`review_2026-11-10_join.md`: may launch after C1 and C2); the
changes are listed at the end. Ran 2026-11-11 from `eafdfbab3` (`JOURNAL.md`).

## The step's three lines

1. Conventional version: none found for a byte model's attention writes driving a token model's generation; the parts are head
   patching (CMAP) and plain decoding.
2. Doing it: the parts yes; the whole is the step.
3. Intention: the first whole-task score of two networks joined with no training, against each parent, the LoRA patch and the no-skill
   join. Surprise: the joined token model reaches F's level on the word tasks and loses nothing elsewhere. If the teacher-forced gain
   does not survive free running, the join breaks once the host's own text departs from what the donor expects, and the job must show
   where (the step and the matched-row share at which each failing item first departs).

## The joined step, with the code it reuses

- **Host O**, untouched: its input at every step is BOS, the prompt's tokens and its own generated tokens, as `token_decode` builds it
  (`bytegraft_score.py:271-279`); one full forward per step (no key-value cache), the argmax at the last position. Stop and length as
  `token_decode`: a token outside the byte map, or the answer's length in bytes reached (`TokenStop`, `bytegraft_score.py:251-258`), at
  most L + 8 tokens (`EXTRA_NEW`). Scored by `token_decode`'s rule (the first L bytes equal the gold).
- **Donors F and S** read the same text (prompt bytes plus the host's generated bytes). Each donor's parse is the one its own
  generation would build for those bytes: `bytegraft_lib._decide` on the prompt (the predictor's boundaries and the forced step's bit at
  C−1), then each new byte's boundary bit by `_decide`'s rule (row t−1's boundary class of byte t above its plain class), iterated until
  no bit changes (`Join.extend`). The donor's head inputs are those of the forward on that parse (`HeadCapture`, heads_1). A Bolmo row
  covers its patch's bytes; bytes after the donor's last boundary are in no row, so O's last row is carried only when the donor's parse
  closes a patch exactly there (`last_carried` per step).
- **Rows and the correction**: heads_1 part 2's rule, unchanged: O's rows whose byte span equals a row of F's parse and a row of S's
  (`token_spans`, `patch_spans`, `row_map`); the donor's z placed there (`at_rows`); `HeadHybrid` adds Σ over the carried heads of
  (donor's head write − O's own) to O's o_proj output before `post_attention_layernorm`. Every donor (F, S, and O itself for known answer
  2) uses that one row set.
- **Caches** (allowed by known answer 6): each donor's parse is extended from the step before rather than rebuilt from the prompt, and
  kept per text within an item (`memo`, cleared after each item), so conditions that share a prefix share the donor's work. Known answer
  6 decodes 20 items both ways (from scratch: every step's parse built from the prompt, nothing kept) and compares the tokens up to
  each item's first difference, and compares the extended parse with `_decide`'s on each final text that is valid UTF-8 bit by bit;
  a difference at a gap above 1e-3 stops (the rule under known answers).

## Conditions, items, scoring

- Conditions (a full decode per item each): O alone by `token_decode` (`O_plain`) and by the step path (`O`, the reference for every
  difference, equal to `O_plain` by known answer 1 and reported as `o_step_equals_plain` on every item); joined with all 256 of F's heads
  (`all`); with the top 32 and top 64 of heads_1's F order (`top32`, `top64`; read from heads_1's `steps.part1_F_fit.order`, which is the
  order its `part1_F` reported); joined with S, all heads (`S`, no skill); O + P0 alone (`token_decode` after P0 is loaded into O's own
  object, last); F alone from its stored rows.
- Items: dev, every task, a seeded sample per task (40 for each word task, 20 for each other). Left out: every dev item whose
  `word_or_sentence` is in heads_1's fit half of either donor, in every task, since one word recurs across the character tasks and one
  sentence across the word tasks, and heads_1's head order was chosen on them. heads_1's 44 fit items hold 37 words and sentences; 217
  dev items carry one (16 in each character task, 21 in each word task), counted per task in `items.left_out_heads_fit`. The sample is
  drawn from the remaining items by the same seed rule and is still full: 340 items, whose golds hold 1,966 of O's tokens (both from the
  laptop with the job's own `sample` on smoke_7's dev set and heads_1's `metrics.json`; leaving out by item gave 1,943, the number
  above, as a check). 104 of the 340 were in the by-item sample.
- Records per decode (`decodes.jsonl`, written per item): tokens, generated text, correct, the stop, the number of steps, per step the
  carried share of O's rows and whether O's last row was carried, the first step at which the output leaves the gold
  (`gold_departure`), the first step at which it departs from O alone (`departs_from_O`), and the carried share at the gold departure.
- Tables (`results`): accuracy with 95% intervals (bootstrap over items within each task, 2,000 draws, seeded per task and shared by
  every condition so differences pair) per task and as two means over tasks (the five word tasks; all twelve), for every condition and
  for F; differences all − O and all − S; paired fixed and broken counts of each join against O alone and against O + P0; the failing
  joins counted by the step at which they leave the gold, the carried shares pooled per condition; and per task and join
  (`results.by_task`, the accuracy and the newest-token share also in `summary`): the accuracy beside the share of steps whose newest
  token (O's last row) was carried, the mean carried share of O's rows, and the carried share at each failing decode's gold departure.
- The F joins carry only at rows that both F's and S's parses match (heads_1's row rule, needed for the S control). So `all`, `top32`
  and `top64` measure the joined system restricted to rows S also matches, not to F's matched rows (stated in `results.rows`).
- Frozen reading per task and for the two means (`reading`): "the joined token model does the task" when all − O and all − S both have
  their intervals above 0; "no" when all − O's interval includes 0; "harms" when it lies below 0. The rule names no word for all − O
  above 0 with all − S not above 0; the job prints "not read: above O alone, not above the donor-S join" there.

## Known answers (each a stop that saves and exits non-zero; the measured gap is written beside each)

| # | check | line | basis |
|---|---|---|---|
| 1 | step path against `token_decode`'s generate call on 20 items, to each item's first differing token: each path's logit gap between the two tokens and its top-two margin recorded; listed as a near-tie at or below the line; the generate call with scores equals `token_decode` (bytes and stop); 20 published items reproduce `o_transfer_1`'s stored rows | gap 1e-3 (two orders); the rest exact | two-order gaps up to 2.2e-4 (tails_1, tails_2 gates 4 and 7); one path repeats bit for bit |
| 2 | O's own heads as the donor give O's tokens on those 20 items | exact | heads_1 5b: exactly 0 |
| 3 | at heads_1's input (BOS, prompt, gold tokens before the target) the joined log-odds equals heads_1's stored `all_F` readout, its 48 part 2 items | 1e-3 | the same computation (gap expected 0); 2.2e-4 for two orders |
| 4 | O + P0's state root equals pointer_1's recorded root (`500d588e…`) | equal | pointer_1 `steps.O+P0.state_root` |
| 5 | the empty set gives O's tokens; all heads in F's order give the all-heads tokens | exact | same set, same code path |
| 6 | the kept, extended parses against the from-scratch path, tokens to the first difference as in 1; the extended parse against `_decide`'s on each final UTF-8 text, each differing bit with its two-class gap at the row before | gap 1e-3 | the bits come from forwards on inputs of different lengths: two orders |

Known answer 3 is read at heads_1's own teacher-forced input on all 48 items; where heads_1's target is the first answer token
(`first_token_items`) that input is the joined decode's first step. Known answers 2 and 5 and the exact halves of 1 are one
computation path each. The 1e-3 line for two computation orders is about five times the largest measured two-order gap; a real error
(a wrong position, a missing BOS) moves a logit by far more. Near-ties are listed in `known_answers.1_near_ties` and `6_near_ties`.

## What the design or the code qualifies

1. Known answers 1 and 6 compare two computation orders (HF `generate` with its key-value cache against full recomputation; a parse
   bit set from a shorter input against one from the whole text). A first difference at a gap at or below 1e-3 is listed and the run
   goes on; its later tokens are not compared, since they follow different contexts.
2. The row rule carries O's last row only when the donor closes a patch at that byte; in free running the host's newest token often
   ends inside an open donor patch, so its own row is not carried at that step (recorded per step, reported per task beside the
   accuracy). heads_1 carried the deciding token on 47 of 48 items at teacher-forced positions; character edits whose outputs O splits
   into pieces may carry it less.
3. The reading has no word for "above O alone, not above the donor-S join"; printed as "not read".
4. The parse extension is not `_decide` itself but its rule applied to new bytes; known answer 6 ties the two.

## What a fake cannot show, and the first-run check that covers it

| Not shown by a fake | First GPU run |
|---|---|
| HF generate with a cache against full recomputation on the real O | known answer 1, with gaps and margins |
| the extended donor parse against `_decide` on real text | known answer 6, with gaps |
| the joined step reproduces heads_1's numbers | known answer 3 |
| how often O's newest row is carried while free running, by task | `results.by_task`, `summary`, per-step records |
| words and sentences shared with heads_1's fit half | `items.left_out_heads_fit`, `left_out_total` |
| the time per joined step | `known_answers.seconds_per_joined_step`, `plan.minutes_at_measured_joined_step`, written before the main decodes |

## Sizing (assumed: O forward 0.02 s, Bolmo forward 0.055 s, measured today 0.045 to 0.066)

Per joined step: F's and S's parses extended (about 1.5 forwards each, heads_1 measured 1.5 passes per parse), one O forward: about
0.185 s. Per joined decode, the prompt's parse for F and S (about 2.5 forwards each), kept across the conditions of an item. Steps per
condition about the gold's token count, 1,966. Four joins: about 7,900 joined steps, about 24 minutes; O alone (step path and
`token_decode`) and O + P0 about 3 minutes; known answers about 3 minutes (the from-scratch path on 20 items, 48 forced reads, 20
published decodes); loading S, F and O about 4 minutes. About 35 GPU-minutes. If the plan's measured estimate (written after the known
answers) is over 40, cut the top 64 join first (`--joins all,top32,S`, about a quarter of the joined steps), then the seven other tasks'
sample (`--per-other 10`). Memory: S, F and O on the GPU (about 17 GB) plus the kept parses of one item (about 1 GB); the known
answers' kept donor states (about 3 GB) are deleted before the main decodes; host S's and O's CPU states and O + P0's changed tensors
(about 16 GB).

## Launch (checked with `BG_DRY=1` after the review changes, nothing launched; the prefix is empty)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/join_1 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/explore/explore_pre_3/out/F_dev/items.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Tests (`bytegraft_dryrun_join.py`, 28 checks: helpers 6, joined decode 11, job runs 11)

Fakes are heads_1's: F's two planted heads make the token host O write 'Q'; S has none. O's `generate` returns its per-step scores on
request, as HF's does. Items: word-task items with gold "QQ" (the join solves them, O alone does not), "QX" (the join's first token is
right teacher-forced and free, then it departs at step 2: the registered free-running failure), two other tasks with gold "Q", and a
"Q" item whose word is a fit item's (left out by the unit rule). Unit checks: departures; the reading's four branches; the tables; the
first-difference record (a 1e-4 near-tie passes the order gate, a 0.5 divergence and one path ending first stop it); the bit-gap record (a 0.25 gap stops, 5e-4
does not); the step path against `token_decode`; the all-heads and top-32 joins solve, S's join leaves O; known answers 2, 5 and 6 with
registered failing inputs (an identity join carrying F's heads; an empty set read as every head; a parse extended with one forward and
no fixed point, whose differing bits have gaps above 1e-3). Job runs: the main run (every known answer passes with no difference; the
three items on fit words left out in two tasks and the spell sample refilled; readings, paired counts, the "QX" items fail at step 2
with the carried share recorded; per task the accuracy beside the newest-token share); one run per stop: a recorded O + P0 root that
differs (4), a stored published O row that differs (1), an O whose `generate` swaps its two best tokens at the first step (1: all 20
items depart at step 0 with gaps 0.005 to 0.34 on both paths, and it stops), a heads_1 readout 0.01 off (3); and a run whose O has
every top two 1e-4 apart and whose `generate` flips at the first step (all 20 items listed as near-ties, gaps 1e-4 on both paths; the
run finishes).

## Review of 2026-11-10 and what changed

- C1: known answers 1 and 6 compare to each item's first differing token and record both paths' gaps and margins (bits: the two-class
  gap at the row before); stop above 1e-3, list below. One path ending where the other goes on, on the same tokens, has no gap and
  stops (recorded with both lengths). The step path's comparison is now against `token_decode`'s generate call with
  its scores kept (`cached_decode`), itself checked equal to `token_decode` exactly.
- C2: heads_1's fit half left out by `word_or_sentence` (217 items, not 44), the sample refilled by the same seed rule.
- The review's answer (c) and N3: per task, the share of steps whose newest token was carried beside the accuracy; the carried share
  and the carried share at each failing decode's gold departure by task.
- N1 stated in the results and above. N2: the known answers' decodes, with their donor states and logits, are deleted before the main
  decodes. N4: no change.
