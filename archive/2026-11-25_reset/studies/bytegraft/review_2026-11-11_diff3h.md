# Review of `diff_3` Run H (commit 659f07276, `--diff3 h`, worktree `interp_research-bytegraft-tails`, 2026-11-11)

Run H's code may launch as is. I found nothing in it that would make one of Run H's sentences wrong:
- the residual hook adds at H's layer-l output, which layer l + 1 and every later layer read, at the deciding rows only, at every step,
  and only in H's forward;
- the donors' states are each body layer's output at the matched rows, indexed like `main`'s and H's;
- `resid_rotation` is centered Procrustes with one scale, in the right orientation, applied to a difference with no offset;
- each direct-path control writes exactly its arm's vectors once at H's final-norm input at the same rows;
- the other-item controls use join_3's pairs and the end-aligned rows;
- (h) matches GRAFT word for word;
- the stored rows are read by true label;
- the gates stop before the sentences.

One item should be fixed before launch:
- **C1.** The notes give no launch command for Run H. I give a draft built from the code's argument check below. It needs a `BG_DRY=1`
  check, and its `--weights` must add H's snapshot.

Read (read only, nothing run, no dry run):
- GRAFT step 23 ("What runs … Run H", rule (h));
- NOTES_join.md "diff_3";
- at 659f07276: `ResidAdd`, `capture` (`keep_resid`), `resid_step`, `diff_step`'s "final" branch with `FinalAdd`, `residual_outputs`,
  `resid_rotation`, `proc_maps`, `h_sentence`, `run_diff3h`, and the `--diff3 h` wiring in `main()`.

The worktree was clean at 659f07276. Line numbers: `j:` is `bytegraft_join.py` at 659f07276.

Classes: W would make a reported sentence of Run H wrong; C should be fixed; N is a note.

---

## Answers to the six questions

1. **The residual hook** (`ResidAdd`, j:452-472; `resid_step`, j:1012-1026).
   - **Where it adds.** A forward hook on `T.body(H)[l]`, the decoder layer itself. In 4.57.3 `Olmo2DecoderLayer.forward` returns the
     tensor `hidden_states` after the MLP's residual add (modeling_olmo2.py:257-258), and the layer loop feeds it to layer l + 1. So the
     returned tensor, with `adds` at the deciding rows, is what layer l + 1 reads.
   - **It carries forward.** OLMo-2 puts no norm on the stream (attention reads the raw residual; the norms sit on the sublayer outputs),
     so the vector stays in every later residual up to the final norm.
   - **Rows and steps.** The rows are `row_set("deciding", shared, n_prompt)` at every step. `assert hook.calls == 1`.
   - **H only.** The hook is installed on `self.models["O"]`, which is H after `load_host`/`as_host`, inside H's forward only. The
     donors' and `main`'s forwards run elsewhere, on other objects.
2. **The donors' states.**
   - **Capture** (`capture`, j:790). With `J.keep_resid = layers` (set at j:2710, before any donor parse), a forward hook on
     `T.body(F or S)[L]` keeps the layer's output (the first element of a tuple), batch 0. That is the state after layer L's MLP
     residual add, at every body row. `extend` stores it as `hs` with the forward whose parse settled.
   - **Rows.** `resid_step` indexes `hs[l]` at `maps["F"][r]` and `maps["S"][r]` for the deciding rows of that step's text.
   - **Indexing.** "After layer l" is body layer l's output, 0-indexed, for the donors (`capture`), for `main` and H in the fit
     (`residual_outputs`, j:2556-2564), and for H's write (`ResidAdd` on `body[l]`). There is no off-by-one: the write is read first by
     layer l + 1.
3. **`resid_rotation`** (j:2567-2575).
   - **The fit.** On the moments of `main`'s and H's layer-l outputs over the task-format fit text (300 questions plus the dev prompts),
     held out on the 50 question prompts. It centers XᵀY (C − sₓs_yᵀ/n) and takes Q = U Vᵀ of its SVD. The scale is s = tr Σ / Σ‖x − x̄‖²
     (the centered trace, tr G − ‖sₓ‖²/n). R = s Q in row form.
   - **Orientation.** For y − ȳ = c (x − x̄) Rotᵀ, the centered XᵀY = c (X̃ᵀX̃) Rotᵀ, whose orthogonal polar factor is Rotᵀ, so R = c Rotᵀ
     and the applied column map is c Rot: a `main` vector goes to H's.
   - **Applied to a difference.** (x_F − x_S) R has no offset term, which is right for a difference.
   - **Baselines.** The held-out errors use the affine form [R; ȳ − x̄R] beside the identity, the mean predictor and the shuffled
     pairing.
   - **Dry run.** It recovers 1.6 Rotᵀ for a known non-symmetric rotation through `resid_rotation` itself, whose R is used unchanged
     (`J.diff_maps["rot<l>"] = {l: R}`).
4. **The direct-path controls.**
   - **`PR_l`** is "resid_final": `FinalAdd` with the same `add` = (x_F,l − x_S,l) R_l at the same rows, once, at `model.norm`'s input.
   - **`P1H_proc` and `P1H_proc_early`** are "final" (j:953-960): Σ over the layer set of d_L R_proc,L, the vectors `dF_proc` and
     `dF_proc_early` write after each layer's post-attention norm (`DiffHybrid`), added once at the final norm's input.
   - **What differs, besides the reaction of the later layers.**
     - For `dR_l`, the vector enters before layers l + 1 to 15 and reaches the final norm unchanged along the residual. The only other
       difference is what those layers do with it: attention and MLPs at the same row, and later rows reading the earlier deciding
       rows' writes through attention. The final norm's response to those reactions is part of them, and is nothing when they are
       nothing.
     - For `dF_proc`, the same holds layer by layer, and layer L's own MLP also reacts to the write it lands at L.
     - The control's additions at earlier deciding rows have no effect, since only the last row's logits are read (N3).
5. **The other-item controls.** `dR_l_other` decodes with `other` = join_3's pair (from `--ids-from`'s `steps.items.others`; `main()`
   asserts `other_ok` and the same task). The donors read the other item's prompt plus the host's answer, and `diff_step` builds the
   maps with `align` (rows of the last line counted from the end, the few-shot rows by span), as before. This runs on the 100-item
   subset (asserted equal to map_1's).
6. **(h), the stored rows, gates, rows, weights.**
   - **(h)** (`h_sentence`, j:2603-2614):
     - "carries" when the interval is above 0 and the mean ≥ 0.103;
     - "does not" when the mean < 0.052 or the lower end ≤ 0;
     - else "partly";
     - then, unless "does not", "the body takes part" when (arm − control) has its interval above 0, else "a direct write to the final
       norm accounts for it";
     - for the `dR` arms, "follows the item" or "does not follow the item".

     This matches GRAFT word for word. Each branch fires and none overlap.
   - **`dF_proc`** is read from diff_2b's file by host H and condition `dF_proc` (diff_2b wrote rows per item under their true labels).
     The 200 are asserted present (j:2699-2700), and known answer 42 re-decodes 4 items per task with the rebuilt `proc_maps`, near-tie
     rule. **H alone** is read from map_1's file and gated by 27.
   - **Gates.** 17, 18, 27, 42 and every 43 call `stop` before the sentences.
   - **Rows.** Written per item under their true labels, host H, with the re-decodes as `dF_proc_reproduced`.
   - **Weights.** See C1.

---

## Findings that would make a reported sentence of Run H wrong

None.

## Findings to fix

### C1. No launch command for Run H in the notes

NOTES_join.md gives only Run M's command. From the argument check (j:3130-3140: `--diff3 h`; the four base arms plus, per residual
layer, `dR_l`, `PR_l` and `dR_l_other`; `--diff2b-from`, `--alone-from`, `--ids-from`, `--questions`; no `--join4-from`), a draft
follows. It is mine, not the builder's, and needs a `BG_DRY=1` check first. Its `--weights` adds H's snapshot, which Run M did not
load. The plan's every-decode estimate is about 55 minutes (10.5 joined conditions on 200 plus 180 known-answer decodes), so
`--max-minutes 80` holds.

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/join/diff_3h --args " --out /work/out --sample join2 --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --diff3 h --joins dF_proc,P1H_proc,dF_proc_early,P1H_proc_early,dR_5,PR_5,dR_5_other,dR_8,PR_8,dR_8_other,dR_11,PR_11,dR_11_other --diff2b-from s3://pg-lineage-769063704696/results/bytegraft/join/diff_2b/out/decodes.jsonl --alone-from s3://pg-lineage-769063704696/results/bytegraft/join/map_1/out/decodes.jsonl --questions s3://pg-lineage-769063704696/results/bytegraft/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 80 --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --rows-f s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o s3://pg-lineage-769063704696/results/bytegraft/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads s3://pg-lineage-769063704696/results/bytegraft/heads/heads_1/out --pointer s3://pg-lineage-769063704696/results/bytegraft/pointer/pointer_1/out/metrics.json --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"`

## Notes

- **N1.** No on-GPU known answer checks where `ResidAdd` lands; the 43s add exact zeros. Its placement rests on the code and the dry
  run's check (layer 8's output changed at the deciding rows only, layer 9 reading it).
- **N2.** Each rotation's held-out error against the identity and the mean predictor, and its transport cosine, are recorded but no
  rule reads them (as frozen). Print them beside each `dR_l` sentence, so a "does not" from a rotation that fits worse than the identity
  is not read as a statement about H's body.
- **N3.** As in Run M: "the body" covers later rows reading the earlier deciding rows' writes through attention, and an (arm − control)
  interval below 0 prints "a direct write to the final norm accounts for it".
- **N4.** GRAFT lists Run M's known answers only. Run H's are 27, 42 and 43, plus H's 17 and 18. Say so in the run's record.

---

Verdict: Run H's code may launch as is. The launch itself needs C1's command written into the notes and checked with `BG_DRY=1`.
