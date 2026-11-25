# Review of `diff_3` Run M (988d97f76 to 659f07276, worktree `interp_research-bytegraft-tails`, 2026-11-11)

Run M may launch as is. I found nothing that would make one of Run M's sentences wrong:
- `PD`, `PD_early` and `PD_late` add exactly the replace-form join's per-layer landed changes, measured against `main`'s unmodified
  forward, once at the final norm's input, at the same deciding rows. The join minus its control is then exactly what `main`'s layers
  do differently because of the writes.
- The stored joins are read by true label from `join_4`'s file, under the same strict rule and decode length.
- `P2` on `main` is `diff_2a`'s formula with `main` as host and reader.
- Sentence (m) and the `P2` sentence match GRAFT step 23 word for word.
- Every gate stops before the sentences.

There are five notes. Run H's code was not reviewed.

Read (read only, nothing run, no dry run):
- GRAFT step 23 (rule (m), the `P2` addition and the fourth line of its rules);
- NOTES_join.md "diff_3";
- the diff `988d97f76..659f07276` on `bytegraft_join.py`, Run M's parts: `DirectAdd`, `direct_step`, `ratio_summary`, `m_sentence`,
  `p2_main_sentence`, `run_diff3m`, and the `main()` wiring;
- `join_4`'s row writing at 425fde913.

The worktree was clean at 659f07276. Line numbers: `j:` is `bytegraft_join.py` at 659f07276.

Classes: W would make a reported sentence of Run M wrong; C should be fixed; N is a note.

---

## Answers to the six questions

1. **`PD`** (`direct_step`, j:997-1010; `DirectAdd`, j:415-450).
   - **The vector.** F_out_l = F's head inputs at F's rows matched to `main`'s carried deciding rows, times F's o_proj weight. The
     replace form puts exactly this vector in o_proj's output (its correction z_F W_Fᵀ − z_H W_Hᵀ leaves z_F W_Fᵀ). The rows are
     `row_set("deciding", shared, n_prompt)`, the same set the join carries, recomputed at every step from the parses of that step's
     text.
   - **main_out_l is from the unmodified forward.** o_proj forward hooks on the layers of the set keep `main`'s own output at those rows,
     in the same forward that carries the control. No join hook is active, and the only write is the pre-hook on `model.norm`, which
     fires after the last layer, so it cannot feed back into any main_out_l.
   - **Each term normed separately.** n_l is layer l's own `post_attention_layernorm` called through `forward` (no hook sees it),
     applied to F_out_l and to main_out_l separately and then subtracted. That is how the replace form lands n_l(F_out_l) in place of
     n_l(main_out_l).
   - **Once per forward, on `main` only.** `assert da.norm_calls == 1 and da.calls == len(f_out)`. The hooks are installed on
     `self.models["O"]` (`main`) inside the host forward only. F's and S's forwards run earlier in `extend`, on other model objects.
2. **Is it a fair direct path?**
   - **The decomposition.** At a deciding row, the join's final residual minus the unmodified forward's is:
     - (a) Σ over l in the set of n_l(F_out_l) − n_l(main_out_l^clean);
     - (b) every MLP's output change on the modified stream;
     - (c) the attention output change at layers outside the set;
     - (d) the change in what later rows read from the modified earlier deciding rows through attention.

     The control adds (a) exactly. So join − control at that step is (b) + (c) + (d) and the final norm's response to them; with a body
     that passes the writes on unchanged, the two are equal (the dry run's `IdentityBody` check).
   - **The candidate difference named in the request** (the landed change being n_l(F_out_l) − n_l(main_out_l on the modified stream))
     does not arise. At layers in the set the replace form discards the host's own output, so main_out_l^mod never enters the join's
     residual. Its change relative to the clean forward at that layer is (a)'s term.
   - **The final norm's RMS.** Both pass through the same final norm. The join's input carries (b) to (d) on top of (a), so the norm's
     response to those is part of the body's term, and is 0 when they are 0.
   - **What could make "the body takes part" print for another reason, or hide it.** Nothing in the construction. Two things the
     sentence includes or lumps together, both stated in N4:
     - the control's additions at earlier deciding rows have no effect (only the last row's logits are read), so "the body" includes
       later rows reading the earlier rows' writes through attention, (d);
     - an interval below 0 (the body working against the write) prints the same sentence as one holding 0, as the rule is frozen.
3. **The stored rows** (j:2633-2636).
   - **Labels.** `join_4` wrote each row as `json.dumps(recs[c][x["id"]])`. Its three joins came from `J.decode(x, c)`, which sets
     `condition` to c; O_plain and F carry their own labels; nothing was decoded under another name. Reading by condition is safe.
   - **Coverage, rule and length.** The 200 ids are asserted present. `join_4` decoded the strictified items with the same stop
     (len(strict gold) + 8), the same `row_set`, and the same head sets (`LATE = 4`).
   - **Known answer 40** re-decodes 4 items per task of each join with the near-tie rule and stops on a difference. The stored rows are
     not written again.
4. **`P2` on `main`.**
   - **Formula.** `J.p_main` holds `main`'s raw `lm_head.weight` and `main.model.norm`. `logit_step`'s "logit2" branch adds
     (n_final(x_F) − n_final(x_S)) · Uᵀ at the carried deciding rows through `LogitAdd` (one `lm_head` call asserted). x_F and x_S are
     the donors' last-body-layer outputs at their matched rows. That is the formula reviewed for `diff_2a`, with host and reader both
     `main`. P1's U′ and r_main are not needed.
   - **Known answer 44** (`P2_zero`, S as both donors) adds exact zeros and requires `main` alone's tokens on 20 items.
5. **The sentences** (j:2597-2621).
   - **(m)** reads (join − control) on the edit tasks, strict: interval above 0 gives "the body takes part"; otherwise "a direct write
     to the final norm accounts for it". This matches GRAFT word for word. The two are exclusive and both can fire.
   - **The share** (`ratio_summary`) is (control − alone) / (join − alone): the ratio of the two means of task means on the 160 edit
     items, with a percentile interval of the per-draw ratio from the same task draws. "No share" prints when the denominator's interval
     holds 0 or lies wholly below 0; the frozen text names neither case (N2).
   - **`P2`.** (deciding − P2) with its lower end ≤ 0 gives "proxy tuning on body outputs reaches the join on main"; otherwise "the join
     on main is above proxy tuning on body outputs". This matches GRAFT word for word.
   - **Paired items.** All differences are paired on the same ids (`diff_pair`), with lenient printed beside.
6. **Gates, rows, weights.**
   - **Gates.** main's 1 to 6, 13 and 14 (row-set identities), 24, three 40s, three 41s and 44 each `stop` before the sentences are
     computed.
   - **Rows.** main alone is written once after 24; the re-decoded joins as `<join>_reproduced`; `PD`, `PD_early`, `PD_late` and `P2`
     per item under their true labels, host "main".
   - **Weights.** `--weights` holds Bolmo-1B-Stage1, Bolmo-1B, `main`'s snapshot and the tokenizer: all Run M loads.
   - **Estimate.** Four joined conditions on 200 plus 140 known-answer decodes, `main` alone, and 1 minute: about 29 against 80.

---

## Findings that would make a reported sentence of Run M wrong

None.

## Findings to fix

None.

## Notes

- **N1.** The share's interval is a percentile of per-draw ratios. Draws whose denominator is positive but small give extreme ratios in
  the tails. Print the share of draws with a denominator at or below 0.01 beside the interval.
- **N2.** "No share" also covers a gain interval wholly below 0. The frozen text gives no rule there, and the builder's reading is the
  sensible one; the coordinator should confirm it in GRAFT.
- **N3.** Known answers 41 and 44 add exact zeros and check plumbing only. The content of `PD` rests on the code and the dry run's
  `IdentityBody` check (join equals control within 1e-4 when the body passes writes on unchanged).
- **N4.** State beside (m) what "the body" covers here: every change `main`'s layers make because of the writes, including later rows
  reading the earlier deciding rows' writes through attention. Also, an interval below 0 (the body working against the write) prints
  "a direct write … accounts for it".
- **N5.** GRAFT names `srows_1`'s rows for known answer 40. The job reads `join_4`'s, which the notes say equal `srows_1`'s on the 200
  (text and tokens), checked offline. Say so in the run's record.

---

Verdict: Run M may launch as is.
