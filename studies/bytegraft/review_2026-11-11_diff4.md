# Review of `diff_4` (171b772a7 to ca2e32504, worktree `interp_research-bytegraft-tails`, 2026-11-11)

diff_4 may launch as is. I found no code error that would make a reported sentence wrong:
- the layer-11 rotation is fitted exactly as in Run H, and gate 45 would see a different fit text or layer;
- `dR_11`, `PR_11` and `dR_11_other` run Run H's code path on both item sets;
- the fresh set and its pairs are diff_2a's;
- Run H's stored rows are read by true label and gated;
- the three sentences and the joined line match GRAFT step 26;
- the transport fix leaves every earlier 16-layer number as it was;
- the launch script passes the notes' arguments through the entry module.

One item should be fixed, a matter of what the frozen "item" read carries, not a code error:
- **C1.** The 240 items of "follows the item" include the 160 on which `dR_11` was chosen as Run H's one positive arm. And the
  unselected read, (dR_11 − dR_11_other) on the 80 fresh edit items alone, is not printed.

Read (read only, nothing run, no dry run):
- GRAFT step 26;
- NOTES_join.md "diff_4";
- `diff_4.sh`;
- the diff `171b772a7..ca2e32504` on `bytegraft_join.py` (`d4_sentences`, `run_diff4`, the `transport` fix, the wiring);
- `bg_launch.sh`'s module routing and `bytegraft_entry.py` at ca2e32504.

The worktree was clean at ca2e32504. Line numbers are diff lines of `bytegraft_join.py` (`run_diff4` begins at the 2,784th line of the
new file).

Classes: W would make a reported sentence wrong; C should be fixed; N is a note.

---

## Answers to the six questions

1. **The rotation and the code path.**
   - **Same fit.** `run_diff4` calls `map_moments(main, H, fit_prompts + held, …, residual_outputs(…, (11,)), "main")` with Run H's fit
     text (300 question prompts plus `dev_prompts(dev, items, dev_per_task)`; 50 held out), then `resid_rotation(rtrain, 11)`. Each
     layer's moments accumulate only that layer's rows, so fitting (11,) alone gives the same layer-11 moments as Run H's (5, 8, 11).
   - **Gate 45** compares the held-out relative error with Run H's stored value (`rotations["11"]`, the JSON key of Run H's integer
     layer) within a relative 1e-6. That one number would see a different fit text, held-out set, layer or orientation: each changes
     the 2,048 × 2,048 map, and so the error, far beyond 1e-6. Gates 47 and 48 (re-decoding `dR_11` and `PR_11` on 20 items against
     Run H's texts) test the map in use as well.
   - **Same path.** `J.diff_maps = {"rot11": {11: R}}`, `J.keep_resid = (11,)`, and every decode goes through
     `J.decode` → `diff_step` → `resid_step` (`ResidAdd`, or `FinalAdd` for `PR_11`), with `other` for `dR_11_other`, as in Run H, on
     both sets.
2. **The fresh set.** pair_1's `steps.items.ids` restricted to the word tasks, asserted 5 × 20 and disjoint from the 200. Pairs come
   from `pick_others(fresh, {}, …)`, inside the set, by join_3's rule. Gate 49 requires them equal to diff_2a's stored `fresh_pairs`
   (the same dict form).
3. **Stored rows.** From Run H's `decodes.jsonl` by host H and condition `O`, `dR_11` or `PR_11`. Run H wrote each once per item under
   its true label, so the sets are asserted equal to the 200. Gates 46 (H alone, exact), 47 and 48 (the joins, near-tie rule)
   re-decode 4 items per task, and each stops on a difference.
4. **Sentences** (`d4_sentences`).
   - **fresh:** (dR_11 − H alone) on the 80 fresh edit items: "holds on fresh items" when the interval is above 0 and the mean ≥ 0.059;
     "does not hold" when the lower end ≤ 0; else "partly".
   - **body:** (dR_11 − PR_11) on the same 80: "the body takes part on fresh items" when the interval is above 0. The alternative wording
     is the builder's; GRAFT names none.
   - **item:** (dR_11 − dR_11_other) over the 240 edit items of both sets (`diff_pair(items + fresh, …)`, 60 per task, paired draws):
     "follows the item" when the interval is above 0.
   - **joined:** "the internal part crosses at layer 11" only when all three are positive.

   All of this matches GRAFT word for word, strict, with lenient beside. Every branch can fire, and no two contradict.
5. **The transport fix.**
   - **Earlier runs.** The summary now averages over `set(MA)` instead of `range(len(MA))`. For every earlier call with all 16 layers
     (diff_1's and diff_2's landed maps, diff_2b's `proc` and `Eproc`) the two sets are equal, so a re-run gives the same stored numbers.
     `U_late` is unchanged.
   - **Run H.** Its three one-layer rotations stored 0.0 for both `transport_cosine` and `transport_identity`. Those values stay wrong in
     its files (N3).
   - **diff_4** stores the layer-11 value, its identity floor, the pair count and `per_layer` in `diff4_fit` and the results.
6. **The launch script.**
   - **Arguments.** `diff_4.sh` passes exactly the notes' arguments: `--diff4`, `--joins PR_11,dR_11,dR_11_other`, `--diff3h-from`,
     `--diff3h-metrics`, `--diff2a-metrics`, `--fresh-from`, `--questions`, join_3's items and ids, strict and earlier-strict,
     `--max-minutes 45`.
   - **Weights.** Both Bolmos, `main`'s and H's snapshots, and the tokenizer.
   - **Entry module.** `bg_launch.sh` replaces the module with `infra.aws_pg.jobs.bytegraft_entry` and puts `bytegraft_join` first in
     `--args`. The entry module enters the venv and runs the job as `__main__`.

---

## Findings that would make a reported sentence wrong

None.

## Findings to fix

### C1. "follows the item" pools the items on which `dR_11` was selected, and the fresh-only read is not printed

- **What the code does.** "item" reads (dR_11 − dR_11_other) over the 160 original edit items plus the 80 fresh ones, as frozen.
  `dR_11` became this run's subject because it was the one arm of Run H's five whose first two clauses were positive, on those same
  160 items (+0.119 over H alone). Its stored scores there carry that selection, while `dR_11_other` is decoded fresh. The 160 items
  therefore lean the pooled difference toward "follows the item".
- **What is missing.** `P` holds "fresh dR_11-O", "fresh dR_11-PR_11" and "200 dR_11-dR_11_other", but not
  (dR_11 − dR_11_other) on the 80 fresh edit items alone, the one read of this contrast with no selection in it.
- **Smallest fix.** Add `"fresh dR_11-dR_11_other": diff_pair(fresh, recs_f, "dR_11", "dR_11_other")` and print it beside the "item"
  sentence. The frozen rule stays as written; the record should say the 240 include the 160 on which the arm was chosen.

## Notes

- **N1.** Gate 45 reads one number, but it is sensitive (answer 1), and gates 47 and 48 check the map in use.
- **N2.** "Not shown on fresh items" and "does not follow the item" are the builder's wordings for cases GRAFT does not name.
- **N3.** Run H's stored `transport_cosine` and `transport_identity` (0.0 at layers 5, 8 and 11) are the old defect's output. Its
  record should mark them as not computed. diff_4 gives the true layer-11 value.
- **N4.** A free check: the new `dR_11_other` decodes on map_1's 100-item subset can be compared with Run H's stored `dR_11_other` rows
  (same code, same items, same pairs) and printed as agreeing or not, with no extra decode.

---

Verdict: diff_4 may launch as is. C1 is one added difference and one printed line.
