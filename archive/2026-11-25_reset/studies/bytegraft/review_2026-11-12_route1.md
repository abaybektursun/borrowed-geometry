# Pre-launch review: `route_1` (commit 0e5e4c038, with fdf6f092a, on research/bytegraft-tails)

Read only. Files read at the commit with `git show 0e5e4c038:<path>`: `infra/aws_pg/jobs/bytegraft_route.py`,
`bytegraft_dryrun_route.py`, `infra/aws_pg/launch/bytegraft/route_1.sh`, `studies/bytegraft/NOTES_route.md`, the parts of
`bytegraft_join.py` the job calls (`Join.capture`, `extend`, `start`, `align`, `row_set`, `step`, `host`, `decode`, `task_draws`,
`summarize`, `decode_against`, `flags_by`, `pick_others`, `template_bytes`), `bytegraft_heads.py` (`HeadCapture`, `patch_spans`,
`token_spans`, `row_map`, `at_rows`), `bytegraft_select.py` (`capture_attention`, `head_weights`, `ends` and its callers), GRAFT step 30
(main bytegraft worktree, `GRAFT.md:480-522`), `NOTES_attention.md`. The worktree was clean at 0e5e4c038 before and after.

Forward code, transformers 4.57.3 (`modeling_olmo2.py`, read for the diff_1 review): `Olmo2DecoderLayer` calls `self_attn` with
`hidden_states=` and `position_embeddings=` as keywords and applies `post_attention_layernorm` to the attention output before the
residual add. In `Olmo2Attention`, `q_norm` and `k_norm` act on the flat projections, then the view to (rows, heads, 128), then
`apply_rotary_pos_emb` with `rotate_half`, then attention scaled by `head_dim**-0.5`. o_proj has no bias. `modeling_bolmo.py` is not
on the laptop, so it was read through `NOTES_attention.md`. That note records the same structure: flat QK norm, rotary on the patch
index, causal full attention, no bias, keyword-only `self_attn` call. Two things back it up. `bytegraft_select.capture_attention`
reads `kwargs["hidden_states"]` and `kwargs["position_embeddings"]` on both F and O, and `head_weights` checks the same recomputation
against the forward's own head outputs within `PATTERN_TOL`. Both ran on the instance in select_1 without raising.

Counts: W 0, C 3, N 8. Launch as is, as far as the code goes. GRAFT's own launch condition (N5) is not met in the files I can see.

## Answers to the questions

1. **Attention weights.**
   - `qkv` (bytegraft_route.py:50-60) uses each layer's own modules: `q_norm(q_proj(h))` and `k_norm(k_proj(h))` on the flat 2048
     projections, then `view(P, 16, 128)`, then rotary with the cos and sin captured from that model's own forward.
   - Main's cos and sin are captured in `Route.__enter__` (:101-103), F's in `RouteJoin.capture` (:158-159). So main's rotary uses
     token positions and F's uses patch positions, exactly as each forward did.
   - `weights` (:63-65) takes the float32 softmax of k[:row+1]·q[row] × 128^-0.5. Restricting keys to rows up to `row` is the causal
     mask.
   - Main runs with `use_cache=False` on one unpadded sequence, F on its full parse. So each recomputed weight row is the row the
     forward used, up to float32 rounding.
   - At run time the job never compares the weights themselves, since sdpa returns none. It compares weights · values:
     - for main (`rnone`, :140-141), the full o_proj output against the forward's own output in the same forward;
     - for F (`rjoin`, :142-144), the o_proj input against F's own o_proj input (`HeadCapture.z` from the same capture).
   - Both comparisons run at every layer, every deciding row and every step of the 20 known-answer items (5 per task). The tolerance
     is 1e-3 of the largest entry, and either one stops the job (:286-290).
2. **Values. What each cell uses** (`Route.put`, :111-146):
   - `rnone`: main's q, k, v from `held[L]`, which is main's attention input in this very forward, with main's o_proj.
   - `rjoin`: F's q, k, v from `fa[L]` (F's attention input from F's own parse at this step), with F's o_proj.
   - `w_only` and `w_other`: F's weights at F's row qF (for `w_other`, from the other item's F parse), moved onto main's rows by `P`
     (:132-135). Main's values `vm[:, :q+1]` come from `held[L]`, which is the host stream of this joined forward: rows before the
     last prompt row are main's own, and the deciding rows carry this cell's own writes from the earlier layers. Main's o_proj.
   - `v_only`: main's weights from `held[L]` (the same joined stream). F's values `vf` come from F's own forward, taken at
     `h2f[k]` for each host key row. F's o_proj.

   No cell takes anything from a clean main run.
3. **Output projection and placement.**
   - The o_proj follows the values (:138): `am` for `rnone`, `w_only`, `w_other`; `af` for `rjoin`, `v_only`.
   - `z = einsum("hk,hkd->hd").reshape(-1)` puts head h at columns h·128 to (h+1)·128. That is the forward's
     `transpose(1, 2).reshape` order, and it matches `qkv`'s view.
   - `new[0, q] = o` replaces main's whole o_proj output at q (all 16 heads) inside the o_proj forward hook. Main's
     `post_attention_layernorm` then acts on it: the same place the replace form writes.
4. **Cache.** There is none.
   - Every host step is a full forward over all ids with `use_cache=False` (:191). Earlier generated rows are recomputed at step t,
     and the cell's writes are applied again at all deciding rows. The stored join's loop (`Join.step`, join.py:899) does the same.
   - F's state at step t is the converged parse from `extend`. Earlier boundary bits are fixed, and the forward runs over every patch.
     `attn` is set from the same final capture that produced `z` (:167-171, join.py:815-823).
   - A memo hit returns the stored dict, which already holds its own `attn`. The memo is cleared after every cell and every
     known-answer item.
   - I found nothing that lets step t see a different stream from the one the forward saw. Gate 2's tolerance would stop the job if
     F's `attn` and `z` ever came from different forwards.
5. **Row matching.**
   - Deciding rows are `row_set("deciding", F∩S matched rows)` in every cell (:180-184). That is the replace form's rule, so a deciding
     row with no F partner keeps main's output in all five cells and in the stored join alike.
   - The key-row rule is used only where the two models mix:
     - `w_only` and `w_other`: F rows map to host rows (`f2h`);
     - `v_only`: host rows map to F rows (`h2f`).
   - `rjoin` uses F's own keys and values with no mapping, so the positive control is the stored join whatever the key rule does.
   - Two small asymmetries exist; they affect about 0.7% of rows (N8):
     - In `w_only`, a host token inside an F patch gets weight only if it holds the patch's last byte.
     - In `v_only`, each such token gets the patch's F value.

   The rule is not applied to `rnone` or `rjoin` because they do not need it.
6. **`w_other`.**
   - The weight row still sums to 1: `P` has exactly one 1 per F row (:134), and the job prints the largest departure after the
     mapping (:342-343).
   - The number of host rows that receive weight is not kept. The other item's last line has its own number of patches. They are
     compared counted from the end, so:
     - a longer last line puts its first rows on the tail of the few-shot lines;
     - a shorter one leaves the current item's first last-line rows with no weight.
   - The fallback for a byte with no holder (`holder(dst, template − 1)`, :85) fires only for a shifted byte before 0 or past the
     host's end. That cannot happen for key rows up to a matched deciding row, so it is effectively never used.
   - See C3 for the consequence.
7. **Identity pair and positive control.**
   - Both are numeric comparisons on the real models at run time, on 20 test items at every layer, deciding row and step, with
     tolerance 1e-3 of the largest entry. Both stop the job (:286-290). Both also compare texts against the stored rows under the
     near-tie rule (`decode_against`, stop at the first difference).
   - The small layer (`Tiny`, dryrun_route.py:66-96) has the real structure: RMSNorm over the flat 16-wide projections before a split
     into 4 heads of 4, rotary with `rotate_half`, causal softmax scaled by d^-0.5.
   - Its reference follows the same order of operations. So it shows that the three defects are detectable. It does not show that the
     structure matches HF; only the run-time identity pair shows that.
   - On the real models, the identity pair would catch two of the defects: rotary left out, and key rows shifted by one. Each changes
     main's weights at every layer, far beyond 1e-3.
   - A values swap is caught only inside the `rnone` branch. A swap or wrong mapping inside the `w_only` or `v_only` branch is not
     caught by either known answer (C1).
8. **Gates and failing inputs.**
   - 1 (texts): an altered stored main-alone row, run through the job.
   - 2 (texts): an altered stored deciding row, run through the job.
   - 4: an item paired with itself, run through the job.
   - 3: the rule only, on an unnormalized row.
   - 1 and 2 (tolerance): no job-level failing input. The defects are registered on `Tiny` through `qkv` and `weights`. On the fakes,
     `test_hook` runs them through `J.host` without asserting that the gap exceeds the tolerance (N2).
   - The gate a wrong run would pass is 3. Any softmax row sums to 1 whatever the q, k or rows, and a NaN is dropped by Python's `max`
     (N1).
9. **Sentences.**
   - The six sentences match GRAFT step 30. "F's values alone" takes "reach" and "give", which GRAFT leaves implicit (N4).
   - "Holds 0 or lies below 0" is read as lo ≤ 0, after `SEL.ends`.
   - d1 and d2 are computed on both item sets, strict and lenient.
   - At most one sentence prints, because of the order in `route_word` (:203-209). The frozen conditions for "reaches" and "gives
     nothing" could in principle both hold. On the test items they cannot (N3).
   - Control line: the clause ", and the same from another item's weights" is appended when (w_only − w_other) holds 0 on both sets
     (:328-329).
   - The second printing on items with no unmatched row is there (:312), but its subset is chosen after treatment (C2).
   - The interaction `join − w_only − v_only + none` is printed with its interval.
10. **fdf6f092a and `ends`.**
   - The seed `[SEED, *name bytes]` is distinct for every task. Names differ in some byte or in length, and none has a zero byte, so
     numpy's padding of short seeds with zeros cannot make two names collide.
   - `test_draws` fails under the old rule: `ins_word` and `sub_word` give equal draws.
   - Neither commit touches a stored result file. `ends` changes only what select's `final`, `combine`, `final2` and `final3` print
     on a rerun, and only for an interval end within 5e-10 of 0. Real ends are multiples of about 1/160 or interpolations between
     them, so they are not affected.
   - For select_3, the stored ends (test lower 1.7e-18, fresh lower 0.000, old seed) printed "mixed". The same ends rounded read
     "matches", as the builder says.
   - A rerun at 0e5e4c038 would also use the new seed, and its ends move. JOURNAL.md:3697-3699 (AUDIT h2) gives lower ends of 0.006
     and 0.006, which print "the agents are above a script without the attention-change rankings". So "now reads matches" is true of
     the stored ends only, not of a rerun. The stored frozen reading stays "mixed", with the audit's correction beside it.
11. **Fairness.**
   - `w_only` receives only F's weights:
     - rows other than deciding rows are never written;
     - there is no host cache;
     - `fz` is read only for `rjoin`'s check;
     - the S parse decides only which rows are carried.
   - The o_proj pairing and the post-attention norm are the same as in the frozen design.
   - The two unfair spots are C2 (the second printing's subset depends on two cells' own decodes) and C3 (`w_other` may write at
     fewer rows and puts weight on other row types).

## Findings

**C1. The new cells' arithmetic has no known answer.** The parts in question are:
- the `P` move of F's weights and main's o_proj in `w_only` and `w_other` (bytegraft_route.py:131-135, 138);
- the `h2f` value lookup and F's o_proj in `v_only` (:126, 138).

The identity pair and the positive control exercise only the `rnone` and `rjoin` branches. In the dry run, `test_hook` runs `w_only`
and `v_only` on the fakes but checks only that their weights sum to 1 (dryrun_route.py:51-60). A wrong value source, a wrong o_proj
or a wrong row map in these branches would pass every gate. These cells decide the headline.

I read the branches line by line and found them correct. So this is a missing check, not a known error.

Smallest fix, before launch:
- Factor the per-row cell arithmetic of `put` into a function.
- In the dry run, check it on the `Tiny` pair (a1 as main, a2 as F) with a row map that is not one-to-one: two host rows inside one F
  row, and one F row over two host rows. Compare against a reference written from the definition:
  - `w_only`: F's softmax summed onto host rows by the last-byte rule, times main's values, times main's o_proj;
  - `v_only`: main's softmax times F's value at the holding row, times F's o_proj.
- Optional, at run time: record main's identity gap and F's z gap in every cell's forward, not only in `rnone` and `rjoin`. Both
  references are already in hand (`out[0, q]` and `fz`). Stop above the tolerance.

**C2. The second printing's subset is chosen after treatment.** `clean` (:310) keeps an item only if neither of two cells' own
decodes had an unmatched row at any step:
- `w_only`, counting F rows (`f_keys_moved`);
- `v_only`, counting every host row (`h_keys_moved`, :188, :194).

Generated rows differ by cell. So an item can be dropped because `w_only` or `v_only` produced tokens that do not line up with F's
patches, and such tokens are more often wrong. `h_keys_moved` also counts the newest host row whenever F has not closed a patch there.

The subset then favours items where those two cells decoded cleanly. That can raise their accuracy against `join` and `none`, whose
rows come from other trajectories. NOTES_route.md counts 42 of 1,509 test steps with an unmatched deciding row. 1,349 of those 1,509 steps
have a generated row as the deciding row, so the effect has room to be nonzero.

Smallest fix: define the subset from the prompt alone. That is every host prompt row with an exact F partner in F's prompt parse,
which is the same in every cell. It equals `v_only`'s step-0 `h_keys_moved == 0`, so it can also be recomputed from the saved
decodes. Separately, print per cell the number of steps whose deciding row was unmatched.

**C3. `w_other` is not matched to `w_only` on rows written or on where its weight lands.**
- **Rows written.** For `w_other`, the deciding rows with an F partner come from `align` on the other item's parse (:180-184).
  Wherever that parse has no partner, the row keeps main's output. `w_other` can therefore write at fewer rows than `w_only`.
- **Where the weight lands.** The other item's last-line F rows are placed counted from the end (`key_map` with `shift`, :78-85). If
  that line is longer, its first rows' weight lands on the few-shot lines.

Neither quantity is saved or printed. So (w_only − w_other) can be above 0 for these reasons rather than because the weights belong
to the item. The frozen clause is appended only when the difference holds 0, and the control line is the only reading of it.

Smallest fix: for `w_only` and `w_other`, save and print:
- the mean share of deciding rows written per step (from `steps[*].rows` and `carried_share`);
- the weight mass that last-line F rows place on few-shot rows (sum of `A` over host rows below `template`, from F rows at or after
  `template`).

Print both beside the control line.

**N1. Gate 3 cannot fail, and the gap maximum drops NaN.**
- `sums_to_one` (:212-214) is read on `rnone` and `rjoin` only. Their rows are softmax outputs and sum to 1 whatever the q, k or rows.
- `self.sum_dev = max(self.sum_dev, x)` and `self.gap = max(self.gap, x)` (:136, 141, 144) keep the old value when x is NaN, because
  Python's `max` compares with `>`. A NaN gap therefore passes gates 1 to 3 numerically. The text comparison would still catch NaN
  logits.
- Fix: `assert math.isfinite(x)` before each `max`.

**N2. The tolerance gates have no job-level failing input.** The three defects are registered on `Tiny` through `qkv` and `weights`,
not through `Route.put` and the job's gate. On the fakes, `test_hook` reads the defect gaps without asserting them. On the real models
the identity pair would catch rotary left out and keys shifted, as answered in item 7.

**N3. The frozen conditions overlap in principle.** "Reaches" (lo of d2 ≤ 0 on both sets) and "gives nothing" (lo of d1 ≤ 0 on both)
can both be true in principle, and the code's order then prints "reaches".
- On the 160 test items, d1 + d2 = join − none, with mean 0.494.
- Each interval's half-width is at most about 1.96 × 0.079 = 0.155. That is the largest standard error for a mean of four task means
  over 40 items each.
- So the two lower ends cannot both be ≤ 0, and the same holds for the values sentences.
- The second printing has fewer items, so its margin is thinner, but still unlikely to be crossed.

**N4. The values sentences are not stated word for word.** "F's values alone reach the join", "give nothing" and "give part of the
join's gain" (:37). GRAFT says only "the same four ... with the words 'F's values alone'". The verb agreement is the builder's.

**N5. GRAFT's launch condition is unmet.** Step 30's fourth line is still "owed before launch" (literature pass 10), and the step says
"The step does not launch without it" (`GRAFT.md:503-505`; `HANDOFF.md:13`). No pass-10 file is under `studies/bytegraft/` in the main
bytegraft worktree; the latest is `research_pass_2026-11-11c.md`, pass 9. This is not a code finding.

**N6. The rounding is a rule change after select_3 was unblinded.** It is applied only to future prints. If a select sentence is ever
reprinted with it, the stored frozen sentence should stay beside it as the headline, with the rounding recorded as a dated deviation.

**N7. Python loops in `put`.**
- `put` builds `P` with CPU index tensors on a CUDA tensor (:134). PyTorch accepts CPU indices for a CUDA tensor; if it did not, the
  first `w_only` step would fail loudly after the known answers.
- The loop over deciding rows (:123) runs in Python per layer. That is cheap at about 11 rows.

**N8. Mapping asymmetry between `w_only` and `v_only`.**
- In `w_only`, host tokens inside one F patch other than its last get no weight.
- In `v_only`, each such token gets the patch's F value, so a patch's value enters once per token.

This affects about 0.7% of rows. The second printing (after C2's fix) bounds it.

Verdict: launch as is. No finding would make the frozen headline wrong as the code stands. C1 is a missing check on the branches that
decide the headline. It is cheap and offline, and it is worth adding before launch, since the launch waits on literature pass 10
anyway (N5). C2 and C3 change only the second printing and the control's reporting; most of both can be recomputed from the saved
decodes afterwards. The weight mass on few-shot rows cannot: it is not saved.

Least sure:
1. `modeling_bolmo.py` was not read directly. Its attention call and its patch-index rotary are taken from `NOTES_attention.md` and from
   select_1's run of the same capture on F. If either were wrong, gate 2's tolerance would stop the job; it would not mislead.
2. The size of the C2 and C3 effects. How many unmatched rows lie in generated rows rather than prompt rows, and `w_other`'s share of
   rows written, need S3 records I did not read.
