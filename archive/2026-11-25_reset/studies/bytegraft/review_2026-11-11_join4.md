# Review of the diff that makes `join_4` (87cbfadcd to 425fde913, worktree `interp_research-bytegraft-tails`, 2026-11-11)

join_4 may launch as is. I found no error that would make a reported number wrong:
- the row sets are cut at the right row;
- they restrict only the host's carried rows;
- the layer split is the last four layers of 16 on both models;
- the shares are paired within task;
- known answers 10, 13 and 14 can stop the job;
- the cost fits the stated 52 GPU-minutes.

Two items weaken what the readings can carry:
- **C1.** On items where the last prompt row is not carried at the first step, `context` equals `all` at that step and `deciding`
  equals O alone. Both shares are exact for the join as built. The coordinator's reading (share(deciding) a lower bound, share(context)
  unaffected) is half right: relative to a join that could carry that row, share(context) is raised and share(deciding) lowered on
  those items. There is no summary count of them.
- **C2.** The partition check runs inside each condition's own step, where it cannot fail. The stated known answer ("context ∪
  deciding = the `all` row set") needs a check across conditions at the first step, where all three read the same text.

Read (read only, nothing run, no dry run):
- `git diff 87cbfadcd 425fde913` on the three named files;
- `bytegraft_join.py` at 425fde913 where needed: `:126, 170-230, 410-425, 480-560, 566-567, 742-790, 1060-1075, 1160-1170, 1215-1290`;
- `bytegraft_dryrun_join.py:1004-1093`.

The worktree was clean at 425fde913. Line numbers: `j:` is `bytegraft_join.py` at 425fde913.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **Row sets.**
   - **The last prompt row.** `row_set` (j:485-488) puts the carried rows r ≥ n_prompt − 1 in `deciding` and r < n_prompt − 1 in
     `context`. n_prompt = len([BOS] + encode(context)) (j:566-567), so row n_prompt − 1 is the prompt's last token, for every task.
     At the first step the host reads its logits there (`logits[0, -1]` with len(ids) = n_prompt): it is the row whose output is the
     first answer token.
   - **Generated rows.** The threshold is fixed per item, so every generated row has index ≥ n_prompt and stays in `deciding` as the
     text grows. None moves into `context`.
   - **Only the host's rows are restricted.** The donors F and S parse and run on the full text before the step (unchanged), and the
     restriction filters `shared` only (j:504-508). The row rule (matched in both parses) is kept.
   - **Under `context`.** The deciding rows get no correction at any layer (events false there), so their attention outputs are O's
     own, computed over context rows whose streams F's writes have changed. That is the intended reading. F's states at prompt rows do
     not change with later bytes: the prompt's parse bits are fixed by `start`, `extend` sets only the new positions' bits, and F is
     causal. So the context writes are the same at every step.
2. **Layer split.**
   - **Indexing.** `late` holds heads with L ≥ 16 − 4 (layers 12 to 15), `early` holds L < 12 (j:420). Donor z and host hooks are both
     indexed by body-layer position (`HeadCapture` and `HeadHybrid` over `T.body`; geometry asserted equal at `Join.__init__`), so layer
     L of F feeds layer L of O.
   - **Other layers.** A layer outside the range has events all false, so the correction there is an exact zero added to O's output,
     and the deciding rows keep O's own attention output at those layers.
3. **The shares** (`localize`, j:742-771).
   - **Flags.** Strict (`correct`), and the old rule separately (j:1280-1281).
   - **Pairing.** One `task_draws` per task for O, `all` and the condition, so they are resampled together.
   - **Formula.** Point share = (mean over tasks of the condition's gain over O) / (mean over tasks of all − O). Interval: the
     2.5th and 97.5th percentiles of the per-draw ratio, with draws where G is exactly 0 left out (N2).
   - **Guard.** When all − O has no interval above 0, the only sentence is "the gain did not reproduce". The shares are still computed
     and stored.
   - **Can each sentence print and fail to print?**
     - Context sentence: prints on the context fake, fails to print on the late fake.
     - Deciding sentence and "last four layers": print on the late fake.
     - "Neither", "both layer ranges", "layers 0 to 11" and "no gain": print on hand-built flags (dryrun:1039-1076).
   - **Nesting.** It hides only the layer sentences. The layer shares, with their intervals, are in `shares` and printed whatever the
     sentences say (j:769-771, 1283-1284).
   - **The rule.** The sentences read the point share alone, as frozen (N3).
4. **Known answers.**
   - **KA10** (j:1233-1246) compares, with `--earlier-strict`, each item's whole strict text, strict flag and old flag against the
     earlier run's records for O_plain, O and `all`. It covers all 480 items, during the main decodes, and stops at the first
     difference. It can fail; a stored `all` text that differs is registered (dryrun:1091-1093).
   - **Which rows KA10 reads.** `--items-from` names the run. The launch line points to join_3's `decodes.jsonl`, and `--ids-from` to
     join_3's `metrics.json`, whose ids are asserted equal (j:1071-1073). If join_2's rows were named by mistake, the whole-text
     comparison fails at the first item (shorter texts, no `correct_old`), so the error is loud.
   - **Same path as join_3.** `all` runs first in each item with a fresh memo, as in join_3, and both runs use the same `LandedHybrid`.
   - **KA13** (j:774-786). The late and early hybrids in one forward against `deciding`. It is exact by construction: at each layer one
     hybrid adds the same correction `deciding` adds and the other adds an exact zero. So it can fail only if the split is not a
     partition of the layers. That is its use; it has no registered failing input (N1).
   - **KA14.** The empty row set against O alone's tokens. Exact; no registered failing input (N1).
   - **Stops.** Both stop through `gates` (j:1163-1167).
5. **Qualification (a).** C1. The count is in each row (`steps[0].last_carried` for every condition) but nowhere summed. No other
   asymmetry biases the comparison:
   - every carried row is in exactly one set;
   - uncarried rows are left out of `all`, `context` and `deciding` alike;
   - the sets differ in row count by design (the whole few-shot prompt against one row plus the answer's rows), which the shares do
     not weigh.

   One thing to keep in the reading: the last prompt row is a prompt row in `deciding`. F's attention output there already reads F's
   whole prompt, so `deciding` can carry F's reading of the prompt through that one row.
6. **Cost.**
   - **Steps.** At most 13,000 joined steps (5 conditions × about 2,600 strict steps). Steps whose text equals `all`'s reuse its donor
     parses and cost one O forward.
   - **Rate.** join_3's 2,043.8 s of main decodes covered four joins (about 10,300 steps) plus O alone and F's 480 strict decodes. That
     is about 0.18 s per joined step, so 13,000 steps take at most about 39 minutes.
   - **Total.** O alone twice, 2 minutes; known answers 1 to 6, 3, 13 and 14, about 4 minutes; start, 7 minutes: about 52 GPU-minutes
     at most, as stated.
   - **No new memory** is held beyond join_3's.

---

## Findings that would make a reported number wrong

None.

---

## Findings that weaken what a result can carry

### C1. Where the last prompt row is not carried at the first step, the first answer token can only count for `context` (j:485-488, 504-508)

- **What happens.** On such an item, `all`'s carried rows at step 0 hold no deciding row. So `context` carries exactly `all`'s rows,
  with the same first token. `deciding` carries none, so its first token is O's.
- **For the join as built, both shares are exact.** `all` itself has no write at that row there, so the content enters only through
  the context rows.
- **Relative to a join that could carry that row,** these items raise share(context) and lower share(deciding). So the coordinator's
  "share(context) is not affected" does not hold. The effect is largest on contains_char and contains_word, where the first token
  decides the item.
- **Fix.** Count, per task and overall, the items whose last prompt row is carried at step 0 (`all`'s `steps[0].last_carried`). Print
  both shares again on that subset, where both routes are open, beside the headline. Records only; no compute.

### C2. The partition check cannot fail on the real code; the stated known answer needs a check across conditions (j:504-506)

- **What happens.** The assertion compares `context` and `deciding` computed from the same `shared` by two complementary predicates in
  the same step, so it always holds. A wrong threshold that is still a partition (both at n_prompt − 2, for instance) passes. The fake's
  "one carried row at the first step" is the only check of the threshold.
- **Fix.** At step 0 all three conditions read the same text. After each item, assert from the stored rows that, at step 0, context's
  carried count + deciding's carried count = all's carried count, with each count = carried_share × n_prompt rounded. Also assert that
  deciding's `last_carried` equals all's. This checks the restriction against `all`'s own row set on the real models; no compute.

---

## Small items

- **N1.** KA13 and KA14 have no registered failing inputs. For example: a split that leaves layer 11 in neither range (or in both); an
  empty row set that keeps the BOS row.
- **N2.** The share interval leaves out only draws where G is exactly 0. A draw with G slightly below or above 0 gives a ratio in the
  tails. Print the share of draws with G ≤ 0 beside each interval.
- **N3.** As frozen, each sentence reads the point share against 2/3. A point share of 0.67 with interval [0.3, 1.0] prints
  "suffice". The interval is printed beside it, so a reader can see this; the summary should keep the two together.

---

## What I checked and found correct

- `row_set` and the `rows` path in `step`: the restriction comes after the row rule and before `at_rows` and `events`; `last` and
  `share` are of the restricted set (j:485-523).
- `host` passes `ROWS.get(kind)`, `n_prompt` and `split` (j:544-545). The match-write path passes `n_prompt` too.
- `late_plus_early`: two `LandedHybrid`s from `self.split`, and the summed per-layer record (j:516-522).
- `localize`: groups, guard, shares, nesting, sum of shares, and differences against O and against `all` (j:742-771).
- `--localize`: no F decode (F's strict record copied from join_3's rows); no O + P0; `tables` without S and without O + P0
  (readings None, paired against O only); `equals_all` per join.
- The items are join_3's in its order, asserted equal to join_3's metrics ids (j:1068-1073).

## What I did not check

- The dry run (not run, by instruction).
- join_3's stored rows: that each holds `correct_old`, and that F's record holds the full strict text after its C3 fix.
- How often the last prompt row is carried at step 0 on the real prompts. This is a first-run read; C1 records it.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| C1 | j:485-488, 504-508 | Where the last prompt row is uncarried at step 0, the first token counts only for `context`; no count summed | Count per task; print both shares on the subset where it is carried |
| C2 | j:504-506 | The in-step partition assert cannot fail; no check against `all`'s row set | At step 0, assert context + deciding carried counts = all's, and equal `last_carried` |

Verdict: join_4 may launch as is. C1 and C2 are records and an assertion on stored rows, cost nothing on the GPU, and could go in
before launch.
