# Review of the diff that makes `join_2` (eafdfbab3 to 02134ff55, 2026-11-11)

join_2 may launch after one fix (W1). In the assembled condition the match connection decides whether to act from O alone's first
token, not from the forward the write goes into. The coordinator's decision is that the assembled system decides from its own state.

The rest is right against question 5's script and README:
- the same encoder bytes, read, match, threshold, units, direction, row and layer;
- the write only on the forward that decides the first answer token;
- the joined row's norm in the assembled condition;
- the interference contrast differs only by the write;
- the F decode is the reviewed `decode`;
- the `--joins` fix keeps join_1's counts.

Two C items: known answer 8 counts items where the job's condition does not act, though question 5 wrote on all 100 (C1). And the
character-task sample left after exclusion is mostly words outside connector_1's 4-to-10-letter range (C2).

Read (read only, nothing run, no dry run): `git diff eafdfbab3 02134ff55 -- bytegraft_join.py` and the new file whole (814 lines);
`studies/bytegraft/bench/q_match_contains_o.py`; `q_match_contains.py` (`LAST`, `offsets`); `q_assembled_f1.py` (`surface`);
`match_contains_o.README.txt` in `../interp_research-bytegraft`. The worktree was clean at 02134ff55. Line numbers are `j:` for
`bytegraft_join.py` at 02134ff55 and `q5:` for `q_match_contains_o.py`.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **The match connection against question 5.** The same in every part:
   - **Encoder state.** S's local encoder output, via `_decide` at offset 0, then one plain forward under `Capture`, read at id t + 1
     for text byte t (j:206-214). This is bench_1's `readout` path, which question 5 used (q5:100).
   - **Bytes.** The named letter's byte and each byte of the word (j:208-210). `surface` gives character offsets, converted to bytes;
     on contains_char's ASCII prompts they equal `offsets(prompt, LAST)`.
   - **Read.** ((x − mu)/sd) W + b, in float64, from the exported arrays (j:196, 214; `ridge_out`).
   - **Match.** max over the word's bytes of r(word byte) · r(letter byte) (j:215; q5:59-63).
   - **Threshold and strength.** θ and s = `strength_O_own` from the file (j:197).
   - **Write.** v = s · (m − θ) · |row| · d, with d = `d_O_own`, unit length, asserted (j:199-200). |row| is the L2 norm of the row as
     it arrives at the output of body layer 15, the last block, before the final norm, at O's last prompt row (j:173-180, 334-336).
     README step 4 and q5:137 compute the same.
   - **Steps written.** Only the first step, the forward that decides the first answer token (j:349). Layer 15's output at that row
     feeds only that row's logits, so writing it at later steps would change nothing; this matches bench_1's prefill-only write.
   - **The assembled norm.** Using the joined row's norm is right. The final RMSNorm makes the write's effect depend on its size
     relative to the row, and question 5 fixed that ratio, s(m − θ). With the joined row's norm the ratio is the same, and only the
     absolute size moves with the joined row (recorded as `match_write.size`; N2).
2. **The condition.** The code reads O alone's top first token, from a separate plain forward of O on the prompt (j:217-224). It uses
   that for both `match` and `assembled` (j:757-759). The decision asks the assembled condition to use the joined forward's own top first
   token, before the match write: W1.

   The first span is counted in bytes: `len(sp[0][1].strip(" ").encode("utf-8")) != 1` (j:158). The bench script counted characters
   (`q_assembled_f1.py:37`). The two differ only on non-ASCII text. Confirmed.
3. **Sample and exclusions.** `published_sample` (j:490-512) leaves out every published item whose `word_or_sentence` is:
   - a dev item's (heads_1's fit items among them, asserted);
   - a question 5 test item's;
   - one of question 5's read-fit words;
   - for single words, any whose stem matches one of those (`bytegraft_probe.stem`, both sides);
   and also the 100 test items themselves. `assert_clean` checks the sample again after drawing (j:515-520).

   Units are compared exactly: published and dev words are lower case; sentences are compared whole, with no stem. The few-shot lines are
   the same in every prompt of a task and come from no fit, so they need no exclusion. The 179 of 1,000 per character task: C2.

   F is decoded by `bytegraft_score.decode` with Bolmo's tokenizer, the reviewed plain decode (j:720, 766). Known answer 7 compares
   every sampled item that has a stored F row, byte for byte, and requires at least one (j:719-722). It only works if `--rows-f` names a
   file of F's published rows: dev ids never match published ids. The notes say 41 are present.
4. **Interference.** `assembled` is `decode` with kind "all", the same donor states (memo by text) and the same head set, plus the match
   write at step 1 when it acts; with no write it is the "all" computation exactly (j:338-372, 756-761). Same items, same draws
   (`task_draws`). The rule reads assembled minus all over the eleven tasks other than contains_char: interval including 0, and at most
   0.02 of items changing their tokens (j:523-555). Nothing else differs.
5. **The `--joins` fix.** In join_1, `tables` counted fixed and broken pairs over every key of `JOINS`, which fails when `--joins` leaves
   one out (eafdfbab3 line 300). It now runs over `PAIRED` filtered to the conditions present (j:422-424). The formula for each join that
   remains is unchanged.
6. **Known answers 7 to 9.** Each can fail and stops through `gates` before the main decodes (j:718-732).
   - (8) compares the same 100 items, found by prompt, with the same text scoring and row record. It differs from question 5 in which
     items get a write (C1).
   - (9): at strength 0 the write adds an exact zero, so the tokens must equal O alone's exactly, one path.
7. **Cost.** 600 items. The joined conditions are `all`, `S` and `assembled`, about 7,500 steps at about 0.185 s, plus O, `match`, F and
   O + P0 decodes, one match value per item (about 3 S forwards when it acts), and known answers 1 to 9 (question 5's 100 items × 3
   decodes). About 30 GPU-minutes, as stated. The 3 GB of known-answer states is freed (j:707).

---

## Findings that would make a reported number wrong

### W1. The assembled system acts on O alone's first token, not on its own (j:217-224, 756-761)

- **What the code does.** `Match.wire` runs O alone on the prompt and acts when its argmax is "Yes" or "No" and `surface` holds. The same
  `w` gates both `match` and `assembled`.
- **What the decision says.** In the assembled condition the condition reads the top first token of the forward the write goes into: the
  joined forward at step 1, before the match write. O alone's top is recorded beside it.
- **Inputs on which the number differs.**
  - A contains_char item where F's head writes change O's first token from `"` or a space to "Yes": the assembled system would write,
    but the code does not.
  - An item where the join turns O's "No" into another token: the code writes anyway, pushing toward an answer the joined system was not
    giving.
  - Either case changes the assembled accuracy on contains_char, and the changed-token count that the interference reading uses.
- **Fix.** In `decode` for `assembled`, at step 1 run the joined forward once without the match write (the donor states for step 1 are
  already built), take its argmax, and decide from it and `surface`. Then run the step with the write if it acts. Record both tops and
  both decisions. This costs one forward per item; `match` keeps O alone's top, which is its own forward.

---

## Findings that weaken what a result can carry

### C1. Known answer 8 counts items where the job's condition does not act (j:467-487)

Question 5 wrote on all 100 test items: its test request has no "Yes"/"No" condition (q5:156-164). The job writes only where O alone's
top is "Yes" or "No" and `surface` holds. On a test item where O's first token is anything else, the job writes nothing. If question 5's
write had changed that item's text, the item counts as differing. More than 2 such items stop a correct run. Fix: compare text and row on
the items where the job acts; list the others with question 5's stored text and O alone's; require that every non-acting item's stored
text equals O alone's, or report the count beside the line.

### C2. After exclusion, the character tasks keep mostly words outside connector_1's range (j:490-512)

Question 5's read was fitted on connector_1's fit words: `pick_words` takes every published word of 4 to 10 letters a to z (868 of
1,000), then train words. Excluding those words and their stems leaves 179 of 1,000 items per character task, mostly words shorter than
4 letters, longer than 10, or holding other characters. So contains_char's 0.85 line, and every character task's join number, are read
on a length-shifted sample of the published set, not on the published distribution. The exclusion is right; the sample's shape must be
stated. Fix: record the word-length distribution of the sampled character items against the published set's, print it beside the
character-task and contains_char numbers, and say the fresh read covers that range.

---

## Small items

- **N1.** The docstring calls the sample "items no job has decoded" (j:46). O's `o_transfer_1` rows decoded all 1,200 published items,
  and F's stored rows cover 41 of the sample. Say "items on which no choice of this line of work was made".
- **N2.** Record per item, beside `match_write.size`, the norm of O alone's row and of the joined row at the written position, so the
  change in the write's absolute size against question 5 is visible.
- **N3.** `surface` also holds on del_char, and on del_word with a one-letter target ("a", "I"): two quoted spans, the first one byte.
  The "Yes"/"No" condition keeps the write off those items; `acted_by_task` reports it. Say so beside the interference reading.

---

## What I checked and found correct

- **Match** (j:188-224). The read's arrays are taken as float64 from the npz. The layer is asserted to be O's last block, d unit length,
  and "Yes" and "No" one token each. `value` reads S's encoder at the letter's byte and the word's bytes on S's prompt parse, as bench_1's
  `readout` did.
- **MatchWrite** (j:164-185). A forward hook on `O.model.layers[15]`. It adds scale · ‖row‖ · d to the given row of a clone and records
  the size. In `step` it runs together with `HeadHybrid`'s o_proj hooks in one forward (j:328-329), so the joined row includes every
  head correction before the write.
- **Decode** (j:338-378). `wire` only with `match` or `assembled`. The write is built only when `len(ids) == n_prompt`, the first step.
  `match` is kind "O" with the write; `assembled` is kind "all" with it. `match_write` records row and size.
- **`q5_stored`** (j:455-464). It takes question 5's decode operations whose write vector is named `match<k>` (the other conditions are
  `exact<k>`, `permuted_read<k>`, `other_word<k>`, `constant<k>`, `random_direction<k>`), finds each item by prompt, and asserts the set
  equals the 100 test ids (j:725).
- **Known answers 1 and 6** keep join_1's review fix: first difference with its gap, bits with their two-class gap, 1e-3 (j:110-135,
  670-706).
- **Assembly tables** (j:523-555). Per task assembled minus all, changed and acted shares, fixed and broken; the eleven tasks' mean;
  contains_char for every condition; both frozen readings as given; every changed item outside contains_char listed with its step.
- **`by_task`** (j:428-438): accuracy beside the newest-token carried share per task and join (join_1's N3).

## What I did not check

- The dry-run suite (not run, by instruction).
- The stored files: question 5's `result.json` (that its decode operations carry `vectors.npz` names as read here), the npz keys
  (`mu`, `sd`, `W`, `b`, `theta`, `strength_O_own`, `point`, `d_O_own`, `test_ids`, `read_fit_words`), and which F published-rows file
  `--rows-f` names.
- How often O alone's and the joined forward's first tokens differ on contains_char (W1's fix records it).

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | j:217-224, 756-761 | The assembled system acts on O alone's first token, not on the joined forward's | One joined forward at step 1 without the write; decide from its top; record both |
| C1 | j:467-487 | Known answer 8 counts non-acting items against question 5, which wrote on all 100 | Compare acting items; list the rest |
| C2 | j:490-512 | Character tasks keep 179 of 1,000 items, mostly outside 4 to 10 letters | Record and print the length distribution beside those numbers |

Verdict: join_2 may launch after W1, one extra joined forward per item at step 1. C1 should go in with it, since it can stop a correct
run. C2 and N1 to N3 are records and statements.
