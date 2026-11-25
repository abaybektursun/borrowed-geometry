# Review of `select_2` (a50067c6d to 3593dde11, worktree `interp_research-bytegraft-tails`, 2026-11-11)

The service may start as is. I found no code error that would make the comparison unfair or a reported sentence wrong:
- the scorer is unchanged, and known answers 6 to 8 tie this service's numbers to select_1's, so a scripted arm is told for any set
  exactly what an agent was told;
- both scripts follow GRAFT step 28, use exactly 60 scored sets, read only `evidence.csv` and their own scores, and carry no tuned
  constant;
- the read uses the right stored rows by gate and the fresh items as stated;
- the sentences match GRAFT word for word;
- the narrowed old check weakens nothing select_1 relied on.

One item should be fixed, about what the record says, not the code:
- **C1.** GRAFT step 28, which fixes the scripts' design, was written after select_1's reads on the 160 test items were known. The
  test-item comparison can carry that knowledge; the fresh-item comparison cannot.

Read (read only, nothing run, no dry run):
- GRAFT step 28;
- NOTES_select.md "select_2";
- the diff `a50067c6d..3593dde11` on `bytegraft_select.py` and `bytegraft_select_client.py`;
- both select_2 launch scripts.

The worktree was clean at 3593dde11. Line numbers: `s:` is `bytegraft_select.py` at 3593dde11.

Classes: W would make the comparison unfair or a reported sentence wrong; C should be fixed; N is a note.

---

## Answers to the six questions

1. **The service from select_1's files, and the scorer.**
   - **Unchanged.** `Scorer.request`, `Scorer.score`, `read_set` and `valid_set` are not in the diff. The only service changes are the
     two added registered names and the `--from-run` branch.
   - **Known answers.** With `--from-run`, `fit_items.json` must be byte-equal to select_1's (6) and so must `evidence.csv` (7). Ten
     reference sets are scored again and must equal select_1's stored `score` and `share` exactly (8): all 256, none, and eight single
     heads at REF_CHECK. Then the stored 258 are used.
   - **Two agent sets, followed through the code.** A set agent_a scored in select_1, say 16 heads S_a, and one agent_b scored, S_b, go
     through `ask` → `requests/<requester>--<id>.json` → the serve loop → `sc.request` → `valid_set` (sorted pairs) →
     `read_set(J, fit, S_a)`. That is `J.step(ids, states, "F", S_a, rows="deciding", n_prompt)` per fit item, then the mean of
     log-odds minus `base`. The fit items are the same (6). F's and S's parses are rebuilt from those items by the same deterministic
     code. The forward is the same (8 shows exact equality on ten sets, the all-256 and none reads among them). So `script_direct` or
     `script_columns` sending S_a or S_b would get select_1's numbers exactly.
2. **`script_direct`** (client).
   - **Candidates and round 1.** `top_by(rows, "direct_effect", 32)`, ties by (layer, head). Round 1: 20 distinct seeded random sets of
     16 (`default_rng([20261111, 3])`).
   - **Rounds 2 and 3** (`next_round`).
     - A ridge with λ = 1 (the client's `RIDGE`, set in select_1), centered, on membership of the 32 over every scored set so far.
     - The top 16 by coefficient (ties by index), then single swaps: members ordered by rising coefficient, non-members by falling
       coefficient; first (k, k) for k < 16, then every (i, j) with i ≠ j. Sets already scored or already in the round are skipped. A
       seeded random fall-back is never reached here, with 16 non-members.
   - **Final and count.** The best scored set, the earliest on a tie. 20 + 20 + 20 = 60, and `scored()` asserts that none was refused.
3. **`script_columns`** (client).
   - **The ten rankings.** `direct_effect`, `diff_norm`, `F_out_norm`, `main_out_norm`; |F − main| of operand, verb_quotes, sentence,
     previous and first; and the sum of those five. Each gives its top 16, ties by (layer, head). Then whole layers 6 to 15. All come
     from `evidence.csv` alone (`read_table`).
   - **Duplicates.** A set equal to an earlier one is dropped, and round 3 asks for 60 − len(log), so the arm uses exactly 60.
   - **Rounds 2 and 3.** Candidates are the union of the heads of its five best round-1 sets (ties by index); `next_round` runs over
     them.
   - **What it uses.** Nothing from the agents' runs or the test items: no scored set but its own, no `rankings.json`, no references.
     The ridge strength (1.0) and the base seed (20261111) are select_1's client constants. The two new seed streams ([seed, 3],
     [seed, 4]) are fixed indices.
   - **The layer range.** "Layers 6 to 15" is GRAFT step 28's own text, written before this launch but after select_1's results (C1).
4. **The read** (`final2`, s:664-753).
   - **Test items.** The two arms are decoded on the 160.
   - **Stored rows.** agent_a, agent_b and gradient_top16 are select_1's stored rows, by true label from its final read's two parts.
     Known answers 10 (agent_a) and 11 (gradient) re-decode 5 per task with the near-tie rule. `none` uses join_3's `O` rows and
     `all_256` join_4's `deciding` rows.
   - **Fresh items.** pair_1's `steps.items.ids` restricted to the four edit tasks: 80, asserted disjoint from the 160 and present in
     pair_1's stored main-alone `O` rows (known answer 12 re-decodes 5 per task). Five sets are decoded there. pair_1 drew these items
     under the dev rule (no word, sentence or stem of any dev item), so none shares a sentence with a fit item, which are dev items
     (N3).
   - **Checks on the log, before any decode.** 9: the agents' and the gradient sets equal select_1's. 3 and 4: only registered names and
     reference, none above 60. 5: each scripted final set is among its own scored sets with the logged fit score.
5. **The sentences.**
   - **S and A.** S = the scripted arm with the higher `fit_score` (gate 5 checks each against the log), taken from the sets file before
     the decodes. A = the per-item mean of the two agents' strict correctness.
   - **The three sentences** (`t_word`): "the agents are above a scripted search with the same table" when the interval of A − S is
     above 0; "a scripted search with the same table matches the agents" when it holds 0; "a scripted search with the same table is
     above the agents" when it is below 0. They are printed on the 160 and on the 80, with paired task draws.
   - **Joined.** "agents add something beyond the table" only when the first sentence holds on both sets.
   - **Beside.** A against the gradient top 16 on the fresh items, in select_1's ranking words.
   - All of this matches GRAFT word for word.
6. **The narrowed old check** (`scored_gates`, s:533-545).
   - **What changed.** It now looks for final sets only among select_1's four searched methods (`FIRST_PART`). Gate 3 admits the six
     registered names plus reference, and gate 4 bounds all six at 60.
   - **Effect on select_1.** Its log holds none of the two new names, so on that log every check reads as before. The only widening is
     that gate 3 would also accept a `script_*` requester in a select_1 log, which does not occur. The gate's label still names four
     requesters (N4).

---

## Findings that would make the comparison unfair or a reported sentence wrong

None.

## Findings to fix

### C1. The scripts were designed after select_1's test reads were known (GRAFT step 28)

The code takes nothing beyond GRAFT step 28. But step 28 (the direct-effect pool of 32, the ten rankings, whole layers 6 to 15) was
written after select_1's results on the 160 test items, the agents' chosen heads and the reference arms among them, were in hand. Any
choice there that leaned on those reads helps the scripts on the same 160 items, so the test-item sentence could tilt toward "matches"
or "is above". The fresh-item sentence cannot carry it, and the joined line needs both. Fix, in the record: say what was known when
step 28 was written (select_1's test accuracies per method and the layers of the agents' sets). Print beside the test-item sentence that
the scripts' design followed select_1's test read, so the fresh-item sentence is the clean one.

## Notes

- **N1.** Known answer 10 re-decodes agent_a only. agent_b's stored rows enter A without a gate of their own; a re-decode of 5 per task
  would close it.
- **N2.** `next_round` falls back to random 16-subsets of the candidates and loops until it finds unscored ones. If `script_columns`'
  five best round-1 sets cover only 17 heads (17 subsets in all, fewer than the 40 rounds 2 and 3 need), the client never ends. That is
  unlikely, but loud only by hanging; a bound on tries with an assertion would make it fail with a message.
- **N3.** `final2` does not assert that the fresh items share no sentence with the fit items. It holds by pair_1's dev rule; one
  assertion would make it explicit.
- **N4.** In `final2`, gate 3 admits all six registered names in select_2's log. Only the two scripts and reference should appear there.
  agent_a scoring extra sets in select_2 could not change the agents' fixed sets (gate 9), so this changes no number. Also, the old
  gate's label in `scored_gates` still reads "only agent_a, agent_b, random, surrogate and reference".

---

Verdict: the service may start as is. C1 is a statement for the record, best written before the read.
