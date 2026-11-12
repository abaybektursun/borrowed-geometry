# Review of `select_3`: the service and the two arms (3593dde11 to f487a3c0a, worktree `interp_research-bytegraft-tails`, 2026-11-12)

The service, `greedy` and `script_raw` may start as is. I found no error in them that would make the comparison unfair:
- the budgets are per registered name and nothing else is accepted;
- the scorer is unchanged, and gates 6 to 8 tie it to select_1;
- `greedy` keeps the argmax of each step exactly, and its step 1 is select_1's stored single-head scores, so its first head is (12, 6);
- `script_raw` is the column script without its six attention-difference rankings, at exactly 60.

One finding concerns the frozen room sentence, which the final read prints:
- **W1.** "The methods were at the ceiling for 16 heads" also prints when greedy is reliably below the agents. That would show only that
  greedy fell short, not a ceiling. It does not block the service or the arms. Fix it with the final read's change.

Two items should be settled before the arms run:
- **C1.** greedy's 64-head pool may exclude heads of the agents' own sets. From the files on this laptop, agent_a has 6 and agent_b 5 of
  their 16 heads in select_1's single-head top 16. The count for the top 64 needs select_1's `references.json`, which is in S3, so I could
  not read it under the read-only rules. The command is below.
- **C2.** The best-prefix final rule needs its tie rule written down, and the client and gate 15 changed to match.

Read (read only, nothing run, no dry run, no AWS):
- GRAFT step 29 with its amendment;
- NOTES_select.md "select_3";
- the diff `3593dde11..f487a3c0a` on `bytegraft_select.py` (budgets, `final3`) and `bytegraft_select_client.py` (`greedy`,
  `script_raw`, the `select3` command);
- `select_3_serve.sh`;
- `bytegraft_bench_client.LIVE_S` and `last_life`;
- the local copies `studies/bytegraft/results/select_1/select_1_final_sets.json`, `results/select_2/scripts.json` and
  `results/audit_2026-11-11f/audit_select.json` in `../interp_research-bytegraft`.

The worktree was clean at f487a3c0a.

Classes: W would make the comparison unfair or a reported sentence wrong; C should be fixed; N is a note.

---

## Answers to the five questions

1. **The service.**
   - **Budgets.** `BUDGETS` gives the six earlier names 60, `greedy` 904 and `script_raw` 60. `REGISTERED` is its keys, and the serve
     loop refuses and logs any other name (unchanged since a50067c6d).
   - **Scorer.** `Scorer.request` changes only in reading the budget from `BUDGETS`. `score` and `read_set` are untouched.
   - **Start.** From select_1's `out/` with gates 6 (`fit_items.json` byte-equal), 7 (`evidence.csv` byte-equal) and 8 (ten reference
     sets re-scored equal); the stored 258 are used.
   - **Time.** greedy's 904 sets at select_1's 3.02 s are about 46 minutes, plus `script_raw` and start-up: within `--budget-min 150`.
     The longest request (64 sets, about 190 s) stays inside the client's 300-second liveness bound, which also reads the run's own
     heartbeat. select_1's 60-set random request ran under the same bound.
2. **`greedy`** (client).
   - **Candidates.** The 64 entries of `references.json["singles"]` (select_1's `out/`, the path in `select_3_serve.sh`'s client line)
     with the largest `score`, ties by (layer, head).
   - **Each step** puts one request of `sorted(cur + [c])` for every remaining candidate: 64 + 63 + … + 49 = 904.
   - **Response order.** The service answers the sets in request order, and `scored()` asserts none was refused or invalid, so `res[i]`
     belongs to `left[i]`. Scores travel as JSON floats (repr round trip), so the comparison is exact.
   - **The kept head.** `max` over (score, −layer, −head) keeps the highest score with ties to the lower (layer, head), and
     `cur = res[win]["set"]`. The path records step, added head, set, score and count.
   - **Step 1.** Step 1 rescores the 64 single heads with the same scorer. Gate 8 shows exact equality on eight stored singles, so its
     scores are the stored ones. Its winner is the stored best single head; (12, 6) is in select_1's single-head top 16 and in both
     agents' sets. `final3`'s gate 14 checks the step-1 set and score against the stored best.
   - **Could another head be kept?** I found no way: no reordering, no rounding, no partial response.
3. **`script_raw`** (client).
   - **Round 1.** `rankings(rows)[:4]`, the top 16 by `direct_effect`, `diff_norm`, `F_out_norm` and `main_out_norm`, then `[10:]`,
     the whole layers 6 to 15. A duplicate is dropped. Then six seeded random sets of 16 from all 256 heads (`default_rng([20261111, 5])`,
     redrawn on a repeat).
   - **Later rounds.** Candidates are the union of the five best round-1 sets, then `next_round` twice (ridge λ 1, centered, top 16 plus
     swaps). Round 3 fills to exactly 60. The final is the best scored set.
   - **No attention columns.** Nothing reads the attention columns: rankings 4 to 9 are skipped, and the four raw columns are write norms
     and the direct effect.
4. **greedy as a reference for room.**
   - **What its test read can show.** A high read on the 160 and the 80 shows that better 16-head sets exist. A low read cannot show a
     ceiling, for three reasons:
     - it selects on the same 80 fit items with 15 times the budget, so its fit-score gains may not carry to unseen items;
     - forward selection adds one head at a time by its fit gain, so it cannot find sets whose members are weak alone and strong together;
     - its pool is the 64 best single heads, so any head outside them cannot enter.
   - **The agents' heads and the pool.** By select_1's own numbers, the agents' sets are not built from strong single heads. Their summed
     single-head scores are 1.94 and 1.52, against 2.78 for the single top 16, which equals the gradient top 16 head for head. From the
     local files, 6 of agent_a's and 5 of agent_b's heads are in the single top 16. Whether the other 10 and 11 are inside the top 64 needs
     `references.json` (C1).
5. **The non-decrease gate and the best-prefix rule.**
   - **Confirmed.** Step k's sets all hold k heads, and every one-head addition to the step k − 1 set can lower the fit score (carried
     heads can interfere). So the kept score can fall with no defect, and gate 13 as written (`final3`, "never decreases") would stop a
     correct run. Printing it is right.
   - **The best prefix as the final set** is a fair reference: at most 16 heads, within the connection-set definition. It adds one more
     choice made on the fit items (the prefix length), which adds to the fit-overfitting point above. It needs a tie rule and matching
     code (C2).

---

## Findings that would make the comparison unfair or a reported sentence wrong

### W1. The room sentence calls greedy falling short a ceiling (final read, `room_word`; GRAFT step 29's rule)

- **What the code does.** `room_word` prints "the methods were at the ceiling for 16 heads" when (greedy − A) holds 0 or lies below 0 on
  both item sets, as the frozen text says.
- **Why that is wrong in one case.** When (greedy − A) is below 0, the agents' sets are better than greedy's on unseen items. That shows
  greedy is not a ceiling reference here (its 64-head pool, its one-head-at-a-time path, its selection on the fit items), not that the
  methods reached one. Even an interval holding 0 shows only that greedy found no room.
- **Input on which the sentence is wrong.** greedy reads 0.30 on the test items and 0.31 on the fresh ones against the agents' 0.38 and
  0.37, both intervals below 0. The sentence says the methods were at the ceiling. The plausible cause, agents using heads that are weak
  alone (point 4), is exactly the case in which greedy cannot reach them.
- **Smallest fix,** with the final read's planned change: print "greedy found no room above the agents" when both intervals hold 0, and
  "greedy is below the agents: not a ceiling reference" when both lie below 0. Keep "mixed" otherwise. This is the coordinator's call,
  since the rule's words are frozen.

---

## Findings to fix

### C1. Count the agents' heads inside greedy's pool before the arms run

The pool is select_1's 64 best single heads. The local files show 6 of agent_a's and 5 of agent_b's 16 heads in the top 16. The top-64
count needs `s3://pg-lineage-769063704696/results/bytegraft/bench/select_1/out/references.json`, which I did not read (no AWS here).
With it beside the local `select_1_final_sets.json`:

```
python3 -I -c "import json; r=json.load(open('references.json'))['singles']; top={tuple(x['set'][0]) for x in sorted(r,key=lambda x:(-x['score'],tuple(x['set'][0])))[:64]}; f=json.load(open('select_1_final_sets.json')); print({a: sum(tuple(p) in top for p in f[a]['set']) for a in ('agent_a','agent_b','gradient_top16','direct_top16')})"
```

If either agent has heads outside the 64, greedy cannot reach that agent's set, and a read below A says nothing about room. The smallest
fix is to add the union of the compared final sets' heads (both agents, the gradient set, both scripts) to the pool before launch. The
budget grows by about 16 sets per added head, and the change goes in the record.

### C2. The best-prefix rule needs a tie rule and matching code

The client's `greedy` returns the last step's set and score, and `final3`'s gate 15 requires the last step's set. Both must change to
"the prefix of the path with the highest fit score". Write the tie rule down (for example the shortest such prefix), so the final set is
determined before the read.

## Notes

- **N1.** The client cannot resume. A restart after a crash requests step 1 again, the service refuses past 904, and `scored()` stops
  the client. A resume from the store's responses would avoid that; otherwise note that a restart needs a fresh requester budget.
- **N2.** `final3`'s gate 3 accepts all eight registered names in select_3's log; only `greedy`, `script_raw` and reference should
  appear. This changes no number.
- **N3.** `script_raw`'s first round still includes the `direct_effect` top 16, which is select_1's `direct_top16` set. That is right
  for "a script of the agents' kind of method", and worth naming beside its read.

---

Verdict: the service, `greedy` and `script_raw` may start as is, after the C1 count is read. If agents' heads lie outside the 64, widen
the pool first. W1 and C2 belong to the final read's change.
