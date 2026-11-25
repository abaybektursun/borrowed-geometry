# Review of `select_1` (commit 6f20cf554, worktree `interp_research-bytegraft-tails`, 2026-11-11)

The service should not start as is. Two findings can make the comparison unfair or a reported sentence wrong:
- **W1.** The budget is enforced per self-declared name. Any name gets a fresh 60, and the name `reference` gets unlimited sets of any
  size.
- **W2.** The two ranking sentences print "agents are above the gradient ranking at equal evaluations" (and the same for direct
  effect), though the rankings use no scored sets.

The rest holds:
- the scorer carries exactly the replace-form join restricted to the chosen heads, at the deciding rows, teacher-forced at `main`'s
  first departure, deterministic and free of request history;
- the fit set is dev only, by the stated rule, seeded, and disjoint from the test sentences;
- the evidence table and both rankings use no set's score;
- the baselines stay within 60, deterministic;
- the final read uses the nine sets, A and BB as stated, stored rows by gate, and rows per item.

Two items should be fixed:
- **C1.** Everything under the store's prefix is readable with the same AWS profile, including the single-head screen, the gradient
  ranking and every requester's scored sets.
- **C2.** The agents' final-set rule is not fixed or checked.

Read (read only, nothing run, no dry run):
- GRAFT step 27;
- `NOTES_select.md`;
- `bytegraft_select.py` (568 lines) and `bytegraft_select_client.py` (136) whole;
- both launch scripts.

The worktree was clean at 6f20cf554. Line numbers: `s:` is `bytegraft_select.py`, `cl:` is `bytegraft_select_client.py`.

Classes: W would make the comparison unfair or a reported sentence wrong; C should be fixed; N is a note.

---

## Answers to the eight questions

1. **The scorer** (`read_set`, s:145-152; `Scorer`, s:167-192).
   - **What it carries.** `J.step(ids, states, "F", heads, rows="deciding", n_prompt)` is the `LandedHybrid` carry of `join_1`'s top-k
     arms. At every layer the chosen heads' columns of `main`'s o_proj output at the carried deciding rows become F's. With all 256
     heads it is the `deciding` join's own call (known answer 2).
   - **Position and teacher forcing.** The input is BOS + prompt + gold[:t], and the read is the last row's logits, which predict gold
     token t, `main`'s first departure. F's state is its parse of the prompt plus the gold's bytes before t (`Join.start` and `extend`).
   - **Deterministic, no history.** The states are built once and never changed, `base` is read once, and each call builds a fresh
     hybrid with no memo. The same set gives the same value (known answer 1 checks all 256 twice), and the order of requests changes
     nothing.
2. **The fit set** (`fit_items`, s:115-134).
   - **Candidates.** Dev items of the four edit tasks whose sentence is not one of the 160 test items' sentences.
   - **The rule.** It qualifies when `main` teacher-forced departs at t and F writes token t's bytes greedily (`f_writes`, each byte the
     argmax class). Candidates are taken in `random.Random("20261111:select:<task>")` order, the first 20 that qualify. Counts are
     printed.
   - **Test items.** The service reads them only to build that exclusion set. It never scores or decodes them.
3. **The budget** (s:155-192, 457-480).
   - **What is enforced.** 60 counted scorings per requester name, taken from the request file's name.
   - **Repeats, invalid sets, size.** Repeated sets are scored and counted. Invalid sets (a repeated head, a value outside 0 to 15) and
     sets over 16 heads are answered with the reason, are not counted, and reveal no score.
   - **Second names and the allow-list:** W1.
4. **The evidence table** (`evidence`, s:269-325).
   - **No scores used.** It is computed from the fit items before any set is scored.
   - **Attention columns.** The regions are the operand rows (the instruction's operands and their whole-word occurrences in the
     sentence), the rest of the sentence, the rest of the instruction line, the previous row and row 0. For F they are on F's patch
     spans. The weights are recomputed from each forward's own attention input, and a mismatch with the forward's head outputs above 1e-3
     of their scale raises.
   - **Direct effect.** Per head: norm(o_att + Δ_h) − norm(o_att) with `main`'s post-attention norm, where o_att is `main`'s attention
     output at the deciding row and Δ_h is F's head write minus `main`'s. Then `U` = `lm_head` × the final norm's gain, read as the gold
     logit minus the mean logit. The sign is right: positive pushes the gold.
   - **Its scale** leaves out the final norm's division by the residual's RMS, a positive factor per item, so the values are not logits.
     It cannot mislead the direct-effect baseline, which only ranks. It could mislead an agent reading magnitudes (N1).
5. **The gradient attribution** (`gradient_scores`, s:329-368). The gradient of the gold log-odds with respect to `main`'s o_proj output
   at each layer, on `main`'s clean forward, times (F's head write − `main`'s), summed over the carried deciding rows (the last prompt
   row and the teacher-forced answer rows) and over the fit items. That is heads_1's `head_scores`. The top 16 come from a descending
   argsort.
6. **The baselines** (`baselines`, cl:81-107).
   - **Random.** One request of 60 seeded sets of 16 under "random"; the best by score.
   - **Surrogate.** Three requests of 20 under "surrogate". Ridge (λ 1, centered) on head membership after each round. Rounds 2 and 3
     sample with p ∝ positive part + 0.1 × the positive parts' mean (uniform when none is positive). The final is the best scored set;
     the coefficient top 16 is taken only when it was scored and ties for best, so it is in effect the best scored set.
   - **Within budget, deterministic.** `scored()` asserts that nothing was refused, so each stays within 60. Both are deterministic,
     since the scorer is.
7. **The final read** (`final`, s:490-543).
   - **Sets.** The nine names are asserted. Each set except `all_256` passes `valid_set` (at most 16). Each runs as condition
     `sel_<name>` through `J.decode`, which uses the same `step` carry as the scorer.
   - **Stored rows by gate.** `all_256` uses join_4's `deciding` rows and `none` join_3's `O` rows. Known answers 1 (near-tie rule) and
     2 re-decode 20 items each.
   - **A and BB.** A is the per-item mean of the agents' strict correctness. BB is the higher `fit_score` of random and surrogate, read
     from the sets file written before the decodes. Paired task draws over the 160 edit items.
   - **Wording.** The first sentence matches GRAFT word for word. The two ranking sentences do not: W2.
   - **Rows.** Written per item under their true names.
8. **What a requester can read.** With the laptop's profile, everything under `results/bytegraft/bench/select_1/`:
   - `out/evidence.csv` and `out/evidence_README.md`: intended for the agents;
   - `out/fit_items.json`: dev ids, targets and lengths, no scores; harmless;
   - `out/references.json`: all 256, none, and all 256 single-head scores, which is 256 scored sets;
   - `out/rankings.json`: the gradient scores and top 16, the direct-effect top 16, the single-head top 16;
   - `out/metrics.json`: the "evidence" step holds the gradient and direct top 16, "references" holds the single top 16 and the
     all/none scores, and "serving" holds every requester's count;
   - `out/scored.jsonl`: every scored set of every requester with its score;
   - `requests/*` and `responses/*`: every requester's sets and scores;
   - `stop.json`: anyone can end the service.

   Unfair if an agent read them: `references.json` (256 evaluations), `rankings.json` and `metrics.json` (the gradient ranking, the
   comparison A is read against, so A could copy it), `scored.jsonl` and other requesters' `responses/` (others' evaluations). See C1.

---

## Findings that would make the comparison unfair or a reported sentence wrong

### W1. The budget is per self-declared name; `reference` is unlimited (s:51, 54, 155-192, 477)

- **What the code does.** The requester is whatever precedes `--` in the request file's name (`REQ`), and the 60 is counted per name.
  `ALLOW = ("reference",)` lifts both the budget and the 16-head limit for that name, and the serve loop accepts it from the store like
  any other.
- **Inputs on which the comparison is unfair.**
  - An agent writes `requests/agent_a2--x.json`: a fresh 60.
  - An agent writes `requests/reference--x.json` with 500 sets: all scored.
- **What it makes wrong.** "Agents are above black-box search at equal evaluations" then reads a method with more than 60 evaluations
  against 60, and nothing in the run checks it.
- **Smallest fix.**
  - In the serve loop, accept only the registered names (`agent_a`, `agent_b`, `random`, `surrogate`) and refuse `reference` from the
    store; the reference sets are scored in process at start.
  - In `final`, assert that `scored.jsonl` holds no other requester, and that each method's final set is among its own requester's
    scored sets.

### W2. The ranking sentences say "at equal evaluations" (s:530-531)

- **What the code does.** It builds the A-against-gradient and A-against-direct sentences from `ABOVE` = "agents are above black-box
  search at equal evaluations" by replacing "black-box search". That prints "agents are above the gradient ranking at equal
  evaluations".
- **Why that is wrong.** The rankings use no scored sets, while the agents use 60. GRAFT asks for "the same three words", which means
  above, below or level, not that phrase.
- **Smallest fix.** Give the rankings their own wording: "agents are above the gradient ranking", "the gradient ranking is above the
  agents", "level", and the same for the direct-effect ranking.

---

## Findings to fix

### C1. The agents could read the screen, the rankings and others' scores (question 8)

The service writes every product under the store's prefix, and the run's streamer syncs `out/` there every 30 seconds. The agents'
client uses the same AWS profile, which reads the whole bucket. Fix, before the agents start: give each agent a local copy of
`evidence.csv` and `evidence_README.md`, and a submit tool fixed to its own name that returns only its own responses, with no bucket
access of its own. State in the run's record what the agents could read.

### C2. The agents' final-set rule is not fixed (s:490-529; cl:84)

The baselines' finals are their best scored set by fit score. The agents' finals are whatever the sets file names, and the final job
checks neither that an agent's set was scored nor which of its sets it is. Fix: freeze the agents' rule now (for example, the best of
their own scored sets by fit score, as the baselines), and have `final` assert it against `scored.jsonl`, with BB's `fit_score` checked
there too.

## Notes

- **N1.** The direct-effect column leaves out the final norm's 1/RMS, so its values are scaled logits, by a factor that varies by item.
  Say so in `evidence_README.md` ("up to a positive factor per item: the final norm's RMS is not divided out").
- **N2.** The evidence table's direct effect is read at the last row only. The carry and the gradient act at every carried deciding row
  (the teacher-forced answer rows too). The README says "at the deciding row"; say "the last row".
- **N3.** With `--budget-min 360` the instance idles while agents work. The 20-minute idle limit ends it earlier, but only if no
  request comes in for 20 minutes.

---

Verdict: do not start the service as is. W1 and W2 are small code changes; C1 and C2 should be settled before the agents start.
