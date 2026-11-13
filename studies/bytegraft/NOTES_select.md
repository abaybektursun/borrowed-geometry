# select_1: notes for a reviewer (2026-11-11)

GRAFT step 27 (its rule frozen there; the coordinator's brief). Built, not launched. Its own module, `infra/aws_pg/jobs/bytegraft_select.py`,
with two modes: `serve`, the scoring service, and `final`, the free-running read. Laptop side: `infra/pg/bytegraft_select_client.py`, with
`ask`, `used`, `baselines` and `stop`. Weight-free tests in `infra/aws_pg/jobs/bytegraft_dryrun_select.py`: 23 checks, all pass (select_1 9, select_2 6, select_3 8). `--part select_1`, `select_2` or
`select_3` runs one part with only the steps it needs (select_2 needs select_1's service and single final job; select_3 needs those and
select_2's read, whose files its gates and stored rows check against); the default runs all of them, sharing their files.

## The carry

The carry is `Join.step` with a head set and the row set `deciding`: the `LandedHybrid` that heads_1's part 2 and join_1's `top32` and
`top64` used. At each body layer, main's o_proj output at the carried rows becomes out + (z_F ∘ E) W_oFᵀ − (z_main ∘ E) W_oMᵀ:
- E holds the chosen heads' columns;
- z_main is that forward's own o_proj input;
- post_attention_layernorm then runs as usual.

The carried rows are main's last prompt row and every later row, among the rows whose byte span equals a row of F's parse and of S's.
With all 256 heads this is the `deciding` join itself, the same call (`Join.host` with "deciding"). Service known answer 2 checks the
equality on every fit item. Final known answer 1 checks that all 256 heads reproduce join_4's `deciding` texts.

## Fit items and the scorer

**Fit items.** Dev items of del_word, ins_word, sub_word and swap_word whose sentence is not one of the 160 test items' sentences. An item
qualifies when both hold:
- main, teacher-forced on the gold's own tokens, first departs from the gold at token t: its argmax there is not the gold token;
- F, reading the prompt and the gold's bytes before token t on the parse `generate` builds (`Join.start` and `Join.extend`), writes token
  t's bytes greedily, each byte the argmax over its 520 classes, its boundary bit the argmax's.

Every candidate is examined and the qualifying counts are printed. Then 20 per task are taken in a seeded order (`random.Random`
on f"{SEED}:select:{task}").

**Pre-GPU expectation.** F's stored rows are on published items, not dev, so the count cannot be read before the GPU. join_1's stored
decodes have main alone wrong on 145 of the 160 dev edit items they cover (39, 32, 36, 38 of 40). F's whole-answer rate on the published
edit items is 101 of 160, and being right at one position can only be more frequent. So I expect well over 20 per task to qualify, giving
80 fit items.

**Score of a set.** The mean over the fit items of (the gold token's log-odds at token t with the set carried) minus (the same with no head
carried); the log-odds is the token's logit minus the log-sum-exp of all others, as in `bytegraft_tails.read_token`. Also returned: the
share of fit items whose gold token is the top token.

**What is cached.** F's and S's parses of each fit item (F's o_proj inputs at every row) are computed once. Main's own o_proj inputs are
the forward's own, so a carry at layer L also changes what later layers carry, as in the join. Each set costs one forward of main per fit
item.

**Service known answers:**
1. The same set twice gives the same values exactly.
2. All 256 heads read exactly as the deciding join.
3. No heads score exactly 0.

## The service (after the review of 2026-11-11, `review_2026-11-11_select1.md`: W1, W2, C1, C2, N1, N2 fixed in code)

**Three places (C1).**
- The **public store**, `results/bytegraft/bench/select_1_requests`, is what the client talks to. It holds only
  `requests/<requester>--<id>.json` and `responses/<requester>--<id>.json`.
- The **run's own prefix**, `results/bytegraft/bench/select_1`, is private. It holds `out/`: `evidence.csv`, the rankings, the
  references, the metrics, `scored.jsonl`, `refused.jsonl`, `fit_items.json`. It also holds `stop.json`, and run_job.sh's STATUS and
  heartbeat.
- The **evidence copy**, `results/bytegraft/bench/select_1_evidence`, gets `evidence.csv` and `evidence_README.md` to hand over as local
  files.

The agents get no bucket access. Their sets are relayed under their name with the client and the response handed back. The public store
is under the bench transport's root, which the transport requires.

**Requesters and budget (W1).**
- Only `agent_a`, `agent_b`, `random` and `surrogate` are served, each with 60 scored sets in total. A repeated set counts. An invalid
  set (more than 16 heads, a value outside 0 to 15, a repeated head) is answered with the reason and not counted.
- Any other name, `reference` included, is refused, answered with the reason and logged in `out/refused.jsonl`.
- The 258 reference sets (all 256, none, every single head) are scored inside the service at start, never through the store.
- `client used <store> <requester>` prints how many of the requester's 60 are used, from its own responses.

**Ending.** `stop.json` under the run's prefix ends the service, and so does 20 minutes with no request.

**Computed before any request** (in `out/`), as before:
- `evidence.csv` and `evidence_README.md`. The README now says the table reads the last row only (N2), and that the direct-effect column
  leaves out the final norm's division by the residual's RMS, so it is a relative logit effect, not a true one (N1).
- `rankings.json`: the gradient top 16, the direct-effect top 16 and the single-head top 16.
- `references.json` and `fit_items.json`.

## Baselines

As before: `client baselines <store> --run <run prefix> --out <json>`. Random's final set is its best of 60 by fit score. The surrogate's
is the best scored set, except that the coefficient top 16 is taken when it was itself scored and ties the best.

## The agents' final set (C2, frozen)

An agent's final set must be one of its own scored sets, and the agent says which. The final read checks it.

## The final read (`--mode final`)

**Checks of the scored log first** (`scored_gates`, each a stop before any decode):
- 3: the log holds no requester other than the four and reference;
- 4: none of the four has more than 60 scored sets;
- 5: each method's final set is one of its own scored sets, and random's and surrogate's stated fit_score is their logged score.

Known answers 1 and 2 then gate the stored rows read for all_256 and none, as before. The fit scores printed for the four methods are
their logged scores.

**Sentences (W2).**
- A against BB in GRAFT's words: "agents are above black-box search at equal evaluations" / "black-box search is above the agents" /
  "level".
- A against the gradient top 16, which uses no scored sets, in its own words: "agents are above the gradient ranking" / "the gradient
  ranking is above the agents" / "level".
- The same three for the direct-effect ranking: "agents are above the direct-effect ranking" / "the direct-effect ranking is above the
  agents" / "level".

**As two jobs.**
- Part a decodes agent_a, agent_b, random and surrogate; part b decodes gradient_top16, direct_top16 and single_top16 (`--names`). Each
  part runs the log checks and the known answers.
- `--mode combine` (no model; run on the laptop with `AWS_PROFILE=fuelos`) reads both parts' decodes, requires both parts' five gates
  true and every set on all 160 items, reads the log checks again, and prints the same sentences.
- The dry run checks that combine gives exactly the single job's sentences and accuracies.

## Sizing

**Per scored set:** about 2 to 2.5 s (80 fit items × one main forward with the carry; the service measures it and saves it in
`references.seconds_per_set`).

**Service start-up:** about 14.5 minutes of job time (the 258 reference sets about 9.5 of it), about 18 GPU-minutes with boot.

**Final read:** about 10.8 decode steps per edit item, at diff_3 run H's 0.169 s per joined step.

| form | decodes | GPU-minutes | wall clock |
|---|---|---|---|
| one job | 1,160 (7 × 160 + 40 known answers) | about 41 | about 41 minutes |
| part a | 680 (4 × 160 + 40) | about 27 | |
| part b | 520 (3 × 160 + 40) | about 22 | |
| two parts in parallel | | about 49 | about 27 minutes |

`combine` runs on the laptop in seconds.

## Launch (each checked with `BG_DRY=1`; nothing launched)

- **Service:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_1_serve.sh`. It prints the evidence download and the client lines.
- **Client:** `python -m infra.pg.bytegraft_select_client ask s3://pg-lineage-769063704696/results/bytegraft/bench/select_1_requests
  <agent_a|agent_b|random|surrogate> <sets.json> --run s3://pg-lineage-769063704696/results/bytegraft/bench/select_1 --out <response.json>`;
  `used <store> <requester>`; `baselines <store> --run <run prefix> --out <json>`; `stop <run prefix>`.
- **Final read, one job:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_1_final.sh`.
- **Final read, two jobs:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_1_final_a.sh` and `..._final_b.sh`, then the combine line
  that `select_1_final_a.sh` prints.

Before any final read, put the nine named sets at `s3://pg-lineage-769063704696/results/bytegraft/select/select_1_final_sets.json`.

## Tests (`bytegraft_dryrun_select.py`, 9 checks)

These run on the join dry run's fakes (F's two planted heads make main write 'Q'), with fit and test items that are the bank's word-edit
prompts with gold "QQ". The service runs as a process with three local folders.

- A request: score, share and count; the same set twice gives the same score and counts twice; a repeated head and a 17-head set come
  back with the reason and are not counted.
- The 61st set is refused; `used` reads 60 and 3.
- A request from `agent_c` and one named `reference` are refused and logged, with no score.
- Both baselines: 60 scored sets each, their finals by their rules, seeded draws reproduce.
- On `stop.json` from the private prefix: exit 0 with the marker; known answers 1 to 3; the evidence (also in the third place, its
  README with the relative-logit sentence); the three top-16 lists; 258 references; the log per requester and the refused names apart;
  the public store holding requests/ and responses/ only.
- The idle limit.
- The final job: gates 3 to 5 and known answers 1 and 2 true; the three sentences in their own words; rows for the seven decoded sets.
- The two parts plus combine equal the single job.
- The registered inputs: an extra requester (3), 61 scored sets (4), an agent's final set not among its scored sets (5), random's fit
  score unlike its logged one (5), a stored deciding row that differs (1).

# select_2 (GRAFT step 28; 2026-11-11): two scripted arms with the same evidence table, no language model

The same module, service, scorer, fit items and evidence table. Built on a50067c6d, not launched.

## The service, from select_1's files

Two more registered requesters, `script_direct` and `script_columns`; the four earlier names stay registered, and nothing else is
accepted. `--from-run <select_1's out/>` adds three known answers:
- 6: the recomputed `fit_items.json` equals select_1's byte for byte;
- 7: the recomputed `evidence.csv` equals select_1's byte for byte;
- 8: the 258 reference sets are not scored again. Ten of them (all 256, none, and eight single heads) are scored and must equal
  select_1's stored values exactly, and the stored 258 are used.

Each stops the service on a mismatch. The dry run's registered input changes one character of `evidence.csv` and the service stops at 7.

## The scripted arms (`client scripts <store> --run <run prefix> --evidence <evidence.csv> --out <json>`; seeded, deterministic)

Sorts are by value descending, ties by (layer, head) ascending. Ridge has λ 1, centered, over membership of the candidates.

**Next round** (`next_round`, rounds 2 and 3 of both arms):
- fit the ridge on every scored set so far;
- take the top 16 candidates by coefficient;
- then its single swaps in this fixed order: first (k, k) for k = 1, 2, …, which replaces the k-th lowest-coefficient member by the k-th
  best non-member; then every other pair (i, j) in (i, j) order;
- skip a set already scored or already in the round, and take the next swap;
- if the swaps run out, add seeded random sets of 16 from the candidates.

**`script_direct`.** Candidates are the 32 heads with the largest `direct_effect`. Round 1 is 20 seeded random sets of 16 of them, no
repeat. Rounds 2 and 3 are `next_round`. Final = the best scored set by fit score.

**`script_columns`.** Round 1 is the 20 fixed sets:
- the top 16 by `direct_effect`, `diff_norm`, `F_out_norm` and `main_out_norm`;
- the top 16 by |F − main| of each of the five attention columns, and by the sum of those five;
- layers 6 to 15, 16 heads each.

A set equal to an earlier one is dropped, and round 3 grows by one for each, so the arm uses exactly 60. Candidates are the union of its
five best round-1 sets. Rounds 2 and 3 are `next_round`. Final = the best scored set.

The subcommand writes one JSON with each arm's 60 sets and scores, its final set and fit score, and its candidates.

## The read (`--mode final2`, one job)

**Checks first:**
- 9: agent_a, agent_b and gradient_top16 are select_1's final sets unchanged;
- 3 to 5 on select_2's scored log: only registered requesters and reference; none above 60; each scripted final set is one of its own
  scored sets with the logged fit score.

**On the 160 test items:**
- script_direct and script_columns are decoded;
- agent_a, agent_b and gradient_top16 are select_1's stored rows (its parts a and b). Known answers 10 and 11 re-decode 5 items per task
  of agent_a and of gradient_top16 (near-tie rule);
- none is join_3's row and all_256 join_4's.

**On pair_1's 80 fresh edit items** (diff_2a's and diff_4's set, here on main):
- agent_a, agent_b, gradient_top16 and the two arms are decoded;
- none is pair_1's stored main-alone rows, which exist on all 80 under the strict rule. Known answer 12 re-decodes 5 per task.

**Sentences** (frozen; strict, lenient beside; paired intervals). S is the better scripted arm by fit score; A is the per-item mean of the
two agents.
- On the test items and again on the fresh items: "the agents are above a scripted search with the same table" (the interval of A − S
  above 0) / "a scripted search with the same table matches the agents" (it holds 0) / "a scripted search with the same table is above the
  agents" (below 0).
- Joined: "agents add something beyond the table" only when the first sentence prints on both item sets.
- Beside, on the fresh items: A against the gradient top 16 in select_1's words.
- Printed: every arm's fit score, its test and fresh accuracy, right counts per task, and each scripted final set's heads in common with
  each agent's set and with the gradient set.

## Sizing (from select_1's measured times)

select_1 measured fit selection at 261 s (80 fit items; 75 to 82 of 100 qualified per task), the evidence at 16 s, 3.02 s per scored set
(the 258 references took 779 s), and about 2.0 s per joined decode in its final parts.

| piece | about |
|---|---|
| service start, without the 258 references | 7 minutes of job time, 11 GPU-minutes with boot |
| both arms, 120 sets × 3.0 s | 6 minutes |
| the service in all, until stop.json | 17 GPU-minutes |
| the read: 2 × 160 + 5 × 80 + 60 known-answer decodes = 780 decodes × 2.0 s | 26 minutes; 31 GPU-minutes with start-up |

The read is one job: two halves would save about 13 minutes of wall clock at about 5 more GPU-minutes and a combine step.

## Launch (each checked with `BG_DRY=1`; nothing launched)

- **Service:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_2_serve.sh` (`--budget-min 120`). It prints the client lines.
- **Arms:** `python -m infra.pg.bytegraft_select_client scripts s3://pg-lineage-769063704696/results/bytegraft/bench/select_2_requests
  --run s3://pg-lineage-769063704696/results/bytegraft/bench/select_2
  --evidence s3://pg-lineage-769063704696/results/bytegraft/bench/select_2_evidence/evidence.csv --out <scripts.json>`.
- **Read:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_2_final.sh`, after `select_2_final_sets.json` is put. It holds the two
  arms' set and fit_score from the scripts JSON, and agent_a, agent_b and gradient_top16 copied from select_1's final-sets file.

## Tests (added to `bytegraft_dryrun_select.py`: 6 checks)

- `test_scripted`, on no service:
  - the ten rankings on a synthetic table give their expected sets, including a tie broken by (layer, head);
  - both arms on a fake scorer: exactly 60 sets each, none twice, script_columns' one repeated round-1 set made up in round 3, each final
    its best, deterministic.
- `test_select2`:
  - the service from the first service's files: known answers 1 to 3 and 6 to 8 true; both arms through it; the log holds the ten
    reference checks and the two arms only; no set twice;
  - a changed `evidence.csv` stops it at 7;
  - the read: exit 0, known answers 3 to 5 and 9 to 12 true, the sentences in their words, the joined line's rule, rows with set labels,
    the overlaps;
  - an agent's set unlike select_1's stops it at 9.

# select_3 (GRAFT step 29; 2026-11-12): room for 16 heads (greedy) and a script without the attention-change rankings

The same service, scorer, fit items and table, started from select_1's files with known answers 6 to 8. Built on 3593dde11, not launched.

**Budgets per requester** (`BUDGETS`): the six earlier names keep 60, `greedy` gets 1,048 (passed at start as `--greedy-budget`, the
count its pool gives) and `script_raw` 60. Nothing else is accepted.

## The arms (`client select3 <store> --run <run prefix> --evidence <evidence.csv> --references <select_1's references.json>
   --select1-sets <select_1_final_sets.json> --select2-sets <select_2_final_sets.json> --out <json>`)

**`greedy`.**
- The pool (review C1): the 64 heads with the largest single-head scores in select_1's stored references (ties by (layer, head)),
  plus every head of agent_a, agent_b and gradient_top16 (select_1's final sets) and of script_columns and script_direct (select_2's)
  that is not among them. Measured on the real files: nine heads are added, (10, 11), (11, 3), (11, 7), (12, 2), (13, 9), (13, 10),
  (14, 10), (14, 12), (15, 8), for a pool of 73. The client prints the pool and asserts those nine.
- From the empty set, step k (1 to 16) scores every remaining candidate added to the current set, in one request per step (73, 72, …, 58
  sets; 1,048 in all), and keeps the one with the highest fit score. Ties go to the lower (layer, head) added.
- Its final set is the shortest prefix of its path with the highest fit score, at most 16 heads (changed by the coordinator after the
  review, C2). The JSON states the full 16-step path (the head added and the kept score at each step)
  and the chosen prefix (its number of steps, set and fit score).

**`script_raw`.**
- Round 1 is the four raw-column rankings (direct_effect, diff_norm, F_out_norm, main_out_norm), the ten whole layers 6 to 15, and six
  seeded random sets of 16 from all 256 heads.
- A random set equal to an earlier one is drawn again. A ranking equal to an earlier set is dropped and round 3 grows by one, so the arm
  uses exactly 60.
- Candidates are the union of its five best round-1 sets. Then two rounds of select_2's `next_round`.
- Final = its best scored set.

**Cost and the idle limit.** At select_1's measured 3.02 s per scored set, greedy's 1,048 sets take about 53 minutes and script_raw's 60
about 3. The client submits each greedy step as soon as the previous answer arrives, so the service waits only the client's few seconds of
polling between steps, far inside the 20-minute idle limit. Its liveness check reads run_job.sh's 30-second heartbeat, so a 64-set step
(73 sets, about 3.7 minutes) does not trip its 5-minute quiet limit. The client runs on the laptop for about 56 minutes. It cannot resume
(review N1): a restart after a crash asks for step 1 again, so a restart needs a fresh requester budget (a new service).

**Greedy is not made cheaper.** Two ways would cut its cost, and both were set aside:
- Caching the layers below the lowest carried head would need a forward started from a middle layer, which is new machinery.
- Scoring several candidate sets in one batch changes the numerics, so a step-1 score could miss select_1's stored single-head score
  that known answer 14 requires equal.

## The read (`--mode final3`, one job)

**Checks first**, each a stop:
- 3: only greedy, script_raw and reference in select_3's log (review N2);
- 4: greedy's logged sets equal the count its pool gives (1,048 for 73 heads; the pool rebuilt from the same three files), its logged
  one-head sets (step 1) are exactly that pool (second look, C1), and script_raw within its 60;
- 14: greedy's step 1 is select_1's best single head with its stored score;
- 15: greedy's final set is the shortest best-scoring prefix of its path as rebuilt from the log, and its stated fit score is the logged
  score of that prefix's last step;
- 16: script_raw's final set is one of its own scored sets, with the logged fit score.

Whether greedy's kept score fell at any step is printed, not a stop: the job prints the path and the steps, if any, at which the kept
score fell.

Greedy's path is read back from the log (`greedy_path`), not taken from the client's JSON.

**Decoded:** greedy and script_raw on the 160 test items and on pair_1's 80 fresh edit items.

**From stored rows:**
- on the test items: agent_a, agent_b and gradient_top16 (select_1's parts), script_columns and script_direct (select_2's read), none
  (join_3) and all_256 (join_4);
- on the fresh items: those five (select_2's read) and none (pair_1).

**Known answers:**
- 10: agent_b re-decoded on 5 items per task of the test items reproduces select_1's rows (no gate had re-decoded them before);
- 12: script_columns re-decoded on 5 per task of the fresh items reproduces select_2's (near-tie rule).

**Sentences** (frozen; strict, lenient beside, paired intervals; A is the per-item mean of the agents):
- room (review W1): with (greedy − A) on both item sets, "there was room above the agents" when both intervals are above 0; "greedy found
  no room above the agents" when both hold 0; "greedy is below the agents: not a reference for the ceiling" when both lie below 0; else
  "mixed", with both differences printed;
- raw script: "the agents are above a script without the attention-change rankings" when (A − script_raw) has its interval above 0 on both;
  "a script without them matches the agents" when it holds 0 on both; else "mixed".
- Printed: every arm's fit score, its test and fresh accuracy with right counts per task, greedy's path, and the heads greedy's set shares
  with each agent's, the gradient set and script_columns'.

## The non-decrease check (changed after the build)

The brief's known answer 13 ("the kept fit score never decreases") was a stop. A decrease is possible without a defect: every step-k set
has k heads, so none of them is the step k − 1 set, and all of them can score below it. The coordinator changed it to a printed check
and changed greedy's final set to the best-scoring prefix of its path. The earlier commit's `select3` client output holds the full path,
so the final-sets file can be assembled under the new rule from it.

## Sizing (select_1's measured 3.02 s per scored set, about 2.0 s per decode)

| piece | about |
|---|---|
| service start | 11 GPU-minutes |
| greedy, 1,048 sets | 53 minutes |
| script_raw | 3 minutes |
| the service in all, until stop.json | 67 GPU-minutes (`--budget-min 150` leaves room for the idle limit) |
| the read: 2 × 240 decodes + 40 known-answer decodes = 520 × 2.0 s | 17 minutes; 23 GPU-minutes with start-up |

## Launch (each checked with `BG_DRY=1`; nothing launched)

- **Service:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_3_serve.sh`. It prints the client lines.
- **Arms:** `python -m infra.pg.bytegraft_select_client select3 s3://pg-lineage-769063704696/results/bytegraft/bench/select_3_requests
  --run s3://pg-lineage-769063704696/results/bytegraft/bench/select_3
  --evidence s3://pg-lineage-769063704696/results/bytegraft/bench/select_3_evidence/evidence.csv
  --references s3://pg-lineage-769063704696/results/bytegraft/bench/select_1/out/references.json --out <select3.json>`.
- **Read:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_3_final.sh`, after `select_3_final_sets.json` is put. It holds greedy's
  set and fit_score as the client gives them (the chosen prefix), its full path, and script_raw's set and fit_score from the select3 JSON.

## Tests (added to `bytegraft_dryrun_select.py`: 8 checks)

- `test_select3_pure`:
  - every branch of both sentences (room: all four outcomes);
  - greedy on a synthetic additive scorer: 904 sets, none twice; the heads added in weight order with a tie to the lower (layer, head);
    the kept score not decreasing; the chosen prefix all 16 steps; `greedy_path` from the log giving the same path;
  - greedy with ten positive heads, one at zero and the rest negative: the path rises for ten steps, holds at step 11 and falls after;
    the chosen prefix is the shorter of the tie, 10 heads; the path keeps all 16; a pool widened by three compared heads outside the 64
    has 67 heads and 952 scored sets (73 heads give 1,048);
  - script_raw: its round-1 composition and its 60 sets, none twice.
- `test_select3`:
  - the service from select_1's files with greedy's sets (the count its pool gives, passed as its budget) and script_raw's 60 through it;
  - the read: known answers 3, 4, 10, 12 and 14 to 16 true, the sentences in their words, the path, its falls, its prefix and the
    overlaps printed, rows with set labels;
  - a greedy final set unlike the shortest best-scoring prefix stops at 15;
  - a log with one of greedy's step-1 rows removed stops at 4 (second look, C1);
  - a log whose best fit score is tied at steps 2 and 3 is read with the shorter prefix, 2 heads (second look, N2);
  - a log whose step-2 sets all score below step 1's winner is not a stop: the read runs and prints that the score fell at step 2.

**N3 (review).** script_raw's first round keeps the direct_effect top 16, which is select_1's direct_top16 set. That is right for "a script
of the agents' kind of method" and is named beside its read.
