# select_1: notes for a reviewer (2026-11-11)

GRAFT step 27 (its rule frozen there; the coordinator's brief). Built, not launched. Its own module, `infra/aws_pg/jobs/bytegraft_select.py`,
with two modes: `serve`, the scoring service, and `final`, the free-running read. Laptop side: `infra/pg/bytegraft_select_client.py`, with
`ask`, `baselines` and `stop`. Weight-free tests in `infra/aws_pg/jobs/bytegraft_dryrun_select.py`: 7 checks, all pass.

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

## The service

- **Store:** the run's prefix `results/bytegraft/bench/select_1`, through the bench transport (`bytegraft_bench_client`: aws CLI, profile
  and region explicit). The prefix sits under the bench root because that transport requires it.
- **Requests:** a request is `requests/<requester>--<id>.json` holding a list of sets, each a list of [layer, head]. The response,
  `responses/<requester>--<id>.json`, gives each set's score, share and the requester's running count.
- **Log:** every scored set is appended to `out/scored.jsonl` with its requester and count.
- **Budget:** 60 scored sets per requester; later sets come back refused. The allow-list holds `reference` only.
- **Invalid sets:** a set with a repeated head, a head outside 0 to 15, or more than 16 heads comes back with the reason and is not
  counted. This is done with no try/except.
- **Ending:** `stop.json` at the store's root ends the service, and so does 20 minutes with no request. `out/alive` is rewritten at every
  poll.

**Computed before any request** (in `out/`, uploaded with it):
- `evidence.csv` and `evidence_README.md`. One row per head; the columns are explained in plain words in the README. For F and for main
  at the deciding row: attention weight summed over the operand rows, the instruction's verb and quotes, the sentence outside the operand,
  the previous row and the first row; the norm of each model's head write; the norm of F's write minus main's; and the direct effect.
  - The attention weights are recomputed per layer from the forward's own attention input, as `bytegraft_lib.head_pattern` does. A
    weights · v mismatch with the forward's own head outputs above 1e-3 of their scale raises.
  - The direct effect: F's write minus main's, added to main's attention output and passed through main's post-attention norm, then
    main's final-norm gain and unembedding; the gold logit minus the mean logit.
- `rankings.json`. The gradient attribution per head: Σ over fit items and their carried deciding rows of the gradient of the gold
  log-odds with respect to main's o_proj output times (F's head write − main's), heads_1's `head_scores`, with its top 16. Also the
  direct-effect top 16 and the single-head top 16.
- `references.json`: all 256, none, and every single head (258 sets through the scorer, as `reference`).
- `fit_items.json`.

## Baselines (`python -m infra.pg.bytegraft_select_client baselines <store> --out <json>`; seeded, 60 scored sets each)

- **Random:** 60 uniformly random sets of 16; final = the best by fit score.
- **Surrogate:**
  - round 1 is 20 random sets of 16, followed by a ridge regression (λ 1, centered) from head membership to score;
  - rounds 2 and 3 each draw 20 sets with head probabilities proportional to the positive part of the coefficients plus 0.1 times their
    mean (uniform when none is positive), refitting on all sets so far;
  - final rule, as implemented: the best scored set, except that the 16 heads with the largest coefficients after the 60 are taken when
    that set was itself scored and has the best score. No 61st evaluation.

## The final read (`--mode final`)

- **Input:** a JSON of the nine named final sets: agent_a, agent_b, random, surrogate, gradient_top16, direct_top16, all_256, none,
  single_top16. Each has its set; random and surrogate also carry their fit_score.
- **Items:** join_3's 160 edit items, strict, lenient beside.
- **Stored rows read by gate:**
  - all_256 is join_4's `deciding` rows, gated by known answer 1: all 256 heads re-decoded on 5 items per task reproduce them (near-tie
    rule);
  - none is main alone's stored rows (join_3's `O`), gated by known answer 2: re-decoded on the same 20 items.
- **Decoded:** the other seven sets, each on all 160.
- **Sentences** (GRAFT step 27):
  - A is the per-item mean of the two agents' correctness;
  - BB is the better of random and surrogate by fit score;
  - "agents are above black-box search at equal evaluations" / "black-box search is above the agents" / "level" from the paired
    interval of (A − BB);
  - the same three words for A against the gradient top 16 and against the direct-effect top 16.
- **Printed:** every method's test accuracy, fit score and set.

## Sizing

**Per scored set:** 80 fit items × one main forward with the carry. At the plan's 0.02 s per main step, plus the per-item placement of F's
inputs, that is about 2 to 2.5 s. The service measures it and saves it (`references.seconds_per_set`).

**Service start-up**, before the first request:

| step | about |
|---|---|
| loading S, F and main | 1 minute |
| fit-item selection over the 400 dev edit items (main once each; F's parse and greedy check on the items main gets wrong) | 2.7 minutes |
| S's parses of the 80 fit items | 0.3 minutes |
| known answers (three reads of 80) | 0.1 minutes |
| the evidence table | 0.5 minutes |
| the gradient pass | 0.3 minutes |
| 258 reference sets | 9.5 minutes |
| **total, job time** | **about 14.5 minutes** |

With instance start and weight sync, about 18 GPU-minutes. The 256-set single-head screen is most of it.

**Final job:** 7 sets × 160 items + 40 known-answer decodes = 1,160 joined decodes. At about 10.8 steps per edit-item decode and
diff_3 run H's 0.169 s per joined step, that is about 35 minutes. With start-up, about 41 GPU-minutes, above the 30 aimed for. Run as two
final jobs over halves of the sets, each would take about 23.

## Launch (each checked with `BG_DRY=1`; nothing launched)

- **Service:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_1_serve.sh` (`--budget-min 360`, so the instance outlives the agents'
  rounds; the idle limit and `stop.json` end it earlier).
- **Client:** `python -m infra.pg.bytegraft_select_client ask s3://pg-lineage-769063704696/results/bytegraft/bench/select_1 <requester>
  <sets.json> --out <response.json>`.
- **Final read:** `BG_LOG=<log> infra/aws_pg/launch/bytegraft/select_1_final.sh`, after the final sets are put at
  `s3://pg-lineage-769063704696/results/bytegraft/select/select_1_final_sets.json`.
- **Waiting:** `bash infra/aws_pg/bg_wait.sh <prefix> <minutes>`, which both scripts print.

## Tests (`bytegraft_dryrun_select.py`, 7 checks)

These run on the join dry run's fakes, where F's two planted heads make main write 'Q'. The fit and test items are the bank's word-edit
prompts with gold "QQ".

- **The service as a process with a local folder as its store, the test as its client:**
  - score, share and running count;
  - the same set twice gives the same score;
  - a repeated head and a 17-head set come back with the reason and are not counted;
  - the 61st set is refused.
- **Both baselines:** 60 scored sets each; their finals by their rules; seeded draws reproduce.
- **`stop.json`:** exit 0 with the marker. Known answers 1 to 3 true; evidence 256 rows with the README; the three top-16 lists; 258
  references with none exactly 0 and all 256 above it; every set logged with its requester.
- **The idle limit:** exit 0.
- **The final job:**
  - exit 0, known answers 1 and 2 true, the sentences in their frozen words, rows for the seven decoded sets;
  - its registered input: a stored deciding row that differs stops it at known answer 1.
