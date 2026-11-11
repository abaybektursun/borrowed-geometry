# select_1: notes for a reviewer (2026-11-11)

GRAFT step 27 (its rule frozen there; the coordinator's brief). Built, not launched. Its own module, `infra/aws_pg/jobs/bytegraft_select.py`,
with two modes: `serve`, the scoring service, and `final`, the free-running read. Laptop side: `infra/pg/bytegraft_select_client.py`, with
`ask`, `used`, `baselines` and `stop`. Weight-free tests in `infra/aws_pg/jobs/bytegraft_dryrun_select.py`: 9 checks, all pass.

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
