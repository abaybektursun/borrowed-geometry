# BYTEGRAFT engineering plan, 2026-11-05

Everything needed to run `SPEC.md`, built and smoke-tested, with no round executed. The spec is the authority. This file fixes who builds what and the interfaces between pieces.

Rules: simplest code that works, no try/except that hides an error, fail loud, no synthetic fallback. Every registered failing input in the spec becomes a test. Each writer has its own worktree and branch, and files never overlap. Commit named files only.

## Pieces and owners

| owner | worktree, branch | files |
|---|---|---|
| core | `../interp_research-bg-core`, `bg/core` | `infra/pg/bytegraft_models.py`, `bytegraft_items.py`, `bytegraft_score.py`, `bytegraft_fit.py`, `bytegraft_board.py`, `infra/aws_pg/jobs/bytegraft_dryrun_core.py`, `bytegraft_ids.py`, `bytegraft_env.py` |
| harness | `../interp_research-bg-harness`, `bg/harness` | `infra/pg/bytegraft_lib.py`, `bytegraft_kernel.py`, `bytegraft_scorer.py`, `bytegraft_loop.py`, `infra/aws_pg/jobs/bytegraft_sandbox.py`, `bytegraft_editor.py`, `bytegraft_dryrun_harness.py`, `infra/pg/neurons_prompts/` untouched, `analyze.py` `PRICES` |
| arms | after core and harness merge | `infra/pg/bytegraft_arms.py`, `infra/aws_pg/jobs/bytegraft_round1.py`, `bytegraft_round2.py`, `bytegraft_seal.py`, `bytegraft_hnetroom.py` |
| coordinator | `../interp_research-bytegraft`, `research/bytegraft` | `infra/aws_pg/` launcher, seeder, venv, IAM, SSM, held-out bucket, weights, cloud smoke, spec, merges |

Added 2026-11-07 (v2.5), all on `research/bytegraft`:

| file | what |
|---|---|
| `infra/aws_pg/run_job.sh`, `pg.py`, `iam/lease_policy.json`, `jobs/lease_test.py` | the renewal: no `timeout`, a renewal loop on progress, `pg run --no-lease` for the old deadline, `pg watch` reads the schedule each poll; the inline policy `pg-lease` on the three instance roles; three tests (`sleep`, `compute`, `killloop`) |
| `infra/pg/bytegraft_loop.py`, `bytegraft_kernel.py`, `bytegraft_scorer.py`, `jobs/bytegraft_editor.py`, `jobs/bytegraft_continue.py` | no wall deadline and no per-cell time limit: `Health` stops a cell after 3 idle checks 5 min apart; the four allotments stay; `out/loop_alive` while the loop waits on the API; goal text v2 (`GOALS`, `GOAL_SHA256` by version, `--goal-version`); `--s-override` for the known-answer run R1 |
| `infra/pg/bytegraft_score.py` `decode_tf` | the teacher-forced scorer, both bit conventions; the agreement check G-TWIN decides (it failed on 2026-11-07, so `decode_tf` is cancelled) |
| `infra/pg/bytegraft_models.py` `graft_body`, `with_override`; `bytegraft_arms.py` `dense_fit(parts)`, `slice_support`, `compose_layers` | W2's early read, the R1 recipient, L5's restricted fits, accuracy with one slice kept, the layer map |
| `infra/pg/bytegraft_neuronmap.py`, `bytegraft_lib.top_contexts` | the neuron map in the editor's data folder, and the editor's function that reads it |
| `infra/aws_pg/jobs/bytegraft_look2.py` | L4 to L8, the agreement check G-TWIN, the throughput read, R1's defect; `--core module:attr --bank <dir>` is its offline run |
| `infra/aws_pg/jobs/bytegraft_round1.py` stage A items 9 to 12; `bytegraft_bank.py --dev-scorer` | layer map, accuracy with one slice kept, O reads, neuron map; `dev` by the teacher-forced scorer had the agreement check passed |
| `studies/bytegraft/scripts/launch_look2.sh`, `launch_r1.sh` | the second preliminary-measurement job and the known-answer run |


## Interfaces

```python
# bytegraft_models.py
PINS: dict                                  # key -> {repo, revision}; keys "stage1_1b", "final_1b", "token_1b"
load(key, device="cuda", dtype=torch.float32) -> model
state_of(model) -> dict[str, Tensor]        # the 263 keys for Bolmo
state_root(state) -> str                    # sha256 over sorted (name, sha256 of bytes after cast to F32)
class Patch:                                # ops as in SPEC §3.2
    ops: list[dict]
    arrays: dict[str, np.ndarray]
    def size(self) -> int                   # N
    def bits(self) -> int                   # with indices, 40 bits per value for sparse
    def write(self, path); @classmethod read(cls, path)
validate(patch, keys_shapes, cap)           # raises PatchError with a fixed code
apply(state, patch) -> state                # one function, CPU, 1 thread
compose(a, b, parts) -> state               # parts from body, decoder, encoder, head_norm, predictor
dose(s_state, p_state, alpha) -> state      # θ(α) = S + α(p − S), cast last
twin(s_state, p_state, seed) -> state       # §3.5, the shuffled patch
delta(a, b) -> dict[str, Tensor]

# bytegraft_items.py
build_season(season, seed, pool, out_dir)   # dev, check per round, the held-out sets, guards; asserts supply
Item = {id, task, word_or_sentence, context, gold, word_rank, stratum}
load_set(path) -> list[Item]

# bytegraft_score.py
decode(model, tok, item) -> Row             # Row: id, generated, stop, correct, gold_prob[], gold_rank[], first_error, boundaries
decode_strict(model, tok, item) -> Row
token_decode(model, tok, item) -> Row
ffold(model, tok, item, mask) -> Row
joint(model, tok, text) -> float            # bits per byte
fold_published(model_key, tasks) -> dict    # OLMES fork, runs in its own subprocess
score_set(model, tok, items, scorer) -> (rows, totals)  # totals per task and overall; adjusted Yes/No
bootstrap_pair(rows_a, rows_b, n, seed) -> {d, lo, hi, p, se}  # over words and sentences

# bytegraft_fit.py
grad_pass(model, batch, loss_fn) -> grads   # pads to a multiple of 64 in train(); only gradient path
fit(model, support, teacher, d_c, d_o, cfg) -> record   # default coherence step, values on support only

# bytegraft_board.py
add_entry(root, entry)                      # refuses a missing parent; computes class N, L or R
board_md(root); board_editor_md(root)       # the results table; the editor's view rounds check and drops guards
promote(root, round)                        # pooled z >= 2.6
validate_lessons(root, round)               # raises on any broken pointer or missing test entry
build_mount(root, round, check_words)       # raises on a hit
```

Kernel and scorer speak JSON lines. The loop owns both pipes, and the kernel never reaches the scorer.

```
loop -> kernel : {"cell": n, "code": "...", "limit_s": 3300}
kernel -> loop : {"cell": n, "stdout": "...", "error": null, "seconds": 12.1}
loop -> scorer : {"op": "check"|"commit", "patch": "<path in outbox>", "forecast": x, "reason": "..."}
scorer -> loop : {"ok": true, "totals": {...}, "seconds": 41.0}
```

Backends for the loop: `anthropic` for real runs, `script` for tests. `script` replays a list of tool calls with no network, so every path can run in a dry run.

## Test levels

| level | where | what |
|---|---|---|
| T0 | laptop | pure logic on tiny tensors, every failing input, no model |
| T1 | laptop | loop, kernel and scorer as real processes with the `script` backend and a fake model |
| T2 | one L40S, cloud smoke | load S, F, O; 12 items per task on a smoke set; a tiny patch; replay; gradient checks |
| T3 | one L40S, cloud coordination | a full editor run with the `script` backend, then a short real LLM run on a smoke cap, with the sandbox on, through `commit`, the results table, lessons and the editor's data folder |

Smoke sets use their own words and are never used for science. No `check`, held-out or published-number claim comes from a smoke job.
