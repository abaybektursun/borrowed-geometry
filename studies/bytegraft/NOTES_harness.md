# Harness notes, 2026-11-05

Branch `bg/harness`. Nothing here has run on an instance or against the live API. The dry run covers loop, kernel and scorer as real processes on the laptop, with the `script` backend and a fake core. Sections 1 and 2 need a decision. Section 4 lists what only a cloud run can settle.

## 1. Spec problems

| # | where | problem | what the harness does | who decides |
|---|---|---|---|---|
| S1 | 9.1 and `build_season` | Core draws all the item sets of one set of rounds from one seed. The scorer reads that seed on the editor instance, so held-out words can be derived there. This conflicts with "`sealed` never exists on an editor instance". `build_season` also writes `sealed/` to disk | Follows 9.1 with `--check-seed-param`, but draws in memory and keeps only `check_r<k>`. `--check-s3` takes a prepared `scorer/check_r<k>.jsonl` instead, and the seed then stays off the instance. The file is deleted once in the scorer's memory | Coordinator or user. I recommend the prepared file: `NOTES_core.md` item 10 already keeps `check` under `scorer/`. Otherwise a seed per round that draws `check` alone |
| S2 | 9.3 | The last 5 turns have no compute, yet they ask for notes. RESEARCH C12 used a notes file written through `python` | Notes are the text of a message with no tool call, at the last turn and at each handoff. There is no file and no path rule to pass | Settled by this reading |
| S3 | 9.2 `commit(patch, forecast, reason)`, 9.5 | The refusals page names a `reasoning` field in a tool input, and "the model's private notes", as triggers of `reasoning_extraction`. That category is billed before any output. `reason` and the notes request are near this | Field name kept as the spec has it. Its description asks for what changed and the evidence. The handoff text asks for what worked, what fell short and what to try next | Read the first 20 turns (13.3). If refused, rename the field to `evidence`: a new tool text, so a new prompt hash |
| S4 | 10 `TOOLS`, 4.3 `tools` | Group rollback needs a tool class per op. A free Python cell gives none, and core's `validate` refuses extra op fields, so `patch.json` cannot carry one | Cells record `kind` (a regex on helper names) and `calls_backward`. No class per op is recorded | Arms owner. The class needs a place in the commit record or an op-to-class side file |
| S5 | 8, rounds 4 and 5 | "After each run the scorer reads that run's last commit and its start patch on the round's `check`, outside the run's 3 calls." Not in my row of ENGINEERING.md, and `check` lives in the scorer's memory | Not built. `commits/` and the start patch are in the record, so a separate job can read them | Arms owner: a job with the same check source, or one more step in `final` |
| S6 | 9.1 quota | 200 GB of scratch quota on a 200 GB root volume (`config.py` `ROOT_GB`) that also holds 35 GB of weights. The sparse image can fill the volume before the quota stops it | `mount_quota` as written. J0c records `df` | Coordinator: put the image on the instance's local disk, or lower the quota, or raise `ROOT_GB` |
| S7 | 9.1 packages | The kernel package list has no `sacremoses`, which `gen_items` needs on the 5 word tasks through core's `word_items`. If D_c stays `.jsonl.zst` it also needs `zstandard` | `gen_items` on a word task raises where `sacremoses` is missing. The item-set folder is assumed to hold D_c and D_o as plain JSON lines | Coordinator: add `sacremoses` to the pin venv and decompress D_c when building the item-set folder |
| S8 | ENGINEERING.md interfaces | Core as written differs from the listed interfaces: `totals` uses key `C`, `grad_pass(model, batch, loss_fn, names=None)` takes `batch["rows"]` and `loss_fn(logits, ids, mask)`, `fit` takes `teacher={"F","S"}` and row lists, the tokenizer is `tokenizer_for(key, model)`, and sets are JSON lines | The harness follows core. The fake follows the same names and refusal codes | Update ENGINEERING.md at merge |
| S9 | 13.1 | `ANTHROPIC_KEYS.md` rule 2 says spend goes through `neurons_llm.py` only, and that module's docstring says Opus is never called through an API. The loop imports `anthropic_usage`, `call_with_retry` and `Retryable` and builds its own request, as 13.1 says | As 13.1 says. Usage rows land where rule 2 wants them, and `analyze.py usage` reads them | Coordinator: update the rule text |

## 2. Assumptions

| # | assumption | why it matters |
|---|---|---|
| A1 | Any of the four limits (seconds, turns, dollars, wall) opens the 5 last turns. RESEARCH C11 ended at once on tokens or wall. So the $25 cap can pass by what 5 turns cost, about $1 to $2 at 300k context [est] | Direct reading of 9.3. The job's own deadline is the hard stop |
| A2 | A cell's limit is the smallest of 55 minutes, the seconds left and the job's deadline. Without this a last cell could overrun by 55 minutes, and class `N` runs would not get "same seconds each" | Not stated in the spec |
| A3 | SIGINT that ends the cell within 30 s keeps the kernel and its variables. Only SIGKILL restarts it | Reading of 9.2 |
| A4 | `check` stays open in the last 5 turns, since it charges no seconds. `python` and `reset` are closed. `commit` stays open and its replay is charged, past the limit if need be | "no compute" read as kernel compute |
| A5 | A message with no tool call gets one reply asking to go on. A second in a row ends the run. In the last 5 turns one ends it | Not in the spec. An accidental stop would lose hours of paid budget |
| A6 | One tool call per turn (`disable_parallel_tool_use`). Two cells in a turn could exceed the 1-hour cache gap | Follows C11 |
| A7 | A reply cut at `max_tokens` is discarded and the editor is told. `max_tokens` 64,000, from the Opus 5.5 migration notes | Not in the spec |
| A8 | Refused and cut replies never enter the history. The history is append-only | Preserved thinking and caching both need it |
| A9 | Resume replays the manifest: every commit by hash, the last one also on `dev`, item by item. Python cells are not rerun, and variables and scratch files are lost. Outbox gets `commit_<n>/` back | C12, 13.5. A cell cannot be replayed |
| A10 | A lost cell is charged the elapsed time in `live.json`, written every 10 s. A lost `check` stays charged, since the count is saved before scoring | C12 |
| A11 | The meter counts every usage row at list price, including refusals before output in unbilled categories. It can stand above the bill, never below it, and it matches `analyze.py usage` exactly | Billed categories may change, says the refusals page |
| A12 | `PRICES` holds the 1-hour write rate for Opus 5.5 as its one `cache_write`. The loop writes no 5-minute entries | 9.4 |
| A13 | The goal text is the first user message, with no `system` field. The template sha256 is on every record, and each conversation's filled text has its own hash. The budget line is a text block after the tool results, as the caching guide says for a per-turn line | Keeps the prefix stable |
| A14 | Item-set file names are in `BANK_FILES` in `bytegraft_editor.py`: `dev.jsonl`, `probe.jsonl`, `guard_proxy.jsonl`, `d_c.jsonl`, `d_o.jsonl`, `train_words.txt`, `train_rand_words.txt`, `vocab.txt`, hashed in `manifest.json`. D_c and D_o rows are `{"id", "text"}`. `guard_proxy.jsonl` must pass core's `load_set` | Core does not write these yet. Reconcile at merge |
| A15 | `guard_proxy` reads by `ffold` with the predictor's parse | 9.2 names no scorer for it |
| A16 | `hyp` comes from an optional first-line comment, `# hyp: <id>` | 9.2's `python(code)` has one argument |
| A17 | Nothing but the job's own sync moves records to S3, so an instance loss can lose the last 30 s. C12 also asked for a direct `aws s3 cp` of small state files. Not built, to stay small | A commit in those 30 s would be missing on resume |
| A18 | Loop venv needs `anthropic` at or above 2.6: the code reads `error_code`, `api_message` and `type` on `APIStatusError`, and `httpx2` | Run `--only wire` of the dry run on the instance's venv |

## 3. How far the dry run goes

`python -m infra.aws_pg.jobs.bytegraft_dryrun_harness` prints `BYTEGRAFT_DRYRUN_HARNESS_OK` after 29 scenarios, in about 80 s.

| check | result |
|---|---|
| 29 scenarios on the fake core | pass |
| The same 29 with core's real `Patch`, `validate`, `apply`, `delta`, `state_of`, `state_root`, `keys_shapes`, `realized`, `load_state` and `totals`, copied from the core worktree into a scratch tree. Core committed as `f775a2496` during this work: `models` and `fit` are byte-equal to what ran, and the `score` and `items` diffs touch OLMES and the item-set exclusions, nothing the harness calls | pass |
| Injected faults, one at a time, in a scratch copy, each run on its scenario | 70 of 70 caught. The first pass caught 63 of 65. The 2 survivors were real gaps: nothing covered a cell that raises, and `reset` was only tested from an empty P0. `cell_error` and `start_patch` close them |
| Wire scenario | The real `anthropic` 2.6.0 SDK over a mock transport: request body, thinking block round trip, 429, 500, 529, dropped connection, mid-stream error, spend limits, a refusal with bare usage. No network |

Bugs the dry run found in this harness, each fixed: a streamed message has no `_request_id`; a cell that replaced the capture file with a symlink stopped the kernel from restarting; `tokenizer()` reloaded the working state, so the first `score_dev(patch)` read the wrong weights. Found by reading, then given a test: a refusal's usage can lack cache fields; a silent cell sent an empty `tool_result`; an empty reply would have entered the history; bwrap's parent held the API key in its environment.

The script backend applies `check_history`, the API's rules on a history, so a shape that would draw a 400 fails here. It holds the rules I know of, and the live API has more.

Not tested on the laptop: all of `bytegraft_sandbox.py` beyond the rule that picks its sandbox mode, and its argv, and `bytegraft_editor.py` beyond `--help`, because both need Linux, root, cgroups and a GPU.

## 4. What only a cloud run can settle

**J0c.**

| check | probe |
|---|---|
| `bwrap` is on the AMI, or installs | `ensure_bwrap`. RESEARCH: "Bake log grep has no match" |
| The AppArmor sysctl exists and takes effect | `pick_route` |
| The GPU works under `userns`, or under `rootns` | `pick_route` writes `route` |
| `/dev/nvidia*` modes allow uid 1000 and the driver finds what it needs under a read-only `/sys` | same |
| `setpriv` works in `rootns` with the added caps, and leaves CapEff 0 | `no_capabilities` |
| `bwrap`'s pid 1 does not expose its parent's environment | `pid1_env`. The job passes a scrubbed env either way |
| A cgroup can be paused (cgroup freezer) with live CUDA work, another process can use the GPU meanwhile, and the kernel wakes intact | `freeze_gpu` |
| SIGINT reaches Python through `bwrap`, `cgroup.kill` ends it, and a restart comes up in the same cgroup | `kernel_cycle` |
| The scorer's buffer is not readable from the kernel | `gpu_residual`, with the writer alive and after it exits |
| Triton compiles with a writable cache, the tokenizer loads offline | `triton_cache`, `hf_home` |
| Loop mount, `mkfs.ext4` and a byte limit work | `quota` |
| Held-out bucket: default role refused, scorer role reads | `sealed_bucket`, two runs, one per role, with `--sealed-expect`. With no bucket given the probe reads as failed, so G-SEAL cannot pass by omission |

**T2 and T3.**

| check | why |
|---|---|
| `model(ids, use_cache=False).logits` has 520 classes in `eval()` on Bolmo, and module names match `model.layers.<i>.post_attention_layernorm` | `capture`, `meters`, `gains` and `disagree` assume it. The fake has the same names by construction |
| `load` inside the sandbox: `HF_HUB_CACHE=/work/hf/hub` read-only, `HF_MODULES_CACHE` writable, `trust_remote_code` | First real kernel start |
| The first Opus 5.5 call from an instance. No Opus API row exists anywhere in the repo | Key in SSM, venv, egress |
| Top-level `cache_control` with `ttl: "1h"` on a live call: `cache_read_input_tokens` above 0 on turn 2 and `cache_1h_tokens` nonzero | Docs and the SDK accept it. The mock cannot show a hit |
| `strict: true` on tools that carry long code strings: first-call compile time, and acceptance with `disable_parallel_tool_use` | Docs state no limit. Not exercised |
| A thinking block returned through `to_dict()` passes the signature check on a live second turn, and a user message after a refusal raises no 400 | Mock only. New accounts get a 400 on an edited history |
| How often Opus 5.5 refuses this task, and in which category | "Not established" in RESEARCH_harness |
| Latency per turn at effort `high`, and whether the 1800 s read timeout is enough on a long tool input | Sets the wall budget |
| `free_gpu_memory`: what `mem_get_info` reports with the kernel paused | 10 GB rule |
| `--stop-margin-min` 15 against a real `commit` | A commit started near the deadline can be killed at deadline + 120 s. Its intent then reads as lost |
| `nvidia-smi` cost per 10 s tick, and `cgroup` CPU numbers in `cells.parquet` | Laptop rows hold `null` |
| Records in S3: `turns/` at about 250 files per run, `commits/` at large N | `run_job.sh` syncs every 30 s |

## 5. API fields, read at the primary source on 2026-11-05

| field | value used | page |
|---|---|---|
| model | `claude-opus-5-5` | `about-claude/pricing.md` |
| prices | $4 input, $20 output, $8 1-hour write, $0.20 cache read | `about-claude/pricing.md` |
| effort | `output_config: {"effort": "high"}`. Default on this model is `medium`, so it is set | `build-with-claude/effort.md`, `thinking-steering-and-cost` |
| thinking | `{"type": "adaptive", "display": "summarized"}`. Display changes visibility only, and billing is the same | `thinking-steering-and-cost`, skill `claude-api` |
| cache | `{"type": "ephemeral", "ttl": "1h"}`, top level. `usage.cache_creation.ephemeral_1h_input_tokens` | `build-with-claude/prompt-caching.md`; the `ttl` on the top-level field is from the skill and the SDK type, not read on that page |
| tool choice | `{"type": "auto", "disable_parallel_tool_use": true}`. Forced choice is a 400 on this model | `agents-and-tools/tool-use/parallel-tool-use.md`, `api/errors.md` |
| strict | `"strict": true` on the tool, beside `name` and `input_schema` | `agents-and-tools/tool-use/strict-tool-use.md` |
| refusals | HTTP 200, `stop_reason: "refusal"`, `stop_details.category`, partial output discarded, `fallbacks` opt-in and left out | `build-with-claude/refusals-and-fallback.md` |
| spend limits | 429 with `error.details.error_code: enforced_spend_limit_reached` and no `retry-after`; own limit is a 400 with message prefix `You have reached your specified`; 402 billing | `api/rate-limits.md`, `api/errors.md` |

## 6. Follow-ups outside this task

- `analyze.py` `PRICES` has Sonnet 5.5 `cache_read` 0.20. `pricing.md` says $0.10, 0.05 times input. Past Sonnet dollars with cache reads are overstated. Left as it was, since changing it reprices saved spend rows. RESEARCH_harness A4 has the right number.
- `analyze.py` `usage_summary` computes `input_multiplier` from 1.25 and 0.10, which do not fit Opus 5.5 at 1-hour writes. The dollars are right; that one field is not.
- The spend row is written to `out/spend_row.md`. Someone must paste it into `ANTHROPIC_KEYS.md`, since an instance cannot edit the repo.
