# BYTEGRAFT handoff, 2026-11-07

Read `MISSION.md` first. Its words table governs this file.

**The engineering is ready except one launcher change, and no round has run.** The next agent does three things in order. First, build the renewal that replaces fixed job budgets (step 1). Second, finish the rehearsal on the miniature item-set folder (step 2). Third, start the research at the preliminary measurements L4 to L6 and pre-registration 1 (step 3).

The session that wrote this ran with transcript saving off and cannot be resumed. Everything it knew that matters is in this file, the files it points to, git, and S3.

## 1. Where the work is

| what | where |
|---|---|
| worktree | `/Users/abaybektursun/projects/interp_research-bytegraft`. Work here, never in the main worktree |
| branch | `research/bytegraft`, pushed to `origin` (github.com:abaybektursun/borrowed-geometry) |
| program folder | `studies/bytegraft/` |
| the authority | `SPEC.md`, DRAFT v2.4, not pre-registered. `RESEARCH_methods.md` "First five rounds" is adopted by reference; SPEC wins on conflicts |
| build plan and interfaces | `ENGINEERING.md` |
| milestone record | `JOURNAL.md` |
| ideas, newest on top | `IDEAS.md` (171 ideas). Any new idea for grafting or connecting networks goes on top |
| build notes | `NOTES_core.md`, `NOTES_harness.md`, `NOTES_arms.md` (§6 lists what only a cloud run settles) |
| code | `infra/pg/bytegraft_*.py`, `infra/aws_pg/jobs/bytegraft_*.py`, `infra/aws_pg/bg_launch.sh` |
| launch scripts | `studies/bytegraft/scripts/rehearse.sh`, `launch_editor.sh`, `make_smoke_bank.py` |

Read in this order: this file, `SPEC.md` §0 to §2 and §7 to §9 and §16, `JOURNAL.md`, `NOTES_arms.md` §3 and §6, then the code you touch. The project `CLAUDE.md` tells you to read `studies/vla-trace/README.md` before research work. That line is about a different program, so for BYTEGRAFT start here.

## 2. The user's decisions, in their words

These are binding on the spec, the editor prompt, notes and reports.

- Goal (2026-11-05): the smallest weight patch that gives a model a skill it lacks, written by an LLM editor with every tool. "LLM-based weight space programming is extremely new, so we will have to innovate here."
- "We're not really banning anything. We just want high leverage and what will truly work the best. It's just we need to be weight space programming oriented, because that is the most novel and most promising direction right now that we need to exploit as much as possible while it's new."
- "do not just set up yourself for not to lose, but play to actually win ... we'll have to iterate on multiple ideas, and the weight space programming will most likely not work in the beginning. So we have to set up the project in a way where we can iterate and combine different ideas."
- Mindset: positive, problem-solving, optimistic, explorative. "Learn from everything. Everything is a lesson! Let every experiment and result teach us and guide us. But NEVER introduce 'not possible' attitude." "If it didn't work we figure out why and try until it works!" Results read "not yet, at this size, budget and methods", never "not possible".
- "must capture all the experiment data so we can analyze deep"
- Any idea found by accident for grafting, transplanting or connecting networks, subnetworks or skills goes on top of `IDEAS.md`.
- Compute (2026-11-05): ceiling for the first set of rounds approved, 200 billed instance-hours and $225 of tokens, "Whatever can be run on the L40S allocated there ... And only what is most efficient on higher and or bigger GPUs allocate them." Setup, commits, worktrees and repos: "assume you have God mode".
- API keys: "3 different API keys totaling $600", and $200 more after the reset. The third key is coming (§10).
- **No limits (2026-11-06):** "Setting limits is a lazy and bad design choice. It's significantly better to have no limits, but instead interval checks that make sure the jobs are healthy and working properly." This is why step 1 exists.
- 2026-11-07: "The next agent will go ahead and start executing the research."
- **The words that bind (2026-11-08)**, verbatim from `MISSION.md`:
  - "I realized Opus and Claude models are really good at squashing scientific imprecision. But often it also squashes rare opportunities and misses great opportunities. Let's make sure in this research we do not do that. We always have to be open and always make sure that we seek out opportunities and are always in a problem-solving mindset. Every single thing is a lesson to be learned for the next thing."
  - "Success means, if there is any tiny opportunity, finding it. Success means following our curiosity and interestingness and stumbling upon gems that we did or did not expect. Success means not having any bugs and wrong assumptions. Success means not getting stuck in the weeds and getting lost in language and terms."
- **The Fable rule (2026-11-08):** "Fable tokens are spent only on high-leverage work: briefs, review, decisions. Code, launches, watching jobs and journaling go to Opus subagents, at most two at once."

## 3. Standing rules, from CLAUDE.md and the user

- Commit named files only, never `git add -A` or `git add .`. Simplest code. No try/except that hides an error. Fail loud.
- Never type an LLM model name from memory; verify it. The editor uses `claude-opus-5-5`, effort `high`, checked live on 2026-11-06.
- Two words are banned in all output by the user's order; in their place say "cancelled" or "does not count", and "record" or "log". Name the measure (accuracy on the twelve tasks, loss on ordinary text), never a vague word for harm or quality.
- Subagents: `model: "opus"` on every Agent call, never Fable workers. The staged rules drop the two-agents-at-once limit; until the user approves staging, the live rule still says two at most.
- No claude.ai Artifact features. Deliver pages and images as local files.
- Persistent context (CLAUDE.md, `.claude/`, memory) is read-only. Write changes to `~/.claude/context-staging/` at the same path.
- The laptop is a control plane: no models, weights or log polling there. AWS profile `fuelos`, region `us-east-1`, on every call. Fresh S3 prefix per attempt. Poll `metrics.json` and `STATUS`.
- Do not touch other sessions' instances. `pg ps` shows them, named `pg-pipeline`.
- Estimates in GPU-hours. A number without an artifact does not exist.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## 4. What exists and works

| piece | state | artifact |
|---|---|---|
| models | S `allenai/Bolmo-1B-Stage1` `c5ac3c1b`, F `allenai/Bolmo-1B` `452690a8`, O `allenai/OLMo-2-0425-1B` `a1847dff`, tokenizer `allenai/dolma2-tokenizer` `5292e5d6`, seeded to `s3://pg-lineage-769063704696/weights/hf/hub/` | `SPEC.md` §3.1 |
| venv | `s3://pg-lineage-769063704696/bake/bytegraft-venv-v2.tgz`, 4.34 GB, torch 2.8.0 cu128, transformers 4.57.3, xlstm 2.0.5, mlstm-kernels 2.0.2, OLMES `b501f111` plus the 8 packages its task registry imports. Jobs enter it through `bytegraft_venv.ensure()` | `results/bytegraft/bake/v2_2/` |
| identity | S's body equals O's by hash on 176 tensors. ‖Δ‖ = 522.29 | `results/smoke_ids_1/` |
| env smoke | decode, G-IDENT `BITWISE`, G-APPLY at 1 and 8 threads, G-GRAD, `joint` | `results/smoke_env_1/` |
| sandbox J0c | 20 of 20 probes, sandbox mode `userns`, GPU on, no network, no IMDS | `results/bytegraft/smoke/sandbox/3` |
| editor, scripted | 10 turns, 1 `check`, 1 `commit`, replay and the Ladder mechanism through `result.json` | `results/bytegraft/smoke/t3/script_3` |
| editor, live Opus | 9 turns, $0.147 on key 1, thinking and cache work, turns 1.3 to 13 s. Never committed: one fit used the last 941 s of its 1,200 s | `results/bytegraft/smoke/t3/llm_1` |
| item-set build (job `bytegraft_season`) | passes with the throwaway seed `/pg-lineage/bytegraft/season-seed-smoke`. Pool 25,795 words, 292,517 sentences. OLMES documents: CUTE 14,000, ARC 3,548, MMLU 14,042, HellaSwag 10,042, Lambada 5,153 | `results/bytegraft/smoke/season_build/7`, item-set folder `results/bytegraft/bank/smoke_7/season_1/` |
| miniature item-set folder | 8 items per task cut from `smoke_7`, for rehearsals | `results/bytegraft/bank/mini_7/season_1/`, held-out sets `s3://pg-bytegraft-sealed-769063704696/mini_7/season_1/` |
| rehearsal | round 1 stage A on real models, 47 results-table entries, killed twice by the time budget while healthy | `results/bytegraft/smoke/rehearsal_1/` |
| dry runs | core 411 checks, harness 29 scenarios, arms 1,313 checks, all pass on `4549da086`; the `twin` and `fits` parts of `bytegraft_look2` on the fake core | §9 |
| the renewal | `sleep` ended 20 min after its last progress, `compute` ran 25 min past a 10-min budget to `exit=0`, `killloop` ended at its last renewal 17.8 min after the kill | `results/bytegraft/lease/1/`, `JOURNAL.md` 2026-11-07 |

## 5. Measured numbers

All exploratory. None is a result.

| read | number | artifact |
|---|---|---|
| first measurements, `decode`, 60 published items per task | word tasks S 18.7, F 77.7, O 18.3; character tasks S 29.3, F 38.8, O 26.0. S and O copy the sentence; F performs the edit | `results/look_1/` |
| skill is a procedure | F spells words just inside and just outside its training list equally, 68.0 and 68.0 | `results/look_1/` |
| bits per byte | S 1.25, F 1.05 | `results/look_1/` |
| published CUTE through OLMES, rehearsal | `fold` F 58.05, S 25.76 against 57.2 and 26.2 published. OLMES and our reader agree on 100% of items | `rehearsal_1/r1a_3/out/metrics.json` |
| gradient rate, BF16, 32 rows of 256 bytes | 20 KB/s, 19 GB peak. F32: 8.7 KB/s. BF16 gradient cosine 0.998 with F32 on the whole body | `results/bytegraft/smoke/rate/3` |
| `decode` | 0.23 s per item, batch 1 | rehearsal |
| `fold` | 0.26 s per document | rehearsal |
| forced-parse read | 48,384 items, 4,740 s | rehearsal |
| estimate for the first set of rounds | about 159 L40S GPU-h, 179 to 191 billed hours, about $400 to $430 of GPU, $154 to $209 of tokens | `SPEC.md` §16 |

Lesson already in the spec: the gain is mostly a text-editing skill. The editor's goal text now says so (`GOAL_V1` in `infra/pg/bytegraft_loop.py`, sha in `metrics.json` of each run).

## 6. What has not happened

- No pre-registration tag exists. `bytegraft-freeze-1` comes after the preliminary measurements.
- Step 1 is done (`4549da086`). The `twin` part of `bytegraft_look2`, which holds the agreement check, waits on G capacity (`scripts/launch_look2.sh 1 twin`); then `fits` with the scorer the agreement check chose, then R1 (`scripts/launch_r1.sh`), then step 2's rehearsal.
- The real seed for the item sets, `/pg-lineage/bytegraft/season-seed`, has never been read. No `bank/season_1/`, no `check` and no `sealed` for the first set of rounds.
- L4, L5 and L6 have no job yet. `bytegraft_look.py` runs L1 to L3, R5 and R10 only.
- The default fit has not been timed end to end. 1,560 s is computed from the rate table.
- Round 1 stage B, round 2, `continue`, the `reads` modes, `hnetroom` and `seal` have run only in the laptop dry run, not on real models.

## 7. Next steps, in order

**v2.5, 2026-11-07.** `review_2026-11-07_lenses.md` and `SPEC.md` v2.5 (§1.1 C19 to C25) revise the order below. Step 1 stands, with one correction: network counters alone are not progress, since the streamer's own uploads move them every 30 s (`review` F10). Step 2 stands. Step 3 becomes: the preliminary-measurement job L4 to L8 with the agreement check, the known-answer run R1, pre-registration 1, the item-set build, the neuron map, stage A with the layer map and accuracy with one slice kept, reader run R-A, stage B, R-B, the tag `bytegraft-nonllm-1`, round 3 editors on one instance with round 2 on another, R-3, the interim W0 read, then rounds 4 and 5.

### Step 1. The renewal: no fixed budget, health checks at intervals

**Done 2026-11-07, commit `4549da086`, tested (`JOURNAL.md`).** `pg run` sets the scheduled stop at launch + 25 min and `run_job.sh` moves it to now + 20 min every 5 min on progress; `--no-lease` keeps the old deadline. The text below is the plan as written before the build.

Today every job has a fixed limit, in four places:

| place | what kills the job |
|---|---|
| `infra/aws_pg/run_job.sh:275` | `timeout --signal=KILL "${BUDGET}s"` around the job |
| `infra/aws_pg/pg.py:161` `_arm_deadline` | an EventBridge one-shot schedule `pg-reap-<instance id>` terminates the instance at budget + grace |
| `infra/aws_pg/jobs/bytegraft_editor.py:146, :218` | the editor's own deadline from `--budget-min` less `--stop-margin-min` |
| `infra/aws_pg/jobs/bytegraft_continue.py:64` | the same for class `N` continuations |

The target is no fixed budget, with these parts:

1. `run_job.sh` runs the job without `timeout`.
2. A renewal loop in `run_job.sh` runs every 5 minutes. It reads the newest heartbeat samples, which `heartbeat()` already writes every 30 s, and `out/dmon.log` for GPU use.
3. If any of `cpu_seconds`, `net_rx_bytes`, `net_tx_bytes`, `read_bytes`, `write_bytes` or GPU use moved, it pushes `pg-reap-<id>` to now + 20 minutes with `aws scheduler update-schedule`.
4. After 3 checks in a row with nothing moving, it stops renewing, and the schedule terminates the instance.

Progress in a window, v2.5: CPU seconds of any Python in the job's tree moved; GPU use above 0 in any `dmon` sample; a file under `out/` other than `dmon.log` changed; or `net_rx_bytes` grew by at least 1 MB, a download. Network alone is not progress, because the streamer's own uploads move the counters every 30 s. The loop touches `out/loop_alive` on every request and stream event, so an editor waiting on Opus counts. `pg.py:410` `classify_heartbeats` keeps its two-sample rule for `pg kill`'s guard.

- The instance roles `pg-instance-role`, `pg-bytegraft-editor-role` and `pg-bytegraft-seal-role` need `scheduler:GetSchedule` and `scheduler:UpdateSchedule` on `pg-reap-*`, plus `iam:PassRole` on `pg-scheduler-role`. Write them as policy files under `infra/aws_pg/iam/` and check them with the IAM policy simulator, as was done for the bytegraft roles.
- `pg watch` reads a fixed `deadline_utc` (`pg.py:289`). It must read the schedule's current time instead.
- Failing inputs, each a test on a cheap instance:
  - A job that sleeps forever is terminated within 25 minutes.
  - A job that computes past twice the old budget keeps running.
  - If the renewal loop itself is killed, the instance still ends at the last renewal plus 20 minutes.
- Then drop `--budget-min` from the editor and continue jobs, and update the `aws-pg` skill through staging.
- Open decision for the user, before pre-registration 1: should the editor's 55-minute cell kill (`infra/pg/bytegraft_kernel.py:39`) and its wall deadline also become health checks? Recommendation: yes. The kernel-seconds, turns, dollars and 3-`check` allotments are different. They are the measured resource that every arm gets in equal amount, so the scoreboard compares like with like. Ask the user whether the no-limits rule covers them. **Taken as the working rule on 2026-11-07** (`JOURNAL.md`): allotments stay, cell cap and wall deadline become health checks, until the user says otherwise.

### Step 2. Finish the rehearsal on real models

```bash
cd /Users/abaybektursun/projects/interp_research-bytegraft
bash studies/bytegraft/scripts/rehearse.sh <a log folder outside the repo> r1a_5 r1b_1 r2_1
```

- The results table resumes from `results/bytegraft/smoke/rehearsal_1/board/`, where `rounds/R1/published_reads.json` is already seeded.
- Stage A still has the forced-parse read (4,740 s), the curve of accuracy against Δ kept, and SVD to go.
- Then run `continue`, `reads` in the modes run, rescore, chain, value, closing, references, mount and deep, then `seal` on the miniature held-out set. Use the same order and arguments as `infra/aws_pg/jobs/bytegraft_dryrun_arms.py` lines 262 to 490.
- Every first contact with real data has found bugs so far, listed in §8. Expect more and fix them the same way.

### Step 3. The research, by `SPEC.md` §8 and §13

1. **Preliminary measurements L4 to L6** (SPEC §8 table): F′ curve at 0.1M, 1M, 5M and 17M tokens; the 5M fit restricted to body, decoder plus head, and encoder; one masked fit on top-gradient support at 10⁴ to 10⁷. Build them as a job like `bytegraft_look.py`, on published and training-list words only. Then run one live editor test on throwaway words: `scripts/launch_editor.sh`, with real `--t-dev 280` and `--t-fit` set from the timed fit.
2. **Pre-registration 1**: tag `bytegraft-freeze-1` with these pins:
   - TinyStories `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`;
   - the D_o shard (the smoke used `data/common_crawl-science_math_and_technology-0013/shard_00000006.jsonl.zst`, which is a choice, not a decision);
   - the ARC, MMLU and HellaSwag shas in `bank/manifest.json`;
   - the sha256 of `RESEARCH_methods.md`.
3. **Item-set build for the first set of rounds, with the real seed**, on the profile `pg-bytegraft-seal-profile`:
   ```bash
   ./infra/aws_pg/pg run infra.aws_pg.jobs.bytegraft_season --type r7i.2xlarge --profile pg-bytegraft-seal-profile \
     --weights models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/season_build/1/1 --json --detach \
     --args " --out /work/out --season 1 --sources-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/sources/ \
       --bank-target s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/ \
       --sealed-target s3://pg-bytegraft-sealed-769063704696/season_1/ \
       --stories-revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 --d-o-file <the pre-registered shard>"
   ```
4. Round 1 stage A, then B, then pre-registration 2. Then `hnetroom`, round 2, rounds 3 to 5 with 5, 3 and 3 editor runs, and the one held-out read. The results table and lessons go to `results/bytegraft/board/`.

## 8. Lessons the hard way, each cost a run

- `pg run` with no `--weights` syncs the whole 170 GB cache and fills the disk. Always pass `--weights`, even just the tokenizer.
- The launcher passes `--args` through a shell, which strips JSON quotes. Use plain flags (`--fit-steps`, `--fit-tokens`).
- `datasets` reads the offline flag at import. Call `hf_online_setup()` before importing it.
- `benjamin/execute` holds English as a split (`split="eng"`), not a config.
- `oe_eval.run_eval` imports every model backend. Load tasks through `bytegraft_fold.load_task` with `no_judges()`.
- ARC's primary metric is `acc_uncond`: conditional minus unconditional log-likelihood. `bytegraft_fold` handles it.
- `pytrec_eval` and Triton need Python headers; the bake installs them first.
- Reentrant gradient checkpointing silently dropped the backward pass. A 49 KB/s "rate" was false. Assert every tensor received a gradient.
- Run each memory-hungry cell in its own process, so one OOM does not hide the next. The GPU stays held by the parent otherwise.
- bwrap's PID 1 exposes its parent's environment. Start bwrap from a scrubbed environment (`sandbox.scrubbed_env()`).
- The L40S quota is shared with other sessions: 32 vCPU now, a request for 96 is open. `bg_launch.sh` retries on no capacity. p5 (H100) had no capacity on 2026-11-06.

## 9. Laptop dry runs

The session's local test venv lived in a temporary folder and is gone. Recreate one with Python 3.13 (`/opt/homebrew/bin/python3.13 -m venv <dir>`; torch has no 3.14 wheel yet) and `torch safetensors anthropic sacremoses zstandard numpy pandas pyarrow datasets scipy sentence-splitter`, then from the worktree:

```bash
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_core --out <dir>      # BYTEGRAFT_DRYRUN_CORE_OK, 411 checks
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_harness               # BYTEGRAFT_DRYRUN_HARNESS_OK, 29 scenarios
PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_arms --work <dir>     # BYTEGRAFT_DRYRUN_ARMS_OK, 1,313 checks
# the offline run of bytegraft_look2, on the arms dry run's item-set folder (copy <dir>/bank aside first; the fake core reads BG_FAKE_BANK):
BG_FAKE_BANK=<bank> PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_look2 --part twin --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --bank <bank> --out <o> --work <w> --per-task 2
BG_FAKE_BANK=<bank> PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_look2 --part fits --core infra.aws_pg.jobs.bytegraft_dryrun_arms:fake_core --bank <bank> --out <o> --work <w> --per-task 2 --tokens-scale 1e-4
```

## 10. For the user

- **The third Anthropic API key is coming.** When it arrives, put it in `~/.config/interp_research/keys.env` and in SSM as `/pg-lineage/bytegraft/anthropic-key-3` (SecureString). Add its row to `infra/operations/credits/ANTHROPIC_KEYS.md`. The editor role already reads `anthropic-key-*`.
- **Review staging:** `~/.claude/context-staging/CLAUDE.md` removes the two-agents-at-once limit and adds the no-limits rule.
- Decide whether BYTEGRAFT gets a GitHub ticket. NEURONLINEAGE got issue #132.
- The 96-vCPU quota request for G instances is open (case opened, current quota 32).

## 11. Infrastructure inventory

| item | name |
|---|---|
| roles and profiles | `pg-bytegraft-editor-role` / `-profile` (reads `anthropic-key-*` only), `pg-bytegraft-seal-role` / `-profile` (seeds for the item sets, held-out bucket), `pg-instance-role` (neither) |
| held-out bucket | `pg-bytegraft-sealed-769063704696`. Only the role `pg-bytegraft-seal-role` reads it |
| SSM | `/pg-lineage/bytegraft/anthropic-key-1`, `anthropic-key-2`, `season-seed` (never read), `season-seed-smoke` (throwaway) |
| word sources | `s3://pg-lineage-769063704696/results/bytegraft/bank/sources/`. CUTE TSVs come from `Leukas/CUTE` `4238eaa3` at build time |
| item-set folders | `bank/season_0/` (smoke words, coordination tests), `bank/smoke_7/season_1/` (throwaway seed, full size), `bank/mini_7/season_1/` (8 per task) |
| spend | key 1 is at $189.25 by the usage log after the live editor smoke run (`results/bytegraft/smoke/t3/llm_1`). Every run gets a row in `infra/operations/credits/ANTHROPIC_KEYS.md` |

## 12. Added 2026-11-07, after the handoff

- **The field moved.** Follow-ups to the weight-space programming post report that its Qwen3.5-0.8B MATH-500 gain is mostly a loop fix. Our E2 measured the same on 2026-11-03 and 04. The reported boundary: edits work on one localized failure, and adding a skill is open. BYTEGRAFT tests exactly that boundary, so say so when positioning results. Record: `LIT_surgery.md` §8, last subsection.
- **Before pre-registration 1:**
  - Read the primary sources behind those rows; most are read only as search summaries.
  - Search again for "WeightLoop", arXiv 2611.07319, which may be close to class `N` recipes.
  - Decide whether R1 (planted-defect control) and R2 (editor-model arm) from `IDEAS.md` enter round 1 or round 3.
- **Still open:** the user's answer on whether the no-limits rule covers the editor's per-run allotment (§7, step 1). The working rule is in `JOURNAL.md` 2026-11-07.
- **2026-11-07, later:** the two-lens review (`review_2026-11-07_lenses.md`) and SPEC v2.5. WeightLoop read (`LIT_surgery.md` §8): it does not pre-empt W1. R1 is the known-answer run; R2 waits for round 3 or later. The essay's "bitter lesson" line and the umbrella-to-bee quotes are in `SPEC.md` §0 and the review.
- **Unrelated to BYTEGRAFT:** a hackathon side project tested the SubQ API on 2026-11-07. Nothing here depends on it.

