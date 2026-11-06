# N13 state

Written 2026-11-06 by the seventh N13 executor, before the attempt-8 launch. Replaces the 2026-11-06T00:45Z version.

**Roster: 1 run (R0), 0 parked, the rest unrun.** Unrun: 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs,
R1 and the smoke. **Spent: 4.843 GPU-h of the 35 GPU-h ceiling** (attempts 1 to 7; `infra/aws_pg/operations/2026-11-05_next_n13_r0.md`).
**Open instances: none before attempt 8.** Freeze 1 is not tagged.

**A22 is in code** (`N13_SPEC.md` A22, directed by the head 2026-11-05 18:50 CST): the smoke runs MATH-500 problems 0:300 per model;
`n13_gen` writes an engine-step log (`<out>/steps.jsonl`, per 10 steps) and r_full, r_all, tail_s, load_s into `throughput.json`; the
S3 and S4 projection is `python -m infra.pg.n13_plan` (r_full, the measured MATH-500 length, load_s + tail_s per engine load). Offline
gate `N13_DRYRUN_OK`, 97 of 97 (`studies/next/n13/offline_gate/rerun_a22/`). Attempt 8 manifest `infra/aws_pg/steps/n13_s2smoke-08.json`
(`n13_plan.manifest("s2smoke", 8, allowance_min=110)`), launched by this executor with `--budget-min 110` (the head's brief).
If this file still reads "before the attempt-8 launch", the executor ended before closing attempt 8: see the operations note's
attempt-8 table for the instance id, poll `results/next_n13/s2smoke-08/` as in "Resume steps", and close it.

## Where things stand

- **R0 passed (attempt 7, `results/next_n13/s2setup-07`).** G-KNOWN: 100 × `primary_score` = 39.96 against 40.0 ± 1.6, so 0.04 from
  the target with 1.56 to spare. Its failing input (the derangement rescore) gives 1.12 < 10.0. The identity rescore reproduces all
  5,000 documents. 36 of 5,000 contexts are over 1,024 tokens. Full task: 7 shim calls, 20,000 prompts, 4,972,904 output tokens in
  2,761.8 s of generation, 1,800.6 tokens/s. Record: `studies/next/07_PICKS/N13_OFFLINE_GATE.md` §"R0 attempt 7"; files:
  `studies/next/n13/r0/s2setup-07/` (the ten raw examples are `r0_known/samples.jsonl`).
- **The smoke failed in the same launch.** `smoke_base` exited 1 at 00:23:41Z: vLLM 0.32.0's engine died at start-up in FlashInfer's
  sampling JIT ("Could not find nvcc"). `smoke_rl` did not run. So nothing of the smoke is measured. C is not decided, and the S3
  projection still rests on the spec's assumed rates (500 and 800 tokens/s, 2,500 tokens per MATH-500 answer).
- **A21 is in code** (`N13_SPEC.md` A21): `VLLM_USE_FLASHINFER_SAMPLER=0` in the n13 engine's environment (`n13_gen.ENGINE_ENV`,
  set by `n13_gen.child_env` for the `--inner` child; `VllmEngine` asserts it before importing vllm), and `attention_backend="FLASH_ATTN"`
  pinned (vLLM's default on SM 8.9). Both are recorded in each generation step's `metrics.json` → `engine`. From vLLM v0.32.0's source,
  the variable sends the sampler to its Triton path. Every n13 request is seeded, and seeded requests take that path anyway, so no n13
  draw changes. Its registered failing input (the engine start without it) cannot run on the laptop. The first run is attempt 8.
- **A20 is in code** (`N13_SPEC.md` A20): R1 writes `block_profile`, the relative weight change per block (attention, MLP), the
  embedding and the head, into `out/r1_rank/metrics.json` and `sets.json`. No rule reads it.
- **Offline gate: `N13_DRYRUN_OK`, 97 of 97** (`studies/next/n13/offline_gate/rerun_a22/`), after A22 (93 of 93 after A20 and A21).
- **Attempt 8 manifest** `infra/aws_pg/steps/n13_s2smoke-08.json` (`n13_plan.manifest("s2smoke", 8, allowance_min=110)`, A22): setup
  without the olmes venv, `smoke_base`, `smoke_rl` on problems 0:300. Estimate (the head's) 0.5 to 1.2 GPU-h; at most about 2.0 GPU-h
  with the 110 min budget and the reaper.
- **S3 manifest, provisional** `infra/aws_pg/steps/n13_s3gate-01.json` (`n13_plan.manifest("s3gate", 1, allowance_min=581,
  cap=16384)`): setup with stage 2, `r1_rank --delete-stage2` (A14), then base, rl, zero, id on MATH-500 and GSM8K. Its cap and its
  allowance rest on assumptions until the smoke runs: regenerate it after the smoke (below).

## S3 and S4 projection (the spec's assumed rates; `n13_plan.project_launch`; not measured)

| rate | S3 (setup, R1, 4 gate arms) | S3 allowance (1.3 ×) | S4 (A + B) | left for S4 after attempt 8 (≤ 1.67) and S3 | S4 short by |
|---|---|---|---|---|---|
| 800 tokens/s | 322.5 min, 5.375 GPU-h | 419 min | 17.649 GPU-h | 23.116 GPU-h | 0 |
| 500 tokens/s | 447.0 min, 7.450 GPU-h | 581 min | 26.488 GPU-h | 21.041 GPU-h | 5.448 GPU-h (the stop rule parks the lowest priorities) |

Left = 35 − 4.843 − 1.667 − S3's projection. S3 costs about $16.1 to $22.4 at the g6e.4xlarge rate ($3.00424 per hour) and $12.0
to $16.7 on a g6e.2xlarge ($2.24 per hour). The provisional manifest uses the 500 tokens/s row.
One point for the head: `n13_plan.project_from_smoke` takes the smaller of the two smokes' tokens per second. A smoke runs 20 requests
at once and a gate arm runs 1,819. So the smoke's rate is likely below the gate's, and the recomputed projection will err toward
parking.

## Open for the head

1. **Launch attempt 8** (the exact next action below). The A21 fix runs for the first time there.
2. **Freeze 1** is not tagged.
3. vLLM 0.32.0 serves `Olmo3ForCausalLM` only through its Transformers modeling backend (`vllm/model_executor/models/registry.py`
   line 724). Every S3 and S4 arm runs this way. Recorded in A21, not changed.
4. The n13 venv is not fully pinned: 3 packages differ from attempt 5's freeze (anthropic, cachetools, cuda-pathfinder). vllm, torch,
   transformers and math-verify are the same.
5. `studies/next/n13/JOURNAL.md` does not exist yet, although §9.6 says it starts at the first launch. The smoke reading of §9.4 goes
   there, and §1.5's prior is copied into it before S3.
6. `pg audit` was not run for attempt 7's reaper schedule (the head's brief: not needed).

## Exact next action

This executor launches attempt 8 (authorized in the head's brief), from the commit that holds A22:

```
cd /Users/abaybektursun/projects/interp_research-n13
aws s3 ls s3://pg-lineage-769063704696/results/next_n13/s2smoke-08/ --profile fuelos --region us-east-1   # must list nothing
aws s3 cp infra/aws_pg/steps/n13_s2smoke-08.json s3://pg-lineage-769063704696/results/next_n13/s2smoke-08/steps.json \
    --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_n13/s2smoke-08/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n13/s2smoke-08 --budget-min 110 --json --detach
```

After attempt 8 and the smoke reading (§9.4 in `JOURNAL.md`; C by §2.3 as amended by A17, on problems 0–19 of the RL smoke, A22
item 1), the S3 manifest is regenerated by the A22 projection command (it refuses when r_full is undefined or spent + S3 > 35):

```
cd /Users/abaybektursun/projects/interp_research-n13
PYTHONPATH=$PWD python3 -m infra.pg.n13_plan --smoke-dir studies/next/n13/r0/s2smoke-08 --cap <C> --spent <GPU-h> \
    --out studies/next/n13/r0/s2smoke-08/projection.json --manifest infra/aws_pg/steps/n13_s3gate-01.json
```

## Resume steps

1. Read `N13_SPEC.md` A21 and A22.
2. During attempt 8, poll `out/pipeline_status.json`, `out/smoke_base/base/math500/metrics.json`, `out/smoke_rl/rl/math500/metrics.json`
   and `STATUS`, never `job.log`. In each smoke's `metrics.json`, `engine.env` must read `VLLM_USE_FLASHINFER_SAMPLER` "0",
   `engine.attention_backend` "FLASH_ATTN", and `engine.load_s` a number.
3. When both smoke steps are terminal: copy `out/smoke_*/throughput.json`, `steps.jsonl`, `*/math500/metrics.json`, `samples.jsonl` to
   `studies/next/n13/r0/s2smoke-08/` (files under 1 MB); `generations.jsonl` stays on S3, with a small per-answer lengths file and the
   ten read answers banked. Answer (a), (b) and (c) of §9.4 in `JOURNAL.md`. Decide C. Run the projection command above.
