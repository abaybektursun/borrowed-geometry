# N13 state

Written 2026-11-06T00:45Z by the sixth N13 executor. Replaces the 2026-11-05T22:10Z version.

**Roster: 1 run (R0), 0 parked, the rest unrun.** Unrun: 31 MATH-500 arm runs (30 unconditional, 1 conditional), 11 GSM8K arm runs,
R1 and the smoke. **Spent: 4.843 GPU-h of the 35 GPU-h ceiling** (2.906 for attempts 1 to 6 + 1.937 for attempt 7, launch to the
`terminated` read; 4.689 at the launch-to-STATUS convention; `infra/aws_pg/operations/2026-11-05_next_n13_r0.md` §"Attempt 7").
**Open instances: none.** `i-06445d4b72697db2d` (attempt 7) read `terminated` at 00:33:03Z. Freeze 1 is not tagged.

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
- **Offline gate: `N13_DRYRUN_OK`, 93 of 93** (`studies/next/n13/offline_gate/rerun_a20/`), after A20, A21 and the `s2smoke` manifest.
- **Attempt 8 manifest** `infra/aws_pg/steps/n13_s2smoke-08.json` (`n13_plan.manifest("s2smoke", 8, allowance_min=90)`): setup without
  the olmes venv, `smoke_base`, `smoke_rl`. Estimate 16 to 52 min, 0.27 to 0.87 GPU-h; at most 1.67 GPU-h with the budget and the reaper.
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

The head launches attempt 8 from the commit that holds A21 (`pg` packages the worktree). The commands (not run by this executor;
`s2smoke-08` listed nothing at 00:40:29Z):

```
cd /Users/abaybektursun/projects/interp_research-n13
aws s3 ls s3://pg-lineage-769063704696/results/next_n13/s2smoke-08/ --profile fuelos --region us-east-1   # must list nothing
aws s3 cp infra/aws_pg/steps/n13_s2smoke-08.json s3://pg-lineage-769063704696/results/next_n13/s2smoke-08/steps.json \
    --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_n13/s2smoke-08/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n13/s2smoke-08 --budget-min 90 --json --detach
```

After attempt 8, and only after the smoke reading (§9.4: the three answers for 10 answers per model in `JOURNAL.md`; C by §2.3 as
amended by A17), regenerate the S3 manifest with C and the measured rate and lengths, check spent + projection ≤ 35, then launch S3
(`s3gate-01` listed nothing at 00:40:29Z):

```
cd /Users/abaybektursun/projects/interp_research-n13
C=<8192 or 16384, from the 20 RL smoke answers>
PYTHONPATH=$PWD python3 -c "
import json, sys; from infra.pg import n13_plan as P
tp = [json.load(open(f'studies/next/n13/r0/s2smoke-08/smoke_{a}/throughput.json')) for a in ('base', 'rl')]
pj = P.project_from_smoke(tp); B, R = pj['assumptions'], pj['measured_tok_s']
proj = P.project_launch('s3gate_r1', R, B); A = P.budget_min(proj)
open('infra/aws_pg/steps/n13_s3gate-01.json', 'w').write(json.dumps(P.manifest('s3gate', 1, B, allowance_min=A, tok_s=R,
    mean_math=B['mean_math'], cap=int(sys.argv[1])), indent=1) + '\n')
print('tok/s', R, 'mean_math', B['mean_math'], 'S3 min', proj, 'allowance', A, 'S4 GPU-h', (P.project_launch('s4armsA', R, B) + P.project_launch('s4armsB', R, B)) / 60)" $C
aws s3 ls s3://pg-lineage-769063704696/results/next_n13/s3gate-01/ --profile fuelos --region us-east-1   # must list nothing
aws s3 cp infra/aws_pg/steps/n13_s3gate-01.json s3://pg-lineage-769063704696/results/next_n13/s3gate-01/steps.json \
    --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_n13/s3gate-01/steps.json" \
    --no-weights --type g6e.2xlarge,g6e.4xlarge --s3-prefix results/next_n13/s3gate-01 --budget-min <A> --json --detach
```

With the provisional manifest as committed, `<A>` is 581.

## Resume steps

1. Read `N13_SPEC.md` A20 and A21, and `N13_OFFLINE_GATE.md` §"R0 attempt 7".
2. After the attempt-8 launch, poll `out/pipeline_status.json`, `out/smoke_base/base/math500/metrics.json`,
   `out/smoke_rl/rl/math500/metrics.json` and `STATUS`, never `job.log`. In each smoke's `metrics.json`, `engine.env` must read
   `VLLM_USE_FLASHINFER_SAMPLER` "0" and `engine.attention_backend` "FLASH_ATTN".
3. When both smoke steps are terminal: copy `out/smoke_*/` (`throughput.json`, `metrics.json`, `samples.jsonl`, `generations.jsonl`)
   to `studies/next/n13/r0/s2smoke-08/`. Read 10 answers per model in full. Answer (a), (b) and (c) of §9.4 in `JOURNAL.md`. Decide C
   (8,192 if at most 1 of the 20 RL answers is longer than 8,192 tokens, else 16,384). Record tokens per second, mean and maximum
   lengths, peak RSS and free disk. Then regenerate the S3 manifest (above) and redo the projection table.
