# N13 journal

One line per milestone (spec §9.6): date, what changed, why, what is open. It starts at the attempt-8 launch, the first launch after
this file was created; it does not backfill attempts 1 to 7 (their record is `studies/next/07_PICKS/N13_OFFLINE_GATE.md` and
`infra/aws_pg/operations/2026-11-05_next_n13_r0.md`). The author's prior (§1.5) is copied here before S3.

- 2026-11-06 01:09Z. Attempt 8 (`results/next_n13/s2smoke-08`) launched by the seventh executor under the head's brief: the smoke only,
  `base` and `rl` on MATH-500 problems 0:300 at cap 16,384 (A22), the first run of A21's engine environment and of A22's step log.
  Instance `i-05e4d5bdfadce9f86` (g6e.2xlarge). Open: whether the n13 engine starts; C; r_full, lengths, the S3 and S4 projection.
- 2026-11-06 01:09Z. Prediction logged before any smoke data (`N13_SPEC.md` A22, "Expected from source"): the steps with 128 running
  are the first few hundred of each smoke, so r_full measures short contexts and lies above the rest of the run. Refuted if the RL
  smoke's 128-running steps hold more than half of its generation time, or r_full / r_wait < 1.5.
- 2026-11-06 01:17Z. The head's addition to A22 (received during attempt 8; no change to the running job): r_sat over the steps with
  requests waiting, the saturated phase's mean running and context, and the projection at min(r_full, r_sat) with the table at both.
  Written into `n13_plan` and `n13_gen` and checked offline (planted: 24 running with requests waiting gives r_sat 501.59 as computed
  by hand). Open: the values on a real log.
- 2026-11-06 01:18Z. Attempt 8 ended with no smoke data. A21 took effect (FlashInfer sampler off, FLASH_ATTN). The engine then
  stopped in torch.compile: Triton's C stub needs `Python.h`, and the headers were installed only in the olmes stage, which this
  launch skipped. Fix in `n13_setup` (headers in `venv_n13`). 0.256 GPU-h. Open: attempt 9 (prepared, not launched, for the head).
