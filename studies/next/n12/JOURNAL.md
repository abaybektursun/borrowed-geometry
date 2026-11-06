# N12 journal

One line per event, UTC. Spec: `studies/next/07_PICKS/N12_SPEC.md`. Offline gate: `studies/next/07_PICKS/N12_OFFLINE_GATE.md`.
Infrastructure and cost: `infra/aws_pg/operations/2026-11-06_next_n12_score.md`.

- 2026-11-06T09:41Z Head's decision before freeze 1 (stated 2026-11-06 09:50Z) applied: G-VAL's registered bar rises from ρ ≥ 0.5 to ρ ≥ 0.7
  (`n12.VAL_RHO_MIN`). Unchanged: the bootstrap lower bound above the shuffle's 97.5th percentile, the ceiling 0.999,
  the sign-flip failing input. Below the bar the gradient labels do not count and are reported as exploratory. Marked
  in spec §3.5, §4, §6 and §12, and in `N12_OFFLINE_GATE.md` item 3. Everything else in the draft is accepted as
  written.
- 2026-11-06T09:42Z–09:49Z Dry run again on the changed code (`$SP/n12/dry_f1`): `N12_DRYRUN_OK`, 94 checks, 0
  failed, 6 min 37 s. Every CHECK line equals the draft's run; `dryrun_summary.json` equal as JSON
  (`offline_gate/dryrun.log`).
- 2026-11-06T09:49:01Z Commit `f60249949` (decision, dry-run log). 09:49:08Z annotated tag `n12-freeze-1` (tag object
  `8a7dc51a5`) on it. The next commit records the tag in spec §0.
- 2026-11-06T09:49Z Pre-launch checks of §9.5 S1: `pg ps` listed three instances not from N12 (two g6e.2xlarge
  pipelines, one r7i.2xlarge); `pg audit` 0 reaper-less. `results/next_n12/` was empty. Inputs uploaded and read back:
  `units.json` and M2's two ranks files 3 of 3 equal to the registry; M2's 16 exemplar files 16 of 16; `steps.json`
  byte-equal.
- 2026-11-06T09:53:02Z L1 `score-01` launched on `n12-freeze-1`, try 2 (try 1 at 09:49:56Z failed on
  `InsufficientInstanceCapacity`): `i-01be391d168b7c4a0`, g6e.2xlarge (one L40S), us-east-1d; hard kill
  `--budget-min 182`, reaper deadline 13:05:02Z. Watch every 120 s on `metrics.json`, never `job.log`.
- 2026-11-06T09:54:30Z G_SAME (torch 2.12.0+cu130, transformers 5.9.0), INPUTS (no mismatch), G_CORPUS (`2aca80ca…`)
  pass; each failing input failed (job started 09:54:12Z).
- 2026-11-06T09:57:11Z **K0 PASS, bit-identical**: the 10 carriers' B recomputed at T_14 equal M2's banked pre-role B
  (max |ΔB| 0.0, tolerance 1e-6); their 39 activations equal M2's vectors (p99 0.0, exact share 1.000). Failing input
  (M2's birth-role B of the same carriers): smallest |ΔB| 8.995e-04, fails. Prior for bit-identity was 0.9. T_14 G-REV
  `cb286dcd…`, G-CFG no differing key, G0 max ratio 0.00478 (u × 1.1: 0.0954–0.1049, fails; activation swap 0.572,
  reported). Download 14.61 GB at 302.9 MB/s; fixed cost 108.9 s.
- 2026-11-06T10:01:04Z T_14: **G-M2V pass, exact**: 5,470,976 activations of 76 (unit, role) pairs equal M2's vectors
  (p99 0, exact share 1.000); failing input (axis rolled) p99 7.262, fails. G-TOPK pass: 2,038 entries, p99 0.01412
  (tolerance 0.04427), failing input p99 1.172, fails. G-EX reported (cross-device): 921 entries, p99 0.02559 against
  0.03872 on |a_bank| ≥ 0.1, 5 entries above (the largest L29N38− 0.385); failing input p99 1.139. Forward 175.3 s for
  737 windows.
- 2026-11-06T10:04:39Z T_14 done. **G-ABL-ID pass**: 23 clean rows, max |clean − forward| 0.0 nats (tolerance 1e-3);
  failing input (another window's loss) smallest difference 40.54 nats, fails. **Gradient rate measured 0.3707 s per
  window** (86.0 s for 232 windows, batch 1), below the spec's 0.54 s center and 1.0 s high. Ablation 107.6 s for 451
  rows; forward and ablation 0.2367 s per row (the spec's 0.2156 center, 0.25 high); fixed cost recorded for the stop
  rule 138.9 s (108.9 measured + 30). Records written at T_14: 97 freeze, 58 test (not opened).
- 2026-11-06T10:06:36Z Projection at T_15 (the job's stop rule): 627 s elapsed, 4,957 s remaining, budget 10,080 s
  (stop at 0.9 × 168 min = 9,072 s). Nothing to park.
- 2026-11-06T10:11:22Z T_15 done: G-REV `373bad25…`, G-CFG, G0 (0.00531; u × 1.1 0.0972–0.1058 fails) pass; G-M2V exact
  (2,763,008 activations; failing input p99 6.927); G-EX gated, exact (1,285 entries; failing input p99 7.499); G-TOPK
  exact (2,937; failing input p99 1.099).
- 2026-11-06T10:26:04Z T_13: G-REV `db8c654b…`, G-CFG, G0 (0.00497; u × 1.1 0.0967–0.1041 fails) pass; G-M2V exact
  (8,035,840; failing input p99 8.670); G-TOPK pass (2,004 entries, p99 0.01381; failing input 1.212); G-EX reported
  over its cross-device tolerance (1,345 entries, p99 0.04222 against 0.03872), as M2's A3 records for T_13; G-ABL-ID
  pass (33 clean rows, 0.0 nats; failing input 2.90 nats). Gradient pass 207.7 s for 539 windows (0.385 s per window).
- 2026-11-06T10:28:50Z **I-ID PASS, exact**: the 98 pre-role units' 8,035,840 activations equal across the reversed
  second forward (exact share 1.000), 0 top-10 flips; failing input (M2's birth-role vectors at T_14) p99 3.381, fails.
- 2026-11-06T10:32:22Z **I-GRAD FAILED; the job stopped (STATUS exit=1 at 10:32:34Z).** Spearman of the two gradient
  passes 0.999642 (bar 0.999, passes), exact share 0.2129 of 7,419,392 entries, but **4 of 98 units' u_S changed**
  (the rule allows 0). Failing input (axis rolled) ρ 0.000401, fails. The batch-1 backward on the L40S is not
  bit-deterministic; the forward is. Prior: bit-identical 0.6, within the rule 0.95. **score-01 DOES NOT COUNT.**
  Not checkable from banked data: no gradient of this model was ever banked, the dry run's backward is exact on CPU,
  and no planted input tested a near-exact second pass. Which 4 units flipped and by how much is not recorded (the gate
  writes the count only). Cause banked in `diag/score-01/cause.md`; `job.log` copied once to `diag/score-01/`. No
  record of either half was opened; G-VAL was never computed. No relaunch without the head.
- 2026-11-06T10:34:28Z EC2 `shutting-down` (instance-initiated); `terminated` first seen 10:38:52Z. Uptime 0.659–0.691 h,
  $1.48–1.55 on g6e.2xlarge.
- 2026-11-06T10:45Z **Head's decision, amendment A1**: the gradient pass and its I-GRAD re-run with
  `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA starts, and sdpa on the
  math kernel, for that pass only; I-GRAD's rule unchanged; flip records; the u_S resolution reported; re-freeze as
  `n12-freeze-1a`; then score-02. A second executor took the card from the first one's record.
- 2026-11-06T10:50Z–11:05Z Sources for A1, torch 2.12.0: the `use_deterministic_algorithms` docstring (CPU wheel) and
  the source at tag `v2.12.0` (flash and memory-efficient backwards nondeterministic by default; math kernel
  composite, fp32 upcast of bf16 by default; cuBLAS workspace 8.125 MiB by default, 32 MiB with `:4096:8`; the
  deterministic-mode check of the variable present at `v2.5.0`, absent at `v2.12.0`). transformers 5.9 calls sdpa with
  no mask and `is_causal=True` on these windows, so score-01's backward was most likely flash's (not verified on the
  GPU). Spec §14.
- 2026-11-06T11:13Z **Memory measured on the CPU** (`offline_gate/a1_memory.json`, one-eighth width, scaled by 8):
  saved per layer in the graph 0.388 GB (default), 0.959 GB (math, fp32 upcast), 0.640 GB (math, bf16 reductions).
  Estimated peak for a window whose lowest needed layer is 0 (64 of 2,801 gradient windows, at T_14 and T_13): 28.7,
  **46.4** and 36.5 GB against the L40S's 48.3 GB. The fp32 upcast would very likely stop the job out of memory at
  T_14. **Executor's addition, stated in §14**: the math kernel runs with bf16 reductions
  (`allow_fp16_bf16_reduction_math_sdp(True)` inside `grad_mode`). On the CPU its gradient differs from the fused
  kernel's by a relative L2 of 0.010–0.012, against 0.009–0.011 for the fp32 upcast.
- 2026-11-06T11:15Z Projection A1 (`projection_a1.json`, score-01's measured 0.2367 s per row and 116.5 s fixed cost,
  gradient 0.65 s center and 1.1 s high, estimated): 1.83–2.42 GPU-h; hard kill 189 min; job budget 175 min.
- 2026-11-06T11:11Z–11:19Z Dry run on the A1 code: `N12_DRYRUN_OK`, 100 checks, 0 failed (6 new). The planted
  near-exact second pass (one entry moved by 1e6): Spearman 0.999995 over 9,984 entries, 1 unit's u_S changed (the one
  reading the entry), I-GRAD fails. `N12_OFFLINE_GATE.md` "Amendment A1".
- 2026-11-06T11:20:59Z–11:28:42Z Dry run on commit `1791c3cfa` (the A1 code, clean tree): `N12_DRYRUN_OK`, 100 checks,
  0 failed; CHECK lines equal to the run before the commit (`offline_gate/dryrun_a1.log`). Two values moved against
  the freeze-1 run with the gradient pass's kernel (bf16 tiny world): the noisy plant's Spearman 0.6960 → 0.6957 and
  the tiny job's freeze-half mean u_S 0.531 → 0.559.
- 2026-11-06T11:29:07Z Commit `8bde64594` (dry-run record); annotated tag `n12-freeze-1a` (tag object `936ce18ed`) on
  it. Its code equals `1791c3cfa` (`git diff` of `infra/` between them: the operations note only). Recorded in spec §0.
