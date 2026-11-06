# N6 journal

One line per event, UTC. Spec: `studies/next/07_PICKS/N6_SPEC.md`. Offline gate: `studies/next/07_PICKS/N6_OFFLINE_GATE.md`.
Infrastructure and cost: `infra/aws_pg/operations/2026-11-06_next_n6_edit.md`.

- 2026-11-06T15:10Z The head's review: the four design calls accepted as written (the sign-restricted functional edit that
  equals E1's zero replacement at κ = 1; the fp32 forward throughout; the two-stage pairing with L1 banking the column
  norms and energies; the weak ceiling, stated). Nothing in the draft changes. L1 authorized as §9.5 writes it.
- 2026-11-06T15:11Z–15:13Z Dry run rerun on `743d22324`: `N6_DRYRUN_OK`, 78 checks, 0 failed, 1 min 41 s; every CHECK
  line equal to the draft's run and `dryrun_summary.json` equal (`offline_gate/dryrun_freeze1.log`). `gate_sides.py`:
  `GATE_SIDES_OK`, output equal to the committed `gate_sides.json`.
- 2026-11-06T15:13:49Z Annotated tag `n6-freeze-1` (tag object `9f9c3b040`) on `743d22324`. Commit `e05b11ccc` records it
  in spec §0 and adds the rerun log; `git diff n6-freeze-1 HEAD -- infra/` is empty.
- 2026-11-06T15:11Z–15:14Z Pre-launch checks of §9.1: `pg ps` lists two instances not from N6 (g6e.2xlarge `pipeline`,
  g6e.4xlarge `bytegraft_round1`); `pg audit` 0 reaper-less. `results/next_n6/` held no object version and no delete
  marker. Inputs uploaded 15:14:17Z–15:14:20Z and downloaded back: `pairs.json` `adeca764…` and `e1_known.json`
  `79da230c…` equal to `n6_edit.INPUT_SHA["L1"]` before and after (2 of 2); `L1-01/steps.json` byte-equal to
  `infra/aws_pg/steps/next_n6_L1.json` (job stop rule `--budget-min 47`).
- 2026-11-06T15:18:53Z L1 `L1-01` launched on `n6-freeze-1`, try 2 (try 1 at 15:14:50Z failed on `VcpuLimitExceeded`):
  `i-075cff985f3d39f3e`, g6e.2xlarge (one L40S), us-east-1a; hard kill `--budget-min 53`, reaper deadline 16:21:53Z.
  Watch every 120 s on `metrics.json`, `pipeline_status.json` and `STATUS`, never `job.log`.
- 2026-11-06T15:26:27Z G_SAME (torch 2.12.0+cu130, transformers 5.9.0, NVIDIA L40S) and G_REV (`373bad25…`) pass. **K1
  PASS**: job_fall 0.6742177606 against E1's 0.6742178218 (difference 6.1e-8); the 12 activations before and after
  equal E1's banked values (max difference 0.0). Failing input (the cross arm −0.0023431) fails. **K2 PASS, equal to
  the last digit**: 2.675372037760417; failing input (T_14's 2.714762) fails. Download 14.61 GB at 58.0 MB/s.
- 2026-11-06T15:29:08Z **G-POLE FAILED; the job stopped (STATUS exit=1 at 15:29:25Z).** Worst pole L08N3846+ 0.01506
  of its largest banked activation, tolerance 0.01; 6 of 197 poles above it. The values fall in two groups: 156 poles at
  ≤ 1e-6 (g and u equal to the bank's), 41 at 1e-4 to 0.015 (bf16 level). Failing input (neuron n + 1) smallest 0.923,
  fails. K2 on full harvest-shaped windows is exact; G-POLE forwards right-padded prefixes cut at each exemplar
  (`reuse_ablate.readout`); the likely cause is that these shapes select GPU kernels that round bf16 differently
  (hypothesis; g, u and a per exemplar are not recorded). The 1e-2 tolerance assumed bit-identity. **L1-01 DOES NOT
  COUNT.** Not checkable from banked data: the offline pass side was bank against bank (0.0 by construction), and the
  banked prefix-path known numbers (E1, E4) report a median. Nothing after G-POLE ran: no norm, energy, fp32 number or
  edit. Cause in `diag/L1-01/cause.md`; `job.log` copied once to `diag/L1-01/`. No relaunch without the head.
- 2026-11-06T15:29:36Z EC2 `shutting-down` (instance-initiated). Uptime 0.176–0.179 h, $0.39–0.40 on g6e.2xlarge.
- 2026-11-06T15:35:31Z EC2 `terminated`. `pg ps` 15:35:37Z: 2 running, none from N6; `pg audit` 0 reaper-less.
- 2026-11-06T15:40Z The head's decision on L1-01 (second executor from here): amendment A1, G-POLE's tolerance 0.05 on the
  same statistic (3.3 times room over L1-01's worst pass-side value 0.01506, 18 times below the failing input's 0.9234; the bar
  set after seeing one run's pass side, said so); the job records g, u and a per pole and exemplar beside the bank's a
  (`g_pole.npz`) and the peak GPU memory per phase; the stage-2 file is `pairs_L2.json`; the rule for gates that compare two
  computation paths goes into `N6_OFFLINE_GATE.md` §6; then freeze 1a and L1-02. L2 only on the head's word.
- 2026-11-06T15:41Z–15:47Z A1 written: `n6_edit.POLE_TOL` 5e-2; `g_pole.npz` and `measured.peak_mem_gib` (nine phases) in the
  job; five dry-run checks added. All 197 L1-01 values copied to `diag/L1-01/A1_g_pole_197.tsv` (111 exactly 0, 45 in (0, 1e-6],
  1 in (1e-4, 1e-3], 15 in (1e-3, 5e-3], 19 in (5e-3, 1e-2], 6 in (1e-2, 0.0151], none above 0.05). Dry run 15:44:51Z–15:46:39Z:
  `N6_DRYRUN_OK`, 83 checks, 0 failed; the 78 earlier CHECK lines equal to freeze 1's apart from the tolerance printed in
  G_POLE's 0.7 × a line; planted G-POLE 0.030000 passes, 0.060000 stops the job (`offline_gate/dryrun_freeze1a.log`).
  `gate_sides.py`: `GATE_SIDES_OK`, `gate_sides.json` differs from freeze 1's only in G_POLE's `tol` (0.05). Spec §4, §9.4,
  §9.5, §14; offline gate §2, §3, §6. The amendment also names K3, G-ZN and G-CACHE as gates that compare two paths without a
  control pair (unchanged by A1; L1-02 is G-ZN's and G-CACHE's first GPU measurement).
- 2026-11-06T15:48:33Z Annotated tag `n6-freeze-1a` (tag object `ba2674cc5`) on `e5c5f21f2`. Recorded in spec §0.
- 2026-11-06T15:48Z Pre-launch checks: `pg ps` 2 running, none from N6 (`i-024d55ad5aef03233` g6e.2xlarge pipeline,
  `i-02e60cfd0669e2669` g6e.4xlarge bytegraft_round1); `pg audit` 7 reapers, 5 orphans, 0 reaper-less.
  `results/next_n6/L1-02/` held no object version and no delete marker. The L1 inputs on S3 re-downloaded: sha256 equal to
  `INPUT_SHA["L1"]` (2 of 2). `L1-02/steps.json` uploaded 15:48:54Z and downloaded back, byte-equal to `next_n6_L1.json`.
