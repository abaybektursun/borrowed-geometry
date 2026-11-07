# N1 journal

One line per event, UTC. Spec: `studies/next/07_PICKS/N1_SPEC.md`. Offline gate: `studies/next/07_PICKS/N1_OFFLINE_GATE.md`.
Infrastructure and cost: `infra/aws_pg/operations/2026-11-06_next_n1.md`.

- 2026-11-06T19:25Z Head's decisions before freeze 1 applied (spec §0.6): K-B reported, not gated (no control pair for
  an L40S fp32 path against a CPU fp64 path); its values and its failing input's still recorded. The onset finding
  (93 of 153 births hold less of the rise in the dated bracket than in the two before; median ratio 0.84 of the
  threshold one checkpoint before birth) is the registered readout's basis and is stated in §8 row 10; the
  intermediate-checkpoint onset location (2.7–3.2 GPU-h) is not registered.
- 2026-11-06T19:22:29Z–19:23:12Z Dry run on the changed code (`$SP/bio2/n1_dry_f1`): `N1_DRYRUN_OK`, 44 checks, 0
  failed; three CHECK lines differ from the draft's run, all from the K-B change (`N1_OFFLINE_GATE.md`, "Freeze 1").
- 2026-11-06T19:25Z–20:00Z (recorded 2026-11-07 by the second executor; the first was cut off by an account limit at
  about 19:28Z and wrote no line for it) Freeze 1 tagged `n1-freeze-1` on `80551b893`. `weights-01` launched
  (`i-00a7070e189540cd3`, r7i.2xlarge, 19:26:08Z). The job ran 19:28:21Z–19:59:16Z (1,855 s): G_SAME, INPUTS, G_REV and
  G_SHAPE at t00–t15, PC at t02–t15 (planted share 1.0 on both sides at every bracket, size-0 share 0.038–0.061), I_ID:
  all pass, every failing input failed; K-B reported at t05–t15, largest max_rel 1.49e-7 (t15, 352,464 columns); stats.npz
  and both record files written. Then the raw-examples writer stopped with `KeyError: 'examples'`
  (`studies/next/n1/diag/weights-01/job.log` line 227); STATUS `exit=1`; `complete` false.
- 2026-11-07T15:15Z weights-01 DOES NOT COUNT: the job did not reach its end, and `n1 freeze` refuses a bank whose
  `metrics.json` has `complete` false (`m2.gates_ok`). Its records are complete up to the examples but were not opened.
  Cause: the job read the example births from `units.json`, which has only `units` and `n`; the dry run's planted
  `units.json` had an `examples` key. Diagnostics copied once to `studies/next/n1/diag/weights-01/`.
- 2026-11-07T15:20Z A1 (spec §14): the writer reads `n1.EXAMPLES` through the registry (N12's ten example births per
  half). The plant (the tiny `units.json` with the real keys only) stops the frozen job with the same KeyError; on the
  fixed code `N1_DRYRUN_OK`, 46 checks, 0 failed. No rule changed.
