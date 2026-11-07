# N2V journal

One line per event, UTC. Spec: `studies/next/07_PICKS/N2V_SPEC.md`. Offline gate: `studies/next/07_PICKS/N2V_OFFLINE_GATE.md`.
State and launch commands: `studies/next/n2v/STATE.md`.

- 2026-11-06T19:25Z Head's decisions before freeze 1 (spec §0.6): forward-mode differentiation in fp32; parts core and
  the 10 % finite difference; the own-loss readout if it rides on the same rows; the 0.999-ceiling inspection as
  written; K-A at 1e-6, bitwise expected; G-ROOM as written. The first J12 executor started applying them (an uncommitted
  dry-run check for `--parts core,fd`, `projection_core_fd.json`) and was cut off by an account limit at about 19:28Z.
- 2026-11-07T15:30Z Applied by the second executor. The own readout does not ride on the core and fd rows: ΔL_own and
  ΔL_fd_own do (written per pair, no label), but its prediction pred_jvp_own exists only from the forward-mode rows, and
  N12 banked no own-loss gradient. G-VAL own and window_jvp read NOT_RUN. Steps file `--parts core,fd --budget-min 360`;
  projection 3.90–5.10 GPU-h, hard kill 398 min. Dry run `N2V_DRYRUN_OK`, 75 checks, 0 failed (three new checks).
- 2026-11-07T15:30:31Z Freeze 1 tagged `n2v-freeze-1` on `f977f93a3` (tag object `76840b83d`). Inputs uploaded to
  `results/next_n2v/inputs/` and read back, 3 of 3 sha256 equal to the registry. Not launched: the GPU quota is held by
  N13's S4; the head gives the word. The launch commands are in `STATE.md`.
- 2026-11-07T16:06Z The coordinator's decision (spec §0.6 item 8): add the forward-mode part so the own readout has its
  prediction; the full 6.53–9.78 GPU-h approved; launch now under the capacity rule. Manifest `--parts core,fd,jvp
  --budget-min 700`, hard kill 763 min. Dry run `N2V_DRYRUN_OK`, 76 checks, 0 failed (one new: the manifest's parts and
  budget).
- 2026-11-07T16:06:06Z Freeze 1a tagged `n2v-freeze-1a` on `cd628c8a8` (tag object `baa19e63f`).
- 2026-11-07T16:06:49Z score-01 launched on `n2v-freeze-1a` (`i-03754787362f997e8`, g6e.2xlarge, first try). Operations: `infra/aws_pg/operations/2026-11-07_next_n2v.md`.
- 2026-11-07T16:44:52Z score-01 stopped at `t14_G_CAUSAL` (STATUS `exit=1`, job elapsed 2,148.9 s). 428 of 963 changed
  rows (zero, fd, probe) equal their unit window's clean row bitwise before i0; 535 differ somewhere before i0. The
  failing input failed as registered: 2 zero rows equal through i0. Passed before it: G_SAME, INPUTS, G_CORPUS,
  t14_G_REV, t14_G_CFG, K_A (40 of 40 pairs exact), t14_G_FP32. Forward mode was not reached. No freeze or test record
  was written. G-CAUSAL is a stop gate (spec §3.2, §6), so score-01 does not count and nothing is unblinded. The job
  records only the count, not which rows differ or by how much, so the cause is not identified. The next attempt is the
  coordinator's decision. Diagnostics: `studies/next/n2v/diag/score-01/`.
