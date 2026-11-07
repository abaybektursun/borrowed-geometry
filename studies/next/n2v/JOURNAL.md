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
- 2026-11-07T18:40Z (third J12 executor) The cause of score-01's G-CAUSAL failure, from the code: the 428 bitwise rows
  are exactly the changed rows at an even slot distance from their clean row (10 rows per unit window in batches of 4;
  zero 1, zero 3, fd 1, fd 3 always even; 4 x 107 = 428 at T_14; `diag/score-01/slot_count.json`). The fp32 loss read
  each row's logits in place (`.float()` is a no-op in fp32); 100,278 fp32 logits are 8 bytes past a multiple of 16, so
  position j of slot b starts 16-byte aligned when b * 2049 + j is even and 8 bytes off when odd, and the CUDA
  log-softmax sums a misaligned row in another order. In bf16 `.float()` copied the row, which is why N12 and K-A were
  bitwise. Not run on a GPU; poles 1 and 3 are the same rows as the even slot distances in this design, and the
  instance's slot control separates the two readings.
- 2026-11-07T18:47Z A1 (spec §14): `ce_pos` copies each row's logits before the loss; G-CAUSAL records per-row
  differences; report `slot_control` at the first point (predicted: logits and copy 0 at every slot, view 0 at slot 2
  and above 0 at slots 1 and 3); I-FWD and I-JVP record their largest difference. Pass rules unchanged. Dry run
  `N2V_DRYRUN_OK`, 83 checks, 0 failed (`offline_gate/dryrun_a1.log`); the planted early hook still stops the job and
  its record shows 126 of 288 rows over, largest 0.0812. Manifest `next_n2v_score-02.json`, projection unchanged
  (6.53-9.78 GPU-h, hard kill 763 min).
- 2026-11-07T18:48:14Z Freeze 1b tagged `n2v-freeze-1b` on `d0745eb81` (tag object `4accda02c`).
- 2026-11-07T18:49:33Z score-02 launched on `n2v-freeze-1b` (`i-0537218438154119c`, g6e.2xlarge, first try). Operations:
  `infra/aws_pg/operations/2026-11-07_next_n2v.md`.
- 2026-11-07T18:55Z score-02 at T_14 (elapsed 358.5 s): G_SAME, INPUTS, G_CORPUS, t14_G_REV, t14_G_CFG, K_A (40 of 40
  pairs exact, max abs diff 0.0) and t14_G_FP32 pass; T_14 download 230.4 s at 63.4 MB/s. The report `slot_control`
  (window 4441, fp32, vocabulary 100,278) landed as A1 predicted: the view's start offsets 0, 8, 0, 8 bytes mod 16; the
  logits 0.0 at every slot against slot 0; the copy's loss 0.0 at every slot; the row view's loss 0.0 at slot 2 and
  9.54e-7 nats (one fp32 step at a loss near 8-16) at slots 1 and 3. The alignment diagnosis holds on the instance; the
  pole-parity reading is out (no ablation in this control). Gates as landed: `banks/score-02/live/`.
