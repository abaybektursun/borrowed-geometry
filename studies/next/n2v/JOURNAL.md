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
