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
