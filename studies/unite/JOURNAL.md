# UNITE journal

One entry per milestone: date, what changed, why, what is open. Never backfilled. Infrastructure incidents go in `infra/aws_pg/operations/`, not here.

## 2026-10-31, before the first launch

Offline gate green: `python -m infra.aws_pg.jobs.unite_dryrun --out <scratch>` printed `UNITE_DRYRUN_OK` for rules, arm1 and arm2. `build_items.py` printed the queue's counts. Items are `results/unite/inputs/7076e7e5407b/`.

Identity: the builder found 4 real pairs on 2 poles, under the rule's 20. The same context forwarded twice decides, as the queue's rule states.

Queue change from the user before any Arm 1 data: J3 dropped. See `PREREG.md` §0.
