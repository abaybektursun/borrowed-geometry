# J8 rerun b2 on the AWS lane, 2026-11-05: no instance (g6e.2xlarge capacity)

The rerun of runs 4 and 5 of `infra.aws_pg.jobs.next_pilot0_loss` was meant to run `batch_100000/` at 512 rows and
the 32 known-number rows of `batch_60001/`. It did not launch. All nine attempts, 18:38–19:13Z, ended in
`RuntimeError: none of ['g6e.2xlarge'] launchable in any AZ ... last=('g6e.2xlarge', 'InsufficientInstanceCapacity')`.
Cost 0 GPU-hours. The science record is `studies/next/pilot0/GPU_CHECK2.md`, section "Rerun b2".

Worktree `interp_research-clean-neurons`, branch `clean-neurons`, HEAD `841432df7`. Command, from the worktree root:

```
./infra/aws_pg/pg run infra.aws_pg.jobs.next_pilot0_loss --args " --runs 4,5" --no-weights --type g6e.2xlarge \
    --s3-prefix results/next_pilot0/2026-11-05_b2 --budget-min 40 --detach --json
```

Only g6e.2xlarge was tried, as the brief allowed. Attempt 1 ran by hand. Attempts 2–9 were run by a script,
180 s after the previous attempt ended (`$SP/j8/b2/retry_launch.sh`, log `$SP/j8/b2/launch_attempts.log`; `$SP` is
this session's scratchpad). Each `pg run` tries the five configured subnets in order and then an EC2-chosen AZ. The
error names only the last code.

| attempt | start (UTC) | end (UTC) | rc |
|---|---|---|---|
| 1 | 18:38:23 | 18:39:32 | 1 |
| 2 | 18:42:49 | 18:44:06 | 1 |
| 3 | 18:47:06 | 18:48:14 | 1 |
| 4 | 18:51:14 | 18:52:26 | 1 |
| 5 | 18:55:26 | 18:56:27 | 1 |
| 6 | 18:59:27 | 19:00:44 | 1 |
| 7 | 19:03:44 | 19:04:49 | 1 |
| 8 | 19:07:49 | 19:09:02 | 1 |
| 9 | 19:12:02 | 19:13:08 | 1 |

## State afterwards (19:13:15Z)

- `describe-instances` with tag `s3prefix=results/next_pilot0/2026-11-05_b2`: no instance.
- Registry: no record names the prefix. No reaper was armed, because `_arm_deadline` runs only after a launch.
- `pg ps`: two g6e.2xlarge `pipeline` instances from other work, `i-0bcf8476da3757298` and `i-01ca98670df35bb1c`.
  At 18:37:12Z a third was running, `i-012b11b08014eaac0`. None is this run's. Untouched.
- `pg audit`: `2 running, 2 reapers, 0 orphans, 0 reaper-less`. Clean.
- `s3://pg-lineage-769063704696/results/next_pilot0/2026-11-05_b2/` holds only the five inputs uploaded at
  18:38:01–07Z: `loss_check.py` and `batch_100000/` and `batch_60001/` (`tokens.npy`, `meta.json`). No STATUS and no
  `out/`.

## Unusual

1. The error was capacity, not quota. Two or three of our own g6e.2xlarge instances were running throughout,
   8–12 vCPU of the 32-vCPU G quota. That quota would have returned `VcpuLimitExceeded`, which was not the last
   code.
2. Every attempt uploaded a code tarball before `run_instances` was called (`package_code` runs first): nine objects
   of 41,392,048 B under `code/`, 18:38:28Z to 19:12:07Z. Each has a different hash, although the worktree did not
   change between attempts. The cause was not checked. Timestamps in the tar or gzip headers would explain it.
   No instance used them. They stay, because the bucket denies deletes.
