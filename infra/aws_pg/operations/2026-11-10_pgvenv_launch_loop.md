# Three bytegraft launches retried a missing interpreter for one to two hours, 2026-11-10

Scope: infrastructure only (CLAUDE.md Process 6). No instance was started by the failed attempts and nothing was billed. The cost is
wall time: the three jobs started one to two hours late.

**What failed.** `infra/aws_pg/pg` line 5 runs `exec "$DIR/.pgvenv/bin/python" -m infra.aws_pg.pg "$@"`, with `$DIR` the worktree's
root. `.pgvenv` is an untracked link (`.pgvenv -> ../interp_research/.pgvenv`), so a worktree made by `git worktree add` does not have
it. Each launch log held one line:

    ./infra/aws_pg/pg: line 5: /Users/abaybektursun/projects/interp_research-bytegraft-launch3/.pgvenv/bin/python: No such file or directory

**Why it was not seen.** `infra/aws_pg/bg_launch.sh` retries `pg run` until its output holds `"instance_id"`, `tries` × `gap` seconds,
whatever the error: `launch_editor.sh` passes 60 × 120 s, `launch_gpu_smoke.sh` 180 × 120 s, and `o_transfer_5` was launched by hand with
180 × 120 s. It prints `try <i>: <the log's last line>` after each failure, but `explore_pre_3`'s launch command (still in the laptop's
process list) piped that output through `tail -2`, which prints only when the launcher ends; the relaunch commands do the same. The launcher was built for quota and capacity errors, so it retried an error that no retry can
fix, and no one read the log after the first attempt.

**The three launches** (start: the worktree's creation time; end: the last write of its first launch log; both read on the laptop):

| job | worktree, checkout | start (UTC) | end (UTC) |
|---|---|---|---|
| `explore/explore_pre_3` | `interp_research-bytegraft-launch3`, `2dd69de84` | 10:40:23 | 12:38 (all 60 tries used) |
| `o_transfer/o_transfer_5` | `interp_research-bytegraft-launch4`, `2dd69de84` | 10:48:12 | 12:50 |
| `gpu_smoke/7` | `interp_research-bytegraft-launch5`, `f8ed272b6` | 11:43:11 | 12:49 |

**The fix, 12:51Z.** The link was added in all three worktrees, and the three jobs were relaunched from
`interp_research-bytegraft-launch` at `f8ed272b6`: `explore_pre_3` on g6e.2xlarge `i-0db2d73a332667bfa` (up 12:52:19Z), `gpu_smoke/7` on
g6e.2xlarge `i-0b2690e0f8476e48a` (up 12:53:18Z, STATUS `exit=0` by 13:07Z). `o_transfer_5` asks for g6e.4xlarge and was still retrying on
`VcpuLimitExceeded` at 13:07Z (`2026-11-10_g_quota.md`). `explore_pre_3` thus runs at `f8ed272b6`, not at `2dd69de84`; its `out/args.json`
reads `PG_GIT_SHA` f8ed272b6231 and goal text v6.

**Lesson** (also `studies/bytegraft/HANDOFF.md` §8): a new launch worktree needs the `.pgvenv` link, and a launch log is read after its
first attempt. Not changed here, for the owner: `pg` could stop with a plain message when `.pgvenv` is missing, and `bg_launch.sh` could
retry only on `VcpuLimitExceeded` and no-capacity errors and stop on any other.
