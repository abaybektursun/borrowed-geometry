# The reconcile agent and bytegraft jobs, 2026-11-09

**What the agent is.** A launchd agent, `com.pglineage.reconcile`. The installed plist,
`~/Library/LaunchAgents/com.pglineage.reconcile.plist` (modified Sep 4 16:54 local), runs
`/bin/bash /Users/abaybektursun/projects/interp_research/infra/aws_pg/reconcile_tick.sh` (the main worktree) every 600 s, with
`RunAtLoad` true. It sets no `PG_RECONCILE_AUTONOMOUS`, so the script's default of 1 holds. The repo's copy of the plist names the
`interp_research-w15` worktree instead, so the installed file and the repo's file differ. Each tick runs `pg reconcile` over
`registry/active/`. When a registered job is terminal (rc 2 for COMPLETE, rc 1 for FAILED or STALLED), the tick starts one headless
`claude -p ... --dangerously-skip-permissions`, with no `--model` flag. That agent syncs the job's whole `out/` to
`.pg_pulls/<prefix>/` in the main worktree, appends a line to `.pg_failures.log`, and runs `pg ack <prefix>`. The main worktree's
`.pg_reconcile.log` holds 990 "spawning headless claude handler" lines.

**Loaded, though the skill says otherwise.** The `aws-pg` skill (`.claude/skills/aws-pg/SKILL.md:108-112`) says the agent is
"unloaded since 2026-09-04". On 2026-11-09, `launchctl list` shows `-	0	com.pglineage.reconcile`: loaded and idle, last exit 0. A plist
in `~/Library/LaunchAgents` is loaded again at login, which is the likely cause. Other sessions use it: `.pg_failures.log` has their
COMPLETE lines from 2026-11-08 (`next_n2v/score-02`, `next_n13/s4armsB2-02`, `next_n13/s4armsB1-02`, `next_n6/L2a-01`). So it stays
loaded and untouched.

**What it did to smoke build 8** (`results/bytegraft/smoke/season_build/8/1`, `exit=0` at 09:12:58Z):

| time (UTC) | event |
|---|---|
| 09:18:15 | `reconcile rc=2`; headless handler started |
| 09:18:50 | COMPLETE line appended to `.pg_failures.log`; 2 files synced to `.pg_pulls/results/bytegraft/smoke/season_build/8/1/` (`dmon.log` 145 bytes, `metrics.json` 1,371 bytes; 8 KB on disk); `pg ack` |
| 09:19:14 | handler done |

**What it pulled before.** Measured with `du -sh` and `ls -l` on 2026-11-09:

| path | size | files |
|---|---|---|
| `.pg_pulls/` | 26 GB | |
| `.pg_pulls/results/bytegraft/` | 5.5 GB | 180 |
| `look2/1/twin/` | 5.5 GB, nearly all of it `f_def.safetensors`, 5,875,678,200 bytes, pulled at the COMPLETE line of 2026-11-08T02:05:00Z | |
| `smoke/` (deps, env, ids, look, minibank, profile, rate, sandbox, season_build, t3) | 2.9 MB | |
| `bake/` | 32 KB | |
| `lease/` | 4 KB | |

Nothing under `.pg_pulls` was deleted.

**The decision for bytegraft jobs.** For a bytegraft job the agent breaks three standing rules:
- the laptop is a control plane and does not download a round job's output, which is tens of GB;
- no more than two agents run on the laptop at once;
- no agent runs on an unnamed model.

So a bytegraft launch leaves the registry at launch. `infra/aws_pg/bg_launch.sh` reads `--s3-prefix` from its arguments and stops
with exit 2 before launching if it is absent. After the `"instance_id"` line it runs `./infra/aws_pg/pg ack <prefix>`; if the ack
fails it exits 3 and says to ack by hand. The session's operations agent watches the job through `STATUS` and `metrics.json`.

**What the ack removes, and what reads it.** `pg.py` `ack` (line 657) deletes one object, `registry/active/<prefix with / as __>.json`.
- `pg reconcile` lists that object.
- `pg watchdog` reads it for `launched_utc` and the instance id. Without the file, a job with no instance found and no STATUS reads
  STALLED instead of LAUNCHING during its first 12 minutes.
- Nothing on the instance reads it, and neither does the renewal: `run_job.sh` and `pg_alive.sh` never name the registry, and the
  reaper schedule `pg-reap-<id>` is set at launch and renewed by `run_job.sh`.
- `pg watch` takes the prefix and the instance id as arguments.

**Launches that skip `bg_launch.sh`.** No script in `studies/bytegraft/scripts/` calls `pg run` directly. `launch_reader.sh` runs on
the laptop and starts no instance. The item-set build command in `studies/bytegraft/PREREG_1.md:31` and `studies/bytegraft/HANDOFF.md:217`
calls `pg run` directly, as did the scratch launch of smoke build 8. Such a launch stays registered until someone runs
`./infra/aws_pg/pg ack <prefix>` by hand.

**For the owner.** The `aws-pg` skill says the agent is unloaded since 2026-09-04, but `launchctl list` shows it loaded.
