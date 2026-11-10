# Two bytegraft jobs died at boot on the dpkg lock, 2026-11-09

Scope: infrastructure only (CLAUDE.md Process 6). Times are UTC on 2026-11-10 (the evening of 2026-11-09, local).

## What happened

| prefix | job, instance | launched, STATUS | where it stopped |
|---|---|---|---|
| `results/bytegraft/smoke/rehearsal_2/r2_1` | `bytegraft_round2`, g6e.4xlarge `i-06d8ea87ff0bc411f` | 04:06:05Z, `exit=1` at 04:22:58Z | `bytegraft_venv.ensure` (`infra/pg/bytegraft_venv.py:34`) stopped `unattended-upgrades`, `apt-daily` and `apt-daily-upgrade`, then ran `apt-get install -o DPkg::Lock::Timeout=600 python3.12-dev`. `job.log` holds 600 lines "Could not get lock /var/lib/dpkg/lock-frontend. It is held by process 4062 (unattended-upgr)", then exit 100. |
| `results/bytegraft/explore/matched_1m_1` | `bytegraft_editor` at `3a18fefc5406`, g6e.4xlarge `i-08d95d48d875ed398` | 04:11:07Z, `exit=1` at 04:16:56Z | `ensure` installed `python3.12-dev` without waiting. Then `ensure_bwrap` (`infra/aws_pg/jobs/bytegraft_sandbox.py:130`) ran `apt-get install -y -q bubblewrap` with no lock timeout: "It is held by process 4257 (unattended-upgr)", exit 100. |

Launch times come from EC2, STATUS times from the S3 object, lock lines from each prefix's `job.log`. This happened once
before: smoke build 10's first attempt (`smoke/season_build/10/1`) waited out a 180 s timeout on the same lock
(`studies/bytegraft/JOURNAL.md`, 2026-11-09).

## Cause

On a fresh instance, Ubuntu's daily apt timers start `unattended-upgrade`, which holds the dpkg lock while it installs
updates. matched_1m_1's apt reported 261 upgradable packages ("261 not upgraded"). Stopping the service units does not free the lock.
`apt-daily-upgrade.service` has `KillMode=process`, so a stop ends its shell but leaves the running
`unattended-upgrade` alive (r2_1). The timers were left running, so the daily units could start a new
`unattended-upgrade` after the first install (matched_1m_1). The log does not show which unit started pid 4257.

## Fix

`infra/pg/bytegraft_venv.py` `apt_install(*packages)` now carries every apt call of the bytegraft jobs: `ensure`
(`python3.12-dev`), `bytegraft_sandbox.ensure_bwrap` (`bubblewrap`) and `bytegraft_bake`'s headers step. It does the
following, in order:
1. `systemctl stop` on `apt-daily.timer`, `apt-daily-upgrade.timer`, `apt-daily.service`, `apt-daily-upgrade.service` and
   `unattended-upgrades.service`. A unit that is not loaded is not an error; any other failure raises.
2. `pkill --signal TERM -f /usr/bin/unattended-upgrade`. On SIGTERM, `unattended-upgrade` stops after the package it is
   on, before the next dpkg run.
3. A wait of up to 1,800 s until no process holds `/var/lib/dpkg/lock-frontend`, `/var/lib/dpkg/lock` or
   `/var/lib/apt/lists/lock`. It tests each lock with a non-blocking fcntl write lock, the lock type apt and dpkg use.
   If a lock is still held after the wait, the job raises with the lock names and the apt and dpkg processes. The log
   line `[apt] locks free after N s` records the actual wait.
4. `dpkg --configure -a`, the standard repair if an upgrade was cut off between unpack and configure. It does nothing
   when no package is pending.
5. `apt-get update -q`, then `apt-get install -y -q <packages>`, with `DEBIAN_FRONTEND=noninteractive`. Any failure
   raises.

`infra/aws_pg/run_job.sh` is unchanged, because other studies share it.

## Cost

Launch to STATUS: r2_1 16.9 min, matched_1m_1 5.8 min, 0.38 instance-hours in total. At the g6e.4xlarge rate behind the
figures in `2026-11-09_gpu_smoke_1.md` (about $3.00/h), that is about $0.85 and $0.29.

## Not yet seen on an instance

Not yet seen on an instance: that SIGTERM ends a running `unattended-upgrade` within the wait, the length of the wait,
and that nothing takes the lock between the wait and the install. The next bytegraft launch's `job.log` will show these.
Stopping `unattended-upgrades.service` can itself block while a running `unattended-upgrade` finishes: its stop
handler signals the upgrade and waits up to 25 min. So the worst case before the job fails is about 55 min.
The lock test and the wait-or-fail branch were tested on the laptop with temporary lock files.
