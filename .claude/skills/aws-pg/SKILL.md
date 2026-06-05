---
name: aws-pg
description: >-
  Operate the PaliGemma-lineage AWS research infrastructure — the `pg` launcher that runs
  ephemeral single-GPU jobs on EC2 with S3-synced weights, versioned durable results, and
  self-terminating instances (zero idle cost). Use when launching/monitoring/killing GPU jobs
  on AWS for this project; when anything references the `pg` CLI, the `pg-lineage-769063704696`
  S3 bucket, the `pg-env` AMI, or the `infra/aws_pg/` code; when rebuilding the env AMI or
  re-seeding weights; or when continuing the lineage-journal queue on AWS (Q2/Q4/W2/Q5/10B-seed).
---

# aws-pg — ephemeral single-GPU research jobs on AWS

A stateless launcher (`infra/aws_pg/`) that reproduces the Modal pattern (persistent cache +
ephemeral GPU + fanout) on raw EC2 with the least possible machinery. One `pg run` = one
ephemeral GPU instance that boots a pre-baked env, syncs weights from S3, runs ONE job, writes
results to S3, and self-terminates. Nothing runs between jobs → ~$0 idle.

## Hard constraints (non-negotiable)
- **AWS profile `fuelos` ONLY.** It has NO default region, so `--region us-east-1` is ALWAYS
  explicit (the launcher hardcodes both — an omission must fail loud, not hit the wrong account).
- **Fail-loud:** no try/except swallowing in science code; crashes trace to the S3 log. The only
  guarded spots are system boundaries (S3 upload during teardown, capacity-AZ fallback).
- Never run experiments on the laptop (control plane only). Latest stable libs. Simplicity first.

## Architecture (3 storage planes + ephemeral compute + stateless launcher)
| Plane | Where | Notes |
|---|---|---|
| **env** | custom AMI `pg-env` | py3.12 venv at `/opt/pg/venv` + pinned stack. Rebuild only on a dep change. |
| **weights** | S3 `s3://pg-lineage-769063704696/weights/hf/` | 3B model set, HF-cache layout. `run_job.sh` does `aws s3 sync` → local disk at launch (network-speed, no EBS lazy-load, AZ-agnostic). |
| **results/logs** | S3 bucket (versioned + deny-delete) | committed bytes durable forever; permanent version-delete is denied. |
| **compute** | on-demand EC2, self-terminating | `shutdown -h now` + `InstanceInitiatedShutdownBehavior=terminate` (fast path) **plus** an AWS-side EventBridge one-shot deadline reaper (the real R2 guarantee — kills a wedged box independent of the OS/laptop). |

State lives entirely in EC2 tags + S3; the launcher holds none and can be closed the instant
`run` returns.

## Concrete resources (us-east-1, account 769063704696)
- **Bucket:** `pg-lineage-769063704696` — Versioning ON, deny-delete bucket policy
  (`s3:DeleteObjectVersion`/`DeleteBucket`/`PutBucketVersioning` denied; break-glass = remove the
  policy), public access blocked.
- **Env AMI:** see `AMI_ID` in `config.py` (currently `ami-0cee78ee4b1c24614` = `pg-env-v1`).
  Root device `/dev/sda1` is only **30GB** → launcher resizes root to `ROOT_GB` (200GB) at launch
  (Ubuntu growpart auto-expands).
- **Weights S3:** `WEIGHTS_S3_URI`. Seeded: paligemma2-3b-pt-224, -3b-mix-224, gemma-2-2b,
  siglip-so400m-patch14-224. **NOT yet seeded:** paligemma2-10b-pt-224, gemma-2-9b (needed for the
  10B-seed job; seed before running it).
- **IAM:** instance profile `pg-instance-profile` (role `pg-instance-role`: S3 r/w to the bucket +
  CloudWatch Logs + `ssm:GetParameter` on `/pg-lineage/hf-token`); `pg-scheduler-role`
  (EventBridge → `ec2:TerminateInstances`, conditioned to `app=pg-lineage` tag only).
- **Secret:** HF token in SSM SecureString `/pg-lineage/hf-token` (used only at bake/seed time).
- **Network:** default VPC, SG `sg-0ff9d83db750a5a32`, default subnets in all 6 AZs (launcher
  tries `SUBNETS` in order, falling through on `InsufficientInstanceCapacity`).
- **Reaper:** per-instance EventBridge schedule `pg-reap-<id>`, `at(deadline)` →
  `arn:aws:scheduler:::aws-sdk:ec2:terminateInstances`, `ActionAfterCompletion=DELETE`,
  deadline = budget + 10 min. Self-deletes after firing; lingering ones for already-terminated
  instances are harmless.

## Using it (from the worktree; `pg` wrapper runs the launcher via its `.pgvenv`)
```bash
# Default: launch one job + WATCH until STATUS appears or any anomaly fires (exit codes below).
# Exit code propagates → run_in_background's completion notification fires on errors ASAP.
./infra/aws_pg/pg run <module> [--args "..."] [--budget-min N] [--type g6e.8xlarge,p5.4xlarge] \
                                [--no-weights] [--s3-prefix results/<name>] [--json] [--detach]
# --type   ONE type or a comma-LIST of fallbacks in preference order (default: config
#          INSTANCE_TYPES = g6e.8xlarge,p5.4xlarge). The launcher tries each type × every AZ and
#          takes the FIRST with capacity — capacity/quota/unsupported attempts are skipped
#          INSTANTLY, never waited on. Fallbacks should be same-VRAM-class (it never silently
#          drops to a smaller GPU). For ≥80GB jobs: --type p5.4xlarge,p4de.24xlarge.
# --json   one-line JSON {instance_id, type (the one that launched), tried, s3_prefix, ...}
# --detach opt OUT of watching (return after launch; instance still self-terminates via reaper)

# Watch a previously-launched instance (e.g. after laptop reboot). --instance is OPTIONAL:
# omitted, the launcher resolves the instance from `tag:s3prefix=<prefix>` (laptop-resumable).
./infra/aws_pg/pg watch results/<name>
./infra/aws_pg/pg watch results/<name> --instance i-xxx --deadline-utc 2026-05-30T06:02:20Z

./infra/aws_pg/pg audit              # diff running instances vs reaper schedules
                                     #   surfaces (a) orphan reapers (schedule for terminated instance)
                                     #   and (b) REAPER-LESS instances (DANGER — `pg kill` them)

# Watch exit codes (also shown in `pg run --help` / `pg watch --help` epilog):
#   0  STATUS marker present — read it for the job's exit code
#   2  instance terminated WITHOUT STATUS (died before run_job.sh trap, prints last 4KB of job.log)
#   3  instance stopped/stopping (shutdown-behavior should be terminate)
#   4  reaper deadline + 5min grace passed without STATUS
#   5  instance not found (typo, wrong region)
#   1  uncaught Python exception

./infra/aws_pg/pg map  <module> --over '["--seed 0","--seed 1"]'   # fanout N concurrent + watch last
./infra/aws_pg/pg ps                 # what's running + uptime (empty => $0 GPU spend)
./infra/aws_pg/pg kill --all|--job X|<id...>   # terminate + delete reaper schedule
./infra/aws_pg/pg logs results/<name>          # cat the S3 job.log (streamed every 30s)
./infra/aws_pg/pg collect results/<name> --expect N   # count STATUS markers (the .map join)
```

**Capacity fallback, never wait.** `pg run` tries each `--type` in order, each across all AZs
(then EC2-chosen-AZ), and takes the FIRST that launches. A type/AZ with no capacity
(`InsufficientInstanceCapacity`), not offered (`Unsupported`), or quota-full
(`VcpuLimitExceeded`, e.g. a prior same-bucket instance still draining) is skipped INSTANTLY —
the launcher never waits. Because the default fallback list spans quota buckets
(g6e.8xlarge = G, p5.4xlarge = P), a busy/dry G bucket never blocks a P-bucket launch. If every
type×AZ is exhausted it fails loud (no point waiting for capacity that isn't there). This
replaced the old pre-launch drainer-wait — cross-bucket fallback makes waiting unnecessary.
A job module is a thin argparse `main` under `infra/aws_pg/jobs/` that takes `--out <dir>` and
imports the unchanged science from `infra/pg/`. Reference: `infra/aws_pg/jobs/smoke.py`.
Per-job artifacts land in `s3://…/<s3-prefix>/{job.log, out/, STATUS}`.

## GPU strategy (quota ≠ capacity — verified the hard way)
- Quota: On-Demand **P=128 vCPU**, **G/VT=32 vCPU** (us-east-1); all Spot=0; Capacity Blocks
  disabled. 8-GPU H100/H200/B200 nodes need 192 vCPU → not launchable.
- **p5.4xlarge (1× H100-80GB) on-demand capacity is unreliable** — `pg run` will try all 6 AZs and
  may still get `InsufficientInstanceCapacity`. Don't default to it.
- **3B jobs (Q2/Q4/W2/Q5): use `--type g6e.xlarge`** (1× L40S 48GB) — on-demand, all-AZ, cheaper,
  ample memory. `g5.xlarge` (A10G 24GB) also works for small jobs.
- **10B-seed: needs ≥80GB** → p5.4xlarge (retry/AZ) or p4de.24xlarge (8× A100-80, only us-east-1c/d;
  uses 96 vCPU so it kills the 8-way fanout — run it alone).

## Rebuilding artifacts (only when deps/models change)
**Env AMI** (`bake_env.sh`): edit pins → launch g5.xlarge from the DLAMI with
`--instance-initiated-shutdown-behavior stop --user-data file://bake_env.sh` → it installs the
venv + import-smokes on the GPU + writes `s3://…/bake/DONE` + stops → `aws ec2 wait
instance-stopped` → `create-image --name pg-env-vN` → update `config.AMI_ID` → terminate builder.
Latest PyTorch DLAMI id via SSM: `/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.11-ubuntu-24.04/latest/ami-id`.

**Weights** (`seed_weights.sh`): edit the `repos` list → launch g5.xlarge from the DLAMI with a
**300G scratch BDM** (`/dev/sdf`) + `--user-data file://seed_weights.sh` → it downloads onto the
scratch volume and `aws s3 sync`s to `weights/hf/` → terminate. **Clear `s3://…/seed/DONE` first**
(stale marker → false-positive poll). For gemma-scope SAEs use `allow_patterns` (the full repo is
hundreds of GB).

## Gotchas (hard-won — read before debugging)
1. **fuelos has no default region** → every CLI/boto3 call needs explicit `us-east-1`.
2. **zsh doesn't word-split unquoted vars** → inline AWS flags; don't do `P="--profile … --region …"; aws $P`.
3. **DLAMI base python lacks `ensurepip`** → `apt-get install -y python3.12-venv` before `python3 -m venv`.
4. **EBS-snapshot weights lazy-load from S3** → safetensors' random cold reads are catastrophically
   slow (~60 min). That's why weights are S3-sync-to-local, NOT a snapshot volume. Do not revert.
5. **Env AMI root is 30GB** → launcher always resizes root to `ROOT_GB`. A too-small root → `No space left on device` mid-sync.
6. **HF cache → S3 via `aws s3 sync` resolves symlinks** → ~2× size (52GB vs 25GB), so the per-launch
   sync is ~7 min on g5. TODO optimization: seed a **tarball that preserves symlinks**
   (`tar czf` of the cache) and have `run_job.sh` download+extract → halves storage + sync time,
   keeps repo-id loading working.
7. **Stale S3 `DONE`/`STATUS` markers** → poll false-positives that kill a new run early. `aws s3 rm`
   the marker before relaunching anything you poll (DeleteObject without a version is allowed by the
   deny-delete policy — it adds a delete marker, so head-object 404s).
8. **Builders** use `shutdown-behavior=stop` (imageable); **jobs** use `terminate` (ephemeral).
9. **Mid-run log visibility** requires the script to (a) run a 30s `aws s3 cp` streamer loop and
   (b) `exec > >(tee -a "$LOG") 2>&1`; otherwise you're blind until the trap fires at exit.
10. **boto3 isn't on the laptop** → the launcher runs in `infra/aws_pg/.pgvenv` (created once;
    not committed). The `pg` bash wrapper invokes it.

### Gotchas added by the W9 Diff-SAE run (2026-05-29)

11. **Jobs that stream HF datasets need HF_TOKEN + online mode.** `run_job.sh` sets
    `HF_HUB_OFFLINE=1` so models load from the S3-synced cache. But `datasets.load_dataset(streaming=True)`
    (e.g. RefCOCO, TextVQA) **needs network**, and transformers will hit a `401 gated repo` on
    PaliGemma/Gemma 2 if it tries an unauthenticated metadata fetch. Pattern: at the top of
    `main()`, fetch the HF token from SSM with the instance role and flip online — `diff_harvest.hf_online_setup()`:
    ```python
    tok = subprocess.run(["aws","ssm","get-parameter","--name","/pg-lineage/hf-token",
                          "--with-decryption","--query","Parameter.Value","--output","text",
                          "--region","us-east-1"], check=True, capture_output=True, text=True).stdout.strip()
    os.environ["HF_TOKEN"] = tok
    os.environ["HF_HUB_OFFLINE"] = "0"; os.environ["HF_DATASETS_OFFLINE"] = "0"
    ```
    Models still hit cache first (no re-download); only metadata HEADs round-trip.
12. **`wandb` must be in the AMI** even if you `use_wandb=False`. `dictionary_learning/training.py`
    does `import wandb` at module top, so trainSAE imports fail without it. `bake_env.sh` now
    pins it; old AMIs need the in-job `H.ensure_wandb()` shim (idempotent `pip install -q wandb`).
13. **`g6e.8xlarge` consumes the entire 32-vCPU G/VT quota.** A prior instance still
    `shutting-down` holds 32 vCPU for 3–7 min after self-terminate, so a same-type back-to-back
    `pg run` would hit `VcpuLimitExceeded`. The capacity-fallback (gotcha 15) now handles this:
    it skips the quota-full attempt instantly and falls to the next type (p5.4xlarge = P bucket,
    different quota) — no waiting. So back-to-back `g6e.8xlarge` runs just land on H100 instead.
14. **`p5.4xlarge` (1× H100-80GB) and `g6e.xlarge` are unreliable in us-east-1.** Both report
    `InsufficientInstanceCapacity` across all 6 AZs at peak. Default workhorse is `g6e.8xlarge`
    (same 1× L40S 48 GB, different capacity pool — usually has stock). The capacity-fallback
    list `g6e.8xlarge,p5.4xlarge` covers the case where the workhorse is dry.
15. **Capacity fallback across types AND AZs (the core launch logic).** `_launch()` takes a
    PREFERENCE LIST of instance types and tries each × every AZ (then EC2-chosen-AZ, AWS's
    documented workaround for scarce types). It skips `InsufficientInstanceCapacity`
    (no capacity), `Unsupported` (AZ doesn't offer the type), AND `VcpuLimitExceeded` (quota
    bucket full) — all INSTANTLY, never waiting — and takes the first that launches. Fallbacks
    must be same-VRAM-class (it never silently drops to a smaller GPU). `config.INSTANCE_TYPES`
    = the default list. There is no drainer-wait anymore — cross-quota-bucket fallback obsoleted
    it. Don't reintroduce waiting; "don't wait for an unavailable machine, launch on an
    available one."
16. **Don't drop the prereg's `held` mask.** `harvest_paired_layer` returns a per-token
    `held` bool (≈25% sha1-bucketed sealed confirmation half). If your science prereg specifies a
    discovery↔confirmation firewall (most W-series do), use it: train + rank candidates on
    `~held`, run the binding statistical gate on `held` ONLY. Silently dropping it costs you
    an out-of-sample claim and a critic finding.

### Observability gotchas (added 2026-05-30 after the L5/L12 launch-blind-poll incident)

17. **`./pg run ... | tail -3` swallows the exit code.** A bash pipe's rc = the last
    command's rc, so `pg run`'s `RunInstances` exception (e.g. `VcpuLimitExceeded`) is hidden.
    Use `pg run-and-watch` (single-process, exit-code propagates) OR `set -o pipefail` OR
    `pg run --json` parsed by the caller.
18. **Bare `until aws s3 ls .../STATUS; do sleep 60; done` is blind.** It polls forever if
    the launch never happened OR the instance died before `run_job.sh`'s finish-trap fired.
    Use `pg watch <prefix> --instance <iid>` which polls BOTH S3 and the instance state and
    exits 1 within seconds on any anomaly (instance terminated-without-STATUS, stopped,
    deadline+5min). This is the single fix that makes the harness's completion-notification
    fire ASAP on errors instead of after hours of pointless polling.
19. **For long jobs, prefer `run-and-watch` over `run` + separate poll.** The wrapper can't
    forget to gate on the launch exit code; the bare-bash composition can.

## File map (`infra/aws_pg/`)
- `config.py` — all constants (account/region/bucket/AMI/weights-URI/roles/SG/subnets/instance type/root size).
- `pg.py` — the launcher (run/map/ps/kill/logs/collect; package_code/render_user_data/_launch/_arm_deadline).
- `pg` — bash wrapper (runs `pg.py` via `.pgvenv`, worktree on `PYTHONPATH`).
- `run_job.sh` — in-instance runner: sync weights, run one job fail-loud, stream log+out to S3, self-terminate.
- `bake_env.sh` — env-AMI bake provisioning. `seed_weights.sh` — weights seed (download → S3).
- `jobs/smoke.py` — minimal end-to-end smoke (load PG2-3b, one forward, write JSON).
- `iam/*.json` — trust + inline policies. `bucket_policy.json` — the deny-delete S3 policy.

## Validation status
Foundation built + smoke-validated end-to-end on a g5.xlarge: boot → root grew to 200GB → code +
weights synced from S3 → forward (`logits_finite: true`) → result to S3 → self-terminated → fleet
empty. R3 deny-delete proven; reaper create/verify/delete proven; fail-loud teardown proven (a
disk-full run still wrote `STATUS exit=1` and self-terminated).

**Production-validated by W9 Diff-SAE (2026-05-29).** Full §9 runbook end-to-end on this infra:
preflight (FVU port match |Δ|=6.8e-5 vs Modal reference), controls (3 layers × 2 widths,
instrument_works=True, frozen N3 floors), unblind v1 (3 layers in two jobs), critic workflow,
unblind v2 with sealed-half (L20 done; L5/L12 in flight). ~12 GPU-hours on `g6e.8xlarge`,
self-terminated each time, $0 idle between jobs. See
`studies/lineage/paligemma2/research/2026-05-29_w9_diffsae_result.md` for the science.

Remaining: port thin `jobs/` mains for the queue (Q2/Q4/W2/Q5/10B-seed) and seed the 10B weights.

## NEVER-MISS orchestration (MANDATORY for any multi-job / unattended run)

A 2026-06-05 incident: a multi-arm pipeline was sequenced by laptop-side poll loops that
re-invoked the agent on background-task notifications. That control plane went quiet
(notification delivery is unreliable; the agent is not a daemon) and the pipeline sat idle
**~11 hours** — $0 GPU (jobs self-terminated) but wasted wall-clock, and a job FAILURE went
unsurfaced for 2 h. **Root cause: per-arm sequencing + "did it finish?" lived on the laptop /
in the agent's event loop, with no server-side driver and no stall alarm.** The fix is built
in; use it.

**Rule: never chain AWS arms with laptop-tethered `Monitor`/`sleep` poll loops. Use these:**

1. **Server-side multi-arm pipeline** — `infra/aws_pg/jobs/pipeline.py`. Put the arms in an S3
   JSON manifest and run them as ONE self-terminating instance (sequencing lives on EC2, not the
   laptop). `out/pipeline_status.json` is durable per-step progress.
   ```bash
   aws s3 cp steps.json s3://pg-lineage-769063704696/results/<prefix>/steps.json --profile fuelos
   ./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline \
       --args "--steps-s3 s3://pg-lineage-769063704696/results/<prefix>/steps.json" \
       --type g6e.8xlarge,p5.4xlarge --s3-prefix results/<prefix> --budget-min <sum>
   # steps.json = [{"name":"arm_pt","module":"infra.aws_pg.jobs.<job>","args":"--pg-variant base-pt ..."}, ...]
   ```
2. **Durable active-jobs registry + reconciler** (every `pg run` auto-registers to
   `registry/active/`):
   - `pg reconcile` — fleet-wide state of all in-flight jobs. **exit 1**=any FAILED/STALLED
     (alarm), **2**=any COMPLETE (pull results + `pg ack`), **0**=all in flight. A terminal job
     stays registered until `pg ack`ed → re-surfaces every tick, cannot be silently missed.
   - `pg watchdog <prefix>` — one job (0=complete, 1=failed/STALLED, 2=running). `pg ack <prefix>`
     after handling. `pg register <prefix>` to add a job launched outside `pg run`.
   - STALLED = instance gone + no terminal STATUS past the boot grace (the silent-death signal).
3. **The heartbeat** — a macOS launchd agent (`com.pglineage.reconcile`) ticks
   `infra/aws_pg/reconcile_tick.sh` every 10 min: runs `pg reconcile` and, on any actionable
   job, macOS-notifies AND re-invokes a fresh headless `claude -p` to handle it (pull+ack /
   surface+record). Runs on the always-on laptop (has creds) and survives terminal/session end.
   Install: `cp infra/aws_pg/com.pglineage.reconcile.plist ~/Library/LaunchAgents/ &&
   launchctl load ~/Library/LaunchAgents/com.pglineage.reconcile.plist`. Disable: `launchctl
   unload …`. Notify-only: `PG_RECONCILE_AUTONOMOUS=0`.

**Remote `/schedule` routines do NOT work for this**: a cloud agent has no `fuelos` creds and no
`.pgvenv` (both laptop-only), and the min cron interval is 1 h. The reconciler must be local.

So: launch multi-arm work as a `pipeline`, and keep the launchd reconciler loaded. Then a
completion or failure is surfaced + handled within ~10 min regardless of this session — idle is
bounded to the tick, not unbounded.
