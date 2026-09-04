---
name: aws-pg
description: Operate this repo's AWS research compute — the `pg` launcher that runs one ephemeral, self-terminating GPU job per EC2 instance with weights synced from S3 and results written back to a versioned bucket. Use when launching, watching, killing or auditing GPU jobs; when anything names the `pg` CLI, the `pg-lineage-769063704696` bucket, the `pg-env` AMI, `infra/aws_pg/`, or multi-job orchestration; when rebuilding the AMI or seeding weights.
---

# aws-pg — ephemeral single-GPU jobs on EC2

One `pg run` launches one instance from a pre-built AMI, syncs the weights it needs from S3, runs one
job module, streams its log and outputs to S3, writes a `STATUS` marker, and terminates. Nothing runs
between jobs. The launcher keeps no state; state is EC2 tags plus S3.

## Hard constraints

- AWS profile `fuelos`, region `us-east-1`, explicit on every call. The profile has no default region;
  an omission must fail, not land in another account.
- The laptop is a control plane. No models, downloads, builds or training locally.
- Science code fails loud. The only guarded points are teardown uploads and capacity fallback.

## Architecture

| plane | where | notes |
|---|---|---|
| environment | AMI `ami-0cee78ee4b1c24614` (`pg-env-v1`) | py3.12 venv at `/opt/pg/venv`, torch 2.12 + cu130, pins in `bake/pip-freeze.txt`. Rebuild only on a dependency change. |
| weights | `s3://pg-lineage-769063704696/weights/hf/hub/` | 18 model dirs in HF-cache layout; the list of record is `infra/pg/matrix_repo_facts.json:_meta.bucket_dirs`, never a hand-typed list. `run_job.sh` syncs to local disk at launch. |
| datasets | `s3://pg-lineage-769063704696/datasets/hf/hub/` | mmlu, wikitext, wmdp, trivia_qa, VQAv2 shards. Streaming loads need the HF token and online mode — call `diff_harvest.hf_online_setup()` at the top of `main()`. |
| results | `s3://pg-lineage-769063704696/results/<prefix>/` | `job.log`, `out/`, `heartbeat.jsonl`, `STATUS`. Bucket is versioned with a deny-delete policy; a delete only adds a marker. |
| compute | on-demand EC2, `g6e.2xlarge` (1× L40S 48 GB) default, `g6e.4xlarge` for CPU-offloaded 3–5B full fine-tunes | self-terminates via `shutdown -h now` with terminate-on-shutdown, plus an EventBridge one-shot reaper at budget + 10 min (role `pg-scheduler-role`). |

Quota: 32 vCPU in the G family → four `g6e.2xlarge` at once. An instance that just terminated holds
its vCPUs for 3–7 minutes. Network: default VPC, security group `sg-0ff9d83db750a5a32`, five subnets
tried in order; capacity failures skip to the next type × AZ instantly, never wait. `p5`/`p4de` are not
used.

## Commands (run from the worktree; `pg` wraps `pg.py` through `.pgvenv`)

```bash
./infra/aws_pg/pg run <module> [--args " ..."] [--budget-min N] [--type g6e.2xlarge,g6e.4xlarge] \
    [--weights repoA,repoB | --no-weights] [--s3-prefix results/<name>] [--json] [--detach]
   # launches and WATCHES until STATUS appears or an anomaly fires; exit code propagates.
   # --weights syncs only the named model dirs (excluding blobs/ — halves the transfer).
   # --detach returns after launch; the reaper still guarantees termination.
./infra/aws_pg/pg watch results/<name> [--instance i-xxx]   # resumable; resolves the instance from its s3prefix tag
./infra/aws_pg/pg ps            # running instances and uptime; empty means $0
./infra/aws_pg/pg kill --all | --job X | <id...>
./infra/aws_pg/pg audit         # running instances vs reaper schedules; flags reaper-less instances
./infra/aws_pg/pg logs results/<name>
./infra/aws_pg/pg map <module> --over '["--seed 0","--seed 1"]'
./infra/aws_pg/pg collect results/<name> --expect N
./infra/aws_pg/pg liveness | watchdog <prefix> | reconcile | ack <prefix> | register <prefix>
```

`watch` exit codes: 0 STATUS present (read it for the job's own exit code); 2 instance gone without
STATUS; 3 stopped; 4 reaper deadline passed; 5 not found; 1 launcher exception.

A job module is a thin argparse `main` under `infra/aws_pg/jobs/` taking `--out <dir>` and importing
the science from `infra/pg/`. Reference: `jobs/smoke.py`. Multi-arm work goes through
`jobs/pipeline.py` with an S3 manifest so sequencing runs on the instance, not the laptop.

`run_job.sh` on the instance: grows the root to 200 GB, syncs weights, runs the job, streams `job.log`
and `out/` to S3 every 30 s, writes a per-process heartbeat (`heartbeat.jsonl`) and `nvidia-smi dmon`
to `out/`, writes `STATUS exit=<rc>`, terminates.

## Rebuilding

- **AMI**: edit pins in `bake_env.sh` → launch a builder from the current PyTorch DLAMI with
  `--instance-initiated-shutdown-behavior stop --user-data file://bake_env.sh` → wait for
  `s3://…/bake/DONE` → `create-image` → set `config.AMI_ID` → terminate the builder.
- **Weights**: edit the repo list in `seed_weights.sh` → launch with a 300 GB scratch volume →
  `aws s3 sync` to `weights/hf/`. Delete `s3://…/seed/DONE` first; a stale marker is a false positive.
  Then regenerate `matrix_repo_facts.json` from the bucket listing.

## Gotchas

1. `fuelos` has no default region: every CLI and boto3 call names `us-east-1`.
2. zsh does not word-split unquoted variables; pass AWS flags inline.
3. The DLAMI's python lacks `ensurepip`: `apt-get install python3.12-venv` before `python -m venv`.
4. Weights on an EBS snapshot lazy-load from S3 and make safetensors' random reads take an hour. That
   is why weights sync to local disk. Do not revert.
5. The AMI root is 30 GB; the launcher resizes it to 200 GB. Too small → `No space left on device`.
6. The seeded HF cache has symlinks dereferenced, so `blobs/` and `snapshots/` are two copies;
   `--weights` excludes `blobs/`.
7. A reused S3 prefix serves stale `STATUS` and `metrics.json` from the previous run: fresh prefix per
   attempt, or check artifact timestamps against launch time.
8. Builders use shutdown-behavior `stop` (imageable); jobs use `terminate`.
9. Mid-run visibility needs the 30 s upload loop plus `exec > >(tee -a "$LOG") 2>&1`; without both you
   are blind until the exit trap.
10. boto3 lives in `infra/aws_pg/.pgvenv`, not on the laptop's python; use the `pg` wrapper.
11. `HF_HUB_OFFLINE=1` is set for model loads; dataset streaming and gated-repo metadata need
    `hf_online_setup()`, which fetches the token from SSM `/pg-lineage/hf-token`.
12. `./pg run … | tail` swallows the launch exit code; use `--json` or `set -o pipefail`.
13. A bare `until aws s3 ls STATUS` loop polls forever if the launch failed or the instance died; use
    `pg watch`, which checks instance state too.
14. Never poll `job.log` from the laptop (multi-MB; it once filled the disk). Poll `out/metrics.json`.
15. `pg run --args` values need a leading space or argparse eats them.
16. Transformers versions differ per model: Molmo2 needs its own pin installed in-job by
    `matrix_models.ensure_transformers_pin`; MolmoAct2 runs on the AMI's pinned version. Check
    `matrix_models.KNOWN` before launching a new model.

## Multi-job orchestration

Never sequence arms with laptop-side poll loops; the laptop is not a daemon and notifications are
unreliable. Use `jobs/pipeline.py` (one instance runs the manifest; `out/pipeline_status.json` records
progress). Every `pg run` registers under `registry/active/`; `pg reconcile` returns 1 on any
FAILED/STALLED job, 2 on any COMPLETE job (pull, then `pg ack`), 0 while in flight; a terminal job stays
registered until acknowledged. STALLED means the instance is gone with no terminal STATUS past the boot
grace.

The launchd agent `com.pglineage.reconcile` (ticks `reconcile_tick.sh` every 10 min and, with
`PG_RECONCILE_AUTONOMOUS=1`, starts a headless `claude -p` on actionable jobs) is **unloaded since
2026-09-04**. To use it again: point `infra/aws_pg/com.pglineage.reconcile.plist` at the live worktree,
set `PG_RECONCILE_AUTONOMOUS=0` until a job is in flight, then `launchctl load`. Remote scheduled
routines cannot replace it: they have neither the `fuelos` credentials nor `.pgvenv`.
