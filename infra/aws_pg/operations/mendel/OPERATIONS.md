# MENDEL — infrastructure operations log

Lifecycle, packaging, durability, spend. Kept OUT of the science journal per CLAUDE.md's
science/infrastructure separation. Readiness is not scientific progress; this file records only
what licenses a scientific test and where the evidence lives.

## Standing configuration

| item | value |
|---|---|
| launcher | `./infra/aws_pg/pg` (worktree `../ntm-frozen-gemma-mendel`, branch `science/mendel`) |
| AWS | profile `fuelos`, region `us-east-1`, explicit on every call |
| GPU type | `g6e.2xlarge` (L40S 48 GB) — house default; never p5/p4de |
| CPU type | `r7i.2xlarge --no-weights` |
| bucket | `s3://pg-lineage-769063704696` |
| poll surface | `out/metrics.json` ONLY — never `job.log` (multi-MB sync spam) |
| prefix rule | fresh S3 prefix per attempt; a re-used prefix serves the previous run's STATUS |
| pre-launch gate | `bash scripts/mendel_check.sh` must exit 0 |

## Control-plane venv

`.pgvenv` created in the worktree (boto3 1.43.74 + pyflakes). Not committed (`.gitignore:47`).
The `pg` wrapper resolves it from the worktree root.

## Ledger

`scripts/mendel_inventory.py` → `studies/lineage/paligemma1-pi0/research/mendel_ledger.json`.
49/49 surfaces verified: code surfaces by IMPORT (a grep hit proves a string is in a file, not
that the symbol resolves), S3 surfaces by list+count. Two thresholds were wrong on first pass and
were corrected against the bucket: `humboldt/banks` = 900 files (126 `core32`, 7 types × 18
layers); `shackleton_census_g2b/out/banks` = 36 files (`q_proj` ONLY × 18 × {core32, anti32}).

## Launch log

| utc | arm | prefix | type | instance | budget | outcome |
|---|---|---|---|---|---|---|
