#!/usr/bin/env bash
# route_1: F's attention weights apart from F's values on main, at the deciding rows (studies/bytegraft/NOTES_route.md). The run's exact
# launch. Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/route_1.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/route/route_1
B=s3://pg-lineage-769063704696/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_route --type g6e.2xlarge,g6e.4xlarge --budget-min 120 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --join4-from $B/join/join_4/out/decodes.jsonl --fresh-from $B/pair/pair_1/out/metrics.json --pair1-decodes $B/pair/pair_1/out/decodes.jsonl"
echo "wait for it: bash infra/aws_pg/bg_wait.sh $PREFIX 90"
