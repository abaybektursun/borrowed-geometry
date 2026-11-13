#!/usr/bin/env bash
# chain_2: chain_1's relaunch (studies/bytegraft/NOTES_chain.md). The run's exact launch; nothing else holds its command.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/chain_2.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/chain/chain_2
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_chain --type g6e.2xlarge,g6e.4xlarge \
  --weights models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --max-minutes 45"
echo "wait for it: bash infra/aws_pg/bg_wait.sh $PREFIX 60"
