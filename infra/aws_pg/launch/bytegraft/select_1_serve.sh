#!/usr/bin/env bash
# select_1's scoring service (studies/bytegraft/NOTES_select.md). The run's exact launch. The store is the run's own prefix, under the
# bench transport's root; agents and baselines reach it with infra/pg/bytegraft_select_client.py.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/select_1_serve.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/select_1
B=s3://pg-lineage-769063704696/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_select --type g6e.2xlarge,g6e.4xlarge --budget-min 360 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --mode serve --out /work/out --store s3://pg-lineage-769063704696/$PREFIX --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --idle-s 1200"
echo "start-up products (evidence.csv, evidence_README.md, rankings.json, references.json) appear under $PREFIX/out/ before the first request is served"
echo "ask: python -m infra.pg.bytegraft_select_client ask s3://pg-lineage-769063704696/$PREFIX <requester> <sets.json> --out <response.json>"
echo "stop: python -m infra.pg.bytegraft_select_client stop s3://pg-lineage-769063704696/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 360"
