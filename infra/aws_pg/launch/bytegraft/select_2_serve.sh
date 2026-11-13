#!/usr/bin/env bash
# select_2's scoring service (GRAFT step 28; studies/bytegraft/NOTES_select.md): select_1's service with two more registered requesters
# (script_direct, script_columns), started from select_1's files: its fit items and evidence table recomputed and required equal byte
# for byte, ten of its reference sets scored again and required equal (known answers 6 to 8). The run's exact launch.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/select_2_serve.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/select_2
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_select --type g6e.2xlarge,g6e.4xlarge --budget-min 120 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --mode serve --out /work/out --store $U/${PREFIX}_requests --control $U/$PREFIX --evidence-to $U/${PREFIX}_evidence --from-run $B/bench/select_1/out --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --idle-s 1200"
echo "scripted arms (after the start-up products appear under $PREFIX/out/): python -m infra.pg.bytegraft_select_client scripts $U/${PREFIX}_requests --run $U/$PREFIX --evidence $U/${PREFIX}_evidence/evidence.csv --out <scripts.json>"
echo "used: python -m infra.pg.bytegraft_select_client used $U/${PREFIX}_requests <script_direct|script_columns>"
echo "stop: python -m infra.pg.bytegraft_select_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 120"
