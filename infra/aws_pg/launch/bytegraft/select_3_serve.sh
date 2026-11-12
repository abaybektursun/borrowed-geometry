#!/usr/bin/env bash
# select_3's scoring service (GRAFT step 29; studies/bytegraft/NOTES_select.md): the same service with per-requester budgets (greedy 1,048:
# its 73-head pool over 16 steps; script_raw 60), started from select_1's files with known answers 6 to 8. The run's exact launch.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/select_3_serve.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/select_3
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_select --type g6e.2xlarge,g6e.4xlarge --budget-min 150 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --mode serve --out /work/out --store $U/${PREFIX}_requests --control $U/$PREFIX --evidence-to $U/${PREFIX}_evidence --from-run $B/bench/select_1/out --greedy-budget 1048 --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --idle-s 1200"
echo "greedy and script_raw (after the start-up products appear under $PREFIX/out/; about 56 minutes): python -m infra.pg.bytegraft_select_client select3 $U/${PREFIX}_requests --run $U/$PREFIX --evidence $U/${PREFIX}_evidence/evidence.csv --references $B/bench/select_1/out/references.json --select1-sets $B/select/select_1_final_sets.json --select2-sets $B/select/select_2_final_sets.json --out <select3.json>"
echo "used: python -m infra.pg.bytegraft_select_client used $U/${PREFIX}_requests <greedy|script_raw>"
echo "stop: python -m infra.pg.bytegraft_select_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 150"
