#!/usr/bin/env bash
# select_3's read (GRAFT step 29; studies/bytegraft/NOTES_select.md), one job. The run's exact launch. Before it: put at $SETS a JSON
# {"greedy": {"set", "fit_score", "path"}, "script_raw": {"set", "fit_score"}} from the select3 subcommand's output: greedy's set and
# fit_score as the client gives them (the chosen prefix, the shortest with the highest fit score), its path the full 16 steps.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/select_3_final.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/select/select_3_final
B=s3://pg-lineage-769063704696/results/bytegraft
SETS=$B/select/select_3_final_sets.json
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_select --type g6e.2xlarge,g6e.4xlarge \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --mode final3 --out /work/out --final-sets $SETS --scored-from $B/bench/select_3/out/scored.jsonl --join4-from $B/join/join_4/out/decodes.jsonl --select1-sets $B/select/select_1_final_sets.json --select1-decodes $B/select/select_1_final_a/out/decodes.jsonl,$B/select/select_1_final_b/out/decodes.jsonl --select2-sets $B/select/select_2_final_sets.json --select2-decodes $B/select/select_2_final/out/decodes.jsonl --fresh-from $B/pair/pair_1/out/metrics.json --pair1-decodes $B/pair/pair_1/out/decodes.jsonl --references-from $B/bench/select_1/out/references.json --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40"
echo "wait for it: bash infra/aws_pg/bg_wait.sh $PREFIX 60"
