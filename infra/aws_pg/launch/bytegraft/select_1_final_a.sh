#!/usr/bin/env bash
# select_1: part a of the final read (the four searched sets) (studies/bytegraft/NOTES_select.md). The run's exact launch. Before it: put the named final sets, a JSON
# {agent_a, agent_b, random, surrogate, gradient_top16, direct_top16, all_256, none, single_top16: {"set": [[layer, head], ...], "fit_score": ...}},
# at $SETS. Each agent's set is one of its own scored sets, named by the agent; random's and surrogate's fit_score are their logged scores.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/select_1_final_a.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/select/select_1_final_a
B=s3://pg-lineage-769063704696/results/bytegraft
SETS=$B/select/select_1_final_sets.json
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_select --type g6e.2xlarge,g6e.4xlarge \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --mode final --out /work/out --final-sets $SETS --scored-from $B/bench/select_1/out/scored.jsonl --join4-from $B/join/join_4/out/decodes.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --names agent_a,agent_b,random,surrogate"
echo "wait for it: bash infra/aws_pg/bg_wait.sh $PREFIX 90"
echo "after both parts: AWS_PROFILE=fuelos PYTHONPATH=. python -m infra.aws_pg.jobs.bytegraft_select --mode combine --out <local folder>/out --work <local folder>/work --final-sets $SETS --scored-from $B/bench/select_1/out/scored.jsonl --join4-from $B/join/join_4/out/decodes.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --parts $B/select/select_1_final_a/out/decodes.jsonl,$B/select/select_1_final_b/out/decodes.jsonl"
