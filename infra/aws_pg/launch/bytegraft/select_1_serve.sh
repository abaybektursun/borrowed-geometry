#!/usr/bin/env bash
# select_1's scoring service (studies/bytegraft/NOTES_select.md). The run's exact launch. Three places: the run's own prefix (private:
# out/ with the rankings, references, metrics and the log of scored sets; stop.json), the public store the client talks to (requests/ and
# responses/ only) and the evidence copy (evidence.csv and its README, to hand over to the agents as files).
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/select_1_serve.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/select_1
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_select --type g6e.2xlarge,g6e.4xlarge --budget-min 360 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --mode serve --out /work/out --store $U/${PREFIX}_requests --control $U/$PREFIX --evidence-to $U/${PREFIX}_evidence --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --idle-s 1200"
echo "evidence for the agents (local files): aws s3 cp --recursive $U/${PREFIX}_evidence/ <folder> --profile fuelos --region us-east-1"
echo "ask: python -m infra.pg.bytegraft_select_client ask $U/${PREFIX}_requests <agent_a|agent_b|random|surrogate> <sets.json> --run $U/$PREFIX --out <response.json>"
echo "used: python -m infra.pg.bytegraft_select_client used $U/${PREFIX}_requests <requester>"
echo "baselines: python -m infra.pg.bytegraft_select_client baselines $U/${PREFIX}_requests --run $U/$PREFIX --out <baselines.json>"
echo "stop: python -m infra.pg.bytegraft_select_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 360"
