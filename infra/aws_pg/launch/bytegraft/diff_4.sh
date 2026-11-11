#!/usr/bin/env bash
# diff_4: dR_11 at H on fresh items and with the other item on the 200 (studies/bytegraft/NOTES_join.md). The run's exact launch.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/diff_4.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/join/diff_4
B=s3://pg-lineage-769063704696/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_join --type g6e.2xlarge,g6e.4xlarge \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --sample join2 --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --strict --earlier-strict --diff4 --joins PR_11,dR_11,dR_11_other --diff3h-from $B/join/diff_3h/out/decodes.jsonl --diff3h-metrics $B/join/diff_3h/out/metrics.json --diff2a-metrics $B/join/diff_2a/out/metrics.json --fresh-from $B/pair/pair_1/out/metrics.json --questions $B/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --max-minutes 45 --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --rows-f $B/smoke/rehearsal_2/board/rounds/R1/stage_a/bases/items_bases.F.parquet --rows-o $B/o_transfer/o_transfer_1/out/otransfer_O.parquet --heads $B/heads/heads_1/out --pointer $B/pointer/pointer_1/out/metrics.json --p0 $B/explore/m1m_lora_lr1e-4_1/out/commits/1/"
echo "wait for it: bash infra/aws_pg/bg_wait.sh $PREFIX 90"
