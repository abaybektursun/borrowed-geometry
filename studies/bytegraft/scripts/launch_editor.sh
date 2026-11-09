#!/usr/bin/env bash
# One editor run on an L40S with the editor profile. Coordination form, on the throwaway item-set folder bank/season_0:
#
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> script   # replays infra/pg/bytegraft_t3_script.json, no tokens
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> anthropic  # live Opus 5.5 on key 1, short limits below
#
# A run in the first set of rounds changes --bank-s3, --check-s3, --season, --round, --cap, --C-F/--C-S/--C-P0 (from the round's reads), --t-dev 280,
# --t-fit 1560 (§16; the fit time is computed, not yet timed end to end), --f 1.5, drops the --limit-* flags, and adds --start-patch,
# --mount-s3 with --goal-version 2, and --notes where the round calls for them (SPEC §8, §9). Goal text v3 names no data folder.
set -u
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
RUN=$1; BACKEND=$2
B=s3://pg-lineage-769063704696/results/bytegraft/bank/season_0
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer
COMMON="--cap 100000 --check-s3 $B/scorer/check_r0.jsonl --season 0 --round 0 --eta 2.0 --C-F 49 --C-S 11 --C-P0 11 --t-dev 40 --t-fit 300 \
--chain none --f 1 --goal-version 3 --route userns --python-kernel /opt/pg/venv-bg/bin/python --python-scorer /opt/pg/venv-bg/bin/python \
--python-loop /opt/pg/venv-bg/bin/python --venvs /opt/pg/venv-bg --bank-s3 $B/"
if [ "$BACKEND" = script ]; then
  ARGS=" --run $RUN --backend script --script infra/pg/bytegraft_t3_script.json $COMMON"
else
  ARGS=" --run $RUN --backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-1 --key-name key1 --limit-turns 16 --limit-seconds 1200 --limit-dollars 3 $COMMON"
fi
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_editor --args "$ARGS" --type g6e.2xlarge,g6e.4xlarge \
  --profile pg-bytegraft-editor-profile --weights $W --s3-prefix results/bytegraft/smoke/t3/$RUN
