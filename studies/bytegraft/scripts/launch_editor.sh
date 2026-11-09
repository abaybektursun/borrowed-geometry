#!/usr/bin/env bash
# One editor run on an L40S with the editor profile.
#
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> script     # coordination: replays infra/pg/bytegraft_t3_script.json, no tokens
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> anthropic  # coordination: live on key 1, short limits below
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> explore [editor job arguments ...]
#
# The two coordination forms run on the throwaway item-set folder bank/season_0.
#
# `explore` is the exploratory run from S with F as the donor (SPEC §8 round 3, "1 run from S, reported as exploratory", pulled forward on
# 2026-11-09; never a claim), on the throwaway item-set folder smoke_7 (1,200 `dev` items; `check` round 3, which R1's preflight did not
# read). It starts from the empty patch, and --dev-bases reads F and S on that `dev` before the first turn and puts those reads in the goal
# text, so the --C-F/--C-S/--C-P0 given here are placeholders (0), replaced in the run. t_dev 267 s is look2's s per item times 1,200; R1's
# preflight measured a commit at 284 s. Environment:
#   BG_MOUNT  the editor's data folder, an S3 prefix ending in /; `attribution` is offered when the folder's attribution.json offers it.
#             Goal text v4 runs either way and names the folder only when one is given.
#   BG_S_CHECK an earlier editor run's out/ on the same smoke_7 check_r3 and the same S (an S3 prefix ending in /): its S rows on
#             `check` are used in place of that read (about 9 minutes), after the scorer checks that S and the items match.
#   BG_CAP    the cap in stored numbers, default 10,000,000 (the 10^7 patch size: about 9 whole attention heads at 1,048,576 each, or
#             1,627 whole neurons at 6,144 each, or a mix).
#   BG_KEY    the Anthropic key, 1, 2 or 3, default 1.
# Arguments after `explore` go to bytegraft_editor unchanged: a preflight adds --limit-dollars, --limit-turns and --limit-seconds; the full
# run adds none and has the allotment of SPEC §9.3 (10,800 kernel seconds at f 1.5, 250 turns, $25).
set -u
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
RUN=$1; BACKEND=$2
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer
PY="--route userns --python-kernel /opt/pg/venv-bg/bin/python --python-scorer /opt/pg/venv-bg/bin/python --python-loop /opt/pg/venv-bg/bin/python \
--venvs /opt/pg/venv-bg"
if [ "$BACKEND" = explore ]; then
  B=s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1
  KEY=${BG_KEY:-1}
  FOLDER="--goal-version 4${BG_MOUNT:+ --mount-s3 $BG_MOUNT}${BG_S_CHECK:+ --s-check-rows $BG_S_CHECK}"
  ARGS=" --run $RUN --backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-$KEY --key-name key$KEY $FOLDER --dev-bases \
--cap ${BG_CAP:-10000000} --check-s3 $B/scorer/check_r3.jsonl --season 1 --round 3 --eta 2.0 --C-F 0 --C-S 0 --C-P0 0 --t-dev 267 --t-fit 1560 \
--chain none --f 1.5 $PY --bank-s3 $B/ ${*:3}"
  PREFIX=results/bytegraft/explore/$RUN
else
  B=s3://pg-lineage-769063704696/results/bytegraft/bank/season_0
  COMMON="--cap 100000 --check-s3 $B/scorer/check_r0.jsonl --season 0 --round 0 --eta 2.0 --C-F 49 --C-S 11 --C-P0 11 --t-dev 40 --t-fit 300 \
--chain none --f 1 --goal-version 3 $PY --bank-s3 $B/"
  if [ "$BACKEND" = script ]; then
    ARGS=" --run $RUN --backend script --script infra/pg/bytegraft_t3_script.json $COMMON"
  else
    ARGS=" --run $RUN --backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-1 --key-name key1 --limit-turns 16 --limit-seconds 1200 --limit-dollars 3 $COMMON"
  fi
  PREFIX=results/bytegraft/smoke/t3/$RUN
fi
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_editor --args "$ARGS" --type g6e.2xlarge,g6e.4xlarge \
  --profile pg-bytegraft-editor-profile --weights $W --s3-prefix $PREFIX
