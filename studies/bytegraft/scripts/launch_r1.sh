#!/usr/bin/env bash
# The known-answer run R1 (SPEC §8): the editor restores F from F_def, with F as the donor, at the planted size, goal text v3, and no
# editor's data folder (2026-11-09: the folder's ranking by |delta| holds about 60 of the 300 planted neurons).
#
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_r1.sh <run name> <look2 attempt> <key: 1|2|3> [editor job arguments ...]
#
# Arguments after the key go to bytegraft_editor unchanged. The preflight, read before R1 itself (HANDOFF.md §0):
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_r1.sh r1_pre_1 1 1 --limit-dollars 2 --limit-turns 10 --limit-seconds 1800
# A limit is read after each reply, and 5 replies with no compute follow the first limit reached: the preflight ends within 15
# replies, and once $2 is reached at most 5 more replies are billed. --limit-seconds keeps one long cell from holding the instance.
#
# Reads C(F), C(F_def) and the planted N from results/bytegraft/look2/<attempt>/twin/out/metrics.json (R1_defect) and the
# defective state from the same out/. R1's planted list for the reason scores (`--planted`, which `--s-override` needs) is the key
# R1_defect.<chosen>.neurons of that metrics.json (R1_defect.300.neurons for look2/1, which predates out/planted.json), the neurons zeroed
# in f_def; the editor reads a {"neurons": [...]} file, so this script writes one beside the run, at results/bytegraft/r1/<run>/in/.
# `dev` and `check` are the throwaway item-set folder smoke_7's (1,200 `dev` items; `check` round 1): a control, never a claim. C(F) and
# C(F_def) below are look2's reads on the 1,200 published items; the job replaces them in the goal text with its own reads of F and F_def
# on smoke_7's `dev` before the first turn (out/r1_dev.json), and the pass rule compares the standing commit with F on those same items
# (r1_pass in metrics.json). t_dev is look2's s per item times 1,200; t_fit about 1,560 s (SPEC §16, computed, not yet timed).
set -eu
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
RUN=$1; ATTEMPT=$2; KEY=$3
P=results/bytegraft/look2/$ATTEMPT/twin/out
M=$(aws s3 cp s3://pg-lineage-769063704696/$P/metrics.json - --profile fuelos --region us-east-1)
CHOSEN=$(python3 -c "import json,sys; m=json.loads(sys.argv[1])['steps']['R1_defect']; print(m['chosen'] or '')" "$M")
[ -n "$CHOSEN" ] || { echo "bytegraft_look2 found no defect that drops C(F) by 5 points; R1 needs another placement"; exit 2; }
read -r C_F C_DEF CAP < <(python3 -c "import json,sys; m=json.loads(sys.argv[1])['steps']['R1_defect']; r=m[str(m['chosen'])]; print(round(r['C_F'],1), round(r['C_Fdef'],1), r['planted_N'])" "$M")
T_DEV=$(python3 -c "import json,sys; m=json.loads(sys.argv[1])['steps']['twin_S']; print(round(1200*m['s_per_item_decode']))" "$M")
echo "R1: C_F=$C_F C_Fdef=$C_DEF cap=$CAP t_dev=${T_DEV}s neurons=$CHOSEN"
PLANTED=s3://pg-lineage-769063704696/results/bytegraft/r1/$RUN/in/planted.json
PL=$(python3 -c "import json,sys; m=json.loads(sys.argv[1])['steps']['R1_defect']; k=str(m['chosen']); print(json.dumps({'neurons': m[k]['neurons'], 'source': sys.argv[2] + ' steps.R1_defect.' + k + '.neurons'}))" "$M" "s3://pg-lineage-769063704696/$P/metrics.json")
printf '%s' "$PL" | aws s3 cp - "$PLANTED" --profile fuelos --region us-east-1
B=s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer
ARGS=" --run $RUN --backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-$KEY --key-name key$KEY --goal-version 3 \
--s-override s3://pg-lineage-769063704696/$P/f_def.safetensors --planted $PLANTED --cap $CAP --check-s3 $B/scorer/check_r1.jsonl --season 1 --round 1 \
--eta 2.0 --C-F $C_F --C-S $C_DEF --C-P0 $C_DEF --t-dev $T_DEV --t-fit 1560 --chain none --f 1.5 --route userns \
--python-kernel /opt/pg/venv-bg/bin/python --python-scorer /opt/pg/venv-bg/bin/python --python-loop /opt/pg/venv-bg/bin/python \
--venvs /opt/pg/venv-bg --bank-s3 $B/ ${*:4}"
bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.bytegraft_editor --args "$ARGS" --type g6e.2xlarge \
  --profile pg-bytegraft-editor-profile --weights $W --s3-prefix results/bytegraft/r1/$RUN
