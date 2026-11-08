#!/usr/bin/env bash
# The control run R1 (SPEC v2.5 §8): the editor restores F from F_def, with F as the donor, at the planted size, goal text v1.
#
#   BG_LOG=<log file> bash studies/bytegraft/scripts/launch_r1.sh <run name> <look2 attempt> <key: 1|2|3>
#
# Reads C(F), C(F_def) and the planted N from results/bytegraft/look2/<attempt>/twin/out/metrics.json (R1_defect) and the
# defective state from the same out/. R1's planted list for the reason scores (`--planted`, which `--s-override` needs) is the key
# R1_defect.<chosen>.neurons of that metrics.json (R1_defect.300.neurons for look2/1, which predates out/planted.json), the neurons zeroed
# in f_def; the editor reads a {"neurons": [...]} file, so this script writes one beside the run, at results/bytegraft/r1/<run>/in/.
# `check` is the round-1 file of the throwaway item-set folder smoke_7: a control, never a claim. The real t_dev and t_fit come from
# the preliminary measurements (SPEC §16: t_dev about 280 s by decode, t_fit about 1,560 s).
set -eu
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
RUN=$1; ATTEMPT=$2; KEY=${3:-1}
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
ARGS=" --run $RUN --backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-$KEY --key-name key$KEY --goal-version 1 \
--s-override s3://pg-lineage-769063704696/$P/f_def.safetensors --planted $PLANTED --cap $CAP --check-s3 $B/scorer/check_r1.jsonl --season 1 --round 1 \
--eta 2.0 --C-F $C_F --C-S $C_DEF --C-P0 $C_DEF --t-dev $T_DEV --t-fit 1560 --chain none --f 1.5 --route userns \
--python-kernel /opt/pg/venv-bg/bin/python --python-scorer /opt/pg/venv-bg/bin/python --python-loop /opt/pg/venv-bg/bin/python \
--venvs /opt/pg/venv-bg --bank-s3 $B/"
bash infra/aws_pg/bg_launch.sh 180 120 infra.aws_pg.jobs.bytegraft_editor --args "$ARGS" --type g6e.2xlarge \
  --profile pg-bytegraft-editor-profile --weights $W --s3-prefix results/bytegraft/r1/$RUN
