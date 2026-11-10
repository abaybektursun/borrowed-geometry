#!/usr/bin/env bash
# One editor run on an L40S with the editor profile.
#
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> script     # coordination: replays infra/pg/bytegraft_t3_script.json, no tokens
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> anthropic  # coordination: live on key 1, short limits below
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> explore [editor job arguments ...]
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> matched [editor job arguments ...]
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> reads [editor job arguments ...]
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> components [editor job arguments ...]
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> refit [editor job arguments ...]
#   bash studies/bytegraft/scripts/launch_editor.sh <run name> compress [editor job arguments ...]
#
# The two coordination forms run on the throwaway item-set folder bank/season_0.
#
# `explore` is the exploratory editor run with S as the recipient and F as the donor (SPEC §8 round 3, "1 run from S, reported as
# exploratory", pulled forward on 2026-11-09; never a claim), on the throwaway item-set folder smoke_7 (1,200 `dev` items; `check` round 3,
# which R1's preflight did not read), goal text v6 (v5 with the unit costs and the rank-1 write). t_dev 267 s is look2's s per item times 1,200; a commit measured 284 to 300 s.
# Without BG_START it starts from the empty patch, and --dev-bases reads F and S on `dev` before the first turn and puts those reads in the
# goal text, so the --C-F/--C-S/--C-P0 given are placeholders (0), replaced in the run.
# `matched` is the matched comparison, no LLM: the editor job's script backend replays infra/pg/bytegraft_matched_grad_script.json
# through the same kernel, scorer, check and commit, from the empty patch, with --dev-bases. BG_ARM picks the arm (the script's header
# says what each takes from F): grad (default; the whole neurons ranked first by rank_delta("grad") under BG_SIZE numbers, F's values),
# random (the same count of whole neurons drawn by BG_SEED, F's values), random_ce (random's neurons, S's values, fitted with no term in
# F), lora (LoRA's form, α = 32: one rank on every 2-D body weight, from S, U = 0 and V drawn by BG_SEED, one rate), lora_fill (lora,
# then the attention projections one rank higher each while the size holds one more) or lora_svd (Δ's top singular components on those
# weights under BG_SIZE); then the fits of BG_FITS. BG_SIZE is the size and the cap, default
# explore_pre_2's commit 3, 8,537,341; BG_FITS is tokens:seed or tokens:seed:lr per fit (lr the schedule's peak, default fit's 1e-5),
# default 2500000:0,1500000:0,1500000:1 (explore_pre_2's three fits; the lora arms need tokens:seed:lr); BG_SEED default 0; BG_FP32=1 runs
# every fit's forwards in F32 in place of BF16 autocast (review of 2026-11-10, C7). BG_KINDS and BG_LAYERS (default all and all) choose
# the low-rank arms' tensors: BG_KINDS attention, mlp or a comma list of q, k, v, o, gate, up, down; BG_LAYERS a-b, body layers a to b; the
# rank is then the largest under BG_SIZE over those tensors. Goal text v4 with no --beat, as `reads` and as matched_1 ran: the script backend
# never reads the goal text.
# `reads` replays infra/pg/bytegraft_reads_script.json, no LLM, no check, no commit: the dose and depth reads of F − S as the folded
# gold log-odds at S's first wrong byte, on the `dev` items S gets wrong and F gets right, written to out/reads.json. BG_BLOCKS is the
# four blocks of body layers, default 0-3,4-7,8-11,12-15. BG_DEV_ROWS, an earlier run's out/ holding S's and F's `dev` rows on the same
# S and items (--dev-rows-from), saves the two `dev` reads (about 9 minutes); without it --dev-bases reads them. Goal text v4 with no
# --beat: the script backend never reads the goal text, and v4 needs no patch to beat.
# `components` replays infra/pg/bytegraft_components_script.json, no LLM, from a stored low-rank commit (BG_START, default the rank-1 LoRA
# commit of m1m_lora_lr1e-4_1, with its BG_C, BG_CHAIN and BG_DEV_ROWS): each rank-1 term removed alone and in groups, read as the folded
# gold log-odds at S's first wrong byte on the `dev` items S gets wrong and F gets right; `decode` on a `dev` subset against terms kept (top
# k by that ablation, k at random); the top 16 and 32 refitted in the LoRA arm's form; guard_proxy; one check and one commit of the top-32
# refit; out/components.json and out/components_rows.parquet. BG_PER_TASK, the subset's items per task (default 40); BG_REFIT, the refit's
# tokens:seed:lr (default 1500000:2:1e-4); BG_CAP default 1,000,000. Goal text v4 and no --beat: the script backend never reads it.
# `refit` is the components script's refit mode, infra/pg/bytegraft_components_refit_script.json, no LLM: three kept sets of P0's terms
# from a components run's rank (BG_COMPONENTS, that run's out/, default components_1's; its components.json and components_rows.parquet
# go to the kernel by --script-input), each refitted with BG_FITS in the LoRA arm's form, decode on that run's dev subset, three checks,
# one commit of the first set. BG_SETS: three of top<k> and random<k>:<seed> (random matched on N to top<k>), default
# top112,random32:0,random32:1 (components_2: does refitting P0 alone raise it; the top 32 against N-matched random 32 at equal tokens);
# BG_FITS tokens:seed:lr per fit, default 1500000:2:1e-4. The matched-tokens rerun of an editor run: BG_SETS top32,random32:0,random32:1
# and BG_FITS that run's own fit_terms calls in order. Start, dev rows and cap as `components`. Goal text v4: the script backend never reads it.
# The launch runs the script's own check of BG_SETS and BG_FITS (its lines marked "launch check") and launches nothing that check refuses.
# `compress` is an editor run on key BG_KEY with goal text v7 from a stored low-rank commit (BG_START, default the same commit as
# `components`), a head-to-head at a fixed size: the cap is read from the components run's result.json (BG_COMPONENTS, default
# components_1's out/), the N of its committed top-32 refit, and is not typed. BG_BEAT is required, a file in the repo built from that run
# with exactly this command, after copying its result.json, components.json, check/ and S_check/ to a local folder:
#     python studies/bytegraft/scripts/beat_from_run.py <that folder> --curve \
#       --name "the top 32 of P0's 112 rank-1 terms by single-term ablation, refitted in P0's form with 1,500,000 tokens (scripted run components_1)" \
#       --context "The comparison at this size is the scripted pruning of P0." > studies/bytegraft/results/components_1/beat.json
# The launch refuses a beat whose N is not the cap, whose curve is from another run, or whose name does not name that run.
# Environment:
#   BG_MOUNT  the editor's data folder, an S3 prefix ending in /; `attribution` is offered when the folder's attribution.json offers it.
#             Goal text v4 runs either way and names the folder only when one is given.
#   BG_S_CHECK an earlier editor run's out/ on the same smoke_7 check_r3 and the same S (an S3 prefix ending in /): its S rows on
#             `check` are used in place of that read (about 9 minutes), after the scorer checks that S and the items match.
#   BG_START  a patch folder to start from (an S3 prefix ending in /, such as an earlier run's out/commits/<n>/). Then also BG_C, three
#             numbers "C_F C_S C_P0" on smoke_7's `dev`; BG_CHAIN, one word naming the start for the goal text; and BG_DEV_ROWS, the
#             earlier run's out/ whose S and F `dev` rows go to the kernel's inputs (--dev-rows-from), since --dev-bases needs an empty start.
#   BG_NOTES  notes from earlier runs, a file in the repo or an S3 file (--notes); the goal text carries them. A repo file is copied to
#             the run's in/notes.md on S3 before launch.
#   BG_BEAT   explore only: the patch to beat for goal text v6, a JSON file in the repo or on S3 (--beat), default studies/bytegraft/results/explore_pre_1/beat.json;
#             a repo file is copied to the run's in/beat.json on S3 before launch
#             (explore_pre_1's fit); a run from a standing patch names that patch, as results/explore_pre_2/beat.json does for commit 3.
#   BG_CAP    the cap in stored numbers, default 10,000,000 (the 10^7 patch size: about 9 whole attention heads at 1,048,576 each, or
#             1,627 whole neurons at 6,144 each, or a mix).
#   BG_KEY    the Anthropic key, 1, 2 or 3, default 1.
# Arguments after the mode go to bytegraft_editor unchanged: a preflight adds --limit-dollars, --limit-turns and --limit-seconds; the full
# run adds none and has the allotment of SPEC §9.3 (10,800 kernel seconds at f 1.5, 250 turns, $25).
set -u
: "${BG_LOG:?set BG_LOG to a log file path}"
cd "$(git rev-parse --show-toplevel)"
RUN=$1; BACKEND=$2
W=models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer
PY="--route userns --python-kernel /opt/pg/venv-bg/bin/python --python-scorer /opt/pg/venv-bg/bin/python --python-loop /opt/pg/venv-bg/bin/python \
--venvs /opt/pg/venv-bg"
# The instance gets only infra/ and what else pg.py ships, so a repo file named by BG_BEAT or BG_NOTES goes to the run's in/ first
# (results/bytegraft/explore/matched_1m_2 died on --beat studies/..., 2026-11-09). An S3 path passes as it is; a missing file stops here.
# BG_DRY=1 uploads nothing and prints what it would upload.
to_s3() {
  case "$1" in s3://*) echo "$1"; return 0 ;; esac
  [ -f "$1" ] || { echo "launch_editor.sh: $1 does not exist; nothing launched" >&2; return 1; }
  if [ "${BG_DRY:-}" = 1 ]; then
    echo "launch_editor.sh: BG_DRY=1, would upload $1 to s3://pg-lineage-769063704696/$PREFIX/in/$2" >&2
  else
    aws s3 cp "$1" "s3://pg-lineage-769063704696/$PREFIX/in/$2" --profile fuelos --region us-east-1 --only-show-errors >&2 || return 1
  fi
  echo "s3://pg-lineage-769063704696/$PREFIX/in/$2"
}
if [ "$BACKEND" = explore ] || [ "$BACKEND" = matched ] || [ "$BACKEND" = reads ] || [ "$BACKEND" = components ] || [ "$BACKEND" = refit ] \
  || [ "$BACKEND" = compress ]; then
  B=s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1
  KEY=${BG_KEY:-1}
  LORA=s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out
  COMP=${BG_COMPONENTS:-s3://pg-lineage-769063704696/results/bytegraft/explore/components_1/out/}
  # the default start of components, refit and compress: the rank-1 LoRA commit; C_F and C_S from its r1_dev.json, C_P0 its commit's dev
  if { [ "$BACKEND" = components ] || [ "$BACKEND" = refit ] || [ "$BACKEND" = compress ]; } && [ -z "${BG_START:-}" ]; then
    BG_START=$LORA/commits/1/; BG_C=${BG_C:-48.58 15.25 35.08}; BG_CHAIN=${BG_CHAIN:-m1m_lora_lr1e-4_1}; BG_DEV_ROWS=${BG_DEV_ROWS:-$LORA/}
  fi
  if [ "$BACKEND" = explore ]; then
    WHO="--backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-$KEY --key-name key$KEY"; CAP=${BG_CAP:-10000000}
  elif [ "$BACKEND" = compress ]; then
    WHO="--backend anthropic --key-param /pg-lineage/bytegraft/anthropic-key-$KEY --key-name key$KEY"
    RESULT=$(aws s3 cp "${COMP%/}/result.json" - --profile fuelos --region us-east-1) || { echo "launch_editor.sh: no ${COMP%/}/result.json; nothing launched" >&2; exit 2; }
    CAP=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['N'])" "$RESULT")
    COMP_RUN=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['run'])" "$RESULT")
  elif [ "$BACKEND" = matched ]; then
    CAP=${BG_SIZE:-8537341}
    WHO="--backend script --script infra/pg/bytegraft_matched_grad_script.json --script-set SIZE=$CAP \
--script-set FITS=${BG_FITS:-2500000:0,1500000:0,1500000:1} --script-set ARM=${BG_ARM:-grad} --script-set SEED=${BG_SEED:-0} \
--script-set FP32=${BG_FP32:-0} --script-set KINDS=${BG_KINDS:-all} --script-set LAYERS=${BG_LAYERS:-all}"
  elif [ "$BACKEND" = components ]; then
    CAP=${BG_CAP:-1000000}
    WHO="--backend script --script infra/pg/bytegraft_components_script.json --script-set PER_TASK=${BG_PER_TASK:-40} \
--script-set REFIT=${BG_REFIT:-1500000:2:1e-4}"
  elif [ "$BACKEND" = refit ]; then
    CAP=${BG_CAP:-1000000}
    SETS=${BG_SETS:-top112,random32:0,random32:1}; FITS=${BG_FITS:-1500000:2:1e-4}
    # the script's own lines between "launch check from here" and "to here", run with SETS and FITS filled: what they refuse is not
    # launched (components_3 launched BG_SETS=top32, which the script's first cell refused on the instance, 2026-11-10)
    python3 -c "import json, sys; c = json.load(open(sys.argv[1]))[0]['python']; b = c.split('# launch check from here')[1].split(chr(10), 1)[1].split('# launch check to here')[0]; exec(b.replace('<<SETS>>', sys.argv[2]).replace('<<FITS>>', sys.argv[3]), {})" \
      infra/pg/bytegraft_components_refit_script.json "$SETS" "$FITS" \
      || { echo "launch_editor.sh: the refit script refuses BG_SETS=$SETS BG_FITS=$FITS (its assertion above); nothing launched" >&2; exit 2; }
    WHO="--backend script --script infra/pg/bytegraft_components_refit_script.json --script-set SETS=$SETS \
--script-set FITS=$FITS --script-input ${COMP%/}/components.json --script-input ${COMP%/}/components_rows.parquet"
  else
    CAP=${BG_CAP:-10000000}
    WHO="--backend script --script infra/pg/bytegraft_reads_script.json --script-set BLOCKS=${BG_BLOCKS:-0-3,4-7,8-11,12-15}"
  fi
  if [ -n "${BG_START:-}" ]; then
    read -r C_F C_S C_P0 <<< "${BG_C:?BG_START needs BG_C, three numbers C_F C_S C_P0}"
    START="--start-patch $BG_START --chain ${BG_CHAIN:?BG_START needs BG_CHAIN} --C-F $C_F --C-S $C_S --C-P0 $C_P0 \
--dev-rows-from ${BG_DEV_ROWS:?BG_START needs BG_DEV_ROWS}"
  elif [ "$BACKEND" = reads ] && [ -n "${BG_DEV_ROWS:-}" ]; then
    START="--dev-rows-from $BG_DEV_ROWS --chain none --C-F 0 --C-S 0 --C-P0 0"
  else
    START="--dev-bases --chain none --C-F 0 --C-S 0 --C-P0 0"
  fi
  PREFIX=results/bytegraft/explore/$RUN
  if [ "$BACKEND" = explore ]; then
    BEAT=$(to_s3 "${BG_BEAT:-studies/bytegraft/results/explore_pre_1/beat.json}" beat.json) || exit 2
    GOAL="--goal-version 6 --beat $BEAT"
  elif [ "$BACKEND" = compress ]; then
    : "${BG_BEAT:?compress needs BG_BEAT, the beat file built from the components run with the command in the header of this script}"
    [ -f "$BG_BEAT" ] || { echo "launch_editor.sh: compress takes BG_BEAT as a file in the repo, so it can be checked; $BG_BEAT is not one" >&2; exit 2; }
    python3 -c "import json, sys; b, cap, run = json.load(open(sys.argv[1])), int(sys.argv[2]), sys.argv[3]; ok = b[\"N\"] == cap and b.get(\"curve\", {}).get(\"run\") == run and run in b[\"name\"]; ok or sys.exit(\"launch_editor.sh: %s names N %s, curve run %s, name %r; the cap read from the result.json of %s is %s; build the beat from that run with the command in the header of this script; nothing launched\" % (sys.argv[1], b[\"N\"], b.get(\"curve\", {}).get(\"run\"), b[\"name\"], run, cap))" "$BG_BEAT" "$CAP" "$COMP_RUN" || exit 2
    BEAT=$(to_s3 "$BG_BEAT" beat.json) || exit 2
    GOAL="--goal-version 7 --beat $BEAT"
  else
    GOAL="--goal-version 4"       # matched, reads, components, refit: the script backend never reads the goal text; v4 names no patch to beat
  fi
  NOTES=
  if [ -n "${BG_NOTES:-}" ]; then NOTES=$(to_s3 "$BG_NOTES" notes.md) || exit 2; fi
  OPT="$GOAL${BG_MOUNT:+ --mount-s3 $BG_MOUNT}${BG_S_CHECK:+ --s-check-rows $BG_S_CHECK}${NOTES:+ --notes $NOTES}"
  ARGS=" --run $RUN $WHO $OPT $START --cap $CAP --check-s3 $B/scorer/check_r3.jsonl --season 1 --round 3 --eta 2.0 --t-dev 267 --t-fit 1560 \
--f 1.5 $PY --bank-s3 $B/ ${*:3}"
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
