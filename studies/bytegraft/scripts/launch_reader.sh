#!/usr/bin/env bash
# The reader run (SPEC §8 "Reader run R-A" and "Reader controls"; scripts/READER_BRIEF.md) from the laptop: text in, text out, through
# the API, no GPU. One of the three runs on the editor's data folder of one round of one attempt.
#
#   BG_PYTHON=<python> bash studies/bytegraft/scripts/launch_reader.sh <attempt> <round> <reader|shuffled|mixed> <key: 1|2|3> \
#       <item-set folder> [--count-only]
#
# <python> is a Python 3.13 venv with anthropic, numpy, pandas and torch (HANDOFF.md §9); torch only because bytegraft_board imports it.
# The item-set folder is required and named on every launch, as for round 1 (stage A review C7), an S3 prefix ending in /, for example
# s3://pg-lineage-769063704696/results/bytegraft/bank/season_1/: its scorer/check_r1.jsonl to check_r5.jsonl hold every drawn check word
# and sentence, which the leak scan reads into the process (never onto disk) as build_mount does. A hit in any request text stops the run
# before any request is sent.
#
# Reads s3://.../results/bytegraft/round1/<attempt>/board/mount/R<round>/ (only the files of the brief's table are synced), writes
# locally to $TMPDIR/bytegraft_reader/<attempt>/R<round>/<run>/ and at the end to
# s3://.../results/bytegraft/reader/<attempt>/R<round>/<run>/. A run that stops in phase 1 keeps its job lines; launching it again with the
# same arguments sends only the neurons it lacks. A prefix that already holds files is refused: a fresh prefix per attempt.
# --count-only counts every request's input tokens with the count-tokens endpoint and prints the estimate; nothing is billed or pushed.
#
# Keys (infra/operations/credits/ANTHROPIC_KEYS.md): key 1 ANTHROPIC_API_KEY, key 2 ANTHROPIC_API_KEY_2, key 3 ANTHROPIC_API_KEY_3 (not in
# keys.env on 2026-11-08; HANDOFF.md §10). keys.env is loaded inside this script only and no value is printed. The last line printed is
# the row for the spend log in ANTHROPIC_KEYS.md; this script does not edit that file.
set -euo pipefail
: "${BG_PYTHON:?set BG_PYTHON to a Python 3.13 venv with anthropic, numpy, pandas and torch}"
cd "$(git rev-parse --show-toplevel)"
ATTEMPT=${1:?attempt}; ROUND=${2:?round}; RUN=${3:?run: reader, shuffled or mixed}; KEY=${4:?key: 1, 2 or 3}
BANK=${5:?the item-set folder, an S3 prefix ending in /}
case "$RUN" in reader|shuffled|mixed) ;; *) echo "run is reader, shuffled or mixed, not $RUN"; exit 2;; esac
case "$KEY" in 1) VAR=ANTHROPIC_API_KEY;; 2) VAR=ANTHROPIC_API_KEY_2;; 3) VAR=ANTHROPIC_API_KEY_3;; *) echo "key is 1, 2 or 3, not $KEY"; exit 2;; esac
case "$BANK" in s3://*/) ;; *) echo "the item-set folder is an S3 prefix ending in /, not $BANK"; exit 2;; esac
SEED=20261108   # the controls' seed, fixed here and written into each run's record
R=s3://pg-lineage-769063704696/results/bytegraft
OUT_S3=$R/reader/$ATTEMPT/R$ROUND/$RUN/
if aws s3 ls "$OUT_S3" --profile fuelos --region us-east-1 >/dev/null; then echo "$OUT_S3 already holds files: use a fresh attempt"; exit 2; fi
set -a; . ~/.config/interp_research/keys.env; set +a
if [ -z "${!VAR:-}" ]; then echo "$VAR is not set in ~/.config/interp_research/keys.env"; exit 2; fi
CHECKS=()
for k in 1 2 3 4 5; do CHECKS+=("${BANK}scorer/check_r$k.jsonl"); done
PYTHONPATH=. "$BG_PYTHON" -m infra.pg.bytegraft_reader --mount-s3 "$R/round1/$ATTEMPT/board/mount/R$ROUND/" --round "$ROUND" --run "$RUN" \
  --seed "$SEED" --key-env "$VAR" --key-name "key $KEY" --check-words "${CHECKS[@]}" \
  --out "${TMPDIR:-/tmp}/bytegraft_reader/$ATTEMPT/R$ROUND/$RUN" --out-s3 "$OUT_S3" "${@:6}"
