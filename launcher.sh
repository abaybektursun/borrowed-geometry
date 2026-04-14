#!/usr/bin/env bash
# Compute-box launcher loop. One instance per concurrent slot.
# Usage:
#   HOST=h100 SLOT=heavy AGENT=h100-heavy1 PY=~/gemma4/bin/python ./launcher.sh
set -u
: "${HOST:?set HOST}"
: "${SLOT:?set SLOT}"
: "${AGENT:=$(hostname)-$SLOT-$$}"
: "${PY:=python}"

cd "$(dirname "$0")"

while true; do
  git pull --rebase --autostash || { sleep 30; continue; }
  if ! line=$(AGENT="$AGENT" "$PY" orch.py claim --host "$HOST" --slot "$SLOT"); then
    sleep 60
    continue
  fi
  IFS=$'\t' read -r id cfg <<< "$line"
  echo "[$AGENT] running $id ($cfg)"
  if "$PY" -m src.train --config "$cfg" --device cuda; then
    "$PY" orch.py done "$id"
  else
    "$PY" orch.py fail "$id"
  fi
done
