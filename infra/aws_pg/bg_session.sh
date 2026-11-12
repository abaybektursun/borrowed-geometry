#!/usr/bin/env bash
# Launch one bytegraft wire session from a named commit, wait until it is ready, and print its gates.
# Usage: bash infra/aws_pg/bg_session.sh <session> <commit> <launch folder> <launch script> <work folder>
#   <session>        the run's name; its prefixes are results/bytegraft/bench/<session> and <session>_requests, and the launch script's
#                    PREFIX must be the first
#   <commit>         a commit hash (7 or more hex digits); the launch folder is checked out at it, detached
#   <launch folder>  a worktree of this repository with no changes; the launch runs from there
#   <launch script>  the launch script's path inside the launch folder (infra/aws_pg/launch/bytegraft/wire_2m_h.sh)
#   <work folder>    the session's local files go to <work folder>/<session>/: launch.log, launch.out, metrics_start.json
# Steps: the launch folder clean; detached checkout; HEAD verified; the script's PREFIX checked; both prefixes empty (an aws error is an
# error, not an empty prefix); launch; wait (20 s polls, 80 minutes at most) for the step known_answers in metrics.json, stopping when
# STATUS appears first (the run ended: its last steps are printed); the instance's commit (PG_GIT_SHA in the run's out/args.json) must be
# the one asked for, else the session is stopped (stop.json) and this exits 1; then the gates that are not true, and every step's name
# with its scalar fields, nested names joined by dots (no step name is assumed).
set -euo pipefail
SESSION=${1:?usage: bg_session.sh <session> <commit> <launch folder> <launch script> <work folder>}
COMMIT=${2:?commit}; LAUNCH=${3:?launch folder}; SCRIPT=${4:?launch script}; WORK=${5:?work folder}
A=(--profile fuelos --region us-east-1)
B=s3://pg-lineage-769063704696/results/bytegraft/bench
RUN=$B/$SESSION; W=$WORK/$SESSION
mkdir -p "$W"
cd "$LAUNCH"
[ -z "$(git status --short)" ] || { echo "LAUNCH FOLDER NOT CLEAN"; git status --short | head -5; exit 1; }
git checkout -q --detach "$COMMIT"
case "$(git rev-parse HEAD)" in "$COMMIT"*) ;; *) echo "HEAD IS NOT $COMMIT"; exit 1 ;; esac
grep -q "^PREFIX=results/bytegraft/bench/$SESSION\$" "$SCRIPT" || { echo "$SCRIPT DOES NOT WRITE TO results/bytegraft/bench/$SESSION"; exit 1; }
export AWS_PROFILE=fuelos AWS_DEFAULT_REGION=us-east-1 PYTHONPATH=.
for p in "$SESSION" "${SESSION}_requests"; do
  rc=0; out=$(aws s3 ls "$B/$p/" "${A[@]}" 2>"$W/ls.err") || rc=$?
  if [ "$rc" = 0 ] && [ -n "$out" ]; then echo "PREFIX $p NOT EMPTY"; exit 1; fi
  if [ "$rc" != 0 ] && { [ "$rc" != 1 ] || [ -n "$out" ] || [ -s "$W/ls.err" ]; }; then echo "aws s3 ls $B/$p/ FAILED (exit $rc): $(head -c 300 "$W/ls.err")"; exit 2; fi
done
echo "launching $SESSION from $(git rev-parse --short=9 HEAD) at $(date -u +%H:%M:%SZ)"
BG_LOG=$W/launch.log bash "$SCRIPT" > "$W/launch.out" 2>&1 || { echo "LAUNCH FAILED"; tail -8 "$W/launch.out"; exit 1; }
grep -m1 "instance_id" "$W/launch.out" | cut -c1-140 || true
ready=0
for i in $(seq 1 240); do
  if aws s3 cp "$RUN/out/metrics.json" - "${A[@]}" 2>/dev/null | python3 -c "import json,sys; m=json.load(sys.stdin); sys.exit(0 if 'known_answers' in m.get('steps',{}) else 1)" 2>/dev/null; then
    echo "ready $(date -u +%H:%M:%SZ)"; ready=1; break
  fi
  if aws s3 ls "$RUN/STATUS" "${A[@]}" >/dev/null 2>&1; then
    echo "STATUS appeared before ready: $(aws s3 cp "$RUN/STATUS" - "${A[@]}" | head -c 300)"
    aws s3 cp "$RUN/out/metrics.json" - "${A[@]}" 2>/dev/null | python3 -c "
import json, sys
st = json.load(sys.stdin)['steps']; print('last steps:', list(st)[-4:]); print(json.dumps(st[list(st)[-1]])[:1800])" || true
    exit 1
  fi
  /bin/sleep 20
done
[ "$ready" = 1 ] || { echo "NOT READY after 80 minutes"; exit 1; }
aws s3 cp "$RUN/out/metrics.json" "$W/metrics_start.json" --only-show-errors "${A[@]}"
aws s3 cp "$RUN/out/args.json" "$W/args.json" --only-show-errors "${A[@]}" || { echo "NO args.json at $RUN/out: the instance's commit is not confirmed"; exit 1; }
sha=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('PG_GIT_SHA'))" "$W/args.json")
echo "instance commit: $sha (asked: $COMMIT)"
case "$sha" in
  *-dirty|None) ok=0 ;;
  *) case "$COMMIT" in "$sha"*) ok=1 ;; *) case "$sha" in "$COMMIT"*) ok=1 ;; *) ok=0 ;; esac ;; esac ;;
esac
if [ "$ok" != 1 ]; then
  echo "THE INSTANCE RUNS $sha, NOT $COMMIT: stopping the session"
  echo '{}' | aws s3 cp - "$RUN/stop.json" --only-show-errors "${A[@]}"
  exit 1
fi
python3 - "$W/metrics_start.json" <<'PY'
import json, sys
st = json.load(open(sys.argv[1]))["steps"]
print("gates not true:", [k for k, v in st["known_answers"]["gates"].items() if v is not True] or "none", "| gates:", len(st["known_answers"]["gates"]))


def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f"{pre}{k}.")
        elif not isinstance(v, list):
            yield f"{pre}{k}={round(v, 4) if isinstance(v, float) else v}"
for name, step in st.items():
    print(f"{name}: " + ", ".join(flat(step) if isinstance(step, dict) else [str(step)])[:600])
PY
