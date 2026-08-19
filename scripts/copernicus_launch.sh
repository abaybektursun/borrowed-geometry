#!/usr/bin/env bash
# COPERNICUS launcher (adapted from scripts/mercator_launch.sh; §14.2 reuse ledger (h))
# COPERNICUS launcher — gate, stamp the shipped tree, then `pg run`.
# Usage: scripts/copernicus_launch.sh <module> <s3-prefix-name> <instance-types> <budget-min> [args…]
#
# The stamp happens in the SAME invocation as the launch, or an atlas row could carry a sha that is
# not the sha of the code that produced it (§0.22 provenance rule; DARWIN journal D41 is the
# standing example, and §0.2.7 requires launching ONLY through this script for that reason).
#
# --no-weights is unconditional: COPERNICUS, like DARWIN and HUMBOLDT, fetches PG1/gemma-2b from the
# Hub inside the job via hf_setup() (the S3 weights plane holds the PaliGemma-2 set, not the PG1
# set), so the 7-minute weights sync would move bytes no job reads.
set -euo pipefail
cd "$(dirname "$0")/.."

MODULE="$1"; NAME="$2"; TYPES="$3"; BUDGET="$4"; shift 4
ARGS="$*"

# A SINGLE g6e SIZE IS NOT A LAUNCH PLAN. `InsufficientInstanceCapacity` on one size in every AZ is
# routine; the sizes are separate capacity pools, so a one-element list turns a transient shortage
# into a refused launch that a human has to notice. Expanding to the house fallback order costs
# nothing when the first choice is available (the launcher takes the first that launches, instantly
# skipping the misses) and costs a re-invocation when it is not. Caught when M-4 was refused on
# g6e.2xlarge across all six AZs (journal 2026-08-15).
case "$TYPES" in
    *,*) : ;;                                        # already a list; the caller chose deliberately
    g6e.2xlarge)  TYPES="g6e.2xlarge,g6e.xlarge,g6e.4xlarge" ;;
    g6e.xlarge)   TYPES="g6e.xlarge,g6e.2xlarge,g6e.4xlarge" ;;
    g6e.4xlarge)  TYPES="g6e.4xlarge,g6e.8xlarge" ;;
esac

# STAMP BEFORE CHECK: copernicus_check.sh refuses a stamp that does not match HEAD, so the stamp has
# to be written first — and that ordering is the point, since the gate then verifies the stamp this
# launch will actually ship rather than whatever a previous launch left behind.
python3 scripts/copernicus_stamp.py >/dev/null
bash scripts/copernicus_check.sh
# §0.2.7: H100 is CloudTrail-verified inaccessible (0/105) and p5 only adds retry latency before
# the inevitable g6e fallback, so a forbidden family in --type is refused at the launcher.
PYTHONPATH=. .pgvenv/bin/python -c "
import sys
from infra.pg import mercator_core as M
M.check_instance_types(sys.argv[1])" "$TYPES"
# PREFIX COLLISION IS A DATA-LOSS BUG, NOT A NAMING NUISANCE. Every job writes atlas.jsonl,
# gates.json and surprise_log.* under its prefix, so relaunching into a prefix that already
# finished silently shadows another arm's artifacts with this one's. It also fools `pg watch`,
# which sees the OLD STATUS and reports success in zero seconds. S3 versioning means the bytes
# survive, but "the latest version of this arm's atlas belongs to a different arm" is exactly the
# provenance failure §0.18 exists to prevent. Caught the hard way: M-A3 stage 2 launched into
# stage 1's prefix (journal 2026-08-15 defect D20).
if aws s3 ls "s3://pg-lineage-769063704696/results/$NAME/STATUS" \
       --profile fuelos --region us-east-1 >/dev/null 2>&1; then
    echo "[launch] REFUSED: results/$NAME already holds a finished run (STATUS present)." >&2
    echo "         Pick a new prefix, or delete the marker deliberately if this is a rerun:" >&2
    echo "         aws s3 rm s3://pg-lineage-769063704696/results/$NAME/STATUS --profile fuelos --region us-east-1" >&2
    exit 1
fi
# A RUNNING JOB HAS NO STATUS YET, so the check above does not see it — and a retrying queue driver
# will happily launch a SECOND instance into the prefix of a job that is merely slow. That is the
# same D20 data loss as a finished-prefix collision, arriving by a different door: two instances
# writing one atlas, and whichever finishes last wins. Caught with two instances live on
# results/copernicus_wpb2, one 0.60h in and one 0.02h in.
#
# `job.log` is the marker because `run_job.sh` streams it from the moment the instance boots: a
# prefix that was merely STAGED (a steps.json uploaded by hand) does not have one, so this refuses
# exactly the in-flight and died-without-STATUS cases and never a fresh launch.
if aws s3 ls "s3://pg-lineage-769063704696/results/$NAME/job.log" \
       --profile fuelos --region us-east-1 >/dev/null 2>&1; then
    echo "[launch] REFUSED: results/$NAME already has a job.log — a run is in flight there, or" >&2
    echo "         one died without writing a STATUS. Launching now would put two instances in" >&2
    echo "         one prefix. Check it, then pick a new prefix:" >&2
    echo "         ./infra/aws_pg/pg reconcile" >&2
    exit 1
fi

# A LAUNCH FROM A DIRTY TREE CANNOT BE REPRODUCED FROM ITS OWN SHA. `pg run` tars the working
# tree, so a job launched while `infra/` has uncommitted edits ships code that the recorded commit
# does not contain — the stamp discloses `dirty: true`, which makes the row honest and the run
# still unreproducible. Background launch drivers hit this constantly because they fire while
# editing is in progress, so the refusal is here rather than in a habit.
DIRTY_INFRA="$(git status --porcelain -- infra scripts | head -20)"
if [ -n "$DIRTY_INFRA" ]; then
    echo "[launch] REFUSED: uncommitted changes under infra/ or scripts/ — a job launched now" >&2
    echo "         would ship code its recorded commit does not contain. Commit first:" >&2
    echo "$DIRTY_INFRA" >&2
    exit 1
fi

# CLAIM THE PREFIX BEFORE LAUNCHING. The STATUS and job.log checks above are time-of-check to
# time-of-use: `pg run` takes tens of seconds to boot an instance and minutes more before
# run_job.sh writes the first job.log, so two launches inside that window both pass every check and
# both proceed. That is not hypothetical — results/copernicus_recensus6 got TWO instances 37 seconds
# apart, the same two-instances-one-prefix data loss M-D50 was written to stop, arriving through
# the race M-D50 did not close (M-D98).
#
# The claim marker shrinks the window from minutes to the round-trip of one PUT. S3 has no
# compare-and-swap, so this is not a lock and does not pretend to be; it is the difference between
# a window a human can lose a run in and one they cannot hit by hand.
CLAIM="s3://pg-lineage-769063704696/results/$NAME/CLAIM"
if aws s3 ls "$CLAIM" --profile fuelos --region us-east-1 >/dev/null 2>&1; then
    echo "[launch] REFUSED: results/$NAME is already CLAIMED by another launch in flight." >&2
    echo "         If that launch died before booting, clear it deliberately:" >&2
    echo "         aws s3 rm $CLAIM --profile fuelos --region us-east-1" >&2
    exit 1
fi
printf 'claimed %s by pid %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$$" \
    | aws s3 cp - "$CLAIM" --profile fuelos --region us-east-1 >/dev/null

echo "[launch] stamped: $(python3 -c "import json;d=json.load(open('infra/pg/copernicus_provenance.json'));print(d['commit_sha'][:12], 'dirty' if d['dirty'] else 'clean', d['tags_at_head'])")"

# COPERNICUS_DETACH=1 returns after the LAUNCH instead of watching to completion. A queue driver
# must not block for a job's entire lifetime — the first version did, so eight queued items meant
# eight sequential job-lifetimes and most of the queue never started. Completion handling is
# `pg reconcile` plus the launchd heartbeat, which is where it belongs.
DETACH_FLAG=""
[ "${COPERNICUS_DETACH:-0}" = "1" ] && DETACH_FLAG="--detach"

# NOT `exec`. A CLAIM THAT IS NEVER RELEASED TURNS ONE CAPACITY ERROR INTO A BRICKED PREFIX.
# The claim above is written before `pg run`, which is the whole point — the race it closes is the
# gap between the checks and the instance appearing. But `pg run` can fail for reasons that have
# nothing to do with another launcher: `VcpuLimitExceeded` when a quota bucket is full is routine
# and expected. With `exec`, the shell is replaced and nothing can run afterwards, so the marker
# survives a launch that never happened and every later attempt at that prefix is refused until a
# human deletes it by hand. Observed immediately: the r7i Standard bucket was full (another
# project's instance held half of it), the launch failed, and the retry on g6e was refused by the
# corpse of the failed attempt (M-D102).
#
# A failed launch releases its own claim. A SUCCESSFUL one keeps it: from then on the prefix is
# legitimately taken, and `job.log` takes over as the in-flight marker.
# `set -e` WOULD ABORT HERE ON A FAILED LAUNCH, before the claim-release below ever runs — which
# is how a capacity failure leaves a corpse that refuses every later attempt at the prefix. The
# inherited script had the release written but unreachable for exactly this reason. Disable the
# errexit around the launch so the cleanup is actually reached.
set +e
./infra/aws_pg/pg run "$MODULE" \
    --args "$ARGS" \
    --type "$TYPES" \
    --no-weights \
    --s3-prefix "results/$NAME" \
    --budget-min "$BUDGET" $DETACH_FLAG
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
    aws s3 rm "$CLAIM" --profile fuelos --region us-east-1 >/dev/null 2>&1
    echo "[launch] pg run exited $rc — CLAIM released, results/$NAME is free to retry" >&2
fi
exit "$rc"
