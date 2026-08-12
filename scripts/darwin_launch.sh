#!/usr/bin/env bash
# DARWIN launcher — gate, stamp the shipped tree, then `pg run`.
# Usage: scripts/darwin_launch.sh <module> <s3-prefix-name> <instance-types> <budget-min> [job args…]
#
# The stamp must happen in the SAME invocation as the launch, or an atlas row could carry a sha
# that is not the sha of the code that produced it (§0.18 provenance rule).
#
# --no-weights is unconditional: DARWIN, like HUMBOLDT, fetches PG1/gemma-2b from the Hub inside
# the job via hf_setup() (the S3 weights plane holds the PaliGemma-2 set, not the PG1 set), so the
# 7-minute weights sync would move bytes no job reads.
set -euo pipefail
cd "$(dirname "$0")/.."

MODULE="$1"; NAME="$2"; TYPES="$3"; BUDGET="$4"; shift 4
ARGS="$*"

bash scripts/darwin_check.sh
python3 scripts/darwin_stamp.py >/dev/null
echo "[launch] stamped: $(python3 -c "import json;d=json.load(open('infra/pg/darwin_provenance.json'));print(d['commit_sha'][:12], 'dirty' if d['dirty'] else 'clean', d['tags_at_head'])")"

exec ./infra/aws_pg/pg run "$MODULE" \
    --args "$ARGS" \
    --type "$TYPES" \
    --no-weights \
    --s3-prefix "results/$NAME" \
    --budget-min "$BUDGET"
