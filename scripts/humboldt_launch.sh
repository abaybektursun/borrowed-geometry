#!/usr/bin/env bash
# HUMBOLDT launcher — stamp provenance into the shipped tree, then `pg run`.
# Usage: scripts/humboldt_launch.sh <module> <s3-prefix-name> <instance-types> <budget-min> [job args…]
# The stamp must happen in the SAME invocation as the launch, or an atlas row could carry a sha that
# is not the sha of the code that produced it (§0.12 provenance rule).
set -euo pipefail
cd "$(dirname "$0")/.."

MODULE="$1"; NAME="$2"; TYPES="$3"; BUDGET="$4"; shift 4
ARGS="$*"

bash scripts/humboldt_check.sh
python3 scripts/humboldt_stamp.py >/dev/null
echo "[launch] stamped: $(python3 -c "import json;d=json.load(open('infra/pg/humboldt_provenance.json'));print(d['commit_sha'][:12], 'dirty' if d['dirty'] else 'clean', d['tags_at_head'])")"

exec ./infra/aws_pg/pg run "$MODULE" \
    --args "$ARGS" \
    --type "$TYPES" \
    --no-weights \
    --s3-prefix "results/$NAME" \
    --budget-min "$BUDGET"
