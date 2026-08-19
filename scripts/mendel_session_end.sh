#!/usr/bin/env bash
# MENDEL session end. Writes the completion report and THEN the handoff, in that order.
#
# The order is the mechanism, not a habit: scripts/mendel_check.sh refuses the next session's
# first launch unless MENDEL_HANDOFF.md exists and is NEWER than the completion report. Writing
# them in this order makes a stale handoff impossible to produce by running this script, and a
# handoff written by hand out of band is what the freshness check is there to catch.
#
# Usage: bash scripts/mendel_session_end.sh <session-number> "<exact next action>"
set -euo pipefail
cd "$(dirname "$0")/.."
N="${1:?session number required}"
NEXT="${2:?exact next action required}"
R=studies/lineage/paligemma1-pi0/research

python3 scripts/mendel_report.py --write || true    # exit 1 on defects; the report is still written
LINE=$(python3 scripts/mendel_report.py | head -1)

cat > "$R/MENDEL_HANDOFF.md" <<HANDOFF
# MENDEL — handoff after session $N

**$LINE**

Written by \`scripts/mendel_session_end.sh\` at $(date -u +%Y-%m-%dT%H:%M:%SZ), commit
\`$(git rev-parse HEAD)\` on \`$(git rev-parse --abbrev-ref HEAD)\`.

## Roster

\`\`\`
$(python3 scripts/mendel_report.py | tail -n +3)
\`\`\`

## Exact next action

$NEXT

## Resume steps

1. \`cd ../ntm-frozen-gemma-mendel && git status --porcelain\` — must be clean before any launch;
   \`pg run\` tars the WORKING TREE, so a dirty tree ships code no commit contains.
2. \`bash scripts/mendel_check.sh\` — py_compile, pyflakes, the 23-row roster, and the dry-run gate.
3. \`./infra/aws_pg/pg ps\` — the Standard quota is 16 vCPU, so at most TWO r7i.2xlarge jobs run
   concurrently; a third fails with VcpuLimitExceeded.
4. \`python3 scripts/mendel_stamp.py\` immediately before each launch, in the same step.
5. Poll \`out/metrics.json\`, never \`job.log\`.

## Open jobs

$(./infra/aws_pg/pg ps 2>/dev/null | tail -n +2 || echo "  (pg ps unavailable)")

## Where things live

- freeze record: \`$R/2026-08-19_mendel_freeze.md\` (amendments A1–A12)
- science journal: \`$R/2026-08-19_mendel_journal.md\` (append-only; predictions before scoring)
- arm ledger: \`$R/mendel_arms.tsv\` · banked artifacts: \`$R/mendel/\`
- infrastructure log: \`infra/aws_pg/operations/mendel/OPERATIONS.md\` (never the journal)
HANDOFF

touch "$R/MENDEL_HANDOFF.md"
echo "[session-end] wrote $R/mendel_completion_report.json then $R/MENDEL_HANDOFF.md"
echo "[session-end] $LINE"
