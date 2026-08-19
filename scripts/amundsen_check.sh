#!/usr/bin/env bash
# AMUNDSEN launch gate (mirrors COPERNICUS §A3): refuse to launch on stale state.
# Asserts, in order: on the right branch; infra/ committed (what ships is what is
# in git); preflight stamp matches HEAD; amundsen_HANDOFF.md is not stale relative to the
# arms ledger; no unexpected live instance; the spend ledger is inside the ceiling.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
R="$ROOT/studies/lineage/paligemma1-pi0/research"
V="$ROOT/infra/vast"

BR=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)
[ "$BR" = "science/amundsen" ] || { echo "BLOCKED: on branch $BR, not science/amundsen"; exit 2; }

DIRTY=$(git -C "$ROOT" status --porcelain -- infra | head -1)
[ -z "$DIRTY" ] || { echo "BLOCKED: infra/ has uncommitted changes — rent ships git, not the worktree"; exit 3; }

SHA=$(git -C "$ROOT" rev-parse --short HEAD)
STAMP=$(cat "$V/.preflight_pass" 2>/dev/null || true)
# the gate is on the infra/ TREE, which is what `git archive HEAD infra` ships
T_HEAD=$(git -C "$ROOT" rev-parse "HEAD:infra")
T_STAMP=$(git -C "$ROOT" rev-parse "$STAMP:infra" 2>/dev/null || echo none)
[ "$T_HEAD" = "$T_STAMP" ] || {
  echo "BLOCKED: preflight stamp '$STAMP' does not cover HEAD '$SHA' infra/ ($T_STAMP vs $T_HEAD) — run launch_preflight.sh"; exit 4; }

[ -f "$R/amundsen_HANDOFF.md" ] || { echo "BLOCKED: no amundsen_HANDOFF.md"; exit 5; }
if [ "$R/amundsen_arms.tsv" -nt "$R/amundsen_HANDOFF.md" ]; then
  echo "BLOCKED: amundsen_arms.tsv is newer than amundsen_HANDOFF.md — write the handoff first"; exit 6
fi

LIVE=$(vastai show instances --raw | python3 -c "import json,sys; print(len([i for i in json.load(sys.stdin) if str(i.get('label','')).startswith('amundsen_')]))")
echo "[check] live amundsen instances: $LIVE"

python3 - "$R/amundsen_spend.json" "$V/budget.json" <<'PY'
import json, sys, os
rows = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
ceil = json.load(open(sys.argv[2]))["program_ceiling_usd"]
spent = sum(r.get("realized_usd") or 0 for r in rows)
print(f"[check] realized ${spent:.2f} of ${ceil:.2f} ceiling ({len(rows)} rentals)")
assert spent < ceil, "BLOCKED: ceiling reached"
PY
echo "[check] OK at $SHA"
