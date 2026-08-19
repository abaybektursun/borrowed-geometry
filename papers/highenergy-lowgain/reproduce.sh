#!/usr/bin/env bash
# Reproduce every figure and the PDF of "High Energy, Low Gain" from banked artifacts.
#
# Two modes:
#   ./reproduce.sh            figures + PDF from the artifacts already in this repository
#   ./reproduce.sh --fetch    additionally re-download the banked run outputs from S3 and
#                             verify each one against the content hash in artifacts_manifest.json
#
# --fetch needs read access to s3://pg-lineage-769063704696 (AWS profile `fuelos`, us-east-1);
# without it the repository copies are used, which is what a reader outside the project gets.
set -euo pipefail
cd "$(dirname "$0")"

BUCKET=pg-lineage-769063704696
ART=../../studies/lineage/paligemma1-pi0/research

if [[ "${1:-}" == "--fetch" ]]; then
  echo "== re-fetching banked run outputs from S3 =="
  fetch() { # <s3-key> <local-name>
    aws s3 cp "s3://$BUCKET/$1" "$ART/$2" --region us-east-1 --profile fuelos --only-show-errors
    echo "  fetched $2"
  }
  fetch results/gutenberg_gba_v2/out/gutenberg_gba_overlap.json    gutenberg_gba_overlap.json
  fetch results/gutenberg_gb1_v2/out/gutenberg_gb1_verdict.json    gutenberg_gb1_verdict.json
  fetch results/gutenberg_gb1_v2/out/gb1_arm_shares.json           gutenberg_gb1_arm_shares.json
  fetch results/gutenberg_gb1_v2/out/gb1_act_gate.json             gutenberg_gb1_act_gate.json
  fetch results/gutenberg_gb2_v2/out/gutenberg_gb2_reader_gain.json gutenberg_gb2_reader_gain.json
  fetch results/gutenberg_gb5/out/gutenberg_gb5_rmsnorm.json       gutenberg_gb5_rmsnorm.json
  echo "== verifying content hashes against the manifest =="
  python3 - <<'PY'
import hashlib, json, pathlib, sys
m = json.loads(pathlib.Path("artifacts_manifest.json").read_text())
repo = pathlib.Path("../..").resolve()
bad = 0
for row in m["local_artifacts"]:
    p = repo / row["path"]
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = (h == row["sha256"])
    print(f"  {'OK  ' if ok else 'FAIL'} {row['path']}")
    bad += (not ok)
sys.exit(1 if bad else 0)
PY
fi

echo "== regenerating the artifact manifest (fails if the paper cites anything unresolvable) =="
python3 make_manifest.py --check

echo "== regenerating figures from the banked verdict JSONs =="
make figures

echo "== building the PDF =="
make draft

echo
echo "done: out/draft.pdf"
echo "note: 'make arxiv' is the public target and refuses to build while any dagger marker"
echo "      remains in DRAFT.md (see Appendix F for what is still open)."
