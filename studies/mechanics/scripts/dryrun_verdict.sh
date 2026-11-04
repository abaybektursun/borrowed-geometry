#!/bin/bash
# MECHANICS offline scripts on the builder's dry-run bank (BUILD_NOTES_verdict.md). DRY RUN ONLY; no model, no API, no GPU.
#   bash studies/mechanics/scripts/dryrun_verdict.sh <dir> <tiny harvest stats dir>
# <dir> holds copies of the dry run's job outputs: A (planted head), B (no plant), A_no_samples; every fixture is written under <dir>, whose path
# must contain a 'dryrun' directory. Run from the worktree root.
set -u
D=$1; STATS=$2
P="python3 -I studies/mechanics/scripts"
V="$P/verdict_mechanics.py"
rm -rf $D/A/reader $D/A/reader_floors_bank $D/A/failing_input $D/A_incomplete
echo "### fixtures and the reader stage (A, the bank's floors; 10 controls per group: the tiny bank holds 30 sets)"
$P/dryrun_fabricate_mechanics.py audit --bank $D/A --out $D/audit_dry_A.json
$P/dryrun_fabricate_mechanics.py audit --bank $D/B --out $D/audit_dry_B.json
echo "### build_items, frozen floors"; $P/build_items.py --bank $D/A --stats $STATS --n-control 10 --dry-run 2>&1 | tail -1; echo "exit ${PIPESTATUS[0]}"
echo "### build_items --dry-run, bank floors"; $P/build_items.py --bank $D/A --stats $STATS --floors bank --n-control 10 --dry-run | grep -avE "^(- |Record A:|$)"; echo "exit ${PIPESTATUS[0]}"
echo "### build_items, bank floors"; $P/build_items.py --bank $D/A --stats $STATS --floors bank --n-control 10; echo "exit $?"
$P/dryrun_fabricate_mechanics.py labels --reader $D/A/reader_floors_bank
echo "### reader_verdict"; $P/reader_verdict.py --reader $D/A/reader_floors_bank; echo "exit $?"
echo "### reader_verdict, failing input"; $P/reader_verdict.py --reader $D/A/reader_floors_bank --failing-input labels_permuted; echo "exit $?"
echo "### verdict A, frozen floors"; $V --bank $D/A --audit $D/audit_dry_A.json; echo "exit $?"
echo "### verdict A, bank floors (dry-run demonstration)"; $V --bank $D/A --audit $D/audit_dry_A.json --floors bank; echo "exit $?"
echo "### verdict B (no planted head), frozen floors"; $V --bank $D/B --audit $D/audit_dry_B.json; echo "exit $?"
echo "### verdict A without samples/mechanics.jsonl"; $V --bank $D/A_no_samples --audit $D/audit_dry_A.json | tail -2; echo "exit ${PIPESTATUS[0]}"
echo "### verdict on an incomplete bank (heads.npz removed)"; cp -R $D/A $D/A_incomplete; rm $D/A_incomplete/heads.npz; $V --bank $D/A_incomplete --audit $D/audit_dry_A.json; echo "exit $?"
for fi in known_next_pole identity_one_neuron ablation_all_heads_one_layer detector_shuffled samples_missing R1_null_swap R3_flags_permuted; do
  for fl in frozen bank; do
    echo "### failing input $fi, floors $fl"; $V --bank $D/A --audit $D/audit_dry_A.json --floors $fl --failing-input $fi | grep -E "^(RULE R1|RULE R3|EXIT)"; echo "exit ${PIPESTATUS[0]}"
  done
done
U="uv run --no-project --with matplotlib --with numpy python studies/mechanics/scripts/figures_mechanics.py"
$U --bank $D/A --verdict $D/A/verdict_mechanics_floors_bank.json --png $D/A/figure_mechanics_floors_bank.png
$U --bank $D/A --png $D/A/figure_mechanics.png
$U --bank $D/B --png $D/B/figure_mechanics.png
