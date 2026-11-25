#!/usr/bin/env bash
# AUDIT h2: every run's driver, in order, then the table. Usage: run_all.sh <scratch data dir> <bank dir> <code root>
# <scratch data dir> holds the S3 copies (s3/<part>/<run>/{metrics.json,decodes.jsonl}, s3/join/map_1/decodes.jsonl,
# s3/explore/explore_pre_3/F_dev/items.parquet) and sel/ (run_select.py's inputs); <bank dir> holds published.jsonl and dev.jsonl.
set -euo pipefail
A=$1; B=$2; C=$3; H=$(cd "$(dirname "$0")" && pwd); S=$A/s3
cd "$H"
python3 -I run_join_1.py "$H" "$C" $S/join/join_1/decodes.jsonl $S/join/join_1/metrics.json $B/dev.jsonl $S/explore/explore_pre_3/F_dev/items.parquet join_1.json
for r in join_2 join_3 join_4 srows_1 dist_1; do
  python3 -I run_$r.py "$H" "$C" $S/join/$r/decodes.jsonl $S/join/$r/metrics.json $B/published.jsonl $r.json
done
python3 -I run_pair_1.py "$H" "$C" $S/pair/pair_1/decodes.jsonl $S/pair/pair_1/metrics.json $B/published.jsonl pair_1.json
python3 -I run_diff_1.py "$C" $S/join/diff_1/decodes.jsonl $S/join/diff_1/metrics.json $S/join/map_1/decodes.jsonl $S/join/join_3/metrics.json $B/published.jsonl diff_1.json
python3 -I run_diff_2a.py "$C" $S/join/diff_2a/decodes.jsonl $S/join/diff_2a/metrics.json $S/join/diff_1/decodes.jsonl $S/pair/pair_1/metrics.json $S/join/join_3/metrics.json $B/published.jsonl diff_2a.json
python3 -I run_diff_2b.py "$C" $S/join/diff_2b/decodes.jsonl $S/join/diff_2b/metrics.json $S/join/diff_1/decodes.jsonl $S/join/join_3/metrics.json $B/published.jsonl diff_2b.json
python3 -I run_diff_3m.py "$C" $S/join/diff_3m/decodes.jsonl $S/join/diff_3m/metrics.json $S/join/join_4/decodes.jsonl $S/join/join_3/metrics.json $B/published.jsonl diff_3m.json
python3 -I run_diff_3h.py "$C" $S/join/diff_3h/decodes.jsonl $S/join/diff_3h/metrics.json $S/join/diff_2b/decodes.jsonl $S/join/join_3/metrics.json $B/published.jsonl diff_3h.json
python3 -I run_diff_4.py "$C" $S/join/diff_4/decodes.jsonl $S/join/diff_4/metrics.json $S/join/diff_3h/decodes.jsonl $S/pair/pair_1/metrics.json $B/published.jsonl diff_4.json
python3 -I run_chain_2.py "$C" $S/chain/chain_2/decodes.jsonl $S/chain/chain_2/metrics.json $S/join/join_3/metrics.json $B/published.jsonl chain_2.json
for s in select_1 select_2 select_3; do python3 -I run_select.py $s "$C" $A/sel $s.json; done
python3 -I h2_table.py . h2_table.json > h2_table.txt
