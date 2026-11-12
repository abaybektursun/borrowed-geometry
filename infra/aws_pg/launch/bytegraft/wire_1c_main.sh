#!/usr/bin/env bash
# wire_1c: wire_1 relaunched from the prefix-cache and batch commit; the wire scoring service on main (studies/bytegraft/NOTES_wire.md): known answers 1, 3 (select_1's reference scores), 4, 5 to 10
# (route_1's w_only texts), then score, decode, match and screen requests until stop.json or 20 idle minutes. The run's exact launch.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/wire_1c_main.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/wire_1c_main
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_wire --type g6e.2xlarge,g6e.4xlarge --budget-min 180 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --host main --store $U/${PREFIX}_requests --control $U/$PREFIX --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --references-from $B/bench/select_1/out/references.json --route1-from $B/route/route_1/out/decodes.jsonl --cap 2000000 --idle-s 1200"
R="--run $U/$PREFIX"
echo "ready when $PREFIX/out/metrics.json has the step known_answers (its seconds_per_scored_spec); then, from the laptop:"
echo "  sweep:      python -m infra.pg.bytegraft_wire_client sweep $U/${PREFIX}_requests <specs.json> $R --out <results.jsonl> [--chunk 2048]   (rerun the same line to resume)"
echo "  all pairs:  python -m infra.pg.bytegraft_wire_client pairs --out <pairs.json>   (65,536 single-pair specs, for sweep)"
echo "  decode:     python -m infra.pg.bytegraft_wire_client decode $U/${PREFIX}_requests <specs.json> $R [--items check|select] --out <decodes.json>"
echo "  match:      python -m infra.pg.bytegraft_wire_client match $U/${PREFIX}_requests $R --out <match.json>"
echo "  screen:     python -m infra.pg.bytegraft_wire_client screen $U/${PREFIX}_requests $R --out <screen.json>"
echo "  candidates: python -m infra.pg.bytegraft_wire_client candidates <match.json|screen.json> --of <F|S|F_no_bos|S_no_bos|F_last_line|S_last_line> (--k 3 | --top 50) --out <candidates.json>"
echo "  greedy:     python -m infra.pg.bytegraft_wire_client greedy $U/${PREFIX}_requests <candidates.json> $R [--start <spec.json>] [--by score|decode] [--items check|select]"
echo "  top:        python -m infra.pg.bytegraft_wire_client top $U/$PREFIX 20"
echo "  stop:       python -m infra.pg.bytegraft_wire_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 180"
