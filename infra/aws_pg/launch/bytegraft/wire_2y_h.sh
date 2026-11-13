#!/usr/bin/env bash
# wire_2y: wire_2u_h's arguments on a fresh prefix, from the commit whose fit sets hold, beside the departing items, as many on which the host and F are right (wire_2u_h's search broke items H had right), and whose site maps leave the run's list and fit items out; wire_2t_h's arguments on a fresh prefix, from the commit whose fit items come only from the dev items before the check and select lists' (wire_2t_h stopped at known answer 7: spell had 29 qualifying of 100 and select's rule took a reserved item); wire_2r_h's arguments on a fresh prefix, from the commit whose score results take the host alone's share and exact on the path of the gains (wire_2q_h stopped on its first batched score request: KeyError kv_batch); wire_2p_h's arguments on the tasks spell and spell_inverse (GRAFT step 36, first half), from a commit with the balanced Yes or No fit and the oracle refused on spell (the review of 2828f39cb), with no --exact-spec (no wiring is known on these tasks: known answers 16 and 22 on the host alone, counts marked not tied to decodes); wire_2i's arguments; wire_2i: the wire scoring service on H that keeps every decoded item's row (out/decodes/<request id>.jsonl), with lenient read against the unstrictified gold on test and fresh and decodes compared with an earlier response; the controls and the readout of wire_readout_h.json (studies/bytegraft/NOTES_wire.md): known answers 17, 18 (the host), 1, 2a to 2c, 5 to 10 and 12 (diff_1 and
# diff_3h stored texts; the maps fitted as there), then score, decode, match and screen requests until stop.json or 20 idle minutes. The run's exact launch.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/wire_2y_h.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/wire_2y_h
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_wire --type g6e.2xlarge,g6e.4xlarge --budget-min 360 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--OLMo-2-0425-1B/snapshots/9d3e43659f00c17e6da23cf32333afd1fc39fa1a,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --host H --store $U/${PREFIX}_requests --control $U/$PREFIX --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --questions $B/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl --diff1-from $B/join/diff_1/out/decodes.jsonl --diff3h-from $B/join/diff_3h/out/decodes.jsonl --cap 2000000 --readout-specs infra/aws_pg/launch/bytegraft/wire_readout_h.json --tasks spell,spell_inverse --fresh-from $B/pair/pair_1/out/metrics.json"
R="--run $U/$PREFIX"
echo "ready when $PREFIX/out/metrics.json has the step known_answers (its seconds_per_scored_spec); then, from the laptop:"
echo "  sweep:      python -m infra.pg.bytegraft_wire_client sweep $U/${PREFIX}_requests <specs.json> $R --out <results.jsonl> [--chunk 2048]   (rerun the same line to resume)"
echo "  all pairs:  python -m infra.pg.bytegraft_wire_client pairs --out <pairs.json>   (65,536 single-pair specs, for sweep)"
echo "  decode:     python -m infra.pg.bytegraft_wire_client decode $U/${PREFIX}_requests <specs.json> $R [--items check|select|test|fresh] [--compare <request id | store/responses/id.json>] --out <decodes.json>"
echo "  match:      python -m infra.pg.bytegraft_wire_client match $U/${PREFIX}_requests $R --out <match.json>"
echo "  screen:     python -m infra.pg.bytegraft_wire_client screen $U/${PREFIX}_requests $R --out <screen.json>"
echo "  candidates: python -m infra.pg.bytegraft_wire_client candidates <match.json|screen.json> --of <F|S|F_no_bos|S_no_bos|F_last_line|S_last_line> (--k 3 | --top 50) --out <candidates.json>"
echo "  greedy:     python -m infra.pg.bytegraft_wire_client greedy $U/${PREFIX}_requests <candidates.json> $R [--start <spec.json>] [--by seq|exact|first|decode] [--items check|select]"
echo "  fetch:      python -m infra.pg.bytegraft_wire_client fetch $U/${PREFIX}_requests <request id> --out <response.json>   (every submitting command prints its request id first)"
echo "  top:        python -m infra.pg.bytegraft_wire_client top $U/$PREFIX 20"
echo "  stop:       python -m infra.pg.bytegraft_wire_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 360"
