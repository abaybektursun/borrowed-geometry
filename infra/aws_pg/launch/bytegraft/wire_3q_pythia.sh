#!/usr/bin/env bash
# wire_3q: wire_3p_pythia's arguments on a fresh prefix, from the commit whose fit sets hold, beside the departing items, as many on which the host and F are right (wire_2u_h's search broke items H had right), and whose site maps leave the run's list and fit items out; GRAFT step 42's session on contains_word: wire_3m_pythia's arguments on a fresh prefix, from the commit with the site part (a donor site through a ridge map fitted on ordinary prompts into a host site; known answers 27a to 27e at start); wire_3j_pythia's arguments on a fresh prefix, from the commit whose score results take the host alone's share and exact on the path of the gains (wire_2q_h stopped on its first batched score request: KeyError kv_batch); wire_3i_pythia's arguments on the tasks contains_word (GRAFT step 36, first half), from a commit with the balanced Yes or No fit and the oracle refused on spell (the review of 2828f39cb), with no --exact-spec (no wiring is known on these tasks: known answers 16 and 22 on the host alone, counts marked not tied to decodes); the 35-pair path decoded 3 of 120 select items, too few for known answer 22's right item), seq and exact by bytes, known answers 16 and 22, the count request, the idle stop at its 300 s default; out U and direct U through the map between the tokenizers; the service on Pythia 1.4B
# of 16 heads), through NeoXHost (studies/bytegraft/NOTES_wire.md): weights single pairs with scale only; known answers 1, 1b, 6, 7, 12,
# 13 (the identity pair at every layer), 14, 8 and 9; the host alone's decoded counts on check and select and the fit-item count at start.
# Row 0 is id 0 (<|endoftext|>). The run's exact launch.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/wire_3q_pythia.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/wire_3q_pythia
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_wire --type g6e.2xlarge,g6e.4xlarge --budget-min 360 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--EleutherAI--pythia-1.4b/snapshots/fedc38a16eea3bd36a96b906d78d11d2ce18ed79,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --host pythia --store $U/${PREFIX}_requests --control $U/$PREFIX --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --fresh-from $B/pair/pair_1/out/metrics.json --cap 2000000 --tasks contains_word --questions $B/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl"
R="--run $U/$PREFIX"
echo "ready when $PREFIX/out/metrics.json has the step known_answers (and host_alone: the host's decoded counts and the fit-item count); then, from the laptop:"
echo "  all pairs:  python -m infra.pg.bytegraft_wire_client pairs --out <pairs.json> --run $U/$PREFIX   (24 x 16 host heads x 256 F heads)"
echo "  sweep:      python -m infra.pg.bytegraft_wire_client sweep $U/${PREFIX}_requests <specs.json> $R --out <results.jsonl> [--chunk 2048]   (pairs [hl 0..23, hh, fl 0..15, fh] or with a scale)"
echo "  decode:     python -m infra.pg.bytegraft_wire_client decode $U/${PREFIX}_requests <specs.json> $R [--items check|select|test|fresh] [--compare <request id | store/responses/id.json>] --out <decodes.json>"
echo "  greedy:     python -m infra.pg.bytegraft_wire_client greedy $U/${PREFIX}_requests <candidates.json> $R [--start <spec.json>] [--by seq|exact|first|decode] [--items check|select]"
echo "  fetch:      python -m infra.pg.bytegraft_wire_client fetch $U/${PREFIX}_requests <request id> --out <response.json>"
echo "  top:        python -m infra.pg.bytegraft_wire_client top $U/$PREFIX 20"
echo "  stop:       python -m infra.pg.bytegraft_wire_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 360"
