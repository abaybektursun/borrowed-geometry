#!/usr/bin/env bash
# wire_4b: wire_4's arguments from the commit whose float32 gates (known answers 13, 15a, 8, 9, 20, 24c) read a fixed ceiling, with float64 as the check of the logic (wire_4_smollm2 stopped at 8 and 9 on float32 rounding); the service on SmolLM2-1.7B (LlamaForCausalLM, 24 layers of 32 heads), through LlamaHost
# (studies/bytegraft/NOTES_wire.md), a host kept unseen for the swarm: run once to pass the start-up checks and print the host
# alone's counts, then stopped; no search. No --exact-spec (no wiring is known): known answers 16 and 22 run on the host alone and the
# step counts_tied says counts are not yet tied to decodes; 23 and the map readout are not run. Row 0 is the config's bos_token_id.
# Usage: BG_LOG=<launcher log path> infra/aws_pg/launch/bytegraft/wire_4b_smollm2.sh      (BG_DRY=1 checks every argument, launches nothing)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${BG_LOG:?set BG_LOG to the launcher log path}"
PREFIX=results/bytegraft/bench/wire_4b_smollm2
U=s3://pg-lineage-769063704696
B=$U/results/bytegraft
bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_wire --type g6e.2xlarge,g6e.4xlarge --budget-min 360 \
  --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--HuggingFaceTB--SmolLM2-1.7B/snapshots/effd688a12921b4cc83e3312b6feb579f70f9c71,models--allenai--dolma2-tokenizer \
  --s3-prefix "$PREFIX" \
  --args " --out /work/out --host smollm2 --store $U/${PREFIX}_requests --control $U/$PREFIX --dev $B/bank/smoke_7/season_1/dev.jsonl --published $B/bank/smoke_7/season_1/published.jsonl --items-from $B/join/join_3/out/decodes.jsonl --ids-from $B/join/join_3/out/metrics.json --per-task 40 --fresh-from $B/pair/pair_1/out/metrics.json --cap 2000000 --questions $B/bank/jeopardy_1/out/jeopardy_items_5shot.jsonl"
R="--run $U/$PREFIX"
echo "ready when $PREFIX/out/metrics.json has the step known_answers (and host_alone: the host's decoded counts and the fit-item count); then, from the laptop:"
echo "  all pairs:  python -m infra.pg.bytegraft_wire_client pairs --out <pairs.json> --run $U/$PREFIX   (24 x 32 host heads x 256 F heads)"
echo "  sweep:      python -m infra.pg.bytegraft_wire_client sweep $U/${PREFIX}_requests <specs.json> $R --out <results.jsonl> [--chunk 2048]   (pairs [hl 0..23, hh 0..31, fl 0..15, fh] or with a scale)"
echo "  decode:     python -m infra.pg.bytegraft_wire_client decode $U/${PREFIX}_requests <specs.json> $R [--items check|select|test|fresh] [--compare <request id | store/responses/id.json>] --out <decodes.json>"
echo "  greedy:     python -m infra.pg.bytegraft_wire_client greedy $U/${PREFIX}_requests <candidates.json> $R [--start <spec.json>] [--by seq|exact|first|decode] [--items check|select]"
echo "  fetch:      python -m infra.pg.bytegraft_wire_client fetch $U/${PREFIX}_requests <request id> --out <response.json>"
echo "  top:        python -m infra.pg.bytegraft_wire_client top $U/$PREFIX 20"
echo "  stop:       python -m infra.pg.bytegraft_wire_client stop $U/$PREFIX ; wait: bash infra/aws_pg/bg_wait.sh $PREFIX 360"
