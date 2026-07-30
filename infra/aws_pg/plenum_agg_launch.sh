#!/usr/bin/env bash
# Launch a full PLENUM aggregation on a CPU box, reading every shard straight from S3.
#
# `plenum_aggregate._load` accepts s3:// URIs, so nothing is staged locally — which matters because
# the bank set is now ~30 shards and the control plane is a laptop that has already hit ENOSPC once.
#
# The shard list is EXPLICIT rather than globbed. A glob would silently pick up a future prefix whose
# item sample differs, and the aggregate's poolability assertion would then fire far from the cause.
#
#   ./infra/aws_pg/plenum_agg_launch.sh <s3-suffix> [half]
set -eu
cd "$(dirname "$0")/../.."
SUF="${1:?usage: plenum_agg_launch.sh <s3-suffix> [half]}"
HALF="${2:-full}"
B=s3://pg-lineage-769063704696/results

FC=""
for k in plenum_fcg_a plenum_fcg_b plenum_fcg_c plenum_fcg_d plenum_fcg_pol \
         plenum_fcg_cap_a plenum_fcg_cap_b plenum_fcg_cap_c \
         plenum_fcgu_ft-tallyqa plenum_fcgu_ft-textcaps plenum_fcgu_ft-textvqa \
         plenum_fcgu_ft-vizwizvqa plenum_fcgu_ft-vqav2 plenum_fcgu_ft-widgetcap \
         plenum_fcpol_pi0 plenum_fcpol_pi05 plenum_fcpol_u3 plenum_fcpol_u4 \
         plenum_fcsyn_rand_dec plenum_fcsyn_stitch0; do
  FC="$FC $B/$k/out/fc_banks.json"
done

GEN=""
for k in plenum_gen_a plenum_gen_b plenum_gen_c plenum_gen_d plenum_gen_pol \
         plenum_gen_pol_pi0 plenum_gen_pol_pi05 plenum_gen_pol_rand_dec \
         plenum_gen_pol_stitch0 plenum_gen_pol_u3 plenum_gen_pol_u4; do
  GEN="$GEN $B/$k/out/fc_banks.json"
done

# Census: EVERY shard. plenum_census_exp carries the action-expert absolute census and PG1's own
# self-reference row, neither of which any earlier shard had.
CEN=""
for k in plenum_census plenum_census2 plenum_census3 plenum_census_syn plenum_census_exp; do
  CEN="$CEN $B/$k/out/metrics.json"
done

# SAE: the gemma-2b text stream is its own run, so a single-file flag would drop a stream.
SAE=""
for k in plenum_sae plenum_sae2 plenum_sae_g2b2; do
  SAE="$SAE $B/$k/out/metrics.json"
done

CTL=""
for k in plenum_ctl_b2 plenum_ctl_u3c; do
  if aws s3 ls "$B/$k/out/metrics.json" --profile fuelos >/dev/null 2>&1; then
    CTL="$CTL $B/$k/out/metrics.json"
  fi
done

TEXT=""
for k in plenum_text_a plenum_text_b plenum_text_pol plenum_text_g2b; do
  if aws s3 ls "$B/$k/out/text_banks.json" --profile fuelos >/dev/null 2>&1; then
    TEXT="$TEXT $B/$k/out/text_banks.json"
  fi
done

ARGS="--half $HALF --fc$FC --gen$GEN --census$CEN --sae$SAE"
[ -n "$CTL" ]  && ARGS="$ARGS --control$CTL"
[ -n "$TEXT" ] && ARGS="$ARGS --text$TEXT"
ARGS="$ARGS --patch $B/plenum_patch/out/metrics.json"
ARGS="$ARGS --predictions $B/plenum_freeze2/out/plenum_predictions.json"

echo "[agg] launching $SUF (half=$HALF)"
echo "[agg] control shards:${CTL:- none}"
echo "[agg] text shards:${TEXT:- none}"
exec ./infra/aws_pg/pg run infra.aws_pg.jobs.plenum_aggregate --type r7i.4xlarge --no-weights \
  --args "$ARGS" --s3-prefix "results/$SUF" --budget-min 180 --detach --json
