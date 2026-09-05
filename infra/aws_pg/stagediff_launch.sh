#!/usr/bin/env bash
# STAGEDIFF wave launcher — every cell goes through `pg run` with a fresh S3 prefix, `--weights` naming only
# its model dir, `--budget-min`, `--json --detach`; a launch that hits the vCPU quota (4 × g6e.2xlarge) is
# retried every 60 s, which queues the excess cells behind the running ones. Usage (from the worktree root):
#   bash infra/aws_pg/stagediff_launch.sh w1 <attempt> [--bos-ablation]
#   bash infra/aws_pg/stagediff_launch.sh w2 <attempt> [dim_batch]
#   bash infra/aws_pg/stagediff_launch.sh w3 <attempt> <hop> <parent-fit-prefix[,prefix2]> <child-fit-prefix>
#   bash infra/aws_pg/stagediff_launch.sh poll <wave> <attempt> <cell> [cell ...]
set -uo pipefail
B=pg-lineage-769063704696
PG=./infra/aws_pg/pg
declare -A WDIR=( [C0]=models--Qwen--Qwen3-4B-Instruct-2507 [C1]=models--allenai--Molmo2-4B [C2]=models--allenai--Molmo2-ER
                  [C3]=models--allenai--MolmoAct2-Pretrain [C4]=models--allenai--MolmoAct2 [C5]=models--allenai--MolmoAct2-LIBERO
                  [C6]=models--allenai--MolmoAct2-DROID [P0]=models--Qwen--Qwen3-4B )
declare -A HOPP=( [H1]=C0 [H2]=C1 [H3]=C2 [H4]=C3 [H5]=C4 [H5p]=C4 )
declare -A HOPC=( [H1]=C1 [H2]=C2 [H3]=C3 [H4]=C4 [H5]=C5 [H5p]=C6 )

launch() {   # launch <name> <pg run args...>
  local name="$1"; shift
  for t in $(seq 1 120); do
    out=$($PG run "$@" --json --detach 2>&1 | tail -1)
    if echo "$out" | grep -q instance_id; then echo "$(date -u +%H:%M:%SZ) launched $name: $out"; return 0; fi
    echo "$(date -u +%H:%M:%SZ) $name waiting for a slot ($t): $(echo "$out" | tail -c 120)"; sleep 60
  done
  echo "GAVE UP $name"; return 1
}

cmd="${1:-}"; shift || true
case "$cmd" in
  w1)
    att="$1"; shift; extra="${1:-}"
    for c in ${W1_CELLS:-C0 C1 C2 C3 C4 C5 C6}; do
      budget=45; [ "$c" = C1 ] || [ "$c" = C2 ] && budget=55
      launch "bat-$c" infra.aws_pg.jobs.stagediff_battery --args " --ckpt $c $extra" --budget-min $budget \
        --weights "${WDIR[$c]}" --s3-prefix "results/stagediff/w1/bat-$c/$att"
    done ;;
  w2)
    att="$1"; shift; db="${1:-32}"
    for half in a b; do
      launch "fit-C0$half" infra.aws_pg.jobs.stagediff_fit --args " --ckpt C0 --corpus-half $half --dim-batch $db" --budget-min 100 \
        --weights "${WDIR[C0]}" --s3-prefix "results/stagediff/w2/fit-C0$half/$att"
    done
    for c in ${W2_CELLS:-C1 C2 C3 C4 C5 C6}; do
      budget=150; [ "$c" = C1 ] || [ "$c" = C2 ] && budget=160
      launch "fit-$c" infra.aws_pg.jobs.stagediff_fit --args " --ckpt $c --dim-batch $db" --budget-min $budget \
        --weights "${WDIR[$c]}" --s3-prefix "results/stagediff/w2/fit-$c/$att"
    done ;;
  w3)
    att="$1"; hop="$2"; pf="$3"; cf="$4"
    p="${HOPP[$hop]}"; c="${HOPC[$hop]}"
    launch "pair-$hop" infra.aws_pg.jobs.stagediff_pair --args " --hop $hop --parent-fit $pf --child-fit $cf" --budget-min 120 \
      --weights "${WDIR[$p]},${WDIR[$c]}" --s3-prefix "results/stagediff/w3/pair-$hop/$att" ;;
  poll)
    wave="$1"; att="$2"; shift 2; cells=("$@")
    for i in $(seq 1 240); do
      n=0; line=""
      for c in "${cells[@]}"; do
        s=$(aws s3 cp "s3://$B/results/stagediff/$wave/$c/$att/STATUS" - --profile fuelos --region us-east-1 2>/dev/null)
        if [ -n "$s" ]; then n=$((n+1)); line="$line $c:$s"; else line="$line $c:-"; fi
      done
      echo "$(date -u +%H:%M:%SZ) $n/${#cells[@]} $line"
      [ "$n" -eq "${#cells[@]}" ] && break
      running=$($PG ps 2>/dev/null | grep -c "running\|pending")
      if [ "$running" -eq 0 ]; then echo "no instances running but only $n STATUS files"; break; fi
      sleep 60
    done ;;
  *) echo "usage: $0 w1|w2|w3|poll ..."; exit 2 ;;
esac
