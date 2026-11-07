# N2V state

Spec: `studies/next/07_PICKS/N2V_SPEC.md`. Offline gate: `studies/next/07_PICKS/N2V_OFFLINE_GATE.md`. Science:
`studies/next/n2v/JOURNAL.md`. Operations (at launch): `infra/aws_pg/operations/2026-11-<dd>_next_n2v.md`.

## Where it stands (2026-11-07)

- Freeze 1: tag `n2v-freeze-1` (annotated, tag object `76840b83d`) on commit `f977f93a3`, 2026-11-07T15:30:31Z; dry run
  `N2V_DRYRUN_OK`, 75 checks, 0 failed (`studies/next/n2v/offline_gate/dryrun_f1.log`).
- Freeze 1a: tag `n2v-freeze-1a` (tag object `baa19e63f`) on `cd628c8a8`, 2026-11-07T16:06:06Z (the coordinator, spec §0.6 item 8): parts core,fd,jvp, so G-VAL own has its prediction; job
  budget 700 min; hard kill 763 min. Dry run `N2V_DRYRUN_OK`, 76 checks (`studies/next/n2v/offline_gate/dryrun_f1a.log`).
- Projection (`studies/next/n2v/projection.json`): 6.53–9.78 GPU-h on one g6e.2xlarge ($14.63–21.91), 9,870 fp32 plain
  rows and 3,948 forward-mode rows; hard kill 763 min (1.3 × 9.78 h); the job's stop rule parks at 0.9 × 700 min.
- Inputs: `results/next_n2v/inputs/{units.json, n12_freeze.jsonl, n12_test.jsonl}` uploaded 2026-11-07T15:30Z and
  read back: 3 of 3 sha256 equal to `n2v_score.UNITS_SHA` and `N12_SHA`. `results/next_n2v/score-01/` holds nothing.
- Launch ordered by the coordinator on 2026-11-07 under the capacity rule below.

## The launch, exactly (run from `/Users/abaybektursun/projects/interp_research-bio2` on tag `n2v-freeze-1` or a later
## commit whose `git diff n2v-freeze-1 -- infra/` is empty)

Before: `./infra/aws_pg/pg ps` and `./infra/aws_pg/pg audit` (no stray instance; a free G slot: four g6e.2xlarge fit the
32-vCPU G quota); `results/next_n2v/score-01/` has no object version
(`aws s3api list-object-versions --bucket pg-lineage-769063704696 --prefix results/next_n2v/score-01 --profile fuelos --region us-east-1`);
`git status --porcelain --untracked-files=no` prints nothing under `infra/` (the launcher tars the working tree's
`infra/`).

```
B=s3://pg-lineage-769063704696
cd /Users/abaybektursun/projects/interp_research-bio2
aws s3 cp infra/aws_pg/steps/next_n2v_score-01.json $B/results/next_n2v/score-01/steps.json --profile fuelos --region us-east-1
```

The capacity rule (the coordinator, 2026-11-07: `--type g6e.2xlarge` only; every 180 s for six tries, then every 600 s
with no time limit; VcpuLimitExceeded and RequestLimitExceeded retried; any other launch error stops and is reported;
the script is `$SP/bio2/n2vl/launch/tries.sh`):

```
SP=/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/5fa97882-3e2c-4d6c-9dab-49b9a1604fdb/scratchpad
D=$SP/bio2/n2vl/launch; mkdir -p $D
n=0
while true; do
  n=$((n+1)); start=$(date -u +%s)
  echo "try $n start $(date -u -r $start +%Y-%m-%dT%H:%M:%SZ)" >> $D/tries.log
  ./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args " --steps-s3 s3://pg-lineage-769063704696/results/next_n2v/score-01/steps.json" \
      --no-weights --type g6e.2xlarge --s3-prefix results/next_n2v/score-01 --budget-min 763 --json --detach > $D/try$n.out 2>&1
  rc=$?
  echo "try $n end $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc last: $(tail -1 $D/try$n.out | cut -c1-300)" >> $D/tries.log
  if [ $rc -eq 0 ]; then echo "LAUNCHED on try $n"; cat $D/try$n.out; break; fi
  if ! grep -qE "VcpuLimitExceeded|RequestLimitExceeded" $D/try$n.out; then
    echo "OTHER LAUNCH ERROR on try $n"; tail -5 $D/try$n.out; break; fi
  if [ $n -lt 6 ]; then next=$((start + 180)); else next=$((start + 600)); fi
  now=$(date -u +%s); [ $next -gt $now ] && sleep $((next - now))
done
```

Watch every 120 s: `out/score/n2v/metrics.json`, `out/pipeline_status.json`, `STATUS`, the EC2 state; never `job.log`.
The first values to read: `gates.G_SAME`, `gates.INPUTS`, `gates.G_CORPUS`, `gates.K_A` (40 pairs within 1e-6 nats),
`gates.t14_G_FP32`, `gates.t14_G_CAUSAL`, `points.14.jvp_max_mem_gb`, `measured` (seconds per plain row; 1.18 center, 1.40 high), `projection`.

After `STATUS`: spec §7 steps 3–5 (freeze half first; `n2v freeze`; tag `n2v-freeze-2`; then the test half and the
verdict once).
