# HUMBOLDT — realised runbook (the exact commands, in order)

Every launch goes through `scripts/humboldt_launch.sh`, which (1) runs `scripts/humboldt_check.sh`
— py_compile + pyflakes + the core unit tests + the synthetic-atlas assembly test + step-manifest
validation, refusing to launch on failure — and (2) stamps `infra/pg/humboldt_provenance.json` with
the HEAD sha in the SAME invocation, so no atlas row can carry a sha that is not the sha of the code
that produced it. All jobs run `--no-weights` (the S3 weights cache holds PG2/gemma-2-2b; HUMBOLDT's
models come from HF).

```bash
export AWS_PROFILE=fuelos
L=./scripts/humboldt_launch.sh
B=s3://pg-lineage-769063704696

# --- pre-freeze -------------------------------------------------------------
$L infra.aws_pg.jobs.humboldt_corpus_probe humboldt_probe r7i.2xlarge  60 --run-id humboldt_probe

# --- freeze: tag humboldt-freeze --------------------------------------------

# --- A1 (the long pole: 24 checkpoints, fp64 Grams, 18 × 16384² eigendecompositions)
$L infra.aws_pg.jobs.humboldt_a1        humboldt_a1_smoke r7i.2xlarge  90 --smoke --skip-g2 --run-id humboldt_a1_smoke
$L infra.aws_pg.jobs.humboldt_a1        humboldt_a1       r7i.4xlarge 720 --run-id humboldt_a1

# --- Phase A (server-side pipeline: sequencing lives on EC2, never in a laptop poll loop)
aws s3 cp infra/aws_pg/humboldt_steps_phaseA_smoke.json $B/results/humboldt_pA_smoke/steps.json --region us-east-1
$L infra.aws_pg.jobs.pipeline humboldt_pA_smoke r7i.2xlarge 180 --steps-s3 $B/results/humboldt_pA_smoke/steps.json
aws s3 cp infra/aws_pg/humboldt_steps_phaseA.json       $B/results/humboldt_pA/steps.json --region us-east-1
$L infra.aws_pg.jobs.pipeline humboldt_pA       r7i.2xlarge 600 --steps-s3 $B/results/humboldt_pA/steps.json

# --- A5 (GPU, reach-gated; runs in the G quota, so it can overlap Phase A's Standard quota)
$L infra.aws_pg.jobs.humboldt_a5 humboldt_a5 g6e.8xlarge,p5.4xlarge 240 --run-id humboldt_a5

# --- offline gate (§9 step 6: the full Phase-B pipeline minus the forward)
$L infra.aws_pg.jobs.humboldt_offline_gate humboldt_offline r7i.2xlarge 120 --run-id humboldt_offline

# --- Phase B
aws s3 cp infra/aws_pg/humboldt_steps_phaseB_smoke.json $B/results/humboldt_pB_smoke/steps.json --region us-east-1
$L infra.aws_pg.jobs.pipeline humboldt_pB_smoke g6e.8xlarge,p5.4xlarge 180 --steps-s3 $B/results/humboldt_pB_smoke/steps.json
aws s3 cp infra/aws_pg/humboldt_steps_phaseB.json       $B/results/humboldt_pB/steps.json --region us-east-1
$L infra.aws_pg.jobs.pipeline humboldt_pB       g6e.8xlarge,p5.4xlarge 660 --steps-s3 $B/results/humboldt_pB/steps.json

# --- B2 (CPU, no new forwards) and the assembly
$L infra.aws_pg.jobs.humboldt_b2      humboldt_b2   r7i.2xlarge 240 --run-id humboldt_b2
$L infra.aws_pg.jobs.humboldt_figures humboldt_figs r7i.2xlarge 180 --run-id humboldt_figs


# --- validity self-audit (run before the critic pass, and by the critic)
aws s3 sync $B/humboldt /tmp/hum_arms --exclude "banks/*" --region us-east-1
PYTHONPATH=. python3 scripts/humboldt_verify.py --src /tmp/hum_arms --json out/verify.json
```

Artifacts land under `s3://pg-lineage-769063704696/humboldt/<run-id>/`; the bank library is
published once to `humboldt/banks/` by A1 and read by every downstream arm.

Quota note: `r7i.4xlarge` is 16 vCPU and saturates the Standard on-demand quota, so A1 runs alone.
GPU arms sit in the G/VT quota and can overlap CPU arms. §0.2.6 authorises the 4xlarge escape for
`down_proj`, whose 18 Grams are 38.7 GB in fp64 and do not fit a 2xlarge alongside two checkpoints.
