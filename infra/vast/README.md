# SHACKLETON vast.ai infra — zero GPU-billed waste

## The three billing facts this design is built on (docs.vast.ai, checked 2026-08-16)

1. **GPU $/hr is billed only in the `running` state.** The `loading` state (docker image
   pull + extraction) is NOT billed as GPU time. Storage is billed from creation
   ($/GB/month, cents), bandwidth per GB at the host's rate (most hosts: $0).
2. **Stopped instances keep billing storage.** We DESTROY, never stop.
3. **Interruptible instances**: paused when outbid; disk kept; the onstart script re-runs
   automatically on restart — which is exactly our resume path.

## Consequence: bake everything into the image

Model weights, pinned deps, repo code, and corpora are ALL baked into per-rental-group
docker images pushed to ECR (us-east-1, same account as the pg bucket). The host pulls
the image during unbilled `loading`; when billing starts the instance goes straight to
measurement. Billed non-compute time = seconds of asserts + small artifact uploads.

- Base image: the current `vastai/pytorch` template tag (host-cached → fast load),
  pinned by digest at build time into the image manifest.
- Weights ride as one docker layer per shard file (parallel pull, under registry layer
  caps). Layer order: pip deps → weights (stable) → repo code (volatile, tiny) — a code
  fix rebuilds/pushes only the last small layer.
- Images are built on an ephemeral self-terminating EC2 builder in us-east-1
  (HF → EC2 → ECR is fast and costs us nothing from the $50).

## Files

| file | role |
|---|---|
| `gen_dockerfile.py` | emits the Dockerfile (per-shard COPY layers, deps, code) |
| `build_image.sh` | EC2-side: HF download → build → push ECR → image manifest to S3 |
| `launch_builder.sh` | local: launches the self-terminating EC2 builder |
| `lifecycle.sh` | in-image onstart: trap-destroy, asserts, cells, log upload |
| `run_cells.py` | resume-aware cell dispatcher; per-cell S3 bank + checksum + verify |
| `cells/` | cell modules (`run(cell, out_dir)` contract); `smoke_stats` runs first |
| `controller.py` | local: plan (offer search) / rent / watch / ledger / kill |
| `rehearse.sh` | §9.1 offline gate: local container, pythia-70m, kill+resume test |
| `manifests/` | one JSON per rental: gpu query, image, disk, ordered cells |

## Offer filter (why each term exists)

`verified=true reliability>0.98 inet_down_cost<=0.0001 inet_up_cost<=0.0001` —
bandwidth-charging hosts would bill the (large) image pull bytes; we only rent hosts
where bytes are free. `inet_down>=200` keeps the unbilled loading phase reasonable
(wall clock only). No geolocation filter: geography costs wall clock, not dollars,
and dropping it halved $/hr in the 2026-08-16 pool. `storage_cost<=0.30` caps the
cents. GPU RAM / num_gpus / cuda_vers / disk come from the rental manifest.

## Runbook (per rental)

```bash
# once per model group (off-meter, EC2):
bash launch_builder.sh r_v1_14b            # builds+pushes image, manifest → S3

# per rental (local):
python3 controller.py plan  manifests/r_v1_14b.json          # pick an offer
python3 controller.py rent  manifests/r_v1_14b.json OFFER_ID [--bid 0.40]
python3 controller.py watch                                   # poll until done
python3 controller.py ledger                                  # realized $ → spend ledger
```

Everything on the instance is autonomous: smoke cell first (a failed smoke self-destroys
for cents), per-cell banking (a preemption loses ≤1 cell), verify-then-destroy.
