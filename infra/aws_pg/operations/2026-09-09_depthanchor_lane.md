# DEPTHANCHOR lane — instances, capacity, cost

Infrastructure only. The science is in `studies/depthanchor/`.

## Instance shape

`g6e.2xlarge` (one L40S, 48 GB) is the smallest that fits the job: `MolmoAct2-Think-LIBERO` at fp32 peaks
at **24.04 GB** of device memory (`preflight/12` `stages.model.cuda_max_memory_gb`), and the figures/refs
path adds Depth-Anything-V2 and the VQ-VAE. A 24 GB card (L4, A10G) does not fit fp32, and fp32 is the
card's own recommendation.

## Capacity

`2026-09-09 05:38Z` — `--type g6e.2xlarge,g6e.4xlarge` refused in every AZ
(`InsufficientInstanceCapacity` on both). The same command with
`g6e.2xlarge,g6e.4xlarge,g6e.8xlarge,g6e.12xlarge,g6e.16xlarge` launched a `g6e.2xlarge` two minutes
later. Pass the wider list by default; the launcher walks it in order and the extra names cost nothing
when the small one is available.

## Runs

| prefix | type | outcome | wall |
|---|---|---|---|
| `preflight/10` | g6e.2xlarge | killed at 3 min — two orientation bugs found in review before it could reach them | — |
| `preflight/11` | g6e.2xlarge | exit 1 in stage `g0`: CUDA illegal memory access on the first graph-enabled call after the latency stage's graph/eager alternation (SPEC A17) | 11 min |
| `preflight/12` | g6e.2xlarge | exit 0, `ready_for_gates` true, `ready_for_loop` false (1/5) | 21 min |
| `preflight/13` | g6e.2xlarge | the `vertical` stage and the four-transform loop sweep (A18) | — |

Per-call cost on this instance, eager: an injected call **0.87–0.90 s**, a generating call **4.7 s**
(`preflight/11` and `/12` `stages.latency`). Projected session cost at those rates: gates 0.64 h,
contrast 0.96 h. The launcher takes 1.6× the projection as `--budget-min`.
