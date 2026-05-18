# Open Robot Data Pipeline — May 2026 Aggregation Strategy

**Date:** 2026-05-18
**Branch:** `vla-plan`
**Status:** Plan, not yet executed

## Goal

Aggregate ~10k action-labeled hours of open robot data into a single LeRobot v3 corpus on Agent 4 L40S server. Used as foundational training mix once probe phase commits to architecture.

## Sources (priority order, by load-bearing-ness)

| Source | Trajectories | Hours | Format | License | Priority |
|---|---:|---:|---|---|---|
| **OXE** (60 sub-datasets) | ~1M | ~3000 | RLDS | mostly CC-BY/Apache | 1 (core) |
| **DROID** | 76k | 350 | LeRobot v2 | MIT | 1 (high quality) |
| **BridgeData V2** | 60k | ~100 | RLDS | CC-BY 4.0 | 2 (in OXE) |
| **RoboMIND** | 107k | ~300 | HDF5 + RLDS bridge | CC-BY academic | 2 |
| **RH20T** | 110k | not stated | LeRobot | CC-BY | 3 (heavy tactile) |
| **AgiBot World Beta** | 1M | 2976 | LeRobot HDF5 | **CC BY-NC-SA** | 4 (license tax) |
| **Mobile ALOHA** | 350 | ~10-20 | LeRobot | MIT | 5 (bimanual) |
| **AIRoA MoMa** | 25k | 94 | LeRobot v2.1 | open | 5 (mobile manip) |
| **Humanoid Everyday** | 260 tasks | unknown | TBD | CC-BY academic | 6 (humanoid) |
| **LeRobot community (HF)** | 15k datasets | thousands | LeRobot v3 mostly | mixed | filter later |

## Ego-video co-training corpus (action-free, latent action pretraining)

| Source | Hours | License |
|---|---:|---|
| Ego4D | 3670 | research license |
| EgoExo4D | 1422 | research license |
| EPIC-Kitchens-100 | 100 | CC-BY-NC 4.0 |
| Something-Something v2 | ~75 | research license |

Total: ~5300 hours action-free. LAPA-style latent action pretraining.

## Format target: LeRobot v3

Standard from October 2025 release.
- Parquet for states/actions/proprio
- AV1/MP4 for cameras
- HuggingFace Datasets compatible
- Native FSDP + Flash Attention support
- Streaming-friendly

Use **OpenVLA `prismatic` loader** at scale per Pi maintainer's recommendation — LeRobot loader chokes at distributed pretrain scale.

## Conversion pipeline

```
RLDS sources (OXE, BridgeV2)         ─┐
                                       │
HDF5 sources (AgiBot, RoboMIND)      ─┤─→ LeRobot v3 unified mirror
                                       │     │
LeRobot v2 sources (DROID, AIRoA)    ─┘     │
                                              ↓
                                    Per-source quality filter
                                              ↓
                                    n^0.43 weighted mix
                                              ↓
                                    OpenVLA loader for training
```

## Storage strategy

- **Agent 4 L40S (54.210.7.55, /opt/dlami/nvme/ntm/repo)**: preprocessing host. Local NVMe ~3-7 TB available. Convert chunked.
- **Modal volume `ntm-vla-data`** (new): canonical LeRobot v3 mirror, ~10-15 TB after dedup + compression. ~$0.20/GB/mo = $2-3k/mo if held — only spin up during training phase.
- **HuggingFace streaming**: primary path during foundation training. Modal volume = cache of active shards only.
- **AgiBot Beta (44 TB raw)**: skip mirror unless include-in-mix decision made. Stream from HF if used.

## Filter rules (per source)

- **OXE sub-datasets**: drop those with avg episode <5s (too short for VLA chunking).
- **DROID**: drop trajectories with proprio drift >5cm (sensor errors).
- **RoboMIND**: keep all — has explicit failure annotations useful for RECAP.
- **AgiBot Beta**: filter to subtasks with language annotations only.
- **LeRobot community**: require ≥100 episodes per dataset, RGB-resolution ≥256², license whitelist (Apache, CC-BY).

## Action tokenization (downstream)

- **FAST+** universal tokenizer (drop-in HF AutoProcessor)
- ~1M trajectory-trained, cross-embodiment vocabulary
- Generated tokens compatible with any 6-DoF or bimanual robot
- LeRobot v3 actions → FAST+ tokens via single pass per dataset

## License-conditional tracks

Two-track strategy:

**Track A (permissive only)**: OXE + DROID + BridgeV2 + RT-1 + RoboMIND + RH20T + Mobile ALOHA + AIRoA + community whitelist
- ~5-7k hours
- Commercial-friendly (Apache, MIT, CC-BY)
- Default training mix

**Track B (NC included)**: Track A + AgiBot Beta
- ~10k hours total
- Includes NC license → derivative model restricted to research only
- Use only if explicit research-only release path

## Compute estimate for conversion

- OXE → LeRobot v3: ~3-7 GPU-days on L40S (one-time)
- DROID: already LeRobot v2, one-pass v2→v3 upgrade, ~12 GPU-h
- AgiBot Beta (if used): ~5 GPU-days, mostly disk I/O
- Total preprocessing: ~10-20 GPU-days on Agent 4 L40S. Doesn't burn Modal credits.

## Data replay validation step

Before any foundational training run, **physically replay sub-sample of converted trajectories on XLE / LeRobot SO-100 hardware**. Catches:
- Kinematic infeasibility (joint limits, reach envelope)
- Async camera-to-joint timestamps
- Action-space mismatch (PWM vs velocity vs torque)
- Failed converted episodes

Sample: 10 episodes per source × ~10 sources = 100 episodes physical replay. ~2 hours hands-on.

## Next actions

1. [ ] Reserve Agent 4 L40S disk for conversion (~15 TB)
2. [ ] Set up OpenVLA `prismatic` loader in Modal image (parallel pip install)
3. [ ] Download OXE shard catalog → identify priority sub-datasets
4. [ ] Convert DROID v2→v3 first (smallest high-quality set, fastest path to test pipeline)
5. [ ] Begin OXE conversion in background after DROID validated
6. [ ] Defer AgiBot Beta until track decision made
