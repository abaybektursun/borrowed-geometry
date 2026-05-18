# Substrate Probe Protocol

**Date:** 2026-05-18
**Branch:** `vla-plan`

## Purpose

Identify which parts of Google's Gemma 4 31B investment are useful for VLA. Extract them. Discard the rest.

**We don't train a competing big model. We mine Google's.**

## Probe philosophy

- Cheap probes first
- Follow signal, not pre-specified order
- $700 / 3-week cap then force-commit
- Each probe ≤ $200, most ≤ $80

## Probe menu

### Tier 0 — zero new code (run first)

**P0.1 Robot-domain text probe** (~$20)
- Reuse paper's `scripts/text_probe.py` machinery
- Swap 16-sentence English corpus → ~95 robot-domain English sentences
- Output: per-head TxtCopy/Induction/PrevToken scores on robot text
- Question: do named heads (L26.28, L27.28, L27.2, L27.3) retain top ranks on robot domain?
- If yes → cross-modality named-head story extends to robotics naturally
- If no → need new mechanism for robot primitives, more probing needed

### Tier 1 — light data engineering

**P1.1 Layer activation probe on LIBERO observations** (~$80)
- Load LIBERO RGB images + state vectors (~100 episodes, ~10k frames)
- Forward pass through Gemma 4 31B (vision tower + decoder)
- Capture per-layer activations L0-L59
- Score per layer: activation norm, variance, separability (linear probe accuracy on task labels)
- Question: which layers respond to robot vision+state?
- Output: candidate layer band for VLA slice

**P1.2 Per-head ablation on LIBERO single task** (~$80)
- Train minimal interface on LIBERO pick-place (1 task, small data, single seed)
- Zero-ablate each head in candidate layer band
- Measure Δ on task success
- Question: which heads are LeRobot-relevant motor heads?

### Tier 2 — proper experiments

**P2.1 Substrate vs random baseline (NC1 control)** (~$100)
- Frozen Gemma 4 31B L24-L29 + thin linear + FAST+ on LIBERO-Spatial
- Same with random-init Gemma slice
- Question: does substrate carry load on vision-action task?
- Kill criteria: <10pt gap → substrate not load-bearing for LeRobot

**P2.2 Vision encoder probe** (~$120)
- Native Gemma 4 vision tower vs SigLIP-2 vs DINOv2 → same downstream pipeline
- Question: does native vision actually beat substitutes on robot tasks?

**P2.3 Layer slice ablation** (~$200)
- Sweep slice configs: L24-L29, L25-L29, L26-L28, L26 alone, L27 alone, L24 alone
- Question: minimum substrate for LeRobot manipulation?

**P2.4 Cherry-pick probe** (~$120)
- Non-contiguous head selection: keep only top-K heads from P1.2, zero rest
- Pareto: # heads kept vs performance
- Question: how sparse is the load-bearing substrate?

### Tier 3 — directional follow-ups (run only if Tier 0-2 finds signal)

**P3.1 Stability under noise** (~$160)
- Inject sensor noise at varied levels into LIBERO observations
- Measure substrate-vs-random gap as function of noise
- Question: does substrate stability widen with noise (cheap-hardware case)?

**P3.2 Sample efficiency curves** (~$160)
- Train at 1h/5h/20h/100h LIBERO-task data with vs without substrate
- Question: how much data does substrate replace?

**P3.3 Compression probe via SVD** (~$40)
- Per-matrix SVD on Q/K/V/O in candidate layers
- Identify low-rank substructure usable for compression
- Question: can we further reduce trainable params?

## Decision rules

After each probe:
1. **Strong signal in direction X** → run 1-2 follow-ups in X
2. **Null signal** → switch probe type, don't repeat
3. **Conflicting signals** → cheap verification probe
4. **Probes converge on extraction recipe** → commit to training phase
5. **No convergence after 3 weeks OR $700** → force commit OR pivot framework

## Output: substrate extraction recipe

When probe phase commits, output:
- Layer set (contiguous slice or cherry-picked combination)
- Head set (keep top-K, zero rest, OR keep all)
- Vision encoder choice (native vs substitute)
- Smallest configuration retaining >80% capability
- Estimated params: trainable + frozen
- FLOPs per inference

This recipe → drives foundational training run.

## Probe execution standards

- Modal H100 (most powerful, fastest turnaround)
- Each probe writes results JSON to `results/vla_probes/{date}_{probe_id}/`
- Each probe appends to `research/2026-05-18_probe_log.md`
- Reuse paper code where possible (`src/per_head_extractor.py`, `src/backbone.py`, `scripts/text_probe.py`, `src/mechanism_snapshot.py`)

## Reuse map

| Probe | Reuse from |
|---|---|
| P0.1 robot text | `scripts/text_probe.py` (paper machinery) |
| P1.1 layer activation | `src/mechanism_snapshot.py` (per-layer hooks) |
| P1.2 head ablation | `scripts/head_ablation.py` (paper code) |
| P2.* training | `src/agents/gemma_iql.py` patterns + new VLA interface |
| P3.3 SVD | new minimal code |

## Ordering rule

Run P0.1 first. Always. Cheapest informative probe. Tells us if existing named-head story transfers to robot domain.
