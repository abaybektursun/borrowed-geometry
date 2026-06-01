# Substrate Probe Protocol

## STATUS: Phase 1 CLOSED — Phase 2 OPEN (VLA-direct probes)

Phase 1 (text-based probes) converged on substrate L30-L35 ($2.50 spent, 5 probes).
Phase 2 (vision-action-direct probes) replaces Phase 1's text-based methodology.

**Key methodology pivot**: text-input probes are indirect proxies for VLA performance.
Direct measurement on VLA-like inputs (vision tokens, action prediction) gives stronger
signal at similar cost. Phase 2 probes designed to **directly test** whether text-derived
findings hold under vision-action inputs.



**Date:** 2026-05-18
**Branch:** `vla-plan`

## Purpose

Identify which parts of Google's Gemma 4 31B investment are useful for VLA. Extract them. Discard the rest.

**We don't train a competing big model. We mine Google's.**

## Probe philosophy

- Cheap probes first
- Follow signal, not pre-specified order
- $700 spend cap then force-commit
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
5. **No convergence after $700 spend cap** → force commit OR pivot framework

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

---

# Phase 2 — VLA-direct probes (new menu)

**Rationale**: text probes are proxies. Direct probes on vision-action inputs predict VLA training more reliably at similar cost.

## Tier 1 — direct VLA proxies

**P2.1 Vision-input separability** (~$5-10)
- Push LIBERO RGB images through Gemma 4 native vision tower → candidate slice
- Measure cross-image / cross-task variance of pooled final hidden states
- Direct vision-modality equivalent of P1.1b
- Answers: does L30-L35 win on vision input too, or was P1.1b a text artifact?

**P2.2 Linear action prediction probe** (~$15-30, HIGHEST LEVERAGE)
- LIBERO obs → frozen slice → mean-pool → linear(5376 → fast_vocab) → predict next FAST+ action token
- Train ~50K-param linear layer per slice candidate
- Compare action token prediction accuracy across L24-L29, L30-L35, L42-L47
- This is the closest possible test of VLA training success without doing P-Baseline
- ActDistill-inspired: per-layer action probes during distillation. Same principle for substrate selection.

## Tier 2 — mechanistic richer probes

**P2.3 Spatial-attention probe** (~$3-5)
- Push LIBERO RGB images through vision tower → measure if substrate's attention heads
  attend to SPATIALLY adjacent vision tokens (proxy for spatial reasoning)
- Adapts P0.1's TxtCopy framework to spatial structure

**P2.4 Task clustering** (~$3)
- Pool slice's outputs across 10 LIBERO-Spatial tasks → measure inter-task vs intra-task variance
- Higher inter/intra ratio = substrate naturally distinguishes tasks
- Predicts: easier downstream task disambiguation

**P2.5 CKA / Mutual Information probe** (optional, ~$2)
- Centered Kernel Alignment between slice outputs and action labels
- No training, pure kernel computation
- Quick second-opinion on Tier 1 probes

## Engineering prerequisites (apply to all P2.x)

| Component | Status |
|---|---|
| LIBERO HF dataset access on Modal | Need `pip install datasets` + fetch |
| Gemma 4 native vision tower load | Need `AutoModel.from_pretrained(...).vision_tower` |
| Image preprocessing (resize, normalize) | TBD: Gemma 4 expected format |
| FAST+ tokenizer for P2.2 actions | `physical-intelligence/fast` via AutoProcessor |

These engineering pieces are NOT throwaway — they're also needed for P-Baseline (Phase 3). Building once, using everywhere.

## Phase 2 budget

Hard cap: $100 of $700 probe-phase cap (consumes a fraction). Total Phase 1+2 budget should stay ~$150 max.

## Phase 2 decision rules

- All Tier 1 probes confirm L30-L35 → Phase 3 (P-Baseline) with high confidence
- Tier 1 probes invert ranking → revise [D1.1] substrate band
- Tier 1 probes show all slices roughly equal → architecture/interface matters more than substrate; minimize substrate cost (use single-layer)
- Vision input probe shows substrate doesn't respond to vision → architectural issue, deeper rethink

## What this addresses about Phase 1 limitations

| Phase 1 caveat | Phase 2 probe that fixes it |
|---|---|
| Text input ≠ VLA input | P2.1 (vision tokens) |
| TxtCopy may not be right primitive for robotics | P2.2 (action prediction directly) |
| Separability is a proxy, not target | P2.2 (target measured directly) |
| Single-layer probes skip upstream context | All P2.x probes use contiguous slices |
| Activation norms grow with depth artifact | P2.2 controls for this (linear probe normalizes) |
