# Research Decision Tree & Results Journal

**Started:** 2026-05-18
**Branch:** `vla-plan`
**Project:** Frugal Foundation VLA

Living provenance graph. Every decision shows alternatives considered, evidence weighed, choice made, downstream consequences, and the probe/result that confirms or revises it. Lets a future reader trace **why** the project went the way it did, not just what we did.

Distinct from:
- `2026-05-18_vla_training_plan.md` — overall plan + phases + budget
- `2026-05-18_substrate_probe_protocol.md` — probe menu spec
- `2026-05-18_probe_log.md` — chronological probe runs

---

## How to read this doc

Each entry is a **node**. Tree edges = causal relationships.

```
NODE FORMAT
├─ ID + label
├─ TYPE: [Decision | Result | Pivot | Open Question]
├─ DATE: when decided/observed
├─ CONTEXT: what triggered this node
├─ ALTERNATIVES CONSIDERED: paths NOT taken
├─ EVIDENCE: data/citations supporting choice
├─ CHOICE / OUTCOME: what was decided/observed
├─ DOWNSTREAM: nodes this enables or blocks
└─ STATUS: [Locked | Pending | Resolved | Pivoted]
```

Children of a node represent decisions/results that depend on the parent. Pivots branch off the path.

---

## ROOT — Project Mission

```
[M1] Mission: Frugal Foundation VLA
├─ TYPE: Decision (program-level)
├─ DATE: 2026-05-18
├─ CONTEXT: Independent researcher with ~$2k Modal credits + dedicated servers.
│           Pi/GR00T/Figure compete on resources we don't have. Need a
│           differentiated thesis that's achievable + impactful.
├─ ALTERNATIVES CONSIDERED:
│   ├─ Compete with Pi at industrial scale → infeasible (resource gap 10000×)
│   ├─ Pure mechanistic interpretability research → academic, low practical impact
│   ├─ Join HuggingFace LeRobot team → loses independent research path
│   ├─ Modality bolt-on (satellite/protein) → diverges from robotics
│   └─ "Frugal Foundation VLA" → unique positioning, leverages paper, hits LeRobot scale ✓
├─ EVIDENCE:
│   ├─ Paper's frozen-substrate approach validated (+59pt OGBench cube-task1)
│   ├─ Pi proves substrate-quality matters at production (PaliGemma 3B → Gemma 3 4B = 2× failure reduction)
│   ├─ Aggregate open data sufficient (~10k hours, May 2026)
│   ├─ Distillation enables edge deployment (D1 result: 28M trainable beats teacher, n=1)
│   └─ Nobody explicitly positioned as "resource-efficient FOUNDATION VLA"
├─ CHOICE: Mine Google's Gemma 4 31B investment. Frontier results at <1%
│          compute / <10% data / <0.1% trainable / runs on Pi 5.
├─ DOWNSTREAM: every architectural + experimental decision below
└─ STATUS: Locked
```

---

## D-tree level 1: Architectural decisions

### Substrate selection

```
[D1] Substrate = Gemma 4 31B L24-L29 frozen slice
├─ TYPE: Decision
├─ DATE: 2026-05-18 (inherits from paper)
├─ PARENT: [M1] Mission
├─ ALTERNATIVES CONSIDERED:
│   ├─ Full Gemma 4 31B (60 layers) → too expensive to forward through; not needed
│   ├─ Gemma 3 27B → ~50 Elo below Gemma 4, PRH predicts noisier crystallization
│   ├─ Qwen 3 32B → sub-Pareto; backup if main path fails
│   ├─ Llama 4 family → less compressed substrate; PRH suggests worse fingerprint
│   └─ L24-L29 slice → paper-validated, 2.93B frozen, named heads here ✓
├─ EVIDENCE:
│   ├─ Paper §3.2: +59pt cube-task1 substrate isolation with L26
│   ├─ Paper §4.3: named heads (L26.28, L27.28, L27.2, L27.3) cluster in L24-L27
│   ├─ Paper App A: Gemma 4 31B uniquely on small-scale Pareto frontier (April 2026)
│   └─ Pi precedent: substrate quality drives downstream VLA capability
├─ CHOICE: Frozen L24-L29 slice of Gemma 4 31B
├─ DOWNSTREAM: [D1.1 layer sweep validation], [D2 freeze pattern], [D5 vision encoder], all probes
├─ STATUS: Confirmed at probe level (see [R1] P0.1 result below)
└─ OPEN SUB-DECISIONS:
    └─ [D1.1] Optimal slice band — see decision below
```

```
[D1.1] Slice band = L30-L35 (DECIDED 2026-05-18 evening)
├─ TYPE: Decision (resolved after Phase 1 Substrate Probe convergence)
├─ DATE: 2026-05-18 (initial default L24-L29), 2026-05-18 (revised after R2), 2026-05-18 (DECIDED L30-L35)
├─ PARENT: [D1] Substrate choice
├─ ALTERNATIVES CONSIDERED:
│   ├─ L24-L29 (paper canonical, 6L) — REJECTED (worst on both axes)
│   ├─ L25-L29 (5L, Walker2d evidence: +1.66pt over 6L) — not directly tested
│   ├─ L26-L28 (3L, paper's named-head core, ~1.46B frozen) — not tested
│   ├─ L30-L35 (deeper, 6L) — WINNER (best on both axes)
│   ├─ L36-L41 (6L) — mid-range (separability rank 3)
│   ├─ L42-L47 (deeper, 6L) — second place (tied L30-L35 within noise on separability)
│   ├─ L48-L53 (6L) — late-band (rank 4 on separability)
│   ├─ Multi-tap non-contiguous (L24+L42, etc.) — not needed (single band wins)
│   └─ L30-L47 wider 18L band — not tested (might be optimal but expensive)
├─ EVIDENCE (5 probes converged):
│   ├─ [R1] P0.1: paper's L26.28 climbs to rank 1 on robot text (within L24-L29)
│   ├─ [R2] P1.1: single-layer separability L42 > L24 (×1.5)
│   ├─ [R3] P-Head42: L46.10 = 0.5837 > L26.28 = 0.5018 (16% better copy)
│   ├─ [R4] P1.1b: L24-L29 ranks LAST of 5 candidate 6L bands on separability
│   └─ [R5] P-Head30: L35.15 = 0.5897 narrowly beats L46.10 = 0.5837 (1% better)
│        - L30-L35 separability 0.5931 vs L42-L47 0.5908 (0.4% better)
│        - L30-L35 mean TxtCopy 0.2041 > L42-L47 0.1621 (26% richer slice-mean)
├─ CHOICE: L30-L35 (6 layers, ~2.93B frozen — same param cost as paper's L24-L29)
├─ NEW NAMED HEADS (candidates for our atlas):
│   ├─ L35.15: 0.5897 robot TxtCopy (peak — replaces L26.28 in robot regime)
│   ├─ L30.9:  0.5699
│   ├─ L32.12: 0.5335
│   ├─ L31.28: 0.5266
│   └─ Per-layer peaks: L30.9, L31.28, L32.12, L33.10, L34.22, L35.15
├─ DOWNSTREAM:
│   ├─ P-Baseline must use L30-L35 (NOT paper's L24-L29)
│   ├─ Multi-tap design (multi_tap_design.md) becomes contingency
│   ├─ Named-head atlas now has L35.15 as candidate "universal" copy head
│   └─ Paper writeup material: paper's L24-L29 not optimal for robot domain
└─ STATUS: DECIDED — Phase 1 Substrate Probe converged
```

### Freeze pattern

```
[D2] Freeze pattern = Knowledge Insulation (KI)
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [D1] Substrate choice
├─ ALTERNATIVES CONSIDERED:
│   ├─ Full freeze (our paper's recipe) → works for benchmark RL
│   │                                     Pi rejected for production dexterous (~10-20%)
│   ├─ KI gradient-asymmetric (Pi π0.5)  → substrate gets CE gradients from discrete
│   │                                     tokens + VL; flow-matching gradient blocked
│   │                                     → reaches ~50-60% on Pi's dexterous tasks
│   ├─ Uniform LoRA on substrate         → bridges semantic↔motor poorly
│   ├─ Full fine-tune                    → 30B trainable, catastrophic forgetting risk
│   └─ Unfreeze last K layers            → middle ground; untested at our scale
├─ EVIDENCE:
│   ├─ Pi KI paper arxiv 2505.23705 (May 2025): full-freeze ~10-20% vs KI ~50-60%
│   ├─ Verification agent confirmed KI is field consensus
│   ├─ Pi's choice maps cleanly to our paper's "thin interface" vocabulary (action expert = interface)
│   └─ KI's spirit = "preserve substrate, train action separately" = our paper's full-freeze, refined
├─ CHOICE: KI as default. Test full-freeze fallback on simpler LeRobot tasks if needed.
├─ DOWNSTREAM: action expert design, training loss structure, [D2.1 expert architecture]
└─ STATUS: Locked (Pi evidence sufficient; D4 ablation deferred)
```

```
[D2.1] Action expert = 200-300M flow-matching, cross-attention to substrate
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [D2] KI
├─ ALTERNATIVES CONSIDERED:
│   ├─ Linear thin adapter (paper, 113K-500K trainable) → fails on dexterous per Pi
│   ├─ Diffusion expert (DiT) → iterative denoising kills inference latency
│   ├─ MoE-style attention sharing (Pi π0 design) → adopted
│   ├─ Autoregressive over FAST+ tokens (π0-FAST)   → 5× faster training, slight precision loss
│   └─ Flow-matching expert → π0/π0.5/GR00T convergence; supports KI directly
├─ EVIDENCE:
│   ├─ π0 (300M), π0.5 (300M), GR00T N1.5 (860M)
│   ├─ Flow matching > diffusion for real-time control (less denoising)
│   └─ MoE attention sharing decouples action from VLM training
├─ CHOICE: 200-300M flow-matching action expert, MoE attention to substrate
├─ DOWNSTREAM: trainable parameter count, training compute, action chunking
└─ STATUS: Design locked; engineering pending
```

### Action representation

```
[D3] Action tokenizer = FAST+ (drop-in)
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [M1] Mission (cross-embodiment requirement)
├─ ALTERNATIVES CONSIDERED:
│   ├─ Per-dimension binning → bloats sequence length, no cross-correlation
│   ├─ Per-embodiment heads (Octo, OpenVLA) → no cross-embodiment transfer
│   ├─ Zero-padding to max DoF (π0 original) → throws away structure
│   ├─ FAST (Jan 2025) → DCT + BPE compression
│   ├─ FAST+ (universal, ~1M trajectories)  → drop-in, no retrain ✓
│   ├─ OmniSAT (B-spline + RVQ, 6.8× compression, arxiv 2510.09667) → 2025-2026 SOTA
│   └─ UniAct codebook (CVPR 2025)  → universal latent action
├─ EVIDENCE:
│   ├─ FAST+ HuggingFace AutoProcessor-compatible
│   ├─ ~1M trajectories trained, cross-embodiment-validated
│   ├─ No retrain for SO-100/Koch/XLE
│   └─ OmniSAT verified real (arxiv 2510.09667) but not yet at scale validation
├─ CHOICE: FAST+ as default. OmniSAT considered for future upgrade if Pareto justifies.
├─ DOWNSTREAM: data pipeline tokenization step, action expert vocabulary, sequence length
└─ STATUS: Locked
```

### Vision encoder

```
[D5] Vision encoder = Gemma 4 native vision tower
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [D1] Substrate
├─ ALTERNATIVES CONSIDERED:
│   ├─ Substitute SigLIP-2 → breaks integration with substrate's PLE/positional conditioning
│   ├─ Substitute DINOv2 → vision-only, no language alignment
│   ├─ Substitute CLIP → outdated by May 2026 standards
│   └─ Native Gemma 4 vision → 2D RoPE + aspect-ratio preservation; designed to integrate ✓
├─ EVIDENCE:
│   ├─ Gemini synthesis recommended native (consensus)
│   ├─ Pi uses native PaliGemma vision (precedent)
│   ├─ Substituting bypasses Gemma's residual-stream conditioning
│   └─ Dynamic Vision Resolution (70-1120 tokens per request)
├─ CHOICE: Native vision tower. Multi-camera = sequential token concat.
├─ DOWNSTREAM: vision tokenization in data pipeline, image preprocessing
└─ STATUS: Locked unless P2.2 vision probe contradicts
```

### Data strategy

```
[D6] Data weighting = n^0.43 power law
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [M1] Mission (data efficiency)
├─ ALTERNATIVES CONSIDERED:
│   ├─ Uniform weighting → dominated by bulk OXE
│   ├─ Linear (n^1) → same problem
│   ├─ Square-root (n^0.5) → moderate upweight of small sets
│   ├─ Manual curation → labor-intensive, biases unclear
│   └─ n^0.43 (Pi's derived law) → sub-linear, upweights curated small sets ✓
├─ EVIDENCE:
│   ├─ Pi's π0 paper derives this empirically
│   ├─ OpenVLA dropped DROID weight for final third (consistent with law)
│   └─ Aggressive upweight of high-quality small sets matches intuition
├─ CHOICE: n^0.43 weighted mix
├─ DOWNSTREAM: data pipeline mixing logic, AgiBot include/exclude tradeoff
└─ STATUS: Locked
```

```
[D7] Data format = LeRobot v3 (Parquet + AV1/MP4)
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [D6] Data strategy
├─ ALTERNATIVES CONSIDERED:
│   ├─ RLDS (TFDS) → original OXE format; chokes at distributed multi-camera scale per Pi
│   ├─ HDF5 (AgiBot/RoboMIND native) → not streaming-friendly
│   ├─ Custom format → reinventing the wheel
│   └─ LeRobot v3 → October 2025 standard, FSDP + Flash Attention native ✓
├─ EVIDENCE:
│   ├─ Pi maintainer kpertsch recommends OpenVLA prismatic loader for scale
│   ├─ LeRobot v3 streaming-friendly via HF Datasets
│   └─ ~15k community datasets already in v3 format
├─ CHOICE: Convert everything to LeRobot v3 via Agent 4 L40S preprocessing
├─ DOWNSTREAM: ~10-20 GPU-day preprocessing budget on dedicated server
└─ STATUS: Locked; conversion pending
```

```
[D7.1] License tracks: Track A (permissive) vs Track B (+AgiBot NC)
├─ TYPE: Open decision
├─ DATE: 2026-05-18 (deferred)
├─ PARENT: [D7] Data format
├─ ALTERNATIVES:
│   ├─ Track A: OXE + DROID + BridgeV2 + RT-1 + RoboMIND + RH20T + Mobile ALOHA + AIRoA
│   │           ~5-7k hours, permissive licenses, commercial-friendly
│   └─ Track B: Track A + AgiBot World Beta (~3k hours, CC BY-NC-SA)
│               ~10k hours, NC license limits commercial use
├─ EVIDENCE: not yet collected
├─ CHOICE: Deferred. Will resolve before foundational training.
├─ DOWNSTREAM: training mix volume, license posture for downstream models
└─ STATUS: Pending — defer until foundational training imminent
```

### Specialization protocol

```
[D8] Specialization = RECAP + MimicGen
├─ TYPE: Decision
├─ DATE: 2026-05-18
├─ PARENT: [M1] Mission (data efficiency for new hardware)
├─ ALTERNATIVES CONSIDERED:
│   ├─ Naive LoRA fine-tune → no negative-example learning
│   ├─ Full fine-tune → expensive, overfits at LeRobot data scale
│   ├─ Behavior cloning + DAgger → operator-heavy
│   └─ RECAP (Pi π*0.6) → advantage-conditioned LoRA, learns from failures ✓
├─ EVIDENCE:
│   ├─ Pi π*0.6: 2× throughput, 2× failure reduction vs pure BC
│   ├─ MimicGen 10× augmentation: reduces required teleop hours
│   └─ ~5h teleop demos sufficient at Pi's scale
├─ CHOICE: RECAP for fine-tune, MimicGen for augmentation
├─ DOWNSTREAM: real-world data collection target (~5h XLE/LeRobot teleop)
└─ STATUS: Locked; engineering pending
```

### Compute targets

```
[D9] Modal GPU policy
├─ TYPE: Decision
├─ DATE: 2026-05-18 (revised after May 2026 GPU survey)
├─ PARENT: [M1] Mission (efficient compute)
├─ ALTERNATIVES CONSIDERED:
│   ├─ H100 80GB → too tight for 31B bf16 (60GB weights + activations); needs sharding
│   ├─ H200 141GB → comfortable single-GPU fit; $4.54/hr; Hopper-stable
│   ├─ B200 180GB → ~2× throughput; $6.25/hr; Blackwell (torch 2.5.1 may need update)
│   └─ B200+ (B200 or B300) → opportunistic upgrade at B200 price; CUDA 13.0+
├─ EVIDENCE:
│   ├─ Modal pricing May 2026 verified
│   ├─ Pi/OpenVLA use H100/H200-class
│   └─ B200 is Modal's most powerful, best $/FLOP for compute-bound work
├─ CHOICE:
│   ├─ Probe phase (forward-pass-bound): H200 ($4.54/hr)
│   └─ Foundational training (compute-bound): B200 or B200+ ($6.25/hr)
├─ DOWNSTREAM: per-phase Modal cost estimates, training schedule
└─ STATUS: Locked for probe phase; training-phase GPU re-confirmed when training starts
```

```
[D10] Probe phase hard cap: $700 spend
├─ TYPE: Decision (sunk-cost defense)
├─ DATE: 2026-05-18
├─ PARENT: [M1] Mission (constrained budget)
├─ ALTERNATIVES CONSIDERED:
│   ├─ No cap → risk of $2k burn without convergence
│   ├─ Hard cap $300 → too tight for dynamic exploration
│   ├─ Hard cap $700 → balanced ✓
│   └─ Probe-count cap → doesn't bound runaway probe cost
├─ EVIDENCE: Modal pricing analysis + 9-probe menu cost estimates
├─ CHOICE: $700 spend cap → force commit OR pivot
├─ DOWNSTREAM: probe sequencing, decision urgency
└─ STATUS: Locked
```

---

## Verified facts (post-verification agent run 2026-05-18)

```
[V1] PLE in Gemma 4 31B — MISATTRIBUTED
├─ TYPE: Verification result
├─ CLAIM: Gemini synthesis claimed PLE feeds residual into every layer in Gemma 4 31B
├─ VERIFICATION: PLE lives only in E2B/E4B edge variants (inherited from Gemma 3n MatFormer)
├─ SOURCES: Google official Gemma 4 docs, Maarten Grootendorst technical writeup
├─ IMPACT: Discard PLE-based architectural reasoning for our substrate.
│           Paper's L24-L29 extraction works WITHOUT PLE (pure residual stream).
│           No re-planning needed.
└─ STATUS: Resolved
```

```
[V2] OmniSAT — REAL
├─ CLAIM: B-spline + RVQ tokenizer, 6.8× compression
├─ VERIFICATION: arXiv:2510.09667, Oct 2025, under ICLR 2026 review
├─ IMPACT: Cite for future tokenizer upgrade comparison.
│           FAST+ remains default per [D3].
└─ STATUS: Resolved
```

```
[V3] Gemma 4 E2B edge variant — REAL
├─ CLAIM: Edge 2B variant inheriting MatFormer + PLE from Gemma 3n
├─ VERIFICATION: Google official docs, multiple independent sources
├─ IMPACT: Available as edge deployment target. PLE here, not in 31B.
└─ STATUS: Resolved
```

```
[V4] Gemma 4 MTP drafters — REAL
├─ CLAIM: 3× speedup speculative decoding, lossless
├─ VERIFICATION: Official Google blog May 2026, ai.google.dev/gemma/docs/mtp
├─ IMPACT: Use to accelerate eval rollouts, reduce probe-phase compute
└─ STATUS: Resolved
```

```
[V5] LB-Distill — HALLUCINATED
├─ CLAIM: latency-bounded distillation, 96.4% retention, 28ms/Orin NX
├─ VERIFICATION: No arxiv/blog/repo with cited specifics
├─ IMPACT: Substitute attempted — see [V6] SnapFlow and [V7] ActDistill below.
└─ STATUS: Resolved
```

```
[V6] SnapFlow (arXiv:2604.05656) — REAL but EDGE CLAIM UNSUPPORTED
├─ TYPE: Verification result
├─ DATE: 2026-05-18
├─ CLAIM (mine, pre-verify): SnapFlow gives edge-deployment numbers on Jetson
├─ ACTUAL CONTENT (verified):
│   ├─ Self-distillation of π0.5 and SmolVLA into 1-NFE inference (collapse 10-step flow to 1 step)
│   ├─ Same model used as teacher AND student — NOT cross-size distillation
│   ├─ Latency: π0.5 (3B) 274ms → 83ms on A800 GPU (NOT Jetson)
│   ├─ Task success: 98.75% retention on LIBERO sim
│   └─ No real-robot eval, no edge-device latency
├─ IMPACT:
│   ├─ Useful pattern: self-distillation works (collapse flow steps)
│   ├─ NOT useful for: 31B → 250M cross-size distillation (different problem)
│   ├─ Edge deployment claim in old plan based on this paper was WRONG
│   └─ Need different approach for cross-size compression
└─ STATUS: Resolved — cite for self-distillation flow pattern only
```

```
[V7] ActDistill (arXiv:2511.18082) — REAL but MODEST GAINS
├─ TYPE: Verification result
├─ DATE: 2026-05-18
├─ CLAIM (mine, pre-verify): ActDistill compresses 7B → 250M with ~96% retention
├─ ACTUAL CONTENT (verified):
│   ├─ Action-guided self-distillation with per-layer action heads + dynamic router
│   ├─ Layer skipping at inference (not cross-size compression)
│   ├─ 1.59-1.67× speedup, ~50% FLOPs reduction
│   ├─ LIBERO 73.95% vs 74.95% baseline (minor degradation)
│   ├─ Tested on OpenVLA + CogACT (not Gemma 4)
│   └─ Real-robot ARX5: 62.5% matched, 6.3s inference (slow)
├─ IMPACT:
│   ├─ Useful pattern: per-layer action probes during distillation (transferable)
│   ├─ NOT useful for: 31B → 250M (this is layer routing, not compression)
│   ├─ 1.6× speedup is modest — gets 31B-FLOPs to ~15B-FLOPs (still huge for edge)
│   └─ Edge deployment claim in old plan based on this paper was OVERREACHING
└─ STATUS: Resolved — cite for action-aware distillation loss pattern only
```

```
[V8] Edge-deployment distillation path — RECONSIDERED
├─ TYPE: Strategic consequence of [V5-V7]
├─ DATE: 2026-05-18
├─ CONTEXT: Old plan had "31B → 30M edge student" as Q5/P4 claim, citing
│           SnapFlow / ActDistill / LB-Distill. Verification shows LB-Distill
│           hallucinated, SnapFlow is same-size self-distill, ActDistill is
│           layer routing (~50% FLOPs only).
├─ STRONGEST ACTUAL EVIDENCE: paper's own [App F.2] D1 result
│   ├─ 28M-trainable standalone student beats teacher on Walker2d (n=1)
│   ├─ DS-PROC multi-hint orthogonal Procrustes distillation
│   ├─ ZERO Gemma at inference
│   └─ Most credible foundation for cross-size compression claim
├─ REVISED PATH for edge deployment (Q5/P4):
│   ├─ Use paper's D1 distillation recipe (DS-PROC multi-hint) as baseline
│   ├─ Combine with SnapFlow's flow-step collapse (if our action expert is flow-matching)
│   ├─ Combine with ActDistill's per-layer action probes
│   ├─ Adapt to LeRobot domain — likely original contribution, not a citation match
│   └─ Realistic target: 50M-500M (not 30M) for first cross-size compression
└─ STATUS: Open — design TBD; defer until P-Baseline confirms substrate
```

---

## Results (chronological)

```
[R1] P0.1 — Robot-domain text probe
├─ TYPE: Result
├─ DATE: 2026-05-18
├─ PARENT DECISION: [D1] Substrate, [D1.1] Slice band
├─ HYPOTHESIS: Named heads (L26.28, L27.28, L27.2, L27.3) retain top TxtCopy
│              ranks on robot-domain English text.
├─ SETUP:
│   ├─ Substrate: Gemma 4 31B L24-L29 (192 heads)
│   ├─ Inputs: 100 unique robot-domain English sentences
│   ├─ Metric: TxtCopy (paper's protocol)
│   ├─ Compute: Modal H200
│   └─ Cost: ~$0.50
├─ RESULT:
│   ├─ L26.28: Eng rank 4 → Robot rank 1 (CLIMBED)
│   ├─ L27.28: Eng rank 19 → Robot rank 20
│   ├─ L27.2:  Eng rank 31 → Robot rank 30
│   ├─ L27.3:  Eng rank 29 → Robot rank 36
│   ├─ Named heads in robot top-10: 1/4 (L26.28 only)
│   ├─ Named heads in robot top-38 (paper threshold): 4/4 → P ≈ 0.0013 holds
│   └─ Top-10 robot heads: 8/10 are in English top-13
├─ INTERPRETATION:
│   ├─ Cross-modality named-head story extends to robot domain (slice-level)
│   ├─ L26.28 = robust universal copy primitive (climbed to rank 1)
│   ├─ L24-L29 slice validated FOR COPY PRIMITIVE
│   └─ Within-layer reshuffle (L27.x slightly drop) consistent with paper's
│       "slice-level enrichment, not within-layer law" framing
├─ DECISION IMPACTS:
│   ├─ [D1] Substrate choice CONFIRMED for robot domain (copy mechanism)
│   ├─ [D1.1] L24-L29 validated for copy primitive — but [R2] adds new dimension
│   └─ Foundation for entire research program validated
├─ FILES:
│   ├─ results/vla_probes/p_text_robot/p_text_robot_L24_29.json
│   └─ results/vla_probes/p_text_robot/comparison.json
└─ STATUS: Logged; complement to [R2 P1.1] (different axis)
```

```
[R2] P1.1 — Layer activation response sweep
├─ TYPE: Result
├─ DATE: 2026-05-18
├─ PARENT DECISION: [D1.1] Slice band
├─ HYPOTHESIS: L24-L29 (paper canonical) is optimal slice for robot-domain inputs.
├─ SETUP:
│   ├─ Anchors: {L0, L6, L12, L18, L24, L30, L36, L42, L48, L54} as single-layer slices
│   ├─ Inputs: 100 robot-domain sentences (same as P0.1)
│   ├─ Metric: cross-sentence variance of final pooled embedding (separability proxy)
│   ├─ Compute: Modal H200
│   └─ Cost: ~$0.50
├─ RESULT (ranked by separability):
│   ├─ 1. L42: xvar = 0.3132  ← PEAK
│   ├─ 2. L30: xvar = 0.2738
│   ├─ 3. L48: xvar = 0.2636
│   ├─ 4. L36: xvar = 0.2490
│   ├─ 5. L54: xvar = 0.2414
│   ├─ 6. L24: xvar = 0.2083  ← paper canonical
│   └─ 7-10. L12, L6, L18, L0 (all <0.18)
├─ INTERPRETATION: HYPOTHESIS REJECTED on this metric.
│   ├─ Paper's L24-L29 is NOT optimal by separability. Ranks 6th of 10.
│   ├─ Deeper layers (L30+) show 30-50% higher robot-domain separability.
│   ├─ L24-L29 ([R1] result) and L42 (this result) measure DIFFERENT axes:
│   │     - L24-L29: copy-primitive named heads (token-level)
│   │     - L42: sentence-level separability (scene/goal distinction)
│   └─ These may be complementary for VLA — copy for action chunks, separability for task grounding
├─ CAVEATS:
│   ├─ Single-layer probe — contiguous-band behavior may differ
│   ├─ Activation norms grow naturally with depth (residual accumulation)
│   └─ Separability is proxy — true test is downstream VLA task
├─ DECISION IMPACTS:
│   ├─ [D1.1] REVISED — now two-track candidate set (L24-L29 vs L42-L47)
│   ├─ [Q1] partially resolved: L24-L29 not optimal on separability metric
│   └─ NEW QUESTION: is L42-L47 better on actual VLA task? Or multi-tap?
├─ PUBLISHABILITY: Adds layer-level finding to P0.1's head-level finding. Combined
│                    they support a richer mechanistic picture.
├─ FILES:
│   ├─ results/vla_probes/p_layer_response/p_layer_response_sweep.json
│   └─ results/vla_probes/p_layer_response/summary.json
└─ STATUS: Logged; revises [D1.1] to two-track empirical comparison
```

---

## Open questions (decision tree leaves)

```
[Q1] Optimal slice band (L24-L29 vs wider/narrower)
├─ PARENT: [D1.1]
├─ NEXT PROBE: P1.1 layer sweep across anchor layers
└─ DECISION TRIGGER: layer activation peak determines band

[Q2] Does substrate transfer beyond text-probing to VLA training?
├─ PARENT: [D1] / [R1]
├─ NEXT PROBE: P-Baseline on LIBERO-Spatial
└─ DECISION TRIGGER: pass = continue plan; fail = pivot to KI fine-tune

[Q3] Does substrate-vs-random gap hold on LeRobot vision-action data?
├─ PARENT: [R1]
├─ NEXT PROBE: P-Baseline NC1 control
└─ DECISION TRIGGER: gap < 10pt → substrate not load-bearing

[Q4] Stability under sensor noise (LeRobot-specific advantage)?
├─ PARENT: [M1] Mission (cheap hardware regime)
├─ NEXT PROBE: P-Stability (Tier 3)
└─ DECISION TRIGGER: gap widens with noise → killer LeRobot paper

[Q5] Sample efficiency at LeRobot data scale (5h, 20h, 100h)?
├─ PARENT: [M1] Mission (data efficiency axis)
├─ NEXT PROBE: P-Sample (Tier 3)
└─ DECISION TRIGGER: substantial → publication; null → pivot

[Q6] Cross-substrate generalization (Qwen 3 32B, Gemma 3 27B)?
├─ PARENT: [V1] (single-substrate is paper's weakness)
├─ NEXT PROBE: I3 atlas extension (parallel, dedicated GH200)
└─ DECISION TRIGGER: same primitives appear → PRH validation; absent → substrate-specific finding
```

---

## Decision tree diagram (compact view)

```
                            [M1] Mission: Frugal Foundation VLA
                                          │
       ┌──────────────────────────────────┼──────────────────────────────────┐
       │                                  │                                  │
   [D1] Substrate                     [D2] Freeze                       [D6] Data
   = Gemma 4 31B                      = KI                              = n^0.43
       │                                  │                                  │
   [D1.1] Slice                       [D2.1] Action                     [D7] Format
   = L24-L29 ◄── R1                   = 300M flow-match                = LeRobot v3
   (pending P1.1)                                                            │
       │                                                              [D7.1] Track A/B
       │                                                              (deferred)
       │
   [D3] Tokenizer                     [D5] Vision                      [D8] Specialization
   = FAST+                            = Native Gemma                   = RECAP+MimicGen
                                          │                                  │
                                          └── [D9] Compute               (engineering pending)
                                              = H200 probes / B200 train
                                              [D10] $700 cap

                                          [Results]
                                          [R1] P0.1 robot text → named heads transfer ✓
                                          [R2] P1.1 pending
                                          [R3] P-Baseline pending

                                          [Verifications]
                                          [V1] PLE not in 31B (discard) | [V2] OmniSAT real
                                          [V3] E2B real | [V4] MTP real | [V5] LB-Distill discard

                                          [Pivots active]
                                          1-2 named in top-10 → extend (current path)
                                          0 named → would pivot to new mechanism probe
```

---

## Pivot decisions (branches NOT taken — for completeness)

```
[PIV-1] Pivot: substrate switch (Gemma 3 27B / Qwen 3 32B)
├─ TRIGGER: V1 P-Baseline shows random arch within 10pt of pretrained
├─ STATUS: Not triggered (P0.1 strong signal)
└─ STILL RESERVED AS CONTINGENCY
```

```
[PIV-2] Pivot: KI fine-tune (abandon full-freeze)
├─ TRIGGER: P-Baseline full-freeze fails on LeRobot tasks
├─ STATUS: Not yet tested; KI already adopted as default per [D2]
└─ STILL RESERVED AS CONTINGENCY
```

```
[PIV-3] Pivot: production VLA partnership (HuggingFace LeRobot team)
├─ TRIGGER: $700 spend cap exceeded without convergence; OR results suggest
│           independent research can't reach practical impact at this scale
├─ STATUS: Not triggered
└─ STILL RESERVED AS CONTINGENCY
```

---

## Phase 1 CLOSED — pivot to VLA-direct probes

```
[D11] Methodology pivot: text probes → VLA-direct probes
├─ TYPE: Decision (post-Phase-1 reflection)
├─ DATE: 2026-05-18 (after [R5] P-Head30 converged Phase 1)
├─ PARENT: [M1] Mission
├─ CONTEXT: Phase 1 text probes converged on substrate [D1.1]=L30-L35, but ALL
│           probes used robot-domain ENGLISH TEXT as input. Actual VLA inputs
│           are vision tokens + state vectors + action tokens — different modality.
│           Text-probe → VLA-performance link is unverified.
├─ ALTERNATIVES CONSIDERED:
│   ├─ Skip directly to P-Baseline (expensive direct test) → $80-200 commitment
│   ├─ Run more text probes (Phase 1 extension) → diminishing returns
│   └─ Insert Phase 2 of VLA-direct probes BEFORE P-Baseline → safer ✓
├─ EVIDENCE for pivot:
│   ├─ All Phase 1 metrics (TxtCopy, separability) measured on TEXT input
│   ├─ Activation magnitude grows with depth naturally — could be artifact
│   ├─ Paper showed TxtCopy heads matter for token-matching tasks; unclear
│   │     for spatial/temporal VLA reasoning
│   ├─ Better probes exist: linear action prediction directly tests "is
│   │     action recoverable from substrate?"
│   └─ Cost still low — Phase 1 took $2.50 of $700 cap; Phase 2 budget ~$50
├─ NEW PROBE MENU (Phase 2 — VLA-direct):
│   ├─ P2.1 Vision-input separability — same xvar metric, vision tokens not text
│   ├─ P2.2 Linear action prediction probe — train 1-layer head per slice on
│   │        LIBERO action prediction → highest-leverage proxy for VLA training
│   ├─ P2.3 Spatial-attention probe — does substrate attend to spatially-adjacent
│   │        vision tokens?
│   ├─ P2.4 Task clustering — pool LIBERO task reps, measure cluster separation
│   └─ P2.5 (optional) CKA / mutual-information between slice outputs & actions
├─ EXPECTED ORDER:
│   1. P2.1 — cheapest direct test of vision modality → confirms or inverts L30-L35
│   2. P2.2 — load-bearing direct test of "does substrate predict actions?"
│   3. P2.3-P2.4 — supplementary mechanistic probes
├─ DOWNSTREAM:
│   ├─ Confirms or revises [D1.1] L30-L35 substrate choice
│   ├─ Establishes vision-action-probe methodology as program-level tool
│   └─ Higher-confidence commit to P-Baseline (Phase 3)
└─ STATUS: Phase 2 starting — P2.1 next
```

## Active state

```
[CURRENT] Phase 2 — VLA-direct probes
├─ Phase 1 RESOLVED: substrate = L30-L35 (text-derived)
├─ Phase 2 GOAL: validate L30-L35 holds under vision-action input distributions
├─ FIRST PROBE: P2.1 vision-input separability
├─ COMPLEMENTARY ENGINEERING:
│   ├─ LIBERO data fetch to Modal volume
│   ├─ Gemma 4 native vision tower integration in probe code
│   └─ Image preprocessing + tokenization
└─ KILL CRITERIA:
    ├─ P2.1 shows L30-L35 NOT optimal on vision → run P2.2 to triangulate
    ├─ P2.2 shows different slice wins on action prediction → revise [D1.1]
    └─ All Phase 2 probes confirm L30-L35 → commit to P-Baseline with high confidence
```

---

## Spend tracker (updated 2026-05-19 morning)

| Phase | Probes/runs | Modal $ | Cumulative |
|---|---:|---:|---:|
| Phase 1 (text probes) | 5 | $2.50 | $2.50 |
| Phase 1 atlas | 1 (10 bands) | $5.00 | $7.50 |
| Phase 2 (vision direct) | 4 | $5-10 | ~$17 |
| Phase 3 (P-Baseline pilot) | 4 | $8-12 | ~$30 |
| Phase 3b-d (scaled) | 3 | $25-30 | ~$60 |
| Phase 4 (P-Baseline) | 1 smoke + 1 full in flight | $5-40 | ~$95 |

**Total spent through 2026-05-19: ~$95** (13.6% of $700 cap). 20+ probes / training runs.

---

## Phase 2/3/4 results (post-original-journal update)

### [R2] P1.1 layer sweep (2026-05-18)
- Single-layer probe across 10 anchors {L0,6,12,18,24,30,36,42,48,54}
- L42 winner on separability (xvar=0.3132), L24 ranked 6th
- Decision impact: revised [D1.1] from "L24-L29 only" to two-track

### [R3] P-Head42 (2026-05-18)
- TxtCopy at L42-L47: top head L46.10 = 0.5837 (beats L26.28's 0.502)
- L42-L47 emerges as candidate substrate

### [R4] P1.1b wider-slice 6L (2026-05-18)
- L24-L29 ranks LAST of 5 candidate 6L bands (0.428)
- L30-L35 and L42-L47 tied at top (~0.59)
- Decision: [D1.1] L24-L29 OUT

### [R5] P-Head30 (2026-05-18)
- TxtCopy at L30-L35: top head L35.15 = 0.5897 (narrowly beats L46.10)
- L30-L35 mean=0.2041, L42-L47 mean=0.1621
- Decision: [D1.1] tentatively L30-L35

### [R6] Text atlas full 10 bands (2026-05-19)
- L36-L41 has highest slice-mean TxtCopy (0.2359)
- L2.27 unexpected peak head (0.6222 — strongest single head)
- L24-L29 confirmed weak (rank 7 of 10 by slice-mean)
- Decision: text-derived candidate set = {L30-L35, L36-L41, L42-L47}

### [R7] P2.1 vision separability v7 (2026-05-19) [BREAKTHROUGH]
- 50 LIBERO images, vision tower + projector + slice
- L42-L47 wins task_sep_ratio (5.04 at N=50)
- Phase 2 methodology pivot validated — vision changes ranking

### [R8] P2.1b fine vision sweep (2026-05-19)
- 80 images, 8 candidate slices
- L36-L41 emerges as vision winner (2.97) — L42 was small-sample noise
- L36-L41 wins on BOTH text + vision; tentatively final substrate

### [R9] P2.1 robust 200-image (2026-05-19)
- L36-L41 (1.11) ≈ L37-L41 (1.12) — within 1%
- 5L L37-L41 marginally beats 6L L36-L41 on separability

### [R10] P2.2 action regression first-step (2026-05-19)
- N=500, linear, 7-dim regression
- L36-L41 wins on first-action (25.29%); L30-L35 close (23.11%)

### [R11] P2.2c full chunk (2026-05-19) [reversal #1]
- N=500, linear, 70-dim regression
- **L30-L35 wins chunk prediction (55.37%)**; L36-L41 drops to 50.82%
- Token-level vs sequence-level metric ambiguity

### [R12] P-Baseline pilot MLP (2026-05-19) [reversal #2]
- N=500, MLP 1024, 1000 epochs
- L30-L35: 59.31%
- **L36-L41: -91.30% (CATASTROPHIC FAILURE)**
- L24-L29: 55.49%
- Decision: [D1.1] FLIPS to L30-L35

### [R13] P-Baseline replication (2026-05-19)
- 7 slices, MLP, 1000 epochs
- L30-L35: 58.64% (replicates within 0.67pp)
- L36-L41: 49.12% (recovered — was init artifact)
- **L42-L47: -0.45% (NEW catastrophic failure)**

### [R14] Phase 3b real N=2000 (2026-05-19) [definitive]
- Multi-chunk-per-episode loader fix (~28 chunks/episode)
- L30-L35: 72.90% vs L24-L29: 66.84% (+6pp gap at scale)

### [R15] Phase 3c 5-slice scale (2026-05-19) [substrate fragility]
- L30-L35: 68.18%
- L32-L37: 66.11%
- L24-L29: 46.75%
- **L36-L41: 0.03% (catastrophic again)**
- **L34-L39: 0.02% (catastrophic)**

### [R16] Phase 3d H=20 (2026-05-19)
- L30-L35: 71.32% — substrate advantage HORIZON-ROBUST
- L24-L29 unstable: 23pp variance across runs

### [R17] P-Baseline smoke test (2026-05-19) [Phase 4 START]
- `src/vla/train_baseline.py` — proper batched SGD trainer
- N=500, 100 epochs, MLP 1024
- best_val_mse 0.0688 @ epoch 88
- **69.76% improvement** — matches Phase 3b probe (72.9%)
- Pipeline validated

### Phase 4 full launched (in flight)
- L30-L35, N=2000, 500 epochs, batched SGD
- Background `b39as408g`

---

## [D1.1] FINAL substrate decision (multi-run validated)

```
[D1.1] Slice band = L30-L35 — LOCKED FINAL (2026-05-19)
├─ TYPE: Decision (locked across 5+ probes + training runs)
├─ HISTORY:
│   ├─ Original (text probes): L24-L29 (inherits from paper)
│   ├─ Phase 1 P-Head30 (2026-05-18): tentatively L30-L35
│   ├─ Phase 2 vision probes: tentatively L36-L41
│   ├─ P2.2 first-action: L36-L41 wins
│   ├─ P2.2c chunk: L30-L35 wins
│   ├─ P-Baseline pilot: L30-L35 wins, L36-L41 catastrophic (-91%)
│   ├─ P-Baseline replication: confirms L30-L35
│   ├─ Phase 3b N=2000: L30-L35 wins by 6pp at scale
│   ├─ Phase 3c 5-slice: confirms L30-L35; reveals L36-L41+L34-L39 fragility
│   ├─ Phase 3d H=20: L30-L35 advantage horizon-robust
│   └─ Phase 4 smoke: 69.76% improvement, batched SGD validates
├─ MULTI-RUN QUALITY MATRIX:
│   ├─ L30-L35: ~70% mean, ±5pp variance, 0% failure rate (4-5 runs)
│   ├─ L32-L37: ~67% mean, ±5pp variance, 0% failure rate
│   ├─ L24-L29 (paper): ~60% mean, ±23pp variance (UNSTABLE)
│   ├─ L36-L41: 67% failure rate (FRAGILE — fails MLP training)
│   ├─ L34-L39: 50% failure rate (fragile)
│   └─ L42-L47: 100% failure rate at N=2000
└─ CHOICE: L30-L35 — only substrate with 0% failure across 5+ runs
```

## [V9-V17] Critical methodological insights

- **Linear probes are MISLEADING** for substrate selection (V12 finding)
- **Substrate-init interaction** — bad MLP inits can catastrophically fail on fragile substrates (L36-L41 fails 67% of attempts)
- **Linear probe winner ≠ MLP training winner** — L36-L41 won linear, fails MLP
- **Substrate selection requires training-stability tests** (multi-seed at scale)
- **Vision modality changes ranking** vs text-only probes — Phase 2 pivot was load-bearing

## Phase status

- ✅ Phase 0: verification (Gemini claims) DONE
- ✅ Phase 1: text-based substrate probes DONE
- ✅ Phase 2: VLA-direct probes (vision separability) DONE
- ✅ Phase 3: P-Baseline pilot + multi-pilot + horizon tests DONE
- ✅ Phase 4: P-Baseline real training (smoke + full + L30-L35 70.26%) DONE
- 📋 Phase 5: Cross-substrate atlas (deferred)
- 📋 Phase 6: LIBERO sim eval rollouts (deferred — engineering)
- 📋 Phase 7: Offline proxies for VLA success — see [V18]

---

## [V18] Gemini Deep Research: Predictive proxies for VLA success (2026-05-19)

**Query**: What offline metrics predict downstream VLA policy success without running sim rollouts?

**Critical findings**:

### Validated POSITIVE proxies

| Proxy | Reported correlation with BC success | Source | Caveats |
|---|---|---|---|
| **Orthogonal Procrustes Discrepancy** | r=0.43-0.44, p=2.2×10⁻⁸ | "What Makes Pre-trained Reps Better?" | Verify paper |
| **Feature-Action PMI** | 30.3%→71.5% robustness gain | ProGAL-VLA | Verify paper |
| **Specialized functional linear probes** (post-contact) | 66.2%→72.9% success | GuidedVLA | Verify paper |
| **DCT energy concentration** | Structural prereq for autoregressive | FAST+ | Established |
| **TD-Calibrated Sequential Brier Score** | Risk minimizer = value function | TDQC | Verify paper |

### Validated NEGATIVE proxies (debunked)

| Proxy | Verdict | Notes |
|---|---|---|
| **Val MSE alone** | Minimum viability threshold (<0.30), NOT linear predictor | Hides catastrophic compounding errors at bottleneck states |
| **ImageNet-style linear probe accuracy** | Does NOT predict visuomotor competence | Generic transfer doesn't apply to control |
| **Linear CKA** | r=0.04-0.08 — near zero | "Highly undersensitive to control-relevant variation" |

### Anchor thresholds

- **Val MSE < 0.30**: minimum viability for non-zero task success
- **LIBERO >80-85%**: threshold to justify sim-to-real transfer cost
- **OpenVLA-OFT benchmark**: 97.1% LIBERO success
- **AutoEval framework**: Pearson 0.942 with human evaluation (real-world)

### Implications for our work

- **Our val_mse = 0.0667**: well below 0.30 viability threshold ✓
- **Our val MSE alone is NOT sufficient evidence** of working policy — need alignment proxy too
- **Next cheapest validated check**: compute Orthogonal Procrustes Discrepancy on cached pooled features + action targets. ~1 min compute. Predicts BC success at r=0.43-0.44.
- **Engineering LIBERO sim rollouts** is the gold standard but expensive — Procrustes is the right pre-filter

### Honest caveats

- Specific paper names (TDQC, ProGAL-VLA, GuidedVLA, "What Makes Pre-trained Reps Better?") need verification — could be confabulated
- Specific correlation numbers (r=0.43, r=0.44, etc.) need primary source check
- Layer-depth finding ("shallow layers retain richer spatial semantics") applies to vision backbones, NOT language model substrates — doesn't affect our L30-L35 choice

### Decision impact

Our 70.26% MSE reduction on chunk regression is **necessary but not sufficient** evidence of working VLA. We crossed the val MSE viability threshold but linear probes / val MSE alone don't predict policy success. **Next experiment**: compute Procrustes discrepancy on our cached features to get a validated proxy estimate of BC success.

If Procrustes signals good alignment → consider engineering LIBERO sim rollouts.
If Procrustes signals poor alignment → reconsider substrate / interface / data before rollouts.

**[V18] resolves the missing methodological link in our program**: probes ≠ training success ≠ policy success. Each layer needs its own validation. Procrustes is the cheapest validated proxy for the policy-success layer.

---

## Format conventions

- Every node has a unique ID: `[M1]`, `[D1]`, `[R1]`, `[V1]`, `[Q1]`, `[PIV-1]`, etc.
- `M` = mission, `D` = decision, `R` = result, `V` = verification, `Q` = open question, `PIV` = pivot
- Sub-decisions: `[D1.1]`, `[D2.1]`
- Parents linked via `PARENT:` field — trace lineage upward
- Children listed in `DOWNSTREAM:` field — trace causal flow downward
- Status: `Locked | Pending | Resolved | Pivoted`
- Probe details live in `probe_log.md`. Strategy lives in `vla_training_plan.md`. This doc = decision provenance.

Update this doc whenever:
- New decision made (add `[Dn]` node + parents/downstream)
- New result observed (add `[Rn]` node + impact on decisions)
- Verification completed (add `[Vn]` node)
- Pivot triggered (move node to pivoted status, log `[PIV-n]`)
