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
[D1.1] Slice band = L24-L29 (vs alternatives)
├─ TYPE: Decision (pending validation)
├─ DATE: 2026-05-18 (default), to be validated by P1.1
├─ PARENT: [D1] Substrate choice
├─ ALTERNATIVES CONSIDERED:
│   ├─ L24-L29 (6L, paper canonical) → default
│   ├─ L25-L29 (5L, Walker2d evidence: +1.66pt over 6L)
│   ├─ L26-L28 (3L, named-head core, ~1.46B frozen)
│   ├─ L20-L29 (10L, wider band; might capture more vision-relevant signal)
│   ├─ L24-L33 (10L, extending into deeper layers)
│   └─ Cherry-pick non-contiguous (e.g., L24+L26+L29) — most aggressive
├─ EVIDENCE:
│   ├─ [R1] P0.1: top-10 robot heads concentrated in L24-L27 → suggests narrower band might suffice
│   └─ Layer sweep (P1.1) not yet run
├─ CHOICE: L24-L29 as default; pending P1.1 confirmation or revision
├─ DOWNSTREAM: trainable parameter count, FLOPs/inference, distillation target size
└─ STATUS: Pending P1.1 result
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
[D10] Probe phase hard cap: $700 or 3 weeks
├─ TYPE: Decision (sunk-cost defense)
├─ DATE: 2026-05-18
├─ PARENT: [M1] Mission (constrained budget)
├─ ALTERNATIVES CONSIDERED:
│   ├─ No cap → risk of $2k burn without convergence
│   ├─ Hard cap $300 → too tight for dynamic exploration
│   ├─ Hard cap $700 / 3 weeks → balanced ✓
│   └─ Time-only cap → doesn't bound runaway probe cost
├─ EVIDENCE: Modal pricing analysis + 9-probe menu cost estimates
├─ CHOICE: $700 OR 3 weeks (whichever hits first) → force commit OR pivot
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
├─ IMPACT: Substitute with SnapFlow (arXiv:2604.05656) — real π0.5 distillation,
│           274ms → 83ms on Jetson; or ActDistill (arXiv:2511.18082) — action-guided VLA distillation.
└─ STATUS: Resolved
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
│   ├─ Compute: Modal H200, 5 min runtime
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
│   ├─ L24-L29 slice validated (top-10 robot heads concentrated in L24-L27)
│   └─ Within-layer reshuffle (L27.x slightly drop) consistent with paper's
│       "slice-level enrichment, not within-layer law" framing
├─ DECISION IMPACTS:
│   ├─ [D1] Substrate choice CONFIRMED for robot domain
│   ├─ [D1.1] Slice band still pending P1.1 — but L24-L29 well-supported
│   └─ Foundation for entire research program validated
├─ PUBLISHABILITY: Standalone short-paper material — first demonstration that
│                    paper's dual-measurement protocol's named heads transfer to
│                    robot-domain inputs.
├─ FILES:
│   ├─ results/vla_probes/p_text_robot/p_text_robot_L24_29.json
│   └─ results/vla_probes/p_text_robot/comparison.json
└─ STATUS: Logged; spawns [R2 P1.1 layer probe] + [R3 P-Baseline]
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
├─ TRIGGER: 3-week probe cap exceeded without convergence; OR results suggest
│           independent research can't reach practical impact at this scale
├─ STATUS: Not triggered
└─ STILL RESERVED AS CONTINGENCY
```

---

## Active decision (current state)

```
[CURRENT] Continue Option C: P1.1 layer probe + P-Baseline setup in parallel
├─ TRIGGERED BY: [R1] P0.1 strong signal
├─ RATIONALE: Strong-but-not-overwhelming signal (1/4 named in top-10, 4/4 in top-38)
│              warrants both confirmation (P1.1) AND extension (P-Baseline).
│              Total cost ~$80 + engineering, well within budget.
├─ EXPECTED OUTPUTS:
│   ├─ P1.1: layer band Pareto curve → resolves [Q1] / [D1.1]
│   └─ P-Baseline pipeline: ready to test substrate on actual VLA task → tackles [Q2], [Q3]
└─ NEXT NODES: [R2] P1.1 result, [R3] P-Baseline first run
```

---

## Spend tracker

| Date | Probe | Modal $ | Cumulative | % of $700 cap |
|---|---|---:|---:|---:|
| 2026-05-18 | P0.1 robot text | $0.50 | $0.50 | 0.07% |
| (pending) | P1.1 layer sweep | est ~$80 | est $80.50 | 11.5% |
| (pending) | P-Baseline LIBERO | est ~$100-200 | est $180-280 | 26-40% |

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
