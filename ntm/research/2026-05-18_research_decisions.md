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

## TL;DR — current state + why (2026-05-19, for fresh reader)

**What the project is now**: Map the *Compute-Optimal Inference Extraction Pareto curve* for VLAs built on a frozen Gemma 4 31B. For each extraction strategy (slice / multi-tap / full+LoRA / distillation / quantized…), measure {FLOPs, params trained, memory} vs LIBERO sim success rate. Scaling-law-style honest science for small-resource labs. Reframe locked at [PIV-4].

**Why this and not Pi replication**: We cannot match Pi's compute ($10M+ for end-to-end VLA training). Our contribution is the *trade-off map*, not the absolute top of the chart — "given budget B, here is the best extraction strategy" is novel and tractable.

**What we did so far and why** (chronology):

1. **[M1] Original mission**: Frugal Foundation VLA via slice extraction. Inherited paper's "Borrowed Geometry" thesis: pretrained LLM mid-layer slices carry transferable geometry. Plan was to extract L24-L29 + thin interface + FAST+ + flow-matching head and match Pi-class results cheap.

2. **Phase 0 verification [V1-V8]**: Verified / debunked the building-block claims. PLE was misattributed (not in 31B); FAST+, vision tower, KI all real. Cleared the launch pad.

3. **Phase 1 text probes [R1-R6]**: Tested if paper's named copy heads (L26.28 etc.) survive in robot-domain English. They did. Then asked: is L24-L29 actually the best 6L slice for robot inputs? Layer sweep showed L24-L29 ranked LAST of 5 candidate 6L bands. L30-L35 + L42-L47 tied first. Substrate shifted off the paper canonical.

4. **Methodology pivot [D11]**: Text probes alone aren't enough; vision-input probes opened to test substrate on actual VLA-shaped inputs.

5. **Phase 2 vision separability [R7-R9]**: Vision probes flipped the ranking again — L36-L41 won at moderate N, then L37-L41 narrowly at large N. Linear-probe winners thrash.

6. **Phase 3 action prediction [R10-R16]**: Direct action regression. Reversal #1: L30-L35 wins chunk-level prediction. Reversal #2: MLP training shows L36-L41 fails catastrophically (-91% on first pilot, then 67% failure rate across replications). Substrate FRAGILITY is the load-bearing finding here — linear probes were misleading. **L30-L35 emerged as the only 0-failure substrate across 5+ runs at scale.**

7. **Phase 4 P-Baseline [R17 + Phase 4 full]**: Built proper batched-SGD trainer (`src/vla/train_baseline.py`). Smoke run 69.76% MSE reduction; full run **70.26% MSE reduction at val_mse=0.0667** on L30-L35 + MLP head. Pipeline validated.

8. **Gemini deep research on VLA proxies [V18]**: After val_MSE=0.0667, asked the field's predictive proxies for BC success. Found val MSE alone is necessary-but-not-sufficient (>0.30 threshold). Validated proxies: Orthogonal Procrustes (r≈0.43-0.44 with BC success), Feature-Action PMI, DCT energy. Debunked: linear CKA, ImageNet-probe accuracy.

9. **Honest audit [V19]**: Took stock. Surfaced 8 confounds. Most damning: every production VLA (Pi / OpenVLA / RT-2 / Octo) uses *full* frozen LLM + cross-attention; nobody extracts a slice + mean-pools + does MSE regression. Our architecture is contrarian by construction.

10. **Reframe [PIV-4]**: User inverted the contrarianism — it's not a bug, it's the *contribution*. Not "build Pi cheaply" but "map the extraction frontier." Compute-Optimal Inference Extraction for VLAs.

11. **Modal infra rewrite [D12]**: Old pipeline reloaded Gemma 4 31B and re-ran vision tower on every probe → ~95% compute waste. Refactored to cache-once-train-many: `cache_vision` → `cache_slice` → `train_probe` → `eval_procrustes`. Drops `D2`/`D2.1`/`D3` constraints; image deps cleaned.

12. **Gemini engineering review [V20]**: Caught 4 must-apply gotchas for sim rollouts (mean-pool ambiguity control, action un-normalization, k-step replan, preprocessing parity) and 5 missing exposures we self-identified (notably: P-Baseline has NO instruction conditioning — we're solving image-only BC, a subset of the VLA problem; must disclose).

13. **Sim-rollout priority [D13]**: Procrustes was the queued next step. Demoted — still a proxy. LIBERO sim rollouts are the only ground truth for the Pareto curve. Procrustes deferred (cheap, run later as cross-check).

14. **Pre-flight verifications [V21], [V22], [V23]**: Modal does headless MuJoCo via EGL; openpi `examples/libero/main.py` provides reusable env loop (replan=5, settle=10, N=50/task, max_steps spatial=220, 180° rotation); lerobot actions already normalized to [-1, 1] — no inverse transform needed at rollout.

**What we're doing now**: writing `infra/modal_libero.py` + `src/vla/eval_libero.py` to run the L30-L35 P-Baseline checkpoint on LIBERO-Spatial. That gives the *first* Pareto point. Then we build S2 (12L slice), S3 (multi-tap), S4 (full + LoRA) and plot the curve.

**What we deliberately deferred**:
- Procrustes-only matrix experiments (still cheap; revisit as cross-check after sim landing)
- Cross-substrate atlas Gemma 3 27B
- Instruction conditioning (current scope: image-only BC; revisit as Pareto axis later)
- FAST+ tokenization (HF integration unstable; may re-enter as Pareto variant)

**What's in flight right now**: `bh1thb8rm` — L24-L29 paper baseline retry using the OLD code path. Modal snapshots at spawn, so it finishes unaffected by [D12] refactor. Result is the apples-to-apples comparison number vs the Phase 4 L30-L35 70.26%.

**Hard constraints in effect**:
- All compute on Modal or remote GPU; never local Mac.
- Spend cap $700; current ~$96.
- No try/catch hiding bugs; no result snapshots; commit specific files; never `git add -A`.

For full lineage on any node, follow PARENT / DOWNSTREAM links downward.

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
└─ STATUS: SUPERSEDED by [PIV-4] (2026-05-19). Under the Pareto-curve reframe,
            KI is no longer THE freeze pattern — it is ONE strategy (S4: full
            frozen + LoRA / KI-style trainable interface) among several. Real
            current freeze pattern for the L30-L35 P-Baseline checkpoint is
            full-freeze on the slice + trainable MLP head. KI becomes a
            specific point on the strategy axis, not a project-wide choice.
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
└─ STATUS: SUPERSEDED by [PIV-4] (2026-05-19). Current P-Baseline uses a
            ~6M MLP head (5376 → 1024 → 70) on mean-pooled slice features —
            NOT a 300M flow-matching expert. Flow-matching head returns as
            ONE point on the Pareto-curve strategy axis (potential S* variant)
            but is not the locked default.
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
└─ STATUS: REJECTED in practice (2026-05-19). FAST+ HF integration repeatedly
            broke (scipy → sentencepiece → tiktoken → tokenizers → protobuf
            cascade). Pivoted to raw 70-dim action-chunk MSE regression. This
            loses the autoregressive structure FAST+ provides and is captured
            as confound C4 in [V19]. FAST+ may re-enter as a Pareto-curve
            variant if/when HF release stabilizes, but is NOT the current
            action representation. Under [PIV-4] reframe the action
            representation itself becomes an axis to compare, not a fixed
            decision.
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
├─ DECISION TRIGGER: layer activation peak determines band
└─ STATUS: RESOLVED by [D1.1] FINAL — L30-L35 across 5+ runs, 0% MLP failure.

[Q2] Does substrate transfer beyond text-probing to VLA training?
├─ PARENT: [D1] / [R1]
├─ NEXT PROBE: P-Baseline on LIBERO-Spatial
├─ DECISION TRIGGER: pass = continue plan; fail = pivot to KI fine-tune
└─ STATUS: PARTIAL. Transfers to action-chunk MSE regression (70.26% MSE reduction
            Phase 4). NOT yet confirmed at sim-rollout level — [D13] is testing this now.

[Q3] Does substrate-vs-random gap hold on LeRobot vision-action data?
├─ PARENT: [R1]
├─ NEXT PROBE: P-Baseline NC1 control (random GemmaSlice init)
├─ DECISION TRIGGER: gap < 10pt → substrate not load-bearing
└─ STATUS: OPEN. NC1 control deferred for post-[D13] first Pareto point.

[Q4] Stability under sensor noise (LeRobot-specific advantage)?
├─ PARENT: [M1] Mission (cheap hardware regime)
├─ NEXT PROBE: P-Stability (Tier 3)
├─ DECISION TRIGGER: gap widens with noise → killer LeRobot paper
└─ STATUS: SUPERSEDED by [PIV-4] framing. Re-enters as a Pareto axis (robustness
            per extraction strategy) if first Pareto curve signals signal.

[Q5] Sample efficiency at LeRobot data scale (5h, 20h, 100h)?
├─ PARENT: [M1] Mission (data efficiency axis)
├─ NEXT PROBE: P-Sample (Tier 3)
├─ DECISION TRIGGER: substantial → publication; null → pivot
└─ STATUS: SUPERSEDED by [PIV-4] framing. Sample efficiency may re-enter
            as separate Pareto axis (data-FLOP cost per strategy).

[Q6] Cross-substrate generalization (Qwen 3 32B, Gemma 3 27B)?
├─ PARENT: [V1] (single-substrate is paper's weakness)
├─ NEXT PROBE: I3 atlas extension (parallel, dedicated GH200)
├─ DECISION TRIGGER: same primitives appear → PRH validation; absent → substrate-specific finding
└─ STATUS: DEFERRED (still open, lower priority). [D13] sim rollouts take precedence;
            cross-substrate atlas re-queues after first Pareto point lands.

[Q7] Does mean-pool destroy spatial information needed for manipulation?
├─ PARENT: [V20] G1 — Gemini engineering review
├─ NEXT PROBE: control-head variant on S1 (spatial-preserving head: flatten or
│              thin cross-attn) only if S1 mean-pool sim success < 10%.
├─ DECISION TRIGGER: if control-head ≥ 40% and mean-pool < 10% → mean-pool is the
│                    bottleneck, not the slice. Re-architect head before further work.
└─ STATUS: OPEN — gated on S1 sim result.

[Q8] Where does slice-extraction break vs other strategies on the Pareto curve?
├─ PARENT: [PIV-4]
├─ NEXT PROBE: build S2 (12L slice), S3 (multi-tap), S4 (full+LoRA), plot vs S1.
├─ DECISION TRIGGER: identify the FLOPs threshold at which extraction-quality
│                    elbows; that elbow is the "frugal sweet spot."
└─ STATUS: OPEN — gated on first Pareto point landing under [D13].

[Q9] Does instruction conditioning materially change extraction-strategy ranking?
├─ PARENT: [V20] M1 — current P-Baseline has no language input.
├─ NEXT PROBE: add language tokens to the policy pipeline (Gemma 4 text embed →
│              concat with vision features), retrain best strategy, re-evaluate.
├─ DECISION TRIGGER: if instruction conditioning shifts the Pareto rankings,
│                    the image-only result is INCOMPLETE; must disclose and
│                    re-do at minimum the top strategy with language.
└─ STATUS: OPEN — currently disclosed as a limitation in [V20].

[Q10] How do we account for FLOPs across S1-S7 strategies?
├─ PARENT: [V20] M5 — Pareto curve requires explicit FLOP accounting.
├─ NEXT PROBE: instrument FLOPs for forward pass per strategy (transformers
│              has builtin estimators; or use fvcore/ptflops).
├─ DECISION TRIGGER: report consistent FLOPs alongside every sim-success number
│                    on the Pareto plot. Without this, "extraction-efficient"
│                    is unfalsifiable.
└─ STATUS: OPEN — needs implementation alongside eval_libero.py build.
```

---

## Decision tree diagram (compact view, refreshed 2026-05-19 evening)

```
                       [M1] Mission: Frugal Foundation VLA
                                       │
                                       ▼
         ┌─────── Phase 0-1 verifications [V1-V8] ───────┐
         │   PLE misattributed (discard); FAST+ real;    │
         │   KI real; vision tower real.                  │
         └────────────────────────────────────────────────┘
                                       │
                                       ▼
            ┌─────── [D1] Substrate = Gemma 4 31B (locked) ───────┐
            │                                                       │
            ▼                                                       ▼
        [D1.1] Slice band                                  [D5] Vision encoder
        L24-L29 ──► L30-L35 (FINAL after [R12-R17])      = Gemma 4 native tower
                                                                    │
                                                                    │
        [D2] Freeze = KI  ◄── SUPERSEDED by [PIV-4]                │
        [D2.1] 300M flow-matching head ◄── SUPERSEDED by [PIV-4]   │
        [D3] FAST+ tokenizer ◄── REJECTED in practice (HF broken)  │
                                                                    │
            ┌───────────────────────────────────────────────────────┘
            │
            ▼
       [D11] Methodology pivot: text probes → VLA-direct probes
            │
            ▼
       Phase 2-4 results [R7-R17 + Phase 4 full]
       Substrate fragility finding (linear probe winner ≠ MLP winner)
       L30-L35 only substrate with 0% MLP failure rate
       P-Baseline val_mse=0.0667 → 70.26% MSE reduction
            │
            ▼
       [V18] Gemini deep research: VLA success proxies
       Procrustes r=0.43-0.44 with BC success — cheap validated proxy
            │
            ▼
       [V19] Honest audit — 8 confounds identified
            │
            ▼
       [PIV-4] REFRAME: Compute-Optimal Inference Extraction Pareto curve
       Not Pi replication, but the trade-off map
            │
            ├──► [D12] Infra rewrite: cache-once-train-many Modal pipeline
            │        Drops 95% compute waste
            │
            └──► [D13] Sim-rollout priority (Procrustes deferred)
                    │
                    ├──► [V20] Gemini engineering review (G1-G4 mitigations)
                    ├──► [V21] Modal MuJoCo via EGL verified
                    ├──► [V22] openpi LIBERO eval pattern adapted
                    ├──► [V23] LIBERO actions already in [-1,1] (no transform)
                    │
                    ▼
              CURRENT BUILD:
                  infra/modal_libero.py
                  src/vla/eval_libero.py
                  → first Pareto point on L30-L35 P-Baseline
                  → then S2, S3, S4 strategies fill the curve

       In flight side-quest: bh1thb8rm (L24-L29 baseline retry)
       Compute cap: $700 budget; $96 spent; ~$600 headroom.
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

## Active state (refreshed 2026-05-19 evening)

```
[CURRENT] Phase 5 — extraction-Pareto curve (post-[PIV-4] reframe)
├─ Phases 1-4 RESOLVED: substrate = L30-L35; P-Baseline val_mse=0.0667
│                       (70.26% MSE reduction); pipeline validated.
├─ REFRAME [PIV-4]: not Pi replication, but extraction-efficiency Pareto curve.
├─ IMMEDIATE PRIORITY [D13]: LIBERO sim rollouts for ground-truth task
│   success per extraction strategy.
├─ INFRA [D12]: cache-once-train-many Modal pipeline shipped (~95% waste eliminated).
├─ PRE-FLIGHT FOR SIM ROLLOUTS:
│   ├─ [V21] Modal MuJoCo via EGL — verified ✓
│   ├─ [V22] openpi eval pattern — adapted ✓
│   └─ [V23] action normalization — already [-1,1], no transform ✓
├─ IN FLIGHT:
│   └─ bh1thb8rm — L24-L29 paper baseline retry (OLD code path, Modal snapshot).
│      Once landed: apples-to-apples comparison number for the Pareto S1 vs
│      "paper-canonical-substrate" baseline.
├─ NEXT BUILD:
│   ├─ infra/modal_libero.py — Modal app with MuJoCo+LIBERO image (lerobot[libero])
│   └─ src/vla/eval_libero.py — Gemma policy wrapper + openpi-pattern eval loop,
│      with [V20] G1-G4 mitigations baked in (control-head hook, action clip to
│      [-1,1], replan_steps=5, preprocessing parity with training cache).
├─ FIRST PARETO POINT: run trained L30-L35 P-Baseline checkpoint on
│   LIBERO-Spatial (10 tasks × 50 episodes = 500 trials). Cost ~$15-30.
├─ DEFERRED (will revisit, not abandoned):
│   ├─ Procrustes proxy matrix — still cheap; cross-check once sim landing
│   ├─ Cross-substrate atlas Gemma 3 27B
│   ├─ Instruction conditioning (current scope: image-only BC)
│   └─ FAST+ tokenization (HF integration unstable)
└─ KILL CRITERIA:
    ├─ S1 sim success <10% AND control-head also <10% → slice extraction
    │   hypothesis FALSIFIED; pivot to S4-style full+LoRA reference.
    ├─ S1 sim success <10% but control-head ≥40% → mean-pool destroys signal;
    │   re-architect head before declaring slice dead.
    └─ S1 sim success ≥30% → continue Pareto curve build (S2 12L, S3 multi-tap, S4 full+LoRA).
```

---

## Spend tracker (updated 2026-05-19 evening)

| Phase | Probes/runs | Modal $ | Cumulative |
|---|---:|---:|---:|
| Phase 1 (text probes) | 5 | $2.50 | $2.50 |
| Phase 1 atlas | 1 (10 bands) | $5.00 | $7.50 |
| Phase 2 (vision direct) | 4 | $5-10 | ~$17 |
| Phase 3 (P-Baseline pilot) | 4 | $8-12 | ~$30 |
| Phase 3b-d (scaled) | 3 | $25-30 | ~$60 |
| Phase 4 (P-Baseline) | 1 smoke + 1 full landed | ~$20 | ~$95 |
| Phase 4 retry attempts | 2 failed (Modal infra outage) | ~$0 (no compute) | ~$95 |
| Phase 5 pre-flight | 1 action audit + 2 research agents | ~$0.50 | ~$96 |
| Phase 5 in flight | bh1thb8rm L24-L29 baseline retry | ~$15-25 est. | TBD |

**Total spent through 2026-05-19 evening: ~$96** (13.7% of $700 cap). 20+ probes / training runs. ~$600 budget remaining for sim rollouts + Pareto curve build + cross-substrate atlas.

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

### Phase 4 full COMPLETED
- L30-L35, N=2000, 500 epochs, batched SGD
- Original background `b39as408g`, retries on Modal outage day
- **Final val_mse = 0.0667 → 70.26% MSE reduction vs train-mean baseline**
- Checkpoint saved at `{RESULTS}/p_baseline/best_checkpoint.pt`
- This is the model used for the FIRST Pareto point sim rollout under [D13].

### Phase 4 L24-L29 paper baseline — still chasing
- Two retries failed on Modal infra outage (codes 800VAMOA, ZOZ5IAWY, J4NZ15KW)
- Current in-flight: `bh1thb8rm` — once landed, gives apples-to-apples
  L24-L29 number under identical batched-SGD pipeline.
- Existing L24-L29 data points (Phase 3 multi-seed): 47-67% range across runs,
  vs L30-L35 at 68-73%. Confirms 5-25pp substrate advantage but at less controlled
  variance.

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

**STATUS UPDATE (2026-05-19 evening)**: Procrustes IS validated as a cheap proxy
but it is still a proxy. [D13] demoted Procrustes-first → LIBERO sim rollouts
first (ground truth, only way to populate the [PIV-4] Pareto curve with real
task-success numbers). Procrustes deferred — not abandoned. It re-enters as a
cross-check after the first Pareto point lands. The paper-name confabulation
caveat (ProGAL-VLA, GuidedVLA, TDQC, etc.) means the r=0.43-0.44 number itself
should be re-verified before it is reported in any external write-up.

---

## [V19] Honest audit — confounds, wrong assumptions (2026-05-19)

**Trigger**: User asked to take stock — find dumb mistakes, confounds, wrong assumptions. Would top researchers pursue this direction?

### Confounds identified

- **C1 Proxy chain unvalidated end-to-end**. TxtCopy → vision separability → linear probe MSE → P-Baseline 70% MSE reduction → "VLA will work" — every link is proxy. No sim rollout. No validated chain.
- **C2 Architecture mismatch with every production VLA**. Pi / OpenVLA / RT-2 / Gemini Robotics / Octo all use full frozen LLM + thin trainable interface. We use 6-of-60 decoder layers + mean-pool + MLP + MSE. **Nobody extracts a slice in production.**
- **C3 Mean-pool destroys spatial info needed for manipulation**. Production VLAs use cross-attention from action queries to spatial vision tokens. We collapse to a single 5376-dim vector.
- **C4 FAST+ rejected for engineering reasons, not principled**. HF integration broke → pivoted to MSE regression. Lost autoregressive structure and sample diversity.
- **C5 Paper this generalizes from is synthetic** (Dyck-2, copy, OGBench). Robotics needs world model + spatial reasoning + grounding — structurally different.
- **C6 L30-L35 finding is narrow**: one dataset (LIBERO-Spatial), one head (MLP), one pool (mean), one target (raw 70-dim chunk). Substrate fragility (L36-L41 67% fail) suggests metrics are noisy.
- **C7 MSE on action chunks ≠ task success**. Compounding errors, missed grasps, drift not captured by MSE.
- **C8 "Substrate extraction saves compute" unvalidated**. Save what? Inference? Training? No FLOP accounting.

### Senior-researcher reality check

Would DeepMind robotics / Pi Labs / OpenVLA team pursue exactly this? **No** — they'd say slice extraction throws away signal we need, MSE is wrong loss, mean-pool destroys spatial structure.

But the user's reframe (see [PIV-4]) inverts most of these from confounds into the contribution.

### What survives the reframe (still real concerns)

- C1 proxy chain (still need sim rollouts)
- C3 mean-pool spatial loss (needs control experiment)
- C6 single narrow metric (needs multi-axis eval)
- C7 MSE vs task success (only sim resolves)
- C8 explicit FLOP accounting needed

### Status
Locked — informs [PIV-4] reframe and [D13] sim-rollout priority.

---

## [PIV-4] Reframe: Compute-Optimal Inference Extraction for VLAs (2026-05-19)

```
[PIV-4] Frame as extraction-Pareto, not Pi replication
├─ TYPE: Pivot (program-level framing)
├─ DATE: 2026-05-19
├─ PARENT: [M1] Frugal Foundation VLA
├─ CONTEXT: Audit [V19] showed our approach is contrarian to all production VLA practice.
│           User reframed: contrarian-by-constraint IS the contribution. We're not
│           competing with Pi — we're mapping the extraction-efficiency frontier so
│           small labs know how to build VLA cheap.
├─ NEW QUESTION:
│       "Given budget B (FLOPs / params / memory), what extraction strategy
│        from a frozen LLM maximizes VLA task success?"
│   Chinchilla-style compute-optimal but for inference-time knowledge extraction.
├─ WHY THIS RECASTS THE AUDIT:
│   ├─ C2 architecture mismatch with production → NOT a confound, IT'S the thesis
│   ├─ C5 paper is synthetic → orthogonal; the extraction-curve question is new
│   └─ C1, C3, C6, C7, C8 still stand — methodology rigor still required
├─ DELIVERABLE: Pareto curve = {extraction strategy → LIBERO success rate} with
│               explicit FLOP cost per strategy. At least 3 points.
├─ EXTRACTION STRATEGIES TO COMPARE:
│   ├─ S1: 6L contiguous slice + MLP (current P-Baseline)
│   ├─ S2: 12L slice (e.g. L24-L35)
│   ├─ S3: Single-layer multi-tap concat (e.g. L18+L30+L42)
│   ├─ S4: Full frozen Gemma + LoRA adapter on output head (production reference)
│   ├─ S5: Distillation → 1B student
│   ├─ S6: KV-cache reuse from one fwd pass
│   └─ S7: Quantized full + thin head
├─ NON-NEGOTIABLES:
│   ├─ Ground-truth task success via LIBERO sim rollouts (not Procrustes alone)
│   ├─ Apples-to-apples head architecture across strategies (control variable)
│   ├─ Explicit FLOP accounting per strategy
│   ├─ At least 3 strategies on the curve (1 point isn't a Pareto)
│   └─ Multi-seed protocol (LIBERO sim is stochastic)
├─ DOWNSTREAM: [D12] Engineering rewrite, [D13] Sim-rollout priority
└─ STATUS: Locked
```

---

## [V20] Gemini engineering review — sim rollout gotchas (2026-05-19)

**Trigger**: Asked Gemini for review of sim-rollout build. Mix of real gold + standard fluff + missed exposures.

### GOLD — must apply

- **G1 Causal ambiguity (mean-pool vs slice)**. If S1 fails <10% sim success, can't tell whether 6L slice is too thin OR mean-pool destroyed signal. **Mitigation**: run a control with spatial-preserving head (flatten patches or thin cross-attn) before declaring slice-extraction dead.
- **G2 Action un-normalization**. LIBERO actions in lerobot dataset are likely normalized. If model predicts normalized space and we pass to env.step() without inverse transform, robot twitches at origin → false negative. **Need**: audit our `actions.pt` statistics, apply inverse transform at rollout.
- **G3 Action chunk execution + k-step replan**. Open-loop H=10 chunk → compounding error → drift. **Need**: execute first k=3 steps, observe, replan. (Temporal ensembling is upgrade path.)
- **G4 Preprocessing parity**. Gemma 4 native vision processor applies SigLIP-style norm. LIBERO env returns raw uint8. **Need**: use identical `processor.image_processor` at both train and eval.

### Standard (good structure but unverified API)

- Eval blueprint shape (`ParetoVLAPolicy` class, modular extractor + head) is fine
- Specific API names (`env.task.language`, `obs['agentview_image']`, `env.max_steps`) are guessed — will fail on first run, must verify against actual LIBERO codebase
- N=20 episodes too few: ±22% CI at p=0.5 — need N=50/task × 10 tasks for usable signal

### Missing exposures Gemini did NOT identify

- **M1 No instruction conditioning in P-Baseline**. Current model: image → MLP → actions. Pure image-conditioned BC. We're not solving the VLA problem — we're solving a SUBSET. Must disclose as limitation OR add language conditioning to extraction wrapper.
- **M2 Modal MuJoCo headless support unverified**. LIBERO needs MuJoCo + EGL/OSMesa. Whether Modal images support this needs check BEFORE committing.
- **M3 Train-test normalization unaudited**. Never verified what transform `lerobot/libero_spatial_image` applies to actions. Our `actions.pt` cache statistics not checked.
- **M4 PaliGemma vs Gemma 4 vision tokenizer mismatch**. openpi's `evaluate_libero.py` assumes PaliGemma SigLIP — borrowing it has subtle pitfalls.
- **M5 FLOPs accounting absent from blueprint**. Required for any "extraction-efficient" claim.

### Status
Locked. G1-G4 + M1-M5 enter the sim-rollout build spec.

---

## [D12] Engineering rewrite — cache-driven Modal pipeline (2026-05-19)

```
[D12] Replace wasteful Modal app with cache-once, train-many architecture
├─ TYPE: Decision (infrastructure)
├─ DATE: 2026-05-19
├─ PARENT: [PIV-4] (extraction Pareto requires many runs across strategies)
├─ CONTEXT: Old infra/modal_vla.py = 647 lines, 20+ entrypoints, no cache.
│           Every probe re-downloaded Gemma 4 31B (~30s, 60GB) and re-ran
│           vision tower over LIBERO (~3-5 min) before doing ~10s of actual
│           probe work. ~95% compute waste. Pareto-curve research requires
│           many MLP runs across slices/strategies — waste compounds.
├─ ALTERNATIVES CONSIDERED:
│   ├─ Switch to L40S for cheaper MLP → REJECTED (L40S 48GB < 60GB Gemma 4 31B)
│   ├─ Add caching to existing 647-line file → REJECTED (technical debt)
│   └─ Clean redesign with split functions → CHOSEN
├─ NEW ARCHITECTURE:
│       cache_vision    one-time per dataset  ~$5
│       cache_slice     one-time per substrate  ~$1
│       train_probe     many runs, no Gemma load  ~$0.10 warm
│       eval_procrustes CPU only  ~$0.01
│   Three volumes: gemma-4-31b (read), ntm-vla-cache (rw), ntm-vla-results (rw).
│   All H200 (Gemma 4 31B needs >60GB).
├─ FILES TOUCHED:
│   ├─ infra/modal_vla.py: 647 → 196 lines (-70%)
│   ├─ src/vla/train_baseline.py: 329 → 190 lines, cache-driven
│   ├─ src/vla/caching.py: NEW, 259 lines
│   ├─ src/vla/probes/p_procrustes.py: NEW, 130 lines
│   └─ Image deps: dropped scipy/sentencepiece/tiktoken/tokenizers/protobuf (FAST+ residue)
├─ DOWNSTREAM:
│   ├─ Enables [PIV-4] Pareto curve experiments at low marginal cost
│   ├─ In-flight L24-L29 baseline (job bh1thb8rm) unaffected — Modal snapshots at spawn
│   └─ Unblocks [D13] sim rollout work
└─ STATUS: Locked
```

---

## [D13] Pivot from Procrustes-first to LIBERO sim rollouts first (2026-05-19)

```
[D13] LIBERO sim rollouts become the immediate non-negotiable
├─ TYPE: Pivot (experiment priority)
├─ DATE: 2026-05-19
├─ PARENT: [PIV-4] + [V19] (proxy chain still unvalidated)
├─ CONTEXT: After [PIV-4] reframe, Procrustes is still just another proxy
│           (validated correlation r≈0.43-0.44 but proxy nonetheless). The
│           Pareto-curve research REQUIRES ground-truth task success per
│           strategy. Sim rollout is the only non-proxy point.
├─ ALTERNATIVES CONSIDERED:
│   ├─ Procrustes-first on cached features → REJECTED (still proxy, decision-gating value < cost saved)
│   ├─ Cross-substrate atlas Gemma 3 27B → DEFERRED (PRH-level, secondary to Pareto)
│   └─ LIBERO sim rollouts first → CHOSEN (ground truth, unblocks Pareto)
├─ NEW IMMEDIATE PRIORITY ORDER:
│   1. Audit actions.pt normalization statistics on Modal (cache already on volume)
│   2. Verify Modal MuJoCo headless support (LIBERO needs MuJoCo + EGL/OSMesa).
│      Fallback if Modal fails: remote GPU server (H100/GH200/L40S boxes per memory).
│      NEVER local Mac — all experiments run on Modal or remote GPU.
│   3. Fetch openpi evaluate_libero.py as reference (adapt for Gemma 4 vision tower)
│   4. Build eval_libero.py with G1-G4 from day one (control head, un-norm, k-replan, parity)
│   5. Run L30-L35 P-Baseline in sim → first Pareto point
│   6. Build S2/S3/S4 extraction strategies → fill the curve
├─ PAUSED:
│   ├─ Procrustes-only matrix experiments
│   ├─ Cross-substrate atlas
│   └─ Phase 5 substrate broadening
├─ STATUS: Locked
```

---

## [V21] Modal MuJoCo / LIBERO support verified (2026-05-19)

**Trigger**: [D13] step 2 — verify Modal can run headless MuJoCo before committing platform.

**Findings** (research agent):
- Modal Linux GPU containers DO support EGL-accelerated headless MuJoCo. Our existing `infra/modal_app.py` already runs `mujoco>=3.1.6` + `dm_control` for OGBench — same pattern extends to LIBERO.
- **Image recipe** for LIBERO:
  - apt: `libegl1 libgles2 libglvnd0 libgl1 libosmesa6 libglfw3`
  - env: `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`, `NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility,video`
  - `MUJOCO_GL` MUST be set on the image, not at function entry (silent fallback otherwise).
- **Best LIBERO install path**: LeRobot — `pip install -e "lerobot[libero]"`. HuggingFace actively maintains. Used to reproduce Pi0.5 at 97.5% on 8×H100. Modern mujoco + robosuite + gymnasium stack.
  - Alternatives: openpi's git-vendored LIBERO (Docker-Compose, older), openvla-oft (Moojink) — both viable but more setup.
- **Gotchas**:
  - GLFW will hang on Modal (no display); never set `MUJOCO_GL=glfw`.
  - OSMesa = CPU fallback, ~10× slower, useful if EGL ICD JSON missing.
  - LIBERO downloads ~10 GB BDDL task assets on first run → cache to Modal volume.
  - Per project rules: no try-catch around mujoco import; let fail loudly.
- **Fallback**: `MUJOCO_GL=osmesa` (CPU bulletproof) or remote GPU box. Not needed.

**Decision**: Stick with Modal. Add MuJoCo+LIBERO support to `infra/modal_vla.py` image. New volume `ntm-vla-libero-assets` for BDDL caching.

**Status**: Locked.

---

## [V22] openpi LIBERO eval pattern (2026-05-19)

**Trigger**: [D13] step 3 — adapt openpi's `examples/libero/main.py` for our Gemma 4 VLA.

**Reusable wholesale**:
- Env setup: `from libero.libero import benchmark, get_libero_path`, `from libero.libero.envs import OffScreenRenderEnv`. Get task suite, task, initial states. Render @ 256×256.
- **k-step replan**: openpi uses `replan_steps=5` (we'd been guessing k=3 — adopt 5).
- **Settling wait**: `num_steps_wait=10` dummy action `[0]*6 + [-1.0]` before first real prediction.
- **Per-suite max_steps**: spatial=220, object=280, goal=300, libero_10=520, libero_90=400.
- **N=50 per task** default.
- **Obs dict keys**: `agentview_image`, `robot0_eye_in_hand_image`, `robot0_eef_pos` (3), `robot0_eef_quat` (4 → quat→axis-angle 3), `robot0_gripper_qpos` (2). State = concat (3+3+2 = 8 dim).
- **Both images rotated 180°** (`[::-1, ::-1]`) to match train preprocessing.
- **Success metric**: sum `done` flags from env.step.

**Must swap for our Gemma 4 setup**:
- Vision preprocessing: openpi uses `resize_with_pad(224, 224)` for PaliGemma/SigLIP. Our Gemma 4 has its own native vision processor (SigLIP-derived but different image size). Use `processor.image_processor` identical to training cache.
- LIBERO action norm: openpi computes their own `norm_stats.json` from training set; we compute ours from cached `actions.pt` per [V20] G2.
- Skip websocket policy server — run policy in-process on same Modal container as MuJoCo.

**Action chunk geometry**:
- Model outputs padded chunk H × action_dim_model; openpi takes `[:, :7]` (6 pose-delta + 1 gripper).
- LIBERO actions are deltas already — so our model outputs ARE deltas (good).

**Adaptation strategy**: write `infra/modal_libero.py` as a separate Modal app (different image with MuJoCo+LIBERO deps), reuse our `train_probe` checkpoints via `ntm-vla-results` volume. Or extend `modal_vla.py` if image deps don't bloat.

**Reference files**:
- https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py
- https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/libero_policy.py
- https://huggingface.co/docs/lerobot/libero (LeRobot install path)

**Status**: Locked. Drives [D13] step 4 (eval_libero.py build).

---

## [V23] LIBERO action normalization audit (2026-05-19)

**Trigger**: [D13] step 1, [V20] G2 — confirm whether actions need inverse transform at rollout.

**Method**: Modal CPU function streams `lerobot/libero_spatial_image`, computes per-dim action statistics over 500 chunks × 10 steps = 5000 action vectors. Result: `audit_libero_actions()` in `src/vla/caching.py`.

**Result**: actions ALREADY normalized to [-1, 1] by the lerobot dataset packaging. Per-dim:

| Dim | min | max | mean | std | interpretation |
|-----|-----|-----|------|-----|----------------|
| 0 (Δx) | -0.94 | +0.94 | +0.18 | 0.44 | translation delta — full range |
| 1 (Δy) | -0.88 | +0.94 | +0.15 | 0.36 | translation delta — full range |
| 2 (Δz) | -0.94 | +0.94 | -0.19 | 0.51 | translation delta — full range |
| 3 (Δrx) | -0.16 | +0.14 | -0.005 | 0.04 | rotation delta — narrow band |
| 4 (Δry) | -0.25 | +0.23 | -0.018 | 0.07 | rotation delta — narrow band |
| 5 (Δrz) | -0.24 | +0.20 | -0.019 | 0.05 | rotation delta — narrow band |
| 6 (grip) | -1.0 | +1.0 | +0.075 | 0.997 | gripper — bimodal at extremes |

State (8-dim): 3 position (meters) + 3 axis-angle + 2 gripper qpos. NOT normalized — raw robot frame.

**Implications**:
- **[V20] G2 silent killer does NOT apply**: model output → `env.step()` directly. No norm_stats file needed.
- Our P-Baseline trained MSE on this same normalized space → output is env-compatible by construction.
- Asymmetric variance (translation ≫ rotation) is fine; MSE is per-dim balanced via flat 70-dim target.
- Recommend clip to [-1, 1] at rollout for safety against out-of-range predictions.
- State input to policy must use raw 8-dim state (positions in meters) — NOT [-1, 1].

**Status**: Locked. Resolves [D13] step 1, dismisses [V20] G2 concern.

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

(The "## TL;DR — current state + why" section near the top of this file is the
 quick-read entrypoint for fresh readers. Keep it refreshed when the program
 state changes.)
