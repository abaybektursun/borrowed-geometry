# Frugal Foundation VLA — Research Program Plan

**Date:** 2026-05-18
**Branch:** `vla-plan`
**Status:** Planning doc, post-Gemini-synthesis filter, mission-locked

---

## Mission

**Achieve frontier-lab VLA results at a fraction of frontier-lab resources.**

Pi/GR00T/Figure win by scale: hundreds of millions in funding, proprietary data hoards, multi-node H100 clusters. We win by extraction efficiency: frozen pretrained substrate + thin interface + open data + smart specialization. Every experiment in this program contributes to one quantified efficiency axis: compute, data, parameters, or inference cost.

**Success criterion**: matched or close-to-matched Pi-class open-benchmark performance at <1% compute, <10% data, <0.1% trainable parameters, on consumer-grade target hardware (LeRobot SO-100/SO-101/Koch/Moss, XLE arm).

**Not the goal**: beating Pi on industrial-grade dexterous manipulation. Wrong regime. Pi has the resources; we have the efficiency thesis.

---

## Resource axes (every paper hits one or more)

| Axis | Lever | Headline framing |
|---|---|---|
| **Compute** | Frozen substrate (no gradient on 2.93B params) | "Pi-class performance at X% of Pi's training compute" |
| **Data** | Substrate stability + sample efficiency | "Pi-class performance at X% of Pi's demonstration hours" |
| **Parameters** | Named-head load-bearing analysis + distillation | "Pi-class performance at X% of Pi's trainable parameters" |
| **Inference** | Edge distillation Pareto | "Pi-class performance running on $35 Raspberry Pi 5" |

Every Phase 2-4 experiment quantifies a resource ratio vs Pi/GR00T published baselines.

---

## Project scope

Train a foundational VLA on frozen Gemma 4 31B substrate using aggregate open-source robot data (~10k action-labeled hours + ~5k ego-video co-train), specialize for consumer hardware (XLE arm + LeRobot-family arms: SO-100/SO-101/Koch/Moss). Budget: ~$2,000 Modal credits + dedicated GPU servers (H100 dev, GH200 Washington, Agent 4 L40S).

Anchored on the "Borrowed Geometry" paper (frozen L24–L29 slice + thin interface, +59pt OGBench cube-task1 isolation, named heads via dual measurement). Extended by Pi's Knowledge Insulation evidence (May 2025) — gradient-asymmetric routing preserves substrate while training high-frequency action expert.

---

## Evidence sources

1. Paper (arxiv shipped, commit `d858d05`)
2. ICML version with M2 cube head-ablation specificity (n=30 at 3.2× over neg-control)
3. Pi research (π0, π0.5, π0-FAST, π*0.6, KI paper arxiv 2505.23705)
4. Open data landscape (May 2026): ~10k action-labeled hours + ~5k ego-video aggregable
5. Gemini Deep Research synthesis (mixed quality — gold extracted below)

---

## Verified gold from Gemini synthesis

### Architectural consensus (use directly)

| Component | Decision | Source |
|---|---|---|
| Substrate | Gemma 4 31B L24–L29, fully frozen | Our paper + report convergence |
| Freeze pattern | **Knowledge Insulation** (gradient-asymmetric) | Pi KI paper (arxiv 2505.23705), May 2025 |
| Vision tower | Keep Gemma's native vision (not SigLIP/DINOv2 substitute) | Native 2D RoPE + aspect-ratio preservation |
| Action tokenizer | **FAST+** as drop-in HuggingFace AutoProcessor | Trained on ~1M trajectories cross-embodiment |
| Action expert | 200–300M parameter flow-matching, cross-attention to substrate | π0, π0.5, GR00T convergence |
| Action chunking | 16–50 steps (~0.5–1.0s @ 30Hz), parallel decode | OpenVLA-OFT, RDT-1B, π0 pattern |
| Multi-camera | Sequential token concat (3–4 views), substrate self-attention fuses | Established pattern |
| Data weighting | **n^0.43 power law** | Pi π0 paper, OpenVLA dropped DROID for final third |
| Data format | LeRobot v3 (Parquet + AV1/MP4) | RLDS chokes at distributed multi-camera scale |
| Specialization | **RECAP** (advantage-conditioned LoRA), NOT naive LoRA | Pi π*0.6 algorithm |
| Data augmentation | **MimicGen** 10× from teleop demos | Established (Mandlekar et al.) |
| Curriculum | Interleave VQA + image-captioning batches with action training | Established anti-forgetting principle |
| Precision | bf16 FSDP, never fp8 for gradient updates | Stability requirement |
| Pre-training validation | "Data replay" — physical mimic of trajectories on target arm | Mandatory practical step |

### Knowledge Insulation mechanism

VLM substrate (Gemma 4 31B slice) gets gradients only from:
- Discrete action token cross-entropy loss
- Web VL co-training data

Action expert (flow matching) is gradient-stopped on substrate K/V via `sg(Kb(Xb))` in cross-attention.

Result: substrate preserves pretrained representations while action expert learns high-frequency continuous control.

### Boundary of "freeze fails" claim

Report claims full-freeze + thin linear yields <20% success on dexterous manipulation. **Important context**:
- True for: bimanual dexterous (shirt fold, espresso, drawer-items per Pi's KI ablation)
- NOT contradicted by: our paper's results on supervised proxies + benchmark RL (OGBench, Walker2d)
- XLE/LeRobot likely simpler than Pi's dexterous suite — full-freeze may still work for pick-place class
- Resolution: build KI architecture by default; falls back to full-freeze if action expert proves unnecessary

---

## Verification results (2026-05-18 — verification agent run)

| Claim | Verdict | Action |
|---|---|---|
| **PLE in Gemma 4 31B** | **MISATTRIBUTED** — PLE lives only in E2B/E4B edge variants, NOT in the 31B dense model | **Discard any architectural argument relying on PLE in our substrate.** Our 31B slice has only the standard residual stream — no per-layer conditioning side-channel. |
| OmniSAT (B-spline + RVQ, 6.8× compression) | REAL (arXiv:2510.09667, Oct 2025, under ICLR 2026 review) | Use for action tokenization; cite arxiv ID |
| Gemma 4 E2B "Effective 2B edge variant" | REAL — inherits MatFormer + PLE from Gemma 3n | Use for edge deployment path |
| Gemma 4 native Multi-Token Prediction (MTP) drafters | REAL — 3× speedup, lossless, official Google release May 2026 | Use for inference acceleration; reduces eval rollout compute |
| **LB-Distill** | **HALLUCINATED** — no published framework with cited specifics | **Substitute**: SnapFlow (arXiv:2604.05656) — π0.5 distilled, 274ms→83ms on Jetson; or ActDistill (arXiv:2511.18082) — action-guided VLA distillation |
| TAVIS benchmark + GALT metric | Likely hallucinated (not verified) | Ignore |
| LAP-3B as KI replication | Likely hallucinated | Ignore |
| InstructVLA 10.8% OOD improvement | Specific number suspect; principle (VQA interleaving prevents catastrophic forgetting) real | Use principle, drop specific number |

## Critical impact of verification

**PLE absence in 31B doesn't change anything for our extraction protocol.** Paper's existing experiments already work without PLE — the L24-L29 slice is extracted purely from the residual stream. We never relied on PLE conditioning. The Gemini synthesis added PLE as a justification we don't actually need.

**Substitute citations**:
- For distillation: SnapFlow (arXiv:2604.05656) — real Jetson Orin/Thor π0.5 distillation results
- For VLA distillation specifically: ActDistill (arXiv:2511.18082) — action-guided
- For action tokenization SOTA: OmniSAT (arXiv:2510.09667) — but FAST+ remains our default for first probes

---

## Likely hallucinations — discard

- Specific accuracy / latency numbers without primary citation
- TAVIS / GALT benchmark
- "Gemma 4 E2B" if it doesn't exist
- Specific "10.8%" / "6.8×" / "96.4%" / "28ms" figures

---

## What Gemini missed (paper-specific opportunities)

1. Our +59pt cube-task1 substrate-isolation result — no mention
2. Named-head dual-measurement protocol (L26.28, L27.28, L27.2, L27.3)
3. Cross-model atlas direction (Qwen 3 32B replication path)
4. Standalone student that beats teacher (D1 result on Walker2d, n=1, zero Gemma at inference)
5. Aggregate open data scale we established (~10k action-labeled + ~5k ego-video)
6. AgiBot World Beta + RoboMIND specifics

---

## Updated training recipe

```
FOUNDATIONAL VLA RECIPE (post-synthesis):

Substrate
  - Gemma 4 31B L24-L29 slice (2.93B frozen, bf16)
  - Native vision tower retained (not substituted)
  - Knowledge Insulation: discrete-token CE flows to substrate;
    flow-matching gradient blocked

Action representation
  - FAST+ tokenizer (drop-in HuggingFace AutoProcessor)
  - 16-50 step action chunks, parallel decode
  - Flow-matching action expert ~200-300M, cross-attention to substrate

Multi-camera
  - Sequential token concat (3-4 views: third-person + wrist + optional)
  - Rely on substrate's self-attention for fusion

Data mix (n^0.43 power law)
  - Core permissive: OXE + DROID + BridgeData V2 + RT-1 + RoboMIND
  - Optional NC: AgiBot World Beta (~3000h, license caveat)
  - Co-train: Ego4D + EPIC-Kitchens via latent-action proxies
  - Drop DROID's mixture weight for final third of training (OpenVLA evidence)
  - Total target: 5-10k action-labeled hours

Format
  - LeRobot v3 (Parquet + AV1/MP4) — mandatory conversion
  - Use OpenVLA prismatic loader at scale, not LeRobot's loader

Training
  - bf16 FSDP
  - Substrate frozen with KI gradient routing
  - Action expert + interface trainable
  - Pre-training "data replay" validation on XLE / LeRobot arm before launch

Eval
  - LIBERO sim (primary, cheap)
  - DROID real-robot (secondary if Franka access)
  - OGBench cube-task1 + Walker2d (cross-consistency with paper)


SPECIALIZATION (foundation → XLE/LeRobot):

  1. Collect ~5-10h teleop demos on target arm
  2. MimicGen 10× augmentation
  3. RECAP four-phase:
     a. Autonomous execution on target task
     b. Human teleop correction at failure points
     c. Value-function advantage annotation
     d. Advantage-conditioned LoRA fine-tune
  4. Deploy with high-advantage token prompt
  5. Expected: specialist-level reliability with ~5h intervention data


EDGE DEPLOYMENT (if needed):

  - Distill to ~250M-500M student
  - Verify "LB-Distill" framework exists; if not, design custom
    distillation with latency penalty in loss
  - W8A8 post-training quantization for memory
  - Target ~25-50Hz control on Jetson Orin NX
```

---

## Diagnostic battery (revised after gold extraction)

Original $2k budget had 6 diagnostics totaling ~$2,280. With Gemini consensus closing some open questions, revised:

| Diagnostic | Original | Revised | Cost | Notes |
|---|---|---|---|---|
| D1: Substrate probe (motor primitives) | Run | Run | $80 | Cheap, orthogonal |
| D2: Layer slice ablation | Run 10 configs | Run 6 configs | $400 | Cut redundant edge-layer comparisons |
| D3: Interface architecture | 4 arms | 2 arms (thin+FAST+ vs flow-expert+KI) | $200 | Consensus answers most questions |
| D4: Freeze pattern (paper vs KI) | Run | **Build into recipe directly** | $0 | KI is consensus; skip as open diagnostic |
| D5: Data mix | 4 configs | 3 configs (use n^0.43 as default, ablate AgiBot + ego-video) | $300 | Use power law from start |
| D6: Specialization curve | Naive LoRA | RECAP + MimicGen variants | $240 | Use right protocol |
| **Total** | **$2,280** | **$1,220** | | **Saves ~$1,060** |

Reallocated to:
- Larger foundational training run ($500)
- Verification agent on suspect claims ($0 — agent, not GPU)
- Reserve for iteration ($560)

---

## Mission-driven paper sequence

Each paper contributes one quantified efficiency axis. All build toward the synthesis paper.

| # | Paper | Efficiency axis | Headline framing | Status |
|---|---|---|---|---|
| **P1** | Substrate efficiency: load-bearing geometry + noise stability | Parameters + data | "6L → 1L → 30M trainable, performance retention curve at each level; substrate stability widens with sensor noise" | Q1+Q2 merged |
| **P2** | Data efficiency: sample efficiency at LeRobot data scale | Data | "Frugal substrate matches no-substrate baseline at N× less demonstrations" | Q4 |
| **P3** | Compute efficiency: hierarchical control via preserved VL | Compute | "Substrate's preserved language capability cuts training compute X% for long-horizon tasks" | Q3 |
| **P4** | Deployment efficiency: edge distillation Pareto | Inference | "31B substrate → 30M edge model preserves capability, runs at 30Hz on Pi 5" | Q5 |
| **P5** | **Synthesis — Frugal Foundation VLA** | All four axes | "Matched Pi-class open metrics at <1% compute, <10% data, <0.1% params" | Q6 |

Insurance papers (parallel, dedicated-server compute, ship regardless):

| # | Paper | Compute | Hedge against |
|---|---|---|---|
| **I1** | LeRobot-task named heads (atlas extension) | H100 dev server | Main path failing |
| **I2** | Theoretical framing: borrowed geometry + PRH + SLT | Zero GPU | Compute exhaustion |
| **I3** | Cross-substrate dual-measurement probe (Qwen, Gemma 3 27B) | GH200 box | Single-substrate ICML attack |

---

## Stage-gated sequencing (with kill criteria)

### Phase 0 — Verification ($0 GPU)
- Spawn verification agent on 5 suspect Gemini claims (PLE, OmniSAT, E2B, MTP, LB-Distill)
- Confirm Gemma 4 31B architectural details vs paper assumptions
- Audit LeRobot dataset landscape (community HF datasets quality + license)
- **Output**: validated config sheet OR list of architectural pivots needed
- **Kill criteria**: if Gemma 4 31B lacks PLE-like features needed for slice-extraction → consider Gemma 3 27B as substrate fallback

### Phase 1 — Substrate Probe (dynamic, ~$700 max)

**Premise**: Google spent hundreds of millions training Gemma 4 31B. Our job: identify which parts of that investment are useful for VLA, extract them, discard the rest. We don't train a competing big model. We **mine** Google's.

**Principle**: dynamic exploratory phase, not fixed battery. Run cheap probes. Follow signal. Commit only when clear. Pivot freely.

**Probe menu** (run opportunistically, order by emerging signal, not pre-specified):

| Probe | Question | Cost | Output |
|---|---|---:|---|
| **P-Layer** | Which L0-L59 layers respond to robot inputs (state, action, vision)? | ~$80 | Activation magnitude/diversity per layer |
| **P-Head** | Which heads in promising layers carry motor/spatial primitives? | ~$80 | Per-head ablation Δ on small LeRobot task |
| **P-Subset** | Can we cherry-pick non-contiguous layers/heads? | ~$120 | Pareto: subset size vs performance |
| **P-Vision** | Native Gemma 4 vision tower vs external SigLIP/DINOv2? | ~$120 | Vision encoder comparison |
| **P-Compress** | Where does SVD show low-rank structure usable for compression? | ~$40 | Per-matrix singular value spectra |
| **P-Modality** | Vision-path-only vs language-path-only — which carries robot signal? | ~$120 | Modality ablation |
| **P-Stability** | Substrate stability advantage as function of input noise level | ~$160 | Variance-vs-noise curve |
| **P-Sample** | Sample efficiency of cherry-picked substrate vs full slice | ~$160 | Hours-to-criterion at varied data |
| **P-Baseline** | Frozen Gemma L24-L29 + thin + FAST+ on LIBERO, NC1 control | ~$200 | Substrate-isolation sanity check |

**Dynamic decision rules** (apply after each probe):

1. Clear signal in one direction → run 2-3 follow-ups same direction
2. Null signal → switch probe type
3. Multiple directions show signal → cheap verification probe to disambiguate
4. Probes converge → commit to training phase
5. No convergence after $700 spend cap → substrate or framework needs rethink → pivot

**Probe phase output**: substrate extraction recipe
- Which layers (contiguous slice OR cherry-picked combination)
- Which heads (keep top-K vs zero remainder)
- Vision encoder (native vs substituted)
- Smallest substrate that retains capability
- Capacity-per-FLOP ratio estimate

**Kill criteria during probe phase**:
- P-Baseline: if frozen substrate <30% on LIBERO-Spatial → architectural problem, switch substrate
- P-Baseline NC1: if random within 10pt of pretrained → substrate not load-bearing for LeRobot, pivot to KI fine-tune (Phase 2B)
- $700 spent without convergence → force commit OR pivot

### Phase 2 — Direction-defining experiment ($400-500)

**2A (Phase 1 cleanly passed):**
- P1 Substrate efficiency study: 6L → 1L slice ablation + noise injection (Q1+Q2)
- ~$480
- **Kill criteria**: if noise advantage <2× over random → write up partial result, pivot to P2

**2B (substrate carries load but needs adaptation):**
- D4-style: full-freeze vs KI vs LoRA empirical resolution on VLA task
- ~$480
- Settles paper-vs-Pi debate on actual VLA scale

**2C (cross-substrate probe needed):**
- Same minimal pipeline on Qwen 3 32B + Gemma 3 27B
- ~$500
- Doubles as I3 atlas-start

### Phase 3 — Application or theory ($400-600)

Conditional on Phase 2 result:

| Phase 2 outcome | Phase 3 direction |
|---|---|
| Substrate efficiency confirmed (P1 from 2A) | **P2 Data efficiency** (sample-efficiency curves) — $600 |
| KI proven needed (2B) | **P3 Compute efficiency** (hierarchical VL planning) — $400 |
| Cross-substrate (2C) | Atlas extension to 1-2 more substrates — $400-600 |

**Kill criteria**: if sample efficiency curves don't show foundation-advantage at LeRobot scale → write up null result + pivot to theory paper (I2)

### Phase 4 — Synthesis or pivot (~$600)

Based on Phase 2-3 outcomes:
- **P4 Edge distillation** (Q5) if main path holding
- **P5 Synthesis paper** if all axes have results
- **Pivot to atlas / theory** if main path stalled

**Final kill criteria**: if foundational training shows weaker performance than π0.5 on LIBERO → reframe as specialist distillation paper rather than foundational claim

---

## Kill criteria summary (sunk-cost defense)

Reread periodically. Plan abandonment is a feature, not a failure.

1. **Phase 1 V1**: <30% LIBERO-Spatial → architectural problem, switch substrate
2. **Phase 1 V2**: random within 10pt of pretrained → substrate not load-bearing, pivot to KI fine-tune
3. **Phase 2A**: noise advantage <2× → substrate stability narrative dead, pivot to P3
4. **Phase 3**: foundation cuts data <2× at LeRobot scale → null-result writeup, pivot to theory
5. **Phase 4**: weaker than π0.5 on LIBERO → reframe as specialist distillation paper

---

## Budget allocation (stage-gated, dynamic)

| Phase | Modal spend | Cumulative | Insurance papers parallel |
|---|---:|---:|---|
| Phase 0 (verification) | $0 | $0 | — |
| **Phase 1 (Substrate Probe, dynamic)** | **$300-700** | **up to $700** | I1 starts on dedicated H100 |
| Phase 2 (direction-defining experiment) | $400-500 | up to $1,200 | I3 starts on GH200; I2 background |
| Phase 3 (application paper) | $400-600 | up to $1,700 | I1/I3 continuing |
| Phase 4 (synthesis OR foundational training) | $300-500 | $2,000 | I2 writeup if compute exhausted |
| **Total Modal** | **$2,000** | | **3 insurance papers ship regardless** |

**Dynamic rebalancing**: if probe phase converges fast (<$300 spent), reallocate to Phase 4. If probes need $700 to converge, compress Phase 3 application paper.

---

## What this means for data collection

XLE / LeRobot demonstrations needed:
- **Minimum**: ~5 hours teleop demonstrations on diverse tasks (for D6 specialization)
- **Augmented via MimicGen**: 10× → ~50 hours effective demonstration data
- **RECAP corrections**: additional intervention-data collection in specialization phase

**Collect 5-10 hours of high-quality teleop demos in parallel with diagnostic phases.** Diverse tasks (pick-place, stack, push, simple insertion).

---

## Risk register

| Risk | Mitigation |
|---|---|
| Suspect Gemini claims (PLE, OmniSAT) turn out fabricated | Verification agent first; skip OmniSAT, use FAST+ |
| Full open data still too small vs Pi's proprietary | Honest framing: "matched open-data scale" comparison |
| AgiBot Beta NC license limits | Two-track: with/without AgiBot, document license tax |
| LIBERO doesn't predict real-robot performance | Add DROID eval if Franka access available |
| Action expert cross-attention overhead exceeds budget | Fallback: thin linear + FAST+ only (Recipe 2 path) |
| Bimodal seed behavior (paper showed on cube L26) | n≥3 minimum on all configs; n=5 for headline numbers |
| KI underperforms on simpler tasks | Test full-freeze fallback on subset of LIBERO |
| Substrate distillation degradation | Defer edge deployment to follow-up paper |

---

## Open questions for follow-up papers

1. **Cross-model atlas**: replicate paper's dual-measurement on Qwen 3 32B + Gemma 3 27B + Llama 4 variants. Identify shared named-heads across substrates. Tests PRH at head granularity.
2. **Head transplant**: insert Gemma-4-31B L26.28 into Qwen-3-32B at matched-function position. First cross-model weight surgery.
3. **PLE / Gemma 4 architectural deep dive**: layer-by-layer analysis specific to Gemma 4's new architectural choices.
4. **D4 freeze-pattern paper**: standalone paper resolving paper vs KI directly. Likely highest-impact short paper.
5. **Standalone student scaling**: confirm D1 n=3, push to 10M / 1M trainable, edge-deploy.

---

## Citations to verify / locate

- Pi KI paper: arxiv 2505.23705 (May 2025)
- π0 paper: pi.website/download/pi0.pdf
- π0.5 paper: pi.website/download/pi05.pdf
- π*0.6 paper: arxiv 2511.14759
- FAST tokenizer: arxiv 2501.09747
- OpenVLA: arxiv 2406.09246
- OXE: arxiv 2310.08864
- AgiBot World Colosseo: arxiv 2503.06669
- RoboMIND: arxiv 2412.13877
- MimicGen: Mandlekar et al., established
- OmniSAT: **needs verification** — search arxiv
- LB-Distill: **needs verification** — search arxiv
- UniAct: CVPR 2025 paper
- LeRobot v3 blog: huggingface.co/blog/lerobot-datasets-v3

---

## Open data sources (May 2026)

| Source | Trajectories | Hours | License | In aggregator |
|---|---|---|---|---|
| OXE | ~1M | ~3000 | mostly CC-BY/Apache | itself (60 sub-datasets) |
| DROID | 76k | 350 | MIT | standalone |
| BridgeData V2 | 60k | ~100 | CC-BY 4.0 | in OXE |
| RT-1 | 130k | 500-1000 | CC-BY | in OXE |
| AgiBot World Beta | 1.0M | 2976 | CC BY-NC-SA 4.0 | itself |
| RoboMIND | 107k | ~300 | CC-BY academic | itself |
| RH20T | 110k | not stated | CC-BY | in OXE |
| Mobile ALOHA | 350 | ~10-20 | MIT | subset in OXE |
| Humanoid Everyday | 260 tasks | not stated | CC-BY academic | itself |
| AIRoA MoMa | 25k | ~94 | LeRobot open | itself |
| Ego4D | 932 subjects | 3670 | research license | standalone (action-free) |
| EgoExo4D | paired | 1422 | research license | standalone (action-free) |
| EPIC-Kitchens-100 | 100h | 100 | CC-BY-NC 4.0 | standalone (action-free) |

**Aggregate scale**: ~7-10k action-labeled hours + ~5k ego-video hours (action-free).

---

## Hardware allocation

| Server | Role |
|---|---|
| H100 dev (192.222.53.218) | Eval rollouts, sequential training, head ablation sweeps |
| GH200 Washington (192.222.50.71) | Small-substrate arms (PaliGemma 3B if comparison run) |
| Agent 4 L40S (54.210.7.55) | Data preprocessing, LeRobot v3 conversion, MimicGen augmentation |
| Modal H100 cluster (max_containers=5) | Big foundational training, parallel diagnostic sweeps |

**Modal budget split**: ~$1,500 for big foundational run + ~$500 for parallel diagnostic fanout.

---

## Next actions

1. [ ] Spawn verification agent on 5 suspect Gemini claims (PLE, OmniSAT, E2B, MTP, LB-Distill)
2. [ ] Pick first 1-2 substrate probes from menu — likely P-Baseline + P-Layer cheapest informative starters
3. [ ] Set up probe-result tracking notebook (running log of findings, decisions)
4. [ ] Begin LeRobot v3 conversion pipeline on Agent 4 L40S (background, GPU-h budget tracked separately)
5. [ ] Order / verify XLE arm + LeRobot SO-100 hardware ready for teleop collection
6. [ ] Collect first 5h teleop demos in parallel with probe phase
7. [ ] Write skeleton training code: fork `openpi` at π0.5, prepare Gemma 4 31B slice loader

---

## Core premise (reread when tempted to scale up)

**Google spent hundreds of millions training Gemma 4 31B.** We don't train a competing big model. We MINE Google's investment for the parts useful to VLA. Every research question reduces to: which subset of Gemma 4 is load-bearing for robotics, and how do we extract it efficiently?

Pi/GR00T/Figure compete on resources. We compete on extraction efficiency.

Headline framing for the entire research program:
**"Frontier-quality VLA at fraction of frontier-lab resources via mechanistic substrate extraction from Google's Gemma 4 31B."**

---

## Reference — Gemini synthesis raw output

Stored separately (full Gemini Deep Research output, mixed quality, see `notes/2026-05-18_gemini_deep_research_raw.md` if archived).

Key extraction summary (this doc) is the filtered, actionable subset.
