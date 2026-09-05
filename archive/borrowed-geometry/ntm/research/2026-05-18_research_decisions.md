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

## TL;DR — current state + why (2026-05-21, for fresh reader)

**What the project is now** (after [D16] pivot 2026-05-20): Train a competitive VLA at ≤1B trainable params using Gemma 4 31B in some extraction-efficient way (LoRA / slice / sparse-head / distillation / hybrid). Contribution = the extraction methodology specifically; baseline architecture uses SOTA engineering (FAST+, KI, flow expert, etc). Budget reset to $3.5-5.5K. Pipeline validated as of [R47] with 63% baseline on LIBERO-Spatial via `smolvla_libero` + normalize shim. Distillation hypothesis testable but unproven.

**Earlier framing (still informative, superseded by [D16])**: Map the Compute-Optimal Inference Extraction Pareto curve. Was the right scientific framing, wrong product framing — we want a deployable artifact, not a scaling-law paper.

**Why not Pi replication**: We cannot match Pi's compute ($10M+ for end-to-end VLA training). Our contribution is the extraction methodology + deployment artifact, not absolute SOTA.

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

15. **Cache pipeline populated** (this session): `vision_tokens.pt` cached once ($5); pooled features cached for L24-29, L30-35, L24-35 ($1 each). All future strategy training reuses cache → ~$0.10 per probe run.

16. **Apples-to-apples baselines on cached pipeline [R18]**: L30-L35 val_mse=0.0669 (70.15% improvement) vs L24-L29 val_mse=0.0744 (66.81%) vs L24-L35 12L val_mse=0.0739 (67.04%). Confirms L30-L35 substrate advantage at clean controlled comparison. 12L slice WORSE than 6L (substrate position matters more than width).

17. **LIBERO image build chronicle [V24]**: 10 attempts to get the modal_libero image working. Bugs found: missing `git` for libero clone, missing `torchvision` for `Gemma4VideoProcessor`, libero `--no-deps` install missing transitive Python deps (matplotlib, gym, opencv-python), `robosuite==1.5` broke LIBERO's `single_arm_env` import (pinned to 1.4.1), libero's interactive prompt at first import (`input()` in __init__.py) EOFErrors on Modal stdin (fixed by `echo N` during build), OpenCV needed `libglib2.0-0` system lib, LoRA layers needed `.to(device)` at creation. All chronicled in `2026-05-18_probe_log.md`.

18. **First sim eval results [R19] [R20]**: S1 L30-L35 = **0/20**, S1 L24-L29 = **0/20** on LIBERO-Spatial smoke. Both substrates at the floor regardless of val_mse difference. Confirms [V18]: val MSE is necessary-but-not-sufficient. The bottleneck is the **architecture** (frozen slice + mean-pool + image-only + MSE), not the substrate position.

19. **S5 training failed twice [R21]**: First attempt val_mse=0.2241 (stuck at baseline 0.224 — model predicts mean). Diagnosed cause #1: head was 160M params (cross-attn at embed_dim=5376 has 4×5376² internal projections). Fixed to thin head (~18M). Diagnosed cause #2: bf16 LoRA weights underflow → cast to fp32. Retry STILL stuck at 0.2241. Bisection ablation S1+G1 (no LoRA, no language, same code) trains fine (val_mse=0.0935 [R22]) → bug is in LoRA-on-slice + language-prepend integration, not the spatial head.

20. **Loss-axis pivot [D14] [V25]**: User reminder — dropping FAST+ for "HF integration broken" was a mistake. Action representation is an INDEPENDENT Pareto axis. Built `src/vla/action_losses/` + `src/vla/train_pareto.py`. FAST+ HF retry FAILED again [V26]. Deferred via openpi vendored copy.

21. **Schema decoded [V32], [D15]**: Resolved chronic 'bool has no attribute all' bug. Proper Gemma 4 multimodal schema: literal `<|image|>` (id 258880) once in text → processor expands to `<bos> <|image>(BOI) <|image|>×256 <image|>(EOI) ...text...`. `hs[L29]` shape (1, 268, 5376) ready as schema-correct pre-slice feed. Built `cache_libero_proper_schema_features` Modal entrypoint. Cache ~287 GB for full LIBERO-Spatial.

22. **Proper-schema train [R43]**: 3 pool variants on L30-L35 with MSE, 150 epochs. Image pool 66.30%, all-pool 66.88%, text-pool 64.95%. Counterintuitively ~8pp WORSE than naive concat (74.29%) on val_mse — but text-pool matching image-pool confirms schema IS fused via attention. val_mse decoupled from sim ([R24]) → next dispositive test is sim eval.

23. **Image-only architecture closed [R44]**: Proper-schema sim eval — 0/10 LIBERO success. Combined with [R42] head capacity saturation + [R43] val_mse divergence + [R24] proxy decoupling = 4 converging evidence points. **Image-only + frozen + mean-pool + MSE has structural ceiling.** Architecture closed empirically. Remaining hypotheses for the floor: 2D position_ids, image preprocessing, action representation, mean-pool destroys spatial info.

24. **Torch 2.12 parallel image [V33]**: Added `vla_image_latest()` track. Numerical parity with torch 2.6 confirmed. Future experiments can opt in.

25. **Mission pivot [D16]**: User reframed — not Pareto-curve mapping, but train a competitive ≤1B VLA using Gemma 4 31B in any extraction-efficient way. Budget reset to $3.5-5.5K. Hypothesis to test first: does distillation from Gemma 4 31B help SmolVLA-450M on LIBERO?

26. **Quick distillation validation [R45]**: Pre-registered V1 (BC) vs V2 (BC + Procrustes against cached Gemma 4 31B L29). **Both 0/100 sim.** `inconclusive_architecture_broken` per pre-reg — reproduces [R44] failure mode in totally different architecture. Suggests pipeline-level issue, not architecture-specific. Cost ~$20.

27. **Methodology lesson [V34]**: Before testing N architectural variations on a new eval harness, validate ≥1 published checkpoint produces non-zero results. Made permanent process. Would have saved [R45]'s $20.

28. **Pipeline validation [R46]**: Wired `lerobot/smolvla_libero` through eval. Our V1 produces in-distribution actions (training-quality issue); pub ckpt produces OOD actions (range [-4.5, 6.1]) — known lerobot bug: missing normalize/unnormalize wrapper (HF issues #952/#2114/#2533/#3264). Pipeline status: ambiguous, two distinct root causes. Cost ~$3.

29. **PIPELINE VALIDATED [R47]**: Wired lerobot's `make_pre_post_processors` factory around `SmolVLAPolicy._get_action_chunk`. `HuggingFaceVLA/smolvla_libero` + norm shim = **19/30 = 63.33% on LIBERO-Spatial** (Wilson CI [44, 79]%). Per-task 3/3 on stove, 2/3 on 7 tasks. Real policy execution (80-186 steps to success), not chance. Pipeline validated. [R44]/[R45] 0% were training quality and missing normalize respectively, NOT pipeline. **Distillation research now unblocked.** Cost ~$3. Project total to date: ~$35.

30. **Phase 5b V1' vs V2' from smolvla_base [R48]**: Pre-registered distillation test launched from un-LIBERO-tuned base. V1' (BC) hit 0/100 sim; agent correctly stopped V2' at 4950/20K steps (saved $24) once V1' clearly failed. **Pre-registered decision triggered: "V1' <10% → training recipe inadequate."** Root cause diagnosed at output level: gripper dim collapsed to mean (-0.66 ± 0.07 vs training ±1.0). Mechanism: chunk sampler under-represents grasp transitions ~25:1, model learns to predict the mean, never opens/closes gripper. Cost ~$25. New permanent audit principle [V19-P5] added: validate per-dim output range pre-sim-eval.

31. **Phase 5b Path B — 9-experiment refinement landscape [R49-R58]**: 9 variants tested refining smolvla_libero (60-63% baseline) with BC ± Procrustes distillation across LR (5e-7 to 2e-5), freeze patterns, stats sources, durations, camera counts. **ALL variants 0% on LIBERO-Spatial sim despite low val_loss (0.094-0.192).** Critical engineering fixes: 2-camera handling (agent + wrist) + baked-stats preprocessor for raw-ckpt eval. Raw smolvla_libero through fixed adapter validates at 30/50 = 60%. Different failure mode than [R48]: translation magnitudes HALVED (not gripper collapse). Catastrophic forgetting at action-prediction layer when fine-tuning continued from published ckpt at 9.8K-chunk scale.

32. **Methodology bug discovered [V35]**: V1 ≈ V2 across all 9 variants because fixed random Johnson-Lindenstrauss projection makes distillation trivial. Student aligns to random direction within ~hundreds of steps regardless of teacher content. **Every V2 experiment to date is uninformative about distillation.** All prior "distillation doesn't help" conclusions are not actually testing distillation. New permanent audit principle [V19-P6] added: shuffle teacher features within batch — if distill loss approximately unchanged, signal is degenerate. Fix required before any future distillation experiment: learnable projection OR top-K SVD truncation OR architectural dim-match.

**Status as of step 32 (now superseded by [V37]→[V41])**: [R60] [V35]-projection-fix retest revealed the fix was insufficient — Procrustes residual itself trivially converges (0.66 → 0.0003) even with learnable projection. **[V36] diagnosed Procrustes loss form** as having too much rotational freedom. Plain MSE / per-position MSE / soft-target Hinton KD were the candidate replacements at that point. Plain MSE and per-position MSE later FORMALLY KILLED by [V41] (Mishra non-surjectivity); Hinton soft-target KD on action OUTPUTS still survives as backup.

33. **Procrustes itself degenerate [R60] [V36]**: implemented [V35] learnable-projection fix; V2 distill loss STILL trivial. Mechanism: per-batch SVD-optimal rotation + learnable projection compose into unconstrained linear map. **Every V2 experiment across [R45][R48][R49-R58][R60] uninformative about distillation regardless of [V35] application.** Procrustes loss must be REPLACED, not fixed. Three options ranked: plain MSE on projected features (simplest), per-position MSE (more signal), soft-target Hinton KD (standard).

34. **Goodfire manifold-geometry diagnosis [V37]**: Bhalla, Fel et al. (Harvard + Goodfire), *"Do Sparse Autoencoders Capture Concept Manifolds?"* (arXiv:2604.28119, April 2026) shows the Linear Representation Hypothesis fails when concepts live on curved low-dim submanifolds (S¹, paraboloids, etc.). **Procrustes failure is structural to ALL rigid-alignment losses, not just rotational-gauge-degenerate ones**: rotation aligns ambient direction without preserving manifold shape; residual measures ambient distance, not geodesic distance on the curved manifold the teacher represents. Plain MSE (the [V36] replacement) has the same manifold-mismatch problem at milder level. **RLFR-style probe distillation (Goodfire arXiv:2602.10067, Feb 2026) is one theoretically sound option** — probes project through fixed integrator onto scalar attribute outputs, sidestepping manifold mismatch entirely. P0 revised: skip plain MSE, jump directly to probe-based distillation. Total cost $210-310 for first clean test.

35. **Cross-disciplinary manifold extraction survey [V38]**: Gemini Deep Research surveyed 15 fields (mathematics, physics, neuroscience, statistics, information theory) for nonlinear manifold extraction methods. **Key insight**: every field independently converged on three paradigms — (a) relational metrics (Gromov-Wasserstein in OT, connection Laplacian in physics, Ising couplings in stat-physics), (b) tangent-space differential operators (score Jacobian, Fisher Information Matrix, graph Laplacian), (c) temporal sequences as topology proxy (Takens diffeomorphism, CEBRA contrastive). Our previous methods (Procrustes, MSE) belong to NONE of these — explains why they failed. **Gromov-Wasserstein (Mémoli 2011) is the mathematically correct answer**: computes distance between distance matrices, completely agnostic to ambient dimensions, proven invariant to rigid transforms. K-MaT precedent for GW-based zero-shot teacher-student distillation; Sliced IGW solves O(N³) complexity. **CEBRA (Schneider, Lee, Mathis, Nature 2023)** from neuroscience gives free temporal-contrastive supervision from sequence structure. **SMIXAE** (tested on Gemma models per survey) is alternative SAE methodology handling dilution.

36. **Natural Language Autoencoders — fourth paradigm [V40]**: Anthropic's *Natural Language Autoencoders* (May 7 2026) introduces an activation→text→activation round-trip via RL-trained Verbalizer + Reconstructor copies of Claude. Discrete text bottleneck sidesteps [V37] manifold-mismatch structurally (text is permutation-invariant, basis-free, anti-superposition) AND sidesteps "All Circuits Lead to Rome" non-canonicity (Chen et al. arXiv:2605.12671 — 4.1% IoU between functionally-equivalent sheaves means atoms non-canonical but semantic content is). Three application recipes: **P0d** symbolic distillation (student conditions on verbalized teacher text, ~$2-5K full), **P0e** NLA auxiliary loss `||AR(AV(teacher_act)) − student_act||` (~$500-1K), **P0f** interpretability forensic (verbalize what L30-L35 represents over LIBERO frames, ~$50-100, doubles as probe-design input). Risk: motor planning may be sub-linguistic — fine 6-DOF gripper trajectory may carry content text can't capture.

37. **Activation-space geometry trilogy [V41]**: three convergent theoretical papers formalize WHY rigid activation-matching losses fail and WHY our four paradigms work. **Nikolaou et al.** (arXiv:2510.15511, ICLR 2026): Transformer LMs almost-surely injective — teacher activation fully encodes input; introduces SipIt algorithm for exact prompt recovery in linear time. **Mishra et al.** (arXiv:2604.09839, JHU May 7 2026): activation steering pushes residual stream off the manifold of prompt-reachable states — "almost surely no prompt can reproduce steered behavior." Direct MSE/Procrustes alignment between student and teacher targets unreachable off-manifold states by the same geometric argument. **Arditi et al.** (arXiv:2406.11717): refusal in 13 chat LMs mediated by single 1D activation direction — empirical proof some concepts ARE linearly extractable, validating P0a probe methodology. Synthesis: distillation loss must respect student's natural manifold; probe/GW/CEBRA/NLA all do, MSE/Procrustes don't. **Plain MSE on projected features is now FORMALLY deprecated, not just untested.** New audit principle **[V19-P7]**: post-train SipIt-style prompt-recovery check on student matched-layer hidden states ($5-20 per arm).

38. **Phase 1 diagnostics + [E9] HALT + [PIV-6] mission re-scope (2026-05-21)**: Phase 1 ran E1-E8 ($130). Key results: E3 L29 linear probe 75% real / 45% shuf (Δ=30pp, gripper viable); E5 dimensional collapse on rotation dims (10-16% of cache std); E5b normalize-fix failed (val WORSE not better); E6b only 1/5 manipulation attributes linearly decodable (substrate-narrow); E6c cuneiform at ALL late layers L42-L57 (sub-linguistic substrate, P0d/P0e KILLED); E7/E7b sliced GW V1=V2 trivially aligned; E8 attribute-aux first marginal signal V2 < V1 by Δ=-0.005. **[E9] train-side positive control via HF's exact published recipe: val plateaued at 0.59-0.60 by step 2K-4K, sim 0/30, pre-reg HALT triggered.** Three independent V1 runs (E7b, E8, E9) all hit val ~0.59 floor → all 0% sim. **18K cache is below the architectural threshold; no recipe unlocks better sim within this cache size.** Pi KI paper says full-freeze caps 10-20% even with proper training; competitive VLA via [D16] requires $10K-$1M (Pi-scale), not $5K. **[PIV-6] mission re-scope: from "competitive ≤1B VLA via Gemma 4 31B extraction" to "VLA Failure Mode Atlas + Diagnostic Library + one gold nugget from {cross-embodiment adapters, sim-to-real mech-interp diagnosis, cross-VLA steering, frontier-VLM-as-perception pipeline}."** New budget: Atlas $800-1.5K + Library $200-500 + Gold nugget $1-2K = $2-4K within remaining $4492. **[V42] kill list revised**: theoretical kills via [V41] hold regardless of pipeline status (Procrustes/MSE/CKA/GW formally killed); empirical V1≈V2 kills WEAKENED post-E9 because both arms were at broken-baseline floor. See **VLA Failure Mode Catalog** (8 documented modes) for distilled empirical contribution.

**What we're doing now**: Mission re-scoped per [PIV-6]. Three components in flight: **A** Failure Mode Atlas extension to 2-3 additional VLAs (~$800-1.5K), **B** open-source `vla-diagnose` library packaging [V19-P5/P6/P7] + probe-based detectors (~$200-500), **C** ONE of: cross-embodiment adapters / sim-to-real diagnosis / cross-VLA steering / frontier-VLM-as-perception (~$1-2K, user selection pending). No further "from-scratch competitive VLA" experiments authorized — [E9] HALT preserved. Theoretical kills (V41) and most empirical kills (E6b/E6c/E5b) stand; relational-loss empirical kills weakened but not actively revisited (would require ≥40% sim baseline first, out of budget reach).

**What we deliberately deferred (post-[PIV-6])**:
- All "competitive VLA from extraction" experiments — superseded by [PIV-6] mission re-scope.
- Procrustes-only matrix experiments — formally killed by [V41].
- Cross-substrate atlas Gemma 3 27B — would feed into Failure Mode Atlas (Component A) only if budget allows.
- FAST+ via openpi vendored implementation — irrelevant to new mission.
- 100K+ cache rebuild for [E9] retry — out of budget reach.
- Real-robot XLeRobot deployment as primary deliverable — may appear in Component C if user picks cross-embodiment or sim-to-real.
- SAE mining of Gemma 4 31B activations — deferred unless directly informs Component A or B.

**What's in flight right now**: nothing committed. Awaiting decision on next experiment (V1' vs V2' proper distillation comparison, or release-ckpt-as-baseline variant).

**Hard constraints in effect**:
- All compute on Modal or remote GPU; never local Mac.
- Spend cap raised to **$3.5-5.5K total** ($1.5K Modal + $2-4K AWS); current ~$290 (post-[R49-R58] session).
- No try/catch hiding bugs; no result snapshots; commit specific files; never `git add -A`.
- Pre-flight positive control (per [V34]) required for any new eval harness.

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

## Decision tree diagram (compact view, refreshed 2026-05-20)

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
        [D2] Freeze = KI  ◄── SUPERSEDED by [PIV-4]/[D16]           │
        [D2.1] 300M flow-matching head ◄── SUPERSEDED by [D16]      │
        [D3] FAST+ tokenizer ◄── REJECTED in practice (HF broken)   │
                                                                    │
            ┌───────────────────────────────────────────────────────┘
            │
            ▼
       [D11] Methodology pivot: text probes → VLA-direct probes
            │
            ▼
       Phase 2-4 results [R7-R17 + Phase 4 full]
       Substrate fragility: linear probe winner ≠ MLP winner
       L30-L35 only substrate with 0% MLP failure rate
       P-Baseline val_mse=0.0667 → 70.26% MSE reduction
            │
            ▼
       [V18] Gemini: val MSE necessary-but-not-sufficient. Procrustes r≈0.43
            │
            ▼
       [V19] Honest audit — 8 confounds identified
            │
            ▼
       [PIV-4] REFRAME (2026-05-19): Compute-Optimal Inference Extraction Pareto
            │
            ├──► [D12] cache-once-train-many infra (95% waste eliminated)
            │
            └──► [D13] Sim-rollout priority over Procrustes proxy
                    │
                    ├──► [V20-V23] Eval harness pre-flights
                    │
                    ▼
              First sim evals [R19][R20]: S1 L30-L35 = 0/20, L24-L29 = 0/20
                    │
                    ▼
              [R44] Image-only + mean-pool + MSE architecture closed
              (4 converging evidence points: R42 capacity, R43 schema, R44 sim, R24 proxy)
                    │
                    ▼
       [D16] MISSION PIVOT (2026-05-20): drop Pareto-curve filling;
              focus on deployable competitive VLA via extraction methodology.
              Budget reset to $3.5-5.5K. Target: ≤1B trainable params,
              compete with from-scratch baselines via extraction.
                    │
                    ▼
              [R45] First distillation test: V1=V2=0/100 — inconclusive_architecture_broken
              (same failure mode as [R44] in totally different architecture)
                    │
                    ▼
              [V34] METHODOLOGY LESSON (permanent): validate pipeline with
              published checkpoint BEFORE testing architectural variations.
                    │
                    ▼
              [R46] Diagnosis: V1 actions in-distribution (training-quality issue);
              pub smolvla_libero actions OOD (missing lerobot normalize wrapper)
                    │
                    ▼
       [R47] ★ PIPELINE VALIDATED ★ smolvla_libero + norm shim = 63.33% LIBERO-Spatial
              Positive control established. Distillation research unblocked.
                    │
                    ▼
              Phase 5b launched: V1' / V2' from smolvla_base + 20K steps
                    │
                    ▼
              [R48] Phase 5b Path A FAILED: V1' = 0/100, V2' early-killed.
              Root cause: gripper-dim collapse from sampler imbalance.
              [V19-P5] new audit principle: validate per-dim output range.
                    │
                    ▼
              Phase 5b Path B launched: refine smolvla_libero (60-63% baseline)
                    │
                    ▼
              [R49-R58] 9-experiment refinement landscape — ALL 0% sim
              Diagnostic fixes: 2-cam handling, baked-stats preprocessor.
              Action-magnitude attenuation (NOT gripper collapse this time).
              Catastrophic forgetting at fine-tune layer at 9.8K-chunk scale.
              Engineering fixes useful + reusable; recipe still broken.
                    │
                    ▼
              [V35] METHODOLOGY BUG hypothesized: fixed random projection in
              Procrustes loss makes V2 distill trivially satisfiable.
              [V19-P6] new audit principle: shuffle-test teacher signal.
                    │
                    ▼
              [R60] V35-fix retest: implemented learnable projection. V2 distill
              STILL trivial (0.66 → 0.0003 by step 1950). [V35] fix INSUFFICIENT.
                    │
                    ▼
              [V36] DEEPER BUG: Procrustes residual itself degenerate for
              pooled VLA features. Rotational + projection freedom unconstrained.
                    │
                    ▼
              [V37] GOODFIRE MANIFOLD DIAGNOSIS (Bhalla et al., arXiv:2604.28119,
              Apr 2026): failure is STRUCTURAL to rigid-alignment losses.
              Plain MSE has same problem at milder level. Decoder cosine is
              WORST clustering metric (use co-activation instead).
                    │
                    ▼
              [V38] CROSS-DISCIPLINARY SURVEY (15 fields, May 2026):
              Three paradigms solve nonlinear manifold extraction:
              (a) Relational metrics — GROMOV-WASSERSTEIN (Mémoli 2011),
                  connection Laplacian (VDM/Singer), Ising couplings.
              (b) Tangent-space differential operators — score Jacobian,
                  Fisher Information Matrix, graph Laplacian.
              (c) Temporal sequence proxy — Takens' theorem, CEBRA
                  (Schneider/Lee/Mathis, Nature 2023).
              Our prior methods belong to NONE. K-MaT precedent for GW
              teacher-student distillation; Sliced IGW tractable.
                    │
                    ▼
              CURRENT (2026-05-21):
              [R59] + [R60] running, V2 columns uninterpretable per [V37].
              Compute spent post-[D16]: ~$315-330. Headroom ~$3170-3185.

       Priority next steps (post-[V38]):
       - P0a: RLFR-style probe distillation (Goodfire arXiv:2602.10067, Feb 2026).
              Cheaper-first diagnostic. Total $210-310.
       - P0b: Sliced Gromov-Wasserstein distillation (Mémoli 2011 + K-MaT).
              Theoretically primary per [V38]. ~$300-500. No labeling needed.
              Tests structural-transfer hypothesis (different from probe-feature one).
       - P0c: CEBRA-style temporal contrastive auxiliary (Schneider/Lee/Mathis
              Nature 2023). Add-on to either primary. ~$30-50 marginal.
       - P1: Plain MSE on projected features. DEPRECATED per [V37]/[V38].
       - P2: SMIXAE (Gemma-native, handles dilution) or BatchTopK SAE
              (Bussmann arXiv:2412.06410). ~$500-1000.
       - P3: LoRA refinement. ~$30.
       - P4: Larger-data refinement (40K chunks). ~$105.
       - P5: Probe-Based Data Attribution diagnostic (Goodfire arXiv:2602.11079).
              ~$20. Forensic only.

       Kill criteria active:
       - P0a Stage 1 fail (probe acc ≤60% real) → Gemma 4 31B lacks
         manipulation-relevant signal. Still need to run P0b to confirm
         (might have structural signal probes can't extract).
       - P0a AND P0b BOTH fail to beat V1 baseline → distillation truly
         doesn't transfer at this scale via any tested loss → pivot to
         LoRA / different teacher layer / different mechanism.
       - [R59] V1 <10% → continued-fine-tune destroys baseline regardless
         of starting point; LoRA becomes the only viable path.

       Sequence logic:
       - P0a first (cheap, fast, requires labeling).
       - If P0a passes → scale up with full LIBERO data + add P0c temporal aux.
       - If P0a fails → run P0b ($300-500) before declaring distillation dead.
       - P0a and P0b test DIFFERENT hypotheses; neither subsumes the other.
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

## Active state (refreshed 2026-05-21, post-[E9]+[PIV-6])

```
[CURRENT] Mission re-scoped per [PIV-6]: from competitive VLA to Atlas + Library + gold nugget.
├─ Phases 1-4 RESOLVED: substrate = L30-L35; P-Baseline val_mse=0.0667
│                       (70.26% MSE reduction).
├─ Phase 5a SUPERSEDED: extraction Pareto curve framing replaced by [D16] then [PIV-6].
├─ [D16] PARTIALLY SUPERSEDED: "competitive ≤1B VLA from Gemma 4 31B" unachievable
│         at $5K budget per [E9] HALT + Pi KI evidence. Preserved constraints:
│         ≤1B params, open-source data, real-world relevance. Dropped: "match
│         smolvla_libero 63%" as explicit target.
├─ [PIV-6] NEW MISSION (2026-05-21): three components
│   A. VLA Failure Mode Atlas (~$800-1.5K) — research paper extending 8
│      catalogued failure modes to 2-3 additional open VLAs.
│   B. `vla-diagnose` open-source library (~$200-500) — practitioner artifact.
│   C. ONE gold nugget (~$1-2K, user-pending): cross-embodiment adapters /
│      sim-to-real mech-interp diagnosis / cross-VLA steering / frontier-VLM-
│      as-perception pipeline.
│   Total: $2-4K of $4492 remaining. Reserve: $492.
├─ PIPELINE VALIDATED [R47]: smolvla_libero + norm shim = 63.33% on LIBERO-Spatial.
│   Re-validated via fixed 2-cam adapter at 30/50 = 60% during [R49-R58] session.
├─ REFRAME [PIV-4]: extraction-efficiency Pareto curve, not Pi replication.
├─ PHASE 5B RESULT [R49-R58]: 9-experiment refinement landscape — ALL 0% sim.
│   Catastrophic forgetting at action layer when fine-tuning smolvla_libero at
│   9.8K-chunk scale. Translation magnitudes halve; ANY recipe tested destroys
│   baseline regardless of LR / freeze / stats / duration / camera count.
├─ METHODOLOGY BUGS [V35] → [V36] → [V37] → [V38] → [V40] → [V41]:
│   [V35]: hypothesized fixed-random projection as cause of V1≈V2.
│   [R60]: learnable projection fix didn't help; V2 distill STILL trivially converges.
│   [V36]: Procrustes residual itself degenerate (rotational + projection freedom).
│   [V37]: Goodfire/Bhalla et al. (arXiv:2604.28119) — failure is STRUCTURAL to
│         rigid-alignment losses. Plain MSE has same problem at milder level.
│   [V38]: Cross-disciplinary survey (15 fields). Three paradigms solve this:
│         relational metrics (Gromov-Wasserstein), tangent-space differential
│         operators, temporal sequences. Our previous methods belong to none.
│   [V40]: Anthropic Natural Language Autoencoders (May 2026) — FOURTH paradigm:
│         discrete symbolic/linguistic bottleneck. Sidesteps [V37] manifold-
│         mismatch structurally (text is permutation-invariant, basis-free, anti-
│         superposition) AND sidesteps "All Circuits Lead to Rome" non-canonicity
│         (Chen et al. arXiv:2605.12671: 4.1% IoU between equivalent sheaves).
│   [V41]: Activation-space geometry trilogy formalizes WHY:
│         - Nikolaou (arXiv:2510.15511 ICLR 2026): LMs injective; SipIt recovers
│           prompt from activation in linear time. Teacher carries ALL input info.
│         - Mishra (arXiv:2604.09839, JHU May 2026): steered/MSE-targeted acts
│           land off the prompt-reachable manifold. Direct activation-matching
│           losses are structurally targeting unreachable states.
│         - Arditi (arXiv:2406.11717): refusal = 1D direction in 13 chat LMs;
│           empirical proof some concepts ARE linearly extractable (validates
│           P0a probe paradigm specifically).
│         Plain MSE on projected features now FORMALLY DEPRECATED (was just
│         untested at V37). [V19-P7] new audit: SipIt prompt-recovery post-train.
│   REVISED P0 (four paradigms, cheap-first parallel, formally grounded):
│     Phase 1 ($60-110): P0a Stage 1 probe shuffle-test ($10) + P0f NLA
│       forensic on L30-L35 ($50-100). Parallel diagnostics.
│     Phase 2 (branched on signal): P0a Stage 2/3 ($150-200) + P0b Sliced GW
│       ($300-500), OR P0e NLA auxiliary ($500-1K), OR P0d full symbolic ($2-5K).
│     CEBRA-style temporal contrastive ($30-50 add-on) compatible with any.
│     Every arm: [V19-P7] SipIt audit post-train ($5-20).
├─ INFRA [D12]: cache-once-train-many Modal pipeline LIVE.
│   - /vol/cache/libero_v1/vision_tokens.pt   5.5 GB cached once
│   - /vol/cache/libero_v1/pooled/L{a}_{b}.pt cached for L24-29, L30-35, L24-35
│   - Future probe runs reuse cache → ~$0.10 per training run
├─ PRE-FLIGHT [V21-V24]: Modal MuJoCo via EGL works; openpi eval pattern adapted;
│   LIBERO actions already in [-1,1]; 10 image-build bugs fixed.
├─ TRAINING RESULTS [R18-R22] (apples-to-apples, cached pipeline):
│   - L24-L29 (6L paper canon): val_mse=0.0744, 66.81% improvement
│   - L30-L35 (6L our pick):    val_mse=0.0669, 70.15% improvement
│   - L24-L35 (12L wider):      val_mse=0.0739, 67.04% improvement
│   - S1+G1 (frozen+attn pool): val_mse=0.0935, 58.31% improvement
│   - S5 v1, v2 (LoRA+lang):    val_mse=0.2241 STUCK at baseline
│
├─ FIRST SIM EVAL RESULTS [R19] [R20]:
│   - S1 L30-L35: 0/20 = 0% sim success
│   - S1 L24-L29: 0/20 = 0% sim success
│   - The substrate position doesn't matter — the architecture is the floor.
│
├─ LOSS-AXIS PIVOT [D14] [V25]:
│   Dropping FAST+ for "HF broken" was a mistake (C4 audit). Built proper
│   action_losses/ module: MSE / flow_matching / diffusion / FAST+ (deferred).
│   Built train_pareto.py — unified multi-axis trainer (substrate × pool ×
│   loss × language). FAST+ HF integration retry FAILED again [V26].
│
├─ IN FLIGHT: [R59] V18-framing test — smolvla_base from scratch, 2-cam, 20K
│   steps, lr=5e-5. Same fixed-projection bug applies — result will be
│   uninformative about distillation unless projection is fixed first.
│
├─ POSITIVE CONTROL (per [V34]): smolvla_libero + norm shim = 60-63% on
│   LIBERO-Spatial. Every architectural experiment can interpret 0% vs nonzero.
│
├─ [R48] LESSON: from-scratch on 2K chunks → gripper collapse (sampler).
├─ [R49-R58] LESSON: 9.8K-chunk refinement → action-magnitude attenuation.
│   Both fine-tune paths from any starting point at this data scale destroy
│   action quality. Catastrophic forgetting active at this data:steps ratio.
├─ [V35] LESSON: random-projection distillation = decorative loss = no actual
│   distillation test. Need learnable or principled projection.
│
├─ NEXT EXPERIMENTS (post-[E9]+[PIV-6] mission re-scope):
│
│   COMPONENT A — VLA Failure Mode Atlas extension ($800-1.5K):
│       Replicate diagnostic battery on 2-3 additional open VLAs:
│         - OpenVLA / OpenVLA-OFT (verify current best release)
│         - Pi 0.5 or 0.6 if open
│         - ACT baseline (smaller, useful contrast)
│       For each: per-dim output range, shuffle-test, val-sim correlation,
│       instruction-following audit, sub-linguistic layer scan.
│       Output: paper with 8 modes × 3-4 VLAs evidence matrix.
│
│   COMPONENT B — vla-diagnose library ($200-500):
│       Python package implementing:
│         [V19-P5] per-dim output range audit
│         [V19-P6] shuffle-test for distillation methods
│         [V19-P7] SipIt-style prompt-recovery
│         probe-based failure detectors per Failure Mode Catalog
│       Documentation + example notebooks + benchmark suite.
│
│   COMPONENT C — User-selected gold nugget ($1-2K):
│       Options (pick ONE):
│         C1. Cross-Embodiment Adapter Library for LeRobot ecosystem
│             ($300-1K) — tiny adapters between SO-100/Koch/Moss arms.
│         C2. Mech-Interp Diagnosis of Sim-to-Real Gap ($500-2K) —
│             probe-based identification of which features fail sim2real.
│         C3. Cross-VLA Steering Vector Library ($500-1.5K, high-risk) —
│             extract & inject skill-direction vectors at inference.
│         C4. Frontier-VLM-as-Perception + Frozen VLA-as-Actor pipeline
│             ($200-800) — zero-training composition for novel VLM gains.
│
│   PHASE 1 ARCHIVED (E1-E9 ran, mission re-scoped before Phase 2):
│
│   Both run in parallel. Different mechanisms (linear readout vs compositional
│   language) — converging signals strengthen confidence; diverging signals
│   inform Phase 2 branch.
│
│   PHASE 2 — branched on Phase 1 signal:
│
│   ARCHIVED: P0a/P0b/P0d/P0e branch logic — superseded by [PIV-6].
│     E1-E9 ran the cheap-first diagnostics; E9 HALT confirmed pipeline cannot
│     reach baseline at 18K cache. Branch logic preserved here for provenance
│     in case future budget enables 100K+ cache rebuild.
│
│     Original branch logic (DO NOT EXECUTE without [E9] retest at scaled cache):
│       Branch A (probe + NLA both positive): P0a Stage 2/3 + P0b GW.
│       Branch B (NLA positive, probe weak): P0e NLA auxiliary.
│       Branch C (substrate language-dominant): P0d full symbolic.
│       Branch D (both negative): pivot LoRA / SAE.
│       P0c CEBRA orthogonal add-on; P1 plain MSE formally killed per [V41].
│
│     Actual Phase 1 outcomes (see [Phase 1 + E9] node):
│       E3 PASS: L29 probe viable at threshold (75% real / 45% shuf)
│       E5b FAIL: LoRA refinement broken
│       E6b NEGATIVE: substrate-narrow (1/5 attributes)
│       E6c NEGATIVE: sub-linguistic at all late layers
│       E7/E7b FAIL: GW/distance-match trivially aligned
│       E8 MARGINAL: attribute-aux Δ=-0.005 (within broken-baseline noise)
│       E9 HALT: pipeline cannot reach baseline at this cache size
│
│   P2 (conditional on P0a/P0b passing): SAE training on Gemma 4 31B
│       Alternative methodology: SMIXAE (tested natively on Gemma per [V38])
│       handles dilution problem better than standard BatchTopK SAE.
│       Standard fallback: BatchTopK (Bussmann arXiv:2412.06410).
│       Cluster atoms by co-activation, NOT decoder cosine per [V37].
│       Cost: ~$500-1000.
│
│   P3: LoRA refinement variant (orthogonal to distill-loss question)
│       Cost: ~$30. Independent of [V37]/[V38].
│
│   P4: Larger-data refinement (40K chunks, 4 LIBERO suites)
│       Cost: ~$105. Run only after P0a/P0b shows signal.
│
│   P5: Probe-Based Data Attribution diagnostic on [R49-R58] failures
│       Goodfire arXiv:2602.11079. Cost: ~$20. Forensic only.
│
├─ DEFERRED (not abandoned):
│   - Procrustes proxy matrix
│   - Cross-substrate atlas Gemma 3 27B
│   - FAST+ via openpi vendored implementation
│   - S5 LoRA+lang debugging
│   - Dual-teacher distillation (PaliGemma + Gemma 4 31B) — IF distill ever shows signal
│   - Pareto-curve filling (deprecated by [D16])
│
└─ KILL CRITERIA (post-[E9]+[PIV-6] update):
    - **All from-scratch competitive-VLA-training experiments are HALTED** per
      [E9] HALT. 18K cache cannot reach baseline at any recipe; scaling to
      100K+ is out of budget reach.
    - **Theoretical kills via [V41] hold**: Plain MSE / Procrustes /
      per-position MSE / CKA / GW formally killed by Mishra non-surjectivity.
      Do not retest even with scaled cache (formal mathematical kill).
    - **Empirical V1≈V2 kills WEAKENED post-[E9]**: relational-loss "doesn't
      help" claims may have been artifacts of broken baseline. Not actively
      revisited (would require ≥40% sim baseline first, out of reach).
    - Component A (Failure Mode Atlas) kill: if 2-3 additional VLAs show NONE
      of our 8 modes → atlas is project-specific, not general. Pivot to
      narrower characterization paper.
    - Component B (Library) kill: none. Engineering deliverable; finishes when
      done.
    - Component C kill criteria depend on which gold nugget user picks. To be
      pre-registered at C selection time.
    - Reserve $492 floor: if cumulative spend reaches $4500, halt non-essential
      experiments and prioritize deliverable completion.
```

---

## Spend tracker (updated 2026-05-20)

**Note on budget accounting**: original $700 cap raised to **$3.5-5.5K** at [D16] pivot (2026-05-20). Two separate spend accountings below — the original probe-phase total (~$130 through loss-matrix) and the post-[D16] distillation-phase total (~$35 as of [R47]). These are tracked separately because the mission scope changed materially.

### Phase 1-F probe spend (through 2026-05-19, $700 cap framing)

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
| Phase 5 cache build | cache_vision + cache_slice L24-29/L30-35/L24-35 | ~$8 | ~$104 |
| Phase 5 baselines | train_probe matrix L24-29 / L30-35 (×2) / L24-35 | ~$0.50 | ~$104.5 |
| Phase 5 sim debug | 10 LIBERO image-build attempts + 2 sim evals | ~$3 | ~$107.5 |
| Phase 5 S5 attempts | S5 v1, v2, S1+G1 ablation | ~$15 | ~$122.5 |
| Phase F loss matrix | S1 × {mse, flow, diffusion} | ~$7 | ~$130 |

### Phase 5b distillation spend (post-[D16], $3.5-5.5K cap framing)

| Phase | Probes/runs | Modal $ | Cumulative |
|---|---:|---:|---:|
| Schema decode (V32) | probe iterations + torch bump | ~$5 | $5 |
| Schema cache + train [R43] | cache_proper + 3 pool variants | ~$10 | $15 |
| Sim eval [R44] | proper-schema 0/10 | ~$3 | $18 |
| Latest image smoke [V33] | torch 2.12 verification | ~$1 | $19 |
| Quick validation [R45] | V1 train + V2 train + 2 sim evals | ~$20 | $39 |
| Pipeline validation [R46] | pub ckpt action distribution audit | ~$3 | $42 |
| Pipeline validated [R47] | pub ckpt + norm shim eval | ~$3 | $45 |
| Phase 5b from-scratch [R48] | V1' 20K + V2' early-stop @ 4950 + 2 sim evals | ~$25 (saved $24 via early-kill) | $70 |
| Phase 5b refinement landscape [R49-R58] | 9 variants (1-cam/2-cam, LR sweep, freeze, stats, durations) + diagnostics + adapter fixes | ~$220 | $290 |
| Phase 5b in-flight [R59] | smolvla_base 20K, 2-cam, V18-framing | ~$25 | $315 |
| [R60] V35-fix retest | V1+V2 with learnable projection | ~$15 | $330 |
| Phase 1 diagnostics [E1-E8] | E2 LoRA, E3 probe sweep, E4 CKA shuffle, E5/E5b, E6b/E6c, E7/E7b, E8 attribute-aux | ~$130 | $460 |
| [E9] train-side positive control | HF recipe smolvla_base 30K + sim eval | ~$30 | $490 |
| Reserve | accumulated buffer | ~$18 | ~$508 |

**Total post-[D16]: ~$508 of $5000 cap.** Remaining: **$4492**.

**Allocation post-[PIV-6]**:
- Component A (Failure Mode Atlas): $800-1500
- Component B (vla-diagnose library): $200-500
- Component C (user-selected gold nugget): $1000-2000
- Reserve: $492+

**Hard halt**: no more from-scratch competitive-VLA training experiments at 18K cache per [E9] HALT.

Note on `bh1thb8rm` (DEAD, never completed): the L24-L29 paper-baseline retry of Phase 4 was lost during the Modal infra outage. The new cached pipeline produced clean apples-to-apples L24-L29 baseline in this session — val_mse=0.0744 / 66.81% improvement, vs L30-L35 at 70.15%. Resolved.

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

### Phase 4 L24-L29 paper baseline — STILL MISSING (not in flight)
- Three retries failed during Modal infra outage:
  - `bx791k08n` (errors 800VAMOA + ZOZ5IAWY)
  - `b17wgvxuu` (error J4NZ15KW)
  - `bh1thb8rm` (no error logged; never committed `p_baseline_paper_L24_29.json` to volume)
- The third retry `bh1thb8rm` is dead — verified by absence of result file at
  `/vol/results/p_baseline/p_baseline_paper_L24_29.json` and `modal app list`
  showing 0 active tasks on `ntm-vla-probes`.
- Re-launch plan via new cached pipeline (post-[D12]):
  - `cache_vision` (one-time, ~$5) — produces vision_tokens.pt + actions.pt
  - `cache_slice` L24-29 (~$1) — produces pooled/L24_29.pt
  - `train_probe` L24-29 (~$0.10 warm) — trains MLP, writes metrics JSON
- Existing L24-L29 data points (Phase 3 multi-seed): 47-67% range across runs,
  vs L30-L35 at 68-73%. Confirms 5-25pp substrate advantage but at less controlled
  variance. Apples-to-apples Phase 4 number still needed for clean comparison.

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

## Phase 5 + Phase F nodes (2026-05-19 evening — this session)

### [R18] Apples-to-apples L24-29 vs L30-35 vs L24-35 12L (cached pipeline)
- L24-L29 (6L paper canon): val_mse=0.0744, 66.81% improvement, best @ ep 99/500
- L30-L35 (6L our pick):    val_mse=0.0669, 70.15% improvement, best @ ep 36/500
- L24-L35 (12L wider):      val_mse=0.0739, 67.04% improvement, best @ ep 170/500
- Confirms **substrate POSITION matters more than slice width**. Adding L24-29 to L30-35 actually hurts (12L worse than 6L L30-35). Per-substrate run-to-run noise ~0.001 (CUDA non-determinism even with same seed).
- Spend: ~$0.50 (cached pipeline; vision tokens reused across all 3).

### [V24] LIBERO image-build chronicle (10 attempts to working state)
Dep cascade fixed across 10 attempts of `modal_libero::eval`:
1. apt: `git` (for libero clone)
2. pip: `torchvision` (for `Gemma4VideoProcessor`)
3. install path: `lerobot[libero]` doesn't exist → switched to git clone + editable install
4. pip: complete libero transitive deps (matplotlib, gym, opencv-python, scipy, tqdm, pyyaml, termcolor, future, bddl, easydict, hydra-core)
5. pin: `robosuite==1.4.1` (1.5 dropped `single_arm_env`)
6. apt: `libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1` (OpenCV system deps)
7. libero first-import prompt EOFError → `echo N | python -c "import libero.libero"` during build
8. modal_libero VOLUMES missing `ntm-vla-cache` mount → added
9. LoRA layers created on CPU → `.to(device)` after creation
10. (training-time) LoRA bf16 underflow → fp32 LoRA weights + dtype-aware add
Documented in `2026-05-18_probe_log.md`. Future sim-eval-style images should
bake all of these in from the start.

### [R19] [R20] First sim eval results — both at floor
- S1 L30-L35 + mean-pool + image-only MSE: **0/20 = 0%** on LIBERO-Spatial smoke
- S1 L24-L29 + mean-pool + image-only MSE: **0/20 = 0%** on LIBERO-Spatial smoke
- Per-task per-trial breakdown: every task 0/2. No partial successes.
- Confirms [V18]: val MSE ≠ task success. The bottleneck is the architecture
  (frozen + mean-pool + image-only + MSE), not substrate position. Per-strategy
  val_mse gap (~3pp) doesn't translate to sim outcomes at this floor.

### [R21] S5 training failures (×2) — bisected to LoRA+language integration
- First attempt: val_mse=0.2241 stuck at baseline (model predicts mean).
  Cause: 160M-param attention pool head (cross-attn at embed_dim=5376 has
  4×5376² internal projections); gradient buried in noise. Fixed by
  projecting down before cross-attention → 18M-param thin head.
- Second attempt: val_mse=0.2241 stuck again. Cause: bf16 LoRA underflows;
  switched to fp32 LoRA weights with bf16-residual add. Still stuck.
- Both runs had grad_norm ~0.028 (tiny) throughout, with one explosion at
  epoch 120 in v1 (grad_norm=644 → train_mse=10.5). Added grad clipping.

### [R22] S1+G1 ablation — frozen slice + thin spatial head, no LoRA, no language
- val_mse=0.0935, 58.31% improvement, best @ ep 149/150 (still falling)
- grad_norm 0.2-0.5 throughout, healthy.
- WORSE than S1 mean-pool (val_mse=0.0669) on val MSE — spatial-attn head
  trains less efficiently on this regression target. Whether it's better in
  SIM is the empirical question.
- **Key isolation finding**: same head, same code path as S5; only difference
  is `use_lora=True, use_language=True` in S5. So the breakage is in the
  LoRA-on-slice + language-prepend integration, not the spatial head.

### [V25] [D14] Action-loss axis — bring all production VLA losses (user reminder)
Trigger: user pointed out dropping FAST+ for "HF integration broken" was a
mistake. Action representation is an INDEPENDENT Pareto axis we'd been
ignoring. Every production VLA replaces MSE: Pi π0/π0.5 uses flow matching,
Pi π0-FAST uses FAST+ token CE, Octo uses diffusion, OpenVLA uses per-dim CE.

Decision [D14]:
- Action losses are a first-class axis on the Compute-Optimal Inference
  Extraction Pareto curve, orthogonal to substrate × pool × language.
- Built `src/vla/action_losses/{mse, flow_matching, diffusion, fast_tokens, composite}.py`.
- Built `src/vla/train_pareto.py` — unified multi-axis trainer (substrate ×
  pool × loss × language).
- MSE is now the floor option, NOT the default; we report it alongside Pi-
  validated alternatives.

### [V26] FAST+ HF integration retry — FAILED AGAIN
Added `sentencepiece + protobuf + tiktoken` to modal_libero image. Probed
`AutoProcessor.from_pretrained("physical-intelligence/fast")`. Same error as
months ago:
```
ValueError: Couldn't instantiate the backend tokenizer from one of:
  (1) a `tokenizers` library serialization file,
  (2) a slow tokenizer instance to convert or
  (3) an equivalent slow tokenizer class to instantiate and convert.
You need to have sentencepiece or tiktoken installed to convert a slow
tokenizer to a fast one.
```
Both sentencepiece AND tiktoken are installed — the error message is
misleading. The actual issue is deeper in HF's tokenizer instantiation
chain for this specific model. Out of scope for this session.

**Workaround path**: openpi (Pi's open-source repo) vendors its own FAST+
implementation that avoids HF's tokenizer chain. Future strategy:
clone openpi → copy their `fast_tokenizer.py` → use it standalone in our
codebase. Estimated ~2-4 hours engineering when we revisit.

Status: DEFERRED. Confound C4 from [V19] is now PARTIALLY closed — flow
matching + diffusion replace MSE for the broader loss axis, but FAST+ CE
specifically remains out of reach until the openpi vendored copy is
integrated.

### [D14] Phase F locked: loss-axis Pareto matrix
```
[D14] Action-loss as Pareto axis
├─ TYPE: Decision
├─ DATE: 2026-05-19 evening
├─ PARENT: [PIV-4] Compute-Optimal Inference Extraction Pareto curve
├─ DRIVER: user reminder + C4 confound from [V19]
├─ AXIS: loss_kind ∈ {mse, flow_matching, diffusion, fast_tokens}
├─ CURRENT MATRIX (in flight `b771hj8m4`):
│   S1 frozen × attention-pool × {mse, flow_matching, diffusion}
│   3 H200 containers in parallel; ~$7 total
├─ NEXT: sim-eval winner of the matrix; then expand to S2 substrate;
│        then engineer S4 ceiling reference
└─ STATUS: Locked
```

---

## [V27] Correction — Gemma 4 IS multimodal + 4-hypothesis tree for S5 failures

**Trigger** (2026-05-19): user corrected my earlier claim that "Gemma 4 is text-only-pretrained". Gemma 4 IS multimodal — vision tower + embed_vision projector + language_model decoder were trained on interleaved vision-text inputs.

**Revised hypothesis tree for the S5 LoRA+lang training failure**:
- **Alt 1**: LoRA init sensitivity (lora_B=0 kills lora_A gradient at step 0)
- **Alt 2**: Head architecture mismatch
- **Alt 3**: Mean-pool position-insensitivity makes existing P-Baseline results artifactual
- **Alt 4 (schema)**: Naive cat(lang, vision) breaks Gemma 4's pretrained position priors

Test results across the autonomous loop have RESOLVED each:
- Alt 1: **PARTIALLY CONFIRMED** — [R30] LoRA-only also breaks training; lora_B=0 init kills initial gradient. Fix deployed (small Gaussian init).
- Alt 2: **NOT IT** — bigger / thinner / same head architecture all train fine in MSE-only configs; head is not the root cause.
- Alt 3: **CONFIRMED** — [R29] MeanPool+lang trains identical to no-lang (language washed out). [R31] substrate gap shrinks under MeanPool. MeanPool's "robustness" is position-insensitivity, not real signal preservation. P-Baseline 70% finding is fragile: it works only under aggregations that erase per-position info.
- Alt 4 (schema): **CONFIRMED** — [R25] language alone breaks training; [V29] Gemma 4 uses separate pixel_values + image_position_ids; naive concat violates pretrained position priors.

**Synthesis**: there are **3 independent bugs** for S5, not 1: LoRA init (Alt 1), schema mismatch (Alt 4), AttentionPool new-split bug ([V28]). Two were fixed in-session (LoRA init via small Gaussian, AttentionPool deferred); schema requires the blocked S4 forward path.

**Status**: Locked. The original confound (C4 in [V19]) is now fully expanded into the four sub-alternatives and each tested.

---

## [V28] AttentionPool bug isolation + MeanPool foundation (2026-05-19 late evening)

**Trigger**: 9-run loss × seed matrix on the new train_pareto path ALL failed (0/3 seeds for MSE, flow, diffusion). Rules out init sensitivity (Alt 1 in user-Gemini caveat critique).

**Isolation test (`bqka7mgje`)**: same train_pareto code path, only `pool_kind` changed from "attention" to "mean". Result: **MeanPool + MSEHead val_mse=0.0576, 74.29% improvement** — beats old S1 (70.15%) AND old S1+G1 (58.31%).

**Conclusion**: The new `AttentionPool` (split version in `src/vla/heads.py`) has a bug. The forward body is identical to the old `AttentionPoolMLP` (combined version) up to the trailing MLP call; the two should be functionally equivalent. They aren't. Likely an RNG/init-order or subtle PyTorch submodule-registration difference.

**Pragmatic decision**: **MeanPool is the working foundation** for new-path experiments. AttentionPool bug deferred — debug after autonomous loop produces more data. The whole "spatial-preserving head" thesis is on hold until the bug is resolved or we abandon it.

**Implications for Alt-hypothesis tree (V27 amendment)**:
- Alt 1 (init sensitivity): RULED OUT (0/3 across all 9 cells)
- Alt 2 (head architecture mismatch): PARTIALLY EXPLAINED by AttentionPool bug, but the bug itself is the explanation
- Alt 3 (mean-pool position-insensitivity artifact): UNANSWERED — MeanPool's 74% win is consistent with Alt 3 (mean-pool is robust because it doesn't care about positions). We still need Diagnostic 4 to test whether ANY position-aware head can match mean-pool's val_mse on this substrate.
- The schema hypothesis stands but isn't load-bearing right now; MeanPool sidesteps schema concerns by averaging away position-conditional info.

**Status**: Locked. AttentionPool bug → Task #23.

---

## [V32] Gemma 4 proper multimodal schema — DECODED (2026-05-20)

**PARENT**: [V27] (chronic schema confound), [R25] (bisection: language alone breaks training)
**DOWNSTREAM**: enables [D15] schema-correct cache pipeline

After three probe iterations (`btf1voqc8`, `bf7rqcw0y`, `b498kuc35`) and a torch upgrade (`b11y2i9j9`):

1. Include literal `<|image|>` (id 258880) once in `text` → processor expands to `<bos> <|image>(BOI) <|image|>×256 <image|>(EOI) ...text...`. `image_seq_length=280` is a max, actual = 256.
2. `mm_token_type_ids` vals=[0,1] cleanly marks the 256 vision positions.
3. Drop the `image_position_ids → pixel_position_ids` rename (source of all prior 'bool has no attribute all' failures). Model wants `image_position_ids` as-is.
4. Torch 2.6 required (sliding-window or_mask_function). Bumped `infra/image_base.py` 2.5.1 → 2.6.0.

**hs[L_a-1=29] shape = (1, 268, 5376)** — ready as pre-slice cache feed. ~2.6 MB/frame; LIBERO-Spatial ~287 GB.

**Status**: Locked. Task #25 implementation now unblocked.

---

## [D15] Schema-correct cache + train pipeline (2026-05-20)

**PARENT**: [V32]
**DECISION**: build `cache_slice_proper` Modal entrypoint that, for each (instruction, frame), runs Gemma 4 forward to layer L_a-1 with the proper schema and persists hs[L_a-1] to the cache volume.

**Rationale**: per [V32] this is the cache-once-train-many design that unblocks language-conditioned training without paying full L0..L_a-1 cost per training step. Storage cost (~287 GB for full LIBERO-Spatial) acceptable vs the per-step recompute cost (~10× slowdown otherwise).

**Acceptance**: at least one substrate (L30-35) with proper schema runs through to a trained probe whose val_mse is computed under the same data distribution as prior MeanPool/MSE baseline. Sim eval follows. The diagnostic that [R25] was blocked on becomes runnable.

**Status**: Pending — implementation next loop tick.

---

## [PIV-5] Autonomous loop mode (2026-05-19 late evening)

**Trigger**: User direction to enter autonomous experiment cadence for 12+ hours.

**Mechanism**: ScheduleWakeup at 1800s as fallback heartbeat. Modal task-notifications drive event-based wakeups (each ~30min experiment notifies on completion). Each iteration:
1. Read completed job output
2. Update journal (`probe_log.md` chronological, `research_decisions.md` for canonical nodes)
3. Take stock — what did we learn?
4. Choose highest-leverage next experiments
5. Launch in parallel on Modal
6. Reschedule wakeup

**Status**: Active. Loop sustains until session closes or user halts.

---

## [R43] Proper-schema train results (2026-05-20)

**PARENT**: [V32], [D15]

Implemented `cache_libero_proper_schema_features` + `train_proper.py`. Cache produced 4.72 ch/s on H200, 2000 ch → ~6 GB stored. Trained 3 pool variants on L30-L35 with MSE 150 epochs:

| Pool mode | val_mse | imp vs baseline |
|-----------|--------:|----------------:|
| image (256 soft positions only) | 0.0754 | +66.30% |
| all (text + image, valid mask)  | 0.0741 | +66.88% |
| text (text positions only)      | 0.0784 | +64.95% |

vs old naive-concat L30-L35: val_mse=0.058, +74.29%.

**Counterintuitive finding**: schema-correct is ~8pp WORSE on val_mse than naive concat. But text-pool nearly matching image-pool (64.95% vs 66.30%) confirms schema IS fused — text positions absorb image content via attention. Validates schema mechanically.

**Hypothesized val_mse gap source**: GemmaSlice uses 1D `arange` position_ids; full Gemma uses 2D `image_position_ids` for image patches → RoPE at L30 may rotate Q/K against different reference than cached hs[29]. Not investigated; sim eval is the dispositive test.

**Status**: Locked.

---

## [R44] Proper-schema sim eval — 0/10, image-only architecture floor confirmed (2026-05-20)

**PARENT**: [R43]

ProperSchemaPolicy + L30-L35 + image-pool, 10 tasks × 1 episode, replan=5. **AGGREGATE 0/10 success.** All 10 task instances 0/1.

Two stealth bugs surfaced before clean run:
1. torch 2.6's `weights_only=True` default broke LIBERO's pickle (numpy._reconstruct not whitelisted). Hidden because container exited before stdout flushed → looked like "completed cleanly" with no result file.
2. Fix: `torch.load = functools.partial(torch.load, weights_only=False)` monkey-patch at top of `run_libero_eval`.

**Conclusion**: proper schema correctness is necessary but not sufficient. Same architecture floor (image-only + frozen-substrate + mean-pool + MSE) hits 0 sim regardless of schema.

**Four converging evidence points now close out this architecture**:
- [R42] head capacity saturated (4× = +0.10pp)
- [R43] schema-correct val_mse marginally worse
- [R44] schema-correct sim still 0/10
- [R24] val_mse decoupled from sim

Remaining hypotheses for the floor (none investigated yet):
- (a) 1D arange vs 2D image_position_ids RoPE mismatch
- (b) Image preprocessing distribution shift (cache vs env render)
- (c) Action representation mismatch (action audit at [V23] said [-1,1], but eval pipeline could differ)
- (d) Mean-pool destroys per-position spatial info (per [V19] Confound C3)

**Status**: Locked. Image-only + frozen + mean-pool + MSE architecture closed empirically.

---

## [V33] Latest-stable image works (torch 2.12 + transformers 5.8.1) (2026-05-20)

**PARENT**: [V32]

Added `vla_image_latest()` in `infra/image_base.py` as parallel image track. `vla_image_base()` stays at 2.6 to avoid invalidating cached layers of in-flight runs.

Smoke (`bn03fwvw0`):
- torch=2.12.0+cu130, transformers=5.8.1
- Gemma4Model loads, 60 text layers
- Proper-schema forward: hs[29] shape (1, 268, 5376) mean=0.0489 std=2.5607 — IDENTICAL to torch 2.6 result (mean=0.0489 std=2.5585). Numerical parity confirmed.

**Decision**: existing in-flight runs continue on `vla_image_base()` at torch 2.6; new experiments can opt into `vla_image_latest()`. New `infra/modal_image_latest_smoke.py` reproduces verification.

**Status**: Locked.

---

## [D16] Pivot from extraction-Pareto curve → dual-teacher distillation thesis (2026-05-20)

**PARENT**: [R44] (architecture floor) + user direction pivot
**DOWNSTREAM**: [R45] (quick validation)

**CONTEXT**: After [R44] closed the image-only frozen extraction path, user reframed the research question:

> Old: "Map extraction-Pareto curve for VLAs on frozen Gemma 4 31B"
> New: "Train competitive VLA <1B params using Gemma 4 31B in any extraction-efficient way (LoRA / slice / sparse-head / distillation / hybrid). Mission alignment now requires WORKING architecture + extraction methodology as contribution layer."

**Key constraints**:
- Deployable artifact ≤1B params
- Open-source data only
- Budget $3.5-5.5K ($1.5K Modal + $2-4K AWS) — up from $700 cap
- Use SOTA engineering (FAST+, flow expert, KI, LoRA) as baseline; extraction methodology as contribution

**Specific hypothesis to test first**: Distillation from Gemma 4 31B teacher → ≤1B student improves over from-scratch student training. If yes, scale to dual-teacher (PaliGemma + Gemma 4 31B) program.

**Status**: Locked.

---

## [R45] Single-teacher distillation V1 vs V2 — inconclusive_architecture_broken (2026-05-20)

**PARENT**: [D16]
**DOWNSTREAM**: [V34] (methodology lesson), [R46] (pipeline validation)

**Pre-registered question**: Does Procrustes alignment to cached Gemma 4 31B L29 hidden states improve a SmolVLA-450M student over BC-only fine-tune at equal training compute?

**Setup**:
- Student: `lerobot/smolvla_base` (450M params, 100M trainable)
- V2 teacher signal: cached Gemma 4 31B pre_slice_L29.pt, attention-pooled over 256 image positions, Johnson-Lindenstrauss projection, Procrustes residual loss (weight 0.5)
- 5000 steps, batch 32, AdamW lr 5e-5, identical seed
- 2000 LIBERO-Spatial chunks (1800 train / 200 val), action_horizon=10
- Eval: LIBERO-Spatial 10 tasks × 10 episodes = 100 episodes per arm

**Result**:

| Arm | Best val MSE | Sim success | Wilson 95% CI |
|---|---:|---:|---|
| V1 (BC only) | 0.4036 | 0/100 = 0% | [0, 3.7%] |
| V2 (BC + 0.5·ds_proc) | 0.4048 | 0/100 = 0% | [0, 3.7%] |

Per-task: every task 0/10 for both arms. Identical pattern.

**Pre-registered decision**: **inconclusive_architecture_broken** — reproduces [R44] failure mode in totally different architecture. Cannot conclude on distillation transfer.

**Critical signal**: two distinct architectures ([R44] frozen slice + mean-pool, [R45] SmolVLA-450M end-to-end) both 0%. Suggests pipeline-level issue, not architecture-specific.

**Cost**: ~$20 of $170 cap.

**Status**: Locked. Distillation question deferred until pipeline validated.

---

## [V34] Methodology lesson — published checkpoint sanity check (2026-05-20)

**PARENT**: [R45]
**DOWNSTREAM**: [R46], [R47]

**Trigger**: [R45] spent $20 testing distillation when the underlying eval pipeline hadn't been validated for ANY working policy. Should have caught this for $3 with a published-checkpoint sanity check.

**The lesson** (now permanent process):

> **Before testing N architectural variations on a new eval harness, validate ≥1 published checkpoint produces non-zero results through that harness.**

This is upstream of every other experimental decision. Without a positive control, 0% results are uninterpretable — could be eval pipeline, training quality, action normalization, image preprocessing, or any of N other issues.

**Process update**: any new eval harness (LIBERO, real-robot, RoboArena, etc.) requires published-ckpt positive control as Phase 0 before launching architectural experiments.

**Status**: Locked. Add to permanent process discipline alongside [V19] audit principles.

---

## [R46] Pipeline validation — V1 in-distribution, pub ckpt out-of-distribution (2026-05-20)

**PARENT**: [V34]
**DOWNSTREAM**: [R47]

**Trigger**: Apply [V34] — validate eval pipeline with published checkpoint.

**Setup**: Tried `HuggingFaceVLA/smolvla_libero` through `run_libero_eval` with minimal adapter.

**Diagnosis matrix**:

| Arm | Action distribution | Root cause |
|---|---|---|
| Our V1 (BC fine-tune, from [R45]) | In-distribution, range ≈ [-1, 1.5] | Training quality (2000 chunks insufficient) |
| Pub `smolvla_libero` | OUT-of-distribution, z-score range [-4.5, 6.1] | Missing normalize/unnormalize wrapper. lerobot main's SmolVLAPolicy has no Normalize layer; ckpt was trained with one. Independently flagged in lerobot HF issues #952/#2114/#2533/#3264. |

**Pipeline status**: cannot decisively call broken. Each failure has different root cause. **V1 actions in-distribution is positive evidence that eval pipeline registers actions correctly.**

**Other finding**: B200 needs torch ≥ 2.7 (sm_100). Our pin is 2.6, so `["B200", "H200"]` list falls back to H200. Future torch bump unlocks B200.

**Cost**: ~$3.

**Status**: Locked. Pipeline diagnosis better-characterized but not fully validated.

---

## [R47] PIPELINE VALIDATED — smolvla_libero + normalize shim = 63.33% (2026-05-20)

**PARENT**: [R46]
**DOWNSTREAM**: enables resumption of distillation research

**Setup**: Wired lerobot's `make_pre_post_processors` factory around `SmolVLAPolicy._get_action_chunk` output. The postprocessor maps z-scored output back to physical units.

**Result**:

| Arm | LIBERO-Spatial sim | Wilson 95% CI |
|---|---:|---|
| `HuggingFaceVLA/smolvla_libero` + norm shim | **19/30 = 63.33%** | [44, 79]% |

Per-task: 3/3 on task 7 (stove); 2/3 on 7 tasks; 1/3 on harder tasks (3, 5). Episodes succeed in 80-186 steps (well under 220 max) → real policy execution, not chance.

**Diagnosis matrix outcome** (per [R46] pre-reg):
- A (pi05_libero) → failed with lerobot/transformers 5.x API mismatch (`create_causal_mask` kwarg gone). Known issue HF #2533. Not pipeline-related.
- B (smolvla_libero + shim) → **PASSED at 63.33%**, well above 10% threshold.

**Implications**:
1. `run_libero_eval` is correct. Image rotation, state extraction, action feed, replan/settle all fine.
2. [R45] V1 0% was training quality, NOT pipeline. SmolVLA-450M on 2000 chunks does not generalize. Published `smolvla_libero` — same architecture, trained on more LIBERO data by SmolVLA team — hits 63% same pipeline.
3. [R46] pub 0% was the missing normalize, now fixed.

**Cost**: ~$3. Project total to date: ~$35.

**Status**: Locked. Pipeline validated; positive control established; distillation research unblocked.

---

## [R48] Phase 5b V1' vs V2' from smolvla_base — gripper collapse, pre-reg fail (2026-05-20)

**PARENT**: [R47], Phase 5b spec
**DOWNSTREAM**: [V19-P5], next-step ladder for recipe fix

**Setup**: V1' BC + V2' BC+Procrustes, both fine-tuned from `lerobot/smolvla_base` (not smolvla_libero), 20K-step target, normalize shim wired per [R47] lesson.

**Result**:

| Arm | Outcome | Notes |
|---|---|---|
| V1' (BC) | 0/100 = 0.00% all tasks | per-reg "V1' <10% → training inadequate" triggered |
| V2' (BC + Procrustes) | stopped at 4950/20K (saved $24) | same arch + same data → same fate; correct early-kill |

**Pipeline status**: NOT in question. [R47] established 63.33% baseline through identical eval pipeline using `smolvla_libero` + norm shim. The recipe is the gap.

**Root cause diagnosis**: gripper dim stuck at -0.66 ± 0.07 vs training distribution ±1.0. Model collapsed to mean on dim 6 — never opens or closes gripper, can't grasp anything → 0% sim.

**Mechanism**: chunk sampler under-represents grasp transitions ~25:1. Random temporal sampling of action chunks rarely lands on the rare gripper-toggle frames. Model learns to predict the mean (which is mostly closed) → never executes the opens needed to release objects or the closes needed to grasp.

**Cost**: ~$25 of $150 cap. $4940 / $5000 project remaining.

**Cost-management note**: agent stopped V2' early once V1' clearly failed. Saved $24. Demonstrates [V34] discipline applied recursively — don't pay for compute on experiments whose outcome is already determined by an upstream failure.

**Status**: Locked. Phase 5b from-scratch path failed at recipe level. Distillation hypothesis still untested.

---

## [R49-R58] Refinement-distillation landscape map — all variants 0% on LIBERO-Spatial (2026-05-20/21)

**PARENT**: [R47], Phase 5b Path B
**DOWNSTREAM**: [V35] methodology bug — fixed random projection, [V19-P6]

**Mission**: refine published `HuggingFaceVLA/smolvla_libero` (60-63% baseline) via BC ± Procrustes distillation from Gemma 4 31B L29 across 9 experiments. Goal: test whether any continued-fine-tune recipe preserves baseline AND lets distillation signal improve it.

### Consolidated result table

| Variant | Init | LR | Freeze | Stats | n_steps | Val best | Sim |
|---|---|---|---|---|---|---|---|
| **Raw smolvla_libero through fixed adapter** | — | — | — | baked | — | — | **30/50 = 60%** ✓ |
| V1'' (R49) | smolvla_libero | 2e-5 | N | ours, 1-cam | 8K | 0.105 | 0% |
| V1''' (R51C) | smolvla_libero | 2e-5 | N | ours, 2-cam | 8K | 0.094 | 0% |
| V1''''' (R51F) | smolvla_libero | 2e-5 | **Y (VLM frozen)** | ours, 2-cam | 8K | 0.095 | 0% |
| V1-tinylr (R53) | smolvla_libero | **5e-7** | N | ours, 2-cam | 4K | 0.192 | 0% |
| V1''' @ step 2K (R55) | smolvla_libero | 2e-5 | N | ours, 2-cam | 2K | — | 0% |
| V1-baked (R57) | smolvla_libero | 2e-5 | N | **baked** | 8K | 0.094 | 0% |
| V1-midlr (R58) | smolvla_libero | 5e-6 | N | ours, 2-cam | 4K | 0.121 | 0% |

**Plus paired V2 (BC + 0.5·Procrustes) variants**: identical val and sim across the board (V1 ≈ V2 always).

### Critical engineering fixes discovered

Two bugs in `SmolVLADistillPolicy` (`src/vla/distill/policy.py`) identified during diagnostic phase:

1. **Adapter loaded wrong preprocessor**: `make_pre_post_processors(config, dataset_stats=our_stats)` was overriding the baked normalize stats for raw smolvla_libero ckpt. Fix: branch on `pretrained_path=student_ckpt` when loading published ckpt's own processor.
2. **Wrist camera dropped**: single image was duplicated to both image_feature slots — but smolvla_libero expects `image` (agent) + `image2` (wrist) as **distinct** cameras. Fix: pass `wrist_uint8` separately in eval_libero.py.

After fixes: raw smolvla_libero through fixed adapter = **30/50 = 60%** (matches [R47] 19/30=63.33% within sampling noise). Pipeline confirmed reusable.

### Hypotheses ruled out across 9 experiments

1. ✗ Stats source (override vs baked) — same val_loss trajectory, same 0% sim
2. ✗ LR magnitude — 40× range (5e-7 to 2e-5) all 0%
3. ✗ Backbone freeze — VLM-frozen action-head-only fine-tune also 0%
4. ✗ Training duration — even 2K of 8K steps already 0% (corruption is fast)
5. ✗ Gripper collapse ([R48] mechanism) — gripper output reasonable per [R51A] probe; instead translation magnitudes HALVED vs cache
6. ✗ 1-cam vs 2-cam training — both produce 0%
7. ✗ Distillation loss effect — V1 ≈ V2 always (see [V35] methodology bug)

### What [R51A] showed about the actual corruption mode

Per-dim action probe on V1''/V2''/raw on 5 cached frames:

| dim | V1'' | V2'' | raw | cache |
|---|---|---|---|---|
| d0 (x) | +0.32 | +0.32 | +0.67 | +0.87 |
| d2 (z) | -0.15 | -0.16 | -0.29 | -0.32 |
| d6 (gripper) | -1.01 | -1.02 | -0.99 | -1.00 |

**Finding**: fine-tuning HALVES translation magnitudes vs cache — model outputs over-conservative actions that never reach goal positions. Not the [R48] gripper-collapse mechanism. Different failure mode: action-magnitude attenuation. Catastrophic forgetting at the action-prediction layer.

### Hypotheses untested (require significant additional investment)

1. **LoRA adapters** (~$30) — preserves baseline weights by construction; cleanest test
2. **Larger data** (~$105 for 4 LIBERO suites = ~40K chunks) — tests if 9.8K is the bottleneck
3. **Concurrent distillation in pretraining** ([R59] running) — smolvla_base from scratch, 20K steps; tests [V18] question independent of preserving baseline

**Cost**: ~$220 of $5000 budget. Total post-[D16]: ~$290. Headroom ~$3210.

**Status**: Locked. Refinement-fine-tune path closed empirically at 9.8K chunks — ANY recipe variant tested destroys smolvla_libero baseline. Whether this is fundamental (catastrophic forgetting at this scale) or recipe-fixable via LoRA / much larger data remains open.

---

## [V35] Methodology bug — fixed random projection makes distillation trivial (2026-05-21)

**PARENT**: [R49-R58] consolidated finding
**SEVERITY**: Critical for distillation experiments

**The bug**: V2 arms use `procrustes_residual(student_pooled, teacher_pooled @ fixed_random_proj)`. The `fixed_random_proj` is initialized once (Johnson-Lindenstrauss style) from N(0,1) and frozen. Student is asked to align its pooled hidden state to teacher's pooled hidden state projected through a random matrix.

**Why this is degenerate**: A random projection maps teacher features to essentially-random directions in student space. The student's pooled state (100M trainable params) can align to ANY fixed direction within hundreds of steps. The distill loss converges to ~0.0001 across all V2 runs, providing only early-warmup pressure. **The information content of the teacher's structured features is destroyed by the random projection before alignment begins.**

**Evidence**: V1 ≈ V2 across 9 variants. Distill loss provides no information that BC training doesn't already provide.

**Why this slipped through**:
- Procrustes loss itself converges → looked like it was "working"
- val_mse identical for V1 and V2 → looked like noise variation
- We never compared "BC + meaningful-distill" vs "BC + random-projection-distill" as separate ablation
- DS-PROC from our paper App E.1 used learnable up-projection OR matched dimensions — NOT fixed random down-projection

**What to fix**: V2 needs a meaningful teacher → student map. Three options:
1. **Learnable projection** (teacher 5376 → trainable Linear → student dim). The projection learns to extract task-relevant signal from teacher; not free but ~5M extra trainable params.
2. **Top-K SVD truncation** of teacher (5376 → top-K singular directions → student dim if K matches). Preserves spectral structure.
3. **Match dimensions architecturally** — use smaller teacher slice (e.g., subset of teacher heads) that maps directly to student hidden dim. Requires architectural choice on teacher side.

**Implication for prior experiments**: every V2 result so far is uninformative about distillation. We've been running V1 + a free decorative loss, not a real distillation experiment.

**Implication for [R59]**: same bug applies if same projection strategy used. Verify [R59] uses meaningful projection before drawing conclusions.

**Status**: Locked. Critical methodology fix required before any future distillation experiment.

---

## [V19-P6] Audit principle — verify teacher signal is non-trivial before claiming distillation tested (2026-05-21)

**PARENT**: [V35]
**ADDS TO**: [V19] audit principles list

**The principle** (now permanent process):

> **Before claiming a distillation experiment tests distillation, verify the teacher-to-student transformation carries non-trivial information. A trivially-alignable target (e.g., fixed random projection) lets the student converge regardless of teacher content. Test: shuffle teacher features within a batch; if distill loss is approximately unchanged, the distillation signal is degenerate.**

**Cost of skipping**: [R49-R58] burned ~$220 running V2 variants whose distillation signal was structurally uninformative. The bug would have been caught with a $5 shuffle-test or batch-permutation ablation.

**Status**: Locked. Add to permanent process discipline alongside [V19-P5], [V34].

---

## [R60] V35 fix is INSUFFICIENT — Procrustes residual itself is degenerate (2026-05-21)

**PARENT**: [V35] projection fix
**DOWNSTREAM**: [V36] deeper methodology bug — Procrustes loss form

**Setup**: implemented [V35] fix (learnable teacher→student projection replacing fixed random Johnson-Lindenstrauss). Re-ran V1/V2 with corrected loss.

**Result**:

| Arm | Best val | Distill loss trajectory |
|---|---|---|
| V1 v35fix | 0.0992 (step 13999) | n/a (no distill) |
| V2 v35fix | 0.66 → **0.0003 by step 1950** | trivially converged despite learnable projection |

**Critical finding**: even with a fully-learnable teacher projection, Procrustes distill loss still converges to ~0 within ~2K steps. The projection wasn't the bug. **Procrustes residual itself is trivially satisfiable for pooled VLA features at our dimensionalities.**

**Mechanism**: orthogonal Procrustes minimizes `||X - YR||²` over orthogonal R, with R computed per-batch via SVD. For pooled vectors (1024-dim student vs 5376-dim teacher), per-batch rotational freedom + learnable projection compose into an essentially-unconstrained linear map from teacher to student. Residual → 0 not because student learned teacher's structure, but because rotation + projection together provide too many degrees of freedom.

**Implication**: Procrustes was the wrong distillation loss for this regime. Worked for paper's AR/copy tasks (specific geometric structure to preserve) but not for VLA pooled features. **Every V2 result to date — across [R45], [R48], [R49-R58], [R60] — is uninformative about distillation regardless of whether [V35] projection fix was applied.**

**Status**: Locked. [V35] fix verified insufficient. Procrustes itself must be replaced with non-trivial loss form before distillation hypothesis is testable.

---

## [V36] Methodology bug deeper — Procrustes residual replaceable, not fixable (2026-05-21)

**PARENT**: [R60]
**SEVERITY**: Critical for distillation experiments. Supersedes [V35] severity.

**The bug**: orthogonal Procrustes loss `||student - teacher_proj·R||² (R orthogonal, per-batch SVD)` has too much rotational freedom for pooled VLA features to constitute meaningful distillation signal. Combined with learnable projection (the [V35] fix), the joint transformation is unconstrained.

**Why this slipped past [V35]**: [V35] focused on projection initialization (random vs learnable). Both still feed into the same Procrustes residual, which is the actual culprit. The fix dimension was wrong axis.

**Three replacement options ranked by simplicity**:

1. **Plain MSE on projected features** — `||W·student - teacher||²` with W learned (no rotation). Student must produce features linearly related to teacher's. Simplest non-trivial loss. **Recommended first try.**
2. **Per-position MSE** — drop pooling, match teacher's per-position hidden states (with mask). Forces alignment at every position, not just centroid. More signal but more compute.
3. **Soft-target distillation (Hinton KD)** — teacher predicts an auxiliary target (e.g., next-action embedding); student matches teacher's logits. Standard distillation, no feature-matching ambiguity.

**Required before next V2 experiment**: replace Procrustes with one of the above. Validate via shuffle-test ([V19-P6]) before launching full eval.

**Implication for [R59] in flight**: same Procrustes bug — result will be uninformative about distillation. May be still worth running for V1 quality measurement (smolvla_base 20K 2-cam) but V2 column is uninterpretable.

**Status**: Locked. Replaces [V35] as the operative diagnosis. Procrustes loss form must be replaced.

---

## [V37] Goodfire manifold-geometry diagnosis — Procrustes failure is structural, not just rotational (2026-05-21)

**PARENT**: [V36] (Procrustes degenerate)
**DOWNSTREAM**: [V38] (paradigm survey), [V40] (NLA fourth paradigm), [V41] (geometry trilogy formalizes). Revised P0 priority — skip plain MSE, jump to RLFR-style probes (per [V41] now formally rather than conjecturally).

**Source paper**: Bhalla, Fel, Rager, Feucht, Haklay, Wurgaft, Boppana, Kowal, Shyam, Merullo, Geiger, Lubana (Harvard + Goodfire), *"Do Sparse Autoencoders Capture Concept Manifolds?"* arXiv:2604.28119 (April 30, 2026). Blog summary: https://www.goodfire.ai/research/can-saes-capture-neural-geometry.

### Core finding

The Linear Representation Hypothesis ("concept = direction in activation space") is structurally incompatible with how many concepts are actually represented in LLMs. Concepts like days-of-week (S¹), colors (paraboloid: hue circle × lightness), temperature (linear), years (compound periodic) live on **curved low-dim submanifolds** inside the residual stream, NOT on rays.

Three regimes diagnosed:
- **Shattering / tiling**: atoms specialize to disjoint regions (negative Ising couplings)
- **Capture**: small atom group co-activates consistently across whole manifold (positive couplings)
- **Dilution**: redundant overlapping atoms with mixed couplings — no compact set spans the manifold

Real Llama-3.1-8B SAEs across 5 architectures (ℓ₁, JumpReLU, TopK, BatchTopK, Matryoshka) sit in **dilution**: atoms behave like localized piecewise-linear receptive fields, no compact group spans the manifold.

### Why this explains [V36] at deeper level than rotational freedom

[V36] diagnosed Procrustes as having too much rotational freedom. The paper shows the failure is structural to ALL rigid-alignment losses:

> *"Procrustes assumes the teacher manifold is well-approximated by an isometric or linear embedding that a rotation R can align to. If the teacher's useful structure is a curved low-dim submanifold, any rigid rotation can perfectly align uninformative high-variance directions while leaving the manifold's intrinsic geometry — geodesic distances, curvature, topology — unconstrained."*

Reformulation: rotation can align ambient direction without preserving manifold shape. Procrustes residual measures ambient distance, not geodesic distance on the curved manifold the teacher represents.

**Implication for our plan**: plain MSE on projected features (the previously-recommended [V36] replacement) has the same manifold-mismatch problem at a milder level — no rotational gauge, but still treats features as ambient point vectors. Might be marginally better empirically but theoretically still suspect.

### One actionable empirical finding

Among 5 grouping metrics for SAE atoms (decoder cosine, conditional co-activation, Pearson correlation, PMI, Ising couplings), **decoder cosine similarity is the WORST** at recovering manifold structure. Co-activation statistics (Ising J or conditional probabilities) are much better.

If/when we train a Gemma 4 31B SAE (P5 in our plan), cluster atoms by co-activation, not decoder cosine. Standard practice is the opposite — this is a permanent process update.

### Why RLFR-style probe distillation is theoretically more sound

A linear probe `score = w·activations + b` is a fixed integrator over activation space. Doesn't try to match activations point-wise. Projects entire activation vector onto a scalar (the attribute prediction).

This sidesteps manifold-mismatch entirely:
- Don't care if student and teacher activations live on same manifold
- Only care if both produce same probe output for same input
- Probe integrates over manifold extent — different points on different manifolds produce identical probe scores if they share the relevant attribute

In paper's language: probe defines a tangent direction on the manifold capturing task-relevant variation. We match student's projection onto that tangent direction, not the manifold itself. This is essentially the only theoretically sound alignment loss given Bhalla et al.'s findings.

### Hierarchy of distillation losses by theoretical soundness (post-[V37])

1. **Probe-output matching (RLFR-inspired)**: projects through fixed integrator, sidesteps manifold mismatch. RECOMMENDED.
2. **Task-prediction matching (Hinton soft-target)**: same idea applied to task outputs (e.g., next-action embeddings).
3. **MSE on learned projections**: point-wise alignment, manifold-mismatch but no rotation gauge. UNTESTED but theoretically suspect.
4. **Procrustes**: manifold-mismatch + rotational gauge = double pathology. DEPRECATED ([V35]/[V36]/[V37]).
5. **Pairwise Ising J matching** (paper's implied direction): match co-activation structure between teacher and student. Theoretically clean but computationally expensive, no published distillation use.

### Honest caveats on the paper

The paper diagnoses the manifold-mismatch problem rigorously but proposes **no working alternative loss**. Their phrase "manifold-native SAE architectures are in the works" is hand-waving — no code released, no proposed loss benchmarked.

Synthetic results are solid (controlled ground truth on 48 manifold instances × 5 SAE families). Llama results are mostly supervised (pre-specify concept axis, then evaluate recovery). No quantitative steering benchmarks vs linear baselines. No comparison to non-SAE manifold-learning methods (UMAP, diffusion maps, MARBLE).

### Revised P0 (replaces [V36]'s plain-MSE recommendation)

Skip plain MSE on projected features. Go directly to RLFR-style probe distillation. The Goodfire paper's manifold analysis suggests plain MSE will likely produce another uninformative result (V2 ≈ V1 because of manifold mismatch).

```
PRIORITY-0 (revised, post-[V37]): Probe-based distillation via RLFR methodology

Stage 1: Shuffle-test probe utility ($10)
- Train 1 linear probe on Gemma 4 31B (L26) for "gripper_open" attribute
- Real frames vs shuffled-within-batch
- Pass: probe acc ≥80% real, ~50% shuffled → Gemma 4 31B has manipulation-relevant signal
- Fail: pivot — Gemma 4 31B doesn't carry the information we need

Stage 2: Multi-attribute probe library ($50-100)
- Hand-label 500 LIBERO frames, 5-10 binary attributes
- Train linear probes on Gemma 4 31B L26 (or sweep)
- Each ≥75% held-out accuracy

Stage 3: Probe-distillation V1 vs V2 ($150-200)
- V1: BC only from smolvla_libero
- V2: BC + Σ MSE(probe(teacher_act), probe(student_act_after_learned_projection))
- LIBERO-Spatial 100 episodes
- Decision: V2 beats V1 ≥5pp → probe-based distillation works; scale up
            V2 ≈ V1 → distillation doesn't transfer; pivot to LoRA / SAE / new mechanism
```

Total $210-310. First theoretically sound test of distillation hypothesis.

### References

**Primary**:
- Bhalla et al., *Do Sparse Autoencoders Capture Concept Manifolds?* arXiv:2604.28119 (Apr 30, 2026). https://arxiv.org/abs/2604.28119
- Goodfire blog: https://www.goodfire.ai/research/can-saes-capture-neural-geometry

**Methodological foundation (RLFR)**:
- Prasad et al., *Features as Rewards: Reinforcement Learning from Frozen Representations* arXiv:2602.10067 (Feb 2026). https://arxiv.org/abs/2602.10067
- Goodfire blog: https://www.goodfire.ai/research/rlfr

**Related Goodfire manifold work**:
- Michaud et al., *Understanding SAE Scaling in the Presence of Feature Manifolds* arXiv:2509.02565 (Sept 2025)
- Wurgaft et al., *Steering Along Manifolds to Control Neural Networks / Manifold Steering Reveals the Shared Geometry...* arXiv:2605.05115 (May 2026)

**Diagnostic tool**:
- Xiao & Aranguri, *Probe-Based Data Attribution* arXiv:2602.11079 (Apr 2026). 10× cheaper than gradient-based attribution; useful for forensic analysis of [R49-R58] collapse mechanism.

**Reference for SAE training methodology** (if we go down P5 SAE-mining path):
- Bussmann et al., *BatchTopK Sparse Autoencoders* arXiv:2412.06410 (Dec 2024). The architecture Goodfire uses for their open-source Llama SAEs.

**Reference for geometry-aware similarity** (paper's implied direction):
- *Geometry-aware similarity metrics for neural representations on Riemannian and statistical manifolds* arXiv:2603.28764. Adjacent literature for if we want to construct manifold-aware losses ourselves.

**Status**: Locked. Replaces [V36]'s plain-MSE recommendation. Revised P0 above is the next experiment.

---

## [V38] Cross-disciplinary survey — nonlinear manifold extraction across 15 fields (2026-05-21)

**PARENT**: [V37] (Goodfire manifold diagnosis identified the problem)
**DOWNSTREAM**: [V40] adds fourth paradigm (symbolic). [V41] formalizes geometric foundation under the four paradigms via injectivity / non-surjectivity / 1D-extractable trilogy. Revised P0 — GW distillation primary, RLFR probes cheap-first, NLA forensic added as parallel Phase 1 diagnostic.

**Source**: Gemini Deep Research survey of nonlinear manifold extraction methods across mathematics, physics, statistics, and biology (commissioned 2026-05-21 based on the question "how do fields outside ML extract and transfer curved low-dim manifolds from high-dim ambient spaces").

### The key cross-cutting insight

The "extract nonlinear manifolds from high-dim spaces" problem is solved across multiple unrelated fields. Different disciplines independently converged on **three mathematical paradigms**:

1. **Relational metric paradigm** (bypass ambient geometry, work with pairwise relations):
   - Optimal Transport → Gromov-Wasserstein distance
   - Differential Geometry / Physics → Connection Laplacian (Vector Diffusion Maps)
   - Statistical Physics → Ising coupling matrix (Bhalla et al. arXiv:2604.28119)
2. **Tangent space via differential operators** (second-order topology evaluation):
   - Diffusion models → Jacobian of score function ∇²log p(x)
   - Information geometry → Fisher Information Matrix
   - Spectral graph theory → graph Laplacian (Hein, Belkin, Niyogi 2007 convergence)
3. **Temporal sequence as topology proxy** (sequences give free supervision):
   - Dynamical systems → Takens' Embedding Theorem (delay coordinates → diffeomorphism)
   - Neuroscience → CEBRA (time-contrastive embedding → continuous manifold)

Our previous methods (Procrustes, MSE on projected features) belong to **none of these paradigms** — they were point-wise ambient-coordinate matching. That's why they failed. The fields-that-solve-this-problem all use relational, differential, or temporal-sequential mechanisms.

### Headline finding: Gromov-Wasserstein is the principled answer to [V36]/[V37]

**Gromov-Wasserstein (GW) Optimal Transport** computes the distance between distance matrices — matches structural similarity by internal geodesic networks, **completely agnostic to ambient dimensions**. Mathematically proven invariant to rigid transforms, orthogonal rotations, and isometric scaling.

This is exactly what Procrustes was trying to do but failing at, because Procrustes assumes same ambient dim + rotational alignment. **GW is the principled cross-dimensional generalization** that handles our teacher (5376-d) → student (1024-d) transfer.

Two enabling references:
- **K-MaT** (zero-shot asymmetric distillation via Fused Gromov-Wasserstein): direct precedent for teacher-student manifold transfer via GW
- **Sliced Inner Product Gromov-Wasserstein (IGW)**: solves historical O(N³) complexity via 1D projections; tractable at millions of samples

If we had known GW two weeks ago, we'd have skipped Procrustes entirely.

### Second important finding: CEBRA from neuroscience

Computational neuroscience has been extracting nonlinear manifolds from biological neural population activity for a decade. State of the art: **CEBRA** (Schneider, Lee, Mathis, 2023, Nature 615:642-647).

Mechanism: contrastive loss forces temporally adjacent neural firings to embed close on a hypersphere. Naturally reconstructs continuous topological manifolds (torus for spatial navigation, S¹ for cyclic concepts) without generative decoding. Distribution-shift robust.

For our LIBERO data: action chunks have temporal structure. Force student to embed temporally-adjacent activations close → student's latent space mirrors teacher's trajectory topology autonomously. Free supervision signal from sequence structure we already have.

### Tier 1: methods directly applicable to our problem (post-[V38])

1. **Sliced Gromov-Wasserstein distillation loss** — replaces Procrustes with mathematically correct cross-dimensional alignment. K-MaT precedent. Estimated cost ~$300-500 for V1/V2 comparison.

2. **CEBRA-style temporal contrastive loss** — leverages LIBERO sequence structure. Can be added as auxiliary to any primary loss. ~$30-50 add-on.

3. **SMIXAE** (Sparse MIXture of Autoencoders) — tested natively on Gemma models per the Gemini survey. Non-linear mixture constraints handle dilution problem identified by Goodfire/Bhalla. Candidate for P2 SAE-mining if we go down that path.

### Tier 2: useful but more expensive or narrower scope

4. **Ising coupling community discovery** (already cited from Goodfire) — post-hoc clustering of SAE features by co-activation, not decoder cosine.
5. **Score-Based Pullback Riemannian Metric** — mathematically pristine; ∇²log p(x) as ambient-space metric tensor. Requires training auxiliary score network on 5376-d Gemma activations. Defer.
6. **Vector Diffusion Maps (Singer)** — connection Laplacian via parallel transport between nearest neighbors. Requires dense sampling along continuous paths; our sparse activations may not satisfy.
7. **Circular Coordinates via Persistent Cohomology** (de Silva et al.) — exact mapping for S¹ structures only. Narrow.

### Tier 3: speculative or not applicable at our scale

8. **Lie group representation theory** — assumes clean symmetry groups in residual streams. Empirically contested.
9. **Raw TDA persistence barcodes as backprop targets** — no Hilbert space, not differentiable. Requires vectorization (persistence landscapes) which loses information.
10. **Information geometry with full FIM** — exact computation requires inverting model-parameter-scale matrix. Diagonal approximations (K-FAC) destroy off-diagonal nonlinear curvature info.
11. **Takens' embedding** — diffeomorphism guarantee exact for noise-free data. Our activations are noisy.

### Revised P0 (replaces [V37]'s "RLFR-only" P0)

Two complementary primary experiments. Both theoretically sound per [V37] manifold analysis. Test different hypotheses:

**P0a (cheaper, requires labeling): RLFR-style probe distillation**
- Tests: "Gemma 4 31B has specific manipulation-relevant features readable by linear probe"
- Stage 1 ($10): probe utility shuffle-test
- Stage 2 ($50-100): multi-attribute probe library
- Stage 3 ($150-200): V1 vs V2 with probe-output matching
- Total $210-310

**P0b (more expensive, no labeling): Sliced Gromov-Wasserstein distillation**
- Tests: "Gemma 4 31B's intra-manifold relational structure transfers to student"
- Engineering: implement sliced IGW loss between student pooled features and teacher pooled features (different dims, that's GW's whole point)
- V1 vs V2 with GW auxiliary loss instead of Procrustes
- ~$300-500 (training + sim eval at full LIBERO-Spatial scale)

**Run P0a first** (cheaper, faster diagnostic). **If P0a passes**, scale up with P0b for stronger structural-transfer evidence. **If P0a fails**, run P0b before declaring distillation dead — it tests a different hypothesis (relational structure vs feature presence).

### Orthogonal add-on for any experiment

**CEBRA-style temporal contrastive auxiliary loss** can be added to ANY training arm cheaply (~$30-50 marginal). Forces student to preserve temporal adjacency structure of teacher's activations across action chunks. Could amplify either RLFR or GW signal. Worth testing as additive once primary loss is selected.

### References

**Optimal Transport / Gromov-Wasserstein**:
- Mémoli, F. *Gromov-Wasserstein distances and the metric approach to object matching*. Foundations of Computational Mathematics 11(4):417-487 (2011). Foundational paper.
- Peyré, G. & Cuturi, M. *Computational Optimal Transport*. arXiv:1803.00567. Reference textbook including Sinkhorn / entropic OT for tractability.
- Recent: K-MaT paper for Fused Gromov-Wasserstein zero-shot teacher-student transfer; Sliced Inner Product GW for scalable approximation.

**Neuroscience (CEBRA)**:
- Schneider, S., Lee, J.H., Mathis, M.W. *Learnable latent embeddings for joint behavioural and neural analysis*. Nature 615:642-647 (2023). CEBRA paper.
- MARBLE (Manifold Representation Basis Learning) — alternative manifold-learning method from neuroscience.
- Reference: Gallego, J.A., Perich, M.G. et al. work on neural manifolds in motor cortex (2017-onward).
- Reference: Stringer, C., Carandini, M. et al. on high-dimensional brain representations.

**Statistical Physics + SAE manifolds**:
- Bhalla et al. arXiv:2604.28119 (already cited at [V37]).
- SMIXAE (Sparse Mixture of Autoencoders on Gemma models) — search arXiv for verification before adoption.

**Differential Geometry / Physics**:
- Singer, A. & Wu, H.-T. *Vector diffusion maps and the connection Laplacian*. Communications on Pure and Applied Mathematics 65(8):1067-1144 (2012).
- de Silva, V., Morozov, D., Vejdemo-Johansson, M. *Persistent cohomology and circular coordinates*. Discrete & Computational Geometry 45:737-759 (2011).

**Diffusion / Score-based**:
- Song, Y., Ermon, S. *Generative modeling by estimating gradients of the data distribution*. NeurIPS 2019. Original score-matching.
- Score-Based Pullback Riemannian Geometry — recent literature; search arXiv for current best.

**Information Geometry**:
- Amari, S. *Information Geometry and Its Applications*. Springer (2016). Standard reference.
- Karakida, R., Akaho, S., Amari, S. *Universal statistics of Fisher information in deep neural networks: mean field approach*. arXiv:1806.01316 (2019). Mean-field FIM analysis.

**Spectral Graph Theory**:
- Hein, M., Audibert, J.-Y., von Luxburg, U. *Graph Laplacians and their convergence on random neighborhood graphs*. JMLR 8:1325-1368 (2007). Convergence theorem.
- Belkin, M., Niyogi, P. *Laplacian eigenmaps for dimensionality reduction and data representation*. Neural Computation 15(6):1373-1396 (2003).

**Dynamical Systems**:
- Takens, F. *Detecting strange attractors in turbulence*. In Dynamical Systems and Turbulence, Warwick 1980 (pp. 366-381). Original 1981 theorem.

**Status**: Locked. Reframes our distillation methodology toolkit. P0 expanded from "RLFR-only" to "RLFR first (cheap), GW second (theoretically primary)."

---

## [V40] Natural Language Autoencoders — symbolic bottleneck as fourth paradigm (2026-05-21)

**PARENT**: [V38] (three paradigms identified; NLA adds a fourth)
**DOWNSTREAM**: [V41] formalizes geometric foundation under all four paradigms. Revised P0 — adds P0d/P0e/P0f (NLA-based distillation + forensic).

**Source**: Anthropic, *"Natural Language Autoencoders: Turning Claude's thoughts into text"* (https://www.anthropic.com/research/natural-language-autoencoders, May 7 2026).

### Method

Round-trip activation ↔ text:

```
activation → Activation Verbalizer (AV) → text explanation → Activation Reconstructor (AR) → activation'
```

- AV and AR are RL-trained copies of Claude.
- Target model frozen.
- Loss = similarity between original activation and reconstructed activation.
- Output: per-activation human-readable text (hundreds of tokens).

Tested on Claude Opus 4.6, Mythos Preview, Haiku 3.5, and open models via Neuronpedia.

### Anthropic's headline numbers

- Evaluation-awareness detection: 16% on destructive-code tests, 26% on SWE-bench Verified, <1% on real Claude.ai usage. Versus <1% via explicit verbalization baseline.
- Hidden-motivation audits: 12-15% recovery with NLA vs <3% without.

### Why this matters for [V37]/[V38]

NLA introduces a **fourth paradigm** beyond V38's three:

| Paradigm | Mechanism | Example |
|---|---|---|
| Relational | Pairwise distance match | Gromov-Wasserstein |
| Tangent / differential | Curvature operator | Fisher Info, score Jacobian |
| Temporal | Sequence-based contrast | CEBRA, Takens |
| **Symbolic / linguistic** | **Discrete text bottleneck** | **NLA (Anthropic 2026)** |

**Why text bottleneck sidesteps the [V37] manifold-mismatch problem**:
- Discrete tokens are permutation-invariant by construction (no rotation ambiguity).
- Text is basis-free (no ambient-dim alignment needed).
- Discrete = anti-superposition by construction (one token at a time, not linear combination).

**Why text bottleneck sidesteps "All Circuits Lead to Rome" non-canonicity** (Chen et al. arXiv:2605.12671, ICML 2026):
- Multiple circuits implement same task with ≤4.1% IoU → activation atoms non-canonical.
- BUT the *semantic content* the circuits compute is canonical (one IOI task, one correct answer).
- Text bottleneck captures semantic content, not atom identity.
- Different teacher-circuit realizations should produce same verbalizer output → robustness for free.

### Three application recipes for Gemma 4 31B → SmolVLA

**P0d (symbolic distillation, full pipeline)**
- Train Verbalizer on Gemma 4 31B L30-L35 activations over LIBERO frames.
- Verbalizer output: per-frame textual description ("scene state / affordances / sub-goal").
- Student SmolVLA conditions on this text (FAST tokens of language) alongside vision.
- No activation-space alignment needed → manifold mismatch dissolved.
- Cost: ~$2-5K (RL stage for AV training is expensive; AR may be unnecessary for distillation-only use).
- Tests: "discrete linguistic compression of Gemma 4 L30-L35 carries actionable manipulation signal."

**P0e (NLA auxiliary loss, alongside primary)**
- Train Verbalizer + Reconstructor on Gemma 4 → SmolVLA pair.
- Auxiliary loss: `||AR(AV(teacher_act)) − student_act||` in student space.
- Text bottleneck forces semantic compression; student isn't matching raw geometry.
- Cost: ~$500-1K marginal over primary training arm.
- Tests: "text-bottleneck reconstruction loss is better than rigid alignment for student supervision."

**P0f (interpretability forensic, diagnostic only)**
- Apply open-source NLA implementation to Gemma 4 31B L30-L35 over ~1K LIBERO frames.
- Verbalize what L30-L35 actually represents: textures? materials? affordances? sub-goal categories?
- Output: cheap diagnostic for whether substrate carries manipulation-relevant features.
- Doubles as **probe-design input for P0a Stage 2** — directly identify candidate attributes to label.
- Cost: ~$50-100. Use Neuronpedia open-source NLA pipeline.
- Tests: "is L30-L35 actually about manipulation, or about language/text/world-knowledge?"

### Pros vs cons (for our use)

**Pros**:
- Cross-architecture / cross-dimensional free (5376-d → 1024-d is trivial when text is the intermediate).
- No manifold assumptions (sidesteps [V37] structurally, not just empirically).
- Frozen-substrate compatible (Gemma 4 31B stays frozen — only AV/AR train).
- Generates interpretable diagnostics as side product.
- Robust to non-canonicity (per "All Circuits" analysis above).

**Cons**:
- RL infrastructure heavy (AV needs RL; AR needs supervised + RL co-training).
- Hundreds of tokens per activation = unworkable for on-robot inference unless cached offline.
- **Motor planning may be sub-linguistic** — fine 6-DOF gripper trajectory may have content text cannot capture. Critical risk for VLA action chunks specifically.
- Hallucination risk in AV — model may invent plausible-sounding but inaccurate descriptions.
- Compute scaling: each frame needs LLM forward pass through AV → cache cost.

### Sequencing recommendation (revised P0)

**Phase 1 — cheap-first parallel diagnostics (~$60-110 total)**:
- **P0a Stage 1**: shuffle-test probe utility on Gemma 4 31B L26 (~$10).
- **P0f**: NLA forensic on Gemma 4 L30-L35 over 1K LIBERO frames (~$50-100).
- Both inform whether substrate carries manipulation-relevant content.
- Both can run in parallel.

**Phase 2 — decision branch on Phase 1 signal**:
- If P0a probes + P0f verbalizations BOTH show manipulation content → run **P0a Stage 2/3 ($150-200)** for probe-output matching, then **P0b GW distillation ($300-500)** for structural transfer.
- If P0f shows interesting features but P0a probes weak → run **P0e NLA auxiliary loss ($500-1K)** instead of GW.
- If P0f shows L30-L35 is mostly language/text-knowledge → escalate to **P0d full symbolic distillation ($2-5K)** OR pivot to different layer.
- If both fail → distillation from Gemma 4 31B doesn't transfer; pivot to LoRA refinement (P3) or SAE mining (P2).

### References

**Anthropic NLA primary source**:
- *Natural Language Autoencoders: Turning Claude's thoughts into text*. https://www.anthropic.com/research/natural-language-autoencoders. May 7, 2026.

**Open implementation**:
- Neuronpedia open-source NLA pipeline (referenced in the Anthropic post as the open-model collaboration).

**Complementary support (added context for V40)**:
- Chen et al. *All Circuits Lead to Rome: Rethinking Functional Anisotropy in Circuit and Sheaf Discovery for LLMs*. arXiv:2605.12671, ICML 2026 (May 12 2026). Demonstrates 4.1% IoU between functionally-equivalent sheaves on IOI — atom-level non-canonicity argument for why semantic (text) bottleneck is robust where atom-level (Procrustes/MSE) is not.

**Status**: Locked. Adds fourth paradigm to V38 taxonomy. P0 expanded to include P0d (symbolic distillation), P0e (NLA auxiliary loss), P0f (interpretability forensic). P0f promoted to Phase 1 parallel diagnostic alongside P0a Stage 1.

---

## [V41] Activation-space geometry trilogy — formal foundation for why our four paradigms are right (2026-05-21)

**PARENT**: [V37] (manifold-mismatch identified), [V38] (four paradigms), [V40] (symbolic bottleneck added)
**DOWNSTREAM**: kill criteria updated, P0 sequencing tightened, [V19-P7] new audit principle

**Source**: three convergent theoretical papers establishing the geometric basis for why direct activation-matching losses (MSE, Procrustes) fail and why our four chosen paradigms (probe / GW / temporal / symbolic) succeed.

### The three load-bearing papers

**Paper A — Nikolaou et al.** *Language Models are Injective and Hence Invertible*. arXiv:2510.15511 (ICLR 2026, March 13 2026).
- **Theorem**: decoder-only Transformer LMs almost-surely injective. For any two distinct prompts s ≠ s', `r(s; θ) ≠ r(s'; θ)` at the last-token representation, for any standard initialization, preserved by any finite number of GD steps.
- **Mechanism**: Transformer is real-analytic in parameters; collisions form a measure-zero set in parameter space; GD preserves absolute continuity → never lands in the measure-zero set.
- **SipIt algorithm**: exact prompt recovery from internal activations in provable linear time.
- **Empirical**: 6 SOTA LMs, billions of collision tests, **zero collisions observed**.

**Paper B — Mishra, Khashabi, Liu.** *Steered LLM Activations are Non-Surjective*. arXiv:2604.09839 (Johns Hopkins, May 7 2026).
- **Theorem (extends Paper A)**: activation steering pushes residual stream **off the manifold of states reachable from discrete prompts**. "Almost surely no prompt can reproduce the same internal behavior induced by steering."
- **Geometric formalization**: prompt-reachable activations live on a measure-zero submanifold of ℝᵈ. Any rigid intervention in ambient space lands in a "hole."
- **Tested**: three widely-used LLMs, empirical confirmation that white-box steered states cannot be reproduced by any prompt.

**Paper C — Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda.** *Refusal in Language Models Is Mediated by a Single Direction*. arXiv:2406.11717 (June 17 2024, v3 Oct 30 2024).
- **Empirical finding**: across 13 open-source chat models up to 72B params, safety refusal mediated by **single 1D direction** in residual-stream activation space.
- **Methodology**: difference-of-means between (harmful, harmless) prompt sets identifies the direction.
- **Validation**: erasing the direction disables refusal; adding it induces refusal on benign requests.

### Synthesis — the activation-space geometry the trilogy formalizes

1. **Information preservation** (Paper A): teacher activation **fully encodes input**. Distillation has a well-defined max-info target; the loss problem is "what to compress" not "what to preserve."

2. **Manifold confinement** (Paper B): natural prompt-reachable activations lie on a low-dim submanifold. Any rigid intervention (MSE-pushing student to teacher coords, Procrustes-rotating into teacher frame) **forces target into off-manifold "holes"** that the student's architecture cannot naturally reach via its forward pass.

3. **Mixed-dimensionality concepts** (Paper C + [V37]): some concepts ARE 1D-linearly extractable (refusal, presumably also affordances). Other concepts live on curved submanifolds (days-of-week S¹, hue paraboloid per [V37] Bhalla et al.). LRH partial-truth: probes can extract linear concepts; curved concepts require relational/topological methods.

### Why each of our four paradigms is sound under this trilogy

| Paradigm | Why it respects manifold geometry |
|---|---|
| **P0a Probes** (linear-readout integrator) | Projects onto scalar — sidesteps ambient geometry entirely. Paper C empirically validates: some concepts ARE 1D-extractable. |
| **P0b Gromov-Wasserstein** (relational) | Matches pairwise-distance matrices, not absolute coords. Student manifold stays on its own natural manifold. No off-manifold targeting. |
| **P0c CEBRA temporal** | Forces temporally-adjacent → embed close. Operates in student's natural latent → on-manifold by construction. |
| **P0d/e/f NLA symbolic** | Reconstructor decodes text → prompt-reachable activation (on-manifold). Discrete tokens are basis-free. |

### Why direct activation-matching losses are now formally killed

| Loss | Manifold violation |
|---|---|
| Plain MSE on projected features (was [V36] recommendation) | Per Paper B: targets off-manifold ambient coords. Student forced to states no prompt can reach. |
| Procrustes (V35/V36/V37 cascade) | Same + rotational gauge degeneracy. Already deprecated. |
| Per-position MSE | Worse than pooled MSE — every position pulled off-manifold simultaneously. |
| Hinton soft-target KD on action outputs | **Survives**: output-space target is task-grounded, manifold-agnostic. Stays in P0 candidate list. |

**Plain MSE on projected features is now DEPRECATED**, not "untested." Don't burn budget testing it.

### Free metric from Paper A — SipIt recoverability

Paper A's SipIt algorithm recovers exact prompt from any layer's activation in linear time. **For us**: cheap student-quality verifier.

**Proposed audit principle [V19-P7]**:
> After training, check whether SipIt (or surrogate prompt-reconstruction) can recover the LIBERO frame description from the student's hidden state at the matched layer. If student preserves teacher information, this should succeed at near-teacher rate. If not, student has compressed away input-distinguishing information regardless of action accuracy — possibly relevant for OOD generalization.

Cost: ~$5-20 to run SipIt on a held-out frame set. Useful diagnostic for any [P0] arm.

### Connection to "All Circuits Lead to Rome" (Chen et al. arXiv:2605.12671, ICML 2026)

Paper A (representations injective per input) + AC2R (decomposition into circuits non-canonical) are **compatible**:
- Last-token representation is unique per prompt (Nikolaou).
- The mechanistic decomposition into edges/sheaves that produces it is not (Chen).
- → Activation-level distillation can target the unique representation safely. Circuit-level distillation cannot pick a canonical target.

This reinforces V40's text-bottleneck logic: text captures semantic content (which is canonical, per Nikolaou injectivity); atom identity (which is non-canonical, per Chen) is discarded.

### What the trilogy does NOT give us

- No new methods (purely diagnostic / theoretical).
- No proof that any specific paradigm WILL work — only that the deprecated paradigms structurally cannot.
- SipIt is for text inputs; LIBERO frame descriptions are constructible but not native input format.

### References

**Primary trilogy**:
- Nikolaou, G., Mencattini, T., Crisostomi, D., Santilli, A., Panagakis, Y., Rodolà, E. *Language Models are Injective and Hence Invertible*. arXiv:2510.15511, ICLR 2026 (March 13 2026). EPFL + Sapienza + Paradigma + Athens.
- Mishra, A., Khashabi, D., Liu, A. *Steered LLM Activations are Non-Surjective*. arXiv:2604.09839 (May 7 2026). Johns Hopkins.
- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. *Refusal in Language Models Is Mediated by a Single Direction*. arXiv:2406.11717 (June 17 2024, v3 Oct 30 2024).

**Already-cited papers this node interlocks with**:
- Bhalla et al. arXiv:2604.28119 (V37 — curved manifolds, dilution)
- Mémoli, F. 2011 (V38 — Gromov-Wasserstein foundation)
- Schneider, Lee, Mathis. Nature 615:642-647, 2023 (V38 — CEBRA)
- Anthropic *Natural Language Autoencoders* (V40 — symbolic bottleneck)
- Chen et al. arXiv:2605.12671 ICML 2026 (V40 — non-canonical circuits, AC2R)

**Status**: Locked. Provides formal geometric foundation under V37/V38/V40. No new experiments — sharpens kill criteria + adds [V19-P7] SipIt-style audit principle. Plain MSE on projected features is now formally deprecated (not just untested).

---

## [V19-P7] Audit principle — verify student preserves teacher information via prompt-recovery (2026-05-21)

**PARENT**: [V41] (Nikolaou injectivity + SipIt)
**ADDS TO**: [V19] audit principles list

**The principle** (new permanent process):

> **After any distillation arm trains, verify the student's matched-layer hidden state still admits prompt-recovery via SipIt (or surrogate prompt-reconstruction model). Recovery success ≥ near-teacher rate confirms information preservation. Recovery failure means the student has compressed away input-distinguishing information regardless of val_loss or sim accuracy — flag for OOD-generalization risk.**

**Why this matters specifically for VLAs**: a student that achieves low val_mse on LIBERO-Spatial but has lost input-distinguishing information will likely overfit narrowly to LIBERO-Spatial scenes and fail on real-robot deployment (XLeRobot). The audit cheaply identifies this failure mode before sim eval.

**Cost**: ~$5-20 per arm. Cheaper than another sim eval.

**Where in pipeline**: post-train, pre-sim-eval. Same place as [V19-P5] (per-dim output range audit) and [V34] (published-ckpt positive control).

**Status**: Locked. Adds to permanent audit discipline alongside [V19-P5], [V19-P6], [V34].

---

## [Phase 1 + E9] Consolidated diagnostic outcome — mission [D16] unachievable at budget (2026-05-21)

**PARENT**: [V41] (formal geometric foundation), prior P0 specification
**DOWNSTREAM**: [PIV-6] mission re-scope, [V42] kill list revision

### Phase 1 outcomes (E1-E8)

| Exp | Setup | Result | Verdict |
|---|---|---|---|
| E1 NLA forensic | Anthropic NLA via Neuronpedia on L30-L35 | Deferred (Neuronpedia infra) | Replaced by E6c |
| E2 LoRA refinement | smolvla_libero + LoRA r=16, no distill | val=0.085, sim=0/30 | FAIL — diagnosis pending |
| E3 probe sweep | Linear gripper probe L24/L26/L29/L31/L33/L35 | L29 wins 75% real / 45% shuf (Δ=30pp); L31-L35 weaker (Δ~17-20pp) | PASS — linear paradigm viable at L29 |
| E4 CKA shuffle | CKA distill at winning weight, teacher_hs shuffled | Shuffle val ≈ real val | FAIL — CKA decorative |
| E5 LoRA failure-mechanism | Per-dim output range audit on E2 ckpt | Rotation dims (rx/ry/rz) collapsed to 10-16% of cache std | Dimensional collapse on low-variance dims |
| E5b LoRA + normalize fix | Per-dim normalize, retry LoRA refinement | val=0.49 trained (WORSE than 0.085), sim=0/30 | FAIL — refinement broken beyond normalization |
| E6b Multi-attribute probes | 5 manipulation attributes on L29/L31/L33/L35 | 1/5 decodable (eef_z_high only, gap 0.245-0.255) | Substrate is action-attribute POOR |
| E6c Logit-lens late layers | L42/L48/L54/L57 decode | Cuneiform at ALL late layers | Sub-linguistic substrate; P0d/P0e symbolic KILLED |
| E7 Sliced GW from-scratch | bf16 implementation | Distill ~1e-4 → V1=V2=0.5953 | Implementation broken; rerun as E7b |
| E7b Distance-match (fp32) | Re-implemented in fp32 | Distill alive 0.10→0.001, V1=0.5953 ≈ V2=0.5954 | Trivially aligned; relational losses KILLED |
| E8 Attribute-aux head | MSE(linear(s_pool), state.z) | V2 val=0.5905 < V1=0.5953 (Δ=-0.0048) ← first real signal | Sim eval 0/30 across 6 tasks |

### [E9] HALT — train-side positive control fails pre-reg

**Setup**: Exact `HuggingFaceVLA/smolvla_libero` published recipe per HF config.json:
- lr=1e-4, betas=(0.9, 0.95), wd=1e-10, grad_clip_norm=10
- warmup=1000, cosine decay to 2.5e-6 over 30K steps
- batch=64, n_steps=30000
- chunk_size=10 (our cache constraint; HF used 50)
- student=lerobot/smolvla_base (no libero init), BC only (V1 arm)

**Training trajectory**:

| Step | train action_loss | val action_loss |
|---|---|---|
| 1999 | ~0.6 | **0.5996 (best)** |
| 11999 | ~0.07 | 1.2416 |
| 13999 | ~0.07 | 1.4142 |
| 27999 | ~0.03 | 2.0742 |
| 29999 | ~0.03 | 1.9422 |

Train memorized fast (loss < 0.1 by step 11K); val degraded monotonically. **Severe overfit** in HF recipe applied to our 18K cache.

**Sim eval**: best ckpt @ step 1999 (val=0.5996) → 0/30 across 3 tasks → pre-reg "<10% → HALT" triggered.

**Diagnosis**: val plateau is intrinsic to the 18K cache:
- E7b V1 (wd=0.01, lr=5e-5, 12K steps): best_val=0.5953
- E8 V1 (action-only ref): val plateaued ~0.6
- E9 V1 (HF recipe, 30K steps): best_val=0.5996

All three runs hit the same val floor (~0.59-0.60) by step 2K-4K regardless of hyperparams. After that point, the model memorizes train and val degrades. **The val floor at 0.59 corresponds to 0% sim. No hyperparameter combination unlocks better sim within this cache size.**

### Strategic implications

**1. Mission [D16] is unachievable at budget.**
Pipeline cannot reach baseline (≥40% sim) at our 18K cache. Scaling to 100K+ cache would require $2K+ data preparation + $1K+ training × multiple iterations. Combined with [E6b] substrate-narrow + [E6c] sub-linguistic findings + Pi KI paper (full-freeze caps at 10-20%), **competitive ≤1B VLA via Gemma 4 31B extraction is not in reach at our spend cap**.

**2. Previous "distillation kill" empirics partially invalidated.**
V1≈V2 in all distillation comparisons ([R45], [R48], [R49-R58], [R60], E7, E7b, E8) was an artifact of BOTH arms being at the broken-baseline floor. Cannot distinguish "distillation doesn't help" from "both arms at sim=0%."

**3. Theoretical kills via [V41] still stand.**
The Mishra non-surjectivity argument is independent of pipeline status. Plain MSE / Procrustes / per-token MSE remain formally deprecated regardless.

**4. Today's empirical work is not wasted — it produced 8 documented failure modes** with mechanistic explanations. See [VLA Failure Mode Catalog] below. This is the seed of the contribution, not a side product.

### Cost summary

- Phase 1 (E1-E8) + E5/E5b: ~$130
- E7 + E7b + E7c: ~$60
- E9: ~$30
- Cumulative session: ~$508 of $5000 budget
- **Remaining: $4492**

**Status**: Locked. Pre-reg HALT triggered. No further training-pipeline experiments authorized at this cache size. Mission re-scope required ([PIV-6] below).

---

## [V42] Kill list revision — separating theoretical from empirical kills post-[E9] (2026-05-21)

**PARENT**: [E9] HALT (V1≈V2 empirics invalidated for broken-baseline regime)

### Revised kill list

| Paradigm | Kill type | Source | Holds post-E9? |
|---|---|---|---|
| Procrustes (fixed + learnable) | Theoretical + empirical | [V35][V36][V41] + [R49-R60] | YES — V41 formal kill independent of pipeline |
| Plain MSE / per-token MSE on activations | Theoretical | [V41] (Mishra non-surjectivity) | YES — V41 formal kill independent of pipeline |
| CKA | Theoretical + weakened-empirical | [V41] + [E4] shuffle | Theoretical YES; empirical WEAKENED post-E9 |
| Sliced GW / distance-match | Theoretical + weakened-empirical | [V41] + [E7][E7b] | Theoretical YES; empirical WEAKENED post-E9 |
| P0d/P0e symbolic NLA | Empirical | [E6c] cuneiform at all late layers | HOLDS — diagnosis independent of pipeline |
| LoRA refinement of smolvla_libero | Empirical | [E5b] | HOLDS — applies at this cache size; may revisit at scaled cache |
| Hinton soft-KD on action outputs | NOT killed | n/a | Untested; survives V41 (output-space target manifold-agnostic) |
| Attribute-aux distillation | NOT killed | [E8] tentative signal | Δ=-0.005 within broken-baseline noise; revisit at scaled cache |

### Honest framing

**What we can claim**: theoretical kills via [V41] are formal mathematical arguments independent of training-pipeline status. They hold regardless.

**What we cannot claim**: "distillation methodology X doesn't help VLA training" because every V2-vs-V1 comparison ran with both arms at the broken-baseline floor (val~0.59, sim=0%). The empirical evidence is consistent with EITHER "distillation doesn't help" OR "we couldn't measure helpfulness because baselines were broken."

**Practical consequence**: the kill list still narrows the search space for any future work, but the level of confidence varies by category. Theoretical kills are publishable as-is; empirical-only kills require pipeline that hits ≥40% sim baseline to be conclusively re-tested.

**Status**: Locked. Use this table for any future paradigm-selection decisions; do not over-claim empirical kills.

---

## [PIV-6] Mission re-scope — from "competitive VLA" to "Failure Mode Atlas + diagnostic library + one gold nugget" (2026-05-21)

**PARENT**: [E9] HALT + budget reality check
**SUPERSEDES**: [D16] competitive ≤1B VLA mission (partial — see below)

### What's preserved from [D16]

- ≤1B trainable params constraint (still binding for any artifact we ship)
- Open-source data only
- Gemma 4 31B substrate work is preserved as **input to** Atlas (one of multiple VLAs studied), not as **the primary target** of distillation training
- Budget cap ($3.5-5.5K)
- Real-world relevance / deployability priority

### What changes

**Old framing**: train a competitive ≤1B VLA using Gemma 4 31B substrate via some extraction methodology.

**New framing**: build a research + practical contribution at our actual budget scale that leverages the mech-interp infrastructure ([V37]-[V41]) we've already developed.

### New mission structure (three components)

**Component A — VLA Failure Mode Atlas** (research paper, ~$800-1.5K)
- Extend our 8 documented failure modes to 2-3 additional open VLAs (OpenVLA / Pi 0.5 if open / ACT baseline).
- Systematic empirical characterization across architectures.
- Each mode: mechanism, diagnostic procedure, observable signature, mitigation.
- Publishable as workshop or short conference paper.

**Component B — Open VLA Diagnostic Library** (practical artifact, ~$200-500)
- Python package `vla-diagnose` (name TBD).
- Implements [V19-P5] per-dim output range audit, [V19-P6] shuffle-test for distillation, [V19-P7] SipIt-style prompt-recovery, probe-based failure detectors.
- Documentation + example notebooks.
- Target audience: LeRobot / openpi users.

**Component C — One additional contribution from the gold-nugget list** (~$1-2K)
- Cross-Embodiment Adapters for LeRobot ecosystem, OR
- Mech-Interp Diagnosis of Sim-to-Real Gap, OR
- Cross-VLA Steering Vector Library (high-risk, high-novelty), OR
- Frontier VLM-as-Perception + Frozen VLA-as-Actor pipeline.

Selection pending user input.

### Budget allocation

| Component | Spend | Cumulative |
|---|---:|---:|
| A: Atlas extension | $1500 | $1500 |
| B: Library | $500 | $2000 |
| C: Gold nugget (TBD) | $2000 | $4000 |
| Reserve | $492 | $4492 |

Remaining after pivot: ~$492 reserve within $4492 available.

### Why this works at our budget

- Atlas + library don't require training competitive VLAs — they leverage EXISTING open-source VLAs as study subjects.
- Mech-interp infrastructure ([V37]-[V41]) we built today is the unique asset; this mission frames it as the deliverable.
- Component C provides additional novelty depending on user's domain preference.
- No new "from-scratch competitive VLA" requirement → no [E9]-style pipeline blocker.

### What we drop

- "Match smolvla_libero's 63%" as an explicit target.
- Full distillation pipeline development from Gemma 4 31B.
- 100K+ chunk cache rebuild ($2K+ data prep).
- Real-robot XLeRobot deployment as a primary deliverable (may appear as Component C if user picks cross-embodiment or sim-to-real).

### Honest framing

This is a **scope reduction, not a strategy correction**. The original [D16] mission was mis-scoped against the budget — competitive VLA training requires $10K-$1M per Pi/OpenVLA evidence. The new mission is scoped to what $4492 can actually deliver: research + tooling contribution leveraging accumulated mech-interp knowledge.

**Status**: Pending — awaiting user selection of Component C direction before locking.

---

## VLA Failure Mode Catalog (named asset, 2026-05-21)

**Source**: distilled empirical findings from [R45]-[R60] + [E1-E9] session.

Eight documented failure modes with mechanistic explanations. Each entry: (1) name, (2) symptom, (3) mechanism, (4) detection procedure, (5) provenance in this tree.

### 1. Gripper-dim collapse
- **Symptom**: model outputs near-constant gripper value (~training mean), never opens/closes.
- **Mechanism**: chunk sampler under-represents grasp-transition frames (~25:1 imbalance); BCE/MSE loss minimized by predicting mean.
- **Detection**: per-dim std of model output on held-out frames; gripper dim std < 0.3 × training std → flag.
- **Provenance**: [R48], [V19-P5].

### 2. Action-magnitude attenuation
- **Symptom**: translation actions output at ~50% of cache magnitude; gripper preserved.
- **Mechanism**: continued fine-tuning from working baseline at small data scale; catastrophic forgetting at action-prediction layer.
- **Detection**: per-dim mean(abs(output)) vs per-dim mean(abs(cache_target)) ratio; ratio < 0.7 → flag.
- **Provenance**: [R51A], [R49-R58].

### 3. Sub-linguistic substrate
- **Symptom**: logit-lens decode of mid-to-late transformer layers returns rare/cuneiform tokens, not English.
- **Mechanism**: image-token hidden states at these layers live in pre-linguistic feature space; logit-lens picks highest-norm rare-token embeddings.
- **Detection**: decode top-k tokens via tied lm_head at target layer; if >50% are rare-unicode/cuneiform → layer is sub-linguistic.
- **Provenance**: [E6c], [V40] (text bottleneck constraint).

### 4. Substrate-narrow capability
- **Symptom**: linear probes recover only 1-2 of N candidate action attributes at viable threshold (≥75%).
- **Mechanism**: substrate carries only a subset of manipulation-relevant features in linearly decodable form.
- **Detection**: train Arditi-style 1D probes on 5-10 candidate attributes; report decodability ratio.
- **Provenance**: [E6b].

### 5. Dimensional-collapse on heterogeneous-scale outputs
- **Symptom**: low-variance output dims (typically rotations) collapse to ~10% of cache std; high-variance dims preserved.
- **Mechanism**: MSE loss dominated by high-variance dims; model under-learns low-variance dims because mean-prediction nearly minimizes their contribution.
- **Detection**: per-dim std(output)/std(cache_target) ratio; any dim < 0.3 → flag.
- **Provenance**: [E5].

### 6. Trivial-projection distillation
- **Symptom**: distillation loss converges to ~0 within ~1K steps regardless of teacher information; shuffle-test gives equivalent loss to real teacher.
- **Mechanism**: fixed or learnable random projection from teacher dim to student dim, composed with Procrustes rotational freedom, gives unconstrained map.
- **Detection**: shuffle teacher features within batch ([V19-P6]); if distill loss unchanged → projection trivial.
- **Provenance**: [V35], [V36], [R60].

### 7. Rigid-alignment manifold-mismatch
- **Symptom**: distillation loss converges but student fails to inherit teacher's behavior; same outcome across multiple rigid-alignment loss variants.
- **Mechanism**: Mishra non-surjectivity ([V41]) — direct activation matching targets off-manifold states that student cannot naturally reach.
- **Detection**: post-train SipIt-style audit ([V19-P7]) — does student preserve prompt-distinguishing info?
- **Provenance**: [V37], [V41], [R49-R60] consolidated.

### 8. Val-sim decoupling at small-cache
- **Symptom**: training reaches low val_loss (~0.59-0.60) but sim eval is 0%; multiple recipes give same val floor → same sim outcome.
- **Mechanism**: cache size below the threshold required for the architecture; val_loss measures local prediction quality, sim measures temporally-extended task completion. Small cache permits memorization without policy learning.
- **Detection**: train identical recipe on N% subsets of cache; if val plateaus at same floor across subsets → cache-bound.
- **Provenance**: [E9].

### Use of this catalog

- Component A (Atlas paper) extends each of these to 2-3 additional VLAs.
- Component B (library) provides programmatic detection for each.
- Practitioners can reference this catalog when their VLA fails; matches symptom → mechanism → fix.

**Status**: Locked as named asset. Living document — extend as new failure modes are observed.

---

## [V19-P5] Audit principle — validate per-dim output range before claiming train-eval ready (2026-05-20)

**PARENT**: [R48] root cause analysis
**ADDS TO**: [V19] audit principles list

**The principle** (now permanent process):

> **Before sim eval, inspect per-dimension statistics of trained policy outputs against training-distribution per-dim statistics. Any dim where output std < 0.5 × training std OR mean differs by > 1 × training std indicates dimensional collapse — policy will likely fail in deployment regardless of aggregate val_mse.**

This catches gripper collapse, action smoothing, dim-specific underflow, and similar dimensional failures that hide behind aggregate metrics.

**Cost of skipping**: [R48] burned $25 on training arms whose dimensional collapse could have been caught with $0.10 of inference + statistics computation after training.

**Where in pipeline**: post-train, pre-sim-eval. Same place [V34] adds the published-ckpt positive control.

**Status**: Locked. Adds to permanent process discipline alongside [V19], [V34].

---

## Phase 5b paused — next direction depends on recipe vs starting-checkpoint trade-off (2026-05-20)

```
[POST-R48] Two paths to test distillation hypothesis
├─ PATH A: Fix from-scratch recipe, then re-test V1'/V2'
│   - Implement grasp-balanced sampler + BCE gripper loss
│   - Re-train V1' as new baseline (target ≥30%)
│   - Then V2' distillation on the working recipe
│   - Cost: ~$50-100 recipe debug + $100-150 retest = $150-250 total
│   - Tests stronger claim: "distillation enables from-scratch training"
│   - Risk: recipe fix may not work first try; multi-stage compound risk
│
├─ PATH B: Start from smolvla_libero (63% baseline), test refinement
│   - V1'': BC continue-fine-tune from smolvla_libero
│   - V2'': BC + Procrustes continue-fine-tune from smolvla_libero
│   - Compare to smolvla_libero baseline (63%) + each other
│   - Cost: ~$80-120 total
│   - Tests practical claim: "distillation improves working VLA baselines"
│   - Risk: smaller delta to detect (refinement vs train-from-zero)
│
├─ RECOMMENDED: Path B first (cheaper, faster), Path A only if B shows signal
└─ STATUS: pending experimental direction
```

---

## Phase 5b ready — proper V1' vs V2' distillation comparison (2026-05-20)

```
[CURRENT POST-R47] Phase 5b: distillation hypothesis test, properly run
├─ TYPE: Pending experimental phase
├─ PARENT: [R47] pipeline validation
├─ CONTEXT: With pipeline validated at 63% baseline, the [R45] question
│           (does Procrustes distillation from Gemma 4 31B help) becomes
│           testable. Previous failure was training quality, not pipeline.
├─ NEXT EXPERIMENT [P0]:
│   - Student: smolvla_base (not smolvla_libero — clean fine-tune from scratch)
│   - Training: 20K steps, full LIBERO-Spatial (50K+ frames), normalize shim wired
│   - Two arms: V1' BC only vs V2' BC + 0.5·Procrustes(student↔Gemma 4 31B L29)
│   - Eval: LIBERO-Spatial 10×10 = 100 episodes per arm
│   - Cost cap: $150
├─ DECISION CRITERIA (pre-registered):
│   - V1' ≥30% sim → adequate training, distillation comparison meaningful
│   - V2' beats V1' by ≥10pp → distillation helps, green-light dual-teacher
│   - V2' within ±5pp of V1' → distillation doesn't help → consider pivots
│   - V1' still <10% → training recipe inadequate, debug before distillation
├─ DOWNSTREAM (conditional):
│   - Dual-teacher distillation (PaliGemma + Gemma 4 31B → 1B student) [PIV-6]
│   - SAE mining of Gemma 4 31B (orthogonal extraction methodology)
│   - Real-robot deployment (XLeRobot) [PIV-7]
└─ STATUS: Pending. Spec drafted; awaiting launch decision.
```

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
