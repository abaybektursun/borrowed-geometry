# Two-stage program (2026-08-12): stage 1 = validated toolkit, stage 2 = real training

USER FRAMING: stage 1 = all brainstormed ideas; aggregate; stage 2 = train real models
(robotics, sim gyms, playground, problems with any kind of advantage).

REFRAME: stage 1 is the FILTER. Every stage-1 addition below is chosen because a stage-2
design decision depends on its answer.

USER CORRECTION (2026-08-12, binding): the filter framing must not SHRINK stage 1.
Stage 1 stays maximally curious — we ADD decision-value experiments, we never remove
curiosity experiments for "unlikely to pay" (HUMBOLDT §12 clause generalizes: arms are
cut only by named pivots, never by expected-value pruning). The graduation rule gates
STAGE-2 ENTRY only; it does NOT gate stage-1 execution. A stage-1 experiment that
graduates nothing but surprises us has done its job.

## Stage-1 CURIOSITY WING (restored from the original 27-idea brainstorm; several had
## fallen out of files 01-07 because they serve no stage-2 decision — that is not a
## reason to drop them, per the correction above)
  C1. Core-resonant text: optimize a prompt to maximally excite the core; look at it.
  C2. The heartbeat: core-energy autocorrelation at long lags, periodicity hunting
      (B2's spectral statistic was dead — redo with detrending).
  C3. Sonification: map per-layer core energy to audio over a document; listen.
  C4. Ontogeny movie: core crystallization over Pythia/OLMo public checkpoints
      (doubles as skeleton-curriculum instrument, but run it for the movie).
  C5. Ecology / evict-the-core: pretrain a small twin with core directions frozen at
      random values — does a replacement core grow elsewhere? (convention vs necessity)
  C6. Two tenants: two sequential core-licensed fine-tunes — collide or coexist?
  C7. Distillation inheritance: does a student distilled ONLY from outputs grow its
      own core in the same coordinates? (function-carries-core test)
  C8. Scrambled-position pretrain: no positional structure in data -> does a core
      form at all?
  C9. Cross-model core phylogenetics beyond gemma: the full HF family-tree scan run
      for the tree's own sake, not just the audit product.
  C10. Attention puppetry: nudge core activations, fingerprint attention-map changes
      vs content changes (the address-vs-content dissociation, done live).

## Stage-1 additions (beyond files 01-07)

S1-A IDENTITY SCOPING (all ~free, run FIRST)
  - core coords vs outlier-dims list comparison (scopes every result's novelty)
  - cross-layer core agreement (feasibility of global rebasing + one-bank-per-model)
  - CENSUS: does the core exist in Llama/Qwen/Mistral bases? Uses public FT zoos for
    consensus Grams (constraint: base needs a large public fine-tune zoo). Kills or
    licenses every stage-2 non-Gemma plan.
  - SCALE: 2B vs 7B vs 27B Gemma-family census. Stage 2 trains bigger models.
  - VLA ECOSYSTEM: OpenVLA (Llama-based), Octo, smolVLA — do robot FTs across the
    ecosystem show (a) core avoidance, (b) the image-into-core reorganization (F8)?
    De-risks the robotics flagship directly.

S1-B FAILURE ENVELOPE ("what breaks the core") — currently MISSING entirely
  Find the conditions under which the core moves/dies: long SGD, Muon, extreme LR,
  quantization-aware training, RLHF-style noisy gradients. Stage 2 leans on core
  stability as an invariant; we must know its edges BEFORE building on it.
  (House rule: name the observation that kills the assumption, in advance.)

S1-C OPTIMIZER-REGIME PROBE: RL and imitation gradients
  All evidence is supervised-FT. Stage 2 robotics = imitation (flow-matching/diffusion
  heads) + possibly RL. One small run each, measuring core motion + highway
  concentration. If RL writes differently, half the toolkit needs re-dosing.

S1-D METHOD STANDARDS applied to every invention test (upgrade, not new experiments)
  - dose CURVES, never single points (REFEREE lesson: inverted-U)
  - matched-incumbent baseline mandatory: LoRA for restriction ideas, replay-data for
    the anchor, TIES for merging, GaLore for frozen-GaLore, EWC for continual — at
    MATCHED budget. "Works" is not the bar; "beats incumbent or is 10x cheaper" is.
  - power floor stated per test (N2-power clause)
  - failure observation named pre-freeze (signals-that-cannot-fail rule)

S1-E INTERACTION MATRIX for the composable stacks
  Serving stack: quantization codebook x highway delta x burned context (pairwise, then
  triple). Training stack: anchor x highway restriction x let-it-breathe dose.
  Compositions are stage 2's actual weapons; pairwise interaction tests are cheap in
  stage 1 and catastrophic to discover late in stage 2.

S1-F THE BRIDGE PILOT (stage 2 in miniature, ~1/100 cost)
  One LIBERO task, pi05-lerobot or pi0 re-shell: fine-tune with retention stack vs
  naive vs available-data replay. Dual readout: task success + VLM battery retention.
  This is the cheapest possible test of stage 2's flagship hypothesis; if the stack
  does nothing here, redesign before spending real compute.

S1-G AGGREGATION ARTIFACT (how "aggregate all the results" happens mechanically)
  Extend the HUMBOLDT atlas schema to an INTERVENTION ATLAS: every stage-1 test emits
  uniform rows (invention, dose, effect vs matched control, CI, cost, failure-envelope
  notes, composes-with list). Stage-2 selection then runs on a table, not on memory.
  GRADUATION RULE (frozen now): an invention enters stage 2 iff
    (1) effect >= pre-registered margin vs matched incumbent at matched budget, AND
    (2) failure envelope mapped (we know what breaks it), AND
    (3) no negative interaction with the stack it must join.

## Stage-2 design

MISSION SENTENCE: use the validated conserved-structure toolkit to train models that
keep what they know while learning what they must — and prove it where incumbents are
weakest.

ADVANTAGE AUDIT (why us, honestly):
  1. Geometric replay needs NO pretraining corpus; the incumbent (data mixing) needs
     one. Everyone fine-tuning open-weights models lacks the corpus (pi0 itself was
     built on PaliGemma without Google's data). Structural advantage, not skill claim.
  2. Dual instrumentation nobody else runs: task success AND faculty-retention battery
     (house battery) on the same checkpoints, with dose curves.
  3. Existing infra: LIBERO/lerobot harness, OGBench+Modal B200 recipes, aws-pg fleet,
     re-shell recipes, the banks (5MB) for the whole lineage.
  4. Mechanism knowledge: we know WHY forgetting concentrates (Adam x highway), so our
     interventions have levers, not superstitions.

PORTFOLIO (one flagship, one second bet, three cheap sidecars):

  FLAGSHIP A — the forgetting-free robot (imitation learning)
    Train VLA on LIBERO suites with the graduated retention stack.
    Arms: naive FT / retention stack / available-data replay / (if affordable)
    co-training gold standard. Dual readout at every checkpoint.
    PRE-REGISTERED SUCCESS: task success within delta of naive AND VLM retention
    above naive by >= margin, both frozen after the S1-F pilot calibrates them.
    KILL: stack costs more task success than pre-registered delta at every dose.
    Scale rung: repeat headline arm at a second model scale (house external-validity
    rule).

  FLAGSHIP B — continual robot learning (sequential tasks)
    LIBERO sequential suites with highway-partition + reset-button adapters + burned
    task vectors; vs EWC / replay / naive sequential.
    Readout: per-task success matrix over time (forgetting matrix), storage cost.
    KILL: subspace partitioning shows no retention gain over EWC at matched memory.

  SIDECAR 1 — repair service (from 7.1): resurrect pi0 captioning with core readers;
    if it works, extend to 2-3 wild HF models that lost faculties. Cheap, spectacular
    if positive, tests disconnection causally.
  SIDECAR 2 — serving stack demo (2.1+2.2+3.3): N tasks on one base; memory vs
    quality vs N LoRAs. Systems paper / open tool.
  SIDECAR 3 — provenance atlas of the gemma-2b zoo (4.1+7.7): family tree + recipe
    forensics, CPU-only, publishable dataset + tool.

STRUCTURE: three gates.
  G0 (enter stage 2): graduation table non-empty for the retention stack; S1-F pilot
     positive; census answers scope the model choice.
  G1 (mid): flagship A interim — if the stack underperforms at interim, divert budget
     to flagship B + sidecars (pre-specified pivot, not improvisation).
  G2 (exit): claims held to predictive AND novel AND practical; anything less is
     reported as exploration, per the creed.

BUDGET SHAPE: flagship A ~50%, flagship B ~20%, sidecars ~15%, curiosity reserve ~15%
  (mandatory house clause; spent on the weirdest stage-1 survivor, e.g. intercom or
  gauge-rotation training).

GOVERNANCE: each stage-2 arm gets its own frozen spec via the research-spec skill at
execution time (this file is a charter, not a spec); critic pass per arm; intervention
atlas rows for every result; baselines recomputed per house discipline.

RISKS NAMED NOW:
  - core == outlier dims -> some methods reduce to known outlier tricks; novelty leg
    re-scoped by S1-A before any claim ships.
  - Gemma-only phenomenon -> census gates all non-Gemma plans.
  - sim-only robotics -> claims scoped to simulation; no real-robot claims.
  - PEFT-vs-full-FT confound in external evidence -> flag column, already standard.
