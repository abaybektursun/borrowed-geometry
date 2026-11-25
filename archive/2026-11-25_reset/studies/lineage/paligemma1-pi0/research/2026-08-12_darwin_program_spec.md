# DARWIN — a two-stage expedition: collect every use of the conserved structure, graduate the fittest, train real models

> **Status: TWO-REGISTER PROGRAM.** Register A (**ATLAS**, discovery-grade, no confirmatory
> weight): the invention tests and the curiosity wing — recorded uniformly, mined by the
> director. Register B (**GRADUATION + STAGE 2**, pre-registered): comparative contrasts
> against incumbent methods under frozen decision formulas. Every artifact row carries its
> register tag. Namesake: the voyage collects every specimen without prejudice; selection
> is applied afterward, by frozen rules, not by taste.
- Spec: `2026-08-12_darwin_program_spec.md`. Freeze: tag `darwin-freeze` + SHA + UTC, set by
  the executor after the pre-freeze gates (§9). Stage-2 launch requires the additional gate
  G0 (§5) — mechanical, no human decision.
- Parents: HUMBOLDT (spec `2026-08-09_humboldt_program_spec.md`; artifacts
  `s3://pg-lineage-769063704696/humboldt/`), the five-program mechanism arc
  (ERLANGEN→…→REFEREE), invariant_core(+TRIV/FUNC), CORE-PROVENANCE, LACUNA (re-shell),
  ideation record `research/2026-08-12_darwin_ideation_record/00–08` (already in the
  repo beside this spec — the program's origin artifact; carry it into your worktree
  with the branch).
- Provenance rule (mandatory): every number resolves to run id + file path + commit SHA.
  No number is quoted from this spec's own prose, from HUMBOLDT's report, or from memory —
  every anchor below is **recomputed from its artifact** at preflight. Battery baselines
  only via `python scripts/compute_baselines.py > docs/BASELINES.md` + SHA citation.

## 0.1 Executor mandate (verbatim intent from the research director's principal)

The ONLY things you (executor) measure your success by, and are emotionally attached to,
are: **validity, correctness, organization, clarity of work, quality of code, and lack of
bugs.** The science and the results belong to the research director. There is no good or
bad scientific outcome. An invention that does not beat its incumbent, honestly measured,
is a full win. A curiosity arm that returns "nothing interesting" is a full win. The only
loss is a wrong number, a control that cannot fail, silent coverage shrinkage, or a
conclusion in your prose. Specifically:
- You record and gate; you do not interpret. Prose may flag ("row X exceeds its twin band
  by Y"); it may never conclude ("this shows/suggests/confirms").
- Every statistic ships with its full control column set (§7). A missing control row is a
  defect.
- When an arm blocks, execute its named pivot (§each arm) and journal it. G-gate failures
  (§9) are the only stop-and-debug events.
- Defect accounting is first-class: journal every bug found, its blast radius, and whether
  any recorded row required supersession (HUMBOLDT's 21-defect ledger is the model).

## 0.2 Governance (binding)

1. **Worktree** `../ntm-frozen-gemma-darwin`, branch `science/darwin`. Never touch the main
   worktree. Symlink `.pgvenv` before any `pg run`.
2. **Fork prevention**: authoritative spec copy = the one in YOUR worktree; at freeze,
   diff against the director's copy on the main worktree; mismatch → HALT + journal
   (legitimate halt #1).
3. **Journal** `2026-08-12_darwin_journal.md` from day one; append at every milestone
   (`date · what changed · why · what's open`); never backfill. **Expected-pattern rows
   (§11) are logged in the journal BEFORE each arm's real contrast runs** — this is the
   program's blind-analysis provenance.
4. **Claimed-by**: each arm carries a `claimed_by: darwin-executor` marker in the coverage
   table at freeze; one arm, one owner; duplicated execution is a defect.
5. **Incremental save**: results container bound before every loop; partial output per
   unit of work; S3 sync per arm, never at end.
6. **Never poll `job.log`**; poll `out/metrics.json` / `out/atlas_partial.*`.
7. **Compute**: CPU arms `pg run --type r7i.2xlarge --no-weights`; GPU arms **g6e L40S
   (H100 inaccessible as of 2026-08-12; single-GPU nodes under the 32-vCPU G quota, 4
   concurrent)**; never wait on a dry pool; zero idle; self-terminating. Memory rule for
   3.3B-class full FT on 48GB: CPU-offloaded optimizer states with EXACT fp32 Adam math
   (gradient checkpointing + bf16 params). **8-bit/approximate Adam is PROHIBITED on any
   arm whose science touches optimizer mechanics** (W1-Q/S/T/U, W2-A/B, S2-A/B) — the
   second-moment representation is the object under study; an approximation there is a
   confound, not an optimization.
8. **Env**: `HF_HUB_DISABLE_XET=1` everywhere; `hf_online_setup()` before transformers;
   latest stable torch per house pin; PG1-class forwards eager-attention only; gemma-2b
   text forwards prepend BOS; π0 re-shell via the LACUNA recipe (embed-size trap).
9. **Fail loud**: no swallowed exceptions, no synthetic fallbacks, no null spun as signal.
10. **Critic pass** before DONE per stage (two total): different-model adversarial audit of
    validity only (gates, controls, coverage, provenance); verify the critic's S3 access
    first (`AWS_PROFILE=fuelos`, bucket `pg-lineage-769063704696`). Registries/memory
    updates only after the critic fold; post-critic figure regeneration mandatory.
11. **Firewall**: never read `research-evaluation/` or `../ntm-frozen-gemma-audit`.

## 1. Mission tie-in and the interestingness charter

Mission: learn what changes and what is preserved as production models are fine-tuned —
and (success bar) turn it into something predictive ∧ novel ∧ practical. DARWIN is the
program where the preserved structure stops being only studied and starts being **used**:
every exploitation of the conserved subspace (the core) and the consensus-write subspace
(the highway) we have conceived, tried uniformly; then the survivors trained into real
models.

**Interestingness charter (binding on the executor and on the director's future self):**
1. No expected-value pruning. Arms are cut only by their named pivots or their cost caps,
   never because they look unlikely to pay (CLAUDE.md Epistemics §3–4; this whole program
   is the curiosity reserve, spent deliberately).
2. The curiosity wing (§4 Wave C) has the same reporting standard as the invention tests.
   An arm whose only deliverable is "we looked at it" still emits atlas rows.
3. Surprise is a first-class artifact: every arm logs an expected-pattern row before
   running (§11); the surprise log = mechanical deviations from expectations. The director
   mines surprises with the same appetite as graduations.
4. Register discipline is the price of the freedom: nothing in Register A is asserted
   beyond "measured X = v (controls: …)". Graduation and stage-2 claims live only in
   Register B under frozen formulas.

## 2. Objects

- **Banks**: core32 / anti32 (+ full spectra) for all 7 types × 18 layers, from
  `s3://pg-lineage-769063704696/humboldt/banks/` — verified by G1 (bit-identity re-derive
  of a 3-matrix sample from cached fine-tune deltas). All twin machinery (haar32 ×3 seeds,
  bottomsigma32, complement32, topsigma32) reused from HUMBOLDT jobs.
- **House models**: gemma-2b; paligemma-3b-pt-224; the 24 official PG1 FTs (incl.
  ft-vqav2, ft-refcoco-seg); π0 re-shell; π0.5 re-shell (build in W0 if absent — LACUNA
  recipe; it is required by three arms).
- **External rosters** (mechanical selection rules only, logged with rejects):
  W0 census zoos (gemma-7b, Llama-3.2-3B, Qwen2.5-3B derivative zoos), VLA roster
  (OpenVLA, Octo, smolVLA — whatever key-aligns; per-model `is_adapter`/`is_merge` flags),
  the full HF gemma-2b derivative list for the tree scan.
- **Incumbent methods** (Register B comparators — each implemented from its public
  reference, version pinned in the manifest): LoRA (peft), GaLore, TIES-merging, EWC,
  data-replay fine-tuning, uniform INT4 quantization (bitsandbytes or equivalent),
  magnitude pruning, standard KV-cache quantization.
- **Corpora/evals**: house battery (`battery_tasks.py`), wikitext ppl, MMLU/few-shot text
  tasks (B3 list), LIBERO via `ctrliface_lerobot.py`
  (POLICY_REPO `lerobot/pi05_libero_finetuned`, DATASET_REPO `HuggingFaceVLA/libero`;
  suite tag lives in the ENV, not per-episode), COCO-caption slice for repair readouts.
  All manifests content-hashed before Phase-GPU.

## 3. Uniform reporting standard (every arm, both registers)

Every arm emits rows into ONE **intervention atlas** (`out/atlas.parquet`), schema =
HUMBOLDT's schema + these columns: `register` (ATLAS|GRAD|STAGE2), `wave`, `arm`,
`incumbent_id` (nullable), `dose` (nullable), `expected_ref` (journal line id of the
pre-logged expectation), `claimed_by`. Vector payloads as .npy refs. Additional standards:
- **Dose curves, never points**: any arm with an intensity knob sweeps ≥4 log-spaced doses
  (REFEREE's inverted-U is the standing reason). Calibration rules frozen per arm below.
- **Matched-incumbent rule** (Register B): the comparison runs in the same job, same data,
  same eval, matched compute/parameter budget (matching rule stated per arm).
- **Structured controls**: every "core is special" contrast also runs the top-k vs
  bottom-k alternative (anti32 and/or topsigma32 columns), never Haar alone.
- **Power floor** (Register B): each GRAD arm states its minimum detectable effect in the
  decision statistic's units, estimated from control-arm bootstrap CI at n as-designed;
  if the frozen margin (§5) is below the floor, the arm's verdict is **VOID-underpowered**
  (a recorded outcome, not a failure; both ceiling and floor branches exist for every
  rule — no one-sided thresholds).
- **Refuting observation named per arm** (the "this instrument/idea is dead" row) — listed
  inline below as `REFUTER:`.
- **Coverage enumeration at freeze**: every arm × cell = planned / pivot-skipped(reason) /
  VOID-expected; the completion report reproduces the table filled.

## 4. STAGE 1 — the voyage (waves ordered by cost; within a wave, any order)

### Wave 0 — free/CPU (all before any GPU; ~2 r7i-days total, cap 4)

W0-1 **Identity: core coords vs outlier dimensions.** Extract per-layer top-leverage
  coordinate lists from the banks; extract massive-activation coordinate lists from B1
  recordings (|h_i| criterion frozen: coordinates with median |h_i| > 5× the global
  median, computed per layer per model from existing B1 series). Report overlap (Jaccard,
  hypergeometric p) per layer/model + the same for anti32/twins. REFUTER: twin overlap
  bands indistinguishable. Pivot: none (pure computation).
W0-2 **Cross-layer core agreement.** All-pairs principal angles between layers' core32
  (per type) + shared-coordinate fraction; same for anti32/twins; feeds W1-R feasibility.
W0-3 **Family census.** For each external base with ≥12 key-aligned full-FT derivatives
  (mechanical HF search, selection log with rejects; adapter/merge flags): consensus Gram,
  spectra, bottom/top-32 banks, leverage profiles, matched-rotation null (invariant_core
  machinery). Deliverable: does a consensus-avoided, coordinate-spiky subspace exist
  outside the Gemma family? Pivot: <12 usable FTs → record census-impossible for that
  base with the count.
W0-4 **Scale census.** Same pipeline on gemma-7b's zoo (and larger if a zoo exists).
W0-5 **VLA ecosystem.** For every key-aligned VLA (OpenVLA, Octo, smolVLA…): ΔW
  projections onto ITS base's banks (build via W0-3 if the base has a zoo; else record
  base-absent), + where forwards are affordable later in W1-G, image-vs-text core energy
  (the π0 F8 signature). REFUTER for the F8-generalization hunch: no non-π0 VLA shows the
  image-into-core sign flip.
W0-6 **The gemma-2b family tree.** A4 profile pipeline over the full derivative list
  (hundreds; cap: top-400 by downloads, log the cutoff); profile-correlation dendrogram;
  duplicate-checkpoint candidates (r>0.999) listed. Curiosity C9 and product 4.1 ride
  here; also the odometer (4.3): for bases with dated checkpoint sequences in the roster,
  profile-drift distance vs training-time gap (the dating instrument, DISCOVERY).
W0-7 **OOD ROC from the existing atlas (7.4).** Band-deviation score (per-token e_U vs B1
  normal bands) as a classifier: wikitext vs repetition vs code vs parallel, per model.
  Pure re-analysis of HUMBOLDT B1 series. REFUTER: AUC ≤ 0.6 everywhere.
W0-8 **Delta-compression bound.** From A4 + house-24 deltas: energy captured vs basis rank
  (highway rank ladder 4..256) per model — the compression/quality frontier ESTIMATE
  (weights only; the eval confirmation is W1-D).
W0-9 **Ontogeny movie (C4).** Pythia/OLMo public checkpoint suites: consensus Gram over
  successive checkpoint deltas in sliding windows; track bottom-subspace stability +
  leverage spikiness vs training step. Instrument is NEW — weight-free dry-run gate
  mandatory. Pivot: if suite download stalls >4h, drop to Pythia-160m only.
W0-10 **Recipe forensics (7.7).** Public SFT vs DPO vs RLHF checkpoints of one base (mechanical
  roster): ΔW bank/spectral signatures; can a frozen simple classifier (fit on half,
  test on half) distinguish recipe class? REFUTER: held-out accuracy ≤ chance + CI.
W0-11 **Loss-spike retrodiction (7.10).** Where public pretraining logs + checkpoints
  align (OLMo): core-band statistics vs recorded spike steps. Exploratory only.
W0-12 **Sonification (C3).** Map per-layer core energy over B1 documents to audio files;
  bank as artifacts. No statistics claimed; joy arm.
W0-13 **Core-relative frame (4.6).** Express a frozen sample of published Gemma Scope
  feature directions for gemma-2b in core-relative coordinates (Uᵀf per layer); measure
  the stability of those coordinates across the 24 FTs vs the same features in raw
  coordinates vs twin frames. REFUTER: core frame no more stable than raw. CPU + cached
  SAE weights only.

### Wave 1 — single-GPU-scale (each ≤6 L40S-h unless stated; cap 80 L40S-h total; ≤2B arms run natively on one L40S)

Adaptation/inference cluster:
W1-A **Context burning (3.3).** gemma-2b + 3 B3 tasks: per-layer core-confined bias
  b_l = U_l c_l trained to match 16-shot activations/logits from 256 unlabeled queries;
  eval 0-shot+burned vs 0/4/16-shot vs (control) complement-confined and haar-confined
  biases of equal size, vs a 576-param unconstrained-bias incumbent. Dose = training
  strength λ ladder. REFUTER: in-core burn ≤ its own twin burns. (Also the causal F7 test.)
W1-B **ICL amplifier (4.7).** Scale core-projected context shift, gain g ∈ {1, 1.5, 2, 4};
  does 4-shot approach 16-shot? Twin gains as controls. Piggybacks the B3 harness.
W1-C **Intercom capacity (4.4).** Superimpose amplitude-a core-pattern messages at L0;
  linear probe readout at L17; record bits/token vs a vs ppl-delta curve + twin channels.
W1-D **Delta compression eval (2.1).** ft-vqav2 + ft-refcoco delta truncated to highway
  rank r ∈ {8,32,128}: battery delta vs full delta vs equal-rank SVD-of-own-delta
  incumbent. REFUTER: universal basis strictly dominated at all ranks.
W1-E **Adapter stacking (3.4).** Burned vector (W1-A) stacked on ft-vqav2: both
  capabilities' evals vs each alone. REFUTER: interference beyond CI despite subspace
  disjointness.
W1-F **KV-cache quantization (7.8).** Core-components-high-precision vs uniform at equal
  memory; long-context ppl. 
W1-G **Repair-π0 readers (7.1).** Frozen π0 re-shell; train rank-32 per-layer readers
  U_lᵀh → adapter into the text-readout path; COCO-caption + VQA recovery vs (controls)
  equal-capacity readers on complement/haar/anti banks vs linear-probe-only floor and vs
  full-model-fine-tune ceiling (small budget). Dose = reader capacity ladder. REFUTER:
  core readers ≤ twin readers (content not preferentially in core). π0.5 re-shell arm
  rides along for the F8 discriminator (image-into-core: intermediate?).
W1-H **Attention puppetry (C10).** ε-perturbations along core vs twins; paired
  attention-map JS vs next-token KL decomposition per layer (extends B4 with the
  paired-readout design). 
W1-I **Core-resonant text (C1).** Greedy/beam token-sequence search maximizing mean core
  energy (frozen search budget); bank the texts + their energy profiles + twin-search
  controls. Joy arm with a recorded instrument.
W1-J **Heartbeat redo (C2).** Detrended autocorrelation/spectra of e_U series (fixes the
  dead spectral statistic; detrend rule frozen: first-difference + Hann window).

Weight-surgery cluster:
W1-K **Watermark (4.2).** Rank-1 in-core stamp at 4 amplitudes (top amplitude = B4's
  harmless band ceiling, recomputed); one full FT recipe from the 24 on top; recovery
  correlation vs twins-stamped controls + battery deltas. REFUTER: recovery ≤ twin
  recovery after FT, or battery harm above CI at all amplitudes.
W1-L **Durable edits (7.2).** 10 CounterFact-style edits placed via constrained
  least-squares into core vs random vs highway coordinates; FT on top; edit-survival
  curve by subspace. (A5's editor-availability pivot inherited: if no editor supports
  gemma within 4h, implement the closed-form rank-1 insert ourselves — it is NEW code
  with a dry-run gate, not an adaptation heroic.)
W1-M **Reset-button FT (7.3).** Highway-restricted FT on one task; then coefficient
  subtraction; verify return-to-base (weight distance + battery) + task-skill removal;
  vs LoRA-delete incumbent.
W1-N **Conservedness quantization (2.2).** First the list-identity check across the 24
  FTs (CPU); then INT4-everything + fp16-core vs uniform INT4 vs fp16-outlier-list
  incumbent (the standard trick — the comparison that scopes novelty honestly).
W1-O **Prune-by-conservedness (2.4).** Doubly-cold ranking vs magnitude pruning at
  equal sparsity ladder.
W1-P **Merging (2.3).** 2/3/4-way merges of the 24 FTs: highway-aware (explicit
  collision resolution in ≤32-dim coordinates) vs naive averaging vs TIES. REFUTER:
  no gain over TIES at any arity.

Optimizer cluster:
W1-Q **Gauge experiments (file 06).** (i) γ-fold + orthogonal rotation of gemma-2b;
  bit-level function-preservation gate (logit max-abs-diff < 1e-4 fp32 on a fixed batch —
  the QuaRot check, frozen). (ii) Fine-tune rotated-so-core-is-axes vs rotated-Hadamard
  (core smeared) vs unrotated, same recipe/seed set: core realized-motion ratio +
  task/battery outcomes. THE causal Adam-basis test. 12 L40S-h cap. REFUTER of the TENANT
  reading: smeared arm moves the core no more than unrotated.
W1-R depends on W0-2: if cross-layer agreement is weak, per-layer reader/writer
  absorption variant (documented in the arm, chosen mechanically by a frozen angle
  threshold: mean shared-coordinate fraction ≥0.5 → global R, else per-layer).
W1-S **SGD tail (1.5) + let-it-breathe (1.2).** One FT task × {stock Adam, Adam+SGD-tail
  (last 10%), subspace-second-moment Adam at REFEREE's helpful dose (recompute the dose
  from REFEREE artifacts)}: task + battery + core motion. 
W1-T **Frozen-GaLore + few-data (1.1 + 3.5).** Highway-projected training vs LoRA-r32 vs
  GaLore vs full Adam at matched optimizer-memory; data ladder {50, 200, 1000, full}.
  REFUTER: dominated by LoRA at every point of the data ladder.
W1-U **Geometric replay (3.1).** The refcoco-seg catastrophic recipe re-run ×
  {naive, +core-activation-anchor (λ ladder), +weight-anchor control (EWC-lite on core
  coords), +available-data replay incumbent}: task score + LM-ppl retention + battery.
  MISSION-CENTRAL. REFUTER: anchor's retention ≤ EWC-lite control at matched task score
  (then the effect is generic regularization, not core-specific). Additionally record the
  forgetting gauge (3.2) at every checkpoint of the naive arm: per-token core-energy
  statistics vs LM-ppl over training — does the gauge LEAD the damage (lead-time in
  steps, DISCOVERY row)?
W1-V **Data conflict scores (7.5b).** Per-example gradient-core projection during W1-U's
  naive arm; retrain without top-decile core-attackers; retention delta.
W1-W **Distillation-32 (2.5).** Small student distilled on core-activation matching vs
  hidden-state matching vs logits at equal budget (small scale, 8 L40S-h cap).
W1-X **Telemetry harness (7.6).** Package the B1 projector as a streaming callback
  (32 floats/layer/token); overhead measurement + a demo log on the battery. Engineering
  arm: its deliverable is the tool + overhead number.

### Wave 2 — small pretrains + regime probes (cap 120 L40S-h)

W2-A **Failure envelope (S1-B).** FT the same task under {long SGD, Muon, LR ×{1,4,16},
  QAT} measuring core motion + spikiness drift: map what breaks the invariant. Power
  floor from TENANT's motion CIs (recompute).
W2-B **Optimizer-regime probe (S1-C).** (i) flow-matching imitation head training on the
  π0-class trunk (1 LIBERO task, lerobot); (ii) small RL (PPO) on a text task: core
  motion + highway concentration per regime.
W2-C **Registers-in-width (7.9) / evict-the-core (C5) / scrambled-position (C8).** Three
  small pretrains (~160M class, matched budget) + control: (a) reserved protected
  dimensions, (b) core-directions frozen at random values, (c) position-shuffled data.
  Readouts: does a core form, where, spikiness, outlier magnitudes, loss curves.
W2-D **Skeleton curriculum (1.3) + transplant (1.4) + data attribution (7.5a).** Quality-
  early vs quality-late data order; fresh init vs core-coordinate transplant: time-to-loss.
  (W0-9's timing result parameterizes the switch point; frozen rule: switch at the
  measured crystallization step, else at 30%.) During the pretrain runs, score each
  document batch by gradient-core alignment and bank the per-batch scores: which data
  builds the skeleton (7.5a, DISCOVERY rows mined later against document metadata).
W2-E **Two tenants (C6) + distillation inheritance (C7).** Sequential core-licensed FTs;
  output-only distilled student's own consensus core vs teacher's coordinates.
W2-F **Interaction matrix (S1-E).** Pairwise then triple: {anchor × restriction ×
  breathing dose} and {quantization codebook × highway delta × burned vector}: full
  factorial at one dose each, interaction terms reported with CIs.

### Wave P — the bridge pilot (cap 30 L40S-h; measures the realized offload-config per-run cost that §12 re-anchors stage 2 with)

WP-1 **LIBERO pilot.** One suite, pi05-lerobot policy: {naive FT, retention stack (best
  W1-U dose + W1-T restriction if graduated at interim, else anchor alone),
  available-data replay}: task success (n ≥ 100 episodes/arm) + VLM battery on the trunk
  at every checkpoint. Emits the CI widths that §5's formulas consume. REFUTER of the
  stage-2 flagship premise: stack retains no more than naive at matched task success.

### Wave C standing note
C1–C4, C9, C10 are embedded above (W1-I, W1-J, W0-12, W0-9, W0-6, W1-H); C5–C8 in W2-C/E.
No curiosity arm may be dropped for budget without the named pivot; the reserve (§12)
exists to protect them.

## 5. Graduation (Register B) and gate G0 — frozen now, evaluated mechanically

An invention **graduates** iff all three, on its arm's recorded rows:
  (1) EFFECT: beats its named incumbent on the primary readout by more than the arm's
      bootstrap 95% CI half-width, at matched budget (or ties within CI at ≤1/10 the
      incumbent's cost — cost recorded in the same row);
  (2) ENVELOPE: its W2-A-relevant failure conditions are measured (or arm-local dose
      curve shows the safe range);
  (3) COMPOSITION: no interaction term in W2-F worse than −1 CI on any stack it must join.
Verdicts: GRADUATED / NOT-GRADUATED / VOID-underpowered — all three are recorded outcomes.
**G0 (stage-2 entry):** WP-1 completed with CI widths finite AND at least one of
{W1-U anchor, W1-T restriction} GRADUATED. If G0 fails: stage 2's flagships do not launch;
the executor completes remaining stage-1 arms, ships the atlas, and the program ends at a
full stage-1 deliverable (that is a complete, successful outcome — §0.1).

**Stage-2 frozen margin formulas** (computed from WP-1 artifacts, never hand-set):
  δ_task = max(2 × CI95hw(pilot naive task success), 0.02)
  m_retain = max(2 × CI95hw(pilot battery score), 0.5 × [naive's measured retention loss])
Power branch: if m_retain < the power floor at the designed episode/eval count, the
schedule doubles eval n once; still below → the affected claim is VOID-underpowered and
stage 2 proceeds for the remaining readouts.

## 6. STAGE 2 — the proving ground (launches only past G0)

S2-A **Forgetting-free robot (flagship).** LIBERO (≥2 suites), pi05-lerobot policy class:
  arms {naive, graduated retention stack (dose from stage 1), available-data replay,
  and — if compute admits after the cap — a co-training arm}. Dual readout per
  checkpoint: task success + trunk battery. PRE-REGISTERED SUCCESS (Register B): stack
  within δ_task of naive AND retention above naive by ≥ m_retain. REFUTER: no dose
  satisfies both. Scale rung: repeat the headline arm once at a second policy scale
  (smolVLA-class — fits a single L40S natively, no offload) — external-validity bound,
  DISCOVERY register. Cap 280 L40S-h (re-anchored at G0 per §12); training config per
  §0.2.7 (exact-Adam CPU offload). Degradation order if the re-anchored cap binds:
  drop co-training arm → drop suite 2 → halve checkpoint density — in that order,
  journaled.
S2-B **Continual robot (second bet).** LIBERO sequential (≥5 tasks): highway-partition +
  reset-button adapters + burned task vectors vs EWC vs replay vs naive-sequential;
  forgetting matrix + storage cost. Success: retention above EWC at matched memory by
  ≥ its CI. Cap 100 L40S-h (re-anchored at G0 per §12).
S2-C **Sidecars.** (i) Repair-at-large: W1-G's reader recipe on 2–3 wild HF models with
  documented lost faculties (mechanical roster). (ii) Serving-stack demo: one base,
  ≥8 tasks: quantized base + highway deltas + burned vectors; memory/quality vs 8 LoRAs.
  (iii) Provenance atlas release: W0-6 tree + W0-10 forensics packaged as a dataset +
  method note, together with **basis cards (4.5)**: the census banks (§10) for every
  scanned base published as versioned artifacts with their derivation manifests — the
  ecosystem-standard deliverable. Caps 10/10/CPU.
**G1 (mid-flagship pivot, mechanical):** at S2-A's midpoint (half the planned
  checkpoints), if no arm satisfies the success predicate at any dose so far, remaining
  S2-A budget flows to S2-B + sidecars (pre-specified pivot, journaled).
**G2 (exit):** claims ship only where Register-B predicates hold; everything else ships
  as the atlas. Registries/memory after the stage-2 critic fold.

## 7. Controls (standing battery, every arm)

haar32 ×3 / bottomsigma32 / topsigma32 / anti32 / complement32 columns wherever a bank
is the treatment; incumbent column wherever a method is the treatment; base-matrix
control on any spectral statistic; shuffle/permutation land per-arm as smoke tests;
positive-control roles carried by the G-gates (§9). Any claim of core-specialness
requires the structured (top-k/bottom-k) alternative in the same table.

## 8. Threats-to-validity budget

| Threat | Effect | Mitigation / disclosure |
|---|---|---|
| core coords = outlier dims | several arms re-scope to "known trick, new guarantee" | W0-1 FIRST; every affected claim carries an `outlier_overlap` scope flag |
| Gemma-only phenomenon | census gates non-Gemma stage-2 plans | W0-3/4/5 before G0 |
| PEFT/merge confound in external zoos | projection fractions incomparable | is_adapter/is_merge flags; full-FT-only primary rows |
| Incumbent implementations mis-tuned | straw-man comparisons | pinned reference impls + their default recipes; tuning budget equal per side; configs banked |
| Dose grids too coarse for inverted-U | miss the helpful regime | ≥4 log-spaced doses + the REFEREE-dose anchor recomputed |
| Pilot CI too wide → vacuous margins | stage 2 unfalsifiable | §5 power branch; VOID recorded |
| fp16 numerics in rotation arms | function-preservation gate fails spuriously | fp32 gate first; bf16 only after pass |
| Sim-only robotics | over-claim | all S2 claims scoped "simulation"; no real-robot language |
| Multiplicity across ~45 arms | luck patterns | registers; graduation only via frozen per-arm formulas; director's mining labeled hypothesis-to-refute |
| Executor interpretation creep | narrative in artifacts | §0.1; critic checks prose register |

## 9. Runbook (strict order) + gates

1. Worktree + ideation-record copy + spec-fork diff (G0-fork). 2. Reuse-ledger
verification (§13) + weight-free dry-runs of every NEW pure instrument (W0-9 window-Gram,
W1-A burner, W1-L closed-form edit, W1-Q rotation/γ-fold, projector reuse). 3. Freeze
(tag+SHA+UTC; coverage enumeration; expected-pattern rows for Wave 0 logged). 4. G1:
bank re-derivation bit-identity (3-matrix sample). 5. Wave 0 (expected-pattern rows per
arm before each run). 6. G2: battery preflight — reproduce base_ppl and one battery
anchor from FUNC/HUMBOLDT artifacts (±2% rel). 7. Offline gate: full GPU-arm pipelines
minus forward. 8. Waves 1 → 2 → P (each arm: expectations → run → atlas rows → S3 sync).
9. Stage-1 critic pass → fold → interim report (atlas + graduation table + surprise log).
10. G0 evaluation (mechanical). 11. Stage 2 (S2-A/B/C, G1 pivot live). 12. Stage-2
critic pass → fold → final report. Gate failures: stop-and-debug; everything else:
pivot-and-journal.

## 10. Artifacts (`s3://pg-lineage-769063704696/darwin/`)

`out/atlas.parquet` (one table, both stages, schema §3) · `out/vectors/` · `out/banks/`
(new census banks) · `out/graduation.parquet` (arm × criteria × verdict + formula inputs)
· `out/surprise_log.parquet` (mechanical: |observed − expected| > 2× control spread) ·
`out/manifest.json` (models, corpora, incumbent versions, content hashes) ·
`out/gates.json` · `out/figures/` (per-sweep complete: every dose curve with all control
columns + CI, provenance footers) · `out/defect_ledger.md` · journal + this spec + the
ideation record. Incremental sync per arm.

## 11. Expected-pattern rows (replaces a prediction grid; ATLAS register's blind protocol)

Before each arm runs, the executor copies the arm's `REFUTER:` line and ONE expected
direction (from this spec, not invented) into the journal with a timestamp; the surprise
log is computed against these. The director's mining happens strictly after rows land.
No expectation may be edited after its arm runs (supersession = new row + reason).

## 12. Compute budget (units: L40S-hours — the accessible platform; see §0.2.7)

Wave 0 ≤ 4 CPU-days · Wave 1 ≤ 80 L40S-h · Wave 2 ≤ 120 L40S-h · Wave P ≤ 30 L40S-h ·
Stage 2 ≤ 450 L40S-h + CPU · **Curiosity reserve: 30 L40S-h**, spendable ONLY on
curiosity-wing extensions or surprise follow-ups (never to rescue a Register-B arm).
Small-model arms (≤2B, inference, readers, probes) fit a single L40S natively; 3.3B-class
full-FT arms carry the CPU-offload configuration (§0.2.7) and its ~1.3–1.8× throughput
tax — WP-1 measures the realized per-run cost and **stage-2 caps are re-anchored at G0
from WP-1's measured cost by frozen rule: cap = 1.25 × (measured per-run cost × planned
run count)**, journaled. Wall-clock planning: 4 concurrent single-GPU jobs is the fleet
shape. Caps bind per arm as stated; when a cap binds, the arm's named degradation order
applies (journaled), never silent shrinkage.

## 13. Reuse ledger (verify every line against tree/S3 AT FREEZE — grep, don't trust)

| Surface | Expected location | Status |
|---|---|---|
| HUMBOLDT jobs (projector, twins, A1–B4 pipelines) | darwin worktree copies from humboldt worktree / S3 `humboldt/` code refs in run manifests | REUSED — verify presence + G1/G2 anchors |
| banks + B1 series + normal bands | S3 `humboldt/banks/`, `humboldt_b1/` | REUSED — G1 bit-identity sample |
| consensus-Gram + rotation null | `infra/aws_pg/jobs/invariant_core.py` (dashboards worktree) | REUSED for W0-3/4 census |
| battery + bootstrap_S_ci + B3 tasks | `infra/pg/battery_tasks.py` | REUSED — verify signature |
| π0/π0.5 re-shell | `infra/pg/lacuna_*.py` | REUSED (π0.5 build may be NEW config) |
| LIBERO harness | `infra/pg/ctrliface_lerobot.py:13-156` | REUSED — verify repo ids live |
| REFEREE dose + TENANT motion artifacts | S3 per their result docs | REUSED — recompute anchors |
| compute_baselines.py | `scripts/compute_baselines.py` | REUSED — mandatory for battery baselines |
| NEW instruments | W0-9 window-Gram · W1-A burner · W1-C encoder/probe · W1-L rank-1 insert · W1-N mixed-precision harness · W1-P collision resolver · W1-Q γ-fold+rotate · W1-X callback · W2-C tiny-pretrain harness | NEW — weight-free dry-run each, pre-freeze |
| Incumbents (peft/LoRA, GaLore, TIES, EWC, quant libs) | pip-pinned in manifest | NEW-to-repo — versions logged; default recipes |

## 14. References

House artifacts named inline. External methods (LoRA, GaLore, TIES, EWC, QuaRot/SpinQuant
rotation trick, Ruscio et al. 2605.16600) are SEARCH-LEVEL context for design; any
citation entering a RESULT doc requires claim-level verification per the house cite-verify
gate. No external number is a baseline anywhere in this program.
