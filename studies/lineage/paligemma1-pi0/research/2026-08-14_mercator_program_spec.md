# MERCATOR — charting the gradient sink: grammar, mechanism, bridges, and the navigable map

> **Status: TWO-REGISTER PROGRAM** (DARWIN's design, retained because it worked).
> Register A (**ATLAS**, discovery-grade, no confirmatory weight): mechanism completions,
> universality grammar, bridges, anomalies, curiosity arms. Register B (**GRAD**,
> pre-registered): the practical arms, against named incumbents under frozen formulas.
> Every artifact row carries its register tag.
> **Organizing hypothesis (to attack, not to protect):** the gradient sink is a MAP plus
> one native mechanism (differential motion) — tools that read the map or use the rate
> difference win; tools that use the subspace as a generic lever lose. MERCATOR exists to
> complete the map, find the map's grammar across model families, test the map's deepest
> bridge (induction heads), and ship the map's practical instruments.
- Spec: `2026-08-14_mercator_program_spec.md`. Freeze: tag `mercator-freeze` + SHA + UTC,
  set by the executor after Wave K (the DARWIN critic fold) and the pre-freeze gates (§8).
- Parents: DARWIN (spec + 76,564-row atlas + ledger D0–D41, S3 `darwin/`), HUMBOLDT
  (S3 `humboldt/`), the five-program mechanism arc, CORE-PROVENANCE, the queue file
  `2026-08-14_successor_round_queue.md` (THE ideation record of this program — every arm
  below cites its queue item; the queue's disposition table is this spec's origin).
- Terminology: **gradient sink** = the phenomenon (large gradient in, ~0.2x motion out;
  house term, adopted 2026-08-14). "core32"/banks = the specific measured objects.
  "Highway" = the top-consensus write subspace. Use these consistently in all artifacts.
- Provenance rule (mandatory): every number resolves to run id + file path + commit SHA.
  NO number in this spec is a baseline — every anchor is **recomputed from its artifact
  at preflight** (list in §2). Battery baselines only via
  `python scripts/compute_baselines.py > docs/BASELINES.md` + SHA citation.

## 0.1 Executor mandate (verbatim intent from the research director's principal)

The ONLY things you (executor) measure your success by, and are emotionally attached to,
are: **validity, correctness, organization, clarity of work, quality of code, and lack of
bugs.** The science and the results belong to the research director. There is no good or
bad scientific outcome. A refuter that fires is a full win. A VOID with its reason
recorded is a full win. The only loss is a wrong number, a control that cannot fail,
silent coverage shrinkage, an unasserted patch that no-ops, or a conclusion in your prose.
Specifically:
- You record and gate; you do not interpret. Prose may flag; it may never conclude.
- Every statistic ships with its full control column set (§3). A missing control row is a
  defect.
- Blocked arm -> named pivot + journal entry. Gate failure -> stop and debug (the only
  stop-and-debug events).
- Defect accounting is first-class (DARWIN's D0–D41 ledger is the model): journal every
  bug, its blast radius, and any superseded rows. Two DARWIN process rules are now
  MANDATORY mechanics: (i) every string-replacement patch asserts its anchors and refuses
  to no-op; (ii) never report an artifact as fresh without verifying its run's exit
  status and provenance stamp first.

## 0.2 Governance (binding)

1. **Worktree** `../ntm-frozen-gemma-mercator`, branch `science/mercator`; symlink
   `.pgvenv` before any `pg run`. Never touch the main worktree.
2. **Fork prevention**: authoritative spec = YOUR worktree copy; freeze-time diff against
   the director's main-worktree copy; mismatch -> HALT + journal.
3. **Journal** `2026-08-14_mercator_journal.md` from day one; append at milestones; never
   backfill. **Expected-pattern rows logged BEFORE each arm runs** (§3; blind provenance).
4. **Claimed-by** markers per arm at freeze; one arm, one owner.
5. **Incremental save**; S3 sync per arm to `s3://pg-lineage-769063704696/mercator/`.
6. **Never poll `job.log`**; poll `out/metrics.json` / partials.
7. **Compute**: CPU arms `pg run --type r7i.2xlarge --no-weights`. GPU arms **g6e L40S
   ONLY** (H100 CloudTrail-verified inaccessible: 0/105 attempts; drop p5 from --type
   lists entirely). 3B-class full FT on 48GB: CPU-offloaded EXACT fp32 Adam (gradient
   checkpointing + bf16 params). **8-bit/approximate Adam PROHIBITED on optimizer-
   mechanics arms** (M-A2/A3/A5, M-11, M-B2, M-E4) — the second moment is the object
   under study. Launch ONLY via the stamped launcher (`scripts/darwin_launch.sh` pattern
   — copy + adapt; the stale-stamp failure class D-provenance is closed by construction).
8. **Env**: `HF_HUB_DISABLE_XET=1`; `hf_online_setup()` before transformers; latest
   stable torch per house pin (web-verify before bump); PG1-class forwards eager-only;
   gemma-2b text prepends BOS; pi0/pi0.5 re-shell via LACUNA recipe (embed-size trap);
   base_ppl gates on every PG1-class run.
9. **Fail loud**: no swallowed exceptions, no synthetic fallbacks. The readout-validity
   gate from DARWIN (a fine-tune must beat its base on its own task, else VOID-readout)
   is a standing property of every task readout in this program.
10. **Critic passes**: TWO. (a) Wave K = the DARWIN stage-1 critic (different model,
    S3 access verified first: `AWS_PROFILE=fuelos`, bucket `pg-lineage-769063704696`) —
    runs BEFORE this spec freezes; its fold may amend this spec pre-freeze (amendments
    journaled). (b) MERCATOR's own end-of-program critic before DONE. Registries/
    CURIOSITY/memory updates only after each fold; post-critic figure/summary
    regeneration mandatory (DARWIN's stale `composition_passes` field is the standing
    cautionary example — fixing it is arm M-D1).
11. **Firewall**: never read `research-evaluation/` or `../ntm-frozen-gemma-audit`.

## 1. Mission tie-in and the interestingness charter

Mission: learn what changes and what is preserved as production models are fine-tuned —
predictive ∧ novel ∧ practical. The gradient sink is the program's central preserved
object. DARWIN established: real in five families, made by Adam, formed late, load-
bearing, input-addressable, exploitable as information (5/5) and rarely as a lever (1/7).
MERCATOR's question set: (Q1) what is the sink's universal grammar across families?
(Q2) can its address be predicted from a single model? (Q3) is it the substrate induction
heads run on — i.e., does it finally get SEMANTICS? (Q4) what happens on the two ends of
the rotation-blindness axis? (Q5) which practical instruments survive contact with
incumbents?

**Interestingness charter (binding, carried from DARWIN):**
1. No expected-value pruning. Arms die only by named pivots or caps.
2. Curiosity arms carry the same reporting standard as GRAD arms.
3. Surprise is a first-class artifact: expected-pattern rows pre-logged; mechanical
   surprise log; the director mines surprises with the same appetite as graduations.
4. Register discipline is the price: Register A asserts nothing beyond "measured X = v
   (controls: ...)"; Register B claims only under frozen formulas.

## 2. Objects and anchors (ALL recomputed at preflight — grep/pull, never transcribe)

- **Banks**: input-side core32/anti32 + spectra for gemma-2b (7 types x 18 layers),
  census banks for gemma-7b / Llama-3.2-3B / Qwen2.5-3B / Mistral-7B, wide banks
  (top/bottom-256): all on S3 `humboldt/banks/`, `darwin/banks/`. G1 = bit-identity
  re-derivation sample (3 matrices).
- **Anchor recompute list** (each verified ±2% rel unless stated): FUNC +49-ppl ablation;
  TENANT motion ratios; ERLANGEN q_proj gradient ratio; REFEREE dose curve + damage
  power-law exponent (NOTE arm M-A7 first: DARWIN's referee-dose lookup resolved to 0.0
  from a wrong key — re-derive the true dose from REFEREE's metrics.json, log defect);
  W1-S breathe ladder rows; W1-L survival errors; W0-9 crystallization step; W2-F
  interaction + cells; W1-D r=8 recovery; W1-I resonance energies; census avoidance +
  spike counts per family; base_ppl anchors.
- **Models**: house set (gemma-2b, PG1, 24 FTs, pi0/pi0.5 re-shells) + census bases +
  OLMo-2-1B checkpoint suite (held) + Pythia suites (pull) + a Muon-trained open-weight
  base (mechanical roster search, selection log) + VLA roster (OpenVLA/Octo/smolVLA,
  key-align flags).
- **Incumbents** (Register B; pinned versions, default recipes, equal tuning budget):
  LoRA(peft), TIES, magnitude pruning, uniform INT4 + GPTQ, fp16-outlier-columns,
  top-k gradient compression (naive), EWC, replay, own-SVD delta compression.

## 3. Uniform reporting standard (every arm, both registers)

ONE intervention atlas (`out/atlas.parquet`), DARWIN schema + columns: register, wave,
arm, queue_item (the §5 mapping key), incumbent_id, dose, expected_ref, claimed_by.
Standards (all inherited from DARWIN, now standing): twin battery on every bank-treatment
(haar32 x3 / bottomsigma32 / topsigma32 / anti32 / complement32); matched-incumbent rule
for GRAD; dose CURVES (>=4 log-spaced) wherever an intensity knob exists; power floors in
decision-statistic units with VOID-underpowered branches (never one-sided); REFUTER named
per arm inline; expected-pattern row pre-logged per arm; coverage enumeration at freeze;
complete-sweep figures (all points, all control curves, CI bands, provenance footers);
readout-validity gate on all task readouts; base-matrix control on spectral statistics;
measurements reported in BOTH coordinate basis and one random reference basis wherever a
claim is about coordinates (grid-artifact guard, new — motivated by §M-11).

## 4. Waves and arms

Arm IDs: M-<queue-ref>. Per-arm block: question · method · REFUTER · pivot · cap.
Ordering: K -> 0 -> 1 -> 2 -> P; within a wave, dependency order then any order.

### Wave K — the DARWIN fold (gate; blocks freeze)
M-K1. Dispatch + verify the DARWIN stage-1 critic (different model; validity-only:
  gates, controls, coverage, provenance, register discipline of prose). Fold findings:
  regenerate affected artifacts, journal amendments to THIS spec if any anchor moves.
  Cap: the critic's report + fold, no new science. THEN freeze MERCATOR.

### Wave 0 — from existing artifacts (CPU-dominant; cap 6 r7i-days)
M-D1 (queue D1). Regenerate W2-F summary (stale `composition_passes`) + audit ALL DARWIN
  summaries for verdict-field staleness. REFUTER: n/a (hygiene arm; deliverable = diff).
M-A7 (A7). Fix the REFEREE dose-anchor lookup; re-derive the true helpful dose; log
  defect + corrected anchor row.
M-1 (1). MQA prediction: k_proj avoidance in non-MQA/GQA families from EXISTING census
  banks (read each config's head structure first; classify MHA/GQA/MQA per base).
  REFUTER: k_proj at chance in a true-MHA family kills the MQA story.
M-B1 (B1). OUTPUT-SIDE census: consensus Gram ΔWΔW^T over the 24 house FTs (all 7
  types x 18 layers) + twins + spectra + leverage. The never-computed half of every
  matrix. Smoke: planted row-space null. REFUTER of "second sink": bottom row-space at
  matched-rotation-null levels everywhere.
M-9a (9). Universality-table CPU cells: cross-layer verticality + per-type scoping +
  leverage profiles for Llama/Qwen/Mistral/gemma-7b from existing banks; Llama
  published-outlier-index vs spike-list comparison (claim-level read of the source
  paper's index list first). Deliverable: the property x family table, partial fill.
M-8 (8). Single-model sink predictor: per-coordinate gradient magnitude + sign-
  consistency accumulated over a frozen data batch on each BASE model (backward passes:
  GPU-light, ~2 L40S-h total); predict address lists; validate against measured banks
  (5 ground truths). Baselines: activation-magnitude list, random. REFUTER: predictor
  <= activation-magnitude baseline on overlap with measured banks. Also record the
  sparsity-scaling puzzle row (39/46/108/~400).
M-A6 (A6). DOME-nuisance vs sink overlap: implement DOME's streaming top-eigenspace of
  centered gradient covariance (claim-level re-read of 2507.03545 §method first) on one
  gemma-2b batch; principal angles vs sink/twins. REFUTER: overlap within twin band.
M-mine (standing). Mine W2-A's per-bank motion rows for the Muon sink behavior
  (prediction pre-logged: Muon moves the sink; damage follows the motion power law).
M-C6 (C6). OOD sharpening: rescore existing B1 corpora with resonance-informed features
  vs the AUC 0.69 baseline (recompute baseline first). CPU.
M-D3 (D3). Loss-spike retrodiction retry against OLMo's published logs (checkpoints in
  hand). Pivot: logs genuinely absent -> COVERAGE-IMPOSSIBLE with evidence.
M-D4 (D4). Recipe-forensics roster probe: does ANY base now have >=2 held-out
  minority-recipe FTs? If yes, unpark W0-10's verdict; if no, record the probe.
M-D5 (D5). Ruscio et al. 2605.16600 claim-level read (quote + location per claim we
  cite); tag predicted-by vs consistent-with. Gate for all result-doc citations.

### Wave 1 — GPU-light science (cap 110 L40S-h)
M-12 (12). **Sink x induction heads** (the semantics bridge; run FIRST in this wave):
  (a) identify gemma-2b induction heads (repeated-random-token prefix-matching score,
  frozen threshold from the standard method); measure per-head q/k input sensitivity
  restricted to sink vs twins. (b) two-clock overlay on the SAME OLMo suite: induction-
  bump step vs crystallization step. (c) resolve conserved-core's waived pos-vs-
  induction discriminator: core-ablation deltas on a position-pure probe vs an
  induction-pure probe (both synthetic, both with positive controls that CAN fail).
  REFUTER: induction heads' read overlap with sink within twin band. Cap 8 L40S-h.
M-G (standing W1-G). **Repair-pi0 readers** (top priority): frozen pi0 re-shell;
  rank-32 per-layer readers U^T h -> text-readout path; COCO-caption + VQA recovery vs
  equal-capacity readers on complement/haar/anti banks vs linear-probe floor vs small
  full-FT ceiling. Reader-capacity dose ladder. pi0.5 re-shell rides along (image-into-
  core discriminator, F8). REFUTER: core readers <= twin readers. Cap 10 L40S-h.
M-Q (standing W1-Q). **Gauge rotation FT**: (i) gamma-fold + rotation function-
  preservation gate (fp32 logit max-abs-diff < 1e-4, the frozen QuaRot check; dry-run
  suite `09_ceq_dryruns` re-run first); (ii) FT rotated-align vs rotated-Hadamard vs
  unrotated, same recipe/seeds: realized core motion + outcomes. THE causal Adam-basis
  test; feeds M-11. REFUTER of TENANT-reading: Hadamard arm moves the sink no more
  than unrotated. Cap 12 L40S-h.
M-A4 (A4). Sink-vs-BOS timing: project sink banks onto EARLY OLMo checkpoints'
  activations; does high activation traffic in sink coordinates predate crystallization?
  Cap 3 L40S-h.
M-2 (2). Ontogeny replication: Pythia suites (>=2 sizes; + any second public suite).
  Windowed consensus Gram; crystallization fraction per cell. REFUTER of "forms late":
  wild variance across families. Cap: CPU-heavy + 4 L40S-h.
M-3 (3). **Muon natural experiment**: mechanical roster search for an open Muon-trained
  base with >=12 key-aligned full-FT derivatives (else: checkpoint-delta variant; else
  record census-impossible with the count). Consensus banks + avoidance + spikiness.
  REFUTER of TENANT-universality: full-strength sink in a Muon-trained base. Cap 6.
M-9b (9). Universality GPU cells on ONE foreign base (Llama-3.2-3B): FUNC-style input
  ablation (load-bearing), B1-style activation share, W1-I-style addressability.
  REFUTERS per cell pre-named (ablation within matched-random band; energy at chance;
  search fails to beat twin-search). Cap 8 L40S-h.
M-B7 (B7). Language-variance anomaly: per-language sink-energy profiles (FLORES pairs,
  existing corpora), variance decomposition vs script/tokenization covariates + twins.
  Cap 3.
M-C4 (C4). Resonance fingerprint: W1-I search on each census base (frozen budget);
  within-family vs cross-family profile stability. REFUTER: profiles no more stable
  within family than across. Cap 6.
M-A2 (A2). **Breathe ceiling**: extend W1-S's gain ladder (16/32/64/128...) until
  damage onset; retention readout added; check REFEREE power-law pickup; the g4-better-
  than-stock anomaly gets its own replication cell (3 seeds). Cap 8 L40S-h.
M-A3 (A3). Settling experiments: per-coordinate Var(g)/m^2 vs subspace-projected
  consistency diagnostic (one FT run, logged per-step); scalar-denominator normalized-
  SGD arm; epsilon-sensitivity check at the suppressed regime. Cap 6.
M-4 (4). **Erosion-curve program** (differential-erosion engineering): FIRST the
  mark-vs-function confound arm (stamps at edit-scale amplitudes; REFUTER of the
  amplitude story: large stamps still die everywhere); THEN erosion rate vs subspace
  write-traffic across >=6 subspaces x >=3 durations x 2 recipes. Deliverable: the
  decay-vs-traffic curve + fit quality. REFUTER of engineering: no monotone
  traffic-erosion relation. Cap 12 L40S-h.
M-E4 (E4). W1-V retry on the damaging recipe (W1-U's 400-step arm): per-example
  gradient-sink alignment scores -> drop top-decile -> retention delta. Cap 4.
M-AB (standing + C5 + E1). ICL chain, four stages, each gating the next: (i) task-
  screening probe (which tasks show real >= pre-set ICL lift on gemma-2b at n with
  power); (ii) context burning (W1-A) + amplifier (W1-B) on the passing task; (iii)
  prompt priming (C5): resonant preamble x ICL amplification — does a sink-exciting
  prefix increase few-shot lift vs matched-length neutral and twin-resonant prefixes?
  (iv) M-E1 adapter stacking if the burner works. REFUTER chain pre-named per stage.
  Cap 10.
M-E2 (E2). Distillation-32: small student, sink-activation matching vs hidden-state vs
  logits at equal budget. Cap 6 L40S-h.
M-E3 (E3). KV-cache quantization base arm + (7c) long-context extension. Cap 6.
M-D2 (D2). Core-relative frame retry: find/train a gemma-1-compatible dictionary
  (options ranked: public gemma-1 SAEs if any; own small SAE on gemma-2b residual;
  else COVERAGE-IMPOSSIBLE with evidence). Cap 6 L40S-h.

### Wave 2 — pretrains + regimes (cap 130 L40S-h; 160M-class, matched budgets, >=2 seeds)
M-10 (10). Registers-in-width, EXACTLY as the queue's math block: switches (a)/(b)/(c)
  ablated independently; adoption curve (principal angles per checkpoint); leverage
  in/out of block; outlier magnitudes; matched-budget loss. REFUTER: adoption at Haar
  band (itself a major result). Cap 40.
M-11 (11). Rotation-equivariant twin, EXACTLY as the queue's math block: the complete
  grid-aware inventory (gamma -> scalar gain; equivariant optimizer [SGD+momentum AND
  one of Shampoo-class/Muon]; dropout off; weight-decay audit; fp rounding declared;
  RoPE commutation verified once numerically). Measurements: leverage spectrum (predict
  flat), max |x_i| distribution, uniform-INT4 ppl gap, and THE SAFETY-RAIL TEST
  (fine-tune both twins identically; predict the equivariant twin takes MORE damage).
  Comparison at equal VALIDATION LOSS, never equal steps. REFUTER of the grid theory:
  spiky structure in the equivariant twin (then the leak hunt IS the result). Cap 45.
M-B2 (B2). Evict-the-core + scrambled-position pretrains (independent switches from
  M-10). Cap 20.
M-B3 (B3). Two-tenants + distillation inheritance (output-only student's own consensus
  sink vs teacher coordinates). Cap 12.
M-B4/B5/B6 (B4,B5,B6). Transplant-at-init; curriculum-REVERSED (quality-late, switch
  point parameterized by measured crystallization); per-batch gradient-sink attribution
  logged during all Wave-2 pretrains (free rider). Cap 16 combined.
M-A5 (A5). Regime probe: flow-matching imitation head (1 LIBERO task, lerobot) + small
  PPO text run: sink motion + highway concentration per regime. Cap 10.

### Wave P — the practical instruments (Register B; cap 60 L40S-h + CPU)
M-C1 (C1). The fine-tune linter: assemble the report pipeline (highway profile, sink
  leak + leak-law forecast, damage forecast via recomputed power law, recipe class,
  nearest-checkpoint). Validation: leave-one-out on the 24 FTs + externals — forecast
  vs realized. GRAD formula: forecasts within pre-set factor beats no-model baseline.
M-C2 (C2). Merge pre-check: highway-collision profile -> predicted TIES-merge damage;
  validate across >=10 pairs/triples of the 24. REFUTER: prediction no better than
  norm-product baseline.
M-C3 (C3). Progressive delivery demo: r-ladder streaming format on ft-vqav2 (+1 more
  FT with valid readout); capability-vs-bytes curve vs own-SVD incumbent.
M-5 (5). Sink-aware gradient compression: data-parallel FT, sink-excluded top-k vs
  naive top-k at matched bandwidth (+ random-excluded control). REFUTER: no convergence
  gain. (Single-node simulation of the communication acceptable; state it.)
M-6 (6). Rate-of-change checkpoint format: spec + end-to-end demo (stable block via
  union-k rotation + leak-law-priced vault + highway motion file); round-trip
  equivalence gates. Uses M-Q's fold machinery.
M-7 (7). Quantization continuation: (a) protection-list replication on Llama/Qwen from
  their banks; (b) composition-failure mechanism (WHY +2.5: interaction localization
  over shared coordinates); (c) rides on M-E3.
M-C7 (C7). Sampled telemetry: 1-in-N ladder; overhead + drift-detection power.
M-C8 (C8). Observatory + basis cards release: full gemma-2b zoo scan (cap raised per
  CPU budget; cutoff logged), family tree, census banks packaged with derivation
  manifests + THIS spec's terminology. CPU-only.
M-C9 (C9). Repair-at-large: ONLY if M-G graduates its REFUTER; 2-3 wild HF models,
  mechanical roster.

## 5. Coverage map (queue item -> arm; the no-stone-unturned contract)

Every queue item 1–12, A1–A7, B1–B7, C1–C9, D1–D7, E1–E6, and all five standing items
maps to exactly one arm above, with these dispositions: A1 (motion-matched controls)
RIDES INSIDE M-4's design (its matched-motion twins ARE the REFEREE successor); E5
(W1-T ladder) stays PARKED (unlock: leak-corrected update-projection built, which is a
named optional sub-arm of M-A3); E6/D7 (robotics charter) remains a post-MERCATOR
director decision — NOT an arm; D6 (propagation) is §8 closeout. The executor's freeze
coverage table enumerates all ~50 cells (arm x planned/pivot/VOID-expected/parked) and
the completion report reproduces it filled. Silent shrinkage = defect.

## 6. Register-B graduation formulas (frozen now)

An instrument graduates iff: beats its named incumbent/baseline on the primary readout
by > bootstrap 95% CI half-width at matched budget, OR ties within CI at <= 1/10 cost
(cost recorded in-row); AND its failure envelope row exists; AND (where it joins a
stack) the relevant interaction cell is measured and not worse than -1 CI. Verdicts:
GRADUATED / NOT-GRADUATED / VOID-underpowered — all recorded outcomes. No G0-style
program gate exists in MERCATOR: waves proceed independently; only M-C9 has a
dependency gate (on M-G).

## 7. Threats-to-validity budget

| Threat | Effect | Mitigation / disclosure |
|---|---|---|
| DARWIN critic overturns an anchor | arms cite dead numbers | Wave K before freeze; amendments journaled |
| Coordinate claims are measurement artifacts | fake grid results | dual-basis reporting rule (§3) |
| Muon/equivariant arms confound optimizer with convergence | fake sink differences | equal-validation-loss matching, never steps |
| Induction-head identification threshold games | bridge overlap inflated | frozen standard method + threshold sweep reported |
| Foreign-family GPU cells are single-base | over-generalization | table cells say "Llama" not "foreign"; scope flags |
| Mark-vs-function unresolved | erosion engineering overclaimed | M-4 runs the confound arm FIRST, gates the curve |
| Predictor validated on the same clouds that defined banks | circularity | predictor uses BASE-model gradients only; document independence; held-out family cell |
| Adapter/merge contamination in new rosters | rank artifacts (k_proj lesson) | is_adapter/is_merge/rank flags; numerical-rank row per Gram |
| Small-pretrain scale (160M) | grid-axis results may not scale | scope: "at 160M"; one 410M replication of the headline cell if caps allow (degradation order says drop it first) |
| ~50 arms multiplicity | luck patterns | registers; per-arm frozen formulas; director mining labeled hypothesis-to-kill |

## 8. Runbook (strict order)

1. Worktree + queue-file copy + spec-fork diff. 2. Wave K (DARWIN critic + fold;
amendments). 3. Reuse-ledger verification (§11) + weight-free dry-runs of every NEW pure
instrument (M-B1 row-space Gram; M-8 predictor statistics; M-12a head-restriction
measure; M-4 erosion fitters; M-10/11 architecture switches on toy nets; M-6 round-trip)
+ re-run `09_ceq_dryruns` 8/8. 4. Freeze (tag+SHA+UTC; coverage table; Wave-0
expected-pattern rows). 5. Wave 0. 6. Battery/base_ppl preflights + offline gates for
GPU pipelines. 7. Waves 1 -> 2 -> P (dependency edges: M-12 first in W1; M-Q before
M-11; M-AB before M-E1; M-G before M-C9; M-4 confound arm before curve). 8. Figures +
coverage + surprise log + defect ledger. 9. MERCATOR critic pass -> fold -> regenerate
-> completion report. 10. Closeout propagation (D6): gradient-sink terminology into
RESEARCH_INDEX + CURIOSITY + result doc; queue-file disposition update.

## 9. Artifacts (`s3://pg-lineage-769063704696/mercator/`)

`out/atlas.parquet` (one table, schema §3) · `out/vectors/` · `out/banks/` (output-side
+ foreign + Muon-base banks) · **`out/universality_table.parquet` + rendered
`UNIVERSALITY.md`** (property x family, every cell measured/pending/refuted — a
first-class deliverable, not a figure) · `out/graduation.parquet` ·
`out/surprise_log.parquet` · `out/predictor/` (M-8 address predictions per base) ·
`out/manifest.json` (models, corpora, incumbents, content hashes) · `out/gates.json` ·
`out/figures/` (complete-sweep standard) · `out/defect_ledger.md` · journal + this spec
+ the queue file. Incremental sync per arm.

## 10. Compute budget (L40S-hours; g6e fleet, 4 concurrent)

Wave 0 <= 6 r7i-days + 4 L40S-h · Wave 1 <= 110 · Wave 2 <= 130 · Wave P <= 60 + CPU ·
**Curiosity reserve 25 L40S-h** (curiosity extensions + surprise follow-ups ONLY; never
to rescue a GRAD arm). Total cap ~330 L40S-h. Each cap binds per arm as stated; named
degradation orders per arm (default: drop seeds, then drop the largest-model cell,
journaled). Wall-clock: ~2 weeks of 4-concurrent fleet; multi-session expected — waves
are the handoff seams, journal + coverage table the handoff state.

## 11. Reuse ledger (verify every line against tree/S3 AT FREEZE)

| Surface | Location | Status |
|---|---|---|
| DARWIN harnesses: darwin_train (ExactAdam, LoRA), quantization arms, census pipeline, figure/atlas assembly, launch stamper, readout-validity gate | mercator worktree copies from darwin worktree (`science/darwin` @ its final commit) | REUSED — the per-arm cost collapse this program is priced on |
| HUMBOLDT projector/twins/corpora | S3 + darwin copies | REUSED (G2/G3-style anchors) |
| Banks (all families, wide banks) | S3 `humboldt/banks/`, `darwin/banks/` | REUSED — G1 bit-identity sample |
| `09_ceq_dryruns` suite | `research/2026-08-12_darwin_ideation_record/09_ceq_dryruns/` | REUSED — re-run 8/8 pre-freeze |
| battery + bootstrap_S_ci + compute_baselines | `infra/pg/battery_tasks.py`, `scripts/compute_baselines.py` | REUSED — verify signatures |
| LACUNA re-shell, lerobot harness | `infra/pg/lacuna_*.py`, `infra/pg/ctrliface_lerobot.py` | REUSED — verify repo ids live |
| REFEREE/TENANT/ERLANGEN artifacts | S3 per result docs | REUSED — recompute anchors (M-A7 first) |
| NEW instruments | M-B1 row-Gram · M-8 predictor · M-12 head-restriction + probes · M-4 erosion fitters · M-10/11 architecture switches + equivariant-optimizer wrappers · M-6 format round-trip · M-5 compression hook · M-C1/C2 assemblers | NEW — weight-free dry-run each, pre-freeze |
| Incumbent impls | pip-pinned in manifest | versions logged; default recipes; equal tuning budget per side |

## 12. References

House artifacts inline. External methods entering ANY result doc require claim-level
cite-verification (M-D5 covers Ruscio; the induction-heads source papers and DOME get
the same treatment inside M-12/M-A6). No external number is a baseline anywhere.
