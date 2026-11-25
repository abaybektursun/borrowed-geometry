# Weight-Delta Instrument Index — COMPREHENSIVE WORKING EDITION

**Question this index serves:** as a base model is fine-tuned 1 → n times, what can we
*measure* about the weight delta ΔW = W_n − W_0 (and the sequence W_0 → W_1 → … → W_n)?

**Edition:** MERGED — comprehensive edition (literature cutoff 2026-08-21) ∪ deterministic
repo sweep (2026-08-22). Neither parent is a superset of the other.

**Status (revised 2026-08-22 after the 10-agent completeness audit — PART X):**
**TAXONOMY-BROKEN / LITERATURE-VERIFIED-WITH-CORRECTIONS / REPO-SWEEP-INCOMPLETE / NOT FROZEN.**

> ### Read this before quoting any number from this index
>
> A divide-and-conquer audit was run against this index precisely because a single agent context
> is unreliable. It falsified three of the index's own headline claims. All are corrected in
> place below; none has been smoothed over.
>
> | Claim as originally written | Status | Corrected |
> |---|---|---|
> | "Union of slices = universe" (Method §2) | **FALSE** | 293 of 1,408 `.py` files (20.8%) were in **no slice** — 187 in `infra/vast/parallax/` alone |
> | "~1,900 distinct measurement instruments" | **Inflated 35–50%** | **≈1,000–1,250** distinct instruments; point estimate **~1,150** |
> | "TAXONOMY-COMPLETE" (closure audit passed) | **UNFALSIFIABLE as stated** | 3 classes of observable have no home (inverse/decoding, non-additive delta objects, structural delta) |
>
> Completeness against the JSON-key net, once pulled: **47% at family level.** PART IV listed
> seven P0/P1 "gaps" that this repo has **implemented and banked**.
>
> **Audit complete: 10 of 10 agents returned.** Two further findings that change how to read this
> document:
>
> - **PART I has no status axis.** It lists IMPLEMENTED, PROPOSED-ONLY (specified but **never
>   built**), and RETIRED (built, then killed by its own control) instruments as though all exist.
>   Several PROPOSED-ONLY items are *pre-registered primaries* that never ran — including the
>   function-ranked reuse basis, whose energy-ranked substitute is what actually ran everywhere.
> - **The index's own question is its least-instrumented part.** Almost every PART I instrument is
>   defined on a *pair* `(W_0, W_n)`, not a *sequence*. The three richest sequence-native
>   instruments — route-before-spread, operator drift, and the recovery surface — are
>   **PROPOSED-ONLY and were never built**, and the map's two dynamics cells are
>   `rule_selected_out`. See §X.A1.

### Provenance and what each parent contributed

| Parent | Completeness claim | Contributed |
|---|---|---|
| Comprehensive edition | **Taxonomic** — every mathematically distinct observable has a place (primitive closure audit) | The measurement contract, the closure audit, classes I.H/I.I as first-class, literature families L1–L13, the definitional collision registry, the minimum battery, the result schema, freeze criteria |
| Deterministic sweep | ~~**Enumerative** — mechanical disjoint partition over 1,832 files~~ **DISJOINT BUT NOT EXHAUSTIVE (audit B1): 1,115 of 1,408 `.py` files assigned; 20.8% unassigned** + a 13,114-key JSON cross-check | Repo coverage and its exact gaps, **Part III (retired/refuted instruments)**, the empirical in-repo collision registry with `file:line`, the instrument-validation gap |

The two completeness claims are different and neither substitutes for the other: a closed
taxonomy does not prove we found every implementation, and an exhaustive file sweep cannot
prove the taxonomy has no missing category.

**The audit's verdict on both:** the taxonomic claim was *unfalsifiable* (class names broad,
definitions narrow, and the audit was run against the names — with class H absorbing 42 of 42
rows in §II.L7); the enumerative claim was *disjointness mistaken for exhaustiveness*. Neither
parent's completeness claim survives as written. What survives is the content, and the content is
now the largest verified instrument index in the program — with its own error bars stated.

### Verification performed on the comprehensive edition before merging

Because this program's own record names *fabricated citation* and *inverted citation* as
failure modes, the incoming edition was checked at the artifact rather than merged on trust:

- **arXiv IDs: 16 of 16 sampled resolve to real papers with matching titles** (batch-queried
  against the arXiv API; the sample targeted the unfamiliar recent preprints, where
  fabrication risk is highest, not the classics). A further ~40 classic IDs were confirmed
  against direct knowledge — EWC 1612.00796, MAS 1711.09601, A-GEM 1812.00420, Task2Vec
  1902.03545, TracIn 2002.08484, WoodFisher 2004.14340, Data Shapley 1904.02868, SparseGPT,
  GPTQ, ACDC, Knowledge Neurons, Git Re-Basin, LoRA, Task Arithmetic — all correct.
- **Repo `file:line` anchors: 66 of 67 resolve to a definition.** The one exception,
  `scripts/head_ablation.py:64` (loop at `:106`), points at the per-head ablation loop inside `run_ablation`
  (which begins at `:64`) — imprecise, not wrong, and inherited from the sweep's own index.
- **127 rows are self-labeled `INDEX-DERIVED`**, i.e. closure instruments proposed by the
  index rather than claims extracted from a paper. That labeling is honest and is preserved.

**Source caution (retained):** 2025–2026 arXiv rows are preprints unless a venue is stated.
Numerical claims copied from them should be independently reproduced before being treated as
facts. Formula-level verification of every recent preprint remains outstanding.

**Meaning of “comprehensive” here:**

1. Every mathematically distinct kind of observable has a place in the A–K taxonomy.
2. Every major adjacent literature that supplies a usable instrument is represented.
3. Sequence-native quantities for `1 → n` are explicit rather than inferred from endpoint pairs.
4. Every named external instrument carries a paper source; rows marked **INDEX-DERIVED**
   are closure instruments proposed by this index rather than claims extracted from a paper.
5. “Comprehensive” does **not** mean immutable. New papers, architectures, symmetries, and
   repo tools can still add instruments without changing the taxonomy spine.

**Source caution:** 2025–2026 arXiv rows are preprints unless a venue is stated. Numerical
claims copied from them should be independently reproduced before being treated as facts.

**Scope rule for inclusion:** any instrument that takes model *weights* (or a pair/sequence
of checkpoints) as input, plus the adjacent function-space and behavioral instruments we
use to interpret weight deltas. Each entry must carry its **source** — `file:line` for
ours, paper + venue/arXiv id for external.

---

## Method (how completeness is enforced)

Agent attention is lossy, so coverage is enforced mechanically, not by recall:

1. **Deterministic file universe.** Every `.py` under `infra/`, `scripts/`, `src/`, `ntm/`,
   `tests/` (1408 files) and every `.md` under `studies/`, `infra/`, `docs/`, `results/`,
   `research/`, `papers/` (424 files) enumerated to
   `scratchpad/toolindex/ALL_PY.txt` / `ALL_MD.txt`.
2. **Disjoint partition.** That universe is split into 15 non-overlapping slices
   (`R_*.txt`), each assigned to exactly one sweeper. ~~Union of slices = universe.~~
   > ⚠️ **THIS CLAIM IS FALSE — falsified by audit B1 and verified by the lead.** The slices are
   > mutually disjoint, but their union is **1,115 of 1,408** `.py` files: **293 files (20.8%) were
   > enumerated in `ALL_PY.txt` and assigned to no slice at all** — 187 in `infra/vast/parallax/`,
   > 40 in `infra/*.py` (including `infra/modal_pg_w3.py`), 22 in `infra/vast/`, 17 in
   > `infra/experiments_tier1/`, 10 in `infra/vast/cells/`, 10 in `infra/aws_parallax/`. The
   > coverage guarantee was a *disjointness* guarantee misread as an *exhaustiveness* guarantee.
   > This is the single largest defect in the sweep, and it is the index's own error, not an
   > agent's.
3. **Independent cross-check corpus.** All 13,114 unique JSON keys across 1,806 result
   files (`all_json_keys.tsv`) + all 7,705 `def` names (`all_defs.txt`). Any measured
   quantity that reached an artifact has a key here; any tool the sweepers miss shows up
   as an unexplained key family. This is the anti-miss net.
4. **Literature wave.** Deep-technical query families, papers actually read, tools extracted.
5. **Reconciliation.** Every JSON key family must map to an indexed tool, or be explicitly
   marked non-measurement (provenance/config/cost).
6. **Primitive closure audit.** Every scalar/vector/matrix/subspace/time-series/intervention
   primitive in the measurement contract must have at least one indexed instrument or an
   explicit gap.
7. **Sequence audit.** Every endpoint quantity is checked for a local-hop, cumulative-prefix,
   all-pairs, order, and horizon analogue.
8. **Invariance audit.** Every weight-space statistic is classified by permutation, sign,
   scale, rotation, LoRA-factor, residual-gauge, and dtype sensitivity.
9. **Cost audit.** Instruments are tagged weights-only / forward / gradient / HVP / intervention /
   retraining so a minimum viable battery can be chosen without silently changing the claim.
10. **Collision audit.** Reused names such as effective rank, overlap, forgetting, CKA, and
    relative norm are canonicalized or suffix-qualified before reconciliation.


### Sweep partition (status)

**Repo sweep: 14 of 15 slices returned, 1,760 of 1,832 *assigned* files covered (96.1%).**
> ⚠️ **Corrected by audit B1:** 96.1% is coverage *of the partition*, not of the repo. Against the
> enumerated `.py` universe the true figure is **1,115/1,408 assigned → ~79% enumerated, and 47%
> complete at the JSON-key family level.** See §X.B1.

| Slice | Content | Files | Status |
|---|---|---|---|
| R_pg_part_1..4 | `infra/pg/*.py` core libraries | 162 | ✅ 162/162 |
| R_jobs_part_1..5 | `infra/aws_pg/jobs/*.py` | 557 | ✅ 557/557 |
| R_vast | `infra/vast/**`, `aws_parallax`, `experiments_tier1` (PARALLAX) | 321 | ✅ (209 confirmed pure-infrastructure) |
| R_scripts_src | `scripts/`, `src/`, `ntm/` | 204 | ✅ 204/204 |
| R_tests | all test suites (test names encode tool semantics) | 192 | ✅ 192/192 |
| R_md_part_2..3 | `studies/**/*.md` research reports | 244 | ✅ 244/244 |
| R_md_part_1 | `studies/**/*.md` research reports | 122 | ❌ **agent died on the usage limit — never swept** |
| Lead-covered | 58 `.md` outside `studies/` (the partition audit caught these) | 58 | ✅ |
| JSON keys | 13,114 keys / 1,806 files → 1,371 measurement stems | — | ✅ cross-check corpus built |
| Literature | 12 query families dispatched by the sweep | — | 6 returned · 6 died on the usage limit |
| Literature | L1–L13 as merged from the comprehensive edition | — | ✅ covers all 6 lost families and more |

**Two standing gaps, stated plainly.** (1) `R_md_part_1` — 122 of the *earliest* research
documents were enumerated but never swept, so Part III's retired-instrument catalogue is
incomplete at the early end; the file list is at `tool_index_raw/R_md_part_1.txt`.
(2) The repo inventory is enumeratively verified but the *literature* families L4, L6–L13
were written from the comprehensive edition rather than from this sweep's own agents, so
their formula-level detail carries that edition's stated caution, not this sweep's
artifact-level verification. See the verification record in the header.

### Cross-cutting sweep finding — empirical name collisions in *our* code

Distinct from the field-wide definitional registry in Part VI: these identifiers name
**different instruments inside this repository**, so grep counts on them are contaminated
and anyone joining banked JSON across programs can silently compare unlike objects.

| Name | Distinct meanings in this repo |
|---|---|
| `paired_delta_ci` | 3 — unpaired item boot (`lm_steering.py:334`) / paired mean-delta on cells (`mendel_core.py:291`) / paired **median** of Δn* (`quorum_core.py:226`) |
| `subspace_overlap` | 2 normalizations — `÷k` (`savb.py:45`, `tenant_core.py:57`, `tessera_core.py:91`) vs `÷min(k_a,k_b)` (`w8_weight_activation.py:63`); identical only at equal rank |
| `recon_residual` | 2 — dictionary reconstruction (`w13_decomp.py:152`) vs in-span projector identity (`w15_carrier.py:201`) |
| `participation_ratio` | 2 estimands — `(Σσ)²/Σσ²` on singular values (`weight_diff.py:48`) vs `(tr H)²/tr(H²)` on an operator (`specter_core.py:417`) |
| `f_perp` | 2 objects — raw-ΔW out-of-span (W12) vs install-gradient out-of-span (W15). **This conflation produced a retracted headline** |
| `BlockAdam` | 2 — role-sliced reserved block (`mercator_arch.py:399`) vs contiguous coordinate blocks (`mercator_pretrain.py:42`) |
| `sink_energy_share` | 2 — activation-covariance trace share (`mendel_core.py:548`) vs gradient column share (`mercator_compress.py:103`) |
| `onset_step` | 2 — frac-of-rise (`mercator_induction.py:139`) vs half-of-step-0 (`plenum_core.py:365`) |
| `spearman` | 3 — tie-corrected, un-tie-corrected, and one written specifically to override the un-corrected harness value (`w8_figures_extra.py:126`) |
| Haar generators | **5** separate implementations across 4 programs (`haar_frames`, `haar_subspace`, `random_orthonormal`, `random_rotation`, `haar_basis`) |

### Instrument-validation gap (from the test-suite sweep, 192 files)

The most direct ΔW instruments are the **least** validated. `weight_diff.compute_weight_diff`,
all of `w8_weight_activation.py` (ΔW-vs-base subspace overlap, Δ spectrum, Δ energy in the
base subspace), and most of `diff_metrics.py` have **no test of any kind**. 424 public
functions computing a scientific quantity are untested. Two structural consequences:

- Four *named planted-recovery helpers* — `diff_metrics.recovered_planted_cosine:190`,
  `recovered_planted_subspace:202`, `w13_decomp.plant_lowrank:159`, `atom_recovery:186` —
  exist to certify other instruments and are **themselves uncertified**. A silent bug there
  makes a planted-recovery certification pass vacuously.
- ~40 `adjudicate_*` / `*_verdict` rules have no branch-reachability test, which is this
  program's own house standard everywhere it *is* applied.

`infra/pg/test_conflux_core.py` is named like a test file but contains zero `def test_`
functions — it is an in-band `dry_run_gate()`. Pytest collects nothing from it, so the 14
CONFLUX instruments it exercises cannot regress in CI.

---

## Taxonomy spine — what there IS to measure about ΔW

Every tool in Parts I and II has one primary class and may carry secondary classes. The
taxonomy is the answer to "what *can* be measured"; the tools are the instruments that measure it.

| # | Class | The question it answers |
|---|---|---|
| A | **Magnitude** | How big is the change? (absolute, relative, per-layer, per-matrix) |
| B | **Orientation vs. the base** | Where does ΔW point relative to W_0's existing structure? (in-span vs out-of-span, alignment with pretrained singular directions) |
| C | **Spectral / rank structure** | What is ΔW's own shape? (rank, spectrum, anisotropy, concentration) |
| D | **Localization** | *Where* does the change live? (layer, matrix type, head, neuron, coordinate) |
| E | **Redundancy / compressibility** | How much of ΔW is actually load-bearing? (bits, sparsity, minimal rank at fixed behavior) |
| F | **Relations among multiple deltas** | For n>1: do deltas interfere, overlap, commute, compose, or cancel? |
| G | **Path / trajectory** | Properties of the *sequence* W_0→…→W_n, not the endpoint (path length vs displacement, dimensionality, drift rate, saturation) |
| H | **Function-space consequence** | What the delta *does* — representation/behavior change |
| I | **Causal / interventional** | Instruments that edit the weights and measure the consequence (ablate, graft, transplant, clamp, project out, relearn) |
| J | **Statistical controls & nulls** | The matched-null, permutation, and CI machinery without which none of A–I is a claim |
| K | **Gauge / symmetry caveats** | Which naive ΔW metric is invalidated by permutation, scaling, and rotation symmetry |

*Note for our program: classes F and G are the ones the "1 → n" framing actually asks about.
They were the thinnest parts of the original working file and remain the highest-priority
implementation and validation gap even after this literature expansion.*

---

## Measurement contract — axes every result must declare

| Axis | Allowed values / question | Classes |
|---|---|---|
| **Normalization declaration** (added by audit C3) | Every entropy / effective-rank / participation-ratio number MUST state its convention: spectral-entropy over `σ` · energy over `σ²` · stable rank `‖·‖²_F/σ₁²` · leverage-PR · operator-PR. These are **different estimands that share a name**, and §X.D2 confirms at least 4 reach JSON under the single key `participation_ratio` | C/E/J |
| Reference state | `W_n`; endpoint `Δ_{0→n}=W_n−W_0`; local hop `δ_n=W_n−W_{n−1}`; centered family delta; gauge-aligned delta | A/B/F/G/K |
| Object | Weights, deltas, optimizer state, gradients, curvature/Fisher/NTK, activations, logits, behavior | A–K |
| Granularity | Whole model → stage → layer → matrix type → head/expert/neuron → row/column → coordinate → singular component | A/C/D |
| Matrix side | Input/right geometry, output/left geometry, or a two-sided bilinear frame; never silently substitute one for another | B/C/D/K |
| Sequence aggregation | Endpoint, per-hop distribution, cumulative sum, sliding window, prefix, suffix, branch, task order, or all-pairs matrix | F/G |
| Conditioning variables | Task, dataset, prompt family, seed, optimizer, learning rate, step count, batch order, architecture, precision | F/G/J |
| Metric geometry | Euclidean, angular, Grassmann, spectral, Bures–Wasserstein, Fisher/Hessian, kernel, function-space | A/B/C/F/H/K |
| Normalization | Absolute, relative to base, relative to update, per-parameter, per-rank, per-token, chance-normalized, or metric-normalized | A/J/K |
| Null/reference | Isotropic, norm-matched, spectrum-matched, energy-matched, leverage-matched, unrelated-fine-tune, temporal, or gauge-orbit | J/K |
| Uncertainty unit | Examples, seeds, tasks, matrices, checkpoints, or training blocks; the resampling unit must match the claim | J |
| Invariance | Permutation, sign, scale, rotation, LoRA-factor basis, residual-stream gauge, dtype/storage convention | K |
| Cost tier | Weights only; forward pass; gradients/JVP/VJP; HVP/Fisher; intervention; retraining | all |
| Source status | Repo implementation, verified paper equation, paper-reported statistic, benchmark convention, or INDEX-DERIVED closure | all |

A number without these fields is not yet an instrument result. In particular, “cosine,”
“effective rank,” “overlap,” “forgetting,” and “relative norm” each have multiple
non-equivalent definitions; Part V records the collision registry.


### Primitive closure audit

| Primitive family | What must be representable | Class |
|---|---|---|
| Scalar size and moments | `L0/L1/L2/L∞`, RMS, max, quantiles, mean, variance, skewness, kurtosis, tail index | A/C/D |
| Row/column/block profiles | Norm, energy, support, entropy, leverage, and heavy-tail profiles on every architectural grouping | A/C/D |
| Angular and bilinear | Cosine, raw inner product, signed alignment, gain/routing terms, canonical correlations | B/F |
| Spectral | Singular/eigen spectra, gaps, condition number, stable/effective/numerical rank, spectral entropy, concentration | C |
| Subspace | Projection energy, principal angles, chordal/geodesic distance, intersection/union rank, Grassmann means | B/F/G |
| Support and code | Mask density, overlap, sign agreement, sparse codes, low-rank-plus-sparse, quantization and description length | D/E/F |
| Distributional family geometry | Pairwise delta Gram, covariance operators, Fréchet/Bures means, clustering, tree and graph structure | F |
| Temporal | Path length, turning, curvature, autocorrelation, diffusion, change points, convergence, hysteresis, order effects | G |
| Function space | Logits, distributions, margins, calibration, representations, Jacobians, kernels, task behavior | H |
| Causal | Remove, scale, rotate, project, transplant, reorder, retrain, relearn; measure dose–response and interactions | I |
| Statistical validity | Null construction, uncertainty, power, reliability, multiplicity, sensitivity, approximation fidelity | J |
| Quotient / gauge | Align or quotient exact symmetries before interpreting coordinate-space movement | K |

---

## PART I — Tools we have used (repo)

### I.0 — Lead-covered slice (the 58 `.md` files outside `studies/`, unassigned by the partition)

Caught by the partition audit: `ALL_MD.txt` minus `R_studies_md.txt` left 58 files with no
sweeper. Of these, 21 PARALLAX audit files are pure infrastructure (provisioning/credential
disclosures — no scientific quantity). The rest yielded the following.

**From the 7 retired-era diagnostics reports (`results/diagnostics/*/REPORT.md`)** — historical
NTM/borrowed-geometry layer, low attention today, but real instruments:

| Tool | What it measures | Class | Source |
|---|---|---|---|
| Interface-invariant control CCA | CCA between two models' projections `z_s = H_s·U_s[:,:5]` on *the same* inputs — tests "same computation under reparametrization" | H | `results/diagnostics/control_decode/REPORT.md` |
| Matched-rank random-subspace chance level | Chance baseline for any subspace-overlap claim, at equal rank | J | same |
| State-shuffle null | Destroys input↔representation pairing; isolates state-locking | J | same |
| R² decode profile + profile Spearman | Which task variables a subspace linearly exposes, and whether two models rank them alike | H | same |
| Subspace overlap `(1/k)‖Uᵀ V‖_F²` with chance `k/d` | Shared-direction fraction between two k-subspaces | B | `results/diagnostics/control_subspace/REPORT.md` |
| Consensus subspace dimension | # directions surviving an average-projector eigenvalue threshold (0.7) across seeds | F | same |
| π-Jacobian control subspace | SVD of the policy Jacobian → the directions the readout is actually sensitive to | D | same |
| Complement-projection rollout ablation | Remove `U_s` during rollout vs matched-rank random — the causal test that a subspace *is* the control object | I | same |
| Destroy-direction ratio `df = mean(R_real)/mean(R_rand)` | Whether the task gradient destroys the borrowed Gram more than a random step of equal size | B/I | `results/diagnostics/destroy_direction/REPORT.md` |
| Participation ratio over per-head importance | Diffuse vs localized: PR/n_heads | D | `results/diagnostics/head_ablation/REPORT.md` |
| Matched-norm ablate-vs-random paired difference | Direction-specific damage at equal perturbation magnitude | I/J | `results/diagnostics/fragility_null/REPORT.md` |
| Perturbation dose–response curve | Success drop vs perturbation norm (0.5×…5×) — separates direction-carried from magnitude-carried | I | same |
| Metric-agreement Spearman matrix | Cross-validates 4 importance rankings against closed-loop truth; **this is how `\|ΔV\|` was invalidated as a free proxy** | J | `results/diagnostics/horizon_importance/REPORT.md` |
| Norm-confound check | Spearman(importance, head-output-norm) — guards against the importance-is-just-norm artifact | J | `results/diagnostics/head_ablation/REPORT.md` |
| Ridge probe with held-out λ + shuffle null + JL-256 cross-check | Linear accessibility of a quantity from a substrate, with leakage control | H | `results/diagnostics/transfer_mechanism/REPORT.md` |

**From the 4 frozen pre-registrations (`infra/aws_pg/jobs/*_spec_frozen.md`)** — these name the
instrument surface each program *contracted* to use (implementations are being swept separately):

ATLAS/SPECTER/CARRY/HANDLE reuse surface — `accumulate_sigma`, `eig_bands`, `band_projector`,
`removed_energy_fraction`, `energy_alignment`, `energy_dispersion`, `sample_level_set`,
`haar_frames`, `principal_angles`, `n_eff_from_attention`, `band_profile`,
`lazy_training_reference`, `random_write_reference`, `form_alignment`, `saturation_guard`,
`rmsnorm_jacobian`, `rope_freqs`/`rope_rotate`/`plane_vector`/`dirichlet_retention`,
`delta_postrope_coherent`, `channel_delta_fn`, `GateCensus`, `d_eff_from_damages`,
`calibrate_d_eff`, `subband_pool`, `atlas_fit` (cell grammar, isotone link, adversarial
selection, sealed scoring), `atlas_bingham` (exact Grassmann–Bingham sampler),
`project_delta(dW, U, mtype)` (side-aware ΔW projection), `ppl_gate`, `eval_pg1` soft-accuracy
with scramble dead floor.

**RETIRED WITH A REASON (highest-value entry in this section):**
`carry_spec_frozen.md` §0.5 records that the **K-FAC path is INVALID (fidelity ρ = 0.103 against
direct quadratic forms) and must not be used**; the gated spectral completion path is the valid
one (ρ = 0.927). A curvature instrument the field uses by default is, in our setting, measured
and rejected — with the fidelity check that rejected it.

### I.0b — The Paper-1 instrument set (`papers/highenergy-lowgain/DRAFT.md`)

This is the program's own canonical answer to the user's question, and it is built on an
**n-fine-tune family**, so it belongs at the top of the index.

| Tool | Definition | Class | Why it matters for 1→n |
|---|---|---|---|
| **Consensus Gram over a fine-tune family** → bottom-k subspace ("the band" / conserved core) | Take each fine-tune's ΔW, form the consensus Gram over the family, take the bottom-k input subspace: the directions *the whole family agrees not to write* | F | This is a genuine n-model instrument — it needs the whole family, not a pair |
| **Census band** | Same finder applied to a single model's activation statistics | B | The n=1 degenerate case of the above; lets you ask whether the family band was already there at n=0 |
| **Reader gain** `‖WU‖_F²/k`, relative to random | Downstream gain applied to a subspace — **computable from weights alone, no forward pass** | B | A pure weight-space readout; cheap to track across every n |
| **Deletion cost** | Δppl / ΔNLL under `x ↦ (I − UUᵀ)x` | H/I | Function-space price of a weight-space object |
| **Energy share** | Fraction of layer input activation energy inside the subspace | H | The quantity the nulls must be matched on |
| **Write fraction into the band** | Fraction of a fine-tune's faculty-relevant write landing in the band, vs random and vs energy-matched | F | Per-fine-tune, so it yields a *distribution over n* |
| **Gradient-share ÷ motion-share ratio** | Gradient enters at ~16×, displacement leaves at ~0.2× → ~80× separation | G | Separates *what the optimizer is offered* from *what it takes* |
| **Optimizer-swap intervention** | Same weights, same data, AdamW vs convergence-gated SGD; measure displacement ratio | G/I | The causal test that the suppression is optimizational, not geometric |
| **Effective rank + relative Frobenius norm of a hop's write** | e.g. rewrite of 0.94 of own Frobenius norm at eff. rank ≈1181 | A/C | The two headline scalars for "how big and how spread is this ΔW" |
| **Traffic null** | Predicts address overlap from inherited activation statistics alone | J | Kills the naive "conservation" reading — inherited traffic can re-derive avoidance with no conservation law |
| **Matched-rotation null** (z per weight matrix) | Rotation-matched random subspace reference | J | The default null the program uses on 79 weight matrices |
| **Energy-matched null** | Random subspace *scaled to remove the same activation energy* | J | **The control that inverted the program's own headline result** |
| **Spectrum-matched null** | Sign-randomization in the activation eigenbasis — preserves removed energy *and* spectral placement | J | The stricter second step of the two-step repricing protocol |
| **Positive control / floor anchors** | Top-energy coordinates (expensive) and bottom-σ weight null space (≈0) | J | Bounds the scale at both ends |
| **Dose ladder at matched realized motion** | Perturb along a dose ladder holding realized motion within ±3%; Spearman monotonicity | I | Distinguishes "dead" from "read weakly" |
| **Overlap vs chance against W's own singular subspaces** | Band vs bottom-32 right-singular subspace (2.4× chance) and vs top-32 (below chance) | B | Locates ΔW's avoided subspace *within the base model's own spectrum* |

**The two-step repricing protocol** (§8 of the draft) is itself the most transferable tool here:
*match the null on removed energy, then match spectral placement; a "×-above-random" claim that
has passed neither step is unpriced.* Their own audit found **24 landed instances** of that
failure in this program's record, 13 of them activation-side.

### I.A — MAGNITUDE of ΔW (how big is the change)

| Tool | Definition | Source |
|---|---|---|
| `_rel_frob` / relative Frobenius | `‖ΔW‖_F / ‖W_base‖_F`, fp64 | `infra/pg/pi0_port.py:48` |
| `compute_weight_diff` | Per-tensor ΔW pipeline: rel-Frobenius, eff-rank, top-5 σ, zero-base flagging, aggregation by module type; `assert_zero` is the N1 identity control | `infra/pg/weight_diff.py:67` |
| `l2_to_base` | `‖W_unit − W_base‖_F` accumulated fp32 over shared 2-D decoder keys, key-set equality asserted | `infra/pg/savb.py:52` |
| `delta_frob` / `frob` | `‖A−B‖_F`, the magnitude-match readout | `infra/pg/latmech.py:141,147` |
| `column_write_energy` | Per-input-coordinate write energy of one hop: `e_j = ‖ΔW[:,j]‖²/‖ΔW‖²_F` | `infra/pg/mendel_transport.py:63` |
| `fine_tune_write_energy_fro2` | Per-(layer,type) write magnitude across a 24-FT cloud, with CI | `infra/aws_pg/jobs/darwin_w0_gram.py:192` |
| `dw_norm_lm` | Median rel-Frobenius of the LM component per unit — the law-fit's magnitude regressor | `infra/aws_pg/jobs/plenum_census.py:337` |
| `motion_fraction` | `‖dW U‖²_F/‖dW‖²_F` — realized motion inside a bank, normalized by the *update*, not by weight energy | `infra/pg/darwin_train.py:199` |
| `displacement map` (relative L2 + cosine, fp64 chunked) | `‖ΔW‖/‖W_parent‖` and `cos(W_parent, W_child)`, threshold-free, no fp32 copy materialized | `infra/vast/parallax/genealogy_weights.py:58,79` |
| `per_module_weight_norms` + drift-vs-init | `drift[k] = ‖W_step‖ − ‖W_init‖` per module group at every eval | `src/instrument.py:97`, drift at `:364` |
| `analyze_instr` relative drift | `‖w_step − w_init‖/‖w_init‖` per module, over a run | `scripts/analyze_instr.py` |
| `selection_norm` | `√(Σ_{i∈idx} σ_i²)` — the magnitude-confound guard for any "this ordering is better" claim | `infra/pg/w15_carrier.py:145` |

### I.B — ORIENTATION of ΔW relative to the base (the crux class)

| Tool | Definition | Source |
|---|---|---|
| **`consensus_gram`** | `G = Σ_i ΔW_iᵀΔW_i / ‖ΔW_i‖²_F` over a family — the jointly-touched/avoided input geometry. **The program's central n-model instrument.** | `infra/pg/tessera_core.py:186`, `infra/pg/comwrite_core.py:57` |
| `stream_row_grams` | Output-side consensus Gram `G_out = Σ ΔW_iΔW_iᵀ/‖ΔW_i‖²_F`, streamed fp64, trace normalization asserted | `infra/pg/mercator_rowgram.py:85` |
| `u_wr` / core-k / anti-k banks | Top-k eigvecs (consensus write) and bottom-k eigvecs (consensus avoid) of the consensus Gram | `infra/pg/comwrite_core.py:81`, `infra/aws_pg/jobs/copernicus_a1_banks.py:97` |
| `bottom_k_mean` / `core_verdict` | Mean of k smallest consensus-Gram eigenvalues + CORE-BEYOND-NULL / ABOVE-NULL / INSIDE-NULL (both tails named) | `infra/pg/tessera_core.py:203,210` |
| `energy_fraction` / `write_fraction` | `‖P_U(ΔW)‖²_F/‖ΔW‖²_F` on the residual-facing side; chance floor `k/d` | `infra/pg/comwrite_core.py:116`, `infra/pg/endow_writefrac.py:19` |
| `delta_energy_in_base_subspace` | `‖P_r^{W0}·ΔW‖²_F/‖ΔW‖²_F` swept over r vs the exact isotropic null r/out — "does ΔW live inside the span W₀ spans?" | `infra/pg/w8_weight_activation.py:300` |
| `delta_vs_base_subspace_overlap` | Strict variant: overlap of top-k(ΔW) output directions with top-k(W_before) vs a Frobenius-matched random-ΔW null | `infra/pg/w8_weight_activation.py:224` |
| **`decompose` → `E_gain`, `C_route`, `f_perp`** | `M = UᵀΔW V` in W_before's SVD frame: gain = ‖diag M‖², routing = ‖offdiag M‖², out-of-span = ‖ΔW‖²−‖M‖². The cleanest three-way split of ΔW relative to the base. | `infra/pg/gain_routing.py:67,107,108,140` |
| `principal_survival` / `overlap_at_rank` | Top-r principal-subspace survival through a fine-tune (mean cos² principal angles, left+right) | `infra/pg/relaw.py:73,58` |
| `subspace_overlap` | `‖AᵀB‖²_F/k` (mean cos² principal angles), Haar floor k/d. **Normalization differs across sites — see collisions.** | `infra/pg/savb.py:45`, `tenant_core.py:57`, `tessera_core.py:91`, `w8_weight_activation.py:63` |
| `principal_angles` / `principal_cosines` | Full ascending angle spectrum between two frames (not just the mean) | `infra/pg/bispec_core.py:676`, `tessera_core.py:76`, `humboldt_core.py:139` |
| `reuse_stats` → `rho_L`, `rho_R`, `rho_J`, `rho_perp_L`, `signed_a` | Four reuse estimands of ΔW₂ in ΔW₁'s top-r basis: left/right/joint subspace reuse, an INDEPENDENT out-of-span check, and a signed paired bilinear `a = Σσ_i·sign(u_iᵀΔW₂v_i)/Σσ_i` distinguishing extend from overwrite-undo | `infra/pg/reuse_estimators.py:72,130,136,140,101,144` |
| `bank_address` / `hop_sink_address` / `split_half_stability` | Top-k coords by leverage; hop's bottom-k by write energy; parity-split Jaccard as instrument self-consistency | `infra/pg/mendel_transport.py:36,96,109` |
| `intruder_counts` + `entry_shuffle_null` | # post-FT top singular vectors with max\|cos\| to EVERY base singular vector < ε, vs a marginal-preserving entry-shuffle null | `infra/pg/carry_core.py:500,514` |
| `leverage` / `leverage_profile` / `spikiness` | Per-coordinate `ℓ_i = ‖U[i,:]‖²` (Σ=k, Haar E=k/d); participation ratio of the leverage vector | `infra/pg/humboldt_core.py:165`, `tenant_core.py:19`, `darwin_census.py:473` |
| `reader_gain` `‖WU‖²_F/k` | Downstream gain applied to a subspace — **computable from weights alone, no forward pass** | `papers/highenergy-lowgain/DRAFT.md` §2 |
| `row_avoidance` | Output-side avoidance: bottom-k eigenvalue energy fraction ÷ (k/m); <1 = avoidance | `infra/pg/mercator_rowgram.py:250` |
| `destroy-direction ratio df` | `mean(R_real)/mean(R_rand)` — does the task gradient destroy the borrowed Gram more than a random step of equal size | `results/diagnostics/destroy_direction/REPORT.md` |
| `three_way` / `residual_characterisation` | Triple projector overlap `tr(P_a P_b P_c)/r`; and what is left of one subspace outside another | `infra/pg/conflux_core.py:313,325` |

### I.C — SPECTRAL / RANK STRUCTURE of ΔW

| Tool | Definition | Source |
|---|---|---|
| `_participation_ratio` (SVD form) | `(Σσ_i)²/Σσ_i² ∈ [1, rank]` — the canonical effective rank | `infra/pg/weight_diff.py:48` |
| `participation_ratio` (spectral form) | `(Σλ)²/Σλ²` | `infra/pg/regrain_core.py:763` |
| `participation_ratio` (operator form) | `(tr H)²/tr(H²)` from Hutchinson traces — *same algebra, different estimand* | `infra/pg/specter_core.py:417` |
| `effective_rank` | `exp(spectral entropy)` of a PSD spectrum | `infra/pg/regrain_core.py:772` |
| `effective_rank_energy` (R_eff) | Smallest rank whose cumulative σ² fraction ≥ 0.99 | `infra/pg/w14_localize.py:170` |
| `stable_rank` | `‖M‖²_F/‖M‖²₂`, computed via the smaller Gram, verified to 1e-8 against full SVD | `infra/pg/regrain_core.py:740`, `lacuna_core.py:322` |
| `stable_rank_haar_band` | Matched null using random **unit** (not orthonormal — that band is degenerate) columns | `infra/pg/regrain_core.py:748` |
| `srank_random_band` | Shape-only random band for stable rank (scale-invariance ⇒ Frobenius matching is a no-op), cached per shape | `infra/pg/lacuna_core.py:340` |
| `rank_triplet` | (stable rank, participation ratio, effective rank) of one covariance | `infra/pg/regrain_core.py:782` |
| `delta_spectrum` | Full ΔW SVD spectrum + normalized σ, PR eff-rank, top-1 concentration, top-1/10/50 cumulative energy, entry histogram, ‖ΔW‖_F, rel-Frobenius | `infra/pg/w8_weight_activation.py:166` |
| `svd_fp64` / `recon_identity` | fp64 thin SVD (the roundoff trap closes only in fp64) + round-trip residual `‖UΣVᵀ−W‖_F/‖W‖_F < 1e-10` | `infra/pg/w13_decomp.py:28,35` |
| `_svd_via_gram` / `top_right_subspace` | Exact economy SVD through the smaller Gram — the enabling trick for 16384-wide MLP deltas | `infra/pg/w8_weight_activation.py:121`, `tessera_core.py:30` |
| `lowrank_n` | Smallest rank whose cumulative σ² fraction ≥ target (Eckart–Young), full fp64 SVD, not randomized | `infra/pg/w13_decomp.py:43` |
| `both_sided_gaps` | Per-index identifiability gap `g_i = min((σ_{i−1}−σ_i)/σ_i, (σ_i−σ_{i+1})/σ_i)` — which singular directions even have a well-defined sign | `infra/pg/reuse_estimators.py:41` |
| `recipe_class` | Classifies ΔW by numerical rank, rank fraction, spectral PR, top-1 energy → LoRA / merge / full-FT | `infra/pg/mercator_assemble.py:61` |
| `spectrum_normsq` / `haar_overlap_null` | `p_i = σ_i²/Σσ_i²` from Gram eigenvalues (no SVD) — the only input the matched-rotation null needs | `infra/pg/tessera_core.py:58,102` |
| `sparse_code` / `dict_learn` / `active_atoms` / `row_sparsity` | FISTA sparse coding + MOD overcomplete dictionary learning on ΔW rows — the **only non-SVD decomposition of ΔW in the repo** | `infra/pg/w13_decomp.py:84,106,138,145` |
| `plant_sparse_overcomplete` + `atom_recovery` | A ΔW full-rank in the SVD basis yet sparse over an overcomplete dictionary, plus a method-impotence HALT — distinguishes "ΔW has no structure" from "SVD is the wrong basis" | `infra/pg/w13_decomp.py:167,186` |
| `eigengap_clusters` + `match_cluster_overlaps` | Degeneracy-aware spectral matching: cluster Ritz values at relative gaps >10% and compare **spans**, never vectors | `infra/pg/specter_core.py:360,375` |

### I.D — LOCALIZATION (where the change lives)

| Tool | Definition | Source |
|---|---|---|
| `decoder_keys` / `module_keys` / `norm_keys` | The canonical 182 decoder matrix keys (26×7); attn(104)/mlp(78)/all(182) partition; RMSNorm keys from the live state-dict | `infra/pg/w14_localize.py:66,72,84` |
| `reset_overrides` / `shuffled_reset_overrides` | Subset decoder reset to base, fail-loud on missing/shape-mismatch; structure-destroying control `W = after − perm(after−base)` (same Frobenius removed) | `infra/pg/w14_localize.py:97,120` |
| `matched_numel_random_keys` | Matched-Σ**numel** (not key-count) random subset — GQA-asymmetric, achieved/target gap disclosed | `infra/pg/w14_localize.py:137,142` |
| `head_slice` / `head_read_energy` | Rows of q/k/v_proj for one head (MQA/GQA-safe); `e = ‖W_head U‖²_F/‖W_head‖²_F` | `infra/pg/mercator_induction.py:104,119` |
| `head_ablation.run_ablation` | Zeros o_proj weight columns `[h·d:(h+1)·d]` per (layer, head), re-evaluates → per-head impact | `scripts/head_ablation.py:64` (loop at `:106`) |
| `participation ratio over per-head importance` | PR/n_heads — diffuse vs localized | `src/diagnostics/head_ablation.py:38` |
| `threshold_coords` / `top_k_coords` | Coordinates exceeding mult × the **median** (median, not mean — a heavy tail blinds a mean) | `infra/pg/darwin_w0.py:42,61` |
| `overlap_stats` / `log_hypergeom_sf` / `jaccard` / `shared_coordinate_fraction` | Coordinate-set overlap: Jaccard, expected intersection, enrichment, hypergeometric p; and `\|A∩B\|/min(\|A\|,\|B\|)` when Jaccard is the wrong question | `infra/pg/darwin_w0.py:106,77,70,124` |
| `residual_spec` | Per-parameter gauge role map (reader / writer / gain) built by NAME; an unclassified param raises | `infra/pg/mercator_arch.py:267` |
| `leverage_in_out` | Leverage mass inside vs outside a reserved coordinate block vs flat expectation k/n | `infra/pg/mercator_arch.py:519` |
| `_delta_census` / `_absolute_census` | Per-matrix rel-Frobenius + stable rank + base-matrix control; and the honest absolute census where no "before" exists | `infra/aws_pg/jobs/plenum_census.py:301,66` |
| `compare_edge` (exact ancestry) | Per registered parent→child key map: EXACT / EXACT_AFTER_STORAGE_CAST / EXACT_PREFIX_EXPANSION / CHANGED / SHAPE_MISMATCH | `infra/vast/parallax/genealogy_weights.py:157` |

### I.E — REDUNDANCY / COMPRESSIBILITY of ΔW

| Tool | Definition | Source |
|---|---|---|
| `necessary_rank` (n*) | Smallest removal rank where isotonic-smoothed retention crosses ρ_break; **right-censored** rather than silently set to the ladder max | `infra/pg/quorum_core.py:74` |
| `rho_break_from_null` | ρ_break read off the RANDOM-basis curve's knee (max ⟂ distance from the chord) — hyperparameter-free, never read off the treatment | `infra/pg/quorum_core.py:106` |
| `delta_nstar` / `redundancy_ratio` | `Δn* = n*_random − n*_energy`; `ρ_red = n*_energy / search_rank` (≈1 compact, ≫1 redundant) | `infra/pg/quorum_core.py:213,220` |
| `inject_rank1_delta` | Positive control: `ΔW = scale·u₀u₀ᵀ` ⇒ analytic n*=1; if the instrument reports n*≫1 the readout VOIDs | `infra/pg/quorum_core.py:131` |
| `encode` / `roundtrip` / `bytes_breakdown` / `affordable_incumbent_rank` / `pareto_wins` | Rate-of-change format: vault-split base + rank-r truncated SVD motion file; base (quantization) vs delta (truncation) error separated; byte accounting with a **byte-matched incumbent scored at its affordable rank** | `infra/pg/mercator_format.py:41,76,111,163,242` |
| `storage_bits` | Exact per-scheme bit accounting incl. amortized shared rotation | `infra/pg/darwin_ceq.py:295` |
| `vault_split` / `ceq_apply` / `core_action_error` / `leak_norm` / `leak_law_check` | Core-exact quantization: `(A = WU, W_bulk = W − AUᵀ)`; `‖ΔW·U‖_F` predicts realized vault-reuse error, checked `within_2x` | `infra/pg/darwin_ceq.py:105,118,131,148,165` |
| `quantize_uniform` / `quantize_with_fp16_columns` / `fp16_parameter_count` / `matched_k_for_vault` | INT-n dequantized matrix; the honest outlier-list incumbent; matched-bit-budget accounting | `infra/pg/darwin_ceq.py:43,63,76,92` |
| `fake_quant_tensor` / `quantize_decoder_` / `noise_decoder_` | Per-output-channel absmax fake-quant (idempotent on grid points); in-place decoder quantization and `w += N(0,1)·σ_rel·std(w)` with realized rel-Frobenius reported | `infra/pg/w16_probes.py:72,87,107` |
| `mdl_bits_per_token` / `rate_bits` / `log2_binom` | Total description length = support + code + residual + amortized dictionary, at a frozen distortion δ | `infra/pg/regrain_core.py:401,317,334` |
| `compression_ratio` / `program_dl` / `dl_rank`/`dl_sparse`/`dl_gain`/`dl_dense` | Description length of each edit-grammar term (bf16 bits) + log₂(grammar size) charged per term | `infra/pg/erlangen_core.py:830-856` |

### I.F — RELATIONS AMONG MULTIPLE DELTAS (the n>1 class)

| Tool | Definition | Source |
|---|---|---|
| `consensus_gram` + matched-rotation null | (see I.B) the family-level object; null preserves the spectrum and randomizes orientation | `infra/pg/tessera_core.py:186`; null `infra/aws_pg/jobs/tessera_s_core.py:274-283` |
| `overlap_verdict` (two-sided) | SHARED-CHANNEL / ANTI-ALIGNED / HAAR-DISJOINT, needing both a percentile cut and \|z\|≥3 | `infra/pg/tessera_core.py:130` |
| **unrelated-FT reference null (A12)** | Pairwise overlaps among 24 *unrelated* FT writes (p2.5/median/p97.5) — the achievable null for "writes overlap because writes overlap"; demotes SHARED-CHANNEL → ENERGY-ALIGNED | `infra/aws_pg/jobs/tessera_s_core.py:311-322` |
| **BELOW-FT-REFERENCE branch** | Symmetric recount: writes that avoid each other MORE than two unrelated fine-tunes do — the branch a one-sided rule could not report | `infra/aws_pg/jobs/tessera_c4.py:60-64` |
| `collision_profile` | Merge-damage predictor `cos(P_a,P_b)·√(e_a e_b)` on highway-projected deltas, vs a norm-product incumbent | `infra/pg/mercator_assemble.py:166` |
| `merge_prediction_table` / `rank_correlation` | One row per pair/triple (refusing <10 pairs); Spearman(predicted collision, realized merge damage) | `infra/pg/mercator_assemble.py:194,207` |
| `union_stable_block` / `union_basis` | Orthonormal basis of the union of per-layer cores — via **SVD**, because QR is not rank-revealing here (measured residual 0.51 for a true-0 case) | `infra/pg/mercator_format.py:30`, `infra/pg/darwin_ceq.py:185` |
| `nearest_checkpoint` / `lint_report` | Closest known fine-tune by flattened-ΔW cosine with runner-up; the full fine-tune LINTER (highway + leak + damage + recipe + nearest) | `infra/pg/mercator_assemble.py:85,104` |
| `ubb_basis` / `mean_projector` / `ft_left_subspace` | `U_bb(r)` = top-r eigvecs of the mean per-FT core projector, via stacked-SVD — the **non-circular** shared-backbone estimator | `infra/pg/conflux_core.py:61,49,40` |
| `within_stiff_null` / `energy_null` | Decisive structured nulls: matched-rank random frame INSIDE the stiff span; random frame matched on per-coordinate energy footprint | `infra/pg/conflux_core.py:95,104` |
| `triadic common-parent displacement` | For a shared parent: `cos(ΔW₁, ΔW₂)`, `‖ΔW₂‖/‖ΔW₁‖`, sign agreement over the nonzero union — **do two independent descendants move the shared parent the same way?** | `infra/vast/parallax/genealogy_weights.py:89,118,238` |
| `cloud_member` / `decide_n5c` / `_rank_fraction` / `_strict_max_with_gap` | Is one checkpoint an outlier within a reference cloud of ~24 parallel fine-tunes? Rank fraction with an explicit 1/(N+1) floor; parameter-free clear-separation test | `infra/pg/n5c_aggregate.py:47,143,113,119` |
| `transport_cell` / `shuffle_transport` | Observed Jaccard − traffic-predicted Jaccard + Haar band; label-shuffle null via a **derangement** (no fixed points) | `infra/pg/mendel_transport.py:130,171` |
| `mask agreement` (TALL-style, ours) | `check_controls_per_statistic` / 8-bank battery applied per statistic, not on the arm-level union | `infra/pg/mercator_core.py:480` |

### I.G — PATH / TRAJECTORY across W₀→…→W_n

| Tool | Definition | Source |
|---|---|---|
| `consensus_from_snapshots` | Emergent sink = bottom-k of `Σ_t ΔW_tᵀΔW_t/‖ΔW_t‖²_F` over **consecutive training checkpoints** — same estimand as the cross-FT census, applied to a trajectory | `infra/pg/mercator_pretrain.py:134` |
| `adoption_angle` / `haar_adoption_band` | Grassmann overlap between the emergent sink and a sanctioned block, with a null band from the SAME emergent subspace | `infra/pg/mercator_pretrain.py:162,183` |
| `crystallization step` | First sliding window with Grassmann overlap ≥ 0.9 — the frozen definition of "the core stopped moving" | `infra/aws_pg/jobs/darwin_w0_ext.py:245` |
| ontogeny movie | Sliding-window consensus of consecutive checkpoint deltas | `infra/aws_pg/jobs/darwin_w0_ext.py:107,145,203` |
| `diffusivity D` | `‖Σ_t v_t‖ / Σ_t‖v_t‖` — directed vs diffusive motion of the in-core component of the optimizer path | `infra/aws_pg/jobs/copernicus_m4.py:46` |
| `block_stats` + paired diffusivity contrast | Block bootstrap over step-windows; D(core) − D(matched-random) on the **same** resample so with-replacement inflation cancels | `infra/aws_pg/jobs/copernicus_m4.py:55,109` |
| `lag_autocorr` | Lag-ℓ autocorrelation of per-step in-core components, time-mean removed: take-and-revert ⇒ ρ₁≈−1, iid ⇒ ≈0 | `infra/pg/tenant_core.py:102` |
| in-core **gradient share** vs **displacement share** | The same ratio applied to the per-step gradient and to cumulative `W_t − W_0` — the gradient/displacement dissociation | `infra/aws_pg/jobs/tenant_x.py:148-157, 205-214` |
| `delivery ratio` / `delivery_win` | `(‖ΔW·U_b‖²/‖ΔW‖²) / (Σ‖g·U_b‖²/Σ‖g‖²)` — motion per unit gradient; the `_win` variant repairs a numerator/denominator horizon mismatch | `infra/vast/cells/v2b_continuation.py:229,231` |
| `retained_fraction` / `decay_constant` / `fit_decay_vs_traffic` | Signed survival of a planted stamp (deliberately NOT clipped to [0,1]); `retained(t)=exp(−λt)`; power law `log λ = a + b log(traffic)` with bootstrap CI | `infra/pg/mercator_erosion.py:72,96,125` |
| `onset_step` / `acquisition_step` / `onset_statistic` / `two_clock_overlay` | Frac-of-rise onset vs half-of-step-0 onset (two different instruments); the pre-registered order statistic and the induction-vs-crystallization overlay | `infra/pg/mercator_induction.py:139,169`, `infra/pg/plenum_core.py:365,382,397` |
| `clears_at_k_hops` | Frozen rule shape: "CI clear of 0 at ≥ k independent hops" | `infra/pg/mendel_core.py:411` |
| `t_star` / `t_star_map` / `membership_at_horizon` | SINKFORM crossover horizon `T* = 1/r²` (free of β₁,β₂,η); per-coordinate map; membership law `r_j < T^(−1/2)` | `infra/pg/mendel_sinkform.py:164,246,259` |
| `consistency` (gradient sign-consistency) | `cons_j = ‖Σ_t G_t[:,j]‖ / Σ_t‖G_t[:,j]‖ ∈ [0,1]`, with a `1/√T` zero-consistency floor and a floor-corrected inversion | `infra/pg/mercator_predict.py:47`, floor `mendel_sinkform.py:209,221` |
| `suppression_score` | `score_j = mag_j·(1−cons_j)` — large gradient that cancels; the sink predictor | `infra/pg/mercator_predict.py:80` |
| checkpoint-sequence bank | Per snapshot: checkpoint sha256, objective, evaluation, trainable hash, optimizer-state hash, frozen hash — the literal W₀→…→W_n record | `infra/vast/parallax/training_pilot_cell.py:184` |
| `vhat_share` (Adam second moment) | `tr(Uᵀ diag(colsum v) U)/tr(diag(colsum v))` — where Adam's `v` mass sits in a transported bank. **The only optimizer-state measurement in the repo.** | `infra/vast/cells/v2b_continuation.py:220` |
| `optimizer-swap intervention` | Same weights, same data, AdamW vs convergence-gated SGD; measure the displacement ratio | `papers/highenergy-lowgain/DRAFT.md` §4 |
| `commutator` / `absorption` / `dependency_graph` | `‖b(i∘j) − b(j∘i)‖`; `‖b(j∘i)−b(i)‖/‖b(j)−b(base)‖`; directed/mutual edges at ρ=0.5 — **order-dependence of composed interventions** | `infra/pg/erlangen_core.py:305,314,328` |
| `metric_closure` / `triangle_test` / `axiom_bootstrap` | Floyd–Warshall projection onto the triangle-inequality null; violation detection with censoring logic; edge-level bootstrap with a bisection POWER GATE | `infra/pg/erlangen_core.py:444,545,458` |
| `qk_product_cancellation` | `‖t_q+t_k‖/(‖t_q‖+‖t_k‖)` in the attention read product — do paired q/k steps cancel functionally? | `infra/pg/tenant_core.py:80` |


### I.H — FUNCTION-SPACE CONSEQUENCE (repo entries previously scattered)

| Tool | Definition | Class | Source |
|---|---|---|---|
| Interface-invariant control CCA | CCA between two models’ projections on the same inputs; compares computation after a separately learned interface | H | `results/diagnostics/control_decode/REPORT.md` |
| R² decode profile + profile Spearman | Held-out linear accessibility of task variables and agreement in which variables are most exposed | H | `results/diagnostics/control_decode/REPORT.md` |
| Ridge probe + held-out λ + shuffle + JL cross-check | Linear decodability with leakage control and a dimensionality-reduction replication | H/J | `results/diagnostics/transfer_mechanism/REPORT.md` |
| Deletion cost | ΔNLL / Δppl when activations are projected away from a weight-derived subspace | H/I | `papers/highenergy-lowgain/DRAFT.md` §2 |
| Energy share | Fraction of input activation energy inside the selected subspace | H | `papers/highenergy-lowgain/DRAFT.md` §2 |
| `ppl_gate` | Perplexity-based validity gate for a proposed weight intervention | H/J | `infra/aws_pg/jobs/*_spec_frozen.md` |
| `eval_pg1` soft accuracy + scramble floor | Behavioral readout with a deliberately destroyed-input floor | H/J | `infra/aws_pg/jobs/*_spec_frozen.md` |
| LLFC-style interpolation readouts | Layerwise feature behavior along a weight interpolation, where implemented by the associated connectivity jobs | H/G | repo sweep cross-reference; implementation reconciliation pending |
| Prediction / rollout score vector | The full vector of task metrics before and after an intervention, not only a scalar aggregate | H | multiple `infra/aws_pg/jobs/*` artifacts; JSON-key reconciliation pending |

This subsection is a cross-index, not a claim that the repo sweep is finished. The missing
repo work is to reconcile every behavioral JSON key to one of these instrument families and
to expose the probe set, aggregation, and null in a common schema.


### I.I — CAUSAL / INTERVENTIONAL (repo entries previously scattered)

| Tool | Definition | Class | Source |
|---|---|---|---|
| Complement-projection rollout ablation | Remove a discovered subspace during rollout and compare with a matched-rank random removal | I/J | `results/diagnostics/control_subspace/REPORT.md` |
| Matched-norm ablate-vs-random | Compare damage from a target direction with a random perturbation at the same realized norm | I/J | `results/diagnostics/fragility_null/REPORT.md` |
| Perturbation dose–response | Sweep 0.5×…5× perturbation dose and measure monotonic behavioral damage | I | `results/diagnostics/fragility_null/REPORT.md` |
| Head ablation | Zero the corresponding `o_proj` column block and re-evaluate | I/D | `scripts/head_ablation.py:64` (loop at `:106`) |
| Structured decoder reset | Reset selected matrices to base; compare with a same-Frobenius shuffled reset and numel-matched random modules | I/D/J | `infra/pg/w14_localize.py:97,120,137` |
| Rank-removal ladder | Remove ordered spectral components and infer the behavior-breaking rank `n*` | I/E | `infra/pg/quorum_core.py:74` |
| Rank-one planted positive control | Inject a known rank-one functional edit; the removal instrument must recover `n*=1` | I/J | `infra/pg/quorum_core.py:131` |
| Quantize / Gaussian-noise intervention | Apply controlled decoder quantization or matched relative Gaussian noise and report realized motion plus behavior | I/E/J | `infra/pg/w16_probes.py:72,87,107` |
| Subspace projection of ΔW | Keep or remove the component of an update inside a selected left/right bank, then evaluate | I/B | `project_delta(dW,U,mtype)` in the frozen specs |
| Optimizer swap | Same weights and data, AdamW versus convergence-gated SGD; compare resulting displacement and behavior | I/G | `papers/highenergy-lowgain/DRAFT.md` §4 |
| Order commutator / absorption intervention | Apply edits in both orders and measure behavioral non-commutativity and absorption | I/F/G | `infra/pg/erlangen_core.py:305,314,328` |
| Gauge transformation positive control | Apply an exact function-preserving symmetry and verify that function change stays at the measured numerical floor | I/K/J | `infra/pg/gauge_fix.py`; `infra/pg/mercator_gauge.py` |

### I.K — GAUGE / SYMMETRY (what invalidates a naive ΔW metric)

| Tool | Definition | Source |
|---|---|---|
| `SYMMETRY_CATALOGUE` + `catalogue_dry_run` | The frozen catalogue of exact function-preserving generators, each with a numerical equivalence proof (max\|Δ\| < 1e-10) and an `in_optimizer` flag | `infra/pg/gauge_fix.py:39,274` |
| `mlp_permute` / `attn_head_perm_indices` / `norm_scale_transfer` / `check_residual_perm_equivariant` | MLP hidden permutation; GQA-consistent head permutation (RoPE on/off); RMSNorm-gain ↔ adjacent-matrix positive-diagonal transfer; global residual-channel permutation (catalogued but **excluded** from the optimizer) | `infra/pg/gauge_fix.py:80,117,213,254` |
| `mlp_align` / `attn_align` / `norm_align` | Hungarian alignment for MLP hidden units; two-stage (kv group then within-group) for GQA heads; closed-form positive diagonal for norms | `infra/pg/gauge_fix.py:315,335,368` |
| **`gauge_fraction` (γ)** | `γ = 1 − ‖W_ft − g*·W_base‖²/‖W_ft − W_base‖²` — **the fraction of ΔW that is pure gauge motion**, with a spectrum-matched overfit null and a planted positive control | `infra/pg/gauge_fix.py:391,399,417,433` |
| `gemma_effective_gain` / `plan_fold` / `fold_gain_into` | `1 + weight` is the quantity that folds; classifies norms foldable vs unfoldable → whether an exact rotation gauge EXISTS for this architecture | `infra/pg/mercator_gauge.py:44,50,80` |
| `rotate_model_` / `unrotate_state` / `equivariance_residual` | Apply the residual gauge by role (reader `WRᵀ`, writer `RW`), refusing to rotate a per-coordinate gain; the gate `max‖θ_plain − R⁻¹·θ_rot‖_∞ / scale` | `infra/pg/mercator_arch.py:287,336,351` |
| `rope_commutation_check` | Numerical proof RoPE (post-projection, head space) commutes with a residual rotation | `infra/pg/mercator_arch.py:370` |
| `hadamard_rotation` / `permutation_rotation` / `align_rotation` | QuaRot-style maximal coordinate scrambling; a permutation gauge used as a **diagnostic** (separates "unfolded diagonal remains" from "wrong axis"); the rotation concentrating a measured sink on the first k coordinates | `infra/pg/mercator_gauge.py:138,156,179` |
| **`constant_scale_gauge`** | The right noise floor: push a uniform factor c through the norm — mathematically the identity, but forces the SAME floating-point reassociation the fold does | `infra/pg/mercator_gauge.py:251` |
| `function_preservation` / `assert_function_preserved` | fp32 max-abs logit difference relative to the logit scale, bound to a **measured** noise floor rather than an absolute constant | `infra/pg/mercator_gauge.py:208,265` |
| `SGDM` as the equivariant twin | Explicit SGD+momentum is exactly rotation-equivariant (Frobenius WD); Adam is not — the control that isolates optimizer-induced basis dependence | `infra/pg/mercator_arch.py:453` |
| `check_dual_basis` / `random_reference_basis` | Every coordinate-claim statistic written in BOTH the coordinate basis and one Haar reference basis | `infra/pg/mercator_core.py:331,350` |
| `n_decoder_layers` cross-generation firewall | Counts distinct decoder layer indices so an 18L(Gemma-1) vs 26L(Gemma-2) weight diff RAISES | `infra/pg/relaw.py:249` |
| `kv_convention_probe` | Identity vs K↔V slab-swap vs within-head row-permutation distances; identity must win by 2× — separates a real FT change from a **convention artifact** | `infra/pg/pi0_port.py:57` |
| canonical storage-cast equality | Equality after only the unavoidable lower-precision storage cast, so a dtype crossing is not read as a weight change | `infra/vast/parallax/genealogy_weights.py:42` |

### I.J — NULLS, CONTROLS, AND STATISTICAL MACHINERY (abbreviated — full lists in the raw slice files)

The repo's distinguishing feature is that almost every measurement above is paired with a *constructed* null. The families:

- **Random-subspace nulls:** `haar_frames`, `haar_subspace`, `random_orthonormal`, `random_rotation`, `haar_basis`, `random_basis` — **five separate Haar generators across four programs** (a consolidation target).
- **Structure-preserving nulls:** matched-rotation (spectrum preserved, orientation randomized), `permute_entries`, `shuffle_entries`, `entry_shuffle_null`, `shuffled_reset_overrides`, `row_shuffled_after`, `shuffled_null_rows`, `coordinate_permutation_twin`.
- **Energy-matched nulls:** `energy_matched_control`, `energy_matched_control_gram`, `energy_matched_subspace`, `energy_matched_random`, `energymatched32`, `specmatched32` (spectrum-matched), `marginal_matched`, `union_matched`.
- **Leverage/footprint-matched:** `leverage_matched_basis` (Haar *conditional on a leverage profile*), `usage_matched_union`, `matched_numel_random_keys`, `magmatched32`.
- **Degenerate/structured nulls:** `within_stiff_null`, `random_eigsplit` (random subset of Q's own eigenvectors), `canonicity_matched_jaccard_null`, `surrogate_at_canonicity`, `pooled_permuted_null` (exact hypergeometric, scales to ~10⁹ edges).
- **Positive controls / plants:** `planted_colocation`, `plant_direction`, `plant_gain`/`plant_routing`/`plant_out_of_span`, `inject_rank1_delta`, `planted_rowspace_null`, `plant_identical`/`plant_disjoint`, `reuse_ladder`, `planted_g`, `gen_planted`, the six HUMBOLDT G5 planted-structure smoke tests.
- **Estimators:** `paired_delta_ci` (three non-identical forms), `bootstrap_ci`, `boot_paired_ci` (shared-index), `permutation_pvalue` (exact when feasible, sampled otherwise, **regime recorded**), `spearman_exact_p`, `bh_fdr` (two q levels), `max_stat_bootstrap` (honest under max selection), `_boot_draws` (one index resample handed to a stat function).
- **Instrument-validity gates:** `resolution_gate` (can this measurement tell the theorem from its mutant?), `instrument_is_void`, `saturation_guard`, `range_guard`, `power_gate`, `threshold_fragility`, `split_half_stability`, `hist_reach` (`can_reach_a_cut`), `cell_nulls_present`, the reachable-branch tests that construct every verdict branch from planted inputs.

**The single most transferable idea in this class:** a rule that can only emit one token is not a rule — several programs mechanically construct *every* verdict branch from synthetic inputs before freezing.

## PART II — Tools from the literature

The L-family is an organizational map over research communities. Every row is still assigned
to one or more A–K measurement classes.

| Family | Literature | Primary contribution |
|---|---|---|
| L1 | Task arithmetic and model merging | Deltas as composable task objects |
| L2 | Spectral / low-rank structure | Rank, singular directions, spectrum evolution |
| L3 | Loss landscape, connectivity, symmetry, curvature | Basins, barriers, sharpness, Hessian |
| L4 | Continual learning | Forgetting, transfer, stability–plasticity over sequences |
| L5 | Lineage / provenance | Recover ancestry, stage, origin, and relatedness from weights |
| L6 | Editing / unlearning | Controlled insertion, deletion, sequential retention, leakage |
| L7 | Function / representation | Outputs, features, Jacobians, kernels, behavior |
| L8 | Gradient / optimizer dynamics | How data and optimizer generate the path |
| L9 | Data attribution / memorization | Which examples/tasks produced the change |
| L10 | Compression / pruning / quantization | Minimal code and load-bearing structure |
| L11 | Information and posterior geometry | Fisher, kernels, local metrics, uncertainty |
| L12 | Causal mechanistic intervention | Ablation, patching, transplant, interaction |
| L13 | Statistics / nulls / reliability | Whether any measured effect is a claim |
| L14 | Crosscoders / SAE model diffing | What changed *mechanistically*, and the artifacts that fake it |
| L15 | Delta compression as a capacity ledger | How many bits ΔW is actually worth |

### II.L1 — Task arithmetic & model merging (ΔW as a first-class object)

| Tool | Definition | Class | Source |
|---|---|---|---|
| **Task vector** τ_t = θ_ft − θ_pre | The primitive: fine-tuning as one displacement | A | Ilharco et al., *Editing Models with Task Arithmetic*, arXiv:2212.04089, ICLR 2023 |
| Pairwise task-vector cosine | `cos(τ_i, τ_j)` — near-orthogonality of independent adaptations (typically 0.01–0.03) | F | same |
| Task-vector **direction convergence** | `cos(τ^(step k), τ^(final))` vs step — direction fixes within a few hundred steps, later training mostly scales it | G | same (Fig. 7) |
| **Weight disentanglement error** ξ(α₁,α₂) | `Σ_t E_{x∼μ_t}[dist(f(x;θ₀+α_tτ_t), f(x;θ₀+α₁τ₁+α₂τ₂))]` — do two ΔWs act on disjoint regions of function space | F | Ortiz-Jiménez et al., arXiv:2305.12827, NeurIPS 2023 |
| Post-hoc linearization gap | `f(x;θ₀+τ)` vs `f(x;θ₀) + τᵀ∇f(x;θ₀)` — did the fine-tune stay in the kernel/NTK regime | B | same |
| **Sign/magnitude decomposition** + top-k trim | `τ = sgn(τ) ⊙ \|τ\|`; keep top-k% by magnitude, plot accuracy vs k | E | Yadav et al., *TIES-Merging*, arXiv:2306.01708, NeurIPS 2023 |
| **Sign-conflict rate vs #models** | Fraction of coordinates where trimmed deltas disagree in sign; **grows with n** | F | same (Fig. 4) |
| Elected sign + `\|A_p\|` agreement histogram | `γ_m = sgn(Σ_t τ̂_t)`; the per-coordinate size of the agreeing set is itself a distribution worth plotting | F | same |
| Oracle-sign gap | acc(true multitask sign) − acc(elected sign) — how much merge loss is *purely* sign error | F | same (Fig. 11) |
| **Drop-rate tolerance curve** (DARE) | `δ̃ = (1−m)⊙δ`, `δ̂ = δ̃/(1−p)`; sweep p. 90–99% droppable; **tolerance rises with model size** | E | Yu et al., arXiv:2311.03099, 2023 |
| DARE failure bound | `\|h^diff\| ≤ [Ψ(p)/(1−p)]·√(n(c̄² + σ²))·√(log(2/γ))` — predicts *when* random delta pruning breaks from ΔW's per-coordinate influence mean and variance | E | Vallez et al., *DAREx*, arXiv:2410.09344, 2024 |
| **Optimal-Brain delta saliency** | `s_i = ½·h_ii·δ_i²` with `H = 2XXᵀ` (forward-pass only) — curvature-weighted ΔW coordinate importance | E | *OBIM*, arXiv:2502.12217, 2025. ⚠️ Scope (audit C3): OBIM is a **model-merging** method, and `H = 2XXᵀ` is a layerwise **activation-Gram proxy**, *not* the loss Hessian. Curvature claims read off this are claims about the input second moment. |
| Breadcrumbs dual mask (β, γ) | Drop both the negligible tail **and** the large outliers, by within-layer rank | E | Davari & Belilovsky, arXiv:2312.06795, ECCV 2024 |
| Diagonal Fisher + Fisher-weighted merge | `F̂ = (1/N)Σ E_{y∼p_θ}[∇log p]²`; `θ* = Σλ_iF_iθ_i / Σλ_iF_i` | J/K | Matena & Raffel, arXiv:2111.09832, NeurIPS 2022 |
| **RegMean Gram** `X_iᵀX_i` | `W_M = (Σ X_iᵀX_i)^{-1} Σ (X_iᵀX_i W_i)` — the input second moment as a **metric tensor on weight space** | K | Jin et al., arXiv:2212.09849, ICLR 2023 |
| Layer-pair weight-matching distance matrix | Diagonal dominance ⇒ **no permutation misalignment** for transformers fine-tuned from a shared base | K | same |
| **MaTS unified system** | `θ* = (Σ C_m)^{-1}(Σ C_mθ_m)` — averaging / diagonal-Fisher / RegMean / block-Fisher are one measure with different `C_m`; `C_m` *is* "the metric each ΔW is measured in" | K | Tam et al., arXiv:2312.04339, TMLR |
| **Task Singular Vectors** Δ = UΣVᵀ | Treats ΔW as a *matrix* per layer, not a flat vector | C | Gargiulo et al., arXiv:2412.00081, CVPR 2025 |
| Spectral energy retention of ΔW | Keeping 3% of singular components costs 1.5% mean accuracy | C/E | same |
| **Singular Task Interference (STI)** | `‖(UᵀU − I)Σ(VᵀV − I)‖₁` — set-level interference in *subspace* terms | F | same |
| **Subspace Alignment Ratio (SAR)** | `‖Π_{k,trg}Δ_src‖_F / ‖Δ_src‖_F` — **ρ = 0.88 with normalized accuracy improvement**; one of the few weight-space measures with a validated predictive correlation | B/F | Marczak et al., arXiv:2502.04959, ICML 2025 |
| Isotropic spectrum flattening | `Δ_Iso-C = σ̄ U Vᵀ` — do the singular *directions* or the singular *values* carry the task | C | same |
| **Stable rank decreases as more models merge** | `‖A‖_F²/‖A‖₂²` falls monotonically 4→20 models merged | C/F | *Subspace-Boosted Model Merging*, arXiv:2506.16506, 2025 |
| Spectral projection coefficient / per-subspace interference | `s_i^r = ⟨a_merge^r, a_i^r⟩/‖a_i^r‖²`; `ℐ_i^r = (s_i^r−1)²‖a_i^r‖²` — over/under-counting per spectral direction | F | arXiv:2602.05536, 2026 |
| **TALL mask + agreement histogram** | `m_t = 1{\|τ_t\| ≥ \|τ_MTL − τ_t\|λ_t}`; `α(n) = fraction with Σ_t m_t = n` → **catastrophic (0) / selfish (1) / general (≥2)** weights | F/D | Wang et al., arXiv:2405.07813, ICML 2024 |
| Localize-and-Stitch + **mask Jaccard** | 1% sparsity recovers ~99% of the fine-tune; most task pairs overlap **< 5%** | D/F | He et al., arXiv:2408.13656, TMLR |
| **Init-relative angle φ** + interpolation advantage | Angle between (θ₁−θ₀) and (θ₂−θ₀); correlates with `Acc(½θ₁+½θ₂) − ½(Acc θ₁ + Acc θ₂)` | F | Wortsman et al., *Model Soups*, arXiv:2203.05482, ICML 2022 |
| **Model Stock thin-shell constants** | `‖w^(k)‖ = l^(k)` and layer angle `θ^(k)` are **seed-invariant constants** of base+recipe; center distance `l√(1−cos θ)` | B/F | Jang et al., arXiv:2403.19522, ECCV 2024 |
| Task-vector cosine clustering | 98% cluster accuracy by dataset over 280 models. **Euclidean distance explicitly failed** (norm growth); cosine on task vectors worked | F | Gueta et al., arXiv:2302.04863, EMNLP Findings 2023 |
| Convex-hull region membership / PB / extrapolation cliff | Knowledge as a *region*; "flat base and steep cliffs" | F | same |
| LiNeS depth scaling + norm ratio | `α = (1/N)·‖τ_sum‖/‖τ_MTL‖` — a usable norm-ratio statistic | A/D | Wang et al., arXiv:2410.17146, ICLR 2025 |
| AdaMerging learned per-layer coefficients | The fitted `λ_k^ℓ` profile is itself a measurement (shallow coefficients systematically smaller) | D | Yang et al., arXiv:2310.02575, ICLR 2024 |
| **BitDelta 1-bit decomposition** | `Δ̂ = α ⊙ sign(Δ)`, `α = mean\|Δ\|`; >10× compression, 15.41× on Llama-2-70B | E | Liu et al., arXiv:2402.10193, 2024 |
| **WUDI data-free interference** | `min Σ_i (1/‖τ_i‖_F²)(‖(τ_m−τ_i)τ_iᵀ‖_F² + ω‖τ_m−τ_i‖_F²)` — interference in ΔW's *own row space*, no data needed | F | arXiv:2503.08099, ICML 2025 |
| **Geometry conflict (Bures–Wasserstein)** | `C_t = ΔWᵀΔW + λI`; `γ_ij = d_B²(B_i,B_j)/(tr B_i + tr B_j + ε)` — scale-free conflict between two updates' *shapes*. \|ρ_s\| = 0.59 with retention loss vs 0.48 for plain `‖Δ‖` | F | arXiv:2605.09608, 2026 |
| **Commutator defect** `c(η)` | `‖Δ_{A→B} − Δ_{B→A}‖/‖Δ_{A→B}‖ = η·κ + O(η²)`, `κ = ‖H_B g_A − H_A g_B‖/‖g_A+g_B‖`; onset at `η†·κ ≈ 0.10` — **directly measures how much ORDER matters, with a curvature predictor** | G | arXiv:2607.16821, 2026 |
| Additivity error / antisymmetry ratio | `ε_add(α)`; `A(σ) < 0.10 ⟹ linear regime` — how large ΔW can be before second order dominates | G | same |
| **OPCM orthogonal-complement projection** | `𝒫_α^(t−1)(ΔW^(t))` splits an incoming update into already-covered vs genuinely new relative to the accumulated history; drift bound `‖W^(t) − W^(0)‖² ≤ max_i‖ΔW^(i)‖²`; empirically `λ^(t) ≈ √t` (**random-walk signature over the sequence**) | G | Tang et al., arXiv:2501.09522, 2025 |
| Order-permutation sensitivity | std of final performance across task permutations — empirical non-commutativity of an n-step accumulation | G | same |
| DisTaC norm conditioning | **‖τ‖ is set by LR and steps, not by the task** — any cross-step norm comparison is confounded unless matched | A/J | arXiv:2508.01148, 2025 |

**Three caveats this literature hands us:** (a) Euclidean distance between fine-tunes fails because ‖θ‖ grows — use cosine on task vectors; (b) ‖τ‖ is a nuisance parameter of the recipe; (c) "task vectors are near-orthogonal" is partly a high-dimensional artifact — cosine ≈ 0.01–0.03 is what random vectors give, so orthogonality claims need a matched random-ΔW null, and **interference is proportional to the raw inner product ⟨τ_i,τ_j⟩, not the cosine**, so the norm cannot be divided out.

### II.L2 — Spectral / low-rank structure of ΔW

| Tool | Definition | Class | Source |
|---|---|---|---|
| **Intruder dimension** | Singular vector `y_j` of `W_tuned` is an intruder iff `max_i cos(y_j, x_i) < ε` over `W_0`'s singular vectors; reported as a count | B/C | Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence*, arXiv:2410.21228, NeurIPS 2025 |
| Singular-vector cosine-similarity **matrix** | Full `C_ij = cos(U_0[:,i], U_n[:,j])` — where in the spectrum the fine-tune wrote, and whether it *reordered* it | B | same |
| **Cumulative intruder count over a task sequence** | Applied after each of 6 sequential tasks: **LoRA accumulates intruders, full FT does not**. The one published measurement of how the ΔW/W₀ spectral relation evolves over successive fine-tunes | G | same (Fig. 9) |
| Intruder count vs forgetting | Spearman ρ = 0.971 (RoBERTa), 0.59 (LLaMA2-7B); **control**: vs test accuracy ρ ≈ −0.32, n.s. | J | same |
| Single-direction scaling intervention | `W = W_0 + ΔW + (λ−1)u_iσ_iv_iᵀ`, λ∈[0,2] on the top intruder, with spectral neighbours as control — λ=0.7–0.9 costs <1% accuracy and removes 10–50% of forgetting | I | same |
| **ρ_k subspace-alignment fraction** | `ρ_k = ‖Q_kΔW‖²_F/‖ΔW‖²_F`, `Q_k = U_kU_kᵀ` from `W_0` — the cleanest scalar for "does ΔW live in W₀'s principal subspace?" | B | *OPLoRA*, arXiv:2510.13003 (preprint — venue **corrected**: an Oct-2025 preprint cannot have appeared at AAAI 2025) |
| **RSF with an explicit `k/d` null** | `RSF(W,Π) = [tr(WᵀΠ_LW) + tr(WΠ_RWᵀ)]/‖W‖²_F`, reported as `RSF/(k/d)`. Read-path ΔW ratio 2.05 ± 0.63 vs write-path 1.08 ± 0.05 | B/J | arXiv:2605.16600, 2026 |
| RSF trajectory over a checkpoint sequence | Recomputing `Π^(t)` at each checkpoint gives **rise–peak–decay** (1.00 → 2.52 → 1.30); companion `cos∠(Π^(0), Π^(1000)) = 0.149` handles a *moving* reference subspace | G | same |
| Objective-dependence control | Same statistic across differently-objectived fine-tunes: write path is objective-sensitive, read path objective-agnostic | F | same |
| **Normalized subspace similarity φ (Grassmann)** | `φ(A,B,i,j) = ‖U_A^{i†}U_B^j‖²_F/min(i,j)` | B/F | Hu et al., *LoRA*, arXiv:2106.09685, 2021 |
| Amplification factor | `‖ΔW‖_F/‖UᵀWVᵀ‖_F` with U,V from ΔW — how much ΔW amplifies directions W₀ de-emphasizes (21.5 at r=4) | B | same (Table 7) |
| Projection of W₀ onto ΔW's subspace vs random null | Three-way comparison establishing ΔW's subspace correlates with W₀ **more than random** — the null that makes the alignment claim non-vacuous | B/J | same |
| **Rank-to-explain-90%-variance of ΔW** | The headline refutation of naive low-rank: full FT's Δ is **10–100× higher rank** than typical LoRA r, already at 0.25B tokens, growing with data; MLP > attention | C | Biderman et al., *LoRA Learns Less and Forgets Less*, arXiv:2405.09673, TMLR 2024 |
| **The spectrum-vs-difference dissociation** | `W_n`'s spectrum ≈ `W_0`'s (both need ~50% of vectors for 90% variance) **yet their difference is high rank** — any ΔW study must report both | C | same |
| **Gaussian-noise spectral null** | Add small i.i.d. noise to `W_0`, recompute the rank-90% statistic — high-rank Δ is partly generic | C/J | same |
| Effective rank (entropy rank) | `p_i = σ_i/Σσ_j`; `ρ_eff = exp(−Σp_i log p_i)` | C | Roy & Vetterli, EUSIPCO 2007 |
| `r_eff` tracked across training steps | Non-monotone: 43.57 → 41.48 → 42.03 — the update **concentrates then re-disperses**. **Declare the normalization:** `r_eff` here is spectral-entropy effective rank over `σ`; it is not comparable to a `σ²`-energy or stable-rank `r_eff` without restating the convention | G | *Preference Tuning as Spectral Update Reorganization*, arXiv:2607.20438, 2026 (⚠️ title corrected by audit C3) |
| **Head/Tail spectral split + functional ablation** | `Head(r)`, `Tail(r) = ΔW − Head(r)`, then re-evaluate with each half re-inserted: Head-only 0.007, Tail-only 0.157, full 0.226, base 0.161 — **neither half alone works** | C/I | same |
| Cross-run recomposition MAD | Recompose Head(ΔW) from run A with Tail(ΔW) from run B; MAD tracks the head's source run | F | same |
| Gain recovery from leading components | `R_gain = (A_top1% − A_base)/(A_full − A_base)` | C/E | arXiv:2606.13657, 2026 |
| Stable rank / numerical rank at tolerance / top-k energy / source spectral drift | `‖ΔW‖²_F/σ₁²`; `\|{i: σ_i > τσ₁}\|/m`; `e_k`; `d_spec = ‖σ(W_n) − σ(W_0)‖₂/‖σ(W_0)‖₂` | C | same (code: `github.com/SydCS/OPD-Param-Analysis`) |
| **Support overlap between two updates, with a degenerate null** | `o₁ = \|A₁∩A₂\|/\|A₁\|` with density-matched random masks *and* an independent-support baseline | F | same |
| Principal/low-magnitude mask overlap | Does ΔW's support prefer W₀'s principal coordinates or its low-magnitude ones | D | same |
| **`rank(A+B) ≤ rank(A)+rank(B)` accumulation bound** | n sequential rank-r fine-tunes can span up to rank n·r — the governing inequality for any 1..n study | G | Lialin et al., *ReLoRA*, arXiv:2307.05695, 2023 |
| **DoRA magnitude/direction decomposition** | `W = m·V/‖V‖_c`; `ΔM^t`, `ΔD^t` plotted per step; their **correlation is a fingerprint of the tuning method** (FT −0.62, DoRA −0.31, LoRA +0.83) | G | Liu et al., arXiv:2402.09353, ICML 2024 |
| **d90 intrinsic dimension** (DID/SAID) | Smallest random-projection dimension `d` reaching 0.9 × full performance; **d90 shrinks as pretraining proceeds** | C/G | Aghajanyan et al., arXiv:2012.13255, ACL 2021 |
| **SVFT coordinate system `M = UᵀΔW V`** | Diagonal mass = pure rescaling of W₀'s directions; off-diagonal = mixing. **Never actually measured for a full fine-tune — an open, cheap measurement** | B | Lingam et al., arXiv:2405.19597, NeurIPS 2024 |
| **GhostSpec invariant spectral signature** | `M_qk = W_qW_kᵀ`, `M_vo = W_vW_o`; truncated, normalized singular-value distance `D(A,B)` — MSE ≥ 0.97 under fine-tuning, ≥ 0.96 under 50–70% pruning, ≥ 0.98 under merging, ≈ 0 for unrelated models. **Tells you which spectral features are invariant to ΔW, i.e. the denominator your ΔW signal must beat** | K/F | arXiv:2511.06390, 2025 (`github.com/DX0369/GhostSpec`) |
| **Frobenius-norm growth across n edits** | `E‖W_n‖² ≈ R^n E‖W_0‖² + α(R^n − 1)`, R > 1 — norm compounds **geometrically in n** via a norm-feedback loop | G | arXiv:2602.02543, 2026 |
| Layer-specific norm-growth anomaly | Across 2000 sequential edits only the edited layer's ‖W‖_F grows; a layer-identity probe's accuracy collapses as edits accumulate | G/D | arXiv:2502.19416, 2025 |
| Weighted alpha α̂ / power-law α | ESD power-law fit; well-trained layers 2 < α < 6. Anomaly: some LoRA-tuned models show **all α < 2** | C | Martin, Peng & Mahoney, arXiv:2002.06716, Nature Comms 2021 (`weightwatcher`) |
| **Universal Weight Subspace (HOSVD)** | Across 500 Mistral-7B LoRAs / 500 ViTs / 50 LLaMA3-8B / 177 GPT-2s, the top ~16 directions carry most variance ⇒ **different fine-tunes are not exploring independent subspaces**; with an explicit independent-subspaces reference | F | arXiv:2512.05117, 2025 |

**⚠️ A live contradiction worth exploiting.** Three papers measure index-matched `cos θ_i` between `W_0` and `W_n` singular vectors and report **opposite results at the top of the spectrum**: arXiv:2605.07302 ("leading singular vectors remain stable"), arXiv:2410.21228 ("full FT makes smaller changes to the same high-contribution vectors"), arXiv:2505.23099 ("top singular directions tend to be **nearly orthogonal**"). Likely discriminators: index-matched vs best-match cosine; near-degenerate singular values at the top (where index-matched cosine is **not identifiable**); module and method differences. **Any 1..n study should report the eigengap `γ_i = σ_i − σ_{i+1}` alongside every `cos θ_i`** — the subspace-perturbation bound scales as `1/γ_k`, so a small eigengap is a known failure mode for exactly this measurement. *Our repo already has the instrument for this: `both_sided_gaps` (`infra/pg/reuse_estimators.py:41`) and `eigengap_clusters` (`infra/pg/specter_core.py:360`).*

### II.L3 — Loss landscape, mode connectivity, permutation symmetry, curvature

| Tool | Definition | Class | Source |
|---|---|---|---|
| **Loss barrier** | `max_λ L((1−λ)Θ_A + λΘ_B) − ½(L(Θ_A)+L(Θ_B))` | G | Ainsworth et al., *Git Re-Basin*, arXiv:2209.04836, 2022 |
| Error barrier / instability analysis | `E_sup − Ē` at 30 α values; "stable" if < 2% error | G | Frankle et al., arXiv:1912.05671, 2019 |
| **Convexity gap (CG)** | `sup_{γ,β} BH(γθ₁+(1−γ)θ₂, βθ₁+(1−β)θ₂)` — catches non-convexity anywhere on the segment; used as a distance to spectrally cluster checkpoints into basins | G/F | Juneja et al., arXiv:2205.12411, 2022 |
| **Layer-wise interpolation instability / straggler layer** | Interpolate only layer i; the layer with high instability is the straggler — localizes which module of ΔW causes the barrier | D/G | arXiv:2410.16476, 2024 |
| **Module criticality** | `μ_{i,ε} = min{α_i²‖θ_i^F−θ_i^0‖²_F/σ_i² : E_u[L(θ_i^α+u)] ≤ ε}` — valley-width-normalized per-module ΔW | A/D | Neyshabur et al., arXiv:2008.11687, 2020 |
| (ε,δ)-basin | Formal criterion for "fine-tuning never left the pretrained basin" | G | same |
| **MLI / Δ-monotonicity** | Monotone iff `L(θ_{α₁}) ≥ L(θ_{α₂})` for α₁<α₂ on `θ_α = θ₀ + α(θ_T−θ₀)`; report the smallest Δ ≥ 0 with `L(α₂)−L(α₁) < Δ` — **the height of the worst uphill bump on the W₀→W_n line** | G | Lucas et al., arXiv:2104.11044, 2021 |
| **Gauss length of the logit-interpolation curve** | `∫₀¹ ‖∂_α v̂(α)‖ dα`; **< π/2 ⇒ monotone loss** (MSE). Unit-free curvature of the function-space path; follows a power law with weight distance moved | G | same |
| Weight distance as MLI predictor | Networks that move further are more likely to be non-monotone — a cheap proxy for "did this fine-tune leave the local quadratic regime" | A/G | same |
| Curve-finding / Bézier / polygonal path + curve-length-to-chord ratio | `ℓ(θ) = E_{t∼U(0,1)}[L(φ_θ(t))]` — is there a *nonlinear* low-loss path; how much detour it needs | G | Garipov et al., arXiv:1802.10026, 2018 |
| **AutoNEB minimum energy path** | `p* = argmin_p max_{θ∈p} L(θ)` — the true saddle height, the strictest "same basin?" test | G | Draxler et al., arXiv:1803.00885, 2018 |
| Hyperplane-constrained tunnel + `d_lim = D − n` | Measures the **dimensionality** of the low-loss manifold connecting two checkpoints | G | arXiv:1906.04724, 2019 |
| Prediction disagreement vs weight-space cosine | Separates "moved far but computes the same thing" from "moved little but changed behavior" | H | Fort et al., arXiv:1912.02757, 2019 |
| **Layerwise Linear Feature Connectivity (LLFC)** | `c·f^(ℓ)(αθ_A+(1−α)θ_B) = αf^(ℓ)(θ_A) + (1−α)f^(ℓ)(θ_B)`; implied by weak additivity + commutativity — strictly stronger than LMC, and per-layer | H | Zhou et al., arXiv:2307.08286, 2023 |
| Mechanistic mode connectivity | Models are mechanistically similar iff they are invariant to the same interventions; barrier turned into a **trainable objective** to push a fine-tune off a mechanism | I | Lubana et al., arXiv:2211.08422, 2022 |
| Mode connectivity across adaptation configs | Barrier as a function of hyperparameters, tuning method, data, **and pretraining step** — the template for our question | G | Qin et al., arXiv:2210.14102, 2022 |
| **Connectivity between successive continually-pretrained checkpoints** | The closest published analogue of a W₀→…→W_n study | G | Qin et al., *Recyclable Tuning*, arXiv:2305.08702, 2023 |
| LMC at billion-parameter scale | Pythia-6.9B barrier 0.18; ViT-L stays > 69% top-1 along the path — the machinery runs at LLM scale | G | arXiv:2606.23607, 2026 |
| Permutation symmetry / weight matching / activation matching / STE matching | `W′_ℓ = PW_ℓ`, `W′_{ℓ+1} = W_{ℓ+1}Pᵀ`; SOBLAP is NP-hard for L>2 | K | Git Re-Basin, arXiv:2209.04836 |
| OT neuron alignment | Soft (and cross-width) generalization of permutation alignment | K | Singh & Jaggi, arXiv:1910.05653, 2019 |
| **Simultaneous WLC mod P** | Does **one** permutation keep barriers low across an entire training/pruning **sequence** — the only measure here natively defined on a sequence | G/K | Sharma et al., arXiv:2404.06498, 2024 |
| **Transformer symmetry group** | Head permutation `P_h = P ⊗ I_{d_h}`; residual-stream `X′ = XgG`; per-head invertible `M_Q`, `M_V` preserving attention logits and value-output products — **a plain neuron permutation is the wrong group for transformers** | K | arXiv:2606.23607, 2026 |
| Symmetry-orbit topology + curvature bound on approximate LMC | #components of the minimum ≤ #components of G; `d_max = (1/κ_max)[1−√(1−(κ_max‖w₂−w₁‖/2)²)]` | K/G | arXiv:2505.23681, 2025 |
| Top Hessian eigenvalue / trace / ESD | Power iteration; Hutchinson `Tr(H) = E[vᵀHv]`; SLQ spectral density | C | Yao et al., *PyHessian*, arXiv:1912.07145, 2019 |
| Outlier-to-bulk ratio ζ = λ₁/λ_K | Scale-invariant separation of outliers from bulk, tracked over a sequence | C/G | Ghorbani et al., arXiv:1901.10159, 2019 |
| **Effective dimensionality** | `N_eff(A,z) = Σ λ_i/(λ_i+z)` — how many directions of ΔW are *determined* by data; the flat null-space is the room a subsequent fine-tune can move in for free | C/G | Maddox et al., arXiv:2003.02139, 2020 |
| Rényi sharpness | `−H_α(H)` from `Tr(H^α)/Tr(H)^α` — a *shape* statistic of the spectrum, beats trace/λ_max/Fisher-Rao on Kendall-τ | C | arXiv:2510.07758, 2025 |
| **Gradient fraction in the top Hessian subspace** | `f_top = ‖g_top‖²/‖g‖²` — is ΔW being generated inside a tiny fixed subspace | G | Gur-Ari et al., arXiv:1812.04754, 2018 |
| **Top-eigenspace overlap between two times** | `(1/k)Σ‖P_top^(t)v_i^(t′)‖²` — a pairwise curvature-subspace similarity, the natural sequential analogue of a barrier | G | same |
| Parameter-mask ↔ Hessian-eigenbasis overlap (sketched) | `(1/k)‖Q₁ᵀQ₂‖²_F`, computed matrix-free via SEIGH; measured overlap ~10³× the random baseline | D/K | arXiv:2504.14701, 2025 (`github.com/andres-fr/hessian_overlap`) |
| K-FAC / EK-FAC | `F ≈ Ā ⊗ G`; EK-FAC IHVPs run to 52B parameters | C | Martens & Grosse, arXiv:1503.05671; Grosse et al., arXiv:2308.03296 |
| ε-sharpness / SAM ρ-sharpness / **adaptive (scale-invariant) sharpness** | `max_{‖T_w^{-1}δ‖≤ρ} L(w+δ) − L(w)` with `T_w = diag(\|w\|)` — **mandatory when ΔW changes layer norms** | C/K | Keskar arXiv:1609.04836; Foret arXiv:2010.01412; Kwon *ASAM* arXiv:2102.11600 |
| Worst/average-case adaptive m-sharpness | The definitive taxonomy — **and the finding that most of these fail to predict generalization across model families** | C/J | Andriushchenko et al., arXiv:2302.07011, 2023 |
| Second-order form of adaptive average sharpness | `S_avg^ρ(w,\|w\|) = (ρ²/2)·tr(∇²L ⊙ \|w\|\|w\|ᵀ) + O(ρ³)` — one Hutchinson run gives it, and the per-layer version names the straggler | C/D | arXiv:2410.16476, 2024 |
| PAC-Bayes σ / sharpness α′ + **granulated Kendall Ψ** | The reference implementations *and* the correct evaluation protocol for whether any flatness number is causally related to generalization | J | Jiang et al., arXiv:1912.02178, 2019 |
| **Estimators:** Pearlmutter HVP · power iteration + deflation · Hutchinson · **Hutch++** (O(1/ε) vs O(1/ε²) matvecs) · SLQ · distributed SLQ at 70B · SEIGH · Auto-PGD ascent | The practical primitives underneath every row above | C | Pearlmutter 1994; PyHessian; Meyer et al. arXiv:2010.09649; Ubaru et al. SIMAX 2017; *HessFormer* arXiv:2505.11564 |

### II.L4 — Continual learning, forgetting, and sequential adaptation

**Added in the comprehensive pass.** This family supplies the behavioral and optimizer-side
sequence instruments that the original `1 → n` question requires. The central object is not
one final score but a task-by-time matrix paired with weight-space trajectory measurements.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Accuracy matrix `R_{i,j}` | Performance on task `j` after learning through task `i`; the sufficient statistic from which the standard continual-learning scores are derived | H/G | Lopez-Paz & Ranzato, *Gradient Episodic Memory*, NeurIPS 2017, arXiv:1706.08840 |
| Final average accuracy | `A_T=(1/T)Σ_j R_{T,j}` | H/G | same |
| Backward transfer (BWT) | `(1/(T−1))Σ_{j<T}(R_{T,j}−R_{j,j})`; negative values are forgetting, positive values are beneficial backward transfer | H/G | same |
| Forward transfer (FWT) | `(1/(T−1))Σ_{j>1}(R_{j−1,j}−b_j)` relative to a no-transfer baseline `b_j` | H/G | same |
| Per-task forgetting | `F_j=max_{i<T}R_{i,j}−R_{T,j}`; report the distribution, not only its mean | H/G | Chaudhry et al., *Riemannian Walk for Incremental Learning*, ECCV 2018, arXiv:1801.10112 |
| Intransigence | Gap between the sequential learner and a joint/offline oracle on the newly learned task | H/G | same |
| Learning accuracy / diagonal score | `(1/T)Σ_j R_{j,j}` — immediate plasticity before later forgetting | H/G | continual-learning benchmark convention; GEM/RWalk |
| Learning-speed / sample-efficiency curve | Area under performance versus examples or steps for each task, then compare to single-task training | H/G | A-GEM, arXiv:1812.00420; INDEX-DERIVED sequence closure |
| Retention AUC and half-life | Area under retained performance versus later tasks/steps; first horizon at which a fixed fraction of the original gain is lost | H/G | INDEX-DERIVED sequence closure |
| Stability–plasticity frontier | Pareto curve of old-task retention versus new-task acquisition under a sweep of regularization/replay strength | H/G/I | INDEX-DERIVED; motivated by continual-learning evaluation |
| Order-permutation sensitivity | Mean, standard deviation, and worst case of final performance over task orders | F/G/J | OPCM, Tang et al., arXiv:2501.09522; continual-learning benchmark practice |
| EWC Fisher-weighted displacement | `Σ_i F_i(θ_i−θ_i*)²`; movement is priced by estimated importance to previous tasks | B/G/J | Kirkpatrick et al., *Overcoming Catastrophic Forgetting*, PNAS 2017, arXiv:1612.00796 |
| Synaptic-Intelligence path importance | Accumulate each parameter’s contribution along the optimization path, then normalize by its net displacement squared | D/G | Zenke et al., *Continual Learning Through Synaptic Intelligence*, ICML 2017, arXiv:1703.04200 |
| MAS output-sensitivity importance | Average absolute sensitivity of the model-output norm to each parameter on unlabeled data | D/H | Aljundi et al., *Memory Aware Synapses*, ECCV 2018, arXiv:1711.09601 |
| RWalk composite importance | Combines Fisher information with path-integral contribution and measures the resulting retention/intransigence trade-off | D/G/J | Chaudhry et al., arXiv:1801.10112 |
| GEM constraint violation rate | Fraction and magnitude of proposed gradients whose dot product with a stored-task gradient is negative | F/G | Lopez-Paz & Ranzato, arXiv:1706.08840 |
| A-GEM projection size | `‖g−g_projected‖/‖g‖` and frequency of projection against the episodic-memory reference gradient | F/G | Chaudhry et al., *Efficient Lifelong Learning with A-GEM*, ICLR 2019, arXiv:1812.00420 |
| PCGrad conflict rate / removed energy | Negative pairwise gradient-cosine rate and the fraction of gradient energy removed by conflict projection | F/G | Yu et al., *Gradient Surgery for Multi-Task Learning*, NeurIPS 2020, arXiv:2001.06782 |
| OGD protected-subspace occupancy | Fraction of a new gradient or update lying in the span of stored output gradients, plus residual after orthogonal projection | B/F/G | Farajtabar et al., *Orthogonal Gradient Descent for Continual Learning*, AISTATS 2020, arXiv:1910.07104 |
| Task-gradient covariance spectrum | Eigen-spectrum/effective rank of the matrix of task gradients; quantifies whether many tasks compete in a small subspace | C/F/G | INDEX-DERIVED closure from gradient-subspace CL methods |
| Task-update covariance / universal subspace | Spectrum of centered task vectors or per-layer update covariances across the task family | C/F | task-vector literature. ⚠️ Scope clause (audits C1+C3): arXiv:2512.05117 (*The Universal Weight Subspace Hypothesis*) does mode-wise spectral analysis of **weight matrices** across 1,100+ models — **not** covariance of centered task vectors, and it makes **no code-length claim**. Directionally related, definitionally distinct. |
| Incoming-update novelty fraction | `‖(I−P_{history})Δ_t‖²/‖Δ_t‖²`; genuinely new motion versus reuse of the accumulated span | F/G | OPCM, Tang et al., arXiv:2501.09522 |
| Cumulative span-growth curve | Rank/effective rank of `[Δ_1,…,Δ_t]` or of the mean projector as `t` grows | C/F/G | ReLoRA rank accumulation bound, arXiv:2307.05695; INDEX-DERIVED estimator |
| Random-walk scaling exponent | Fit `‖W_t−W_0‖∝t^α`; `α≈1/2` indicates diffusive accumulation, `α≈1` coherent drift. **Applies to the UNMANAGED sequential case only.** | A/G | INDEX-DERIVED. ⚠️ **Cited as a CONTRAST, not a source:** OPCM (arXiv:2501.09522) proves the *opposite* for its own method — `‖W_merged(t)−W(0)‖²_F ≤ max_i‖ΔW(i)‖²_F`, i.e. **bounded**, not accumulating. Its `λ(t)=√t` is the adaptive scaling factor applied to task vectors *to enforce* that bound, not an observed diffusive exponent. An earlier edition of this index read `λ(t)=√t` as the exponent and attributed the instrument to OPCM — that inverted the paper's theorem. Corrected by audit C1. |
| Geometry conflict | Normalized Bures–Wasserstein discrepancy between task-induced update covariances in a shared subspace | F/G | *Geometry Conflict*, arXiv:2605.09608 |
| State-relative geometry conflict | Conflict between an incoming task geometry and the evolving model/update state rather than only an isolated task pair | F/G | same |
| Subspace Alignment Ratio (SAR) | `SAR(Δ_t,Δ_M,k_M) = ‖Π_{k_M,M}Δ_t‖_F/‖Δ_t‖_F` with `Π_{k_M,M}=U_{k_M,M}U_{k_M,M}ᵀ` from the top-`k_M` **left singular vectors of the MERGED matrix `Δ_M`** — task-vs-merged, **one-sided by construction**. | B/F | Marczak et al., arXiv:2502.04959, ICML 2025. ⚠️ Corrected by audit C1: an earlier edition defined this as one task's update inside *another task's* subspace and instructed symmetrization — the paper's quantity has no second direction to symmetrize. **Duplicate of the row in §I/L4 above; see collision registry.** |
| Functional drift matrix | For every step `i` and task/probe `j`, store output KL, representation drift, and behavior change alongside `R_{i,j}` | H/G | INDEX-DERIVED completion of the accuracy matrix |
| Replay coverage / influence | Fraction of old-task gradient or influence mass represented by the replay buffer at each step | D/G/J | INDEX-DERIVED; TracIn/TRAK plus replay-based continual learning |
| Task-similarity → transfer calibration | Correlate weight/subspace/gradient similarity measured before integration with realized forward transfer and forgetting | F/H/J | Task2Vec, arXiv:1902.03545; Geometry Conflict, arXiv:2605.09608 |

**Minimum rule:** any sequential-fine-tuning claim should report the task/time accuracy matrix,
local and cumulative weight deltas, task order, and at least one geometry-aware compatibility
measure. “Final average accuracy” alone cannot distinguish immediate failure to learn from
successful learning followed by forgetting.

### II.L5 — Model lineage / provenance from weights (covered by the lead)

This community's job is literally "how many times, and how far, has this model been fine-tuned
from its ancestor" — the forensic form of our question.

| Tool | Definition | Class | Source |
|---|---|---|---|
| **Full-FT lineage distance** `ℓ_FT(u,v) = (1/L) Σ_l ℓ₂(u_l, v_l)` | Mean per-layer L2 distance between two models; low ℓ_FT ↔ an edge in the model tree (they report ρ = 0.99 with true edges) | A | Horwitz et al., *Unsupervised Model Tree Heritage Recovery* (MoTHer), arXiv:2405.18432, ICLR 2025 |
| **LoRA lineage distance** `ℓ_LoRA(u,v) = max_l rank(u_l − v_l)` (SVD with threshold ε) | Uses the fact that LoRA-related models differ by a *bounded-rank* matrix — rank of ΔW is the relatedness signal, not its norm | C | same |
| **Directional weight score (kurtosis)** `k(u) = Σ_l E[(u_l−μ)⁴]/(E[(u_l−μ)²])²` | 4th moment of the weight distribution. **Monotone with training direction** — rises during pre-training/generalization, *falls* during fine-tuning/specialization — so it orients the parent→child edge | G | same |
| *(negative result worth keeping)* variance, skewness, entropy as directional statistics | Tested and rejected: kurtosis was **the only** statistic that stayed (almost) monotone through fine-tuning | G/J | same |
| **Origin Tracer (LoRA-origin detection)** | SVD of the fine-tuned weights to expose the low-rank LoRA signature, then match rank patterns against candidate bases | C/D | *Origin Tracer*, arXiv:2505.19466 |

**MoTHer's stated limitations** (directly relevant to us): it needs to know each model's training
*stage* in advance; it assumes a shared architecture across the tree; merged/mixed-heritage models
are only preliminarily handled. **Origin Tracer's** stated weak point is permutation invariance —
i.e. the gauge problem (class K) that undermines naive weight-space comparison.

*Verification note:* the Origin Tracer row was extracted from a PDF summarizer rather than from
the paper's own equations; treat its formula-level detail as unconfirmed until re-read.

### II.L6 — Model editing, sequential editing, and machine unlearning

**Added in the comprehensive pass.** Editing turns a weight delta into an explicit causal
object: a proposed fact/behavior change is inserted, removed, or reversed, and the surrounding
model is tested for collateral effects. Unlearning adds a stronger reference—the model that
would have resulted had the forgotten data never been trained on.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Causal-tracing indirect effect | Corrupt a factual prompt, restore an activation at one layer/token, and measure recovered target probability; localizes where an association is mediated | D/H/I | Meng et al., *Locating and Editing Factual Associations in GPT* (ROME), NeurIPS 2022, arXiv:2202.05262 . **⚠ REFUTED SCOPE (audit C3):** Hase et al., *Does Localization Inform Editing?*, arXiv:2301.04213 — "localization conclusions from representation denoising do not provide any insight into which model MLP layer would be best to edit." Causal tracing locates where information is *mediated*; it does **not** license an editing target.|
| Edit update rank / singular spectrum | Rank, spectrum, stable/effective rank, and left/right localization of the applied edit matrix | A/C/D | ROME; MEMIT, arXiv:2210.07229; INDEX-DERIVED reporting rule |
| Edit residual on target keys | `‖(W+Δ)K_edit−V_target‖_F`; direct linear-system fit error before full-model evaluation | H/I | ROME; MEMIT |
| Efficacy | Success on the exact edit request: target probability, rank, accuracy, or logit margin after editing | H | CounterFact/ROME; KnowEdit, arXiv:2401.01286 |
| Generalization / paraphrase | Success on semantically equivalent prompts, aliases, and paraphrases not used to construct the edit | H | CounterFact/ROME; KnowEdit |
| Locality / specificity | Change on nearby but non-target facts and unrelated prompts; report both output drift and task accuracy | H/I | ROME; MEND, arXiv:2110.11309; KnowEdit |
| Fluency | Generation entropy/perplexity and degeneration indicators after editing | H | ROME/MEMIT editing evaluation convention |
| Consistency | Semantic agreement of free generations with the edited fact across prompts | H | ROME/MEMIT; AlphaEdit evaluation |
| Portability | KnowEdit's Portability has exactly three parts: **Alias**, **Compositionality & Reasoning**, **Logical Generalization** | H | KnowEdit, arXiv:2401.01286. ⚠️ Corrected by audit C1: an earlier edition added "cross-lingual prompts", which is not one of KnowEdit's three components. |
| Multi-hop edit score | Accuracy on questions requiring one or more edited facts inside a reasoning chain | H | Zhong et al., *MQuAKE*, arXiv:2305.14795 |
| MEND drawdown | Performance loss on unedited examples while maintaining edit success; evaluate across edit batches and model sizes | H/I | Mitchell et al., *Fast Model Editing at Scale* (MEND), ICLR 2022, arXiv:2110.11309 |
| Knowledge-neuron attribution | Integrated-gradient attribution of a factual prediction to individual feed-forward neurons; overlap and intervention validate localization | D/I | Dai et al., *Knowledge Neurons in Pretrained Transformers*, ACL 2022, arXiv:2104.08696 |
| Per-edit retention curve | For edit `e_s`, track efficacy after each later edit `t>s`; report AUC, half-life, and terminal retention | G/H | sequential model-editing literature; AlphaEdit, arXiv:2410.02355; BetaEdit, arXiv:2605.09285 |
| Sequential forgetting distribution | Distribution over old edits of `best_previous−current`, not only the mean | G/H | INDEX-DERIVED transfer of continual-learning forgetting |
| Recency bias | Slope of retained efficacy versus edit age and the newest-vs-oldest performance gap | G/H | sequential editing benchmark convention; INDEX-DERIVED explicit estimand |
| Edit-interference matrix | Effect of edit `i` on edit `j` in logits/accuracy; directional matrix exposes asymmetric interference | F/H/I | INDEX-DERIVED; motivated by MEMIT/AlphaEdit/BetaEdit |
| Edit support/subspace overlap | Pairwise support Jaccard, task-vector cosine/raw inner product, and principal-angle overlap between edit updates | B/D/F | task-vector and editing literature; INDEX-DERIVED battery |
| Cumulative perturbation | `‖Σ_{s≤t}Δ_s‖_F`, per-layer and relative to base, tracked over edit count | A/G | BetaEdit, arXiv:2605.09285 |
| Per-edit amplification / norm-feedback factor | Growth of update norm as a function of current weight norm and edit index; fit multiplicative recurrence when present | A/G | ultra-long-horizon sequential editing, arXiv:2602.02543 |
| Null-space projector residual | `‖K_preserveᵀP‖_F` or operator norm; measures whether a claimed null space is numerically null | B/J | AlphaEdit, arXiv:2410.02355 |
| Preserved-knowledge leakage | `‖ΔP K_preserve‖` or output drift on preserved keys; small singular values can make an approximate null space leak | H/J | AlphaEdit; BetaEdit, arXiv:2605.09285 |
| Protected-subspace occupancy | Fraction of each edit removed by the preservation projector and the residual edit energy that survives | B/G/I | AlphaEdit |
| History-aware overlap suppression | Compare pairwise inner products and cumulative norm for history-aware versus history-agnostic updates | F/G/I | BetaEdit, arXiv:2605.09285 |
| Edit capacity | Largest edit count satisfying predeclared efficacy, retention, locality, and general-capability thresholds; right-censor if not reached | E/G/H | INDEX-DERIVED; motivated by AlphaEdit reproducibility arXiv:2606.26783 and long-horizon editing |
| Capacity failure point / corruption onset | First edit index where broad capability, fluency, or subsequent editability crosses a floor | G/H | BetaEdit, arXiv:2605.09285; AlphaEdit reproducibility, arXiv:2606.26783 |
| Reversibility / inverse edit | Apply a constructed inverse or restore the base slice; measure recovery of both target and non-target behavior | F/H/I | INDEX-DERIVED causal closure |
| Edit-order commutator | Apply two or more edits in different orders; compare final weights, logits, and retained facts | F/G/I | INDEX-DERIVED; commutator-defect literature arXiv:2607.16821 |
| General-capability drift | MMLU or a broad benchmark vector versus edit count, with matched no-edit checkpoint controls | H/G | BetaEdit; AlphaEdit reproducibility |
| Safety/refusal drift | Safety benchmark and refusal-behavior change versus edit count, independently of edit efficacy | H/G | AlphaEdit reproducibility, arXiv:2606.26783 |
| Exact-unlearning parameter distance | Gauge-aligned distance from an unlearned model to a model retrained without the forget set; parameter distance is secondary to function equivalence | A/K/H | machine-unlearning evaluation; INDEX-DERIVED gauge caveat |
| Retrain-equivalence in function space | KL, prediction disagreement, representation distance, and task scores between unlearned and leave-data-out retrained models | H/J | TOFU, arXiv:2401.06121; machine-unlearning literature |
| Forget/retain utility vector | Separate performance on forget data, retain data, and unrelated/general tasks; do not collapse them before showing the trade-off | H | TOFU, arXiv:2401.06121 |
| Membership-inference advantage / AUC | Can an attacker distinguish forgotten examples from nonmembers after unlearning? | H/J | Zero-Shot Machine Unlearning, arXiv:2201.05629; standard privacy evaluation |
| Canary exposure | `log₂\|R\|−log₂ rank_θ(s)` for inserted secrets/canaries; measures extractable memorization | H | Carlini et al., *The Secret Sharer*, arXiv:1802.08232 |
| Residual influence after deletion | Influence/TRAK/TracIn attribution of forgotten examples after unlearning, compared with a leave-data-out retrain | H/I/J | Influence Functions, arXiv:1703.04730; TRAK, arXiv:2303.14186; INDEX-DERIVED unlearning use |
| Anamnesis / relearning index | Relative speed with which forgotten information is relearned; a model that relearns instantly may still retain latent traces | G/H/I | Chundawat et al., *Zero-Shot Machine Unlearning*, arXiv:2201.05629 |
| Hazardous-capability removal vs utility | Target benchmark reduction paired with preserved general/domain capability, rather than target-score reduction alone | H/I | Li et al., *WMDP*, arXiv:2403.03218 |
| Extraction/reconstruction test | Attempt black-box or white-box recovery of deleted/edited content; report success relative to base and retrained controls | H/I/J | memorization/unlearning evaluation; INDEX-DERIVED |
| Diff Interpretation Tuning (DIT) / semantic edit decoding | Ask questions about what changed and score a learned interpreter against synthetic ground truth | H/I | Goel et al., *Learning to Interpret Weight Differences in Language Models*, arXiv:2510.05092 |

**Critical distinction:** an edit can have high efficacy while failing locality, retention,
general capability, or future editability. A null-space theorem is not an empirical guarantee
unless the numerical projector residual, preserved-key leakage, and long-horizon behavior are
measured.

### II.L7 — Function-space, representation-space, and behavioral drift

**Added in the comprehensive pass.** Weight distance is only a proxy. This family asks
whether two checkpoints compute the same function on the same inputs, expose the same
features, and preserve the same local derivatives. Every representation metric must state
its invariance group, sample set, centering, dimensionality reduction, and chance/null model.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Logit displacement | Per-example `‖z_n−z_0‖₂`, cosine, max absolute change, and class/token-wise decomposition | H | standard function-space primitive; INDEX-DERIVED closure |
| Predictive KL / reverse KL / symmetric JS | Distributional change between `p_0(y\|x)` and `p_n(y\|x)`; direction must be named | H | standard information-theoretic distances |
| Total variation / Hellinger / Wasserstein | Alternative output-distribution distances with different sensitivity to low-probability mass and support shifts | H | standard probability metrics; INDEX-DERIVED closure |
| Prediction disagreement | Fraction of inputs whose argmax/token prediction changes, optionally conditioned on either model being correct | H | Fort et al., arXiv:1912.02757 |
| Top-k set overlap | Jaccard/recall overlap of top-k tokens or classes, plus rank correlation over the full candidate list | H | INDEX-DERIVED behavioral primitive |
| Margin shift | Change in target-vs-runner-up or correct-vs-best-wrong logit margin | H | standard classification diagnostic |
| NLL / perplexity delta | Per-token and sequence-level log-likelihood change, with distribution over domains and examples | H | standard language-model evaluation |
| Calibration drift | ECE, adaptive ECE, Brier score, log score, and reliability-diagram change | H/J | standard calibration metrics |
| Entropy / diversity drift | Predictive entropy, sequence diversity, repetition, and degeneration statistics | H | editing and generation evaluation conventions |
| Behavior vector distance | Distance/cosine between the complete vector of task, safety, calibration, and robustness scores | H | INDEX-DERIVED; prevents cherry-picking one benchmark |
| Robustness/OOD drift | Difference under distribution shift, corruptions, adversarial perturbations, and prompt paraphrases | H | standard robustness evaluation |
| Trigger-conditioned behavior gap | Difference between triggered and non-triggered behavior, including a trigger-search or oracle-trigger roofline | H/I | DIT, arXiv:2510.05092; backdoor evaluation |
| SVCCA | SVD-reduce each activation matrix, then use canonical correlations between retained subspaces | H | Raghu et al., *SVCCA*, NeurIPS 2017, arXiv:1706.05806 |
| PWCCA | Projection-weight canonical correlations by how much each CCA direction contributes to the original representation | H | Morcos et al., *Insights on Representational Similarity*, NeurIPS 2018, arXiv:1806.05759 |
| Linear CKA | Centered `‖XᵀY‖_F²/(‖XᵀX‖_F‖YᵀY‖_F)`; invariant to isotropic scaling and orthogonal transforms | H/K | Kornblith et al., *Similarity of Neural Network Representations Revisited*, ICML 2019, arXiv:1905.00414 |
| Kernel/RBF CKA | Normalized HSIC between nonlinear Gram matrices; probe bandwidth and centering sensitivity | H/J | same |
| Debiased CKA / unbiased HSIC | Correct finite-sample upward bias, especially when feature dimension is large relative to examples | H/J | Song et al. 2012 (unbiased HSIC estimator); popularized for CKA by Nguyen, Raghu & Kornblith, arXiv:2010.15327. ⚠️ Corrected by audit C1: previously cited to Ding et al., arXiv:2108.01661, which contains **no** discussion of debiased CKA, unbiased HSIC, or finite-sample bias. (Ding is a valid citation for *Orthogonal Procrustes as a strong classical baseline* — used there instead.) |
| Representational Similarity Analysis (RSA) | Spearman/Pearson agreement between pairwise representational dissimilarity matrices | H | RSA literature; used broadly in neural representation comparison |
| Orthogonal Procrustes distance | `min_R ‖XR−Y‖_F` for `RᵀR=I`; report normalized residual and fitted rotation | H/K | generalized shape-metric literature, arXiv:2110.14739 |
| Generalized shape distance | Quotient representations by chosen translation/scale/rotation groups before measuring shape difference | H/K | Williams et al., *Generalized Shape Metrics on Neural Representations*, NeurIPS 2021, arXiv:2110.14739 |
| mKNN / neighborhood overlap | Fraction of nearest-neighbor relations preserved between representations | H | Huh et al., *The Platonic Representation Hypothesis*, arXiv:2405.07987 (canonical mutual-kNN alignment). ⚠️ Corrected by audit C1: previously cited to arXiv:2601.17093 (*The Triangle of Similarity*), whose three facets are CKA/Procrustes, LMC/JSD, and pruning robustness — **no kNN or neighborhood-overlap metric appears in it**. |
| Trustworthiness / continuity | Separate false-neighbor introduction from true-neighbor loss after representation drift | H | manifold-learning metrics; INDEX-DERIVED use for model comparison |
| Linear predictivity | Held-out ability of one representation to linearly predict another, with ridge regularization selected without test leakage | H/J | representation-similarity literature; repo control-decode instruments |
| Probe transfer matrix | Train a probe on checkpoint `i`, evaluate on checkpoint `j`; asymmetry reveals coordinate drift and feature loss | F/G/H | INDEX-DERIVED sequence-native probe |
| Feature-stitching penalty | Insert a learned interface between layers of two models and measure task loss relative to native composition | H/I | Bansal et al., *Revisiting Model Stitching*, arXiv:2106.07682 |
| Direct feature matching | Evaluate representation matching independently of downstream task-loss adaptation, which can hide incompatibility | H/J | *How Not to Stitch Representations*, arXiv:2412.11299 |
| Jacobian alignment | Cosine, Frobenius distance, and principal-angle overlap between input→logit or activation→logit Jacobians | H/B | INDEX-DERIVED; local function-space differential |
| Jacobian effective rank / sensitive subspace | Spectrum and effective rank of the policy/logit Jacobian; compare how sensitive directions move across checkpoints | C/H | repo `π`-Jacobian control subspace; INDEX-DERIVED extension |
| NTK Frobenius distance | Difference between neural tangent kernels on a fixed probe set | H/G | INDEX-DERIVED. ⚠️ Scope clause (audit C1): Malladi et al., arXiv:2210.05643 argues fine-tuning is often *kernel-describable*; it does **not** define an inter-checkpoint NTK Frobenius distance. The pointer motivates the kernel view, it does not source this instrument. |
| NTK target alignment | Kernel alignment with labels/targets and its change through fine-tuning | H/G | arXiv:2105.14301; matrix-free NTK instrumentation arXiv:2511.10796 |
| NTK spectrum / effective rank | Trace, norm, spectral density, effective rank, and top-eigenspace overlap without materializing the full kernel | C/H/G | matrix-free NTK instrumentation, arXiv:2511.10796 |
| Activation covariance spectrum | Layerwise covariance eigen-spectrum, anisotropy, participation ratio, and subspace drift on identical inputs | C/H/G | standard representation analysis; INDEX-DERIVED battery |
| Feature anisotropy / collapse | Mean pairwise cosine, covariance condition number, rank, and uniformity metrics | C/H | representation-collapse literature; INDEX-DERIVED closure |
| Attention-map distance and head matching | JS/cosine/CKA between attention patterns with permutation-aware head assignment | D/H/K | INDEX-DERIVED transformer-specific instrument |
| SAE feature overlap | Match sparse-autoencoder features by activation correlation or decoder cosine; report matched mass, births, deaths, and splits | D/F/H/K | sparse-feature interpretability literature; INDEX-DERIVED sequence instrument |
| Concept-vector alignment | Angle/projection between linear concept directions across checkpoints, with probe and causal validation | B/H/I | concept-erasure/steering literature; causal-abstraction framework arXiv:2301.04709 |
| Layer-of-emergence / migration | For a fixed decodable concept or behavior, track the earliest/peak layer and its movement over checkpoints | D/G/H | INDEX-DERIVED |
| Representation-drift trajectory | Apply any similarity metric to every checkpoint pair, then analyze the resulting time-distance matrix, not only endpoints | F/G/H | INDEX-DERIVED sequence closure |
| Layerwise Linear Feature Connectivity | Test whether interpolated weights yield the corresponding linear interpolation of layer features **up to a positive scalar `c`** (Def. 2 requires `∃c>0`; without it the stated test is strictly false in the paper's own framing) | G/H | Zhou et al., arXiv:2307.08286. ⚠️ **Duplicate of the LLFC row in §II.L7 above**, which states the constant correctly — flagged by audit C1 cross-check. |
| DIT diff-description evaluation | Given base, fine-tuned model, and a natural-language question about their difference, score the answer against known ground truth | H | Goel et al., arXiv:2510.05092 |
| Diff Interpretation Tuning (Dit) | Train an adapter on synthetic labeled weight diffs so a compatible model describes hidden behavior or learned knowledge in natural language | H/I | same |
| Interpreter generalization matrix | Cross rank, full-FT/LoRA, architecture, task family, and trigger type; a semantic interpreter is not comprehensive without out-of-family transfer | H/J | same; INDEX-DERIVED reporting expansion |

**Non-substitutability rule:** high CKA, low KL, equal task accuracy, and successful stitching
are different claims. A complete study uses at least one output-distribution measure, one
representation measure, one derivative/kernel measure, and one task-relevant behavioral
measure.

### II.L8 — Gradient, optimizer-state, and training-dynamics instruments

**Added in the comprehensive pass.** `ΔW` is the integral of an optimizer-mediated process,
not merely a difference of endpoints. This family separates the gradient the data offers,
the direction the optimizer takes, the path actually traveled, and the numerical coordinate
system in which that path is recorded.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Per-step gradient norm | `‖g_t‖` globally and by layer/matrix, before clipping and regularization | A/D/G | standard optimizer instrumentation; INDEX-DERIVED reporting rule |
| Per-step update norm | `‖δ_t‖` after optimizer preconditioning, clipping, weight decay, and precision casts | A/D/G | standard optimizer instrumentation |
| Update-to-weight ratio | `‖δ_t‖/‖W_t‖` per tensor and globally | A/G/K | LARS/LAMB-style trust-ratio literature; INDEX-DERIVED general use |
| Coordinate effective learning rate | `δ_{t,i}/(−g_{t,i})` where defined; summarize its distribution by layer and sign | D/G | adaptive-optimizer diagnostics; INDEX-DERIVED |
| Raw-gradient ↔ realized-update cosine | `cos(g_t,−δ_t)`; measures how much the optimizer rotates the offered direction | B/G | INDEX-DERIVED; optimizer geometry |
| Momentum alignment | `cos(m_t,g_t)` and `cos(m_t,δ_t)`; detects stale momentum and directional smoothing | B/G | standard momentum diagnostic |
| Preconditioner anisotropy | Condition number, entropy, and concentration of Adam/RMSProp second-moment scales or an approximate preconditioner | C/D/G | INDEX-DERIVED optimizer-state instrument |
| Optimizer-state occupancy in a subspace | Fraction of momentum or second-moment mass inside a selected weight/gradient bank | B/G | repo `vhat_share`; INDEX-DERIVED extension to momentum |
| Gradient noise scale | Ratio of stochastic gradient covariance to squared mean gradient; estimate critical batch scale and its trajectory | C/G | McCandlish et al., *An Empirical Model of Large-Batch Training*, arXiv:1812.06162 |
| Gradient covariance spectrum | Eigen-spectrum, trace, **stable rank `‖·‖_F²/‖·‖_2²` and entropy effective rank `exp(H(λ_i/Σλ_j))` — these are different estimands, report both by name**; top-eigenspace overlap across steps/tasks | C/F/G | arXiv:2212.02083 — this *is* the paper's own positive claim ("covariance spectra of stochastic gradients have the power-law structures overlooked by previous studies") |
| Gradient tail index / non-Gaussianity | Kurtosis, Hill/power-law tail estimate, and outlier contribution to update energy. **⚠ You must declare the axis.** Verified at the source: dimension-wise gradients *do* show power-law tails; **iteration-wise gradients and minibatch gradient noise usually do NOT** | C/G/J | **CORRECTED (was an inverted citation).** Positive heavy-tail claim: Şimşekli et al., arXiv:1901.06053. arXiv:2212.02083 (Xie et al., *On the Overlooked Structure of Stochastic Gradients*) is the **refutation**, not a member of that literature — cite it as a negative control |
| Task-gradient cosine matrix | Signed pairwise cosine and raw inner product between task/objective gradients | F/G | PCGrad, arXiv:2001.06782; multi-task optimization literature |
| Negative-conflict rate | Fraction of task pairs or minibatches with negative gradient inner product | F/G | PCGrad |
| Gradient sign consistency | `‖Σ_t g_t‖/Σ_t‖g_t‖` per coordinate/column/block, plus the finite-sample floor | D/G | repo `consistency`; INDEX-DERIVED generalization |
| Cumulative-gradient ↔ displacement ratio | Compare energy offered by gradients with net displacement delivered by the optimizer | B/G | repo gradient-share/motion-share and delivery-ratio instruments |
| Optimization work | `Σ_t ⟨g_t,δ_t⟩`, separated into data loss, regularizer, and weight-decay terms | G | INDEX-DERIVED discrete line integral |
| Loss decrease per unit motion | `−ΔL/‖δ_t‖` or `−ΔL/Σ‖δ_t‖`; efficiency of movement in parameter space | G | INDEX-DERIVED |
| Path length / chord ratio | `Σ_t‖δ_t‖ / ‖W_T−W_0‖`; equals 1 for a straight monotone path and grows with cancellation/detour | G | mode-connectivity/trajectory literature; INDEX-DERIVED canonical scalar |
| Step-to-step turning angle | `arccos(⟨δ_t,δ_{t+1}⟩/(‖δ_t‖‖δ_{t+1}‖))` | G | INDEX-DERIVED |
| Velocity / acceleration / jerk | First, second, and third finite differences of checkpoint weights after normalizing for step spacing | G | INDEX-DERIVED trajectory geometry |
| Trajectory PCA / intrinsic dimension | PCA/SVD of centered checkpoint vectors or step vectors; report explained variance and participation ratio | C/G | trajectory-subspace literature; INDEX-DERIVED |
| Mean-squared displacement exponent | Fit `E‖W_{t+τ}−W_t‖²∝τ^β`; `β<1`, `=1`, `>1` indicate subdiffusive, diffusive, superdiffusive motion | G | INDEX-DERIVED stochastic-process instrument |
| Hurst exponent | Long-memory/self-similarity estimate of projected step sequences, with surrogate-data controls | G/J | standard time-series metric; INDEX-DERIVED use |
| Lag autocorrelation | Autocorrelation of step, gradient, or projected components after removing the time mean | G | repo `lag_autocorr`; standard time-series analysis |
| Power spectral density / wavelet energy | Frequency-scale decomposition of optimizer motion; detects oscillation, periodicity, and multi-timescale dynamics | G | INDEX-DERIVED |
| Change-point statistic | Detect abrupt shifts in update mean, covariance, rank, direction, or functional behavior; report uncertainty in change time | G/J | standard change-point methods; INDEX-DERIVED |
| Direction convergence | `cos(Δ_{0→t},Δ_{0→T})` and per-layer variants | B/G | Ilharco et al., *Task Arithmetic*, arXiv:2212.04089 |
| Online-gradient ↔ final-delta cosine | `cos(g_t,Δ_{0→T})` or `cos(δ_t,Δ_{0→T})`; when did the eventual direction become predictable? | B/G | INDEX-DERIVED |
| Sharpness / top Hessian eigenvalue | `λ_max(H_t)` and Hessian trace/spectrum at checkpoints | C/G | PyHessian, arXiv:1912.07145 |
| Edge-of-stability ratio | `η_t λ_max(H_t)` with optimizer-appropriate metric; track time above/below the stability threshold | C/G | Cohen et al., *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*, arXiv:2103.00065 |
| Edge-of-stability dwell time | Fraction and longest consecutive duration near the stability boundary | G | INDEX-DERIVED sequence summary of edge-of-stability |
| Generalized / adaptive sharpness | Sharpness in a scale-invariant or optimizer-induced norm rather than raw Euclidean coordinates | C/G/K | ASAM, arXiv:2102.11600; generalized non-Euclidean sharpness, arXiv:2603.05002 |
| NTK drift and alignment | Track kernel distance, eigenspaces, and label alignment as optimization proceeds | C/G/H | arXiv:2210.05643 (Malladi et al.) **is** fine-tuning kernel work. arXiv:2111.00034 (Atanasov et al., *silent alignment*) is **small-init training from scratch, NOT fine-tuning** — a rich-regime result; transporting it to a fine-tune-from-pretrained ΔW is a regime transfer that must be declared |
| Gradient fraction in top-Hessian subspace | `‖P_top g_t‖²/‖g_t‖²` and its trajectory | B/G | Gur-Ari et al., arXiv:1812.04754 |
| Clipping saturation | Fraction of steps/examples/coordinates clipped and fraction of proposed gradient energy removed | D/G/J | INDEX-DERIVED optimizer diagnostic |
| Weight-decay contribution | Separate decoupled decay motion from data-gradient motion; report their cosine and norm ratio | A/B/G | AdamW decomposition; INDEX-DERIVED |
| Normalization-induced effective update | Change after folding/unfolding norm gains; distinguishes nominal parameter motion from effective linear-map motion | G/K | repo gauge instruments; INDEX-DERIVED |
| Optimizer-state reset intervention | Continue from identical weights with and without momentum/Adam-state reset; measure path and behavior divergence | G/I | INDEX-DERIVED causal optimizer test |
| Frozen-preconditioner intervention | Hold the optimizer metric fixed while continuing training to isolate state evolution from gradient evolution | G/I | INDEX-DERIVED |
| Optimizer swap | Continue from the same checkpoint/data with SGD, momentum, AdamW, or natural-gradient approximations | G/I/K | repo optimizer-swap intervention; continual optimization literature |
| Batch/data-order sensitivity | Run matched permutations of minibatch order; compare endpoint dispersion, path geometry, and function | F/G/J | INDEX-DERIVED |
| Seed synchronization / trajectory agreement | Time-resolved pairwise cosine, Procrustes/CKA, and functional agreement across seeds | F/G/H | INDEX-DERIVED |
| Dynamic time warping of trajectories | Align runs whose progress clocks differ before comparing projected motion or behavioral curves | G/J | standard time-series method; INDEX-DERIVED |
| Mixed-precision numerical drift | Difference between fp32/fp64 reference and training precision in updates, optimizer state, and cumulative endpoint | G/J/K | INDEX-DERIVED numerical-control requirement |
| Optimizer equivariance residual | Apply an exact model symmetry, transform optimizer state, and measure divergence after one or many steps | G/K/J | repo SGDM/Adam equivariance controls; symmetry literature |
| Commutator and additivity defect | Second-order order dependence predicted from cross-Hessian–gradient terms; identify the linear regime | F/G | arXiv:2607.16821 |

**Sampling warning:** velocity, acceleration, autocorrelation, diffusion, and change-point
measurements are meaningless unless checkpoint spacing is recorded and either held constant
or explicitly corrected.

### II.L9 — Data attribution, memorization, and example-level causality

**Added in the comprehensive pass.** These instruments connect a macroscopic weight delta to
the examples, datasets, or tasks that generated it. Approximate attribution is not self-validating:
every method should be calibrated against finite reweighting, group removal, or retraining on a
tractable subset.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Influence-function scalar | `I_up,loss(z,z_test) = −g_testᵀH^{-1}g_train` = effect of **upweighting**. **Removal is a different quantity with the opposite sign**: `θ̂_{−z} − θ̂ ≈ −(1/n)·I_up,params`. Reporting a removal effect with the upweighting sign silently inverts every helpful/harmful label — and the adjacent signed helpful/harmful-mass row turns on this | H/I/J | Koh & Liang, *Understanding Black-box Predictions via Influence Functions*, ICML 2017, arXiv:1703.04730 |
| Parameter influence vector | `−H^{-1}g_train`; predicted weight displacement caused by infinitesimal reweighting | B/G/I | same |
| Influence approximation fidelity | Correlation/error versus actual leave-one-out or finite-upweight retraining; required because Hessian approximations can fail | J | Influence Functions; INDEX-DERIVED validity rule |
| TracIn score | Sum of gradient dot products between training and test examples over checkpoints, weighted by learning rate | F/G/H | Pruthi et al., *Estimating Training Data Influence by Tracing Gradient Descent*, NeurIPS 2020, arXiv:2002.08484 |
| Checkpoint contribution profile | Per-checkpoint TracIn contribution rather than only the sum; localizes when an example became influential | G/H | TracIn; INDEX-DERIVED sequence expansion |
| Representer value | Decompose a prediction into weighted similarities to training examples under a representer theorem | H | Yeh et al., *Representer Point Selection*, NeurIPS 2018, arXiv:1811.09720 |
| TRAK attribution | Random-projected gradient features plus an after-kernel solve to attribute behavior at scale | H/J | Park et al., *TRAK: Attributing Model Behavior at Scale*, ICML 2023, arXiv:2303.14186 |
| Datamodel coefficient | Fit a predictive model from subset membership to model output; coefficient estimates each example’s contribution | H/J | Ilyas et al., *Datamodels*, ICML 2022, arXiv:2202.00622 |
| Data Shapley value | Average marginal contribution of an example over training-set coalitions | H/I/J | Ghorbani & Zou, *Data Shapley*, ICML 2019, arXiv:1904.02868 |
| Leave-one-out / leave-group-out retraining | Gold-standard finite causal effect of removing data, used to calibrate influence approximations | H/I/J | standard data-valuation reference |
| Attribution rank agreement | Spearman/Kendall/top-k overlap among influence, TracIn, TRAK, datamodels, and retraining truth | J | INDEX-DERIVED metric-agreement requirement |
| Attribution stability | Test–retest/split-half/seed stability of the ranked influential examples | J | INDEX-DERIVED |
| Influence concentration / entropy | How much total positive or negative influence is carried by the top examples; report Lorenz/Gini/entropy | C/D/H | INDEX-DERIVED |
| Signed helpful/harmful mass | Separate positive and negative attribution mass rather than taking absolute values | F/H | influence-function and TracIn conventions; INDEX-DERIVED aggregation |
| Layer/module influence decomposition | Decompose gradient-dot-product or quadratic influence by layer, matrix type, head, or parameter block | D/H | EK-FAC influence scaling, arXiv:2308.03296; INDEX-DERIVED |
| Source/task/batch attribution | Aggregate example influences by dataset source, task, domain, label, or minibatch | D/F/H | INDEX-DERIVED |
| Per-example gradient alignment with ΔW | `cos(g_z,ΔW)` and raw `⟨g_z,ΔW⟩`, optionally under Fisher/Hessian metric | B/F/H | INDEX-DERIVED bridge from data to weight delta |
| Per-example projected write energy | `‖P_U g_z‖²/‖g_z‖²` or predicted update energy into a discovered delta subspace | B/D/H | INDEX-DERIVED |
| Influence-through-time matrix | Influence of each training example/task on each later checkpoint behavior; supports retention and forgetting analysis | F/G/H | TracIn plus INDEX-DERIVED sequence closure |
| Influence on forgetting | Attribution of an old-task performance drop to later examples/tasks, validated by group removal or replay | F/G/H/I | INDEX-DERIVED continual-learning application |
| Example forgetting events | Count transitions from correct to incorrect during training and identify never-learned/forgettable examples | G/H | Toneva et al., *An Empirical Study of Example Forgetting*, ICLR 2019, arXiv:1812.05159 |
| Memorization score | Change in prediction when an example is included versus excluded from training | H/J | **Definition**: Feldman, arXiv:1906.05271 (a *theoretical* paper). **The subset-based estimator** (train many models on random subsets, average) is a different paper: Feldman & Zhang, *What Neural Networks Memorize and Why*, arXiv:2008.03703 |
| Canary exposure | `log₂\|R\|−log₂ rank_θ(s)` for a secret sampled from reference space `R` | H | Carlini et al., arXiv:1802.08232 |
| Membership-inference advantage / AUC | Ability to infer whether an example was in the training set from outputs or white-box signals | H/J | membership-inference literature; unlearning benchmarks |
| Extraction success | Rate and rank with which training sequences can be reconstructed or emitted, conditioned on prompts and attack budget | H/I | memorization/extraction literature; INDEX-DERIVED reporting rule |
| Deletion residual | Attribution, exposure, membership, and output difference remaining after deleting/unlearning a data subset | H/I/J | unlearning literature; INDEX-DERIVED |
| Task/dataset fingerprint from ΔW | Predict the fine-tuning dataset/task from task-vector geometry; evaluate with held-out datasets and recipes | F/H | Gueta et al., arXiv:2302.04863; model-provenance literature |
| Natural-language data-summary recovery | Recover a semantic description of fine-tuning data from the weight diff and score against known summaries | H | DIT, arXiv:2510.05092 |
| Poison/backdoor attribution | Identify which examples or data sources caused a hidden behavior; validate by removal/retraining | D/H/I/J | Influence/TracIn/TRAK plus DIT; INDEX-DERIVED |
| Data-group interaction | Shapley interaction or pairwise retraining residual: combined contribution minus sum of individual contributions | F/H/I | cooperative-game data valuation; INDEX-DERIVED |
| Attribution transport across checkpoints | Whether influential-example rankings remain stable after later fine-tunes or must be recomputed in the new state | F/G/H | INDEX-DERIVED |

**Causal hierarchy:** gradient similarity is associative evidence; influence functions are a
local counterfactual approximation; leave-one-out or group-removal retraining is the finite
intervention. Report which level is being claimed.

### II.L10 — Compression, pruning, quantization, sparsity, and rate–distortion

**Added in the comprehensive pass.** “Low rank” is only one possible code. A delta may be
compressible by sparse support, shared bases, dictionaries, quantization, tensor structure,
or conditional coding across a sequence even when its SVD rank is high.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Exact support density | `‖ΔW‖₀/numel` under an explicit zero/tolerance convention | D/E | standard sparsity primitive; INDEX-DERIVED reporting rule |
| L1/L2 ratio | `‖ΔW‖₁/‖ΔW‖₂` or normalized variants; coarse spread/sparsity proxy | C/E | standard sparse approximation |
| Hoyer sparsity | `(√n−‖x‖₁/‖x‖₂)/(√n−1)` in `[0,1]` | C/E | Hoyer, JMLR 2004 |
| Gini / Lorenz concentration | Inequality of absolute entry, row, column, or singular-value energy | C/D/E | standard concentration metrics; INDEX-DERIVED |
| Entry entropy and tail shape | Entropy, kurtosis, quantiles, Hill/power-law tail index of `\|ΔW\|` and grouped norms | C/E | heavy-tail/WeightWatcher literature; INDEX-DERIVED |
| Top-k coordinate energy | Fraction of Frobenius energy retained by the k largest-magnitude entries | C/E | TIES/DARE/Breadcrumbs literature |
| Schatten / nuclear norms | `‖ΔW‖_{S_p}` including nuclear norm and spectral norm; complementary measures of singular-value concentration | C/E | standard matrix analysis |
| Truncated-SVD rate–distortion curve | Behavior and reconstruction error versus retained rank, bytes, or singular-energy fraction | C/E/H | Eckart–Young; Task Singular Vectors, arXiv:2412.00081 |
| Multilinear tensor rank | Tucker/CP/TT ranks when parameter groups are treated as higher-order tensors rather than flattened matrices | C/E | tensor-decomposition literature; INDEX-DERIVED transformer application |
| Low-rank-plus-sparse decomposition | Robust-PCA-style `ΔW=L+S`; report rank, support, reconstruction, and functional contribution of each term | C/D/E/I | Candès et al., robust PCA; INDEX-DERIVED use |
| Sparse dictionary code | Overcomplete dictionary, active atoms, coefficient sparsity, residual, and atom stability | C/D/E | repo `dict_learn`/`sparse_code`; sparse coding literature |
| Shared dictionary / basis across deltas | Amortized code length and reconstruction when multiple deltas share atoms or singular subspaces | E/F | Universal Weight Subspace, arXiv:2512.05117; INDEX-DERIVED |
| SNIP saliency | `\|θ_i ∂L/∂θ_i\|` or the corresponding delta-coordinate variant at initialization/current state | D/E | Lee et al., *SNIP*, ICLR 2019, arXiv:1810.02340 |
| GraSP saliency | Gradient-flow-preservation score involving Hessian–gradient products | D/E | Wang et al., *Picking Winning Tickets Before Training by Preserving Gradient Flow*, ICLR 2020, arXiv:2002.07376 |
| Optimal Brain Damage saliency | `½ h_ii δ_i²`; diagonal-curvature cost of removing a coordinate | D/E/I | LeCun et al., 1990; OBIM, arXiv:2502.12217 (⚠️ activation-Gram proxy, not the loss Hessian — see §I OBIM row) |
| Optimal Brain Surgeon / WoodFisher | Inverse-Hessian-aware removal cost and compensating update | D/E/I | Hassibi & Stork 1993; Singh & Alistarh, *WoodFisher*, NeurIPS 2020, arXiv:2004.14340 |
| Movement-pruning score | Accumulated signed movement away from zero, rather than absolute weight magnitude | D/E/G | Sanh et al., *Movement Pruning*, NeurIPS 2020, arXiv:2005.07683 |
| Wanda score | `\|W_ij\|·‖X_j‖₂`; activation-aware weight importance without retraining | D/E/H | Sun et al., *Wanda*, arXiv:2306.11695 |
| SparseGPT reconstruction objective | Layerwise second-order reconstruction error and compensation under unstructured or N:M pruning | D/E/H | Frantar & Alistarh, *SparseGPT*, ICML 2023, arXiv:2301.00774 |
| GPTQ weighted quantization error | Second-order, activation-weighted quantization objective with sequential error compensation | E/H | Frantar et al., *GPTQ*, ICLR 2023, arXiv:2210.17323 |
| Uniform scalar quantization | Bit width, scale/zero point, saturation rate, and reconstruction error, reported per tensor/channel | E | standard quantization; repo `quantize_uniform` |
| Vector/codebook quantization | Codebook size, assignment entropy, residual norm, and behavior after decoding | E/H | vector-quantization literature; INDEX-DERIVED delta use |
| BitDelta sign code | `Δ̂=α⊙sign(Δ)` with scale accounting and behavior recovery | E | Liu et al., *BitDelta*, arXiv:2402.10193 |
| Random-drop tolerance | Behavior versus dropped-coordinate rate with unbiased rescaling; include DAREx failure predictor | E/H | DARE, arXiv:2311.03099; DAREx, arXiv:2410.09344 |
| Dual-tail trimming | Drop negligible entries and large outliers by layer; sweep both thresholds | E/H | Model Breadcrumbs, arXiv:2312.06795 |
| Mask stability | Jaccard/adjusted Rand/correlation of selected supports across seeds, checkpoints, thresholds, and probe sets | D/E/F/J | INDEX-DERIVED reliability requirement |
| Structured group saliency | Removal cost for rows, columns, channels, heads, experts, layers, or architectural blocks | D/E/I | structured pruning literature; repo localization instruments |
| Performance-retention curve | Task/behavior retained versus sparsity, rank, quantization bits, or encoded bytes | E/H | compression/pruning benchmark convention |
| Bits per recovered behavior | Incremental description length divided by recovered gain above base or loss avoided | E/H | INDEX-DERIVED rate–utility statistic |
| Minimum description length | Support, code, residual, dictionary, and decoder costs at a frozen distortion/behavior threshold | E/J | MDL; repo `mdl_bits_per_token` and edit grammar |
| Conditional delta code length | `L(Δ_t \| Δ_{<t},W_0)`; how many new bits each additional fine-tune contributes after shared structure is amortized | E/F/G | INDEX-DERIVED sequence-native MDL |
| Shared-basis amortization | Charge the basis/dictionary once, then coefficients per delta; compare with independent codes at the same distortion | E/F | repo shared rotation accounting; INDEX-DERIVED |
| Error amplification | Output/behavior error per unit reconstruction error and its dependence on layer, spectral direction, and activation energy | E/H | quantization/pruning literature; INDEX-DERIVED |
| Per-layer Pareto frontier | For each layer/matrix type, bytes or sparsity versus behavioral damage; identifies expensive components | D/E/H | INDEX-DERIVED |
| Lossless delta encoding | Exact compressed bytes using entropy coding/deduplication, plus decode hash equality | E/J | standard compression; INDEX-DERIVED provenance requirement |
| Sequence compression ratio | Bytes for all independent checkpoints versus base + compressed delta stream + shared metadata | E/G | checkpoint-delta compression literature; INDEX-DERIVED |
| LoRA-factor gauge | `BA=(BR)(R^{-1}A)`; factor norms/ranks are not intrinsic without fixing the latent basis | E/K | LoRA algebra; INDEX-DERIVED gauge warning |
| Functional minimality | Smallest support/rank/bitrate that stays inside a predeclared behavior-equivalence region | E/H/I/J | INDEX-DERIVED umbrella estimand |

**Fair-comparison rule:** compare schemes at matched total bytes—including bases, masks,
indices, codebooks, scales, and residuals—and at matched realized function/behavior distortion.

### II.L11 — Information geometry, kernels, curvature metrics, and posterior geometry

**Added in the comprehensive pass.** Raw Euclidean coordinates assign equal meaning to every
parameter direction. Fisher, Hessian, activation, kernel, and posterior metrics price motion
by local functional sensitivity or uncertainty. None is automatically “the correct metric”:
its approximation fidelity and invariance properties must be tested.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Fisher quadratic length | `d_F²=ΔθᵀFΔθ`; local output-distribution change priced in the Fisher metric | A/B/K | information geometry; EWC arXiv:1612.00796; Fisher merging arXiv:2111.09832 |
| Local KL approximation | `KL(p_θ‖p_{θ+Δ})≈½ΔθᵀFΔθ` under regularity and sufficiently small `Δ` | H/K/J | standard Fisher-information identity |
| Path-integrated Fisher length | `∫√(dθᵀF(θ)dθ)` or a checkpoint discretization; avoids treating the endpoint metric as constant | G/K | information geometry; INDEX-DERIVED sequence implementation |
| Natural-gradient cosine | `⟨Δ_i,Δ_j⟩_F / (‖Δ_i‖_F‖Δ_j‖_F)` using a shared Fisher/metric tensor | B/F/K | natural-gradient geometry; INDEX-DERIVED task-vector instrument |
| Fisher trace / spectrum / effective rank | Size and dimensionality of locally sensitive parameter directions | C/D/K | Fisher/Hessian spectral literature |
| Fisher eigenspace overlap | Principal-angle overlap of sensitive subspaces across tasks or checkpoints | F/G/K | INDEX-DERIVED; EWC/Task2Vec motivation |
| True vs empirical Fisher gap | Norm, spectrum, and subspace difference between model-sampled and label-conditioned empirical Fisher | C/J/K | Fisher-information literature; INDEX-DERIVED validity check |
| K-FAC/EK-FAC approximation fidelity | Correlation and relative error against direct quadratic forms or HVP estimates on a tractable subset | J/K | Martens & Grosse, arXiv:1503.05671; Grosse et al., arXiv:2308.03296; repo K-FAC rejection |
| Gauss–Newton vs Hessian gap | Spectrum/quadratic-form disagreement between positive-semidefinite generalized Gauss–Newton and the full loss Hessian | C/J/K | second-order optimization literature |
| Task2Vec embedding | Diagonal Fisher embedding of a task on a fixed probe network; compare tasks by cosine/distance | F/H/K | Achille et al., *Task2Vec*, ICCV 2019, arXiv:1902.03545 |
| Fisher-weighted task-vector overlap | Task-vector overlap after whitening or weighting by Fisher importance | B/F/K | Fisher merging / Task2Vec; INDEX-DERIVED |
| RegMean metric | Input second moment `XᵀX` acts as a layerwise metric in which candidate weights are averaged | F/H/K | Jin et al., *RegMean*, ICLR 2023, arXiv:2212.09849 |
| MaTS metric family | `θ*=(ΣC_m)^{-1}ΣC_mθ_m`; compare choices of local metric `C_m` | F/K | Tam et al., arXiv:2312.04339, TMLR |
| Hessian quadratic cost | `½ΔθᵀHΔθ` per task/probe, with damping and approximation fidelity reported | H/I/J | second-order optimization; PyHessian |
| Linearization residual | Difference between actual output/loss change and first- or second-order Taylor prediction | B/G/H/J | weight disentanglement / NTK literature; arXiv:2305.12827 |
| Laplace posterior KL | KL between local Gaussian/Laplace approximations around base and tuned checkpoints | F/H/K | Daxberger et al., *Laplace Redux*, NeurIPS 2021, arXiv:2106.14806 |
| SWAG mean and covariance drift | Distance between stochastic-weight-averaging Gaussian means plus covariance/eigenspace overlap | F/G/K | Maddox et al., *SWAG*, NeurIPS 2019, arXiv:1902.02476 |
| Posterior Mahalanobis distance | `ΔθᵀΣ^{-1}Δθ` under an approximate posterior covariance; movement relative to uncertainty | A/B/K | Bayesian deep-learning literature; INDEX-DERIVED |
| Gaussian Bures–Wasserstein distance | Distance between covariance or posterior geometries including both eigenvalues and eigenspaces | F/K | Bures–Wasserstein matrix geometry; Geometry Conflict, arXiv:2605.09608 |
| Wasserstein / Fréchet barycenter | Shared center of multiple task/update covariance geometries and dispersion around it | F/K | Geometry Conflict, arXiv:2605.09608 |
| Posterior-predictive divergence | KL/JS/Wasserstein between predictive distributions after integrating local parameter uncertainty | H/K | Bayesian model-comparison literature |
| PAC-Bayes KL to base/prior | Complexity term measuring posterior displacement from a prior or base-centered distribution | A/J/K | PAC-Bayes/sharpness literature; Jiang et al., arXiv:1912.02178 |
| Information gain / log-determinant | `½ log det(I+Σ_prior H)` or related posterior-volume shrinkage caused by a fine-tune | C/G/K | Bayesian experimental design; INDEX-DERIVED |
| NTK distance | Frobenius/spectral distance between tangent kernels at two checkpoints on a fixed probe set | F/G/H/K | kernel-view fine-tuning, arXiv:2210.05643 |
| Kernel target alignment | Normalized alignment between NTK and task labels/targets, tracked across training | G/H/K | NTK alignment literature, arXiv:2105.14301 |
| DOCS similarity | For columns of two weight matrices, take maximum absolute cross-cosines in both directions, fit Gumbel location parameters, and average them | B/F/K | *DOCS: Quantifying Weight Similarity*, arXiv:2501.16650 |
| Off-diagonal average cosine | Average cross-column cosine excluding index-matched pairs; baseline for diffuse shared structure | B/F | DOCS, arXiv:2501.16650 |
| Quotient/gauge-aligned distance | `min_{g∈G} d(W_a,g·W_b)` under the exact architecture symmetry group | A/F/K | Git Re-Basin; transformer symmetry literature; repo gauge fix |
| Parallel-transported delta comparison | Transport tangent/update vectors between changing local metrics before taking angles or sums | F/G/K | Riemannian geometry; INDEX-DERIVED sequence instrument |
| Holonomy / loop defect | Transport around a checkpoint/edit loop and measure failure to return to the original tangent vector; geometric order dependence | F/G/K | INDEX-DERIVED |
| Metric-conditioned lineage distance | Recover ancestry using Euclidean, Fisher, DOCS, spectral, and function metrics; compare tree reconstruction accuracy | F/J/K | MoTHer, arXiv:2405.18432; DOCS |
| Curvature-conditioned commutator | Compare observed edit-order defect with `H_Bg_A−H_Ag_B` or a metric-aware approximation | F/G/K | commutator-defect paper, arXiv:2607.16821 |
| Metric sensitivity audit | Recompute headline relations under Euclidean, angular, activation, Fisher, and function-space metrics; report conclusions that survive | J/K | INDEX-DERIVED |

**Metric declaration rule:** every weighted distance or cosine must say which model/data
estimated the metric, whether it is shared across compared deltas, how it was damped, and
whether the approximation was checked against direct forms.

### II.L12 — Causal mechanistic interventions and circuit-level instruments

**Added in the comprehensive pass.** Observational alignment does not establish that a delta
component causes the changed behavior. This family intervenes on weights, activations, paths,
optimizer state, or data and measures the resulting dose–response, interaction, transfer, and
relearning behavior.

| Tool | Definition | Class | Source |
|---|---|---|---|
| Activation patching recovery | Replace a corrupted-run activation with the clean-run activation and measure recovery of a task metric. **⚠ REFUTED SCOPE (audit C3):** Makelov et al., *Is This the Subspace You Are Looking For?*, arXiv:2311.17030 — a subspace intervention can make the output "behave as if the value of a feature was changed" via **dormant pathways** rather than the targeted mechanism (an interpretability illusion). Applies equally to projection-in/out. | H/I | activation patching / causal intervention literature; causal abstraction arXiv:2301.04709 |
| Path patching | Patch one component’s contribution only along a specified downstream path, isolating an edge/path rather than the entire residual stream | D/H/I | path-patching literature; causal abstraction arXiv:2301.04709 |
| Causal tracing | Corrupt input information and restore hidden states by layer/token; measure indirect effect on the target output | D/H/I | ROME, arXiv:2202.05262. **⚠ REFUTED SCOPE (audit C3):** Hase et al., *Does Localization Inform Editing?*, arXiv:2301.04213 — "localization conclusions from representation denoising do not provide any insight into which model MLP layer would be best to edit." Causal tracing locates where information is *mediated*; it does **not** license an editing target. |
| Causal mediation analysis | Natural/direct/indirect effects of internal mediators under explicit counterfactual assumptions | H/I | Vig et al. and mediation literature; causal abstraction arXiv:2301.04709 |
| Interchange intervention | Swap internal variables between examples/models and test whether a proposed high-level causal abstraction is preserved | H/I/K | causal-abstraction literature, arXiv:2301.04709 |
| Causal scrubbing score | Resample internal variables according to a hypothesized causal model and measure retained task behavior | H/I/J | causal scrubbing; causal abstraction arXiv:2301.04709 |
| Node ablation | Zero, mean, resample, or replace one activation/weight component and measure damage | D/H/I | mechanistic-interpretability and pruning literature |
| Edge ablation | Remove a directed connection/path contribution and measure change, preserving other uses of the source component | D/H/I | ACDC/path-patching literature |
| Ablation-baseline sensitivity | Compare zero, mean, resample, random, and counterfactual replacements; the baseline can change the causal conclusion | I/J | mechanistic-interpretability methodology; INDEX-DERIVED requirement |
| ACDC circuit graph | Iteratively prune computational-graph edges using activation-patching effects; report selected nodes/edges and task metric | D/H/I | Conmy et al., *Towards Automated Circuit Discovery*, arXiv:2304.14997 |
| Attribution patching | First-order gradient approximation to activation patching using a clean–corrupted activation difference | D/H/I | Syed et al., *Attribution Patching Outperforms Automated Circuit Discovery*, arXiv:2310.10348 |
| AtP* | Attribution-patching variant addressing cancellation/saturation failure modes and bounding remaining false negatives | D/H/I/J | Kramár et al., arXiv:2403.00745 |
| Second-order patching correction | Hessian-vector or quadratic correction to diagnose where first-order attribution patching lies | D/H/I/J | *When Attribution Patching Lies*, arXiv:2606.09899 |
| Relevance patching (RelP) | Conservative relevance propagation used to estimate component/path effects efficiently and faithfully | D/H/I | Rezaei Jafari et al., *RelP*, arXiv:2508.21258 |
| Circuit faithfulness | Performance of the extracted circuit relative to the full model on the target task | H/I | Wang et al., arXiv:2211.00593. **⚠ REFUTED SCOPE (audit C3):** Miller et al., *Transformer Circuit Faithfulness Metrics are not Robust*, arXiv:2407.08734 — "existing methods are highly sensitive to seemingly insignificant changes in the ablation methodology." Report the ablation methodology with every faithfulness number. |
| Circuit completeness | Whether the complement of the proposed circuit lacks the behavior or whether missing components still carry it | H/I/J | same; circuit-evaluation literature |
| Circuit minimality | Whether removing any included component materially harms circuit performance | D/E/I | same |
| Circuit overlap | Node/edge Jaccard, weighted overlap, graph edit distance, and chance-adjusted overlap between checkpoints/tasks | D/F/H | shared-circuit literature; INDEX-DERIVED. **⚠ REFUTED SCOPE (audit C3):** Hanna et al., *Have Faith in Faithfulness*, arXiv:2403.17806 — circuit-graph overlap is a weak basis for concluding shared mechanism. |
| Mechanism equivalence | Compare models by invariance to the same intervention set rather than only by activation similarity | F/H/I | Lubana et al., *Mechanistic Mode Connectivity*, arXiv:2211.08422 |
| Weight-line interpolation | `W(α)=W_0+αΔW`; measure loss, logits, representations, and task behavior over `α` | G/H/I | mode-connectivity and task-arithmetic literature |
| Delta dose scaling | Scale selected delta components over a positive/negative ladder and fit monotonicity, threshold, saturation, and sign asymmetry | I | intruder-direction scaling; repo perturbation dose response |
| Delta sign flip | Apply `−ΔW` or flip selected sign groups to distinguish direction-specific from magnitude-only effects | F/H/I | task arithmetic; INDEX-DERIVED |
| Spectral slice intervention | Retain/remove individual singular vectors, clusters, head/tail bands, or isotropized spectra and re-evaluate | C/E/H/I | intruder scaling; head/tail spectral ablation, arXiv:2607.20438; Isotropic-C |
| Layer/block reset | Restore selected layers/matrices to base while leaving the rest fine-tuned; compare to matched random blocks | D/H/I/J | module criticality/localization literature; repo reset instruments |
| Head/neuron/coordinate delta ablation | Remove only the fine-tuning change for a component rather than ablating the entire base component | D/H/I | INDEX-DERIVED delta-specific intervention |
| Delta transplant / graft | Move a delta, layer slice, rank component, or sparse mask to another compatible base/model and measure transfer | F/H/I/K | task-vector/editing literature; INDEX-DERIVED |
| Delta swap between fine-tunes | Exchange corresponding components of two task deltas to identify which part carries each behavior | F/H/I | INDEX-DERIVED |
| Projection-in / projection-out | Keep or remove the component of ΔW in a chosen base, task, activation, Fisher, or consensus subspace | B/F/H/I | OPLoRA/OPCM; repo projection instruments |
| Edit reversal / base restoration | Undo a delta or restore its edited slice and test behavioral reversibility and hysteresis | F/G/H/I | INDEX-DERIVED |
| Order-permutation intervention | Apply the same set of updates/edits in different orders under controlled training data and hyperparameters | F/G/H/I | OPCM; commutator-defect literature |
| Block Shapley value | Average marginal behavioral contribution of a layer/head/rank/support block across coalitions | D/F/H/I/J | Shapley-value attribution; INDEX-DERIVED weight-delta use |
| Shapley interaction index | Non-additive pair/group contribution beyond individual Shapley effects | F/H/I | cooperative-game interaction indices; INDEX-DERIVED |
| Sobol sensitivity | Variance-based first-order and total-order contribution of scalable delta components under a perturbation distribution | F/H/I/J | global sensitivity analysis; INDEX-DERIVED |
| Pairwise synergy / antagonism | `effect(A+B)−effect(A)−effect(B)` on a common behavioral scale | F/H/I | INDEX-DERIVED causal interaction primitive |
| Relearning time after ablation | Steps/examples needed to recover behavior after removing a component; distinguishes necessary storage from easy redundancy | E/G/H/I | lottery-ticket/relearning and unlearning literature; INDEX-DERIVED |
| Optimizer intervention | Swap/reset/freeze optimizer state or project gradients while holding initial weights/data fixed | G/H/I | repo optimizer swap; continual-learning projection methods |
| Data intervention | Remove, reweight, replace, or replay the data predicted to create a delta component; compare with weight intervention | F/H/I/J | influence/data-attribution literature |
| Concept erasure / projection | Project representations or weights away from a concept direction and test target removal plus collateral damage | B/H/I | concept-erasure literature; causal abstraction arXiv:2301.04709 |
| Mechanism-targeted fine-tune | Use an intervention/barrier objective to deliberately preserve or change a mechanism, then compare weight and functional deltas | G/H/I | Mechanistic Mode Connectivity, arXiv:2211.08422 |
| Matched-random intervention | Every targeted intervention is paired with random directions/components matched on norm, rank, support, energy, and granularity | I/J | repo intervention controls; general causal validity |

**Intervention rule:** report the intervention target, replacement baseline, realized
perturbation magnitude, matched null, affected probe set, and whether the operation is
function-preserving outside the intended mechanism.

### II.L13 — Statistical design, null construction, reliability, and measurement validity

**Added in the comprehensive pass.** This family is the difference between a number and an
empirical claim. High-dimensional weight geometry makes many impressive-looking results
automatic; the null must preserve every nuisance feature that could mechanically produce
the statistic.

| Tool | Definition | Class | Source |
|---|---|---|---|
| IID Gaussian null | Random matrix with named variance convention; useful only as the weakest unstructured baseline | J | standard null; INDEX-DERIVED taxonomy |
| Frobenius-matched random delta | Random direction rescaled to exactly match `‖ΔW‖_F` globally or per tensor | J | task-vector / repo matched-norm controls |
| Spectrum-matched Haar rotation | Preserve singular values and randomize left/right singular frames | J/K | task-vector spectral controls; repo matched-rotation null |
| Rank-matched random matrix | Random matrix with the same numerical or constructed rank and matched scale | J | standard low-rank null |
| Support-density-matched mask | Random support with the same number of active entries, optionally stratified by layer/row/column | J | mask-overlap literature |
| Magnitude-distribution-matched null | Permute observed magnitudes while randomizing coordinates/signs; preserves the marginal entry distribution | J | structure-preserving null family |
| Leverage-matched subspace | Random frame conditioned on row/coordinate leverage profile | J | repo `leverage_matched_basis` |
| Activation-energy-matched subspace | Random subspace selected/scaled to remove the same activation energy as the treatment | J/H | repo energy-matched repricing protocol |
| Spectral-placement-matched null | Preserve removed activation energy and placement in the activation eigenbasis while randomizing signs/orientation | J/H | repo spectrum-matched null |
| Fisher/Hessian-norm-matched null | Match `ΔᵀFΔ` or `ΔᵀHΔ`, not only Euclidean norm | J/K | INDEX-DERIVED metric-aware control |
| Module/numel-matched null | Random architectural subset matched by parameter count, shape, layer depth, and module type | D/J | repo `matched_numel_random_keys` |
| Empirical unrelated-fine-tune reference | Use deltas from independently fine-tuned models under the same architecture/recipe as the null population | F/J | repo A12 unrelated-FT reference |
| Entry/row/column shuffle | Destroy joint structure while preserving selected marginals; name the axis and whether signs are retained | J | repo structure-preserving nulls |
| Sign-randomization null | Keep absolute values/spectrum-coordinate energy while randomizing signs | J | TIES/spectrum-matched controls |
| Coordinate-permutation twin | Permute coordinates with the corresponding architecture-consistent transformation when possible | J/K | repo gauge/coordinate controls |
| Temporal phase-randomized surrogate | Preserve a sequence’s power spectrum/autocorrelation approximately while destroying phase-locked structure | G/J | standard time-series surrogate; INDEX-DERIVED |
| Checkpoint-order permutation | Shuffle step/task order to test order dependence while preserving the multiset of deltas | F/G/J | OPCM/order-sensitivity literature |
| Label/task shuffle | Break pairing between delta/representation and task identity; use a derangement when fixed points would leak signal | F/J | repo label-shuffle null |
| Gauge-orbit null | Apply exact function-preserving symmetries and measure the apparent delta statistic they induce | J/K | repo symmetry catalogue |
| Storage/dtype null | Round-trip or storage-cast identical weights and measure the numerical floor of every statistic | J/K | repo canonical storage-cast equality |
| Positive plant | Inject a synthetic structure with known norm/rank/support/subspace/behavior and verify recovery | I/J | repo planted controls |
| Negative control | Construct a case where the proposed effect is absent but nuisance structure remains | J | standard experimental design |
| Floor/ceiling anchors | Known dead and maximally effective interventions bound the scale and reveal saturation | I/J | repo positive/floor anchors |
| Paired bootstrap CI | Resample the shared statistical unit once and recompute both treatment and control before differencing | J | repo paired CI machinery |
| Block bootstrap | Resample temporal/task/model blocks when observations are autocorrelated or nested | G/J | standard time-series statistics; repo block bootstrap |
| Hierarchical bootstrap | Respect nesting such as prompts within tasks within seeds within models | J | standard hierarchical inference; INDEX-DERIVED requirement |
| Exact/sampled permutation test | Enumerate permutations when feasible; otherwise sample and record the regime and plus-one correction | J | standard randomization inference; repo `permutation_pvalue` |
| Max-statistic correction | Bootstrap/permutation distribution of the maximum selected statistic to account for search over layers/ranks | J | repo `max_stat_bootstrap` |
| FDR control | **BH controls FDR only under independence or PRDS positive dependence.** Under arbitrary dependence use **Benjamini–Yekutieli** (BH with the `Σ_{i≤m} 1/i` harmonic penalty). This matters here specifically: spectrum-, leverage-, and energy-matched nulls over the same layers and ranks are **not** independent and not obviously PRDS | J | Benjamini–Hochberg 1995; Benjamini–Yekutieli 2001; repo `bh_fdr` (q=0.05 and q=0.10 variants) and `_bh_by` (`infra/aws_pg/jobs/e2_lm_geometry.py:35`, the repo's own dependence-robust implementation) |
| **Equivalence testing (TOST)** | Two one-sided tests against a **pre-registered** equivalence margin ±δ, to conclude *no difference* affirmatively. **Failure-to-reject is not equivalence** — this index's own Part III names that as a house failure mode | J | standard; repo `at_floor_tost` (`infra/pg/trainscaffold.py:113`), `_pctl_membership` (`infra/pg/n5c_aggregate.py:105`). **Load-bearing for**: every "behavior preserved / inside a behavior-equivalence region" verdict in L10, `Functional minimality`, `Lossless delta encoding`, and L8 `Retrain-equivalence in function space` |
| Family-wise error / closed testing | Use max-T, Bonferroni/Holm, or structured closed testing when any false positive is costly | J | standard multiple testing |
| Effect size with interval | Report raw paired difference, standardized effect, relative effect, and uncertainty—not only p-values | J | standard statistical practice |
| Rank-correlation interval | Bootstrap/analytic CI for Spearman/Kendall correlations, with ties and effective sample size disclosed | J | standard statistics |
| Split-half reliability | Repeat the instrument on disjoint data/checkpoint/seed halves and measure agreement | J | repo split-half stability |
| Test–retest / ICC | Reliability across repeated probe samples, seeds, and implementation replicas | J | measurement-science standard |
| Cross-metric agreement | Correlation and disagreement table among candidate proxies against a causal or behavioral reference | J | repo metric-agreement Spearman matrix |
| Seed/recipe variance decomposition | ANOVA/hierarchical decomposition of variation due to data seed, init seed, task, recipe, and architecture | F/J | INDEX-DERIVED |
| Threshold-fragility curve | Recompute verdicts across numerical-rank, support, angle, and effect thresholds | J | repo `threshold_fragility` |
| Eigengap identifiability gate | Do not interpret individual singular/eigenvectors when neighboring values are insufficiently separated; compare clusters/spans | C/J | Davis–Kahan/Wedin perturbation theory; repo `both_sided_gaps` |
| Approximation-fidelity gate | Compare randomized SVD, K-FAC, low-rank kernels, attribution approximations, and quantized calculations to a direct subset | J | repo K-FAC fidelity rejection; general numerical validation |
| Precision / summation audit | fp32 vs fp64, chunking, accumulation order, deterministic kernels, and reconstruction residual | J/K | repo fp64 SVD and numerical controls |
| Resolution / power gate | Synthetic alternatives determine whether the instrument can distinguish the theorem from plausible mutants at available sample size | J | repo `resolution_gate` / `power_gate` |
| Out-of-family validation | Hold out architectures, tasks, ranks, data domains, optimizers, and fine-tuning methods | F/J | generalization methodology; Dit cross-family limitation |
| Leave-one-model/task-out analysis | Refit any law or predictor while holding out each model/task family | F/J | standard grouped cross-validation |
| Selection-aware validation | Separate discovery and confirmation data or correct for choosing the best layer/rank/statistic | J | selective-inference principle; repo adversarial/sealed scoring |
| Probe leakage control | Ensure probes, null construction, hyperparameter selection, and evaluation sets do not reuse labels/examples improperly | H/J | standard evaluation hygiene; repo held-out λ/shuffle controls |
| Branch-reachability test | Construct synthetic inputs that force every verdict branch before the rule is frozen | J | repo reachable-branch tests |
| Preregistration / frozen decision rule | Freeze estimand, exclusions, null, aggregation, thresholds, and verdict grammar before confirmatory scoring | J | repo frozen specifications |
| Independent implementation replication | Recompute headline metrics with a second implementation or algebraically distinct estimator | J | measurement-science principle; repo JL/SVD/Gram cross-checks |
| Null-denominator disclosure | Always report observed value, null mean/distribution, chance floor, z/percentile, and raw units | J | INDEX-DERIVED reporting rule |
| Failure-case ledger | Retain negative results, invalidated proxies, numerical failures, and architecture exceptions as first-class entries | J | repo retired K-FAC and proxy invalidations |

**Escalating-null rule:** begin with isotropic/norm-matched, then match spectrum/rank/support,
then activation or metric footprint, then use an empirical unrelated-fine-tune reference.
A result should be priced against the strongest feasible null, not the weakest one it clears.

### II.L14 — Crosscoders & SAE model diffing (mechanistic base→FT difference)

*Contributed by the deterministic sweep. The comprehensive edition had no model-diffing
family; its known-artifact corrections are the clearest "metric plus its correction" pairs
in this whole index.*

| Tool | Definition | Class | Source |
|---|---|---|---|
| **Crosscoder** (acausal, L1-of-norms) | Shared dictionary across base and FT; `L = Σ_l ‖a^l−â^l‖² + λ Σ_i f_i·(Σ_l ‖W^l_dec,i‖₂)`. The sparsity penalty sums per-model decoder norms **before** multiplying by activation — that is what *creates* exclusive latents | H | Lindsey et al., transformer-circuits.pub/2024/crosscoders (2024) |
| **Relative decoder norm** Δ_norm | `½(1 + (‖d^ft‖−‖d^base‖)/max(·))` ∈ [0,1]. 0 = base-only, ≈0.5 shared, 1 = FT-only | H | same |
| **ARTIFACT: Complete Shrinkage** | L1 can drive `d^base_j → 0` even when the concept *is* present in base activations; information leaks into the base reconstruction error ⇒ **false "FT-only" latents** | J | Minder et al., arXiv:2504.02922, NeurIPS 2025 |
| **ARTIFACT: Latent Decoupling** | One true concept split across a "FT-only" latent plus other base latents ⇒ a second route to false novelty | J | same |
| **CORRECTION: Latent Scaling (ν)** | `β^base_j = argmin_β ‖β f_j d^ft_j − h^base‖²`; `ν = β^base/β^ft`. Genuine FT-specific requires **ν^ε < 0.2 ∧ ν^r < 0.5** | J | same |
| **CORRECTION: BatchTopK crosscoder** | True L0 instead of L1 — reduces false unique-latent attributions **>3×** | J | same |
| **ARTIFACT: exclusive latents are dense & polysemantic** | Their firing frequency is ~1 order of magnitude higher than shared latents; a capacity-allocation artifact, not a fact about the fine-tune | J | transformer-circuits.pub/2025/crosscoder-diffing-update |
| **ARTIFACT: symmetric exclusive-latent counts** | Near-identical base-exclusive and FT-exclusive counts; toy models could not reproduce it, and the open replication did not show it. **You cannot read "added N, deleted N" off the histogram** | J | same |
| **Diff-SAE** | Train a BatchTopK SAE directly on `δ(x) = a^ft − a^base`. Recovers **88% of the KL gap vs 60%** for crosscoders despite *lower* FVE | H | Aranguri/Drori/Nanda, alignmentforum 2025-06-30 |
| **Hybrid-patching KL-gap recovery `D_{h_S}`** | Patch `h^base + Σ_{j∈S} f_j d^ft_j` into the FT model, measure recovered fraction of the base→FT KL gap. **The behavioral gate that turns "interesting latents" into "% of the actual output difference"** | H/I | arXiv:2504.02922 |
| **Stage-wise model diffing** | 4 stages S/D/M/F; per-feature `cos(S→D, S→D→F)` vs `cos(S→M, S→M→F)`. **The only method that separates dataset effect from model effect** | F/G | Bricken et al., transformer-circuits.pub/2024/model-diffing |
| **CAVEAT: stage-wise is high-sensitivity, low-specificity** | A data-only baseline puts sleeper features in the same quadrant at **17% vs the real 12%** — higher. Steering is mandatory as confirmation | J | same |
| **Enrichment vs random baseline** | LLM-judge flag rate in the selected region vs a random 500-feature sample: 12%/17%/8% vs 4%. **The honest effect size most write-ups omit** | J | same |
| **Mean activation difference `δ̄_j` + Activation Difference Lens** | Middle layer, first 5 tokens, 10k random *pretraining* samples; then logit lens / Patchscope / steering, scored by token relevance and steering similarity. **Two forward passes, no training — and it beat crosscoders** | H | Minder et al., arXiv:2510.13900, ICLR 2026 |
| **CAVEAT: traces are an artifact of narrow FT** | Mixing pretraining data into the FT corpus **largely removes** the readable traces | J | same |
| **CAVEAT: the model-organism lottery** | Diffing interpretability depends strongly on *how* the FT was trained; integrated training is far less interpretable than post-hoc, after controlling for behavior strength | J | arXiv:2607.01033, 2026 |
| **SAE-latent vs raw-activation cosine** | Raw activation cosine stays **>0.96** through fine-tuning while SAE-latent cosine falls to **0.557**. *Measure the diff in the sparse basis, not the dense one* | H | Chopra, arXiv:2605.11426, 2026 |
| **Activation drift matrix + SVD** | `ΔH = H_ft − H_base`, centered, truncated SVD to 90% variance — the low-dimensional basis of what actually moved | C/H | same |
| **Feature flip rate** | Binary on/off reconfiguration count per feature under a drift-direction perturbation; safety alignment concentrates in *early* layers (L7:L22 ratio 3.00 vs 0.20–1.00) | D/H | same |
| **Collateral-disruption measure** | Code features disrupted 25–40% by fine-tunes containing **zero** programming content — directly "what did step k break that it wasn't aiming at" | F/H | same |
| **Constructive model diffing + recovery %** | Build the diff from interpretable parts and splice into base; report recovered gap. **76% of the RL gap but only 11% of the SFT gap** — RL taught *when*, SFT installed *what* | I | Venhoff et al., arXiv:2510.07364, 2025 |
| **Frozen base-SAE transfer** | Base SAE applied unchanged to FT activations: 98.85% CE recovered, L0 126, 60.9% FVE — licenses one dictionary as a common coordinate system across a whole sequence | H | Kissane et al., lesswrong 2024 |


### II.L15 — Delta compression: the capacity ledger

*Supplements L10. L10 covers the compression methods; this is the reading of them as
**measurements of ΔW's information content**.*

| Tool | Definition | Class | Source |
|---|---|---|---|
| **BitDelta 1-bit** `Δ̂ = α⊙Sign(Δ)` | α = mean\|Δ\| (L2-optimal), one scalar per matrix. 10.87×/12.45×/**15.41×** (7B/13B/70B) | E | Liu et al., arXiv:2402.10193, NeurIPS 2024 |
| Scale distillation gap | `α* = argmin E‖Z_fine − Z_bin(α)‖²` vs α₀ — separates what a per-matrix *gain* carries from real structure | E | same |
| **Delta-CoMe mixed precision** | Bits by singular index (8-bit ranks 0–2, 3-bit ≈2–34, 2-bit tail) at α=1/16 | C/E | Ping et al., arXiv:2406.08903, NeurIPS 2024 |
| **Rank-truncation vs bit-allocation ablation** | At matched budget: uncompressed 53.5, Delta-CoMe 53.2, BitDelta 49.3, **Low-Rank SVD 47.8**. ⇒ full-FT ΔW information is **spread, not rank-concentrated** | C/E | same + BitDelta Fig. 2 |
| **DARE drop-rate tolerance p\*** | Drop i.i.d. w.p. p, rescale by 1/(1−p). **p\* = 0.90–0.99** for SFT LLMs, stronger at larger scale | E | Yu et al., arXiv:2311.03099, ICML 2024 |
| DAREx failure boundary | p\* is **conditional** on ΔW being low-mean/low-variance; importance-based pruning beats random once deltas are large | E/J | Deng et al., arXiv:2410.09344 |
| **TRIM top-k% retention** | Keeping the top-**20%** of coordinates does not degrade performance across 11 task vectors ⇒ ≈80% coordinate redundancy | E | TIES, arXiv:2306.01708 |
| **FM-Delta lossless integer-delta entropy** | Range-code the integer delta. **≈50% storage reduction**; 423 GB → 205 GB over 10 GPT-NeoX-20B fine-tunes | E | Ning et al., NeurIPS 2024 |
| **Δ-statistics vs training volume** | 100K→14M examples: avg\|Δ\| 0.000492→0.002147; avg\|σ\| 0.0181→0.1266; **entropy 8.932→9.839 bits** | A/C/G | D-QReLO, arXiv:2604.16940 |
| **Shared/private variance decomposition (DBMS)** | Exact identity `Var(Δ_t^ori) = Var(Δ_t^ours) + (λ₁^t)²Var(τ_base)` — **the cleanest "do deltas share structure?" estimator in this literature** | F | Huang et al., arXiv:2505.11344 |
| **Elbow rank of accumulated effective weight over a task sequence** | Per-step rank budget of the accumulated delta; **does not itself report subspace overlap between successive deltas** (⚠️ an earlier edition called this "the gap to fill" — others DO report it; see §II.L17) | G | ReCoLoRA, arXiv:2607.07719 |
| **Per-capability bit budget** | 1-bit delta removes up to 66% of alignment-breaking harmfulness at <10% utility loss; 2–3 bits restore both. **"Bits of ΔW" is not a single quantity — different behaviors have different bit thresholds** | E | Liu et al., arXiv:2411.19530 |
| **Intrinsic dimension d90** | `d90 = 207` (RoBERTa-Large/MRPC, SAID); shrinks monotonically through pretraining. Bounds ΔW's information content **from below**, where FM-Delta bounds it from above | C/E | Aghajanyan et al., arXiv:2012.13255, ACL 2021 |

**Implied capacity ledger (derived):** exact lossless entropy ≈ **7.8 bits/param** (the only tolerance-free number); ≈1.0–1.5 bits/param at ≈lossless behavior; down to **0.03 bits/param** (512×, 70B) at a stated behavioral tolerance. Capacity per parameter **falls with scale**.


---

### II.L16 — Inverse/decoding, non-additive delta objects, and structural delta

**Added 2026-08-22 to close the three BREAKS-CLOSURE gaps found by audit D1 (§X.D1).** Before this
family existed, every tool below appeared **nowhere** in the index — the taxonomy had no class for
them, so the sweep had no reason to look. Every arXiv ID here was batch-verified against the arXiv
API at insertion: **8/8 resolve with matching titles.** (A ninth candidate, arXiv:2310.13398, was
probed and **discarded** — it resolves to *OpenAnnotate3D*, an unrelated paper.)

#### L16a — Inverse / decoding: what is recoverable *from* ΔW about its generative cause

The rest of this index measures properties *of* ΔW. These invert it. This is a distinct question,
not a distinct arithmetic — which is why filing by formula hid it. (Compare: `Full-FT lineage
distance`, whose purpose is recovering the model tree, is filed under class **A, magnitude**.)

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **DAGER** — exact gradient inversion | Recovers the *input token sequence* exactly from a gradient/update, exploiting low-rank structure of self-attention gradients. Establishes that a delta can be a **lossless channel** for its training data, not merely a lossy trace | L/I | Petrov et al., *DAGER: Exact Gradient Inversion for Large Language Models*, arXiv:2405.15586 |
| **DWSNets** — deep weight-space equivariant networks | Trains a network whose *input is another network's weights*, respecting neuron-permutation symmetry. Turns "read a property off ΔW" into a learned function with the correct gauge invariance built in | L/K | Navon et al., *Equivariant Architectures for Learning in Deep Weight Spaces*, arXiv:2301.12780 |
| **Neural Functionals (NFN)** | Permutation-equivariant functionals over weight spaces; a second independent construction of the same capability | L/K | Zhou et al., *Permutation Equivariant Neural Functionals*, arXiv:2302.14040 |
| **Neural Graphs** | Represents a network as a graph and applies GNNs, giving equivariance without hand-built layers — the most architecture-agnostic of the three | L/K | Kofinas et al., *Graph Neural Networks for Learning Equivariant Representations of Neural Networks*, arXiv:2403.12143 |
| **Diff Interpretation Tuning (DIT)** | Trains a model to *describe its own* fine-tuning-induced changes in natural language, scored against synthetic ground truth | L/H | Goel et al., arXiv:2510.05092 (also §II.L7) |

> **Why this class matters here.** The index's stated question is what we can measure as a base
> model is fine-tuned 1→n times. If ΔW is an exactly-invertible channel for its training data
> (DAGER), then "what does ΔW contain" has a *decoding-theoretic* answer that no magnitude,
> spectral, or localization statistic reaches. This is a **hypothesis-to-kill**, not a result.

#### L16b — Non-additive delta objects: where `W_n − W_0` is the wrong object

**The measurement contract's Reference-state axis offers five options and all five are
subtraction-based** (verified §X.D1-G2). For the adapters below, subtraction is not the natural
delta — a sixth, non-additive reference row is required.

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **OFT / BOFT / HOFT** — orthogonal fine-tuning | The adaptation is a **multiplicative orthogonal factor** `W' = RW`, not an additive `W + ΔW`. The natural delta object is the rotation `R` (and its generator/angles), so magnitude and spectral statistics on `W'−W` measure an artifact of the parameterization, not the adaptation | M/K | Bui et al., *HOFT: Householder Orthogonal Fine-tuning*, arXiv:2505.16531 |
| **DoRA** — weight-decomposed low-rank adaptation | Splits the update into **magnitude and direction** components explicitly. The delta is a pair `(Δm, Δd)`, and pooling them into one Frobenius norm destroys the distinction the method exists to make | M/A/B | Liu et al., arXiv:2402.09353 |

#### L16c — Structural delta: where `W_n` and `W_0` do not share a parameter set

The index's only two touchpoints here both **refuse**: `compare_edge` returns `SHAPE_MISMATCH`, and
the `n_decoder_layers` firewall **raises** on an 18L-vs-26L diff. A guard is not an observable.

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **Block expansion** | Adds identity-initialized transformer blocks and tunes only those, so the "delta" is a set of **new parameters with no `W_0` counterpart**. The measurable object is the block's departure from identity, plus the interference it induces in frozen neighbors | N | Wu et al., *LLaMA Pro: Progressive LLaMA with Block Expansion*, arXiv:2401.02415 |
| **Sparse upcycling** | Converts a dense checkpoint into a **mixture-of-experts** by copying an MLP into `k` experts and adding a router. The delta is expert *divergence from the shared ancestor* plus router entropy/load — a within-generation lineage tree the index's cross-generation firewall would refuse | N/F | Komatsuzaki et al., arXiv:2212.05055 |

> **Open and unregistered:** for both rows the natural estimand is *expert-vs-ancestor divergence*
> and *new-block-vs-identity departure* — both are ordinary ΔW questions once the parameter-set
> change is handled, but this index currently has no reference state that permits them.

### II.L17 — Sequence-native: relations BETWEEN consecutive deltas in an n>1 chain

> 📄 **Full dossier: `studies/lineage/WEIGHT_DELTA_PAPER_DOSSIER.md`** — all **62** papers with
> summary, motivation, and the problem each was solving, tagged
> REPORTS / ACCUMULATED / INTERNAL / NO / SIBLINGS. 62/62 arXiv IDs verified at the API.

**Added 2026-08-22.** Audit A1 found that this index's own question (1 → n) is its least-instrumented
part: nearly every PART I row is defined on a *pair* `(W_0, W_n)`. A working claim was then put up
for test — *"only 3 papers ran an n>1 chain and none reports overlap between consecutive deltas."*

> **VERDICT: FALSE, decisively.** In the sequential-editing lane alone, **11 papers run n>1 chains**
> (n reaching **10,000** and **15,000**), and **at least four report inter-delta geometry directly**.
> All 11 arXiv IDs below were batch-verified at the arXiv API by the lead: **11/11 resolve with
> matching titles.**

#### L17a — Papers that REPORT a pairwise/consecutive delta relation as a result

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **Pairwise top-k coordinate overlap matrix** between `ΔW_t` | Fraction of shared top-k updated coordinates across every pair of edits in the chain; the paper reads "collapse into a shared **edit core**" | D/F/G | M-ORE, *Modality-Decoupled Online Recursive Editing*, arXiv:2605.20273, Fig. 3(a) |
| **Pairwise cosine-similarity matrix** between `ΔW_t` | Directional coupling between deltas; "mostly positive correlations that become strongly aligned in the late-stage block" | B/F/G | M-ORE, arXiv:2605.20273, Fig. 3(b) |
| **Entanglement horizon** — overlap and cosine as a function of **lag τ** | The sharpest instrument in this family and the direct refutation of the "consecutive" wording: aggregates the pairwise statistics by lag, **including τ=1**. "both overlap and cosine decay slowly and remain non-trivial for distant edits" | F/G | M-ORE, arXiv:2605.20273, Fig. 3(c) |
| **50×50 absolute cosine similarity between `ΔW` matrices** under three editing methods | Explicitly reports "there is a **significant overlap in the update directions**" without constraints | B/F | O-Edit, *Orthogonal Subspace Editing for Language Model Sequential Editing*, arXiv:2410.11469, Fig. 4 |
| **Cross-delta activation score** `‖(Σ_i ΔW_i − ΔW_j)·k_j‖₂` | Effect of every *other* edit's accumulated delta on edit `j`'s own key — an interference readout, at 1,500 edits | F/H/I | O-Edit, arXiv:2410.11469, Fig. 5 / Table 3 |
| **Superimposed-noise cross-term** `noise_e = ‖Σ_{i≤T}Δ_i k_e‖² − ‖Δ_e k_e‖²` | Expands **exactly** to `Σ_{(i,j)≠(e,e)} k_eᵀβ_i·(α_iᵀα_j)·β_jᵀk_e` — the `α_iᵀα_j` factor **is** the pairwise delta overlap. Plotted against edit count over a 3,000-edit chain, with mean cross-edit inner product `k̄ᵀβ` | F/G/J | DeltaEdit, *On the Superimposed Noise Accumulation Problem…*, arXiv:2505.07899, Def. 1, Figs. 2–3 |
| **Free orthogonal-subspace depletion** — rank of the accumulated span of `Δ_1..Δ_k` | Dimension of subspace still available after `k` deltas: "depletes linearly" for ~15 tasks, then "saturates near 23 dimensions" — a *span-growth* curve across a chain | C/F/G | *Orthogonal Subspace Projection for Continual Machine Unlearning via SVD-Based LoRA*, arXiv:2604.12526, Fig. 3 |

#### L17b — Accumulated-delta (not pairwise) instruments over a chain

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **Cumulative weight perturbation** `‖Σ_t Δ_t‖_F` over 2,000 → 10,000 edits, with **onset-of-corruption stars** | The chain's total displacement and where it breaks | A/G | BetaEdit, arXiv:2605.09285, Figs. 3–4 |
| **Knowledge-leakage residual** `‖(W+ΣΔ)K₀ − V₀‖_F` | Projection residual of the *accumulated* delta on the preserved subspace | B/F | BetaEdit, arXiv:2605.09285 |
| **History-aware Gram suppression** `Σ_{s<t} k_s k_sᵀ` | Projects each new update orthogonal to **past edit directions**; proves `⟨Δ_t^(B),Δ_s^(B)⟩_F ≤ ⟨Δ_t^(A),Δ_s^(A)⟩_F`. ⚠️ The pairwise Gram is **theory only** — the *plotted* quantity is the accumulated norm | F/K | BetaEdit, arXiv:2605.09285 (proof sketch) |
| **Accumulated perturbation norm vs. #edits** with spike detection | `‖W_T − W_0‖` rises gradually to ~1,400 edits, then spikes — "coincides with the points of catastrophic forgetting" | A/G | Gupta et al., *Model Editing at Scale leads to Gradual and Catastrophic Forgetting*, arXiv:2401.07453, Fig. 3(d) |
| **Condition number** `κ(W+ΣΔ)` over the chain | Conditioning degradation as edits accumulate | C/G | PRUNE, arXiv:2405.16821, Fig. 1(b); MOSE, arXiv:2601.07873, Fig. 2 |
| **Hyperspherical Energy** over 15,000 edits | Pairwise potential — ⚠️ **near-miss**: the pairwise object is **neurons inside one matrix**, not two deltas | E/G | SPHERE, arXiv:2510.01172 |
| **Minimum principal angle** `θ_min` between top-k subspaces | ⚠️ **near-miss**: computed on **hidden states** before vs. after each edit, not between weight deltas | H/K | arXiv:2606.00570 |

#### L17d — Continual merging / task-arithmetic lane (10/10 IDs verified)

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **Subspace Alignment Ratio, state-relative variant** `SAR_{i→j} = ‖Δ_i V_j‖_F/(‖Δ_i‖_F+ε)` | Overlap of an incoming delta with the **accumulated continual-training state**, not just another task. ~~The paper's headline: ρ_s vs retention loss reaches 0.60/0.70/0.75/0.79 across scales~~ **⚠️ CORRECTED 2026-08-22 (lead, full-text check): that sequence appears nowhere in the paper.** Verified: global state-active gap \|ρ_s\| = 0.59 vs update norm 0.48 (Fig. 2a); state/global 0.68/0.70 for Seq. SFT (Fig. 2b). Note also the paper *uses* Marczak's SAR as a comparator (ρ_s = 0.27 with conflict), it does not define a state-relative SAR — the state-relative object is the conflict gap | B/F/G | *Geometry Conflict*, arXiv:2605.09608 |
| **Normalized Bures–Wasserstein "geometry conflict"** between `ΔᵀΔ` covariances, + state-relative variant | Distributional distance between two deltas' covariance geometry along a real sequential post-training chain (Qwen3 0.6B–14B) | F/G | arXiv:2605.09608 |
| **Pairwise task-vector cosine matrix, sequential chain vs matched independent-FT control** | The cleanest *controlled* statement in this lane: "sequential fine-tuning introduces a correlation between the weights of **consecutive tasks** … **not almost orthogonal**, contrasting the near-orthogonality" of parallel FT. ⚠️ Task vectors are **cumulative** `θ_t−θ_pre` — see nesting caveat above | B/F/G | *Weight Weaving*, arXiv:2510.13921, Fig. 3 |
| **Sign-conflict count between task vectors** (top-20% magnitude entries), sequential vs independent | Same phenomenon as Weight Weaving, opposite valence (fewer conflicts ⇒ easier merging), with a matched control and a **preregistered hypothesis** (ℋ2) | B/F | *MagMax*, arXiv:2407.06322, Figs. 3/10 |
| **Projection-based subspace affinity** `𝒜_𝒮 = (1/r)Σ cos²φ_i` | Mean squared cosine of principal angles between update subspaces; the paper notes raw cosine "**clusters tightly around zero** due to inherent orthogonality of high-dimensional parameters" while the subspace measure "exhibits a remarkably smoother distribution with a broader dynamic range" — a **dynamic-range argument for preferring subspace overlap to vector cosine** | F/K | MADE-IT, arXiv:2604.22464 |
| **Jaccard overlap of task-delta support masks** + cosine of masked task vectors | Support-level rather than subspace-level overlap: "majority of task pairs exhibit a Jaccard similarity **below 5%**" while masked cosines are "almost 1" | D/F | *Localize-and-Stitch*, arXiv:2408.13656 |

> **Scope caveat that narrows what "n>1 chain" may be claimed to mean.** Most continual-*merging*
> papers (OPCM, MADE-IT, MergeSlide, NUFILT, SAFE-Merge, MINGLE) run a sequential chain of **merges**
> over deltas each fine-tuned **in parallel from the same base** — the merged model evolves, but the
> fine-tuning does not chain. Only **MagMax, Weight Weaving, and Geometry Conflict** run a genuine
> `Δ₁ → Δ₂ → …` fine-tuning chain.

#### L17e — Training-trajectory lane: consecutive-update geometry within one run (13/13 IDs verified)

A single run's step sequence **is** a sequence of consecutive deltas, so this lane is in scope.

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **Literal lag-1 update cosine** `cos(g_t, g_{t−1})` | The most direct possible form of the "consecutive delta overlap" object, as a headline diagnostic: async training shows "persistently high cosine similarity between **consecutive** policy gradients, in contrast to the near-orthogonal updates observed under synchronized training" | B/G | GAC, arXiv:2603.01501 |
| **Pairwise cosine matrix of per-fine-tune weight increments** over a **50–200-long** chain, + trajectory PCA | Publishes the full heat map. **Names and solves the trap our program would hit** (see retraction note): raw checkpoint cosines are ≈1 from trajectory proximity, so it uses `w_res(t)=w(t)−(1/T)Σw(n)` to "remove the shared components along the optimization trajectory" | B/F/G | *Reawakening knowledge*, arXiv:2403.09613, Figs. 8(c)/9 |
| **Two-time top-subspace overlap** `overlap(V_top(t₁),V_top(t₂)) = (1/k)Σ‖P^{(t₁)}v_i^{(t₂)}‖²` | The canonical two-time subspace statistic since 2018, **with an explicit random-vector null** (`d^{−1/2}`). Reused verbatim on RL (arXiv:2401.06604, "overlap remains significantly above zero") and on LLM pretraining checkpoints (arXiv:2407.11239) | C/F/G/J | *Gradient Descent Happens in a Tiny Subspace*, arXiv:1812.04754 |
| **Exact lag-k autocorrelation of SGD update noise** | Measured and derived over 20,000 steps, projected onto 5,000 Hessian eigenvectors; finds SGD noise is **anti-correlated in time**, magnitude `1/(M−1)` | G/J | arXiv:2306.05300 |
| **Per-step update alignment** `χ_k(θ_{t+1}−θ_t)` + causal intervention (Dom-SGD) | Fraction of the actual update in the dominant subspace, **with an intervention** — and it kills the naive reading of Gur-Ari: "the aligned component of each update does **not** contribute to the loss decrement" | F/H/I | *Does SGD really happen in tiny subspaces?*, arXiv:2405.16002 |
| **Anomalous-diffusion exponent** `Δr²(τ) ∝ τ^α` of the weights | `α>1` ⇔ positive step persistence. Kunin et al. write the decomposition explicitly: `E‖Δ_t‖² = ΣE‖δ_i‖² + Σ_{i≠j}E⟨δ_i,δ_j⟩` — the cross-term **is** consecutive-delta overlap in aggregate | A/G | arXiv:2009.10588; arXiv:2107.09133; arXiv:1803.06969 |
| **Weight- vs function-space diffusion exponents** `c_w` vs `c_q` on a Pythia checkpoint sequence (5 sizes × 7 seeds) | Weights diffuse Brownian-like (`c_w≈1`) while function-space diffusion is suppressed (`c_q≈0.5`) — a **reported null** on long-lag weight-space step correlation | A/G/H | arXiv:2505.15353 |
| **Gradient-increment SVD** `H=[g_1−g_0,…,g_T−g_{T−1}]` → "predictable rank" | Singular spectrum of the *increment* matrix; "a small predictable rank `r*(ε)` captures most temporal drift energy" | C/G | arXiv:2601.04270 |
| **Trajectory PCA vs the independent-step random-walk null** | The canonical **null** for any trajectory-geometry claim: random walks reproduce many qualitative PCA properties of training trajectories | G/J | arXiv:1806.08805 |
| **Principal angles between vulnerable subspaces at successive task boundaries** | Mean angle plateaus at **25.9°** after 4 task transitions (individual directions rotate up to 83°); 34.0° on Split-CIFAR-10. ⚠️ Function-space (NTK) subspace, **not** a weight delta | H/K | arXiv:2606.18024 |

**Checked and explicitly NOT supporting the claim** (recorded so they are not re-searched): **GaLore**
(arXiv:2403.03507) — subspace switching frequency is a *hyperparameter*, no measured overlap;
**TRGP** (arXiv:2202.02931) and **GPM** (arXiv:2103.09762) — project against an *old task's
representation* subspace as an internal selector, overlap enforced-to-zero rather than observed;
**Weight-Space Geometry of Offline Reasoning Training** (arXiv:2606.23740) — does exactly the right
measurements (cosine, principal angles, LMC, CKA) but on **six parallel deltas from one base**, not
a chain (class F, not G).

#### L17f — Multi-stage adaptation and model lineage (13/13 IDs verified)

**14 papers verified running an n>1 chain in this lane alone**, across five sub-literatures
(continual PEFT, iterated low-rank restarts, model lineage/tree recovery, DAPT→TAPT, SFT→RLHF).
The agent noted the count is "limited only by when I stopped looking."

| Instrument | What it measures | Class | Source |
|---|---|---|---|
| **True consecutive increment** `Δ_CPT→SFT` alongside `Δ_Base→CPT`, `Δ_Base→SFT` | The rare case that computes the actual residual hop rather than two cumulative deltas. Concludes "SFT consolidates CPT adaptations rather than introducing orthogonal shifts." ⚠️ **Overreaches its own statistic** — the reported `r≈1.0` is a correlation across 435 per-layer L2 **magnitudes**, not a cosine between delta vectors; two deltas can share an identical per-layer magnitude profile and still be orthogonal | A/F/G | arXiv:2512.03976, Table 2 / Fig. 7 |
| **Rank / singular spectrum of the SUM of consecutive increments** | `ΔW = Σ_n s W_A^n W_B^n` over up to 12 restarts; "ReLoRA has a much smaller number of near-zero singular values than LoRA … accomplishes a **high-rank update by performing multiple low-rank updates**." The closest anyone comes to the sharpened gap | C/F/G | ReLoRA, arXiv:2307.05695 |
| **Full-FT lineage distance** `ℓ_FT(u,v)=(1/L)Σℓ₂(u_l,v_l)` vs true tree distance (**ρ=0.99**); **LoRA rank distance** `ℓ_LoRA=max_l rank(u_l−v_l)` bounded by `r₁+r₂` | Recovers a 3-generation model tree from weights alone — an **inverse/decoding** instrument (class L, §II.L16a) applied to a lineage | L/A/C | MoTHer, arXiv:2405.18432 |
| **Ancestor–descendant detection** via ℓ₁ weight distance + CKA + a **linearized fine-tuning-step approximation** | The authors *ran* the chain: 7 ResNet18 roots fine-tuned down 3 generations, 300 networks | L/A/H | *Neural Lineage*, arXiv:2406.11129, Table 2 |
| **Weight proximity vs temporal position along a chain** | On real HF lineage DAGs: "In **snake** patterns, temporal proximity strongly correlates with weight proximity, due to the sequential evolution. However, this is **not** the case in **fan** patterns" — an explicit chain-vs-siblings dissociation | G/F | Model Atlas, arXiv:2503.10633 |

**Computes the right object but never reports it** (the internal-only class):

| Paper | Object | Why it does not count |
|---|---|---|
| **O-LoRA**, arXiv:2310.14152 | `O_{i,t} = A_iᵀA_t = 0` — the exact stage-subspace Gram | Used as a **loss**; the unconstrained (λ=0) value is never printed. Reported figures are loss and hidden-state change |
| **InfLoRA**, arXiv:2404.00228 | New delta orthogonal to old-task gradient subspace | Orthogonality is **by construction**, never measured on an unconstrained chain |

**Explicitly NOT counted — siblings from a shared base, not a chain** (recorded because these are the
citations most likely to be inverted): arXiv:2606.23740 (six methods from one Qwen3-4B base),
arXiv:2302.04863 *Knowledge is a Region in Weight Space* (all from RoBERTa), arXiv:2501.09522 (OPCM —
parallel fine-tunes, sequential *merging*), arXiv:2510.09359. And these run chains but report **no**
weight-delta quantity at all: Llama 2 (arXiv:2307.09288, RLHF-V1…V5), InstructGPT (arXiv:2203.02155),
*Don't Stop Pretraining* (arXiv:2004.10964 — its "overlap" is **vocabulary** overlap, a live
misreading hazard), *Mitigating the Alignment Tax* (arXiv:2309.06256 — "overlap" is feature-space,
"cosine" is the LR schedule), COLA (arXiv:2401.04151), arXiv:2211.00107.

*Reported failures, not smoothed over:* "Neural Phylogeny" (Yu & Wang, ICLR 2025) is squarely in-lane
and cited by Model Atlas, but an arXiv title search returns **0 entries** — verified independently by
the lead. No ID is asserted for it. arXiv:2504.21023 (*ParamΔ*) resolves with a matching title, but
both HTML renderings failed, so no claim is made about what it measures.

#### L17c — The claim's only surviving residue

Two papers are genuine *"method uses a projection but never reports the overlap"* cases, which is the
distinction this family exists to make:

| Paper | Uses internally | Never reports |
|---|---|---|
| **AlphaEdit**, arXiv:2410.02355 | Null-space projector `P` onto `null(K₀K₀ᵀ)`, plus a past-edit term `‖Δ̃PK_p‖²` | Any inter-delta quantity. Its reported diagnostics are **representation-space** (marginal-distribution overlap, Hausdorff distance) |
| **O³**, arXiv:2407.10223 | Orthogonal regularization between LoRA column spaces of successive unlearning requests | Any measured orthogonality value — the λ ablation reports only task accuracy |

> **A narrowed claim survives:** *"the canonical null-space editors project against preserved
> knowledge without ever reporting inter-delta geometry."* The claim **as written** — "none reports
> overlap between consecutive deltas" — is falsified by M-ORE, O-Edit, and DeltaEdit, each of which
> reports the pairwise object directly.

## PART III — Retired, refuted, and confounded instruments (ours)

*Contributed by the deterministic sweep; absent from the comprehensive edition. Mined from
244 research documents in `studies/**`; the raw catalogue is in `tool_index_raw/`.*

**This is the highest-value section in the index.** These are measurements this program ran and then killed. An instrument that was retired for a stated reason is worth more than one that was never questioned.

### III.A — Instruments retired because the null could not fail

| Instrument | Why it died |
|---|---|
| **Avoidance ratio** (bottom-k eigen share ÷ flat expectation) | Bounded by `k/m` for **any** PSD matrix — the null is tautological. Program audit: *"no avoidance-ratio row ships."* Every such row was spectrum decay |
| `participation_ratio < 1.0` premise gate | Unreachable: the statistic's floor is 1 and its flat value is n |
| **Rank-1 watermark recovery** (DARWIN W1-K) | `v·resid·u/(amp‖v‖²‖u‖²)` on `W_eff − W₀ − dW` **is identically the stamp** ⇒ recovery ≡ 1.0 for every bank and amplitude |
| `coord_agreement` across unequal ambient dims | Compares coordinate labels drawn from different alphabets; the uniform zero was an arithmetic guarantee |
| FLUKE branch (agreement ≤ haar floor) | The measured floor is exactly zero, so the branch fires only on exact zero |
| `headroom > 0.0` gate | The floor passes it |
| fp16-backbone incumbent (format pricing) | Banks a win before the format does any work |
| Bare `same > cross` SAE identity gate | Passes on a noise-sized margin |
| `damage_onset` (first crossing) | A wandering series in a noise band almost surely crosses once. Replaced by **sustained onset** |
| `bottom_k_inside_kernel` case | When the bottom-k band sits in an exact kernel the selection is arbitrary LAPACK ordering and `below_null` has no failure mode |
| Absolute 1e-4 logit gate | Tighter than fp32 delivers through the stack. Replaced by a multiple of the **measured** reassociation floor |

### III.B — Instruments retired because a better-matched control absorbed or inverted them

| Instrument | What killed it |
|---|---|
| **Haar-null subspace overlap** for lineage claims | Arithmetically correct and blind to energy-location: **unrelated fine-tunes overlap each other just as much**. Replaced by the unrelated-FT reference null |
| **The +49 vs +2.1 Haar-certified deletion cost** (Paper 1 §3) | The energy-matched twin costs **4.96× more** than the band. The Haar null did not overstate by a margin — **it had the sign wrong** |
| `magmatched32` (planted magnitude control) | Fires *far harder* than the treatment — magnitude matching is not a valid control there |
| Q5 gradient-capture census | **Inverts** against a leverage-matched control |
| Top-σ / structured controls across MERCATOR | Match or beat the treatment in several arms where Haar twins do not |
| `energy_matched_subspace(tol, …)` helper | **Returned its closest attempt regardless of tolerance**, and the bias ran toward the conclusion. 39.7% of MN-6 cells missed, worst by 350× |
| Signed Spearman on dose (AM-3) | The response is a symmetric U; the arm's own positive control fails the same test |
| Energy-matched **but not σ-profile-matched** null | Made an elegant content-specificity verdict actually a principal-subspace result |
| 2c stable-rank band (LACUNA) | **The base matrices also fall below the band** — the statistic describes trained matrices, not fine-tuning |
| C6a install-write-in-core | Vetoed CENSUS-ONLY by its own base-matrix control |

### III.C — Instruments retired for aggregation, units, or estimand errors

| Instrument | Error |
|---|---|
| Pooled row-vs-input Spearman | **Simpson's paradox**: sign-reverses its own components (MQA vs square types in opposite corners) |
| Settling ratio on per-column gradient **sums** | Summing over output rows averages per-element noise down by √out and **inverts the arm's answer** |
| One-pass centred gradient covariance | Catastrophic cancellation exactly where gradients are consistent |
| Naive `r = cons/√(1−cons²)` | Floors at 1/√T — exactly where the low-r set lives |
| Raw ρ_L compared across checkpoints | An **eff-rank race**: a more spectrally concentrated edit reads higher onto any fixed-r subspace regardless of alignment |
| Cumulative `fresh_bottom32_motion_share` | Retains an early transient permanently; cannot return the substantive verdict at any horizon |
| Delivery ratio with mismatched horizons | Cumulative motion ÷ windowed gradient. Repaired as `delivery_win` |
| Max-over-all-adjacent-pairs drift band | Includes early-training transients — a null no contrast could beat |
| `savb.loo_r2` (leave-one-**row**-out) | A unit's other faculties predict its held-out faculty. Replaced by leave-one-**unit**-out |
| Accuracy on a ~94%-majority outcome | Ceiling and floor a handful of cells apart — cannot-fail and cannot-win at once |
| OLS norm-residualization on ‖ΔW‖ (N5c) | π0's ‖ΔW‖ is outside the cloud's support ⇒ degenerate extrapolation, *"an artifact that cannot fail"* |
| Erosion `decay vs traffic` slope | Circular at saturated amplitude; and erosion turns out to be instantaneous |
| **K-FAC curvature path** | Fidelity **ρ = 0.103** against direct quadratic forms. The gated spectral completion path (ρ = 0.927) is the valid one |

### III.D — Named confounds (the traps, as this program names them)

*(Full 244-entry catalogue in `tool_index_raw/`; the load-bearing ones:)*

- **The α-scale confound** — an intervention's scale changes with the arm, so the contrast measures scale, not subspace.
- **The two-`f_perp`-objects trap** — raw-ΔW out-of-span (W12) and install-gradient out-of-span (W15) are *different objects* with coincidentally close numbers; conflating them produced a false headline that was retracted.
- **Energy = importance** — the biggest component is not the functional one. The house failure mode.
- **Square-matrix out-of-span is identically zero** — reporting `f_perp ≈ 0` for square full-rank matrices is meaningless, not evidence.
- **Dimension-counting artifact** — "off-diagonal holds most of the energy" is, to first order, "there are more off-diagonal entries."
- **Singular-value degeneracy** — rotation *within* a degenerate block is non-identifiable and inflates apparent routing. Report the eigengap alongside every cosine.
- **MQA/GQA exact kernels** — short k/v projections give a bottom-eigenvalue share near zero *by construction*, not by avoidance.
- **The construction pull** — per-delta row and column Grams share spectra, so the statistic is pulled toward unity before any basis relationship exists.
- **Necessity ≠ privilege** — a component can be causally necessary while a random change of equal norm has the same component.
- **Determinism is not corroboration** — two runs of a broken instrument agree with each other.
- **A null that returns exactly zero never ran.**
- **Premature unification** — the elegant, unifying result is the one to attack hardest. Named instances: the rank-≈10² "storage constant" and the "point of no return", both elegant and both wrong.

---


---

## PART IV — Gaps: instruments not yet reconciled or implemented in this repo

> ### ⚠️ SEVEN OF THESE "GAPS" ARE NOT GAPS — they are implemented and banked (audit B1)
>
> Verified at source by the lead. This section was written from the sweep's coverage, and the
> sweep never read `infra/vast/parallax/` or `infra/modal_*.py`, so it mistook *unswept* for
> *unimplemented*. The error runs in the most misleading direction: it understates the repo's own
> instrumentation.
>
> | Row | Status | Evidence |
> |---|---|---|
> | **P0 Representation drift** ("No reconciled repo-wide representation battery") | **IMPLEMENTED ×5, BANKED** | `linear_cka` `decoder_alignment.py:274`, `inherit_core.py:177`, `gauge_fun.py:75`, `src/distill_losses.py:98`; `rbf_cka` `decoder_alignment.py:307`. Banked as `linear_cka_after_vs_before` at `infra/modal_pg_w3.py:660` |
> | **P0 Approximation fidelity registry** | **IMPLEMENTED, BANKED** | `scalar_operator_audit.py:40,59,63,100,105,112,126` — KL-quadratic identity, PSD floor, ε-sensitivity ladder, KL-slope error vs the theoretical 2 |
> | **P0 Forward-pass function drift** (per-example KL) | **IMPLEMENTED** | `symmetric_kl_nats`, `symmetric_direct_kl_curvature` — `scalar_operator.py:12,18,22` |
> | **P1 Fisher-weighted delta geometry** | **IMPLEMENTED** | Categorical-Fisher Rayleigh `uᵀ(diag p − ppᵀ)u` `scalar_operator.py`; K-FAC stiffness `specter_core.py:486` |
> | **P1 NTK/Jacobian drift (JVP/VJP)** | **IMPLEMENTED** | `vjp_rayleigh` `scalar_operator.py:18`; GGN matvec + Lanczos `specter_core.py:187,203,236` |
> | **P1 Bures geometry conflict** ("New 2026 compatibility instrument") | **IMPLEMENTED, DIAGNOSED, REPAIRED** | `mendel_bures.py:64,79,96,110,148,161,177` — MENDEL already found this instrument broken and repaired it |
> | **P1 Relearning/recovery curves** | **IMPLEMENTED** | 18 frozen prompt transforms `recovery_transforms.py:76…146`; gate `xgen_deletion.py:41,225` |
>
> The rows below are retained as written, with these seven now known to be misfiled. They are
> **reconciliation** gaps (the instruments exist and were never cross-read against each other),
> not implementation gaps.


This section now distinguishes **absence from the current indexed repo surface** from absence
in the literature. Priority is based on how directly the instrument answers the `1 → n`
question, not on novelty.

| Priority | Gap | Required output | Cost | Classes | Why it is a gap |
|---|---|---|---|---|---|
| P0 | Entry-distribution census | Per tensor: L0/L1/L2/L∞, quantiles, sign balance, skew, kurtosis, tail index, row/column norm distributions | weights only | A/C/D | No explicit complete census in current repo index |
| P0 | Local-hop and cumulative-delta parity | Compute every endpoint metric on both `δ_t=W_t−W_{t−1}` and `Δ_t=W_t−W_0` | weights only | A–G | Endpoint-only results can hide cancellation |
| P0 | Full task-vector Gram | All-pairs raw inner product, cosine, norm product, sign agreement, and empirical unrelated-FT null | weights only | A/F/J | Raw interference is not determined by cosine alone |
| P0 | Family effective dimension | Spectrum/PR/stable rank of the centered delta Gram and concatenated update span versus n | weights only | C/F/G | Sequence-native core observable |
| P0 | Novelty/reuse decomposition | For each incoming delta, energy in accumulated span versus orthogonal complement | weights only | B/F/G | OPCM-style missing sequence primitive |
| P0 | Path geometry battery | Path length/chord, turning angles, trajectory PCA, diffusivity, autocorrelation, change points | checkpoint sequence | C/G/J | Current repo has fragments, not one reconciled battery |
| P0 | Gauge-aligned duplicate battery | Run headline A–G metrics before and after exact architecture-specific alignment; report gauge fraction | weights only | K/J | Naive delta geometry may be reparameterization |
| P0 | Metric collision normalization | Canonical implementations for relative norm, effective rank, PR, overlap, rank threshold, and forgetting | weights only | J | Current repo contains known naming collisions |
| P0 | Null ladder | Norm → spectrum/rank → support/leverage → activation/Fisher footprint → empirical unrelated-FT | weights + optional probes | J | Prevents unpriced high-dimensional effects |
| P0 | Forward-pass function drift | Per-example KL/JS, disagreement, margin, NLL, calibration, and task vector on a frozen probe bank | forward pass | H | Weight metrics need a functional denominator |
| P0 | Representation drift | Linear CKA + one CCA/shape metric + probe-transfer matrix per layer | forward pass | H/G/J | No reconciled repo-wide representation battery |
| P0 | Causal delta ablation | Layer, matrix, rank, and subspace keep/remove interventions with matched nulls and dose ladders | intervention | D/E/H/I/J | Required to identify load-bearing delta structure |
| P0 | Sequence task/behavior matrix | Task-by-checkpoint scores, BWT/FWT/forgetting/intransigence, retention AUC | forward pass | G/H | The `1→n` question is incomplete without it |
| P0 | Approximation fidelity registry | Direct-subset checks for K-FAC, randomized SVD, HVP, NTK, attribution, and quantization estimators | varies | J | Current repo shows one approximation can fail catastrophically |
| P1 | Bures geometry conflict | Per-layer update covariance, shared union basis, normalized Bures distance, state-relative variant | weights only | F/G/K | New 2026 compatibility instrument |
| P1 | DOCS weight similarity | Permutation-insensitive max-column-cosine/Gumbel similarity alongside aligned Euclidean metrics | weights only | B/F/K | Adds a distinct matrix-similarity family |
| P1 | Fisher-weighted delta geometry | Quadratic norm, cosine, eigenspace overlap, and local-KL fidelity | gradients/Fisher | B/F/H/K/J | Euclidean geometry is not functionally priced |
| P1 | Gradient→update delivery audit | Raw gradient, momentum, preconditioned update, cumulative displacement, optimizer-state occupancy | training instrumentation | B/G | Separates offered from realized motion |
| P1 | Gradient noise/covariance trajectory | Noise scale, covariance spectrum, heavy tails, and task-conflict matrix over time | training instrumentation | C/F/G | Missing dynamics family |
| P1 | NTK/Jacobian drift | Kernel/derivative distance, effective rank, target alignment, and sensitive-subspace overlap | JVP/VJP | C/G/H | Local function geometry |
| P1 | Data attribution bridge | TRAK/TracIn/influence plus per-example alignment with discovered delta subspaces | gradients/checkpoints | B/D/G/H | Connects ΔW to generating data |
| P1 | Semantic weight-diff interpretation | DIT on synthetic known diffs, then cross-task/rank/architecture transfer | training + forward | H/J | Direct semantic interpretation of ΔW |
| P1 | Editing/unlearning stress test | Efficacy, locality, retention, leakage, cumulative norm, capability drift through long horizons | intervention | G/H/I/J | Natural controlled testbed for sequential deltas |
| P1 | Conditional MDL across n | Bits for each new delta given base and previous deltas; compare low rank, sparse, quantized, shared basis | weights only | E/F/G | Sequence compressibility currently undermeasured |
| P1 | Low-rank-plus-sparse / tensor decompositions | Robust PCA and multilinear ranks with functional ablation | weights + forward | C/D/E/I | SVD is not a complete structure model |
| P1 | Causal interaction map | Pairwise synergy, Shapley interactions, order commutators among delta blocks | intervention | F/H/I | Pairwise overlap does not measure nonlinear interaction |
| P1 | Circuit migration | ACDC/AtP*/patching circuit per checkpoint; graph overlap, births/deaths, mechanism equivalence | activation interventions | D/F/G/H/I | Mechanism-level consequence of ΔW |
| P1 | Relearning/recovery curves | Behavior recovery after targeted delta ablation or unlearning | retraining | E/G/H/I | Distinguishes storage from redundancy |
| P1 | Reliability decomposition | Split-half, test–retest, seed/task/model variance, threshold fragility | varies | J | Instrument stability not systematically reported |
| P2 | Parallel-transported trajectory | Compare updates under a changing Fisher/activation metric rather than one fixed tangent space | second order | F/G/K | Geometrically correct but expensive |
| P2 | Holonomy / loop experiments | Train/edit around controlled loops and measure path-dependent return defect | training interventions | F/G/K/I | Direct geometric order-dependence test |
| P2 | Posterior geometry | Laplace/SWAG covariance drift, posterior KL, Bures distance, predictive divergence | second order / ensembles | F/G/H/K | Adds uncertainty-aware interpretation |
| P2 | Temporal spectral analysis | PSD/wavelet/Hurst/surrogate tests on optimizer motion | dense checkpoints | G/J | Needs high-frequency logging and careful nulls |
| P2 | Adversarial instrument testing | Optimize synthetic deltas to fool each measurement while holding behavior fixed or vice versa | optimization | I/J/K | Maps blind spots rather than only average performance |
| P2 | Cross-architecture transport | Map deltas/representations between width/depth/tokenizer variants and quantify residual | weights + activations | F/H/K | Required for lineage and transfer beyond identical shapes |
| P2 | Mechanistic semantic decoder | Predict causal circuit/behavior descriptions directly from ΔW and verify by intervention | training + intervention | H/I/J | Unifies Dit with causal mechanistic validation |

### Implementation order

1. Finish every **P0** row before inventing another bespoke scalar.
2. Implement P1 families as modular backends sharing the same checkpoint, probe, null, and
   result schema.
3. Treat P2 as frontier work: preregister the estimand and construct synthetic resolution
   tests before spending large-model compute.

## PART V — Minimum complete battery for a `W₀ → … → W_n` study

This is the default measurement set. “Required” means required for a broad claim about weight
change; narrower studies may omit an item only by narrowing the claim explicitly.

| Tier | Instrument group | Required output | Status |
|---|---|---|---|
| 0. Provenance | Checkpoint identity | Cryptographic hash, architecture/config hash, key set, dtype/storage, tokenizer, parent pointer | required |
| 0. Provenance | Training identity | Data/task identifiers, order, seed, optimizer and state hash, LR/steps/batch, frozen/trainable masks | required |
| 0. Provenance | Delta convention | Store local hop `δ_t` and cumulative `Δ_t`, with exact missing/reshaped-key policy | required |
| 0. Provenance | Numerical identity controls | `W_0−W_0`, storage-cast round trip, fp32/fp64 cross-check | required |
| 1. Weight-only | Magnitude census | Absolute/relative L2/Frobenius, L1, L∞, per-parameter RMS, update-to-weight ratio | required |
| 1. Weight-only | Entry/profile census | Quantiles, sign balance, sparsity, kurtosis/tail; row/column/block norm distributions | required |
| 1. Weight-only | Spectral census | Full/approx spectrum with fidelity, stable rank, entropy rank, PR, rank-at-90/95/99%, gaps | required |
| 1. Weight-only | Orientation to base | Gain/routing/out-of-span split, projection into base singular subspaces, left and right | required |
| 1. Weight-only | Localization | Layer/matrix/head/expert/neuron/coordinate energy and support, with architectural normalization | required |
| 1. Weight-only | Compressibility | Rank, sparsity, quantization, MDL/bytes and reconstruction curves | required |
| 1. Weight-only | Gauge audit | Exact symmetry catalogue, alignment residual, gauge fraction, before/after metric comparison | required |
| 1. Weight-only | Pairwise delta matrix | Norms, raw inner products, cosine, support/sign/subspace overlap, Bures/DOCS when feasible | required for n>1 |
| 1. Weight-only | Family geometry | Delta Gram spectrum, consensus write/avoid subspaces, union rank, universal/shared subspace | required for n>1 |
| 1. Weight-only | Novelty/reuse | Incoming energy in history span and orthogonal complement; signed extension/undo | required for n>1 |
| 1. Weight-only | Composition | Sum/cancellation ratio, associativity/commutator where exact deltas can be composed | required for n>1 |
| 1. Weight-only | Trajectory geometry | Path length/chord, turning, PCA dimension, diffusion/coherence, autocorrelation, change points | required for sequences |
| 2. Forward-pass | Output distribution | KL/JS, disagreement, margins, NLL/ppl, entropy, calibration on a frozen probe bank | required |
| 2. Forward-pass | Task/time matrix | All task scores at every checkpoint; BWT/FWT/forgetting/intransigence/retention | required for sequential tasks |
| 2. Forward-pass | Representation similarity | Linear CKA plus SVCCA/PWCCA or shape metric, layerwise on identical inputs | required |
| 2. Forward-pass | Probe transfer | Train at checkpoint i, test at j, with held-out hyperparameters and shuffle null | recommended |
| 2. Forward-pass | Behavioral stress | OOD, paraphrase, robustness, safety, calibration, and hidden-trigger probes relevant to the fine-tune | required |
| 2. Forward-pass | Weight↔function calibration | Correlate each weight metric with function drift across layers/tasks/checkpoints | required |
| 3. Derivatives | Gradient/update delivery | Gradient, momentum, preconditioned update, displacement shares and cosines | required when training logs exist |
| 3. Derivatives | Noise/conflict | Gradient noise scale, covariance spectrum, task-gradient conflict and sign consistency | recommended |
| 3. Derivatives | Jacobian/NTK | Sensitive-subspace overlap, kernel distance/effective rank/target alignment | recommended |
| 3. Derivatives | Curvature/Fisher | Quadratic cost, top spectrum, metric-weighted distance, approximation fidelity | recommended |
| 3. Derivatives | Linearization check | Actual function/loss change versus first- and second-order prediction | recommended |
| 4. Causal | Keep/remove ladder | Layer, matrix, head, support, rank, and subspace interventions with matched random controls | required for causal claims |
| 4. Causal | Dose–response | Positive/negative scaling, threshold, monotonicity, saturation and realized motion | required for causal claims |
| 4. Causal | Transplant/swap | Move delta components between compatible models/tasks and test transfer | recommended |
| 4. Causal | Order intervention | Permute edits/tasks from identical states; compare endpoint and behavior | required for order claims |
| 4. Causal | Interaction | Pairwise synergy and selected Shapley/Sobol interactions | recommended |
| 4. Causal | Relearning | Recovery time after ablation/unlearning | recommended |
| 5. Attribution | Data influence | TRAK/TracIn/influence with finite-removal calibration | recommended |
| 5. Attribution | Semantic interpretation | DIT or task/dataset fingerprinting with held-out families | optional/frontier |
| 6. Statistics | Null ladder | Norm, spectrum/rank, support/leverage, energy/metric, empirical unrelated-FT | required |
| 6. Statistics | Uncertainty | Paired/hierarchical/block bootstrap or permutation at the correct resampling unit | required |
| 6. Statistics | Multiplicity | Max-stat/FDR/family-wise correction for searched layers/ranks/metrics | required |
| 6. Statistics | Reliability | Split-half, test–retest, seed/task/model variance, threshold sensitivity | required |
| 6. Statistics | Validity gates | Power/resolution, saturation, approximation fidelity, branch reachability | required |
| 6. Statistics | Replication | Second implementation or algebraically independent estimator for headline results | required before FROZEN |

### Four mandatory paired views

Every headline figure should make these four comparisons possible:

1. **Local versus cumulative:** `W_t−W_{t−1}` and `W_t−W_0`.
2. **Weight versus function:** geometric change and behavioral/representational consequence.
3. **Observed versus priced null:** raw value and matched reference distribution.
4. **Native coordinates versus gauge-aligned coordinates:** apparent and quotient-space motion.

## PART VI — Canonical definitions and collision registry

The same name is often used for different estimands. The index must either canonicalize the
definition below or suffix the instrument name with the variant.

| Name | Canonical form / variants | Collision rule |
|---|---|---|
| Relative Frobenius | `‖ΔW‖_F/‖W_0‖_F` | Do not mix with `‖ΔW‖/‖W_n‖`, per-parameter RMS ratio, or layer-averaged relative norms |
| Flattened cosine | `⟨vec A,vec B⟩/(‖A‖_F‖B‖_F)` | Report raw inner product and norm product too; cosine near zero is expected in high dimension |
| Matrix cosine by columns | Mean/matched/max cosine among row or column vectors | Not equivalent to flattened cosine; name side, matching rule, absolute/signed choice |
| Participation ratio on singular values | `(Σσ_i)²/Σσ_i²` | Different from energy PR on `σ_i²` and from Hessian/PSD PR |
| Participation ratio on energies | `(Σσ_i²)²/Σσ_i⁴` | Equivalent to stable-rank-like spectrum spread but not the file’s current SVD PR |
| Entropy effective rank | `exp(−Σp_i log p_i)` | Declare whether `p_i∝σ_i` or `p_i∝σ_i²`; both appear in literature |
| Stable rank | `‖A‖_F²/‖A‖_2²` | Scale invariant; Frobenius matching does not change its null |
| Energy rank `r_q` | Smallest r with `Σ_{i≤r}σ_i²/Σ_iσ_i²≥q` | Declare q and whether spectrum is exact or approximate |
| Numerical rank | `# {σ_i > τ}` | Declare absolute/relative tolerance, dtype, and eigengap sensitivity |
| Subspace overlap | `‖UᵀV‖_F²/k` for equal k | For unequal ranks use `min(k1,k2)` or report both directed projection fractions |
| Principal angle | `θ_i=arccos σ_i(UᵀV)` | Individual vectors are unidentifiable inside near-degenerate spectral clusters |
| Chordal vs geodesic Grassmann distance | `√Σ sin²θ_i` versus `√Σθ_i²` | Do not call both “subspace distance” without naming the metric |
| Projection energy | `‖AU‖_F²/‖A‖_F²` or `‖UᵀA‖²/‖A‖²` | Right/input and left/output projections answer different questions |
| Support | `\|x_i\|>τ`, top-k, percentile, or exact nonzero | Threshold convention determines sparsity and overlap |
| Sign agreement | Agreement over all coordinates or only nonzero union/intersection | Zero handling and magnitude weighting must be explicit |
| Forgetting | `max_previous−current`, `diagonal−final`, or negative BWT | Related but non-identical; store the full accuracy matrix |
| Locality | Unrelated-prompt output drift, neighborhood fact retention, or broad benchmark retention | Editing papers use multiple locality scopes |
| Efficacy | Exact-prompt success probability, rank, accuracy, or logit margin | Do not compare scores without harmonizing the readout |
| CKA | Biased/unbiased HSIC, linear/RBF kernel, centered/uncentered | Sample-size and feature-dimension bias can alter conclusions |
| CCA family | CCA, SVCCA, PWCCA, regularized CCA | Dimension reduction, regularization, and weighting change the estimand |
| Predictive KL | `KL(p_0‖p_n)` versus `KL(p_n‖p_0)` | Asymmetric; report direction or symmetric JS |
| Fisher | True/model Fisher, empirical Fisher, generalized Gauss–Newton | These need not share spectra or quadratic forms |
| Hessian | Training loss, validation loss, per-task loss, damped or undamped | Curvature depends on dataset, objective, and regularization |
| Path length | Sum over logged checkpoints | Underestimates true path when checkpoints are sparse; step spacing must be matched |
| Diffusivity | `‖Σv_t‖/Σ‖v_t‖` versus MSD diffusion coefficient | Same word, different quantity; retain distinct names |
| Consensus Gram | Mean/sum of normalized or unnormalized `ΔᵀΔ` | Per-delta normalization changes whether large updates dominate |
| Bures geometry | Covariance `ΔᵀΔ`, centered covariance, or posterior covariance | Object and regularization `λI` must be declared |
| Relative behavior change | Absolute points, percent relative, normalized gain, or fraction of base→full gain | Denominator can explode near zero |
| Bootstrap unit | Examples, prompts, tasks, checkpoints, seeds, models | Resampling the wrong level creates pseudoreplication |
| Gauge-aligned distance | `min_g d(W_a,g·W_b)` | State the symmetry group, optimizer accessibility, solver, and alignment residual |
| LoRA rank | Factor rank, numerical rank of `BA`, or rank after merging multiple adapters | Factor basis is non-identifiable and rank can collapse |
| Random subspace | Haar orthonormal frame versus normalized independent columns | They produce different stable-rank and overlap distributions |
| Precision floor | Max absolute, relative Frobenius, or behavior difference after identity transform | Use the same floating-point reassociation as the tested transform |

### Naming convention

Use suffixes such as `_right`, `_left`, `_flat`, `_energy`, `_sigma`, `_local`, `_cumulative`,
`_gauge_aligned`, `_empirical_fisher`, `_biased_cka`, and `_rank99`. Never rely on a reader
to infer the variant from surrounding prose.

## PART VII — Result schema: what every instrument entry and artifact must store

Each **instrument definition** should carry:

| Field | Meaning |
|---|---|
| `instrument_id` | Stable unique name including the variant suffix |
| `class` | One primary A–K class; optional secondary classes |
| `estimand` | The mathematical quantity or intervention effect |
| `inputs` | Required checkpoints, probes, gradients, optimizer state, or retraining |
| `reference` | Base/local/cumulative/centered/gauge-aligned convention |
| `granularity` | Model/layer/matrix/head/neuron/coordinate/rank/task/example |
| `normalization` | Exact denominator and aggregation |
| `invariances` | Transformations under which the statistic should not change |
| `failure_modes` | Known confounds, identifiability limits, and approximation risks |
| `null_family` | Required matched controls and positive controls |
| `uncertainty_unit` | Unit resampled or randomized |
| `cost_tier` | Weight-only / forward / gradient / HVP / intervention / retraining |
| `source` | `file:line`, paper + venue/arXiv, or `INDEX-DERIVED` |
| `verification` | Formula read, implementation located, synthetic test, empirical replication |

Each **result instance** should additionally carry:

```yaml
result_id:
instrument_id:
model_family:
architecture_hash:
base_checkpoint_sha256:
checkpoint_sha256:
parent_checkpoint_sha256:
checkpoint_index:
training_step:
task_index:
task_order:
delta_reference: local | cumulative | pairwise | centered | gauge_aligned
parameter_scope:
probe_set_hash:
data_split:
optimizer_config_hash:
optimizer_state_hash:
dtype_storage:
dtype_compute:
approximation:
approximation_fidelity:
random_seed:
null_id:
null_draws:
point_estimate:
raw_units:
null_mean:
null_interval:
effect_size:
confidence_interval:
p_value:
multiplicity_family:
reliability:
runtime_seconds:
peak_memory_bytes:
artifact_path:
source_commit:
notes:
```

### Artifact rules

- Store **distributions and per-unit values**, not only aggregates.
- Store **raw and normalized** quantities together.
- Store the **null draws or a reproducible null seed/config**, not only a z-score.
- Store the exact **probe set and checkpoint hashes**.
- A failed validity gate produces a result with status `VOID`, not a missing row.
- A negative result remains indexed.

## PART VIII — Freeze criteria

The header may change from **NOT FROZEN** to **FROZEN** only when every row below is satisfied.

| Gate | Pass condition |
|---|---|
| Repo universe closed | Every enumerated source file is assigned, swept, and statused |
| Artifact reconciliation closed | Every JSON key and result family maps to an instrument or explicit non-measurement |
| Definition collisions closed | All duplicate names resolve to one canonical variant or explicit suffixes |
| Sources verified | Every external formula is checked against the paper; summarizer-only rows are removed or marked |
| Sequence coverage | Every F/G claim has local, cumulative, order, and horizon conventions |
| Gauge coverage | Every coordinate-space headline is repeated after required alignment or explicitly declared gauge-sensitive |
| Null coverage | Every A–I result names and passes the strongest feasible matched null |
| Validity coverage | Resolution, saturation, approximation, precision, and branch-reachability tests pass |
| Functional calibration | Weight-space headlines are paired with representation/behavior or explicitly limited to geometry |
| Causal language gate | Words such as necessary, sufficient, carries, stores, or causes appear only after intervention |
| Reliability | Headline effects replicate across seeds/tasks/models or the scope is narrowed accordingly |
| Independent implementation | At least one algebraically distinct implementation reproduces each headline family |
| Recent-preprint review | 2025–2026 sources are rechecked for revisions, venue status, and contradictory results |
| Version provenance | The frozen file records cutoff date, commit hash, sweep manifests, and artifact hashes |

Until then, this document is a comprehensive **working ontology and instrument inventory**,
not a claim that every repo implementation or every paper ever written has been exhausted.

---

## PART IX — The finding this index produced

*Contributed by the deterministic sweep.*

Classes **F** (relations among multiple deltas) and **G** (path/trajectory) — the two classes
the "1 → n" question actually asks about — are the thinnest on **both** sides.

Of the ~1,150 distinct repo instruments (corrected count, §X.D2), only a handful are natively sequence-valued:
`consensus_from_snapshots`, `lag_autocorr`, `diffusivity D`, `vhat_share` (the only
optimizer-state measurement in the repo), `crystallization step`, `qk_product_cancellation`,
`erosion decay_constant`, and the in-core gradient-share vs displacement-share dissociation.
Everything else is an endpoint or a pair.

~~The literature is no better. Across every family surveyed, only three papers ran an actual
n>1 chain … and none of them reports subspace overlap between consecutive deltas.~~

> ### ⚠️ THIS PARAGRAPH WAS FALSE. Retracted 2026-08-22 — see §II.L17.
>
> Three independent literature agents, each in a different terminology lane, were sent to falsify
> it. **All three succeeded.** Every arXiv ID cited below was batch-verified by the lead at the
> arXiv API (editing lane 11/11, merging lane 10/10, trajectory lane 13/13 — titles matched).
>
> | Original clause | Verdict | What is actually true |
> |---|---|---|
> | "only three papers ran an n>1 chain" | **FALSE** | Dozens. The editing lane alone has 11, with n reaching **10,000** (BetaEdit) and **15,000** (SPHERE); *Reawakening knowledge* runs a **50–200-long** chain of sequential fine-tunes |
> | "none reports subspace overlap between consecutive deltas" | **FALSE** | At least nine papers do — see L17 |
> | arXiv:2501.09522 (OPCM) cited as a chain instrument | **MISREAD** | OPCM's reported cosine matrices are among **independent** task vectors; its consecutive-delta inner product is **proved identically zero by construction** (Thm 5.1) and never measured. It is an internal-only case, like AlphaEdit |
>
> **A much narrower claim does survive, and it is the one worth owning.** Two agents converged on
> it independently, from different literatures:
>
> > **Nobody reports principal angles or subspace overlap between TRUE consecutive increments
> > `Δ_t = θ_t − θ_{t−1}` in an UNCONSTRAINED chain, against a matched random-subspace null.**
>
> **Three of the four lanes converged on this same residual independently**, from continual merging,
> from training-trajectory geometry, and from multi-stage/lineage. Each of the three qualifiers is
> load-bearing and each excludes a different near-miss:
> - **"true consecutive"** excludes Weight Weaving and MagMax (cumulative `θ_t−θ_pre`; and
>   `θ_2−θ_0 = (θ_1−θ_0)+(θ_2−θ_1)`, so high cosine is partly a **nesting artifact** neither paper
>   controls for — Weight Weaving says outright that "the precise implications remain an open
>   question").
> - **"unconstrained"** excludes O-LoRA and InfLoRA, which compute exactly `O_{i,t}=A_iᵀA_t` but only
>   ever **minimize** it.
> - **"subspace overlap, with a null"** excludes arXiv:2512.03976, whose `r≈1.0` is a correlation of
>   per-layer **magnitudes**, not delta directions.
>
> Both near-misses fall short of exactly that object, and for instructive reasons:
> - **Weight Weaving** (arXiv:2510.13921) plots the pairwise cosine matrix for a real 10-task
>   sequential chain and finds the deltas "**not almost orthogonal**" — but its task vectors are
>   **cumulative** (`θ_t − θ_pre`), so consecutive ones share their entire earlier path. High cosine
>   is partly a **nesting artifact**, and no null is reported.
> - **Reawakening knowledge** (arXiv:2403.09613) publishes the full pairwise cosine matrix of
>   per-fine-tune weight increments over a 50–200 chain — but subtracts a window mean rather than
>   using raw increments, on one model in one cyclic-document regime.
>
> **⚠️ A methodological trap this program would have walked into.** Reawakening states why it
> high-pass-filters: *"the cosine similarities between these raw model weight vectors are all very
> close to 1 … due to the proximity of model weights along the same optimization trajectory."*
> Any raw consecutive-checkpoint cosine is ≈1 for reasons that have nothing to do with reuse. **A
> centering or high-pass step is mandatory before any such number is interpretable.**
>
> **The repo already has the missing instrument.** `reuse_estimators.py` computes `ρ_L/ρ_R/ρ_J` and
> the signed bilinear `a` of **FT#2's hop in FT#1's hop basis**, scored against an **N1
> spectrum-preserving Haar null** — raw increments, un-nested, with the matched null the literature
> lacks. `consensus_from_snapshots` forms residual increments directly
> (`zip(snaps[:-1], snaps[1:])`). What is missing is not the tool; it is having pointed it down a
> long chain and reported the result.

That is the gap, and it is not a tooling gap. Most of the pieces exist on both sides:
`consensus_gram` already takes a family; SAR, the commutator defect, top-k Hessian eigenspace
overlap, and the shared/private variance decomposition are all defined and, in three cases,
already implemented here under other names. What is missing is that almost nobody has pointed
them **down a chain** — measuring `δ_n = W_n − W_{n−1}` against `Δ_{0→n−1}` at every step,
rather than measuring `Δ_{0→n}` once at the end.

The cheapest experiment that would move this: take the 24-fine-tune family already banked,
order any subset into a chain, and run the four instruments this index says are ready —
`reuse_stats` (ρ_L/ρ_R/ρ_J/signed-a) of each hop against the accumulated prefix, per-hop
`gauge_fraction`, the per-step consensus-Gram overlap, and `M = UᵀΔW V` — with the
unrelated-FT reference null, not Haar. Every one of those is weights-only.

---

## PART X — Completeness audit (COMPLETE — 10/10 agents returned)

Because a single agent context is not a reliable instrument for a completeness claim, the
merged index is being audited by ten agents with disjoint mandates. Plan and file lists:
`tool_index_raw/AUDIT_PLAN.md`. Status is updated here as each returns.

### Holes the audit design already exposed, before any agent reported

Found while scoping the audit, by questioning the sweep's own premise rather than its execution:

**The file universe was defined as `.py` + `.md`, and that definition was never justified.**
The following populations were never enumerated by any sweeper:

| Population | Count | Why it can carry instruments |
|---|---|---|
| Shell scripts | 78 | This program encodes sweep grids, frozen thresholds, freeze gates, and queue/coverage logic in its shell layer |
| `backup/*.py` | 18 | An older snapshot — may hold instruments since deleted from the live tree, which an index of *every tool we ever used* must not lose |
| `figures/*.py`, `papers/*.py` | 2 | Figure code has repeatedly been found to define derived quantities |
| R / Julia / C++ | 7 | Never considered at all |
| Frozen JSON specs in `jobs/` | 4 | Bank definitions and frozen decision thresholds |

That is ~109 files outside the enumerated universe. The enumerative completeness claim was
therefore **conditional on an unexamined premise** — exactly the failure mode this index's
own Part III catalogues under "a gate that cannot fail".

| Wave | Agent | Mandate | Status |
|---|---|---|---|
| A | A1 | The 122 never-swept research documents | ✅ **122/122 — status axis, ~100 confounds, sequence-native set** |
| A | A2 | The ~31 unenumerated code files (incl. `backup/`) | ✅ **3 deleted instruments recovered** |
| A | A3 | The 78 unenumerated shell scripts | ✅ **63 carry science; 12 provenance defects** |
| B | B1 | **JSON-key reconciliation** — pull the anti-miss net that was built and never used | **returned — 47% complete; partition falsified** |
| B | B2 | Re-read the 209 PARALLAX files dismissed by grep | **returned — ~75 misclassified** |
| C | C1 | Verify literature L4 / L6 / L7 at formula level | **returned — 5 WRONG, 4 IMPRECISE** |
| C | C2 | Verify literature L8 / L9 / L11 | ✅ **38/38 IDs real; 1 INVERTED citation found and fixed** |
| C | C3 | Verify literature L10 / L12 / L13 | ✅ **24/24 IDs real; 4 missing refutations added** |
| D | D1 | Taxonomy red-team — attack the closure claim | **returned — closure claim BROKEN** |
| D | D2 | Dedup + collision audit; corrected instrument count | **returned — count inflated 35–50%** |

**B1 is the decisive one.** Every quantity this program actually measured had to be written
to an artifact, so it has a JSON key. If the index is complete, every measurement-like key
family maps to an indexed instrument. The ratio of MAPPED to UNEXPLAINED families *is* the
completeness measurement — and it is a measurement, not an assertion.


### A2 RESULT — three instruments recovered from the deleted code (verified)

The `backup/` tree turned out to hold exactly what a backup is for: instruments that were
**written, run with a matched floor control, and then deleted from the live tree while their
results stayed banked.** Verified at the artifact — implementations present at the stated
lines, absent from `infra/ scripts/ src/ ntm/ tests/` (the sole live-tree mention is a log
file, `ntm/logs/WORK_LOG.md`), and banked results present for three tasks.

| Recovered instrument | What it measures | Class | Source | Why it matters |
|---|---|---|---|---|
| **`RowShuffleGemmaSlice`** | Independently permutes the output rows of *every* `nn.Linear` in a frozen slice, weight and bias together, seeded `sha256(seed::qualified_module_name)[:8]`. **Per-row values, norms and distribution exactly preserved; only the learned directions are scrambled** | J (null) / K | `backup/h100_src/backbone.py:316` | A *statistics-preserving, structure-destroying* weight null — strictly sharper than `RandomSlice`, which perturbs the distribution too. This is the null class the index's Part III says repeatedly decides results |
| **`LayerShuffleGemmaSlice`** | Permutes the 6 decoder layers *and* their `layer_types`, each layer keeping its full pretrained weights; explicit identity-permutation rejection (≤16 reseeds, then assert) so the ablation is non-trivial at every seed | **G** | `backup/h100_src/backbone.py:371` | Asks whether the **order** of a stack of pretrained computations is load-bearing, holding every weight fixed. Directly a class-G (sequence/order) instrument — the scarcest class in the whole index |
| **`forward_zero_r`** | Zeroes the NTM read vector `r` at *both* consumption sites (decoder input and the next step's FiLM conditioning, including `r_prev` at t=0) while addressing, writing and memory continue to evolve. Interpretation **pre-registered in the docstring**: unchanged bit-err ⇒ the read port is decorative; increased ⇒ load-bearing | I | `backup/h100_scripts/zero_ntm_reeval.py:52` | The only instrument in that slice that isolates **one pathway** of a trained model rather than measuring it |

Dispatch for the first two still exists at `backup/h100_src/train.py:71,79`
(`backbone.type ∈ {gemma_row_shuffle, gemma_layer_shuffle}`); the live `src/train.py` has no
such branches — the classes and their dispatch were deleted together. Banked results survive
under `backup/h100_results/{,repeat_copy_,assoc_recall_}structure_{row_shuffle,layer_shuffle,lstm_floor}`:
run on three tasks, each against an LSTM floor.

**Also recovered: the four `*_freeze.json` pre-registration gates** (`atlas`, `carry`,
`handle`, `specter`). Invisible to a `.py`+`.md` sweep, but they are the *enforcement
mechanism* that makes the blind-analysis claims auditable — one `{git tag, spec_sha256, utc}`
per arm, with drivers recomputing the spec hash and refusing to launch on mismatch
(`assert_frozen`, `infra/aws_pg/jobs/_atlas_shared.py:62`; verified 8 arms in
`atlas_freeze.json`). Note CARRY gates `c_disc` and `c_sealed` separately, and HANDLE gates
`h_adjudicate` before `h_sealed` — the adjudication rule is hash-locked *before* the sealed
numbers exist.

**What this says about the sweep's premise.** The `.py`-under-five-directories definition was
*nearly* safe for `backup/` — 16 of 18 files are duplicates of live ones — and it still lost
two weight-space nulls and a causal ablation. A file-type filter is not a coverage argument.


### A3 RESULT — the shell layer holds science the Python does not (verified)

63 of 78 shell scripts encode a threshold, selection rule, sweep grid, or freeze gate; only
15 are pure orchestration. Three classes of science live here and **nowhere else**:

**1. Checkpoint-sequence selection — i.e. class G, the scarcest class in this index.**

| Rule | Where it lives | Verified |
|---|---|---|
| The **film's 8-point onset grid**: `N_WANT=8`, evenly spaced, always keeping the last checkpoint — `awk 'NR % int((n+k-1)/k) == 0 \|\| NR == n'` | `infra/aws_pg/plenum_film_battery.sh:70-77` | ✅ confirmed shell-only; the Python (`plenum_a3.py:185`) is the *writer* of 32 checkpoints, not the subsampler |
| MTEB evaluates checkpoints **100k/125k/150k** — the 50k checkpoint is silently dropped | `scripts/launch_mteb_evals.sh:22` | Configs save four (`ckpt_steps: [50000,…]`); the script's own header says four, then the loop drops one |

The onset statistic `onset(faculty) − acquisition(control)` is **defined on that grid**. Re-run
the film without that one `awk` line and you film a different checkpoint set and get a
different onset. The most load-bearing checkpoint-selection rule in the repo is one line of awk.

**2. Coverage / verdict bookkeeping.** What counts as done (`green`, not file existence),
blocked (20 drain attempts → SET ASIDE), void (`VOID-budget`, `VOID_NO_NVIDIA_RUNTIME`),
excluded (`EXCLUDE="plenum_sae_g2b"`), or *decided* (`DECIDERS` gates the whole program
closeout) is almost entirely shell-resident.

**3. Freeze and provenance discipline** — genuinely strong. Five `*_check.sh` gates refuse to
launch on a stale stamp, a stale handoff, a dirty tree, an occupied S3 prefix, or an
un-audited dose grid. Two holes, both verified:

| Defect | Verified finding |
|---|---|
| **HUMBOLDT has no provenance gate** | `humboldt_launch.sh:12-13` runs check **then** stamp — the reverse of every sibling. `darwin_launch.sh:20-21` stamps then checks, with a comment that the order *is* the mechanism. And `humboldt_check.sh` contains **zero** provenance assertions (0 matches for `commit_sha`/`HEAD`/`rev-parse`). Every HUMBOLDT atlas row's commit sha is unverified |
| **A gate that computes and never asserts** | `amundsen_check.sh:30-31` computes `LIVE` (count of live instances) and only `echo`s it, though its header promises an assertion — while the *very next block* in the same file asserts properly on the budget ceiling. This is precisely this index's own Part III.A category, "signals that cannot fail", found in the checking layer itself |

Other rules found only in shell: an arm is "complete" iff its last eval step `>= 49999`
(`launch_round2.sh:26-42`; zero hits for `49999` in any `.py`); the matched-budget dose
`N=4096` vs `plenum_a3.py`'s off-ladder default of 4000; the dose-grid **audit registry**
naming which arms get audited at all (`mercator_check.sh:135-139`) even though the audit
*rule* is properly in Python; and a complete training config — including the borrowed-geometry
layer slice `start: 24, end: 29` — written to `/tmp` and `rm -rf`'d, never committed
(`launch_fulltrain_walker2d_s42.sh:13-48`).

**What this says about the sweep's premise, again.** A `.py`+`.md` universe did not merely
miss some helper functions: it missed the rule that defines the checkpoint grid for the
program's own sequence statistic.


### C3 RESULT — L10 / L12 / L13 survive verification; four refutations were missing

**24 of 24 arXiv IDs resolve to real papers whose titles and first authors match. Zero
fabricated citations, zero inverted citations. 16 of 17 formula-level checks matched the
paper** — including the rows most likely to be wrong (BitDelta's per-matrix α, OBIM's
Hessian substitution, DAREx's failure bound, Hoyer's normalization). L10 quotes **no**
compression ratios at all, so the overstatement trap that family invites did not fire, and it
correctly defines "lossless" as *bit-exact with decode-hash equality* rather than
performance-lossless.

The defects were omissions, not errors. **Four public refutations of methods L12 lists were
absent** — all four verified to exist, with their findings quoted from the abstract:

| Method the index lists | Missing refutation (verified) | What it actually found |
|---|---|---|
| **Causal tracing** (ROME, arXiv:2202.05262) | **Hase et al., *Does Localization Inform Editing?*, arXiv:2301.04213** | "localization conclusions from representation denoising do not provide any insight into which model MLP layer would be best to edit" — the single most important negative result in this literature |
| Circuit faithfulness (IOI, arXiv:2211.00593) | **Miller et al., *Transformer Circuit Faithfulness Metrics are not Robust*, arXiv:2407.08734** | "existing methods are highly sensitive to seemingly insignificant changes in the ablation methodology" |
| Activation patching · projection-in/out | **Makelov et al., *Is This the Subspace You Are Looking For?*, arXiv:2311.17030** | a subspace intervention "makes the model's output behave as if the value of a feature was changed" via **dormant pathways** rather than the targeted mechanism — a genuine interpretability illusion |
| Circuit overlap | **Hanna et al., *Have Faith in Faithfulness*, arXiv:2403.17806** | circuit-graph overlap is a weak basis for concluding shared mechanism |

The Hase result is the sharpest: the index carries a **second** causal-tracing row whose
wording — "localizes where an *editable* association is mediated" — is precisely the claim
Hase refutes. **Applied 2026-08-22:** all four refutations are now inline on their method rows as
`⚠ REFUTED SCOPE` markers (5 rows: causal tracing ×2, circuit faithfulness, circuit overlap,
activation patching / projection-in-out), and the second row's "*editable*" wording is removed.
They had previously existed only in this narrative, where a reader quoting a row would never see them.

**Two statistical repairs, applied above.** (1) The FDR row said "BH or dependence-robust
alternatives" without naming one; BH is licensed only under independence or PRDS, and this
index's own nulls — spectrum-, leverage-, energy-matched over shared layers and ranks — are
neither. **Benjamini–Yekutieli** is now named, along with the repo's own `_bh_by`
implementation. (2) The file contained **zero** occurrences of TOST, equivalence testing, or
non-inferiority, while several L10/L8 rows depend on affirmatively concluding *no difference*
("inside a predeclared behavior-equivalence region"). Without TOST those reduce to
failure-to-reject — a house failure mode this index names in Part III. A TOST row is added,
pointing at the repo's existing `at_floor_tost`.

**One error was mine**, inherited from this sweep's own L2 agent and corrected in place:
OPLoRA (arXiv:2510.13003) was tagged "AAAI 2025" — an October 2025 preprint cannot have
appeared at a February 2025 conference.

Three scope clauses remain outstanding: arXiv:2512.05117 is about weight matrices broadly
(not deltas) and makes no code-length claim; OBIM is a *merging* method that substitutes a
layerwise activation-Gram proxy `H = 2XXᵀ` for the loss Hessian; arXiv:2607.20438's real title
is *Preference Tuning as Spectral Update Reorganization* and its scope is LoRA preference
tuning, not weight deltas in general.


### C2 RESULT — one inverted citation found, verified, and corrected

**38 of 38 arXiv IDs resolve; zero fabricated.** But this slice produced the audit's first
genuinely **WRONG** row, and it is the exact failure mode this program names.

**The inverted citation.** The `Gradient tail index / non-Gaussianity` row cited
arXiv:2212.02083 as "heavy-tail gradient literature". Verified at the source: Xie et al.,
*On the Overlooked Structure of Stochastic Gradients*, is a **refutation** of that literature —
"iteration-wise gradients and stochastic gradient noise caused by minibatch training usually
do **not** exhibit power-law heavy tails." Its positive claim is on a different axis entirely
(dimension-wise tails, plus power-law structure in the *covariance spectrum*).

This was not merely a bibliographic slip. The instrument as defined — kurtosis and a Hill tail
estimate over update energy — is naturally computed **across steps**, i.e. iteration-wise:
precisely the axis the cited paper closed. The index cited a refutation as if it licensed the
measurement, and pointed the measurement at the thing the refutation refuted. Corrected in
place: the positive claim now cites Şimşekli et al. (arXiv:1901.06053), 2212.02083 is labeled
as the negative control, and the row now requires the axis to be declared.

**Four estimand-precision defects, all corrected in place:**

| Row | Defect | Fix applied |
|---|---|---|
| Influence-function scalar | "upweighting/**removing**" conflates opposite signs — removal carries a factor `−1/n` | Stated as two separate quantities. A slash here silently inverts every helpful/harmful label, and the adjacent signed-mass row depends on it |
| Fisher quadratic length | EWC (arXiv:1612.00796) uses the **empirical** Fisher; Fisher-merging (arXiv:2111.09832, Eq. 1 verified verbatim) uses the **true/model-sampled** Fisher `y∼p_θ(y\|x)`. They coincide only at a perfectly-fit model — and the local-KL identity in the *next row* holds only for the true Fisher | Row now flags which-Fisher explicitly |
| NTK drift | arXiv:2111.00034 is small-init training **from scratch**, not fine-tuning | Regime transfer now declared rather than buried in a source label |
| Memorization score | arXiv:1906.05271 is theoretical; the subset **estimator** is a different, uncited paper | Feldman & Zhang arXiv:2008.03703 added |

**One structural defect: five entropy / effective-rank rows state no normalization.** None says
whether `p_i ∝ σ_i` or `p_i ∝ σ_i²`. The square changes the number by a large,
spectrum-dependent factor — enough to flip a "rank collapsed" verdict. Worse, one L8 cell lists
**stable rank** (`‖·‖_F²/‖·‖_2²`) and **effective rank** (entropy-based) as if interchangeable;
they are different estimands. The gradient-covariance row is corrected; a normalization
declaration rule belongs beside L11's existing metric-declaration rule.

**INDEX-DERIVED discipline held.** All 62 derived/generic rows in this slice were checked for
the failure of a proposed instrument dressed as an established result: **none found.** In
places the labeling is unusually careful — "repo `vhat_share`; INDEX-DERIVED *extension to
momentum*" correctly separates the implemented part from the proposed part.

*Verification limits the agent declared honestly:* EWC's Fisher variant is hedged (PNAS
returned 403; the arXiv PDF confirmed the diagonal form but not a verbatim ground-truth-label
sentence), and 15 textbook-standard rows were checked at ID+title+claim consistency rather
than by fetching the defining equation.

---

### X.C1 — Literature verification: L4 continual · L6 editing/unlearning · L7 function/representation

**Scope:** 111 rows (L4 30, L6 39, L7 42); 62 carry an explicit arXiv ID; 34 are `INDEX-DERIVED`;
46 unique IDs. **46/46 resolve at the arXiv API and 46/46 titles match** — no fabricated
identifier anywhere in the slice. 24 source-level content checks against 22 distinct papers.

**Verdict: 5 WRONG, 4 IMPRECISE — all corrected in place above.**

| # | Row | Defect | Status |
|---|---|---|---|
| 1 | `Subspace Alignment Ratio (SAR)` | Projection target was wrong — the paper projects onto the **merged** matrix's top-`k` left-singular subspace, not another task's. The row's "symmetrize after reporting both directions" is meaningless for a one-sided quantity | fixed |
| 2 | `Random-walk scaling exponent` | **Inverted citation.** OPCM proves `‖W_merged(t)−W(0)‖²_F ≤ max_i‖ΔW(i)‖²_F` — *bounded*. Its `λ(t)=√t` is the corrective scaling factor that enforces the bound, read by the index as an observed diffusive exponent. The `INDEX-DERIVED` hedge did not rescue it: the attribution asserted the negation of the source's theorem | fixed — now cited as a contrast |
| 3 | `WeightDiffQA` (7 references) | **The benchmark does not exist.** The strings "WeightDiffQA", "Weight Diff QA", "WDQA" appear nowhere in arXiv:2510.05092. The paper's artifact is **Diff Interpretation Tuning (DIT)**. The *substance* of every affected row is real (the trigger-gated hidden-behavior setting uses a 3-digit "SEP code prefix"); **only the name was fabricated** | fixed — all 7 renamed to DIT |
| 4 | `Debiased CKA / unbiased HSIC` | Ding et al. arXiv:2108.01661 contains no bias-correction discussion at all; its actual finding is that Orthogonal Procrustes is a surprisingly strong classical baseline | fixed — reattributed |
| 5 | `mKNN / neighborhood overlap` | arXiv:2601.17093's three facets are CKA/Procrustes, LMC/JSD, pruning robustness — no neighborhood metric | fixed — reattributed to Huh et al. |
| 6–9 | LLFC (missing `∃c>0`), Portability (added a fourth component KnowEdit doesn't have), NTK Frobenius distance (paper defines no such distance), Universal Weight Subspace (weight matrices ≠ centered task vectors) | IMPRECISE | all fixed |

**Cross-check finding the agent did not flag:** the LLFC correction revealed that **LLFC is indexed
twice** (§II.L7 with the constant, §II.L7-drift without it) — a same-name duplicate. Likewise
**SAR is indexed twice** with two different projection targets *and* two different reported
correlations (ρ = 0.88 in one row, ρ ≈ 0.94 in the paper). Both are registered as collisions below.

**`INDEX-DERIVED` hygiene: clean.** All 34 tagged rows carry the tag inside the Source column;
none is presented as an established result. A further ~15 rows cite only "standard convention"
with no paper — genuinely standard, making no paper-specific claim.

### X.D1 — Taxonomy red-team: the closure claim is broken, and its real defect is unfalsifiability

The agent's verdict, quoted: *"The closure claim is not defensible as stated — but its real
problem is worse than a missing class: as written, it is unfalsifiable."*

**Three gaps that break closure** (each verified at the artifact by the lead):

| Gap | What has no home in A–K | Verification |
|---|---|---|
| **G1 — inverse/decoding** | Everything recoverable *from* ΔW about its generative cause: gradient inversion (DAGER arXiv:2405.15586), weight-space networks reading a net's parameters (DWSNets arXiv:2301.12780), natural-language diff description (DIT arXiv:2510.05092). The taxonomy is forward-only — it measures properties *of* ΔW, never inverts it | **CONFIRMED.** `Full-FT lineage distance` — an instrument whose stated purpose is recovering the **model tree** (ρ=0.99 with true edges) — is filed under class **A, "magnitude"**, because mean per-layer L2 is the arithmetic it happens to use. The filing records the formula and loses the question |
| **G2 — non-additive delta objects** | OFT/BOFT/HOFT (arXiv:2505.16531) compose *multiplicatively*; DoRA (arXiv:2402.09353) decomposes magnitude-from-direction. For these `W_n − W_0` is not the natural object | **CONFIRMED.** The measurement contract's Reference-state axis offers exactly five options — `W_n`, endpoint `W_n−W_0`, local hop `W_n−W_{n−1}`, centered family delta, gauge-aligned delta. **All five are subtraction-based.** Additivity is hard-coded into the contract, not chosen in it |
| **G3 — structural / parameter-set delta** | Block expansion, MoE upcycling, depth growth — where `W_n` and `W_0` do not share a parameter set | **CONFIRMED.** The index's only two touchpoints both *refuse*: `compare_edge` returns `SHAPE_MISMATCH` and the `n_decoder_layers` firewall **RAISES** on an 18L-vs-26L diff. As the agent put it: **a guard is not an observable** |

**Three structural findings about the taxonomy itself:**

1. **J and K are not classes of observable** — they are *validation methods* (nulls/statistics, and
   gauge caveats) that apply *to* observables in A–I. Listing them alongside A–I inflates the
   apparent span of the taxonomy with two entries that cannot, in principle, be "missing an
   instrument."
2. **H is an unbounded sink.** Verified and **worse than the agent estimated**: in §II.L7,
   **42 of 42 rows** carry H; in §II.L9, 27 of 31. Repo-wide across PART II, H is the largest class
   at **186 tags** — 2.4× the median class. Any function-space consequence lands in H, so H can
   absorb an unlimited number of genuinely different questions without ever appearing short.
3. **Class names are broad; class definitions are narrow.** The closure audit was run against the
   *names*. Anything can be argued into a broad name, so the audit could not have failed.

> This is precisely the house failure mode named in `CLAUDE.md` commitment 1: **an elegant
> unification that is elegant because it cannot fail.** The index proposed the taxonomy, audited
> it against itself, and passed. Recording that here rather than repairing it quietly.

**Repair — partially applied.** The distinction that matters:

- **The missing *tools* are now indexed.** Before this audit, DAGER, DWSNets, NFN, Neural Graphs,
  OFT/BOFT/HOFT, block expansion, and sparse upcycling appeared **nowhere in the index** — the
  taxonomy had no class for them, so the sweep had no reason to look for them. They are now
  **§II.L16**, with classes L/M/N assigned and all 8 arXiv IDs verified at insertion (a 9th
  candidate was probed and discarded as an unrelated paper). This closes the gap against the user's
  actual request — *every tool, with its source*.
- **The spine change is NOT applied**, because it is a structural decision, not a missing fact:
  formally adding **L**/**M**/**N** to the taxonomy, adding a sixth non-additive Reference-state row
  to the measurement contract, splitting **K** into K-caveat/K-signal, and adding an **Object axis**
  for the non-weight adaptation surface. Flagged for the user rather than executed unilaterally.

Until the spine change lands, the honest status line is **TAXONOMY-BROKEN**, not
TAXONOMY-COMPLETE — set at the head of this document.

**Ten attacks that FAILED** — recorded because a red-team that only reports hits is not a red-team:
DAG coverage, optimizer state, expensive counterfactuals, multilinear/tensor rank, data-order and
seed effects, phase transitions, adversarial deltas, set-valued observables, quantization, and
normalization statistics were each proposed as missing and each found a legitimate home.

### X.D2 — Dedup and collision audit: the headline instrument count is inflated 35–50%

Scope: PART I, 175 rows, 289 backticked identifiers, 260 resolving to a top-level `def`. Every
finding read at `file:LINE`.

**Corrected count.** The index's **"~1,900 distinct measurement instruments"** was produced by
summing per-slice sweeper reports over a disjoint partition of 1,832 files — which counts an
instrument **once per file it appears in**. It is a count of *implementations*, not of instruments.

| Channel | Measurement | Effect |
|---|---|---|
| Same name, multiple implementations | PART I: 300 defs / 260 names = **1.15×** (floor). Repo-wide non-test science `.py`: 6,775 defs / 4,771 unique names = **1.42×** (ceiling) | ~1,900 → 1,650…1,340 |
| Aliasing (different names, one estimand) | Exhaustive source verification: ~45 PART I names collapse to ~15 estimands (**3:1**) in the geometry/null/estimator families; ~1.1:1 elsewhere | → **1,215…987** |

> **Corrected: ≈1,000–1,250 genuinely distinct repo instruments. Point estimate ~1,150.**
> Excluding the ~113 `adjudicate_*` / `*_verdict` decision rules (not measurement instruments)
> moves it to **~900–1,150**. The residual error points **down**, not up: every family opened
> proved more duplicated than recorded (5 Haar generators → ≥12; 4 `subspace_overlap` sites → 6;
> 2 participation-ratio estimands → ≥4). The `R_md_part_1` gap does **not** offset this — missing
> instruments land mostly in PART III (retired), a different population from the inflated one.

**Twelve NEW name collisions**, none among the ten already registered. Ranked by consequence:

| Rank | Name | The two meanings | Consequence |
|---|---|---|---|
| **1** | `range_guard` | `lacuna_core.py:429` returns `{saturated, collapsed}` — **True = measurement unusable**. `specter_core.py:529` returns `response ≥ mult×floor` — **True = signal is good** | **Polarity-inverted.** A gate audit treating `range_guard == True` as one thing flips the meaning of every LACUNA or SPECTER row it touches. *Verified at both sources by the lead.* |
| **2** | `write_fraction` vs `energy_fraction` | `endow_writefrac.py:19` returns the **amplitude** ratio `‖ΔW·U‖_F/‖ΔW‖_F`; `comwrite_core.py:116` returns its **square** | The index gives both one definition and one chance floor (`k/d`). The amplitude ratio's floor is `√(k/d)`. **Every ENDOW-J "×-above-chance" number is wrong by a square root.** *Verified: comwrite's own docstring states the squaring relationship.* |
| 3 | `energy_fraction` | (a) weight-side **scalar**; (b) activation-side **per-token vector**, length T | The weight/activation conflation the two-step repricing protocol exists to prevent |
| 4 | `svd_fp64` | `w13_decomp.py:28` returns `(U,s,Vh)`; `w15_carrier.py:66` returns `(U,s,V=Vhᵀ)` | Silently transposes the right subspace; on square matrices it fails silently |
| 5 | `recipe_class` | (a) **measured** from ΔW's spectrum; (b) **declared** from `model_id` + hub tags | DARWIN W0-10 predicts recipe class from spectral signatures — if labels come from (a), the test is circular |
| 6 | `accumulate_sigma` | (a) mean-centered, n-normalized (the *frozen* A2 convention); (b) raw uncentered `Σxxᵀ` | Uncentered top eigendirection ≈ the mean direction — the exact confound the frozen convention exists to avoid |
| 7 | `adjudicate_rx` | ATLAS geometric closure vs HANDLE cross-model replication — disjoint verdict vocabularies. The whole R-code namespace (`rb1`,`rc`,`rt`,`rn`,`rm`,`rw`) is program-local and reused | A cross-program verdict table keyed on R-code compares unlike rules |
| 8 | `split_half_stability` | (a) Jaccard ∈[0,1], floor >0; (b) median **ARI** ∈[−1,1], floor 0 | A "stability ≥ x" gate ported between programs is applied to an incomparable scale |
| 9 | `bootstrap_ci` | (a) 1-D bootstrap of a location statistic; (b) **paired** bootstrap of Spearman ρ | Mixes an effect-size CI with a correlation CI; (b) also `continue`s past degenerate resamples, so its CI is conditioned on non-degeneracy |
| 10 | `retained_fraction` | (a) signed, deliberately unclipped weight-space projection; (b) behavioral floor-corrected gain | (a) may exceed 1 or go negative by design; pooling is meaningless |
| 11 | `jaccard` | Both-empty → `1.0` (`delta_crosscoder.py:208`) / `nan` (`darwin_w0.py:70`) / **assert** (`grain_bsf.py:436`) | A degenerate cell reports **perfect agreement** — a cannot-fail statistic, invisible in a banked scalar |
| 12 | `paired_bootstrap` | `mendel_critic.py:70` takes a **single 1-D vector** — unpaired | The name asserts a pairing the math does not do |

**Corrections to three already-registered entries:**

- **`subspace_overlap` has 6 definitions and 3 normalizations, not 4 and 2.** Missing from the
  registry: `gauge_rmt.py:231` and its wrapper `comwrite_core.py:200`. **`tessera_core.py:91` is
  filed under the wrong normalization** (it is `÷min(k_U,k_V)`, belonging with `w8:63`, not with
  `savb`/`tenant`). `tenant_core.py:57` is a third convention — `‖BᵀA‖²_F/k_A`, normalized by the
  **first argument's** rank, asymmetric, no shape assert. Two further hazards: `savb` takes
  **row-major** `(k,d)` bases while five others take column-major `(d,k)` — mixing them divides by
  `d` instead of `k` **with no error raised**; and `comwrite_core.py:202`'s docstring claim to be
  "the ONE in-repo /k-normalised implementation" is **false**.
- **Haar generators: 5 registered, ≥12 actual** (10 frame generators + 2 rotation generators).
- **`participation_ratio`: 2 registered estimands, ≥4 reaching artifacts** — σ-PR, energy-PR,
  leverage-PR, λ-PR, operator-PR. PART VI already says σ-PR and energy-PR are different quantities;
  **both reach JSON under the same key `participation_ratio`.**

> **Single highest-leverage fix, and it is cheap:** every "overlap vs chance" number in the program
> is read against a `k/d` floor that is correct for only one of the three live `subspace_overlap`
> normalizations.

**Verified NOT duplicates** (correctly kept apart): `srank_random_band` vs `stable_rank_haar_band`
(different nulls); `reader_gain` vs `bank_energy_fraction` (different denominators);
`consensus_from_snapshots` vs `consensus_gram` (trajectory vs family input); `overlap_at_rank` /
`principal_survival` (compositions, not re-implementations).

### X.B1 — The anti-miss net, pulled: the index is ~47% complete, and the partition was never a partition

This was the decisive completeness test. It is the most damaging result in the audit, and the
damage is to the index's own claims, not to an agent's.

**The measurement.** All 1,371 measurement stems clustered into **53 families**, exhaustively
(1,371/1,371 land in exactly one family).

| Verdict | Families | Stems |
|---|---|---|
| MAPPED — an indexed PART I instrument computes it | **22** | 446 |
| NON-MEASUREMENT — axis / provenance / config / cost / gate bookkeeping | 6 | 653 |
| **UNEXPLAINED — no indexed instrument accounts for it** | **25** | 272 |

> **Of the 47 measurement families, 22 map and 25 do not — 47% complete at family level**
> (62% by stem). And that is an **upper** bound, for two reasons below.

**Defect 1 — the partition was never a partition. (Verified by the lead; this is the index's own
error.)** `ALL_PY.txt` enumerates 1,408 files; the `R_*` slices are mutually disjoint but their
union is **1,115**. **293 files (20.8%) were assigned to no slice at all:**

| Unassigned | Count |
|---|---|
| `infra/vast/parallax/` | **187** (of 257; `R_vast.txt` enumerates only 49) |
| `infra/*.py` (incl. `infra/modal_pg_w3.py`) | 40 |
| `infra/vast/` | 22 |
| `infra/experiments_tier1/` | 17 |
| `infra/vast/cells/`, `infra/aws_parallax/` | 10 each |

Disjointness was verified and exhaustiveness was assumed. Corrected at Method §2 and in
`tool_index_raw/README.md`.

**Defect 2 — the net itself leaks.** `key_stems_measure.txt` is lossy: **646 measurement-like raw
keys have no stem representation at all**, including `linear_cka_after_vs_before`, `procrustes`,
`centroid_separation`, `emergent_fraction`, `lost_fraction`, `chance_image_fraction`. Pulling only
the stems file could not have caught these — the anti-miss net has holes in the exact places where
the misses are.

**Defect 3 — extraction inside *swept* files was lossy.** Being in a slice did not mean being read.
Verified def-counts vs index citations:

| File | Top-level defs | Index citations |
|---|---|---|
| `infra/pg/specter_core.py` | **41** | 5 |
| `infra/pg/w15_carrier.py` | **25** | 3 |
| `infra/pg/decoder_alignment.py` | 18 | **0** |
| `infra/pg/delta_crosscoder.py` | 13 | 1 |
| `infra/pg/recovery_transforms.py` | 13 | **0** |
| `infra/aws_pg/jobs/sink_order.py` | 12 | **0** |
| `infra/pg/mendel_bures.py` | 7 | **0** |

`mendel_bures.py` sits in `R_pg_part_3` — the one slice whose full report is kept as the worked
example of good output — and still produced zero rows.

**Defect 4 — three name collisions the collision audit was built to catch and missed.** Each is a
case where the sweeper matched the word and moved on:

| Word | Index's object | The repo's other object |
|---|---|---|
| **sink** | *weight*-space `hop_sink_address`, emergent consensus sink | ***attention*** BOS sink mass + dose-response clamp (`sink_order.py:63-97`) |
| **swap** | *optimizer* swap; K↔V convention probe | ***component*** swap — decoder/vision reset to pre-VLM base, the PG2 primary contrast (`contrast_a1.py:82…502`, 114 banked keys) |
| **drift** | NTM-era `per_module_weight_norms` drift-**vs-init** | ***within-model*** drift band — the internal noise floor a cross-model contrast must clear (`mendel_mn11_flowfield.py:65…195`) |

**~30 missed instruments**, each verified at `file:LINE` by the agent. The largest clusters:

- **Curvature triangle** — categorical-Fisher Rayleigh, VJP inner product, and direct symmetric-KL
  second difference, three independent estimators of the same local curvature
  (`scalar_operator.py:12,18,22`), plus the **approximation-fidelity gate registry** that checks
  they agree (`scalar_operator_audit.py:40…126`).
- **SPECTER GGN/Fisher core** — streaming output-Fisher product, GGN quadratic form and matvec,
  Hessian-VP, deterministic Lanczos, K-FAC stiffness `Q(ΔW)=tr(ΔWΣ_yΔWᵀF̂_z)`, held-out Rayleigh
  stability (`specter_core.py:55…765`).
- **Representation battery** — linear + RBF CKA, TwoNN intrinsic dimension, **train/test-firewalled
  Procrustes aligned-cosine lift** (rotation fit on a train half, scored on a held-out half),
  mutual-kNN with a gallery-size curve, modality centroid separation
  (`decoder_alignment.py:111…396`).
- **Delta-crosscoder** — shared/emergent/lost latent classification with a shuffled-pairing null and
  seed survival (`delta_crosscoder.py:104…367`); SAE faithfulness gates (`plenum_sae.py:228…276`).
- **Forgetting/recovery** — 18 frozen prompt transforms separating *deleted* from *inaccessible
  under this prompt* (`recovery_transforms.py`), `θ_forget` swap-back estimator (`swap_back.py`),
  W15 install-vs-forget saliency, forgetting-locus q/k surgery.
- **Instrument-validity fixes invisible to a name-based sweep** — **tie-corrected Spearman**
  (`p2_verdict.py:52`, written because naive tie-breaking *inflates* |ρ| at a monotonicity gate;
  duplicated verbatim at `w8_figures_extra.py:126`), **sign-flip MDE / power calibration**
  (`behavioral_common.py:134…191` — the index names `power_gate` but carries no MDE estimator),
  **signed-vs-magnitude Spearman split with a positive-control reproduction precondition**,
  **law-vs-simulation mutant resolution gate** (`mendel_mn16_vseed.py`).
- **Structurally invisible to any file-partition sweep:** the CARRY Arm-L **citation verbatim
  adjudicator** — full-text fetch, normalized-substring quote check with a declared normalization
  allowance, and an adversarial vote against source context for overreach and sign errors. It has
  **no `.py` file**; it exists only in artifacts (`.../arm_l/identity_S*.json`). A sweep that
  partitions *files* cannot see it. Noted because this index's own Method section performs an
  ad-hoc version of exactly this check.

> **The sharpest single item, and it is entirely self-inflicted:** PART IV listed Linear CKA,
> Fisher-weighted delta geometry, JVP/VJP kernel drift, the approximation-fidelity registry, Bures
> geometry, per-example KL function drift, and relearning/recovery curves as **unimplemented P0/P1
> gaps** — and this repo has implemented **and banked results for every one of them**. Corrected at
> the head of PART IV.

### X.B2 — PARALLAX re-read: ~75 files were misclassified, and one manifest declares a ladder it never verifies

The sweep classified 209 PARALLAX files as "pure infrastructure" **by grep**, not by reading.
Re-reading them overturns that for **~75 files** across the source and test trees. The instruments
recovered — the AST freeze, the source-text blinding asserts, the cross-Gemma allow-list, the
three-valued science-release classifier, and the label-length confound retraction — all stand as
reported and are artifact-verified.

**The agent corrected its own sub-reader's severity in both directions**, which is the behavior this
audit was built to get. Recorded in full:

- **Revised DOWN.** A bare relative path at `tests/test_audit_pi0_text_discovery_manifest.py:144`
  was reported as a test that "can silently not-run." That is wrong: `read_text()` on a missing
  relative path raises `FileNotFoundError`, so it **fails loudly** from any wrong CWD rather than
  passing vacuously. (Confirmed: no `conftest.py` exists in the repo and `pyproject.toml` pins
  neither `rootdir` nor `pythonpath`, so the inconsistency with its two properly-anchored siblings
  is real — but it is a style defect, not a silent-pass.)
- **Revised UP, then narrowed to something sharper.** `ephemeral_interface_control_job.py:503`
  hard-codes `"checkpoint_count": 18` as a **literal**, so the test's headline assertion compares a
  constant to itself. But `_artifact_rows:477` enforces `len(rows) != 20 → raise`, and since `rows`
  is seeded with exactly two non-checkpoint entries, `len(rows)==20 ⟺ exactly 18 checkpoints` — the
  manifest **cannot lie about the total**.

**The surviving defect lands precisely on this index's question, so it is promoted to a research
item.** Only the *cardinality* is verified; the *structure* is not. The manifest publishes
`codebooks: EXPECTED_CODEBOOKS` and `checkpoint_steps_per_codebook: EXPECTED_SNAPSHOTS` as
hard-coded literals (`:504-505`), while nothing checks that `codebook_id ∈ EXPECTED_CODEBOOKS`,
that each cell has exactly 6 snapshots, or that the step set equals `EXPECTED_SNAPSHOTS`.

> A run producing 18 checkpoints in **any other partition** — 1×18, 2×9, or 3×6 on the wrong ladder
> `(0,1,2,4,8,32)` — would be published with a manifest **asserting the correct ladder it did not
> run**. Line `:466` pins each checkpoint to `output_dir/codebook_id/step-NNNNNN.pt` matching its
> *own declared* step, so a self-consistent wrong ladder passes that check too.

This index exists to ask what can be measured about a checkpoint **sequence**. A manifest that
asserts the sequence structure while checking only its sum is exactly where that claim goes wrong
unnoticed. It is a gap to close, not a design disagreement — **two sibling paths already do it
correctly**, verified at source by the lead:

| Path | Behavior |
|---|---|
| `ephemeral_pilot_job.py:482` | **Enforces the ladder** — `if [int(row["step"]) for row in snapshots] != EXPECTED_SNAPSHOTS: raise` |
| `pg1_native_artifacts.py:142` | **Computes rather than declares** — `checkpoint_count += row["kind"] == "checkpoint_snapshot"`, plus a closed-world `observed != expected` set comparison |
| `ephemeral_interface_control_job.py` | **Neither** — declares the ladder, verifies only the sum |

*Fix (two lines, in the source not the test): assert the codebook set and the per-cell step ladder
in `_artifact_rows`, and compute `checkpoint_count` instead of writing `18`. The test should then
plant a wrong ladder and require the refusal.*

### X.A1 — The 122 never-swept research documents: 122/122 covered

The known gap from the original sweep, now closed. This slice was research *prose*, not code, and it
contributes three things the code sweep structurally could not see. Sampled claims verified at the
artifact by the lead (`CURIOSITY.md` §2.7 "Six-plus" unfailable nulls; `MAP.md`
`dynamics/film/onset` and `dynamics/relearn/curve` both `rule_selected_out`; ERLANGEN's
invariance-typing yielding no usable instrument).

#### 1. A STATUS AXIS the index does not have

Every instrument in PART I is listed as though it exists. The research record distinguishes three
states, and the difference is load-bearing:

| Status | Meaning | Example |
|---|---|---|
| **IMPLEMENTED** | Built, run, banked to an artifact | in-core gradient-vs-displacement ratio (ERLANGEN 3) |
| **PROPOSED-ONLY** | Specified in a spec/plan, **never built** | route-before-spread trajectory battery; operator drift; recovery surface; Q–Σ–G triangle; function-ranked `r` (the *pre-registered PRIMARY* reuse basis — **never run**) |
| **RETIRED / killed** | Built, then refuted by its own control | lag-1 persistence index; pooled q/k ratio; fingerprint clustering; nominal-λ dose |

> **This is a real defect in PART I.** A reader cannot currently tell a banked instrument from a
> specification that was written and abandoned. Several PROPOSED-ONLY items are *pre-registered
> primaries* that were never executed — including the function-ranked reuse basis, whose
> energy-ranked substitute is what actually ran everywhere.

#### 2. ~100 NAMED CONFOUNDS AND FAILURE MODES — a tool class in its own right

These are instrument-validity tools: each is a way a measurement of ΔW silently produces a number
that means something other than what it appears to mean. The index has a thin version of this; the
research record has ~100, each tied to the program that got burned. The structural families:

| Family | Representative members |
|---|---|
| **Nulls that cannot fail** (the house defect, "six-plus") | Energy-matched random subspace **saturates** for low-rank high-energy objects; chordal Grassmann diameter **saturates at √k**; within-shell null saturates as rank → shell; MQA makes half the matrices an **exact numerical kernel** where the below-null gate cannot fail; a monotonicity criterion satisfied by *every* control; a two-statistic agreement rule coded in the wrong direction |
| **Floors without ceilings** | "A null that annihilated the model *reproduced the collapse*" — one-sided thresholds are eventually satisfied by an instrument that has stopped measuring |
| **Dose ≠ delivered dose** | Nominal λ delivers very different *realized* motion per subspace; a projected gradient is **not** a projected update (AdamW's elementwise preconditioner carries a subspace-seeded adapter off-span) |
| **Object conflation** | The **two-`f_perp` trap** (raw-ΔW out-of-span vs install-gradient out-of-span — coincidentally close, produced a false headline); *attention* sink vs *weight* sink; horizon mismatch inverting a verdict |
| **Denominator pathologies** | Ratio with a tiny denominator is not an effect size; Cauchy–Schwarz is a **same-sample** statement, so cross-pass normalization makes a bounded ratio explode; zero-centered RMSNorm makes rel-Frobenius divide by ≈0 |
| **Degenerate/unreachable rules** | A rule that cannot reach its own significance threshold (3 terciles → min attainable p above the bar); a branch whose enabling measurement is never taken; exact-zero permutation p-values voiding a BH family without the `(c+1)/(n+1)` convention |
| **Control-validity** | A failed positive control yields **VOID, never evidence for the null**; a range guard must use a **construction-matched** noise floor; a task-cluster control with 23 of 24 units in one class adjudicates nothing |
| **Provenance/process** | `green` written before the job's last statement (15 jobs wrote a complete `green: True` alongside a nonzero exit); re-deriving a power gate from live data un-pins it; pre-freeze auditing must read the parent's **artifacts, not its prose** |

> Two standing laws worth lifting verbatim: **"Readiness is not a result"** and **"never reinterpret
> a frozen decision rule after unblinding — disclose the deviation and bind on the frozen rule."**

#### 3. SEQUENCE-NATIVE instruments — the ones that answer this index's actual question

**This is the most directly relevant finding in the entire audit.** The index's question is what we
can measure as a model is fine-tuned **1 → n** times, yet almost every instrument in PART I is
defined on a *pair* `(W_0, W_n)`. The research record contains a distinct class defined only on a
**sequence** — with no pairwise version:

| Instrument | Why it is sequence-native | Status |
|---|---|---|
| `ρ_L / ρ_R / ρ_J` and signed `a` of **ΔW₂ in ΔW₁'s basis** | A three-checkpoint statistic: does hop 2 write into directions hop 1 built | IMPLEMENTED |
| Signed **extend / overwrite-undo / disjoint / partial** trichotomy | The verdict object of a two-hop trajectory; the signed discriminator separates reinforcement from reversal | IMPLEMENTED |
| Retention ladder `S_text` across base → install → policy → policy′ | Four checkpoints, and the registered headline was the **ordering**, not any single point | IMPLEMENTED |
| `savings(c)` drop tests T4/T5/T6 | Differences of a relearnability statistic between adjacent vs endpoint chain members | IMPLEMENTED |
| Cross-hop overlap (install~hop2, install~hop3, hop2~hop3) vs an unrelated-FT band | Pairwise overlaps among *all* hop writes of one chain | IMPLEMENTED (reading unsupported) |
| Roster extension `core26` | Does the invariant core survive when later hops **join** the family that defined it | IMPLEMENTED |
| Horizon-matched realized-motion statistic | Value depends on where in the sequence you stop — a mismatch **inverted a verdict** | IMPLEMENTED |
| Frozen-second-moment release ratio | Splits one run at a snapshot: is a suppression established early and static, or continuously maintained | IMPLEMENTED |
| Collateral-damage power law in realized motion | Fits damage against cumulative motion across a dose ladder of **runs** | IMPLEMENTED |
| Action-expert field divergence `D_rel` + within-model drift null | Convergence of two co-trained variants across the training sequence | IMPLEMENTED |
| Lag-1 persistence / take-revert index | Step-to-step correlation of update direction within a run | **RETIRED** — killed by its matched-random contrast (persistence is optimizer-process-global, not subspace-specific) |
| **Route-before-spread battery** — gradient/update fraction by subspace, **subspace velocity** (principal-angle change per step), cumulative-update rank, **emergence time**, change-point detection on log-spaced snapshots | The explicit design for measuring the **ordering of events** along a run: *"the ordering, not only the correlation, is the estimand"* | **PROPOSED-ONLY** |
| **Operator drift** at {base, first-clear-gain, half-gain, final} | Separates learning *through* a fixed terrain from learning that **reshapes** it | **PROPOSED-ONLY** |
| **Recovery surface** over (data × rank × steps) with right-censoring | Access price as a surface across a relearning trajectory, not an endpoint | **PROPOSED-ONLY** |
| Two-parent genealogy certificate with per-edge provenance strength (`exact-init-proven` / `coordinate-compatible` / `init-family-only`) | Types every **edge** of the lineage graph before any delta is called a training update | IMPLEMENTED |
| Law scoreboard (rows = laws, columns = each stage of each lineage) | The sequence-native **reporting** object: where along each chain a law replicates, scales, lands elsewhere, or voids | PROPOSED (framework) |
| `dynamics/film/onset`, `dynamics/relearn/curve` | Onset/relearnability across a checkpoint battery from one training run | **`rule_selected_out`** in `MAP.md` — verified |

> **The finding:** the three richest sequence instruments — route-before-spread, operator drift, and
> the recovery surface — are **PROPOSED-ONLY and were never built**, and the map's two dynamics
> cells are `rule_selected_out`. The index's own question is the least-instrumented part of the
> program. That is the gap worth acting on, and it was invisible to a code sweep because the
> instruments exist only as prose.
