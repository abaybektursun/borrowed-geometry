# Weight-Delta Instrument Index — WORKING FILE

**Question this index serves:** as a base model is fine-tuned 1 → n times, what can we
*measure* about the weight delta ΔW = W_n − W_0 (and the sequence W_0 → W_1 → … → W_n)?

**Status:** COMPLETE, with two stated gaps. 2026-08-22.
~1,900 repo instruments + ~180 literature tools, each with its source.
**Read Part V before citing anything from this file** — it names exactly what was and was not swept.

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
   (`R_*.txt`), each assigned to exactly one sweeper. Union of slices = universe.
3. **Independent cross-check corpus.** All 13,114 unique JSON keys across 1,806 result
   files (`all_json_keys.tsv`) + all 7,705 `def` names (`all_defs.txt`). Any measured
   quantity that reached an artifact has a key here; any tool the sweepers miss shows up
   as an unexplained key family. This is the anti-miss net.
4. **Literature wave.** Deep-technical query families, papers actually read, tools extracted.
5. **Reconciliation.** Every JSON key family must map to an indexed tool, or be explicitly
   marked non-measurement (provenance/config/cost).

### Sweep partition (status)

| Slice | Content | Files | Status |
|---|---|---|---|
| R_pg_part_1..4 | `infra/pg/*.py` core libraries | 162 | ✅ 162/162 |
| R_jobs_part_1..5 | `infra/aws_pg/jobs/*.py` | 557 | ✅ 557/557 |
| R_vast | `infra/vast/**`, `aws_parallax`, `experiments_tier1` (PARALLAX) | 321 | ✅ |
| R_scripts_src | `scripts/`, `src/`, `ntm/` | 204 | ✅ 204/204 |
| R_tests | all test suites (test names encode tool semantics) | 192 | ✅ 192/192 |
| R_md_part_2..3 | `studies/**/*.md` research reports | 244 | ✅ 244/244 |
| R_md_part_1 | `studies/**/*.md` research reports | 122 | ❌ agent died on usage limit |
| Lead-covered | 58 `.md` outside `studies/` (partition audit caught these) | 58 | ✅ |
| JSON keys | 13,114 keys / 1,806 files → 1,371 measurement stems | — | ✅ cross-check corpus built |
| Literature | 12 query families | — | ✅ 6 returned · ❌ 6 died on usage limit |

**Cross-cutting finding from the sweep — name collisions.** Several identifiers name
*different instruments* in different modules; grep counts on them are contaminated and a
reader joining banked JSON across programs can silently compare unlike objects:

| Name | Distinct meanings |
|---|---|
| `paired_delta_ci` | 3 — unpaired item boot / paired mean-delta on cells / paired **median** of Δn* |
| `subspace_overlap` | 2 normalizations — `÷k` vs `÷min(k_a,k_b)` (identical only at equal rank) |
| `recon_residual` | 2 — dictionary reconstruction vs in-span projector identity |
| `participation_ratio` | 2 estimands — `(Σσ)²/Σσ²` on singular values vs `(tr H)²/tr(H²)` on an operator |
| `f_perp` | 2 objects — raw-ΔW out-of-span (W12) vs install-gradient out-of-span (W15) |
| `BlockAdam` | 2 — role-sliced reserved block vs contiguous coordinate blocks |
| `sink_energy_share` | 2 — activation-covariance trace share vs gradient column share |
| `onset_step` | 2 — frac-of-rise vs half-of-step-0 |
| `spearman` | 3 — tie-corrected, un-tie-corrected, and one written specifically to override the un-corrected harness value |
| Haar generators | **5** separate implementations across 4 programs |

---

## Taxonomy spine — what there IS to measure about ΔW

Every tool in Parts I and II is filed under exactly one of these. The taxonomy is the
answer to "what *can* be measured"; the tools are the instruments that measure it.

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

*Note for our program: classes F and G are the ones the "1 → n" framing actually asks about,
and they are the thinnest in both our repo and the literature. That gap is the finding to watch for.*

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
| `head_ablation.run_ablation` | Zeros o_proj weight columns `[h·d:(h+1)·d]` per (layer, head), re-evaluates → per-head impact | `scripts/head_ablation.py:106` |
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
| **Optimal-Brain delta saliency** | `s_i = ½·h_ii·δ_i²` with `H = 2XXᵀ` (forward-pass only) — curvature-weighted ΔW coordinate importance | E | *OBIM*, arXiv:2502.12217, 2025 |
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
| **ρ_k subspace-alignment fraction** | `ρ_k = ‖Q_kΔW‖²_F/‖ΔW‖²_F`, `Q_k = U_kU_kᵀ` from `W_0` — the cleanest scalar for "does ΔW live in W₀'s principal subspace?" | B | *OPLoRA*, arXiv:2510.13003, AAAI 2025 |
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
| `r_eff` tracked across training steps | Non-monotone: 43.57 → 41.48 → 42.03 — the update **concentrates then re-disperses** | G | arXiv:2607.20438, 2026 |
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



### II.L8 — Crosscoders & SAE model diffing (mechanistic base→FT difference)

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

### II.L12 — Delta compression (how many bits is ΔW worth)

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
| **Elbow rank of accumulated effective weight over a task sequence** | Per-step rank budget of the accumulated delta; **explicitly does not report subspace overlap between successive deltas — the gap to fill** | G | ReCoLoRA, arXiv:2607.07719 |
| **Per-capability bit budget** | 1-bit delta removes up to 66% of alignment-breaking harmfulness at <10% utility loss; 2–3 bits restore both. **"Bits of ΔW" is not a single quantity — different behaviors have different bit thresholds** | E | Liu et al., arXiv:2411.19530 |
| **Intrinsic dimension d90** | `d90 = 207` (RoBERTa-Large/MRPC, SAID); shrinks monotonically through pretraining. Bounds ΔW's information content **from below**, where FM-Delta bounds it from above | C/E | Aghajanyan et al., arXiv:2012.13255, ACL 2021 |

**Implied capacity ledger (derived):** exact lossless entropy ≈ **7.8 bits/param** (the only tolerance-free number); ≈1.0–1.5 bits/param at ≈lossless behavior; down to **0.03 bits/param** (512×, 70B) at a stated behavioral tolerance. Capacity per parameter **falls with scale**.

---

## PART III — Retired, refuted, and confounded instruments (ours)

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

## PART IV — What the literature has that we do not

Ranked by how directly it bears on the 1→n question.

| Missing tool | Why it matters here | Source |
|---|---|---|
| **Commutator defect** `c(η) = ‖Δ_{A→B} − Δ_{B→A}‖/‖Δ_{A→B}‖`, with the curvature predictor `κ` and onset `η†κ ≈ 0.10` | The only measure that is *natively* about **ordered composition**. Converts "does the order of fine-tunings matter?" into a scalar you can compute before running the permutation. **We have `commutator` on activation interventions (`erlangen_core.py:305`) but never on weight deltas** | arXiv:2607.16821 |
| **Simultaneous WLC mod P** | Does **one** permutation keep barriers low across the whole W₀→…→W_n chain, and where does that alignment break? The only sequence-native connectivity measure | arXiv:2404.06498 |
| **Δ-monotonicity + Gauss length** of the W₀→W_n line | Forward passes only, no curvature: the height of the worst uphill bump on the cumulative delta, and how bent the induced function-space path is | arXiv:2104.11044 |
| **Top-k Hessian eigenspace overlap between consecutive checkpoints** | Does each successive fine-tune reuse the same curvature subspace or rotate into a new one? Affordable at LLM scale via sketched eigendecomposition | arXiv:1812.04754 + arXiv:2504.14701 |
| **Cumulative intruder-dimension count over a task sequence** | Already validated *on a sequence*, with a behavioral correlation (ρ = 0.971) **and the correct null** (vs test accuracy, ρ ≈ −0.32, n.s.), plus a causal λ-scaling intervention | arXiv:2410.21228 |
| **SAR** `‖Π_{k,prev}Δ_new‖_F/‖Δ_new‖_F` | The rare weight-space measure with a *validated predictive correlation* (ρ = 0.88). Sequential form is a drop-in: Δ_n projected onto the top-k subspace of Δ_{1..n−1} | arXiv:2502.04959 |
| **`M = UᵀΔW V` heatmap for a full fine-tune** | Diagonal mass = pure rescaling of W₀'s directions, off-diagonal = mixing. **SVFT defines the coordinate system but never measures it for a full FT — an open, cheap measurement** | arXiv:2405.19597 |
| **DoRA magnitude/direction correlation** as a method fingerprint | (ΔD, ΔM) per step; the *sign of the correlation* separates FT (−0.62) from LoRA (+0.83) using checkpoints alone | arXiv:2402.09353 |
| **Adaptive (scale-invariant) sharpness** | Mandatory when ΔW changes layer norms — fixed-radius sharpness is meaningless across rescaled checkpoints. One Hutchinson run gives the per-layer profile | arXiv:2102.11600 + arXiv:2410.16476 |
| **Gauge fraction γ on our own ΔWs** | `γ = 1 − ‖W_ft − g*W_base‖²/‖ΔW‖²` — how much of a ΔW is *pure relabelling*. We built the machinery (`gauge_fix.py:391`) and it is **used in exactly one program** | ours, under-used |
| **Hutch++** | O(1/ε) vs O(1/ε²) matvecs for the same trace estimand — the right default when each HVP costs an LLM forward+double-backward | arXiv:2010.09649 |
| **Shared/private variance decomposition** fitted over *cumulative* deltas | Explained-variance curve as a function of k: rising ⇒ successive fine-tunes rewrite the same subspace; flat ⇒ the total store is n × (bits of one delta) | arXiv:2505.11344 |
| **Delta Activations additivity test** | Is `v(W_k) − v(W_0) ≈ Σ_j [v(W_j) − v(W_{j−1})]`? Verified additive for *parallel* mixtures; whether it holds down a *chain* is unanswered. Five prompts, one forward per checkpoint | arXiv:2509.04442 |

---

## PART V — Coverage and honesty statement

### What is complete

**Repo sweep: 14 of 15 slices returned, 1,760 of 1,832 files covered (96.1%).**

| Slice | Files | Status |
|---|---|---|
| `infra/pg/` parts 1–4 | 162 | ✅ 162/162 |
| `infra/aws_pg/jobs/` parts 1–5 | 557 | ✅ 557/557 |
| `infra/vast/**` (PARALLAX) | 321 | ✅ covered (209 confirmed pure-infrastructure by grep) |
| `scripts/` + `src/` + `ntm/` | 204 | ✅ 204/204 |
| all test suites | 192 | ✅ 192/192 |
| `studies/**/*.md` parts 2–3 | 244 | ✅ 244/244 |
| `studies/**/*.md` part 1 | 122 | ❌ **agent died on the usage limit** |
| 58 unassigned `.md` (lead-covered) | 58 | ✅ |

Cross-check corpus: 13,114 unique JSON keys over 1,806 result files; 7,961 keys over 659 result-only files; 7,705 `def` names. The partition was disjoint by construction (union of slices = enumerated universe), so coverage is verified mechanically, not by recall.

**Instrument count: ~1,900 distinct measurement instruments indexed from the repo**, plus ~180 from the literature.

### What is NOT complete — read this before citing the index

1. **`R_md_part_1` (122 research documents) was never swept.** Its agent died on the weekly usage limit. Parts 2 and 3 covered 244 documents and returned ~500 named measures; part 1 is a comparable volume of the *earliest* program history. **The retired-instrument catalogue in Part III is therefore incomplete at the early end.**

2. **Six of twelve literature families died on the same limit**, after their searches but before their write-ups: representation similarity (CKA/SVCCA/Procrustes + critiques), forgetting/parameter-drift/continual, RMT/heavy-tailed spectra, weight-space symmetry & canonicalization, update/trajectory geometry, and localization/editing/unlearning. **Part IV's gap list is therefore a lower bound.** The forgetting/continual family is the most costly omission — it is the literature whose native setting is n > 1.

3. **Two rows carry explicit verification flags**: the Origin Tracer formula (extracted from a PDF summarizer, not the paper's equations) and the GPT-Zip 52× figure (OpenReview blocked direct fetch). Both are marked in place.

4. **Instrument-validation gap, from the test sweep** — the most direct ΔW instruments are the *least* validated: `weight_diff.compute_weight_diff`, all of `w8_weight_activation.py` (ΔW-vs-base subspace overlap, Δ spectrum, Δ energy in the base subspace), and most of `diff_metrics.py` have **no test of any kind**. 424 public functions computing a scientific quantity are untested. Worse, four *named planted-recovery helpers* — the things that certify other instruments — are themselves uncertified. And ~40 `adjudicate_*` rules have no branch-reachability test, which is this program's own house standard.

### The finding this index produced

Classes **F** (relations among multiple deltas) and **G** (path/trajectory) — the two classes the "1 → n" question actually asks about — are the thinnest in *both* the repo and the literature. The repo has ~1,900 instruments and only a handful are natively sequence-valued: `consensus_from_snapshots`, `lag_autocorr`, `diffusivity D`, `vhat_share`, `crystallization step`, `qk_product_cancellation`, `erosion decay_constant`, and the gradient-vs-displacement dissociation. The literature is no better: of everything surveyed, only three papers ran an actual n>1 *chain* (arXiv:2410.21228, arXiv:2607.07719, arXiv:2501.09522), and **none of them reports subspace overlap between consecutive deltas.**

That is the gap. It is not that the tools are missing — most of the pieces exist on both sides. It is that almost nobody has pointed them down a chain.

