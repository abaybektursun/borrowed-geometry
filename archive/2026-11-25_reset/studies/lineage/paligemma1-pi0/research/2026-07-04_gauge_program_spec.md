# GAUGE — measure the invariances, not the weights (exploratory instrument-battery pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

## §0 Status + provenance

**Status:** PRE-FREEZE, **EXPLORATORY-FIRST** program pre-registration. GAUGE is an instrument
program, not a claims program: its purpose is to determine whether the program's residual labels —
*distributed*, *full-rank*, *entangled*, *family-valued*, *holistic* — are properties of the model
or properties of our instruments. Under the creed this is the explore-widely arm: **no GAUGE output
is asserted at the predictive ∧ novel ∧ practical bar from inside GAUGE.** Any detection that
survives its own confirmation split is promoted to a named successor spec; any null is a coverage
certificate. Both are deliverables.

**Freeze mechanics.** Probes freeze individually: the executor completes Gate-0 + weight-free
dry-run + (where GPU) offline gate for that probe, then tags `gauge-<probe>-freeze-<date>` + SHA +
UTC **before** that probe's real statistic is computed. Authoring is this document; execution is
fully autonomous downstream (every fork pre-resolved in §12).

**Lineage + firewall.** Every NEW number is **Gemma-1** (`gemma-2b`, 18L, d=2048 →
`paligemma-3b-pt-224` (PG1) → the 24-FT sibling family → `pi0_base`/`pi05_base`). Gemma-2 results
enter only as verdict-level labels in the P0 audit rows, marked *by-analogy*.

**Retirement compliance (2026-07-01 ruling).** The Gemma-2 MMLU-deletion object
(LATLOC/LATABLATE/FLENS/RMASK) is retired: **no GAUGE probe runs a new contrast on it.** In
particular, the ultrametricity probe (P4) does NOT use the LATABLATE V-bank (a retired-object
artifact); its draw families are Gemma-1 (§7). GAUGE is squarely inside the "name the unnamed"
direction: its positive branches *name latent structures* (a hidden sparsity basis, a gauge
component, a spectral-outlier family, a tree organization, a function-space reachability metric, a
locality-cost law); its null branches name the certified blind-spot-free scope of "distributed."

**Parents (verified at their tags at freeze, never quoted from prose):**
- **invariant_core** `2026-06-13_invariant_core_journal.md` + `_metrics.json` — the 24-FT PG1
  family (`base_repo`/`base_sha`/`cloud_repos`/`cloud_shas` pins), the streamed-ΔW two-pass
  pattern, the Haar spectrum-matched rotation null.
- **RELAW** `paligemma2/research/2026-06-27_relearnability_law_journal.md` (verdict: no cheap
  weight read predicts re-learnability beyond weight-distance; the ΔLOO-R² law-fit instrument) —
  the law-fit machinery is Gemma-1 (`infra/pg/relaw.py` over the banked SAV pool) and is REUSED.
- **SAV-A/B/C** `2026-06-12/24_*` — the banked 18-unit Gemma-1 fine-tune pool with per-unit
  savings G, weight-distance R_dist, overlap R_ovl.
- **W12 / W13 / W14 / W15 / W1** (Gemma-2, labels only) — the energy/basis-coherent instrument
  verdicts the P0 audit inventories.
- **CTRLIFACE / INHERIT** `2026-07-01/02_*` (branch `science/inherit`) — the S_action/S_vl banked
  subspace draws (P4's read-family objects); their seals are **not** touched (§2).
- **ENDOW** `2026-07-02_endow_program_spec.md` — sibling program; GAUGE shares no seal, no
  contrast, and no verdict dependency with it (§2 non-interference).

**Provenance rule.** This document contains **no baseline numbers**. Every quantity GAUGE compares
against (the 24-FT SHA pins, banked G/R_dist values, null bands) is recomputed from its artifact at
run time; selection rules are frozen here, values are read from artifacts.

**Branch base.** The executor branches its own worktree from the `science/latablate` tip (where
`infra/pg/relaw.py`, `infra/pg/weight_diff.py`, `infra/pg/reuse_estimators.py`, and the
invariant_core jobs are all present — re-verified at Gate-0). Never work on the shared main
worktree.

---

## §1 Mission tie-in, the object, and the program-level hypotheses

**The observation this program takes seriously.** Every instrument is defined by what it refuses to
distinguish — its invariance group. The program's instrument stack is *coherent with one family of
bases and one family of invariances*: energy-ranked SVD (blind past rotation, coherent with the
energy basis), sparse decomposition in a presumed-privileged basis (W13), similarity/geometry reads
that quotient rotation (CKA/Platonic), output-KL (blind to all internal reparametrization), and
weight-norm ‖ΔW‖ (a weight-space ruler applied to a function-space quantity). When a phenomenon's
true symmetry is larger than what the tool quotients away, the tool dumps the excess into a
residual bin — and the program has repeatedly *named the bin*: "distributed" (W14),
"full-rank" (W1), "entangled" (W15), "family-valued / no compact floor" (CTRLIFACE, INHERIT),
"no predictor beyond ‖ΔW‖" (RELAW). Those labels are findings **about the instrument-object pair**,
not yet about the object.

**The question.** For each residual label: does structure appear when the same banked object is
measured by an instrument with a *different or larger* invariance group? Two program-level
hypotheses, stated to kill:

- **H_instrument-bound** (the motivating thesis — a hypothesis-to-kill, flagged as the author's
  favorite and scrutinized accordingly): at least part of the residual-label mass is instrumental;
  ≥1 probe finds structure beyond its matched null, and the structure names something no current
  instrument could see by construction.
- **H_intrinsic**: the residual labels survive every larger-invariance probe run here; the
  anti-modular reading is a property of the object over the covered invariance classes.

**Falsification, program level.** H_instrument-bound is killed by zero detections across P1–P6
(each under its own frozen rule + confirmation split). H_intrinsic is killed by any single
confirmed detection. The two make opposite predictions on the same primary readout (the §10
detection count), so the battery is decisive at the program level *whichever way it lands* — and
each individual probe carries its own both-branch lesson (§§4–9 falsification tables).

**Why this is mission-central.** The mission is open-ended understanding of what fine-tuning
preserves/changes and the mechanism. The program's four biggest surprises (anti-modularity,
un-editability, threshold-recovery, measure≠mechanism) are all currently *negative shapes* — bins.
GAUGE either converts bins into named structures (the "name the unnamed" directive, literally) or
certifies the bins as real at a named coverage — which upgrades every prior "distributed" verdict
from "our tools saw nothing" to "tools with invariance groups {G₁…Gₙ} see nothing," a materially
stronger and honestly-scoped claim.

**Decision informed.** If a hidden basis / gauge component / outlier family exists, the entire
downstream intervention program (what to protect, transplant, project) re-aims at the recovered
coordinates. If nothing appears, the program stops paying for basis-search instruments and treats
function-space and replacement-style interventions (the only ones that have worked) as the frontier
— with a certificate saying why.

**MDE (the Minimum Decisive Experiment).** P1's basis-coherence scan (§4): one CPU job over the
cached 24-FT ΔW stream, adjudicating "the darkness is in the instrument" vs "the darkness is in the
model" for the sparsity axis — the cheapest observation whose outcomes force different conclusions.
Everything else is corroboration along other invariance axes.

**Program decision tree (every leaf is a lesson).**

```
P0 coverage audit (always completes — a deliverable regardless)
P1–P4 weight-space battery on cached ΔW (CPU)
├─ ≥1 confirmed detection → the bin was partly instrumental; the detection names a structure
│    (hidden-basis sparsity / gauge component / outlier family / tree organization);
│    successor spec promotes it toward the causal register (#7: intervention on the named
│    coordinates vs matched null).
└─ 0 detections → the weight-space anti-modularity is certified over {basis-incoherence,
     architecture gauge, spectral bulk/outlier, hierarchical family geometry} — "distributed"
     becomes a measured property with named coverage; weight-space basis-hunting is de-funded.
P5 function-space reachability metric (GPU, eval-only)
├─ a correctly-typed metric beats ‖ΔW‖ (ΔLOO-R² rule) → the RELAW deflation was a type error;
│    the practical reuse-triage leg reopens with a function-space gauge → immediate successor.
├─ no metric beats ‖ΔW‖ with range intact → the deflation deepens honestly: reachability is not
│    cheaply predictable in EITHER space at this family; triage stays closed with a wider certificate.
└─ RANGE-BOUND → the family, not the metric, is the limit — names the next data requirement.
P6 edit-distance profile (GPU)
├─ locality premium exists (localized function-changing edits cost more than distributed ones
│    beyond null) → "holistic/un-editable" gets a number and a QEC-flavored name (a distance
│    profile), successor-flagged.
└─ no locality premium → un-editability is not a locality phenomenon; the QEC frame is retired
     from the vocabulary (a real pruning of the theory space).
```

**Pre-mortem (folded into design, each with its frozen response — §12):** (i) a new instrument
"finds" structure that is its own artifact → every probe's decisive null is *matched to the probe's
own invariance* (spectrum-matched rotation, alignment-overfit, matched-geometry clouds), and
detection requires the confirmation split; (ii) all probes null because the family is too small /
too homogeneous → the power disclosures in each probe's threat table say what n would have been
needed, and the RANGE-BOUND verdicts are pre-specified; (iii) L1/alignment computations blow up at
d=2048–16k → per-matrix factored scopes are frozen in the designs (no vec-ΔW global solves);
(iv) HF streaming of 24 FTs fails mid-run → SHA-pinned resume from the invariant_core manifest,
per-FT checkpointing.

---

## §2 Shared discipline (binds every probe)

- **Data spine.** The 24-FT PG1 ΔW family is streamed exactly as invariant_core does it: enumerate
  from the banked manifest (`2026-06-13_invariant_core_metrics.json` → `cloud_repos`+`cloud_shas`,
  `base_repo`+`base_sha`), download per-FT at the pinned SHA, difference per decoder matrix in
  fp64, delete the cache, accumulate statistics (`invariant_core.py::main` two-pass pattern +
  `_delete_cache`). ΔW tensors are never banked whole; probes accumulate their statistics
  streaming. The family is **sha1-split 12/12 by FT repo-id into discovery/confirmation halves**,
  frozen at Gate-0; family-level statistics calibrate and select on the discovery 12 and confirm
  once on the sealed 12.
- **Null discipline.** Each probe names its decisive null and calibrates every threshold on null
  draws **before** the real statistic is computed (blind analysis for one-shot statistics = the
  rule and the band exist first). ≥3 null draws minimum, report bands never best draws. The
  spectrum-matched rotation null (Haar factors, real singular values —
  `invariant_core.py::_haar_gram`, `reuse_estimators.py::haar_null`) is the program's default
  weight-space null; probe-specific nulls in §§4–9.
- **Detection convention.** "Detection" everywhere = discovery-half statistic beyond the null band
  under the probe's frozen rule AND same-sign confirmation on the sealed half/pool under BH-FDR
  within that probe's promoted family. Anything less is reported as exploratory texture, never as
  a detection.
- **Seals + non-interference.** GAUGE touches no sealed half owned by another program: not
  INHERIT's preserved VQA confirmation half, not ENDOW's seals, not the SAV sealed item halves.
  P6's behavioral readout runs on text ppl streams and PG1 VQA **discovery-half items only**.
- **Firewall.** 18-layer/`gemma-2b` shape asserts on every job; Gemma-2 appears only in P0 audit
  rows as labels.
- **Metaphor discipline.** The borrowed frames (QEC, spin glass, RG, immunology, canalization,
  sheaf) are *hypothesis generators*; none of their vocabulary enters a Result sentence unless the
  operational statistic defined here carries it (plain-technical-writing rule). "Code distance"
  never appears in a claim; "minimal function-changing edit norm at support S" does.
- **Compute.** All jobs via the `pg` launcher, ephemeral/self-terminating/zero-idle. Weight-space
  probes (P1–P4): `pg run <job> --type r7i.8xlarge --no-weights` (CPU, Standard quota, streams
  from HF hub). GPU probes (P5, P6): p5.4xlarge H100 first, g6e L40S fallback, never wait on a dry
  pool. Offline gate (full pipeline minus model forward, real manifests + tokenizers) before any
  GPU spend. Nothing runs locally.
- **Journal.** One program journal, opened by the executor at first freeze
  (`2026-07-04_gauge_program_journal.md`), appended at every milestone, never backfilled; §11
  predictions re-affirmed or amended, timestamped, before each probe's real statistic is computed.
- **Critic-before-belief.** Every probe result is adversarially audited before it is believed;
  verdict moves ⇒ regenerate all downstream figures/tables. No post-unblind rule swap. Closeout
  updates RESEARCH_INDEX.md + both READMEs in the same commit.

---

## §3 P0 — the instrument-coverage audit (the map of our own blind spot)

**What.** A mechanical inventory of every instrument the program has used, one row each:
*instrument → object measured → invariance group quotiented → basis/coordinates it is coherent
with → structure classes invisible by construction → the residual label it produced (with doc
pointer)*. Plus the **residual-bin register**: each bin label ("distributed", "full-rank",
"entangled", "family-valued", "no-predictor-beyond-‖ΔW‖"), which instrument minted it, and which
GAUGE probe (if any) re-measures it under a different invariance.

**Rows (minimum set, from the RESEARCH_INDEX §3 registry at Gate-0):** energy-ranked SVD/truncation
(W1/W13/W14 pattern), sparse dictionary decomposition (W13 APD/SPD), CKA/Platonic similarity (W3/W8),
output-KL closure (GraftLM), linear probes, ablation-RF with em-random nulls (FUNC/CTRLIFACE
convention), consensus-Gram conservation (invariant_core), ‖ΔW‖/effective-rank (`weight_diff.py`),
R_prin/R_ovl (RELAW), SAE feature lens (by-analogy label row), residual patching (by-analogy label
row).

**Deliverable + gate.** The coverage table + register, committed before any P1–P6 unblind (it is
itself blind — it contains no new measurements). Its one mechanical output: the list of invariance
axes **not covered by any existing instrument**, checked against the P1–P6 battery; any axis the
battery also misses is logged in §13's parked-frames ledger with a promotion condition (no silent
gaps). P0 cannot fail; it can only be more or less complete, and completeness is auditable against
the registry.

**Why first.** It is the cheapest move (zero compute), and it converts "wider net" from a mood into
a checklist: every subsequent probe points at a named row of this table.

---

## §4 P1 — GAUGE-CS: basis-coherence scan + compressed-sensing recovery (the MDE)

### §4.1 Question, hypotheses, falsification

**Question.** The program's sparsity/low-rank reads all measured ΔW in bases *coherent with energy*
(ΔW's own SVD; W13's presumed-privileged dictionary). Compressed sensing's core theorem is that
sparse structure is recoverable only when the measurement basis is *incoherent* with the sparsity
basis. Is ΔW concentrated (sparse/compressible) in some basis our energy-coherent instruments never
looked at?

- **H_hidden-basis** — ΔW's coefficient concentration in ≥1 candidate basis class exceeds the
  spectrum-matched rotation null: structure was basis-hidden; the "full-rank/distributed" reading
  was partly instrumental.
- **H_no-hidden-basis** — concentration is inside the null band in every candidate class including
  the random (incoherent) probes: basis-hidden sparsity is ruled out at this grid; "distributed"
  is upgraded to a measured property over the scanned classes.
- **H_trivial-concentration** (the boring one) — excess concentration appears but is explained by
  the entry-distribution alone (heavy tails), not by basis structure: killed/confirmed by the
  entry-permutation control, which preserves the marginal entry distribution while destroying all
  cross-entry structure.

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_hidden-basis | no basis class beats null on discovery, or discovery winner fails sealed-half confirmation | the strongest instrument-blindness escape for sparsity is closed by direct test |
| H_no-hidden-basis | any confirmed excess | a named recovered basis — the biggest possible correction to the weight-space story |
| H_trivial-concentration | entry-permuted ΔW shows the same excess in the same class | concentration is marginal-distribution texture, not structure |

### §4.2 Estimand

- **Population.** The 24-FT ΔW family (per-FT, per decoder weight matrix, matrix-type-stratified:
  q/k/v/o/gate/up/down), discovery 12 / sealed 12 by the §2 split. Unit = (FT, matrix); alignment
  key = (repo-id, parameter name).
- **Contrast.** Coefficient concentration of ΔW expressed in candidate basis B vs the same statistic
  on spectrum-matched rotation-null draws (same singular values, Haar factors), per basis class.
- **Variable.** Concentration C_B(ΔW) = Gini coefficient of squared coefficient magnitudes
  (primary), participation ratio (secondary, must agree in sign for "robust").
- **Intercurrent events.** FT download/SHA mismatch → fail-loud, resume from per-FT checkpoint;
  persistent mismatch → drop the FT, disclose (never substitute an unpinned revision).
- **Summary.** Per basis class: family-median excess ĉ_B = median over discovery FTs of
  [C_B(ΔW) − null-band median], bootstrap-over-FTs 95% CI. Detection rule §4.4.

**Candidate basis classes (frozen; per weight matrix, applied two-sided as U_BᵀΔW V_B):**
1. **entry** — the neuron/entry basis (identity; what W13's dictionary presumed privileged).
2. **base-SVD** — the left/right singular bases of the *base* matrix W_base (structure aligned to
   the pretrained coordinates — invisible to ΔW-own-SVD by construction).
3. **ΔW-SVD** — ΔW's own singular bases (reference point; maximal concentration by construction,
   reported not tested).
4. **random-K** — K = 8 seeded Haar random orthogonal bases per matrix (the incoherent probes;
   under any fixed sparsity basis, random probes read as dense — their role is to calibrate the
   incoherent floor and catch "sparse in a generic basis" pathologies).
5. **cross-FT-consensus** — the eigenbasis of the family consensus Gram
   (`invariant_core.py::_consensus_gram` on the discovery 12): concentration of one FT's ΔW in the
   *family's* shared coordinates.

### §4.3 Design

**Stage 1 (the MDE proper).** One CPU job (`r7i.8xlarge --no-weights`), invariant_core streaming
pattern: for each discovery FT × matrix × basis class, compute C_B; per (matrix-type, class), build
the rotation-null band (≥32 draws via the Haar machinery — cheap, no per-draw SVD needed for
coefficient statistics); entry-permutation control per cell. Winner selection: the (class,
matrix-type) cells clearing the §4.4 discovery rule, capped at k=3 promoted cells.

**Stage 2 (confirmation).** The promoted cells recomputed on the sealed 12 FTs, one pass, BH-FDR
over the promoted set.

**Stage 3 (CS-recovery leg — promotion-gated, the curiosity slice).** Only if a cell confirms:
per promoted (matrix, class), m random Gaussian measurements of the coefficient vector, basis-
pursuit (L1) reconstruction at m ∈ a frozen 4-point grid, relative Frobenius reconstruction error
vs the energy-ranked (top-k SVD) reconstruction at matched measurement budget. Per-matrix factored
scope only (coefficient vectors of one 2048×d matrix; no global vec-ΔW solves). If L1-in-B beats
energy-truncation at matched budget, the recovered basis is *practically load-bearing* —
successor-flagged for the causal register (project-onto-recovered-coordinates intervention).

### §4.4 Frozen decision rules

- **δ_CS** = the half-width of the widest per-cell null band observed on discovery controls
  (calibrated before any real C_B is computed; recorded in the journal).
- **Discovery-clear:** ĉ_B CI-lo > δ_CS AND the entry-permutation control for that cell does NOT
  clear (else the cell is labeled H_trivial-concentration).
- **Detection:** a discovery-cleared cell whose sealed-half ĉ_B CI-lo > δ_CS under BH (q=0.10)
  over the ≤3 promoted cells, with the secondary statistic agreeing in sign.
- Full-sweep figure regardless: all classes × matrix types, discovery + sealed panels, null bands,
  permutation-control overlay.

### §4.5 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| Gini sensitive to matrix aspect ratio | cross-type artifact | statistics compared only within (matrix-type, class) cells against their own nulls |
| shared-base family → base-SVD class double-dips the split | leakage into confirmation | the consensus-Gram basis (class 5) is estimated on discovery FTs only; base-SVD uses W_base which is family-external and fixed — no leakage; disclosed |
| heavy-tailed entries mimic sparsity | fake positive | entry-permutation control is a hard gate on every cell |
| 24 FTs, 12/12 split | low power | powered for large effects only; a null is scoped "at this family size"; the power disclosure names the family size a smaller effect would need |

---

## §5 P2 — GAUGE-FIX: gauge-fixed differencing (quotient the symmetry, then diff)

### §5.1 Question, hypotheses, falsification

**Question.** ‖ΔW‖ and every basis statistic treat weight space as if coordinates were physical.
The architecture has an exact symmetry group G (permutations of MLP hidden units; head
permutations within GQA-compatible groups; norm-gain/adjacent-matrix scale transfers): two weight
vectors differing by g ∈ G compute the identical function. Fine-tuning may have moved partly
*along the fiber* (gauge motion — functionally void) and partly across it (physical). How much of
ΔW is gauge?

- **H_gauge-component** — aligning FT to base over G removes a fraction of ‖ΔW‖² beyond the
  alignment-overfit null: part of the measured "rewrite" was coordinate motion, and every prior
  ΔW magnitude/direction statistic overstates the functional change.
- **H_coordinates-physical** — the removable fraction is inside the overfit null band: training
  does not drift along the fiber at this granularity; prior weight-space readings are *validated*
  against this specific confound (a strengthening null, not a shrug).
- **H_alignment-artifact** (the boring one) — apparent gauge fraction ≈ what alignment extracts
  from matched-random perturbations (pure overfit); adjudicated by construction of the null.

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_gauge-component | gauge fraction inside the overfit band on discovery or failing sealed confirmation | prior ΔW statistics measure physical change, not gauge — the program's weight-space corpus survives its cleanest coordinate audit |
| H_coordinates-physical | confirmed excess gauge fraction | a named correction factor on every ‖ΔW‖-based read (incl. RELAW's R_dist), recompute-and-re-verdict flagged |

### §5.2 Estimand

- **Population.** Same 24-FT family + split as P1; additionally the PG1→π0 hop (backbone LM
  matrices under the compartment gate) as a single exploratory row (no split possible, n=1,
  labeled exploratory).
- **Contrast.** g\* = argmin over the frozen symmetry catalogue of ‖W_ft − g·W_base‖²_F, found by
  per-layer weight matching (Hungarian assignment on MLP hidden units; within-group assignment for
  attention heads; closed-form positive scale transfer for norm gains), vs the same optimizer run
  on matched-null pairs.
- **Variable.** Gauge fraction γ = 1 − ‖W_ft − g\*·W_base‖²_F / ‖W_ft − W_base‖²_F, per layer and
  pooled.
- **Intercurrent events.** Assignment solver non-convergence on a layer → that layer reported
  UNALIGNED (never silently identity).
- **Summary.** Family-median γ excess over the overfit-null median, bootstrap-over-FTs 95% CI,
  discovery→confirmation as in §2.

**Symmetry catalogue (a frozen pre-registered deliverable of this probe).** Derived and dry-run
verified pre-freeze for the exact Gemma-1 architecture: (i) MLP hidden-unit permutations (permute
rows of gate/up projections and columns of down projection jointly); (ii) attention-head
permutations consistent with the GQA sharing pattern (query heads permute within kv-group;
kv-groups permute jointly with their query blocks); (iii) RMSNorm gain ↔ adjacent-matrix positive
diagonal scale transfer; (iv) global residual-channel permutation (embeddings + all gains + all
projections jointly) — included in the catalogue, excluded from the optimizer (same-init family ⇒
identity is the natural section; documented). RoPE forbids intra-head rotations; the residual
stream's elementwise gains forbid free rotations — the catalogue is discrete + positive-scale, and
the dry-run proves function-equivalence of each generator numerically on a tiny numpy layer
implementation (no model, no GPU).

### §5.3 Controls + frozen rules

| control | construction | gates |
|---|---|---|
| overfit null (decisive) | the full alignment optimizer run on (W_base + spectrum-matched rotation-null Δ) pairs | how much γ pure optimization extracts from structureless change |
| planted-gauge positive | W_base + known g·perturbation; optimizer must recover γ ≈ its planted value | the optimizer has teeth |
| identity check | FT aligned to itself → γ = 0 exactly | harness inert |
| seed | ≥3 null draws per FT | band, not best draw |

- **δ_GF** = half-width of the overfit-null γ band on discovery (frozen before real γ).
- **Detection:** family-median γ excess CI-lo > δ_GF on discovery AND on the sealed 12 under BH
  with P2's promoted family (pooled + per-matrix-type rows, ≤3 promoted).
- If detection: the corrected ΔW′ = W_ft − g\*·W_base is banked (per-FT g\* assignments, small) and
  a **one-shot corrected re-read** of R_dist on the SAV pool is run (exploratory, labeled) — the
  cheapest downstream consequence check.

### §5.4 Threats

| threat | effect | mitigation |
|---|---|---|
| same-init family ⇒ tiny fiber drift expected | trivial null | that IS the informative branch (H_coordinates-physical validates the corpus); the π0-hop exploratory row covers the large-adaptation regime where drift is plausible |
| Hungarian on 16k hidden units too slow | stall | per-layer assignment is O(n³) worst case but sparse-cost pruning is frozen in design; budget cap + UNALIGNED disclosure |
| scale transfer unbounded | degenerate γ | positive-diagonal transfers only, closed-form, norm-bounded; dry-run asserts function equivalence |

---

## §6 P3 — GAUGE-RMT: bulk/outlier decomposition of the ΔW spectrum

### §6.1 Question, hypotheses, falsification

**Question.** "Full-rank" conflates two objects: a Marchenko–Pastur-like *bulk* (what a sum of
many quasi-random updates generically produces) and *spectral outliers* (directions carrying
signal above the noise pile). Random-matrix theory separates them. Which part of the full-rank
verdict is pile, which is signal?

- **H_bulk+outliers** — ΔW spectra decompose into an MP-consistent bulk plus a reproducible
  outlier family; "full-rank" was pile + a small named signal set.
- **H_all-bulk** — spectra are MP-consistent throughout: ΔW is spectrally indistinguishable from
  accumulated quasi-random updates; the full-rank verdict is *maximally* honest (nothing even
  spectrum-level to recover).
- **H_all-outlier / non-MP** (boring-adjacent) — the bulk fit fails wholesale (heavy-tailed /
  structured spectra): the MP reference class is wrong for FT deltas; reported as a
  characterization, feeds the parked free-probability frame (§13).

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_bulk+outliers | outlier energy fraction inside the permutation-null band, or non-reproducible across the family | no spectral signal set exists — sharpen W1-style "full-rank" to "noise-spectrum-consistent" |
| H_all-bulk | any confirmed outlier family | the named outlier directions become candidate carriers → feed P1's basis scan + successor intervention |

### §6.2 Estimand + design

- **Population/split.** As P1 (per FT × matrix; 12/12).
- **Contrast.** Per matrix: singular-value ESD vs (a) MP bulk fit with aspect-ratio-correct edge
  (fit on the central quantile range, edge from the fit), (b) the decisive null: the ESD of
  entry-permuted ΔW (destroys structure, preserves marginal distribution), ≥3 permutations.
- **Variables.** n_out = count of singular values above the fitted bulk edge (with an
  edge-fluctuation buffer calibrated on the permutation null); E_out = fraction of ‖ΔW‖²_F above
  the edge; per-layer/type profiles.
- **Summary.** Family-median E_out excess over permutation-null E_out, bootstrap-over-FTs CI;
  reproducibility statistic: mean pairwise principal-angle overlap of the top-n_out left/right
  outlier subspaces across discovery FTs, vs the Haar overlap floor (the `reuse_estimators.py`
  machinery, REUSED).
- **Frozen rules.** δ_RMT = permutation-band half-width (discovery, pre-real). Detection = E_out
  excess CI-lo > δ_RMT on discovery AND sealed halves (BH over ≤3 promoted matrix-type rows), AND
  outlier-subspace overlap beats the Haar floor (else "outliers exist but are FT-idiosyncratic" —
  reported as its own labeled finding, not a family detection).
- **Fit-quality gate.** If the MP fit rejects on >half the discovery cells (KS distance beyond the
  permutation-calibrated bound), the probe reports H_non-MP characterization and the
  edge/outlier machinery is not interpreted (frozen abort-to-descriptive rule).

### §6.3 Threats

| threat | effect | mitigation |
|---|---|---|
| MP assumptions (iid) false for structured updates | mislabeled outliers | the permutation null is the decisive comparison, MP fit is scaffolding; fit-quality gate above |
| edge estimation noise at 2048×2048 | spurious outlier counts | edge buffer calibrated on permutation draws; counts secondary to energy fraction |
| outliers real but tiny energy | "signal" over-read | the estimand is energy fraction, not count; interpretation bounded by measured E_out |

---

## §7 P4 — GAUGE-TREE: ultrametricity / hierarchical geometry of the adaptation family

### §7.1 Question, hypotheses, falsification

**Question.** Spin-glass theory predicts that frustrated systems organize their states in
ultrametric (tree-like) families, not in a basis. The program has two banked family-valued objects
on Gemma-1: the 24-FT ΔW family and the read-subspace re-estimation draw families (S_action /
S_vl, banked by CTRLIFACE/INHERIT). Are these families tree-organized beyond matched-geometry
nulls?

- **H_ultrametric** — the family's pairwise-distance geometry is significantly more tree-like than
  matched null clouds: a fingerprint prediction of the frustration frame, and a genuinely new
  structural fact about how fine-tunes are organized.
- **H_flat-family** — tree-likeness is inside the null band: the family is geometrically
  unstructured at this resolution; the spin-glass frame loses its most distinctive testable
  fingerprint here (an honest retirement of the frame's strongest prediction).
- **H_task-cluster-trivial** (the boring one) — apparent tree structure reduces to known task-type
  clusters (the 24 FTs span task families): adjudicated by the within-cluster re-test.

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_ultrametric | index inside null band | the frustration frame's fingerprint is absent — prune it from the theory space |
| H_flat-family | confirmed excess tree-likeness surviving the within-cluster control | fine-tune space has hierarchical organization — a nameable, immediately re-testable structure (predicts where new FTs land) |
| H_task-cluster-trivial | excess persists within task clusters | the tree is metadata, not physics |

### §7.2 Estimand + design

- **Population.** (a) The 24-FT ΔW family: pairwise distances = per-FT-normalized Frobenius
  distances, pooled and per-matrix-type (24×23/2 pairs; computed in the same streaming pass as
  P1/P3 via cached per-pair inner products). (b) The S_action and S_vl re-estimation draw families
  (banked on `science/inherit`; principal-angle chordal distances between draws) — exploratory
  rows (draw counts read at Gate-0; if < 6 draws, the row is descriptive-only, frozen rule).
- **Contrast.** Tree-likeness of the observed distance matrix vs (i) matched-Gaussian-cloud null
  (points iid Gaussian in the dimension that matches the observed distance mean/variance), (ii)
  distance-matrix label permutation. ≥100 null draws (CPU-cheap at n=24).
- **Variable.** Primary: cophenetic correlation coefficient (CCC) under average-linkage.
  Secondary (sign-agreement for "robust"): the triple statistic — median over all triples of
  (d_max − d_mid)/d_min (smaller = more ultrametric).
- **Split discipline.** n=24 is too small to split without killing power; frozen alternative
  blind: the entire rule + both nulls + the within-cluster control are frozen and null-calibrated
  before the real distance matrix is assembled; the statistic is computed **once** (single-shot
  design, disclosed as such — this probe yields an exploratory-strong finding at best, and its
  promotion path is replication on an external FT family, named in §13).
- **Frozen rules.** δ_UM = 95th percentile of the null CCC distribution. Detection-grade signal =
  real CCC > δ_UM under both nulls AND the excess persists when recomputed within the largest
  task-type cluster (cluster labels from repo metadata, frozen at Gate-0). Anything else →
  H_flat-family or H_task-cluster-trivial per the table.

### §7.3 Threats

| threat | effect | mitigation / disclosure |
|---|---|---|
| n=24 single-shot | no confirmation half | disclosed; labeled exploratory-strong at best; external-family replication is the promotion path |
| task metadata coarse | cluster control weak | metadata frozen at Gate-0; if labels are too coarse to form a ≥8-member cluster, the control is reported UNTESTABLE (not skipped silently) |
| UPGMA imposes a tree on anything | trivially high CCC | that is exactly what the null cloud calibrates away; CCC is only read as excess |

---

## §8 P5 — GAUGE-FUN: a correctly-typed reachability metric (the practical-leg candidate)

### §8.1 Question, hypotheses, falsification

**Question.** RELAW's deflation — no cheap weight read predicts re-learnability beyond
weight-distance — compared *weight-space* rulers on a *function-space* quantity. The correctly-
typed attack has not been run: does a function-space distance (output-divergence / representation
/ curvature-aware) predict the banked savings G where ‖ΔW‖-equivalent reads saturate?

- **H_function-metric** — ≥1 frozen-menu function-space metric adds predictive power beyond R_dist
  under the exact RELAW verdict machinery: the deflation was a type error; cheap reuse-triage
  reopens.
- **H_deflation-deepens** — no metric adds power, with dynamic range intact: reachability is not
  cheaply predictable in either space on this family; the RELAW closure widens honestly.
- **H_range-bound** (the boring one) — the banked-G spread within the usable family is below the
  probe's noise band: the family, not the metric, is the limit (pre-specified verdict, names the
  data requirement for any future triage attempt).

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_function-metric | all menu metrics fail the ΔLOO-R² rule | function-space rulers join weight-space rulers in the certificate — triage is closed for a reason, not for lack of trying |
| H_deflation-deepens | any metric clears | a working reachability gauge = the program's likeliest practical leg; immediate confirmatory successor |
| H_range-bound | G spread beats the noise band | the instrument was powered; verdicts above are meaningful |

### §8.2 Estimand + design

- **Population.** The banked SAV pool (units, their checkpoints, per-unit banked G and R_dist —
  read exactly as `relaw_reads.py` does; pool membership and usable-n read from the artifact at
  Gate-0, never assumed).
- **Contrast.** Predictive power for G of each candidate metric M, *given* R_dist:
  ΔLOO-R²(M | R_dist) with permutation p — the frozen RELAW instrument
  (`relaw.py::select_predictor_r`, `law_verdict`; REUSED verbatim, no re-derivation).
- **Frozen metric menu (≤4, closed at freeze; all eval-only forwards, base vs unit):**
  1. **D_KL** — symmetrized output KL on a fixed frozen probe-text stream (the blank-image eager
     convention where PG-family forwards are involved).
  2. **D_rep** — 1 − linear-CKA of mid-depth residual activations on the same stream (depth = the
     banked SAV overlap layer, read from the artifact).
  3. **D_fisher** — diagonal-Fisher-weighted parameter distance (per-parameter Fisher from
     per-token gradients on the probe stream, sketched; the cheapest curvature-aware ruler).
  4. **D_ntk** — loss-gradient subspace divergence: principal-angle distance between the top-r
     per-example-gradient subspaces of base vs unit on the probe stream (r frozen at the RELAW
     rank-grid midpoint; a tangent-kernel proxy that never materializes the NTK).
- **Variable/summary.** Per metric: ΔLOO-R², permutation p, BH (q=0.10) over the 4-metric menu.
  Range gate first: the H_range-bound rule is evaluated before any metric verdict (G spread vs the
  LOO noise band, both from the banked artifacts, rule frozen at freeze).
- **Intercurrent events.** A unit checkpoint unreadable → unit dropped + disclosed; menu never
  extended post-hoc (any new metric idea → §13 ledger, successor spec).

### §8.3 Threats

| threat | effect | mitigation |
|---|---|---|
| metrics correlate with R_dist by construction | no headroom | that is the test — ΔLOO-R² conditions on R_dist exactly as RELAW did |
| probe-stream OOD for robot-regime units | D_* meaningless for π0-derived units | the stream is the same one the banked G was defined against (read from SAV artifacts); OOD units disclosed per the text-shell scope memo |
| 15–18 units, LOO | high variance | the RELAW precedent sets the power expectations; permutation p is the guard; UNDERPOWERED disclosed |
| menu fishing | garden of forking metrics | menu of 4 frozen here, BH applied, no additions |

---

## §9 P6 — GAUGE-DIST: the edit-distance profile (locality cost of changing function)

### §9.1 Question, hypotheses, falsification

**Question.** "Holistic / un-editable" (subtraction fails, replacement works; no cheap local
repair) has never been measured as a *profile*: how does the minimal function-changing weight edit
scale with the edit's allowed support (locality)? The QEC frame predicts a locality premium
(localized logical operations are forbidden — any local edit either does nothing or leaves the
code space); a generic-smooth-landscape frame predicts none beyond parameter-count scaling.

- **H_locality-premium** — the minimal function-changing adversarial edit norm at localized
  supports exceeds the distributed-support minimum by more than the matched parameter-count null:
  un-editability is a locality phenomenon with a measurable exponent.
- **H_no-premium** — thresholds track parameter count with no support-specific excess: the QEC
  frame is retired from the program vocabulary; "holistic" is not about locality.
- **H_search-artifact** (the boring one) — apparent premiums reflect optimizer difficulty at small
  supports, not landscape structure: bounded by the search-budget-doubling control.

| hypothesis | killed by | if it lands, we learn |
|---|---|---|
| H_locality-premium | premium inside the count-matched null band | locality is free — a real constraint on all "protect a local carrier" reasoning dies with a number |
| H_no-premium | confirmed premium | the first quantitative handle on holism (a distance-vs-support law); successor: does the premium predict which interventions can work? |
| H_search-artifact | premium halves when search budget doubles | our attack, not the landscape |

### §9.2 Estimand + design

- **Population.** `gemma-2b` base (primary; text-only, simplest forward) and PG1 (secondary,
  exploratory row). Function readout: mean next-token NLL shift ΔL on a frozen held-out text
  stream (primary); PG1 row uses VQA discovery-half soft-accuracy. Never a sealed item.
- **Contrast.** For support class S ∈ {single matrix, single layer, 3-layer band, global}, edit
  type T ∈ {random direction, adversarial (frozen-budget gradient ascent on ΔL within support)}:
  the threshold norm ε\*(S,T) = minimal relative Frobenius norm achieving ΔL ≥ δ_fun (δ_fun frozen
  from the seed-noise band of the readout, calibrated pre-real), found by bisection over a frozen
  norm grid, 3 seeds.
- **Variable/summary.** The profile ε\*(S,T) ± seed band; the premium statistic
  π(S) = ε\*_adv(S)/ε\*_adv(global), compared against the count-matched null: the same ratio for
  *random* edits, whose scaling with support size is the parameter-counting reference (plus an
  analytic √(n_S/n_global) overlay, reported not tested).
- **Frozen rules.** Detection (premium) = π(S) exceeds the random-edit ratio band at ≥2 localized
  supports, 3-seed consistent, and survives the budget-doubling control (ratio moves < the seed
  band when adversarial steps double on the smallest support). Everything else lands per the
  table. All results reported as the full profile figure regardless.
- **Compute containment.** Frozen grids: 4 supports × 2 types × 3 seeds × ≤6 bisection forwards on
  a fixed small stream; the budget-doubling control on one support only.

### §9.3 Threats

| threat | effect | mitigation |
|---|---|---|
| δ_fun readout too coarse | thresholds saturate | δ_fun calibrated from seed-noise band pre-real; bisection grid spans 4 decades; saturation → SUPPORT-UNRESOLVED disclosure |
| adversarial search weak at small support | fake premium | budget-doubling control is a hard gate |
| single model | anecdote | PG1 exploratory row bounds external validity; scope stated "gemma-2b, this stream" |

---

## §10 Program-level adjudication

**Primary readout:** the detection count over P1, P2, P3, P5, P6 (P4 contributes
exploratory-strong at best by design; P0 is a deliverable, not a test).

- **≥2 detections → H_instrument-bound (partial):** the residual bins were partly instrumental;
  each detection is a named structure entering the program as a hypothesis-to-kill for a
  confirmatory successor (interventional register, per creed #7 — nothing here is causal yet).
- **exactly 1 →** a single named structure + a certificate for the remaining axes; the successor
  question is whether that one structure carries any of the four surprises.
- **0 detections → H_intrinsic (covered scope):** anti-modularity survives incoherent bases,
  architecture-gauge quotienting, spectral bulk/outlier separation, function-space rulers, and
  locality profiling. The residual labels are re-issued as measured properties with the coverage
  list attached, and the P0 table says exactly which invariance classes remain untested (§13).

No pooling of FDR across probes (different estimands); the program count is a tally of
already-adjudicated verdicts, not a new test. The program synthesis doc reads the tally against
the §1 decision tree — labels only, every number recomputed from probe artifacts.

---

## §11 Pre-registered prediction grid (author's blind predictions; executor re-affirms before each probe's unblind)

| # | quantity | author's prediction | result | verdict |
|---|---|---|---|---|
| G0 | P0 audit | ≥1 uncovered axis found (scale/coarse-graining) and named | — | — |
| G1 | P1 basis scan | NO detection; base-SVD class shows the largest (sub-threshold) excess; random-K flat | — | — |
| G2 | P1 permutation control | trips at most one cell (heavy-tail texture exists) | — | — |
| G3 | P2 gauge fraction | H_coordinates-physical (γ excess inside overfit band) on the 24-FT family | — | — |
| G4 | P2 π0-hop row | γ small there too (fiber drift is not where the hop's magnitude lives) | — | — |
| G5 | P3 | DETECTION — the likeliest positive: a reproducible small-energy outlier family above an MP-consistent bulk | — | — |
| G6 | P4 | H_flat-family (no ultrametricity beyond null) | — | — |
| G7 | P5 range gate | range intact (the pool spans regimes) | — | — |
| G8 | P5 | no metric clears ΔLOO-R² (H_deflation-deepens) — but this is the row the author most wants to be wrong about | — | — |
| G9 | P6 | adversarial ≪ random at every support (direction-specificity replicates in the new currency); NO locality premium beyond count-matching | — | — |
| G10 | program tally | exactly 1 detection (P3) | — | — |

Filled 1:1 at each unblind, whatever lands; a null in any row is a finding in the same register as
a positive. (The author's unification track record argues for humility here — the grid exists so
misses are visible.)

---

## §12 Blind protocol + runbook (strict order; autonomous)

Per probe: **Gate-0 → weight-free dry-run → offline gate (GPU probes) → FREEZE (tag+SHA+UTC) →
null calibration (thresholds recorded in journal) → discovery / single-shot statistic → promote →
sealed confirmation (where the design has one) → probe result section + figures.**

0. **Gate-0 (program, once):** re-grep the reuse ledger (§14) line-by-line; read the 24-FT
   manifest (repos+SHAs) from `2026-06-13_invariant_core_metrics.json` and freeze the sha1 12/12
   split; read the SAV pool membership + banked G/R_dist per `relaw_reads.py`'s surface; locate
   the S_action/S_vl draw banks on `science/inherit` and record draw counts (P4 row decision);
   freeze task-type cluster labels for P4 from repo metadata; assert 18-layer shapes end-to-end.
   Any missing surface = spec defect, fixed before that probe's freeze.
1. **Weight-free dry-runs (all pure logic, tiny tensors, CPU, pre-freeze):** P1 concentration
   stats + Haar-null coefficient bands + permutation control; P2 symmetry-catalogue function-
   equivalence + planted-gauge recovery + overfit-null harness; P3 MP fit + edge buffer +
   permutation ESD; P4 CCC + triple statistic + null-cloud generator; P5 menu math on synthetic
   pools through `law_verdict` (planted signal recovered; null pool flat); P6 bisection +
   premium-ratio logic on a toy quadratic model.
2. **Execution order.** P0 first (commit before any unblind). Then P1–P4 as CPU jobs (parallel;
   one streaming pass computes P1/P3/P4-distances cell inputs where possible — one download of
   each FT, frozen accumulate-then-adjudicate separation per probe). P5 and P6 as GPU jobs after
   their offline gates, any order.
3. **Pivot table (pre-specified; the executor never stops to ask):**
   - FT stream SHA mismatch → resume/drop-and-disclose per §4.2.
   - P2 solver over budget on a layer → UNALIGNED disclosure, probe continues.
   - P3 MP fit-quality gate fires → descriptive characterization branch, no outlier verdicts.
   - P4 draw banks < 6 draws → read-family rows descriptive-only; ΔW-family row unaffected.
   - P5 range gate fires → H_range-bound verdict, metric verdicts not issued.
   - P6 δ_fun saturation → SUPPORT-UNRESOLVED for that support, profile still reported.
   - Any GPU pool dry → fallback type; never idle.
   - Any probe hard-blocked → journal the blocker, continue with remaining probes (probes are
     independent by design; the program tally marks the blocked probe UNRUN, never imputed).
4. **Closeout (per probe + program).** Numbered quotable Results; caveats after claims; nulls in
   the same register; §11 grid filled 1:1; critic audit; post-critic figure regeneration if any
   verdict moves; RESEARCH_INDEX + both READMEs updated in the same commit; the synthesis doc
   reads the tally against §1's tree.

---

## §13 Parked frames — the honest remainder of the wider net

Each borrowed frame that lacks an operational estimand **on banked artifacts today** is parked
here with the condition that would promote it to a probe. Parking is a decision, not a dismissal;
this table is re-read at program closeout against the P0 gap list.

| frame | native object | what it would explain | promotion condition (the missing estimand) |
|---|---|---|---|
| RG / causal emergence | scale hierarchy; effective information across coarse-grainings | why depth reads legibly and direction doesn't; an operational "which scale has the causal power" number | a defensible coarse-graining family for a 2B transformer + a tractable EI estimator; promoted if P0 confirms scale as the largest uncovered axis and a successor can name the estimator |
| Koopman operator | linear dynamics in lifted observables | "linearity wasn't wrong, the coordinates were" | a candidate observable dictionary for residual-stream dynamics; promoted if P5's representation metric shows structure that linear-CKA misses |
| full OT / Wasserstein feature transport | distribution-level correspondence without index matching | family comparison beyond permutation | promoted if P2 detects a gauge component (then transport distances become the natural corrected metric) |
| sheaf cohomology | local-to-global gluing obstructions | anti-modularity as a computable obstruction class | concrete local patch data with measured glue failures (P2/P4 outputs are the candidate raw material); promoted only with a worked finite example |
| QEC stabilizer search (beyond P6) | the full function-preserving perturbation group | holism, un-editability, thresholds as one object | P6 must first find a locality premium; the stabilizer search is its successor, not its sibling |
| Bayesian nonparametrics | prior-over-functions; conditioning | "the endowment is the prior; holistic = the prior doesn't factor" | interpretive frame for P5/ENDOW-R outcomes; no independent estimand |
| developmental canalization / phylotypic hourglass; immunology (anamnestic memory) | robustness funnels; savings | vocabulary for mid-stack conservation + relearning savings | hypothesis-generators only; barred from Result sentences (metaphor discipline, §2) |

---

## §14 Reuse ledger (verify each line against the tree at Gate-0)

**REUSED (verified present on `science/latablate` at authoring, re-grepped at freeze):**
- `infra/aws_pg/jobs/invariant_core.py` — `_consensus_gram` (:112), `_haar_gram` (:141),
  `_null_band` (:156), `_verdict` (:189), the `main()` two-pass streaming + `_delete_cache` (:97)
  pattern, the r7i `--no-weights` launch convention (:47–49). [P1, P3, P4 spine]
- `studies/lineage/paligemma1-pi0/research/2026-06-13_invariant_core_metrics.json` —
  `base_repo`/`base_sha`/`cloud_repos`/`cloud_shas`. [the 24-FT manifest]
- `infra/pg/reuse_estimators.py` — `haar_null` (:153), `haar_null_for` (:242), subspace-overlap
  machinery. [P3 reproducibility statistic; null bands]
- `infra/pg/weight_diff.py` — `compute_weight_diff` (:67), `_participation_ratio` (:48).
  [R_dist; P1 secondary statistic]
- `infra/pg/relaw.py` — `select_predictor_r` (:181), `law_verdict` (:229);
  `infra/aws_pg/jobs/relaw_reads.py` banked-pool read surface (:63–147). [P5 verdict machinery]
- `infra/pg/latablate.py` — `singular_spectrum` (:171) pure-math only. [P3 ESD extraction;
  note: the LATABLATE *object* is retired — only this pure function is reused]
- `infra/aws_pg/pg.py` launcher (`run`, `--no-weights` :545, `--type` fallback lists) +
  `run_job.sh` S3 out-sync. [all jobs]
- CTRLIFACE/INHERIT S_action/S_vl draw banks (branch `science/inherit`; located, shapes asserted
  at Gate-0). [P4 read-family rows]

**NEW (confirmed absent at authoring; scoped, all with tiny-tensor dry-run suites per §12.1):**
basis-scan concentration statistics + coefficient-space Haar bands (P1); the L1/basis-pursuit
recovery leg (P1 stage 3); the symmetry catalogue + weight-matching aligner + overfit-null harness
(P2); MP bulk fit + edge buffer (P3); CCC/triple-statistic + matched-cloud null generator (P4);
the four P5 metric extractors (D_KL, D_rep, D_fisher, D_ntk); the P6 edit-search bisection
harness. Each NEW item is a pure core in `infra/pg/gauge_*.py` + thin `infra/aws_pg/jobs/gauge_*`
orchestration, unit-testable weight-free.

---

## §15 Artifacts + figure suite

`results/gauge_{p0,cs,fix,rmt,tree,fun,dist}_{gate0,dryrun,controls,disc,confirm,figs}`; per stage
`metrics.json` + `controls.json` + per-unit parquet + append-only `events.jsonl`; artifact
registry mapping every figure/number → script + input hashes + DISCOVERY/CONFIRMATORY/EXPLORATORY
tag; realized compute logged per stage.

Figures (each backs a number + CI + null; full-sweep discipline — every swept cell, all component
curves):
- **F-P0** the coverage map (table-figure): instruments × invariance axes, bins marked, GAUGE
  probes overlaid on the axes they cover.
- **F-CS1** concentration excess per (basis class × matrix type), discovery + sealed panels, null
  bands + permutation-control overlay. **F-CS2** (if stage 3 runs) recovery error vs measurement
  budget, L1-in-B vs energy-ranked.
- **F-FIX1** γ per layer + pooled, overfit-null band, planted-positive marker; π0-hop row.
- **F-RMT1** example ESDs with fitted bulk + permutation ESD overlay; **F-RMT2** E_out excess by
  matrix type × depth, family CI, null band; outlier-subspace overlap vs Haar floor.
- **F-TREE1** dendrogram + CCC vs both null distributions; triple-statistic panel;
  within-cluster re-test panel.
- **F-FUN1** ΔLOO-R² per menu metric with permutation bands + the range-gate panel.
- **F-DIST1** ε\*(S,T) profile: all supports × both types × seeds, count-matched reference curve,
  premium ratios with bands.

---

## §16 Compute budget + references

**Budget (GPU-h / job-count only).**
- P0: none (doc work from the registry).
- P1+P3+P4 (shared streaming pass where possible) + P2: ~4–6 r7i CPU jobs (the 24-FT stream
  twice: once for accumulate-statistics probes, once for the alignment probe), 0 GPU-h.
- P5: eval-only forwards over the SAV pool + base ≈ **8–15 GPU-h**, ~4 jobs.
- P6: bisection forwards + short adversarial searches ≈ **15–25 GPU-h**, ~4 jobs.
- **Program total ≈ 25–40 GPU-h + ~10 CPU jobs** — deliberately small: this is the creed-§4
  curiosity slice run as a program. Protected slices (never cut): the P1 random-basis cells and
  the P4 ultrametric test — the highest-leverage cells most likely to return nothing. If a GPU
  probe aborts at its gate, its budget does not roll anywhere; GAUGE ends smaller (frozen rule —
  the program has no appetite target to fill).

**References.** Internal parents per §0, claim-level-verifiable at their tags. External
methodology references (compressed sensing / incoherence, re-basin weight matching,
Marchenko–Pastur / spiked models, ultrametricity indices, cophenetic correlation) enter the
result docs **only** through the cite-verify gate: claim-level verification, supporting quote
recorded, predicted-by vs consistent-with tagged — the frames in §13 are never cited as support
for a Result, only as origin of a hypothesis.

---

## Freeze checklist (per probe; executor completes, then tags `gauge-<probe>-freeze-<date>`)

- [ ] §14 reuse ledger re-grepped line-by-line; NEW items confirmed absent then scoped.
- [ ] Gate-0 artifacts located: 24-FT manifest read + 12/12 split frozen; SAV pool + banked
      G/R_dist read; draw banks located + counted; P4 cluster labels frozen; shapes asserted.
- [ ] Weight-free dry-runs green (§12.1 suites); offline gates green (P5/P6).
- [ ] Null-calibration recipes frozen (δ_CS, δ_GF, δ_RMT, δ_UM, δ_fun, the P5 range gate);
      journal opened with this doc as entry one; §11 predictions re-affirmed.
- [ ] Tag + SHA + UTC recorded in the journal; execute §12 in order, autonomously.
