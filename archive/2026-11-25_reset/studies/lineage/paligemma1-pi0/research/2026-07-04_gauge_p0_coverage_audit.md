# GAUGE P0 — the instrument-coverage audit (the map of our own blind spot)

**Status:** DELIVERABLE, BLIND by construction (contains no new measurement — only a mechanical
inventory of instruments already run). Committed before any P1–P6 unblind (§3, §12.2). P0 cannot
fail; it can only be more or less complete, and completeness is auditable against the RESEARCH_INDEX
§3 registry.

**What it is.** For every instrument the program has used: the object it measured, the invariance
group it quotients away, the basis/coordinates it is coherent with, the structure classes it cannot
see *by construction*, and the residual label it minted. Then the residual-bin register (which
instrument minted each bin; which GAUGE probe re-measures it under a larger invariance), and the
list of invariance axes **no existing instrument covers** — cross-checked against the P1–P6 battery,
with any still-uncovered axis logged to §13's parked-frames ledger.

**How to read.** "Invariance group quotiented" = what the instrument refuses to distinguish (its
blind spot is *exactly* the excess it dumps into a residual bin). Verdicts are one-line pointers;
authoritative numbers live in the linked result docs (never quoted here — baseline discipline).

---

## 1. Coverage table

| instrument | object measured | invariance group quotiented | coherent basis / coordinates | invisible by construction | residual label minted | doc pointer (RESEARCH_INDEX §3) |
|---|---|---|---|---|---|---|
| **energy-ranked SVD / truncation** (W1, W14 pattern) | ΔW per decoder matrix | rotation of singular vectors *within an eigenvalue block*; sign gauge | ΔW's own left/right singular (energy) basis | structure in any basis **incoherent with ΔW-energy**; sub-leading directions below the truncation | **full-rank** (W1) | W1 |
| **sparse dictionary decomposition** (W13 APD/SPD) | ΔW / activations in a *presumed-privileged* basis | permutation + sign of dictionary atoms | the neuron/entry (or learned-atom) basis | sparsity in a **rotated** basis the dictionary never spanned | **method-impotence / inconclusive** (W13) | W13 |
| **CKA / Platonic similarity** (W3, W8) | paired representations | orthogonal rotation + isotropic scale of the representation space | rotation-invariant Gram geometry | any change that is **pure reparametrization** (the thing CKA is designed to ignore); off-diagonal transport | representational **preservation** (summaries survive) | W3, W8 |
| **output-KL closure** (GraftLM) | function (next-token distribution) | *all* internal reparametrization (KL sees only outputs) | none internal — output simplex only | which internal coordinates carry the capability; KL≈0 ≠ capability | **KL≠capability cliff** | GraftLM |
| **linear probes** | activations → label | affine reparametrization the probe can undo | the probe's linear readout directions | non-linear / distributed codes the linear map cannot reach | (diagnostic; feeds deletion reads) | W11-A / REPRICE |
| **ablation-RF + em-random null** (FUNC, CTRLIFACE) | causal necessity of a subspace at a site | energy-matched random rotations at fixed norm | the ablated site's read-path coordinates | **read-vs-forward** confound (stream-site ablation); off-site carriers | **entangled** (W15) · site-confound (CTRLIFACE) | W15, CTRLIFACE |
| **consensus-Gram conservation** (invariant_core) | shared *untouched* input subspace across the 24-FT family | Haar rotation at fixed per-matrix spectrum (the matched-random null) | the family consensus eigenbasis (energy-weighted) | structure orthogonal to the consensus energy; hierarchical (non-basis) family organization | **invariant-core exists** (untouched-but-live) | invariant_core / invariant_core-FUNC |
| **‖ΔW‖ / effective-rank** (weight_diff) | magnitude + participation of ΔW | orthogonal rotation (Frobenius is rotation-invariant) | none — a scalar ruler on coordinates treated as physical | *gauge* motion along the architecture's symmetry fiber (counted as physical change) | **‖ΔW‖ is the only predictor** (RELAW deflation) | RELAW |
| **R_prin / R_ovl** (RELAW) | principal-subspace survival; activation overlap | rotation within the top-r block; scale | base model's top-σ energy geometry | reachability structure a **function-space** metric would see | **no predictor beyond ‖ΔW‖** | RELAW |
| **SAE feature lens** (FLENS, *by-analogy* label row) | function change through learned features | permutation of SAE atoms; (OOD on multimodal forward) | the SAE dictionary basis | the multimodal-OOD regime; anything outside the text-trained dictionary | **H_irreducible (OOD-bounded)** | FLENS (Gemma-2) |
| **residual patching** (LATLOC, *by-analogy* label row) | causal locus of a deletion across depth | same-length-bucket content; donor identity | depth / layer coordinate | *which coordinates within a layer*; ΔW distributed while function localizes | **measure≠mechanism** (distributed ΔW, localized function) | LATLOC (Gemma-2) |

*By-analogy rows* (FLENS, LATLOC) are Gemma-2 objects entered as **verdict-level labels only** (§0
firewall). No GAUGE probe runs a new contrast on the retired Gemma-2 MMLU-deletion object.

---

## 2. Residual-bin register

Each bin is a *finding about the instrument-object pair*, not yet about the object. GAUGE re-measures
each under a larger/different invariance group.

| residual bin | minted by | the invariance the minting instrument could NOT quotient | GAUGE probe that re-measures it | probe's larger invariance / different axis |
|---|---|---|---|---|
| **distributed** | W14 / energy-truncation | any basis incoherent with ΔW-energy | **P1 GAUGE-CS** | 5 candidate bases incl. incoherent random-K probes (compressed-sensing incoherence) |
| **full-rank** | W1 | bulk (noise-pile) vs outlier (signal) separation | **P3 GAUGE-RMT** | Marchenko–Pastur bulk/outlier decomposition + permutation null |
| **entangled** | W15 / RELAW | architecture gauge (permutation + positive-scale fiber) treated as physical | **P2 GAUGE-FIX** | the exact Gemma-1 symmetry group, gauge-fixed before differencing |
| **family-valued / no compact floor** | CTRLIFACE, INHERIT | hierarchical (tree) organization of the family, invisible to any *basis* read | **P4 GAUGE-TREE** | ultrametricity of the pairwise-distance geometry (matched-cloud null) |
| **no-predictor-beyond-‖ΔW‖** | RELAW | function-space distance (the deflation compared weight-space rulers on a function-space quantity) | **P5 GAUGE-FUN** | 4 function-space metrics through the verbatim RELAW ΔLOO-R² machinery |
| **holistic / un-editable** | LATABLATE (subtraction fails, replacement works) | the *locality* structure of the minimal function-changing edit | **P6 GAUGE-DIST** | minimal function-changing edit-norm vs edit support (a distance-vs-locality profile) |

Every bin is claimed by exactly one probe; no bin is left un-re-measured within the covered axes.

---

## 3. Invariance axes NOT covered by any existing instrument — checked against P1–P6

The mechanical output of P0: the axes along which *no* prior instrument (table §1) has a read, and
whether the P1–P6 battery covers each. Any axis the battery also misses is parked in the spec's §13
ledger with a promotion condition — no silent gaps.

| uncovered invariance axis | covered by a GAUGE probe? | disposition |
|---|---|---|
| basis incoherence (sparsity in a non-energy basis) | **yes — P1** | measured |
| architecture gauge (permutation + positive-scale fiber) | **yes — P2** | measured |
| spectral bulk vs outlier (RMT separation) | **yes — P3** | measured |
| hierarchical / ultrametric family geometry (non-basis) | **yes — P4** | measured (single-shot, exploratory-strong) |
| function-space distance (correctly-typed reachability) | **yes — P5** | measured |
| edit locality (minimal function-changing edit vs support) | **yes — P6** | measured |
| **scale / coarse-graining** (which scale carries the causal power; effective information across coarse-grainings) | **NO** | **PARKED** — §13 RG/causal-emergence row; promotion condition = a defensible coarse-graining family for a 2B transformer + a tractable EI estimator. This is the axis §11-G0 predicts P0 surfaces as the largest uncovered one. |
| **lifted-observable / Koopman linearity** (linearity in the right coordinates) | partial — only if P5's representation metric shows structure linear-CKA misses | **PARKED** — §13 Koopman row |
| **distribution-level transport** (correspondence without index matching; full OT) | conditional — promoted only if P2 detects a gauge component | **PARKED** — §13 OT row |
| **local-to-global gluing obstruction** (sheaf) | no | **PARKED** — §13 sheaf row (needs a worked finite example; P2/P4 outputs are candidate raw material) |

**G0 (§11) reading.** ≥1 uncovered axis is found and named: **scale / coarse-graining** is the
largest axis no instrument in the program touches and the battery also does not cover — it is parked
with a named promotion condition rather than silently omitted. (Filled here at authoring; re-affirmed
at closeout against the realized P1–P6 coverage.)

---

## 4. Provenance

Instrument rows + verdict labels are one-line summaries drawn from `studies/lineage/RESEARCH_INDEX.md`
§2–§3 at Gate-0; authoritative numbers live in the linked result docs and are never quoted here. This
audit contains no new measurement. It is re-read at program closeout against the realized P1–P6
coverage and the §13 parked-frames ledger (§13 is a decision, not a dismissal).
